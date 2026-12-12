"""Usage of calls that finish after their deadline (refusal plan §6).

A vision QA call that misses its deadline is abandoned, not cancelled: Python cannot stop a thread,
so it runs on and may still be billed. Its reply is never applied. Its usage used to be lost too:
it was appended to the job's cost list after the job had already reported it.

Each such call now runs inside a :class:`CallScope`. ``record_llm_call`` asks the scope where a
record goes. Until the deadline it joins the job's own cost list, as before; once the deadline
wrapper has abandoned the scope, it is sent instead to the backend's authenticated
``POST /api/internal/jobs/{id}/late-usage`` for the job and attempt that issued the call. The
decision and the job-list append happen under the scope's lock, so a record is never in both
places and never in neither. Both paths carry the call's immutable ID, which the backend uses as
the dedupe key, so a repeated delivery records the call once.

Delivery is bounded: a small background pool, a few retries with backoff, and a give-up that logs
the call ID and keeps it in a capped Redis list (``late_usage:unreconciled``) so an operator can
reconcile it by hand. Nothing here estimates a charge that was never reported.
"""

from __future__ import annotations

import json
import logging
import threading
import time
import uuid
from collections.abc import Callable
from concurrent.futures import ThreadPoolExecutor
from contextvars import ContextVar
from dataclasses import dataclass, field

import requests

logger = logging.getLogger(__name__)

UNRECONCILED_KEY = "late_usage:unreconciled"
UNRECONCILED_KEEP = 1000
DELIVERY_ATTEMPTS = 3
DELIVERY_BACKOFF_S = 1.0

_pool = ThreadPoolExecutor(max_workers=2, thread_name_prefix="late-usage")


def new_call_id() -> str:
    """An immutable ID for one outbound call, assigned before it is sent."""
    return uuid.uuid4().hex


@dataclass
class LateTarget:
    """Who issued the call: the job, its attempt, and the job's image."""

    job_id: str
    attempt: int
    image_id: str


@dataclass
class CallScope:
    """One deadline-bound call. ``abandoned`` flips once, under ``lock``, when its deadline passes."""

    target: LateTarget | None
    label: str = ""
    lock: threading.Lock = field(default_factory=threading.Lock)
    abandoned: bool = False
    late_calls: list[str] = field(default_factory=list)


_scope: ContextVar[CallScope | None] = ContextVar("late_usage_scope", default=None)


def current_scope() -> CallScope | None:
    return _scope.get()


def run_in_scope(scope: CallScope, fn: Callable, *args):
    """Run ``fn`` with ``scope`` bound; meant to be the target of a copied context's ``run``."""
    _scope.set(scope)
    return fn(*args)


def abandon(scope: CallScope) -> None:
    """The deadline passed: from now on the scope's records go to the late-usage endpoint."""
    with scope.lock:
        scope.abandoned = True


def target_from_attempt() -> LateTarget | None:
    """The issuing job's identity, read from the job's attempt (None outside a job)."""
    from worker.job_attempt import current_attempt

    attempt = current_attempt.get()
    if attempt is None:
        return None
    job_id = attempt.headers.get("X-Job-Id", "")
    try:
        number = int(attempt.headers.get("X-Job-Attempt", ""))
    except ValueError:
        return None
    if not job_id or number < 1 or not attempt.image_id:
        return None
    return LateTarget(job_id=job_id, attempt=number, image_id=attempt.image_id)


def route_record(cost_info: dict, append: Callable[[dict], None]) -> bool:
    """Put one cost record where it belongs; True when it went to the job's own list.

    Outside a scope, or inside one whose deadline has not passed, ``append`` adds it to the job's
    list. Inside an abandoned scope it is delivered late instead.
    """
    scope = _scope.get()
    if scope is None:
        append(cost_info)
        return True
    with scope.lock:
        if not scope.abandoned:
            append(cost_info)
            return True
        scope.late_calls.append(cost_info.get("call_id", ""))
    deliver_late(scope, cost_info)
    return False


def deliver_late(scope: CallScope, cost_info: dict) -> None:
    call_id = cost_info.get("call_id", "")
    target = scope.target
    if target is None:
        _unreconciled(call_id, None, "no issuing job to report to")
        return
    try:
        _pool.submit(_post_late_usage, target, cost_info)
    except RuntimeError as e:  # interpreter shutting down
        _unreconciled(call_id, target, f"could not queue delivery: {e}")


def _late_usage_url(job_id: str) -> str:
    from worker.config import CALLBACK_URL

    return CALLBACK_URL.replace("/jobs/callback", f"/jobs/{job_id}/late-usage")


def _post_late_usage(target: LateTarget, cost_info: dict, *, sleep=time.sleep) -> bool:
    """POST one late record, retrying transient failures; False when it was given up on."""
    # Auth only: the attempt's own headers may belong to an attempt that has since ended, and this
    # endpoint is bound by the body, not by a live lease.
    from worker.config import BACKEND_HEADERS

    call_id = cost_info.get("call_id", "")
    body = {
        "imageId": target.image_id,
        "attempt": target.attempt,
        "callId": call_id,
        "usage": cost_info,
    }
    last = ""
    for attempt in range(DELIVERY_ATTEMPTS):
        try:
            res = requests.post(_late_usage_url(target.job_id), json=body, headers=BACKEND_HEADERS, timeout=5)
        except requests.exceptions.RequestException as e:
            last = f"transport error: {e}"
        else:
            if res.status_code in (200, 201):
                logger.info(
                    f"[LateUsage] call {call_id} for job {target.job_id} "
                    f"{'recorded' if res.status_code == 201 else 'was already recorded'}"
                )
                return True
            if res.status_code in (400, 401, 403, 404, 409):
                last = f"refused ({res.status_code}): {res.text[:200]}"
                break
            last = f"status {res.status_code}"
        if attempt + 1 < DELIVERY_ATTEMPTS:
            sleep(DELIVERY_BACKOFF_S * (2**attempt))
    _unreconciled(call_id, target, last)
    return False


def _unreconciled(call_id: str, target: LateTarget | None, reason: str) -> None:
    """Say which call's usage could not be delivered, and keep it where an operator can find it."""
    job = target.job_id if target else "-"
    logger.error(f"[LateUsage] unreconciled call {call_id or '-'} for job {job}: {reason}")
    try:
        from worker.config import redis_client

        entry = json.dumps({"callId": call_id, "jobId": job, "reason": reason[:300], "at": time.time()})
        redis_client.lpush(UNRECONCILED_KEY, entry)
        redis_client.ltrim(UNRECONCILED_KEY, 0, UNRECONCILED_KEEP - 1)
    except Exception as e:  # never let accounting break a job
        logger.warning(f"[LateUsage] could not keep the unreconciled call {call_id}: {e}")
