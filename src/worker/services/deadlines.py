"""Per-model deadlines for vision QA calls (refusal plan §6).

A model's deadline is, in order:

1. an explicit override for that model in ``QA_VLM_MODEL_DEADLINES``, a JSON object mapping a
   model ID to seconds, or a provider name to such an object (``{"z-ai/glm-4.6v": 120,
   "openrouter": {"some/model": 95}}``); a provider-scoped entry wins over a bare one;
2. otherwise the global ``QA_VLM_MODEL_DEADLINE_S`` (55 s by default).

Historical 55-118 s replies justify a slower model's explicit override, not a fleet-wide change.

Adaptive deadlines are opt-in (``QA_VLM_ADAPTIVE_DEADLINES=true``). Five consecutive true deadline
misses for one provider/model/endpoint raise its deadline by half, never above
``ADAPTIVE_MAX_S`` (180 s); a timely reply resets the streak; a raise expires after six hours. Only
a miss counts: a 429, a truncated or unusable reply, or an incompatible host never escalates, and a
call is never requeued because its deadline grew. The state lives in Redis, outside the correctness
path: any Redis failure leaves the static deadline in force.

The endpoint (the upstream host that served a call) is only known after a reply, so misses are kept
under the model-only key (endpoint ``*``) and lookups for a named endpoint fall back to it.
"""

from __future__ import annotations

import json
import logging
import math
import os

logger = logging.getLogger(__name__)

MISSES_TO_RAISE = 5
RAISE_FACTOR = 1.5
ADAPTIVE_MAX_S = 180.0
RAISE_TTL_S = 6 * 3600
ANY_ENDPOINT = "*"


def adaptive_enabled() -> bool:
    return os.environ.get("QA_VLM_ADAPTIVE_DEADLINES", "false").strip().lower() == "true"


def _overrides() -> dict:
    raw = os.environ.get("QA_VLM_MODEL_DEADLINES", "").strip()
    if not raw:
        return {}
    try:
        parsed = json.loads(raw)
    except ValueError:
        logger.warning("[Deadline] QA_VLM_MODEL_DEADLINES is not valid JSON; ignoring it")
        return {}
    return parsed if isinstance(parsed, dict) else {}


def _seconds(value) -> float | None:
    if isinstance(value, bool) or not isinstance(value, int | float):
        return None
    value = float(value)
    return value if math.isfinite(value) and value > 0 else None


def static_deadline(provider: str | None, model: str | None, default: float) -> float:
    """The override for this model, or ``default`` (the global deadline)."""
    overrides = _overrides()
    scoped = overrides.get(provider or "")
    if isinstance(scoped, dict):
        seconds = _seconds(scoped.get(model or ""))
        if seconds is not None:
            return seconds
    seconds = _seconds(overrides.get(model or ""))
    return seconds if seconds is not None else default


def _key(provider: str | None, model: str | None, endpoint: str | None, kind: str) -> str:
    return f"qa_deadline:{kind}:{provider or '-'}:{model or '-'}:{endpoint or ANY_ENDPOINT}"


def _redis():
    from worker.config import redis_client

    return redis_client


def deadline_for(provider: str | None, model: str | None, default: float, endpoint: str | None = None) -> float:
    """This call's deadline: the static one, raised by an unexpired adaptive increase."""
    base = static_deadline(provider, model, default)
    if not adaptive_enabled():
        return base
    try:
        client = _redis()
        raised = None
        for ep in [endpoint, ANY_ENDPOINT] if endpoint and endpoint != ANY_ENDPOINT else [ANY_ENDPOINT]:
            raised = client.get(_key(provider, model, ep, "raised"))
            if raised is not None:
                break
        if raised is None:
            return base
        return max(base, min(ADAPTIVE_MAX_S, float(raised)))
    except Exception as e:
        logger.debug(f"[Deadline] adaptive lookup failed, using {base:.0f}s: {e}")
        return base


def record_miss(provider: str | None, model: str | None, deadline: float, endpoint: str | None = None) -> float | None:
    """Count one true deadline miss; returns the new deadline when this miss raised it."""
    if not adaptive_enabled():
        return None
    try:
        client = _redis()
        misses_key = _key(provider, model, endpoint, "misses")
        misses = client.incr(misses_key)
        client.expire(misses_key, RAISE_TTL_S)
        if misses < MISSES_TO_RAISE:
            return None
        raised = min(ADAPTIVE_MAX_S, deadline * RAISE_FACTOR)
        client.delete(misses_key)
        if raised <= deadline:
            return None
        client.set(_key(provider, model, endpoint, "raised"), f"{raised:.1f}", ex=RAISE_TTL_S)
        logger.warning(
            f"[Deadline] {provider}/{model}: {MISSES_TO_RAISE} deadline misses in a row; "
            f"raising its deadline to {raised:.0f}s for {RAISE_TTL_S // 3600}h"
        )
        return raised
    except Exception as e:
        logger.debug(f"[Deadline] could not record a miss: {e}")
        return None


def record_timely(provider: str | None, model: str | None, endpoint: str | None = None) -> None:
    """A reply inside the deadline ends the miss streak (a raise already made stays until it expires)."""
    if not adaptive_enabled():
        return
    try:
        _redis().delete(_key(provider, model, endpoint, "misses"))
    except Exception as e:
        logger.debug(f"[Deadline] could not reset the miss streak: {e}")
