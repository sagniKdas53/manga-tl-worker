import contextvars
import logging
import math
import re
import threading
import time
from dataclasses import dataclass
from datetime import datetime, timezone

import requests
from tenacity import retry
from tenacity.retry import retry_if_exception_type
from tenacity.stop import stop_after_attempt
from tenacity.wait import wait_exponential

from worker.config import (
    CALLBACK_URL,
    backend_headers,
    reset_llm_session,
    reset_stage,
    reset_trace_id,
    set_llm_session,
    set_stage,
    set_trace_id,
)
from worker.handlers import (
    process_layout,
    process_ocr,
    process_panel_detection,
    process_qa,
    process_qa_re_ocr,
    process_region_redo,
    process_render,
    process_translation,
)
from worker.job_attempt import AttemptExpired, bind_attempt, current_attempt
from worker.services.job_outcome import begin_job, end_job, settled_by_callback
from worker.services.llm_client import ProviderParked
from worker.services.reasoning import bind_effort, reset_effort
from worker.services.refusal import reset_refusal_counts
from worker.utils.rate_limit import reset_job_costs

logger = logging.getLogger(__name__)


def check_stale_job(queue_name, job_data):
    image_bound_queues = {
        "queue:panel-detection",
        "queue:ocr",
        "queue:cleanup",
        "queue:manual-cleanup",
        "queue:layout",
        "queue:translation",
        "queue:render",
        "queue:qa",
        "queue:qa-re-ocr",
        "queue:region-redo-ocr",
        "queue:region-redo-tl",
    }
    if queue_name in image_bound_queues:
        image_id = job_data.get("imageId")
        if not image_id:
            return False
        backend_url = CALLBACK_URL.replace("/jobs/callback", f"/images/{image_id}")
        try:
            # AUDIT-W7: HEAD, not GET — all we read is the status code, and the GET handler builds
            # a presigned URL plus every panel, region and layer for the image before we throw it
            # away. And a timeout, which this call alone was missing: without one a wedged backend
            # holds a worker slot open indefinitely.
            res = requests.head(backend_url, headers=backend_headers(), timeout=5)
            if res.status_code == 200:
                # If image exists we can proceed. Future logic for specific cancellation can go here.
                return False
            elif res.status_code == 404:
                logger.error(f"[RQ Task] Image {image_id} not found, aborting job.")
                return True
        except Exception:
            pass
    return False


class StatusUpdateFailed(Exception):
    """A job-status PATCH that failed in a way another attempt could fix."""


@dataclass(frozen=True)
class StatusReply:
    """What the backend made of a job-status PATCH.

    ``terminal`` is the stored outcome (COMPLETED, FAILED, NEEDS_REVIEW) when the backend says the
    job had already finished and the PATCH changed nothing: a result callback settled it first.
    """

    accepted: bool
    terminal: str | None = None

    def __bool__(self) -> bool:
        return self.accepted


# Bounds the backend applies to a deferral (refusal plan §5); asking outside them is refused.
MIN_DEFERRAL_SECONDS = 1
MAX_DEFERRAL_SECONDS = 900


@retry(
    stop=stop_after_attempt(4),
    wait=wait_exponential(multiplier=1, min=1, max=8),
    retry=retry_if_exception_type(StatusUpdateFailed),
    reraise=True,
)
def _patch_job_status(url, payload) -> StatusReply:
    """PATCH the job status, retrying anything that looks transient.

    AUDIT-P6: this used to be a single unguarded call whose exception was printed and dropped.
    Nothing else tells the backend a job finished — the results callbacks write results, not
    status, and only the empty-OCR branch sets COMPLETED itself — so a PATCH lost to one socket
    timeout leaves the row PROCESSING until the stale sweeper requeues it ten minutes later and
    the whole stage runs again, on top of results that already landed. Four attempts cost at most
    about 27s of a worker slot; the duplicate OCR or translation pass they prevent costs minutes.
    """
    try:
        res = requests.patch(url, json=payload, headers=backend_headers(), timeout=5)
    except requests.exceptions.RequestException as e:
        raise StatusUpdateFailed(f"transport error: {e}") from e

    # requests does not raise on an error status, so without these checks a 500 loses the update
    # exactly as silently as the swallowed timeout did — and without even an exception to print.
    if res.status_code == 404:
        # The row is gone: deleted or cancelled while the job ran. Nothing to update, and no
        # number of retries will bring it back.
        logger.info("[RQ Worker] Job status PATCH returned 404 — job no longer exists.")
        return StatusReply(False)
    if res.status_code >= 500 or res.status_code in (408, 429):
        raise StatusUpdateFailed(f"backend returned {res.status_code}")
    if res.status_code >= 400:
        # A rejected payload does not heal on retry; say so once rather than spending the budget.
        logger.error(f"[RQ Worker] Job status PATCH rejected with {res.status_code}: {res.text}")
        return StatusReply(False)
    if not 200 <= res.status_code < 300:
        return StatusReply(False)
    try:
        body = res.json()
    except ValueError:
        body = None
    if isinstance(body, dict) and body.get("terminal") is True:
        return StatusReply(True, terminal=str(body.get("status") or ""))
    return StatusReply(True)


def update_job_status(job_id, status, error=None, attempt=None, *, heartbeat=False, retry_after_seconds=None):
    """PATCH a job's status. Returns a ``StatusReply``, truthy when the backend accepted it.

    ``retry_after_seconds`` asks for a deferral (refusal plan §5): back to PENDING with the same
    attempt, not dispatched again before then.
    """
    if not job_id:
        return StatusReply(False)
    url = CALLBACK_URL.replace("/jobs/callback", f"/jobs/{job_id}/status")
    payload = {"status": status}
    if error:
        payload["error"] = str(error)
    if attempt is not None:
        payload["attempt"] = str(attempt)
    if heartbeat:
        payload["heartbeat"] = "true"
        authority = current_attempt.get()
        if authority is not None:
            payload["progress"] = str(authority.progress)
    if retry_after_seconds is not None:
        payload["retryAfterSeconds"] = str(retry_after_seconds)
    try:
        return _patch_job_status(url, payload)
    except Exception as e:
        logger.error(
            f"[RQ Worker] Failed to update job {job_id} status to {status} after retries: {e} — "
            f"the backend will hold it PROCESSING until the stale sweeper requeues it"
        )
        return StatusReply(False)


class JobHeartbeat:
    """Renew only while the finite attempt is alive, independently of blocked inference."""

    interval = 30.0

    def __init__(self, job_id):
        self.job_id = job_id
        self.stop = threading.Event()
        context = contextvars.copy_context()
        self.thread = threading.Thread(target=context.run, args=(self.run,), daemon=True)

    def run(self):
        while not self.stop.wait(self.interval):
            authority = current_attempt.get()
            if authority is None:
                return
            try:
                authority.check()
                reply = update_job_status(self.job_id, "PROCESSING", heartbeat=True)
                if reply.terminal:
                    # The result callback already finished the job; this attempt's work is done
                    # and there is nothing left to keep alive.
                    logger.info(f"[RQ Worker] Job {self.job_id} already settled as {reply.terminal}; heartbeat stops")
                    return
                if not reply:
                    authority.revoked.set()
                    return
            except AttemptExpired:
                authority.revoked.set()
                return

    def close(self):
        self.stop.set()
        self.thread.join(timeout=1)


def _superseded_callback(error: BaseException) -> bool:
    """A 409 from one of the backend's result callbacks: the attempt is not current."""
    response = getattr(error, "response", None)
    return (
        isinstance(error, requests.HTTPError)
        and response is not None
        and response.status_code == 409
        and "/jobs/callback/" in str(getattr(response, "url", "") or "")
    )


def _seconds_since(iso_timestamp) -> float | None:
    if not isinstance(iso_timestamp, str) or not iso_timestamp:
        return None
    # The backend (Rust chrono) writes nanosecond fractions; fromisoformat takes at most six digits.
    normalised = re.sub(r"(\.\d{6})\d+", r"\1", iso_timestamp.replace("Z", "+00:00"))
    try:
        created = datetime.fromisoformat(normalised)
    except ValueError:
        return None
    if created.tzinfo is None:
        created = created.replace(tzinfo=timezone.utc)  # noqa: UP017
    now = datetime.now(timezone.utc)  # noqa: UP017
    return max(0.0, (now - created).total_seconds())


def _stage_effort(queue_name, job_data):
    """The job's reasoning effort for its stage: translation's, QA's, or none."""
    if queue_name in ("queue:translation", "queue:region-redo-tl"):
        return job_data.get("tlReasoningEffort")
    if queue_name == "queue:qa":
        return job_data.get("qaReasoningEffort")
    return ""


def _retry_or_fail(job_id, attempt, max_attempts, error):
    if attempt < max_attempts:
        logger.error(
            f"[RQ Worker] Job {job_id} failed on attempt {attempt}/{max_attempts}. "
            f"Marking as PENDING for retry by backend."
        )
        update_job_status(job_id, "PENDING", str(error), attempt + 1)
    else:
        logger.error(f"[RQ Worker] Job {job_id} failed on attempt {attempt}/{max_attempts}. Max attempts reached.")
        update_job_status(job_id, "FAILED", str(error), attempt)


def _defer(job_id, attempt, parked: ProviderParked) -> bool:
    """Ask the backend to hold the job until the park lapses, keeping its attempt (§5)."""
    seconds = min(MAX_DEFERRAL_SECONDS, max(MIN_DEFERRAL_SECONDS, math.ceil(parked.retry_after)))
    if update_job_status(job_id, "PENDING", str(parked), attempt, retry_after_seconds=seconds):
        logger.warning(f"[RQ Worker] Job {job_id} deferred {seconds}s: {parked}")
        return True
    # Refused, for instance once the job has used its deferrals: it fails the ordinary way.
    logger.warning(f"[RQ Worker] Job {job_id}: deferral refused; treating the park as a failure")
    return False


def process_job_rq(queue_name, job_data):
    job_id = job_data.get("jobId")
    authority_token = bind_attempt(job_data)
    outcome_token = begin_job()
    # Refusal plan §6: the reasoning effort chosen for this stage, snapshotted into the job.
    effort_token = bind_effort(_stage_effort(queue_name, job_data))
    heartbeat = None
    # Every job the worker runs comes through here, which makes this the one place the pipeline's
    # trace id needs binding. The backend has been sending it in the payload as "traceId" all along;
    # from here it lands on every log line this job produces (via the formatter's %(trace)s) and on
    # every backend call it makes (via backend_headers), so one page's six stages share a single
    # greppable string across both containers.
    trace_token = set_trace_id(job_data.get("traceId"))
    # The queue name is the stage, so every job labels its own spending with no mapping table and
    # no handler signature change: "queue:region-redo-ocr" -> "region-redo-ocr". Bound beside the
    # trace id because this is the one place every job passes through, and chunk workers inherit it
    # through the copy_context().run submissions already in place for the cost list.
    stage_token = set_stage(queue_name.removeprefix("queue:"))
    # One OpenRouter session per chapter and stage, so a chapter's calls stay on the host that holds
    # their prompt cache (config._llm_session). A page with no chapter gets its own image's.
    session_scope = job_data.get("chapterId") or job_data.get("imageId") or ""
    session_token = set_llm_session(
        f"tlhub:{session_scope}:{queue_name.removeprefix('queue:')}" if session_scope else ""
    )
    # Same argument as the trace id, and the same one place to do it: cost records accumulate per
    # job, so the list is bound here rather than reset inside each handler. Handler-level resets
    # against a shared global meant a job starting mid-flight discarded another job's costs.
    reset_job_costs()
    # Refusal tallies are per job for the same reason, and bound in the same place.
    reset_refusal_counts()
    stage = queue_name.removeprefix("queue:")
    attempt = int(job_data.get("attempt", 1))
    max_attempts = int(job_data.get("maxAttempts", 3))
    started = time.perf_counter()
    # Time since the backend enqueued this job (createdAt). On attempt 1 that is pure queue wait;
    # on a re-dispatched attempt it also contains the earlier attempt(s) -- either way it is the
    # part of a page's wall time that this worker did not spend working on it.
    queued_s = _seconds_since(job_data.get("createdAt"))
    logger.info(
        f"[RQ Worker] Job {job_id} ({stage}) started, attempt {attempt}/{max_attempts}"
        + (f", {queued_s:.0f}s since enqueue" if queued_s is not None else "")
    )
    try:
        if check_stale_job(queue_name, job_data):
            update_job_status(job_id, "FAILED", "Stale job")
            return

        if job_id:
            try:
                url = CALLBACK_URL.replace("/jobs/callback", f"/jobs/{job_id}")
                res = requests.get(url, headers=backend_headers(), timeout=5)
                if res.status_code == 404:
                    logger.warning(f"[RQ Worker] Job {job_id} was deleted/cancelled, skipping.")
                    return
                elif res.status_code == 200:
                    job_status = res.json().get("status")
                    if job_status != "PENDING":
                        logger.warning(f"[RQ Worker] Job {job_id} is {job_status} (not PENDING), skipping processing.")
                        return
            except Exception as e:
                logger.error(f"[RQ Worker] Failed to check job status from backend: {e}")
                return

        if not update_job_status(job_id, "PROCESSING"):
            return
        heartbeat = JobHeartbeat(job_id)
        heartbeat.thread.start()

        if queue_name == "queue:panel-detection":
            process_panel_detection(job_data)
        elif queue_name == "queue:ocr":
            process_ocr(job_data)
        elif queue_name == "queue:cleanup":
            from worker.handlers.cleanup import process_cleanup

            process_cleanup(job_data)
            # The accepted cleanup callback commits the terminal job state together with
            # its region outcomes and downstream dispatch. It may have committed FAILED;
            # a transport-successful callback is not permission to overwrite that decision.
            logger.info(
                "[RQ Worker] Job %s (cleanup) callback accepted in %.1fs; backend owns its outcome",
                job_id,
                time.perf_counter() - started,
            )
            return
        elif queue_name == "queue:manual-cleanup":
            from worker.handlers.manual_cleanup import process_manual_cleanup

            process_manual_cleanup(job_data)
            # Like cleanup: the accepted callback commits the job's terminal state, including a
            # FAILED one for a repaint that could not be done.
            logger.info(
                "[RQ Worker] Job %s (manual-cleanup) callback accepted in %.1fs; backend owns its outcome",
                job_id,
                time.perf_counter() - started,
            )
            return
        elif queue_name == "queue:layout":
            process_layout(job_data)
        elif queue_name == "queue:translation":
            process_translation(job_data)
        elif queue_name in (
            "queue:region-redo-ocr",
            "queue:region-redo-tl",
        ):
            process_region_redo(job_data)
        elif queue_name == "queue:render":
            process_render(job_data)
        elif queue_name == "queue:qa":
            process_qa(job_data)
        elif queue_name == "queue:qa-re-ocr":
            process_qa_re_ocr(job_data)

        if settled_by_callback():
            # §5, one terminal writer: the accepted callback finished the job, possibly as FAILED
            # or NEEDS_REVIEW. A COMPLETED sent now could only contradict it.
            logger.info(
                "[RQ Worker] Job %s (%s) callback accepted in %.1fs; backend owns its outcome",
                job_id,
                stage,
                time.perf_counter() - started,
            )
            return
        if not update_job_status(job_id, "COMPLETED"):
            logger.warning("[RQ Worker] Job %s completion was not accepted", job_id)
            return
        logger.info(f"[RQ Worker] Job {job_id} ({stage}) completed in {time.perf_counter() - started:.1f}s")
    except ProviderParked as parked:
        logger.warning(f"[RQ Worker] Job {job_id} ({stage}): {parked}")
        if not _defer(job_id, attempt, parked):
            _retry_or_fail(job_id, attempt, max_attempts, parked)
    except Exception as e:
        # logger.exception attaches the traceback to the log record, so it goes through the same
        # handler as everything else and carries the trace id. traceback.print_exc() wrote straight
        # to stderr: unlevelled, uncorrelated, and invisible to any level setting.
        logger.exception(
            f"[RQ Worker] Error processing job from {queue_name} after {time.perf_counter() - started:.1f}s"
        )

        if _superseded_callback(e):
            # The backend answered our result with 409: this attempt is not the current one (its
            # input was superseded, or the result was already applied). A retry would redo the
            # same work -- a whole CTD pass for cleanup -- and be refused the same way.
            logger.warning(f"[RQ Worker] Job {job_id}: callback refused as not current (409); not retrying")
            update_job_status(job_id, "FAILED", str(e), attempt)
        else:
            _retry_or_fail(job_id, attempt, max_attempts, e)
    finally:
        if heartbeat is not None:
            heartbeat.close()
        end_job(outcome_token)
        reset_effort(effort_token)
        current_attempt.reset(authority_token)
        # Jobs run concurrently on reused threads; an id left bound would label the next unrelated
        # job's output with this one's pipeline.
        reset_trace_id(trace_token)
        reset_stage(stage_token)
        reset_llm_session(session_token)
