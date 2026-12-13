"""Deferral while a provider is parked, and one terminal writer (refusal plan §5).

The backend half lives in manga-tl (`update_job_status`, `defer_job`); these cover what the worker
sends and when it stays quiet.
"""

import time
from contextlib import contextmanager
from unittest.mock import MagicMock, patch

import pytest

from worker.handlers.translation import _parked_for
from worker.job_attempt import bind_attempt, current_attempt
from worker.rq_tasks import JobHeartbeat, StatusReply, _patch_job_status, process_job_rq, update_job_status
from worker.services import llm_client
from worker.services.job_outcome import mark_settled_by_callback
from worker.services.llm_client import ProviderParked, provider_park_remaining
from worker.services.translation_recovery import Region


def _response(status=200, body=None):
    res = MagicMock()
    res.status_code = status
    if body is None:
        res.json.side_effect = ValueError("no body")
    else:
        res.json.return_value = body
    return res


# --- the status PATCH --------------------------------------------------------------------------


def test_a_deferral_keeps_its_attempt_and_names_the_wait():
    with patch("requests.patch", return_value=_response()) as patched:
        assert update_job_status("job-1", "PENDING", "parked", 2, retry_after_seconds=120)
    sent = patched.call_args.kwargs["json"]
    assert sent == {"status": "PENDING", "error": "parked", "attempt": "2", "retryAfterSeconds": "120"}


def test_a_terminal_acknowledgement_is_read():
    with patch("requests.patch", return_value=_response(body={"status": "NEEDS_REVIEW", "terminal": True})):
        reply = _patch_job_status("http://backend/jobs/job-1/status", {"status": "PROCESSING"})
    assert reply == StatusReply(True, terminal="NEEDS_REVIEW")


@pytest.mark.parametrize("body", [None, {"status": "PROCESSING"}, ["not", "a", "dict"]])
def test_an_ordinary_acceptance_is_not_terminal(body):
    with patch("requests.patch", return_value=_response(body=body)):
        reply = _patch_job_status("http://backend/jobs/job-1/status", {"status": "PROCESSING"})
    assert reply == StatusReply(True)


def test_a_refused_patch_is_falsy():
    assert not StatusReply(False)
    with patch("requests.patch", return_value=_response(409)):
        assert not update_job_status("job-1", "PENDING", retry_after_seconds=60)


# --- the heartbeat -----------------------------------------------------------------------------


@contextmanager
def _bound_attempt():
    token = bind_attempt({"jobId": "job-1", "attempt": 1, "leaseToken": "l"})
    try:
        yield current_attempt.get()
    finally:
        current_attempt.reset(token)


@pytest.mark.parametrize(
    ("reply", "revoked"),
    [(StatusReply(True, terminal="COMPLETED"), False), (StatusReply(False), True)],
)
def test_the_heartbeat_stops_on_a_settled_job_without_revoking_the_attempt(reply, revoked):
    with _bound_attempt() as attempt, patch("worker.rq_tasks.update_job_status", return_value=reply) as beat:
        heartbeat = JobHeartbeat("job-1")
        heartbeat.interval = 0.01
        heartbeat.thread.start()
        heartbeat.thread.join(timeout=2)
        assert not heartbeat.thread.is_alive(), "the heartbeat must stop on its own"
        beat.assert_called_once()
        assert attempt is not None
        assert attempt.revoked.is_set() is revoked


# --- process_job_rq ----------------------------------------------------------------------------


@contextmanager
def _running_job(handler_name, handler):
    pending = _response(body={"status": "PENDING"})
    with (
        patch("worker.rq_tasks.check_stale_job", return_value=False),
        patch("worker.rq_tasks.requests.get", return_value=pending),
        patch("worker.rq_tasks.JobHeartbeat"),
        patch(f"worker.rq_tasks.{handler_name}", side_effect=handler),
        patch("worker.rq_tasks.update_job_status", return_value=StatusReply(True)) as update,
    ):
        yield update


def _statuses(update):
    return [c.args[1] for c in update.call_args_list]


def test_no_completed_patch_after_an_accepted_callback():
    with _running_job("process_qa", lambda _job: mark_settled_by_callback()) as update:
        process_job_rq("queue:qa", {"jobId": "job-1", "imageId": "img-1"})
    assert _statuses(update) == ["PROCESSING"]


def test_a_handler_with_no_callback_still_finishes_the_job():
    with _running_job("process_translation", lambda _job: None) as update:
        process_job_rq("queue:translation", {"jobId": "job-1", "imageId": "img-1"})
    assert _statuses(update) == ["PROCESSING", "COMPLETED"]


def test_the_settled_mark_does_not_leak_into_the_next_job():
    with _running_job("process_qa", lambda _job: mark_settled_by_callback()):
        process_job_rq("queue:qa", {"jobId": "job-1", "imageId": "img-1"})
    with _running_job("process_qa", lambda _job: None) as update:
        process_job_rq("queue:qa", {"jobId": "job-2", "imageId": "img-1"})
    assert _statuses(update) == ["PROCESSING", "COMPLETED"]


def _park(seconds):
    def handler(_job):
        raise ProviderParked("openrouter", seconds)

    return handler


@pytest.mark.parametrize(("wait", "sent"), [(42.2, 43), (0.0, 1), (5000.0, 900)])
def test_a_parked_provider_defers_the_job_with_its_attempt(wait, sent):
    with _running_job("process_translation", _park(wait)) as update:
        process_job_rq("queue:translation", {"jobId": "job-1", "imageId": "img-1", "attempt": 2, "maxAttempts": 3})
    deferral = update.call_args_list[-1]
    assert deferral.args[1] == "PENDING"
    assert deferral.args[3] == 2, "a deferral keeps the attempt it was on"
    assert deferral.kwargs == {"retry_after_seconds": sent}
    assert len(update.call_args_list) == 2


def test_a_refused_deferral_falls_back_to_the_ordinary_retry():
    def reply(_job_id, status, *args, **kwargs):
        return StatusReply("retry_after_seconds" not in kwargs)

    with _running_job("process_translation", _park(60)) as update:
        update.side_effect = reply
        process_job_rq("queue:translation", {"jobId": "job-1", "imageId": "img-1", "attempt": 1, "maxAttempts": 3})
    last = update.call_args_list[-1]
    assert last.args[1] == "PENDING"
    assert last.args[3] == 2, "the ordinary retry spends an attempt"
    assert "retry_after_seconds" not in last.kwargs


# --- when the translation stage defers ---------------------------------------------------------


def _state(*results):
    region = Region(region={"id": "r"}, rid="r")
    region.failure = "unavailable"
    region.stages = [{"stage": "initial", "model": "m", "context": "full", "result": r} for r in results]
    return region


@pytest.fixture
def parked_provider():
    llm_client.PROVIDER_AUTH_FAILURES["openrouter"] = time.time() + 120
    try:
        yield
    finally:
        llm_client.PROVIDER_AUTH_FAILURES.pop("openrouter", None)


def test_park_remaining_counts_down(parked_provider):
    assert 110 < provider_park_remaining("openrouter") <= 120
    assert provider_park_remaining("someone-else") == 0.0
    assert provider_park_remaining(None) == 0.0


def test_a_page_whose_every_request_was_parked_defers(parked_provider):
    states = {"a": _state("operational:auth_parked"), "b": _state("operational:auth_parked", "operational:auth_parked")}
    assert _parked_for("openrouter", ["a", "b"], 2, states) > 0


@pytest.mark.parametrize(
    ("unavailable", "failed", "results"),
    [
        (["a"], 1, ["operational:auth_parked", "operational:deadline"]),  # something was sent
        (["a"], 1, ["operational:auth_rejected"]),  # rejected during this run: a new failure
        (["a"], 2, ["operational:auth_parked"]),  # another region was declined: report it
        ([], 1, ["operational:auth_parked"]),
        (["a"], 1, []),
    ],
)
def test_anything_else_fails_the_ordinary_way(parked_provider, unavailable, failed, results):
    assert _parked_for("openrouter", unavailable, failed, {"a": _state(*results)}) == 0.0


def test_no_deferral_once_the_park_has_lapsed():
    assert _parked_for("openrouter", ["a"], 1, {"a": _state("operational:auth_parked")}) == 0.0


@pytest.fixture
def parked_pin(monkeypatch):
    """A rejected BYOK key parks only its pin, not the whole of OpenRouter."""
    from worker.services import provider_pins

    monkeypatch.setenv(provider_pins.PINS_ENV, '{"google/pinned": "google-ai-studio"}')
    llm_client.PROVIDER_AUTH_FAILURES["openrouter|pin:google-ai-studio"] = time.time() + 120
    try:
        yield
    finally:
        llm_client.PROVIDER_AUTH_FAILURES.pop("openrouter|pin:google-ai-studio", None)


def _state_on(model, *results):
    region = _state(*results)
    for stage in region.stages:
        stage["model"] = model
    return region


def test_a_parked_pin_counts_for_its_model_only(parked_pin):
    assert 110 < provider_park_remaining("openrouter", "google/pinned") <= 120
    assert provider_park_remaining("openrouter", "google/unpinned") == 0.0
    assert provider_park_remaining("openrouter") == 0.0
    # A pin is an OpenRouter routing rule: the same model ID on a direct provider is not pinned.
    assert provider_park_remaining("gemini", "google/pinned") == 0.0


def test_a_page_whose_only_route_is_a_parked_pin_defers(parked_pin):
    states = {"a": _state_on("google/pinned", "operational:auth_parked")}
    assert _parked_for("openrouter", ["a"], 1, states) > 0


def test_a_parked_failover_on_another_provider_still_defers(parked_pin):
    llm_client.PROVIDER_AUTH_FAILURES["gemini"] = time.time() + 60
    try:
        region = _state("operational:auth_parked", "operational:auth_parked")
        region.stages[0]["model"] = "google/pinned"
        region.stages[1].update(provider="gemini", model="gemini-direct")
        assert 50 < _parked_for("openrouter", ["a"], 1, {"a": region}) <= 60
    finally:
        llm_client.PROVIDER_AUTH_FAILURES.pop("gemini", None)


def test_a_page_with_a_route_off_the_parked_pin_does_not_defer(parked_pin):
    region = _state("operational:auth_parked", "operational:auth_parked")
    region.stages[0]["model"] = "google/pinned"
    region.stages[1]["model"] = "google/unpinned"
    assert _parked_for("openrouter", ["a"], 1, {"a": region}) == 0.0
