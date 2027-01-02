"""Refusal plan §6: per-model QA deadlines, immutable call IDs and late usage.

Time is controlled with events and short deadlines, never minutes of real sleep.
"""

import contextvars
import json
import threading
import time
from unittest.mock import MagicMock, patch

import pytest

from worker.services import deadlines, late_usage
from worker.services.late_usage import CallScope, LateTarget, abandon, run_in_scope
from worker.utils.rate_limit import get_job_costs, record_llm_call, reset_job_costs


class FakeRedis:
    def __init__(self):
        self.values = {}
        self.ttls = {}
        self.lists = {}
        self.fail = False

    def _check(self):
        if self.fail:
            raise ConnectionError("redis down")

    def get(self, key):
        self._check()
        return self.values.get(key)

    def set(self, key, value, ex=None):
        self._check()
        self.values[key] = value
        self.ttls[key] = ex

    def incr(self, key):
        self._check()
        self.values[key] = int(self.values.get(key, 0)) + 1
        return self.values[key]

    def expire(self, key, seconds):
        self.ttls[key] = seconds

    def delete(self, key):
        self._check()
        self.values.pop(key, None)

    def lpush(self, key, value):
        self.lists.setdefault(key, []).insert(0, value)

    def ltrim(self, key, start, end):
        self.lists[key] = self.lists.get(key, [])[start : end + 1]


@pytest.fixture
def redis(monkeypatch):
    fake = FakeRedis()
    monkeypatch.setattr("worker.config.redis_client", fake)
    return fake


@pytest.fixture
def adaptive(monkeypatch, redis):
    monkeypatch.setenv("QA_VLM_ADAPTIVE_DEADLINES", "true")
    return redis


# --- static deadlines ---------------------------------------------------------------------------


def test_the_global_deadline_holds_without_an_override(monkeypatch):
    monkeypatch.delenv("QA_VLM_MODEL_DEADLINES", raising=False)
    assert deadlines.deadline_for("openrouter", "m/vlm", 55.0) == 55.0


def test_an_explicit_override_is_per_model_and_a_provider_scope_wins(monkeypatch):
    monkeypatch.setenv("QA_VLM_MODEL_DEADLINES", json.dumps({"m/slow": 120, "openrouter": {"m/slow": 95}}))
    assert deadlines.deadline_for("openrouter", "m/slow", 55.0) == 95.0
    assert deadlines.deadline_for("nvidia", "m/slow", 55.0) == 120.0
    assert deadlines.deadline_for("openrouter", "m/other", 55.0) == 55.0


@pytest.mark.parametrize("raw", ["not json", "[1, 2]", json.dumps({"m/slow": 0}), json.dumps({"m/slow": "fast"})])
def test_a_bad_override_falls_back_to_the_global_deadline(monkeypatch, raw):
    monkeypatch.setenv("QA_VLM_MODEL_DEADLINES", raw)
    assert deadlines.deadline_for("openrouter", "m/slow", 55.0) == 55.0


# --- adaptive deadlines -------------------------------------------------------------------------


def test_adaptive_deadlines_are_off_unless_asked_for(monkeypatch, redis):
    monkeypatch.delenv("QA_VLM_ADAPTIVE_DEADLINES", raising=False)
    for _ in range(10):
        assert deadlines.record_miss("openrouter", "m/vlm", 55.0) is None
    assert redis.values == {}


def test_the_fifth_miss_in_a_row_raises_the_deadline_for_six_hours(adaptive):
    for _ in range(4):
        assert deadlines.record_miss("openrouter", "m/vlm", 55.0) is None
    assert deadlines.deadline_for("openrouter", "m/vlm", 55.0) == 55.0
    assert deadlines.record_miss("openrouter", "m/vlm", 55.0) == 82.5
    assert deadlines.deadline_for("openrouter", "m/vlm", 55.0) == 82.5
    raised_key = "qa_deadline:raised:openrouter:m/vlm:*"
    assert adaptive.ttls[raised_key] == 6 * 3600
    # Other models are untouched.
    assert deadlines.deadline_for("openrouter", "m/other", 55.0) == 55.0


def test_a_timely_reply_resets_the_streak(adaptive):
    for _ in range(4):
        deadlines.record_miss("openrouter", "m/vlm", 55.0)
    deadlines.record_timely("openrouter", "m/vlm")
    for _ in range(4):
        assert deadlines.record_miss("openrouter", "m/vlm", 55.0) is None


def test_the_raise_is_capped_at_180_seconds(adaptive):
    for _ in range(5):
        deadlines.record_miss("openrouter", "m/vlm", 150.0)
    assert deadlines.deadline_for("openrouter", "m/vlm", 55.0) == 180.0
    for _ in range(5):
        assert deadlines.record_miss("openrouter", "m/vlm", 180.0) is None


def test_a_named_endpoint_falls_back_to_the_model_key(adaptive):
    for _ in range(5):
        deadlines.record_miss("openrouter", "m/vlm", 55.0)
    assert deadlines.deadline_for("openrouter", "m/vlm", 55.0, endpoint="HostA") == 82.5
    adaptive.set("qa_deadline:raised:openrouter:m/vlm:HostB", "120.0")
    assert deadlines.deadline_for("openrouter", "m/vlm", 55.0, endpoint="HostB") == 120.0


def test_redis_trouble_leaves_the_static_deadline(adaptive):
    adaptive.fail = True
    assert deadlines.deadline_for("openrouter", "m/vlm", 55.0) == 55.0
    assert deadlines.record_miss("openrouter", "m/vlm", 55.0) is None
    deadlines.record_timely("openrouter", "m/vlm")


# --- call IDs and where a record goes -----------------------------------------------------------


def test_every_record_carries_its_own_call_id():
    reset_job_costs()
    record_llm_call("m/a", 10, 2, provider="openrouter")
    record_llm_call("m/a", 10, 2, provider="openrouter", call_id="given-id")
    first, second = get_job_costs()
    assert len(first["call_id"]) == 32
    assert second["call_id"] == "given-id"


def test_the_client_assigns_the_id_before_sending_and_records_it():
    from worker.services.llm_client import LLMClient

    order = []
    response = MagicMock(status_code=200)
    response.json.return_value = {
        "id": "gen-1",
        "choices": [{"message": {"content": "hi"}, "finish_reason": "stop"}],
        "usage": {"prompt_tokens": 5, "completion_tokens": 1, "cost": 0.0001},
    }

    def make_id():
        order.append("id")
        return "fixed-call"

    def post(*_a, **_k):
        order.append("sent")
        return response

    reset_job_costs()
    with (
        patch("worker.services.llm_client.new_call_id", side_effect=make_id),
        patch("worker.services.llm_client.requests.post", side_effect=post),
    ):
        LLMClient(provider="openrouter", api_key="k", model="m/a").complete(messages=[{"role": "user", "content": "x"}])
    assert order == ["id", "sent"]
    assert get_job_costs()[-1]["call_id"] == "fixed-call"


def _in_scope(scope, fn):
    return contextvars.copy_context().run(run_in_scope, scope, fn)


def test_a_record_inside_a_live_scope_joins_the_job():
    reset_job_costs()
    scope = CallScope(LateTarget("job-1", 1, "img-1"))
    with patch("worker.services.late_usage.deliver_late") as late:
        contextvars.copy_context().run(
            lambda: _in_scope(scope, lambda: record_llm_call("m/a", 1, 1, provider="openrouter"))
        )
    assert late.call_count == 0
    assert len(get_job_costs()) == 1


def test_a_record_after_the_deadline_is_delivered_late_and_not_counted_twice():
    reset_job_costs()
    scope = CallScope(LateTarget("job-1", 1, "img-1"))
    abandon(scope)
    with patch("worker.services.late_usage.deliver_late") as late:
        _in_scope(scope, lambda: record_llm_call("m/a", 1, 1, provider="openrouter", call_id="c-9"))
    assert get_job_costs() == []
    (delivered_scope, entry), _ = late.call_args
    assert delivered_scope is scope
    assert entry["call_id"] == "c-9"
    assert scope.late_calls == ["c-9"]


# --- delivery -----------------------------------------------------------------------------------


def _answer(status, text=""):
    res = MagicMock(status_code=status)
    res.text = text
    return res


def test_late_usage_is_posted_with_auth_only_and_the_issued_identity(monkeypatch):
    monkeypatch.setattr("worker.config.BACKEND_HEADERS", {"X-Internal-Token": "t"})
    monkeypatch.setattr("worker.config.CALLBACK_URL", "http://backend/api/internal/jobs/callback")
    with patch("worker.services.late_usage.requests.post", return_value=_answer(201)) as post:
        assert late_usage._post_late_usage(LateTarget("job-1", 2, "img-1"), {"call_id": "c-1", "model": "m"})
    (url,), kwargs = post.call_args
    assert url == "http://backend/api/internal/jobs/job-1/late-usage"
    assert kwargs["headers"] == {"X-Internal-Token": "t"}
    assert kwargs["json"] == {
        "imageId": "img-1",
        "attempt": 2,
        "callId": "c-1",
        "usage": {"call_id": "c-1", "model": "m"},
    }


def test_an_already_recorded_call_counts_as_delivered():
    with patch("worker.services.late_usage.requests.post", return_value=_answer(200)):
        assert late_usage._post_late_usage(LateTarget("j", 1, "i"), {"call_id": "c"})


def test_a_refused_delivery_is_not_retried_and_is_kept_for_reconciliation(redis):
    sleeps = []
    with patch("worker.services.late_usage.requests.post", return_value=_answer(404)) as post:
        assert not late_usage._post_late_usage(LateTarget("j", 1, "i"), {"call_id": "c-4"}, sleep=sleeps.append)
    assert post.call_count == 1 and sleeps == []
    kept = json.loads(redis.lists[late_usage.UNRECONCILED_KEY][0])
    assert kept["callId"] == "c-4" and kept["jobId"] == "j"


def test_transient_failures_are_retried_a_bounded_number_of_times(redis):
    sleeps = []
    with patch("worker.services.late_usage.requests.post", return_value=_answer(503)) as post:
        assert not late_usage._post_late_usage(LateTarget("j", 1, "i"), {"call_id": "c-5"}, sleep=sleeps.append)
    assert post.call_count == late_usage.DELIVERY_ATTEMPTS
    assert sleeps == [1.0, 2.0]
    assert len(redis.lists[late_usage.UNRECONCILED_KEY]) == 1


def test_the_issuing_attempt_names_the_target():
    from worker.job_attempt import bind_attempt, current_attempt

    token = bind_attempt({"jobId": "job-7", "attempt": 3, "imageId": "img-7", "leaseToken": "l"})
    try:
        assert late_usage.target_from_attempt() == LateTarget("job-7", 3, "img-7")
    finally:
        current_attempt.reset(token)
    assert late_usage.target_from_attempt() is None


# --- the deadline wrapper -----------------------------------------------------------------------


@pytest.fixture
def no_backlog(monkeypatch):
    import worker.handlers.qa as qa

    monkeypatch.setattr(qa, "_calls_in_flight", 0)
    return qa


def _wait_for(predicate, timeout=3.0):
    end = time.monotonic() + timeout
    while time.monotonic() < end:
        if predicate():
            return True
        time.sleep(0.01)
    return False


def test_a_late_call_never_applies_its_reply_and_reports_its_usage_late(no_backlog):
    qa = no_backlog
    from worker.job_attempt import bind_attempt, current_attempt

    release = threading.Event()

    def slow():
        release.wait(5)
        record_llm_call("m/vlm", 100, 20, provider="openrouter", call_id="late-1")
        return '{"results": []}'

    reset_job_costs()
    token = bind_attempt({"jobId": "job-1", "attempt": 1, "imageId": "img-1"})
    outcome = {}
    try:
        with (
            patch.object(qa, "QA_VLM_MODEL_DEADLINE_S", 0.05),
            patch("worker.services.late_usage.deliver_late") as late,
        ):
            assert qa._ask_vlm_with_deadline("m/vlm", slow, outcome=outcome, provider="openrouter") is None
            assert qa.calls_in_flight() == 1, "the abandoned call still holds its slot"
            release.set()
            assert _wait_for(lambda: late.called and qa.calls_in_flight() == 0)
    finally:
        current_attempt.reset(token)
    assert outcome == {"deadline": True}
    scope, entry = late.call_args.args
    assert scope.target == LateTarget("job-1", 1, "img-1")
    assert entry["call_id"] == "late-1"
    assert get_job_costs() == [], "the late call is not in the job's own report"


def test_too_many_abandoned_calls_skip_the_next_one(no_backlog, monkeypatch):
    qa = no_backlog
    monkeypatch.setattr(qa, "_calls_in_flight", qa._call_capacity())
    fn = MagicMock(return_value="reply")
    outcome = {}
    assert qa._ask_vlm_with_deadline("m/vlm", fn, outcome=outcome, provider="openrouter") is None
    assert not fn.called
    assert outcome == {"late_backlog": True}
    from worker.services.qa_coverage import reason_code

    assert reason_code(outcome, answered=0, left=1) == "late_backlog"


def test_concurrent_slow_calls_never_exceed_the_slot_capacity(no_backlog, monkeypatch):
    """Codex review on worker#132: slots are reserved before a call starts, not when it times out,
    so concurrent jobs cannot all pass the check and leave more calls running than allowed."""
    qa = no_backlog
    monkeypatch.setattr(qa, "MAX_CONCURRENT_JOBS", 1)
    monkeypatch.setattr(qa, "QA_LATE_CALLS_MAX", 1)
    release = threading.Event()
    started = []

    def slow():
        started.append(1)
        release.wait(5)

    outcomes = [{} for _ in range(5)]
    with patch.object(qa, "QA_VLM_MODEL_DEADLINE_S", 0.2):
        threads = [
            threading.Thread(target=qa._ask_vlm_with_deadline, args=("m/vlm", slow), kwargs={"outcome": o})
            for o in outcomes
        ]
        for t in threads:
            t.start()
        for t in threads:
            t.join(5)
        assert len(started) == 2
        assert qa.calls_in_flight() == 2
        assert sum(1 for o in outcomes if o.get("late_backlog")) == 3
    release.set()
    assert _wait_for(lambda: qa.calls_in_flight() == 0)


def test_a_timely_call_gives_its_slot_back(no_backlog):
    qa = no_backlog
    assert qa._ask_vlm_with_deadline("m/vlm", lambda: "reply", provider="openrouter") == "reply"
    assert _wait_for(lambda: qa.calls_in_flight() == 0)


def test_a_miss_counts_toward_the_adaptive_deadline_but_not_while_rate_limited(no_backlog, adaptive):
    qa = no_backlog
    from worker.services.llm_client import PROVIDER_COOLDOWNS

    release = threading.Event()

    def slow():
        release.wait(5)

    with patch.object(qa, "QA_VLM_MODEL_DEADLINE_S", 0.05), patch.object(qa, "record_miss") as miss:
        qa._ask_vlm_with_deadline("m/vlm", slow, provider="openrouter")
        assert miss.call_count == 1
        PROVIDER_COOLDOWNS["openrouter"] = time.time() + 60
        try:
            qa._ask_vlm_with_deadline("m/vlm", slow, provider="openrouter")
        finally:
            PROVIDER_COOLDOWNS.pop("openrouter", None)
        assert miss.call_count == 1, "a 429 cooldown is not the model being slow"
    release.set()
    assert _wait_for(lambda: qa.calls_in_flight() == 0)


def test_a_timely_reply_uses_the_models_deadline_and_resets_its_streak(no_backlog, monkeypatch):
    qa = no_backlog
    monkeypatch.setenv("QA_VLM_MODEL_DEADLINES", json.dumps({"m/slow": 0.5}))

    def slowish():
        time.sleep(0.15)
        return "reply"

    with patch.object(qa, "QA_VLM_MODEL_DEADLINE_S", 0.05), patch.object(qa, "record_timely") as timely:
        assert qa._ask_vlm_with_deadline("m/slow", slowish, provider="openrouter") == "reply"
    timely.assert_called_once_with("openrouter", "m/slow")


@pytest.mark.parametrize("asked, expected", [("", "provider/default-vlm"), ("m/vlm", "m/vlm")])
def test_the_deadline_is_looked_up_for_the_model_really_called(monkeypatch, asked, expected):
    from worker.handlers import qa

    monkeypatch.setattr(qa, "_qa_default_model", lambda prov, task: "provider/default-vlm")
    monkeypatch.setattr(qa, "_vlm_qa_prompt", lambda *a, **k: "prompt")
    seen = MagicMock(return_value=None)
    monkeypatch.setattr(qa, "_ask_vlm_with_deadline", seen)
    ask = qa._vision_asker(
        provider="openrouter",
        api_key="k",
        routing_strategy=None,
        image_base64="img",
        tiled=False,
        qa_regions=[{"id": "r1"}],
        uncertain_regions=[],
        uuid_by_label={"1": "r1"},
    )
    assert ask(asked, ["r1"], [], {}) == ({}, {})
    assert seen.call_args.args[0] == expected
    assert seen.call_args.args[4] == asked, "the call itself still resolves the model as before"


def test_the_vision_call_gets_a_budget_for_every_region_it_asks_about(monkeypatch):
    """The answer budget is set around the call, so the call's own thread (a copied context) sees it."""
    from worker.handlers import qa
    from worker.services.reasoning import current_answer_tokens

    monkeypatch.setattr(qa, "_vlm_qa_prompt", lambda *a, **k: "prompt")
    seen = []
    monkeypatch.setattr(qa, "_ask_vlm_with_deadline", lambda *a, **k: seen.append(current_answer_tokens()))
    ids = [f"r{i}" for i in range(12)]
    ask = qa._vision_asker(
        provider="openrouter",
        api_key="k",
        routing_strategy=None,
        image_base64="img",
        tiled=False,
        qa_regions=[{"id": rid} for rid in ids[:10]],
        uncertain_regions=[{"id": rid} for rid in ids[10:]],
        uuid_by_label={str(i): rid for i, rid in enumerate(ids)},
    )
    ask("m/vlm", ids[:10], ids[10:], {})
    assert seen == [12 * 200]
    assert current_answer_tokens() == 500, "the budget ends with the call"


def test_a_reasoning_effort_stretches_the_vision_deadline(no_backlog):
    qa = no_backlog
    from worker.services.reasoning import bind_effort, reset_effort

    def slowish():
        time.sleep(0.15)
        return "reply"

    with patch.object(qa, "QA_VLM_MODEL_DEADLINE_S", 0.05):
        assert qa._ask_vlm_with_deadline("m/vlm", slowish, provider="openrouter") is None
        token = bind_effort("high")
        try:
            # 0.05 s x 4 at "high" is long enough for the same reply.
            assert qa._ask_vlm_with_deadline("m/vlm", slowish, provider="openrouter") == "reply"
        finally:
            reset_effort(token)
    assert _wait_for(lambda: qa.calls_in_flight() == 0)


@pytest.mark.parametrize("jobs, workers, expected", [("", "3", 3), ("x", "", 5), ("2", "3", 2), (None, None, 5)])
def test_the_concurrency_setting_keeps_its_fallback_parsing(monkeypatch, jobs, workers, expected):
    from worker.handlers import qa

    for key, value in (("CONCURRENT_JOBS", jobs), ("CONCURRENT_WORKERS", workers)):
        if value is None:
            monkeypatch.delenv(key, raising=False)
        else:
            monkeypatch.setenv(key, value)
    assert qa._env_int("CONCURRENT_JOBS", qa._env_int("CONCURRENT_WORKERS", 5)) == expected
