"""A refusal must move to a different model, not be re-asked on the one that refused.

The cost this guards: `try_cloud_ai` returned the model's content, and a refusal arrives as a
200 with content, so it was truthy. `translate_batch_llm` returned it as a good answer, the
handler's retry pass asked the same model again, and the per-region fallback asked a third time.
A `ContentRefusedError` was worse -- recorded as "unavailable", which bought three RQ attempts.
"""

from unittest.mock import patch

from worker.services.call_outcome import OPERATIONAL, CallOutcome, classify_response
from worker.services.llm_client import LLMResponse
from worker.services.refusal import REFUSED, Verdict, record_refusal_outcome, refusal_counts, reset_refusal_counts
from worker.services.translation import translate_batch_llm, try_cloud_ai

GOOD_BATCH = '{"translations": [{"id": "1", "translation": "Good morning!", "translationScore": 0.9}]}'


def _response(content, **kw):
    return LLMResponse(content=content, model=kw.pop("model", "m1"), provider=kw.pop("provider", "openai"), **kw)


def _classified(content, **kw):
    """What LLMClient.call() makes of a reply: the response, classified once, for every adapter."""
    return classify_response(_response(content, **kw), provider="openai", model="m1", expected_json=False)


def test_a_provider_refusal_reads_as_no_answer():
    """`refused` on the response must not reach the caller as content."""
    with patch("worker.services.translation.LLMClient") as client_cls:
        client_cls.return_value.call.return_value = _classified(
            "I can't translate this.", refused=True, refusal_reason="provider_stop_reason"
        )
        outcome = {}
        assert try_cloud_ai("openai", "key", "m1", "prompt", outcome=outcome) is None
        assert outcome["verdict"].outcome == REFUSED


def test_a_refusal_in_the_text_reads_as_no_answer():
    """Providers do not always flag it; the text alone has to be enough."""
    with patch("worker.services.translation.LLMClient") as client_cls:
        client_cls.return_value.call.return_value = _classified("[Translation omitted: explicit content.]")
        outcome = {}
        assert try_cloud_ai("openai", "key", "m1", "prompt", outcome=outcome) is None
        assert outcome["verdict"].outcome == REFUSED


def test_a_good_answer_is_returned_untouched():
    with patch("worker.services.translation.LLMClient") as client_cls:
        client_cls.return_value.call.return_value = _classified("Good morning!", finish_reason="stop")
        outcome = {}
        assert try_cloud_ai("openai", "key", "m1", "prompt", outcome=outcome) == "Good morning!"
        assert "verdict" not in outcome and outcome["call"].produced


def test_a_transient_failure_is_not_reported_as_a_refusal():
    """The caller must still be free to retry a timeout on the same model."""
    with patch("worker.services.translation.LLMClient") as client_cls:
        client_cls.return_value.call.return_value = CallOutcome(OPERATIONAL, cause="deadline", dispatched=True)
        outcome = {}
        assert try_cloud_ai("openai", "key", "m1", "prompt", outcome=outcome) is None
        assert "verdict" not in outcome and outcome["call"].cause == "deadline"


@patch("worker.services.translation.try_cloud_ai")
def test_a_refused_batch_reports_it_so_the_retry_pass_can_be_skipped(mock_cloud):
    regions = [{"id": "1", "text": "こんにちは"}]

    def refuse(*_args, **kwargs):
        if kwargs.get("outcome") is not None:
            kwargs["outcome"]["verdict"] = Verdict(REFUSED, "bracketed_meta_clause")
        return None

    mock_cloud.side_effect = refuse
    with patch("worker.config.TL_CONFIG") as tl:
        tl.provider = "openai"
        tl.resolve_key.return_value = "key"
        tl.llm_model = "m1"
        tl.llm_model_list = []
        outcome = {}
        assert translate_batch_llm(regions, last_outcome=outcome) is None
        assert outcome.get("refused") is True


def _refuse_only(*models):
    """Models in `models` decline; any other gives no answer at all, as a timeout would."""

    def call(_provider, _key, model, *_args, **kwargs):
        if model in models and kwargs.get("outcome") is not None:
            kwargs["outcome"]["verdict"] = Verdict(REFUSED, "provider_stop_reason")
        return None

    return call


@patch("worker.services.translation.try_cloud_ai")
def test_a_batch_every_model_refused_is_declined(mock_cloud):
    """Only then may the caller file the chunk as refused and skip re-queueing it."""
    mock_cloud.side_effect = _refuse_only("m1", "m2")
    with patch("worker.config.TL_CONFIG") as tl:
        tl.provider = "openai"
        tl.resolve_key.return_value = "key"
        tl.llm_model = "m1"
        tl.llm_model_list = ["m2"]
        outcome = {}
        assert translate_batch_llm([{"id": "1", "text": "こんにちは"}], llm_model="m1", last_outcome=outcome) is None
    assert outcome.get("refused") is True
    assert outcome.get("declined") is True


@patch("worker.services.translation.try_cloud_ai")
def test_a_refusal_then_a_timeout_is_not_declined(mock_cloud):
    """The pinned model refused, but the next one only failed to answer. A later attempt could
    reach it, so the job must stay re-queueable: refused (skip the retry pass), not declined."""
    mock_cloud.side_effect = _refuse_only("m1")
    with patch("worker.config.TL_CONFIG") as tl:
        tl.provider = "openai"
        tl.resolve_key.return_value = "key"
        tl.llm_model = "m1"
        tl.llm_model_list = ["m2"]
        outcome = {}
        assert translate_batch_llm([{"id": "1", "text": "こんにちは"}], llm_model="m1", last_outcome=outcome) is None
    assert outcome.get("refused") is True
    assert outcome.get("declined") is not True


@patch("worker.services.translation.try_cloud_ai")
def test_a_transient_batch_failure_is_not_reported_as_refused(mock_cloud):
    """Otherwise an ordinary provider blip would skip the retry pass that would have fixed it."""
    regions = [{"id": "1", "text": "こんにちは"}]
    mock_cloud.return_value = None
    with patch("worker.config.TL_CONFIG") as tl:
        tl.provider = "openai"
        tl.resolve_key.return_value = "key"
        tl.llm_model = "m1"
        tl.llm_model_list = []
        outcome = {}
        assert translate_batch_llm(regions, last_outcome=outcome) is None
        assert outcome.get("refused") is not True


@patch("worker.services.translation.try_cloud_ai")
def test_the_batch_walks_the_configured_model_list(mock_cloud):
    """TL_LLM_MODEL_LIST was parsed into ModelConfig and read only by OCR, so a deployment that
    listed three translation models used one."""
    regions = [{"id": "1", "text": "こんにちは"}]
    asked = []

    def record(provider, key, model, *_args, **kwargs):
        asked.append(model)
        return GOOD_BATCH if model == "m3" else None

    mock_cloud.side_effect = record
    with patch("worker.config.TL_CONFIG") as tl:
        tl.provider = "openai"
        tl.resolve_key.return_value = "key"
        tl.llm_model = "m1"
        tl.llm_model_list = ["m2", "m3"]
        res = translate_batch_llm(regions, llm_model="m1")
        assert res == GOOD_BATCH
    assert asked[:3] == ["m1", "m2", "m3"]


@patch("worker.services.translation.try_cloud_ai")
def test_the_model_list_is_not_walked_when_fallback_is_off(mock_cloud):
    regions = [{"id": "1", "text": "こんにちは"}]
    asked = []

    def record(provider, key, model, *_args, **kwargs):
        asked.append(model)
        return None

    mock_cloud.side_effect = record
    with patch("worker.config.TL_CONFIG") as tl:
        tl.provider = "openai"
        tl.resolve_key.return_value = "key"
        tl.llm_model = "m1"
        tl.llm_model_list = ["m2", "m3"]
        translate_batch_llm(regions, llm_model="m1", use_fallback_models=False)
    assert asked == ["m1"]


def test_refusal_outcomes_are_counted_per_model():
    reset_refusal_counts()
    record_refusal_outcome("openai", "m1", Verdict(REFUSED, "prose_decline"), stage="translate_batch")
    record_refusal_outcome("openai", "m1", Verdict(REFUSED, "prose_decline"), stage="translate_batch")
    record_refusal_outcome("openai", "m2", Verdict(REFUSED, "bracketed_meta_clause"), stage="translate_batch")
    counts = {(c["model"], c["reason"]): c["count"] for c in refusal_counts()}
    assert counts[("m1", "prose_decline")] == 2
    assert counts[("m2", "bracketed_meta_clause")] == 1
    reset_refusal_counts()
    assert refusal_counts() == []


def test_a_usable_answer_is_never_counted():
    reset_refusal_counts()
    record_refusal_outcome("openai", "m1", Verdict("ok"), stage="translate_batch")
    assert refusal_counts() == []


@patch("worker.services.translation.try_cloud_ai")
def test_the_final_fallback_is_not_asked_twice(mock_cloud):
    """With pinned `m1`, model list `[m2]` and TL_FALLBACK_MODEL `m2`, the rung loop asks m2 and
    the fallback used to ask it again -- the same prompt, billed twice, after it had declined."""
    regions = [{"id": "1", "text": "こんにちは"}]
    asked = []

    def record(provider, key, model, *_args, **kwargs):
        asked.append(model)
        return None

    mock_cloud.side_effect = record
    with (
        patch("worker.config.TL_CONFIG") as tl,
        patch("worker.config.TL_FALLBACK_MODEL", "m2"),
        patch("worker.services.translation.is_provider_auth_parked", return_value=False),
    ):
        tl.provider = "openai"
        tl.resolve_key.return_value = "key"
        tl.llm_model = "m1"
        tl.llm_model_list = ["m2"]
        translate_batch_llm(regions, llm_model="m1")
    assert asked == ["m1", "m2"]


@patch("worker.services.translation.try_cloud_ai")
def test_a_fallback_not_yet_tried_is_still_asked(mock_cloud):
    regions = [{"id": "1", "text": "こんにちは"}]
    asked = []

    def record(provider, key, model, *_args, **kwargs):
        asked.append(model)
        return None

    mock_cloud.side_effect = record
    with (
        patch("worker.config.TL_CONFIG") as tl,
        patch("worker.config.TL_FALLBACK_MODEL", "m3"),
        patch("worker.services.translation.is_provider_auth_parked", return_value=False),
    ):
        tl.provider = "openai"
        tl.resolve_key.return_value = "key"
        tl.llm_model = "m1"
        tl.llm_model_list = ["m2"]
        translate_batch_llm(regions, llm_model="m1")
    assert asked == ["m1", "m2", "m3"]
