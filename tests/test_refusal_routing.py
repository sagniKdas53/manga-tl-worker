"""A refusal must move to a different model, not be re-asked on the one that refused.

Which model is asked next is the refusal ladder's job (tests/test_refusal_ladder.py); these tests
cover what a single call reports to it.

The cost this guards: `try_cloud_ai` returned the model's content, and a refusal arrives as a
200 with content, so it was truthy. `translate_batch_llm` returned it as a good answer, the
handler's retry pass asked the same model again, and the per-region fallback asked a third time.
A `ContentRefusedError` was worse -- recorded as "unavailable", which bought three RQ attempts.
"""

from unittest.mock import patch

import pytest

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


def _tl(model_list=("m2", "m3")):
    tl = patch("worker.config.TL_CONFIG").start()
    tl.provider = "openai"
    tl.resolve_key.return_value = "key"
    tl.llm_model = "m1"
    tl.llm_model_list = list(model_list)
    return tl


@patch("worker.services.translation.try_cloud_ai")
def test_a_refused_batch_reports_its_verdict_to_the_ladder(mock_cloud):
    """The batch call reports the decline; the ladder, not this call, decides who is asked next."""
    regions = [{"id": "1", "text": "こんにちは"}]

    def refuse(*_args, **kwargs):
        if kwargs.get("outcome") is not None:
            kwargs["outcome"]["verdict"] = Verdict(REFUSED, "bracketed_meta_clause")
        return None

    mock_cloud.side_effect = refuse
    try:
        _tl()
        outcome = {}
        assert translate_batch_llm(regions, last_outcome=outcome) is None
        assert outcome["verdict"].outcome == REFUSED
        assert "answeredBy" not in outcome
    finally:
        patch.stopall()


@patch("worker.services.translation.try_cloud_ai")
def test_a_transient_batch_failure_is_not_reported_as_refused(mock_cloud):
    """Otherwise an ordinary provider blip would be filed as a content decision."""
    regions = [{"id": "1", "text": "こんにちは"}]
    mock_cloud.return_value = None
    try:
        _tl(())
        outcome = {}
        assert translate_batch_llm(regions, last_outcome=outcome) is None
        assert "verdict" not in outcome
    finally:
        patch.stopall()


@pytest.mark.parametrize("use_fallback", [True, False])
@patch("worker.services.translation.try_cloud_ai")
def test_a_batch_call_asks_exactly_one_model(mock_cloud, use_fallback):
    """The old rung walk sent a declined or timed-out chunk, with full context, to every ordinary
    model in turn. Now one call is one request to the model it names, whatever the model list."""
    mock_cloud.return_value = None
    try:
        _tl()
        translate_batch_llm([{"id": "1", "text": "こんにちは"}], llm_model="m1", use_fallback_models=use_fallback)
    finally:
        patch.stopall()
    assert [c.args[2] for c in mock_cloud.call_args_list] == ["m1"]


@patch("worker.services.translation.try_cloud_ai", return_value=GOOD_BATCH)
def test_an_answer_names_the_model_that_gave_it(_mock_cloud):
    try:
        _tl()
        outcome = {}
        res = translate_batch_llm(
            [{"id": "1", "text": "こんにちは"}], provider="openai", llm_model="m2", last_outcome=outcome
        )
    finally:
        patch.stopall()
    assert res == GOOD_BATCH
    assert outcome["answeredBy"] == ("openai", "m2")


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
