"""A manual region redo walks the same refusal ladder as the page translation (refusal plan §1, §4).

Each case scripts what the primary P and the refusal alternate F answer, and asserts the requests
in order: model and context mode. Source texts are made-up filler.
"""

import json
from unittest.mock import MagicMock, patch

import pytest

from tests.redo_models import REFUSE, scripted_redo
from worker.handlers.redo import NO_ALTERNATE, process_region_redo
from worker.services.call_outcome import OPERATIONAL, CallOutcome
from worker.services.llm_client import LLMResponse

PAGE = {
    "id": "img-1",
    "storagePath": "originals/page1.png",
    "seriesMetadata": {"title": "Tests", "originalLanguage": "ja"},
    "ocrRegions": [
        {"id": "r1", "text": "あいうえお", "detectedLanguage": "ja", "bubbleReadingOrder": 1},
        {"id": "r2", "text": "かきくけこ", "detectedLanguage": "ja", "bubbleReadingOrder": 2},
    ],
}


def _job(**extra):
    return {
        "imageId": "img-1",
        "regionId": "r1",
        "redoType": "translation",
        "tlProvider": "openrouter",
        "tlModel": "P",
        "tlModelList": [],
        "tlRefusalFallbackModels": ["F", "G"],
        **extra,
    }


@pytest.fixture
def backend():
    with (
        patch("worker.handlers.redo.requests") as requests_mock,
        patch("worker.handlers.redo.download_image", return_value=b""),
    ):
        requests_mock.get.return_value = MagicMock(status_code=200, json=MagicMock(return_value=PAGE))
        requests_mock.post.return_value = MagicMock(status_code=200)
        yield requests_mock


def _callback(backend):
    backend.post.assert_called_once()
    return backend.post.call_args.kwargs["json"]


def test_default_redo_takes_the_decline_path(backend):
    """Primary with context, its decline to the first alternate with context, then that alternate
    bare. Never G: the list sets preference, and one alternate is used per region."""
    plan = {("P", "full"): REFUSE, ("F", "full"): REFUSE, ("F", "bare"): "Filler line."}
    with scripted_redo(plan) as models:
        process_region_redo(_job())
    assert models.asked == [("P", "full"), ("F", "full"), ("F", "bare")]
    payload = _callback(backend)
    assert payload["translatedText"] == "Filler line."
    assert payload["modelIdentifier"] == "openrouter/F"
    assert payload["contextMode"] == "bare"
    assert payload["recovery"]["recoveries"]["same_alternate_bare"] == 1


def _priced(text, cost, *, refuse=False):
    """A plan value: a 200 carrying a real LLMResponse with ``cost``."""

    def answer(outcome):
        item = {"id": "r1", "translation": "", "refused": True} if refuse else {"id": "r1", "translation": text}
        outcome["call"] = CallOutcome(
            "produced", model="", dispatched=True, response=LLMResponse(content="", cost=cost)
        )
        return json.dumps({"translations": [item]})

    return answer


def test_a_redo_reports_what_its_recovery_cost(backend):
    plan = {
        ("P", "full"): _priced("", 0.002, refuse=True),
        ("F", "full"): _priced("Filler line.", 0.0005),
    }
    with scripted_redo(plan) as models:
        process_region_redo(_job())
    assert models.asked == [("P", "full"), ("F", "full")]
    recovery = _callback(backend)["recovery"]
    assert recovery["spendByStage"]["initial"]["usd"] == 0.002
    assert recovery["recoverySpendUsd"] == 0.0005
    assert recovery["recoveryUnpricedCalls"] == 0


def test_default_redo_sends_page_context(backend):
    with scripted_redo({("P", "full"): "Filler line."}) as models:
        process_region_redo(_job())
    (_, _, context) = models.calls[0]
    assert "Series Title: Tests" in context
    assert "かきくけこ" in context  # the sibling line, not the region itself
    assert _callback(backend)["contextMode"] == "full"


def test_decline_with_no_alternate_falls_to_the_primary_bare(backend):
    with scripted_redo({("P", "full"): REFUSE, ("P", "bare"): "Filler line."}) as models:
        process_region_redo(_job(tlRefusalFallbackModels=[]))
    assert models.asked == [("P", "full"), ("P", "bare")]
    assert _callback(backend)["translatedText"] == "Filler line."


def test_a_timeout_is_not_a_decline(backend):
    """No content decision was made, so no alternate is asked."""
    with scripted_redo({}) as models:
        process_region_redo(_job())
    assert models.asked == [("P", "full")]
    assert _callback(backend)["failureReason"] == "unavailable"


def test_start_at_fallback_skips_the_primary(backend):
    plan = {("F", "full"): REFUSE, ("F", "bare"): REFUSE}
    with scripted_redo(plan, reason="alternate's reason") as models:
        process_region_redo(_job(startAtFallback=True))
    assert models.asked == [("F", "full"), ("F", "bare")]
    payload = _callback(backend)
    assert payload["translationFailed"] is True
    assert payload["failureReason"] == "refused"
    assert payload["refusalDetail"] == "alternate's reason"


def test_start_at_fallback_skips_an_alternate_equal_to_the_primary(backend):
    with scripted_redo({("G", "full"): "Filler line."}) as models:
        process_region_redo(_job(startAtFallback=True, tlRefusalFallbackModels=["P", "G"]))
    assert models.asked == [("G", "full")]
    assert _callback(backend)["modelIdentifier"] == "openrouter/G"


@pytest.mark.parametrize(
    "extra",
    [
        {"tlRefusalFallbackModels": []},
        {"tlRefusalFallbackModels": ["P"]},
        {"useFallbackModels": False},
    ],
    ids=["empty-list", "only-the-primary", "fallbacks-off"],
)
def test_another_model_with_none_eligible_asks_nobody(backend, extra):
    """The primary is never quietly asked in the alternate's place."""
    with scripted_redo({}) as models:
        process_region_redo(_job(startAtFallback=True, **extra))
    assert models.asked == []
    payload = _callback(backend)
    assert payload["translationFailed"] is True
    assert payload["failureReason"] == NO_ALTERNATE
    assert "translatedText" not in payload
    assert "recovery" not in payload


def test_bare_on_the_alternate_is_one_request(backend):
    with scripted_redo({("F", "bare"): REFUSE}) as models:
        process_region_redo(_job(startAtFallback=True, bareContext=True))
    assert models.asked == [("F", "bare")]
    assert _callback(backend)["failureReason"] == "refused"


def test_a_parked_provider_has_no_eligible_alternate(backend):
    parked = patch("worker.services.translation_recovery.is_provider_auth_parked", return_value=True)
    with scripted_redo({}) as models, parked:
        process_region_redo(_job(startAtFallback=True))
    assert models.asked == []
    assert _callback(backend)["failureReason"] == NO_ALTERNATE


def _key_rejected(model):
    def reply(outcome):
        outcome["call"] = CallOutcome(OPERATIONAL, cause="auth_rejected", model=model, dispatched=True)

    return reply


@pytest.fixture
def failover_target():
    """The configured cross-provider failover: provider Q, model X."""
    with patch("worker.handlers.redo.resolve_fallback_target", return_value=("Q", "key", "X")) as resolve:
        yield resolve


@pytest.mark.parametrize("extra", [{}, {"bareContext": True}])
def test_a_rejected_key_fails_over_to_the_authorized_provider(backend, failover_target, extra):
    plan = {("P", "full"): _key_rejected("P"), ("P", "bare"): _key_rejected("P"), ("X", "full"): "Filler line."}
    with scripted_redo(plan) as models:
        process_region_redo(_job(**extra))
    assert models.asked[-1] == ("X", "full")
    assert models.providers[-1] == "Q"
    assert _callback(backend)["translatedText"] == "Filler line."


def test_another_model_redo_does_not_cross_providers(backend, failover_target):
    with scripted_redo({("F", "full"): _key_rejected("F")}) as models:
        process_region_redo(_job(startAtFallback=True))
    assert models.asked == [("F", "full")]
    assert _callback(backend)["failureReason"] == "unavailable"


def test_no_failover_with_fallbacks_off(backend, failover_target):
    with scripted_redo({("P", "full"): _key_rejected("P")}) as models:
        process_region_redo(_job(useFallbackModels=False))
    assert models.asked == [("P", "full")]
    assert _callback(backend)["failureReason"] == "unavailable"


@pytest.fixture
def retired(monkeypatch):
    from worker.services import retired_models

    redis = MagicMock()
    monkeypatch.setattr("worker.config.redis_client", redis)

    def publish(value):
        redis.get.return_value = json.dumps(value)
        retired_models.reset_cache()

    yield publish
    retired_models.reset_cache()


def test_a_retired_primary_hands_its_place_to_the_first_live_fallback(backend, retired):
    """Model sync: the primary 404s once retired, so the redo starts on the fallback list."""
    retired({"openrouter": {"P": {"missingSince": "2026-12-15T00:00:00Z"}, "F": {}}})
    plan = {("M", "full"): REFUSE, ("G", "full"): "Filler line."}
    with scripted_redo(plan) as models:
        process_region_redo(_job(tlModelList=["M"]))
    # F is retired too, so the decline goes to G.
    assert models.asked == [("M", "full"), ("G", "full")]
    assert _callback(backend)["modelIdentifier"] == "openrouter/G"


def test_a_redo_that_names_its_model_still_asks_it(backend, retired):
    retired({"openrouter": {"P": {}}})
    with scripted_redo({("P", "bare"): "Filler line."}) as models:
        process_region_redo(_job(tlModelList=["M"], bareContext=True))
    assert models.asked == [("P", "bare")]
