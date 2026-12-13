"""Per-model OpenRouter cooldowns, pin-scoped key parks and BYOK cost (worker #138).

No real HTTP: every call is a mocked requests.post.
"""

import json
import logging
from unittest.mock import MagicMock, patch

import pytest

from tests.test_llm_client import no_retry_sleep  # noqa: F401  (the retry-ladder fixture)
from worker.services import llm_client, provider_pins
from worker.services.llm_client import LLMClient, is_cooling_down, is_provider_auth_parked

GEMINI = "google/gemini-3.8-flash"
OTHER_GEMINI = "google/gemini-4-argon"
HI = [{"role": "user", "content": "Hi"}]


@pytest.fixture(autouse=True)
def pins(monkeypatch, no_retry_sleep):  # noqa: F811
    monkeypatch.setenv(
        provider_pins.PINS_ENV, json.dumps({GEMINI: "google-ai-studio", OTHER_GEMINI: "google-ai-studio"})
    )
    yield
    llm_client.PROVIDER_COOLDOWNS.clear()
    llm_client.PROVIDER_CONSECUTIVE_429S.clear()
    llm_client.PROVIDER_AUTH_FAILURES.clear()


def _ok(usage=None, provider="Google AI Studio"):
    good = MagicMock(status_code=200)
    good.json.return_value = {
        "id": "gen-1",
        "provider": provider,
        "choices": [{"message": {"content": "ok"}, "finish_reason": "stop"}],
        "usage": usage if usage is not None else {"prompt_tokens": 10, "completion_tokens": 2, "cost": 0.0001},
    }
    return good


def _status(code):
    bad = MagicMock(status_code=code, text='{"error":{"message":"nope"}}', headers={})
    return bad


@patch("worker.services.llm_client.requests.post")
def test_one_openrouter_models_429_does_not_pause_another(mock_post):
    mock_post.return_value = _status(429)
    assert not LLMClient(provider="openrouter", api_key="k", model="z-ai/glm-5.3-flash").call(HI).produced
    assert is_cooling_down("openrouter", "z-ai/glm-5.3-flash")
    assert not is_cooling_down("openrouter", "deepseek/deepseek-v4-flash")

    mock_post.reset_mock()
    mock_post.return_value = _ok()
    assert LLMClient(provider="openrouter", api_key="k", model="deepseek/deepseek-v4-flash").call(HI).produced
    assert mock_post.call_count == 1


@patch("worker.services.llm_client.requests.post")
def test_a_direct_providers_429_still_pauses_the_whole_provider(mock_post):
    mock_post.return_value = _status(429)
    LLMClient(provider="nvidia", api_key="k", model="a").call(HI)
    mock_post.reset_mock()

    outcome = LLMClient(provider="nvidia", api_key="k", model="b").call(HI)
    assert outcome.cause == "cooldown" and not outcome.dispatched
    assert mock_post.call_count == 0


@patch("worker.services.llm_client.requests.post")
def test_a_pinned_429_keeps_the_same_retry_ladder(mock_post):
    # A pinned failure behaves like any other: the ladder has no model fallback for a 429.
    mock_post.return_value = _status(429)
    outcome = LLMClient(provider="openrouter", api_key="k", model=GEMINI).call(HI)

    assert mock_post.call_count == 3
    assert outcome.cause == "rate_limited" and outcome.status_code == 429
    assert is_cooling_down("openrouter", GEMINI)
    assert not is_cooling_down("openrouter", "z-ai/glm-5.3-flash"), "only the pinned model waits"


@patch("worker.services.llm_client.requests.post")
def test_an_unpinned_429_keeps_its_retry_ladder(mock_post):
    mock_post.return_value = _status(429)
    LLMClient(provider="openrouter", api_key="k", model="z-ai/glm-5.3-flash").call(HI)
    assert mock_post.call_count == 3


@patch("worker.services.llm_client.requests.post")
def test_a_rejected_byok_key_parks_the_pin_not_openrouter(mock_post):
    mock_post.return_value = _status(401)
    assert LLMClient(provider="openrouter", api_key="k", model=GEMINI).call(HI).cause == "auth_rejected"
    assert not is_provider_auth_parked("openrouter"), "unpinned models and the fallback keep running"

    mock_post.reset_mock()
    parked = LLMClient(provider="openrouter", api_key="k", model=OTHER_GEMINI).call(HI)
    assert parked.cause == "auth_parked" and mock_post.call_count == 0, "same pin, same key"

    mock_post.return_value = _ok(provider="Z.AI")
    assert LLMClient(provider="openrouter", api_key="k", model="z-ai/glm-5.3-flash").call(HI).produced


@patch("worker.services.llm_client.requests.post")
def test_an_unpinned_rejection_still_parks_all_of_openrouter(mock_post):
    mock_post.return_value = _status(401)
    LLMClient(provider="openrouter", api_key="k", model="z-ai/glm-5.3-flash").call(HI)
    assert is_provider_auth_parked("openrouter")
    mock_post.reset_mock()
    assert LLMClient(provider="openrouter", api_key="k", model=GEMINI).call(HI).cause == "auth_parked"
    assert mock_post.call_count == 0


def test_qa_reads_the_models_cooldown():
    import time

    from worker.handlers import qa

    llm_client.PROVIDER_COOLDOWNS["openrouter|m/vlm"] = time.time() + 60
    assert qa._rate_limited_now("openrouter", "m/vlm")
    assert not qa._rate_limited_now("openrouter", "m/other")


# --- BYOK cost --------------------------------------------------------------------------------


def _byok_usage(fee, upstream):
    return {
        "prompt_tokens": 1000,
        "completion_tokens": 100,
        "cost": fee,
        "is_byok": True,
        "cost_details": {"upstream_inference_cost": upstream},
    }


@patch("worker.services.llm_client.requests.post")
def test_a_byok_calls_cost_includes_what_the_key_was_billed(mock_post, caplog):
    caplog.set_level(logging.INFO, logger="worker")
    mock_post.return_value = _ok(_byok_usage(0.0005, 0.01))
    response = LLMClient(provider="openrouter", api_key="k", model=GEMINI).call(HI).response

    assert response.cost == pytest.approx(0.0105)
    assert response.cost_source == "authoritative"
    messages = [r.getMessage() for r in caplog.records]
    assert any("BYOK: $0.01000 billed to your Google AI Studio key + $0.00050 OpenRouter fee" in m for m in messages)
    assert any(
        "LLM call: model=google/gemini-3.8-flash served_by=Google AI Studio pin=google-ai-studio byok=yes "
        "tokens=1000/100 cost=$0.01050" in m
        for m in messages
    )


@patch("worker.services.llm_client.requests.post")
def test_a_byok_call_inside_the_free_allowance_is_not_free(mock_post):
    mock_post.return_value = _ok(_byok_usage(0, 0.01))
    response = LLMClient(provider="openrouter", api_key="k", model=GEMINI).call(HI).response
    assert response.cost == pytest.approx(0.01)


@patch("worker.services.llm_client.requests.post")
def test_a_non_byok_call_keeps_openrouters_cost(mock_post, caplog):
    caplog.set_level(logging.INFO, logger="worker")
    usage = {"prompt_tokens": 10, "completion_tokens": 2, "cost": 0.002, "is_byok": False, "cost_details": {}}
    mock_post.return_value = _ok(usage, provider="Z.AI")
    response = LLMClient(provider="openrouter", api_key="k", model="z-ai/glm-5.3-flash").call(HI).response

    assert response.cost == pytest.approx(0.002)
    assert not any("BYOK:" in r.getMessage() for r in caplog.records)
    assert any("pin=- byok=no" in r.getMessage() for r in caplog.records)
