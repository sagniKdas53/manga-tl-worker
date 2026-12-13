"""Provider pins: a BYOK model goes only to its pinned OpenRouter host (worker #137).

No real HTTP: every call is a mocked requests.post.
"""

import copy
import json
import logging
from types import SimpleNamespace
from unittest.mock import MagicMock, patch

import pytest

from tests.test_llm_client import no_retry_sleep  # noqa: F401  (the retry-ladder fixture)
from worker.services import catalog_refresh, provider_pins
from worker.services.llm_client import LLMClient
from worker.services.provider_pins import pin_for, provider_preferences, served_by_pin

GEMINI = "google/gemini-3.8-flash"
PINS = {GEMINI: "google-ai-studio", "minimax/minimax-m3": "minimax"}
SCHEMA = {"type": "object", "properties": {"a": {"type": "string"}}}
HOST_FILTERS = {"quantizations", "ignore"}


@pytest.fixture(autouse=True)
def pins(monkeypatch):
    monkeypatch.setenv(provider_pins.PINS_ENV, json.dumps(PINS))
    provider_pins._warned.clear()
    yield


def _ok(provider="Google AI Studio", content="ok"):
    good = MagicMock(status_code=200)
    good.json.return_value = {
        "id": "gen-1",
        "provider": provider,
        "choices": [{"message": {"content": content}, "finish_reason": "stop"}],
        "usage": {"prompt_tokens": 10, "completion_tokens": 2, "cost": 0.0001},
    }
    return good


def _status(code, body='{"error":{"message":"nope"}}'):
    bad = MagicMock(status_code=code, text=body, headers={})
    bad.json.return_value = json.loads(body)
    return bad


# --- provider_preferences -------------------------------------------------------------------


@pytest.mark.parametrize(
    ("strategy", "order"),
    [
        ("lowest-cost", ["google-ai-studio/flex", "google-ai-studio"]),
        ("highest-throughput", ["google-ai-studio/priority", "google-ai-studio"]),
        (None, None),
    ],
)
def test_a_pinned_model_goes_only_to_its_pin_on_the_strategys_tier(strategy, order):
    expected = {"only": ["google-ai-studio"], "allow_fallbacks": False}
    if order:
        expected["order"] = order
    assert provider_preferences(GEMINI, strategy, has_schema=False) == expected


def test_a_pin_that_names_a_tier_keeps_it(monkeypatch):
    monkeypatch.setenv(provider_pins.PINS_ENV, json.dumps({GEMINI: "google-ai-studio/flex"}))
    assert provider_preferences(GEMINI, "highest-throughput", has_schema=False) == {
        "only": ["google-ai-studio/flex"],
        "allow_fallbacks": False,
    }


def test_providers_without_tiers_get_no_order():
    assert "order" not in provider_preferences("minimax/minimax-m3", "lowest-cost", has_schema=False)


@pytest.mark.parametrize("strategy", ["lowest-cost", "highest-throughput", None])
def test_sort_and_host_filters_never_travel_with_a_pin(strategy):
    for has_schema in (True, False):
        provider = provider_preferences(GEMINI, strategy, has_schema=has_schema)
        assert "sort" not in provider
        assert not HOST_FILTERS & set(provider)
        assert provider["allow_fallbacks"] is False


def test_a_pinned_schema_call_still_requires_every_parameter():
    provider = provider_preferences(GEMINI, None, has_schema=True)
    assert provider == {"only": ["google-ai-studio"], "allow_fallbacks": False, "require_parameters": True}
    relaxed = provider_preferences(GEMINI, "lowest-cost", has_schema=True, relaxed={"require_parameters"})
    assert "require_parameters" not in relaxed and relaxed["only"] == ["google-ai-studio"]


def test_an_unpinned_model_keeps_routing_strategy_unchanged():
    assert provider_preferences("z-ai/glm-5.3-flash", "lowest-cost", has_schema=False) == {
        "allow_fallbacks": True,
        "sort": "price",
        "quantizations": ["fp8", "mxfp8", "fp16", "bf16", "fp32", "unknown"],
        "ignore": ["relace", "open-inference", "wafer"],
    }
    throughput = provider_preferences("z-ai/glm-5.3-flash", "highest-throughput", has_schema=False)
    assert throughput["sort"] == "throughput" and "only" not in throughput
    assert "sort" not in provider_preferences("z-ai/glm-5.3-flash", None, has_schema=False)


@pytest.mark.parametrize(
    "model",
    [
        "google/gemini-3.8-flash-lite",  # a longer ID that starts with a pinned one
        "google/gemini-3.8",  # a prefix of a pinned one
        "google/",
        "google/gemini-3.8-flash:free",
        "GOOGLE/GEMINI-3.8-FLASH",  # OpenRouter IDs are lower case; no case folding
        "",
    ],
)
def test_pins_match_exact_ids_only(model):
    assert pin_for(model) is None
    assert "only" not in provider_preferences(model, "lowest-cost", has_schema=False)


def test_surrounding_whitespace_is_ignored():
    assert pin_for(f" {GEMINI} ") == "google-ai-studio"


def test_free_models_are_never_pinned(monkeypatch):
    monkeypatch.setenv(provider_pins.PINS_ENV, json.dumps({"google/gemma-4-31b-it:free": "google-ai-studio"}))
    assert pin_for("google/gemma-4-31b-it:free") is None


def test_pins_come_from_providers_json_when_the_env_is_unset(monkeypatch):
    monkeypatch.delenv(provider_pins.PINS_ENV)
    loader = SimpleNamespace(raw_data={"providers": {"openrouter": {"providerPins": {GEMINI: "google-ai-studio"}}}})
    monkeypatch.setattr(provider_pins, "get_config_loader", lambda: loader)
    assert pin_for(GEMINI) == "google-ai-studio"
    loader.raw_data = {"providers": {"openrouter": {}}}
    assert pin_for(GEMINI) is None, "no providerPins key means no pins"


def test_a_broken_env_value_falls_back_to_providers_json(monkeypatch):
    monkeypatch.setenv(provider_pins.PINS_ENV, "{not json")
    loader = SimpleNamespace(raw_data={"providers": {"openrouter": {"providerPins": {GEMINI: "google-ai-studio"}}}})
    monkeypatch.setattr(provider_pins, "get_config_loader", lambda: loader)
    assert pin_for(GEMINI) == "google-ai-studio"


@pytest.mark.parametrize("value", ['["google/gemini-3.8-flash"]', '{"google/gemini-3.8-flash": 3}'])
def test_malformed_pins_are_skipped(monkeypatch, value):
    monkeypatch.setenv(provider_pins.PINS_ENV, value)
    assert pin_for(GEMINI) is None


@pytest.mark.parametrize(
    ("pin", "reported", "expected"),
    [
        ("google-ai-studio", "Google AI Studio", True),
        ("google-ai-studio/flex", "Google AI Studio", True),
        ("google-ai-studio", "Google", False),  # Vertex reports itself as "Google"
        ("google-ai-studio", "", True),  # nothing reported, nothing to compare
        ("minimax", "MiniMax", True),
        ("google-vertex", "Google", True),  # a Vertex pin served by Vertex is a match
        ("google-vertex/us-east5", "Google", True),
        ("google-vertex", "Google AI Studio", False),
    ],
)
def test_served_by_pin_compares_the_reported_host_to_the_slug(pin, reported, expected):
    assert served_by_pin(pin, reported) is expected


# --- LLMClient ------------------------------------------------------------------------------


def _sent(mock_post, client, responses=None, **kwargs):
    sent = []
    queue = list(responses or [])

    def record(*_args, **kw):
        sent.append(copy.deepcopy(kw["json"]))
        return queue.pop(0) if queue else _ok()

    mock_post.side_effect = record
    outcome = client.call([{"role": "user", "content": "Hi"}], **kwargs)
    return sent, outcome


@patch("worker.services.llm_client.requests.post")
def test_the_client_sends_the_pin_and_leaves_the_model_id_alone(mock_post):
    client = LLMClient(provider="openrouter", api_key="k", model=GEMINI, routing_strategy="lowest-cost")
    sent, _ = _sent(mock_post, client)
    assert sent[0]["model"] == GEMINI, "no :floor/:nitro suffix on a pinned model"
    assert sent[0]["provider"] == {
        "only": ["google-ai-studio"],
        "allow_fallbacks": False,
        "order": ["google-ai-studio/flex", "google-ai-studio"],
    }


@patch("worker.services.llm_client.requests.post")
def test_pins_apply_only_to_openrouter(mock_post):
    client = LLMClient(provider="nvidia", api_key="k", model=GEMINI)
    sent, _ = _sent(mock_post, client)
    assert "provider" not in sent[0]


@patch("worker.services.llm_client.requests.post")
def test_a_pinned_call_served_elsewhere_is_a_warning(mock_post, caplog):
    caplog.set_level(logging.INFO, logger="worker")
    client = LLMClient(provider="openrouter", api_key="k", model=GEMINI)
    _sent(mock_post, client, [_ok(provider="Google")])
    warnings = [r.getMessage() for r in caplog.records if r.levelno == logging.WARNING]
    assert any("served by 'Google', not its pin 'google-ai-studio'" in w for w in warnings)


@patch("worker.services.llm_client.requests.post")
def test_a_pinned_call_served_by_its_pin_is_not_a_warning(mock_post, caplog):
    caplog.set_level(logging.INFO, logger="worker")
    client = LLMClient(provider="openrouter", api_key="k", model=GEMINI)
    _sent(mock_post, client, [_ok(provider="Google AI Studio")])
    assert not [r for r in caplog.records if r.levelno >= logging.WARNING and "pin" in r.getMessage()]
    assert any("(pinned to google-ai-studio)" in r.getMessage() for r in caplog.records)


@patch("worker.services.llm_client.requests.post")
def test_a_failed_pinned_call_names_the_pin(mock_post, caplog, no_retry_sleep):  # noqa: F811
    caplog.set_level(logging.INFO, logger="worker")
    client = LLMClient(provider="openrouter", api_key="k", model=GEMINI)
    sent, outcome = _sent(mock_post, client, [_status(402)])
    assert len(sent) == 1 and not outcome.produced
    errors = [r.getMessage() for r in caplog.records if r.levelno == logging.ERROR]
    assert any(
        "BYOK pin failed: model=google/gemini-3.8-flash provider=google-ai-studio status=402" in e for e in errors
    )
    assert not any("nope" in e for e in errors), "the body stays at debug"


# --- the app-level fallback chain -------------------------------------------------------------


@patch("worker.services.llm_client.requests.post")
def test_a_failed_pin_falls_back_to_an_unpinned_model_with_its_own_routing(mock_post, monkeypatch, no_retry_sleep):  # noqa: F811
    from worker.config import TL_CONFIG
    from worker.services.translation import translate_text

    monkeypatch.setattr(TL_CONFIG, "provider", "openrouter")
    monkeypatch.setattr(TL_CONFIG, "llm_model", "z-ai/glm-5.3-flash")
    monkeypatch.setattr(TL_CONFIG, "resolve_key", lambda provider=None: "k")

    sent = []
    responses = [_status(402), _ok(provider="Z.AI", content="Hello there")]

    def record(*_args, **kw):
        sent.append(copy.deepcopy(kw["json"]))
        return responses.pop(0)

    mock_post.side_effect = record
    result = translate_text("こんにちは", provider="openrouter", model=GEMINI, use_fallback_models=True)

    assert result == "Hello there"
    assert [p["model"] for p in sent] == [GEMINI, "z-ai/glm-5.3-flash"]
    assert sent[0]["provider"] == {"only": ["google-ai-studio"], "allow_fallbacks": False}
    # The fallback model is unpinned, so OpenRouter routes it as before: no `only`, host filters on.
    assert "only" not in sent[1]["provider"] and set(sent[1]["provider"]) >= HOST_FILTERS


@patch("worker.services.llm_client.requests.post")
def test_with_fallback_off_a_failed_pin_stops_there(mock_post, monkeypatch, no_retry_sleep):  # noqa: F811
    from worker.config import TL_CONFIG
    from worker.services.translation import translate_text

    monkeypatch.setattr(TL_CONFIG, "provider", "openrouter")
    monkeypatch.setattr(TL_CONFIG, "llm_model", "z-ai/glm-5.3-flash")
    monkeypatch.setattr(TL_CONFIG, "resolve_key", lambda provider=None: "k")
    mock_post.return_value = _status(402)

    assert translate_text("こんにちは", provider="openrouter", model=GEMINI, use_fallback_models=False) is None
    assert mock_post.call_count == 1


# --- catalog refresh --------------------------------------------------------------------------


def test_catalog_refresh_reports_pins_that_match_nothing(caplog):
    caplog.set_level(logging.INFO, logger="worker")
    assert catalog_refresh.missing_pins([{"id": GEMINI}]) == ["minimax/minimax-m3"]
    assert any(
        "pinned model minimax/minimax-m3 is not in OpenRouter's catalog" in r.getMessage() for r in caplog.records
    )
