"""AUDIT-W11 — a chapter pinned to a dead provider must have an escape hatch.

Fallback deliberately does not cross provider boundaries: a chapter pinned to a provider
presumably wants that provider. The exception is a pinned provider whose API key has been
rejected. It is parked in PROVIDER_AUTH_FAILURES and short-circuits every later call, so
refusing to cross means failing 100% of the chapter's translations instead of degrading to a
provider that works. On the 2026-08-02 run one invalid `neurometric` key produced 401 x 323 and
failed 11 of 50 translation jobs, every traceback carrying "No fallback applied".
"""

import time

import pytest

import worker.services.llm_client as llm_client
from worker.services.llm_client import AUTH_FAILURE_COOLDOWN_SECONDS, is_provider_auth_parked
from worker.services.translation import resolve_fallback_target


@pytest.fixture(autouse=True)
def clear_parked():
    llm_client.PROVIDER_AUTH_FAILURES.clear()
    yield
    llm_client.PROVIDER_AUTH_FAILURES.clear()


@pytest.fixture
def global_openrouter(monkeypatch):
    from worker.config import TL_CONFIG

    monkeypatch.setattr(TL_CONFIG, "provider", "openrouter")
    monkeypatch.setattr(TL_CONFIG, "llm_model", "openai/gpt-5.6-luna")
    monkeypatch.setattr(TL_CONFIG, "resolve_key", lambda provider=None: "global-key")
    return TL_CONFIG


def park(provider):
    llm_client.PROVIDER_AUTH_FAILURES[provider] = time.time() + AUTH_FAILURE_COOLDOWN_SECONDS


def test_is_parked_tracks_the_cooldown_window():
    assert not is_provider_auth_parked("neurometric")
    park("neurometric")
    assert is_provider_auth_parked("neurometric")
    assert is_provider_auth_parked("NeuroMetric"), "provider names are compared case-insensitively"
    assert not is_provider_auth_parked(None)

    llm_client.PROVIDER_AUTH_FAILURES["neurometric"] = time.time() - 1
    assert not is_provider_auth_parked("neurometric"), "an elapsed cooldown must release"


def test_does_not_cross_providers_while_the_pinned_one_still_answers(global_openrouter):
    # The pin is honoured: nothing is wrong with 'neurometric' beyond this one model failing.
    assert resolve_fallback_target("neurometric", "some-model", "pinned-key", True) is None


def test_crosses_to_the_global_provider_once_the_pinned_one_is_parked(global_openrouter):
    park("neurometric")

    target = resolve_fallback_target("neurometric", "some-model", "pinned-key", True)

    assert target == ("openrouter", "global-key", "openai/gpt-5.6-luna")


def test_swaps_model_within_the_pinned_provider_when_it_is_the_global_one(global_openrouter):
    target = resolve_fallback_target("openrouter", "some-other-model", "pinned-key", True)

    assert target == ("openrouter", "pinned-key", "openai/gpt-5.6-luna")


def test_no_fallback_when_the_pinned_model_is_already_the_global_default(global_openrouter, monkeypatch):
    import worker.config

    # Without TL_FALLBACK_MODEL, whatever the environment running the tests sets (CodeRabbit on #57).
    monkeypatch.setattr(worker.config, "TL_FALLBACK_MODEL", "")
    assert resolve_fallback_target("openrouter", "openai/gpt-5.6-luna", "k", True) is None


def test_respects_use_fallback_models_even_when_parked(global_openrouter):
    park("neurometric")

    assert resolve_fallback_target("neurometric", "some-model", "pinned-key", False) is None


def test_no_crossing_when_the_global_provider_has_no_usable_key(monkeypatch):
    from worker.config import TL_CONFIG

    monkeypatch.setattr(TL_CONFIG, "provider", "openrouter")
    monkeypatch.setattr(TL_CONFIG, "llm_model", "openai/gpt-5.6-luna")
    monkeypatch.setattr(TL_CONFIG, "resolve_key", lambda provider=None: "")
    park("neurometric")

    assert resolve_fallback_target("neurometric", "some-model", "pinned-key", True) is None


def test_no_fallback_without_a_configured_global_default(monkeypatch):
    from worker.config import TL_CONFIG

    monkeypatch.setattr(TL_CONFIG, "provider", "openrouter")
    monkeypatch.setattr(TL_CONFIG, "llm_model", "")
    park("neurometric")

    assert resolve_fallback_target("neurometric", "some-model", "pinned-key", True) is None


def test_the_global_default_falls_back_to_tl_fallback_model(global_openrouter, monkeypatch):
    # With GLM 5.3 Flash as the default (2026-10-06), a job on the default model had no second
    # model at all; TL_FALLBACK_MODEL gives it one, on the same provider.
    import worker.config

    monkeypatch.setattr(worker.config, "TL_FALLBACK_MODEL", "xiaomi/mimo-v2.6-flash")
    target = resolve_fallback_target("openrouter", "openai/gpt-5.6-luna", "k", True)

    assert target == ("openrouter", "k", "xiaomi/mimo-v2.6-flash")


def test_tl_fallback_model_equal_to_the_failed_model_gives_no_fallback(global_openrouter, monkeypatch):
    import worker.config

    monkeypatch.setattr(worker.config, "TL_FALLBACK_MODEL", "openai/gpt-5.6-luna")
    assert resolve_fallback_target("openrouter", "openai/gpt-5.6-luna", "k", True) is None


@pytest.fixture
def global_gemini(monkeypatch):
    from worker.config import TL_CONFIG

    monkeypatch.setattr(TL_CONFIG, "provider", "gemini")
    monkeypatch.setattr(TL_CONFIG, "llm_model", "gemini-direct")
    monkeypatch.setattr(TL_CONFIG, "resolve_key", lambda provider=None: "global-key")
    return TL_CONFIG


def test_a_parked_byok_pin_lets_its_model_cross_providers(monkeypatch, global_gemini):
    from worker.services import provider_pins

    monkeypatch.setenv(provider_pins.PINS_ENV, '{"google/pinned": "google-ai-studio"}')
    park("openrouter|pin:google-ai-studio")

    target = resolve_fallback_target("openrouter", "google/pinned", "or-key", True)

    assert target == ("gemini", "global-key", "gemini-direct")
    # Another OpenRouter model is not behind that pin, so its key is still answering.
    assert resolve_fallback_target("openrouter", "z-ai/unpinned", "or-key", True) is None
