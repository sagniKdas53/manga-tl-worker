"""Model sync: chains skip the models the provider has retired while another is left (worker #158)."""

import json
from unittest.mock import MagicMock

import pytest

from worker.services import retired_models
from worker.services.ocr import redo_ocr_ladder
from worker.services.retired_models import is_retired, live_chain, without_retired


@pytest.fixture
def retired(monkeypatch):
    """Publish ``{provider: [models]}`` as the backend would, through a mocked Redis client."""
    redis = MagicMock()
    monkeypatch.setattr("worker.config.redis_client", redis)

    def publish(value):
        redis.get.return_value = None if value is None else json.dumps(value)
        retired_models.reset_cache()

    publish(None)
    yield publish
    retired_models.reset_cache()


def test_nothing_is_retired_without_a_published_set(retired):
    assert not is_retired("openrouter", "a/b")
    assert live_chain("openrouter", ["a/b", "c/d"], stage="t") == ["a/b", "c/d"]


def test_the_published_set_is_read_per_provider(retired):
    retired({"OpenRouter": {"gone/model:free": {"missingSince": "2026-12-15T00:00:00Z", "retiredAt": None}}})
    assert is_retired("openrouter", "gone/model:free")
    assert not is_retired("nvidia", "gone/model:free")
    assert not is_retired("openrouter", "")


def test_a_retired_model_is_skipped_while_another_is_left(retired):
    retired({"openrouter": {"gone/a": {}, "gone/b": {}}})
    assert live_chain("openrouter", ["gone/a", "live/c", "gone/b", "live/d"], stage="t") == ["live/c", "live/d"]
    # Nothing else configured: ask the first anyway, the catalog could be wrong.
    assert live_chain("openrouter", ["gone/a", "gone/b"], stage="t") == ["gone/a"]
    assert without_retired("openrouter", ["gone/a", "gone/b"]) == []


def test_an_unreadable_set_retires_nothing(retired, monkeypatch):
    redis = MagicMock()
    redis.get.return_value = "not json"
    monkeypatch.setattr("worker.config.redis_client", redis)
    retired_models.reset_cache()
    assert not is_retired("openrouter", "a/b")

    redis.get.side_effect = ConnectionError("down")
    retired_models.reset_cache()
    assert not is_retired("openrouter", "a/b")


def test_the_read_is_cached(retired, monkeypatch):
    redis = MagicMock()
    redis.get.return_value = json.dumps({"openrouter": {"gone/a": {}}})
    monkeypatch.setattr("worker.config.redis_client", redis)
    retired_models.reset_cache()

    assert is_retired("openrouter", "gone/a")
    redis.get.return_value = json.dumps({})
    assert is_retired("openrouter", "gone/a"), "a minute-old read is reused"
    retired_models.reset_cache()
    assert not is_retired("openrouter", "gone/a")


class _OcrConfig:
    provider = "openrouter"
    vlm_model = "global/ocr"


@pytest.fixture
def ocr_config(monkeypatch):
    monkeypatch.setattr("worker.config.OCR_CONFIG", _OcrConfig())


def test_ocr_walks_the_jobs_fallback_list(retired, ocr_config):
    job = {"ocrFallbackModels": ["fb/one", " fb/two ", "", "a/b"]}
    assert redo_ocr_ladder("openrouter", "a/b", True, job) == ["a/b", "fb/one", "fb/two"]
    # The job's list is the whole list: the env global model is not added to it.
    assert redo_ocr_ladder("openrouter", "a/b", True, {"ocrFallbackModels": []}) == ["a/b"]
    assert redo_ocr_ladder("openrouter", "a/b", False, job) == ["a/b"]
    # A job queued before the lists keeps the old rung.
    assert redo_ocr_ladder("openrouter", "a/b", True, {}) == ["a/b", "global/ocr"]


def test_ocr_skips_a_retired_primary(retired, ocr_config):
    retired({"openrouter": {"a/b": {}}})
    assert redo_ocr_ladder("openrouter", "a/b", True, {"ocrFallbackModels": ["fb/one"]}) == ["fb/one"]
    assert redo_ocr_ladder("openrouter", "a/b", False, {"ocrFallbackModels": ["fb/one"]}) == ["a/b"]


@pytest.fixture
def qa_config():
    from unittest.mock import patch

    with patch("worker.handlers.qa.QA_CONFIG") as config, patch("worker.handlers.qa.QA_VLM_FALLBACK_MODELS", []):
        config.provider = "openrouter"
        config.llm_model = "text/global"
        config.llm_model_list = ["env/text"]
        config.vlm_model = "vision/global"
        yield config


def test_text_qa_walks_the_jobs_fallback_list(retired, qa_config):
    from worker.handlers.qa import _qa_llm_model_chain

    job = {"qaLlmModel": "p", "qaLlmFallbackModels": ["a", "b"]}
    assert _qa_llm_model_chain(job, "openrouter") == ["p", "a", "b"]
    assert _qa_llm_model_chain({**job, "useFallbackModels": False}, "openrouter") == ["p"]
    # Another provider's job still gets its own snapshot.
    assert _qa_llm_model_chain(job, "nvidia") == ["p", "a", "b"]
    # Queued before the lists: the env list, as before.
    assert _qa_llm_model_chain({"qaLlmModel": "p"}, "openrouter") == ["p", "text/global", "env/text"]


def test_qa_chains_skip_retired_models(retired, qa_config):
    from worker.handlers.qa import _qa_llm_model_chain, _qa_vlm_model_chain

    retired({"openrouter": {"p": {}, "b": {}}})
    assert _qa_llm_model_chain({"qaLlmModel": "p", "qaLlmFallbackModels": ["a", "b"]}, "openrouter") == ["a"]
    assert _qa_vlm_model_chain({"qaVlmModel": "p", "qaVlmFallbackModels": ["b"]}, "openrouter") == ["vision/global"]
    # Fallback off: the primary is all there is, so it is asked.
    assert _qa_llm_model_chain({"qaLlmModel": "p", "useFallbackModels": False}, "openrouter") == ["p"]
