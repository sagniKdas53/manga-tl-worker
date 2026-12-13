"""Cloud OCR redo goes through LLMClient on the same model ladder as OCR (worker #139).

No real HTTP: every call is a mocked requests.post.
"""

import copy
import json
import time
from unittest.mock import MagicMock, patch

import pytest

from tests.test_llm_client import no_retry_sleep  # noqa: F401  (the retry-ladder fixture)
from worker.services import llm_client, provider_pins
from worker.services.ocr import perform_redo_ocr, redo_ocr_ladder

PINNED = "google/gemini-3.8-flash"


class _OcrConfig:
    provider = "openrouter"
    vlm_model = "qwen/qwen3.7-flash"

    def resolve_key(self, provider=None):
        return "k" if (provider or self.provider) in ("openrouter", "nvidia") else ""


@pytest.fixture(autouse=True)
def ocr_config(monkeypatch, no_retry_sleep):  # noqa: F811
    cfg = _OcrConfig()
    monkeypatch.setattr("worker.config.OCR_CONFIG", cfg)
    monkeypatch.setenv(provider_pins.PINS_ENV, json.dumps({PINNED: "google-ai-studio"}))
    yield cfg
    llm_client.PROVIDER_COOLDOWNS.clear()
    llm_client.PROVIDER_CONSECUTIVE_429S.clear()
    llm_client.PROVIDER_AUTH_FAILURES.clear()


def _reply(text="あいう", confidence=0.9):
    good = MagicMock(status_code=200)
    good.json.return_value = {
        "id": "gen-1",
        "provider": "Google AI Studio",
        "choices": [
            {"message": {"content": json.dumps({"text": text, "confidence": confidence})}, "finish_reason": "stop"}
        ],
        "usage": {"prompt_tokens": 10, "completion_tokens": 2, "cost": 0.0001},
    }
    return good


def _fail(code=500):
    return MagicMock(status_code=code, text='{"error":{"message":"nope"}}', headers={})


def _record(mock_post, responses):
    sent = []
    queue = list(responses)

    def record(*_args, **kw):
        sent.append(copy.deepcopy(kw["json"]))
        return queue.pop(0)

    mock_post.side_effect = record
    return sent


@patch("worker.services.llm_client.requests.post")
def test_a_redo_reads_with_the_chapters_model_and_routing(mock_post):
    sent = _record(mock_post, [_reply()])
    job = {"ocrProvider": "openrouter", "ocrModel": "z-ai/glm-5.3v", "routingStrategy": "highest-throughput"}

    assert perform_redo_ocr(b"crop", "ja", job_data=job) == ("あいう", 0.9)
    assert sent[0]["model"] == "z-ai/glm-5.3v"
    assert sent[0]["provider"]["sort"] == "throughput"
    assert sent[0]["messages"][-1]["content"][1]["type"] == "image_url"


@patch("worker.services.llm_client.requests.post")
def test_a_pinned_ocr_model_is_pinned_on_redo_too(mock_post):
    sent = _record(mock_post, [_reply()])
    perform_redo_ocr(b"crop", "ja", job_data={"ocrProvider": "openrouter", "ocrModel": PINNED})
    assert sent[0]["provider"] == {
        "only": ["google-ai-studio"],
        "allow_fallbacks": False,
        "order": ["google-ai-studio/flex", "google-ai-studio"],  # the redo's Lowest Cost default
        "require_parameters": True,
    }


@patch("worker.services.llm_client.requests.post")
def test_the_redo_asks_to_read_not_translate(mock_post):
    from worker.services.translation import MANGA_TRANSLATION_JSON_SYSTEM_PROMPT

    sent = _record(mock_post, [_reply()])
    perform_redo_ocr(b"crop", "ja", job_data={"ocrProvider": "openrouter", "ocrModel": PINNED})
    system = next(m["content"] for m in sent[0]["messages"] if m["role"] == "system")
    system = system if isinstance(system, str) else " ".join(part.get("text", "") for part in system)
    assert "OCR" in system and "never translate" in system and "Japanese" in system
    assert MANGA_TRANSLATION_JSON_SYSTEM_PROMPT not in system


@patch("worker.services.llm_client.requests.post")
def test_a_failed_model_falls_back_to_the_global_ocr_model(mock_post):
    sent = _record(mock_post, [_fail(402), _reply()])
    job = {"ocrProvider": "openrouter", "ocrModel": PINNED, "useFallbackModels": True}

    assert perform_redo_ocr(b"crop", "ja", job_data=job) == ("あいう", 0.9)
    assert [p["model"] for p in sent] == [PINNED, "qwen/qwen3.7-flash"]
    assert "only" not in sent[1]["provider"]


@patch("worker.services.llm_client.requests.post")
def test_with_fallback_off_only_the_chapters_model_is_asked(mock_post):
    _record(mock_post, [_fail(402)])
    job = {"ocrProvider": "openrouter", "ocrModel": PINNED, "useFallbackModels": False}
    assert perform_redo_ocr(b"crop", "ja", job_data=job) == ("", 0.0)
    assert mock_post.call_count == 1


def test_the_ladder_matches_the_batched_ocr_handler(ocr_config):
    assert redo_ocr_ladder("openrouter", "a/b", True) == ["a/b", "qwen/qwen3.7-flash"]
    assert redo_ocr_ladder("openrouter", "qwen/qwen3.7-flash", True) == ["qwen/qwen3.7-flash"]
    assert redo_ocr_ladder("openrouter", "a/b", False) == ["a/b"]
    assert redo_ocr_ladder("nvidia", "a/b", True) == ["a/b"], "no global fallback across providers"
    assert redo_ocr_ladder("openrouter", None, True) == ["qwen/qwen3.7-flash"]
    ocr_config.vlm_model = ""
    assert redo_ocr_ladder("openrouter", None, True) == ["google/gemini-2.5-flash"]


def test_a_global_model_on_another_provider_is_never_sent(ocr_config):
    # The global OCR model is an OpenRouter ID; a job on OpenAI with no model of its own gets
    # OpenAI's default, not that ID.
    assert ocr_config.provider == "openrouter"
    assert redo_ocr_ladder("openai", None, True) == ["gpt-4o-mini"]


@pytest.mark.parametrize("provider", ["openai", "openrouter", "gemini", "anthropic", "nvidia"])
def test_every_cloud_ocr_provider_has_a_model_to_ask(ocr_config, provider):
    # With no chapter or global model, the redo still names one: LLMClient would otherwise fall
    # back to the provider's translation model.
    ocr_config.vlm_model = ""
    assert redo_ocr_ladder(provider, None, True)[0]


@patch("worker.services.llm_client.requests.post")
def test_without_job_data_the_global_ocr_settings_apply(mock_post):
    sent = _record(mock_post, [_reply()])
    perform_redo_ocr(b"crop", "ja")
    assert sent[0]["model"] == "qwen/qwen3.7-flash"
    assert sent[0]["provider"]["sort"] == "price"


@patch("worker.services.llm_client.requests.post")
def test_a_cooled_down_model_is_skipped_without_a_request(mock_post):
    llm_client.PROVIDER_COOLDOWNS[f"openrouter|{PINNED}"] = time.time() + 600
    sent = _record(mock_post, [_reply()])
    job = {"ocrProvider": "openrouter", "ocrModel": PINNED}

    assert perform_redo_ocr(b"crop", "ja", job_data=job) == ("あいう", 0.9)
    assert [p["model"] for p in sent] == ["qwen/qwen3.7-flash"]
