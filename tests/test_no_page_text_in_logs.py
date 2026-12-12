"""Ordinary logs carry ids, codes, counts and durations, never page or generated text.

Refusal plan section 4: the raw-result branches ("Final:", "Giving up on", the redo result and
"all tiers failed for text") are gone, not just reworded. Invented sentinels stand in for the
source, the translation and a refusal reason; none may appear at INFO or above.
"""

import json
import logging
from unittest.mock import MagicMock, patch

from tests.redo_models import scripted_redo
from worker.handlers.redo import process_region_redo
from worker.handlers.translation import process_translation
from worker.services.translation import is_valid_translation, parse_and_validate_batch, translate_text

SOURCE = "ぬぬぬせんちねる"
TRANSLATION = "qqv-translated-sentinel"
REASON = "qqv-reason-sentinel"


REGION = {
    "detectedLanguage": "ja",
    "confidence": 0.9,
    "width": 100,
    "height": 100,
    "regionType": "speech",
    "user_override": "replace",
}


def _ordinary(caplog):
    return "\n".join(r.getMessage() for r in caplog.records if r.levelno >= logging.INFO)


def _image_info():
    return {
        "id": "img-1",
        "storagePath": "pages/img-1.png",
        "ocrRegions": [
            {"id": "r-ok", "text": SOURCE, "bubbleReadingOrder": 1, **REGION},
            {"id": "r-no", "text": SOURCE + "二", "bubbleReadingOrder": 2, **REGION},
        ],
        "conversations": [],
    }


@patch("worker.services.translation.try_cloud_ai")
@patch("worker.handlers.translation.requests.get")
@patch("worker.handlers.translation.requests.post")
@patch("worker.config.TL_CONFIG")
def test_a_page_translation_logs_no_text(tl_config, post, get, cloud, caplog):
    caplog.set_level(logging.INFO)
    tl_config.provider, tl_config.llm_model = "openrouter", "m"
    tl_config.resolve_key.return_value = "k"
    get.return_value = MagicMock(status_code=200, json=MagicMock(return_value=_image_info()))
    post.return_value = MagicMock(status_code=200)
    cloud.return_value = json.dumps(
        {
            "translations": [
                {"id": "r-ok", "translation": TRANSLATION},
                {"id": "r-no", "translation": "", "refused": True, "refusalReason": REASON},
            ]
        }
    )
    process_translation({"imageId": "img-1", "jobId": "j", "useFallbackModels": False, "refusalFields": True})
    logged = _ordinary(caplog)
    assert "Region r-ok: failed=False" in logged and "Region r-no: failed=True reason=refused" in logged
    for sentinel in (SOURCE, TRANSLATION, REASON):
        assert sentinel not in logged


@patch("worker.services.translation.try_cloud_ai", return_value=None)
@patch("worker.config.TL_CONFIG")
def test_a_failed_single_translation_logs_no_text(tl_config, _cloud, caplog):
    caplog.set_level(logging.INFO)
    tl_config.provider, tl_config.llm_model = "openrouter", "m"
    tl_config.resolve_key.return_value = "k"
    assert translate_text(SOURCE, use_fallback_models=False, provider="openrouter", model="m") is None
    logged = _ordinary(caplog)
    assert SOURCE not in logged
    assert "llama" not in logged.lower(), "no hardcoded model in the strategy line"


def test_validation_and_parse_failures_log_lengths_not_text(caplog):
    caplog.set_level(logging.INFO)
    assert is_valid_translation(SOURCE, TRANSLATION + " json output") is False
    assert is_valid_translation(SOURCE, "") is False
    assert parse_and_validate_batch('{"translations": [' + TRANSLATION, []) is None
    logged = _ordinary(caplog)
    assert SOURCE not in logged and TRANSLATION not in logged


@patch("worker.handlers.redo.download_image", return_value=b"")
@patch("worker.handlers.redo.requests")
def test_a_region_redo_logs_no_text(requests_mock, _download, caplog):
    caplog.set_level(logging.INFO)
    requests_mock.get.return_value = MagicMock(status_code=200, json=MagicMock(return_value=_image_info()))
    job = {"imageId": "img-1", "regionId": "r-ok", "redoType": "translation", "jobId": "j"}
    with scripted_redo({("P", "full"): TRANSLATION}):
        process_region_redo({**job, "tlProvider": "openrouter", "tlModel": "P"})
    posted = requests_mock.post.call_args.kwargs["json"]
    assert posted["translatedText"] == TRANSLATION
    logged = _ordinary(caplog)
    assert SOURCE not in logged and TRANSLATION not in logged
