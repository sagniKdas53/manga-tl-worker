"""A refusal inside a well-formed batch response.

This is the shape the project actually gets: all eight refusals in the corpus were stored as
item translations, which means they arrived inside valid JSON. Nothing structural can see them --
the envelope parses, the item carries its region id, the string is non-empty -- so before the
item itself was classified, the ladder never fired: the pinned model was asked for the batch,
asked again by the retry pass, and asked a third time by the per-region fallback.
"""

import json
from unittest.mock import MagicMock, patch

import pytest

from worker.handlers.translation import process_translation

REGION = {
    "id": "region-uuid-1",
    "text": "こんにちは",
    "detectedLanguage": "ja",
    "confidence": 0.9,
    "width": 100,
    "height": 100,
    "bubbleReadingOrder": 1,
    "regionType": "speech",
    "user_override": "replace",
}


def _batch(translation):
    return json.dumps({"translations": [{"id": "region-uuid-1", "translation": translation}]})


@pytest.fixture
def pipeline():
    """Wire the handler up with a single region and a controllable model."""
    with (
        patch("worker.services.translation.try_cloud_ai") as cloud,
        patch("worker.handlers.translation.requests.get") as get,
        patch("worker.handlers.translation.requests.post") as post,
        patch("worker.config.TL_CONFIG") as tl,
    ):
        tl.provider = "openrouter"
        tl.resolve_key.return_value = "key"
        tl.llm_model = "m1"
        tl.llm_model_list = []
        get_res = MagicMock()
        get_res.status_code = 200
        get_res.json.return_value = {"id": "image-uuid-1", "ocrRegions": [REGION], "conversations": []}
        get.return_value = get_res
        post_res = MagicMock()
        post_res.status_code = 200
        post.return_value = post_res
        yield cloud, post


def test_a_refusal_in_the_json_is_not_stored_as_a_translation(pipeline):
    cloud, post = pipeline
    cloud.return_value = _batch("[Translation omitted: explicit content.]")

    process_translation({"imageId": "image-uuid-1", "jobId": "job-1"})

    payload = post.call_args[1]["json"]
    entry = payload["translations"][0]
    assert entry["translatedText"] is None
    assert entry["translationFailed"] is True


def test_a_refused_page_is_not_re_queued(pipeline):
    """A refusal is deterministic, so re-queueing runs the whole ladder again for nothing.

    The job raises only for regions that got *no answer* -- a timeout, a 429, a 5xx. Filing a
    refusal as "unavailable" is what bought it three more RQ attempts.
    """
    cloud, post = pipeline
    cloud.return_value = _batch("[Translation omitted: explicit content.]")
    process_translation({"imageId": "image-uuid-1", "jobId": "job-1"})
    assert post.called, "the callback must be posted rather than the job re-queued"


def test_a_page_that_got_no_answer_is_still_re_queued(pipeline):
    """The other half of the rule: a provider that said nothing clears, so retrying is right."""
    cloud, _post = pipeline
    cloud.return_value = None
    with pytest.raises(RuntimeError, match="retrying"):
        process_translation({"imageId": "image-uuid-1", "jobId": "job-1"})


def test_an_unreadable_item_is_not_re_queued_either(pipeline):
    """The model read the source and could not decipher it; another attempt reads the same noise."""
    cloud, post = pipeline
    cloud.return_value = _batch("[Illegible]")
    process_translation({"imageId": "image-uuid-1", "jobId": "job-1"})
    entry = post.call_args[1]["json"]["translations"][0]
    assert entry["translatedText"] is None
    assert entry["translationFailed"] is True


def test_an_unreadable_item_is_not_routed_to_another_model(pipeline):
    """Re-routing it only pays twice for the same answer: measured over the corpus, every one of
    these sits on OCR output that is genuinely noise."""
    cloud, _post = pipeline
    cloud.return_value = _batch("[Illegible]")
    process_translation({"imageId": "image-uuid-1", "jobId": "job-1"})
    # One call for the batch. No retry pass, and no individual fallback.
    assert cloud.call_count == 1, [c.args[2] for c in cloud.call_args_list]


def test_an_ordinary_translation_still_lands(pipeline):
    cloud, post = pipeline
    cloud.return_value = _batch("Good morning!")
    process_translation({"imageId": "image-uuid-1", "jobId": "job-1"})
    entry = post.call_args[1]["json"]["translations"][0]
    assert entry["translatedText"] == "Good morning!"
    assert entry["translationFailed"] is False
