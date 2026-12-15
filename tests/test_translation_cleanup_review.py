import json
from unittest.mock import MagicMock, patch

import pytest

from worker.handlers.translation import process_translation


def _run(regions):
    response = MagicMock(status_code=200)
    response.json.return_value = {"ocrRegions": regions, "conversations": []}
    with (
        patch("worker.handlers.translation.requests.get", return_value=response),
        patch("worker.handlers.translation.requests.post") as post,
        patch("worker.handlers.translation.should_translate_region", return_value=True),
        patch("worker.handlers.translation.chunk_regions_by_conversation", side_effect=lambda rs, *_: [rs]),
        patch(
            "worker.handlers.translation.translate_batch_llm",
            side_effect=lambda batch, *_a, **_k: json.dumps(
                {"translations": [{"id": r["id"], "translation": "Text"} for r in batch]}
            ),
        ) as provider,
        patch("worker.services.translation.is_valid_translation", return_value=True),
    ):
        process_translation({"imageId": "image", "pageId": "page"})
    return post.call_args.kwargs["json"], provider


@pytest.mark.parametrize("include_valid", [False, True])
def test_cleanup_review_region_is_translated_for_qa_to_judge(include_valid):
    """Uncertain regions are translated; the backend keeps them hidden until vision QA decides."""
    regions: list[dict] = [
        {"id": "review", "text": "看板", "detectedLanguage": "ja", "confidence": 0.9, "qaStatus": "cleanup_review"}
    ]
    if include_valid:
        regions.append({"id": "valid", "text": "文字", "detectedLanguage": "ja", "confidence": 0.99})
    payload, provider = _run(regions)

    expected = ["review", "valid"] if include_valid else ["review"]
    assert sorted(r["regionId"] for r in payload["translations"]) == expected
    assert sorted(r["id"] for r in provider.call_args.args[0]) == expected
    assert payload["policy"]["skipped"] == []


def test_rejected_region_never_reaches_provider():
    regions = [
        {"id": "gone", "text": "R", "qaStatus": "rejected"},
        {"id": "valid", "text": "文字", "detectedLanguage": "ja", "confidence": 0.99},
    ]
    payload, provider = _run(regions)

    assert [r["regionId"] for r in payload["translations"]] == ["valid"]
    assert [r["id"] for r in provider.call_args.args[0]] == ["valid"]
    assert payload["policy"]["skipped"] == [{"regionId": "gone", "policyAction": "review", "policyReason": "rejected"}]


def test_a_sound_effect_qa_ruled_on_is_not_translated_again():
    """A QA retry re-translated every SFX QA had hidden, and the backend drew it again until the
    next QA pass hid it again. A settled verdict is not sent to the provider."""
    regions = [
        {"id": "sfx", "text": "あい", "qaStatus": "reject_sfx", "regionType": "sfx"},
        {"id": "valid", "text": "文字", "detectedLanguage": "ja", "confidence": 0.99},
    ]
    payload, provider = _run(regions)

    assert [r["regionId"] for r in payload["translations"]] == ["valid"]
    assert [r["id"] for r in provider.call_args.args[0]] == ["valid"]
    assert payload["policy"]["skipped"] == [{"regionId": "sfx", "policyAction": "review", "policyReason": "reject_sfx"}]


def test_an_unusable_ocr_target_is_listed_as_skipped_not_sent_as_its_own_translation():
    """A region the quality filter drops is absent from the translations (the backend gives it a
    hidden row); it used to come back with its Japanese as the "translation"."""
    regions = [
        {"id": "tiny", "text": "あ", "detectedLanguage": "ja", "confidence": 0.99},
        {"id": "valid", "text": "文字", "detectedLanguage": "ja", "confidence": 0.99},
    ]
    with patch("worker.handlers.translation.should_translate_region", side_effect=lambda r: r["id"] != "tiny"):
        response = MagicMock(status_code=200)
        response.json.return_value = {"ocrRegions": regions, "conversations": []}
        with (
            patch("worker.handlers.translation.requests.get", return_value=response),
            patch("worker.handlers.translation.requests.post") as post,
            patch("worker.handlers.translation.chunk_regions_by_conversation", side_effect=lambda rs, *_: [rs]),
            patch(
                "worker.handlers.translation.translate_batch_llm",
                side_effect=lambda batch, *_a, **_k: json.dumps(
                    {"translations": [{"id": r["id"], "translation": "Text"} for r in batch]}
                ),
            ) as provider,
            patch("worker.services.translation.is_valid_translation", return_value=True),
        ):
            process_translation({"imageId": "image", "pageId": "page"})
    payload = post.call_args.kwargs["json"]

    assert [r["regionId"] for r in payload["translations"]] == ["valid"]
    assert [r["id"] for r in provider.call_args.args[0]] == ["valid"]
    assert payload["policy"]["skipped"] == [
        {"regionId": "tiny", "policyAction": "review", "policyReason": "quality-filter"}
    ]
