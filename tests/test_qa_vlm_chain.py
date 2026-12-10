"""Vision QA: number labels, key repair, the fallback model chain and uncertain-region checks."""

import io
import json
from unittest.mock import MagicMock, patch

import pytest
from PIL import Image

from tests.qa_binding import bound_qa_job
from worker.handlers.qa import _normalize_qa_items, _region_labels, process_qa


def _png():
    buf = io.BytesIO()
    Image.new("RGB", (40, 40), (255, 255, 255)).save(buf, format="PNG")
    return buf.getvalue()


def _region(uuid, order, *, status=None, translated="Hello"):
    return {
        "id": uuid,
        "text": "テキスト",
        "bboxX": 10 * order,
        "bboxY": 20,
        "bboxW": 30,
        "bboxH": 40,
        "translatedText": translated,
        "bubbleReadingOrder": order,
        "qaStatus": status,
    }


def _verdict(label, status="passed", **extra):
    return {
        "regionId": label,
        "qaStatus": status,
        "qaScore": 0.9,
        "qaFeedback": "ok",
        "directFix": {"correctedText": "", "suggestedFontSize": 0},
        "escalation": {
            "ocrBad": False,
            "correctedSourceText": "",
            "needsReOcr": False,
            "needsManualIntervention": False,
            "orderBad": False,
            "suggestedReadingOrderIndex": 0,
        },
        **extra,
    }


@pytest.fixture
def qa_env():
    """Run process_qa in VLM mode with the backend, storage and models mocked."""
    with (
        patch("worker.handlers.qa.try_cloud_ai_vision") as vision,
        patch("worker.handlers.qa.download_image", return_value=_png()),
        patch("worker.handlers.qa.minio_client") as minio,
        patch("worker.handlers.qa.requests.get") as get,
        patch("worker.handlers.qa.requests.post") as post,
        patch("worker.handlers.qa.QA_MODE", "vlm"),
        patch("worker.handlers.qa.QA_CONFIG") as config,
        patch("worker.handlers.qa.QA_VLM_FALLBACK_MODELS", ["fallback/b", "fallback/c"]),
    ):
        config.provider = "openrouter"
        config.resolve_key.return_value = "key"
        config.vlm_model = "global/a"
        minio.get_object.return_value.read.return_value = _png()
        post.return_value = MagicMock(status_code=200)

        def run(regions, replies, job_extra=None):
            get.return_value = MagicMock(status_code=200, json=MagicMock(return_value={"ocrRegions": regions}))
            vision.side_effect = [r if r is None else json.dumps(r) for r in replies]
            job = bound_qa_job({"imageId": "img", "qaVlmModel": "series/q", **(job_extra or {})}, _png())
            process_qa(job)
            payload = post.call_args.kwargs["json"]
            prompts = [call.args[3] for call in vision.call_args_list]
            models = [call.args[2] for call in vision.call_args_list]
            return payload, prompts, models

        yield run


def test_labels_follow_reader_numbers():
    regions = [_region("u-b", 2), _region("u-a", 1)]
    assert _region_labels(regions) == {"2": "u-b", "1": "u-a"}


def test_labels_fall_back_to_position_when_orders_collide():
    regions = [_region("u-b", 1), _region("u-a", 1)]
    regions[1]["bboxY"] = 5
    assert _region_labels(regions) == {"1": "u-a", "2": "u-b"}


def test_aliased_keys_and_numeric_ids_are_repaired():
    items = _normalize_qa_items([{"regionId": 3, "status": "Passed", "score": 1}], {"3": "u-3"})
    assert items == [{"regionId": "u-3", "qaStatus": "passed", "qaScore": 1}]


def test_status_key_drift_no_longer_discards_verdicts(qa_env):
    regions = [_region("u-1", 1), _region("u-2", 2)]
    drifted = [{**_verdict(label), "status": "passed"} for label in ("1", "2")]
    for item in drifted:
        del item["qaStatus"]
    payload, prompts, models = qa_env(regions, [{"results": drifted}])

    assert models == ["series/q"]
    assert {r["regionId"] for r in payload["qaResults"]} == {"u-1", "u-2"}
    assert payload["qaResponseIntegrity"]["complete"] is True
    assert '"regionId": "1"' in prompts[0] and "u-1" not in prompts[0]


def test_refusal_falls_through_the_chain(qa_env):
    regions = [_region("u-1", 1)]
    payload, _, models = qa_env(regions, [None, {"results": [_verdict("1")], "uncertainChecks": []}])

    assert models == ["series/q", "global/a"]
    assert [r["regionId"] for r in payload["qaResults"]] == ["u-1"]
    assert payload["qaResponseIntegrity"]["complete"] is True


def test_fallback_is_asked_only_about_missing_regions(qa_env):
    regions = [_region("u-1", 1), _region("u-2", 2)]
    payload, prompts, models = qa_env(
        regions,
        [{"results": [_verdict("1")]}, {"results": [_verdict("2", "direct_fix")]}],
    )

    assert models == ["series/q", "global/a"]
    assert '"regionId": "2"' in prompts[1] and '"regionId": "1"' not in prompts[1]
    assert {r["regionId"]: r["qaStatus"] for r in payload["qaResults"]} == {"u-1": "passed", "u-2": "direct_fix"}
    assert payload["qaResponseIntegrity"]["complete"] is True


def test_duplicate_verdict_is_re_asked_not_trusted(qa_env):
    regions = [_region("u-1", 1)]
    payload, _, models = qa_env(
        regions,
        [{"results": [_verdict("1"), _verdict("1", "failed")]}, {"results": [_verdict("1", "direct_fix")]}],
    )

    assert models == ["series/q", "global/a"]
    assert [r["qaStatus"] for r in payload["qaResults"]] == ["direct_fix"]


def test_chain_is_bounded_and_reports_incomplete(qa_env):
    regions = [_region("u-1", 1)]
    payload, _, models = qa_env(regions, [None, None, None, None])

    assert models == ["series/q", "global/a", "fallback/b", "fallback/c"]
    assert payload["qaResults"] == []
    assert payload["qaResponseIntegrity"]["complete"] is False


def test_no_fallback_when_disabled(qa_env):
    payload, _, models = qa_env([_region("u-1", 1)], [None], {"useFallbackModels": False})

    assert models == ["series/q"]
    assert payload["qaResponseIntegrity"]["complete"] is False


def test_uncertain_regions_are_checked_not_judged(qa_env):
    regions = [_region("u-1", 1, status="cleanup_review"), _region("u-2", 2)]
    payload, prompts, _ = qa_env(
        regions,
        [
            {
                "results": [_verdict("2")],
                "uncertainChecks": [{"regionId": "1", "kind": "background_text", "reason": "a shop sign"}],
            }
        ],
    )

    assert payload["qaTargetIds"] == ["u-2"]
    assert payload["uncertainChecks"] == [
        {"regionId": "u-1", "kind": "background_text", "reason": "a shop sign", "model": "series/q"}
    ]
    assert "UNCERTAIN REGIONS" in prompts[0]


def test_unanswered_uncertain_region_is_asked_again(qa_env):
    regions = [_region("u-1", 1, status="cleanup_review"), _region("u-2", 2)]
    payload, prompts, models = qa_env(
        regions,
        [
            {"results": [_verdict("2")], "uncertainChecks": [{"regionId": "1", "kind": "maybe", "reason": "?"}]},
            {"results": [], "uncertainChecks": [{"regionId": "1", "kind": "dialogue", "reason": "speech"}]},
        ],
    )

    assert models == ["series/q", "global/a"]
    assert [c["kind"] for c in payload["uncertainChecks"]] == ["dialogue"]
    assert "Region Metadata:\n[]" in prompts[1]


def test_qa_bypass_leaves_rejected_and_uncertain_regions_alone():
    regions = [_region("u-1", 1, status="rejected"), _region("u-2", 2, status="cleanup_review"), _region("u-3", 3)]
    with (
        patch("worker.handlers.qa.requests.get") as get,
        patch("worker.handlers.qa.requests.post") as post,
        patch("worker.handlers.qa.QA_MODE", "none"),
    ):
        get.return_value = MagicMock(status_code=200, json=MagicMock(return_value={"ocrRegions": regions}))
        post.return_value = MagicMock(status_code=200)
        process_qa(bound_qa_job({"imageId": "img", "qaMode": "none"}, _png()))
    payload = post.call_args.kwargs["json"]
    assert [r["regionId"] for r in payload["qaResults"]] == ["u-3"]
    assert payload["qaTargetIds"] == ["u-3"]


def test_a_model_past_its_deadline_hands_over_to_the_next(qa_env):
    """AUDIT-W16 (manga-tl#194): a slow model must not hold the job; the chain moves on."""
    import threading
    import time

    release = threading.Event()
    answers = iter([None, json.dumps({"results": [_verdict("1")], "uncertainChecks": []})])

    def slow_then_fast(*_args, **_kwargs):
        reply = next(answers)
        if reply is None:
            release.wait(5)  # the slow model; let it go at the end so no thread outlives the test
        return reply

    with patch("worker.handlers.qa.QA_VLM_MODEL_DEADLINE_S", 0.2):
        start = time.monotonic()
        with patch("worker.handlers.qa.try_cloud_ai_vision", side_effect=slow_then_fast):
            payload, _, _ = qa_env([_region("u-1", 1)], [])
        elapsed = time.monotonic() - start
    release.set()

    assert elapsed < 3
    assert [r["regionId"] for r in payload["qaResults"]] == ["u-1"]
    assert payload["qaResponseIntegrity"]["complete"] is True


def test_a_local_model_is_not_cut_off_by_the_deadline(qa_env, monkeypatch):
    """Codex review on worker#115: an abandoned local call would still take the local-LLM lock
    after the chain moved on, so local models run without the deadline."""
    import time

    monkeypatch.setenv("LOCAL_VLM_MODEL", "local-vlm")
    verdict = json.dumps({"results": [_verdict("1")], "uncertainChecks": []})

    def slow_local(*_args, **_kwargs):
        time.sleep(0.4)
        return verdict

    with (
        patch("worker.handlers.qa.QA_VLM_MODEL_DEADLINE_S", 0.1),
        patch("worker.handlers.qa.try_cloud_ai_vision", return_value=None),
        patch("worker.handlers.qa.try_local_vlm_vision", side_effect=slow_local) as local,
    ):
        payload, _, _ = qa_env([_region("u-1", 1)], [], {"qaProvider": "ollama"})

    assert local.called
    assert [r["regionId"] for r in payload["qaResults"]] == ["u-1"]


def test_a_call_that_lands_after_the_deadline_is_logged(caplog):
    """Codex review on worker#115: the late call's cost can miss the job's report, so say so."""
    import threading
    import time

    from worker.handlers.qa import _ask_vlm_with_deadline

    release = threading.Event()

    def slow():
        release.wait(5)
        return "late"

    with patch("worker.handlers.qa.QA_VLM_MODEL_DEADLINE_S", 0.1), caplog.at_level("WARNING"):
        assert _ask_vlm_with_deadline("m", slow) is None
        release.set()
        for _ in range(50):
            if any("past the deadline" in r.getMessage() for r in caplog.records):
                break
            time.sleep(0.05)
    assert any("past the deadline" in r.getMessage() for r in caplog.records)


# The job's `qaVisionCrops` / `qaSkipUncroppable` settings. A box at (5000, 5000) lies outside the
# 40x40 test page, which is one of the four ways a region cannot be cropped.

OFF_PAGE = {"bboxX": 5000, "bboxY": 5000}


def test_a_skipped_region_is_left_out_and_reported_with_its_reason(qa_env):
    regions = [_region("u-a", 1), {**_region("u-b", 2), **OFF_PAGE}]
    payload, prompts, _models = qa_env(
        regions,
        [{"results": [_verdict("1")], "uncertainChecks": []}],
        {"qaVisionCrops": True, "qaSkipUncroppable": True},
    )
    assert payload["qaTargetIds"] == ["u-a"], "a skipped region is not a target"
    assert payload["qaSkipped"] == [{"regionId": "u-b", "reason": "its box lies outside the page"}]
    assert [r["regionId"] for r in payload["qaResults"]] == ["u-a"]
    assert payload["qaResponseIntegrity"]["complete"] is True
    assert "sheet of regions" in prompts[0]
    assert '"regionId": "1"' in prompts[0]
    assert '"regionId": "2"' not in prompts[0], "the model is not asked about a region it cannot see"


def test_nothing_croppable_asks_no_model(qa_env):
    regions = [{**_region("u-a", 1), **OFF_PAGE}, {**_region("u-b", 2), **OFF_PAGE}]
    payload, prompts, _models = qa_env(regions, [], {"qaVisionCrops": True, "qaSkipUncroppable": True})
    assert prompts == [], "an empty request is not sent"
    assert payload["qaTargetIds"] == []
    assert payload["qaResults"] == []
    assert {entry["regionId"] for entry in payload["qaSkipped"]} == {"u-a", "u-b"}


def test_without_skip_an_uncroppable_region_sends_the_whole_page(qa_env):
    regions = [_region("u-a", 1), {**_region("u-b", 2), **OFF_PAGE}]
    payload, prompts, _models = qa_env(
        regions,
        [{"results": [_verdict("1"), _verdict("2")], "uncertainChecks": []}],
        {"qaVisionCrops": True},
    )
    assert "qaSkipped" not in payload
    assert payload["qaTargetIds"] == ["u-a", "u-b"]
    assert "sheet of regions" not in prompts[0], "the page went, not a sheet missing a region"
