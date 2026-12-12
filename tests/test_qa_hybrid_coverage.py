"""Hybrid QA keeps valid verdicts across a model chain, per stage (refusal plan §6).

Text review and vision review are two reviews in sequence, each with its own chain. A later rung
is asked only about the regions an earlier one left without a valid verdict; a stage that still
lacks coverage says why, in ``qaResponseIntegrity.stages``. Region texts are made-up filler.
"""

import io
import json
from contextlib import contextmanager
from unittest.mock import MagicMock, patch

import pytest
from PIL import Image

from tests.qa_binding import bound_qa_job, render_result
from worker.handlers.qa import _qa_vlm_model_chain, process_qa
from worker.services.call_outcome import DECLINED, OPERATIONAL, PRODUCED, UNUSABLE, CallOutcome
from worker.services.qa_coverage import LOCAL, fill_coverage, reason_code


def _png():
    buf = io.BytesIO()
    Image.new("RGB", (40, 40), (255, 255, 255)).save(buf, format="PNG")
    return buf.getvalue()


REGIONS = [
    {
        "id": rid,
        "text": "あいうえお",
        "bboxX": 10 * order,
        "bboxY": 0,
        "bboxW": 10,
        "bboxH": 10,
        "translatedText": "Filler.",
        "bubbleReadingOrder": order,
    }
    for order, rid in ((1, "region-a"), (2, "region-b"))
]


def _verdict(region_id, status="passed"):
    return {
        "regionId": region_id,
        "qaStatus": status,
        "qaScore": 0.9,
        "qaFeedback": "",
        "directFix": {"correctedText": "Better filler." if status == "direct_fix" else "", "suggestedFontSize": 0},
        "escalation": {
            "ocrBad": False,
            "correctedSourceText": "",
            "needsReOcr": False,
            "needsManualIntervention": False,
            "orderBad": False,
            "suggestedReadingOrderIndex": 0,
        },
    }


@contextmanager
def hybrid(text_plan, vision_plan):
    """Run hybrid QA where each model answers from a plan: model -> list of region ids or labels.

    Text QA names regions by UUID; vision QA by the Reader's numbers (1, 2). A model missing from
    a plan gives no reply.
    """
    asked = {"text": [], "vision": []}

    def text(prov, key, model, prompt, schema, **kwargs):
        asked["text"].append((model, prompt))
        ids = text_plan.get(model)
        if ids is None:
            return None
        return json.dumps({"results": [_verdict(rid, "direct_fix") for rid in ids]})

    def vision(prov, key, model, prompt, image, schema, **kwargs):
        asked["vision"].append((model, prompt))
        labels = vision_plan.get(model)
        if labels is None:
            return None
        return json.dumps({"results": [_verdict(label) for label in labels], "uncertainChecks": []})

    with (
        patch("worker.handlers.qa.try_cloud_ai", side_effect=text),
        patch("worker.handlers.qa.try_cloud_ai_vision", side_effect=vision),
        patch("worker.page_scene_renderer.render_page_scene", return_value=render_result(_png())),
        patch("worker.handlers.qa.download_image", return_value=_png()),
        patch("worker.handlers.qa.minio_client") as minio,
        patch("worker.handlers.qa.requests.get") as get,
        patch("worker.handlers.qa.requests.post") as post,
        patch("worker.handlers.qa.QA_CONFIG") as config,
        patch("worker.handlers.qa.QA_VLM_FALLBACK_MODELS", []),
        patch.dict("os.environ", {"LOCAL_LLM_MODEL": "", "LOCAL_VLM_MODEL": ""}),
    ):
        config.provider = "gemini"
        config.resolve_key.return_value = "key"
        config.llm_model = "text/global"
        config.llm_model_list = ["text/second"]
        config.vlm_model = "vision/global"
        minio.get_object.return_value.read.return_value = _png()
        get.return_value = MagicMock(status_code=200, json=MagicMock(return_value={"ocrRegions": REGIONS}))
        post.return_value = MagicMock(status_code=200, json=MagicMock(return_value={"imageId": "img"}))

        def run(**job):
            process_qa(bound_qa_job({"imageId": "img", "qaMode": "hybrid", "qaLlmModel": "text/series", **job}))
            prepare, final = post.call_args_list
            return prepare.kwargs["json"], final.kwargs["json"]

        yield run, asked


def _stage(final, name):
    (stage,) = [s for s in final["qaResponseIntegrity"]["stages"] if s["stage"] == name]
    return stage


def test_a_later_text_model_is_asked_only_about_what_is_missing():
    plan = {"text/series": ["region-a"], "text/global": ["region-b"]}
    with hybrid(plan, {"vision/series": ["1", "2"]}) as (run, asked):
        prepare, final = run(qaVlmModel="vision/series")

    assert [m for m, _ in asked["text"]] == ["text/series", "text/global"]
    assert "Return results ONLY" not in asked["text"][0][1]
    assert 'regionIds: ["region-b"]' in asked["text"][1][1]
    # Both regions' findings reach prepare: the first rung's verdict was kept.
    assert {r["regionId"] for r in prepare["qaResults"]} == {"region-a", "region-b"}
    text = _stage(final, "text")
    assert text["complete"] is True
    assert [a["reason"] for a in text["attempts"]] == ["missing_verdict", "answered"]
    assert text["remaining"] == ["text/second"]


def test_an_incomplete_text_review_sends_no_fixes_and_says_why():
    plan = {"text/series": ["region-a"]}
    with hybrid(plan, {"vision/series": ["1", "2"]}) as (run, asked):
        prepare, final = run(qaVlmModel="vision/series")

    assert [m for m, _ in asked["text"]] == ["text/series", "text/global", "text/second"]
    assert prepare["qaResults"] == []
    text = _stage(final, "text")
    assert text["complete"] is False
    assert text["missing"] == 1
    assert [a["reason"] for a in text["attempts"]] == ["missing_verdict", "no_reply", "no_reply"]
    assert text["remaining"] == []
    # The vision review still judged the page as it stands.
    assert final["qaResponseIntegrity"]["complete"] is True


def test_vision_fills_from_the_jobs_own_alternates():
    vision = {"vision/series": ["1"], "vision/alt": ["2"]}
    with hybrid({"text/series": ["region-a", "region-b"]}, vision) as (run, asked):
        _, final = run(qaVlmModel="vision/series", qaVlmFallbackModels=["vision/alt"])

    assert [m for m, _ in asked["vision"]] == ["vision/series", "vision/alt"]
    assert {r["regionId"] for r in final["qaResults"]} == {"region-a", "region-b"}
    vision_stage = _stage(final, "vision")
    assert vision_stage["complete"] is True
    assert vision_stage["remaining"] == ["vision/global"]


def test_a_text_verdict_never_stands_in_for_a_vision_one():
    with hybrid({"text/series": ["region-a", "region-b"]}, {}) as (run, asked):
        _, final = run(qaVlmModel="vision/series", qaVlmFallbackModels=[])

    assert [m for m, _ in asked["vision"]] == ["vision/series", "vision/global"]
    assert final["qaResults"] == []
    assert final["qaResponseIntegrity"]["complete"] is False
    vision_stage = _stage(final, "vision")
    assert vision_stage["missing"] == 2
    assert all(a["reason"] == "no_reply" for a in vision_stage["attempts"])


# --- the vision chain ---------------------------------------------------------------------------


@pytest.fixture
def qa_config():
    with patch("worker.handlers.qa.QA_CONFIG") as config, patch("worker.handlers.qa.QA_VLM_FALLBACK_MODELS", ["env/x"]):
        config.provider = "gemini"
        config.vlm_model = "vision/global"
        yield config


@pytest.mark.parametrize(
    ("job", "chain"),
    [
        ({"qaVlmFallbackModels": ["a", "b"]}, ["p", "a", "b", "vision/global"]),
        ({"qaVlmFallbackModels": []}, ["p", "vision/global"]),
        ({"qaVlmFallbackModels": ["a"], "useFallbackModels": False}, ["p"]),
        ({}, ["p", "vision/global", "env/x"]),  # a job queued before the snapshot
    ],
)
def test_the_vision_chain_follows_the_job_snapshot(qa_config, job, chain):
    assert _qa_vlm_model_chain({"qaVlmModel": "p", **job}, "gemini") == chain


def test_another_providers_job_gets_only_its_own_list(qa_config):
    assert _qa_vlm_model_chain({"qaVlmModel": "p", "qaVlmFallbackModels": ["a"]}, "openrouter") == ["p", "a"]


# --- reason codes and the fill loop -------------------------------------------------------------


@pytest.mark.parametrize(
    ("outcome", "answered", "left", "code"),
    [
        ({"deadline": True}, 0, 2, "deadline"),
        ({"call": CallOutcome(DECLINED)}, 0, 2, "refused"),
        ({"refused": True}, 0, 2, "refused"),
        ({"call": CallOutcome(UNUSABLE, cause="length")}, 0, 2, "truncated"),
        ({"call": CallOutcome(UNUSABLE, cause="repetition")}, 0, 2, "unusable"),
        ({"call": CallOutcome(OPERATIONAL, cause="rate_limited")}, 0, 2, "rate_limited"),
        ({"call": CallOutcome(OPERATIONAL, cause="no_compatible_endpoint")}, 0, 2, "no_compatible_endpoint"),
        ({"no_model": True}, 0, 2, "no_model"),
        ({"call": CallOutcome(PRODUCED), "unparseable": True}, 0, 2, "unparseable"),
        ({"call": CallOutcome(PRODUCED)}, 1, 1, "missing_verdict"),
        ({"call": CallOutcome(PRODUCED)}, 2, 0, "answered"),
        ({}, 0, 2, "no_reply"),
    ],
)
def test_reason_codes(outcome, answered, left, code):
    assert reason_code(outcome, answered=answered, left=left) == code


def test_a_rung_that_raises_keeps_what_earlier_rungs_gave():
    def ask(model, missing, _uncertain, outcome):
        if model == "boom":
            raise RuntimeError("transport")
        return {rid: {"regionId": rid} for rid in missing if model == "last"}, {}

    judged, _, record = fill_coverage("vision", ["boom", "last"], ask, ["r1"])
    assert set(judged) == {"r1"}
    assert [a["reason"] for a in record.attempts] == ["no_reply", "answered"]
    assert record.complete


def test_a_local_rung_is_labelled_and_uncertain_regions_count():
    def ask(model, missing, missing_uncertain, outcome):
        outcome["call"] = CallOutcome(PRODUCED, prompt_tokens=10, completion_tokens=3)
        return {}, {rid: {"regionId": rid} for rid in missing_uncertain}

    judged, checked, record = fill_coverage("vision", [LOCAL], ask, ["r1"], ["u1"])
    assert judged == {} and set(checked) == {"u1"}
    (attempt,) = record.attempts
    assert attempt["model"] == "local"
    assert (attempt["promptTokens"], attempt["completionTokens"]) == (10, 3)
    assert record.missing == 1 and not record.complete
