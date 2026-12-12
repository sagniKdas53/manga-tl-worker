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
from worker.services.refusal import REFUSED, Verdict, reset_refusal_counts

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
        patch("worker.handlers.translation.translate_bare", return_value=None) as bare,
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
        # A real job starts with clean refusal counts (rq_tasks resets them); calling the handler
        # directly does not, so one test's refusals would otherwise show up in the next.
        reset_refusal_counts()
        # The bare rung goes through its own call; tests that care reach it as ``cloud.bare``.
        cloud.bare = bare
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


def _refuse_everything(*_args, outcome=None, **_kwargs):
    """A model that declines the whole request: no answer, and the provider says why."""
    if outcome is not None:
        outcome["verdict"] = Verdict(REFUSED, "provider_stop_reason")
    return None


@pytest.mark.parametrize("use_fallback", [False, True])
def test_a_page_refused_whole_is_reported_not_re_queued(pipeline, use_fallback):
    """The whole chunk declined: there is no item to read the refusal from, only the outcome.

    Filed as "unavailable" -- what an empty answer defaults to -- the page raised for a retry and
    was refused again on every RQ attempt. With fallback off nothing else ever asks, so that was
    the whole job's fate; with it on, the individual fallback kept the wrong reason it was handed.
    """
    cloud, post = pipeline
    cloud.side_effect = _refuse_everything

    process_translation({"imageId": "image-uuid-1", "jobId": "job-1", "useFallbackModels": use_fallback})

    assert post.called, "the callback must be posted rather than the job re-queued"
    entry = post.call_args[1]["json"]["translations"][0]
    assert entry["translatedText"] is None
    assert entry["translationFailed"] is True
    assert entry["failureReason"] == "refused"


def test_a_page_refused_then_timed_out_stays_refused(pipeline):
    """The pinned model declined; the refusal alternate only failed to answer -- a timeout, a 429.

    An operational failure is not another decline and cannot erase the earlier one: the region is
    reported as refused rather than re-queued, which would only run the same decline again.
    """
    cloud, post = pipeline

    def call(_provider, _key, model, *_args, outcome=None, **_kwargs):
        if model == "m1" and outcome is not None:
            outcome["verdict"] = Verdict(REFUSED, "provider_stop_reason")
        return None

    cloud.side_effect = call
    process_translation(
        {"imageId": "image-uuid-1", "jobId": "job-1", "useFallbackModels": True, "tlRefusalFallbackModels": ["m2"]}
    )
    assert [c.args[2] for c in cloud.call_args_list] == ["m1", "m2"]
    entry = post.call_args[1]["json"]["translations"][0]
    assert entry["translationFailed"] is True
    assert entry["failureReason"] == "refused"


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


JOB = {"imageId": "image-uuid-1", "jobId": "job-1", "tlProvider": "openrouter", "tlModel": "m1"}


def test_every_run_reports_its_refusal_ab_record(pipeline):
    """The A/B needs a row for each run, refusals or not. It used to ride on the cost block and
    only when something was refused, so a clean run -- the result that matters -- left nothing."""
    cloud, post = pipeline
    cloud.return_value = _batch("Hello")
    process_translation(dict(JOB))
    record = post.call_args[1]["json"]["refusalAb"]
    assert record["channel"] == "off"
    assert (record["tlProvider"], record["tlModel"]) == ("openrouter", "m1")
    assert record["responseFormat"] == "loose"
    assert record["regions"] == 1
    assert record["outcomes"] == {
        "translated": 1,
        "refused": 0,
        "unreadable": 0,
        "unavailable": 0,
        "rejected": 0,
        "provider_blocked": 0,
    }
    assert record["refusals"] == []


def test_a_refused_run_records_the_refusal_and_its_outcome(pipeline):
    cloud, post = pipeline
    cloud.return_value = _batch("[Translation omitted: explicit content.]")
    process_translation({**JOB, "refusalFields": True})
    record = post.call_args[1]["json"]["refusalAb"]
    assert record["channel"] == "on"
    assert record["outcomes"]["refused"] == 1
    assert record["outcomes"]["translated"] == 0
    assert record["refusals"], "the refusal itself is counted, by model"
    assert all(r["outcome"] == "refused" for r in record["refusals"])


def test_a_declared_refusal_is_counted_apart_from_a_prose_one(pipeline):
    """The A/B question is whether the model uses the field or still writes prose."""
    cloud, post = pipeline
    cloud.return_value = json.dumps(
        {"translations": [{"id": "region-uuid-1", "translation": "", "refused": True, "refusalReason": "not this one"}]}
    )
    process_translation(dict(JOB))
    payload = post.call_args[1]["json"]
    reasons = {r["reason"] for r in payload["refusalAb"]["refusals"]}
    assert "declared_refusal" in reasons
    assert payload["refusalAb"]["outcomes"]["refused"] == 1


def test_the_job_setting_decides_the_schema_sent(pipeline):
    """`refusalFields` arrives on the job; the schema sent to the model follows it, per job."""
    from worker.services.translation import TRANSLATION_JSON_SCHEMA, TRANSLATION_REFUSAL_JSON_SCHEMA

    cloud, _post = pipeline
    cloud.return_value = _batch("Hello")
    process_translation(dict(JOB))
    assert cloud.call_args[0][4] is TRANSLATION_JSON_SCHEMA, "absent means off"
    process_translation({**JOB, "refusalFields": True})
    assert cloud.call_args[0][4] is TRANSLATION_REFUSAL_JSON_SCHEMA


def _parked(*_args, outcome=None, **_kwargs):
    """A provider whose key was already parked: the request is never sent."""
    from worker.services.call_outcome import OPERATIONAL, CallOutcome

    if outcome is not None:
        outcome["call"] = CallOutcome(OPERATIONAL, cause="auth_parked", model="m1", dispatched=False)
    return None


def test_a_page_that_could_only_reach_a_parked_provider_is_deferred(pipeline):
    """Refusal plan §5: no request went out, so the job waits the park out on the same attempt."""
    import time

    from worker.services import llm_client
    from worker.services.llm_client import ProviderParked

    cloud, post = pipeline
    cloud.side_effect = _parked
    llm_client.PROVIDER_AUTH_FAILURES["openrouter"] = time.time() + 200
    try:
        with pytest.raises(ProviderParked) as parked:
            process_translation(
                {"imageId": "image-uuid-1", "jobId": "job-1", "tlProvider": "openrouter", "tlModel": "m1"}
            )
    finally:
        llm_client.PROVIDER_AUTH_FAILURES.pop("openrouter", None)
    assert 150 < parked.value.retry_after <= 200
    assert not post.called, "nothing was answered, so there is nothing to report yet"
