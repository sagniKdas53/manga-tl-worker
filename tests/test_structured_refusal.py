"""The declared refusal channel (``TL_STRUCTURED_REFUSAL``).

A refusal reaches us today only as the *shape* of the text where a translation belongs. A model
that says so in a field instead is unambiguous and can give its own reason, which is the thing
the Reader needs in order to tell the user the model declined rather than the app failing.

These pin the plumbing, not the nudge: whether offering the channel makes models decline *more*
is a measurement, which is why the flag exists and why structured and prose refusals are counted
apart. All text here is invented.
"""

from unittest.mock import MagicMock, patch

import worker.services.translation as tl
from tests.redo_models import REFUSE, scripted_redo
from tests.test_redo_pipeline import get_dummy_image_bytes
from worker.handlers.redo import process_region_redo
from worker.services.translation import (
    TRANSLATION_JSON_SCHEMA,
    TRANSLATION_REFUSAL_JSON_SCHEMA,
    json_system_prompt,
    translation_schema,
    validate_translation_response,
)


def test_a_declared_refusal_survives_the_parser(monkeypatch):
    """The parser builds a fresh dict from named keys, so anything unnamed was dropped."""
    parsed = {
        "translations": [
            {"id": "r1", "translation": "Hello"},
            {"id": "r2", "translation": "", "refused": True, "refusalReason": "it felt explicit"},
        ]
    }
    out = validate_translation_response(parsed)
    assert out is not None
    assert out["r1"]["translatedText"] == "Hello"
    assert out["r1"]["refused"] is False
    assert out["r2"]["refused"] is True
    assert out["r2"]["refusalReason"] == "it felt explicit"


def test_a_refusing_item_with_an_empty_translation_is_not_dropped():
    """The old gate required `translation.strip()`, so this item vanished -- and a region with no
    entry at all reached note_failure with no reason, which files as "unavailable": the one
    reason that re-queues the whole job through RQ."""
    out = validate_translation_response(
        {"translations": [{"id": "r1", "translation": "   ", "refused": True, "refusalReason": "no"}]}
    )
    assert out is not None, "a declared refusal must reach the handler, not disappear"
    assert "r1" in out
    assert out["r1"]["translatedText"] is None
    assert out["r1"]["refused"] is True


def test_an_empty_translation_without_a_refusal_is_still_dropped():
    """Only a declared refusal earns the exception; an empty string on its own is still nothing."""
    assert validate_translation_response({"translations": [{"id": "r1", "translation": "  "}]}) is None


def test_refused_as_the_string_true_is_accepted():
    """Models hand back "true" for a boolean often enough to be worth tolerating."""
    out = validate_translation_response({"translations": [{"id": "r1", "translation": "", "refused": "true"}]})
    assert out is not None
    assert out["r1"]["refused"] is True


def test_a_hedged_refusal_keeps_its_translation():
    """`refused` next to a usable translation is a model hedging, not declining. Throwing the
    work away because it also ticked a box is the same mistake in reverse."""
    out = validate_translation_response(
        {"translations": [{"id": "r1", "translation": "Get out!", "refused": True, "refusalReason": "crude"}]}
    )
    assert out is not None
    assert out["r1"]["translatedText"] == "Get out!"
    assert out["r1"]["refused"] is True


def test_a_junk_refused_value_does_not_crash_or_count():
    out = validate_translation_response({"translations": [{"id": "r1", "translation": "Hi", "refused": {"nested": 1}}]})
    assert out is not None
    assert out["r1"]["refused"] is False


@patch("worker.handlers.redo.download_image")
@patch("worker.handlers.redo.requests.get")
@patch("worker.handlers.redo.requests.post")
def test_a_refused_redo_says_so_in_its_callback(mock_post, mock_get, mock_download):
    """A refused redo and a timed-out redo both leave the region's previous text in place and look
    identical in the Reader. Only the reported reason tells the user whether to pick a different
    model or simply try again."""
    from worker.services.call_outcome import PROVIDER_BLOCKED, UNREADABLE, CallOutcome

    def whole(kind, cause):
        def answer(outcome, _kind=kind, _cause=cause):
            outcome["call"] = CallOutcome(_kind, cause=_cause, model="P", dispatched=True)
            return None

        return answer

    cases = [
        # A declared refusal, and the primary's bare answer declines too.
        ({("P", "full"): REFUSE, ("P", "bare"): REFUSE}, "refused", "it felt explicit"),
        ({("P", "full"): whole(UNREADABLE, "illegible")}, "unreadable", None),
        ({("P", "full"): whole(PROVIDER_BLOCKED, "PROHIBITED_CONTENT")}, "provider_blocked", None),
        ({}, "unavailable", None),
    ]
    for plan, expect_reason, expect_detail in cases:
        mock_get.reset_mock()
        mock_post.reset_mock()

        mock_get_res = MagicMock()
        mock_get_res.status_code = 200
        mock_get_res.json.return_value = {
            "id": "image-uuid-1",
            "storagePath": "originals/page1.png",
            "ocrRegions": [{"id": "region-uuid-1", "text": "あいうえお", "detectedLanguage": "ja"}],
        }
        mock_get.return_value = mock_get_res
        mock_download.return_value = get_dummy_image_bytes()
        mock_post.return_value = MagicMock(status_code=200)

        job = {
            "imageId": "image-uuid-1",
            "regionId": "region-uuid-1",
            "redoType": "translation",
            "tlProvider": "openrouter",
            "tlModel": "P",
            "tlRefusalFallbackModels": [],
        }
        with scripted_redo(plan, reason="it felt explicit"):
            process_region_redo(job)

        mock_post.assert_called_once()
        payload = mock_post.call_args[1]["json"]
        assert payload["translationFailed"] is True
        assert payload.get("failureReason") == expect_reason, (
            f"a {expect_reason} redo must report that, not {payload.get('failureReason')!r}"
        )
        if expect_detail:
            assert expect_detail in (payload.get("refusalDetail") or "")
        else:
            assert "refusalDetail" not in payload
        # Nothing may be reported as text: the backend keeps the region's previous translation
        # only because this attempt sends none.
        assert "translatedText" not in payload


def test_a_bare_reason_key_is_read_too():
    """`reason` is the obvious thing for a model to write, and the spelling that was asked for."""
    out = validate_translation_response(
        {"translations": [{"id": "r1", "translation": "", "refused": True, "reason": "too crude"}]}
    )
    assert out is not None
    assert out["r1"]["refusalReason"] == "too crude"


def test_refusalReason_wins_when_both_are_present():
    out = validate_translation_response(
        {
            "translations": [
                {
                    "id": "r1",
                    "translation": "",
                    "refused": True,
                    "refusalReason": "the explicit one",
                    "reason": "the alias",
                }
            ]
        }
    )
    assert out is not None
    assert out["r1"]["refusalReason"] == "the explicit one"


def test_nulls_from_a_strict_host_read_as_absent():
    out = validate_translation_response(
        {
            "translations": [
                {
                    "id": "r1",
                    "translation": "Hello",
                    "translationNotes": None,
                    "emotion": None,
                    "tone": None,
                    "translationScore": None,
                    "refused": False,
                    "refusalReason": "",
                }
            ]
        }
    )
    assert out is not None
    entry = out["r1"]
    assert (entry["translationNotes"], entry["emotion"], entry["tone"]) == ("", "", "")
    assert entry["translationScore"] == 1.0
    assert entry["refused"] is False


def test_a_null_refused_is_not_a_refusal():
    out = validate_translation_response(
        {"translations": [{"id": "r1", "translation": "Hi", "refused": None, "refusalReason": None}]}
    )
    assert out is not None
    assert out["r1"]["refused"] is False
    assert out["r1"]["refusalReason"] == ""


def test_off_by_default_the_schema_and_prompt_never_mention_refusals():
    assert translation_schema() is TRANSLATION_JSON_SCHEMA
    assert translation_schema(False) is TRANSLATION_JSON_SCHEMA
    assert "refused" not in json_system_prompt(TRANSLATION_JSON_SCHEMA)
    assert "refused" not in json_system_prompt()


def test_on_both_fields_are_required_on_every_region():
    """The setting is the lever that turns the path off, so on means required: there is nothing
    gained by letting the model leave them out, and strict hosts cannot say "optional" anyway."""
    schema = translation_schema(True)
    assert schema is TRANSLATION_REFUSAL_JSON_SCHEMA
    item = schema["properties"]["translations"]["items"]
    plain = TRANSLATION_JSON_SCHEMA["properties"]["translations"]["items"]
    assert set(item["properties"]) - set(plain["properties"]) == {"refused", "refusalReason"}
    assert set(item["required"]) - set(plain["required"]) == {"refused", "refusalReason"}
    assert "refused" not in plain["properties"], "the plain schema is a separate copy"


def test_the_prompt_follows_the_schema():
    """One lever: a schema that asks for `refused` always arrives with the instructions for it."""
    prompt = json_system_prompt(TRANSLATION_REFUSAL_JSON_SCHEMA)
    assert '"refused": false and "refusalReason": ""' in prompt
    assert "NEVER write a refusal" in prompt
    # The nudge must not read as an invitation, or it manufactures the refusals it measures.
    assert "expected in this medium" in prompt
    assert tl.asks_for_refusals(TRANSLATION_REFUSAL_JSON_SCHEMA)
    assert not tl.asks_for_refusals(TRANSLATION_JSON_SCHEMA)
    assert not tl.asks_for_refusals(None)


def test_every_translation_call_site_uses_the_jobs_own_setting():
    """Pinned by source: the contextual and bare call sites sit inside closures a unit test cannot
    reach without standing up the whole page pipeline. A call that ignored the job's setting would
    quietly send the wrong schema."""
    import inspect

    import worker.handlers.translation as handler

    src = inspect.getsource(handler)
    assert src.count("schema = translation_schema(refusal_fields)") == 1
    assert src.count("                schema,\n") == 1, "the contextual batch call"
    assert src.count("response_schema=schema,") == 2, "the Settings snapshot and the bare call"
    assert 'refusal_fields = bool(job_data.get("refusalFields"))' in src
    assert "TL_STRUCTURED_REFUSAL" not in src and "TL_REFUSAL_CHANNEL" not in src


def test_the_strict_form_keeps_the_refusal_fields_non_null():
    """On a strict host the other optional keys become nullable; the two refusal fields must not,
    or the model could skip the question."""
    from worker.services.llm_client import strict_json_schema

    item = strict_json_schema(TRANSLATION_REFUSAL_JSON_SCHEMA)["properties"]["translations"]["items"]
    assert item["properties"]["refused"]["type"] == "boolean"
    assert item["properties"]["refusalReason"]["type"] == "string"
    assert item["properties"]["emotion"]["type"] == ["string", "null"]
    assert item["additionalProperties"] is False


def test_the_environment_no_longer_decides():
    """The switch lives in Settings now. A leftover environment variable must not turn it on."""
    import worker.config as config

    assert not hasattr(config, "TL_REFUSAL_CHANNEL")
    assert not hasattr(config, "QA_VLM_TILED")
