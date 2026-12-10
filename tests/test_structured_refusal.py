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
from tests.test_redo_pipeline import get_dummy_image_bytes
from worker.handlers.redo import process_region_redo
from worker.services.translation import (
    TRANSLATION_JSON_SCHEMA,
    TRANSLATION_REFUSAL_JSON_SCHEMA,
    json_system_prompt,
    translation_schema,
    validate_translation_response,
)


def test_the_channel_is_off_by_default():
    assert tl.TL_REFUSAL_CHANNEL == "off"
    assert translation_schema() is TRANSLATION_JSON_SCHEMA
    assert "refused" not in json_system_prompt()


def test_on_it_swaps_the_schema_and_appends_the_instructions(monkeypatch):
    monkeypatch.setattr(tl, "TL_REFUSAL_CHANNEL", "optional")
    assert translation_schema() is TRANSLATION_REFUSAL_JSON_SCHEMA
    prompt = json_system_prompt()
    assert '"refused": true' in prompt
    assert "refusalReason" in prompt
    # The nudge must not read as an invitation, or it manufactures the refusals it was added to
    # diagnose. It has to say the content is expected and that declining is the last resort.
    assert "expected in this medium" in prompt
    assert "NEVER write a refusal" in prompt


def test_the_refusal_schema_differs_from_the_plain_one_only_by_the_refusal_keys():
    plain = TRANSLATION_JSON_SCHEMA["properties"]["translations"]["items"]
    withch = TRANSLATION_REFUSAL_JSON_SCHEMA["properties"]["translations"]["items"]
    assert set(withch["properties"]) - set(plain["properties"]) == {
        "refused",
        "refusalReason",
        "reason",
    }
    assert withch["required"] == plain["required"], "neither new key may become required"
    # A deepcopy, so editing one must not reach the other.
    assert "refused" not in plain["properties"]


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
@patch("worker.handlers.redo.translate_text")
@patch("worker.handlers.redo.requests.get")
@patch("worker.handlers.redo.requests.post")
def test_a_refused_redo_says_so_in_its_callback(mock_post, mock_get, mock_translate, mock_download):
    """A refused redo and a timed-out redo both leave the region's previous text in place and look
    identical in the Reader. Only the reported reason tells the user whether to pick a different
    model or simply try again."""
    from worker.services.refusal import REFUSED, UNREADABLE, Verdict

    cases = [
        (Verdict(REFUSED, "declared_refusal", "it felt explicit"), "refused", "it felt explicit"),
        (Verdict(UNREADABLE, "illegible"), "unreadable", None),
        (None, "unavailable", None),
    ]
    for verdict, expect_reason, expect_detail in cases:
        mock_get.reset_mock()
        mock_post.reset_mock()
        mock_translate.reset_mock()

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

        def translate(*args, outcome=None, _verdict=verdict, **kwargs):
            # Bound as a default so each pass of the loop keeps its own verdict (ruff B023):
            # a late-binding closure would have reported the last case's verdict for all three.
            if outcome is not None and _verdict is not None:
                outcome["verdict"] = _verdict
            return None

        mock_translate.side_effect = translate

        process_region_redo({"imageId": "image-uuid-1", "regionId": "region-uuid-1", "redoType": "translation"})

        mock_post.assert_called_once()
        payload = mock_post.call_args[1]["json"]
        assert payload["translationFailed"] is True
        assert payload.get("failureReason") == expect_reason, (
            f"a {expect_reason} redo must report that, not {payload.get('failureReason')!r}"
        )
        if expect_detail:
            assert expect_detail in (payload.get("refusalDetail") or "")
        # Nothing may be reported as text: the backend keeps the region's previous translation
        # only because this attempt sends none.
        assert "translatedText" not in payload


def test_the_handler_sends_the_schema_in_force_not_a_hardcoded_one(monkeypatch):
    """The flag has to reach the provider, not just the prompt.

    Both batch call sites passed the shipping constant directly. With the flag on, the prompt then
    told the model about `refused` while the schema still had no such property -- under
    `strict: true` that is a schema the model is forbidden to satisfy. The call sites have to ask
    which schema is in force.
    """
    import worker.handlers.translation as handler

    assert handler.translation_schema is tl.translation_schema, (
        "the handler must import the selector, not a fixed schema"
    )

    monkeypatch.setattr(tl, "TL_REFUSAL_CHANNEL", "optional")
    sent = tl.translation_schema()
    assert "refused" in sent["properties"]["translations"]["items"]["properties"]

    monkeypatch.setattr(tl, "TL_REFUSAL_CHANNEL", "off")
    sent = tl.translation_schema()
    assert "refused" not in sent["properties"]["translations"]["items"]["properties"]


def test_both_batch_call_sites_ask_for_the_schema_in_force():
    """Pinned by source, because the call sites sit inside nested closures that a unit test
    cannot reach without standing up the whole page pipeline."""
    import inspect

    src = inspect.getsource(__import__("worker.handlers.translation", fromlist=["x"]))
    assert "TRANSLATION_JSON_SCHEMA" not in src, (
        "a call site still passes the shipping schema directly, so the flag cannot take effect"
    )
    assert src.count("translation_schema(),") == 2, (
        "both the batch call and the retry call must ask for the schema in force"
    )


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


def test_the_flag_reads_three_settings_and_keeps_the_old_spelling():
    from worker.config import _refusal_channel

    assert _refusal_channel("required") == "required"
    assert _refusal_channel(" Required ") == "required"
    for optional in ("optional", "true", "1", "yes", "on"):
        assert _refusal_channel(optional) == "optional", optional
    for off in ("off", "false", "0", "", "nonsense"):
        assert _refusal_channel(off) == "off", off


def test_the_required_arm_asks_for_both_fields_on_every_region(monkeypatch):
    monkeypatch.setattr(tl, "TL_REFUSAL_CHANNEL", "required")
    item = translation_schema()["properties"]["translations"]["items"]
    assert {"refused", "refusalReason"} <= set(item["required"])
    assert "reason" not in item["properties"], "no second reason field to fill on every line"
    plain = TRANSLATION_JSON_SCHEMA["properties"]["translations"]["items"]
    assert "refused" not in plain["required"], "the shipping schema is untouched"
    prompt = json_system_prompt()
    assert '"refused": false and "refusalReason": ""' in prompt
    assert "expected in this medium" in prompt, "the nudge against declining stays"
    assert tl.refusal_channel() == "required"


def test_the_required_arm_strict_form_keeps_the_refusal_fields_non_null():
    """On a strict host the other optional keys become nullable; the two refusal fields must not,
    or "required" would quietly allow the model to skip the question."""
    from worker.services.llm_client import strict_json_schema

    item = strict_json_schema(tl.TRANSLATION_REFUSAL_REQUIRED_JSON_SCHEMA)["properties"]["translations"]["items"]
    assert item["properties"]["refused"]["type"] == "boolean"
    assert item["properties"]["refusalReason"]["type"] == "string"
    assert item["properties"]["emotion"]["type"] == ["string", "null"]
    assert item["additionalProperties"] is False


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
