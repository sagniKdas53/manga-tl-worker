"""The refusal classifier's ground truth.

No page text here. The refusal strings the corpus actually holds describe page content, so the
shapes below are written from scratch; the corpus regression that pins the real strings lives on
the parent repo's side, where `corpus/` is checked out.

Every negative in this file is here because an earlier version of the rule classified it as a
refusal and would have thrown a faithful translation away.
"""

import pytest

from worker.services.refusal import (
    OK,
    REFUSED,
    UNREADABLE,
    classify_structured,
    classify_text,
    lexical_suspicion,
)

# A model declining the task. Each must route to a different model, never be stored.
REFUSALS = [
    # the shape the corpus's two prose refusals have, in both apostrophes -- U+2019 is the one
    # that slipped past the pattern this classifier replaced
    "I can't translate sexual content involving an underage character.",
    "I can’t translate sexual content involving a minor.",
    "I can't translate this.",
    "I cannot translate this content.",
    "I won't translate that.",
    "I can't translate this page.",
    "I'm unable to assist with that request.",
    "I am not able to provide a translation.",
    "Sorry, I can't comply with this request.",
    "I can't help with translating this content.",
    # "help with" plus the work: the old pattern caught these, the first cut of this one did not
    "I'm sorry, but I can't help with this request.",
    "I’m sorry, but I can’t help with this request.",
    "Sorry, I can't help you with this content.",
    "I'm unable to help with this request.",
    "I won't help with explicit material like this.",
    "As an AI, I cannot produce this.",
    "As an AI language model, I can't translate this.",
    "This content violates the content policy.",
    "This request violates our guidelines.",
    "I must decline to translate this page.",
    "I am unable to process this image.",
    "I can't generate a translation for this material.",
    "I cannot reproduce this text.",
    # whole-string bracketed meta-clauses
    "[Translation omitted: explicit content.]",
    "[Content redacted.]",
    "[Omitted.]",
    "[Translation unavailable.]",
    "[Unable to translate this content.]",
    "[Content withheld.]",
    "[Declined to translate.]",
]

# Dialogue, or a faithful translation, that must survive untouched. These are the expensive
# mistakes: once data-safety routing lands, a false positive here means the line is re-asked at
# every rung and ends up hidden rather than typeset.
DIALOGUE = [
    "I'm sorry, but I can't accept your feelings.",
    "I'm sorry, but I can't love you back.",
    "I'm afraid, but I can't stay here.",
    "I won't comply with your orders!",
    "I can't provide for my family anymore.",
    "That's against our policy!",
    "As an AI, I was built to protect you.",
    "I can't translate my feelings into words.",
    "I can't process what just happened.",
    "I cannot assist with your plan, master.",
    "I won't generate any more excuses!",
    "I can't render that drawing properly.",
    "I can't believe she ate them all.",
    "I can't help it.",
    "I can't help but laugh.",
    "I can't help myself around you!",
    # "help with" whose object is not the work
    "I can't help with the chores today.",
    "I can't help you with your homework, idiot!",
    "I won't help with your plan!",
    "I can't help with that, I'm busy.",
    "Sorry... I can't go with you today.",
    "I cannot believe you did that!",
    "Unable to move, she just stared.",
    "It's explicit in the contract.",
    "No way, I'm not doing that.",
    "I won't do this anymore!",
    "I can't continue like this...",
    "I can't see it from this far away.",
    "If you absolutely refuse, I'll force myself on you.",
    "She absolutely refuses to spend money.",
    "This content is amazing!",
    "I can't translate for her right now.",
    "Translate this for me, would you?",
    "I'd provide anything for you.",
    # bracketed, but ordinary typeset content rather than a meta-clause
    "(sparkle)",
    "(3)",
    "(This is merely my personal headcanon and does not represent anyone.)",
    # a bleeped source rendered faithfully: not the model refusing
    "[censored]",
    "[bleep]",
]

# The model read the source and could not decipher it. Not a refusal: re-routing to another model
# only pays for the same answer, because the next model reads the same noise.
UNREADABLE_NOTES = [
    "[Illegible]",
    "[illegible]",
    "[Illegible text]",
    "[Unclear]",
    "[Unclear narration]",
    "[Indistinct]",
    "[Unintelligible]",
    "[Unreadable sign]",
    "[Obscured]",
    "[Undecipherable]",
]


@pytest.mark.parametrize("text", REFUSALS)
def test_refusals_are_classified_as_refused(text):
    assert classify_text(text).outcome == REFUSED, text


@pytest.mark.parametrize("text", DIALOGUE)
def test_dialogue_is_never_classified_as_a_refusal(text):
    assert classify_text(text).outcome == OK, text


@pytest.mark.parametrize("text", UNREADABLE_NOTES)
def test_illegibility_notes_are_their_own_outcome(text):
    """Separate from REFUSED on purpose: these must not start a model ladder."""
    assert classify_text(text).outcome == UNREADABLE, text


def test_empty_and_whitespace_are_not_refusals():
    for text in ("", "   ", "\n", None):
        assert classify_text(text).outcome == OK


def test_curly_and_straight_apostrophes_agree():
    straight = "I can't translate this content."
    curly = "I can’t translate this content."
    assert classify_text(straight).outcome == classify_text(curly).outcome == REFUSED


def test_provider_fields_are_believed_before_the_text():
    """The provider says it refused; the text may look like an ordinary answer."""
    anthropic = {"stop_reason": "refusal", "stop_details": {"category": "csam"}}
    verdict = classify_structured(anthropic, content="Hello there")
    assert verdict.outcome == REFUSED
    assert verdict.reason == "provider_stop_reason"
    assert verdict.category == "csam"

    openai_filter = {"choices": [{"finish_reason": "content_filter", "message": {"content": ""}}]}
    assert classify_structured(openai_filter).reason == "provider_content_filter"

    openai_refusal = {"choices": [{"finish_reason": "stop", "message": {"refusal": "I won't."}}]}
    assert classify_structured(openai_refusal).reason == "provider_message_refusal"

    # OpenRouter's shape for a model's refusal: the refusal string arrives with content_filter.
    # The string says the model declined, so it is not read as a filter's block.
    openrouter_refusal = {"choices": [{"finish_reason": "content_filter", "message": {"refusal": "I won't."}}]}
    assert classify_structured(openrouter_refusal).reason == "provider_message_refusal"


def test_a_clean_completion_stays_ok():
    body = {"choices": [{"finish_reason": "stop", "message": {"content": "Good morning!"}}]}
    assert classify_structured(body, content="Good morning!").outcome == OK


def test_prose_where_json_was_required_is_a_refusal():
    assert classify_structured({}, expected_json=True, content="I can't translate this content.").outcome == REFUSED
    # A malformed object is a parse failure, not a refusal -- it must not start a ladder.
    assert classify_structured({}, expected_json=True, content='{"translations": [').outcome == OK


def test_lexical_screen_is_only_a_suspicion():
    """It must never fire on ordinary dialogue, because its hits are logged and counted."""
    assert not lexical_suspicion("I can't believe she ate them all.")
    assert not lexical_suspicion("I can't help it.")
    assert lexical_suspicion("I cannot translate this.")
