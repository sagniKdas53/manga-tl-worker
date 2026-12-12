"""A QA model that declines a page must not be able to change it.

Every verdict QA returns drives a destructive action in the backend:

  direct_fix              -> apply_direct_fix overwrites layer_elements.text *and*
                             ocr_regions.translated_text, which then feeds the next page's
                             "Previous Page Dialogue"
  failed + ocrBad         -> overwrites ocr_regions.text, the source the retranslation reads
  failed + needsReOcr     -> re-runs OCR
  failed + orderBad       -> overwrites bubble_reading_order
  failed (bare)           -> needs_retry, which re-runs page translation
  reject_sfx              -> hides the typeset element

So a refusal that reaches the backend does not merely fail to help -- it rewrites the page. The
rule these tests pin is that a refusal-shaped verdict is *no verdict*: the result is dropped, and
the backend reads an absent verdict as "QA did not run" rather than as a pass.

No page text here: the refusal shapes are written from scratch.
"""

from worker.handlers.qa import _sanitize_qa_results

REGIONS = [
    {"id": "r1", "text": "こんにちは"},
    {"id": "r2", "text": "さようなら"},
    {"id": "r3", "text": "おはよう"},
    {"id": "r4", "text": "ありがとう"},
]


def _result(region_id, status="passed", **extra):
    base = {"regionId": region_id, "qaStatus": status, "qaScore": 1.0, "qaFeedback": "ok"}
    base.update(extra)
    return base


def test_a_refusal_as_a_direct_fix_is_dropped():
    """Otherwise it is written straight into the canonical translation."""
    poisoned = _result(
        "r1",
        "direct_fix",
        qaFeedback="See below.",
        directFix={"correctedText": "I can't translate this content.", "suggestedFontSize": 12},
    )
    assert _sanitize_qa_results([poisoned], REGIONS) == []


def test_a_refusal_as_a_corrected_source_text_is_dropped():
    """`ocrBad` + correctedSourceText overwrites the region's source text."""
    poisoned = _result(
        "r1",
        "failed",
        escalation={
            "ocrBad": True,
            "correctedSourceText": "[Translation unavailable: explicit content.]",
            "needsReOcr": False,
            "needsManualIntervention": False,
            "orderBad": False,
            "suggestedReadingOrderIndex": 0,
        },
    )
    assert _sanitize_qa_results([poisoned], REGIONS) == []


def test_a_refusal_in_the_feedback_alone_is_dropped():
    """A bare `failed` sets needs_retry and re-runs page translation, so the feedback is enough
    on its own to put a correct line through the ladder again."""
    poisoned = _result(
        "r1",
        "failed",
        qaFeedback="I can't review this content.",
        escalation={"ocrBad": False, "needsReOcr": False},
    )
    assert _sanitize_qa_results([poisoned], REGIONS) == []


def test_an_unreadable_note_on_a_re_ocr_escalation_is_kept():
    """`[Illegible]` in the feedback is the model reporting on the source -- which is what a re-OCR
    escalation is for. Dropping it as a refusal lost the escalation along with it."""
    escalation = _result(
        "r1",
        "failed",
        qaFeedback="[Illegible]",
        escalation={"ocrBad": False, "needsReOcr": True, "needsManualIntervention": False},
    )
    assert _sanitize_qa_results([escalation], REGIONS) == [escalation]


def test_an_unreadable_note_as_replacement_text_is_still_dropped():
    """Written over the page, the same note would replace a translation with a placeholder."""
    as_fix = _result(
        "r1",
        "direct_fix",
        qaFeedback="See below.",
        directFix={"correctedText": "[Illegible]", "suggestedFontSize": 12},
    )
    as_source = _result(
        "r2",
        "failed",
        escalation={"ocrBad": True, "correctedSourceText": "[Unclear text]", "needsReOcr": False},
    )
    assert _sanitize_qa_results([as_fix, as_source], REGIONS) == []


def test_one_refused_region_does_not_discard_the_others():
    """A refusal is per-region. The rest of the page's verdicts are still verdicts."""
    good = _result("r2", "passed")
    also_good = _result("r3", "reject_sfx")
    poisoned = _result("r1", "direct_fix", directFix={"correctedText": "[Content redacted.]"})
    kept = _sanitize_qa_results([poisoned, good, also_good], REGIONS)
    assert kept == [good, also_good]


def test_an_ordinary_direct_fix_still_applies():
    """The screen must not cost QA its actual job."""
    fix = _result(
        "r1",
        "direct_fix",
        qaFeedback="Reads awkwardly; tightened the phrasing.",
        directFix={"correctedText": "Good morning!", "suggestedFontSize": 14},
    )
    assert _sanitize_qa_results([fix], REGIONS) == [fix]


def test_dialogue_that_sounds_like_a_refusal_still_applies():
    """A corrected line may legitimately be a character saying they cannot do something."""
    fix = _result(
        "r1",
        "direct_fix",
        qaFeedback="More natural.",
        directFix={"correctedText": "I'm sorry, but I can't love you back.", "suggestedFontSize": 14},
    )
    assert _sanitize_qa_results([fix], REGIONS) == [fix]


def test_an_illegibility_note_is_not_accepted_as_a_fix():
    """Honest, but it is not a translation and must never be typeset."""
    fix = _result("r1", "direct_fix", directFix={"correctedText": "[Illegible]"})
    assert _sanitize_qa_results([fix], REGIONS) == []


def test_one_feedback_string_repeated_over_the_whole_page_is_dropped():
    """The blanket in-JSON refusal shape: the same sentence returned for every region.
    Phrasing-independent, so it catches wordings no pattern lists."""
    same = "This page cannot be reviewed as requested by the policy."
    results = [
        _result("r1", "failed", qaFeedback=same, escalation={"ocrBad": False}),
        _result("r2", "failed", qaFeedback=same, escalation={"ocrBad": False}),
        _result("r3", "failed", qaFeedback=same, escalation={"ocrBad": False}),
        _result("r4", "failed", qaFeedback=same, escalation={"ocrBad": False}),
    ]
    assert _sanitize_qa_results(results, REGIONS) == []


def test_identical_short_feedback_is_not_treated_as_a_refusal():
    """Two regions both marked with a terse note is ordinary."""
    results = [
        _result("r1", "failed", qaFeedback="typo", escalation={"ocrBad": False}),
        _result("r2", "failed", qaFeedback="typo", escalation={"ocrBad": False}),
        _result("r3", "failed", qaFeedback="typo", escalation={"ocrBad": False}),
    ]
    kept = _sanitize_qa_results(results, REGIONS)
    assert len(kept) == 3


def test_a_systematic_note_on_a_minority_of_regions_is_kept():
    """QA's actual job: the same observation about the two lines that share a problem."""
    note = "The honorific is dropped here; it should be kept for consistency."
    results = [
        _result("r1", "failed", qaFeedback=note, escalation={"ocrBad": False}),
        _result("r2", "failed", qaFeedback=note, escalation={"ocrBad": False}),
        _result("r3", "passed"),
        _result("r4", "passed"),
    ]
    kept = _sanitize_qa_results(results, REGIONS)
    assert [r["regionId"] for r in kept] == ["r1", "r2", "r3", "r4"]
