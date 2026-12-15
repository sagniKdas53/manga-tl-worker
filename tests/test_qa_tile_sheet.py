"""The tiled vision-QA sheet.

Hybrid and VLM mode both build one image from the full original page beside the full render --
the only transmission in the pipeline that carries a complete plate, since every OCR path sends
region crops. A sheet of per-region crop pairs carries the bubbles and a border instead.

What these pin is the geometry and the honesty of the prompt, not a refusal rate: whether the
sheet is refused less often is a measurement, and the flag stays off until it has been taken.
"""

import inspect

from PIL import Image

from worker.handlers.qa import _tile_sheet, _vlm_qa_prompt

PAGE = (400, 600)


def _regions():
    return [
        {"id": "r1", "bboxX": 10, "bboxY": 20, "bboxW": 80, "bboxH": 40, "text": "あ"},
        {"id": "r2", "bboxX": 200, "bboxY": 300, "bboxW": 60, "bboxH": 50, "text": "い"},
    ]


def _labels():
    return {"r1": "1", "r2": "2"}


def test_the_sheet_is_far_smaller_than_the_page_composite():
    original = Image.new("RGB", PAGE, (255, 255, 255))
    rendered = Image.new("RGB", PAGE, (250, 250, 250))
    sheet, labels = _tile_sheet(original, rendered, _regions(), _labels(), 24)
    assert sheet is not None
    assert labels == ["1", "2"]
    composite_area = (PAGE[0] * 2) * PAGE[1]
    assert sheet.width * sheet.height < composite_area / 2, (
        "the point of the sheet is how much less of the page it carries"
    )


def test_a_region_with_no_usable_box_is_skipped_not_fatal():
    original = Image.new("RGB", PAGE, (255, 255, 255))
    rendered = Image.new("RGB", PAGE, (255, 255, 255))
    regions = [
        *_regions(),
        {"id": "r3", "bboxX": 0, "bboxY": 0, "bboxW": 0, "bboxH": 0},
        {"id": "r4"},
        {"id": "r5", "bboxX": "x", "bboxY": None, "bboxW": 5, "bboxH": 5},
    ]
    sheet, labels = _tile_sheet(original, rendered, regions, _labels(), 8)
    assert sheet is not None
    assert labels == ["1", "2"]


def test_no_usable_region_reports_nothing_so_the_caller_can_fall_back():
    original = Image.new("RGB", PAGE, (255, 255, 255))
    rendered = Image.new("RGB", PAGE, (255, 255, 255))
    sheet, labels = _tile_sheet(original, rendered, [{"id": "r1"}], _labels(), 8)
    assert sheet is None
    assert labels == []


def test_a_box_at_the_page_edge_is_clamped():
    """A margin must not push the crop outside the image."""
    original = Image.new("RGB", PAGE, (255, 255, 255))
    rendered = Image.new("RGB", PAGE, (255, 255, 255))
    edge = [{"id": "r1", "bboxX": 0, "bboxY": 0, "bboxW": PAGE[0], "bboxH": PAGE[1]}]
    sheet, labels = _tile_sheet(original, rendered, edge, _labels(), 50)
    assert sheet is not None
    assert labels == ["1"]


def test_a_render_of_a_different_size_does_not_crop_the_wrong_place():
    """Same box means the same region only when both images are the same page at the same size."""
    original = Image.new("RGB", PAGE, (255, 255, 255))
    rendered = Image.new("RGB", (200, 300), (255, 255, 255))
    sheet, labels = _tile_sheet(original, rendered, _regions(), _labels(), 8)
    assert sheet is not None
    assert labels == ["1", "2"]


def test_the_prompt_says_which_picture_was_sent():
    """Describing two whole pages while sending crops tells the model to check a layout it cannot
    see and to find regions by coordinates that no longer mean anything."""
    targets = [
        {
            "id": "r1",
            "text": "あ",
            "translatedText": "Ah",
            "bboxX": 10,
            "bboxY": 20,
            "bboxW": 80,
            "bboxH": 40,
        }
    ]
    label_by_uuid = {"r1": "1"}

    page_prompt = _vlm_qa_prompt(targets, [], label_by_uuid, tiled=False)
    assert "page (left)" in page_prompt
    assert "sheet of regions" not in page_prompt

    tiled_prompt = _vlm_qa_prompt(targets, [], label_by_uuid, tiled=True)
    assert "sheet of regions" in tiled_prompt
    assert "not the whole page" in tiled_prompt
    assert "page (left)" not in tiled_prompt


def test_rows_are_labelled_with_the_number_the_verdicts_come_back_under(monkeypatch):
    """The label map reads the same in either direction and fails silently when reversed.

    `_region_labels` gives label -> uuid; the sheet needs uuid -> label. Hand it the first and
    every row is labelled "?", so a verdict cannot be matched to the region it is about -- and
    nothing raises. `_maybe_tile` exists so there is one place to get this right; this pins it.
    """
    import worker.handlers.qa as qa

    original = Image.new("RGB", PAGE, (255, 255, 255))
    rendered = Image.new("RGB", PAGE, (255, 255, 255))

    captured = {}
    real = qa._tile_sheet

    def spy(orig, rend, regions, label_map, margin, drawn=None):
        sheet, labels = real(orig, rend, regions, label_map, margin, drawn)
        captured["labels"] = labels
        return sheet, labels

    monkeypatch.setattr(qa, "_tile_sheet", spy)
    encoded, tiled, _skipped = qa._maybe_tile(original, rendered, _regions(), [], _labels(), "page-bytes", crops=True)

    assert tiled is True
    assert encoded != "page-bytes"
    assert captured["labels"] == ["1", "2"], "a row labelled '?' cannot be matched to a verdict"


def test_crops_off_leaves_the_page_bytes_untouched():
    import worker.handlers.qa as qa

    original = Image.new("RGB", PAGE, (255, 255, 255))
    encoded, tiled, skipped = qa._maybe_tile(original, original, _regions(), [], _labels(), "page-bytes")
    assert (encoded, tiled, skipped) == ("page-bytes", False, [])


def test_no_usable_box_falls_back_to_the_page_rather_than_sending_nothing(monkeypatch):
    import worker.handlers.qa as qa

    original = Image.new("RGB", PAGE, (255, 255, 255))
    encoded, tiled, _skipped = qa._maybe_tile(
        original, original, [{"id": "r1"}], [], _labels(), "page-bytes", crops=True
    )
    assert (encoded, tiled, _skipped) == ("page-bytes", False, [])


def test_a_reversed_label_map_falls_back_to_the_page_instead_of_anonymous_crops(monkeypatch):
    """`_region_labels` returns label -> uuid; the sheet needs uuid -> label.

    Both maps are dicts of short strings, so the wrong one type-checks, builds a sheet and
    returns verdicts that cannot be matched to any region. Dropping unlabelled rows turns that
    into the fallback path, which warns and sends the page.
    """
    import worker.handlers.qa as qa

    original = Image.new("RGB", PAGE, (255, 255, 255))
    reversed_map = {label: uuid for uuid, label in _labels().items()}

    encoded, tiled, _skipped = qa._maybe_tile(
        original, original, _regions(), [], reversed_map, "page-bytes", crops=True
    )
    assert (encoded, tiled, _skipped) == ("page-bytes", False, [])


def test_one_labelled_region_among_unlabelled_ones_sends_only_that_row():
    original = Image.new("RGB", PAGE, (255, 255, 255))
    sheet, labels = _tile_sheet(original, original, _regions(), {"r2": "2"}, 8)
    assert sheet is not None
    assert labels == ["2"]


# The uncertain regions -- `cleanup_review`, where cleanup found no glyphs -- are the ones the
# prompt asks the model to classify by looking at the artwork, and the verdict decides whether
# that region's text stays hidden for good. `_translation_qa_regions` excludes them, so a sheet
# built from the translation targets alone shows none of them.

UNCERTAIN = {"id": "u1", "bboxX": 100, "bboxY": 400, "bboxW": 70, "bboxH": 30}


def test_the_sheet_carries_the_uncertain_regions_too():
    original = Image.new("RGB", PAGE, (255, 255, 255))
    labels = {**_labels(), "u1": "3"}
    sheet, tiled = _tile_sheet(original, original, [*_regions(), UNCERTAIN], labels, 8)
    assert sheet is not None
    assert tiled == ["1", "2", "3"], "an uncertain region the prompt asks about must be shown"


def test_maybe_tile_merges_both_lists(monkeypatch):
    import worker.handlers.qa as qa

    original = Image.new("RGB", PAGE, (255, 255, 255))
    labels = {**_labels(), "u1": "3"}

    seen = {}
    real = qa._tile_sheet

    def spy(orig, rend, regions, label_map, margin, drawn=None):
        seen["ids"] = [r.get("id") for r in regions]
        return real(orig, rend, regions, label_map, margin, drawn)

    monkeypatch.setattr(qa, "_tile_sheet", spy)
    encoded, tiled, _skipped = qa._maybe_tile(
        original, original, _regions(), [UNCERTAIN], labels, "page-bytes", crops=True
    )

    assert tiled is True
    assert encoded != "page-bytes"
    assert seen["ids"] == ["r1", "r2", "u1"]


def test_a_region_in_both_lists_is_tiled_once(monkeypatch):
    """They are disjoint by construction today; the merge must not rely on that staying true."""
    import worker.handlers.qa as qa

    original = Image.new("RGB", PAGE, (255, 255, 255))
    regions = _regions()

    seen = {}
    real = qa._tile_sheet

    def spy(orig, rend, rs, label_map, margin, drawn=None):
        seen["ids"] = [r.get("id") for r in rs]
        return real(orig, rend, rs, label_map, margin, drawn)

    monkeypatch.setattr(qa, "_tile_sheet", spy)
    qa._maybe_tile(original, original, regions, [regions[0]], _labels(), "page-bytes", crops=True)
    assert seen["ids"] == ["r1", "r2"]


def test_one_region_it_cannot_show_sends_the_page_instead(monkeypatch):
    """Asking about a region the sheet omits is asking the model to answer blind, and every
    answer is a write. Dropping it from the prompt is no better: an uncertain region with no
    verdict stays hidden anyway. So the sheet is not used at all."""
    import worker.handlers.qa as qa

    original = Image.new("RGB", PAGE, (255, 255, 255))
    unusable = {"id": "u2", "bboxX": 0, "bboxY": 0, "bboxW": 0, "bboxH": 0}
    labels = {**_labels(), "u2": "3"}

    encoded, tiled, _skipped = qa._maybe_tile(
        original, original, _regions(), [unusable], labels, "page-bytes", crops=True
    )
    assert (encoded, tiled, _skipped) == ("page-bytes", False, [])


def test_an_unlabelled_asked_about_region_also_sends_the_page(monkeypatch):
    import worker.handlers.qa as qa

    original = Image.new("RGB", PAGE, (255, 255, 255))
    encoded, tiled, _skipped = qa._maybe_tile(
        original, original, _regions(), [UNCERTAIN], _labels(), "page-bytes", crops=True
    )
    assert (encoded, tiled, _skipped) == ("page-bytes", False, [])


def test_the_tiled_prompt_does_not_claim_the_sheet_shows_only_what_it_asks_about():
    """A retry rung narrows its region list but reuses the sheet, so the sheet is a superset."""
    targets = [
        {"id": "r1", "text": "\u3042", "translatedText": "Ah", "bboxX": 10, "bboxY": 20, "bboxW": 80, "bboxH": 40}
    ]
    prompt = _vlm_qa_prompt(targets, [], {"r1": "1"}, tiled=True)
    assert "may show rows you are not asked about" in prompt
    assert "only the regions listed below, not the whole page" not in prompt


def test_rows_pack_into_columns_so_the_long_edge_stays_near_the_page():
    """A single column measured 670x6385 for a 30-region page: as many pixels as the composite
    and a long edge four times the page's own. Providers cap the long edge, so that strip came
    back downscaled far enough that the labels the verdicts must cite were unreadable."""
    page = (1200, 1800)
    original = Image.new("RGB", page, (255, 255, 255))
    regions, labels = [], {}
    for i in range(30):
        regions.append({"id": f"r{i}", "bboxX": 40, "bboxY": 40 + (i * 50) % 1600, "bboxW": 200, "bboxH": 150})
        labels[f"r{i}"] = str(i + 1)

    sheet, tiled = _tile_sheet(original, original, regions, labels, 24)
    assert sheet is not None
    assert len(tiled) == 30
    assert sheet.height <= page[1] + 200, f"a {sheet.width}x{sheet.height} strip gets downscaled"
    assert sheet.width > sheet.height / 4, "one tall column is what the packing exists to avoid"


def test_a_region_taller_than_the_page_still_gets_a_row():
    """The column bound must not drop a cell it cannot fit."""
    original = Image.new("RGB", (200, 200), (255, 255, 255))
    tall = [{"id": "r1", "bboxX": 0, "bboxY": 0, "bboxW": 200, "bboxH": 200}]
    sheet, tiled = _tile_sheet(original, original, tall, {"r1": "1"}, 40)
    assert sheet is not None
    assert tiled == ["1"]


def test_labels_are_drawn_large_enough_to_survive_a_downscale():
    """At the old fixed 11 px a 30-region sheet's labels came back under 3 px tall."""
    import worker.handlers.qa as qa

    src = inspect.getsource(qa._tile_sheet)
    assert "load_default(size=label_px)" in src
    assert "label_px = 28" in src


def test_page_shown_counts_overlapping_boxes_once():
    """Summed areas would exceed the page and read as more coverage than there is."""
    import worker.handlers.qa as qa

    original = Image.new("RGB", (100, 100), (255, 255, 255))
    same = [
        {"id": "a", "bboxX": 0, "bboxY": 0, "bboxW": 50, "bboxH": 50},
        {"id": "b", "bboxX": 0, "bboxY": 0, "bboxW": 50, "bboxH": 50},
        {"id": "c", "bboxX": 0, "bboxY": 0, "bboxW": 50, "bboxH": 50},
    ]
    shown = qa._page_shown(original, same, 0)
    assert 0.2 < shown < 0.3, f"three copies of a quarter-page box cover a quarter, got {shown}"


def test_page_shown_is_one_when_the_crops_cover_everything():
    import worker.handlers.qa as qa

    original = Image.new("RGB", (100, 100), (255, 255, 255))
    whole = [{"id": "a", "bboxX": 0, "bboxY": 0, "bboxW": 100, "bboxH": 100}]
    assert qa._page_shown(original, whole, 0) == 1.0
    assert qa._page_shown(original, [], 0) == 0.0


# With `qaSkipUncroppable` on, a region the sheet cannot show is left out of vision QA instead of
# sending the whole page, and reported so the backend can flag it for a person.


def test_crop_box_names_each_way_a_region_cannot_be_cropped():
    import worker.handlers.qa as qa

    original = Image.new("RGB", PAGE, (255, 255, 255))
    labels = {"a": "1", "b": "2", "c": "3", "d": "4", "e": "5"}
    cases = {
        "its box is missing or not a number": {"id": "a", "bboxX": None, "bboxY": 0, "bboxW": 10, "bboxH": 10},
        "its box has no area": {"id": "b", "bboxX": 10, "bboxY": 10, "bboxW": 0, "bboxH": 10},
        "its box lies outside the page": {"id": "c", "bboxX": 5000, "bboxY": 5000, "bboxW": 10, "bboxH": 10},
        "it has no region number to answer under": {"id": "z", "bboxX": 10, "bboxY": 10, "bboxW": 10, "bboxH": 10},
    }
    for reason, region in cases.items():
        cropped, got = qa._crop_box(region, original, labels, 8)
        assert cropped is None
        assert got == reason
    cropped, reason = qa._crop_box({"id": "e", "bboxX": 10, "bboxY": 10, "bboxW": 10, "bboxH": 10}, original, labels, 8)
    assert reason is None
    assert cropped is not None and cropped[1] == "5"


def test_skip_leaves_the_uncroppable_region_out_and_sends_the_rest():
    import worker.handlers.qa as qa

    original = Image.new("RGB", PAGE, (255, 255, 255))
    unusable = {"id": "u2", "bboxX": 0, "bboxY": 0, "bboxW": 0, "bboxH": 0}
    labels = {**_labels(), "u2": "3"}
    encoded, tiled, skipped = qa._maybe_tile(
        original, original, _regions(), [unusable], labels, "page-bytes", crops=True, skip_uncroppable=True
    )
    assert tiled is True
    assert encoded not in (None, "page-bytes"), "the sheet of the other regions is sent"
    assert skipped == [{"regionId": "u2", "reason": "its box has no area"}]


def test_skip_with_nothing_croppable_sends_nothing():
    import worker.handlers.qa as qa

    original = Image.new("RGB", PAGE, (255, 255, 255))
    encoded, tiled, skipped = qa._maybe_tile(
        original, original, [{"id": "r1"}], [], _labels(), "page-bytes", crops=True, skip_uncroppable=True
    )
    assert (encoded, tiled) == (None, False), "no page and no sheet: there is nothing to judge"
    assert [entry["regionId"] for entry in skipped] == ["r1"]


def test_skip_has_no_effect_with_crops_off():
    import worker.handlers.qa as qa

    original = Image.new("RGB", PAGE, (255, 255, 255))
    result = qa._maybe_tile(
        original, original, [{"id": "r1"}], [], _labels(), "page-bytes", crops=False, skip_uncroppable=True
    )
    assert result == ("page-bytes", False, [])


def test_skipped_regions_leave_every_list_downstream():
    """A list that kept a skipped region would report it as a missing verdict, and the backend
    would reject the whole page."""
    import worker.handlers.qa as qa

    regions = _regions()
    skipped = [{"regionId": "r2", "reason": "its box has no area"}]
    targets, uncertain = qa._without_skipped(regions, [UNCERTAIN], skipped)
    assert [r["id"] for r in targets] == ["r1"]
    assert [r["id"] for r in uncertain] == ["u1"]
    accounting = qa._qa_accounting({}, [], targets, judged=False, skipped=skipped)
    assert accounting["qaTargetIds"] == ["r1"]
    assert accounting["qaSkipped"] == skipped
    assert accounting["qaResponseIntegrity"]["errors"] == ["missing verdict for r1"]
    assert "qaSkipped" not in qa._qa_accounting({}, [], targets, judged=False)


# `_drop_agreeing_feedback`: one note repeated over most of the page is a blanket refusal; the
# same note on a few regions is QA doing its job.


def _verdicts(failed, passed, note="Honorifics are inconsistent with earlier pages."):
    results, regions = [], []
    for i in range(failed + passed):
        regions.append({"id": f"r{i}", "text": f"源{i}"})
        status = "failed" if i < failed else "passed"
        results.append({"regionId": f"r{i}", "qaStatus": status, "qaFeedback": note if status == "failed" else ""})
    return results, regions


def test_a_shared_note_on_a_few_regions_is_kept():
    import worker.handlers.qa as qa

    results, regions = _verdicts(failed=3, passed=7)
    kept = qa._drop_agreeing_feedback(results, regions)
    assert len(kept) == 10, "three real failures on a ten-region page are QA doing its job"


def test_a_shared_note_on_most_of_the_page_is_dropped():
    import worker.handlers.qa as qa

    results, regions = _verdicts(failed=8, passed=2)
    kept = qa._drop_agreeing_feedback(results, regions)
    assert [r["regionId"] for r in kept] == ["r8", "r9"], "the blanket note goes, the passes stay"


def test_the_crop_takes_in_the_drawn_english_and_the_balloon():
    """A narrow source column is laid out in English across the whole balloon. Cropped to the
    column, the sides of the English were cut off and QA reported text running out of the bubble
    on every region it flagged for fit (2026-12-15)."""
    import worker.handlers.qa as qa

    original = Image.new("RGB", PAGE, (255, 255, 255))
    column = {"id": "a", "bboxX": 100, "bboxY": 50, "bboxW": 30, "bboxH": 120}
    alone, _ = qa._crop_box(column, original, {"a": "1"}, 8)
    assert alone is not None and alone[0] == (92, 42, 138, 178)

    drawn = qa._drawn_extents(
        [
            {
                "regionId": "a",
                "layerType": "translation",
                "visible": True,
                "layerVisible": True,
                "text": "Hello",
                "x": 70.5,
                "y": 60,
                "maxWidth": 90,
                "maxHeight": 100,
            },
            # Hidden, empty and OCR-layer elements say nothing about what is drawn.
            {
                "regionId": "a",
                "layerType": "translation",
                "visible": False,
                "text": "Old",
                "x": 0,
                "y": 0,
                "maxWidth": 400,
                "maxHeight": 400,
            },
            {
                "regionId": "a",
                "layerType": "translation",
                "visible": True,
                "text": " ",
                "x": 0,
                "y": 0,
                "maxWidth": 400,
                "maxHeight": 400,
            },
            {
                "regionId": "a",
                "layerType": "ocr",
                "visible": True,
                "text": "あ",
                "x": 0,
                "y": 0,
                "maxWidth": 400,
                "maxHeight": 400,
            },
        ]
    )
    assert drawn == {"a": (70.5, 60.0, 160.5, 160.0)}
    with_english, _ = qa._crop_box(column, original, {"a": "1"}, 8, drawn)
    assert with_english is not None and with_english[0] == (62, 42, 169, 178)

    in_balloon = {**column, "bubbleX": 60, "bubbleY": 30, "bubbleW": 120, "bubbleH": 170}
    whole, _ = qa._crop_box(in_balloon, original, {"a": "1"}, 8, drawn)
    assert whole is not None and whole[0] == (52, 22, 188, 208)

    # A balloon that does not touch the text belongs to another region.
    elsewhere = {**column, "bubbleX": 300, "bubbleY": 300, "bubbleW": 50, "bubbleH": 50}
    assert qa._crop_box(elsewhere, original, {"a": "1"}, 8)[0] == alone


def test_a_turned_element_counts_by_the_upright_box_around_it():
    import worker.handlers.qa as qa

    drawn = qa._drawn_extents(
        [
            {
                "regionId": "a",
                "layerType": "Translation",
                "text": "Hi",
                "x": 0,
                "y": 0,
                "maxWidth": 100,
                "maxHeight": 20,
                "rotation": 90,
            }
        ]
    )
    x0, y0, x1, y1 = drawn["a"]
    assert (round(x0), round(y0), round(x1), round(y1)) == (40, -40, 60, 60)


def test_the_sheet_uses_the_drawn_boxes(monkeypatch):
    import worker.handlers.qa as qa

    original = Image.new("RGB", PAGE, (255, 255, 255))
    column = {"id": "a", "bboxX": 100, "bboxY": 50, "bboxW": 30, "bboxH": 120}
    element = {
        "regionId": "a",
        "layerType": "translation",
        "text": "Hello",
        "x": 70,
        "y": 60,
        "maxWidth": 90,
        "maxHeight": 100,
    }
    seen = []
    real = qa._tile_sheet

    def spy(*args, **kwargs):
        seen.append(args[5] if len(args) > 5 else kwargs.get("drawn"))
        return real(*args, **kwargs)

    monkeypatch.setattr(qa, "_tile_sheet", spy)
    _, tiled, _ = qa._maybe_tile(
        original, original, [column], [], {"a": "1"}, "page-bytes", crops=True, layer_elements=[element]
    )
    assert tiled is True
    assert seen == [{"a": (70.0, 60.0, 160.0, 160.0)}]
