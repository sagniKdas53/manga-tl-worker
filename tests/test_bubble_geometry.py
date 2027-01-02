import cv2
import numpy as np

from worker.services.bubble_geometry import body_outline

# ---------------------------------------------------------------------------
# AUDIT-R7 — mask polygon simplification
# ---------------------------------------------------------------------------


def _jittery_rectangle():
    """A 100x40 rectangle whose edges wobble by a pixel, as a rasterised contour does."""
    points = []
    for x in range(0, 101, 5):
        points.append([x, 0 + (1 if (x // 5) % 2 else 0)])
    for y in range(5, 41, 5):
        points.append([100 - (1 if (y // 5) % 2 else 0), y])
    for x in range(95, -1, -5):
        points.append([x, 40 + (1 if (x // 5) % 2 else 0)])
    for y in range(35, 0, -5):
        points.append([0 + (1 if (y // 5) % 2 else 0), y])
    return points


def test_a_rectangle_comes_back_as_a_rectangle():
    """The reported symptom: a box that should have four handles arriving with dozens."""
    from worker.services.bubble_geometry import simplify_mask_polygon

    points = _jittery_rectangle()
    assert len(points) > 30
    assert len(simplify_mask_polygon(points)) == 4


def test_the_old_relative_tolerance_is_what_made_small_shapes_worst():
    """0.002 * perimeter is sub-pixel on a small plate, so it removed nothing.

    This is the whole bug in one assertion: at the tolerance the pipeline used to apply to this
    shape, the jitter survives; at an absolute 2px it does not.
    """
    import cv2
    import numpy as np

    from worker.services.bubble_geometry import simplify_mask_polygon

    points = _jittery_rectangle()
    contour = np.array(points, dtype=np.float32).reshape(-1, 1, 2)
    old_epsilon = 0.002 * cv2.arcLength(contour, True)
    assert old_epsilon < 1.0, "the old tolerance was below one pixel on a shape this size"
    assert len(cv2.approxPolyDP(contour, old_epsilon, True)) > 20
    assert len(simplify_mask_polygon(points)) == 4


def test_a_balloon_tail_survives_because_it_is_not_jitter():
    """The tolerance that flattens rasterisation noise must not flatten a real feature."""
    import math

    from worker.services.bubble_geometry import simplify_mask_polygon

    circle = [
        [round(50 + 40 * math.cos(a * math.pi / 18)), round(50 + 40 * math.sin(a * math.pi / 18))] for a in range(36)
    ]
    with_tail = [*circle[:9], [110, 50], [95, 70], *circle[9:]]
    simplified = simplify_mask_polygon(with_tail)
    assert any(px >= 105 for px, _ in simplified), "the tail is gone"
    assert len(simplified) < len(with_tail), "nothing was simplified at all"


def test_a_shape_already_minimal_is_left_alone():
    from worker.services.bubble_geometry import simplify_mask_polygon

    square = [[0, 0], [10, 0], [10, 10], [0, 10]]
    assert simplify_mask_polygon(square) == square


def test_junk_input_is_handed_back_rather_than_raising():
    from worker.services.bubble_geometry import simplify_mask_polygon

    assert simplify_mask_polygon(None) is None
    assert simplify_mask_polygon([]) == []
    ragged = [[0, 0], [1], [2, 2, 2]]
    assert simplify_mask_polygon(ragged) == ragged


# A balloon 200 wide and 300 tall, with a tail 20 thick running 150 out of its right side.
TAILED_BALLOON = [
    [100, 100],
    [300, 100],
    [300, 240],
    [450, 250],
    [300, 260],
    [300, 400],
    [100, 400],
]


def _box(polygon):
    return cv2.boundingRect(np.array(polygon, dtype=np.int32))


def test_body_outline_takes_the_tail_off():
    x, y, w, h = _box(body_outline(TAILED_BALLOON, 60, (600, 600)))

    assert (x, y) == (100, 100)
    assert 300 <= x + w <= 306
    assert y + h == 401


def test_body_outline_fills_a_bite_narrower_than_a_letter():
    bitten = [[100, 100], [300, 100], [300, 200], [240, 210], [240, 230], [300, 240], [300, 400], [100, 400]]
    body = np.array(body_outline(bitten, 60, (600, 600)), dtype=np.int32)

    assert cv2.pointPolygonTest(np.array(bitten, dtype=np.int32), (270, 220), False) < 0
    assert cv2.pointPolygonTest(body, (270, 220), False) > 0


def test_body_outline_keeps_the_corners_of_a_balloon_the_page_edge_cuts():
    cut = [[0, 300], [200, 300], [200, 599], [0, 599]]
    body = np.array(body_outline(cut, 60, (600, 600)), dtype=np.int32)

    assert cv2.pointPolygonTest(body, (1, 598), False) >= 0


def test_body_outline_gives_up_when_too_little_is_left():
    strip = [[100, 100], [500, 100], [500, 120], [100, 120]]

    assert body_outline(strip, 60, (600, 600)) is None
    assert body_outline(None, 60, (600, 600)) is None
    assert body_outline(TAILED_BALLOON, 0, (600, 600)) is None
