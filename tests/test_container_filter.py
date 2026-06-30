"""Tests for OpenCV container detection and filtering.

The container detector proposes large rectangular regions (panels, dialogs,
toolbars) via Canny + contours, then keeps only candidates that pass all four
filters: area ratio, aspect ratio, edge strength, and internal-element
validation (must contain at least one non-container v1 element).
"""

import numpy as np
import pytest
from PIL import Image

from agent_controller.perception.containers import (
    _area,
    _is_inside,
    _iou,
    detect_containers,
)
from agent_controller.perception.detector import UIElement


def _panel_image(size=(800, 600), panel=(100, 80, 400, 300)):
    """White image with a single solid black rectangle outline (a panel)."""
    arr = np.full((size[1], size[0], 3), 255, dtype=np.uint8)
    x, y, w, h = panel
    # Thick border so Canny picks up strong edges around the perimeter.
    cv_thick = 4
    arr[y : y + h, x : x + cv_thick] = 0
    arr[y : y + h, x + w - cv_thick : x + w] = 0
    arr[y : y + cv_thick, x : x + w] = 0
    arr[y + h - cv_thick : y + h, x : x + w] = 0
    return Image.fromarray(arr)


def _inside_element(panel=(100, 80, 400, 300)):
    """A non-container element that sits inside the panel region."""
    x, y, w, h = panel
    return UIElement(
        type="button",
        bbox=(x + 40, y + 40, 80, 30),
        confidence=0.9,
        text="OK",
    )


# --- helper unit tests -------------------------------------------------------


def test_area_computes_width_times_height():
    assert _area((0, 0, 10, 20)) == 200


def test_iou_identical_boxes_is_one():
    box = (0, 0, 100, 100)
    assert _iou(box, box) == pytest.approx(1.0)


def test_iou_disjoint_boxes_is_zero():
    assert _iou((0, 0, 10, 10), (100, 100, 10, 10)) == 0.0


def test_is_inside_true_when_contained():
    outer = (0, 0, 100, 100)
    inner = (10, 10, 20, 20)
    assert _is_inside(inner, outer) is True


def test_is_inside_false_when_outside():
    outer = (0, 0, 100, 100)
    inner = (200, 200, 20, 20)
    assert _is_inside(inner, outer) is False


# --- detect_containers behavior ---------------------------------------------


def test_reasonable_panel_is_kept():
    panel = (100, 80, 400, 300)
    image = _panel_image(panel=panel)
    existing = [_inside_element(panel)]
    containers = detect_containers(image, existing)
    assert len(containers) >= 1
    assert all(c.type == "container" for c in containers)
    # The detected container should roughly cover the drawn panel.
    assert any(_iou(c.bbox, panel) > 0.5 for c in containers)


def test_tiny_box_is_rejected():
    # A tiny panel falls below perception_container_min_area_ratio.
    panel = (10, 10, 12, 12)
    image = _panel_image(size=(800, 600), panel=panel)
    existing = [
        UIElement(type="button", bbox=(11, 11, 4, 4), confidence=0.9, text="x")
    ]
    containers = detect_containers(image, existing)
    assert containers == []


def test_fullscreen_box_is_rejected():
    # A panel covering essentially the whole screen exceeds max_area_ratio.
    size = (800, 600)
    panel = (2, 2, size[0] - 4, size[1] - 4)
    image = _panel_image(size=size, panel=panel)
    existing = [_inside_element(panel)]
    containers = detect_containers(image, existing)
    assert containers == []


def test_extreme_aspect_is_rejected():
    # A long thin sliver violates the aspect-ratio bounds.
    size = (800, 600)
    panel = (10, 280, 760, 6)
    image = _panel_image(size=size, panel=panel)
    existing = [
        UIElement(type="button", bbox=(20, 281, 30, 4), confidence=0.9, text="x")
    ]
    containers = detect_containers(image, existing)
    assert containers == []


def test_panel_without_internal_element_is_rejected():
    # A valid-looking panel with no non-container element inside fails the
    # internal-element validation filter.
    panel = (100, 80, 400, 300)
    image = _panel_image(panel=panel)
    far_outside = UIElement(
        type="button", bbox=(700, 550, 40, 20), confidence=0.9, text="x"
    )
    containers = detect_containers(image, [far_outside])
    assert containers == []


def test_bad_image_returns_empty():
    # A degenerate (None / non-image) input degrades to an empty list.
    assert detect_containers(None, []) == []


def test_blank_image_returns_empty():
    # No edges at all -> no contours -> no containers.
    blank = Image.fromarray(np.full((600, 800, 3), 255, dtype=np.uint8))
    assert detect_containers(blank, [_inside_element()]) == []


def test_low_edge_strength_is_rejected():
    # A large low-contrast region (barely darker than background) produces a
    # bounding contour but almost no Canny edge response, so it fails the
    # edge-strength filter.
    arr = np.full((600, 800, 3), 250, dtype=np.uint8)
    x, y, w, h = 100, 80, 400, 300
    arr[y : y + h, x : x + w] = 245
    image = Image.fromarray(arr)
    existing = [_inside_element(panel=(x, y, w, h))]
    assert detect_containers(image, existing) == []


def test_double_walled_border_deduped_to_single_container():
    # Two concentric panel borders should not produce stacked containers.
    arr = np.full((600, 800, 3), 255, dtype=np.uint8)
    for x, y, w, h in [(100, 80, 400, 300), (104, 84, 392, 292)]:
        thick = 4
        arr[y : y + h, x : x + thick] = 0
        arr[y : y + h, x + w - thick : x + w] = 0
        arr[y : y + thick, x : x + w] = 0
        arr[y + h - thick : y + h, x : x + w] = 0
    image = Image.fromarray(arr)
    existing = [_inside_element(panel=(100, 80, 400, 300))]
    containers = detect_containers(image, existing)
    assert len(containers) == 1
