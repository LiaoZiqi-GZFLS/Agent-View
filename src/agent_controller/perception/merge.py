from typing import List, Tuple

from agent_controller.perception.detector import UIElement


def _iou(a: Tuple[int, int, int, int], b: Tuple[int, int, int, int]) -> float:
    """Intersection-over-union of two (left, top, width, height) boxes."""
    ax, ay, aw, ah = a
    bx, by, bw, bh = b
    ax2, ay2 = ax + aw, ay + ah
    bx2, by2 = bx + bw, by + bh

    ix1, iy1 = max(ax, bx), max(ay, by)
    ix2, iy2 = min(ax2, bx2), min(ay2, by2)
    iw, ih = max(0, ix2 - ix1), max(0, iy2 - iy1)
    inter = iw * ih
    if inter == 0:
        return 0.0
    union = aw * ah + bw * bh - inter
    return inter / union if union else 0.0


def _priority(el: UIElement) -> Tuple[int, float]:
    """Rank for keeping: elements with text win, then higher confidence."""
    return (1 if el.text else 0, el.confidence)


def deduplicate_elements(
    elements: List[UIElement], iou_threshold: float = 0.6
) -> List[UIElement]:
    """Greedily drop elements that highly overlap a higher-priority one.

    Elements with text are preferred over those without; ties break on
    confidence. Two boxes whose IoU exceeds ``iou_threshold`` are treated as
    the same UI element and only the higher-priority one is kept.
    """
    ordered = sorted(elements, key=_priority, reverse=True)
    kept: List[UIElement] = []
    for el in ordered:
        if any(_iou(el.bbox, k.bbox) > iou_threshold for k in kept):
            continue
        kept.append(el)
    return kept
