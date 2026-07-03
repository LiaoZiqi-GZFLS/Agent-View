from typing import List, Optional, Set, Tuple

from agent_controller.perception.detector import UIElement


# Maximum distance (in pixels) for a text region to be considered the label of an
# icon or other non-text element. The text box must sit within this horizontal
# margin of the element's center and within this vertical range below it.
_LABEL_H_MARGIN = 40
_LABEL_V_BELOW = 50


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


def _is_below_label(source: UIElement, candidate: UIElement) -> bool:
    """Return True if ``candidate`` looks like a text label for ``source``.

    A label sits directly below the source element, horizontally centered with
    a small margin, and has text content while the source does not.
    """
    if not candidate.text:
        return False
    if source.text:
        return False
    sx, sy, sw, sh = source.bbox
    cx, cy, cw, ch = candidate.bbox
    sx_center = sx + sw / 2
    cx_center = cx + cw / 2
    # Horizontally aligned within margin.
    if abs(sx_center - cx_center) > _LABEL_H_MARGIN + max(sw, cw) / 2:
        return False
    # Vertically within a short distance below the source.
    if cy < sy + sh - ch:  # too high or above the source
        return False
    if cy > sy + sh + _LABEL_V_BELOW:  # too far below
        return False
    return True


def _find_label(
    element: UIElement, candidates: List[UIElement]
) -> Optional[UIElement]:
    """Find the best text-label candidate for ``element`` among ``candidates``.

    Prefers the closest vertically, horizontally centered text region below the
    element. Returns ``None`` when no candidate qualifies.
    """
    sx, sy, sw, sh = element.bbox
    sx_center = sx + sw / 2
    matches = []
    for cand in candidates:
        if cand is element:
            continue
        if not _is_below_label(element, cand):
            continue
        cx, cy, cw, _ch = cand.bbox
        cx_center = cx + cw / 2
        h_dist = abs(sx_center - cx_center)
        v_dist = max(0, cy - (sy + sh))
        matches.append((v_dist, h_dist, cand))
    if not matches:
        return None
    # Closest vertically, then horizontally.
    matches.sort(key=lambda t: (t[0], t[1]))
    return matches[0][2]


def _priority(el: UIElement) -> Tuple[int, float]:
    """Rank for keeping: text-bearing elements and icon-like elements win, then
    higher confidence.

    Text elements are kept first so they survive deduplication and can later be
    attached as labels to icon-like elements. Icon-like elements come next so
    their labels aren't swallowed by generic ``element`` detections.
    """
    if el.text:
        priority = 2
    elif el.type in ("icon", "button"):
        priority = 1
    else:
        priority = 0
    return (priority, el.confidence)


def deduplicate_elements(
    elements: List[UIElement], iou_threshold: float = 0.6
) -> List[UIElement]:
    """Greedily drop duplicates and attach nearby icon labels.

    Elements with text are preferred over those without; ties break on
    confidence. Two boxes whose IoU exceeds ``iou_threshold`` are treated as
    the same UI element and only the higher-priority one is kept.

    Additionally, text regions that sit directly below icon-like or other
    non-text elements (without their own text) are attached as the element's
    text label rather than being dropped. This preserves desktop icon labels
    and toolbar button captions that detectors identify as separate regions.
    """
    ordered = sorted(elements, key=_priority, reverse=True)
    kept: List[UIElement] = []
    discarded: List[UIElement] = []
    for el in ordered:
        if any(_iou(el.bbox, k.bbox) > iou_threshold for k in kept):
            discarded.append(el)
            continue
        kept.append(el)

    # Attach nearby labels to non-text elements that were kept.
    # Text elements survive deduplication (priority 2), so label candidates live
    # in ``kept`` as well as ``discarded``. Search everywhere except ``el`` itself.
    all_text_candidates = [e for e in kept + discarded if e.text]
    used_label_ids: Set[int] = set()
    for el in kept:
        if el.text:
            continue
        label = _find_label(el, all_text_candidates)
        if label is not None:
            el.text = label.text
            used_label_ids.add(id(label))

    # Text regions consumed as labels should not appear twice in the markup.
    kept = [e for e in kept if not (e.text and id(e) in used_label_ids)]
    return kept
