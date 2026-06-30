"""OpenCV container detection and filtering (Layer 2).

Proposes large rectangular regions (panels, dialogs, toolbars, cards) that the
v1 element detectors miss, so layout structure can be surfaced to the agent.

Candidates come from ``cv2.Canny`` + ``cv2.findContours`` + ``cv2.boundingRect``
and must pass *all four* filters to be kept as a ``"container"`` element:

1. Area ratio: ``min_area_ratio <= bbox_area / screen_area <= max_area_ratio``.
2. Aspect ratio: ``min_aspect <= w / h <= max_aspect``.
3. Edge strength: at least ``min_edge_ratio`` of the candidate's perimeter
   pixels are Canny edges (a real panel has a drawn border).
4. Internal-element validation: the candidate contains at least one
   non-container element from v1 (an empty box is almost always noise).

Everything is best-effort: a bad image, an OpenCV error, or any failure inside
the pipeline degrades to an empty list rather than raising.
"""

from typing import TYPE_CHECKING, List, Optional, Tuple

import numpy as np

from agent_controller.perception.detector import UIElement

if TYPE_CHECKING:
    from agent_controller.representation.registry import MarkedElement

Bbox = Tuple[int, int, int, int]


def _area(bbox: Bbox) -> int:
    """Area of a ``(left, top, width, height)`` box."""
    _, _, w, h = bbox
    return int(w) * int(h)


def _iou(a: Bbox, b: Bbox) -> float:
    """Intersection-over-union of two ``(left, top, width, height)`` boxes."""
    ax, ay, aw, ah = a
    bx, by, bw, bh = b
    ax2, ay2 = ax + aw, ay + ah
    bx2, by2 = bx + bw, by + bh

    ix1, iy1 = max(ax, bx), max(ay, by)
    ix2, iy2 = min(ax2, bx2), min(ay2, by2)
    iw, ih = ix2 - ix1, iy2 - iy1
    if iw <= 0 or ih <= 0:
        return 0.0
    inter = iw * ih
    union = _area(a) + _area(b) - inter
    if union <= 0:
        return 0.0
    return inter / union


def _is_inside(inner: Bbox, outer: Bbox, tol: int = 2) -> bool:
    """True when ``inner`` is (roughly) contained within ``outer``.

    A small ``tol`` margin absorbs off-by-one rounding from contour bounds.
    """
    ix, iy, iw, ih = inner
    ox, oy, ow, oh = outer
    return (
        ix >= ox - tol
        and iy >= oy - tol
        and ix + iw <= ox + ow + tol
        and iy + ih <= oy + oh + tol
    )


def _edge_ratio(edges: np.ndarray, bbox: Bbox) -> float:
    """Fraction of the box perimeter band that is Canny-edge pixels.

    Samples a 1px-thick band along all four sides of the candidate and reports
    the share of those pixels that are non-zero in the edge map. A real panel
    border lights up most of its perimeter; noise contours do not.
    """
    x, y, w, h = bbox
    img_h, img_w = edges.shape[:2]
    x1, y1 = max(0, x), max(0, y)
    x2, y2 = min(img_w, x + w), min(img_h, y + h)
    if x2 <= x1 or y2 <= y1:
        return 0.0

    top = edges[y1, x1:x2]
    bottom = edges[y2 - 1, x1:x2]
    left = edges[y1:y2, x1]
    right = edges[y1:y2, x2 - 1]
    perimeter = np.concatenate([top, bottom, left, right])
    if perimeter.size == 0:
        return 0.0
    return float(np.count_nonzero(perimeter)) / float(perimeter.size)


def detect_containers(
    image,
    existing_elements: Optional[List[UIElement]] = None,
    *,
    min_area_ratio: Optional[float] = None,
    max_area_ratio: Optional[float] = None,
    min_aspect: Optional[float] = None,
    max_aspect: Optional[float] = None,
    min_edge_ratio: Optional[float] = None,
    dedup_iou: float = 0.9,
) -> List[UIElement]:
    """Detect layout containers in ``image``.

    Args:
        image: A PIL ``Image`` (or anything convertible via ``np.asarray`` after
            ``.convert("RGB")``). A degenerate input returns ``[]``.
        existing_elements: The v1 (non-container) elements already detected.
            Used for the internal-element validation filter — a container must
            wrap at least one of these.
        min_area_ratio / max_area_ratio / min_aspect / max_aspect /
            min_edge_ratio: Filter thresholds. Each defaults to the matching
            ``settings.perception_container_*`` value when ``None``.
        dedup_iou: Drop later candidates overlapping a kept one above this IoU.

    Returns:
        A list of ``UIElement`` of type ``"container"`` (possibly empty). Never
        raises — any failure degrades to ``[]``.
    """
    if image is None:
        return []

    existing = existing_elements or []

    from agent_controller.config import settings

    if min_area_ratio is None:
        min_area_ratio = settings.perception_container_min_area_ratio
    if max_area_ratio is None:
        max_area_ratio = settings.perception_container_max_area_ratio
    if min_aspect is None:
        min_aspect = settings.perception_container_min_aspect
    if max_aspect is None:
        max_aspect = settings.perception_container_max_aspect
    if min_edge_ratio is None:
        min_edge_ratio = settings.perception_container_min_edge_ratio

    try:
        import cv2

        rgb = np.asarray(image.convert("RGB"))
        if rgb.ndim != 3 or rgb.shape[0] < 2 or rgb.shape[1] < 2:
            return []

        gray = cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY)
        edges = cv2.Canny(gray, 50, 150)
        contours, _ = cv2.findContours(
            edges, cv2.RETR_LIST, cv2.CHAIN_APPROX_SIMPLE
        )

        screen_area = float(rgb.shape[0] * rgb.shape[1])
        if screen_area <= 0:
            return []

        candidates: List[UIElement] = []
        for c in contours:
            x, y, w, h = cv2.boundingRect(c)
            if w <= 0 or h <= 0:
                continue
            bbox: Bbox = (int(x), int(y), int(w), int(h))

            # Filter 1: area ratio.
            area_ratio = _area(bbox) / screen_area
            if not (min_area_ratio <= area_ratio <= max_area_ratio):
                continue

            # Filter 2: aspect ratio.
            aspect = w / h
            if not (min_aspect <= aspect <= max_aspect):
                continue

            # Filter 3: edge strength along the perimeter.
            if _edge_ratio(edges, bbox) < min_edge_ratio:
                continue

            # Filter 4: contains at least one non-container v1 element.
            has_inner = any(
                el.type != "container" and _is_inside(el.bbox, bbox)
                for el in existing
            )
            if not has_inner:
                continue

            candidates.append(
                UIElement(
                    type="container",
                    bbox=bbox,
                    confidence=0.5,
                    text="",
                )
            )

        # Prefer larger candidates, then dedup overlapping near-duplicates so a
        # double-walled border doesn't yield two stacked containers.
        candidates.sort(key=lambda e: _area(e.bbox), reverse=True)
        kept: List[UIElement] = []
        for cand in candidates:
            if any(_iou(cand.bbox, k.bbox) > dedup_iou for k in kept):
                continue
            kept.append(cand)
        return kept
    except Exception:
        # Best-effort: never let container detection break a screenshot.
        return []


def bind_children_to_marked(
    marked: List["MarkedElement"],
) -> List["MarkedElement"]:
    """Set ``parent_id`` on child elements using registry IDs.

    Sorts containers by enclosing area ascending (smallest first) so children
    attach to the innermost enclosing container.

    A non-container element binds to a container when its bbox is fully inside
    the container's bbox *or* their IoU is at least 0.5. The first match in the
    smallest-first ordering wins, so a child nested in two stacked containers
    attaches to the innermost one. Containers themselves are never given a
    parent here.

    The input ``MarkedElement`` objects are mutated in place; the same list is
    returned for convenience.
    """
    containers = [
        m for m in marked if getattr(m.element, "type", None) == "container"
    ]
    containers.sort(key=lambda m: _area(m.element.bbox))

    for m in marked:
        if getattr(m.element, "type", None) == "container":
            continue
        for container in containers:
            inner = m.element.bbox
            outer = container.element.bbox
            if _is_inside(inner, outer) or _iou(inner, outer) >= 0.5:
                m.element.parent_id = container.element_id
                break

    return marked
