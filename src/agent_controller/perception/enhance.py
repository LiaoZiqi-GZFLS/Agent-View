"""Layer 2 async enhancement runner (five-source IoU binding).

Takes the synchronous Layer 1 markup (``List[MarkedElement]``) and enriches it
with two slower, optional sources:

1. **Containers** — OpenCV-detected layout panels (``detect_containers``). When
   any are found, the marked list is rebuilt via ``ElementRegistry.assign_ids``
   so containers get deterministic IDs, then children are re-bound to their
   innermost enclosing container via ``bind_children_to_marked``.
2. **UI-TARS** — a vision grounding model that proposes precise click points.
   Each existing ``button``/``icon`` element is matched to the UI-TARS detection
   with the highest IoU; on a strong overlap (``>= 0.75``) the detection's click
   point is attached as ``element.meta["click_point"]``. Optionally
   (``perception_uitars_add_new_elements``), non-overlapping UI-TARS detections
   are added as brand-new low-confidence ``element`` boxes.

Everything is best-effort: when ``perception_async_enhance_enabled`` is off, or
any step raises, the original ``marked`` list is returned untouched.
"""

from __future__ import annotations

import logging
from typing import Callable, List, Optional, Tuple

from PIL import Image

from agent_controller.perception.containers import (
    _iou,
    bind_children_to_marked,
    detect_containers,
)
from agent_controller.perception.detector import UIElement
from agent_controller.representation.registry import ElementRegistry, MarkedElement

logger = logging.getLogger(__name__)

# A UI-TARS detection paired with its precomputed click point.
UITarsSource = Callable[
    [Optional[Image.Image]], List[Tuple[UIElement, Tuple[int, int]]]
]
ContainerSource = Callable[[Optional[Image.Image]], List[UIElement]]

# IoU thresholds for binding UI-TARS detections.
_BIND_IOU = 0.75   # match a UI-TARS box to an existing button/icon → click_point
_NEW_IOU = 0.5     # below this against every element ⇒ treat as a new element


def _default_container_source(
    marked: List[MarkedElement],
) -> ContainerSource:
    """Container source that runs OpenCV detection against the v1 elements."""
    existing = [m.element for m in marked if m.element.type != "container"]

    def _source(image: Optional[Image.Image]) -> List[UIElement]:
        return detect_containers(image, existing_elements=existing)

    return _source


def _default_uitars_source(
    image: Optional[Image.Image],
) -> List[Tuple[UIElement, Tuple[int, int]]]:
    """Run UI-TARS on the image and return ``(element, click_point)`` pairs.

    Placeholder for full multi-box UI-TARS parsing: for now this returns a
    single detection or an empty list. Always safe — any failure (no model
    configured, transport error, parse failure) degrades to ``[]``.
    """
    if image is None:
        return []
    try:
        from agent_controller.config import settings

        model_name = settings.grounding_uitars_model
        if not settings.grounding_uitars_enabled or not model_name:
            return []

        from agent_controller.agent.vision import VisionModel
        from agent_controller.grounding.uitars import (
            build_uitars_prompt,
            parse_uitars_coords,
        )

        vision = VisionModel(
            model=model_name,
            api_key=settings.grounding_uitars_api_key,
            base_url=settings.grounding_uitars_base_url,
        )
        prompt = build_uitars_prompt("the most prominent clickable element")
        raw = vision.complete(image, prompt)
        coords = parse_uitars_coords(
            raw, image.size, settings.grounding_uitars_coord_space
        )
        if coords is None:
            return []
        x, y = coords
        # Synthesize a tiny detection centered on the click point so it can be
        # IoU-matched / added like any other UI-TARS box.
        el = UIElement(
            type="element",
            bbox=(x - 10, y - 10, 20, 20),
            confidence=0.55,
        )
        return [(el, (x, y))]
    except Exception:  # noqa: BLE001 - UI-TARS is best-effort
        logger.debug("_default_uitars_source failed", exc_info=True)
        return []


def enhance_representation(
    marked: List[MarkedElement],
    image: Optional[Image.Image],
    uitars_source: Optional[UITarsSource] = None,
    container_source: Optional[ContainerSource] = None,
) -> List[MarkedElement]:
    """Enrich Layer 1 ``marked`` with containers and UI-TARS click points.

    Args:
        marked: The synchronous Layer 1 markup (``MarkedElement`` list).
        image: The screenshot the markup came from (may be ``None``).
        uitars_source: Callable producing ``(element, click_point)`` pairs from
            UI-TARS. Defaults to ``_default_uitars_source``.
        container_source: Callable producing container ``UIElement``s. Defaults
            to ``_default_container_source`` bound to ``marked``.

    Returns:
        A possibly-enriched ``MarkedElement`` list. On any failure, or when
        ``perception_async_enhance_enabled`` is off, returns ``marked`` as-is.
    """
    from agent_controller.config import settings

    if not settings.perception_async_enhance_enabled:
        return marked

    if uitars_source is None:
        uitars_source = _default_uitars_source
    if container_source is None:
        container_source = _default_container_source(marked)

    try:
        # --- Containers: rebuild with IDs so containers are addressable. ------
        containers = container_source(image)
        if containers:
            combined = [m.element for m in marked] + list(containers)
            marked = ElementRegistry().assign_ids(combined)

        # --- UI-TARS: bind click points / optionally add new elements. --------
        detections = uitars_source(image)
        if detections:
            existing_boxes = [m.element.bbox for m in marked]

            # Bind a click point to each button/icon by best-IoU match.
            for m in marked:
                if m.element.type not in ("button", "icon"):
                    continue
                best_iou = 0.0
                best_point: Optional[Tuple[int, int]] = None
                for det_el, point in detections:
                    iou = _iou(m.element.bbox, det_el.bbox)
                    if iou > best_iou:
                        best_iou = iou
                        best_point = point
                if best_point is not None and best_iou >= _BIND_IOU:
                    m.element.meta["click_point"] = best_point

            # Optionally add non-overlapping UI-TARS detections as new elements.
            # Compare against the marked set as it stood before adding anything.
            if settings.perception_uitars_add_new_elements:
                new_elements: List[UIElement] = []
                for det_el, point in detections:
                    max_iou = max(
                        (_iou(det_el.bbox, box) for box in existing_boxes),
                        default=0.0,
                    )
                    if max_iou < _NEW_IOU:
                        new_elements.append(
                            UIElement(
                                type="element",
                                bbox=det_el.bbox,
                                confidence=0.55,
                                meta={"click_point": point},
                            )
                        )
                if new_elements:
                    combined = [m.element for m in marked] + new_elements
                    marked = ElementRegistry().assign_ids(combined)

        # --- Re-bind children to (possibly new) containers. -------------------
        bind_children_to_marked(marked)
        return marked
    except Exception:  # noqa: BLE001 - enhancement is best-effort
        logger.warning("enhance_representation failed; returning original markup",
                       exc_info=True)
        return marked
