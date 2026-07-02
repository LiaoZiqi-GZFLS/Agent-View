"""Perception module: screenshot, window info, element detection, and OCR.

Combines screenshot capture, UI element detection, and OCR into a single
deduplicated text representation the LLM can read.
"""

import concurrent.futures
import logging
from typing import Literal, Tuple, Optional

Scope = Literal["screen", "window"]

from agent_controller.action.retry import with_retry
from agent_controller.action.window import hidden_own_window as _hidden_agent_window
from agent_controller.config import settings
from agent_controller.perception.detector import (
    BaseDetector,
    MockDetector,
    UIDetector,
    UIElement,
    get_detector,
)
from agent_controller.perception.enhance import enhance_representation
from agent_controller.perception.merge import deduplicate_elements
from agent_controller.perception.ocr import (
    OCRResult,
    BaseOCREngine,
    EasyOCREngine,
    PaddleOCREngine,
    get_ocr_engine,
)
from agent_controller.perception.preprocess import (
    cap_to_height,
    denoise_light,
    preprocess_for_ocr,
    scale_bbox,
)
from agent_controller.perception.screenshot import ScreenshotCapture
from agent_controller.perception.window import WindowInfo, get_active_window
from agent_controller.representation.formatter import ScreenRepresentation

logger = logging.getLogger(__name__)

__all__ = [
    "OCRResult",
    "BaseOCREngine",
    "EasyOCREngine",
    "PaddleOCREngine",
    "get_ocr_engine",
    "BaseDetector",
    "MockDetector",
    "UIDetector",
    "UIElement",
    "get_detector",
    "ScreenshotCapture",
    "WindowInfo",
    "get_active_window",
    "get_screen_representation",
    "get_screen_representation_async",
    "perceive_screen",
    "warmup_perception",
]


@with_retry(max_retries=3, backoff=0.3)
def _capture_screen():
    """Capture the screen, retrying transient grab failures."""
    return ScreenshotCapture().capture()


def _prepare_work_image(image):
    """Apply shared 1080p cap; returns ``(work_image, inv_factor)``.

    ``inv_factor`` maps bboxes from work-image space back to physical pixels.
    Best-effort: on any failure returns ``(image, 1.0)`` so the pipeline keeps
    running at full resolution.
    """
    if not settings.perception_preprocess_enabled:
        return image, 1.0
    try:
        return cap_to_height(image, settings.perception_max_height)
    except Exception:  # noqa: BLE001
        logger.warning("image cap failed; using full-resolution screenshot", exc_info=True)
        return image, 1.0


def _prepare_detector_image(work_image):
    """Light denoise for detector branch. Best-effort identity on failure."""
    if not settings.perception_preprocess_enabled:
        return work_image
    try:
        return denoise_light(work_image)
    except Exception:  # noqa: BLE001
        logger.warning("detector denoise failed; using work image", exc_info=True)
        return work_image


def _prepare_ocr_image(crop):
    """Grayscale + Gaussian denoise, with optional binarization."""
    if not settings.perception_preprocess_enabled:
        return crop
    try:
        return preprocess_for_ocr(crop, settings.perception_ocr_binarize)
    except Exception:  # noqa: BLE001
        logger.warning("OCR preprocessing failed; using raw crop", exc_info=True)
        return crop


def _crop_box_physical(rect, scale, img_w, img_h):
    """Convert a logical window rect to a clamped physical-pixel crop box.

    ``rect`` is ``(left, top, width, height)`` in the logical coordinate space
    pygetwindow reports (this process is DPI-unaware); the screenshot is in
    physical pixels, so multiply by ``scale`` (from ``CoordinateScaler.detect()``
    for pygetwindow logical rects).
    Returns ``(left, top, right, bottom)`` clamped to the image, or ``None`` for a
    degenerate/off-screen rect (e.g. a minimized window reporting ``-32000``),
    which signals the caller to fall back to full-screen OCR.
    """
    left, top, w, h = rect
    if w <= 0 or h <= 0:
        return None
    pl = int(left * scale)
    pt = int(top * scale)
    pr = int((left + w) * scale)
    pb = int((top + h) * scale)
    pl = max(0, min(pl, img_w))
    pt = max(0, min(pt, img_h))
    pr = max(0, min(pr, img_w))
    pb = max(0, min(pb, img_h))
    if pr - pl < 1 or pb - pt < 1:
        return None
    return (pl, pt, pr, pb)


def _window_crop_physical(
    window, img_size: Tuple[int, int]
) -> Tuple[Optional[Tuple[int, int, int, int]], float]:
    """Compute the physical-pixel crop box for the active window.

    ``window`` is a ``WindowInfo`` with logical coordinates from pygetwindow.
    ``img_size`` is ``(img_w, img_h)`` of the full-resolution screenshot.
    Returns ``((left, top, right, bottom), scale)`` or ``(None, 1.0)`` when the
    window is missing, untitled, or degenerate (e.g. minimized to ``-32000``).
    """
    if (
        window is None
        or not getattr(window, "title", "")
        or not getattr(window, "rect", None)
    ):
        return None, 1.0
    try:
        from agent_controller.action.scaling import CoordinateScaler

        scale = CoordinateScaler.detect().scale or 1.0
    except Exception:  # noqa: BLE001 - scale detection is best-effort
        scale = 1.0
    img_w, img_h = img_size
    box = _crop_box_physical(window.rect, scale, img_w, img_h)
    if box is None:
        return None, scale
    return box, scale


def _offset_bbox(bbox, offset):
    """Add an (x, y) offset to a (left, top, width, height) box."""
    x, y, w, h = bbox
    ox, oy = offset
    return (x + ox, y + oy, w, h)


def _center_in_box(bbox, box):
    """True when the center of ``bbox`` lies inside ``box``.

    ``bbox`` is ``(left, top, width, height)``.
    ``box`` is ``(left, top, right, bottom)``.
    """
    x, y, w, h = bbox
    cx, cy = x + w / 2, y + h / 2
    left, top, right, bottom = box
    return left <= cx <= right and top <= cy <= bottom


def _ocr_regions(ocr, image, window, inv=1.0):
    """Run OCR, cropping to the active window when configured and usable.

    ``image`` is the preprocessed (possibly downscaled) work image.
    ``inv`` is the factor that maps work-image coordinates back to physical
    pixels. Crops the work image to the foreground window, OCRs only that
    region, then offsets and scales every result bbox back into full-screen
    physical coordinates.
    """
    if (
        not settings.perception_ocr_active_window_only
        or window is None
        or not getattr(window, "title", "")
    ):
        regions = ocr.recognize(_prepare_ocr_image(image))
        return [
            OCRResult(text=r.text, bbox=scale_bbox(r.bbox, inv), confidence=r.confidence)
            for r in regions
        ]

    try:
        from agent_controller.action.scaling import CoordinateScaler

        scale = CoordinateScaler.detect().scale or 1.0
    except Exception:  # noqa: BLE001 - scale detection is best-effort
        scale = 1.0

    img_w, img_h = image.size
    physical_box = _crop_box_physical(window.rect, scale, int(round(img_w * inv)), int(round(img_h * inv)))
    if physical_box is None:
        regions = ocr.recognize(_prepare_ocr_image(image))
        return [
            OCRResult(text=r.text, bbox=scale_bbox(r.bbox, inv), confidence=r.confidence)
            for r in regions
        ]

    pl, pt, pr, pb = physical_box
    s = 1.0 / inv if inv != 0 else 1.0
    pl_work = max(0, min(int(round(pl * s)), img_w - 1))
    pt_work = max(0, min(int(round(pt * s)), img_h - 1))
    pr_work = max(pl_work + 1, min(int(round(pr * s)), img_w))
    pb_work = max(pt_work + 1, min(int(round(pb * s)), img_h))

    crop = image.crop((pl_work, pt_work, pr_work, pb_work))
    regions = ocr.recognize(_prepare_ocr_image(crop))
    offset = []
    for r in regions:
        x, y, w, h = r.bbox
        offset.append(
            OCRResult(
                text=r.text,
                bbox=scale_bbox((x + pl_work, y + pt_work, w, h), inv),
                confidence=r.confidence,
            )
        )
    return offset


def _build_screen_representation(
    scope: Scope = "screen", hide_self: bool = False
) -> ScreenRepresentation:
    """Build the synchronous Layer 1 ScreenRepresentation.

    Pipeline: screenshot (with retry) -> element detection (configured backend)
    + OCR text regions -> IoU dedup -> ScreenRepresentation with active-window
    context.

    ``scope='screen'`` captures the full primary monitor. ``scope='window'``
    crops the capture to the active window, runs detection/OCR/QR on the crop,
    offsets bboxes back to full-screen physical coordinates, and filters out
    elements outside the window. Falls back to full screen when the foreground
    window is missing or degenerate.

    When ``hide_self`` is True, the agent's own terminal window is hidden for the
    duration of the capture (and active-window fetch) so the screenshot does not
    include the agent UI; the window is restored afterwards. Best-effort via
    ``hidden_own_window()``.
    """
    if hide_self:
        with _hidden_agent_window():
            try:
                window = get_active_window()
            except Exception:  # noqa: BLE001 - window info is best-effort context
                window = None
            image = _capture_screen()
    else:
        image = _capture_screen()

        try:
            window = get_active_window()
        except Exception:  # noqa: BLE001 - window info is best-effort context
            window = None

    crop_box = None
    offset = (0, 0)
    if scope == "window":
        crop_box, _ = _window_crop_physical(window, image.size)
        if crop_box is not None:
            pl, pt, pr, pb = crop_box
            image = image.crop(crop_box)
            offset = (pl, pt)
        else:
            logger.warning(
                "window scope requested but no usable foreground window; "
                "falling back to full screen"
            )
            scope = "screen"

    work_image, inv = _prepare_work_image(image)
    detector = get_detector()
    ocr = get_ocr_engine()

    det_image = _prepare_detector_image(work_image)
    visual_elements = detector.detect(det_image)
    for e in visual_elements:
        e.bbox = _offset_bbox(scale_bbox(e.bbox, inv), offset)

    # In window scope the image is already cropped; force full-image OCR so we
    # do not double-crop. Bboxes come back in cropped-physical space and are
    # offset back to full-screen physical coords.
    ocr_window = None if scope == "window" else window
    text_regions = _ocr_regions(ocr, work_image, ocr_window, inv)
    text_regions = [
        OCRResult(
            text=r.text,
            bbox=_offset_bbox(r.bbox, offset),
            confidence=r.confidence,
        )
        for r in text_regions
    ]

    all_elements = list(visual_elements)
    for region in text_regions:
        all_elements.append(
            UIElement(
                type="text",
                bbox=region.bbox,
                confidence=region.confidence,
                text=region.text,
            )
        )

    # Augment with native UIA controls (scrollbars, window buttons, sliders)
    # that the visual path misses. Best-effort and Windows-only: a non-Windows
    # host or any error yields no extra elements and never breaks the screenshot.
    if settings.perception_uia_controls:
        try:
            from agent_controller.perception.uia_controls import (
                enumerate_window_controls,
            )

            uia_elements = enumerate_window_controls()
            if crop_box is not None:
                uia_elements = [
                    e for e in uia_elements if _center_in_box(e.bbox, crop_box)
                ]
            all_elements.extend(uia_elements)
        except Exception:  # noqa: BLE001 - augmentation is best-effort
            pass

    # Augment with decoded QR codes (URLs/tokens OCR cannot recover from the
    # dense module pattern). Best-effort: any failure yields no extra elements.
    if settings.perception_qrcode_enabled:
        try:
            from agent_controller.perception import qrcode

            qr_elements = qrcode.detect_qrcodes(work_image)
            for e in qr_elements:
                e.bbox = _offset_bbox(scale_bbox(e.bbox, inv), offset)
            if crop_box is not None:
                qr_elements = [
                    e for e in qr_elements if _center_in_box(e.bbox, crop_box)
                ]
            all_elements.extend(qr_elements)
        except Exception:  # noqa: BLE001 - QR detection is best-effort
            pass

    if crop_box is not None:
        all_elements = [
            e for e in all_elements if _center_in_box(e.bbox, crop_box)
        ]

    deduped = deduplicate_elements(all_elements)

    rep = ScreenRepresentation(deduped, window=window)
    if crop_box is not None:
        rep._scope_crop_box = crop_box
    return rep


def get_screen_representation(
    scope: Scope = "screen", hide_self: bool = False
) -> ScreenRepresentation:
    """Capture the screen and build a deduplicated ScreenRepresentation."""
    return _build_screen_representation(scope=scope, hide_self=hide_self)


def get_screen_representation_async(
    scope: Scope = "screen", hide_self: bool = False
) -> Tuple[ScreenRepresentation, concurrent.futures.Future]:
    """Return the Layer 1 representation now, plus a Layer 2 enhancement future.

    The synchronous ``ScreenRepresentation`` (Layer 1) is returned immediately so
    callers never wait on the slower container/UI-TARS work. The returned future
    resolves to an *enhanced* ``ScreenRepresentation`` whose ``marked`` list has
    containers added and children bound to them (``element.parent_id``), with
    UI-TARS click points attached where available.

    When ``perception_async_enhance_enabled`` is off, the future is already
    completed with the Layer 1 representation (no extra work, no thread). All
    Layer 2 work is best-effort: any failure inside ``enhance_representation``
    degrades to the original markup.
    """
    rep = _build_screen_representation(scope=scope, hide_self=hide_self)

    if not settings.perception_async_enhance_enabled:
        future: concurrent.futures.Future = concurrent.futures.Future()
        future.set_result(rep)
        return rep, future

    # Capture a fresh *full-resolution* screenshot for the slower Layer 2
    # sources. Layer 2 must run in PHYSICAL-pixel space because it binds against
    # the Layer 1 markup, whose bboxes were already scaled back to physical
    # pixels (detector/OCR/QR all apply ``scale_bbox(..., inv)``). Feeding the
    # 1080p-capped work image here would put containers and UI-TARS click points
    # in downscaled coordinates on displays taller than 1080p, mis-binding
    # children and mis-placing clicks. OpenCV contour detection on a full-res
    # frame is cheap and runs off the hot path, so we skip the cap entirely.
    try:
        if hide_self:
            with _hidden_agent_window():
                image = _capture_screen()
        else:
            image = _capture_screen()
        crop_box = getattr(rep, "_scope_crop_box", None)
        if crop_box is not None and image is not None:
            image = image.crop(crop_box)
    except Exception:  # noqa: BLE001 - Layer 2 image is best-effort
        image = None

    executor = concurrent.futures.ThreadPoolExecutor(max_workers=1)
    future = executor.submit(_enhance_to_representation, rep, image)
    # Free the worker thread once the single task completes.
    executor.shutdown(wait=False)
    return rep, future


def _enhance_to_representation(
    rep: ScreenRepresentation, image
) -> ScreenRepresentation:
    """Run Layer 2 enhancement and wrap the result as a ScreenRepresentation.

    ``enhance_representation`` returns the enriched ``MarkedElement`` list with
    deterministic IDs and ``parent_id`` bindings already assigned; rebuilding a
    ``ScreenRepresentation`` from raw elements would re-id and drop those
    bindings, so we attach the enhanced list directly to a fresh representation.
    Best-effort: any failure returns the original Layer 1 ``rep`` untouched.

    When the Layer 1 representation was built in ``window`` scope, ``image`` has
    already been cropped to the same physical box and ``rep._scope_crop_box``
    records it; enhanced bboxes are offset back to full-screen physical coords
    and filtered to the window.
    """
    try:
        enhanced = enhance_representation(list(rep.marked), image)
        crop_box = getattr(rep, "_scope_crop_box", None)
        if crop_box is not None:
            pl, pt, _, _ = crop_box
            offset = (pl, pt)
            for marked in enhanced:
                marked.element.bbox = _offset_bbox(marked.element.bbox, offset)
            enhanced = [
                m for m in enhanced if _center_in_box(m.element.bbox, crop_box)
            ]
        result = ScreenRepresentation([], window=rep.window)
        result.marked = enhanced
        for marked in enhanced:
            result.registry._elements[marked.element_id] = marked
        return result
    except Exception:  # noqa: BLE001 - enhancement is best-effort
        logger.warning(
            "Layer 2 enhancement failed; returning Layer 1 representation",
            exc_info=True,
        )
        return rep


def perceive_screen(scope: Scope = "screen", hide_self: bool = False) -> str:
    """Return the current screen as LLM-readable text markup."""
    return get_screen_representation(scope=scope, hide_self=hide_self).to_markup()


def warmup_perception(on_stage=None) -> bool:
    """Pre-build the configured detector + OCR engine outside the agent loop.

    The OCR/detector factories cache their engine per backend, but the heavy
    model is still built lazily on first inference. PaddleOCR's cold start
    (>30s) exceeds the code-sandbox timeout, so if the first inference happens
    inside the agent's ``screenshot()`` call it gets killed and the agent never
    sees the screen. Calling this once at startup pays that cost up front; every
    later ``screenshot()`` then reuses the cached, warm engine (fast inference).

    ``on_stage`` is an optional ``callable(label: str)`` invoked right before each
    heavy phase ("加载视觉检测模型" / "加载 OCR 模型") so callers can surface
    startup progress. Callback failures are swallowed — progress is cosmetic.

    Best-effort: returns True on success, False on any failure, and never
    raises — perception still works without warmup, just slower on first use.
    """
    def _stage(label: str) -> None:
        if on_stage is None:
            return
        try:
            on_stage(label)
        except Exception:  # noqa: BLE001 - progress reporting must never break warmup
            pass

    try:
        from PIL import Image

        probe = Image.new("RGB", (32, 32), "white")
        _stage("加载视觉检测模型")
        get_detector().detect(probe)
        _stage("加载 OCR 模型")
        get_ocr_engine().recognize(probe)
        return True
    except Exception:  # noqa: BLE001 - warmup is an optimization, never required
        logger.warning("perception warmup failed; first screenshot may be slow", exc_info=True)
        return False
