# OpenCV Screenshot Preprocessing — Design

**Date:** 2026-06-30
**Status:** Approved (design); pending implementation plan
**Topic:** Preprocess every screenshot with OpenCV before it enters visual processing.

## Goal

Insert an OpenCV preprocessing stage between screen capture and visual
processing (detector + OCR). A single shared first step downscales any
screenshot taller than 1080p to 1080p. From that one capped image, two
branches diverge:

- **Detector branch** — light denoise only (compression = 1080p cap + light
  denoise; no binarization, no lossy JPEG).
- **OCR branch** — BGR → grayscale → Gaussian denoise, with an **opt-in**
  adaptive-binarize + invert + speck-removal chain behind a flag.

All resulting bounding boxes are scaled back to physical pixels by the single
downscale factor so every click lands exactly where it does today.

## Non-negotiable constraint

**Bbox is `(left, top, width, height)` in physical pixels end to end.** The
1080p downscale changes that space, so every detector and OCR bbox MUST be
multiplied by the single `inv_factor` back to physical pixels before it leaves
the perception hub. Detector bboxes, OCR bboxes, dedup, UIA injection, markup,
reference resolution, and the click-time DPI division all continue to operate
in physical-pixel space, unchanged.

## Binding decisions (confirmed with user)

1. **Default OCR chain stops at grayscale + denoise.** The full
   adaptive-binarize + invert + speck-removal chain is implemented but gated
   off by default (`perception_ocr_binarize=False`), to avoid degrading the
   deep-learning OCR models on the many UI surfaces where thresholding hurts.
2. **"1080p" means height-capped.** Cap the height to 1080 and scale width
   proportionally (preserve aspect ratio). Images already ≤1080 tall are
   untouched.
3. **The OCR "缩小分辨率" IS the shared 1080p cap.** No additional OCR-only
   downscale. One downscale, one factor, used for all bbox restoration.
4. **Detector "compression" = 1080p cap + light denoise only.** No JPEG/lossy
   compression; color image preserved (no grayscale, no binarization on the
   detector branch).

## Architecture

Approach: a dedicated, pure-function module plus a single downscale factor
threaded through the perception hub. Coordinate restoration happens in exactly
one place.

```
perception/__init__.py (get_screen_representation)
  image = _capture_screen()                 # physical (W0, H0)
  work, inv = cap_to_height(image, max_h)   # one shared downscale
        ├── detector branch: denoise_light(work) -> detect -> scale_bbox(*, inv)
        └── OCR branch:      _ocr_regions(ocr, work, window, inv)
                               crop(work) -> preprocess_for_ocr -> recognize
                               -> offset + scale_bbox(*, inv)
  -> deduplicate -> ScreenRepresentation (all bboxes physical, as today)
```

### New module: `src/agent_controller/perception/preprocess.py`

Pure `cv2`/`numpy` functions. Input/output are PIL `Image`s so the rest of the
pipeline and the OCR engines (`np.array(image)`) are unchanged. Each function
is best-effort; callers fall back to identity on any exception.

```python
def cap_to_height(image, max_height) -> tuple[Image, float]:
    """Downscale so height == max_height, preserving aspect.

    If max_height <= 0 or image.height <= max_height: return (image, 1.0).
    Else s = max_height / H0; resize to (round(W0 * s), max_height) with
    INTER_AREA; return (capped, inv_factor = 1.0 / s = H0 / max_height).
    inv_factor >= 1.0 always; exactly 1.0 when no cap is applied.
    """

def denoise_light(image) -> Image:
    """Detector branch: light, edge-preserving denoise.

    3-channel in, 3-channel out, dimensions unchanged. Median blur ksize=3
    (preserves the edges the OpenCV detector's Canny depends on while removing
    screen speckle). Pixel values change; geometry does not.
    """

def preprocess_for_ocr(image, binarize) -> Image:
    """OCR branch. Dimensions unchanged; returns a 3-channel image.

    Always: BGR -> grayscale -> GaussianBlur(3x3) (screen-noise removal).
    If binarize: + adaptiveThreshold(..., THRESH_BINARY_INV) +
    morphologyEx(MORPH_OPEN, 2x2 kernel) to remove fine specks.
    The single/binary channel is replicated back to 3 channels so PaddleOCR /
    EasyOCR receive the channel count they expect.
    """

def scale_bbox(bbox, factor) -> tuple[int, int, int, int]:
    """(l, t, w, h) -> each component * factor, rounded to int."""
```

**Key invariant:** only `cap_to_height` changes dimensions. Grayscale,
denoise, and binarize change pixel *values* only, so an OCR box sits in the
(capped) crop's pixel space 1:1 and the single `inv_factor` restores it.

### Integration in `perception/__init__.py`

After `_capture_screen()`:

```python
if settings.perception_preprocess_enabled:
    work, inv = cap_to_height(image, settings.perception_max_height)
else:
    work, inv = image, 1.0
```

Detector branch:

```python
det_img = denoise_light(work) if settings.perception_preprocess_enabled else work
elements = detector.detect(det_img)
# restore each bbox to physical pixels
for e in elements:
    e.bbox = scale_bbox(e.bbox, inv)   # no-op when inv == 1.0
```

OCR branch — `_ocr_regions` gains an `inv` parameter and applies the OCR
preprocessing to each crop:

```python
text_regions = _ocr_regions(ocr, work, window, inv)
```

Inside `_ocr_regions`:

- Compute the physical crop box from the window as today
  (`_crop_box_physical(window.rect, dpi_scale, ...)`), then scale it into work
  space by `s = 1/inv` and clamp to the work-image dimensions. Crop offset in
  work space is `(pl_work, pt_work)`.
- `crop = preprocess_for_ocr(crop, settings.perception_ocr_binarize)`.
- Recognize, then map each region bbox from crop space:
  `((x + pl_work) * inv, (y + pt_work) * inv, w * inv, h * inv)` → physical.
- When the active-window crop is unavailable/disabled, OCR runs on the full
  `work` image and each bbox is mapped by `* inv` only.

Everything downstream is untouched: dedup, UIA control injection (still at
`confidence 0.99`), `ScreenRepresentation`, reference resolution, and the
click-time DPI division all receive physical-pixel bboxes as today.

## Coordinate math

- `inv = H0 / max_height` (≥ 1.0; exactly 1.0 when not capped). `s = 1 / inv`.
- Detector box `(x, y, w, h)` work-space → `(x·inv, y·inv, w·inv, h·inv)`.
- OCR crop box: `physical_crop · s`, clamped to work dims; offset
  `(pl_work, pt_work)` in work space.
- OCR region box `(x, y, w, h)` crop-space →
  `((x+pl_work)·inv, (y+pt_work)·inv, w·inv, h·inv)`.
- Click boundary (`ActionExecutor ÷ CoordinateScaler.scale`) is unchanged — it
  still receives physical pixels.

## Configuration

`src/agent_controller/config.py` (and documented in `.env.example`):

```python
# OpenCV 截图预处理：进入视觉处理前统一缩放到 1080p 并降噪。best-effort，
# 关闭即与历史行为逐字节一致。
perception_preprocess_enabled: bool = True
# 高度上限（像素）；超过则按比例缩到此高度。<=0 关闭缩放（仅保留降噪）。
perception_max_height: int = 1080
# OCR 分支启用自适应二值化 + 反相 + 去细噪。默认关闭，仅做灰度 + 高斯降噪。
perception_ocr_binarize: bool = False
```

Default behaviour: cap to 1080p height + detector light-denoise + OCR
grayscale + Gaussian denoise. Binarization is opt-in.

## Error handling

Best-effort, never break a screenshot. Each preprocess call is wrapped at the
call site:

- `cap_to_height` failure → `(image, 1.0)`.
- `denoise_light` failure → original `work` (color).
- `preprocess_for_ocr` failure → original crop.

Worst case the feature silently degrades to today's pipeline. Consistent with
every other best-effort perception feature (active-window-crop OCR, UIA
injection, etc.).

## Testing

### Unit — `tests/test_preprocess.py`

- `cap_to_height`: 3840×2160 → height 1080, `inv == 2.0`, width 1920; an image
  ≤1080 tall → `(image, 1.0)`; `max_height <= 0` → identity `(image, 1.0)`.
- `denoise_light`: preserves dimensions and 3 channels.
- `preprocess_for_ocr`: returns 3-channel image with unchanged dimensions;
  with `binarize=True`, pixel values are near {0, 255}.
- `scale_bbox`: component-wise multiply and integer rounding.

### Integration — `tests/test_perception.py`

- With a `mock` detector and a fake OCR returning a known box on a downscaled
  image, assert the final bbox equals the scaled-back physical coordinates and
  is offset correctly for the active-window crop.
- With `perception_preprocess_enabled=False`, assert the produced bboxes are
  identical to today's (regression guard for the master switch).

## Out of scope (YAGNI)

- Lossy/JPEG compression of screenshots.
- Per-branch denoise kernel tuning knobs (fixed sensible kernels for now).
- Caching preprocessed frames.
- Any change to the OCR/detector engine internals or the DPI/scaling layer.
