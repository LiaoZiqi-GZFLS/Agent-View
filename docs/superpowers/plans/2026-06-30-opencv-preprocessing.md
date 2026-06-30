# OpenCV Screenshot Preprocessing — Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Insert an OpenCV preprocessing stage before all visual processing: shared 1080p-height cap, detector light denoise, OCR grayscale+Gaussian denoise with opt-in binarization, and scale all bboxes back to physical pixels.

**Architecture:** A new pure-cv2/numpy module `perception/preprocess.py` provides `cap_to_height`, `denoise_light`, `preprocess_for_ocr`, and `scale_bbox`. The existing `perception/__init__.py::get_screen_representation` calls them at two seams: one shared cap before detection, and OCR preprocessing inside `_ocr_regions`, with a single `inv_factor` restoring every bbox to physical pixels.

**Tech Stack:** Python 3.10+, OpenCV (`cv2`), NumPy, PIL, project `Settings`, `pytest`.

---

## File structure

| File | Action | Responsibility |
|------|--------|----------------|
| `src/agent_controller/perception/preprocess.py` | create | Pure preprocessing functions (cap, denoise, OCR chain, bbox scaling). |
| `src/agent_controller/config.py` | modify | Add `perception_preprocess_enabled`, `perception_max_height`, `perception_ocr_binarize`. |
| `.env.example` | modify | Document the three new flags. |
| `src/agent_controller/perception/__init__.py` | modify | Wire preprocessing into `_ocr_regions` and `get_screen_representation`; restore bboxes to physical pixels. |
| `tests/test_preprocess.py` | create | Unit tests for the pure functions. |
| `tests/test_perception.py` | modify | Integration tests: bbox scaling + master-switch regression. |
| `CLAUDE.md` | modify | Add preprocessing line to the perception/detection conventions bullet. |

---

### Task 1: Add preprocessing configuration flags

**Files:**
- Modify: `src/agent_controller/config.py`
- Modify: `.env.example`
- Test: `tests/test_config.py`

- [ ] **Step 1: Add settings to `src/agent_controller/config.py`**

  Insert immediately after the existing `perception_ocr_active_window_only` block (around line 69):

  ```python
  # OpenCV screenshot preprocessing: cap tall screenshots to 1080p height and
  # apply light denoising before detector / OCR. Master switch; when False the
  # pipeline is byte-for-byte the previous behavior.
  perception_preprocess_enabled: bool = True

  # Maximum screenshot height in pixels. Images taller than this are uniformly
  # scaled down so height == max_height, preserving aspect. <= 0 disables only
  # the resize (denoising still runs if the master switch is on).
  perception_max_height: int = 1080

  # OCR branch: enable adaptive threshold + invert + morphology opening to
  # remove fine specks. Default is grayscale + Gaussian denoise only, because
  # binarization can hurt deep-learning OCR on many real UIs.
  perception_ocr_binarize: bool = False
  ```

- [ ] **Step 2: Document flags in `.env.example`**

  Add after the `PERCEPTION_OCR_ACTIVE_WINDOW_ONLY=true` line:

  ```text
  # OpenCV 截图预处理：超过 1080p 高度时统一缩放，并做降噪。
  # false 关闭整个预处理流程（与旧行为逐字节一致）。
  PERCEPTION_PREPROCESS_ENABLED=true
  # 高度上限（像素）。<=0 时仅保留降噪，不做缩放。
  PERCEPTION_MAX_HEIGHT=1080
  # OCR 额外做自适应二值化 + 反相 + 去细噪。默认只到灰度 + 高斯降噪。
  PERCEPTION_OCR_BINARIZE=false
  ```

- [ ] **Step 3: Add config defaults test**

  In `tests/test_config.py`, append:

  ```python
  def test_preprocess_settings_defaults():
      assert settings.perception_preprocess_enabled is True
      assert settings.perception_max_height == 1080
      assert settings.perception_ocr_binarize is False
  ```

- [ ] **Step 4: Run config tests**

  Run: `pytest tests/test_config.py -q`
  Expected: PASS

- [ ] **Step 5: Commit**

  ```bash
  git add src/agent_controller/config.py .env.example tests/test_config.py
  git commit -m "config(perception): add OpenCV preprocessing flags"
  ```

---

### Task 2: Implement pure preprocessing functions

**Files:**
- Create: `src/agent_controller/perception/preprocess.py`
- Test: `tests/test_preprocess.py`

- [ ] **Step 1: Write the failing unit tests**

  Create `tests/test_preprocess.py`:

  ```python
  import numpy as np
  import pytest
  from PIL import Image

  from agent_controller.perception.preprocess import (
      cap_to_height,
      denoise_light,
      preprocess_for_ocr,
      scale_bbox,
  )


  def test_cap_to_height_scales_4k_to_1080p():
      img = Image.new("RGB", (3840, 2160), color="white")
      out, inv = cap_to_height(img, 1080)

      assert out.size == (1920, 1080)
      assert inv == pytest.approx(2.0)


  def test_cap_to_height_identity_when_already_small():
      img = Image.new("RGB", (640, 480), color="white")
      out, inv = cap_to_height(img, 1080)

      assert out is img
      assert inv == 1.0


  def test_cap_to_height_identity_when_max_height_zero():
      img = Image.new("RGB", (2000, 2000), color="white")
      out, inv = cap_to_height(img, 0)

      assert out is img
      assert inv == 1.0


  def test_cap_to_height_preserves_aspect_for_odd_heights():
      # 2000x1500 -> 1440x1080, inv = 1500/1080 = 1.388...
      img = Image.new("RGB", (2000, 1500), color="white")
      out, inv = cap_to_height(img, 1080)

      assert out.height == 1080
      # width rounded to nearest int, within 1
      assert abs(out.width - 1440) <= 1
      assert inv == pytest.approx(1500 / 1080)


  def test_denoise_light_preserves_size_and_channels():
      img = Image.new("RGB", (100, 80), color="white")
      out = denoise_light(img)

      assert out.size == img.size
      assert out.mode == "RGB"


  def test_preprocess_for_ocr_returns_3channel_same_size():
      img = Image.new("RGB", (120, 60), color="white")
      out = preprocess_for_ocr(img, binarize=False)

      assert out.size == img.size
      assert out.mode == "RGB"


  def test_preprocess_for_ocr_binarize_produces_binary_like_pixels():
      img = Image.new("RGB", (120, 60), color="white")
      draw = Image.ImageDraw.Draw(img)
      draw.rectangle([20, 20, 100, 40], fill="black")

      out = preprocess_for_ocr(img, binarize=True)

      arr = np.array(out)
      # With adaptive threshold on a two-tone image, nearly every pixel is 0 or 255.
      unique = np.unique(arr)
      assert len(unique) <= 4


  def test_scale_bbox_rounds_and_multiplies():
      assert scale_bbox((10, 20, 30, 40), 1.5) == (15, 30, 45, 60)
      assert scale_bbox((3, 3, 3, 3), 2.0) == (6, 6, 6, 6)


  def test_scale_bbox_noop_at_factor_one():
      assert scale_bbox((7, 8, 9, 10), 1.0) == (7, 8, 9, 10)
  ```

- [ ] **Step 2: Run tests to verify they fail**

  Run: `pytest tests/test_preprocess.py -q`
  Expected: FAIL with `ModuleNotFoundError` / import errors.

- [ ] **Step 3: Implement `src/agent_controller/perception/preprocess.py`**

  ```python
  """OpenCV preprocessing helpers for the perception pipeline.

  Pure functions over PIL Images. Any caller that needs best-effort behavior
  can fall back to identity on exception.
  """"""

  from typing import Tuple

  from PIL import Image


  def cap_to_height(image: Image.Image, max_height: int) -> Tuple[Image.Image, float]:
      """Uniform-resize an image so its height is at most ``max_height``.

      If ``max_height`` is non-positive or the image is already short enough,
      returns ``(image, 1.0)`` unchanged. Otherwise scales by
      ``s = max_height / H0`` using INTER_AREA and returns ``(resized, inv)``
      where ``inv = 1/s = H0 / max_height`` is the factor that maps bboxes back
      to the original physical pixel space.
      """
      if max_height <= 0 or image.height <= max_height:
          return image, 1.0

      import cv2
      import numpy as np

      s = max_height / image.height
      new_w = max(1, int(round(image.width * s)))
      new_h = max_height
      arr = np.array(image)
      resized = cv2.resize(arr, (new_w, new_h), interpolation=cv2.INTER_AREA)
      return Image.fromarray(resized), float(1.0 / s)


  def denoise_light(image: Image.Image) -> Image.Image:
      """Light, edge-preserving denoise for the detector branch.

      Input/output are 3-channel RGB, dimensions unchanged. Uses a small
      median blur to remove screen speckle without destroying the edges the
      OpenCV detector depends on.
      """
      import cv2
      import numpy as np

      arr = np.array(image)
      out = cv2.medianBlur(arr, 3)
      return Image.fromarray(out)


  def preprocess_for_ocr(image: Image.Image, binarize: bool) -> Image.Image:
      """OCR branch preprocessing.

      Always converts BGR->grayscale and applies a light Gaussian blur to
      suppress screen noise. If ``binarize`` is true, also applies adaptive
      threshold + invert and an opening morph to remove fine specks.

      Returns a 3-channel image so the downstream OCR engines (which expect
      RGB/BGR arrays) receive the channel count they need without branching
      their internals.
      """
      import cv2
      import numpy as np

      arr = np.array(image)
      gray = cv2.cvtColor(arr, cv2.COLOR_RGB2GRAY)
      blurred = cv2.GaussianBlur(gray, (3, 3), 0)

      if binarize:
          binary = cv2.adaptiveThreshold(
              blurred,
              255,
              cv2.ADAPTIVE_THRESH_GAUSSIAN_C,
              cv2.THRESH_BINARY_INV,
              11,
              2,
          )
          kernel = np.ones((2, 2), dtype=np.uint8)
          cleaned = cv2.morphologyEx(binary, cv2.MORPH_OPEN, kernel)
      else:
          cleaned = blurred

      # Replicate to 3 channels so the rest of the pipeline stays RGB-compatible.
      three = cv2.cvtColor(cleaned, cv2.COLOR_GRAY2RGB)
      return Image.fromarray(three)


  def scale_bbox(bbox: Tuple[int, int, int, int], factor: float) -> Tuple[int, int, int, int]:
      """Scale a ``(left, top, width, height)`` box by ``factor``.

      Rounds each component to the nearest integer. A factor of 1.0 is a
      no-op, so callers can always call it without branching.
      """
      l, t, w, h = bbox
      return (
          int(round(l * factor)),
          int(round(t * factor)),
          int(round(w * factor)),
          int(round(h * factor)),
      )
  ```

- [ ] **Step 4: Run tests to verify they pass**

  Run: `pytest tests/test_preprocess.py -q`
  Expected: PASS

- [ ] **Step 5: Commit**

  ```bash
  git add tests/test_preprocess.py src/agent_controller/perception/preprocess.py
  git commit -m "feat(perception): OpenCV preprocessing helpers"
  ```

---

### Task 3: Wire preprocessing into the perception hub

**Files:**
- Modify: `src/agent_controller/perception/__init__.py`
- Test: `tests/test_perception.py`

- [ ] **Step 1: Add the failing integration tests**

  Append to `tests/test_perception.py`:

  ```python
  # --- OpenCV preprocessing integration -------------------------------------

  class _FakeDetector:
      """Returns one element whose bbox equals the image size so we can assert
      the downscale has been undone."""

      def __init__(self, bbox):
          self.bbox = bbox

      def detect(self, image):
          return [UIElement(type="button", bbox=self.bbox, confidence=0.9, text="")]


  def test_preprocessing_restores_detector_bboxes_to_physical(monkeypatch, tmp_path):
      import agent_controller.perception as perception
      from agent_controller.perception import get_screen_representation

      # 1920x1200 screen; with max_height=1080, inv = 1200/1080 = 1.111...
      monkeypatch.setattr(perception.settings, "perception_preprocess_enabled", True)
      monkeypatch.setattr(perception.settings, "perception_max_height", 1080)
      monkeypatch.setattr(perception.settings, "perception_ocr_active_window_only", False)

      fake_screen = Image.new("RGB", (1920, 1200), color="white")
      # detector will receive the capped 1920x1080 image and report full-image box
      fake_detector = _FakeDetector(bbox=(0, 0, 1920, 1080))
      monkeypatch.setattr(perception, "_capture_screen", lambda: fake_screen)
      monkeypatch.setattr(perception, "get_active_window", lambda: None)
      monkeypatch.setattr(perception, "get_detector", lambda: fake_detector)
      # No real OCR needed: disable by returning empty
      monkeypatch.setattr(perception, "get_ocr_engine", lambda: type("E", (), {"recognize": lambda self, image: []})())

      rep = get_screen_representation()

      assert len(rep.marked) == 1
      # physical box must be restored to (0,0,1920,1200)
      assert rep.marked[0].bbox == (0, 0, 1920, 1200)


  def test_preprocessing_restores_ocr_bboxes_to_physical(monkeypatch, tmp_path):
      import agent_controller.perception as perception
      from agent_controller.perception import get_screen_representation

      monkeypatch.setattr(perception.settings, "perception_preprocess_enabled", True)
      monkeypatch.setattr(perception.settings, "perception_max_height", 1080)
      monkeypatch.setattr(perception.settings, "perception_ocr_active_window_only", False)

      fake_screen = Image.new("RGB", (1920, 1200), color="white")
      fake_ocr = _RecordingOCR()  # returns (5,5,10,10) on whatever image it sees
      fake_detector = type("D", (), {"detect": lambda self, image: []})()

      monkeypatch.setattr(perception, "_capture_screen", lambda: fake_screen)
      monkeypatch.setattr(perception, "get_active_window", lambda: None)
      monkeypatch.setattr(perception, "get_detector", lambda: fake_detector)
      monkeypatch.setattr(perception, "get_ocr_engine", lambda: fake_ocr)

      rep = get_screen_representation()

      # OCR ran on the capped 1080p image; (5,5,10,10) scaled back by inv=1200/1080
      assert len(rep.marked) == 1
      inv = 1200 / 1080
      x, y, w, h = rep.marked[0].bbox
      assert (x, y, w, h) == (
          int(round(5 * inv)),
          int(round(5 * inv)),
          int(round(10 * inv)),
          int(round(10 * inv)),
      )


  def test_preprocessing_disabled_is_identity(monkeypatch, tmp_path):
      import agent_controller.perception as perception
      from agent_controller.perception import get_screen_representation

      monkeypatch.setattr(perception.settings, "perception_preprocess_enabled", False)
      monkeypatch.setattr(perception.settings, "perception_ocr_active_window_only", False)

      fake_screen = Image.new("RGB", (640, 480), color="white")
      fake_ocr = _RecordingOCR()
      fake_detector = type("D", (), {"detect": lambda self, image: []})()

      monkeypatch.setattr(perception, "_capture_screen", lambda: fake_screen)
      monkeypatch.setattr(perception, "get_active_window", lambda: None)
      monkeypatch.setattr(perception, "get_detector", lambda: fake_detector)
      monkeypatch.setattr(perception, "get_ocr_engine", lambda: fake_ocr)

      rep = get_screen_representation()

      # no downscale happened, so OCR bbox is returned verbatim
      assert rep.marked[0].bbox == (5, 5, 10, 10)
  ```

- [ ] **Step 2: Run tests to verify they fail**

  Run: `pytest tests/test_perception.py::test_preprocessing_restores_detector_bboxes_to_physical tests/test_perception.py::test_preprocessing_restores_ocr_bboxes_to_physical tests/test_perception.py::test_preprocessing_disabled_is_identity -q`
  Expected: FAIL (preprocessing not wired).

- [ ] **Step 3: Wire preprocessing into `perception/__init__.py`**

  Add import near the top (after the OCR import block, line 25):

  ```python
  from agent_controller.perception.preprocess import (
      cap_to_height,
      denoise_light,
      preprocess_for_ocr,
      scale_bbox,
  )
  ```

  Add helper after `_capture_screen()` (around line 55):

  ```python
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
          logger.warning("detector denoise failed; using uncapped image", exc_info=True)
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
  ```

  Change `_ocr_regions` signature and body. Replace the existing function
  (lines 84-119) with:

  ```python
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
  ```

  Update `get_screen_representation` body. Replace lines 129-140 with:

  ```python
  image = _capture_screen()

  try:
      window = get_active_window()
  except Exception:  # noqa: BLE001 - window info is best-effort context
      window = None

  work_image, inv = _prepare_work_image(image)
  detector = get_detector()
  ocr = get_ocr_engine()

  det_image = _prepare_detector_image(work_image)
  visual_elements = detector.detect(det_image)
  for e in visual_elements:
      e.bbox = scale_bbox(e.bbox, inv)

  text_regions = _ocr_regions(ocr, work_image, window, inv)
  ```

- [ ] **Step 4: Run the new integration tests**

  Run: `pytest tests/test_perception.py::test_preprocessing_restores_detector_bboxes_to_physical tests/test_perception.py::test_preprocessing_restores_ocr_bboxes_to_physical tests/test_perception.py::test_preprocessing_disabled_is_identity -q`
  Expected: PASS

- [ ] **Step 5: Run all perception tests**

  Run: `pytest tests/test_perception.py -q`
  Expected: PASS, plus any pre-existing environment-specific failures.

- [ ] **Step 6: Commit**

  ```bash
  git add src/agent_controller/perception/__init__.py tests/test_perception.py
  git commit -m "feat(perception): wire OpenCV preprocessing into screenshot pipeline"
  ```

---

### Task 4: Update documentation

**Files:**
- Modify: `CLAUDE.md`

- [ ] **Step 1: Add a preprocessing bullet in the perception section**

  In the "OCR/detector engines are cached" or "Backend selection is pluggable"
  section, append:

  ```markdown
  - **OpenCV screenshot preprocessing** runs after capture and before the detector/OCR.
    Screenshots taller than 1080p are height-capped (width scaled proportionally);
    the detector sees a light denoised copy; OCR sees grayscale + Gaussian denoise
    by default, with optional adaptive binarization via `PERCEPTION_OCR_BINARIZE=true`.
    All bboxes are scaled back to physical pixels before dedup so clicking is
    unaffected. Disable entirely with `PERCEPTION_PREPROCESS_ENABLED=false`.
  ```

- [ ] **Step 2: Commit**

  ```bash
  git add CLAUDE.md
  git commit -m "docs(perception): document OpenCV preprocessing pipeline"
  ```

---

## Verification

1. **Unit tests:**

   ```bash
   pytest tests/test_preprocess.py tests/test_config.py -q
   ```

   Expected: all pass.

2. **Perception integration tests:**

   ```bash
   pytest tests/test_perception.py -q
   ```

   Expected: all pass (except any pre-existing env-specific issues unrelated
   to this feature).

3. **Full non-integration regression:**

   ```bash
   pytest -m "not integration" -q
   ```

   Expected: zero new failures versus baseline.

4. **Smoke test:**

   ```bash
   python -c "
   from PIL import Image
   from agent_controller.perception.preprocess import (
       cap_to_height, denoise_light, preprocess_for_ocr, scale_bbox,
   )
   img = Image.new('RGB', (3840, 2160), 'white')
   work, inv = cap_to_height(img, 1080)
   print(work.size, inv)
   den = denoise_light(work)
   print(den.mode, den.size)
   ocr = preprocess_for_ocr(work, binarize=False)
   print(ocr.mode, ocr.size)
   print(scale_bbox((10, 20, 30, 40), inv))
   "
   ```

   Expected: `(1920, 1080) 2.0`, `RGB (1920, 1080)`, `RGB (1920, 1080)`,
   scaled bbox matching `inv`.

---

## Self-review checklist

- [ ] Spec coverage: every spec requirement (shared cap, detector branch, OCR
      branch, binarize flag, single-factor bbox restoration, best-effort error
      handling, tests) maps to a task in this plan.
- [ ] No placeholders: every step contains exact code, commands, and expected
      output.
- [ ] Type consistency: `cap_to_height` returns `(Image.Image, float)`;
      `_ocr_regions` gains `inv: float` with default `1.0`;
      `scale_bbox` is used for both detector and OCR bboxes.
- [ ] Click-correctness: every bbox is multiplied by `inv` before leaving the
      perception hub; UIA injection happens after bbox restoration, so it still
      receives physical pixels as today.
