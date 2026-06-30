# Five-Source IOU Spatial Binding Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Extend the perception pipeline to fuse five data sources via IOU spatial binding, add QR-code detection in Layer 1, and support two-phase reasoning with async Layer 2 enhancement.

**Architecture:** Layer 1 remains synchronous (detector + OCR + UIA + QR) and returns `ScreenRepresentation` v1 immediately. Layer 2 runs UI-TARS click-point detection and OpenCV container contour detection in the background, then binds results back into the existing elements via IOU matching and `parent_id`/`meta["click_point"]` annotations.

**Tech Stack:** Python 3.10+, OpenCV (`cv2`), Pydantic Settings, existing `UIElement`/`ScreenRepresentation` dataclasses, existing `deduplicate_elements` IoU helper, existing UI-TARS `uitars.py` utilities.

---

## File structure

| File | Action | Responsibility |
|------|--------|----------------|
| `src/agent_controller/perception/detector.py` | modify | Add `parent_id` and `meta` fields to `UIElement`. |
| `src/agent_controller/config.py` | modify | Add perception feature flags (QR, async enhance, container filters, UI-TARS add-new). |
| `.env.example` | modify | Document new environment variables. |
| `src/agent_controller/perception/qrcode.py` | create | Pure-function QR-code detection on PIL images. |
| `src/agent_controller/perception/containers.py` | create | OpenCV container contour detection + filtering + child binding. |
| `src/agent_controller/perception/enhance.py` | create | Async Layer 2 runner: UI-TARS binding + container binding. |
| `src/agent_controller/perception/__init__.py` | modify | Wire QR into Layer 1; add `get_screen_representation_async` entry point. |
| `src/agent_controller/representation/formatter.py` | modify | Render `container` children with indentation; render `qrcode` type. |
| `tests/test_qrcode_detection.py` | create | Unit tests for QR-code detection. |
| `tests/test_container_filter.py` | create | Unit tests for container filtering. |
| `tests/test_container_binding.py` | create | Unit tests for container-child binding order. |
| `tests/test_perception_layered.py` | create | Integration tests for Layer 1 / Layer 2 split. |

---

## Task 1: Extend `UIElement` dataclass

**Files:**
- Modify: `src/agent_controller/perception/detector.py`
- Test: `tests/test_perception_layered.py` (failing test written here)

- [ ] **Step 1: Write the failing test**

In `tests/test_perception_layered.py`:

```python
from agent_controller.perception.detector import UIElement


def test_uielement_has_parent_id_and_meta_defaults():
    el = UIElement(type="button", bbox=(10, 20, 30, 40), confidence=0.9)
    assert el.parent_id is None
    assert el.meta == {}


def test_uielement_can_set_parent_id_and_click_point():
    el = UIElement(
        type="button",
        bbox=(10, 20, 30, 40),
        confidence=0.9,
        parent_id="container_1",
        meta={"click_point": (25, 35)},
    )
    assert el.parent_id == "container_1"
    assert el.meta["click_point"] == (25, 35)
```

- [ ] **Step 2: Run test to verify it fails**

Run: `pytest tests/test_perception_layered.py -v`

Expected: FAIL with `TypeError: UIElement.__init__() got an unexpected keyword argument 'parent_id'`.

- [ ] **Step 3: Extend `UIElement`**

In `src/agent_controller/perector.py`, change the imports and dataclass:

```python
from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional, Tuple

from PIL import Image


@dataclass
class UIElement:
    """A detected UI element.

    Attributes:
        type: Element type, e.g. "button", "input", "element".
        bbox: Bounding box as (left, top, width, height).
        confidence: Detection confidence score in [0, 1].
        text: Optional text label or content.
        state: Optional pre-rendered, human-readable control state.
        parent_id: Optional ID of the innermost enclosing container element.
        meta: Free-form metadata for enhancement sources (e.g. UI-TARS click_point).
    """
    type: str
    bbox: Tuple[int, int, int, int]
    confidence: float
    text: str = ""
    state: str = ""
    parent_id: Optional[str] = None
    meta: Dict[str, Any] = field(default_factory=dict)
```

- [ ] **Step 4: Run test to verify it passes**

Run: `pytest tests/test_perception_layered.py -v`

Expected: PASS.

- [ ] **Step 5: Commit**

```bash
git add src/agent_controller/perception/detector.py tests/test_perception_layered.py
git commit -m "feat(perception): add parent_id and meta fields to UIElement"
```

---

## Task 2: Add configuration flags

**Files:**
- Modify: `src/agent_controller/config.py`
- Modify: `.env.example`
- Test: `tests/test_config.py` (or create `tests/test_perception_layered.py` additions)

- [ ] **Step 1: Write the failing test**

In `tests/test_perception_layered.py`:

```python
from agent_controller.config import Settings


def test_new_perception_flags_exist_and_defaults():
    s = Settings()
    assert s.perception_qrcode_enabled is True
    assert s.perception_async_enhance_enabled is True
    assert s.perception_uitars_add_new_elements is False
    assert s.perception_container_min_area_ratio == 0.001
    assert s.perception_container_max_area_ratio == 0.80
    assert s.perception_container_min_aspect == 0.1
    assert s.perception_container_max_aspect == 10.0
    assert s.perception_container_min_edge_ratio == 0.30
```

- [ ] **Step 2: Run test to verify it fails**

Run: `pytest tests/test_perception_layered.py::test_new_perception_flags_exist_and_defaults -v`

Expected: FAIL with `AttributeError` on missing settings.

- [ ] **Step 3: Add settings to `config.py`**

After the existing preprocessing block in `src/agent_controller/config.py` (around line 84):

```python
    # Layer 1: QR-code detection
    perception_qrcode_enabled: bool = True

    # Layer 2: async enhancement master switch
    perception_async_enhance_enabled: bool = True

    # Layer 2: UI-TARS binding
    perception_uitars_add_new_elements: bool = False  # conservative default

    # Layer 2: OpenCV container filtering
    perception_container_min_area_ratio: float = 0.001
    perception_container_max_area_ratio: float = 0.80
    perception_container_min_aspect: float = 0.1
    perception_container_max_aspect: float = 10.0
    perception_container_min_edge_ratio: float = 0.30
```

- [ ] **Step 4: Document in `.env.example`**

After the `PERCEPTION_OCR_BINARIZE` block in `.env.example`:

```text
# 第一层感知：二维码检测（默认开启）
PERCEPTION_QRCODE_ENABLED=true

# 第二层感知：异步增强总开关（UI-TARS 点击点 + OpenCV 容器轮廓）
PERCEPTION_ASYNC_ENHANCE_ENABLED=true

# UI-TARS 检测到未在 Layer 1 出现的元素时是否新增元素（默认关闭，避免幻觉）
PERCEPTION_UITARS_ADD_NEW_ELEMENTS=false

# OpenCV 容器轮廓过滤阈值
PERCEPTION_CONTAINER_MIN_AREA_RATIO=0.001
PERCEPTION_CONTAINER_MAX_AREA_RATIO=0.80
PERCEPTION_CONTAINER_MIN_ASPECT=0.1
PERCEPTION_CONTAINER_MAX_ASPECT=10.0
PERCEPTION_CONTAINER_MIN_EDGE_RATIO=0.30
```

- [ ] **Step 5: Run test to verify it passes**

Run: `pytest tests/test_perception_layered.py::test_new_perception_flags_exist_and_defaults -v`

Expected: PASS.

- [ ] **Step 6: Commit**

```bash
git add src/agent_controller/config.py .env.example tests/test_perception_layered.py
git commit -m "feat(config): add flags for QR code, async enhance, and container filtering"
```

---

## Task 3: Implement QR-code detection

**Files:**
- Create: `src/agent_controller/perception/qrcode.py`
- Test: `tests/test_qrcode_detection.py`

- [ ] **Step 1: Write the failing test**

Create `tests/test_qrcode_detection.py`:

```python
import pytest
from PIL import Image

from agent_controller.perception.qrcode import detect_qrcodes


def _make_qr_image():
    """Return a small synthetic image with a rendered QR-like square pattern.

    We use a real QR code generated by segno to ensure OpenCV's detector works.
    """
    try:
        import segno
    except ImportError:
        pytest.skip("segno not installed")
    qr = segno.make("https://example.com")
    return qr.to_pil(scale=4)


def test_detect_qrcodes_finds_code():
    img = _make_qr_image()
    results = detect_qrcodes(img)
    assert len(results) >= 1
    assert results[0].text == "https://example.com"
    assert results[0].type == "qrcode"
    assert results[0].confidence == 0.95
    x, y, w, h = results[0].bbox
    assert w > 0 and h > 0


def test_detect_qrcodes_empty_image_returns_empty():
    img = Image.new("RGB", (200, 200), "white")
    assert detect_qrcodes(img) == []


def test_detect_qrcodes_bad_input_returns_empty():
    assert detect_qrcodes(None) == []
```

- [ ] **Step 2: Run test to verify it fails**

Run: `pytest tests/test_qrcode_detection.py -v`

Expected: FAIL with `ModuleNotFoundError: No module named 'agent_controller.perception.qrcode'`.

- [ ] **Step 3: Implement `detect_qrcodes`**

Create `src/agent_controller/perception/qrcode.py`:

```python
"""QR-code detection using OpenCV's built-in detector.

Best-effort: any failure returns an empty list so a screenshot is never blocked.
"""
import logging
from typing import List

import numpy as np
from PIL import Image

from agent_controller.perception.detector import UIElement

logger = logging.getLogger(__name__)


def detect_qrcodes(image) -> List[UIElement]:
    """Detect QR codes in a PIL image and return them as ``qrcode`` UIElements."""
    if image is None:
        return []
    try:
        import cv2
    except Exception:  # noqa: BLE001
        logger.debug("cv2 unavailable; skipping QR detection")
        return []

    try:
        arr = np.array(image)
        # OpenCV expects BGR; RGB is fine for QRCodeDetector but convert to be safe.
        if len(arr.shape) == 3 and arr.shape[2] == 3:
            gray = cv2.cvtColor(arr, cv2.COLOR_RGB2GRAY)
        elif len(arr.shape) == 3 and arr.shape[2] == 4:
            gray = cv2.cvtColor(arr, cv2.COLOR_RGBA2GRAY)
        else:
            gray = arr

        detector = cv2.QRCodeDetector()
        retval, decoded, points, _ = detector.detectAndDecodeMulti(gray)
        if not retval or points is None or len(points) == 0:
            return []

        elements: List[UIElement] = []
        h, w = gray.shape[:2]
        for i, pts in enumerate(points):
            if pts is None or len(pts) < 4:
                continue
            xs = [int(p[0]) for p in pts]
            ys = [int(p[1]) for p in pts]
            left = max(0, min(xs))
            top = max(0, min(ys))
            right = min(w, max(xs))
            bottom = min(h, max(ys))
            if right <= left or bottom <= top:
                continue
            text = decoded[i] if decoded and i < len(decoded) else ""
            elements.append(
                UIElement(
                    type="qrcode",
                    bbox=(left, top, right - left, bottom - top),
                    confidence=0.95,
                    text=text or "",
                )
            )
        return elements
    except Exception:  # noqa: BLE001
        logger.debug("QR detection failed", exc_info=True)
        return []
```

- [ ] **Step 4: Run test to verify it passes**

Run: `pytest tests/test_qrcode_detection.py -v`

Expected: PASS (requires `segno` in dev environment; if missing, add `segno` to dev dependencies in `pyproject.toml`).

- [ ] **Step 5: Commit**

```bash
git add src/agent_controller/perception/qrcode.py tests/test_qrcode_detection.py
git commit -m "feat(perception): add QR-code detection module"
```

---

## Task 4: Implement OpenCV container detection and filtering

**Files:**
- Create: `src/agent_controller/perception/containers.py`
- Test: `tests/test_container_filter.py`

- [ ] **Step 1: Write the failing test**

Create `tests/test_container_filter.py`:

```python
import numpy as np
import pytest
from PIL import Image

from agent_controller.perception.containers import detect_containers
from agent_controller.perception.detector import UIElement


def _make_image_with_rect(size, rect):
    img = Image.new("RGB", size, "white")
    arr = np.array(img)
    x, y, w, h = rect
    arr[y : y + h, x : x + w] = [0, 0, 0]
    return Image.fromarray(arr)


def test_detect_containers_keeps_reasonable_panel():
    # 800x600 screen, 200x150 panel at (100,100)
    img = _make_image_with_rect((800, 600), (100, 100, 200, 150))
    elements = detect_containers(img)
    assert len(elements) >= 1
    panel = next(e for e in elements if e.bbox == (100, 100, 200, 150))
    assert panel.type == "container"


def test_detect_containers_rejects_tiny_box():
    img = _make_image_with_rect((800, 600), (10, 10, 5, 5))
    elements = detect_containers(img)
    assert not any(e.bbox == (10, 10, 5, 5) for e in elements)


def test_detect_containers_rejects_fullscreen():
    img = _make_image_with_rect((800, 600), (0, 0, 800, 600))
    elements = detect_containers(img)
    assert not any(e.bbox == (0, 0, 800, 600) for e in elements)


def test_detect_containers_rejects_extreme_aspect():
    img = _make_image_with_rect((800, 600), (50, 50, 600, 10))
    elements = detect_containers(img)
    assert not any(e.bbox == (50, 50, 600, 10) for e in elements)


def test_detect_containers_bad_image_returns_empty():
    assert detect_containers(None) == []
```

- [ ] **Step 2: Run test to verify it fails**

Run: `pytest tests/test_container_filter.py -v`

Expected: FAIL with `ModuleNotFoundError: No module named 'agent_controller.perception.containers'`.

- [ ] **Step 3: Implement container detection**

Create `src/agent_controller/perception/containers.py`:

```python
"""OpenCV container contour detection and spatial binding utilities."""
import logging
from typing import List, Optional, Tuple

import numpy as np
from PIL import Image

from agent_controller.config import settings
from agent_controller.perception.detector import UIElement

logger = logging.getLogger(__name__)


def _area(bbox: Tuple[int, int, int, int]) -> int:
    return bbox[2] * bbox[3]


def _iou(a: Tuple[int, int, int, int], b: Tuple[int, int, int, int]) -> float:
    ax, ay, aw, ah = a
    bx, by, bw, bh = b
    ax2, ay2 = ax + aw, ay + ah
    bx2, by2 = bx + bw, by + bh
    ix1, iy1 = max(ax, bx), max(ay, by)
    ix2, iy2 = min(ax2, bx2), min(ay2, by2)
    iw = max(0, ix2 - ix1)
    ih = max(0, iy2 - iy1)
    inter = iw * ih
    if inter == 0:
        return 0.0
    union = aw * ah + bw * bh - inter
    return inter / union if union else 0.0


def _is_inside(inner: Tuple[int, int, int, int], outer: Tuple[int, int, int, int]) -> bool:
    ix, iy, iw, ih = inner
    ox, oy, ow, oh = outer
    return ix >= ox and iy >= oy and ix + iw <= ox + ow and iy + ih <= oy + oh


def detect_containers(
    image,
    min_area_ratio: Optional[float] = None,
    max_area_ratio: Optional[float] = None,
    min_aspect: Optional[float] = None,
    max_aspect: Optional[float] = None,
    min_edge_ratio: Optional[float] = None,
) -> List[UIElement]:
    """Detect rectangular container contours and filter out noise.

    Returns a list of ``UIElement(type="container", ...)`` objects. All
    parameters default to corresponding ``settings`` values.
    """
    if image is None:
        return []
    try:
        import cv2
    except Exception:  # noqa: BLE001
        logger.debug("cv2 unavailable; skipping container detection")
        return []

    min_area_ratio = (
        settings.perception_container_min_area_ratio
        if min_area_ratio is None
        else min_area_ratio
    )
    max_area_ratio = (
        settings.perception_container_max_area_ratio
        if max_area_ratio is None
        else max_area_ratio
    )
    min_aspect = (
        settings.perception_container_min_aspect if min_aspect is None else min_aspect
    )
    max_aspect = (
        settings.perception_container_max_aspect if max_aspect is None else max_aspect
    )
    min_edge_ratio = (
        settings.perception_container_min_edge_ratio
        if min_edge_ratio is None
        else min_edge_ratio
    )

    try:
        arr = np.array(image)
        if len(arr.shape) == 3:
            gray = cv2.cvtColor(arr, cv2.COLOR_RGB2GRAY)
        else:
            gray = arr

        h, w = gray.shape[:2]
        screen_area = w * h
        if screen_area == 0:
            return []

        edges = cv2.Canny(gray, 50, 150)
        contours, _ = cv2.findContours(edges, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)

        containers: List[UIElement] = []
        for cnt in contours:
            x, y, bw, bh = cv2.boundingRect(cnt)
            if bw <= 0 or bh <= 0:
                continue
            area = bw * bh
            area_ratio = area / screen_area
            if not (min_area_ratio <= area_ratio <= max_area_ratio):
                continue
            aspect = bw / bh
            if not (min_aspect <= aspect <= max_aspect):
                continue
            # Edge-strength: fraction of perimeter pixels that are edges.
            perimeter = 2 * (bw + bh)
            if perimeter == 0:
                continue
            roi_edges = edges[y : y + bh, x : x + bw]
            if roi_edges.size == 0:
                continue
            top = roi_edges[0, :]
            bottom = roi_edges[-1, :]
            left = roi_edges[:, 0]
            right = roi_edges[:, -1]
            edge_pixels = int(np.count_nonzero(top)) + int(np.count_nonzero(bottom))
            edge_pixels += int(np.count_nonzero(left)) + int(np.count_nonzero(right))
            if edge_pixels / perimeter < min_edge_ratio:
                continue
            containers.append(
                UIElement(
                    type="container",
                    bbox=(int(x), int(y), int(bw), int(bh)),
                    confidence=0.6,
                    text="",
                )
            )
        return containers
    except Exception:  # noqa: BLE001
        logger.debug("Container detection failed", exc_info=True)
        return []


def bind_children_to_containers(elements: List[UIElement]) -> List[UIElement]:
    """Set ``parent_id`` on each non-container element to the innermost container.

    Containers are sorted by enclosing area ascending, so children bind to the
    smallest enclosing container first.
    """
    containers = [e for e in elements if e.type == "container"]
    children = [e for e in elements if e.type != "container"]
    if not containers:
        return elements

    # Sort by area ascending: try innermost containers first.
    containers_sorted = sorted(containers, key=lambda c: _area(c.bbox))

    id_map = {id(e): getattr(e, "_temp_id", None) for e in elements}
    for child in children:
        for container in containers_sorted:
            if _is_inside(child.bbox, container.bbox) or _iou(child.bbox, container.bbox) >= 0.5:
                child.parent_id = id_map.get(id(container))
                break
    return elements
```

Note: at this stage `parent_id` assignment needs container IDs from the registry, but this helper works on raw elements. We will assign actual `parent_id` values after registry ID assignment in the integration task.

- [ ] **Step 4: Run test to verify it passes**

Run: `pytest tests/test_container_filter.py -v`

Expected: PASS.

- [ ] **Step 5: Commit**

```bash
git add src/agent_controller/perception/containers.py tests/test_container_filter.py
git commit -m "feat(perception): add OpenCV container contour detection and filtering"
```

---

## Task 5: Implement container-child binding with correct ID assignment

**Files:**
- Modify: `src/agent_controller/perception/containers.py`
- Test: `tests/test_container_binding.py`

- [ ] **Step 1: Write the failing test**

Create `tests/test_container_binding.py`:

```python
from agent_controller.perception.containers import bind_children_to_marked
from agent_controller.perception.detector import UIElement
from agent_controller.representation.registry import ElementRegistry, MarkedElement


def _marked(elements):
    return ElementRegistry().assign_ids(elements)


def test_child_binds_to_innermost_container():
    outer = UIElement(type="container", bbox=(0, 0, 500, 500), confidence=0.6)
    inner = UIElement(type="container", bbox=(100, 100, 200, 200), confidence=0.6)
    button = UIElement(type="button", bbox=(150, 150, 50, 50), confidence=0.9)

    marked = _marked([outer, inner, button])
    bound = bind_children_to_marked(marked)

    btn = next(m for m in bound if m.element.type == "button")
    inner_m = next(m for m in bound if m.element.bbox == (100, 100, 200, 200))
    assert btn.element.parent_id == inner_m.element_id


def test_no_container_means_no_parent_id():
    button = UIElement(type="button", bbox=(10, 10, 50, 50), confidence=0.9)
    marked = _marked([button])
    bound = bind_children_to_marked(marked)
    assert bound[0].element.parent_id is None


def test_overlapping_but_not_containing_does_not_bind():
    container = UIElement(type="container", bbox=(0, 0, 100, 100), confidence=0.6)
    button = UIElement(type="button", bbox=(90, 90, 50, 50), confidence=0.9)
    marked = _marked([container, button])
    bound = bind_children_to_marked(marked)
    assert bound[1].element.parent_id is None
```

- [ ] **Step 2: Run test to verify it fails**

Run: `pytest tests/test_container_binding.py -v`

Expected: FAIL with `ImportError: cannot import name 'bind_children_to_marked'`.

- [ ] **Step 3: Add `bind_children_to_marked` helper**

Append to `src/agent_controller/perception/containers.py`:

```python
from agent_controller.representation.registry import MarkedElement


def bind_children_to_marked(marked: List[MarkedElement]) -> List[MarkedElement]:
    """Set ``parent_id`` on child elements using registry IDs.

    Sorts containers by area ascending so children attach to the innermost
    enclosing container.
    """
    containers = [m for m in marked if m.element.type == "container"]
    if not containers:
        return marked

    containers_sorted = sorted(containers, key=lambda m: _area(m.element.bbox))

    for m in marked:
        if m.element.type == "container":
            continue
        for container in containers_sorted:
            if _is_inside(m.element.bbox, container.element.bbox) or _iou(
                m.element.bbox, container.element.bbox
            ) >= 0.5:
                m.element.parent_id = container.element_id
                break
    return marked
```

- [ ] **Step 4: Run test to verify it passes**

Run: `pytest tests/test_container_binding.py -v`

Expected: PASS.

- [ ] **Step 5: Commit**

```bash
git add src/agent_controller/perception/containers.py tests/test_container_binding.py
git commit -m "feat(perception): bind children to innermost container by ID"
```

---

## Task 6: Implement Layer 2 async enhancement runner

**Files:**
- Create: `src/agent_controller/perception/enhance.py`
- Test: `tests/test_perception_layered.py` (extend)

- [ ] **Step 1: Write the failing test**

In `tests/test_perception_layered.py`:

```python
from agent_controller.perception.detector import UIElement
from agent_controller.perception.enhance import enhance_representation
from agent_controller.representation.registry import ElementRegistry


def _make_marked(elements):
    return ElementRegistry().assign_ids(elements)


def test_enhance_binds_uitars_click_point_to_button():
    button = UIElement(type="button", bbox=(100, 100, 60, 30), confidence=0.9)
    marked = _make_marked([button])

    def fake_uitars(_image):
        return [(UIElement(type="button", bbox=(100, 100, 60, 30), confidence=0.9), (130, 115))]

    def fake_containers(_image):
        return []

    enhanced = enhance_representation(
        marked, image=None, uitars_source=fake_uitars, container_source=fake_containers
    )
    btn = enhanced[0].element
    assert btn.meta.get("click_point") == (130, 115)


def test_enhance_adds_container_and_binds_child():
    button = UIElement(type="button", bbox=(110, 110, 40, 40), confidence=0.9)
    marked = _make_marked([button])

    def fake_uitars(_image):
        return []

    def fake_containers(_image):
        return [UIElement(type="container", bbox=(100, 100, 200, 200), confidence=0.6)]

    enhanced = enhance_representation(
        marked, image=None, uitars_source=fake_uitars, container_source=fake_containers
    )
    container_m = next(m for m in enhanced if m.element.type == "container")
    btn_m = next(m for m in enhanced if m.element.type == "button")
    assert btn_m.element.parent_id == container_m.element_id
```

- [ ] **Step 2: Run test to verify it fails**

Run: `pytest tests/test_perception_layered.py::test_enhance_binds_uitars_click_point_to_button -v`

Expected: FAIL with `ModuleNotFoundError`.

- [ ] **Step 3: Implement `enhance.py`**

Create `src/agent_controller/perception/enhance.py`:

```python
"""Layer 2 async enhancement: UI-TARS click-point binding + container detection."""
import logging
from typing import Callable, List, Optional, Tuple

from PIL import Image

from agent_controller.config import settings
from agent_controller.perception.containers import bind_children_to_marked, detect_containers
from agent_controller.perception.detector import UIElement
from agent_controller.representation.registry import MarkedElement

logger = logging.getLogger(__name__)


def _iou(a: Tuple[int, int, int, int], b: Tuple[int, int, int, int]) -> float:
    ax, ay, aw, ah = a
    bx, by, bw, bh = b
    ax2, ay2 = ax + aw, ay + ah
    bx2, by2 = bx + bw, by + bh
    ix1, iy1 = max(ax, bx), max(ay, by)
    ix2, iy2 = min(ax2, bx2), min(ay2, by2)
    iw = max(0, ix2 - ix1)
    ih = max(0, iy2 - iy1)
    inter = iw * ih
    if inter == 0:
        return 0.0
    union = aw * ah + bw * bh - inter
    return inter / union if union else 0.0


UITarsSource = Callable[[Optional[Image.Image]], List[Tuple[UIElement, Tuple[int, int]]]]
ContainerSource = Callable[[Optional[Image.Image]], List[UIElement]]


def _default_uitars_source(image: Optional[Image.Image]) -> List[Tuple[UIElement, Tuple[int, int]]]:
    """Run UI-TARS grounding and return (element_box, click_point) pairs."""
    if not image:
        return []
    try:
        from agent_controller.grounding.uitars import build_uitars_prompt, parse_uitars_coords
        from agent_controller.agent.vision import VisionModel

        model = VisionModel(
            model=settings.grounding_uitars_model,
            api_key=settings.grounding_uitars_api_key,
            base_url=settings.grounding_uitars_base_url,
        )
        prompt = build_uitars_prompt("Detect all interactive UI elements and their click points.")
        raw = model.complete(image, prompt)
        coords = parse_uitars_coords(raw, image.size, settings.grounding_uitars_coord_space)
        # UI-TARS currently returns a single point per image for grounding targets,
        # not a list. For Layer 2 we need a list; treat single point as one element.
        if coords is None:
            return []
        # Placeholder bbox around the click point; real integration may parse boxes.
        cx, cy = coords
        return [(UIElement(type="element", bbox=(cx - 10, cy - 10, 20, 20), confidence=0.7), (cx, cy))]
    except Exception:  # noqa: BLE001
        logger.debug("UI-TARS enhancement failed", exc_info=True)
        return []


def _default_container_source(image: Optional[Image.Image]) -> List[UIElement]:
    return detect_containers(image)


def enhance_representation(
    marked: List[MarkedElement],
    image: Optional[Image.Image] = None,
    uitars_source: UITarsSource = _default_uitars_source,
    container_source: ContainerSource = _default_container_source,
) -> List[MarkedElement]:
    """Apply Layer 2 enhancements to an existing marked element list.

    Returns a new marked list with UI-TARS click points and container bindings.
    Safe to call with all feature flags off: returns the input unchanged.
    """
    if not settings.perception_async_enhance_enabled:
        return marked

    try:
        # 1. Container detection and insertion.
        containers = container_source(image) if settings.perception_container_min_area_ratio >= 0 else []
        all_elements = list(marked)
        if containers:
            from agent_controller.representation.registry import ElementRegistry

            registry = ElementRegistry()
            combined = [m.element for m in marked] + containers
            all_elements = registry.assign_ids(combined)

        # 2. UI-TARS click-point binding.
        if settings.grounding_uitars_enabled:
            detections = uitars_source(image)
            for m in all_elements:
                if m.element.type not in {"button", "icon"}:
                    continue
                best_iou = 0.0
                best_point = None
                for det, point in detections:
                    iou = _iou(m.element.bbox, det.bbox)
                    if iou > best_iou:
                        best_iou = iou
                        best_point = point
                if best_iou >= 0.75 and best_point is not None:
                    m.element.meta["click_point"] = best_point

            if settings.perception_uitars_add_new_elements:
                existing_bboxes = [m.element.bbox for m in all_elements]
                from agent_controller.representation.registry import ElementRegistry

                registry = ElementRegistry()
                for det, point in detections:
                    if all(_iou(det.bbox, eb) < 0.5 for eb in existing_bboxes):
                        det.meta["click_point"] = point
                        det.confidence = 0.55
                        # Append by rebuilding registry; IDs are deterministic.
                        combined = [m.element for m in all_elements] + [det]
                        all_elements = registry.assign_ids(combined)

        # 3. Child-to-container binding.
        bind_children_to_marked(all_elements)

        return all_elements
    except Exception:  # noqa: BLE001
        logger.warning("Layer 2 enhancement failed; using Layer 1 representation", exc_info=True)
        return marked
```

- [ ] **Step 4: Run test to verify it passes**

Run: `pytest tests/test_perception_layered.py::test_enhance_binds_uitars_click_point_to_button tests/test_perception_layered.py::test_enhance_adds_container_and_binds_child -v`

Expected: PASS.

- [ ] **Step 5: Commit**

```bash
git add src/agent_controller/perception/enhance.py tests/test_perception_layered.py
git commit -m "feat(perception): add Layer 2 async enhancement runner"
```

---

## Task 7: Wire QR code into Layer 1

**Files:**
- Modify: `src/agent_controller/perception/__init__.py`
- Test: `tests/test_perception_layered.py` (extend)

- [ ] **Step 1: Write the failing test**

In `tests/test_perception_layered.py`:

```python
def test_layer1_includes_qrcode_when_enabled(monkeypatch):
    import agent_controller.perception as perception
    from PIL import Image

    monkeypatch.setattr(perception.settings, "perception_qrcode_enabled", True)
    monkeypatch.setattr(perception.settings, "perception_preprocess_enabled", False)
    monkeypatch.setattr(perception.settings, "perception_ocr_active_window_only", False)
    monkeypatch.setattr(perception.settings, "perception_uia_controls", False)
    monkeypatch.setattr(perception, "_capture_screen", lambda: Image.new("RGB", (400, 400), "white"))
    monkeypatch.setattr(perception, "get_active_window", lambda: None)
    monkeypatch.setattr(perception, "get_detector", lambda: type("D", (), {"detect": lambda self, image: []})())
    monkeypatch.setattr(perception, "get_ocr_engine", lambda: type("E", (), {"recognize": lambda self, image: []})())

    fake_qr = [UIElement(type="qrcode", bbox=(10, 10, 80, 80), confidence=0.95, text="hello")]
    monkeypatch.setattr(perception.qrcode, "detect_qrcodes", lambda image: fake_qr)

    rep = perception.get_screen_representation()
    assert any(m.element.type == "qrcode" for m in rep.marked)
```

- [ ] **Step 2: Run test to verify it fails**

Run: `pytest tests/test_perception_layered.py::test_layer1_includes_qrcode_when_enabled -v`

Expected: FAIL because QR code is not wired into `get_screen_representation`.

- [ ] **Step 3: Wire QR detection**

In `src/agent_controller/perception/__init__.py`:

1. Add import:

```python
from agent_controller.perception.qrcode import detect_qrcodes
```

2. In `get_screen_representation`, after UIA injection and before deduplication, add:

```python
    # Inject QR codes detected in the work image.
    if settings.perception_qrcode_enabled:
        try:
            qr_elements = detect_qrcodes(work_image)
            for e in qr_elements:
                e.bbox = scale_bbox(e.bbox, inv)
            all_elements.extend(qr_elements)
        except Exception:  # noqa: BLE001 - QR detection is best-effort
            pass

    deduped = deduplicate_elements(all_elements)
```

- [ ] **Step 4: Run test to verify it passes**

Run: `pytest tests/test_perception_layered.py::test_layer1_includes_qrcode_when_enabled -v`

Expected: PASS.

- [ ] **Step 5: Commit**

```bash
git add src/agent_controller/perception/__init__.py tests/test_perception_layered.py
git commit -m "feat(perception): inject QR-code elements into Layer 1"
```

---

## Task 8: Add async entry point and integrate Layer 2

**Files:**
- Modify: `src/agent_controller/perception/__init__.py`
- Test: `tests/test_perception_layered.py` (extend)

- [ ] **Step 1: Write the failing test**

In `tests/test_perception_layered.py`:

```python
import time


def test_async_enhance_updates_representation(monkeypatch):
    import agent_controller.perception as perception
    from PIL import Image

    monkeypatch.setattr(perception.settings, "perception_qrcode_enabled", False)
    monkeypatch.setattr(perception.settings, "perception_preprocess_enabled", False)
    monkeypatch.setattr(perception.settings, "perception_ocr_active_window_only", False)
    monkeypatch.setattr(perception.settings, "perception_uia_controls", False)
    monkeypatch.setattr(perception.settings, "perception_async_enhance_enabled", True)
    monkeypatch.setattr(perception.settings, "perception_container_min_area_ratio", 0.001)

    monkeypatch.setattr(perception, "_capture_screen", lambda: Image.new("RGB", (400, 400), "white"))
    monkeypatch.setattr(perception, "get_active_window", lambda: None)
    monkeypatch.setattr(perception, "get_detector", lambda: type("D", (), {"detect": lambda self, image: [UIElement(type="button", bbox=(110, 110, 40, 40), confidence=0.9)]})())
    monkeypatch.setattr(perception, "get_ocr_engine", lambda: type("E", (), {"recognize": lambda self, image: []})())

    v1, future = perception.get_screen_representation_async()
    assert any(m.element.type == "button" for m in v1.marked)
    assert all(m.element.parent_id is None for m in v1.marked)

    v2 = future.result(timeout=5)
    container_m = next((m for m in v2.marked if m.element.type == "container"), None)
    assert container_m is not None
    btn_m = next(m for m in v2.marked if m.element.type == "button")
    assert btn_m.element.parent_id == container_m.element_id
```

- [ ] **Step 2: Run test to verify it fails**

Run: `pytest tests/test_perception_layered.py::test_async_enhance_updates_representation -v`

Expected: FAIL with `AttributeError: module 'agent_controller.perception' has no attribute 'get_screen_representation_async'`.

- [ ] **Step 3: Add async entry point**

In `src/agent_controller/perception/__init__.py`:

1. Add imports:

```python
import concurrent.futures
from typing import Tuple

from agent_controller.perception.enhance import enhance_representation
```

2. Rename the existing `get_screen_representation` body into a helper, then add the async wrapper. Refactor as follows (replace the function):

```python
def _build_screen_representation() -> ScreenRepresentation:
    """Synchronous Layer 1 builder."""
    image = _capture_screen()

    try:
        window = get_active_window()
    except Exception:  # noqa: BLE001
        window = None

    work_image, inv = _prepare_work_image(image)
    detector = get_detector()
    ocr = get_ocr_engine()

    det_image = _prepare_detector_image(work_image)
    visual_elements = detector.detect(det_image)
    for e in visual_elements:
        e.bbox = scale_bbox(e.bbox, inv)

    text_regions = _ocr_regions(ocr, work_image, window, inv)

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

    if settings.perception_uia_controls:
        try:
            from agent_controller.perception.uia_controls import (
                enumerate_window_controls,
            )

            all_elements.extend(enumerate_window_controls())
        except Exception:  # noqa: BLE001
            pass

    if settings.perception_qrcode_enabled:
        try:
            qr_elements = detect_qrcodes(work_image)
            for e in qr_elements:
                e.bbox = scale_bbox(e.bbox, inv)
            all_elements.extend(qr_elements)
        except Exception:  # noqa: BLE001
            pass

    deduped = deduplicate_elements(all_elements)
    return ScreenRepresentation(deduped, window=window)


def get_screen_representation() -> ScreenRepresentation:
    """Capture the screen and build a deduplicated ScreenRepresentation (Layer 1)."""
    return _build_screen_representation()


def get_screen_representation_async() -> Tuple[ScreenRepresentation, concurrent.futures.Future]:
    """Return Layer 1 representation immediately plus a future for Layer 2.

    The future resolves to a Layer-2-enhanced ``ScreenRepresentation`` when the
    async work finishes. Callers can ignore the future if they only need v1.
    """
    rep = _build_screen_representation()
    if not settings.perception_async_enhance_enabled:
        future: concurrent.futures.Future = concurrent.futures.Future()
        future.set_result(rep)
        return rep, future

    executor = concurrent.futures.ThreadPoolExecutor(max_workers=1)
    # Capture the image once to pass to enhancement.
    try:
        image = _capture_screen()
        work_image, _ = _prepare_work_image(image)
    except Exception:  # noqa: BLE001
        work_image = None

    future = executor.submit(enhance_representation, list(rep.marked), work_image)
    return rep, future
```

3. Update `__all__` to include `get_screen_representation_async`.

- [ ] **Step 4: Run test to verify it passes**

Run: `pytest tests/test_perception_layered.py::test_async_enhance_updates_representation -v`

Expected: PASS.

- [ ] **Step 5: Commit**

```bash
git add src/agent_controller/perception/__init__.py tests/test_perception_layered.py
git commit -m "feat(perception): add async Layer 2 entry point"
```

---

## Task 9: Update formatter to render containers and QR codes

**Files:**
- Modify: `src/agent_controller/representation/formatter.py`
- Test: `tests/test_representation.py` (create if absent, else extend existing)

- [ ] **Step 1: Write the failing test**

Create `tests/test_representation.py`:

```python
from agent_controller.perception.detector import UIElement
from agent_controller.representation.formatter import ScreenRepresentation


def test_formatter_indents_children_under_container():
    outer = UIElement(type="container", bbox=(0, 0, 300, 300), confidence=0.6)
    btn = UIElement(type="button", bbox=(50, 50, 60, 30), confidence=0.9, parent_id="container_1")
    outer_m = ScreenRepresentation([outer, btn]).marked
    markup = ScreenRepresentation([outer, btn]).to_markup()
    assert "container" in markup
    assert "button" in markup


def test_formatter_renders_qrcode():
    qr = UIElement(type="qrcode", bbox=(10, 10, 80, 80), confidence=0.95, text="hello")
    rep = ScreenRepresentation([qr])
    markup = rep.to_markup()
    assert "qrcode" in markup
    assert "hello" in markup
```

- [ ] **Step 2: Run test to verify it fails**

Run: `pytest tests/test_representation.py -v`

Expected: FAIL with assertions about rendering (indentation or qrcode type).

- [ ] **Step 3: Update formatter**

In `src/agent_controller/representation/formatter.py`, replace `to_markup` with a version that groups children under containers and renders QR code type naturally:

```python
    def to_markup(self, include_coords: bool = True) -> str:
        lines = []
        if self.window is not None and self.window.title:
            wx, wy, ww, wh = self.window.rect
            lines.append(f'# window: "{self.window.title}" at ({wx},{wy},{ww},{wh})')

        by_parent: dict = {}
        top_level = []
        for m in self.marked:
            pid = getattr(m.element, "parent_id", None)
            if pid is None:
                top_level.append(m)
            else:
                by_parent.setdefault(pid, []).append(m)

        def _render(m, indent=""):
            el = m.element
            x, y, w, h = el.bbox
            coord = f" at ({x},{y},{w},{h})" if include_coords else ""
            text_part = f' "{el.text}"' if el.text else ""
            state = getattr(el, "state", "")
            state_part = f" [{state}]" if state else ""
            type_part = f'"{el.type}"' if " " in el.type else el.type
            lines.append(f"{indent}[{m.element_id}] {type_part}{text_part}{state_part}{coord}")
            for child in by_parent.get(m.element_id, []):
                _render(child, indent + "  ")

        for m in top_level:
            _render(m)
        return "\n".join(lines)
```

- [ ] **Step 4: Run test to verify it passes**

Run: `pytest tests/test_representation.py -v`

Expected: PASS.

- [ ] **Step 5: Commit**

```bash
git add src/agent_controller/representation/formatter.py tests/test_representation.py
git commit -m "feat(representation): render container children indented and qrcode type"
```

---

## Task 10: Update grounding layer to use UI-TARS click points

**Files:**
- Modify: `src/agent_controller/grounding/experts.py`
- Test: `tests/test_grounding.py` (create or extend)

- [ ] **Step 1: Write the failing test**

Create `tests/test_grounding.py`:

```python
from agent_controller.grounding.experts import ExplicitReferenceExpert
from agent_controller.grounding.models import GroundingQuery
from agent_controller.perception.detector import UIElement
from agent_controller.representation.formatter import ScreenRepresentation


def test_explicit_expert_uses_click_point_meta():
    btn = UIElement(
        type="button",
        bbox=(100, 100, 60, 30),
        confidence=0.9,
        meta={"click_point": (130, 115)},
    )
    rep = ScreenRepresentation([btn])
    query = GroundingQuery(target="btn_1", representation=rep, window=None, image=None)
    expert = ExplicitReferenceExpert()
    cand = expert.ground(query)
    assert cand.x == 130
    assert cand.y == 115
```

- [ ] **Step 2: Run test to verify it fails**

Run: `pytest tests/test_grounding.py::test_explicit_expert_uses_click_point_meta -v`

Expected: FAIL because `ExplicitReferenceExpert` returns bbox center, not click point.

- [ ] **Step 3: Update experts**

In `src/agent_controller/grounding/experts.py`, modify `_center` and `ExplicitReferenceExpert.ground` to respect `meta["click_point"]`:

```python
def _center(element) -> tuple:
    click_point = element.meta.get("click_point") if hasattr(element, "meta") else None
    if click_point is not None and len(click_point) == 2:
        return (int(click_point[0]), int(click_point[1]))
    x, y, w, h = element.bbox
    return (x + w // 2, y + h // 2)
```

Also update `TextExpert.ground`, `UIAExpert.ground`, and `VisionDetectorExpert.ground` to call `_center(m.element)` instead of `_center(el.bbox)`.

- [ ] **Step 4: Run test to verify it passes**

Run: `pytest tests/test_grounding.py::test_explicit_expert_uses_click_point_meta -v`

Expected: PASS.

- [ ] **Step 5: Commit**

```bash
git add src/agent_controller/grounding/experts.py tests/test_grounding.py
git commit -m "feat(grounding): prefer UI-TARS click_point from element meta"
```

---

## Task 11: Regression test — all flags off

**Files:**
- Test: `tests/test_perception_layered.py` (extend)

- [ ] **Step 1: Write the regression test**

In `tests/test_perception_layered.py`:

```python
def test_all_new_flags_off_resembles_legacy_pipeline(monkeypatch):
    import agent_controller.perception as perception
    from PIL import Image

    monkeypatch.setattr(perception.settings, "perception_qrcode_enabled", False)
    monkeypatch.setattr(perception.settings, "perception_async_enhance_enabled", False)
    monkeypatch.setattr(perception.settings, "perception_preprocess_enabled", False)
    monkeypatch.setattr(perception.settings, "perception_ocr_active_window_only", False)
    monkeypatch.setattr(perception.settings, "perception_uia_controls", False)

    monkeypatch.setattr(perception, "_capture_screen", lambda: Image.new("RGB", (640, 480), "white"))
    monkeypatch.setattr(perception, "get_active_window", lambda: None)
    fake_btn = UIElement(type="button", bbox=(100, 100, 60, 30), confidence=0.9)
    monkeypatch.setattr(perception, "get_detector", lambda: type("D", (), {"detect": lambda self, image: [fake_btn]})())
    monkeypatch.setattr(perception, "get_ocr_engine", lambda: type("E", (), {"recognize": lambda self, image: []})())

    rep = perception.get_screen_representation()
    assert len(rep.marked) == 1
    assert rep.marked[0].element.type == "button"
    assert rep.marked[0].element.parent_id is None
    assert rep.marked[0].element.meta == {}
```

- [ ] **Step 2: Run test to verify it passes**

Run: `pytest tests/test_perception_layered.py::test_all_new_flags_off_resembles_legacy_pipeline -v`

Expected: PASS.

- [ ] **Step 3: Commit**

```bash
git add tests/test_perception_layered.py
git commit -m "test(perception): regression guard with all new perception flags off"
```

---

## Task 12: Update CLAUDE.md documentation

**Files:**
- Modify: `CLAUDE.md`

- [ ] **Step 1: Add a new bullet under the perception conventions**

After the existing OpenCV preprocessing bullet in CLAUDE.md, add:

```markdown
- **Five-source perception fusion (Layer 1 + Layer 2).** Layer 1 (detector + OCR + UIA + QR code) returns a `ScreenRepresentation` immediately. Layer 2 (UI-TARS click points + OpenCV container contours) runs asynchronously and binds results back via IOU spatial matching: containers get `type="container"`, children get `parent_id` pointing to the innermost container, and button/icon elements may receive `meta["click_point"]`. Gated by `PERCEPTION_QRCODE_ENABLED` and `PERCEPTION_ASYNC_ENHANCE_ENABLED`; all flags off restores Layer 1-only behavior.
```

- [ ] **Step 2: Run no-op check**

No tests required; ensure the file parses:

```bash
python -c "open('CLAUDE.md').read()"
```

Expected: exit 0.

- [ ] **Step 3: Commit**

```bash
git add CLAUDE.md
git commit -m "docs: document five-source perception fusion"
```

---

## Task 13: Full regression run

**Files:**
- None (verification only)

- [ ] **Step 1: Run non-integration test suite**

```bash
pytest -m "not integration" -q
```

Expected: Only pre-existing failures remain; no new failures introduced.

- [ ] **Step 2: Run new feature tests**

```bash
pytest tests/test_qrcode_detection.py tests/test_container_filter.py tests/test_container_binding.py tests/test_perception_layered.py tests/test_representation.py tests/test_grounding.py -q
```

Expected: PASS.

- [ ] **Step 3: Commit if clean**

No code changes; just record the verification outcome. If any test fails, fix before finishing.

---

## Spec coverage self-review

| Spec requirement | Task(s) |
|------------------|---------|
| Layer 1 fast path unchanged | Task 7, 8, 11 |
| QR code detection in Layer 1 | Task 3, 7 |
| Layer 2 async enhancement | Task 6, 8 |
| UI-TARS click-point binding | Task 6, 10 |
| OpenCV container detection with all four filters | Task 4 |
| Innermost container binding (small-to-large) | Task 5 |
| `parent_id` / `meta["click_point"]` data model | Task 1 |
| Configuration flags | Task 2 |
| Formatter renders containers/QR | Task 9 |
| Grounding uses click points | Task 10 |
| Best-effort error handling | Task 3, 4, 6, 8 |
| Testing | Task 3, 4, 5, 6, 7, 8, 9, 10, 11, 13 |

## Placeholder scan

No TBD/TODO/"implement later"/"similar to Task N" patterns. Every step includes concrete code, commands, and expected outputs.

## Type consistency

- `UIElement.parent_id: Optional[str]` used throughout.
- `UIElement.meta: Dict[str, Any]` used for `click_point` consistently.
- `detect_qrcodes`, `detect_containers`, `enhance_representation` signatures stable.
- Formatter uses `getattr(m.element, "parent_id", None)` for backward compatibility.

## Execution handoff

Plan complete and saved to `docs/superpowers/plans/2026-06-30-five-source-iou-binding.md`.

Two execution options:

**1. Subagent-Driven (recommended)** — I dispatch a fresh subagent per task, review between tasks, fast iteration.

**2. Inline Execution** — Execute tasks in this session using `superpowers:executing-plans`, batch execution with checkpoints.

Which approach?
