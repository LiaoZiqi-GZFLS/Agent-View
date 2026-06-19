# 桌面操控 SDK 第二阶段实现计划（基础硬化 + 真实检测器）

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** 硬化第一版 SDK 的感知/执行基础（DPI 换算、感知去重、稳定 ID、截图对比、窗口信息、重试接线），并用「OpenCV 启发式（默认）+ OmniParser（可选）」双后端替换 mock 元素检测器。

**Architecture:** 在现有四层架构上，把执行层坐标统一为「物理像素输入 → 逻辑坐标点击」；感知层引入可切换检测器工厂、IoU 去重和确定性空间排序的 ID；表示层把活动窗口纳入 LLM 文本。所有新增模块保持单一职责、可独立测试。

**Tech Stack:** Python 3.11+, opencv-python, numpy, mss, pyautogui, pydantic-settings, pytest（OmniParser/transformers 为可选依赖，懒加载）。

---

## 背景：现有真实签名（实现时遵守）

- `UIElement(type: str, bbox: (left, top, width, height), confidence: float, text: str = "")` —— `src/agent_controller/perception/detector.py`
- `UIDetector(backend="mock").detect(image) -> List[UIElement]` —— 同上，将在 Task 6 重构为工厂模式
- `ElementRegistry.assign_ids(elements) -> List[MarkedElement]` —— `representation/registry.py`，当前用纯计数器
- `ScreenRepresentation(elements).to_markup(include_coords=True)` / `.resolve(ref)` —— `representation/formatter.py`
- `ActionExecutor(fail_safe=True)` 有 `click/move_to/drag/scroll/type_text/press_key/hotkey/launch_app/get_clipboard/set_clipboard/wait` —— `action/executor.py`
- `with_retry(max_retries=3, backoff=0.5)` 装饰器 —— `action/retry.py`
- `get_screen_representation()` / `perceive_screen()` —— `perception/__init__.py`
- `ScreenshotCapture().capture() -> PIL.Image` —— `perception/screenshot.py`
- `get_active_window() -> WindowInfo(title, rect=(left,top,width,height), is_active)` —— `perception/window.py`
- config: `detector_backend: Literal["mock","omniparser"]`、`ocr_backend`、`get_ocr_engine()` 工厂已存在

---

## 文件结构（本阶段新增/修改）

```
src/agent_controller/
├── action/
│   ├── scaling.py          # 新增：CoordinateScaler（DPI 物理↔逻辑换算）
│   └── executor.py         # 修改：注入 scaler，点击前换算
├── perception/
│   ├── merge.py            # 新增：IoU 去重
│   ├── compare.py          # 新增：截图差异比较
│   ├── detector.py         # 修改：BaseDetector + MockDetector + get_detector 工厂
│   ├── detectors/
│   │   ├── __init__.py     # 新增
│   │   ├── opencv.py       # 新增：OpenCV 启发式检测器
│   │   └── omniparser.py   # 新增：OmniParser 检测器（懒加载、可选）
│   └── __init__.py         # 修改：工厂 + 去重 + 窗口 + 重试整合进 get_screen_representation
├── representation/
│   ├── registry.py         # 修改：确定性空间排序的稳定 ID
│   └── formatter.py        # 修改：to_markup 纳入窗口信息
└── config.py               # 修改：detector_backend 增加 "opencv"，默认改 "opencv"
tests/
├── test_scaling.py         # 新增
├── test_merge.py           # 新增
├── test_compare.py         # 新增
├── test_detectors.py       # 新增
├── test_representation.py  # 修改：稳定 ID + 窗口
├── test_action.py          # 修改：scaler 换算
└── test_integration.py     # 修改：工厂 + 去重 + 重试
requirements.txt            # 修改：opencv-python
.env.example                # 修改：DETECTOR_BACKEND 说明
```

---

### Task 1: 坐标缩放（DPI 物理↔逻辑换算）

**Files:**
- Create: `src/agent_controller/action/scaling.py`
- Create: `tests/test_scaling.py`

- [ ] **Step 1: 写失败测试**

```python
# tests/test_scaling.py
from agent_controller.action.scaling import CoordinateScaler


def test_identity_scale_returns_same_coords():
    scaler = CoordinateScaler(scale=1.0)
    assert scaler.to_logical(200, 100) == (200, 100)


def test_scale_2x_halves_coords():
    scaler = CoordinateScaler(scale=2.0)
    assert scaler.to_logical(200, 100) == (100, 50)


def test_scale_1_5x_rounds_to_int():
    scaler = CoordinateScaler(scale=1.5)
    lx, ly = scaler.to_logical(150, 300)
    assert (lx, ly) == (100, 200)


def test_detect_falls_back_to_identity_on_error(monkeypatch):
    # Force detection to raise; detect() must return a usable identity scaler.
    import agent_controller.action.scaling as scaling

    def boom(*a, **k):
        raise RuntimeError("no display")

    monkeypatch.setattr(scaling, "_measure_scale", boom)
    scaler = CoordinateScaler.detect()
    assert scaler.scale == 1.0
```

- [ ] **Step 2: 运行确认失败**

Run: `pytest tests/test_scaling.py -v`
Expected: FAIL（模块不存在）

- [ ] **Step 3: 实现 scaling.py**

```python
# src/agent_controller/action/scaling.py
import logging
from dataclasses import dataclass
from typing import Tuple

logger = logging.getLogger(__name__)


def _measure_scale() -> float:
    """Measure physical/logical pixel ratio.

    mss captures physical pixels; pyautogui clicks in logical coordinates.
    On a 150% display a 2880px-wide monitor reports 1920 logical px, so the
    scale is 2880 / 1920 = 1.5. Detected bboxes are physical; dividing by the
    scale converts them to the logical coordinates pyautogui expects.
    """
    import mss
    import pyautogui

    with mss.MSS() as sct:
        physical_width = sct.monitors[1]["width"]
    logical_width = pyautogui.size().width
    if not logical_width:
        return 1.0
    return physical_width / logical_width


@dataclass
class CoordinateScaler:
    """Convert physical-pixel coordinates to logical click coordinates."""

    scale: float = 1.0

    @classmethod
    def detect(cls) -> "CoordinateScaler":
        """Detect the display scale, falling back to identity on any error."""
        try:
            scale = _measure_scale()
            if scale <= 0:
                scale = 1.0
            return cls(scale=scale)
        except Exception as exc:  # noqa: BLE001 - any failure → identity
            logger.warning("DPI scale detection failed (%s); using 1.0", exc)
            return cls(scale=1.0)

    def to_logical(self, x: int, y: int) -> Tuple[int, int]:
        return int(x / self.scale), int(y / self.scale)
```

- [ ] **Step 4: 运行确认通过**

Run: `pytest tests/test_scaling.py -v`
Expected: PASS

- [ ] **Step 5: 提交**

```bash
git add src/agent_controller/action/scaling.py tests/test_scaling.py
git commit -m "feat: 坐标缩放（DPI 物理↔逻辑换算）"
```

---

### Task 2: 执行层注入 scaler，点击前换算

**Files:**
- Modify: `src/agent_controller/action/executor.py`
- Modify: `tests/test_action.py`

- [ ] **Step 1: 追加失败测试**

```python
# tests/test_action.py (append)
from unittest.mock import patch
from agent_controller.action.scaling import CoordinateScaler


def test_executor_scales_click_coordinates():
    executor = ActionExecutor(scaler=CoordinateScaler(scale=2.0))
    with patch("agent_controller.action.executor.pyautogui.click") as mock_click:
        executor.click(200, 100)
    # 物理 (200,100) 在 2x 缩放下应点击逻辑 (100,50)
    mock_click.assert_called_once_with(x=100, y=50, button="left", clicks=1)


def test_executor_identity_scaler_no_change():
    executor = ActionExecutor(scaler=CoordinateScaler(scale=1.0))
    with patch("agent_controller.action.executor.pyautogui.moveTo") as mock_move:
        executor.move_to(300, 400)
    mock_move.assert_called_once_with(300, 400)
```

- [ ] **Step 2: 运行确认失败**

Run: `pytest tests/test_action.py::test_executor_scales_click_coordinates -v`
Expected: FAIL（`ActionExecutor` 不接受 `scaler` 参数）

- [ ] **Step 3: 修改 executor.py**

把文件头部和受坐标影响的方法改为：

```python
# src/agent_controller/action/executor.py
import shutil
import subprocess
import time
from typing import List, Optional, Tuple

import pyautogui
import pyperclip

from agent_controller.action.scaling import CoordinateScaler


class ActionExecutor:
    def __init__(self, fail_safe: bool = True, scaler: Optional[CoordinateScaler] = None):
        pyautogui.FAILSAFE = fail_safe
        # None 表示首次使用坐标动作时再自动探测，避免 import 期做屏幕测量。
        self._scaler = scaler

    def _get_scaler(self) -> CoordinateScaler:
        if self._scaler is None:
            self._scaler = CoordinateScaler.detect()
        return self._scaler

    def _to_logical(self, x: int, y: int) -> Tuple[int, int]:
        return self._get_scaler().to_logical(x, y)

    def click(self, x: int, y: int, button: str = "left", clicks: int = 1) -> None:
        lx, ly = self._to_logical(x, y)
        pyautogui.click(x=lx, y=ly, button=button, clicks=clicks)

    def move_to(self, x: int, y: int) -> None:
        lx, ly = self._to_logical(x, y)
        pyautogui.moveTo(lx, ly)

    def drag(self, start: Tuple[int, int], end: Tuple[int, int]) -> None:
        sx, sy = self._to_logical(start[0], start[1])
        ex, ey = self._to_logical(end[0], end[1])
        pyautogui.moveTo(sx, sy)
        pyautogui.dragTo(ex, ey)

    def scroll(self, x: int, y: int, clicks: int) -> None:
        lx, ly = self._to_logical(x, y)
        pyautogui.moveTo(lx, ly)
        pyautogui.scroll(clicks, lx, ly)

    def type_text(self, text: str, interval: float = 0.01) -> None:
        pyautogui.typewrite(text, interval=interval)

    def press_key(self, key: str) -> None:
        pyautogui.press(key)

    def hotkey(self, keys: List[str]) -> None:
        pyautogui.hotkey(*keys)

    def launch_app(self, name_or_path: str) -> None:
        if shutil.which(name_or_path):
            subprocess.Popen([name_or_path])
        else:
            subprocess.Popen(["cmd", "/c", "start", "", name_or_path])

    def get_clipboard(self) -> str:
        return pyperclip.paste()

    def set_clipboard(self, text: str) -> None:
        pyperclip.copy(text)

    def wait(self, seconds: float) -> None:
        time.sleep(seconds)
```

- [ ] **Step 4: 运行确认通过**

Run: `pytest tests/test_action.py -v`
Expected: PASS（含原有 5 个测试，注意 `test_click_moves_mouse_without_crash` 会触发一次 `detect()`，在有屏幕的环境正常）

- [ ] **Step 5: 提交**

```bash
git add src/agent_controller/action/executor.py tests/test_action.py
git commit -m "feat: 执行层注入 scaler，点击前物理→逻辑换算"
```

---

### Task 3: 确定性空间排序的稳定 ID

**Files:**
- Modify: `src/agent_controller/representation/registry.py`
- Modify: `tests/test_representation.py`

- [ ] **Step 1: 追加失败测试**

```python
# tests/test_representation.py (append)
def test_assign_ids_is_order_independent():
    a = UIElement(type="button", bbox=(10, 10, 40, 20), confidence=0.9, text="A")
    b = UIElement(type="button", bbox=(10, 60, 40, 20), confidence=0.9, text="B")
    reg1 = ElementRegistry()
    ids_forward = {m.element.text: m.element_id for m in reg1.assign_ids([a, b])}
    reg2 = ElementRegistry()
    ids_reversed = {m.element.text: m.element_id for m in reg2.assign_ids([b, a])}
    # 检测器返回顺序不同，同一元素应得到相同 ID
    assert ids_forward == ids_reversed
    # 顶部元素（A，y=10）应排在底部元素（B，y=60）之前
    assert ids_forward["A"] == "btn_1"
    assert ids_forward["B"] == "btn_2"


def test_assign_ids_reading_order_left_to_right():
    left = UIElement(type="button", bbox=(10, 10, 40, 20), confidence=0.9, text="L")
    right = UIElement(type="button", bbox=(200, 12, 40, 20), confidence=0.9, text="R")
    reg = ElementRegistry()
    ids = {m.element.text: m.element_id for m in reg.assign_ids([right, left])}
    # 同一行（y 接近）按 x 从左到右
    assert ids["L"] == "btn_1"
    assert ids["R"] == "btn_2"
```

- [ ] **Step 2: 运行确认失败**

Run: `pytest tests/test_representation.py::test_assign_ids_is_order_independent -v`
Expected: FAIL（当前按输入顺序分配，reversed 会得到相反 ID）

- [ ] **Step 3: 修改 registry.py 的 `assign_ids`**

把 `assign_ids` 改为先按阅读顺序排序再分配：

```python
    def assign_ids(self, elements: List[UIElement]) -> List[MarkedElement]:
        """Assign deterministic, type-prefixed IDs in reading order.

        Elements are sorted top-to-bottom then left-to-right before IDs are
        assigned, so the same on-screen layout yields the same IDs regardless
        of the order the detector returns them in. The registry resets state
        on every call: each screenshot is an independent observation.
        """
        self._elements.clear()
        self._type_counters.clear()
        ordered = sorted(
            elements,
            # 把 y 量化到 20px 行带，使大致同一行的元素按 x 排序
            key=lambda el: (round(el.bbox[1] / 20), el.bbox[0]),
        )
        marked = []
        for el in ordered:
            prefix = self._prefix_for_type(el.type)
            count = self._type_counters.get(prefix, 0) + 1
            self._type_counters[prefix] = count
            eid = f"{prefix}_{count}"
            marked_el = MarkedElement(eid, el)
            marked.append(marked_el)
            self._elements[eid] = marked_el
        return marked
```

- [ ] **Step 4: 运行确认通过**

Run: `pytest tests/test_representation.py -v`
Expected: PASS（原有 12 个 + 新增 2 个）

- [ ] **Step 5: 提交**

```bash
git add src/agent_controller/representation/registry.py tests/test_representation.py
git commit -m "feat: 确定性空间排序的稳定元素 ID"
```

---

### Task 4: 窗口信息纳入屏幕表示

**Files:**
- Modify: `src/agent_controller/representation/formatter.py`
- Modify: `tests/test_representation.py`

- [ ] **Step 1: 追加失败测试**

```python
# tests/test_representation.py (append)
from agent_controller.perception.window import WindowInfo


def test_markup_includes_window_header():
    elements = [
        UIElement(type="button", bbox=(10, 10, 50, 20), confidence=0.9, text="OK"),
    ]
    window = WindowInfo(title="Calculator", rect=(0, 0, 400, 600), is_active=True)
    rep = ScreenRepresentation(elements, window=window)
    markup = rep.to_markup()
    assert "Calculator" in markup
    assert markup.splitlines()[0].startswith("# window")


def test_markup_without_window_has_no_header():
    elements = [
        UIElement(type="button", bbox=(10, 10, 50, 20), confidence=0.9, text="OK"),
    ]
    rep = ScreenRepresentation(elements)
    markup = rep.to_markup()
    assert not markup.startswith("# window")
```

- [ ] **Step 2: 运行确认失败**

Run: `pytest tests/test_representation.py::test_markup_includes_window_header -v`
Expected: FAIL（`ScreenRepresentation` 不接受 `window` 参数）

- [ ] **Step 3: 修改 formatter.py**

```python
# src/agent_controller/representation/formatter.py
import re
from typing import List, Optional

from agent_controller.perception.detector import UIElement
from agent_controller.perception.window import WindowInfo
from agent_controller.representation.registry import ElementRegistry, MarkedElement

_COORD_PATTERN = re.compile(r"^\s*(-?\d+)\s*,\s*(-?\d+)\s*$")


class ScreenRepresentation:
    def __init__(self, elements: List[UIElement], window: Optional[WindowInfo] = None):
        self.window = window
        self.registry = ElementRegistry()
        self.marked = self.registry.assign_ids(elements)

    def to_markup(self, include_coords: bool = True) -> str:
        """Render elements as LLM-readable text markup.

        When an active window is known, the first line is a context header:
            # window: "<title>" at (x,y,w,h)

        Element lines follow the grammar:
            [<id>] <type> "<text>" at (<x>,<y>,<w>,<h>)
        `<type>` is quoted only if it contains a space; the `"<text>"` and
        ` at (...)` segments are omitted when empty / include_coords is False.
        Coordinates are (left, top, width, height).
        """
        lines = []
        if self.window is not None and self.window.title:
            wx, wy, ww, wh = self.window.rect
            lines.append(f'# window: "{self.window.title}" at ({wx},{wy},{ww},{wh})')
        for m in self.marked:
            el = m.element
            x, y, w, h = el.bbox
            coord = f" at ({x},{y},{w},{h})" if include_coords else ""
            text_part = f' "{el.text}"' if el.text else ""
            type_part = f'"{el.type}"' if " " in el.type else el.type
            lines.append(f"[{m.element_id}] {type_part}{text_part}{coord}")
        return "\n".join(lines)

    def resolve(self, ref: str) -> Optional[MarkedElement]:
        """Resolve an LLM reference to a marked element.

        Priority: element ID → coordinate "x,y" (synthetic element, type
        "coordinate", bbox (x,y,0,0)) → exact text → substring text. Returns
        None when nothing matches.
        """
        ref = ref.strip()

        by_id = self.registry.get_by_id(ref)
        if by_id:
            return by_id

        coord_match = _COORD_PATTERN.match(ref)
        if coord_match:
            x = int(coord_match.group(1))
            y = int(coord_match.group(2))
            fake = UIElement(type="coordinate", bbox=(x, y, 0, 0), confidence=1.0)
            return MarkedElement(ref, fake)

        matches = self.registry.get_by_text(ref)
        if matches:
            return matches[0]

        return None
```

- [ ] **Step 4: 运行确认通过**

Run: `pytest tests/test_representation.py -v`
Expected: PASS

- [ ] **Step 5: 提交**

```bash
git add src/agent_controller/representation/formatter.py tests/test_representation.py
git commit -m "feat: 屏幕表示纳入活动窗口信息"
```

---

### Task 5: IoU 感知去重

**Files:**
- Create: `src/agent_controller/perception/merge.py`
- Create: `tests/test_merge.py`

- [ ] **Step 1: 写失败测试**

```python
# tests/test_merge.py
from agent_controller.perception.detector import UIElement
from agent_controller.perception.merge import deduplicate_elements


def test_drops_high_overlap_keeping_text():
    # 视觉检测出一个无文字 button，OCR 在几乎相同位置给出带文字 text
    visual = UIElement(type="button", bbox=(100, 100, 80, 30), confidence=0.9, text="")
    ocr = UIElement(type="text", bbox=(102, 101, 78, 29), confidence=0.95, text="OK")
    result = deduplicate_elements([visual, ocr])
    assert len(result) == 1
    # 保留带文字的那个
    assert result[0].text == "OK"


def test_keeps_non_overlapping():
    a = UIElement(type="button", bbox=(0, 0, 50, 20), confidence=0.9, text="A")
    b = UIElement(type="button", bbox=(200, 200, 50, 20), confidence=0.9, text="B")
    result = deduplicate_elements([a, b])
    assert len(result) == 2


def test_empty_input_returns_empty():
    assert deduplicate_elements([]) == []
```

- [ ] **Step 2: 运行确认失败**

Run: `pytest tests/test_merge.py -v`
Expected: FAIL（模块不存在）

- [ ] **Step 3: 实现 merge.py**

```python
# src/agent_controller/perception/merge.py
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
```

- [ ] **Step 4: 运行确认通过**

Run: `pytest tests/test_merge.py -v`
Expected: PASS

- [ ] **Step 5: 提交**

```bash
git add src/agent_controller/perception/merge.py tests/test_merge.py
git commit -m "feat: IoU 感知去重"
```

---

### Task 6: 截图差异比较工具

**Files:**
- Create: `src/agent_controller/perception/compare.py`
- Create: `tests/test_compare.py`

- [ ] **Step 1: 写失败测试**

```python
# tests/test_compare.py
from PIL import Image
from agent_controller.perception.compare import images_differ


def test_identical_images_do_not_differ():
    a = Image.new("RGB", (100, 100), color="white")
    b = Image.new("RGB", (100, 100), color="white")
    assert images_differ(a, b) is False


def test_fully_changed_images_differ():
    a = Image.new("RGB", (100, 100), color="white")
    b = Image.new("RGB", (100, 100), color="black")
    assert images_differ(a, b) is True


def test_tiny_change_below_threshold_is_not_difference():
    a = Image.new("RGB", (100, 100), color="white")
    b = a.copy()
    # 翻转 100x100=10000 像素中的 1 个，远低于默认 2% 阈值
    b.putpixel((0, 0), (0, 0, 0))
    assert images_differ(a, b, threshold=0.02) is False


def test_mismatched_sizes_are_resized_before_compare():
    a = Image.new("RGB", (100, 100), color="white")
    b = Image.new("RGB", (50, 50), color="white")
    assert images_differ(a, b) is False
```

- [ ] **Step 2: 运行确认失败**

Run: `pytest tests/test_compare.py -v`
Expected: FAIL（模块不存在）

- [ ] **Step 3: 实现 compare.py**

```python
# src/agent_controller/perception/compare.py
import numpy as np
from PIL import Image


def images_differ(
    before: Image.Image, after: Image.Image, threshold: float = 0.02
) -> bool:
    """Return True if more than ``threshold`` fraction of pixels changed.

    Used to verify an action took effect (pre/post screenshot comparison).
    Images of different sizes are resized to ``before``'s size before diffing.
    A pixel counts as changed if any RGB channel differs by more than 16.
    """
    if after.size != before.size:
        after = after.resize(before.size)

    a = np.asarray(before.convert("RGB"), dtype=np.int16)
    b = np.asarray(after.convert("RGB"), dtype=np.int16)

    per_pixel_max_diff = np.abs(a - b).max(axis=2)
    changed = np.count_nonzero(per_pixel_max_diff > 16)
    fraction = changed / per_pixel_max_diff.size
    return fraction > threshold
```

- [ ] **Step 4: 运行确认通过**

Run: `pytest tests/test_compare.py -v`
Expected: PASS

- [ ] **Step 5: 提交**

```bash
git add src/agent_controller/perception/compare.py tests/test_compare.py
git commit -m "feat: 截图差异比较工具"
```

---

### Task 7: 检测器基类与工厂重构

**Files:**
- Modify: `src/agent_controller/perception/detector.py`
- Modify: `src/agent_controller/config.py`
- Modify: `.env.example`
- Create: `tests/test_detectors.py`

- [ ] **Step 1: 写失败测试**

```python
# tests/test_detectors.py
from PIL import Image
from agent_controller.perception.detector import (
    BaseDetector,
    MockDetector,
    UIDetector,
    UIElement,
    get_detector,
)


def test_mock_detector_returns_elements():
    img = Image.new("RGB", (300, 200), color="white")
    elements = MockDetector().detect(img)
    assert len(elements) > 0
    assert isinstance(elements[0], UIElement)


def test_get_detector_returns_mock():
    assert isinstance(get_detector("mock"), MockDetector)


def test_get_detector_unknown_raises():
    import pytest

    with pytest.raises(ValueError):
        get_detector("does-not-exist")


def test_base_detector_is_abstract():
    import pytest

    with pytest.raises(TypeError):
        BaseDetector()


def test_legacy_uidetector_still_works():
    img = Image.new("RGB", (300, 200), color="white")
    elements = UIDetector(backend="mock").detect(img)
    assert len(elements) > 0
```

- [ ] **Step 2: 运行确认失败**

Run: `pytest tests/test_detectors.py -v`
Expected: FAIL（`BaseDetector`/`MockDetector`/`get_detector` 不存在）

- [ ] **Step 3: 重构 detector.py**

```python
# src/agent_controller/perception/detector.py
from abc import ABC, abstractmethod
from dataclasses import dataclass
from typing import List, Optional, Tuple

from PIL import Image


@dataclass
class UIElement:
    """A detected UI element.

    Attributes:
        type: Element type, e.g. "button", "input", "element".
        bbox: Bounding box as (left, top, width, height).
        confidence: Detection confidence score in [0, 1].
        text: Optional text label or content.
    """
    type: str
    bbox: Tuple[int, int, int, int]
    confidence: float
    text: str = ""


class BaseDetector(ABC):
    """Interface for UI element detectors."""

    @abstractmethod
    def detect(self, image: Image.Image) -> List[UIElement]:
        ...


class MockDetector(BaseDetector):
    """Deterministic placeholder detector used for tests and smoke runs."""

    def detect(self, image: Image.Image) -> List[UIElement]:
        w, h = image.size
        return [
            UIElement(
                type="button",
                bbox=(int(w * 0.25), int(h * 0.25), int(w * 0.3), int(h * 0.15)),
                confidence=0.95,
                text="Button",
            ),
            UIElement(
                type="input",
                bbox=(int(w * 0.25), int(h * 0.55), int(w * 0.5), int(h * 0.1)),
                confidence=0.9,
                text="Input",
            ),
        ]


def get_detector(backend: Optional[str] = None) -> BaseDetector:
    """Return a detector for the given backend (defaults to settings)."""
    from agent_controller.config import settings

    backend = backend or settings.detector_backend
    if backend == "mock":
        return MockDetector()
    if backend == "opencv":
        from agent_controller.perception.detectors.opencv import OpenCVDetector

        return OpenCVDetector()
    if backend == "omniparser":
        from agent_controller.perception.detectors.omniparser import OmniParserDetector

        return OmniParserDetector()
    raise ValueError(f"Unknown detector backend: {backend}")


class UIDetector(BaseDetector):
    """Backward-compatible facade that delegates to the backend detector."""

    def __init__(self, backend: str = "mock"):
        self.backend = backend
        self._impl = get_detector(backend)

    def detect(self, image: Image.Image) -> List[UIElement]:
        return self._impl.detect(image)
```

- [ ] **Step 4: 修改 config.py 的 detector_backend**

把第 24 行改为（增加 opencv，默认改 opencv）：

```python
    detector_backend: Literal["mock", "opencv", "omniparser"] = "opencv"
```

- [ ] **Step 5: 修改 .env.example**

把 `DETECTOR_BACKEND` 那一行及注释改为：

```text
# 元素检测后端：opencv（默认，零模型依赖）/ omniparser（高精度，需本地模型）/ mock（测试用）
DETECTOR_BACKEND=opencv
```

- [ ] **Step 6: 运行确认通过**

注意：`get_detector("opencv")` / `get_detector("omniparser")` 会触发对应模块导入，但本任务尚未创建它们，故 `test_detectors.py` 只测 mock/未知/抽象/legacy 四类，不触发 opencv/omniparser 导入。

Run: `pytest tests/test_detectors.py -v`
Expected: PASS

注意 config 默认改成 opencv 后，`test_config.py::test_settings_default_values` 仍只断言 `ocr`/`log_level`，不受影响；确认全量：

Run: `pytest tests/test_config.py tests/test_detectors.py -v`
Expected: PASS

- [ ] **Step 7: 提交**

```bash
git add src/agent_controller/perception/detector.py src/agent_controller/config.py .env.example tests/test_detectors.py
git commit -m "refactor: 检测器基类 + 工厂，config 增加 opencv 后端"
```

---

### Task 8: OpenCV 启发式检测器

**Files:**
- Create: `src/agent_controller/perception/detectors/__init__.py`
- Create: `src/agent_controller/perception/detectors/opencv.py`
- Modify: `requirements.txt`
- Modify: `tests/test_detectors.py`

- [ ] **Step 1: 追加失败测试**

```python
# tests/test_detectors.py (append)
def test_opencv_detector_finds_drawn_rectangle():
    from PIL import ImageDraw
    from agent_controller.perception.detectors.opencv import OpenCVDetector

    img = Image.new("RGB", (400, 300), color="white")
    draw = ImageDraw.Draw(img)
    # 画一个明显的实心矩形作为“可点击区域”
    draw.rectangle([50, 50, 200, 120], outline="black", width=3)

    elements = OpenCVDetector(min_width=20, min_height=15).detect(img)
    assert len(elements) > 0
    # 至少有一个检测框与画出的矩形区域重叠
    def overlaps(b):
        x, y, w, h = b
        return x < 200 and y < 120 and x + w > 50 and y + h > 50
    assert any(overlaps(e.bbox) for e in elements)
    assert all(e.type == "element" for e in elements)


def test_opencv_detector_filters_tiny_noise():
    from PIL import ImageDraw
    from agent_controller.perception.detectors.opencv import OpenCVDetector

    img = Image.new("RGB", (200, 200), color="white")
    draw = ImageDraw.Draw(img)
    draw.rectangle([10, 10, 14, 14], outline="black")  # 5x5 噪点
    elements = OpenCVDetector(min_width=30, min_height=30).detect(img)
    # 噪点小于阈值，应被过滤
    assert all(e.bbox[2] >= 30 and e.bbox[3] >= 30 for e in elements)


def test_get_detector_opencv():
    from agent_controller.perception.detectors.opencv import OpenCVDetector

    assert isinstance(get_detector("opencv"), OpenCVDetector)
```

- [ ] **Step 2: 运行确认失败**

Run: `pytest tests/test_detectors.py::test_opencv_detector_finds_drawn_rectangle -v`
Expected: FAIL（模块不存在）

- [ ] **Step 3: 在 requirements.txt 增加 opencv**

在 `numpy>=1.24.0` 之后插入一行：

```text
opencv-python>=4.8.0
```

并安装：`pip install "opencv-python>=4.8.0"`

- [ ] **Step 4: 创建 detectors 包与 opencv.py**

```python
# src/agent_controller/perception/detectors/__init__.py
```

```python
# src/agent_controller/perception/detectors/opencv.py
from typing import List

import cv2
import numpy as np
from PIL import Image

from agent_controller.perception.detector import BaseDetector, UIElement


class OpenCVDetector(BaseDetector):
    """Heuristic detector that finds clickable rectangular regions.

    Uses Canny edges + external contours to propose bounding boxes. Pure
    OpenCV, no model download. Lower precision than a trained detector but a
    zero-dependency default for getting a real screen into the SDK.
    """

    def __init__(
        self,
        min_width: int = 24,
        min_height: int = 16,
        max_area_ratio: float = 0.9,
    ):
        self.min_width = min_width
        self.min_height = min_height
        self.max_area_ratio = max_area_ratio

    def detect(self, image: Image.Image) -> List[UIElement]:
        rgb = np.asarray(image.convert("RGB"))
        gray = cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY)
        edges = cv2.Canny(gray, 50, 150)
        # 膨胀让相邻边连成闭合区域，便于取外轮廓
        kernel = np.ones((3, 3), np.uint8)
        dilated = cv2.dilate(edges, kernel, iterations=1)
        contours, _ = cv2.findContours(
            dilated, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE
        )

        img_area = rgb.shape[0] * rgb.shape[1]
        elements: List[UIElement] = []
        for c in contours:
            x, y, w, h = cv2.boundingRect(c)
            if w < self.min_width or h < self.min_height:
                continue
            if (w * h) > img_area * self.max_area_ratio:
                continue  # 跳过几乎覆盖全屏的大框
            elements.append(
                UIElement(
                    type="element",
                    bbox=(int(x), int(y), int(w), int(h)),
                    confidence=0.5,
                    text="",
                )
            )
        return elements
```

- [ ] **Step 5: 运行确认通过**

Run: `pytest tests/test_detectors.py -v`
Expected: PASS

- [ ] **Step 6: 提交**

```bash
git add src/agent_controller/perception/detectors/__init__.py src/agent_controller/perception/detectors/opencv.py requirements.txt tests/test_detectors.py
git commit -m "feat: OpenCV 启发式元素检测器"
```

---

### Task 9: OmniParser 检测器（懒加载、可选）

**Files:**
- Create: `src/agent_controller/perception/detectors/omniparser.py`
- Modify: `tests/test_detectors.py`

- [ ] **Step 1: 追加失败测试**

```python
# tests/test_detectors.py (append)
def test_omniparser_detector_constructs_without_model():
    from agent_controller.perception.detectors.omniparser import OmniParserDetector

    # 构造不应触发模型加载
    det = OmniParserDetector()
    assert det is not None


def test_omniparser_detect_raises_helpful_error_when_deps_missing(monkeypatch):
    from PIL import Image
    import agent_controller.perception.detectors.omniparser as op

    # 模拟模型加载失败（缺少 transformers/权重）
    def boom():
        raise ImportError("transformers not installed")

    det = op.OmniParserDetector()
    monkeypatch.setattr(det, "_load_model", boom)
    img = Image.new("RGB", (100, 100), color="white")
    try:
        det.detect(img)
        assert False, "should raise"
    except RuntimeError as e:
        assert "OmniParser" in str(e)
```

- [ ] **Step 2: 运行确认失败**

Run: `pytest tests/test_detectors.py::test_omniparser_detector_constructs_without_model -v`
Expected: FAIL（模块不存在）

- [ ] **Step 3: 实现 omniparser.py**

```python
# src/agent_controller/perception/detectors/omniparser.py
import logging
from typing import List, Optional

from PIL import Image

from agent_controller.perception.detector import BaseDetector, UIElement

logger = logging.getLogger(__name__)


class OmniParserDetector(BaseDetector):
    """High-accuracy UI detector backed by Microsoft OmniParser.

    The model (icon detection + captioning, ~2-3GB) is loaded lazily on the
    first ``detect`` call. transformers/torch and the weights are optional
    dependencies; if they are missing a clear RuntimeError is raised instead
    of an opaque ImportError.
    """

    def __init__(self, model_id: str = "microsoft/OmniParser-v2.0"):
        self.model_id = model_id
        self._model: Optional[object] = None

    def _load_model(self) -> object:
        # 真实加载逻辑：transformers / OmniParser pipeline。
        # 此处保留接入点；尚未下载权重的环境会在此抛 ImportError。
        from transformers import AutoModelForObjectDetection  # noqa: F401

        raise ImportError(
            "OmniParser weights/pipeline not yet wired; install transformers "
            "and configure model weights to enable this backend."
        )

    def detect(self, image: Image.Image) -> List[UIElement]:
        if self._model is None:
            try:
                self._model = self._load_model()
            except Exception as exc:  # noqa: BLE001
                raise RuntimeError(
                    "OmniParser backend unavailable: "
                    f"{exc}. Use DETECTOR_BACKEND=opencv as a fallback."
                ) from exc
        # 占位：真实实现将把模型输出映射为 UIElement 列表。
        raise RuntimeError(
            "OmniParser inference not implemented; model loaded but mapping "
            "to UIElement is pending."
        )
```

- [ ] **Step 4: 运行确认通过**

Run: `pytest tests/test_detectors.py -v`
Expected: PASS

- [ ] **Step 5: 提交**

```bash
git add src/agent_controller/perception/detectors/omniparser.py tests/test_detectors.py
git commit -m "feat: OmniParser 检测器骨架（懒加载、清晰降级错误）"
```

---

### Task 10: 感知整合（工厂 + 去重 + 窗口 + 重试）

**Files:**
- Modify: `src/agent_controller/perception/__init__.py`
- Modify: `tests/test_integration.py`

- [ ] **Step 1: 改写集成测试**

```python
# tests/test_integration.py
from agent_controller import perception
from agent_controller.perception import get_screen_representation, perceive_screen
from agent_controller.perception.detector import UIElement
from agent_controller.representation.formatter import ScreenRepresentation


class _EmptyOCR:
    def recognize(self, image):
        return []


def _patch_perception(monkeypatch, ocr=None, detector_elements=None):
    """Isolate the pipeline from real OCR/detector/window/screenshot."""
    monkeypatch.setattr(perception, "get_ocr_engine", lambda *a, **k: ocr or _EmptyOCR())

    class _Detector:
        def detect(self, image):
            return list(detector_elements or [])

    monkeypatch.setattr(perception, "get_detector", lambda *a, **k: _Detector())
    monkeypatch.setattr(
        perception, "get_active_window",
        lambda: __import__(
            "agent_controller.perception.window", fromlist=["WindowInfo"]
        ).WindowInfo(title="Test", rect=(0, 0, 800, 600), is_active=True),
    )


def test_perceive_screen_returns_markup(monkeypatch):
    els = [UIElement(type="button", bbox=(10, 10, 50, 20), confidence=0.9, text="OK")]
    _patch_perception(monkeypatch, detector_elements=els)
    markup = perceive_screen()
    assert isinstance(markup, str)
    assert "btn_" in markup
    assert markup.startswith("# window")


def test_get_screen_representation_dedups(monkeypatch):
    # 视觉无字 button 与 OCR 带字 text 高度重叠 → 去重后只剩带字的
    class _OCR:
        def recognize(self, image):
            return [
                type("R", (), {"text": "OK", "bbox": (12, 11, 48, 19), "confidence": 0.95})()
            ]

    els = [UIElement(type="button", bbox=(10, 10, 50, 20), confidence=0.9, text="")]
    _patch_perception(monkeypatch, ocr=_OCR(), detector_elements=els)
    rep = get_screen_representation()
    assert isinstance(rep, ScreenRepresentation)
    texts = [m.element.text for m in rep.marked]
    assert "OK" in texts
    assert len(rep.marked) == 1


def test_capture_is_retried(monkeypatch):
    els = [UIElement(type="button", bbox=(10, 10, 50, 20), confidence=0.9, text="OK")]
    _patch_perception(monkeypatch, detector_elements=els)

    calls = {"n": 0}
    real_capture_cls = perception.ScreenshotCapture

    class _FlakyCapture:
        def capture(self):
            calls["n"] += 1
            if calls["n"] < 2:
                raise RuntimeError("transient grab failure")
            from PIL import Image
            return Image.new("RGB", (800, 600), color="white")

    monkeypatch.setattr(perception, "ScreenshotCapture", lambda *a, **k: _FlakyCapture())
    rep = get_screen_representation()
    assert calls["n"] == 2  # 第一次失败，重试后成功
    assert len(rep.marked) == 1
```

- [ ] **Step 2: 运行确认失败**

Run: `pytest tests/test_integration.py -v`
Expected: FAIL（当前 `__init__` 用旧 `UIDetector`、无去重/窗口/重试，且未导出 `get_detector`/`get_active_window`/`ScreenshotCapture` 供 monkeypatch）

- [ ] **Step 3: 改写 perception/__init__.py**

```python
# src/agent_controller/perception/__init__.py
"""Perception module: screenshot, window info, element detection, and OCR.

Combines screenshot capture, UI element detection, and OCR into a single
deduplicated text representation the LLM can read.
"""

from agent_controller.action.retry import with_retry
from agent_controller.config import settings
from agent_controller.perception.detector import (
    BaseDetector,
    MockDetector,
    UIDetector,
    UIElement,
    get_detector,
)
from agent_controller.perception.merge import deduplicate_elements
from agent_controller.perception.ocr import (
    OCRResult,
    BaseOCREngine,
    EasyOCREngine,
    PaddleOCREngine,
    get_ocr_engine,
)
from agent_controller.perception.screenshot import ScreenshotCapture
from agent_controller.perception.window import WindowInfo, get_active_window
from agent_controller.representation.formatter import ScreenRepresentation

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
    "perceive_screen",
]


@with_retry(max_retries=3, backoff=0.3)
def _capture_screen() -> "object":
    """Capture the screen, retrying transient grab failures."""
    return ScreenshotCapture().capture()


def get_screen_representation() -> ScreenRepresentation:
    """Capture the screen and build a deduplicated ScreenRepresentation.

    Pipeline: screenshot (with retry) → element detection (configured backend)
    + OCR text regions → IoU dedup → ScreenRepresentation with active-window
    context.
    """
    image = _capture_screen()

    detector = get_detector()
    ocr = get_ocr_engine()

    visual_elements = detector.detect(image)
    text_regions = ocr.recognize(image)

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

    deduped = deduplicate_elements(all_elements)

    try:
        window = get_active_window()
    except Exception:  # noqa: BLE001 - window info is best-effort context
        window = None

    return ScreenRepresentation(deduped, window=window)


def perceive_screen() -> str:
    """Return the current screen as LLM-readable text markup."""
    return get_screen_representation().to_markup()
```

- [ ] **Step 4: 运行确认通过**

Run: `pytest tests/test_integration.py -v`
Expected: PASS

- [ ] **Step 5: 全量回归**

Run: `pytest -q`
Expected: PASS（全部通过）

- [ ] **Step 6: 提交**

```bash
git add src/agent_controller/perception/__init__.py tests/test_integration.py
git commit -m "feat: 感知整合（检测器工厂 + 去重 + 窗口 + 截图重试）"
```

---

### Task 11: README 与设计文档更新

**Files:**
- Modify: `README.md`
- Modify: `docs/superpowers/specs/2026-06-18-desktop-agent-design.md`

- [ ] **Step 1: 更新 README 技术栈与配置表**

把 README「元素检测」「配置项」相关内容更新为：
- 元素检测：`OpenCVDetector`（默认，零模型依赖）/ `OmniParserDetector`（可选，高精度）/ mock
- 配置表 `DETECTOR_BACKEND` 默认值改为 `opencv`，可选 `opencv`/`omniparser`/`mock`
- 在「路线图」勾掉「接入真实 UI 元素检测模型」中的 OpenCV 部分，OmniParser 推理仍保留待办

具体把 README 中技术栈一节的「元素检测」行替换为：

```markdown
- **元素检测**：OpenCV 启发式（默认，零模型依赖）/ OmniParser（可选，需本地模型）/ mock；通过 `DETECTOR_BACKEND` 切换
```

并把配置表中 `DETECTOR_BACKEND` 行替换为：

```markdown
| `DETECTOR_BACKEND` | `opencv` | `opencv` / `omniparser` / `mock` |
```

- [ ] **Step 2: 更新设计文档 §8.3 勾选已完成项**

在 `docs/superpowers/specs/2026-06-18-desktop-agent-design.md` 的 §8.3 中，把以下项标记为已完成（`[x]`）：感知去重、元素 ID 稳定性（确定性排序）、DPI 换算、动作重试接线（截图捕获）、窗口信息纳入表示。保留「操作前后截图对比」为工具层接线待办（工具尚未调用），并新增一行：

```markdown
- [x] 截图差异比较工具已实现（`perception/compare.py`），待接入工具层做操作后验证。
- [ ] OmniParser 真实推理映射（当前为懒加载骨架 + 清晰降级错误）。
```

- [ ] **Step 3: 提交**

```bash
git add README.md docs/superpowers/specs/2026-06-18-desktop-agent-design.md
git commit -m "docs: 更新 README 与设计文档以反映第二阶段进展"
```

---

## 自我审查

### Spec 覆盖检查

| 第二阶段范围 | 对应 Task |
|--------------|-----------|
| DPI / 缩放换算 | Task 1, 2 |
| 元素 ID 跨帧稳定性 | Task 3 |
| 窗口信息纳入表示 | Task 4 |
| 感知去重 | Task 5, 整合于 Task 10 |
| 操作前后截图对比（工具基础） | Task 6 |
| 检测器可切换接口 + config | Task 7 |
| OpenCV 启发式后端（默认） | Task 8 |
| OmniParser 后端（可选） | Task 9 |
| 两后端 + 去重整合进感知流程 | Task 10 |
| 动作重试接线（截图捕获） | Task 10 |
| 文档同步 | Task 11 |

### Placeholder 扫描

- 无 TBD/TODO 占位。OmniParser 的 `_load_model` 明确抛出可理解错误，是有意的「骨架 + 降级」，非占位。
- 每步均含完整代码或精确命令。

### 类型一致性

- `UIElement.bbox` 全程 `(left, top, width, height)`。
- `CoordinateScaler.to_logical(x, y) -> (int, int)`，executor 全部坐标方法统一调用。
- `BaseDetector.detect(image) -> List[UIElement]`，MockDetector/OpenCVDetector/OmniParserDetector/UIDetector 一致实现。
- `get_detector(backend=None)` 与 `get_ocr_engine(backend=None)` 工厂签名风格一致。
- `ScreenRepresentation(elements, window=None)` 新签名在 Task 4 定义，Task 10 调用一致。
- `deduplicate_elements(elements, iou_threshold=0.6)` 在 Task 5 定义，Task 10 调用一致。

### 风险备注

- Task 7 把 `detector_backend` 默认改为 `opencv`，但 `test_config.py` 默认值断言只覆盖 `ocr_backend`/`log_level`，不受影响（已在 Task 7 Step 6 说明）。
- Task 2 的 `ActionExecutor` 默认 `scaler=None`（首次动作懒探测），保持与既有 tools `_EXECUTOR = ActionExecutor()` 兼容。
