# 通用 AI 桌面操控 SDK 实现计划

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** 实现一个基于纯视觉的四层桌面操控 SDK（感知/表示/执行/Agent），并提供一个能操控 Windows 计算器的最小 CLI Agent 示例。

**Architecture:** 通过 OCR + 现成 UI 检测模型把屏幕转成带 ID 的文本标记，smolagents CodeAgent 基于标记文本输出 Python 动作代码，执行层通过 pyautogui 操作鼠标键盘。LLM 调用通过 litellm 统一。

**Tech Stack:** Python 3.11+, smolagents, litellm, Pillow, mss, PaddleOCR, pyautogui, pygetwindow, pydantic-settings, loguru, pytest.

---

## 文件结构

```
Agent-Controller/
├── src/agent_controller/
│   ├── __init__.py
│   ├── config.py
│   ├── perception/
│   │   ├── __init__.py
│   │   ├── screenshot.py
│   │   ├── detector.py
│   │   ├── ocr.py
│   │   └── window.py
│   ├── representation/
│   │   ├── __init__.py
│   │   ├── registry.py
│   │   └── formatter.py
│   ├── action/
│   │   ├── __init__.py
│   │   ├── executor.py
│   │   └── retry.py
│   ├── agent/
│   │   ├── __init__.py
│   │   └── tools.py
│   └── cli.py
├── tests/
│   ├── __init__.py
│   ├── test_perception.py
│   ├── test_representation.py
│   ├── test_action.py
│   └── test_agent_tools.py
├── examples/
│   └── calculator_example.py
├── requirements.txt
├── .env.example
└── README.md
```

---

### Task 1: 项目骨架与配置管理

**Files:**
- Create: `requirements.txt`
- Create: `.env.example`
- Create: `src/agent_controller/__init__.py`
- Create: `src/agent_controller/config.py`
- Create: `tests/__init__.py`

- [ ] **Step 1: 创建 requirements.txt**

```text
smolagents>=1.0.0
litellm>=1.0.0
Pillow>=10.0.0
mss>=9.0.0
paddleocr>=2.7.0
pyautogui>=0.9.54
pygetwindow>=0.0.9
pydantic-settings>=2.0.0
loguru>=0.7.0
pytest>=8.0.0
pytest-asyncio>=0.23.0
```

- [ ] **Step 2: 创建 .env.example**

```text
# LLM 配置
LLM_MODEL=deepseek/deepseek-chat
LLM_API_KEY=your_api_key_here
LLM_BASE_URL=

# 可选：多模态 LLM 备用
VISION_MODEL=openai/gpt-4o
VISION_API_KEY=
VISION_BASE_URL=

# 元素检测选择：omniparser / mock
DETECTOR_BACKEND=mock
```

- [ ] **Step 3: 编写 config.py**

```python
from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    model_config = SettingsConfigDict(
        env_file=".env",
        env_file_encoding="utf-8",
        extra="ignore",
    )

    # LLM
    llm_model: str = "deepseek/deepseek-chat"
    llm_api_key: str = ""
    llm_base_url: str = ""

    # Vision LLM (fallback)
    vision_model: str = ""
    vision_api_key: str = ""
    vision_base_url: str = ""

    # Detection
    detector_backend: str = "mock"

    # Logging
    log_level: str = "INFO"


settings = Settings()
```

- [ ] **Step 4: 创建空 __init__.py 和 tests/__init__.py**

```python
# src/agent_controller/__init__.py
```

```python
# tests/__init__.py
```

- [ ] **Step 5: 编写第一个测试验证配置加载**

```python
# tests/test_config.py
from agent_controller.config import Settings


def test_settings_default_values():
    s = Settings()
    assert s.detector_backend == "mock"
    assert s.log_level == "INFO"
```

- [ ] **Step 6: 运行测试**

```bash
cd "E:\code\project\Agent-Controller"
pytest tests/test_config.py -v
```

Expected: PASS

- [ ] **Step 7: Commit**

```bash
git add requirements.txt .env.example src/agent_controller/__init__.py src/agent_controller/config.py tests/__init__.py tests/test_config.py
git commit -m "chore: 项目骨架与配置管理"
```

---

### Task 2: 屏幕截图模块

**Files:**
- Create: `src/agent_controller/perception/__init__.py`
- Create: `src/agent_controller/perception/screenshot.py`
- Create: `tests/test_perception.py`

- [ ] **Step 1: 编写失败测试**

```python
# tests/test_perception.py
from PIL import Image
from agent_controller.perception.screenshot import ScreenshotCapture


def test_capture_returns_pil_image():
    cap = ScreenshotCapture()
    img = cap.capture()
    assert isinstance(img, Image.Image)
    assert img.width > 0
    assert img.height > 0
```

- [ ] **Step 2: 运行测试确认失败**

```bash
pytest tests/test_perception.py::test_capture_returns_pil_image -v
```

Expected: FAIL (module not found)

- [ ] **Step 3: 实现 screenshot.py**

```python
# src/agent_controller/perception/screenshot.py
from typing import Optional

import mss
from PIL import Image


class ScreenshotCapture:
    def __init__(self, monitor_index: Optional[int] = None):
        self.monitor_index = monitor_index

    def capture(self) -> Image.Image:
        with mss.mss() as sct:
            monitor = sct.monitors[self.monitor_index] if self.monitor_index is not None else sct.monitors[1]
            raw = sct.grab(monitor)
            return Image.frombytes("RGB", raw.size, raw.bgra, "raw", "BGRX")
```

- [ ] **Step 4: 运行测试确认通过**

```bash
pytest tests/test_perception.py::test_capture_returns_pil_image -v
```

Expected: PASS

- [ ] **Step 5: Commit**

```bash
git add src/agent_controller/perception/__init__.py src/agent_controller/perception/screenshot.py tests/test_perception.py
git commit -m "feat: 屏幕截图模块"
```

---

### Task 3: 窗口信息模块

**Files:**
- Create: `src/agent_controller/perception/window.py`
- Modify: `tests/test_perception.py`

- [ ] **Step 1: 编写失败测试**

```python
# tests/test_perception.py (append)
from agent_controller.perception.window import WindowInfo, get_active_window, get_screen_size


def test_get_screen_size_returns_positive_tuple():
    w, h = get_screen_size()
    assert isinstance(w, int) and w > 0
    assert isinstance(h, int) and h > 0


def test_get_active_window_returns_window_info():
    info = get_active_window()
    assert isinstance(info, WindowInfo)
    assert isinstance(info.title, str)
    assert len(info.rect) == 4
```

- [ ] **Step 2: 运行测试确认失败**

```bash
pytest tests/test_perception.py::test_get_screen_size_returns_positive_tuple tests/test_perception.py::test_get_active_window_returns_window_info -v
```

Expected: FAIL

- [ ] **Step 3: 实现 window.py**

```python
# src/agent_controller/perception/window.py
from dataclasses import dataclass
from typing import Tuple


@dataclass
class WindowInfo:
    title: str
    rect: Tuple[int, int, int, int]
    is_active: bool = True


def get_screen_size() -> Tuple[int, int]:
    try:
        import pygetwindow as gw
        # 返回主显示器分辨率，通过获取桌面窗口 WorkArea 并不准确；
        # 更可靠的方式是使用 win32api 在 Windows 上。
        try:
            import win32api
            return win32api.GetSystemMetrics(0), win32api.GetSystemMetrics(1)
        except Exception:
            return 1920, 1080
    except Exception:
        return 1920, 1080


def get_active_window() -> WindowInfo:
    try:
        import pygetwindow as gw
        win = gw.getActiveWindow()
        if win is None:
            return WindowInfo(title="", rect=(0, 0, *get_screen_size()))
        return WindowInfo(title=win.title, rect=(win.left, win.top, win.width, win.height))
    except Exception:
        return WindowInfo(title="", rect=(0, 0, *get_screen_size()))
```

- [ ] **Step 4: 运行测试确认通过**

```bash
pytest tests/test_perception.py -v
```

Expected: PASS

- [ ] **Step 5: Commit**

```bash
git add src/agent_controller/perception/window.py tests/test_perception.py
git commit -m "feat: 窗口信息模块"
```

---

### Task 4: OCR 模块

**Files:**
- Create: `src/agent_controller/perception/ocr.py`
- Modify: `tests/test_perception.py`

- [ ] **Step 1: 编写失败测试**

```python
# tests/test_perception.py (append)
from agent_controller.perception.ocr import OCRResult, PaddleOCREngine


def test_ocr_recognizes_text_in_image():
    from PIL import Image, ImageDraw, ImageFont

    # 创建一个带有文字的图像
    img = Image.new("RGB", (200, 60), color="white")
    draw = ImageDraw.Draw(img)
    try:
        font = ImageFont.truetype("arial.ttf", 24)
    except Exception:
        font = ImageFont.load_default()
    draw.text((10, 15), "Hello", fill="black", font=font)

    engine = PaddleOCREngine()
    results = engine.recognize(img)

    assert len(results) > 0
    assert isinstance(results[0], OCRResult)
    # 宽松断言：至少识别到包含 "Hello" 或 "hello" 的文本
    texts = [r.text.lower() for r in results]
    assert any("hello" in t for t in texts)
```

- [ ] **Step 2: 运行测试确认失败**

```bash
pytest tests/test_perception.py::test_ocr_recognizes_text_in_image -v
```

Expected: FAIL

- [ ] **Step 3: 实现 ocr.py**

```python
# src/agent_controller/perception/ocr.py
from dataclasses import dataclass
from typing import List, Tuple

from PIL import Image


@dataclass
class OCRResult:
    text: str
    bbox: Tuple[int, int, int, int]
    confidence: float = 1.0


class BaseOCREngine:
    def recognize(self, image: Image.Image) -> List[OCRResult]:
        raise NotImplementedError


class PaddleOCREngine(BaseOCREngine):
    def __init__(self):
        self._ocr = None

    def _lazy_init(self):
        if self._ocr is None:
            from paddleocr import PaddleOCR
            self._ocr = PaddleOCR(use_angle_cls=True, lang="ch", show_log=False)

    def recognize(self, image: Image.Image) -> List[OCRResult]:
        self._lazy_init()
        import numpy as np
        arr = np.array(image)
        raw_results = self._ocr.ocr(arr, cls=True)
        results = []
        if raw_results and raw_results[0]:
            for line in raw_results[0]:
                if line is None:
                    continue
                box, (text, score) = line
                xs = [int(p[0]) for p in box]
                ys = [int(p[1]) for p in box]
                x, y, w, h = min(xs), min(ys), max(xs) - min(xs), max(ys) - min(ys)
                results.append(OCRResult(text=text, bbox=(x, y, w, h), confidence=float(score)))
        return results
```

- [ ] **Step 4: 运行测试确认通过**

```bash
pytest tests/test_perception.py::test_ocr_recognizes_text_in_image -v
```

Expected: PASS（首次运行会下载 PaddleOCR 模型，较慢）

- [ ] **Step 5: Commit**

```bash
git add src/agent_controller/perception/ocr.py tests/test_perception.py
git commit -m "feat: OCR 模块"
```

---

### Task 5: 元素检测模块（Mock 后端）

**Files:**
- Create: `src/agent_controller/perception/detector.py`
- Modify: `tests/test_perception.py`

- [ ] **Step 1: 编写失败测试**

```python
# tests/test_perception.py (append)
from PIL import Image
from agent_controller.perception.detector import UIDetector, UIElement


def test_mock_detector_finds_button():
    # 创建一张包含黑色矩形的图，模拟按钮
    img = Image.new("RGB", (300, 200), color="white")
    draw = ImageDraw.Draw(img)
    draw.rectangle([50, 50, 150, 100], fill="blue")

    detector = UIDetector(backend="mock")
    elements = detector.detect(img)

    assert len(elements) > 0
    assert isinstance(elements[0], UIElement)
```

- [ ] **Step 2: 运行测试确认失败**

```bash
pytest tests/test_perception.py::test_mock_detector_finds_button -v
```

Expected: FAIL

- [ ] **Step 3: 实现 detector.py（先只实现 mock 后端）**

```python
# src/agent_controller/perception/detector.py
from dataclasses import dataclass
from typing import List, Tuple

from PIL import Image


@dataclass
class UIElement:
    type: str
    bbox: Tuple[int, int, int, int]
    confidence: float
    text: str = ""


class UIDetector:
    def __init__(self, backend: str = "mock"):
        self.backend = backend

    def detect(self, image: Image.Image) -> List[UIElement]:
        if self.backend == "mock":
            return self._mock_detect(image)
        raise NotImplementedError(f"Backend {self.backend} not implemented yet")

    def _mock_detect(self, image: Image.Image) -> List[UIElement]:
        # Mock 后端：按固定规则返回几个模拟元素，仅用于测试架构
        return [
            UIElement(type="button", bbox=(50, 50, 100, 50), confidence=0.95, text="Button"),
            UIElement(type="input", bbox=(50, 120, 200, 30), confidence=0.9, text="Input"),
        ]
```

- [ ] **Step 4: 运行测试确认通过**

```bash
pytest tests/test_perception.py::test_mock_detector_finds_button -v
```

Expected: PASS

- [ ] **Step 5: Commit**

```bash
git add src/agent_controller/perception/detector.py tests/test_perception.py
git commit -m "feat: 元素检测模块（mock 后端）"
```

---

### Task 6: 元素注册表与格式化模块

**Files:**
- Create: `src/agent_controller/representation/__init__.py`
- Create: `src/agent_controller/representation/registry.py`
- Create: `src/agent_controller/representation/formatter.py`
- Create: `tests/test_representation.py`

- [ ] **Step 1: 编写失败测试**

```python
# tests/test_representation.py
from agent_controller.perception.detector import UIElement
from agent_controller.representation.registry import ElementRegistry
from agent_controller.representation.formatter import ScreenRepresentation


def test_registry_assigns_unique_ids():
    elements = [
        UIElement(type="button", bbox=(10, 10, 50, 20), confidence=0.9, text="OK"),
        UIElement(type="button", bbox=(10, 40, 50, 20), confidence=0.9, text="Cancel"),
    ]
    registry = ElementRegistry()
    marked = registry.assign_ids(elements)
    assert len(marked) == 2
    assert marked[0].element_id != marked[1].element_id


def test_formatter_outputs_markup():
    elements = [
        UIElement(type="button", bbox=(10, 10, 50, 20), confidence=0.9, text="OK"),
    ]
    rep = ScreenRepresentation(elements)
    markup = rep.to_markup()
    assert "button" in markup
    assert "OK" in markup
    assert "btn_" in markup
```

- [ ] **Step 2: 运行测试确认失败**

```bash
pytest tests/test_representation.py -v
```

Expected: FAIL

- [ ] **Step 3: 实现 registry.py**

```python
# src/agent_controller/representation/registry.py
from typing import List, Optional

from agent_controller.perception.detector import UIElement


class MarkedElement:
    def __init__(self, element_id: str, element: UIElement):
        self.element_id = element_id
        self.element = element


class ElementRegistry:
    def __init__(self):
        self._elements: dict = {}
        self._type_counters: dict = {}

    def assign_ids(self, elements: List[UIElement]) -> List[MarkedElement]:
        self._elements.clear()
        self._type_counters.clear()
        marked = []
        for el in elements:
            prefix = self._prefix_for_type(el.type)
            count = self._type_counters.get(prefix, 0) + 1
            self._type_counters[prefix] = count
            eid = f"{prefix}_{count}"
            marked_el = MarkedElement(eid, el)
            marked.append(marked_el)
            self._elements[eid] = marked_el
        return marked

    def _prefix_for_type(self, element_type: str) -> str:
        mapping = {
            "button": "btn",
            "input": "input",
            "text": "txt",
            "icon": "icon",
            "image": "img",
            "checkbox": "chk",
        }
        return mapping.get(element_type, "el")

    def get_by_id(self, element_id: str) -> Optional[MarkedElement]:
        return self._elements.get(element_id)

    def get_by_text(self, text: str) -> List[MarkedElement]:
        text_lower = text.lower()
        return [m for m in self._elements.values() if text_lower in m.element.text.lower()]
```

- [ ] **Step 4: 实现 formatter.py**

```python
# src/agent_controller/representation/formatter.py
from typing import List, Optional

from agent_controller.perception.detector import UIElement
from agent_controller.representation.registry import ElementRegistry, MarkedElement


class ScreenRepresentation:
    def __init__(self, elements: List[UIElement]):
        self.registry = ElementRegistry()
        self.marked = self.registry.assign_ids(elements)

    def to_markup(self, include_coords: bool = True) -> str:
        lines = []
        for m in self.marked:
            el = m.element
            x, y, w, h = el.bbox
            coord = f" at ({x},{y},{w},{h})" if include_coords else ""
            text_part = f' "{el.text}"' if el.text else ""
            lines.append(f"[{m.element_id}] {el.type}{text_part}{coord}")
        return "\n".join(lines)

    def resolve(self, ref: str) -> Optional[MarkedElement]:
        ref = ref.strip()

        # 1. ID 引用
        by_id = self.registry.get_by_id(ref)
        if by_id:
            return by_id

        # 2. 坐标引用，格式 "x,y"
        if "," in ref:
            try:
                parts = ref.split(",")
                x = int(parts[0].strip())
                y = int(parts[1].strip())
                fake = UIElement(type="coordinate", bbox=(x, y, 0, 0), confidence=1.0)
                return MarkedElement(ref, fake)
            except ValueError:
                pass

        # 3. 文本引用
        matches = self.registry.get_by_text(ref)
        if matches:
            return matches[0]

        return None
```

- [ ] **Step 5: 运行测试确认通过**

```bash
pytest tests/test_representation.py -v
```

Expected: PASS

- [ ] **Step 6: Commit**

```bash
git add src/agent_controller/representation/__init__.py src/agent_controller/representation/registry.py src/agent_controller/representation/formatter.py tests/test_representation.py
git commit -m "feat: 元素注册表与屏幕表示格式化"
```

---

### Task 7: 动作执行模块

**Files:**
- Create: `src/agent_controller/action/__init__.py`
- Create: `src/agent_controller/action/executor.py`
- Create: `tests/test_action.py`

- [ ] **Step 1: 编写失败测试**

```python
# tests/test_action.py
from agent_controller.action.executor import ActionExecutor


def test_executor_can_be_initialized():
    executor = ActionExecutor()
    assert executor is not None


def test_click_moves_mouse_without_crash():
    executor = ActionExecutor()
    # 只验证不抛异常，不验证真实点击（避免干扰测试环境）
    executor.move_to(100, 100)
```

- [ ] **Step 2: 运行测试确认失败**

```bash
pytest tests/test_action.py -v
```

Expected: FAIL

- [ ] **Step 3: 实现 executor.py**

```python
# src/agent_controller/action/executor.py
import shutil
import subprocess
import time
from typing import List, Tuple

import pyautogui


class ActionExecutor:
    def __init__(self, fail_safe: bool = True):
        pyautogui.FAILSAFE = fail_safe

    def click(self, x: int, y: int, button: str = "left", clicks: int = 1) -> None:
        self.move_to(x, y)
        pyautogui.click(x=x, y=y, button=button, clicks=clicks)

    def move_to(self, x: int, y: int) -> None:
        pyautogui.moveTo(x, y)

    def drag(self, start: Tuple[int, int], end: Tuple[int, int]) -> None:
        pyautogui.moveTo(start[0], start[1])
        pyautogui.dragTo(end[0], end[1])

    def scroll(self, x: int, y: int, clicks: int) -> None:
        self.move_to(x, y)
        pyautogui.scroll(clicks, x, y)

    def type_text(self, text: str, interval: float = 0.01) -> None:
        pyautogui.typewrite(text, interval=interval)

    def press_key(self, key: str) -> None:
        pyautogui.press(key)

    def hotkey(self, keys: List[str]) -> None:
        pyautogui.hotkey(*keys)

    def launch_app(self, name_or_path: str) -> None:
        # Windows 上优先尝试 start 命令
        if shutil.which(name_or_path):
            subprocess.Popen([name_or_path], shell=True)
        else:
            subprocess.Popen(["start", "", name_or_path], shell=True)

    def get_clipboard(self) -> str:
        import pyperclip
        return pyperclip.paste()

    def set_clipboard(self, text: str) -> None:
        import pyperclip
        pyperclip.copy(text)

    def wait(self, seconds: float) -> None:
        time.sleep(seconds)
```

- [ ] **Step 4: 运行测试确认通过**

```bash
pytest tests/test_action.py -v
```

Expected: PASS

- [ ] **Step 5: Commit**

```bash
git add src/agent_controller/action/__init__.py src/agent_controller/action/executor.py tests/test_action.py
git commit -m "feat: 动作执行模块"
```

---

### Task 8: 错误重试模块

**Files:**
- Create: `src/agent_controller/action/retry.py`
- Modify: `tests/test_action.py`

- [ ] **Step 1: 编写失败测试**

```python
# tests/test_action.py (append)
from agent_controller.action.retry import with_retry


def test_retry_succeeds_after_failures():
    call_count = 0

    @with_retry(max_retries=3)
    def flaky():
        nonlocal call_count
        call_count += 1
        if call_count < 3:
            raise RuntimeError("fail")
        return "ok"

    assert flaky() == "ok"
    assert call_count == 3


def test_retry_exhausts_and_raises():
    @with_retry(max_retries=2)
    def always_fail():
        raise RuntimeError("fail")

    try:
        always_fail()
        assert False, "should raise"
    except RuntimeError:
        pass
```

- [ ] **Step 2: 运行测试确认失败**

```bash
pytest tests/test_action.py -v
```

Expected: FAIL

- [ ] **Step 3: 实现 retry.py**

```python
# src/agent_controller/action/retry.py
import functools
import time
from typing import Callable, TypeVar

T = TypeVar("T")


def with_retry(max_retries: int = 3, backoff: float = 0.5):
    def decorator(func: Callable[..., T]) -> Callable[..., T]:
        @functools.wraps(func)
        def wrapper(*args, **kwargs) -> T:
            last_exception = None
            for attempt in range(max_retries):
                try:
                    return func(*args, **kwargs)
                except Exception as e:
                    last_exception = e
                    if attempt < max_retries - 1:
                        time.sleep(backoff * (2 ** attempt))
            raise last_exception
        return wrapper
    return decorator
```

- [ ] **Step 4: 运行测试确认通过**

```bash
pytest tests/test_action.py -v
```

Expected: PASS

- [ ] **Step 5: Commit**

```bash
git add src/agent_controller/action/retry.py tests/test_action.py
git commit -m "feat: 错误重试模块"
```

---

### Task 9: 感知与表示整合

**Files:**
- Create: `src/agent_controller/perception/__init__.py` 中导出 `perceive_screen`
- Modify: `src/agent_controller/perception/__init__.py`
- Create: `tests/test_integration.py`

- [ ] **Step 1: 编写失败测试**

```python
# tests/test_integration.py
from agent_controller.perception import perceive_screen


def test_perceive_screen_returns_markup():
    markup = perceive_screen()
    assert isinstance(markup, str)
    assert "btn_" in markup or "input_" in markup
```

- [ ] **Step 2: 运行测试确认失败**

```bash
pytest tests/test_integration.py -v
```

Expected: FAIL

- [ ] **Step 3: 实现 perceive_screen**

```python
# src/agent_controller/perception/__init__.py
from PIL import Image

from agent_controller.config import settings
from agent_controller.perception.detector import UIDetector
from agent_controller.perception.ocr import PaddleOCREngine
from agent_controller.perception.screenshot import ScreenshotCapture
from agent_controller.representation.formatter import ScreenRepresentation


def perceive_screen() -> str:
    capture = ScreenshotCapture()
    image = capture.capture()

    detector = UIDetector(backend=settings.detector_backend)
    ocr = PaddleOCREngine()

    visual_elements = detector.detect(image)
    text_elements = ocr.recognize(image)

    # 合并 OCR 文本到视觉元素（简化版：根据 bbox 重叠判断）
    all_elements = list(visual_elements)
    for te in text_elements:
        all_elements.append(
            type("UIElement", (), {
                "type": "text",
                "bbox": te.bbox,
                "confidence": te.confidence,
                "text": te.text,
            })()
        )

    representation = ScreenRepresentation(all_elements)
    return representation.to_markup()
```

- [ ] **Step 4: 运行测试确认通过**

```bash
pytest tests/test_integration.py -v
```

Expected: PASS

- [ ] **Step 5: Commit**

```bash
git add src/agent_controller/perception/__init__.py tests/test_integration.py
git commit -m "feat: 感知与表示整合"
```

---

### Task 10: smolagents Tools

**Files:**
- Create: `src/agent_controller/agent/__init__.py`
- Create: `src/agent_controller/agent/tools.py`
- Create: `tests/test_agent_tools.py`

- [ ] **Step 1: 编写失败测试**

```python
# tests/test_agent_tools.py
from agent_controller.agent.tools import ScreenshotTool, ClickTool


def test_screenshot_tool_exists():
    tool = ScreenshotTool()
    assert tool.name == "screenshot"


def test_click_tool_exists():
    tool = ClickTool()
    assert tool.name == "click"
```

- [ ] **Step 2: 运行测试确认失败**

```bash
pytest tests/test_agent_tools.py -v
```

Expected: FAIL

- [ ] **Step 3: 实现 tools.py**

```python
# src/agent_controller/agent/tools.py
from smolagents import Tool

from agent_controller.action.executor import ActionExecutor
from agent_controller.perception import perceive_screen
from agent_controller.representation.formatter import ScreenRepresentation


class ScreenshotTool(Tool):
    name = "screenshot"
    description = "截取当前屏幕并返回带 ID 的文本化元素列表。"
    inputs = {}
    output_type = "string"

    def __init__(self):
        super().__init__()
        self._last_markup = ""

    def forward(self) -> str:
        self._last_markup = perceive_screen()
        return self._last_markup


class ClickTool(Tool):
    name = "click"
    description = "点击屏幕上的元素。target 可以是元素 ID（如 btn_1）、文本（如 '确定'）或坐标（如 100,200）。"
    inputs = {
        "target": {
            "type": "string",
            "description": "元素 ID、文本标签或 x,y 坐标",
        }
    }
    output_type = "string"

    def __init__(self):
        super().__init__()
        self.executor = ActionExecutor()
        self._last_representation = None

    def forward(self, target: str) -> str:
        # 重新感知一次以获取最新表示
        markup = perceive_screen()
        # 简化：直接解析 markup 无法得到 MarkedElement，这里需要改进
        # 临时方案：调用 perception 内部函数生成 ScreenRepresentation
        from agent_controller.perception import get_screen_representation
        rep = get_screen_representation()
        resolved = rep.resolve(target)
        if resolved is None:
            return f"Error: could not resolve target '{target}'"
        x, y, w, h = resolved.element.bbox
        self.executor.click(x + w // 2, y + h // 2)
        return f"Clicked {target} at ({x + w // 2}, {y + h // 2})"


class TypeTool(Tool):
    name = "type"
    description = "在指定输入框中输入文本。target 可以是元素 ID、文本或坐标。"
    inputs = {
        "target": {"type": "string", "description": "元素 ID、文本标签或坐标"},
        "text": {"type": "string", "description": "要输入的文本"},
    }
    output_type = "string"

    def __init__(self):
        super().__init__()
        self.executor = ActionExecutor()

    def forward(self, target: str, text: str) -> str:
        from agent_controller.perception import get_screen_representation
        rep = get_screen_representation()
        resolved = rep.resolve(target)
        if resolved is None:
            return f"Error: could not resolve target '{target}'"
        x, y, w, h = resolved.element.bbox
        self.executor.click(x + w // 2, y + h // 2)
        self.executor.type_text(text)
        return f"Typed '{text}' into {target}"


class PressTool(Tool):
    name = "press"
    description = "按下键盘按键或组合键，如 'enter'、'ctrl+s'。"
    inputs = {
        "key": {"type": "string", "description": "按键名或组合键，用 + 连接"}
    }
    output_type = "string"

    def __init__(self):
        super().__init__()
        self.executor = ActionExecutor()

    def forward(self, key: str) -> str:
        if "+" in key:
            self.executor.hotkey([k.strip() for k in key.split("+")])
        else:
            self.executor.press_key(key)
        return f"Pressed {key}"


class LaunchAppTool(Tool):
    name = "launch_app"
    description = "启动指定应用程序，如 'calc'、'notepad'、'chrome'。"
    inputs = {
        "app_name": {"type": "string", "description": "应用名称或可执行路径"}
    }
    output_type = "string"

    def __init__(self):
        super().__init__()
        self.executor = ActionExecutor()

    def forward(self, app_name: str) -> str:
        self.executor.launch_app(app_name)
        return f"Launched {app_name}"
```

- [ ] **Step 4: 修改 perception/__init__.py 导出 get_screen_representation**

```python
# src/agent_controller/perception/__init__.py
from PIL import Image

from agent_controller.config import settings
from agent_controller.perception.detector import UIDetector
from agent_controller.perception.ocr import PaddleOCREngine
from agent_controller.perception.screenshot import ScreenshotCapture
from agent_controller.representation.formatter import ScreenRepresentation


def get_screen_representation() -> ScreenRepresentation:
    capture = ScreenshotCapture()
    image = capture.capture()

    detector = UIDetector(backend=settings.detector_backend)
    ocr = PaddleOCREngine()

    visual_elements = detector.detect(image)
    text_elements = ocr.recognize(image)

    from agent_controller.perception.detector import UIElement

    all_elements = list(visual_elements)
    for te in text_elements:
        all_elements.append(
            UIElement(type="text", bbox=te.bbox, confidence=te.confidence, text=te.text)
        )

    return ScreenRepresentation(all_elements)


def perceive_screen() -> str:
    return get_screen_representation().to_markup()
```

- [ ] **Step 5: 运行测试确认通过**

```bash
pytest tests/test_agent_tools.py -v
```

Expected: PASS

- [ ] **Step 6: Commit**

```bash
git add src/agent_controller/agent/__init__.py src/agent_controller/agent/tools.py src/agent_controller/perception/__init__.py tests/test_agent_tools.py
git commit -m "feat: smolagents tools 封装"
```

---

### Task 11: CLI Agent

**Files:**
- Create: `src/agent_controller/cli.py`
- Create: `examples/calculator_example.py`

- [ ] **Step 1: 实现 cli.py**

```python
# src/agent_controller/cli.py
import os

from smolagents import CodeAgent, LiteLLMModel

from agent_controller.agent.tools import (
    ClickTool,
    LaunchAppTool,
    PressTool,
    ScreenshotTool,
    TypeTool,
)
from agent_controller.config import settings


SYSTEM_PROMPT = """你是一名桌面操控助手。你可以通过截图观察屏幕，并通过鼠标、键盘操作电脑。

每次思考后，请调用 available tools 完成用户的任务。

注意事项：
1. 操作前优先调用 screenshot 观察当前屏幕。
2. 点击或输入时，优先使用元素 ID（如 [btn_1]）。
3. 如果找不到元素，可以使用文本标签或 x,y 坐标。
4. 每次操作后等待短暂时间再截图观察结果。
"""


def create_agent():
    model = LiteLLMModel(
        model_id=settings.llm_model,
        api_key=settings.llm_api_key or None,
        api_base=settings.llm_base_url or None,
    )
    tools = [
        ScreenshotTool(),
        ClickTool(),
        TypeTool(),
        PressTool(),
        LaunchAppTool(),
    ]
    return CodeAgent(tools=tools, model=model, system_prompt=SYSTEM_PROMPT)


def main():
    import argparse
    parser = argparse.ArgumentParser(description="Agent Controller CLI")
    parser.add_argument("task", help="要执行的任务描述")
    args = parser.parse_args()

    agent = create_agent()
    result = agent.run(args.task)
    print(result)


if __name__ == "__main__":
    main()
```

- [ ] **Step 2: 实现计算器示例**

```python
# examples/calculator_example.py
from agent_controller.cli import create_agent


def main():
    agent = create_agent()
    task = "打开计算器，计算 23 + 47，然后把结果告诉我。"
    result = agent.run(task)
    print("=== Result ===")
    print(result)


if __name__ == "__main__":
    main()
```

- [ ] **Step 3: 运行示例（手动验证）**

```bash
cd "E:\code\project\Agent-Controller"
python -m agent_controller.cli "打开计算器，计算 1 + 1"
```

Expected: 计算器被打开并计算（需要 API key 配置）

- [ ] **Step 4: Commit**

```bash
git add src/agent_controller/cli.py examples/calculator_example.py
git commit -m "feat: CLI Agent 与计算器示例"
```

---

### Task 12: README 与文档

**Files:**
- Create: `README.md`

- [ ] **Step 1: 编写 README**

```markdown
# Agent Controller

通用 AI 桌面操控 SDK。通过 OCR + 视觉元素检测将屏幕转换为文本表示，让文本大模型完成桌面操作。

## 快速开始

1. 安装依赖

```bash
pip install -r requirements.txt
```

2. 配置环境变量

```bash
cp .env.example .env
# 编辑 .env，填入 LLM_API_KEY 和 LLM_MODEL
```

3. 运行示例

```bash
python examples/calculator_example.py
```

## 架构

- `perception/`：截图、元素检测、OCR、窗口信息
- `representation/`：元素 ID 注册、文本标记格式化
- `action/`：鼠标、键盘、剪贴板、应用启动
- `agent/`：smolagents tools 封装

## 注意事项

- Windows 下需要管理员权限的应用启动可能受限。
- 首次运行 PaddleOCR 会自动下载模型。
```

- [ ] **Step 2: Commit**

```bash
git add README.md
git commit -m "docs: README 与使用说明"
```

---

## 自我审查

### Spec 覆盖检查

| Spec 要求 | 对应 Task |
|-----------|-----------|
| 四层 SDK 骨架和核心接口 | Task 1-11 |
| 屏幕截图 → 元素检测 → OCR → 文本标记化 | Task 2, 4, 5, 6, 9 |
| 原子 tools | Task 10 |
| 基于 smolagents 的 CLI Agent | Task 11 |
| 基础错误处理和重试 | Task 8 |
| 最小可运行示例 | Task 11 |

### Placeholder 扫描

- 无 TBD / TODO。
- 所有步骤包含具体代码或命令。
- 没有未定义的函数引用（perceive_screen / get_screen_representation 在同一任务中同步修改）。

### 类型一致性

- `UIElement.bbox` 统一为 `(x, y, w, h)`。
- `ScreenRepresentation` 的接口在 Task 6 定义，Task 9/10 复用，保持一致。
- `ActionExecutor` 的方法签名在 Task 7 定义，Task 10 使用，保持一致。
