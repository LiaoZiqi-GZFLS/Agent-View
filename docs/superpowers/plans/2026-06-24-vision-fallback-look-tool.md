# Vision Fallback `look` Tool Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Add an on-demand `look` tool that sends a screenshot (or cropped region) to a configured multimodal LLM and returns either a text description or a clickable physical-pixel coordinate, bridging perception → control when text markup is insufficient.

**Architecture:** A thin `VisionModel` wrapper (`agent/vision.py`) calls `litellm.completion` with a base64 image; a `LookTool` (`agent/tools.py`) captures/crops the screen, invokes `VisionModel`, and converts the model's normalized `[0,1]` coordinates back to absolute physical pixels (adding any crop offset) so the agent can `click("x,y")`. Everything is best-effort: missing config or call failure degrades to an explanatory string, never an exception. Reuses the existing `VISION_*` settings — no new config fields.

**Tech Stack:** Python, litellm (multimodal completion), Pillow (image crop + base64), smolagents `Tool`, pytest.

---

## File Structure

- **Create `src/agent_controller/agent/vision.py`** — `VisionModel` class + `LocateResult` dataclass + pure coordinate-conversion helper `normalized_to_absolute`. Single responsibility: "image + question → model answer / located coords".
- **Modify `src/agent_controller/agent/tools.py`** — add `LookTool(Tool)`; reuse existing `_capture_or_none`/`_record_step`/`TrajectoryStep`.
- **Modify `src/agent_controller/cli.py`** — import + register `LookTool`; add a `look` line to `INSTRUCTIONS`.
- **Modify `src/agent_controller/mcp/host.py`** — add `LookTool` to `_TOOL_MAP`.
- **Create `tests/test_vision.py`** — `VisionModel`, `normalized_to_absolute`, and `LookTool` unit tests (litellm + capture mocked).
- **Modify `tests/test_cli.py`** — assert `look` is registered.

Note: `_record_step` and `TrajectoryStep` already exist in `tools.py` (imported at top). `TrajectoryStep` already has `tool`, `target`, `text`, `coords` fields — `look` reuses `tool="look"`, `target=question`, `coords=(abs_x,abs_y)` with no model change needed.

---

## Task 1: Coordinate conversion helper (pure function, TDD)

**Files:**
- Create: `src/agent_controller/agent/vision.py`
- Test: `tests/test_vision.py`

- [ ] **Step 1: Write the failing test**

```python
# tests/test_vision.py
from agent_controller.agent.vision import normalized_to_absolute


def test_normalized_to_absolute_full_screen():
    # No crop: region covers the whole WxH image at origin.
    x, y = normalized_to_absolute(0.5, 0.25, region=(0, 0, 800, 400))
    assert (x, y) == (400, 100)


def test_normalized_to_absolute_with_region_offset():
    # Cropped region at (100,200) sized 50x80; center of crop.
    x, y = normalized_to_absolute(0.5, 0.5, region=(100, 200, 50, 80))
    assert (x, y) == (125, 240)


def test_normalized_to_absolute_clamps_out_of_range():
    # Model may return slightly out-of-[0,1]; clamp into the region.
    x, y = normalized_to_absolute(1.5, -0.2, region=(0, 0, 100, 100))
    assert (x, y) == (100, 0)
```

- [ ] **Step 2: Run test to verify it fails**

Run: `python -m pytest tests/test_vision.py -q`
Expected: FAIL with `ImportError: cannot import name 'normalized_to_absolute'`.

- [ ] **Step 3: Write minimal implementation**

```python
# src/agent_controller/agent/vision.py
"""Multimodal (vision) fallback model wrapper and coordinate helpers.

The agent's main loop runs on a text LLM over screen markup. When markup is
insufficient (icon with no text, chart, captcha, image-only UI), the LLM can
call the ``look`` tool, which routes a screenshot through this VisionModel.
Best-effort throughout: nothing here is on the hot path and failures degrade
to explanatory strings rather than exceptions.
"""
from dataclasses import dataclass
from typing import Optional, Tuple


def normalized_to_absolute(
    nx: float, ny: float, region: Tuple[int, int, int, int]
) -> Tuple[int, int]:
    """Map a model's normalized [0,1] coords (relative to the image it saw)
    back to absolute physical-pixel coords on the full screen.

    ``region`` is ``(left, top, width, height)`` in physical pixels describing
    the sub-image that was sent to the model. For a full-screen capture this is
    ``(0, 0, W, H)``. Out-of-range normals are clamped into the region.
    """
    rx, ry, rw, rh = region
    cx = min(max(nx, 0.0), 1.0)
    cy = min(max(ny, 0.0), 1.0)
    return (rx + round(cx * rw), ry + round(cy * rh))
```

- [ ] **Step 4: Run test to verify it passes**

Run: `python -m pytest tests/test_vision.py -q`
Expected: PASS (3 passed).

- [ ] **Step 5: Commit**

```bash
git add src/agent_controller/agent/vision.py tests/test_vision.py
git commit -m "feat(vision): add normalized->absolute coordinate helper"
```

---

## Task 2: `VisionModel.describe` (image + question → text)

**Files:**
- Modify: `src/agent_controller/agent/vision.py`
- Test: `tests/test_vision.py`

- [ ] **Step 1: Write the failing test**

```python
# tests/test_vision.py  (append)
from unittest.mock import patch, MagicMock
from PIL import Image
from agent_controller.agent.vision import VisionModel


def _fake_completion_returning(text):
    resp = MagicMock()
    resp.choices = [MagicMock()]
    resp.choices[0].message.content = text
    return resp


def test_describe_sends_image_and_returns_text():
    img = Image.new("RGB", (40, 20), color="white")
    vm = VisionModel(model="openai/gpt-4o", api_key="k", base_url="")
    with patch("agent_controller.agent.vision.litellm.completion") as mock_c:
        mock_c.return_value = _fake_completion_returning("a red error dialog")
        out = vm.describe(img, "what is on screen?")
    assert out == "a red error dialog"
    # The user message must carry an image_url data URI.
    _, kwargs = mock_c.call_args
    content = kwargs["messages"][0]["content"]
    image_parts = [p for p in content if p.get("type") == "image_url"]
    assert image_parts and image_parts[0]["image_url"]["url"].startswith("data:image/png;base64,")
```

- [ ] **Step 2: Run test to verify it fails**

Run: `python -m pytest tests/test_vision.py::test_describe_sends_image_and_returns_text -q`
Expected: FAIL with `AttributeError`/`ImportError` (no `VisionModel` / no `litellm` attr yet).

- [ ] **Step 3: Write minimal implementation**

Append to `src/agent_controller/agent/vision.py`:

```python
import base64
import io

import litellm
from PIL import Image


def _image_to_data_uri(image: Image.Image) -> str:
    """Encode a PIL image as a base64 PNG data URI for multimodal messages."""
    buf = io.BytesIO()
    image.save(buf, format="PNG")
    b64 = base64.b64encode(buf.getvalue()).decode("ascii")
    return f"data:image/png;base64,{b64}"


@dataclass
class LocateResult:
    found: bool
    x: Optional[int] = None
    y: Optional[int] = None
    note: str = ""


class VisionModel:
    """Thin multimodal wrapper over ``litellm.completion``."""

    def __init__(self, model: str, api_key: Optional[str], base_url: str = ""):
        self.model = model
        self.api_key = api_key or None
        self.base_url = base_url or None

    def _complete(self, image: Image.Image, prompt: str) -> str:
        messages = [
            {
                "role": "user",
                "content": [
                    {"type": "text", "text": prompt},
                    {"type": "image_url", "image_url": {"url": _image_to_data_uri(image)}},
                ],
            }
        ]
        resp = litellm.completion(
            model=self.model,
            api_key=self.api_key,
            api_base=self.base_url,
            messages=messages,
        )
        return (resp.choices[0].message.content or "").strip()

    def describe(self, image: Image.Image, question: str) -> str:
        """Return the model's free-text answer about the image."""
        prompt = (
            "你在观察一张桌面截图。请用简洁中文回答关于它的问题，"
            "只描述你确实看到的内容。\n问题：" + question
        )
        return self._complete(image, prompt)
```

- [ ] **Step 4: Run test to verify it passes**

Run: `python -m pytest tests/test_vision.py::test_describe_sends_image_and_returns_text -q`
Expected: PASS.

- [ ] **Step 5: Commit**

```bash
git add src/agent_controller/agent/vision.py tests/test_vision.py
git commit -m "feat(vision): add VisionModel.describe over litellm multimodal"
```

---

## Task 3: `VisionModel.locate` (image + target → absolute coords)

**Files:**
- Modify: `src/agent_controller/agent/vision.py`
- Test: `tests/test_vision.py`

- [ ] **Step 1: Write the failing test**

```python
# tests/test_vision.py  (append)
import json as _json
from agent_controller.agent.vision import LocateResult


def test_locate_parses_normalized_json_and_offsets():
    img = Image.new("RGB", (200, 100), color="white")
    vm = VisionModel(model="openai/gpt-4o", api_key="k")
    payload = _json.dumps({"found": True, "x": 0.5, "y": 0.5})
    with patch("agent_controller.agent.vision.litellm.completion") as mock_c:
        mock_c.return_value = _fake_completion_returning(payload)
        res = vm.locate(img, "提交按钮", region=(100, 200, 200, 100))
    assert isinstance(res, LocateResult)
    assert res.found is True
    assert (res.x, res.y) == (200, 250)  # 100+0.5*200, 200+0.5*100


def test_locate_not_found_returns_found_false():
    img = Image.new("RGB", (200, 100), color="white")
    vm = VisionModel(model="openai/gpt-4o", api_key="k")
    with patch("agent_controller.agent.vision.litellm.completion") as mock_c:
        mock_c.return_value = _fake_completion_returning('{"found": false}')
        res = vm.locate(img, "不存在的东西", region=(0, 0, 200, 100))
    assert res.found is False
    assert res.x is None and res.y is None


def test_locate_unparseable_degrades_to_note():
    img = Image.new("RGB", (200, 100), color="white")
    vm = VisionModel(model="openai/gpt-4o", api_key="k")
    with patch("agent_controller.agent.vision.litellm.completion") as mock_c:
        mock_c.return_value = _fake_completion_returning("我看到一个蓝色按钮在右下角")
        res = vm.locate(img, "按钮", region=(0, 0, 200, 100))
    assert res.found is False
    assert "蓝色按钮" in res.note
```

- [ ] **Step 2: Run test to verify it fails**

Run: `python -m pytest tests/test_vision.py -k locate -q`
Expected: FAIL with `AttributeError: 'VisionModel' object has no attribute 'locate'`.

- [ ] **Step 3: Write minimal implementation**

Append to `src/agent_controller/agent/vision.py` (uses `json`, add `import json` near the top imports):

```python
    def locate(
        self, image: Image.Image, target: str, region: Tuple[int, int, int, int]
    ) -> LocateResult:
        """Locate ``target`` in the image; return absolute physical-pixel coords.

        Asks the model for normalized [0,1] coordinates relative to the image it
        sees, then maps them to full-screen physical pixels via
        ``normalized_to_absolute`` (adding the crop offset in ``region``).
        Unparseable replies degrade to ``found=False`` with the raw text in
        ``note`` so the caller can surface it as a description.
        """
        prompt = (
            "你在观察一张桌面截图。请定位下面描述的目标元素的中心点。\n"
            f"目标：{target}\n"
            "只输出一行 JSON，不要多余文字。找到则："
            '{"found": true, "x": <0到1之间的小数>, "y": <0到1之间的小数>}，'
            "其中 x,y 是目标中心相对整张图片宽高的归一化坐标（左上为0,0，右下为1,1）。"
            '找不到则：{"found": false}。'
        )
        raw = self._complete(image, prompt)
        try:
            data = json.loads(raw)
        except Exception:  # noqa: BLE001 - degrade to description
            return LocateResult(found=False, note=raw)
        if not data.get("found"):
            return LocateResult(found=False, note=raw)
        try:
            x, y = normalized_to_absolute(float(data["x"]), float(data["y"]), region)
        except Exception:  # noqa: BLE001 - malformed numbers
            return LocateResult(found=False, note=raw)
        return LocateResult(found=True, x=x, y=y, note=raw)
```

Add `import json` to the top of the file (with the other stdlib imports).

- [ ] **Step 4: Run test to verify it passes**

Run: `python -m pytest tests/test_vision.py -k locate -q`
Expected: PASS (3 passed).

- [ ] **Step 5: Commit**

```bash
git add src/agent_controller/agent/vision.py tests/test_vision.py
git commit -m "feat(vision): add VisionModel.locate with normalized-coord parsing"
```

---

## Task 4: `LookTool` — capture, crop, dispatch, format (describe path)

**Files:**
- Modify: `src/agent_controller/agent/tools.py`
- Test: `tests/test_vision.py`

- [ ] **Step 1: Write the failing test**

```python
# tests/test_vision.py  (append)
from agent_controller.agent.tools import LookTool


def test_looktool_unconfigured_returns_notice(monkeypatch):
    monkeypatch.setattr("agent_controller.agent.tools.settings.vision_model", "", raising=False)
    out = LookTool().forward(question="这是什么", mode="describe")
    assert "未配置" in out


def test_looktool_describe_returns_model_text(monkeypatch):
    monkeypatch.setattr("agent_controller.agent.tools.settings.vision_model", "openai/gpt-4o", raising=False)
    monkeypatch.setattr("agent_controller.agent.tools.settings.vision_api_key", "k", raising=False)
    img = Image.new("RGB", (100, 50), color="white")
    monkeypatch.setattr("agent_controller.agent.tools._capture_or_none", lambda: img)

    class FakeVM:
        def __init__(self, *a, **k): pass
        def describe(self, image, question): return "一个登录框"

    monkeypatch.setattr("agent_controller.agent.tools.VisionModel", FakeVM)
    out = LookTool().forward(question="屏幕上是什么", mode="describe")
    assert "一个登录框" in out


def test_looktool_capture_failure_returns_notice(monkeypatch):
    monkeypatch.setattr("agent_controller.agent.tools.settings.vision_model", "openai/gpt-4o", raising=False)
    monkeypatch.setattr("agent_controller.agent.tools._capture_or_none", lambda: None)
    out = LookTool().forward(question="x", mode="describe")
    assert "截图失败" in out
```

- [ ] **Step 2: Run test to verify it fails**

Run: `python -m pytest tests/test_vision.py -k looktool -q`
Expected: FAIL with `ImportError: cannot import name 'LookTool'`.

- [ ] **Step 3: Write minimal implementation**

Add to the imports near the top of `src/agent_controller/agent/tools.py` (after the existing perception import block):

```python
from agent_controller.agent.vision import VisionModel
```

Add this class to `src/agent_controller/agent/tools.py` (place it after `ScreenshotTool`):

```python
def _parse_region(region):
    """Parse a "x,y,w,h" physical-pixel string into a 4-int tuple, or None."""
    if not region:
        return None
    try:
        parts = [int(p.strip()) for p in str(region).split(",")]
    except ValueError:
        return None
    if len(parts) != 4:
        return None
    return (parts[0], parts[1], parts[2], parts[3])


class LookTool(Tool):
    name = "look"
    description = (
        "多模态兜底：当文字标记里找不到目标元素、或需要理解图像内容"
        "（图标含义、图表、验证码、纯图界面）时调用。"
        "mode='describe' 描述/回答；mode='locate' 定位目标并返回可点击坐标 (x,y)，"
        "随后用 click(\"x,y\") 操作。仅在文字标记不够用时调用，不要每步都用。"
    )
    inputs = {
        "question": {
            "type": "string",
            "description": "describe 模式下要问的问题；locate 模式下要定位的目标描述",
        },
        "mode": {
            "type": "string",
            "description": "describe（默认，返回文字）或 locate（返回坐标）",
            "default": "describe",
            "nullable": True,
        },
        "region": {
            "type": "string",
            "description": "可选，只看某区域，物理像素 \"x,y,w,h\"",
            "default": None,
            "nullable": True,
        },
    }
    output_type = "string"

    def forward(self, question: str, mode: str = "describe", region: str = None) -> str:
        if not settings.vision_model:
            return "vision 未配置（设置 VISION_MODEL/VISION_API_KEY 后可用）"

        image = _capture_or_none()
        if image is None:
            return "vision 截图失败，无法分析"

        width, height = image.size
        rect = _parse_region(region)
        if rect is not None:
            rx, ry, rw, rh = rect
            sub = image.crop((rx, ry, rx + rw, ry + rh))
        else:
            rx, ry, rw, rh = 0, 0, width, height
            sub = image

        vm = VisionModel(
            model=settings.vision_model,
            api_key=settings.vision_api_key,
            base_url=settings.vision_base_url,
        )

        try:
            if mode == "locate":
                res = vm.locate(sub, question, region=(rx, ry, rw, rh))
                if res.found:
                    _record_step(
                        TrajectoryStep(tool="look", target=question, coords=(res.x, res.y))
                    )
                    return f"已定位「{question}」。候选坐标: ({res.x},{res.y})，可用 click(\"{res.x},{res.y}\") 点击。"
                _record_step(TrajectoryStep(tool="look", target=question))
                return f"未能定位「{question}」。模型原话：{res.note or '（无）'}"
            text = vm.describe(sub, question)
            _record_step(TrajectoryStep(tool="look", target=question))
            return text
        except Exception as exc:  # noqa: BLE001 - vision is best-effort
            return f"vision 调用失败: {exc}"
```

- [ ] **Step 4: Run test to verify it passes**

Run: `python -m pytest tests/test_vision.py -k looktool -q`
Expected: PASS (3 passed).

- [ ] **Step 5: Commit**

```bash
git add src/agent_controller/agent/tools.py tests/test_vision.py
git commit -m "feat(vision): add LookTool (describe path + config gating)"
```

---

## Task 5: `LookTool` locate path test (end-to-end through the tool)

**Files:**
- Test: `tests/test_vision.py`

- [ ] **Step 1: Write the failing test**

```python
# tests/test_vision.py  (append)
from agent_controller.agent.vision import LocateResult as _LR


def test_looktool_locate_returns_clickable_coords(monkeypatch):
    monkeypatch.setattr("agent_controller.agent.tools.settings.vision_model", "openai/gpt-4o", raising=False)
    img = Image.new("RGB", (300, 200), color="white")
    monkeypatch.setattr("agent_controller.agent.tools._capture_or_none", lambda: img)

    class FakeVM:
        def __init__(self, *a, **k): pass
        def locate(self, image, target, region):
            return _LR(found=True, x=150, y=100, note="ok")

    monkeypatch.setattr("agent_controller.agent.tools.VisionModel", FakeVM)
    out = LookTool().forward(question="提交按钮", mode="locate")
    assert "150,100" in out
    assert 'click("150,100")' in out
```

- [ ] **Step 2: Run test to verify it fails**

Run: `python -m pytest tests/test_vision.py::test_looktool_locate_returns_clickable_coords -q`
Expected: This should PASS immediately (LookTool.locate path already implemented in Task 4). If it fails, fix the return-string format in `LookTool.forward` to include both `150,100` and `click("150,100")`.

- [ ] **Step 3: (no new impl — verification task)**

This task locks the locate-path contract. If Step 2 passed, proceed.

- [ ] **Step 4: Run the full vision test file**

Run: `python -m pytest tests/test_vision.py -q`
Expected: PASS (all vision tests green).

- [ ] **Step 5: Commit**

```bash
git add tests/test_vision.py
git commit -m "test(vision): lock LookTool locate-path clickable-coord contract"
```

---

## Task 6: Register `look` in CLI + INSTRUCTIONS

**Files:**
- Modify: `src/agent_controller/cli.py`
- Test: `tests/test_cli.py`

- [ ] **Step 1: Write the failing test**

```python
# tests/test_cli.py  (append)
def test_create_agent_has_look_tool():
    agent = create_agent()
    assert "look" in set(agent.tools.keys())
```

- [ ] **Step 2: Run test to verify it fails**

Run: `python -m pytest tests/test_cli.py::test_create_agent_has_look_tool -q`
Expected: FAIL with `assert 'look' in {...}` (KeyError-style assertion failure).

- [ ] **Step 3: Write minimal implementation**

In `src/agent_controller/cli.py`, add `LookTool` to the import block from `agent_controller.agent.tools` (insert alphabetically, e.g. after `LongPressTool,`):

```python
    LongPressTool,
    LookTool,
    PressTool,
```

In `create_agent()`'s `tools = [ ... ]` list, add `LookTool(),` (e.g. after `LongPressTool(),`):

```python
        LongPressTool(),
        LookTool(),
        LaunchAppTool(),
```

In `INSTRUCTIONS`, under "其他能力：", add this line (after the `context()` line, before "工作流程："):

```python
- look(question, mode?, region?): 多模态兜底。markup 里找不到目标或需要理解图像内容时调用；mode='locate' 返回可点击坐标 (x,y)，mode='describe' 返回文字描述。region 可选，物理像素 "x,y,w,h" 只看局部。仅在文字 markup 不够用时调用。
```

- [ ] **Step 4: Run test to verify it passes**

Run: `python -m pytest tests/test_cli.py::test_create_agent_has_look_tool -q`
Expected: PASS.

- [ ] **Step 5: Commit**

```bash
git add src/agent_controller/cli.py tests/test_cli.py
git commit -m "feat(vision): register look tool in CLI agent + instructions"
```

---

## Task 7: Expose `look` via MCP host

**Files:**
- Modify: `src/agent_controller/mcp/host.py`

- [ ] **Step 1: Add the import and map entry**

In `src/agent_controller/mcp/host.py`, add `LookTool` to the import block from `agent_controller.agent.tools` (after `LaunchAppTool,`):

```python
    LaunchAppTool,
    LookTool,
    PressTool,
```

Add to `_TOOL_MAP` (after the `"launch_app": LaunchAppTool(),` line):

```python
    "launch_app": LaunchAppTool(),
    "look": LookTool(),
```

- [ ] **Step 2: Verify the host module imports cleanly**

Run: `python -c "import agent_controller.mcp.host as h; assert 'look' in h._TOOL_MAP; print('look registered in host')"`
Expected: prints `look registered in host`.

- [ ] **Step 3: Commit**

```bash
git add src/agent_controller/mcp/host.py
git commit -m "feat(vision): expose look tool via MCP host"
```

---

## Task 8: Docs + final regression

**Files:**
- Modify: `CLAUDE.md`
- Modify: `README.md`
- Modify: `.env.example`

- [ ] **Step 1: Update CLAUDE.md vision bullet**

In `CLAUDE.md`, replace the existing "Vision fallback." bullet with:

```markdown
- **Vision fallback (`look` tool, on-demand).** `VISION_MODEL` / `VISION_API_KEY` / `VISION_BASE_URL` configure a multimodal LLM exposed to the agent as the `look(question, mode?, region?)` tool. `agent/vision.py::VisionModel` wraps `litellm.completion` with a base64 PNG; `describe` returns free text, `locate` asks for normalized `[0,1]` coords and `normalized_to_absolute` maps them back to **physical pixels** (adding the crop offset of an optional `region="x,y,w,h"`), so the returned `候选坐标: (x,y)` is directly clickable via `click("x,y")` (the existing synthetic-coordinate resolve path). Triggered only when the LLM decides markup is insufficient — never auto-fired. Best-effort: empty `vision_model` ⇒ "未配置" notice; any call/parse failure degrades to a string, never an exception.
```

- [ ] **Step 2: Update README.md**

In `README.md`, in the 技术栈 section, add a line after the OCR line:

```markdown
- **多模态兜底**：通过 `VISION_MODEL` 配置的 `look` 工具，markup 不够用时由 LLM 主动调用，可描述图像或定位元素坐标
```

- [ ] **Step 3: Annotate `.env.example` vision block**

In `.env.example`, change the vision comment block to:

```bash
# 可选：多模态 LLM 兜底（look 工具）。配置后 LLM 可在 markup 不够用时调用，
# 描述图像或定位元素坐标。留空 VISION_MODEL 即关闭。
VISION_MODEL=openai/gpt-4o
VISION_API_KEY=
VISION_BASE_URL=
```

- [ ] **Step 4: Run the full non-integration suite**

Run: `python -m pytest -m "not integration" -q`
Expected: PASS — previous 340 + new vision tests (≈350 passed), 0 failed.

- [ ] **Step 5: Commit**

```bash
git add CLAUDE.md README.md .env.example
git commit -m "docs(vision): document look tool fallback flow"
```

---

## Self-Review

**1. Spec coverage:**
- 架构与组件（`agent/vision.py` + `LookTool` + 三处接线）→ Tasks 1–7. ✅
- 工具接口 `look(question, mode, region)` → Task 4 `inputs`. ✅
- 数据流 describe → Task 2/4；locate 归一化反算 + region 偏移 → Tasks 1, 3, 4. ✅
- 错误处理：未配置 → Task 4 test；调用失败吞异常 → Task 4 `except`; locate 解析失败降级 → Task 3 test. ✅
- 开关复用 `VISION_*`、无新字段 → Task 4 reads `settings.vision_*`; no config.py change. ✅
- INSTRUCTIONS 增补 → Task 6. ✅
- 测试（VisionModel / 纯函数 / LookTool / cli 注册）→ Tasks 1–6. ✅
- 轨迹记录 `tool="look"` → Task 4 `_record_step`. ✅

**2. Placeholder scan:** No TBD/TODO; every code step shows full code. ✅

**3. Type consistency:** `normalized_to_absolute(nx, ny, region)` signature identical across Tasks 1/3. `LocateResult(found, x, y, note)` fields consistent Tasks 2/3/4/5. `VisionModel(model, api_key, base_url)` constructor consistent Tasks 2/3/4. `LookTool.forward(question, mode, region)` consistent Tasks 4/5/6. ✅

No gaps found.
