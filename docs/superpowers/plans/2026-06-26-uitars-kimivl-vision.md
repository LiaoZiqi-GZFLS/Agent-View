# UI-TARS Grounding Expert + Kimi-VL `look` Backend Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Add UI-TARS-1.5 as a high-priority vision grounding expert in the Mixture-of-Grounding layer, and document Kimi-VL as a drop-in `look` backend via configuration only.

**Architecture:** A new `UiTarsExpert` (an `is_vision` GroundingExpert) runs only in the router's escalation phase, before the generic `VisionLLMExpert`, returning physical-pixel coordinates parsed from UI-TARS output by a pure-function module. Default-off settings make the net change byte-for-byte identical to today when disabled. Kimi-VL needs no code — it reuses the existing `VISION_*` settings.

**Tech Stack:** Python, pydantic-settings, litellm (OpenAI-compatible transport), PIL, pytest.

**Spec:** `docs/superpowers/specs/2026-06-26-uitars-kimivl-vision-design.md`

---

## Conventions for this plan

- Run all tests from repo root `E:\code\project\Agent-Controller` with the editable install active.
- The grounding layer is best-effort: experts return `None` on any failure and never raise out (the router also wraps them). Preserve this.
- `GroundingCandidate(x, y, confidence, expert, element=None, note="")` — coords are physical pixels; UI-TARS returns `element=None` (routes the click through pyautogui, like `VisionLLMExpert`).

---

## Task 1: Add UI-TARS settings to config

**Files:**
- Modify: `src/agent_controller/config.py:65` (after the `grounding_escalate_to_vision` line)
- Modify: `.env.example` (after line 10, the `VISION_BASE_URL` block)
- Test: `tests/test_grounding_experts.py` (append)

- [ ] **Step 1: Write the failing test**

Append to `tests/test_grounding_experts.py`:

```python
# tests/test_grounding_experts.py  (append)
def test_uitars_settings_defaults():
    from agent_controller.config import settings
    assert settings.grounding_uitars_enabled is False
    assert settings.grounding_uitars_model == ""
    assert settings.grounding_uitars_coord_space == "normalized_1000"
    assert settings.grounding_uitars_confidence == 0.85
    assert settings.grounding_uitars_applicability == 0.2
```

- [ ] **Step 2: Run test to verify it fails**

Run: `pytest tests/test_grounding_experts.py::test_uitars_settings_defaults -v`
Expected: FAIL with `AttributeError: 'Settings' object has no attribute 'grounding_uitars_enabled'`

- [ ] **Step 3: Add the settings**

In `src/agent_controller/config.py`, insert immediately after line 65 (`grounding_escalate_to_vision: bool = True ...`):

```python

    # UI-TARS grounding expert (Phase: local-model vision grounding). Off by
    # default ⇒ applicability 0.0 ⇒ no behavior change. Served behind a local
    # OpenAI-compatible endpoint (vLLM/SGLang). Confidence 0.85 >= the 0.6
    # threshold so a hit short-circuits the generic VisionLLM expert.
    grounding_uitars_enabled: bool = False         # GROUNDING_UITARS_ENABLED
    grounding_uitars_model: str = ""               # served UI-TARS model name
    grounding_uitars_base_url: str = ""            # OpenAI-compatible endpoint
    grounding_uitars_api_key: str = ""
    grounding_uitars_coord_space: str = "normalized_1000"  # normalized_1000 / normalized_1 / absolute
    grounding_uitars_confidence: float = 0.85      # candidate confidence
    grounding_uitars_applicability: float = 0.2    # router try-order weight (> VisionLLM's 0.1)
```

- [ ] **Step 4: Run test to verify it passes**

Run: `pytest tests/test_grounding_experts.py::test_uitars_settings_defaults -v`
Expected: PASS

- [ ] **Step 5: Document settings in `.env.example`**

In `.env.example`, insert after line 10 (the `VISION_BASE_URL=` line):

```bash

# 可选：Kimi-VL 作为 look 工具后端 —— 无需改代码，把上面的 VISION_* 指向
# 本地 Kimi-VL 的 OpenAI 兼容端点即可：
#   VISION_MODEL=openai/<kimi-vl-model>
#   VISION_BASE_URL=http://localhost:8000/v1
#   VISION_API_KEY=<token-or-blank>

# 可选：UI-TARS-1.5 作为视觉 grounding 专家（本地 OpenAI 兼容端点，默认关闭）。
# 开启后在 grounding 升级相位优先于通用 VisionLLM 专家。坐标空间默认 [0,1000] 归一化。
GROUNDING_UITARS_ENABLED=false
GROUNDING_UITARS_MODEL=
GROUNDING_UITARS_BASE_URL=
GROUNDING_UITARS_API_KEY=
GROUNDING_UITARS_COORD_SPACE=normalized_1000
GROUNDING_UITARS_CONFIDENCE=0.85
GROUNDING_UITARS_APPLICABILITY=0.2
```

- [ ] **Step 6: Commit**

```bash
git add src/agent_controller/config.py .env.example tests/test_grounding_experts.py
git commit -m "feat(grounding): add UI-TARS expert settings + Kimi-VL env recipe"
```

---

## Task 2: UI-TARS prompt + coordinate parser (pure functions)

**Files:**
- Create: `src/agent_controller/grounding/uitars.py`
- Test: `tests/test_grounding_uitars.py`

- [ ] **Step 1: Write the failing tests**

Create `tests/test_grounding_uitars.py`:

```python
from agent_controller.grounding.uitars import build_uitars_prompt, parse_uitars_coords


def test_build_prompt_contains_target():
    p = build_uitars_prompt("the blue Submit button")
    assert "the blue Submit button" in p


def test_parse_normalized_1000():
    # 500/1000*1000 = 500, 300/1000*1000 = 300
    assert parse_uitars_coords("(500,300)", (1000, 1000), "normalized_1000") == (500, 300)


def test_parse_normalized_1000_scales_to_image():
    # 500/1000*1920 = 960, 300/1000*1080 = 324
    assert parse_uitars_coords("(500,300)", (1920, 1080), "normalized_1000") == (960, 324)


def test_parse_absolute_passthrough():
    assert parse_uitars_coords("(500,300)", (1920, 1080), "absolute") == (500, 300)


def test_parse_normalized_1():
    assert parse_uitars_coords("(0.5,0.3)", (1000, 1000), "normalized_1") == (500, 300)


def test_autodetect_value_over_1000_is_absolute():
    # Under normalized_1000 but value > 1000 ⇒ treat as pixels.
    assert parse_uitars_coords("(1500,800)", (1920, 1080), "normalized_1000") == (1500, 800)


def test_autodetect_small_values_are_normalized_1():
    # Under normalized_1000 but both <= 1.0 ⇒ treat as [0,1] normalized.
    assert parse_uitars_coords("(0.5,0.3)", (1000, 1000), "normalized_1000") == (500, 300)


def test_parse_action_wrapper_format():
    raw = "Action: click(start_box='(500,300)')"
    assert parse_uitars_coords(raw, (1000, 1000), "normalized_1000") == (500, 300)


def test_parse_box_token_format():
    raw = "<|box_start|>(500,300)<|box_end|>"
    assert parse_uitars_coords(raw, (1000, 1000), "normalized_1000") == (500, 300)


def test_parse_json_format():
    raw = '{"x": 500, "y": 300}'
    assert parse_uitars_coords(raw, (1000, 1000), "normalized_1000") == (500, 300)


def test_parse_unparseable_returns_none():
    assert parse_uitars_coords("I cannot find it", (1000, 1000), "normalized_1000") is None


def test_parse_empty_returns_none():
    assert parse_uitars_coords("", (1000, 1000), "normalized_1000") is None
```

- [ ] **Step 2: Run tests to verify they fail**

Run: `pytest tests/test_grounding_uitars.py -v`
Expected: FAIL with `ModuleNotFoundError: No module named 'agent_controller.grounding.uitars'`

- [ ] **Step 3: Implement the module**

Create `src/agent_controller/grounding/uitars.py`:

```python
"""UI-TARS grounding helpers: prompt builder + coordinate parser.

Pure functions, no model dependency, so they unit-test without any inference.
UI-TARS variants emit coordinates in different spaces (normalized [0,1000],
normalized [0,1], or absolute pixels); ``parse_uitars_coords`` maps any of them
to absolute physical pixels, with a defensive auto-detect that guards against a
served model whose space differs from the configured one.
"""
from __future__ import annotations

import json
import re
from typing import Optional, Tuple

# Matches signed integers and decimals; the first two are taken as (x, y).
_NUM_RE = re.compile(r"-?\d+(?:\.\d+)?")


def build_uitars_prompt(target: str) -> str:
    """Instruction asking UI-TARS to output the center coordinate of ``target``."""
    return (
        "You are a GUI visual grounding model. Locate the single UI element "
        "described below in the screenshot and output ONLY the click coordinate "
        "of its center.\n"
        f"Target: {target}\n"
        "Answer with the coordinate as (x,y) and nothing else."
    )


def _extract_pair(raw: str) -> Optional[Tuple[float, float]]:
    """First (x, y) numeric pair from a UI-TARS reply, tolerant of formats."""
    if not raw:
        return None
    # JSON object {"x": .., "y": ..}
    try:
        data = json.loads(raw.strip())
        if isinstance(data, dict) and "x" in data and "y" in data:
            return float(data["x"]), float(data["y"])
    except Exception:  # noqa: BLE001 - not JSON; fall through to regex
        pass
    # First two numbers anywhere — covers (x,y), click(start_box='(x,y)'),
    # <|box_start|>(x,y)<|box_end|>, "x y", etc.
    nums = _NUM_RE.findall(raw)
    if len(nums) >= 2:
        return float(nums[0]), float(nums[1])
    return None


def parse_uitars_coords(
    raw: str, image_size: Tuple[int, int], coord_space: str = "normalized_1000"
) -> Optional[Tuple[int, int]]:
    """Parse ``raw`` into absolute physical-pixel ``(x, y)``, or None.

    ``image_size`` is ``(W, H)`` of the screenshot sent to the model.
    """
    pair = _extract_pair(raw)
    if pair is None:
        return None
    x, y = pair
    w, h = image_size

    space = coord_space
    # Defensive auto-detect only when the caller expected normalized_1000.
    if space == "normalized_1000":
        if x > 1000 or y > 1000:
            space = "absolute"
        elif x <= 1.0 and y <= 1.0:
            space = "normalized_1"

    if space == "normalized_1000":
        return round(x / 1000 * w), round(y / 1000 * h)
    if space == "normalized_1":
        return round(x * w), round(y * h)
    # absolute (or anything unrecognized) → treat as pixels.
    return round(x), round(y)
```

- [ ] **Step 4: Run tests to verify they pass**

Run: `pytest tests/test_grounding_uitars.py -v`
Expected: PASS (12 passed)

- [ ] **Step 5: Commit**

```bash
git add src/agent_controller/grounding/uitars.py tests/test_grounding_uitars.py
git commit -m "feat(grounding): UI-TARS prompt builder + coordinate parser"
```

---

## Task 3: Expose `VisionModel.complete` as a public method

**Files:**
- Modify: `src/agent_controller/agent/vision.py:60-79` (the `_complete` method)
- Test: `tests/test_vision.py` (append)

- [ ] **Step 1: Write the failing test**

Append to `tests/test_vision.py`:

```python
def test_complete_is_public_and_delegates():
    img = Image.new("RGB", (10, 10), color="white")
    vm = VisionModel(model="openai/gpt-4o", api_key="k")
    with patch("agent_controller.agent.vision.litellm.completion") as mock_c:
        mock_c.return_value = _fake_completion_returning("hello there")
        out = vm.complete(img, "describe this")
    assert out == "hello there"
    # The public method must still attach the image as a data URI.
    _, kwargs = mock_c.call_args
    content = kwargs["messages"][0]["content"]
    image_parts = [p for p in content if p.get("type") == "image_url"]
    assert image_parts and image_parts[0]["image_url"]["url"].startswith("data:image/png;base64,")
```

- [ ] **Step 2: Run test to verify it fails**

Run: `pytest tests/test_vision.py::test_complete_is_public_and_delegates -v`
Expected: FAIL with `AttributeError: 'VisionModel' object has no attribute 'complete'`

- [ ] **Step 3: Rename `_complete` body to public `complete`, keep alias**

In `src/agent_controller/agent/vision.py`, replace the `_complete` method (currently lines 60-79) with:

```python
    def complete(self, image: Image.Image, prompt: str) -> str:
        """Send ``image`` + ``prompt`` to the multimodal model, return its text.

        Public so other callers (e.g. the UI-TARS grounding expert) can reuse the
        image-encode + litellm transport with their own prompt, without going
        through ``describe`` / ``locate``.
        """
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
        choice = resp.choices[0] if resp.choices else None
        message = getattr(choice, "message", None) if choice else None
        content = getattr(message, "content", None) if message else None
        return (content or "").strip()

    def _complete(self, image: Image.Image, prompt: str) -> str:
        """Back-compat alias for the now-public ``complete``."""
        return self.complete(image, prompt)
```

- [ ] **Step 4: Run tests to verify they pass**

Run: `pytest tests/test_vision.py -v`
Expected: PASS (all existing vision tests still pass; `describe`/`locate` call `self._complete` which now delegates to `complete`)

- [ ] **Step 5: Commit**

```bash
git add src/agent_controller/agent/vision.py tests/test_vision.py
git commit -m "refactor(vision): expose public VisionModel.complete (alias _complete)"
```

---

## Task 4: Implement `UiTarsExpert` and wire into `default_experts`

**Files:**
- Modify: `src/agent_controller/grounding/experts.py` (append the class; edit `default_experts`)
- Test: `tests/test_grounding_experts.py` (append)

- [ ] **Step 1: Write the failing tests**

Append to `tests/test_grounding_experts.py`:

```python
# tests/test_grounding_experts.py  (append)
from agent_controller.grounding.experts import (
    UiTarsExpert,
    default_experts,
    VisionLLMExpert as _VisionLLMExpert,
)


class _FakeUiTarsVision:
    def __init__(self, raw):
        self._raw = raw
        self.calls = []

    def complete(self, image, prompt):
        self.calls.append(prompt)
        return self._raw


class _ImgSized:
    def __init__(self, size):
        self.size = size


def test_uitars_is_vision_flag():
    assert UiTarsExpert(enabled=True, model_name="ui-tars").is_vision is True


def test_uitars_inapplicable_when_disabled():
    q = _query("提交按钮", [])
    exp = UiTarsExpert(enabled=False, model_name="ui-tars")
    assert exp.applicability(q) == 0.0


def test_uitars_inapplicable_without_model():
    q = _query("提交按钮", [])
    exp = UiTarsExpert(enabled=True, model_name="")
    assert exp.applicability(q) == 0.0


def test_uitars_applicable_when_enabled_with_model():
    q = _query("提交按钮", [])
    exp = UiTarsExpert(enabled=True, model_name="ui-tars", applicability=0.2)
    assert exp.applicability(q) == 0.2


def test_uitars_grounds_with_mapped_coords():
    fake = _FakeUiTarsVision("(500,300)")
    q = GroundingQuery(
        target="提交按钮", representation=_rep([]), image=_ImgSized((1000, 1000))
    )
    exp = UiTarsExpert(
        enabled=True,
        model_name="ui-tars",
        coord_space="normalized_1000",
        confidence=0.85,
        applicability=0.2,
        vision_factory=lambda: fake,
    )
    cand = exp.ground(q)
    assert (cand.x, cand.y) == (500, 300)
    assert cand.confidence == 0.85
    assert cand.expert == "uitars"
    assert cand.element is None
    assert fake.calls  # the model was actually invoked


def test_uitars_returns_none_without_image():
    q = GroundingQuery(target="x", representation=_rep([]), image=None)
    exp = UiTarsExpert(
        enabled=True, model_name="ui-tars",
        vision_factory=lambda: _FakeUiTarsVision("(1,1)"),
    )
    assert exp.ground(q) is None


def test_uitars_returns_none_on_unparseable_reply():
    fake = _FakeUiTarsVision("I cannot locate it")
    q = GroundingQuery(target="x", representation=_rep([]), image=_ImgSized((100, 100)))
    exp = UiTarsExpert(
        enabled=True, model_name="ui-tars", vision_factory=lambda: fake
    )
    assert exp.ground(q) is None


def test_uitars_swallows_vision_error():
    class _Boom:
        def complete(self, image, prompt):
            raise RuntimeError("endpoint down")

    q = GroundingQuery(target="x", representation=_rep([]), image=_ImgSized((100, 100)))
    exp = UiTarsExpert(
        enabled=True, model_name="ui-tars", vision_factory=lambda: _Boom()
    )
    assert exp.ground(q) is None


def test_default_experts_orders_uitars_before_vision_llm():
    types = [type(e) for e in default_experts()]
    assert UiTarsExpert in types and _VisionLLMExpert in types
    assert types.index(UiTarsExpert) < types.index(_VisionLLMExpert)
```

- [ ] **Step 2: Run tests to verify they fail**

Run: `pytest tests/test_grounding_experts.py -k uitars -v`
Expected: FAIL with `ImportError: cannot import name 'UiTarsExpert'`

- [ ] **Step 3: Implement `UiTarsExpert` and update `default_experts`**

In `src/agent_controller/grounding/experts.py`, append the class **before** the existing `default_experts` function (the `settings` import already exists at line 264, and `logger` at line 14):

```python
# src/agent_controller/grounding/experts.py  (append, before default_experts)
from agent_controller.grounding.uitars import build_uitars_prompt, parse_uitars_coords


class UiTarsExpert(GroundingExpert):
    """UI-TARS grounding via a local OpenAI-compatible endpoint.

    Escalation-phase only (``is_vision``). Default-off: when
    ``grounding_uitars_enabled`` is False or no model is configured,
    ``applicability`` is 0.0 and the expert never runs — today's behavior.
    """

    name = "uitars"
    is_vision = True

    def __init__(
        self,
        model_name=None,
        base_url=None,
        api_key=None,
        coord_space=None,
        confidence=None,
        applicability=None,
        enabled=None,
        vision_factory=None,
    ):
        self._model_name = (
            settings.grounding_uitars_model if model_name is None else model_name
        )
        self._base_url = (
            settings.grounding_uitars_base_url if base_url is None else base_url
        )
        self._api_key = (
            settings.grounding_uitars_api_key if api_key is None else api_key
        )
        self._coord_space = (
            settings.grounding_uitars_coord_space if coord_space is None else coord_space
        )
        self._confidence = (
            settings.grounding_uitars_confidence if confidence is None else confidence
        )
        self._applicability = (
            settings.grounding_uitars_applicability
            if applicability is None
            else applicability
        )
        self._enabled = (
            settings.grounding_uitars_enabled if enabled is None else enabled
        )
        self._vision_factory = vision_factory

    def applicability(self, query: GroundingQuery) -> float:
        if not query.target.strip() or not self._enabled or not self._model_name:
            return 0.0
        return self._applicability

    def _vision(self):
        if self._vision_factory is not None:
            return self._vision_factory()
        from agent_controller.agent.vision import VisionModel

        return VisionModel(
            model=self._model_name, api_key=self._api_key, base_url=self._base_url
        )

    def ground(self, query: GroundingQuery) -> Optional[GroundingCandidate]:
        if query.image is None:
            return None
        try:
            prompt = build_uitars_prompt(query.target)
            raw = self._vision().complete(query.image, prompt)
            coords = parse_uitars_coords(raw, query.image.size, self._coord_space)
        except Exception:  # noqa: BLE001 - UI-TARS grounding is best-effort
            logger.debug("UiTarsExpert failed", exc_info=True)
            return None
        if coords is None:
            return None
        return GroundingCandidate(coords[0], coords[1], self._confidence, self.name)
```

Then update `default_experts` to insert `UiTarsExpert()` before `VisionLLMExpert()`:

```python
def default_experts() -> List[GroundingExpert]:
    """The experts, constructed cheaply (no model load until ground())."""
    return [
        ExplicitReferenceExpert(),
        TextExpert(),
        UIAExpert(),
        VisionDetectorExpert(),
        PlaywrightDomExpert(),
        UiTarsExpert(),
        VisionLLMExpert(),
    ]
```

- [ ] **Step 4: Run tests to verify they pass**

Run: `pytest tests/test_grounding_experts.py -v`
Expected: PASS (all existing + new uitars tests)

- [ ] **Step 5: Commit**

```bash
git add src/agent_controller/grounding/experts.py tests/test_grounding_experts.py
git commit -m "feat(grounding): UiTarsExpert wired into default_experts before VisionLLM"
```

---

## Task 5: Router escalation test — UI-TARS short-circuits before VisionLLM

**Files:**
- Test: `tests/test_grounding_router.py` (append)

- [ ] **Step 1: Write the failing test**

Append to `tests/test_grounding_router.py`:

```python
def test_uitars_short_circuits_before_vision_llm():
    # Both are vision experts; UI-TARS has higher applicability (tried first) and
    # returns 0.85 >= threshold, so the generic VisionLLM expert is never run.
    uitars = _StubExpert("uitars", 0.2, _cand(0.85, "uitars"), is_vision=True)
    vision_llm = _StubExpert("vision", 0.1, _cand(0.7, "vision"), is_vision=True)
    r = GroundingRouter(experts=[vision_llm, uitars], threshold=0.6, escalate=True)
    out = r.resolve(_q())
    assert out.escalated is True
    assert out.candidate.expert == "uitars"
    assert vision_llm.grounded is False


def test_vision_llm_fallback_when_uitars_misses():
    # UI-TARS returns None (parse miss / endpoint error) ⇒ VisionLLM provides
    # the candidate.
    uitars = _StubExpert("uitars", 0.2, None, is_vision=True)
    vision_llm = _StubExpert("vision", 0.1, _cand(0.7, "vision"), is_vision=True)
    r = GroundingRouter(experts=[uitars, vision_llm], threshold=0.6, escalate=True)
    out = r.resolve(_q())
    assert out.candidate.expert == "vision"
    assert uitars.grounded is True
```

- [ ] **Step 2: Run tests to verify they pass immediately**

Run: `pytest tests/test_grounding_router.py -k uitars_short_circuits -v` and `pytest tests/test_grounding_router.py -k fallback_when_uitars -v`
Expected: PASS — these assert the *existing* router policy (applicability ordering + threshold short-circuit + arbitration) with the UI-TARS confidence/applicability values, locking the integration contract in place. (No router code change is needed; if either fails, the router behavior diverged from the spec and must be investigated.)

- [ ] **Step 3: Commit**

```bash
git add tests/test_grounding_router.py
git commit -m "test(grounding): lock UI-TARS escalation ordering and fallback"
```

---

## Task 6: Documentation — README + CLAUDE.md

**Files:**
- Modify: `README.md`
- Modify: `CLAUDE.md`

- [ ] **Step 1: Update README**

In `README.md`, find the Vision-fallback / `look` description section (search for `look` or `VISION_MODEL`). Add the following paragraph immediately after the existing vision-fallback description:

```markdown
**本地视觉增强（可选）：**

- **Kimi-VL 作为 `look` 后端** —— 无需改代码。把 `VISION_MODEL` / `VISION_BASE_URL` /
  `VISION_API_KEY` 指向本地 Kimi-VL 的 OpenAI 兼容端点（vLLM/SGLang），`look` 工具
  与通用视觉 grounding 即自动改用 Kimi-VL：
  ```
  VISION_MODEL=openai/<kimi-vl-model>
  VISION_BASE_URL=http://localhost:8000/v1
  ```
- **UI-TARS-1.5 作为 grounding 专家** —— `GROUNDING_UITARS_ENABLED=true` 并配置
  `GROUNDING_UITARS_MODEL` / `GROUNDING_UITARS_BASE_URL` 后，"自然语言目标 → 坐标"
  的视觉 grounding 在升级相位优先走 UI-TARS（置信度高于通用 VisionLLM）。坐标空间默认
  `[0,1000]` 归一化，可用 `GROUNDING_UITARS_COORD_SPACE` 切换。默认关闭。
```

- [ ] **Step 2: Update CLAUDE.md**

In `CLAUDE.md`, find the Mixture-of-Grounding bullet (search for `Mixture-of-Grounding（Phase 2`). Append the following sentence to the end of that bullet, before the closing `（Phase 3–4...）` parenthetical:

```markdown
 新增 `UiTarsExpert`（`grounding/uitars.py` 提供纯函数 `build_uitars_prompt`/`parse_uitars_coords`，`experts.py` 提供 expert）：本地 UI-TARS-1.5 经 OpenAI 兼容端点做"目标→坐标"视觉 grounding，`is_vision=True` 只在升级相位跑，applicability `0.2`（> 通用 VisionLLM 的 `0.1`，先被试）、置信度 `0.85`（≥ 阈值 `0.6` 即短路，通用 VisionLLM 作进一步兜底）。坐标解析支持 `normalized_1000`/`normalized_1`/`absolute` 三种空间并带越界自检（值 > 1000 判为绝对像素、≤ 1.0 判为 [0,1] 归一化），输出物理像素、`element=None`（走 pyautogui）。复用 `VisionModel.complete`（`_complete` 的公开别名）做图像编码+传输。全部受 `grounding_uitars_*` 开关控制，默认 `GROUNDING_UITARS_ENABLED=false` ⇒ applicability `0.0` ⇒ 行为不变。Kimi-VL 作 `look` 后端为纯配置（指向本地 OpenAI 兼容端点的 `VISION_*`），无代码改动。
```

- [ ] **Step 3: Commit**

```bash
git add README.md CLAUDE.md
git commit -m "docs: UI-TARS grounding expert + Kimi-VL look backend"
```

---

## Task 7: Full-suite regression check

**Files:** none (verification only)

- [ ] **Step 1: Run the focused suites**

Run: `pytest tests/test_grounding_uitars.py tests/test_grounding_experts.py tests/test_grounding_router.py tests/test_vision.py -q`
Expected: PASS, no failures.

- [ ] **Step 2: Run the full non-integration suite**

Run: `pytest -m "not integration" -q`
Expected: PASS with the same baseline count as before plus the new tests (no regressions).

- [ ] **Step 3: Verify the off-switch invariant manually**

Confirm via code inspection that with `grounding_uitars_enabled=False` (the default), `UiTarsExpert.applicability` returns `0.0`, so the router filters it out in `resolve()` (`scored = [(a, e) ... if a > 0.0]`). No commit needed — this is a reasoning check that the net change is inert by default.

---

## Self-review notes (for the implementer)

- **Spec coverage:** Task 1 = settings + Kimi-VL env recipe; Task 2 = `uitars.py` prompt+parser incl. auto-detect; Task 3 = `VisionModel.complete`; Task 4 = `UiTarsExpert` + `default_experts` ordering; Task 5 = router escalation/fallback contract; Task 6 = README + CLAUDE.md; Task 7 = regression + invariant. Kimi-VL (config-only) is covered by Task 1 `.env.example` + Task 6 README.
- **Type consistency:** `UiTarsExpert.__init__` kwargs (`model_name/base_url/api_key/coord_space/confidence/applicability/enabled/vision_factory`) are used identically in Task 4 tests and implementation. `parse_uitars_coords(raw, image_size, coord_space)` and `build_uitars_prompt(target)` signatures match between Task 2 and Task 4. `GroundingCandidate(x, y, confidence, expert)` matches `models.py`.
- **Settings names** (`grounding_uitars_*`) are identical across Task 1, Task 4, and the spec.
