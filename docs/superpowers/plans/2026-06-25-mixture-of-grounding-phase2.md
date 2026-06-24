# Mixture-of-Grounding (Phase 2) Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Decouple *what to act on* (a semantic target) from *where it is* (physical-pixel coordinates) by adding a `grounding/` package whose router dispatches a reference to the best of six grounding experts, then route the existing action tools and a new `ground()` tool through it.

**Architecture:** A new standalone `grounding/` package parallel to `planning/`/`memory/`/`recovery/`. `models.py` holds the data records; `experts.py` holds a `GroundingExpert` base plus six concrete experts (Explicit, Text, UIA, VisionDetector, PlaywrightDom, VisionLLM); `router.py` holds the hybrid `GroundingRouter` (heuristic-first, escalate-to-vision) and a thin `ground_target()` seam. The existing `ScreenRepresentation.resolve()` / `ElementRegistry.get_by_text()` stay intact and *back* the Explicit + Text experts — no logic duplication. Every layer is best-effort and gated: `ground_target()` falls back to `resolve()` on disable or any error, so the worst case is exactly today's behavior.

**Tech Stack:** Python 3.13, dataclasses, pydantic-settings, smolagents `Tool`, litellm (for the Vision LLM expert via the existing `VisionModel`), pytest.

**Reference spec:** `docs/superpowers/specs/2026-06-25-mixture-of-grounding-phase2-design.md`

---

## File Structure

**Create:**
- `src/agent_controller/grounding/__init__.py` — package exports.
- `src/agent_controller/grounding/models.py` — `GroundingQuery`, `GroundingCandidate`, `GroundingResult`.
- `src/agent_controller/grounding/experts.py` — `GroundingExpert` base + 6 experts + `default_experts()`.
- `src/agent_controller/grounding/router.py` — `GroundingRouter`, `get_router()`, `ground_target()`.
- `tests/test_grounding_models.py`
- `tests/test_grounding_experts.py`
- `tests/test_grounding_router.py`
- `tests/test_grounding_integration.py`

**Modify:**
- `src/agent_controller/config.py` — add 3 `grounding_*` fields.
- `src/agent_controller/agent/tools.py` — wire `ClickTool`/`TypeTool`/`DragTool`/`ScrollTool`/`LongPressTool`/`_resolve_center` through `ground_target`; add `GroundTool`.
- `src/agent_controller/cli.py` — import + register `GroundTool`.
- `tests/test_agent_tools.py` — extend for `GroundTool` + the new seam.
- `.env.example`, `README.md`, `CLAUDE.md` — docs.

**Branch:** Work happens on `feature/mixture-of-grounding-phase2` (already created off `main`).

---

## Key shared contracts (defined once, referenced by every task)

`UIElement` (`agent_controller.perception.detector`): dataclass with `type: str`, `bbox: (left, top, width, height)`, `confidence: float`, `text: str = ""`, `state: str = ""`.

`MarkedElement` (`agent_controller.representation.registry`): `.element_id: str`, `.element: UIElement`.

`ScreenRepresentation` (`agent_controller.representation.formatter`): `.window`, `.registry` (an `ElementRegistry`), `.marked: List[MarkedElement]`, `.resolve(ref) -> Optional[MarkedElement]`. `ElementRegistry` exposes `.get_by_id(id)`, `.get_by_text(text)` (exact-first, then substring), and `._elements` (dict id→MarkedElement).

**UIA marker convention:** UIA-injected controls carry `confidence == 0.99` (CLAUDE.md: "UIA elements use confidence 0.99 so they win dedup ties"). Experts use `confidence >= 0.99` to recognize a UIA-injected element in the representation.

**Center convention:** physical-pixel center is `(left + width // 2, top + height // 2)`.

---

## Task 1: Data model (`grounding/models.py`)

**Files:**
- Create: `src/agent_controller/grounding/__init__.py`
- Create: `src/agent_controller/grounding/models.py`
- Test: `tests/test_grounding_models.py`

- [ ] **Step 1: Write the failing test**

```python
# tests/test_grounding_models.py
from agent_controller.grounding.models import (
    GroundingQuery,
    GroundingCandidate,
    GroundingResult,
)


def test_query_defaults():
    q = GroundingQuery(target="btn_1", representation=object())
    assert q.target == "btn_1"
    assert q.window is None
    assert q.image is None


def test_candidate_fields_and_defaults():
    c = GroundingCandidate(x=10, y=20, confidence=0.9, expert="text")
    assert (c.x, c.y) == (10, 20)
    assert c.confidence == 0.9
    assert c.expert == "text"
    assert c.element is None
    assert c.note == ""


def test_result_defaults():
    r = GroundingResult(candidate=None)
    assert r.candidate is None
    assert r.tried == []
    assert r.escalated is False
```

- [ ] **Step 2: Run test to verify it fails**

Run: `pytest tests/test_grounding_models.py -q`
Expected: FAIL with `ModuleNotFoundError: No module named 'agent_controller.grounding'`.

- [ ] **Step 3: Write minimal implementation**

```python
# src/agent_controller/grounding/__init__.py
"""Mixture-of-Grounding: resolve a semantic target reference to physical-pixel
coordinates through a router that dispatches to specialized grounding experts.

Best-effort and gated (``grounding_enabled``): ``ground_target`` falls back to
``ScreenRepresentation.resolve()`` on disable or any error.
"""
from agent_controller.grounding.models import (
    GroundingQuery,
    GroundingCandidate,
    GroundingResult,
)
from agent_controller.grounding.router import GroundingRouter, get_router, ground_target

__all__ = [
    "GroundingQuery",
    "GroundingCandidate",
    "GroundingResult",
    "GroundingRouter",
    "get_router",
    "ground_target",
]
```

```python
# src/agent_controller/grounding/models.py
"""Data records passed between the router and the grounding experts."""
from dataclasses import dataclass, field
from typing import List, Optional, TYPE_CHECKING

if TYPE_CHECKING:  # avoid import cycles at runtime; these are type hints only
    from PIL import Image
    from agent_controller.perception.detector import UIElement
    from agent_controller.perception.window import WindowInfo
    from agent_controller.representation.formatter import ScreenRepresentation


@dataclass
class GroundingQuery:
    """A request to ground one target reference against the current screen."""

    target: str
    representation: "ScreenRepresentation"
    window: Optional["WindowInfo"] = None
    image: Optional["Image.Image"] = None  # lazy; only materialized for vision experts


@dataclass
class GroundingCandidate:
    """A located point produced by one expert. Coords are PHYSICAL-pixel center."""

    x: int
    y: int
    confidence: float
    expert: str
    element: Optional["UIElement"] = None  # threaded through for the UIA action channel
    note: str = ""


@dataclass
class GroundingResult:
    """The router's verdict: the chosen candidate (or None) plus telemetry."""

    candidate: Optional[GroundingCandidate]
    tried: List[str] = field(default_factory=list)
    escalated: bool = False
```

> Note: `__init__.py` imports from `router.py`, which does not exist until Task 7. To keep Task 1 runnable in isolation, temporarily comment out the `from ...router import...` line and the corresponding `__all__` entries, OR implement Tasks 1–7 before running the package-level import. The per-task tests in Tasks 1–6 import submodules directly (`agent_controller.grounding.models` / `.experts`), so they pass without `router.py`. Uncomment the router import as the final step of Task 7.

- [ ] **Step 4: Run test to verify it passes**

Run: `pytest tests/test_grounding_models.py -q`
Expected: PASS (3 passed). If you see an ImportError from `__init__.py` pulling in `router`, confirm you commented out that import per the note above.

- [ ] **Step 5: Commit**

```bash
git add src/agent_controller/grounding/__init__.py src/agent_controller/grounding/models.py tests/test_grounding_models.py
git commit -m "feat(grounding): add GroundingQuery/Candidate/Result data model

Co-Authored-By: Claude Opus 4.8 <noreply@anthropic.com>"
```

---

## Task 2: Expert base + ExplicitReferenceExpert + TextExpert (`grounding/experts.py`)

**Files:**
- Create: `src/agent_controller/grounding/experts.py`
- Test: `tests/test_grounding_experts.py`

These two experts wrap today's `resolve()` branches (ID/coord → Explicit; text → Text) and attach a confidence — no logic duplication.

- [ ] **Step 1: Write the failing test**

```python
# tests/test_grounding_experts.py
from agent_controller.grounding.experts import (
    ExplicitReferenceExpert,
    TextExpert,
)
from agent_controller.grounding.models import GroundingQuery
from agent_controller.perception.detector import UIElement
from agent_controller.representation.formatter import ScreenRepresentation


def _rep(elements):
    return ScreenRepresentation(elements)


def _query(target, elements):
    rep = _rep(elements)
    return GroundingQuery(target=target, representation=rep)


def test_explicit_grounds_by_id():
    el = UIElement(type="button", bbox=(100, 200, 40, 20), confidence=0.95, text="OK")
    q = _query("btn_1", [el])
    exp = ExplicitReferenceExpert()
    assert exp.applicability(q) == 1.0
    cand = exp.ground(q)
    assert (cand.x, cand.y) == (120, 210)  # center
    assert cand.confidence == 1.0
    assert cand.element is el


def test_explicit_grounds_by_coordinate():
    q = _query("300,400", [])
    exp = ExplicitReferenceExpert()
    assert exp.applicability(q) == 1.0
    cand = exp.ground(q)
    assert (cand.x, cand.y) == (300, 400)
    assert cand.confidence == 1.0


def test_explicit_skips_plain_text():
    q = _query("提交", [])
    assert ExplicitReferenceExpert().applicability(q) == 0.0


def test_text_exact_match_high_confidence():
    el = UIElement(type="button", bbox=(0, 0, 10, 10), confidence=0.9, text="提交")
    q = _query("提交", [el])
    exp = TextExpert()
    assert exp.applicability(q) > 0.0
    cand = exp.ground(q)
    assert cand.confidence == 0.9
    assert cand.element is el


def test_text_substring_match_lower_confidence():
    el = UIElement(type="button", bbox=(0, 0, 10, 10), confidence=0.9, text="提交订单")
    q = _query("提交", [el])
    cand = TextExpert().ground(q)
    assert cand.confidence == 0.6


def test_text_no_match_returns_none():
    q = _query("不存在", [UIElement(type="button", bbox=(0, 0, 10, 10), confidence=0.9, text="OK")])
    assert TextExpert().ground(q) is None


def test_text_skips_id_and_coord_targets():
    exp = TextExpert()
    assert exp.applicability(_query("btn_1", [])) == 0.0
    assert exp.applicability(_query("12,34", [])) == 0.0
```

- [ ] **Step 2: Run test to verify it fails**

Run: `pytest tests/test_grounding_experts.py -q`
Expected: FAIL with `ImportError: cannot import name 'ExplicitReferenceExpert'`.

- [ ] **Step 3: Write minimal implementation**

```python
# src/agent_controller/grounding/experts.py
"""Grounding experts. Each maps a target reference to a physical-pixel center.

Contract: ``applicability(query) -> float`` (0.0 = skip, higher = try earlier;
cheap, no side effects) and ``ground(query) -> Optional[GroundingCandidate]``
(best-effort; returns None on miss; never raises — the router also wraps it).
"""
import logging
import platform
import re
from typing import List, Optional

from agent_controller.grounding.models import GroundingCandidate, GroundingQuery

logger = logging.getLogger(__name__)

# An element ID looks like "btn_1" / "input_12"; a coord looks like "300,400".
_ID_PATTERN = re.compile(r"^\w+_\d+$")
_COORD_PATTERN = re.compile(r"^\s*(-?\d+)\s*,\s*(-?\d+)\s*$")


def _center(bbox) -> tuple:
    x, y, w, h = bbox
    return (x + w // 2, y + h // 2)


class GroundingExpert:
    """Base contract. Subclasses set ``name`` and override the two methods."""

    name: str = "base"
    is_vision: bool = False  # router runs vision experts only in the escalation phase

    def applicability(self, query: GroundingQuery) -> float:
        return 0.0

    def ground(self, query: GroundingQuery) -> Optional[GroundingCandidate]:
        return None


class ExplicitReferenceExpert(GroundingExpert):
    """Wraps resolve()'s ID + coordinate branches (confidence 1.0)."""

    name = "explicit"

    def applicability(self, query: GroundingQuery) -> float:
        t = query.target.strip()
        if _ID_PATTERN.match(t) or _COORD_PATTERN.match(t):
            return 1.0
        return 0.0

    def ground(self, query: GroundingQuery) -> Optional[GroundingCandidate]:
        t = query.target.strip()
        rep = query.representation
        by_id = rep.registry.get_by_id(t)
        if by_id is not None:
            cx, cy = _center(by_id.element.bbox)
            return GroundingCandidate(cx, cy, 1.0, self.name, element=by_id.element)
        m = _COORD_PATTERN.match(t)
        if m:
            x, y = int(m.group(1)), int(m.group(2))
            # Synthetic element mirrors resolve()'s coordinate branch.
            from agent_controller.perception.detector import UIElement

            el = UIElement(type="coordinate", bbox=(x, y, 0, 0), confidence=1.0)
            return GroundingCandidate(x, y, 1.0, self.name, element=el)
        return None


class TextExpert(GroundingExpert):
    """Wraps registry.get_by_text() (exact 0.9 / substring 0.6)."""

    name = "text"

    def applicability(self, query: GroundingQuery) -> float:
        t = query.target.strip()
        if not t or _ID_PATTERN.match(t) or _COORD_PATTERN.match(t):
            return 0.0
        return 0.8

    def ground(self, query: GroundingQuery) -> Optional[GroundingCandidate]:
        t = query.target.strip()
        matches = query.representation.registry.get_by_text(t)
        if not matches:
            return None
        el = matches[0].element
        exact = el.text.lower().strip() == t.lower()
        conf = 0.9 if exact else 0.6
        cx, cy = _center(el.bbox)
        return GroundingCandidate(cx, cy, conf, self.name, element=el)
```

- [ ] **Step 4: Run test to verify it passes**

Run: `pytest tests/test_grounding_experts.py -q`
Expected: PASS (7 passed).

- [ ] **Step 5: Commit**

```bash
git add src/agent_controller/grounding/experts.py tests/test_grounding_experts.py
git commit -m "feat(grounding): add expert base + Explicit and Text experts

Co-Authored-By: Claude Opus 4.8 <noreply@anthropic.com>"
```

---

## Task 3: UIAExpert (`grounding/experts.py`)

**Files:**
- Modify: `src/agent_controller/grounding/experts.py`
- Test: `tests/test_grounding_experts.py`

Reads UIA-injected controls already in the representation (`confidence >= 0.99`) by text label. Windows-only; `applicability == 0.0` off-Windows. Injectable `is_windows` for tests.

- [ ] **Step 1: Write the failing test (append)**

```python
# tests/test_grounding_experts.py  (append)
from agent_controller.grounding.experts import UIAExpert


def _uia_el(text, bbox=(0, 0, 20, 20)):
    # UIA-injected controls carry confidence 0.99.
    return UIElement(type="window_button", bbox=bbox, confidence=0.99, text=text)


def test_uia_disabled_off_windows():
    q = _query("Close", [_uia_el("Close")])
    assert UIAExpert(is_windows=False).applicability(q) == 0.0


def test_uia_exact_match_high_confidence():
    el = _uia_el("Close", bbox=(500, 0, 40, 30))
    q = _query("Close", [el])
    exp = UIAExpert(is_windows=True)
    assert exp.applicability(q) > 0.0
    cand = exp.ground(q)
    assert cand.confidence == 0.95
    assert (cand.x, cand.y) == (520, 15)
    assert cand.element is el


def test_uia_partial_match_lower_confidence():
    el = _uia_el("Minimize Window")
    q = _query("Minimize", [el])
    cand = UIAExpert(is_windows=True).ground(q)
    assert cand.confidence == 0.7


def test_uia_ignores_non_uia_elements():
    # A normal detector element (confidence < 0.99) is not a UIA control.
    el = UIElement(type="button", bbox=(0, 0, 10, 10), confidence=0.9, text="Close")
    q = _query("Close", [el])
    assert UIAExpert(is_windows=True).ground(q) is None
```

- [ ] **Step 2: Run test to verify it fails**

Run: `pytest tests/test_grounding_experts.py -q`
Expected: FAIL with `ImportError: cannot import name 'UIAExpert'`.

- [ ] **Step 3: Write minimal implementation (append to experts.py)**

```python
# src/agent_controller/grounding/experts.py  (append)
class UIAExpert(GroundingExpert):
    """Matches UIA-injected controls already in the representation by label.

    Cheap: reads ``rep.marked`` (controls injected by uia_controls.py during
    perception), it does not re-walk the live tree. Windows-only.
    """

    name = "uia"

    def __init__(self, is_windows: Optional[bool] = None):
        self._is_windows = (
            platform.system() == "Windows" if is_windows is None else is_windows
        )

    def _uia_marked(self, query: GroundingQuery) -> List:
        return [m for m in query.representation.marked if m.element.confidence >= 0.99]

    def applicability(self, query: GroundingQuery) -> float:
        if not self._is_windows:
            return 0.0
        t = query.target.strip()
        if not t or _ID_PATTERN.match(t) or _COORD_PATTERN.match(t):
            return 0.0
        return 0.7 if self._uia_marked(query) else 0.0

    def ground(self, query: GroundingQuery) -> Optional[GroundingCandidate]:
        if not self._is_windows:
            return None
        t = query.target.lower().strip()
        marked = self._uia_marked(query)
        # Exact label match first (confidence 0.95), then substring (0.7).
        for conf, predicate in (
            (0.95, lambda s: s == t),
            (0.7, lambda s: t in s),
        ):
            for m in marked:
                if predicate(m.element.text.lower().strip()):
                    cx, cy = _center(m.element.bbox)
                    return GroundingCandidate(cx, cy, conf, self.name, element=m.element)
        return None
```

- [ ] **Step 4: Run test to verify it passes**

Run: `pytest tests/test_grounding_experts.py -q`
Expected: PASS (11 passed).

- [ ] **Step 5: Commit**

```bash
git add src/agent_controller/grounding/experts.py tests/test_grounding_experts.py
git commit -m "feat(grounding): add UIAExpert (reads injected UIA controls, Win-only)

Co-Authored-By: Claude Opus 4.8 <noreply@anthropic.com>"
```

---

## Task 4: VisionDetectorExpert (`grounding/experts.py`)

**Files:**
- Modify: `src/agent_controller/grounding/experts.py`
- Test: `tests/test_grounding_experts.py`

Matches captioned detector icon/image elements against the target. `applicability == 0.0` unless captioned icon/image elements exist (a bare box has no text to match an NL target).

- [ ] **Step 1: Write the failing test (append)**

```python
# tests/test_grounding_experts.py  (append)
from agent_controller.grounding.experts import VisionDetectorExpert


def test_detector_zero_applicability_without_captions():
    # icon with empty text => no caption => not applicable
    el = UIElement(type="icon", bbox=(0, 0, 10, 10), confidence=0.6, text="")
    q = _query("settings gear", [el])
    assert VisionDetectorExpert().applicability(q) == 0.0


def test_detector_matches_captioned_icon():
    el = UIElement(type="icon", bbox=(40, 40, 20, 20), confidence=0.6, text="settings gear")
    q = _query("settings gear", [el])
    exp = VisionDetectorExpert()
    assert exp.applicability(q) > 0.0
    cand = exp.ground(q)
    assert (cand.x, cand.y) == (50, 50)
    assert cand.confidence == 0.7  # exact caption match
    assert cand.element is el


def test_detector_substring_caption_lower_confidence():
    el = UIElement(type="icon", bbox=(0, 0, 10, 10), confidence=0.6, text="settings gear icon")
    q = _query("gear", [el])
    cand = VisionDetectorExpert().ground(q)
    assert cand.confidence == 0.5


def test_detector_ignores_non_icon_elements():
    el = UIElement(type="button", bbox=(0, 0, 10, 10), confidence=0.9, text="gear")
    q = _query("gear", [el])
    assert VisionDetectorExpert().ground(q) is None
```

- [ ] **Step 2: Run test to verify it fails**

Run: `pytest tests/test_grounding_experts.py -q`
Expected: FAIL with `ImportError: cannot import name 'VisionDetectorExpert'`.

- [ ] **Step 3: Write minimal implementation (append to experts.py)**

```python
# src/agent_controller/grounding/experts.py  (append)
_CAPTION_TYPES = {"icon", "image"}


class VisionDetectorExpert(GroundingExpert):
    """Matches captioned detector icons/images against the target text.

    Only meaningful when captioning is on (an element carries caption text);
    a bare detector box has nothing to match an NL target, so applicability is 0.
    """

    name = "detector"

    def _captioned(self, query: GroundingQuery) -> List:
        return [
            m
            for m in query.representation.marked
            if m.element.type in _CAPTION_TYPES and m.element.text.strip()
        ]

    def applicability(self, query: GroundingQuery) -> float:
        t = query.target.strip()
        if not t or _ID_PATTERN.match(t) or _COORD_PATTERN.match(t):
            return 0.0
        return 0.55 if self._captioned(query) else 0.0

    def ground(self, query: GroundingQuery) -> Optional[GroundingCandidate]:
        t = query.target.lower().strip()
        captioned = self._captioned(query)
        for conf, predicate in (
            (0.7, lambda s: s == t),
            (0.5, lambda s: t in s),
        ):
            for m in captioned:
                if predicate(m.element.text.lower().strip()):
                    cx, cy = _center(m.element.bbox)
                    return GroundingCandidate(cx, cy, conf, self.name, element=m.element)
        return None
```

- [ ] **Step 4: Run test to verify it passes**

Run: `pytest tests/test_grounding_experts.py -q`
Expected: PASS (15 passed).

- [ ] **Step 5: Commit**

```bash
git add src/agent_controller/grounding/experts.py tests/test_grounding_experts.py
git commit -m "feat(grounding): add VisionDetectorExpert (captioned-icon match)

Co-Authored-By: Claude Opus 4.8 <noreply@anthropic.com>"
```

---

## Task 5: PlaywrightDomExpert (`grounding/experts.py`)

**Files:**
- Modify: `src/agent_controller/grounding/experts.py`
- Test: `tests/test_grounding_experts.py`

Active only when the foreground window looks like a browser **and** a Playwright MCP client is available. Queries the DOM via `browser_evaluate` for the first element matching the target text and returns its viewport center plus the window's screen offset (a coarse but concrete mapping; see the spec's Coordinate-space note). Injectable `get_client` and `is_browser` for tests; never raises.

- [ ] **Step 1: Write the failing test (append)**

```python
# tests/test_grounding_experts.py  (append)
import json
from agent_controller.grounding.experts import PlaywrightDomExpert
from agent_controller.perception.window import WindowInfo


class _FakeClient:
    def __init__(self, payload):
        self._payload = payload
        self.calls = []

    def call_tool_sync(self, tool, args):
        self.calls.append((tool, args))
        return {"content": [{"type": "text", "text": json.dumps(self._payload)}]}


def _browser_query(target, window):
    rep = _rep([])
    return GroundingQuery(target=target, representation=rep, window=window)


def test_playwright_inapplicable_without_client():
    win = WindowInfo(title="App - Google Chrome", rect=(0, 0, 800, 600))
    q = _browser_query("Login", win)
    exp = PlaywrightDomExpert(get_client=lambda: None)
    assert exp.applicability(q) == 0.0


def test_playwright_inapplicable_when_not_browser():
    win = WindowInfo(title="计算器", rect=(0, 0, 400, 600))
    q = _browser_query("Login", win)
    exp = PlaywrightDomExpert(get_client=lambda: _FakeClient({"x": 1, "y": 2}))
    assert exp.applicability(q) == 0.0


def test_playwright_grounds_with_window_offset():
    win = WindowInfo(title="App - Google Chrome", rect=(100, 50, 800, 600))
    q = _browser_query("Login", win)
    # DOM viewport center (200, 120) -> screen (100+200, 50+120)
    client = _FakeClient({"found": True, "x": 200, "y": 120})
    exp = PlaywrightDomExpert(get_client=lambda: client)
    assert exp.applicability(q) == 0.5
    cand = exp.ground(q)
    assert (cand.x, cand.y) == (300, 170)
    assert cand.confidence == 0.85
    assert client.calls and client.calls[0][0] == "browser_evaluate"


def test_playwright_returns_none_when_not_found():
    win = WindowInfo(title="App - Google Chrome", rect=(0, 0, 800, 600))
    q = _browser_query("Nope", win)
    exp = PlaywrightDomExpert(get_client=lambda: _FakeClient({"found": False}))
    assert exp.ground(q) is None


def test_playwright_swallows_client_error():
    class _Boom:
        def call_tool_sync(self, tool, args):
            raise RuntimeError("mcp down")

    win = WindowInfo(title="App - Google Chrome", rect=(0, 0, 800, 600))
    q = _browser_query("Login", win)
    exp = PlaywrightDomExpert(get_client=lambda: _Boom())
    assert exp.ground(q) is None
```

> Check `WindowInfo`'s constructor signature in `agent_controller/perception/window.py` before running; if it is not `WindowInfo(title=..., rect=...)`, adjust the test helpers to match (the expert only reads `window.title` and `window.rect`).

- [ ] **Step 2: Run test to verify it fails**

Run: `pytest tests/test_grounding_experts.py -q`
Expected: FAIL with `ImportError: cannot import name 'PlaywrightDomExpert'`.

- [ ] **Step 3: Write minimal implementation (append to experts.py)**

```python
# src/agent_controller/grounding/experts.py  (append)
import json as _json

_BROWSER_HINTS = ("chrome", "edge", "firefox", "chromium", "opera", "brave")

# JS evaluated in the page: find the first element whose visible text contains
# `target`, return its viewport-center {found,x,y}. Defined as a template so the
# target is injected as a JSON string literal (safe quoting).
_FIND_JS = (
    "() => {{"
    "  const t = {target}.toLowerCase();"
    "  const els = Array.from(document.querySelectorAll('a,button,input,[role],label,span,div'));"
    "  for (const el of els) {{"
    "    const s = (el.innerText || el.value || el.getAttribute('aria-label') || '').toLowerCase();"
    "    if (s && s.includes(t)) {{"
    "      const r = el.getBoundingClientRect();"
    "      if (r.width > 0 && r.height > 0)"
    "        return {{found: true, x: Math.round(r.left + r.width/2), y: Math.round(r.top + r.height/2)}};"
    "    }}"
    "  }}"
    "  return {{found: false}};"
    "}}"
)


def _default_playwright_client():
    """Fetch the live Playwright MCP client, or None if unavailable."""
    try:
        from agent_controller.cli import get_mcp_manager

        return get_mcp_manager().get_client("playwright")
    except Exception:  # noqa: BLE001 - MCP is optional
        return None


class PlaywrightDomExpert(GroundingExpert):
    """Locates an in-browser element via the Playwright MCP DOM snapshot.

    Returns viewport-center coords offset by the window's screen position — a
    coarse mapping adequate for a confirm-and-click; gated to browser windows
    with an available MCP client.
    """

    name = "playwright"

    def __init__(self, get_client=None, is_browser=None):
        self._get_client = get_client or _default_playwright_client
        self._is_browser_override = is_browser

    def _is_browser(self, query: GroundingQuery) -> bool:
        if self._is_browser_override is not None:
            return self._is_browser_override
        win = query.window
        title = (getattr(win, "title", "") or "").lower()
        return any(h in title for h in _BROWSER_HINTS)

    def applicability(self, query: GroundingQuery) -> float:
        t = query.target.strip()
        if not t or _ID_PATTERN.match(t) or _COORD_PATTERN.match(t):
            return 0.0
        if not self._is_browser(query):
            return 0.0
        return 0.5 if self._get_client() is not None else 0.0

    def ground(self, query: GroundingQuery) -> Optional[GroundingCandidate]:
        client = self._get_client()
        if client is None:
            return None
        try:
            js = _FIND_JS.format(target=_json.dumps(query.target))
            raw = client.call_tool_sync("browser_evaluate", {"function": js})
            parts = [
                c.get("text", "")
                for c in raw.get("content", [])
                if c.get("type") == "text"
            ]
            data = _json.loads(parts[0]) if parts else {}
        except Exception:  # noqa: BLE001 - DOM grounding is best-effort
            logger.debug("PlaywrightDomExpert failed", exc_info=True)
            return None
        if not data.get("found"):
            return None
        wx, wy = 0, 0
        if query.window is not None and getattr(query.window, "rect", None):
            wx, wy = query.window.rect[0], query.window.rect[1]
        x = int(data["x"]) + wx
        y = int(data["y"]) + wy
        return GroundingCandidate(x, y, 0.85, self.name, note="dom")
```

- [ ] **Step 4: Run test to verify it passes**

Run: `pytest tests/test_grounding_experts.py -q`
Expected: PASS (20 passed).

- [ ] **Step 5: Commit**

```bash
git add src/agent_controller/grounding/experts.py tests/test_grounding_experts.py
git commit -m "feat(grounding): add PlaywrightDomExpert (browser DOM + window offset)

Co-Authored-By: Claude Opus 4.8 <noreply@anthropic.com>"
```

---

## Task 6: VisionLLMExpert (`grounding/experts.py`)

**Files:**
- Modify: `src/agent_controller/grounding/experts.py`
- Test: `tests/test_grounding_experts.py`

The escalation expert: wraps `VisionModel.locate(image, target, region)` (already returns physical pixels). `is_vision = True`. Injectable `vision_factory` so tests inject a fake `VisionModel`; applicability 0.0 when no vision model configured.

- [ ] **Step 1: Write the failing test (append)**

```python
# tests/test_grounding_experts.py  (append)
from agent_controller.grounding.experts import VisionLLMExpert


class _FakeLocate:
    def __init__(self, found, x=0, y=0, note=""):
        self.found = found
        self.x = x
        self.y = y
        self.note = note


class _FakeVision:
    def __init__(self, result):
        self._result = result
        self.calls = []

    def locate(self, image, target, region=None):
        self.calls.append((target, region))
        return self._result


def test_vision_is_vision_flag():
    assert VisionLLMExpert().is_vision is True


def test_vision_inapplicable_without_model():
    q = _query("blue submit button", [])
    exp = VisionLLMExpert(model_name="")  # no VISION_MODEL configured
    assert exp.applicability(q) == 0.0


def test_vision_applicable_with_model():
    q = _query("blue submit button", [])
    exp = VisionLLMExpert(model_name="gpt-4o")
    assert exp.applicability(q) == 0.1  # lowest priority


def test_vision_grounds_when_found():
    fake = _FakeVision(_FakeLocate(True, x=321, y=654))

    class _Img:
        size = (1920, 1080)

    q = GroundingQuery(target="blue submit button", representation=_rep([]), image=_Img())
    exp = VisionLLMExpert(model_name="gpt-4o", vision_factory=lambda: fake)
    cand = exp.ground(q)
    assert (cand.x, cand.y) == (321, 654)
    assert cand.confidence == 0.7
    assert fake.calls and fake.calls[0][1] == (0, 0, 1920, 1080)


def test_vision_returns_none_when_not_found():
    fake = _FakeVision(_FakeLocate(False, note="not visible"))

    class _Img:
        size = (800, 600)

    q = GroundingQuery(target="x", representation=_rep([]), image=_Img())
    exp = VisionLLMExpert(model_name="gpt-4o", vision_factory=lambda: fake)
    assert exp.ground(q) is None


def test_vision_returns_none_without_image():
    q = GroundingQuery(target="x", representation=_rep([]), image=None)
    exp = VisionLLMExpert(model_name="gpt-4o", vision_factory=lambda: _FakeVision(_FakeLocate(True)))
    assert exp.ground(q) is None
```

- [ ] **Step 2: Run test to verify it fails**

Run: `pytest tests/test_grounding_experts.py -q`
Expected: FAIL with `ImportError: cannot import name 'VisionLLMExpert'`.

- [ ] **Step 3: Write minimal implementation (append to experts.py)**

```python
# src/agent_controller/grounding/experts.py  (append)
from agent_controller.config import settings


class VisionLLMExpert(GroundingExpert):
    """Escalation expert: VisionModel.locate() over a screenshot.

    Only run by the router in the escalation phase (``is_vision``). Needs
    ``query.image``; the router lazily captures it just before invoking.
    """

    name = "vision"
    is_vision = True

    def __init__(self, model_name=None, vision_factory=None):
        self._model_name = settings.vision_model if model_name is None else model_name
        self._vision_factory = vision_factory

    def applicability(self, query: GroundingQuery) -> float:
        return 0.1 if self._model_name else 0.0

    def _vision(self):
        if self._vision_factory is not None:
            return self._vision_factory()
        from agent_controller.agent.vision import VisionModel

        return VisionModel(
            model=settings.vision_model,
            api_key=settings.vision_api_key,
            base_url=settings.vision_base_url,
        )

    def ground(self, query: GroundingQuery) -> Optional[GroundingCandidate]:
        if query.image is None:
            return None
        try:
            w, h = query.image.size
            res = self._vision().locate(query.image, query.target, region=(0, 0, w, h))
        except Exception:  # noqa: BLE001 - vision is best-effort
            logger.debug("VisionLLMExpert failed", exc_info=True)
            return None
        if not getattr(res, "found", False):
            return None
        return GroundingCandidate(
            int(res.x), int(res.y), 0.7, self.name, note=getattr(res, "note", "")
        )


def default_experts() -> List[GroundingExpert]:
    """The six experts, constructed cheaply (no model load until ground())."""
    return [
        ExplicitReferenceExpert(),
        TextExpert(),
        UIAExpert(),
        VisionDetectorExpert(),
        PlaywrightDomExpert(),
        VisionLLMExpert(),
    ]
```

- [ ] **Step 4: Run test to verify it passes**

Run: `pytest tests/test_grounding_experts.py -q`
Expected: PASS (26 passed).

- [ ] **Step 5: Commit**

```bash
git add src/agent_controller/grounding/experts.py tests/test_grounding_experts.py
git commit -m "feat(grounding): add VisionLLMExpert (escalation) + default_experts()

Co-Authored-By: Claude Opus 4.8 <noreply@anthropic.com>"
```

---

## Task 7: Router + ground_target seam (`grounding/router.py`)

**Files:**
- Create: `src/agent_controller/grounding/router.py`
- Modify: `src/agent_controller/grounding/__init__.py` (uncomment the router import per Task 1's note)
- Test: `tests/test_grounding_router.py`

Hybrid policy: heuristic phase (non-vision experts, sorted by applicability, first ≥ threshold short-circuits, track best), escalation phase (vision experts only, lazily capture screenshot), arbitration (max-confidence candidate; None if none). Plus the `ground_target()` seam.

- [ ] **Step 1: Write the failing test**

```python
# tests/test_grounding_router.py
from agent_controller.grounding.models import GroundingCandidate, GroundingQuery
from agent_controller.grounding.router import GroundingRouter, ground_target
from agent_controller.perception.detector import UIElement
from agent_controller.representation.formatter import ScreenRepresentation


class _StubExpert:
    def __init__(self, name, applic, cand=None, is_vision=False, raises=False):
        self.name = name
        self._applic = applic
        self._cand = cand
        self.is_vision = is_vision
        self._raises = raises
        self.grounded = False

    def applicability(self, query):
        return self._applic

    def ground(self, query):
        self.grounded = True
        if self._raises:
            raise RuntimeError("boom")
        return self._cand


def _q(target="x"):
    return GroundingQuery(target=target, representation=ScreenRepresentation([]))


def _cand(conf, name):
    return GroundingCandidate(1, 2, conf, name)


def test_heuristic_short_circuits_on_high_confidence():
    hi = _StubExpert("hi", 0.9, _cand(0.95, "hi"))
    lo = _StubExpert("lo", 0.5, _cand(0.6, "lo"))
    r = GroundingRouter(experts=[lo, hi], threshold=0.6, escalate=True)
    out = r.resolve(_q())
    assert out.candidate.expert == "hi"
    assert lo.grounded is False  # short-circuited before the lower-applicability expert


def test_escalates_to_vision_when_all_below_threshold():
    weak = _StubExpert("weak", 0.5, _cand(0.5, "weak"))
    vis = _StubExpert("vision", 0.1, _cand(0.7, "vision"), is_vision=True)
    r = GroundingRouter(experts=[weak, vis], threshold=0.6, escalate=True)
    out = r.resolve(_q())
    assert out.escalated is True
    assert out.candidate.expert == "vision"


def test_no_escalation_when_disabled_returns_best_below_threshold():
    weak = _StubExpert("weak", 0.5, _cand(0.5, "weak"))
    vis = _StubExpert("vision", 0.1, _cand(0.7, "vision"), is_vision=True)
    r = GroundingRouter(experts=[weak, vis], threshold=0.6, escalate=False)
    out = r.resolve(_q())
    assert out.escalated is False
    assert out.candidate.expert == "weak"  # best available, below threshold
    assert vis.grounded is False


def test_arbitration_picks_max_confidence_on_escalation():
    weak = _StubExpert("weak", 0.5, _cand(0.55, "weak"))
    vis = _StubExpert("vision", 0.1, _cand(0.5, "vision"), is_vision=True)
    r = GroundingRouter(experts=[weak, vis], threshold=0.6, escalate=True)
    out = r.resolve(_q())
    assert out.candidate.expert == "weak"  # 0.55 > 0.5 even after escalation


def test_all_miss_returns_none():
    a = _StubExpert("a", 0.5, None)
    r = GroundingRouter(experts=[a], threshold=0.6, escalate=False)
    out = r.resolve(_q())
    assert out.candidate is None


def test_raising_expert_is_skipped():
    bad = _StubExpert("bad", 0.9, None, raises=True)
    good = _StubExpert("good", 0.5, _cand(0.9, "good"))
    r = GroundingRouter(experts=[bad, good], threshold=0.6, escalate=False)
    out = r.resolve(_q())
    assert out.candidate.expert == "good"
    assert "bad" in out.tried


def test_zero_applicability_expert_not_consulted():
    skip = _StubExpert("skip", 0.0, _cand(1.0, "skip"))
    r = GroundingRouter(experts=[skip], threshold=0.6, escalate=False)
    out = r.resolve(_q())
    assert out.candidate is None
    assert skip.grounded is False
```

- [ ] **Step 2: Run test to verify it fails**

Run: `pytest tests/test_grounding_router.py -q`
Expected: FAIL with `ModuleNotFoundError: No module named 'agent_controller.grounding.router'`.

- [ ] **Step 3: Write minimal implementation**

```python
# src/agent_controller/grounding/router.py
"""GroundingRouter: hybrid heuristic-then-escalate policy, plus the
``ground_target`` seam used by the action tools. Best-effort end to end —
``ground_target`` falls back to ``ScreenRepresentation.resolve()`` on disable or
any error, so the worst case is exactly today's behavior.
"""
import logging
from typing import List, Optional, Tuple

from agent_controller.config import settings
from agent_controller.grounding.experts import default_experts
from agent_controller.grounding.models import (
    GroundingCandidate,
    GroundingQuery,
    GroundingResult,
)

logger = logging.getLogger(__name__)


def _safe_ground(expert, query) -> Optional[GroundingCandidate]:
    try:
        return expert.ground(query)
    except Exception:  # noqa: BLE001 - an expert must never break the router
        logger.debug("expert %s raised in ground()", getattr(expert, "name", "?"), exc_info=True)
        return None


def _capture_screen_or_none():
    try:
        from agent_controller.perception import _capture_screen

        return _capture_screen()
    except Exception:  # noqa: BLE001 - screenshot is best-effort
        return None


class GroundingRouter:
    def __init__(self, experts=None, threshold=None, escalate=None):
        self.experts = experts if experts is not None else default_experts()
        self.threshold = (
            settings.grounding_confidence_threshold if threshold is None else threshold
        )
        self.escalate = (
            settings.grounding_escalate_to_vision if escalate is None else escalate
        )

    def resolve(self, query: GroundingQuery) -> GroundingResult:
        tried: List[str] = []
        best: Optional[GroundingCandidate] = None

        scored = [(e.applicability(query), e) for e in self.experts]
        scored = [(a, e) for a, e in scored if a > 0.0]
        scored.sort(key=lambda t: t[0], reverse=True)

        # HEURISTIC PHASE — non-vision experts only, cheap, no screenshot.
        for _, expert in scored:
            if getattr(expert, "is_vision", False):
                continue
            cand = _safe_ground(expert, query)
            tried.append(expert.name)
            if cand is not None:
                if best is None or cand.confidence > best.confidence:
                    best = cand
                if cand.confidence >= self.threshold:
                    return GroundingResult(candidate=cand, tried=tried, escalated=False)

        # ESCALATION PHASE — vision experts, only if nothing cleared threshold.
        escalated = False
        if self.escalate:
            for _, expert in scored:
                if not getattr(expert, "is_vision", False):
                    continue
                if query.image is None:
                    query.image = _capture_screen_or_none()
                cand = _safe_ground(expert, query)
                tried.append(expert.name)
                escalated = True
                if cand is not None:
                    if best is None or cand.confidence > best.confidence:
                        best = cand
                    if cand.confidence >= self.threshold:
                        return GroundingResult(candidate=cand, tried=tried, escalated=True)

        # ARBITRATION — best available, even below threshold; None if nothing.
        return GroundingResult(candidate=best, tried=tried, escalated=escalated)


_ROUTER: Optional[GroundingRouter] = None


def get_router() -> GroundingRouter:
    global _ROUTER
    if _ROUTER is None:
        _ROUTER = GroundingRouter()
    return _ROUTER


def _from_marked(marked) -> Optional[Tuple[int, int, object]]:
    """Convert a resolve() MarkedElement to the ground_target tuple, or None."""
    if marked is None:
        return None
    x, y, w, h = marked.element.bbox
    return (x + w // 2, y + h // 2, marked.element)


def ground_target(rep, target: str, window=None) -> Optional[Tuple[int, int, object]]:
    """Single seam used by the action tools. Returns (cx, cy, element) or None.

    Falls back to ``rep.resolve()`` when grounding is disabled or on any error,
    so the takeover can never make a click worse than today.
    """
    if not settings.grounding_enabled:
        return _from_marked(rep.resolve(target))
    try:
        result = get_router().resolve(GroundingQuery(target, rep, window))
        if result.candidate is not None:
            c = result.candidate
            return (c.x, c.y, c.element)
    except Exception:  # noqa: BLE001 - router must never break a click
        logger.warning("grounding router failed; falling back to resolve()", exc_info=True)
        return _from_marked(rep.resolve(target))
    # Router ran but found nothing → mirror resolve()'s miss (also None).
    return _from_marked(rep.resolve(target))
```

- [ ] **Step 4: Uncomment the router import in `__init__.py`**

Restore the two lines commented out in Task 1 so the package exports the router:

```python
from agent_controller.grounding.router import GroundingRouter, get_router, ground_target
```
and the `"GroundingRouter"`, `"get_router"`, `"ground_target"` entries in `__all__`.

- [ ] **Step 5: Run tests to verify they pass**

Run: `pytest tests/test_grounding_router.py tests/test_grounding_models.py tests/test_grounding_experts.py -q`
Expected: PASS (all green — 7 router + 3 models + 26 experts).

- [ ] **Step 6: Commit**

```bash
git add src/agent_controller/grounding/router.py src/agent_controller/grounding/__init__.py tests/test_grounding_router.py
git commit -m "feat(grounding): add GroundingRouter (hybrid) + ground_target seam

Co-Authored-By: Claude Opus 4.8 <noreply@anthropic.com>"
```

---

## Task 8: Config fields (`config.py`)

**Files:**
- Modify: `src/agent_controller/config.py:53-54` (insert after the per-monitor-DPI block, before the memory block)
- Test: `tests/test_grounding_integration.py` (new file; first test locks the defaults)

- [ ] **Step 1: Write the failing test**

```python
# tests/test_grounding_integration.py
from agent_controller.config import Settings


def test_grounding_defaults():
    s = Settings()
    assert s.grounding_enabled is True
    assert s.grounding_confidence_threshold == 0.6
    assert s.grounding_escalate_to_vision is True
```

- [ ] **Step 2: Run test to verify it fails**

Run: `pytest tests/test_grounding_integration.py -q`
Expected: FAIL with `AttributeError: 'Settings' object has no attribute 'grounding_enabled'`.

- [ ] **Step 3: Write minimal implementation**

Insert into `src/agent_controller/config.py` immediately after the `action_per_monitor_dpi` field (line ~53), before the `# Action memory` block:

```python
    # Mixture-of-Grounding (Phase 2): route action-tool targets through a
    # multi-expert router (Explicit/Text/UIA/Detector/Playwright/VisionLLM).
    # On by default (full takeover); falls back to resolve() on disable/error.
    grounding_enabled: bool = True               # GROUNDING_ENABLED
    grounding_confidence_threshold: float = 0.6  # short-circuit bar in the router
    grounding_escalate_to_vision: bool = True    # escalate to the Vision LLM expert
```

- [ ] **Step 4: Run test to verify it passes**

Run: `pytest tests/test_grounding_integration.py -q`
Expected: PASS (1 passed).

- [ ] **Step 5: Commit**

```bash
git add src/agent_controller/config.py tests/test_grounding_integration.py
git commit -m "feat(grounding): add grounding_* settings (on, threshold 0.6)

Co-Authored-By: Claude Opus 4.8 <noreply@anthropic.com>"
```

---

## Task 9: `ground_target` integration behavior (`tests/test_grounding_integration.py`)

**Files:**
- Modify: `tests/test_grounding_integration.py` (append)

No production code changes — this task locks the seam's enable/disable/fallback/threading behavior against the Task 7 implementation.

- [ ] **Step 1: Write the failing test (append)**

```python
# tests/test_grounding_integration.py  (append)
from unittest.mock import patch

from agent_controller.grounding.router import ground_target
from agent_controller.grounding.models import GroundingCandidate, GroundingResult
from agent_controller.perception.detector import UIElement
from agent_controller.representation.formatter import ScreenRepresentation


def _rep_with(el):
    return ScreenRepresentation([el])


def test_disabled_uses_resolve_path():
    el = UIElement(type="button", bbox=(10, 20, 40, 20), confidence=0.9, text="OK")
    rep = _rep_with(el)
    with patch("agent_controller.grounding.router.settings") as st:
        st.grounding_enabled = False
        out = ground_target(rep, "btn_1")
    assert out == (30, 30, el)  # center of (10,20,40,20)


def test_enabled_routes_through_router_and_threads_element():
    el = UIElement(type="button", bbox=(0, 0, 10, 10), confidence=0.9, text="OK")
    rep = _rep_with(el)
    cand = GroundingCandidate(111, 222, 0.9, "text", element=el)
    with patch("agent_controller.grounding.router.settings") as st, \
         patch("agent_controller.grounding.router.get_router") as get_r:
        st.grounding_enabled = True
        get_r.return_value.resolve.return_value = GroundingResult(candidate=cand)
        out = ground_target(rep, "OK")
    assert out == (111, 222, el)


def test_router_error_falls_back_to_resolve():
    el = UIElement(type="button", bbox=(10, 20, 40, 20), confidence=0.9, text="OK")
    rep = _rep_with(el)
    with patch("agent_controller.grounding.router.settings") as st, \
         patch("agent_controller.grounding.router.get_router") as get_r:
        st.grounding_enabled = True
        get_r.return_value.resolve.side_effect = RuntimeError("router broke")
        out = ground_target(rep, "btn_1")
    assert out == (30, 30, el)  # fell back to resolve()


def test_miss_returns_none():
    el = UIElement(type="button", bbox=(0, 0, 10, 10), confidence=0.9, text="OK")
    rep = _rep_with(el)
    with patch("agent_controller.grounding.router.settings") as st, \
         patch("agent_controller.grounding.router.get_router") as get_r:
        st.grounding_enabled = True
        get_r.return_value.resolve.return_value = GroundingResult(candidate=None)
        out = ground_target(rep, "不存在的东西")
    assert out is None
```

- [ ] **Step 2: Run test to verify it fails / passes**

Run: `pytest tests/test_grounding_integration.py -q`
Expected: PASS (5 passed total). If `test_router_error_falls_back_to_resolve` fails, confirm Task 7's `ground_target` catches the exception and returns `_from_marked(rep.resolve(target))` (not None) in the `except` branch.

- [ ] **Step 3: Commit**

```bash
git add tests/test_grounding_integration.py
git commit -m "test(grounding): lock ground_target enable/disable/fallback behavior

Co-Authored-By: Claude Opus 4.8 <noreply@anthropic.com>"
```

---

## Task 10: Wire action tools through `ground_target` (`agent/tools.py`)

**Files:**
- Modify: `src/agent_controller/agent/tools.py` — `_resolve_center` (636-642), `ClickTool.forward` (521-543), `TypeTool.forward` (565-587), `DragTool.forward` (680-705), `ScrollTool.forward` (732-761), `LongPressTool.forward` (791-812).
- Test: `tests/test_agent_tools.py` (extend)

The diff per tool: replace `rep.resolve(target)` + bbox-center math with one `ground_target(rep, target, window=rep.window)` call returning `(cx, cy, element)`. Error strings and trajectory recording are otherwise unchanged.

- [ ] **Step 1: Write the failing test (append to `tests/test_agent_tools.py`)**

```python
# tests/test_agent_tools.py  (append)
from unittest.mock import patch, MagicMock

from agent_controller.agent.tools import ClickTool
from agent_controller.perception.detector import UIElement


def test_click_routes_through_ground_target():
    el = UIElement(type="button", bbox=(0, 0, 10, 10), confidence=0.9, text="OK")
    rep = MagicMock()
    rep.window = None
    with patch("agent_controller.agent.tools.get_screen_representation", return_value=rep), \
         patch("agent_controller.agent.tools.ground_target", return_value=(150, 250, el)) as gt, \
         patch("agent_controller.agent.tools.settings") as st:
        st.verify_actions = False
        tool = ClickTool()
        tool.executor = MagicMock()
        out = tool.forward("蓝色提交按钮")
    gt.assert_called_once()
    assert gt.call_args.args[1] == "蓝色提交按钮"
    tool.executor.click.assert_called_once()
    # center coords from ground_target are passed straight through
    cargs = tool.executor.click.call_args
    assert cargs.args[:2] == (150, 250)
    assert cargs.kwargs.get("ui_element") is el
    assert "at (150, 250)" in out


def test_click_unresolved_returns_error():
    rep = MagicMock()
    rep.window = None
    with patch("agent_controller.agent.tools.get_screen_representation", return_value=rep), \
         patch("agent_controller.agent.tools.ground_target", return_value=None), \
         patch("agent_controller.agent.tools.settings") as st:
        st.verify_actions = False
        tool = ClickTool()
        tool.executor = MagicMock()
        out = tool.forward("nonexistent")
    assert out == "Error: could not resolve target 'nonexistent'"
    tool.executor.click.assert_not_called()
```

- [ ] **Step 2: Run test to verify it fails**

Run: `pytest tests/test_agent_tools.py -q -k "ground_target or unresolved_returns_error"`
Expected: FAIL with `ImportError: cannot import name 'ground_target'` (tools.py does not import it yet).

- [ ] **Step 3: Write minimal implementation**

a) Add the import near the other grounding-free imports in `tools.py` (after line 21, the `perception` import block):

```python
from agent_controller.grounding.router import ground_target
```

b) Replace `_resolve_center` (lines 636-642):

```python
def _resolve_center(rep, target: str):
    """Resolve a reference to its center physical coords, or None if unresolved."""
    g = ground_target(rep, target, window=rep.window)
    if g is None:
        return None
    cx, cy, _ = g
    return (cx, cy)
```

c) `ClickTool.forward` (replace 522-528):

```python
        rep = get_screen_representation()
        g = ground_target(rep, target, window=rep.window)
        if g is None:
            return f"Error: could not resolve target '{target}'"
        cx, cy, element = g
```
Then change line 531 `ui_element=resolved.element` → `ui_element=element` (the `cx`/`cy` names already match the rest of the body).

d) `TypeTool.forward` (replace 566-572):

```python
        rep = get_screen_representation()
        g = ground_target(rep, target, window=rep.window)
        if g is None:
            return f"Error: could not resolve target '{target}'"
        cx, cy, element = g
```
Then change both `ui_element=resolved.element` occurrences (lines 577-578) → `ui_element=element`.

e) `DragTool.forward` (replace 681-686):

```python
        rep = get_screen_representation()
        g_start = ground_target(rep, start, window=rep.window)
        if g_start is None:
            return f"Error: could not resolve start '{start}'"
        sx, sy, start_element = g_start
        start_pt = (sx, sy)
        end_pt = _resolve_center(rep, end)
        if end_pt is None:
            return f"Error: could not resolve end '{end}'"
```
Then change line 692 `ui_element=start_resolved.element` → `ui_element=start_element`.

f) `ScrollTool.forward` (replace 733-741):

```python
        resolved_element = None
        coords = None
        if target:
            rep = get_screen_representation()
            g = ground_target(rep, target, window=rep.window)
            if g is None:
                return f"Error: could not resolve target '{target}'"
            cx, cy, resolved_element = g
            coords = (cx, cy)
```
Then change line 748 `ui_element=resolved.element` → `ui_element=resolved_element`.

g) `LongPressTool.forward` (replace 792-797):

```python
        rep = get_screen_representation()
        g = ground_target(rep, target, window=rep.window)
        if g is None:
            return f"Error: could not resolve target '{target}'"
        cx, cy, element = g
        coords = (cx, cy)
```
Then change line 800 `ui_element=resolved.element` → `ui_element=element`.

- [ ] **Step 4: Run tests to verify they pass**

Run: `pytest tests/test_agent_tools.py -q`
Expected: PASS. Existing action-tool tests that patched `get_screen_representation` with a real/stub `ScreenRepresentation` still pass because `ground_target` defaults to routing through the (now-present) router and, on a hit, returns the same center coords + element that `resolve()` produced. If any pre-existing test stubbed `rep` as a bare object without `.window`, add `rep.window = None` to that stub.

- [ ] **Step 5: Commit**

```bash
git add src/agent_controller/agent/tools.py tests/test_agent_tools.py
git commit -m "feat(grounding): route action tools through ground_target (full takeover)

Co-Authored-By: Claude Opus 4.8 <noreply@anthropic.com>"
```

---

## Task 11: GroundTool + register in agent (`agent/tools.py`, `cli.py`)

**Files:**
- Modify: `src/agent_controller/agent/tools.py` — add `GroundTool` (place after `LookTool`, near line 404).
- Modify: `src/agent_controller/cli.py` — import (lines 17-39) + register in the tools list (after `LookTool()`, line 148).
- Test: `tests/test_agent_tools.py` (append)

- [ ] **Step 1: Write the failing test (append)**

```python
# tests/test_agent_tools.py  (append)
from agent_controller.agent.tools import GroundTool


def test_ground_tool_returns_coord_string():
    rep = MagicMock()
    rep.window = None
    with patch("agent_controller.agent.tools.get_screen_representation", return_value=rep), \
         patch("agent_controller.agent.tools.ground_target", return_value=(640, 360, None)):
        out = GroundTool().forward("蓝色提交按钮")
    assert "640,360" in out
    assert 'click("640,360")' in out


def test_ground_tool_miss_message():
    rep = MagicMock()
    rep.window = None
    with patch("agent_controller.agent.tools.get_screen_representation", return_value=rep), \
         patch("agent_controller.agent.tools.ground_target", return_value=None):
        out = GroundTool().forward("不存在")
    assert "未能定位" in out
    assert "不存在" in out
```

- [ ] **Step 2: Run test to verify it fails**

Run: `pytest tests/test_agent_tools.py -q -k ground_tool`
Expected: FAIL with `ImportError: cannot import name 'GroundTool'`.

- [ ] **Step 3: Write minimal implementation**

a) Add `GroundTool` to `tools.py` (after `LookTool`, ~line 404):

```python
class GroundTool(Tool):
    name = "ground"
    description = (
        "把自然语言目标描述解析为可点击的屏幕坐标。"
        "当你不想记元素 ID、想直接描述要点的东西（如「蓝色的提交按钮」）时调用；"
        "返回候选坐标后用 click(\"x,y\") 操作。也可直接对 click/type 传描述，"
        "动作工具内部同样会调用定位路由。"
    )
    inputs = {
        "target": {
            "type": "string",
            "description": "目标的自然语言描述、文本标签、元素 ID 或 x,y 坐标",
        }
    }
    output_type = "string"

    def forward(self, target: str) -> str:
        rep = get_screen_representation()
        g = ground_target(rep, target, window=rep.window)
        if g is None:
            return f"未能定位「{target}」"
        x, y, _ = g
        _record_step(TrajectoryStep(tool="ground", target=target, coords=(x, y)))
        return f'候选坐标: ({x},{y})  ← 可直接用 click("{x},{y}")'
```

b) In `cli.py`, add `GroundTool` to the import block (keep alphabetical order, after `DragTool`):

```python
    GroundTool,
```

c) In `cli.py`, register it in the `tools` list after `LookTool()`:

```python
        LookTool(),
        GroundTool(),
```

- [ ] **Step 4: Run tests to verify they pass**

Run: `pytest tests/test_agent_tools.py -q -k ground_tool`
Expected: PASS (2 passed).

- [ ] **Step 5: Verify the agent still builds**

Run: `python -c "from agent_controller.cli import create_agent; print(sorted(t.name for t in create_agent().tools.values()))"`
Expected: the printed list includes `'ground'` alongside the existing tools, no import error.

> `create_agent()` reads `settings.llm_*`; if it errors on a missing key in your environment, instead run `python -c "import agent_controller.cli"` to confirm the imports/registration are wired, and rely on the unit tests for behavior.

- [ ] **Step 6: Commit**

```bash
git add src/agent_controller/agent/tools.py src/agent_controller/cli.py tests/test_agent_tools.py
git commit -m "feat(grounding): add ground() tool and register it in the agent

Co-Authored-By: Claude Opus 4.8 <noreply@anthropic.com>"
```

---

## Task 12: Documentation (`.env.example`, `README.md`, `CLAUDE.md`)

**Files:**
- Modify: `.env.example`
- Modify: `README.md`
- Modify: `CLAUDE.md`

No tests — docs only. Verify by reading the rendered sections.

- [ ] **Step 1: `.env.example` — add the grounding block**

Add near the action/perception settings:

```bash
# Mixture-of-Grounding (Phase 2): route action-tool targets through a
# multi-expert router. On by default (full takeover).
GROUNDING_ENABLED=true
GROUNDING_CONFIDENCE_THRESHOLD=0.6
GROUNDING_ESCALATE_TO_VISION=true
```

- [ ] **Step 2: `README.md` — config table row(s)**

Add to the configuration table (mirroring the existing rows' column layout — verify the exact header/separator format in the file before inserting):

```
| `GROUNDING_ENABLED` | `true` | 启用 Mixture-of-Grounding 路由（关闭则回退到 resolve()） |
| `GROUNDING_CONFIDENCE_THRESHOLD` | `0.6` | 路由短路阈值：高于此置信度即采用，不再升级到视觉 |
| `GROUNDING_ESCALATE_TO_VISION` | `true` | 启发式全部低于阈值时升级到 Vision LLM 专家 |
```

- [ ] **Step 3: `CLAUDE.md` — add a conventions bullet**

Add under "### Conventions that matter across files" (after the vision-fallback `look` bullet, before Logging):

```markdown
- **Mixture-of-Grounding（Phase 2，可开关，默认全量接管）.** `grounding/` 与 `planning/`/`memory/`/`recovery/` 平级，把「目标引用→物理像素坐标」从固定优先级的 `ScreenRepresentation.resolve()` 升级为置信度驱动的多专家路由。`models.py`（`GroundingQuery`/`GroundingCandidate`/`GroundingResult`）、`experts.py`（`GroundingExpert` 基类 + 六个专家：Explicit 1.0 / Text 0.9·0.6 / UIA 0.95·0.7（Win-only，读 `confidence>=0.99` 的注入控件）/ VisionDetector 0.7·0.5（仅当 icon/image 带 caption 文本）/ PlaywrightDom 0.85（仅浏览器+MCP，视口中心+窗口偏移）/ VisionLLM 0.7（升级专家，`is_vision=True`，包 `VisionModel.locate`））、`router.py`（`GroundingRouter` 混合策略：启发式相位按 `applicability` 排序试非视觉专家、首个 ≥ `grounding_confidence_threshold` 短路；升级相位仅在全部低于阈值时惰性截屏跑视觉专家；仲裁取最高置信度，没有则 None）+ `ground_target(rep, target, window) -> Optional[(cx,cy,element)]` 接缝。`Explicit`/`Text` 专家直接包 `resolve()`/`get_by_text()`，不复制逻辑。动作工具（`click`/`type`/`drag`/`scroll`/`long_press` 与 `_resolve_center`）与新的 `ground()` 工具都走 `ground_target`；`element` 一路串到 executor 的 UIA 动作通道。全程 best-effort：`grounding_enabled=false` 或路由任何异常都回退到 `resolve()`，最坏即今天行为。由 `grounding_enabled`/`grounding_confidence_threshold`/`grounding_escalate_to_vision` 控制。（Phase 3–4：经验记忆+反思、Behavior Best-of-N —— 尚未实现。）
```

- [ ] **Step 4: Commit**

```bash
git add .env.example README.md CLAUDE.md
git commit -m "docs(grounding): document Phase 2 Mixture-of-Grounding settings + convention

Co-Authored-By: Claude Opus 4.8 <noreply@anthropic.com>"
```

---

## Final verification

- [ ] **Run the grounding suite**

Run: `pytest tests/test_grounding_models.py tests/test_grounding_experts.py tests/test_grounding_router.py tests/test_grounding_integration.py -q`
Expected: all PASS.

- [ ] **Run the full non-integration suite for regressions**

Run: `pytest -m "not integration" -q`
Expected: all PASS (the action-tool seam change is the only cross-cutting edit; existing tests must stay green).

- [ ] **Dispatch a final whole-implementation code review** (subagent-driven-development handles this automatically).

---

## Spec coverage checklist (self-review)

- Decision 1 (semantic tool + router): GroundTool (Task 11) + GroundingRouter (Task 7). ✅
- Decision 2 (six experts): Tasks 2–6. ✅
- Decision 3 (hybrid routing): Task 7 heuristic→escalate→arbitrate. ✅
- Decision 4 (default ON, full takeover): Task 8 defaults + Task 10 tool wiring. ✅
- Decision 5 (Approach A: standalone package + thin seam, resolve() backs Explicit/Text): Tasks 1–7, 10. ✅
- Data model invariants (physical-pixel center, element threading, lazy image): Tasks 1, 7, 10. ✅
- Coordinate space (every expert returns physical center; VisionLLM via `normalized_to_absolute` inside `VisionModel.locate`): Tasks 2–6. ✅
- Error handling (expert→None, router never raises, ground_target falls back): Tasks 7, 9. ✅
- Config + .env + README + CLAUDE.md: Tasks 8, 12. ✅
- Testing matrix (models/experts/router/integration + extend test_agent_tools): Tasks 1–11. ✅
