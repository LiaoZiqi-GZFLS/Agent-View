# Mixture-of-Grounding (Phase 2) — Design Spec

**Status:** Approved for planning
**Date:** 2026-06-25
**Phase:** 2 of the Agent-S upgrade roadmap (Phase 1 = hierarchical planning, done).
**Reference:** Agent-S (https://github.com/simular-ai/Agent-S) — "Mixture of Grounding".

## Goal

Decouple *what to act on* (a semantic target, produced by the reasoning LLM) from
*where it is on screen* (precise physical-pixel coordinates), and resolve the
latter through a **router** that selects among several specialized **grounding
experts**. This generalizes today's fixed-priority `ScreenRepresentation.resolve()`
(ID → coord → exact text → substring) into a pluggable, confidence-driven mixture,
and exposes a natural-language `ground()` tool so the LLM no longer has to know
element IDs.

## Background: grounding today

Mapping a target reference → coordinates already happens through several channels,
fused by a fixed-priority `resolve()`:

- **Visual detector** (OpenCV / OmniParser YOLO) → bounding boxes → element IDs (`btn_1`).
- **OCR** (PaddleOCR) → text regions → text/ID match.
- **UIA control injection** (Windows accessibility tree, `perception/uia_controls.py`)
  → native controls + state, injected into the `ScreenRepresentation`.
- **Vision `look` tool** (`agent/vision.py::VisionModel`) → multimodal LLM returns
  normalized `[0,1]` coords → physical pixels; today only fired when the LLM
  explicitly calls `look`.

`resolve()` order today: element ID → `"x,y"` coordinate → exact text → substring text.

## Decisions (locked during brainstorming)

1. **Scope:** both — a semantic `ground()` tool **and** a shared multi-expert router
   underneath the existing action tools.
2. **Experts:** six — Explicit-reference, Text, UIA, Vision Detector, Playwright DOM,
   Vision LLM.
3. **Routing:** hybrid — heuristic-first (cheap, zero-LLM), escalate to the Vision LLM
   and arbitrate only on low confidence / conflict.
4. **Default:** ON, full takeover — `click`/`type`/`drag`/`scroll`/`long_press` route
   through the router (`GROUNDING_ENABLED=true`).
5. **Structure (Approach A):** a standalone `grounding/` package parallel to
   `planning/`/`memory/`/`recovery/`, plus a thin `ground_target()` integration seam.
   The existing `resolve()` stays intact and *backs* the Explicit + Text experts
   (no logic duplication); `representation/` stays pure.

## Architecture

### Package layout

```
src/agent_controller/grounding/
├── __init__.py      # exports models, GroundingRouter, ground_target
├── models.py        # GroundingQuery / GroundingCandidate / GroundingResult
├── experts.py       # GroundingExpert base + the 6 concrete experts
└── router.py        # GroundingRouter (hybrid policy) + ground_target() seam
```

### Data model (`models.py`)

```python
@dataclass
class GroundingQuery:
    target: str                              # "btn_1" | "120,300" | "提交" | "蓝色的提交按钮"
    representation: "ScreenRepresentation"   # current markup (registry, elements)
    window: Optional["WindowInfo"] = None    # active-window context (browser? title?)
    image: Optional["Image.Image"] = None    # lazy screenshot, only for vision experts

@dataclass
class GroundingCandidate:
    x: int                                   # center, PHYSICAL pixels (codebase invariant)
    y: int
    confidence: float                        # [0,1]
    expert: str                              # producing expert (telemetry/arbitration)
    element: Optional["UIElement"] = None    # threaded through for the UIA action channel
    note: str = ""

@dataclass
class GroundingResult:
    candidate: Optional[GroundingCandidate]  # None = unresolved
    tried: List[str] = field(default_factory=list)   # experts consulted, for logging
    escalated: bool = False
```

Invariants:
- Every expert returns **physical-pixel center coords** (consistent with the
  "conversion only at the click boundary" rule). The executor divides by DPI scale
  at click time, unchanged.
- `element` is threaded through so the executor's existing UIA action channel
  (`InvokePattern`, `TogglePattern`, …) still fires when grounding picks a UIA control.
- `image` is **lazy** — materialized only just before a vision expert runs.

### Experts (`experts.py`)

Base contract:

```python
class GroundingExpert:
    name: str
    def applicability(self, query: GroundingQuery) -> float:
        """0.0 = skip; higher = try earlier. Cheap, no side effects."""
    def ground(self, query: GroundingQuery) -> Optional[GroundingCandidate]:
        """Best-effort. Returns None on miss/error. Never raises."""
```

The router uses `applicability()` to order/skip experts (the heuristic), and
`ground()` to actually resolve. The router wraps every `ground()` so any exception
degrades to `None`.

| Expert | `applicability` heuristic | `ground` source | Confidence |
|---|---|---|---|
| **ExplicitReferenceExpert** | High when `target` matches an ID (`^\w+_\d+$`) or a `"x,y"` coord regex | `rep.resolve()` ID/coord branch | 1.0 |
| **TextExpert** | High when target is short literal text; lower for long NL phrases | `rep.registry.get_by_text()` (exact→substring) | exact 0.9 / substring 0.6 |
| **UIAExpert** (Win-only) | High on Windows when target looks like a control label | match UIA controls already injected in `rep` by name/role; bbox center | 0.95 exact / 0.7 partial |
| **VisionDetectorExpert** | Medium **only when detector elements carry caption text**; `0.0` when captioning is off (a bare box has no text to match an NL target) | match captioned detector icon elements against the target | 0.5–0.7 |
| **PlaywrightDomExpert** | High only when active window is a browser **and** Playwright MCP connected | query DOM/a11y snapshot via the MCP client for a matching element → coords | 0.85 |
| **VisionLLMExpert** (escalation) | Always applicable, lowest base priority (cost) | `VisionModel.locate(image, target, region)` → physical px | 0.6–0.8 (from model "found") |

Notes:
- **ExplicitReferenceExpert + TextExpert wrap today's `resolve()`** branches and attach
  a confidence — no logic duplication. This is what makes the takeover safe: the
  existing behavior is preserved as the high-priority path.
- **UIAExpert** reads controls already injected into the `ScreenRepresentation`
  (from `uia_controls.py`); it does not re-walk the tree, so it is cheap. (A future
  version could query the live tree; YAGNI now.)
- **PlaywrightDomExpert** and **UIAExpert** report `applicability == 0.0` when their
  backend is unavailable (non-Windows, MCP not connected) and never block.
- **VisionLLMExpert** is the only expert needing `query.image`; the router lazily
  captures the screenshot just before invoking it.

### Router policy (`router.py`) — hybrid

```
resolve(query) -> GroundingResult:
  1. HEURISTIC PHASE (cheap, no LLM, no screenshot):
     - Score every expert via applicability(query); drop zeros.
     - Sort by (applicability desc, default-priority).
     - For each NON-vision expert in order:
         cand = expert.ground(query)          # wrapped: errors → None
         append expert.name to `tried`
         if cand and cand.confidence >= threshold:
             return GroundingResult(cand)      # SHORT-CIRCUIT
         track best cand seen so far
  2. ESCALATION PHASE (only if no candidate cleared threshold):
     - if grounding_escalate_to_vision and VisionLLM not yet tried:
         lazily capture screenshot into query.image
         cand = VisionLLMExpert.ground(query)
         escalated = True
         compare against best-so-far
  3. ARBITRATION:
     - pick the highest-confidence candidate among all collected
     - return it even if below threshold (best available); None if none found
```

Two knobs: `grounding_confidence_threshold` (short-circuit bar, default **0.6**) and
`grounding_escalate_to_vision` (default true). The threshold is set so that the
cheap, reliable paths all clear it — Explicit (1.0), exact text (0.9), UIA
(0.7/0.95), and substring text (0.6) short-circuit without any vision call — while
escalation fires only for genuinely weak matches (e.g. a 0.5 captioned-detector
guess) or no match at all. The heuristic phase is **zero-LLM, zero-screenshot** for
the common case, so the takeover adds no latency to paths that already work.

### Data flow

```
Worker LLM
  │  click("蓝色的提交按钮")        ← takeover handles NL directly
  │  — or — ground("...") → click("x,y")   ← explicit decouple
  ▼
action tool → ground_target(rep, target)
  ▼
GroundingRouter.resolve(GroundingQuery)
  │  heuristic: Explicit → Text → UIA → Detector → Playwright
  │  (first ≥ threshold wins; else…)
  │  escalate: VisionLLM.locate(screenshot) → physical px
  ▼
GroundingCandidate(x, y, confidence, expert, element)
  ▼
executor.click(x, y, ui_element=element)   ← UIA action channel still applies
```

### Integration seam (`router.py`)

```python
def ground_target(rep, target, window=None):
    """Single seam used by the action tools. Best-effort; falls back to resolve()."""
    if not settings.grounding_enabled:
        return _from_marked(rep.resolve(target))      # legacy path, unchanged
    try:
        result = get_router().resolve(GroundingQuery(target, rep, window))
        if result.candidate:
            c = result.candidate
            return (c.x, c.y, c.element)
    except Exception:                                  # router must never break a click
        logger.warning("grounding router failed; falling back to resolve()", exc_info=True)
    return _from_marked(rep.resolve(target))           # fallback on miss or error
```

`ground_target(rep, target, window=None) -> Optional[Tuple[int,int,UIElement]]`.

### Tool wiring (full takeover, minimal diff)

`ClickTool`/`TypeTool`/`DragTool`/`ScrollTool`/`LongPressTool` currently call
`rep.resolve(target)` and read `.element.bbox`. They switch to `ground_target`:

- before: `resolved = rep.resolve(target); cx,cy = center(resolved.element.bbox); executor.click(cx,cy, ui_element=resolved.element)`
- after: `g = ground_target(rep, target); if g is None: return "Error: could not resolve target '<target>'"; cx,cy,el = g; executor.click(cx,cy, ui_element=el)`

`_resolve_center` (drag end / scroll target) routes through `ground_target` too. The
error message and synthetic-coordinate path are unchanged — `"x,y"` still works via
ExplicitReferenceExpert.

### Semantic `ground()` tool (`agent/tools.py`)

```python
name = "ground"
def forward(self, target: str) -> str:
    rep = <perceive current screen>
    g = ground_target(rep, target, window=<active window>)
    if g is None:
        return f"未能定位「{target}」"
    x, y, _ = g
    _record_step(TrajectoryStep(tool="ground", target=target, coords=(x, y)))
    return f'候选坐标: ({x},{y})  ← 可直接用 click("{x},{y}")'
```

The LLM can either click semantically directly (`click("蓝色提交按钮")`, takeover
resolves it) or explicitly ground-then-act (`ground("...")` → `click("x,y")`),
matching Agent-S's "describe what, router finds where." The tool is registered in the
agent toolset alongside the existing tools.

## Configuration & gating

`config.py` (gated layer, defaults consistent with "on, full takeover"):

```python
grounding_enabled: bool = True                  # GROUNDING_ENABLED
grounding_confidence_threshold: float = 0.6     # GROUNDING_CONFIDENCE_THRESHOLD
grounding_escalate_to_vision: bool = True       # GROUNDING_ESCALATE_TO_VISION
```

Also documented in `.env.example`, the README config table, and a CLAUDE.md
conventions bullet. No further sub-flags — YAGNI.

## Error handling (best-effort, project convention)

- Every `expert.ground()` is wrapped → exception becomes `None`. The router never raises.
- `ground_target()` wraps the whole router call and **falls back to `rep.resolve()`**
  on disable or any error — worst case is exactly today's behavior.
- A miss returns `None` → tools emit the existing `"Error: could not resolve
  target '<target>'"` message. No silent failures: low-confidence escalation and
  fallbacks are logged at WARNING/DEBUG.

## Coordinate space

Every expert returns physical-pixel centers. Text/Explicit/UIA/Detector read bboxes
already physical in the `ScreenRepresentation`; VisionLLMExpert uses
`normalized_to_absolute` (already physical). The executor divides by DPI scale at the
click boundary, unchanged. `element` is threaded through so the UIA action channel
still fires.

## Testing (no real models/screen — inject fakes, mirroring detector/memory test style)

- `test_grounding_models.py` — dataclass defaults/invariants.
- `test_grounding_experts.py` — each expert with a stub `ScreenRepresentation`/registry:
  Explicit (ID + coord), Text (exact vs substring confidence), UIA (match / partial /
  none off-Windows), Detector (icon match), Playwright (mocked MCP → coords;
  unavailable → None), VisionLLM (fake `VisionModel.locate`).
- `test_grounding_router.py` — the policy: heuristic short-circuit (high-conf expert
  wins, no vision call), escalation fires only when all < threshold, arbitration picks
  max-confidence, all-miss → None, an expert that raises is skipped.
- `test_grounding_integration.py` — `ground_target`: enabled routes through router;
  disabled and router-error both fall back to `resolve()`; `element` threaded through.
- `test_agent_tools.py` (extend) — `GroundTool` returns the coordinate string and
  records a step; `ClickTool` still works through the new seam (mock router/executor).

Run: `pytest tests/test_grounding_*.py -q` and `pytest -m "not integration" -q`.

## Reused existing code

- `ScreenRepresentation.resolve()` / `ElementRegistry.get_by_text()` — back the
  Explicit + Text experts (no duplication).
- `VisionModel.locate` + `normalized_to_absolute` (`agent/vision.py`) — back the
  Vision LLM expert; already returns physical pixels.
- `perception/uia_controls.py` injection — UIAExpert reads controls already in the rep.
- `McpManager`/`McpClient` (`mcp/`) — PlaywrightDomExpert proxies through the live client.
- `ActionExecutor` UIA action channel + DPI scaling — unchanged; consumes the threaded
  `element`.
- Best-effort/gated-layer convention from `planning/`/`memory/`/`recovery/`.

## Out of scope (future)

- A dedicated coordinate-prediction grounding *model* (e.g. UGround) as a new heavy
  dependency — not added; the Vision LLM expert covers semantic localization.
- Live UIA tree re-walk inside UIAExpert (reads injected controls only for now).
- Learned/auto-tuned routing or per-expert confidence calibration.
- Phase 3 (experience memory + reflection) and Phase 4 (Behavior Best-of-N).
