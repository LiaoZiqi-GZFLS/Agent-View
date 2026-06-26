# UI-TARS Grounding Expert + Kimi-VL `look` Backend — Design

**Date:** 2026-06-26
**Status:** Approved (pending spec review)

## Goal

Enhance Agent-Controller's visual capability with two local models, both served
behind a local **OpenAI-compatible HTTP endpoint** (vLLM / SGLang / LMDeploy):

1. **UI-TARS-1.5** as a new **grounding expert** in the Mixture-of-Grounding
   layer — a high-precision "natural-language target → screen coordinate"
   specialist that the router prefers over the generic vision LLM.
2. **Kimi-VL** as the backend for the existing `look` vision-fallback tool —
   achieved by **configuration only** (no new code), by pointing the existing
   `VISION_*` settings at a local Kimi-VL endpoint.

**Net invariant:** with all new switches at their defaults (UI-TARS disabled),
behavior is **byte-for-byte identical to today**.

## Non-Goals

- Not an end-to-end UI-TARS agent loop. UI-TARS is used *only* for grounding
  (pure target→coordinate), never to drive actions directly. The architecture's
  "perception markup → text LLM → action" philosophy is preserved.
- Not DeepSeek-OCR (deferred; PaddleOCR remains the OCR backend).
- Not replacing the generic `VisionLLMExpert`; the two coexist.

## Background: where this plugs in

The `grounding/` layer (Phase 2, Mixture-of-Grounding) maps a target reference
to physical-pixel coordinates via confidence-driven expert routing
(`grounding/experts.py`, `grounding/router.py`).

`GroundingRouter.resolve` runs in two phases:

- **Heuristic phase** — non-vision experts (explicit / text / uia / detector /
  playwright), sorted by `applicability` descending, no screenshot. First
  candidate whose `confidence >= grounding_confidence_threshold` (default
  **0.6**) short-circuits and returns.
- **Escalation phase** — only if nothing cleared the threshold. The router
  lazily captures a screenshot into `query.image`, then runs the `is_vision`
  experts, again sorted by `applicability` descending. First candidate that
  clears the threshold short-circuits. Otherwise arbitration returns the highest-
  confidence candidate seen (or None).

Today the only vision expert is `VisionLLMExpert` (`is_vision=True`,
`applicability` 0.1, candidate confidence 0.7), wrapping `VisionModel.locate()`.

**The `look` tool** (`agent/vision.py::VisionModel`) is a separate, on-demand
multimodal fallback wired through `litellm.completion`. Both `look` and
`VisionLLMExpert` read `settings.vision_model` / `vision_api_key` /
`vision_base_url`.

## Architecture decision

**Approach A (chosen):** A dedicated `UiTarsExpert` that reuses `VisionModel`'s
image-encode + litellm transport but supplies its own UI-TARS-tuned prompt and
its own coordinate parser. Model-specific quirks (the 0-1000 normalized vs
absolute-pixel coordinate ambiguity) are isolated in a pure-function module
(`grounding/uitars.py`) that is unit-testable without any model.

Rejected: (B) bolting a "uitars mode" onto the generic `VisionModel` — couples
two things that should stay independent and is harder to test. (C) a full
alternative grounding path — violates the project philosophy.

## Components

### New file: `src/agent_controller/grounding/uitars.py`

Pure functions, no model dependency:

- `build_uitars_prompt(target: str) -> str`
  Builds the UI-TARS grounding instruction asking the model to locate `target`
  and output its center coordinate.

- `parse_uitars_coords(raw: str, image_size: tuple[int, int], coord_space: str) -> Optional[tuple[int, int]]`
  Extracts the first coordinate pair from the model's raw text and maps it to
  **absolute physical pixels**. Returns `None` if no coordinate can be parsed.

  **Extraction** (try in order, take the first numeric pair found):
  1. `click(start_box='(x,y)')` / `start_box='(x,y)'` style,
  2. `<|box_start|>(x,y)<|box_end|>` style,
  3. JSON `{"x": .., "y": ..}`,
  4. a bare `(x, y)` or first two numbers in the string.

  **Mapping** by `coord_space`, with `(W, H) = image_size`:
  - `normalized_1000`: `x_abs = round(x / 1000 * W)`, `y_abs = round(y / 1000 * H)`
  - `normalized_1`:    `x_abs = round(x * W)`,        `y_abs = round(y * H)`
  - `absolute`:        `x_abs = round(x)`,            `y_abs = round(y)`

  **Defensive auto-detect** (guards version ambiguity), applied when
  `coord_space == "normalized_1000"`:
  - if either parsed value `> 1000` → treat as `absolute` (clearly pixels),
  - else if both parsed values `<= 1.0` → treat as `normalized_1`.

### Modified: `src/agent_controller/agent/vision.py`

- Expose a public `complete(image: Image.Image, prompt: str) -> str` that is the
  current `_complete` body. Keep `_complete` as a thin alias delegating to
  `complete` so existing internal callers and tests are unaffected. This lets
  the UI-TARS expert reuse image encoding + the litellm call with its own prompt
  without touching the generic `describe` / `locate` paths.

### Modified: `src/agent_controller/grounding/experts.py`

Add `UiTarsExpert(GroundingExpert)`:

- `name = "uitars"`, `is_vision = True`.
- `__init__(self, model_name=None, base_url=None, api_key=None, coord_space=None,
  confidence=None, applicability=None, enabled=None, vision_factory=None)` —
  each `None` field reads the corresponding setting (see Settings). The
  `vision_factory` seam lets tests inject a fake `VisionModel`.
- `applicability(query) -> float`: returns `self._applicability` (default from
  `grounding_uitars_applicability`, **0.2**) when `enabled` is true **and**
  `model_name` is non-empty; otherwise `0.0`. It does not depend on the target
  string (UI-TARS handles any NL target), beyond returning 0.0 for empty input.
- `ground(query) -> Optional[GroundingCandidate]`:
  - if `query.image is None` → return `None` (router supplies it in escalation),
  - `prompt = build_uitars_prompt(query.target)`,
  - `raw = self._vision().complete(query.image, prompt)`,
  - `coords = parse_uitars_coords(raw, query.image.size, self._coord_space)`,
  - if `coords is None` → `None`,
  - else `GroundingCandidate(x, y, self._confidence, self.name)` (no `element`;
    like `VisionLLMExpert`, this routes the click through pyautogui).
  - Any exception → log at debug, return `None`.
- `_vision()`: returns `self._vision_factory()` if provided, else constructs
  `VisionModel(model=self._model_name, api_key=self._api_key, base_url=self._base_url)`.

Update `default_experts()` to insert `UiTarsExpert()` **immediately before**
`VisionLLMExpert()` in the returned list.

### Modified: `src/agent_controller/config.py`

Add (placed next to the existing `grounding_*` settings):

```python
grounding_uitars_enabled: bool = False         # GROUNDING_UITARS_ENABLED
grounding_uitars_model: str = ""               # served UI-TARS model name
grounding_uitars_base_url: str = ""            # OpenAI-compatible endpoint
grounding_uitars_api_key: str = ""
grounding_uitars_coord_space: str = "normalized_1000"  # normalized_1000 / normalized_1 / absolute
grounding_uitars_confidence: float = 0.85      # candidate confidence (must be >= threshold to short-circuit)
grounding_uitars_applicability: float = 0.2    # router try-order weight (> VisionLLMExpert's 0.1)
```

### Modified: `.env.example`, `README.md`, `CLAUDE.md`

- `.env.example`: a `GROUNDING_UITARS_*` block (disabled by default) and a
  commented Kimi-VL recipe near the `VISION_*` block.
- `README.md`: note UI-TARS grounding expert (opt-in) and the Kimi-VL `look`
  recipe.
- `CLAUDE.md`: extend the Mixture-of-Grounding bullet to describe `UiTarsExpert`
  and the coordinate-space handling.

## Kimi-VL backend (Feature 2) — configuration only

No code change. To route `look` (and the generic `VisionLLMExpert`) through a
local Kimi-VL OpenAI-compatible endpoint, set:

```
VISION_MODEL=openai/<kimi-vl-model-name>
VISION_BASE_URL=http://localhost:8000/v1
VISION_API_KEY=<token-or-blank>
```

Documented in `.env.example` and `README.md`.

## Data flow (UI-TARS)

```
click("提交按钮")
 → ground_target(rep, "提交按钮", window)
   → GroundingRouter.resolve
     → heuristic phase: explicit/text/uia/detector/playwright all < 0.6
     → escalation phase: lazily capture screenshot → query.image
         → UiTarsExpert (applicability 0.2, tried first)
             build_uitars_prompt → VisionModel.complete(image, prompt) → raw
             parse_uitars_coords(raw, image.size, "normalized_1000") → (x,y) physical
             GroundingCandidate(x, y, 0.85, "uitars")   # 0.85 >= 0.6 → short-circuit
         → VisionLLMExpert NOT run (short-circuited)
     → (x, y, element=None)
 → executor clicks (x,y) via pyautogui
```

If UI-TARS returns `None` (parse miss / HTTP error), the router continues to
`VisionLLMExpert` as the fallback.

## Error handling & invariants

- `grounding_uitars_enabled = False` (default) ⇒ `applicability` returns `0.0`
  ⇒ the expert is filtered out before any phase ⇒ **today's behavior unchanged**.
- Empty `grounding_uitars_model` ⇒ `applicability` `0.0`.
- Any failure inside `ground` (no image, HTTP error, unparseable response) ⇒
  returns `None`. The router additionally wraps every expert in `_safe_ground`.
  Best-effort throughout; a grounding failure never breaks the running task —
  `ground_target` ultimately falls back to `rep.resolve()`.

## Testing

### New: `tests/test_grounding_uitars.py` (no model load)

- `parse_uitars_coords` maps correctly for `normalized_1000`, `normalized_1`,
  and `absolute`.
- Auto-detect: under `normalized_1000`, a value `> 1000` is treated as
  `absolute`; values `<= 1.0` treated as `normalized_1`.
- Extraction handles `(500,300)`, `click(start_box='(500,300)')`,
  `<|box_start|>(500,300)<|box_end|>`, and JSON `{"x":500,"y":300}` — all yield
  the same mapped point.
- Unparseable input → `None`.
- `build_uitars_prompt(target)` contains the target text.

### Modified: `tests/test_grounding.py`

- `UiTarsExpert.applicability`: `0.0` when disabled or model empty; configured
  value (0.2) when enabled with a model.
- `UiTarsExpert.ground`: with an injected `vision_factory` returning a canned raw
  string and a `query.image` of known size → `GroundingCandidate` with the mapped
  coordinates and `confidence == grounding_uitars_confidence`; with
  `query.image is None` → `None`.
- `default_experts()` includes `UiTarsExpert` positioned before `VisionLLMExpert`.
- Router escalation: a configured `UiTarsExpert` returning confidence 0.85
  short-circuits; a spy `VisionLLMExpert` is **not** invoked.

### Modified: `tests/test_vision.py`

- `VisionModel.complete(image, prompt)` exists, is public, and returns the
  model's text (delegation verified by monkeypatching `litellm.completion`).

### Settings defaults

- `grounding_uitars_enabled is False`, `grounding_uitars_coord_space ==
  "normalized_1000"`, `grounding_uitars_confidence == 0.85`,
  `grounding_uitars_applicability == 0.2`.

### Run

```bash
pytest tests/test_grounding_uitars.py tests/test_grounding.py tests/test_vision.py -q
pytest -m "not integration" -q   # full suite, no regressions
```

## Reused existing code

- `GroundingExpert` / `GroundingCandidate` / `GroundingQuery` contracts —
  unchanged.
- `GroundingRouter` two-phase policy, `_safe_ground`, lazy screenshot capture,
  `ground_target` fallback — unchanged; the new expert is just another entry in
  `default_experts()`.
- `VisionModel` image encoding + litellm transport — reused via the new public
  `complete`.
- `look` tool and `VISION_*` settings — reused as-is for Kimi-VL.

## Risks & mitigations

| Risk | Mitigation |
|---|---|
| UI-TARS-1.5 coordinate space differs from assumed 0-1000 | Configurable `coord_space` + defensive auto-detect in `parse_uitars_coords`. |
| Model returns an action wrapper, not bare coords | Extraction tries multiple known UI-TARS output formats, then any numeric pair. |
| Vision latency on the hot path | Expert is `is_vision` → runs only in the escalation phase, never in the heuristic phase. |
| New expert breaks today's behavior | Default-off (`enabled=False`) ⇒ `applicability` 0.0 ⇒ filtered out entirely. |
| `confidence` set below `threshold` by config | Then both vision experts run and arbitration picks the max — UI-TARS (0.85) still wins over VisionLLM (0.7). |
```