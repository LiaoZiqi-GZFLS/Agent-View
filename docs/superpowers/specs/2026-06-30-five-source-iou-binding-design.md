# Five-Source IOU Spatial Binding — Design

**Date:** 2026-06-30  
**Status:** Approved (design); pending implementation plan  
**Topic:** Fuse five perception sources (OmniParser, UI-TARS, UIA, OCR, OpenCV contours) via IOU spatial binding, add QR-code detection, and support two-phase reasoning.

## Goal

Upgrade the perception pipeline from a single synchronous pass into a **two-layer, best-effort fusion system**:

1. **Layer 1 (fast path)** runs detector + OCR + UIA + QR-code detection synchronously and immediately produces a `ScreenRepresentation` so the agent can start reasoning.
2. **Layer 2 (async enhancement)** runs UI-TARS element/click-point detection and OpenCV container contour detection in the background, then binds their results back into the existing elements via IOU spatial matching.

The final representation supports:
- `parent_id` on child elements pointing to the innermost enclosing container.
- `meta["click_point"]` on button/icon elements when UI-TARS provides a better click location than the bbox center.
- New `qrcode` and `container` element types.

Two-phase reasoning is enabled: the agent reasons on Layer 1 as soon as it is ready, then re-reasons on the enhanced Layer 2 result once available.

## Non-negotiable constraints

- **Bbox is always `(left, top, width, height)` in physical pixels**, end to end.
- **Backward compatibility:** `UIElement` defaults keep existing behavior unchanged when new fields are not populated.
- **Best-effort:** any Layer 2 failure must never block Layer 1 or break the running task.
- **Child-to-container binding must attach to the innermost container**, not the outermost window.

## Binding decisions (confirmed with user)

1. **Latency model:** Layered best-effort. Layer 1 returns immediately; Layer 2 enhances asynchronously.
2. **Two-phase reasoning:** Layer 1 triggers a first reasoning pass; Layer 2 completion triggers a second reasoning pass for complete actions.
3. **OpenCV noise filtering:** Use all four filters (area, aspect ratio, edge strength, internal-element validation). Prefer false negatives over false positives.
4. **Container representation:** Add `parent_id: Optional[str]` to `UIElement`; containers themselves are regular `UIElement` objects with `type="container"`.
5. **Click-point priority:** For `button`/`icon` elements, prefer UI-TARS `click_point`; for `input`/`text`/UIA elements, use bbox center or UIA action logic.
6. **Binding order:** Sort candidate containers by **enclosing area from small to large** so children bind to the innermost panel.
7. **QR code detection:** Run in Layer 1, inject as `type="qrcode"` elements, confidence ~0.95.

## Architecture

```
screenshot (physical pixels)
│
├─► preprocessing ──► work_image + inv_factor
│
├─► Layer 1 (sync)
│   ├─ detector ──► visual elements (scaled back by inv)
│   ├─ OCR ──► text regions (scaled back by inv)
│   ├─ UIA controls ──► native controls
│   ├─ QR code detector ──► qrcode elements
│   └─ IoU dedup ──► ScreenRepresentation v1
│       └─► LLM first reasoning pass
│
└─► Layer 2 (async, best-effort)
    ├─ UI-TARS ──► (bbox, click_point, type_hint) list
    ├─ OpenCV contours ──► container candidates
    │       └─ area + aspect + edge + internal-element filters
    └─ spatial binding
        ├─ bind UITARS click_point to existing button/icon elements (IoU ≥ 0.75)
        ├─ add container elements that pass filters
        └─ assign parent_id by smallest enclosing container first
            └─► ScreenRepresentation v2
                └─► LLM second reasoning pass (if still pending)
```

## Data model changes

### `UIElement`

```python
@dataclass
class UIElement:
    type: str
    bbox: Tuple[int, int, int, int]
    confidence: float
    text: str = ""
    state: str = ""
    parent_id: Optional[str] = None          # NEW: id of innermost container
    meta: Dict[str, Any] = field(default_factory=dict)  # NEW: e.g. {"click_point": (x, y)}
```

- All new fields have safe defaults so existing construction sites continue to work.
- `parent_id` is populated by Layer 2 binding.
- `meta["click_point"]` is populated only when UI-TARS provides a binding.

### `ScreenRepresentation`

No schema change required. Enhancement updates the existing `marked` list in place.
Optional: add `version: int = 1` to distinguish v1 (Layer 1) from v2 (Layer 2 enhanced); default keeps current behavior.

## Layer 1: fast path

Responsibilities and integration points:

1. **Keep existing flow**: screenshot → preprocess → detector → OCR (active-window crop) → UIA injection → `deduplicate_elements`.
2. **Add QR code detection** after UIA injection, before deduplication.
   - Use `cv2.QRCodeDetector` on the `work_image`.
   - For each detected QR code, create `UIElement(type="qrcode", bbox=..., text=decoded, confidence=0.95)`.
   - Scale bbox back to physical pixels with `scale_bbox(..., inv)`.
   - If detection fails, return `[]`.
3. **Return `ScreenRepresentation v1`** immediately.

The QR-code step is gated by `perception_qrcode_enabled` (default `true`). When disabled, Layer 1 is byte-for-byte identical to today aside from the new dataclass defaults.

## Layer 2: async enhancement

Layer 2 is executed concurrently with the agent's first reasoning pass. A small task runner (thread pool or `asyncio.to_thread`) runs UI-TARS and OpenCV work in parallel, then applies binding.

### 2.1 UI-TARS binding

- Input: raw or capped screenshot, plus the current `ScreenRepresentation v1`.
- Run `GroundingRouter` / `UiTarsExpert` style inference to obtain element boxes and click points.  
  Reuse existing `uitars.py` prompt/parse utilities where possible.
- For each existing element with `type in {"button", "icon"}`:
  - Find the UI-TARS box with maximum IoU.
  - If `max_iou >= 0.75`, copy UI-TARS click point into `element.meta["click_point"]`.
- Optional: if UI-TARS reports a box that does not overlap any existing element (`max_iou < 0.5`), add a new `UIElement(type="element", confidence=0.55, meta={"click_point": ...})`.  
  This is gated by `perception_uitars_add_new_elements` (default `false`) to avoid hallucinations.

### 2.2 OpenCV container detection

- Convert `work_image` to grayscale and run Canny edge detection.
- `cv2.findContours` → `cv2.boundingRect` to produce candidate `(x, y, w, h)` boxes.
- Convert to physical pixels via `scale_bbox(..., inv)`.
- Apply filters (all must pass):
  - **Area**: `0.001 <= bbox_area / screen_area <= 0.80`.
  - **Aspect ratio**: `0.1 <= w/h <= 10.0`.
  - **Edge strength**: at least 30% of the candidate's perimeter pixels are Canny edges.
  - **Internal-element validation**: the candidate contains at least one non-container element from v1.
- Each survivor becomes `UIElement(type="container", bbox=..., confidence=0.6, text="")`.

Thresholds are configurable via `perception_container_min_area_ratio`, `perception_container_max_area_ratio`, `perception_container_min_aspect`, `perception_container_max_aspect`, `perception_container_min_edge_ratio`.

### 2.3 Container-child binding

1. Collect all `container` elements.
2. Sort them by **enclosing area ascending** (smallest first).
3. For each non-container element:
   - Iterate containers in sorted order.
   - If the element's bbox is fully inside the container bbox (or IoU ≥ 0.5 with the container), set `element.parent_id = container.id` and stop.
4. If no container matches, `parent_id` stays `None`.

This guarantees that a button inside a dialog inside the main window binds to the dialog, not the window.

## Formatter / agent contract

The formatter renders `parent_id` by grouping or indenting children under their container. Example:

```
[container_1] container at (100,100,400,300)
  [btn_3] button "OK" at (250,320,60,30)
  [txt_1] text "Name" at (120,150,80,20)
[qr_1] qrcode "wifi:..." at (500,500,120,120)
```

Exact formatting is left to the implementation plan; the spec only requires that:
- `parent_id` is populated correctly.
- Formatter can opt to render it.
- Grounding layer uses `click_point` from `meta` when present for `button`/`icon` targets.

## Configuration

Add to `src/agent_controller/config.py` (and `.env.example`):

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

When all new flags are off, the pipeline reverts to the pre-feature behavior.

## Error handling

- QR detection failure → skip, no `qrcode` elements.
- UI-TARS failure → no click-point metadata, no new elements.
- OpenCV contour failure → no container elements, no `parent_id`.
- Binding failure → leave existing elements unchanged.
- Any Layer 2 crash is logged and swallowed; v1 remains valid.

## Two-phase reasoning contract

The orchestration layer (outside perception) observes two events:
1. `representation_v1_ready(rep)` — start first reasoning pass.
2. `representation_v2_ready(rep)` — if the first pass has not yet committed to action execution, replace its input with v2 and trigger second reasoning pass.

If v2 arrives after action execution has started, v2 is stored for the next screenshot cycle or next subtask.

The exact orchestration hook (callback vs. future vs. queue) is left to the implementation plan, but it must not block Layer 1.

## Testing

### Unit tests

- `tests/test_qrcode_detection.py`
  - Synthetic QR code image → one `qrcode` element with correct text.
  - Missing QR → empty list.
  - Bad image → no exception.
- `tests/test_container_filter.py`
  - Area filter rejects too-small / too-large boxes.
  - Aspect-ratio filter rejects extreme shapes.
  - Edge-strength filter rejects low-structure regions.
  - Internal-element filter rejects empty rectangles.
- `tests/test_container_binding.py`
  - Nested containers: child binds to smallest enclosing container.
  - Overlapping but not containing containers: no binding.
  - Multiple children: each gets correct `parent_id`.

### Integration tests

- `tests/test_perception_layered.py`
  - Mock Layer 1 + fake Layer 2 sources → v1 has no `parent_id`, v2 has `parent_id` and `click_point`.
  - Verify Layer 1 returns before Layer 2 completes.
  - Verify all new flags off → output matches pre-feature baseline.

### Regression

- `pytest -m "not integration"` passes with no new failures when all new flags are off.
- Existing `test_perception.py` tests remain valid because new fields default safely.

## Out of scope (YAGNI)

- Multi-monitor-aware container detection.
- Cross-frame container tracking / persistent IDs.
- Re-running Layer 2 after the first v2.
- Training a custom contour classifier.
- Generalizing beyond Windows desktop (UIA is already Windows-only; other sources are platform-agnostic).
