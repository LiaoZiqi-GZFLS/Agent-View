# CLAUDE.md

This file provides guidance to Claude Code (claude.ai/code) when working with code in this repository.

## What this is

A general-purpose desktop-automation SDK that turns screen pixels into **text markup a text-only LLM can read and act on**. OCR + visual element detection produce a list of ID-tagged elements; the LLM emits actions referencing those IDs/text/coords; the action layer resolves references to real coordinates and drives mouse/keyboard. Multimodal LLMs are only a fallback for understanding image content. Not a browser plugin — it targets arbitrary desktop apps. Currently verified on Windows only.

## Commands

```bash
pip install -e .                      # editable install (src/ layout; entry point: python -m agent_controller.cli)
pip install -r requirements.txt       # full deps incl. ultralytics, easyocr, paddleocr

pytest -q                             # run tests (integration tests auto-skip without weights)
pytest -m "not integration"           # explicitly exclude weight-dependent tests
pytest -m integration -q              # run real-inference tests (needs weights present)
pytest tests/test_omniparser.py -q    # single file
pytest tests/test_omniparser.py::test_detect_with_caption_sets_text   # single test

python -m agent_controller.cli "打开计算器，计算 1 + 1"   # run the agent
python examples/calculator_example.py                     # same flow as a script
python scripts/download_omniparser_weights.py             # fetch YOLO detect weights (~36MB) into weights/
python scripts/download_omniparser_weights.py --caption   # also fetch Florence-2 caption weights (~900MB)
```

The package lives under `src/agent_controller/` — work through the editable install, not the source path directly. Config is via `.env` (see `.env.example`), loaded by `pydantic-settings` into `agent_controller.config.settings`. `LLM_API_KEY` is required to run the agent.

## Architecture

Four layers, each independently swappable. Data flows one direction:

```
perception/  → representation/ → (LLM) → action/
screenshot+OCR+detect   ID tagging + markup        resolve ref → click/type
```

- **perception/** — `get_screen_representation()` in `perception/__init__.py` is the pipeline hub: screenshot (mss, with retry) → detector + OCR → IoU dedup → `ScreenRepresentation`. `perceive_screen()` returns its markup string. Helpers: `window.py` (active-window/screen-size context, win32-based) and `compare.py` (`images_differ` for pre/post-action screenshot verification, not yet wired into the action tools).
- **representation/** — `ElementRegistry` assigns deterministic type-prefixed IDs (`btn_1`, `input_1`, `txt_1`...). `ScreenRepresentation.resolve()` maps an LLM reference back to an element.
- **action/** — `ActionExecutor` wraps pyautogui/pyperclip; `launch_app`, clipboard, retry.
- **agent/** + **cli.py** — smolagents `CodeAgent` with `Screenshot/Click/Type/Press/LaunchApp` tools, driven by `LiteLLMModel` (any litellm provider).

### Conventions that matter across files

- **Bbox is always `(left, top, width, height)`** in physical pixels, end to end. Detectors, OCR, dedup, and markup all assume this tuple shape.
- **Backend selection is pluggable via lazy import.** `get_detector(backend)` (detector.py) and `get_ocr_engine()` (ocr.py) switch on a settings string (`mock`/`opencv`/`omniparser`, `easyocr`/`paddleocr`) and import the heavy impl only when chosen. Add a new backend by adding a branch here — don't import torch/ultralytics at module top level.
- **Heavy models load lazily on first use.** `IconDetector`/`IconCaptioner` (`perception/detectors/`) hold a path and only construct the model on the first `detect`/`caption` call, raising an actionable `RuntimeError` (pointing at `download_omniparser_weights.py`) when weights/packages are missing. Tests construct these detectors and inject `_FakeDetector`/`_FakeCaptioner` without touching real models.
- **Deterministic element IDs.** `ElementRegistry.assign_ids` sorts elements top-to-bottom (y quantized into 20px bands) then left-to-right before numbering, so the same layout yields the same IDs regardless of detector order. The registry resets every call — each screenshot is an independent observation, IDs are not stable across screenshots.
- **Reference resolution priority** (`ScreenRepresentation.resolve`): element ID → `"x,y"` coordinate (synthetic element) → exact text → substring text.
- **Physical→logical coordinate scaling.** mss captures physical pixels; pyautogui clicks in logical coords. `CoordinateScaler` (action/scaling.py) measures the ratio (e.g. 1.5 at 150% DPI) and `ActionExecutor` divides every coordinate by it before clicking. Detection bboxes stay physical; conversion happens only at the click boundary. Scaler is detected lazily on first coordinate action and falls back to identity (1.0) on any error.
- **Dedup keeps the richer element.** `deduplicate_elements` (merge.py) drops boxes with IoU > 0.6 against a kept one; priority is text-bearing first, then higher confidence. This is how OCR text regions and visual detections of the same widget get merged.
- **Soft degradation in OmniParser.** Detection (YOLO) always runs; captioning (Florence-2) is optional and, on failure, logs a warning and degrades to detection-only rather than failing the call. Florence-2 forces `attn_implementation="sdpa"` to avoid a flash_attn dependency on Python 3.13.
- **Captioning needs an isolated env.** Florence-2's vendored remote code is incompatible with `transformers >= 4.50` (KV-cache format change). Enabling caption (`OMNIPARSER_ENABLE_CAPTION=true`) requires a dedicated venv pinned to `transformers==4.49.0` via `requirements-caption.txt` — do not pin 4.49 globally. Run with `HF_HUB_OFFLINE=1` once weights are local. Detection-only needs none of this.
- **动作生效验证（best-effort）.** `ClickTool`/`TypeTool` 在 `settings.verify_actions`（默认 `true`）开启时，动作前后各截一次屏（复用 `perception._capture_screen`），用 `compare.images_differ` 判断屏幕是否变化，把结论子句（`agent/verify.py` 的 `describe_change`）追加到返回字符串供 LLM 判断（错误恢复 Level 3，只报告不自动重试）。截图/对比失败只降级为「could not verify」，绝不掩盖动作已执行。`PressTool`/`LaunchAppTool` 不接入（生效语义模糊）。

## Testing notes

- Integration tests are marked `@pytest.mark.integration` and `skipif` weights are absent — `pytest -q` is safe without downloading models.
- Detector/captioner tests inject fakes onto `det._detector` / `det._captioner` after construction; follow this pattern rather than mocking torch.
- The `mock` detector backend gives deterministic elements for smoke tests with zero model deps.
