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

Four perception→action layers, each independently swappable, data flowing one direction, plus a cross-cutting **memory/** layer that wraps a run:

```
perception/  → representation/ → (LLM) → action/
screenshot+OCR+detect   ID tagging + markup        resolve ref → click/type
                          memory/ (wraps the run: recall before, record on success)
```

- **perception/** — `get_screen_representation()` in `perception/__init__.py` is the pipeline hub: screenshot (mss, with retry) → detector + OCR → IoU dedup → `ScreenRepresentation`. `perceive_screen()` returns its markup string. Helpers: `window.py` (active-window/screen-size context, win32-based) and `compare.py` (`images_differ`, used by post-action verification in the action tools).
- **representation/** — `ElementRegistry` assigns deterministic type-prefixed IDs (`btn_1`, `input_1`, `txt_1`...). `ScreenRepresentation.resolve()` maps an LLM reference back to an element.
- **action/** — `ActionExecutor` wraps pyautogui/pyperclip; `launch_app`, clipboard, retry.
- **memory/** — action-memory layer (the `feature/action-memory` work). Records the step sequence of *successful* tasks and recalls them on similar tasks so the LLM can imitate a known-good path. `models.py` (`Trajectory`/`TrajectoryStep`), `store.py` (`MemoryStore`, JSON file at `settings.memory_path`), `recorder.py` (session recorder via a `ContextVar`), `runner.py` (`run_task`), `recall.py` (recall strategy + markup). See the memory convention below.
- **agent/** + **cli.py** — smolagents `CodeAgent` with `Recall/Screenshot/Click/Type/Press/LaunchApp` tools, driven by `LiteLLMModel` (any litellm provider). `cli.main` runs the task through `memory.run_task(agent, task)` (not `agent.run` directly) so the trajectory is recorded; `INSTRUCTIONS` tells the LLM to call `recall(task)` first.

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
- **动作生效验证（best-effort）.** `ClickTool`/`TypeTool` 在 `settings.verify_actions`（默认 `true`）开启时，动作前后各截一次屏（复用 `perception._capture_screen`），用 `compare.images_differ` 判断屏幕是否变化。`agent/verify.py` 出两种结果：`describe_change` 给 LLM 看的子句（追加到返回字符串，错误恢复 Level 3，只报告不自动重试），`classify_change` 给机器看的 `changed`/`unchanged`/`unverified`（写入轨迹步骤的 `outcome`）。截图/对比失败只降级为「could not verify」/`unverified`，绝不掩盖动作已执行。`PressTool`/`LaunchAppTool` 不接入（生效语义模糊）。
- **Action memory: record on success, recall on demand, everything best-effort.** `run_task` (memory/runner.py) sets a session `TrajectoryRecorder` on a `ContextVar`; each action tool pushes a `TrajectoryStep` via `_record_step` (a no-op when no recorder is active, so tools and tests work without a run wrapper). On success the trajectory is persisted; **failures are not recorded** (only known-good paths are remembered), and an **empty trajectory is skipped** so it can't overwrite a prior good path for the same task. `MemoryStore` (JSON) is bounded to 200 entries, replaces same-task entries with the latest, and reads a missing/corrupt file as empty. `RecallTool` uses `memory_recall_strategy` (`recent`/`similarity`, default `similarity`): `similarity` sorts by character bigram + Jaccard against the task description and returns the most relevant historical paths; `recent` keeps the v1 behavior (newest N trajectories, LLM self-selects). Gated by `settings.memory_enabled` (default `true`, path `memory/trajectories.json`, recall limit 5). `TrajectoryStep.coords`/`outcome` are recorded but unused in v1 — they make the model replay-ready for a future phase. No store/recall/record failure ever breaks the running task.
- **错误恢复 Level 4（checkpoint，会话内、顾问式）.** `recovery/` 与 `memory/` 平级、互不依赖：`CheckpointStack`（`recovery/stack.py`）经 contextvar 暴露，仅活在单次任务运行的内存里（不落盘）。`checkpoint(label)` 工具截当前屏 markup 压栈；`restore(label?)` 返回安全点 markup + 当前 markup 的对照供 LLM 重做该阶段（不自动点击）。动作工具复用 `classify_change` 的 outcome 经 `_note_recovery`/`CheckpointStack.note_outcome` 做连续 `unchanged` 计数，达 `recovery_stuck_threshold` 时在返回串追加 restore 建议（顾问式，沿用 Level 3「只报告不自动重试」）。会话边界由 `run_task`（`memory/runner.py`）统一承载 memory 与 recovery，各自独立开关；`RECOVERY_ENABLED=false` 整体旁路，任何失败不拖垮主任务。`unverified` 不计入卡住。`CheckpointStack` 的阈值在构造时注入，动作工具不直接读 settings。`Checkpoint.step_index` 记录打点时已见动作数。`restore` 指定 label 未命中直接报「未找到」、不静默回退。`memory` 与 `recovery` 互不 import。
- **代码执行与 Skill 系统.** Agent 内置 `RunCodeTool`（Python/Shell）和 `RunSkillTool`（调用预置 Skill）。代码执行受 `CODE_SANDBOX_MODE` 控制：`restricted`（默认，白名单模块，禁止网络与越界文件访问）、`confirm_each`（每次需用户确认）、`unrestricted`（完全开放，仅限可信环境）。`CODE_WORKING_DIR` 指定执行目录，`CODE_EXEC_TIMEOUT` 控制超时。`SKILL_ENABLED` 开关 Skill 系统；`SKILL_PATHS` 支持额外搜索路径（逗号分隔）；`SKILL_DEFAULT_TIMEOUT` 为 Skill 默认超时。外部 Skill 可放在 `.claude/skills/agent_controller/` 目录下作为入口点被自动发现。代码/SKILL 失败不拖垮主任务，按 best-effort 降级。

## Testing notes

- Integration tests are marked `@pytest.mark.integration` and `skipif` weights are absent — `pytest -q` is safe without downloading models.
- Detector/captioner tests inject fakes onto `det._detector` / `det._captioner` after construction; follow this pattern rather than mocking torch.
- The `mock` detector backend gives deterministic elements for smoke tests with zero model deps.
- Memory tests (`test_memory_*.py`) point `MemoryStore` at a `tmp_path` file and drive the recorder directly — no real screen or model needed. Tool/recorder integration relies on the `ContextVar` being unset by default, so action-tool tests need no memory setup.
