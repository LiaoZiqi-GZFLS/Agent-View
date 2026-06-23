# CLAUDE.md

This file provides guidance to Claude Code (claude.ai/code) when working with code in this repository.

## What this is

A general-purpose desktop-automation SDK that turns screen pixels into **text markup a text-only LLM can read and act on**. OCR + visual element detection produce a list of ID-tagged elements; the LLM emits actions referencing those IDs/text/coords; the action layer resolves references to real coordinates and drives mouse/keyboard. Multimodal LLMs are only a fallback for understanding image content. Not a browser plugin — it targets arbitrary desktop apps. Currently verified on Windows only.

## Commands

```bash
pip install -e .                      # editable install (src/ layout; entry point: python -m agent_controller.cli)
                                      # includes mcp / playwright / uiautomation from pyproject.toml
pip install -r requirements.txt       # core deps only (does not currently include mcp / playwright / uiautomation)

pytest -q                             # run tests (integration tests auto-skip without weights)
pytest -m "not integration"           # explicitly exclude weight-dependent tests
pytest -m integration -q              # run real-inference tests (needs weights present)
pytest tests/test_omniparser.py -q    # single file
pytest tests/test_omniparser.py::test_detect_with_caption_sets_text   # single test
pytest tests/test_skills_playwright.py tests/test_skills_uia.py tests/test_skills_context7.py -q  # MCP skill routing tests
pytest tests/test_skills_init.py tests/test_skills_compact.py tests/test_skills_context.py -q      # session-management skill tests
pytest tests/test_mcp_context7_server.py -q                           # Context7 MCP server tests (live API calls are integration)
pytest tests/test_mcp_host.py -q                                      # MCP host smoke test (requires mcp package)
pytest tests/test_code_*.py -q                                        # code/sandbox/tests tool tests

python -m agent_controller.cli "打开计算器，计算 1 + 1"   # run the agent
python -m agent_controller.cli init                       # generate or incrementally improve CONTROLLER.md
python -m agent_controller.cli init --overwrite           # regenerate CONTROLLER.md from scratch
python -m agent_controller.cli context                    # show current context usage and loaded skills
python examples/calculator_example.py                     # same flow as a script
python -m agent_controller.cli "读取 README.md，统计行数并输出"  # code + shell tools
python -m agent_controller.cli "运行 pytest tests/test_memory_store.py -v"  # run_tests tool
python scripts/download_omniparser_weights.py             # fetch YOLO detect weights (~36MB) into weights/
python scripts/download_omniparser_weights.py --caption   # also fetch Florence-2 caption weights (~900MB)
python -m agent_controller.mcp.host                       # expose Agent-Controller as an MCP server via stdio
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
- **memory/** — action-memory layer. Records the step sequence of *successful* tasks and recalls them on similar tasks so the LLM can imitate a known-good path. `models.py` (`Trajectory`/`TrajectoryStep`), `store.py` (`MemoryStore`, JSON file at `settings.memory_path`), `recorder.py` (session recorder via a `ContextVar`), `runner.py` (`run_task`), `recall.py` (recall strategy + markup).
- **agent/** + **cli.py** — smolagents `CodeAgent` with `Recall/Screenshot/Click/Type/Press/LaunchApp` tools, driven by `LiteLLMModel` (any litellm provider). `cli.main` runs the task through `memory.run_task(agent, task)` (not `agent.run` directly) so the trajectory is recorded; `INSTRUCTIONS` tells the LLM to call `recall(task)` first. The CLI also exposes subcommands `init`, `compact`, and `context` (and matching agent tools) for session management.
- **code/** — `CodeTool`/`ShellTool`/`ReadFileTool`/`WriteFileTool`/`RunTestsTool` expose local code execution to the agent. `code/` splits execution (`sandbox.py` with whitelist/jail), file I/O (`files.py` scoped to `CODE_WORKING_DIR`), and test running (`tests.py` parses pytest output).
- **skills/** — `SkillRegistry` loads built-in skills from `skills/builtin/` plus any paths in `SKILL_PATHS`. `SkillTool` lets the LLM invoke them by name.
- **mcp/** — two distinct MCP roles:
  1. **Built-in MCP clients** — `McpManager` starts the Playwright, UIA, and Context7 MCP servers as long-running stdio subprocesses (`cli.py` calls `get_mcp_manager().start()` lazily); `McpClient` wraps each. The `playwright`, `uia`, and `context7` skills proxy tool calls through these clients. UIA is Windows-only. Context7 uses Context7's public REST API, works without an API key by default (anonymous/IP-based limits), and supports optional `CONTEXT7_API_KEY` for higher limits. Gated by `MCP_PLAYWRIGHT_ENABLED`, `MCP_UIA_ENABLED`, `MCP_CONTEXT7_ENABLED`.
  2. **MCP host mode** — `python -m agent_controller.mcp.host` exposes the agent's tools to an external MCP client (e.g. Claude Desktop). Off by default; enable with `MCP_HOST_ENABLED=true`.

### Conventions that matter across files

- **Bbox is always `(left, top, width, height)`** in physical pixels, end to end. Detectors, OCR, dedup, and markup all assume this tuple shape.
- **Backend selection is pluggable via lazy import.** `get_detector(backend)` (detector.py) and `get_ocr_engine()` (ocr.py) switch on a settings string (`mock`/`opencv`/`omniparser`, `easyocr`/`paddleocr`) and import the heavy impl only when chosen. Add a new backend by adding a branch here — don't import torch/ultralytics at module top level.
- **Heavy models load lazily on first use.** `IconDetector`/`IconCaptioner` (`perception/detectors/`) hold a path and only construct the model on the first `detect`/`caption` call, raising an actionable `RuntimeError` (pointing at `download_omniparser_weights.py`) when weights/packages are missing. Tests construct these detectors and inject `_FakeDetector`/`_FakeCaptioner` without touching real models.
- **Deterministic element IDs.** `ElementRegistry.assign_ids` sorts elements top-to-bottom (y quantized into 20px bands) then left-to-right before numbering, so the same layout yields the same IDs regardless of detector order. The registry resets every call — each screenshot is an independent observation, IDs are not stable across screenshots.
- **Reference resolution priority** (`ScreenRepresentation.resolve`): element ID → `"x,y"` coordinate (synthetic element) → exact text → substring text.
- **Physical→logical coordinate scaling.** mss captures physical pixels; pyautogui clicks in logical coords. `CoordinateScaler` (action/scaling.py) measures the ratio (e.g. 1.5 at 150% DPI) and `ActionExecutor` divides every coordinate by it before clicking. Detection bboxes stay physical; conversion happens only at the click boundary. Scaler is detected lazily on first coordinate action and falls back to identity (1.0) on any error.
- **Full mouse repertoire via 4 action tools.** `ClickTool` takes `button` (`left`/`right`/`middle`) and `clicks` (1/2/3 → single/double/triple) so right/double/triple click route through one tool. `DragTool(start, end, duration?, button?)` resolves both refs to center coords and calls `executor.drag` (smooth, duration-based — needed for scrollbar thumbs). `ScrollTool(amount, target?)` scrolls at a resolved target or, when `target` is empty, at the current pointer via `executor.scroll_current` (positive `amount`=up, negative=down). `LongPressTool(target, duration?, button?)` is mouseDown→sleep→mouseUp. All four reuse the same best-effort verify (`_capture_or_none`/`describe_change`/`classify_change`), `_record_step`, and `_note_recovery` helpers as the original tools, and record replay-hint fields (`end_target`/`end_coords`/`button`/`clicks`/`amount`/`duration`) on `TrajectoryStep`.
- **UIA-augmented control injection (Windows-only, best-effort).** `perception/uia_controls.py::enumerate_window_controls()` walks the foreground window via the `uiautomation` library and injects native controls the visual path misses — `ScrollBar`→type `scrollbar` (`scroll_*`), titlebar min/max/restore/close buttons (incl. localized 最小化/最大化/还原/关闭)→type `window_button` (`wbtn_*`, text normalized to `Minimize`/`Maximize`/`Restore`/`Close`), `Slider`→type `slider` (`sld_*`). Wired into `get_screen_representation` before dedup, gated by `perception_uia_controls` (default `true`); returns `[]` on non-Windows / import failure / any error and never breaks a screenshot. **Coordinate space:** `BoundingRectangle` reports the same *logical* space pyautogui clicks in (this process is non-DPI-aware), so rects are multiplied by `CoordinateScaler.scale` → physical pixels, round-tripping correctly after the executor divides. UIA elements use confidence `0.99` so they win dedup ties (and resolve by their text label, e.g. `Close`).
- **Advisory cross-check, not a gate.** `INSTRUCTIONS` guides the LLM to optionally confirm a target before acting — `playwright` skill for in-browser elements, `uia` skill (`uia_dump_tree`) for native window controls — but execution always goes through the visual markup + the mouse tools above. Consistent with the recovery Level 3/4 philosophy: confirmation aids only, never an auto-retry or hard dependency.
- **Dedup keeps the richer element.** `deduplicate_elements` (merge.py) drops boxes with IoU > 0.6 against a kept one; priority is text-bearing first, then higher confidence. This is how OCR text regions and visual detections of the same widget get merged.
- **Soft degradation in OmniParser.** Detection (YOLO) always runs; captioning (Florence-2) is optional and, on failure, logs a warning and degrades to detection-only rather than failing the call. Florence-2 forces `attn_implementation="sdpa"` to avoid a flash_attn dependency on Python 3.13.
- **Captioning needs an isolated env.** Florence-2's vendored remote code is incompatible with `transformers >= 4.50` (KV-cache format change). Enabling caption (`OMNIPARSER_ENABLE_CAPTION=true`) requires a dedicated venv pinned to `transformers==4.49.0` via `requirements-caption.txt` — do not pin 4.49 globally. Run with `HF_HUB_OFFLINE=1` once weights are local. Detection-only needs none of this.
- **动作生效验证（best-effort）.** `ClickTool`/`TypeTool` 在 `settings.verify_actions`（默认 `true`）开启时，动作前后各截一次屏（复用 `perception._capture_screen`），用 `compare.images_differ` 判断屏幕是否变化。`agent/verify.py` 出两种结果：`describe_change` 给 LLM 看的子句（追加到返回字符串，错误恢复 Level 3，只报告不自动重试），`classify_change` 给机器看的 `changed`/`unchanged`/`unverified`（写入轨迹步骤的 `outcome`）。截图/对比失败只降级为「could not verify」/`unverified`，绝不掩盖动作已执行。`PressTool`/`LaunchAppTool` 不接入（生效语义模糊）。
- **Action memory: record on success, recall on demand, everything best-effort.** `run_task` (memory/runner.py) sets a session `TrajectoryRecorder` on a `ContextVar`; each action tool pushes a `TrajectoryStep` via `_record_step` (a no-op when no recorder is active, so tools and tests work without a run wrapper). On success the trajectory is persisted; **failures are not recorded** (only known-good paths are remembered), and an **empty trajectory is skipped** so it can't overwrite a prior good path for the same task. `MemoryStore` (JSON) is bounded to 200 entries, replaces same-task entries with the latest, and reads a missing/corrupt file as empty. `RecallTool` uses `memory_recall_strategy` (`recent`/`similarity`, default `similarity`): `similarity` sorts by character bigram + Jaccard against the task description and returns the most relevant historical paths; `recent` keeps the v1 behavior (newest N trajectories, LLM self-selects). Gated by `settings.memory_enabled` (default `true`, path `memory/trajectories.json`, recall limit 5). `TrajectoryStep.coords`/`outcome` are recorded but unused in v1 — they make the model replay-ready for a future phase. No store/recall/record failure ever breaks the running task.
- **错误恢复 Level 4（checkpoint，会话内、顾问式）.** `recovery/` 与 `memory/` 平级、互不依赖：`CheckpointStack`（`recovery/stack.py`）经 contextvar 暴露，仅活在单次任务运行的内存里（不落盘）。`checkpoint(label)` 工具截当前屏 markup 压栈；`restore(label?)` 返回安全点 markup + 当前 markup 的对照供 LLM 重做该阶段（不自动点击）。动作工具复用 `classify_change` 的 outcome 经 `_note_recovery`/`CheckpointStack.note_outcome` 做连续 `unchanged` 计数，达 `recovery_stuck_threshold` 时在返回串追加 restore 建议（顾问式，沿用 Level 3「只报告不自动重试」）。会话边界由 `run_task`（`memory/runner.py`）统一承载 memory 与 recovery，各自独立开关；`RECOVERY_ENABLED=false` 整体旁路，任何失败不拖垮主任务。`unverified` 不计入卡住。`CheckpointStack` 的阈值在构造时注入，动作工具不直接读 settings。`Checkpoint.step_index` 记录打点时已见动作数。`restore` 指定 label 未命中直接报「未找到」、不静默回退。`memory` 与 `recovery` 互不 import。
- **MCP skill routing.** `playwright`, `uia`, and `context7` look like ordinary skills to the LLM, but `PlaywrightSkill`/`UiaSkill`/`Context7Skill` fetch the live `McpManager` and call `client.call_tool_sync(tool_name, tool_args)`. `call_tool_sync` runs the async MCP call in a dedicated thread with its own event loop so it can be invoked from async contexts like the MCP host without "nested event loop" errors. They fail gracefully if the server is not running or unavailable (UIA is Windows-only).
- **Session management tools.** `init(output_path?, overwrite?)` generates a starter CLAUDE.md from README/pyproject.toml/src structure. `compact(keep_recent?)` summarizes earlier steps in the current `TrajectoryRecorder` to reduce context growth. `context()` reports the current trajectory size, approximate tokens, loaded skills, and active configuration. These are available both as agent tools and as CLI subcommands.
- **Code execution is sandboxed.** `CODE_SANDBOX_MODE` (`restricted`/`confirm_each`/`unrestricted`) controls what `CodeTool` can do; `CODE_WORKING_DIR` scopes `ReadFileTool`/`WriteFileTool`/`RunTestsTool`. In `restricted` mode the executor blocks imports outside a whitelist and file access outside the working directory.
- **Vision fallback.** `VISION_MODEL` / `VISION_API_KEY` / `VISION_BASE_URL` configure a multimodal LLM that the agent can fall back to when it needs to understand actual image content rather than text markup.
- **Logging.** `LOG_LEVEL` controls application logging (default `INFO`).

## Testing notes

- Integration tests are marked `@pytest.mark.integration` and `skipif` weights are absent — `pytest -q` is safe without downloading models.
- Detector/captioner tests inject fakes onto `det._detector` / `det._captioner` after construction; follow this pattern rather than mocking torch.
- The `mock` detector backend gives deterministic elements for smoke tests with zero model deps.
- Memory tests (`test_memory_*.py`) point `MemoryStore` at a `tmp_path` file and drive the recorder directly — no real screen or model needed. Tool/recorder integration relies on the `ContextVar` being unset by default, so action-tool tests need no memory setup.
- MCP skill tests mock `get_mcp_manager()` to avoid starting real subprocesses. `test_mcp_host.py` starts the host as a subprocess and checks stdio JSON-RPC; it requires the `mcp` package and the editable install layout. Context7 server tests hit the live Context7 API and are marked `@pytest.mark.integration`.
- UIA skill/server tests are Windows-only and skip elsewhere.
