# Interactive Chat Mode (REPL) Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Add a persistent interactive REPL (`chat` mode) to the CLI where the agent keeps conversational memory across turns within a single session.

**Architecture:** Pure dispatch logic in a new `repl.py` (`ChatSession.dispatch` → `DispatchResult`), decoupled from stdin/stdout. Real I/O + the Ctrl-C/EOF state machine live in `cli._run_chat`. Chat forces the flat single-agent path (`planning=False`) and threads `reset` into `agent.run` so the LLM conversation history persists across turns; per-turn trajectory recording and recovery checkpoints are unchanged.

**Tech Stack:** Python, smolagents `CodeAgent` (1.26.0, `run(..., reset=bool)`), pytest, argparse, asyncio.

**Spec:** `docs/superpowers/specs/2026-06-28-interactive-chat-mode-design.md`

---

### Task 1: Extend `run_task` with `reset` and `planning` params

**Files:**
- Modify: `src/agent_controller/memory/runner.py`
- Test: `tests/test_runner_params.py` (create)

- [ ] **Step 1: Write the failing tests**

Create `tests/test_runner_params.py`:

```python
"""run_task keyword-only param extensions for chat mode (reset / planning)."""
from agent_controller.memory import runner


class FakeAgent:
    def __init__(self):
        self.calls = []

    def run(self, task, reset=True):
        self.calls.append((task, reset))
        return f"ran:{task}:reset={reset}"


def _all_off(monkeypatch):
    monkeypatch.setattr(runner.settings, "memory_enabled", False)
    monkeypatch.setattr(runner.settings, "recovery_enabled", False)


def test_reset_passthrough_flat_path(monkeypatch):
    _all_off(monkeypatch)
    monkeypatch.setattr(runner.settings, "planning_enabled", False)
    agent = FakeAgent()
    result = runner.run_task(agent, "t", reset=False)
    assert agent.calls == [("t", False)]
    assert result == "ran:t:reset=False"


def test_planning_false_forces_flat_even_when_settings_enable_it(monkeypatch):
    _all_off(monkeypatch)
    monkeypatch.setattr(runner.settings, "planning_enabled", True)
    called = {"orch": False}

    class FakeOrch:
        def __init__(self, agent):
            called["orch"] = True

        def run(self, task):
            return "orch"

    monkeypatch.setattr(runner, "Orchestrator", FakeOrch)
    agent = FakeAgent()
    result = runner.run_task(agent, "t", planning=False)
    assert called["orch"] is False
    assert result == "ran:t:reset=True"


def test_default_planning_still_routes_to_orchestrator(monkeypatch):
    _all_off(monkeypatch)
    monkeypatch.setattr(runner.settings, "planning_enabled", True)

    class FakeOrch:
        def __init__(self, agent):
            pass

        def run(self, task):
            return "orch-ran"

    monkeypatch.setattr(runner, "Orchestrator", FakeOrch)
    agent = FakeAgent()
    result = runner.run_task(agent, "t")
    assert result == "orch-ran"
    assert agent.calls == []
```

- [ ] **Step 2: Run tests to verify they fail**

Run: `pytest tests/test_runner_params.py -v`
Expected: FAIL — `run_task() got an unexpected keyword argument 'reset'`.

- [ ] **Step 3: Implement the param extension**

In `src/agent_controller/memory/runner.py`, change the signature and the two branches.

Signature (around line 38):

```python
def run_task(agent, task: str, *, reset: bool = True, planning: bool | None = None):
    """Run ``task`` on ``agent`` with memory recording and recovery checkpointing.

    ``reset`` is threaded into the flat ``agent.run`` path so chat mode can keep
    the LLM conversation history across turns (``reset=False``); it has no effect
    on the planning path. ``planning`` overrides ``settings.planning_enabled``
    when not ``None`` (chat passes ``False`` to force the flat path).
    """
    mem_on = settings.memory_enabled
    rec_on = settings.recovery_enabled
    plan_on = settings.planning_enabled if planning is None else planning
    if not mem_on and not rec_on and not plan_on:
        return agent.run(task, reset=reset)
```

Flat execution branch (the `else` near line 62):

```python
        if plan_on:
            result = Orchestrator(agent).run(task)
        else:
            result = agent.run(task, reset=reset)
```

- [ ] **Step 4: Run tests to verify they pass**

Run: `pytest tests/test_runner_params.py -v`
Expected: PASS (3 passed).

- [ ] **Step 5: Commit**

```bash
git add tests/test_runner_params.py src/agent_controller/memory/runner.py
git commit -m "feat(memory): run_task reset/planning params for chat mode"
```

---

### Task 2: `ChatSession` meta-command routing + `DispatchResult`

**Files:**
- Create: `src/agent_controller/repl.py`
- Test: `tests/test_repl.py` (create)

- [ ] **Step 1: Write the failing tests**

Create `tests/test_repl.py`:

```python
"""ChatSession dispatch logic (pure, no real I/O / LLM / MCP)."""
from agent_controller.repl import ChatSession, DispatchResult


class FakeAgent:
    pass


def make_session(run_task=None):
    calls = []

    def default_rt(agent, task, *, reset, planning):
        calls.append({"task": task, "reset": reset, "planning": planning})
        return f"ran:{task}"

    session = ChatSession(FakeAgent(), run_task=run_task or default_rt)
    return session, calls


def test_empty_line_ignored():
    session, calls = make_session()
    result = session.dispatch("   ")
    assert result == DispatchResult(output="")
    assert calls == []


def test_exit_and_quit_set_should_exit():
    session, calls = make_session()
    assert session.dispatch("exit").should_exit is True
    assert session.dispatch("quit").should_exit is True
    assert calls == []


def test_reset_sets_flag_without_calling_run_task():
    session, calls = make_session()
    result = session.dispatch(":reset")
    assert result.should_exit is False
    assert "清空" in result.output
    assert calls == []
    assert session._reset_next is True


def test_context_and_compact_invoke_skills(monkeypatch):
    import agent_controller.repl as repl

    class FakeResult:
        success = True
        output = "SKILL-OUTPUT"

    class FakeSkill:
        def run(self, args):
            assert args == {}
            return FakeResult()

    monkeypatch.setattr(repl, "ContextSkill", FakeSkill)
    monkeypatch.setattr(repl, "CompactSkill", FakeSkill)
    session, calls = make_session()
    assert session.dispatch(":context").output == "SKILL-OUTPUT"
    assert session.dispatch(":compact").output == "SKILL-OUTPUT"
    assert calls == []
```

- [ ] **Step 2: Run tests to verify they fail**

Run: `pytest tests/test_repl.py -v`
Expected: FAIL — `ModuleNotFoundError: No module named 'agent_controller.repl'`.

- [ ] **Step 3: Implement `repl.py` (meta-command portion)**

Create `src/agent_controller/repl.py`:

```python
"""Interactive REPL session logic for chat mode.

Pure dispatch logic, decoupled from stdin/stdout so it can be unit-tested by
feeding strings and asserting on returned DispatchResult. Real I/O and the
Ctrl-C/EOF state machine live in cli._run_chat.
"""
from dataclasses import dataclass
from typing import Callable

from agent_controller.memory.runner import run_task as _default_run_task
from agent_controller.skills.builtin.context_skill import ContextSkill
from agent_controller.skills.builtin.compact_skill import CompactSkill


@dataclass
class DispatchResult:
    output: str
    should_exit: bool = False


class ChatSession:
    """Holds REPL state and routes one input line to a meta-command or task."""

    def __init__(self, agent, run_task: Callable = _default_run_task):
        self._agent = agent
        self._run_task = run_task
        self._reset_next = True  # first turn starts fresh

    def dispatch(self, line: str) -> DispatchResult:
        text = line.strip()
        if not text:
            return DispatchResult(output="")
        if text in ("exit", "quit"):
            return DispatchResult(output="", should_exit=True)
        if text == ":reset":
            self._reset_next = True
            return DispatchResult(output="✓ 会话记忆已清空，下一轮重新开始")
        if text == ":context":
            return DispatchResult(output=self._run_skill(ContextSkill()))
        if text == ":compact":
            return DispatchResult(output=self._run_skill(CompactSkill()))
        return DispatchResult(output=self._run_turn(text))

    def _run_skill(self, skill) -> str:
        result = skill.run({})
        return result.output if result.success else f"Error: {result.output}"

    def _run_turn(self, task: str) -> str:
        # Implemented in Task 3.
        raise NotImplementedError
```

- [ ] **Step 4: Run tests to verify they pass**

Run: `pytest tests/test_repl.py -v`
Expected: PASS (4 passed) — the task-dispatch tests come in Task 3.

- [ ] **Step 5: Commit**

```bash
git add src/agent_controller/repl.py tests/test_repl.py
git commit -m "feat(repl): ChatSession meta-command routing"
```

---

### Task 3: `ChatSession` task dispatch (reset flip / planning=False / errors)

**Files:**
- Modify: `src/agent_controller/repl.py` (`_run_turn`)
- Test: `tests/test_repl.py` (append)

- [ ] **Step 1: Write the failing tests**

Append to `tests/test_repl.py`:

```python
def test_task_dispatch_first_turn_resets_then_continues():
    session, calls = make_session()
    out1 = session.dispatch("打开计算器")
    assert out1.output == "ran:打开计算器"
    out2 = session.dispatch("再点等号")
    assert out2.output == "ran:再点等号"
    assert calls[0] == {"task": "打开计算器", "reset": True, "planning": False}
    assert calls[1] == {"task": "再点等号", "reset": False, "planning": False}


def test_reset_command_restarts_context_next_turn():
    session, calls = make_session()
    session.dispatch("第一步")          # reset=True
    session.dispatch("第二步")          # reset=False
    session.dispatch(":reset")          # arm reset
    session.dispatch("新话题")          # reset=True again
    assert [c["reset"] for c in calls] == [True, False, True]


def test_failed_turn_does_not_kill_session_or_flip_reset():
    def boom(agent, task, *, reset, planning):
        raise RuntimeError("kaboom")

    session, _ = make_session(run_task=boom)
    result = session.dispatch("会出错的任务")
    assert result.should_exit is False
    assert "kaboom" in result.output
    # _reset_next stays True because the turn never completed.
    assert session._reset_next is True
```

- [ ] **Step 2: Run tests to verify they fail**

Run: `pytest tests/test_repl.py -v`
Expected: FAIL — `_run_turn` raises `NotImplementedError`.

- [ ] **Step 3: Implement `_run_turn`**

In `src/agent_controller/repl.py`, replace the `_run_turn` stub:

```python
    def _run_turn(self, task: str) -> str:
        try:
            result = self._run_task(
                self._agent, task, reset=self._reset_next, planning=False
            )
        except Exception as exc:  # noqa: BLE001 - a failed turn must not kill the session
            return f"⚠ 任务执行出错：{exc}"
        self._reset_next = False
        return str(result)
```

- [ ] **Step 4: Run tests to verify they pass**

Run: `pytest tests/test_repl.py -v`
Expected: PASS (7 passed).

- [ ] **Step 5: Commit**

```bash
git add src/agent_controller/repl.py tests/test_repl.py
git commit -m "feat(repl): ChatSession task dispatch with reset/error handling"
```

---

### Task 4: CLI arg routing helper `_resolve_raw_args`

**Files:**
- Modify: `src/agent_controller/cli.py`
- Test: `tests/test_cli_args.py` (create)

- [ ] **Step 1: Write the failing tests**

Create `tests/test_cli_args.py`:

```python
"""Pure arg-routing helper for chat-default behavior."""
from agent_controller.cli import _resolve_raw_args

KNOWN = {"run", "init", "compact", "context", "chat"}


def test_empty_args_default_to_chat():
    assert _resolve_raw_args([], KNOWN) == ["chat"]


def test_bare_task_string_gets_implicit_run():
    assert _resolve_raw_args(["打开计算器"], KNOWN) == ["run", "打开计算器"]


def test_known_subcommand_unchanged():
    assert _resolve_raw_args(["chat"], KNOWN) == ["chat"]
    assert _resolve_raw_args(["init"], KNOWN) == ["init"]
    assert _resolve_raw_args(["run", "x"], KNOWN) == ["run", "x"]


def test_flag_first_unchanged():
    assert _resolve_raw_args(["--help"], KNOWN) == ["--help"]
```

- [ ] **Step 2: Run tests to verify they fail**

Run: `pytest tests/test_cli_args.py -v`
Expected: FAIL — `ImportError: cannot import name '_resolve_raw_args'`.

- [ ] **Step 3: Implement the helper**

In `src/agent_controller/cli.py`, add above `main()`:

```python
def _resolve_raw_args(raw_args: list[str], known_commands: set[str]) -> list[str]:
    """Map raw argv into a subcommand-prefixed form.

    Empty argv drops into the interactive ``chat`` REPL. A bare task string
    (first token is neither a known subcommand nor a flag) gets an implicit
    ``run`` prefix, preserving the legacy ``cli "任务"`` shorthand.
    """
    if not raw_args:
        return ["chat"]
    if raw_args[0] not in known_commands and not raw_args[0].startswith("-"):
        return ["run"] + raw_args
    return raw_args
```

- [ ] **Step 4: Run tests to verify they pass**

Run: `pytest tests/test_cli_args.py -v`
Expected: PASS (4 passed).

- [ ] **Step 5: Commit**

```bash
git add tests/test_cli_args.py src/agent_controller/cli.py
git commit -m "feat(cli): _resolve_raw_args routing helper (chat default)"
```

---

### Task 5: Wire `chat` subcommand + `_run_chat` REPL loop

**Files:**
- Modify: `src/agent_controller/cli.py`

- [ ] **Step 1: Add `_run_chat` async function**

In `src/agent_controller/cli.py`, add after `_run` (around line 214):

```python
async def _run_chat() -> None:
    """Interactive REPL: persistent process with continuous conversational memory.

    Starts MCP + agent + perception warmup once, then loops reading lines and
    dispatching them through a ChatSession. Ctrl-C needs two consecutive presses
    at an empty prompt to exit (avoids accidental exit); Ctrl-C during a running
    task interrupts that task and returns to the prompt; Ctrl-D (EOF) exits.
    """
    from agent_controller.perception import warmup_perception
    from agent_controller.repl import ChatSession

    manager = get_mcp_manager()
    await manager.start()
    try:
        agent = create_agent()
        warmup_perception()
        session = ChatSession(agent)
        print(
            "交互模式已启动。输入任务回车执行；"
            "exit/quit 退出，:reset 清空会话记忆，:context/:compact 查看/压缩。"
        )
        interrupt_armed = False
        while True:
            try:
                line = input("» ")
            except EOFError:
                print()
                break
            except KeyboardInterrupt:
                if interrupt_armed:
                    print()
                    break
                interrupt_armed = True
                print("\n再按一次 Ctrl-C 退出")
                continue
            interrupt_armed = False
            try:
                result = session.dispatch(line)
            except KeyboardInterrupt:
                print("\n⚠ 已中断当前任务")
                continue
            if result.output:
                print(result.output)
            if result.should_exit:
                break
    finally:
        await manager.stop()
```

- [ ] **Step 2: Register the `chat` subparser and route to it in `main()`**

In `main()`: add the subparser after the `context` one (around line 260):

```python
    subparsers.add_parser("chat", help="Start an interactive REPL session")
```

Replace the `raw_args` block (lines ~262-269) with:

```python
    known_commands = {"run", "init", "compact", "context", "chat"}
    raw_args = _resolve_raw_args(sys.argv[1:], known_commands)
    args = parser.parse_args(raw_args)
```

Add the chat dispatch right before the `run` handling (before `if args.command == "run":`):

```python
    if args.command == "chat":
        asyncio.run(_run_chat())
        return 0
```

- [ ] **Step 3: Verify the full suite still passes**

Run: `pytest -q`
Expected: PASS — no regressions (integration tests auto-skip without weights).

- [ ] **Step 4: Manual verification (Ctrl-C / EOF state machine + continuity)**

Run: `python -m agent_controller.cli chat`
Verify by observation:
- Prompt `» ` appears after the startup banner.
- `:reset` prints the cleared-memory line without running the agent.
- `:context` prints the context skill output (shows "(no active session)" between turns — expected per spec §5).
- A simple task runs and prints a result; a follow-up referring to the previous turn is understood.
- One Ctrl-C at the empty prompt prints `再按一次 Ctrl-C 退出`; a second exits.
- Typing anything after a single Ctrl-C disarms it (next single Ctrl-C re-arms, does not exit).
- Ctrl-D exits immediately.
- Bare `python -m agent_controller.cli` (no args) also enters chat.
- `python -m agent_controller.cli "任务"` still runs single-shot and exits.

- [ ] **Step 5: Commit**

```bash
git add src/agent_controller/cli.py
git commit -m "feat(cli): interactive chat REPL (chat subcommand + bare default)"
```

---

### Task 6: Documentation

**Files:**
- Modify: `README.md`
- Modify: `CLAUDE.md`

- [ ] **Step 1: Add chat usage to README**

In `README.md` under "快速开始 → 运行示例" (after the existing CLI line, ~line 50), add:

```markdown
# 交互模式（REPL，进程常驻，同一会话内连续对话记忆）
python -m agent_controller.cli chat      # 或不带参数直接 python -m agent_controller.cli
# REPL 内：exit/quit 退出（空提示符下连按两次 Ctrl-C 亦可），:reset 清空会话记忆，:context/:compact 查看/压缩
```

- [ ] **Step 2: Add a convention bullet to CLAUDE.md**

In `CLAUDE.md`, in the `agent/` + `cli.py` bullet's command list area, append after the "subcommands `init`, `compact`, and `context`" sentence:

```markdown
 The CLI also exposes a `chat` subcommand (and bare-command default) that starts an interactive REPL: `repl.py::ChatSession.dispatch` routes each line to a meta-command (`exit`/`quit`/`:reset`/`:context`/`:compact`) or a task. Chat forces the flat path via `run_task(agent, line, reset=<first-turn-or-after-:reset>, planning=False)` so the LLM conversation history persists across turns (per-turn trajectory recording + checkpoints stay independent); `cli._run_chat` owns the real I/O and the two-press-Ctrl-C / Ctrl-D exit state machine.
```

- [ ] **Step 3: Run the full suite once more**

Run: `pytest -q`
Expected: PASS.

- [ ] **Step 4: Commit**

```bash
git add README.md CLAUDE.md
git commit -m "docs: document interactive chat mode"
```

---

## Self-Review

**Spec coverage:**
- §3.1 ChatSession + DispatchResult → Tasks 2, 3 ✅
- §3.2 `_run_chat` (MCP/agent/warmup once, loop) → Task 5 ✅
- §4 Ctrl-C two-press / Ctrl-D state machine → Task 5 (manual verify) ✅
- §5 `:context`/`:compact` limitation → reused skills, noted in Task 5 manual check ✅
- §6 `run_task` reset/planning params → Task 1 ✅
- §7 chat subcommand + bare default + run preserved → Tasks 4, 5 ✅
- §8 tests → Tasks 1–4 ✅

**Placeholder scan:** `_run_turn` is a deliberate `NotImplementedError` stub in Task 2, filled in Task 3 (tests for it also land in Task 3) — not a placeholder, a TDD seam. No other placeholders.

**Type consistency:** `DispatchResult(output, should_exit)`, `ChatSession(agent, run_task=...)`, `_reset_next`, `dispatch`, `_run_turn`, `_run_skill` consistent across Tasks 2–3. `run_task(agent, task, *, reset, planning)` consistent across Tasks 1, 3. `_resolve_raw_args(raw_args, known_commands)` consistent across Tasks 4, 5.
