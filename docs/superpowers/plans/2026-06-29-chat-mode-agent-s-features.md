# Chat Mode — Agent-S-Inspired Features Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Add execution pause/resume, per-step progress display, and an optional per-turn reset (`--fresh`) mode to the chat REPL.

**Architecture:** A single new seam — an `on_step` callback threaded through `run_task` that streams the flat `agent.run(stream=True)` loop — powers both progress lines and between-step pausing. Pure logic (key mapping, step formatting, control-flow translation) lives in a new `repl_controls.py`; `ChatSession` stays I/O-free and only forwards `on_step`/`fresh`; `cli._run_chat` owns the SIGINT handler, the raw-char pause menu, and the real terminal I/O. When `on_step` is `None` (the `run` path and all tests) behavior is byte-for-byte unchanged.

**Tech Stack:** Python, smolagents `CodeAgent` 1.26.0 (`run(task, stream=True, reset=…)` yields `ActionStep`/`FinalAnswerStep`; `interrupt()`), pytest, argparse, asyncio, msvcrt/termios for raw key reads.

**Spec:** `docs/superpowers/specs/2026-06-28-chat-mode-agent-s-features-design.md`

---

## File Structure

| File | Responsibility | Change |
|---|---|---|
| `src/agent_controller/repl_controls.py` | Pure chat-control kernel: `PauseAction`, `ChatAbort`, `decide_pause_action`, `apply_pause_action`, `format_step`. No I/O. | **Create** |
| `src/agent_controller/memory/runner.py` | Task-session boundary. Gains `on_step` param + `_run_flat` streaming helper + `ChatAbort` handling. | Modify |
| `src/agent_controller/repl.py` | `ChatSession` state holder. Gains `on_step`/`fresh` params; `_run_turn` reset logic. | Modify |
| `src/agent_controller/cli.py` | Real I/O. `build_parser()` extraction + `--fresh` arg; `_run_chat(fresh)` with SIGINT handler, `on_step` closure, `_pause_menu`, `_getch`, `_banner`. | Modify |
| `tests/test_repl_controls.py` | Unit tests for the pure kernel. | **Create** |
| `tests/test_runner_stream.py` | Unit tests for `run_task` streaming + abort + fallback. | **Create** |
| `tests/test_repl.py` | Append `fresh`/`on_step` tests. | Modify |
| `tests/test_cli_args.py` | Append `--fresh` parse test. | Modify |
| `README.md`, `CLAUDE.md` | Document the three features. | Modify |

---

### Task 1: Pure control kernel `repl_controls.py`

**Files:**
- Create: `src/agent_controller/repl_controls.py`
- Test: `tests/test_repl_controls.py`

- [ ] **Step 1: Write the failing tests**

Create `tests/test_repl_controls.py`:

```python
"""Pure chat-control kernel: key mapping, control-flow, step formatting."""
import pytest

from agent_controller.repl_controls import (
    PauseAction,
    ChatAbort,
    decide_pause_action,
    apply_pause_action,
    format_step,
)


@pytest.mark.parametrize("char,expected", [
    ("\x1b", PauseAction.RESUME),   # Esc
    ("a", PauseAction.ABORT),
    ("A", PauseAction.ABORT),
    ("\r", PauseAction.ABORT),      # Enter (CR)
    ("\n", PauseAction.ABORT),      # Enter (LF)
    ("\x03", PauseAction.QUIT),     # Ctrl-C raw byte
    ("z", None),
    ("", None),
])
def test_decide_pause_action(char, expected):
    assert decide_pause_action(char) is expected


def test_apply_resume_returns_none():
    assert apply_pause_action(PauseAction.RESUME) is None


def test_apply_abort_raises_chatabort():
    with pytest.raises(ChatAbort):
        apply_pause_action(PauseAction.ABORT)


def test_apply_quit_raises_keyboardinterrupt():
    with pytest.raises(KeyboardInterrupt):
        apply_pause_action(PauseAction.QUIT)


class _Call:
    def __init__(self, name, arguments=None):
        self.name = name
        self.arguments = arguments


class _Step:
    def __init__(self, step_number=None, tool_calls=None, code_action=None):
        self.step_number = step_number
        self.tool_calls = tool_calls
        self.code_action = code_action


def test_format_step_prefers_code_action_first_line():
    step = _Step(step_number=2, code_action="click('btn_1')\nmore_code()")
    assert format_step(step) == "Step 2 · click('btn_1')"


def test_format_step_skips_comment_lines():
    step = _Step(step_number=3, code_action="# think first\ntype('hi')")
    assert format_step(step) == "Step 3 · type('hi')"


def test_format_step_falls_back_to_tool_calls():
    step = _Step(step_number=4, tool_calls=[_Call("screenshot")])
    assert format_step(step) == "Step 4 · screenshot"


def test_format_step_truncates_long_line():
    long = "x" * 200
    step = _Step(step_number=1, code_action=long)
    out = format_step(step)
    assert out.startswith("Step 1 · ")
    assert out.endswith("…")
    assert len(out) < 120


def test_format_step_bare_object_never_raises():
    assert format_step(object()) == "Step"


def test_format_step_no_number_no_action():
    assert format_step(_Step()) == "Step"
```

- [ ] **Step 2: Run tests to verify they fail**

Run: `pytest tests/test_repl_controls.py -v`
Expected: FAIL — `ModuleNotFoundError: No module named 'agent_controller.repl_controls'`.

- [ ] **Step 3: Implement `repl_controls.py`**

Create `src/agent_controller/repl_controls.py`:

```python
"""Pure helpers for chat-mode pause control and step-progress display.

No stdin/stdout and no OS-signal handling — those live in cli._run_chat. These
are pure functions + value types so the pause-key mapping, the control-flow
translation, and the progress formatter can be unit-tested by feeding values
and asserting on returns.
"""
from enum import Enum


class PauseAction(Enum):
    RESUME = "resume"   # Esc — continue the task
    ABORT = "abort"     # a / Enter — stop the task, keep the session, return to »
    QUIT = "quit"       # Ctrl-C (raw byte 0x03) — leave the REPL


class ChatAbort(Exception):
    """Raised to abort the running task back to the prompt.

    Caught inside run_task, which defensively calls agent.interrupt() and
    returns an aborted-sentinel string. A failed turn must not kill the REPL.
    """


# Raw single-char inputs → action. None = unrecognized key (caller re-prompts).
_KEYMAP = {
    "\x1b": PauseAction.RESUME,   # Esc
    "a": PauseAction.ABORT,
    "A": PauseAction.ABORT,
    "\r": PauseAction.ABORT,      # Enter (CR)
    "\n": PauseAction.ABORT,      # Enter (LF)
    "\x03": PauseAction.QUIT,     # Ctrl-C as a raw byte (msvcrt/raw-tty deliver it)
}


def decide_pause_action(char: str):
    """Map one raw input character to a PauseAction, or None if unrecognized."""
    return _KEYMAP.get(char)


def apply_pause_action(action: "PauseAction") -> None:
    """Translate a resolved PauseAction into control flow for the on_step hook.

    RESUME → return (continue). ABORT → raise ChatAbort. QUIT → raise
    KeyboardInterrupt (bubbles to the REPL's exit path).
    """
    if action is PauseAction.ABORT:
        raise ChatAbort()
    if action is PauseAction.QUIT:
        raise KeyboardInterrupt()
    # RESUME or None → fall through (continue running)


def format_step(step) -> str:
    """One-line progress summary for an agent step: ``Step N · <summary>``.

    Defensive against smolagents' step shape: prefers the first real line of the
    CodeAgent code action (where click/type live), falls back to tool-call
    names, then to just the step number. Never raises.
    """
    n = getattr(step, "step_number", None)
    head = f"Step {n}" if n is not None else "Step"
    summary = _summarize(step)
    return f"{head} · {summary}" if summary else head


def _summarize(step) -> str:
    # CodeAgent: the real actions (click/type/...) live in code_action.
    code = getattr(step, "code_action", None)
    if isinstance(code, str):
        for line in code.splitlines():
            s = line.strip()
            if s and not s.startswith("#"):
                return s[:80] + ("…" if len(s) > 80 else "")
    # Fallback for tool-calling agents.
    calls = getattr(step, "tool_calls", None) or []
    names = [getattr(c, "name", None) for c in calls]
    names = [n for n in names if n]
    if names:
        return ", ".join(names)
    return ""
```

- [ ] **Step 4: Run tests to verify they pass**

Run: `pytest tests/test_repl_controls.py -v`
Expected: PASS (15 passed).

- [ ] **Step 5: Commit**

```bash
git add src/agent_controller/repl_controls.py tests/test_repl_controls.py
git commit -m "feat(repl): pure chat-control kernel (pause keys + step formatter)"
```

---

### Task 2: `run_task` streaming `on_step` + abort handling

**Files:**
- Modify: `src/agent_controller/memory/runner.py`
- Test: `tests/test_runner_stream.py`

- [ ] **Step 1: Write the failing tests**

Create `tests/test_runner_stream.py`:

```python
"""run_task on_step streaming + abort + import-fallback behavior."""
import builtins

from smolagents import ActionStep, FinalAnswerStep
from smolagents.memory import Timing

from agent_controller.memory import runner
from agent_controller.repl_controls import ChatAbort


def _all_off(monkeypatch):
    monkeypatch.setattr(runner.settings, "memory_enabled", False)
    monkeypatch.setattr(runner.settings, "recovery_enabled", False)
    monkeypatch.setattr(runner.settings, "planning_enabled", False)


def _action(n):
    return ActionStep(
        step_number=n, timing=Timing(start_time=0.0), code_action=f"click('btn_{n}')"
    )


class FakeStreamAgent:
    def __init__(self, steps):
        self._steps = steps
        self.calls = []
        self.interrupted = 0

    def run(self, task, stream=False, reset=True):
        self.calls.append({"task": task, "stream": stream, "reset": reset})
        if not stream:
            return f"flat:{task}"

        def gen():
            for s in self._steps:
                yield s

        return gen()

    def interrupt(self):
        self.interrupted += 1


def test_on_step_none_uses_plain_run(monkeypatch):
    _all_off(monkeypatch)
    agent = FakeStreamAgent([])
    result = runner.run_task(agent, "t", reset=False, planning=False, on_step=None)
    assert result == "flat:t"
    assert agent.calls == [{"task": "t", "stream": False, "reset": False}]


def test_on_step_streams_and_returns_final(monkeypatch):
    _all_off(monkeypatch)
    steps = [_action(1), _action(2), FinalAnswerStep(output="done")]
    agent = FakeStreamAgent(steps)
    seen = []
    result = runner.run_task(agent, "t", planning=False, on_step=seen.append)
    assert result == "done"
    assert [s.step_number for s in seen] == [1, 2]
    assert agent.calls[0]["stream"] is True


def test_on_step_abort_interrupts_and_returns_sentinel(monkeypatch):
    _all_off(monkeypatch)
    steps = [_action(1), _action(2), FinalAnswerStep(output="done")]
    agent = FakeStreamAgent(steps)

    def boom(step):
        if step.step_number == 1:
            raise ChatAbort()

    result = runner.run_task(agent, "t", planning=False, on_step=boom)
    assert result == "⚠ 已中止当前任务"
    assert agent.interrupted == 1


def test_abort_on_main_path_with_memory_on(monkeypatch, tmp_path):
    # memory on (recovery/planning off) → exercises the main try/except ChatAbort
    monkeypatch.setattr(runner.settings, "memory_enabled", True)
    monkeypatch.setattr(runner.settings, "recovery_enabled", False)
    monkeypatch.setattr(runner.settings, "planning_enabled", False)
    monkeypatch.setattr(runner.settings, "memory_path", str(tmp_path / "m.json"))
    monkeypatch.setattr(runner.settings, "reflection_enabled", False)
    monkeypatch.setattr(runner.settings, "experience_auto_extract", False)
    agent = FakeStreamAgent([_action(1), FinalAnswerStep(output="done")])

    def boom(step):
        raise ChatAbort()

    result = runner.run_task(agent, "t", planning=False, on_step=boom)
    assert result == "⚠ 已中止当前任务"
    assert agent.interrupted == 1


def test_stream_import_failure_falls_back_to_plain(monkeypatch):
    _all_off(monkeypatch)
    agent = FakeStreamAgent([])
    real_import = builtins.__import__

    def fake_import(name, *a, **k):
        if name == "smolagents":
            raise ImportError("boom")
        return real_import(name, *a, **k)

    monkeypatch.setattr(builtins, "__import__", fake_import)
    result = runner.run_task(agent, "t", planning=False, on_step=lambda s: None)
    assert result == "flat:t"
    assert agent.calls[0]["stream"] is False
```

- [ ] **Step 2: Run tests to verify they fail**

Run: `pytest tests/test_runner_stream.py -v`
Expected: FAIL — `run_task() got an unexpected keyword argument 'on_step'`.

- [ ] **Step 3: Add the `ChatAbort` import and `_run_flat` helper**

In `src/agent_controller/memory/runner.py`, add the import after the existing
`from agent_controller.planning.orchestrator import Orchestrator` line (line 33):

```python
from agent_controller.repl_controls import ChatAbort
```

Then add this module-level helper directly above `def run_task(` (before line 38):

```python
def _run_flat(agent, task, reset, on_step):
    """Flat agent.run, optionally streamed so chat can see/pause each step.

    on_step is None  → plain agent.run(reset=…) — identical to the legacy path.
    on_step provided → stream steps, call on_step per ActionStep, return the
    FinalAnswerStep output. Any failure to import the step types degrades to a
    plain run (worst case = no progress/pause, never a crash). A ChatAbort
    raised by on_step propagates to run_task.
    """
    if on_step is None:
        return agent.run(task, reset=reset)
    try:
        from smolagents import ActionStep, FinalAnswerStep
    except Exception:  # noqa: BLE001 - step shapes vary across versions
        return agent.run(task, reset=reset)
    result = None
    for step in agent.run(task, stream=True, reset=reset):
        if isinstance(step, FinalAnswerStep):
            result = getattr(step, "output", step)
        elif isinstance(step, ActionStep):
            on_step(step)
    return result
```

- [ ] **Step 4: Thread `on_step` through `run_task` and handle `ChatAbort`**

In `src/agent_controller/memory/runner.py`, change the signature (line 38):

```python
def run_task(agent, task: str, *, reset: bool = True, planning: bool | None = None, on_step=None):
```

Replace the all-off bypass (lines 49-50):

```python
    if not mem_on and not rec_on and not plan_on:
        try:
            return _run_flat(agent, task, reset, on_step)
        except ChatAbort:
            try:
                agent.interrupt()
            except Exception:  # noqa: BLE001
                pass
            return "⚠ 已中止当前任务"
```

Replace the execution try-block (lines 65-72) — add the `else` branch call to
`_run_flat` and an `except ChatAbort` ahead of the generic handler:

```python
    try:
        if plan_on:
            result = Orchestrator(agent).run(task)
        else:
            result = _run_flat(agent, task, reset, on_step)
    except ChatAbort:
        try:
            agent.interrupt()
        except Exception:  # noqa: BLE001
            pass
        result = "⚠ 已中止当前任务"
    except Exception as exc:  # noqa: BLE001
        error = exc
        raise
```

(The `finally` block and `traj.success = error is None` are unchanged: an abort
leaves `error` None, so any recorded steps persist normally and the sentinel is
returned.)

- [ ] **Step 5: Run tests to verify they pass**

Run: `pytest tests/test_runner_stream.py tests/test_runner_params.py -v`
Expected: PASS (all green — new streaming tests plus the existing param tests).

- [ ] **Step 6: Commit**

```bash
git add src/agent_controller/memory/runner.py tests/test_runner_stream.py
git commit -m "feat(memory): run_task on_step streaming + abort handling"
```

---

### Task 3: `ChatSession` gains `on_step` + `fresh`

**Files:**
- Modify: `src/agent_controller/repl.py`
- Test: `tests/test_repl.py` (append)

- [ ] **Step 1: Write the failing tests**

Append to `tests/test_repl.py`:

```python
def test_fresh_mode_resets_every_turn():
    session, calls = make_session()
    session._fresh = True  # set directly; constructor wiring covered below
    session.dispatch("一")
    session.dispatch("二")
    session.dispatch("三")
    assert [c["reset"] for c in calls] == [True, True, True]


def test_fresh_flag_via_constructor():
    from agent_controller.repl import ChatSession

    calls = []

    def rt(agent, task, *, reset, planning, on_step=None):
        calls.append({"reset": reset})
        return "ok"

    session = ChatSession(object(), run_task=rt, fresh=True)
    session.dispatch("一")
    session.dispatch("二")
    assert [c["reset"] for c in calls] == [True, True]


def test_on_step_is_forwarded_to_run_task():
    from agent_controller.repl import ChatSession

    seen = {}
    sentinel = lambda step: None

    def rt(agent, task, *, reset, planning, on_step=None):
        seen["on_step"] = on_step
        return "ok"

    session = ChatSession(object(), run_task=rt, on_step=sentinel)
    session.dispatch("做点事")
    assert seen["on_step"] is sentinel
```

Update the existing `make_session` helper's inner `default_rt` (in
`tests/test_repl.py`) to accept the new keyword so older tests keep passing —
change its signature to:

```python
    def default_rt(agent, task, *, reset, planning, on_step=None):
```

- [ ] **Step 2: Run tests to verify they fail**

Run: `pytest tests/test_repl.py -v`
Expected: FAIL — `ChatSession.__init__() got an unexpected keyword argument 'fresh'` (and the on_step forwarding assertion).

- [ ] **Step 3: Add the params and reset logic**

In `src/agent_controller/repl.py`, replace `__init__` (lines 24-27):

```python
    def __init__(self, agent, run_task: Callable = _default_run_task,
                 on_step: Callable | None = None, fresh: bool = False):
        self._agent = agent
        self._run_task = run_task
        self._on_step = on_step
        self._fresh = fresh
        self._reset_next = True  # first turn starts fresh
```

Replace `_run_turn` (lines 51-59):

```python
    def _run_turn(self, task: str) -> str:
        reset = True if self._fresh else self._reset_next
        try:
            result = self._run_task(
                self._agent, task, reset=reset, planning=False,
                on_step=self._on_step,
            )
        except Exception as exc:  # noqa: BLE001 - a failed turn must not kill the session
            return f"⚠ 任务执行出错：{exc}"
        self._reset_next = False
        return str(result)
```

- [ ] **Step 4: Run tests to verify they pass**

Run: `pytest tests/test_repl.py -v`
Expected: PASS (all prior tests + 3 new).

- [ ] **Step 5: Commit**

```bash
git add src/agent_controller/repl.py tests/test_repl.py
git commit -m "feat(repl): ChatSession on_step forwarding + fresh reset mode"
```

---

### Task 4: CLI `--fresh` arg + `build_parser` extraction

**Files:**
- Modify: `src/agent_controller/cli.py`
- Test: `tests/test_cli_args.py` (append)

- [ ] **Step 1: Write the failing tests**

Append to `tests/test_cli_args.py`:

```python
def test_build_parser_chat_fresh_flag():
    from agent_controller.cli import build_parser

    parser = build_parser()
    args = parser.parse_args(["chat", "--fresh"])
    assert args.command == "chat"
    assert args.fresh is True


def test_build_parser_chat_without_fresh_defaults_false():
    from agent_controller.cli import build_parser

    parser = build_parser()
    args = parser.parse_args(["chat"])
    assert args.command == "chat"
    assert args.fresh is False
```

- [ ] **Step 2: Run tests to verify they fail**

Run: `pytest tests/test_cli_args.py -v`
Expected: FAIL — `ImportError: cannot import name 'build_parser'`.

- [ ] **Step 3: Extract `build_parser()` and add `--fresh`**

In `src/agent_controller/cli.py`, add this function directly above `def main()`
(before line 300):

```python
def build_parser() -> argparse.ArgumentParser:
    """Construct the CLI argument parser (extracted so arg routing is testable)."""
    parser = argparse.ArgumentParser(description="Agent Controller CLI")
    subparsers = parser.add_subparsers(dest="command", help="Available commands")

    run_parser = subparsers.add_parser("run", help="Run an agent task (default)")
    run_parser.add_argument("task", nargs=argparse.REMAINDER, help="Task description")

    init_parser = subparsers.add_parser("init", help="Generate CONTROLLER.md for the current project")
    init_parser.add_argument("--output", default="CONTROLLER.md", help="Output path for CONTROLLER.md")
    init_parser.add_argument("--overwrite", action="store_true", help="Regenerate from scratch instead of incrementally improving")
    init_parser.set_defaults(handler=_run_init)

    compact_parser = subparsers.add_parser("compact", help="Compact the current session trajectory")
    compact_parser.add_argument(
        "--keep-recent",
        type=int,
        default=0,
        help="Number of recent steps to preserve uncompressed",
    )
    compact_parser.set_defaults(handler=_run_compact)

    context_parser = subparsers.add_parser("context", help="Show current context usage")
    context_parser.set_defaults(handler=_run_context)

    chat_parser = subparsers.add_parser("chat", help="Start an interactive REPL session")
    chat_parser.add_argument(
        "--fresh",
        action="store_true",
        help="每轮都重置 agent 上下文（不跨轮保留对话记忆）",
    )

    return parser
```

- [ ] **Step 4: Rewrite `main()` to use `build_parser` and pass `fresh`**

In `src/agent_controller/cli.py`, replace the body of `main()` from the
`parser = argparse.ArgumentParser(...)` line through the end of the
`subparsers.add_parser("chat", ...)` line (lines 302-325) with:

```python
    parser = build_parser()
```

Then replace the chat dispatch (lines 334-336) with:

```python
    if args.command == "chat":
        asyncio.run(_run_chat(fresh=getattr(args, "fresh", False)))
        return 0
```

(The `known_commands`/`_resolve_raw_args`/`parse_args` lines, the `set_confirmer`
line, and the `run`/handler dispatch below stay exactly as they are.)

- [ ] **Step 5: Give `_run_chat` a `fresh` param wired to `ChatSession`**

In `src/agent_controller/cli.py`, change the `_run_chat` signature (line 216)
and the `ChatSession(agent)` construction (line 232):

```python
async def _run_chat(fresh: bool = False) -> None:
```

```python
        session = ChatSession(agent, fresh=fresh)
```

(The full pause/progress wiring lands in Task 5; this keeps `main → _run_chat`
type-correct now, with `on_step` still defaulting to `None` so behavior is
unchanged.)

- [ ] **Step 6: Run tests + smoke the parser**

Run: `pytest tests/test_cli_args.py -v`
Expected: PASS (existing + 2 new).

Run: `python -c "from agent_controller.cli import build_parser; print(build_parser().parse_args(['chat','--fresh']))"`
Expected: prints a Namespace with `command='chat', fresh=True`.

- [ ] **Step 7: Commit**

```bash
git add src/agent_controller/cli.py tests/test_cli_args.py
git commit -m "feat(cli): chat --fresh flag + build_parser extraction"
```

---

### Task 5: `_run_chat` pause/resume + step progress

**Files:**
- Modify: `src/agent_controller/cli.py`

This task is terminal I/O (SIGINT, raw key reads) — verified manually. The
decision logic it relies on (`decide_pause_action`, `apply_pause_action`,
`format_step`) is already unit-tested in Task 1.

- [ ] **Step 1: Add `_getch` and `_pause_menu` helpers**

In `src/agent_controller/cli.py`, add these two functions directly above
`async def _run_chat` (before line 216):

```python
def _getch() -> str:
    """Read one raw character from the terminal (cross-platform, blocking).

    Windows uses msvcrt.getwch (returns Ctrl-C as '\\x03', no SIGINT). POSIX
    puts the tty in raw mode for a single read. Raises on no real terminal —
    callers treat that as "resume".
    """
    try:
        import msvcrt  # Windows
        return msvcrt.getwch()
    except ImportError:
        import sys
        import termios
        import tty

        fd = sys.stdin.fileno()
        old = termios.tcgetattr(fd)
        try:
            tty.setraw(fd)
            return sys.stdin.read(1)
        finally:
            termios.tcsetattr(fd, termios.TCSADRAIN, old)


def _pause_menu():
    """Blocking raw-char menu shown when a task is paused mid-run.

    Returns a PauseAction. Loops on unrecognized keys. Best-effort: if raw input
    is unavailable, default to RESUME so the task keeps going rather than hangs.
    """
    from agent_controller.repl_controls import PauseAction, decide_pause_action

    print("\n⏸  已暂停。Esc=继续  a/Enter=中止任务回到提示符  Ctrl-C=退出")
    while True:
        try:
            ch = _getch()
        except Exception:  # noqa: BLE001 - no real terminal → keep running
            return PauseAction.RESUME
        action = decide_pause_action(ch)
        if action is not None:
            return action


def _banner(fresh: bool) -> str:
    """Startup banner; notes fresh mode when active."""
    base = (
        "交互模式已启动。输入任务回车执行；"
        "exit/quit 退出，:reset 清空会话记忆，:context/:compact 查看/压缩。"
        "任务执行中按 Ctrl-C 可暂停。"
    )
    return base + "（--fresh：每轮重置）" if fresh else base
```

- [ ] **Step 2: Rewrite `_run_chat` with the SIGINT handler + on_step closure**

In `src/agent_controller/cli.py`, replace the entire `_run_chat` function
(lines 216-262, the version that currently builds `ChatSession(agent, fresh=fresh)`)
with:

```python
async def _run_chat(fresh: bool = False) -> None:
    """Interactive REPL with per-step progress and Ctrl-C pause/resume.

    Starts MCP + agent + perception warmup once, then loops reading lines and
    dispatching them through a ChatSession. Each agent step prints a progress
    line. Ctrl-C while a task runs requests a pause at the next step boundary,
    then shows a menu (Esc=resume, a/Enter=abort to prompt, Ctrl-C=quit). Ctrl-C
    at an empty prompt needs two presses to exit; Ctrl-D (EOF) exits.
    """
    import signal
    from agent_controller.perception import warmup_perception
    from agent_controller.repl import ChatSession
    from agent_controller.repl_controls import format_step, apply_pause_action

    state = {"in_task": False, "pause": False}

    def _sigint(signum, frame):
        if state["in_task"]:
            state["pause"] = True          # pause at next step boundary
        else:
            raise KeyboardInterrupt        # at prompt → arm/exit machine below

    def on_step(step) -> None:
        try:
            print(format_step(step))
        except Exception:  # noqa: BLE001 - progress is best-effort
            pass
        if not state["pause"]:
            return
        state["pause"] = False
        action = _pause_menu()
        apply_pause_action(action)         # RESUME→return, ABORT→ChatAbort, QUIT→KeyboardInterrupt

    manager = get_mcp_manager()
    await manager.start()
    old_handler = signal.getsignal(signal.SIGINT)
    signal.signal(signal.SIGINT, _sigint)
    try:
        agent = create_agent()
        warmup_perception()
        session = ChatSession(agent, on_step=on_step, fresh=fresh)
        print(_banner(fresh))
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
            state["in_task"] = True
            try:
                result = session.dispatch(line)
            except KeyboardInterrupt:
                print("\n⚠ 已退出")
                break
            finally:
                state["in_task"] = False
            if result.output:
                print(result.output)
            if result.should_exit:
                break
    finally:
        signal.signal(signal.SIGINT, old_handler)
        await manager.stop()
```

- [ ] **Step 3: Verify the full suite still passes**

Run: `pytest -q`
Expected: PASS — no regressions (integration tests auto-skip without weights).

- [ ] **Step 4: Manual verification (pause / progress / fresh)**

Run: `python -m agent_controller.cli chat`
Verify by observation:
- Banner mentions Ctrl-C pause; prompt `» ` appears.
- A task prints `Step N · …` lines as it runs.
- Ctrl-C mid-task shows `⏸  已暂停…` at the next step boundary (the current step finishes first — expected).
- Esc resumes; the task continues and finishes.
- Re-run a task, Ctrl-C, then `a` or Enter → `⚠ 已中止当前任务`, prompt returns, a follow-up still remembers earlier turns (session intact).
- Re-run a task, Ctrl-C, then Ctrl-C again in the menu → `⚠ 已退出`, REPL exits.
- One Ctrl-C at the empty prompt prints `再按一次 Ctrl-C 退出`; a second exits; typing anything disarms it.
- Ctrl-D exits immediately.

Run: `python -m agent_controller.cli chat --fresh`
- Run a task, then a follow-up that refers to the previous turn → the agent does NOT remember it (each turn reset). `:reset` prints its line harmlessly.

Run: `python -m agent_controller.cli "打开计算器，计算 1 + 1"`
- Still runs single-shot and exits (no progress streaming, unchanged `run` path).

- [ ] **Step 5: Commit**

```bash
git add src/agent_controller/cli.py
git commit -m "feat(cli): chat pause/resume + per-step progress display"
```

---

### Task 6: Documentation

**Files:**
- Modify: `README.md`
- Modify: `CLAUDE.md`

- [ ] **Step 1: Update README chat section**

In `README.md`, replace the chat block under "快速开始 → 运行示例" (lines 52-55):

```markdown
# 交互模式（REPL，进程常驻，同一会话内连续对话记忆）
python -m agent_controller.cli chat          # 或不带参数直接 python -m agent_controller.cli
python -m agent_controller.cli chat --fresh  # 每轮重置上下文，不跨轮保留对话记忆
# REPL 内：exit/quit 退出（空提示符下连按两次 Ctrl-C 亦可），:reset 清空会话记忆，:context/:compact 查看/压缩
# 任务执行时每步打印 Step N · 动作摘要；执行中按 Ctrl-C 在下一步边界暂停（Esc 继续 / a·Enter 中止回到提示符 / 再按 Ctrl-C 退出）
```

- [ ] **Step 2: Update the CLAUDE.md chat bullet**

In `CLAUDE.md`, in the `agent/` + `cli.py` bullet, replace the sentence
beginning "The CLI also exposes a `chat` subcommand …" (the one ending
"…two-press-Ctrl-C / Ctrl-D exit state machine.") with:

```markdown
 The CLI also exposes a `chat` subcommand (and bare-command default) that starts an interactive REPL: `repl.py::ChatSession.dispatch` routes each line to a meta-command (`exit`/`quit`/`:reset`/`:context`/`:compact`) or a task. Chat forces the flat path via `run_task(agent, line, reset=…, planning=False, on_step=…)` so the LLM conversation history persists across turns (per-turn trajectory recording + checkpoints stay independent). When `on_step` is provided, `run_task._run_flat` drives `agent.run(stream=True)` and calls `on_step` per `ActionStep` — that single seam powers both the `Step N · <action>` progress lines (`repl_controls.format_step`) and Ctrl-C pause/resume (the SIGINT handler sets a pause flag; `on_step` shows a raw-getch menu mapped by `repl_controls.decide_pause_action` → `apply_pause_action`: Esc=resume, a/Enter=`ChatAbort` to the prompt, Ctrl-C=quit). `chat --fresh` forces `reset=True` every turn (fixed per session). `on_step=None` (the `run` path, all tests) keeps `run_task` byte-for-byte unchanged; any streaming/getch failure degrades to the non-streamed path. `cli._run_chat` owns the real I/O and the two-press-Ctrl-C / Ctrl-D exit state machine.
```

- [ ] **Step 3: Run the full suite once more**

Run: `pytest -q`
Expected: PASS.

- [ ] **Step 4: Commit**

```bash
git add README.md CLAUDE.md
git commit -m "docs: document chat pause/resume, progress, and --fresh"
```

---

## Self-Review

**Spec coverage:**
- §Components 1 (`repl_controls.py`: PauseAction/ChatAbort/decide_pause_action/apply_pause_action/format_step) → Task 1 ✅
- §Components 3 + §Architecture (`run_task` on_step + `_run_flat` streaming + ChatAbort) → Task 2 ✅
- §Components 2 (`ChatSession` on_step/fresh, `_run_turn` reset logic) → Task 3 ✅
- §Components 4 (`--fresh` arg + `build_parser`) → Task 4 ✅
- §Components 4 (`_run_chat` SIGINT handler, on_step closure, `_pause_menu`/`_getch`/`_banner`) → Task 5 ✅
- §Data Flow (paused turn: pause flag → next boundary → menu → resume/abort/quit) → Task 5 (manual) ✅
- §Error Handling (progress best-effort, import fallback, getch fallback, abort sentinel) → Tasks 2 (fallback/abort tests), 5 (getch/progress) ✅
- §Testing Strategy (decide_pause_action, format_step, runner stream/abort/fallback, fresh, on_step forward, `--fresh` parse) → Tasks 1–4 ✅
- §Non-Goals (no planning change, no mid-action pause, no runtime toggle) → respected: `planning=False` untouched; pause is between-step; `--fresh` is startup-only ✅

**Placeholder scan:** None. Every code step shows complete code; the only `NotImplementedError`-style seam from the prior plan does not recur here. Task 5 is explicitly manual-I/O with its decision logic tested in Task 1 — not a placeholder.

**Type consistency:**
- `run_task(agent, task, *, reset, planning, on_step=None)` — defined Task 2, called by `ChatSession._run_turn` Task 3, default-rt stubs in Task 3 tests all carry `on_step=None` ✅
- `_run_flat(agent, task, reset, on_step)` — defined and called in Task 2 ✅
- `ChatSession(agent, run_task=…, on_step=None, fresh=False)` — Task 3, constructed in cli Task 4 (`fresh=`) and Task 5 (`on_step=…, fresh=…`) ✅
- `PauseAction` (RESUME/ABORT/QUIT), `ChatAbort`, `decide_pause_action`, `apply_pause_action`, `format_step` — defined Task 1, imported in runner Task 2 (`ChatAbort`) and cli Task 5 (the rest) ✅
- `_getch()`, `_pause_menu()`, `_banner(fresh)` — defined Task 5, used in Task 5 ✅
- `build_parser()` — defined Task 4, used by `main()` Task 4 and tests Task 4 ✅
- Sentinel string `"⚠ 已中止当前任务"` consistent between Task 2 bypass and main-path handlers ✅
