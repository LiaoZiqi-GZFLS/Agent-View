# Chat Mode — Agent-S-Inspired Features Design

**Status:** Approved (design phase)
**Date:** 2026-06-28
**Builds on:** `docs/superpowers/specs/2026-06-28-interactive-chat-mode-design.md` (the shipped REPL)

## Goal

Add three Agent-S-inspired capabilities to the existing chat REPL, without
disturbing the single-shot `run` path or the planning/memory/recovery layers:

1. **执行中暂停/恢复** — Ctrl-C during a running task pauses at the next step
   boundary and offers a 3-option menu (resume / abort-to-prompt / quit REPL).
2. **逐步进度可见性** — print a one-line `Step N · <action summary>` for every
   agent step as it executes.
3. **可选的每轮 reset 模式** — a `chat --fresh` startup flag that forces
   `reset=True` on every turn (each turn a clean agent context), fixed for the
   life of the session; default remains continuous (`reset=False` after turn 1).

These three share one enabling mechanism: **streaming the agent loop** so the
REPL sees each step as it completes. That single seam (`on_step` callback on
`run_task`) is what makes both progress display and between-step pausing
possible.

## Non-Goals

- No mid-action (mid-`exec`) pause. smolagents executes a whole code block per
  step; interruption is always between steps. Documented limitation, not a bug.
- No runtime toggle of reset mode. `--fresh` is fixed at startup (smaller scope
  than a `:fresh`/`:continuous` meta-command; can be added later if wanted).
- No change to the planning path. Chat already forces `planning=False`; the
  streaming/pause/progress machinery only lives on the flat `agent.run` path.
- No background threads / global signal-driven state machine (Agent-S's model).
  We drive the loop single-threaded in the main thread; the SIGINT handler only
  flips a flag.

## Architecture Overview

```
cli._run_chat(fresh)                          # real I/O, owns the terminal
  ├─ install SIGINT handler ── in_task ? pause=True (swallow) : raise KeyboardInterrupt
  ├─ on_step = make_on_step(state, getch)     # I/O closure: print + pause menu
  └─ ChatSession(agent, on_step=on_step, fresh=fresh)
        └─ _run_turn → run_task(agent, task, reset=…, planning=False, on_step=on_step)
              └─ for step in agent.run(task, stream=True, reset=reset):
                    ActionStep      → on_step(step)        # progress + maybe pause
                    FinalAnswerStep → capture result
              (on_step may raise ChatAbort → interrupt + return sentinel)

repl_controls.py   (NEW, pure, no I/O)
  ├─ PauseAction        = RESUME | ABORT | QUIT
  ├─ decide_pause_action(char) -> PauseAction | None
  ├─ format_step(step)  -> str          # "Step N · click(btn_1)"
  └─ ChatAbort(Exception)               # sentinel raised by on_step on abort
```

Layering matches the existing codebase: **pure logic** (`repl_controls.py`),
**state holder, I/O-free** (`repl.py::ChatSession`), **real I/O + OS signals**
(`cli.py::_run_chat`). Each is independently testable.

## Components

### 1. `repl_controls.py` (new, ~40 lines, pure)

The testable kernel. Zero stdin/stdout, zero smolagents imports at call time
beyond duck-typed attribute reads.

```python
"""Pure helpers for chat-mode pause control and step-progress display.

No stdin/stdout and no OS-signal handling — those live in cli._run_chat. These
are pure functions + value types so the pause-key mapping and the progress
formatter can be unit-tested by feeding values and asserting on returns.
"""
from enum import Enum


class PauseAction(Enum):
    RESUME = "resume"   # Esc — continue the task
    ABORT = "abort"     # a / Enter — stop the task, keep the session, return to »
    QUIT = "quit"       # Ctrl-C (raw byte 0x03) — leave the REPL


class ChatAbort(Exception):
    """Raised by the on_step callback to abort the running task to the prompt.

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


def decide_pause_action(char: str) -> "PauseAction | None":
    """Map one raw input character to a PauseAction, or None if unrecognized."""
    return _KEYMAP.get(char)


def format_step(step) -> str:
    """One-line progress summary for an agent step: ``Step N · <summary>``.

    Defensive against smolagents' step shape: prefers tool-call names, falls
    back to a truncated code action, then to just the step number. Never raises.
    """
    n = getattr(step, "step_number", None)
    head = f"Step {n}" if n is not None else "Step"
    summary = _summarize(step)
    return f"{head} · {summary}" if summary else head


def _summarize(step) -> str:
    # Prefer explicit tool calls (name + first arg), e.g. "click(btn_1)".
    calls = getattr(step, "tool_calls", None) or []
    names = []
    for c in calls:
        name = getattr(c, "name", None)
        if not name:
            continue
        args = getattr(c, "arguments", None)
        names.append(f"{name}({_short_args(args)})" if args else name)
    if names:
        return ", ".join(names)
    # CodeAgent steps carry code rather than tool_calls — show its first line.
    code = getattr(step, "code_action", None)
    if isinstance(code, str) and code.strip():
        first = code.strip().splitlines()[0]
        return first[:80] + ("…" if len(first) > 80 else "")
    return ""


def _short_args(args) -> str:
    if isinstance(args, dict):
        # show the first value (target ref) compactly, e.g. click(btn_1)
        for v in args.values():
            return str(v)[:40]
        return ""
    return str(args)[:40]
```

**Why `\r`/`\n` map to ABORT (not RESUME):** the locked decision is
`a | Enter → abort`. Esc is the deliberate "keep going" key, which is harder to
press by accident than Enter — matching the intent that resuming is the
explicit choice and bailing out is the easy one.

### 2. `repl.py::ChatSession` (modify)

Two additions, both keeping `ChatSession` I/O-free (it only *forwards* the
`on_step` callable it was handed):

```python
def __init__(self, agent, run_task: Callable = _default_run_task,
             on_step: Callable | None = None, fresh: bool = False):
    self._agent = agent
    self._run_task = run_task
    self._on_step = on_step
    self._fresh = fresh
    self._reset_next = True  # first turn starts fresh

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

In `--fresh` mode `_reset_next` is still flipped but never read, so behavior is
unambiguous: every turn passes `reset=True`. `:reset` remains meaningful only in
continuous mode (in fresh mode it's a harmless no-op that prints its line).

### 3. `memory/runner.py::run_task` (modify)

Add `on_step` as the streaming seam. **When `on_step is None`, byte-for-byte the
current behavior.** When provided (chat only) and on the flat path, drive the
agent as a stream.

```python
def run_task(agent, task: str, *, reset: bool = True,
             planning: bool | None = None, on_step=None):
    ...
    # all-off bypass (unchanged except threading on_step):
    if not mem_on and not rec_on and not plan_on:
        return _run_flat(agent, task, reset, on_step)
    ...
    try:
        if plan_on:
            result = Orchestrator(agent).run(task)   # planning ignores on_step
        else:
            result = _run_flat(agent, task, reset, on_step)
    except ChatAbort:
        # User aborted to the prompt. Interrupt defensively and return a
        # sentinel; the finally block still records any steps best-effort.
        try:
            agent.interrupt()
        except Exception:  # noqa: BLE001
            pass
        result = "⚠ 已中止当前任务"
    except Exception as exc:  # noqa: BLE001
        error = exc
        raise
    finally:
        ...  # unchanged memory/reflection/experience block
```

`_run_flat` is the only new helper:

```python
def _run_flat(agent, task, reset, on_step):
    """Flat agent.run, optionally streamed so chat can see/pause each step.

    on_step is None  → plain agent.run(reset=…) — identical to today.
    on_step provided → stream steps, call on_step per ActionStep, return the
    FinalAnswerStep output. Any failure to import/stream degrades to plain run
    (worst case = no progress/pause, never a crash).
    """
    if on_step is None:
        return agent.run(task, reset=reset)
    try:
        from smolagents import ActionStep, FinalAnswerStep
    except Exception:  # noqa: BLE001 - shapes vary across versions
        return agent.run(task, reset=reset)
    result = None
    for step in agent.run(task, stream=True, reset=reset):
        if isinstance(step, FinalAnswerStep):
            result = getattr(step, "output", step)
        elif isinstance(step, ActionStep):
            on_step(step)   # may raise ChatAbort — propagates to run_task
    return result
```

Note `ChatAbort` is caught in `run_task` (not `_run_flat`) so the
`agent.interrupt()` + sentinel logic lives at the session boundary, and the
`finally` memory block runs exactly once for both normal and aborted turns.

### 4. `cli.py::_run_chat` (modify) + `--fresh` arg

`_run_chat(fresh: bool)` gains: a SIGINT handler with an `in_task` flag, the
`on_step` I/O closure, and the raw-getch pause menu.

```python
async def _run_chat(fresh: bool = False) -> None:
    import signal
    from agent_controller.perception import warmup_perception
    from agent_controller.repl import ChatSession
    from agent_controller.repl_controls import (
        PauseAction, ChatAbort, decide_pause_action, format_step,
    )

    state = {"in_task": False, "pause": False}

    def _sigint(signum, frame):
        if state["in_task"]:
            state["pause"] = True          # request pause at next step boundary
        else:
            raise KeyboardInterrupt        # at prompt → existing arm/exit machine

    def on_step(step) -> None:
        try:
            print(format_step(step))
        except Exception:                  # noqa: BLE001 - progress is best-effort
            pass
        if not state["pause"]:
            return
        state["pause"] = False
        action = _pause_menu()             # blocking raw-char read
        if action is PauseAction.RESUME:
            return
        if action is PauseAction.ABORT:
            raise ChatAbort()
        if action is PauseAction.QUIT:
            raise KeyboardInterrupt        # bubble to dispatch's except → exit path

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
                print(); break
            except KeyboardInterrupt:
                if interrupt_armed:
                    print(); break
                interrupt_armed = True
                print("\n再按一次 Ctrl-C 退出")
                continue
            interrupt_armed = False
            state["in_task"] = True
            try:
                result = session.dispatch(line)
            except KeyboardInterrupt:
                print("\n⚠ 已退出"); break       # QUIT from the pause menu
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

The pause menu does the raw single-char read and maps it via the pure helper:

```python
def _pause_menu():
    """Blocking raw-char menu shown when a task is paused mid-run.

    Returns a PauseAction. Loops on unrecognized keys. Best-effort: if raw input
    is unavailable, default to RESUME so the task keeps going rather than hangs.
    """
    print("\n⏸  已暂停。Esc=继续  a/Enter=中止任务回到提示符  Ctrl-C=退出")
    while True:
        try:
            ch = _getch()
        except Exception:  # noqa: BLE001
            return PauseAction.RESUME
        action = decide_pause_action(ch)
        if action is not None:
            return action
```

`_getch()` is a **new** small helper in `cli.py` following the standard
cross-platform raw-read pattern (msvcrt `getwch` on Windows, termios/tty raw
read on POSIX) — the same approach Agent-S uses. It reads a single character; on
Windows Ctrl-C arrives as byte `0x03` (no SIGINT) so the menu maps it to QUIT
directly. (POSIX raw mode likewise delivers `0x03` as a byte.) Its concrete body
is spelled out in the implementation plan.

`_banner(fresh)` is a **new** trivial helper that returns the startup line,
appending a `（--fresh：每轮重置）` note when `fresh` is true.

`--fresh` wiring in `main()`:

```python
chat_parser = subparsers.add_parser("chat", help="Start an interactive REPL session")
chat_parser.add_argument(
    "--fresh", action="store_true",
    help="每轮都重置 agent 上下文（不跨轮保留对话记忆）",
)
...
if args.command == "chat":
    asyncio.run(_run_chat(fresh=getattr(args, "fresh", False)))
    return 0
```

`_resolve_raw_args` is unchanged: empty argv → `["chat"]` (so the bare command
still enters continuous chat; `--fresh` is opt-in via the explicit subcommand).

## Data Flow (one paused turn)

1. User types a task at `»`; `_run_chat` sets `in_task=True`, calls
   `session.dispatch(line)`.
2. `ChatSession._run_turn` → `run_task(..., on_step)` → `_run_flat` streams.
3. Each `ActionStep` → `on_step(step)` prints `Step N · click(btn_1)`.
4. User presses Ctrl-C mid-task → `_sigint` sees `in_task=True` → sets
   `pause=True` (no exception; current step's `exec` finishes).
5. Next step boundary → `on_step` sees `pause`, clears it, shows the menu,
   blocks on `_getch`.
6. Menu result:
   - **Esc/RESUME** → return; streaming continues at the next step.
   - **a/Enter/ABORT** → raise `ChatAbort` → caught in `run_task`, which calls
     `agent.interrupt()` and returns `"⚠ 已中止当前任务"`; the turn ends, prompt
     returns, session memory intact. Any steps already recorded persist
     normally through the `finally` block.
   - **Ctrl-C/QUIT** → raise `KeyboardInterrupt` → caught by dispatch's
     `except KeyboardInterrupt` in `_run_chat` → `break` → REPL exits.
7. `finally` resets `in_task=False`; result printed (unless empty).

## Error Handling (all best-effort, matching house style)

| Failure | Degradation |
|---|---|
| `format_step` / print raises | swallowed in `on_step`; no progress line, task continues |
| `smolagents` step types unimportable / stream shape differs | `_run_flat` falls back to plain `agent.run` → no progress/pause, **= today's behavior** |
| `_getch` unavailable (no TTY / non-interactive) | `_pause_menu` returns RESUME; task continues rather than hangs |
| `agent.interrupt()` raises on abort | swallowed; sentinel still returned |
| Turn raises any other exception | existing `_run_turn` try/except → `⚠ 任务执行出错：…`, session survives |
| Abort mid-turn | `except ChatAbort` in `run_task` calls `agent.interrupt()` and returns the sentinel; any steps already recorded persist normally via the `finally` block (best-effort) |

SIGINT handler is installed only for the duration of `_run_chat` and restored in
`finally`, so the single-shot `run` path and tests are unaffected.

## Testing Strategy

Pure units are fully unit-testable; the I/O closure is verified manually.

**`tests/test_repl_controls.py`** (new):
- `decide_pause_action`: table — `"\x1b"→RESUME`, `"a"/"A"/"\r"/"\n"→ABORT`,
  `"\x03"→QUIT`, `"z"→None`, `""→None`.
- `format_step`: fake step with `step_number=3` + `tool_calls=[FakeCall("click",
  {"target":"btn_1"})]` → `"Step 3 · click(btn_1)"`; fake with only
  `code_action="click('btn_1')\nmore"` → `"Step N · click('btn_1')"`; fake with
  nothing → `"Step N"` / `"Step"`; a step whose attribute access raises →
  caller swallows (covered in the on_step manual path, but `format_step` itself
  must not raise — assert it returns a string for a bare object()).

**`tests/test_runner_stream.py`** (new):
- `FakeAgent.run(task, stream=False, reset=True)` records the call and returns a
  string (existing non-stream path: `on_step=None` → plain run, calls recorded
  with no `stream`).
- `FakeAgent.run(task, stream=True, reset=…)` yields
  `[FakeActionStep(1), FakeActionStep(2), FakeFinalAnswerStep("done")]`; assert
  `on_step` called twice and `run_task` returns `"done"`. (Monkeypatch
  `ActionStep`/`FinalAnswerStep` symbols, or use real ones if importable.)
- `on_step` raising `ChatAbort` → `run_task` returns `"⚠ 已中止当前任务"` and
  `agent.interrupt()` was called once.
- import-failure fallback: force the `from smolagents import …` to raise →
  `_run_flat` calls plain `agent.run` (assert no `stream` kwarg used).

**`tests/test_repl.py`** (append):
- fresh mode: `ChatSession(agent, run_task=capture, fresh=True)` →
  `[c["reset"] for c in calls] == [True, True, True]` across three turns;
  default (`fresh=False`) still `[True, False, False]`.
- `on_step` forwarding: `ChatSession(agent, run_task=capture, on_step=sentinel)`
  → captured call sees `on_step is sentinel`.

**`tests/test_cli_args.py`** (append):
- `chat --fresh` parses with `args.command == "chat"` and `args.fresh is True`;
  `chat` alone → `args.fresh is False`.

**Manual verification** (documented in the plan, can't be unit-tested):
- progress lines appear per step; Ctrl-C mid-task → menu; Esc resumes; a/Enter
  aborts to `»` with session intact; Ctrl-C in menu quits; `--fresh` makes a
  follow-up turn not remember the previous one; non-`--fresh` does.

## File Summary

| File | Change | Lines (approx) |
|---|---|---|
| `src/agent_controller/repl_controls.py` | **new** — PauseAction, ChatAbort, decide_pause_action, format_step | ~55 |
| `src/agent_controller/repl.py` | add `on_step`/`fresh` params; `_run_turn` reset logic | ~6 changed |
| `src/agent_controller/memory/runner.py` | add `on_step` param; `_run_flat` helper; `ChatAbort` handling | ~30 |
| `src/agent_controller/cli.py` | `_run_chat(fresh)`: SIGINT handler, on_step closure, `_pause_menu`/`_getch`; `--fresh` arg | ~60 |
| `tests/test_repl_controls.py` | **new** | ~50 |
| `tests/test_runner_stream.py` | **new** | ~70 |
| `tests/test_repl.py` | append fresh + on_step tests | ~20 |
| `tests/test_cli_args.py` | append `--fresh` parse test | ~6 |
| `README.md` / `CLAUDE.md` | document the three features | docs |

## Open Risks (acknowledged, accepted)

- **Pause latency = one step.** A long code block (e.g. a slow `screenshot()` +
  many clicks in one step) delays the menu until that block returns. This is
  inherent to smolagents' step model and is the agreed-upon behavior.
- **`agent.run(stream=True)` API stability.** Pinned to smolagents 1.26.0;
  the import-guarded fallback means a future API change degrades to non-stream
  rather than breaking chat.
- **Windows-first.** `_getch` uses msvcrt on Windows (the verified platform) and
  termios/tty on POSIX; only the Windows path is manually verified this round.
