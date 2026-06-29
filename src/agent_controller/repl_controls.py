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
