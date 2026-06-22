"""Session-scoped checkpoint stack, exposed via a process-global holder.

Holds the safe points pushed during one task run plus the counters used for
stuck-detection. Outside a recorded run the current stack is None and callers
no-op. The stuck threshold is passed in at construction so action tools never
need to read settings — keeps them decoupled and easy to test.

The "current" stack is a plain module-level global, NOT a ContextVar: smolagents
executes tool calls in a worker thread, and a ContextVar set on the main thread
would read None there, silently disabling recovery. The CLI runs one task per
process (run_task brackets set/clear), so process-global session state is both
correct and visible wherever a tool runs.
"""
from typing import List, Optional

from agent_controller.recovery.models import Checkpoint

_current_stack: Optional["CheckpointStack"] = None


class CheckpointStack:
    """In-memory stack of checkpoints with stuck-detection counters."""

    def __init__(self, stuck_threshold: int = 2):
        self.entries: List[Checkpoint] = []
        self.actions_seen: int = 0
        self.consecutive_unchanged: int = 0
        self.stuck_threshold = stuck_threshold

    def push(self, cp: Checkpoint) -> None:
        self.entries.append(cp)

    def peek(self) -> Optional[Checkpoint]:
        return self.entries[-1] if self.entries else None

    def find(self, label: str) -> Optional[Checkpoint]:
        for cp in reversed(self.entries):  # nearest match from the top
            if cp.label == label:
                return cp
        return None

    def note_outcome(self, outcome: str) -> Optional[str]:
        """Update counters from a verify outcome; return a stuck-suggestion or None.

        - "changed": reset the unchanged streak.
        - "unchanged": extend the streak; at/over threshold, return a hint.
        - "unverified": neither count toward nor reset the streak.
        Every call increments actions_seen.
        """
        self.actions_seen += 1
        if outcome == "changed":
            self.consecutive_unchanged = 0
            return None
        if outcome == "unchanged":
            self.consecutive_unchanged += 1
            if self.consecutive_unchanged >= self.stuck_threshold:
                top = self.peek()
                hint = f"restore('{top.label}')" if top is not None else "restore()"
                return (
                    f"⚠️ 已连续 {self.consecutive_unchanged} 次屏幕无变化，"
                    f"可 {hint} 回到安全点重新决策"
                )
        return None  # unverified


def set_current_stack(stack: Optional[CheckpointStack]) -> None:
    global _current_stack
    _current_stack = stack


def get_current_stack() -> Optional[CheckpointStack]:
    return _current_stack


def clear_current_stack() -> None:
    global _current_stack
    _current_stack = None
