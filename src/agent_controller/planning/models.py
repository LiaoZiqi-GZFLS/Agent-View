"""Data models for hierarchical planning (Manager/Worker).

A Plan is the ordered list of Subtasks the Manager decomposed a task into; the
Worker executes one at a time and the Orchestrator threads outcomes back to the
Manager for replanning. Nothing here persists in Phase 1, so no to_dict/from_dict
is needed (contrast memory/models.py).

`status` is the source of truth ("pending" | "done" | "failed"); `done` is a
convenience mirror of status == "done" kept for readability. The orchestrator
sets both together.
"""

from dataclasses import dataclass, field
from typing import List, Optional


@dataclass
class Subtask:
    goal: str                          # "打开计算器" — what to accomplish
    context: str = ""                  # Manager's per-subtask hints (Agent-S C_{s_i})
    done: bool = False                 # mirror of status == "done"
    status: str = "pending"            # "pending" | "done" | "failed"


@dataclass
class Plan:
    subtasks: List[Subtask] = field(default_factory=list)

    def next_pending(self) -> Optional[Subtask]:
        """First subtask still pending (not done, not failed), or None."""
        for s in self.subtasks:
            if s.status == "pending":
                return s
        return None

    def remaining(self) -> List[Subtask]:
        """All still-pending subtasks."""
        return [s for s in self.subtasks if s.status == "pending"]

    def completed(self) -> List[Subtask]:
        """All successfully completed subtasks."""
        return [s for s in self.subtasks if s.status == "done"]


@dataclass
class SubtaskOutcome:
    subtask: Subtask
    result: str = ""                   # Worker's final_answer text (or error text)
    error: bool = False                # True if agent.run raised / signaled failure
    observation_changed: bool = False  # did the screen change during the subtask?


@dataclass
class JudgeResult:
    """Outcome of a listwise plan comparison (Phase 4). Ephemeral — not persisted."""

    best_index: int = 0    # index into the candidate list; always valid (clamped)
    reason: str = ""       # judge's short rationale (for logging/markup)
