"""Session-scoped trajectory recorder, exposed via a process-global holder.

Action tools push a step onto the "current" recorder while a recorded run is
active. Outside a recorded run the current recorder is None and pushes are
no-ops, so tools stay usable (and tests stay untouched) without a run wrapper.

The "current" recorder is a plain module-level global, NOT a ContextVar:
smolagents executes tool calls in a worker thread, and a ContextVar set on the
main thread would read None there — so tools would record nothing and no
trajectory would ever persist. The CLI runs one task per process (run_task
brackets set/clear), so process-global session state is both correct and
visible wherever a tool runs.
"""
from typing import List, Optional

from agent_controller.memory.models import Trajectory, TrajectoryStep

_current_recorder: Optional["TrajectoryRecorder"] = None


class TrajectoryRecorder:
    def __init__(self, task: str, app: str = ""):
        self.task = task
        self.app = app
        self.steps: List[TrajectoryStep] = []

    def add_step(self, step: TrajectoryStep) -> None:
        self.steps.append(step)

    def to_trajectory(self, created_at: str) -> Trajectory:
        return Trajectory(
            task=self.task, app=self.app, steps=list(self.steps), created_at=created_at
        )


def set_current_recorder(rec: Optional[TrajectoryRecorder]) -> None:
    global _current_recorder
    _current_recorder = rec


def get_current_recorder() -> Optional[TrajectoryRecorder]:
    return _current_recorder


def clear_current_recorder() -> None:
    global _current_recorder
    _current_recorder = None
