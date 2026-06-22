"""Session-scoped trajectory recorder, exposed via a contextvar.

Action tools push a step onto the "current" recorder while a recorded run is
active. Outside a recorded run the current recorder is None and pushes are
no-ops, so tools stay usable (and tests stay untouched) without a run wrapper.
"""
from contextvars import ContextVar
from typing import List, Optional

from agent_controller.memory.models import Trajectory, TrajectoryStep

_current_recorder: ContextVar[Optional["TrajectoryRecorder"]] = ContextVar(
    "current_recorder", default=None
)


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
    _current_recorder.set(rec)


def get_current_recorder() -> Optional[TrajectoryRecorder]:
    return _current_recorder.get()


def clear_current_recorder() -> None:
    _current_recorder.set(None)
