"""Run a task with action-memory recording.

Wraps ``agent.run(task)``: a session recorder collects the steps the tools
execute, and on SUCCESS the trajectory is persisted. Failures propagate and
are not recorded (only successful paths are remembered). All persistence is
best-effort — a store failure never masks a completed task.
"""
import logging
from datetime import datetime

from agent_controller.config import settings
from agent_controller.memory.recorder import (
    TrajectoryRecorder,
    set_current_recorder,
    clear_current_recorder,
)
from agent_controller.memory.store import MemoryStore
from agent_controller.perception.window import get_active_window

logger = logging.getLogger(__name__)


def run_task(agent, task: str):
    """Run ``task`` on ``agent``, recording the trajectory on success."""
    if not settings.memory_enabled:
        return agent.run(task)

    try:
        app = get_active_window().title
    except Exception:  # noqa: BLE001 - context is optional
        app = ""

    rec = TrajectoryRecorder(task=task, app=app)
    set_current_recorder(rec)
    try:
        result = agent.run(task)
    finally:
        clear_current_recorder()

    # Only persist a non-empty path. An empty trajectory is not a useful recall
    # example, and persisting it would overwrite any prior good trajectory for
    # the same task (MemoryStore.add replaces same-task entries).
    if rec.steps:
        try:
            traj = rec.to_trajectory(created_at=datetime.now().isoformat(timespec="seconds"))
            MemoryStore(settings.memory_path).add(traj)
        except Exception:  # noqa: BLE001 - recording must never break the task
            logger.warning("Failed to persist trajectory for task %r", task, exc_info=True)

    return result
