"""Run a task with action-memory recording and recovery checkpointing.

Wraps ``agent.run(task)`` as the single task-session boundary. Three independent
cross-cutting concerns hang off it, each gated by its own setting:
- planning: when enabled, an ``Orchestrator`` decomposes the task into subtasks
  (Manager/Worker) instead of a single flat ``agent.run``; disabled restores the
  flat path.
- memory: a session recorder collects steps; on SUCCESS a non-empty trajectory
  is persisted (failures and empty paths are not).
- recovery: a session CheckpointStack is exposed for the checkpoint/restore
  tools and stuck-detection.
All are best-effort — a store failure never masks a completed task. If all three
are disabled the wrapper is bypassed entirely.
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
from agent_controller.recovery.stack import (
    CheckpointStack,
    set_current_stack,
    clear_current_stack,
)
from agent_controller.perception.window import get_active_window
from agent_controller.planning.orchestrator import Orchestrator

logger = logging.getLogger(__name__)


def run_task(agent, task: str):
    """Run ``task`` on ``agent`` with memory recording and recovery checkpointing."""
    mem_on = settings.memory_enabled
    rec_on = settings.recovery_enabled
    plan_on = settings.planning_enabled
    if not mem_on and not rec_on and not plan_on:
        return agent.run(task)

    recorder = None
    if mem_on:
        try:
            app = get_active_window().title
        except Exception:  # noqa: BLE001 - context is optional
            app = ""
        recorder = TrajectoryRecorder(task=task, app=app)
        set_current_recorder(recorder)
    if rec_on:
        set_current_stack(CheckpointStack(stuck_threshold=settings.recovery_stuck_threshold))

    try:
        if plan_on:
            result = Orchestrator(agent).run(task)
        else:
            result = agent.run(task)
    finally:
        if mem_on:
            clear_current_recorder()
        if rec_on:
            clear_current_stack()

    # Persist only a non-empty successful trajectory. An empty path is not a
    # useful recall example and would overwrite a prior good one (same task).
    if recorder is not None and recorder.steps:
        try:
            traj = recorder.to_trajectory(
                created_at=datetime.now().isoformat(timespec="seconds")
            )
            MemoryStore(settings.memory_path).add(traj)
        except Exception:  # noqa: BLE001 - recording must never break the task
            logger.warning("Failed to persist trajectory for task %r", task, exc_info=True)

    return result
