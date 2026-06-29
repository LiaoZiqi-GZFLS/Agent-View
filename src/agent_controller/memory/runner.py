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
from agent_controller.memory.experience import ExperienceStore
from agent_controller.memory.reflection import ReflectionEngine
from agent_controller.memory.skill_extractor import ExperienceSkillExtractor
from agent_controller.recovery.stack import (
    CheckpointStack,
    set_current_stack,
    clear_current_stack,
)
from agent_controller.perception.window import get_active_window
from agent_controller.planning.orchestrator import Orchestrator
from agent_controller.repl_controls import ChatAbort

logger = logging.getLogger(__name__)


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


def run_task(agent, task: str, *, reset: bool = True, planning: bool | None = None, on_step=None):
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
        try:
            return _run_flat(agent, task, reset, on_step)
        except ChatAbort:
            try:
                agent.interrupt()
            except Exception:  # noqa: BLE001
                pass
            return "⚠ 已中止当前任务"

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

    result = None
    error = None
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
    finally:
        if mem_on:
            clear_current_recorder()
        if rec_on:
            clear_current_stack()
        if mem_on and recorder is not None and recorder.steps:
            try:
                created_at = datetime.now().isoformat(timespec="seconds")
                traj = recorder.to_trajectory(created_at=created_at)
                traj.success = error is None
                anti = None
                if settings.reflection_enabled:
                    try:
                        reflection, tags, anti = ReflectionEngine(model=settings.reflection_model).reflect(
                            task, recorder.steps, error
                        )
                        traj.reflection = reflection
                        traj.tags = tags
                    except Exception:  # noqa: BLE001
                        logger.warning("Reflection failed for task %r", task, exc_info=True)
                try:
                    store = ExperienceStore(
                        memory_path=settings.memory_path,
                        skills_path=settings.experience_store_path,
                        anti_patterns_path=settings.anti_patterns_path,
                    )
                    store.add_trajectory(traj)
                    if anti is not None:
                        try:
                            store.add_anti_pattern(anti)
                        except Exception:  # noqa: BLE001
                            logger.warning("Failed to persist anti-pattern", exc_info=True)
                except Exception:  # noqa: BLE001
                    logger.warning("Failed to persist trajectory for task %r", task, exc_info=True)
                if settings.experience_auto_extract:
                    try:
                        extractor = ExperienceSkillExtractor(
                            threshold=settings.experience_skill_extract_threshold,
                        )
                        new_skills, tapped = extractor.extract(store.load_trajectories())
                        for skill in new_skills:
                            store.add_skill(skill)
                        # Persist the tapped flag so these trajectories are not
                        # re-clustered into the same skill on the next run.
                        for t in tapped:
                            store.add_trajectory(t)
                    except Exception:  # noqa: BLE001
                        logger.warning("Experience skill extraction failed", exc_info=True)
            except Exception:  # noqa: BLE001
                logger.warning("Failed to process memory for task %r", task, exc_info=True)

    if error is not None:
        raise error

    return result
