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
import time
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


def _estimate_tokens(text: str) -> int:
    """Rough token estimate: ~4 characters per token for CJK/Latin mixed text."""
    return max(1, len(text) // 4)


def _print_debug_summary(task: str, result, elapsed: float) -> None:
    """Print per-turn debug stats: timing and estimated context/token usage.

    Called while the session recorder is still active so we can count the
    trajectory. Output goes to stdout with a [DEBUG] header.
    """
    from agent_controller.memory.recorder import get_current_recorder

    recorder = get_current_recorder()
    if recorder is not None:
        step_count = len(recorder.steps)
        traj_tokens = _estimate_tokens(
            str([s.to_dict() for s in recorder.steps])
        )
    else:
        step_count = 0
        traj_tokens = 0

    task_tokens = _estimate_tokens(task)
    result_tokens = _estimate_tokens(str(result))
    total_tokens = task_tokens + result_tokens + traj_tokens

    sep = "\n" + "-" * 40
    print(
        f"\n[DEBUG] turn summary{sep}\n"
        f"elapsed: {elapsed:.2f}s\n"
        f"steps: {step_count}\n"
        f"estimated tokens  task={task_tokens}  result={result_tokens}  "
        f"trajectory={traj_tokens}  total≈{total_tokens}\n"
        f"[DEBUG] end turn summary\n",
        flush=True,
    )


# #6: sequencing markers that signal a multi-stage task worth decomposing.
# Over-matching is safe — it only keeps the existing planning path; the risk
# direction (skipping planning for something complex) still degrades to the
# flat agent loop, which can multi-step on its own.
_MULTI_STEP_MARKERS = (
    "然后", "接着", "再", "并", "并且", "之后", "最后", "依次", "分别",
    "步骤", "first", "then", "after that", "->", "→", ";", "；",
)


def _is_simple_task(task: str) -> bool:
    """Heuristic (#6): a single, short, single-clause instruction the flat agent
    loop handles fine without hierarchical planning. Conservative — anything
    long, multi-clause, or carrying a sequencing marker is treated as NOT simple
    (keep planning). Best-effort; only consulted when planning_skip_simple is on.
    """
    t = (task or "").strip()
    if not t:
        return True
    if len(t) > 60:
        return False
    low = t.lower()
    for marker in _MULTI_STEP_MARKERS:
        if marker in t or marker in low:
            return False
    if t.count("，") + t.count(",") >= 2:
        return False
    return True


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
    if planning is None:
        # Default routing: honor planning_enabled, but skip planning for
        # trivially simple tasks (#6) — they run fine on the flat loop and avoid
        # the order-of-magnitude LLM amplification a Manager/Worker decomposition
        # incurs. An explicit `planning=` from the caller is never second-guessed.
        plan_on = settings.planning_enabled
        if plan_on and settings.planning_skip_simple and _is_simple_task(task):
            plan_on = False
            logger.debug("Task %r judged simple; skipping planning (flat path)", task)
    else:
        plan_on = planning
    if not mem_on and not rec_on and not plan_on:
        start = time.perf_counter() if settings.debug_visual else None
        try:
            return _run_flat(agent, task, reset, on_step)
        except ChatAbort:
            try:
                agent.interrupt()
            except Exception:  # noqa: BLE001
                pass
            result = "⚠ 已中止当前任务"
            return result
        finally:
            if start is not None:
                _print_debug_summary(task, "(fast path returned)", time.perf_counter() - start)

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
    orch = None
    start = time.perf_counter() if settings.debug_visual else None
    try:
        if plan_on:
            orch = Orchestrator(agent)
            result = orch.run(task)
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
        if start is not None and error is None:
            _print_debug_summary(task, result, time.perf_counter() - start)
        if mem_on:
            clear_current_recorder()
        if rec_on:
            clear_current_stack()
        if mem_on and recorder is not None and recorder.steps:
            try:
                created_at = datetime.now().isoformat(timespec="seconds")
                traj = recorder.to_trajectory(created_at=created_at)
                # The planning path swallows mid-plan failures (Orchestrator never
                # raises on "max failures"/"max subtasks"), so `error is None` is not
                # enough to call the task a success. Consult the orchestrator's
                # structured status: only `succeeded is True` counts as done; an
                # explicit False (or a raised exception) marks the trajectory failed
                # so the experience/skill layers don't learn from a failed run.
                planning_failed = getattr(orch, "succeeded", None) is False
                traj.success = (error is None) and not planning_failed
                # Reflection's failure path (anti-pattern extraction) keys off a
                # non-None error; synthesize one for a swallowed planning failure so
                # the reflection is labeled a failure rather than "key to success".
                reflect_error = error
                if reflect_error is None and planning_failed:
                    reflect_error = RuntimeError("规划未能完成任务（子任务失败或超出上限）")
                anti = None
                # #5: reflection is an extra LLM call. Run it only when the run
                # failed (we want the anti-pattern) OR it was long enough to be
                # worth learning from (>= reflection_min_steps). Short successful
                # tasks — the common case — skip it. A skipped reflection leaves
                # tags empty, so such trajectories simply don't feed skill
                # extraction (acceptable: they're the trivial ones).
                do_reflect = settings.reflection_enabled and (
                    not traj.success or len(recorder.steps) >= settings.reflection_min_steps
                )
                if do_reflect:
                    try:
                        reflection, tags, anti = ReflectionEngine(model=settings.reflection_model).reflect(
                            task, recorder.steps, reflect_error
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
                        # #5: batch the writes — one skills write and one
                        # trajectories write instead of one per item.
                        store.add_skills(new_skills)
                        # Persist the tapped flag so these trajectories are not
                        # re-clustered into the same skill on the next run.
                        store.add_trajectories(tapped)
                    except Exception:  # noqa: BLE001
                        logger.warning("Experience skill extraction failed", exc_info=True)
            except Exception:  # noqa: BLE001
                logger.warning("Failed to process memory for task %r", task, exc_info=True)

    if error is not None:
        raise error

    return result
