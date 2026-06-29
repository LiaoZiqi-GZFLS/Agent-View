"""Orchestrator: the plan→execute→replan control loop (Agent-S2 PHP).

Wraps a CodeAgent. When planning is enabled, run_task delegates here instead of
calling agent.run directly. Best-effort and bounded: any unexpected error
degrades to a plain agent.run(task), so a planning bug can never make a task
un-runnable. Reads planning_* knobs from settings.
"""

import logging
from typing import Callable, List, Optional

from agent_controller.agent.verify import classify_change
from agent_controller.config import settings
from agent_controller.planning.behavior import BestOfNPlanner
from agent_controller.planning.manager import Manager
from agent_controller.planning.models import Subtask
from agent_controller.planning.worker import Worker

logger = logging.getLogger(__name__)


def _safe_perceive() -> str:
    """perceive_screen, lazily imported, best-effort."""
    try:
        from agent_controller.perception import perceive_screen

        return perceive_screen()
    except Exception:  # noqa: BLE001
        logger.warning("perceive_screen failed in orchestrator", exc_info=True)
        return ""


def _safe_capture():
    """_capture_screen, lazily imported, best-effort (None on failure)."""
    try:
        from agent_controller.perception import _capture_screen

        return _capture_screen()
    except Exception:  # noqa: BLE001
        return None


class Orchestrator:
    def __init__(
        self,
        agent,
        manager: Optional[Manager] = None,
        worker: Optional[Worker] = None,
        perceive: Optional[Callable[[], str]] = None,
        capture: Optional[Callable[[], object]] = None,
    ):
        self.agent = agent
        self.manager = manager or Manager()
        self.worker = worker or Worker(agent)
        self._perceive = perceive or _safe_perceive
        self._capture = capture or _safe_capture
        # Set by run(): True = task truly completed, False = failed/aborted/degraded.
        # run_task reads this to set Trajectory.success correctly (a "max failures"
        # or "max subtasks" termination is a real failure, not a success).
        self.succeeded: Optional[bool] = None
        # Flips to True once a Worker has begun executing a subtask, i.e. desktop
        # side effects may already exist. Gates the exception fallback below.
        self._acted: bool = False

    def run(self, task: str) -> str:
        self.succeeded = None
        self._acted = False
        try:
            return self._run(task)
        except Exception:  # noqa: BLE001 - a planning bug must never break the task
            self.succeeded = False
            if self._acted:
                # A Worker already executed at least one subtask, so re-running the
                # whole task via agent.run would duplicate irreversible side effects
                # (re-click "send", re-create files). Report the interruption instead.
                logger.warning(
                    "Orchestrator failed after actions executed; not re-running to avoid duplicate side effects",
                    exc_info=True,
                )
                return f"任务「{task}」规划执行中断（已执行部分动作，未自动重跑以避免重复操作）。"
            logger.warning(
                "Orchestrator failed before any action; falling back to flat run", exc_info=True
            )
            return self.agent.run(task)

    def _run(self, task: str) -> str:
        if settings.planning_bon_enabled:
            plan = BestOfNPlanner(self.manager).plan(task, self._perceive())
        else:
            plan = self.manager.plan(task, self._perceive())
        completed: List[Subtask] = []
        failures = 0
        guard = 0
        while guard < settings.planning_max_subtasks:
            guard += 1
            sub = plan.next_pending()
            if sub is None:
                return self._final(task, completed, "all subtasks done", success=True)

            before = self._capture()
            self._acted = True  # a Worker is about to act → side effects possible
            outcome = self.worker.run(sub, sub.context)
            after = self._capture()
            outcome.observation_changed = classify_change(before, after) == "changed"

            if outcome.error:
                sub.status = "failed"
                failures += 1
                if failures >= settings.planning_max_failures:
                    return self._final(task, completed, "max failures reached", success=False)
            else:
                sub.status = "done"
                sub.done = True
                failures = 0
                completed.append(sub)

            if settings.planning_replan:
                plan = self.manager.replan(
                    task, completed, plan.remaining(), self._perceive(), outcome
                )
            # else: keep the plan; next_pending advances since sub is no longer pending.

        return self._final(task, completed, "max subtasks reached", success=False)

    def _final(self, task: str, completed: List[Subtask], reason: str, success: bool) -> str:
        self.succeeded = success
        done = "；".join(s.goal for s in completed) or "（无）"
        return f"任务「{task}」结束（{reason}）。已完成子任务：{done}"
