"""BestOfNPlanner: plan-level Behavior Best-of-N (Phase 4).

Samples N candidate plans from the Manager at non-zero temperature, dedups them
structurally, and — only when ≥2 distinct candidates remain — asks the Judge to
pick one via a single listwise LLM call. Pure orchestration: no side effects, no
actions taken. Never raises; every failure mode degrades to candidates[0], which
equals today's single-plan behavior.
"""

import logging
from typing import List, Optional

from agent_controller.config import settings
from agent_controller.planning.judge import Judge
from agent_controller.planning.manager import Manager
from agent_controller.planning.models import Plan

logger = logging.getLogger(__name__)


def _plan_key(plan: Plan):
    """Structural identity of a plan: the tuple of its ordered subtask goals."""
    return tuple(s.goal for s in plan.subtasks)


class BestOfNPlanner:
    def __init__(
        self,
        manager: Manager,
        judge: Optional[Judge] = None,
        n: Optional[int] = None,
        temperature: Optional[float] = None,
    ):
        self.manager = manager
        self.judge = judge or Judge()
        self.n = n if n is not None else settings.planning_bon_n
        self.temperature = (
            temperature if temperature is not None else settings.planning_bon_temperature
        )

    def plan(self, task: str, observation: str) -> Plan:
        # 1. Sample up to n candidates. Manager.plan already never raises.
        candidates: List[Plan] = []
        for _ in range(max(1, self.n)):
            candidates.append(
                self.manager.plan(task, observation, temperature=self.temperature)
            )

        # 2. Deduplicate by structural key, preserving order.
        distinct: List[Plan] = []
        seen = set()
        for plan in candidates:
            key = _plan_key(plan)
            if key not in seen:
                seen.add(key)
                distinct.append(plan)

        # 3. ≤1 distinct candidate → no judging needed.
        if len(distinct) <= 1:
            return distinct[0] if distinct else candidates[0]

        # 4. Listwise judge selects the best; any failure → first candidate.
        try:
            result = self.judge.select(task, distinct, observation)
            idx = max(0, min(result.best_index, len(distinct) - 1))
            logger.info("Best-of-N chose candidate %d: %s", idx, result.reason)
            return distinct[idx]
        except Exception:  # noqa: BLE001 - Bo-N must never break the run
            logger.warning("BestOfNPlanner judging failed; using first candidate", exc_info=True)
            return distinct[0]
