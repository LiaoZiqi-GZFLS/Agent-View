"""Worker: executes ONE subtask by reusing the existing CodeAgent.

Each subtask gets a fresh agent context via reset=True (the isolation Agent-S's
Worker depends on), while the process-global recorder and checkpoint stack
persist (they are module-level singletons, not ContextVars, because smolagents
runs tools in a worker thread). So every subtask's actions still accrue into the
one task trajectory and share stuck-detection. Best-effort: an agent error
becomes SubtaskOutcome(error=True), never propagates.
"""

import logging

from agent_controller.planning.models import Subtask, SubtaskOutcome

logger = logging.getLogger(__name__)


def build_worker_prompt(subtask: Subtask, context: str = "") -> str:
    """Build a focused single-subgoal prompt for the agent."""
    lines = [f"当前子任务目标：{subtask.goal}"]
    ctx = context or subtask.context
    if ctx:
        lines.append(f"补充信息：{ctx}")
    lines.append(
        "请使用可用的桌面与代码工具完成这个子任务，完成后用 final_answer() 简要说明结果。"
    )
    return "\n".join(lines)


class Worker:
    """Pure execution role around a smolagents CodeAgent."""

    def __init__(self, agent):
        self.agent = agent

    def run(self, subtask: Subtask, context: str = "") -> SubtaskOutcome:
        prompt = build_worker_prompt(subtask, context)
        try:
            result = self.agent.run(prompt, reset=True)
            return SubtaskOutcome(subtask=subtask, result=str(result), error=False)
        except Exception as exc:  # noqa: BLE001 - a subtask failure is data, not a crash
            logger.warning("Worker subtask failed: %s", subtask.goal, exc_info=True)
            return SubtaskOutcome(subtask=subtask, result=str(exc), error=True)
