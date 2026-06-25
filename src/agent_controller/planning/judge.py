"""Judge: the listwise plan-selection role (Phase 4, Behavior Best-of-N).

Given N candidate plans for the same task and the current screen, one LLM call
ranks them and returns the best index. Pure scoring — knows nothing about tools
or execution. Never raises: any LLM/parse failure degrades to best_index=0,
which equals picking the first candidate (today's single-plan behavior).
"""

import json
import logging
from typing import List, Optional

import litellm

from agent_controller.config import settings
from agent_controller.planning.models import JudgeResult, Plan

logger = logging.getLogger(__name__)


_JUDGE_SYS = (
    "你是一个桌面自动化任务的计划评审员。给定同一个任务的多个候选计划，"
    "请选出最可能在当前屏幕上成功完成任务的那个：优先正确、具体、步骤顺序合理、"
    "粒度适中的拆解。只输出一个 JSON 对象，形如 "
    '{"best": <候选编号>, "reason": "<一句话理由>"}，候选编号从 0 开始，不要输出多余文字。'
)


def _render_candidates(candidates: List[Plan]) -> str:
    """Number each candidate 0..N-1, listing its ordered subtask goals."""
    blocks = []
    for i, plan in enumerate(candidates):
        goals = "；".join(s.goal for s in plan.subtasks) or "（空计划）"
        blocks.append(f"候选 {i}：{goals}")
    return "\n".join(blocks)


class Judge:
    """LLM plan-comparison role. One listwise call; total and side-effect-free."""

    def __init__(self, model: str = "", api_key=None, base_url: str = ""):
        self.model = (
            model
            or settings.planning_judge_model
            or settings.planning_model
            or settings.llm_model
        )
        self.api_key = api_key if api_key is not None else settings.llm_api_key
        self.base_url = base_url or settings.llm_base_url

    def _complete(self, prompt: str, system: str) -> str:
        """One LLM round-trip. Overridden in tests."""
        resp = litellm.completion(
            model=self.model,
            api_key=self.api_key or None,
            api_base=self.base_url or None,
            messages=[
                {"role": "system", "content": system},
                {"role": "user", "content": prompt},
            ],
        )
        choice = resp.choices[0] if resp.choices else None
        message = getattr(choice, "message", None) if choice else None
        content = getattr(message, "content", None) if message else None
        return (content or "").strip()

    def select(self, task: str, candidates: List[Plan], observation: str) -> JudgeResult:
        n = len(candidates)
        if n == 0:
            return JudgeResult(best_index=0, reason="")
        if n == 1:
            return JudgeResult(best_index=0, reason="单一候选")

        prompt = (
            f"用户任务：{task}\n\n"
            f"当前屏幕：\n{observation}\n\n"
            f"候选计划：\n{_render_candidates(candidates)}\n\n"
            "请选出最佳候选。"
        )
        try:
            raw = self._complete(prompt, _JUDGE_SYS)
            idx, reason = _parse_choice(raw)
        except Exception:  # noqa: BLE001 - judging must never break the run
            logger.warning("Judge.select failed; defaulting to candidate 0", exc_info=True)
            return JudgeResult(best_index=0, reason="评审失败，回退首个候选")
        # Clamp into [0, n-1]; never trust the model's index.
        idx = max(0, min(idx, n - 1))
        return JudgeResult(best_index=idx, reason=reason)


def _parse_choice(raw: str) -> "tuple[int, str]":
    """Extract (best_index, reason) from an LLM reply. Tolerant; raises only on
    truly unparseable input (caught by the caller)."""
    text = (raw or "").strip()
    start = text.find("{")
    end = text.rfind("}")
    if start != -1 and end != -1 and end > start:
        data = json.loads(text[start : end + 1])
        if isinstance(data, dict):
            idx = int(data.get("best", 0))
            reason = str(data.get("reason", "")).strip()
            return idx, reason
    # No JSON object found → treat as a fallback to candidate 0.
    return 0, ""
