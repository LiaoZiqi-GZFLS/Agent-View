"""Manager: the planning role.

Decomposes a task into ordered subtasks and replans the remaining ones after
each execution. One LLM call per (re)plan, parsed defensively — never raises;
degrades to a single whole-task subtask (plan) or keeps the remaining list
(replan).
"""

import json
import logging
import re
from typing import List

import litellm

from agent_controller.config import settings
from agent_controller.planning.models import Plan, Subtask, SubtaskOutcome

logger = logging.getLogger(__name__)


def parse_subtasks(raw: str) -> List[Subtask]:
    """Parse an LLM reply into a list of Subtasks. Tolerant and total.

    Strategy: extract the first '[' through the last ']' and json.loads it. If
    that yields a list, coerce each element (dict with a "goal", or a bare
    string) into a Subtask and return — including an empty list for "[]".
    Otherwise fall back to one Subtask per non-empty line. Never raises.
    """
    text = (raw or "").strip()
    if not text:
        return []

    start = text.find("[")
    end = text.rfind("]")
    if start != -1 and end != -1 and end > start:
        snippet = text[start : end + 1]
        try:
            data = json.loads(snippet)
        except Exception:  # noqa: BLE001 - malformed JSON degrades to line parsing
            data = None
        if isinstance(data, list):
            subs: List[Subtask] = []
            for item in data:
                if isinstance(item, dict):
                    goal = str(item.get("goal", "")).strip()
                    if goal:
                        subs.append(
                            Subtask(goal=goal, context=str(item.get("context", "")).strip())
                        )
                elif isinstance(item, str) and item.strip():
                    subs.append(Subtask(goal=item.strip()))
            # A parsed list (even empty) is authoritative — do not fall through.
            return subs

    # Fallback: one subtask per non-empty line. Strip common markdown list
    # markers (``1.`` / ``-`` / ``*`` / ``- [ ]``) the LLM may prepend so a goal
    # comes out as "open calc", not "1. open calc".
    _MARKER = re.compile(r"^\s*(?:[-*+]\s+\[[ xX]\]\s+|\d+[.)]\s+|[-*+]\s+)")
    lines = [_MARKER.sub("", ln).strip(" -*\t") for ln in text.splitlines()]
    return [Subtask(goal=ln) for ln in lines if ln]


_PLAN_SYS = (
    "你是一个桌面自动化任务的规划器。把用户任务拆解为有序、具体、可独立执行的子任务。"
    "只输出一个 JSON 数组，每个元素形如 "
    '{"goal": "子任务目标", "context": "执行提示(可选)"}，不要输出多余文字。'
    "子任务粒度适中：每个对应一个明确阶段（如打开某应用、在某界面输入、点击某按钮）。"
)


class Manager:
    """LLM planning role. Pure planning — knows nothing about tools or clicking."""

    def __init__(self, model: str = "", api_key=None, base_url: str = ""):
        self.model = model or settings.planning_model or settings.llm_model
        self.api_key = api_key if api_key is not None else settings.llm_api_key
        self.base_url = base_url or settings.llm_base_url

    def _complete(self, prompt: str, system: str, temperature=None) -> str:
        """One LLM round-trip. Overridden in tests.

        temperature is threaded only when not None so the default planning call
        is byte-for-byte unchanged (and 2-arg test stubs keep working).
        """
        kwargs = {}
        if temperature is not None:
            kwargs["temperature"] = temperature
        # #7: bound the call so a stuck provider can't block planning forever.
        if settings.llm_timeout:
            kwargs["timeout"] = settings.llm_timeout
        if settings.llm_num_retries:
            kwargs["num_retries"] = settings.llm_num_retries
        resp = litellm.completion(
            model=self.model,
            api_key=self.api_key or None,
            api_base=self.base_url or None,
            messages=[
                {"role": "system", "content": system},
                {"role": "user", "content": prompt},
            ],
            **kwargs,
        )
        choice = resp.choices[0] if resp.choices else None
        message = getattr(choice, "message", None) if choice else None
        content = getattr(message, "content", None) if message else None
        return (content or "").strip()

    def plan(self, task: str, observation: str, temperature=None) -> Plan:
        prompt = (
            f"用户任务：{task}\n\n"
            f"当前屏幕：\n{observation}\n\n"
            "请把任务拆解为有序子任务。"
        )
        try:
            if temperature is None:
                raw = self._complete(prompt, _PLAN_SYS)
            else:
                raw = self._complete(prompt, _PLAN_SYS, temperature=temperature)
            subs = parse_subtasks(raw)
        except Exception:  # noqa: BLE001 - planning must never break the run
            logger.warning("Manager.plan failed; falling back to single subtask", exc_info=True)
            subs = []
        if not subs:
            subs = [Subtask(goal=task)]
        return Plan(subtasks=subs)

    def replan(
        self,
        task: str,
        completed: List["Subtask"],
        remaining: List["Subtask"],
        observation: str,
        last_outcome: "SubtaskOutcome",
    ) -> Plan:
        done_str = "；".join(s.goal for s in completed) or "（无）"
        remaining_str = "；".join(s.goal for s in remaining) or "（无）"
        last_goal = last_outcome.subtask.goal if last_outcome else "（无）"
        status = "失败" if (last_outcome and last_outcome.error) else "成功"
        changed = (
            "屏幕已变化"
            if (last_outcome and last_outcome.observation_changed)
            else "屏幕未明显变化"
        )
        result_text = last_outcome.result if last_outcome else ""
        prompt = (
            f"用户任务：{task}\n"
            f"已完成子任务：{done_str}\n"
            f"刚执行子任务：{last_goal}（{status}，{changed}）\n"
            f"执行返回：{result_text}\n"
            f"原计划剩余子任务：{remaining_str}\n\n"
            f"当前屏幕：\n{observation}\n\n"
            "请根据当前进展给出**剩余还需要做的**子任务列表（JSON 数组）。"
            "若任务已全部完成，返回空数组 []。"
        )
        try:
            subs = parse_subtasks(self._complete(prompt, _PLAN_SYS))
        except Exception:  # noqa: BLE001 - keep the known remaining list on failure
            logger.warning("Manager.replan failed; keeping remaining plan", exc_info=True)
            subs = [Subtask(goal=s.goal, context=s.context) for s in remaining]
        return Plan(subtasks=subs)
