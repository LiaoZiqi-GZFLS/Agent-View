"""Manager: the planning role.

Decomposes a task into ordered subtasks and replans the remaining ones after
each execution. One LLM call per (re)plan, parsed defensively — never raises;
degrades to a single whole-task subtask (plan) or keeps the remaining list
(replan).
"""

import json
import logging
from typing import List

from agent_controller.planning.models import Subtask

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

    # Fallback: one subtask per non-empty line.
    lines = [ln.strip(" -*\t") for ln in text.splitlines()]
    return [Subtask(goal=ln) for ln in lines if ln]
