"""Post-run reflection: ask an LLM to summarize the outcome and tag it."""
import json
import logging
from typing import List, Optional, Tuple

from agent_controller.config import settings
from agent_controller.memory.models import TrajectoryStep

logger = logging.getLogger(__name__)


class ReflectionEngine:
    def __init__(self, model: Optional[str] = None, api_key: Optional[str] = None, base_url: Optional[str] = None):
        self.model = model or settings.llm_model
        self.api_key = api_key or settings.llm_api_key
        self.base_url = base_url or settings.llm_base_url or None

    def reflect(
        self,
        task: str,
        steps: List[TrajectoryStep],
        error: Optional[BaseException] = None,
    ) -> Tuple[str, List[str]]:
        """Return (reflection, tags). Never raises."""
        try:
            prompt = self._build_prompt(task, steps, error)
            raw = self._complete(prompt, system=self._system_prompt())
            return self._parse(raw)
        except Exception:  # noqa: BLE001
            logger.warning("Reflection failed; returning empty reflection", exc_info=True)
            return "", []

    def _build_prompt(
        self,
        task: str,
        steps: List[TrajectoryStep],
        error: Optional[BaseException],
    ) -> str:
        outcome = "success" if error is None else f"failure: {error}"
        step_lines = "\n".join(
            f"{i + 1}. {s.tool} target={s.target!r} outcome={s.outcome}"
            for i, s in enumerate(steps)
        )
        return (
            f"Task: {task}\n"
            f"Outcome: {outcome}\n"
            f"Steps:\n{step_lines}\n\n"
            "Summarize in 1-2 sentences what was the key to success or the root cause of failure, "
            "and what to watch or avoid next time. "
            'Return only JSON: {"reflection": "...", "tags": ["..."]}'
        )

    def _system_prompt(self) -> str:
        return "You are a concise assistant that reflects on task execution. Always return valid JSON."

    def _complete(self, prompt: str, system: str) -> str:
        """Make the LLM call. Overridable in tests."""
        try:
            from litellm import completion
        except Exception:  # noqa: BLE001
            raise RuntimeError("litellm not available")
        kwargs = {"model": self.model, "messages": [{"role": "system", "content": system}, {"role": "user", "content": prompt}]}
        if self.api_key:
            kwargs["api_key"] = self.api_key
        if self.base_url:
            kwargs["base_url"] = self.base_url
        resp = completion(**kwargs)
        return resp.choices[0].message.content

    def _parse(self, raw: str) -> Tuple[str, List[str]]:
        if not raw:
            return "", []
        try:
            data = json.loads(raw)
            reflection = data.get("reflection", "")
            tags = data.get("tags", []) if isinstance(data.get("tags"), list) else []
            return reflection, tags
        except json.JSONDecodeError:
            return "", []
