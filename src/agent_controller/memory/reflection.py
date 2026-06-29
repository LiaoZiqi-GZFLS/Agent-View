"""Post-run reflection: ask an LLM to summarize the outcome and tag it."""
import json
import logging
from datetime import datetime
from typing import List, Optional, Tuple

from agent_controller.config import settings
from agent_controller.memory.models import TrajectoryStep, AntiPattern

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
    ) -> Tuple[str, List[str], Optional[AntiPattern]]:
        """Return (reflection, tags, optional_anti_pattern). Never raises."""
        try:
            prompt = self._build_prompt(task, steps, error)
            raw = self._complete(prompt, system=self._system_prompt())
            reflection, tags, workaround = self._parse(raw)
            anti = None
            if error is not None and (reflection or workaround):
                anti = AntiPattern(
                    symptom=str(error),
                    cause=reflection,
                    workaround=workaround,
                    tags=tags,
                    source_task=task,
                    created_at=datetime.now().isoformat(timespec="seconds"),
                )
            return reflection, tags, anti
        except Exception:  # noqa: BLE001
            logger.warning("Reflection failed; returning empty reflection", exc_info=True)
            return "", [], None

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
            'Return only JSON: {"reflection": "...", "tags": ["..."], "workaround": "..."}'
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
        # #7: bound the call so a stuck provider can't block the run's tail forever.
        if settings.llm_timeout:
            kwargs["timeout"] = settings.llm_timeout
        if settings.llm_num_retries:
            kwargs["num_retries"] = settings.llm_num_retries
        resp = completion(**kwargs)
        return resp.choices[0].message.content

    def _parse(self, raw: str) -> Tuple[str, List[str], str]:
        if not raw:
            return "", [], ""
        try:
            data = json.loads(raw)
            reflection = data.get("reflection", "")
            tags = data.get("tags", []) if isinstance(data.get("tags"), list) else []
            workaround = data.get("workaround", "")
            return reflection, tags, workaround
        except json.JSONDecodeError:
            return "", [], ""
