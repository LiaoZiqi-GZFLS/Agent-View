"""Batch-extract reusable ExperienceSkill objects from successful trajectories."""
import json
import logging
from collections import defaultdict
from datetime import datetime
from typing import List, Tuple

from agent_controller.config import settings
from agent_controller.memory.models import ExperienceSkill, Trajectory

logger = logging.getLogger(__name__)


class ExperienceSkillExtractor:
    def __init__(self, threshold: int = 3, model: str = "", api_key: str = "", base_url: str = ""):
        self.threshold = threshold
        self.model = model or settings.llm_model
        self.api_key = api_key or settings.llm_api_key
        self.base_url = base_url or settings.llm_base_url or None

    def extract(self, trajectories: List[Trajectory]) -> Tuple[List[ExperienceSkill], List[Trajectory]]:
        """Return (new skills, tapped trajectories). Never raises."""
        untapped = [t for t in trajectories if t.success and not getattr(t, "tapped", False)]
        if not untapped:
            return [], []

        clusters = self._cluster_by_tags(untapped)
        new_skills = []
        tapped_trajectories = []
        for tag_key, cluster in clusters.items():
            if len(cluster) >= self.threshold:
                try:
                    skill = self._synthesize_skill(cluster)
                    if skill:
                        new_skills.append(skill)
                        for t in cluster:
                            t.tapped = True
                            if t not in tapped_trajectories:
                                tapped_trajectories.append(t)
                except Exception:  # noqa: BLE001
                    logger.warning("Skill extraction failed for cluster %r", tag_key, exc_info=True)
        return new_skills, tapped_trajectories

    def _cluster_by_tags(self, trajectories: List[Trajectory]) -> dict:
        clusters = defaultdict(list)
        for t in trajectories:
            key = tuple(sorted(set(t.tags)))
            if key:
                clusters[key].append(t)
        return clusters

    def _synthesize_skill(self, cluster: List[Trajectory]) -> ExperienceSkill:
        prompt = self._build_prompt(cluster)
        raw = self._complete(prompt, system=self._system_prompt())
        data = json.loads(raw)
        now = datetime.now().isoformat(timespec="seconds")
        return ExperienceSkill(
            name=data["name"],
            when=data.get("when", ""),
            tags=list(data.get("tags", [])),
            prerequisites=list(data.get("prerequisites", [])),
            steps=list(data.get("steps", [])),
            source_tasks=[t.task for t in cluster],
            success_count=len(cluster),
            created_at=now,
            updated_at=now,
        )

    def _build_prompt(self, cluster: List[Trajectory]) -> str:
        lines = []
        for t in cluster:
            lines.append(f"Task: {t.task}")
            lines.append(f"Reflection: {t.reflection}")
            lines.append(f"Steps: {[s.tool + ' ' + (s.target or '') for s in t.steps]}")
            lines.append("")
        return (
            "The following are successful executions of similar tasks. "
            "Generalize them into a reusable skill.\n\n"
            + "\n".join(lines)
            + 'Return only JSON: {"name": "...", "when": "...", "tags": [...], "prerequisites": [...], "steps": [...]}'
        )

    def _system_prompt(self) -> str:
        return "You are a concise assistant that extracts reusable procedures from examples. Always return valid JSON."

    def _complete(self, prompt: str, system: str) -> str:
        try:
            from litellm import completion
        except Exception:  # noqa: BLE001
            raise RuntimeError("litellm not available")
        kwargs = {"model": self.model, "messages": [{"role": "system", "content": system}, {"role": "user", "content": prompt}]}
        if self.api_key:
            kwargs["api_key"] = self.api_key
        if self.base_url:
            kwargs["base_url"] = self.base_url
        # #7: bound the call so a stuck provider can't block skill extraction forever.
        if settings.llm_timeout:
            kwargs["timeout"] = settings.llm_timeout
        if settings.llm_num_retries:
            kwargs["num_retries"] = settings.llm_num_retries
        resp = completion(**kwargs)
        return resp.choices[0].message.content
