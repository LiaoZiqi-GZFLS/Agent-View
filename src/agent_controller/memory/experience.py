"""Unified experience store: trajectories + skills + anti-patterns.

Persistence is delegated to MemoryStore for trajectories and simple JSON
files for skills and anti-patterns. All reads are best-effort: a missing or
corrupt file returns an empty list.
"""
import json
import logging
from pathlib import Path
from typing import List

from agent_controller.memory.models import (
    AntiPattern,
    ExperienceRecallResult,
    ExperienceSkill,
    Trajectory,
)
from agent_controller.memory.its_retrieval import InformationTheoreticRetrieval
from agent_controller.memory.similarity import tag_overlap_score, task_similarity
from agent_controller.memory.store import MemoryStore

logger = logging.getLogger(__name__)


class ExperienceStore:
    def __init__(self, memory_path: str, skills_path: str, anti_patterns_path: str):
        self._traj_store = MemoryStore(memory_path)
        self._skills_path = Path(skills_path)
        self._anti_path = Path(anti_patterns_path)

    def add_trajectory(self, traj: Trajectory) -> None:
        self._traj_store.add(traj)

    def add_trajectories(self, trajs: List[Trajectory]) -> None:
        """Persist several trajectories in one write (#5 write consolidation)."""
        self._traj_store.add_many(trajs)

    def load_trajectories(self) -> List[Trajectory]:
        return self._traj_store.load()

    def recent_trajectories(self, limit: int) -> List[Trajectory]:
        """Newest-first trajectories, regardless of task similarity."""
        entries = self.load_trajectories()
        return sorted(entries, key=lambda t: t.created_at, reverse=True)[:limit]

    def add_skill(self, skill: ExperienceSkill) -> None:
        skills = self.load_skills()
        skills = [s for s in skills if s.name != skill.name]
        skills.append(skill)
        self._save_skills(skills)

    def add_skills(self, new_skills: List[ExperienceSkill]) -> None:
        """Persist several skills in one write (#5 write consolidation).

        Replaces any existing skill that shares a name with an incoming one,
        then appends the batch — equivalent to add_skill() per item but a single
        file read and write.
        """
        if not new_skills:
            return
        names = {s.name for s in new_skills}
        skills = [s for s in self.load_skills() if s.name not in names]
        skills.extend(new_skills)
        self._save_skills(skills)

    def load_skills(self) -> List[ExperienceSkill]:
        if not self._skills_path.exists():
            return []
        try:
            raw = json.loads(self._skills_path.read_text(encoding="utf-8"))
            return [ExperienceSkill.from_dict(d) for d in raw]
        except Exception:  # noqa: BLE001
            logger.warning("Could not read skills store at %s", self._skills_path)
            return []

    def add_anti_pattern(self, ap: AntiPattern) -> None:
        patterns = self.load_anti_patterns()
        patterns.append(ap)
        self._save_anti_patterns(patterns)

    def load_anti_patterns(self) -> List[AntiPattern]:
        if not self._anti_path.exists():
            return []
        try:
            raw = json.loads(self._anti_path.read_text(encoding="utf-8"))
            return [AntiPattern.from_dict(d) for d in raw]
        except Exception:  # noqa: BLE001
            logger.warning("Could not read anti-patterns store at %s", self._anti_path)
            return []

    def recall(
        self,
        task: str,
        context: str = "",
        limit_skills: int = 2,
        limit_trajs: int = 3,
        limit_anti: int = 1,
        strategy: str = "similarity",
    ) -> ExperienceRecallResult:
        """Return relevant skills, trajectories, and anti-patterns for the task.

        ``strategy`` controls trajectory selection: ``similarity`` (default)
        ranks by task similarity; ``recent`` returns the newest trajectories.
        Skills and anti-patterns are always ranked by relevance.
        """
        query_tags = context.split() if context else []

        skills = self._ranked_skills(task, query_tags, strategy)[:limit_skills]
        if strategy == "recent":
            trajs = self.recent_trajectories(limit_trajs)
        else:
            trajs = self._ranked_trajectories(task, strategy)[:limit_trajs]
        anti = self._ranked_anti_patterns(task, query_tags, strategy)[:limit_anti]

        return ExperienceRecallResult(skills=skills, trajectories=trajs, anti_patterns=anti)

    def _text_scores(self, query: str, texts: List[str], strategy: str) -> List[float]:
        """Per-text relevance in [0,1]; best-effort with Jaccard fallback."""
        if strategy == "info_theoretic" and texts:
            try:
                eng = InformationTheoreticRetrieval(scoring_method="source_mi")
                eng.fit(texts)
                return eng.score_all(query)
            except Exception:  # noqa: BLE001 - never let recall break the task
                pass
        try:
            return [task_similarity(query, t) for t in texts]
        except Exception:  # noqa: BLE001 - recall must never raise to the caller
            return [0.0] * len(texts)

    def _ranked_skills(
        self, task: str, query_tags: List[str], strategy: str = "similarity"
    ) -> List[ExperienceSkill]:
        entries = self.load_skills()
        text_scores = self._text_scores(task, [s.when for s in entries], strategy)
        scored = []
        for skill, text_score in zip(entries, text_scores):
            tag_score = tag_overlap_score(query_tags, skill.tags)
            score = max(text_score, tag_score)
            if score > 0.0:
                scored.append((score, skill))
        scored.sort(key=lambda item: (item[0], item[1].updated_at), reverse=True)
        return [skill for _score, skill in scored]

    def _ranked_trajectories(
        self, task: str, strategy: str = "similarity"
    ) -> List[Trajectory]:
        entries = self.load_trajectories()
        scores = self._text_scores(task, [t.task for t in entries], strategy)
        scored = [(s, t) for s, t in zip(scores, entries) if s > 0.0]
        scored.sort(key=lambda item: (item[0], item[1].created_at), reverse=True)
        return [traj for _score, traj in scored]

    def _ranked_anti_patterns(
        self, task: str, query_tags: List[str], strategy: str = "similarity"
    ) -> List[AntiPattern]:
        entries = self.load_anti_patterns()
        texts = [f"{ap.symptom} {ap.workaround}" for ap in entries]
        text_scores = self._text_scores(task, texts, strategy)
        scored = []
        for ap, text_score in zip(entries, text_scores):
            tag_score = tag_overlap_score(query_tags, ap.tags)
            score = max(text_score, tag_score)
            if score > 0.0:
                scored.append((score, ap))
        scored.sort(key=lambda item: (item[0], item[1].created_at), reverse=True)
        return [ap for _score, ap in scored]

    def _save_skills(self, skills: List[ExperienceSkill]) -> None:
        self._skills_path.parent.mkdir(parents=True, exist_ok=True)
        data = [s.to_dict() for s in skills]
        self._skills_path.write_text(
            json.dumps(data, ensure_ascii=False, indent=2), encoding="utf-8"
        )

    def _save_anti_patterns(self, patterns: List[AntiPattern]) -> None:
        self._anti_path.parent.mkdir(parents=True, exist_ok=True)
        data = [p.to_dict() for p in patterns]
        self._anti_path.write_text(
            json.dumps(data, ensure_ascii=False, indent=2), encoding="utf-8"
        )
