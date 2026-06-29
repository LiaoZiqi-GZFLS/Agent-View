"""Persistent store for action trajectories (JSON file).

Best-effort: a missing or corrupt file reads as an empty store; callers wrap
writes so a failure never breaks the task being recorded. Bounded to
``_MAX_ENTRIES`` newest entries; adding a trajectory whose ``task`` already
exists replaces the older one (keep the latest successful path).
"""
import json
import logging
from pathlib import Path
from typing import List

from agent_controller.memory.models import Trajectory

logger = logging.getLogger(__name__)

_MAX_ENTRIES = 200


class MemoryStore:
    def __init__(self, path: str):
        self.path = Path(path)

    def load(self) -> List[Trajectory]:
        if not self.path.exists():
            return []
        try:
            raw = json.loads(self.path.read_text(encoding="utf-8"))
            return [Trajectory.from_dict(d) for d in raw]
        except Exception:  # noqa: BLE001 - corrupt/unreadable → empty store
            logger.warning("Could not read memory store at %s; treating as empty", self.path)
            return []

    def add(self, traj: Trajectory) -> None:
        entries = [t for t in self.load() if t.task != traj.task]  # replace same-task
        entries.append(traj)
        entries.sort(key=lambda t: t.created_at)                   # oldest first
        if len(entries) > _MAX_ENTRIES:
            entries = entries[-_MAX_ENTRIES:]                      # keep newest
        self._save(entries)

    def add_many(self, trajs: List[Trajectory]) -> None:
        """Add/replace several trajectories in a single load+save.

        Same semantics as calling add() once per trajectory (same-task replace,
        newest kept, bounded to _MAX_ENTRIES) but one file read and one write
        regardless of count — avoids the O(n) full-file rewrites #5 flagged when
        persisting a batch of tapped trajectories. Within the batch, the last
        trajectory for a given task wins.
        """
        if not trajs:
            return
        by_task = {t.task: t for t in self.load()}
        for traj in trajs:
            by_task[traj.task] = traj
        entries = sorted(by_task.values(), key=lambda t: t.created_at)
        if len(entries) > _MAX_ENTRIES:
            entries = entries[-_MAX_ENTRIES:]
        self._save(entries)

    def recent(self, limit: int) -> List[Trajectory]:
        entries = self.load()
        entries.sort(key=lambda t: t.created_at, reverse=True)     # newest first
        return entries[:limit]

    def _save(self, entries: List[Trajectory]) -> None:
        self.path.parent.mkdir(parents=True, exist_ok=True)
        data = [t.to_dict() for t in entries]
        self.path.write_text(
            json.dumps(data, ensure_ascii=False, indent=2), encoding="utf-8"
        )
