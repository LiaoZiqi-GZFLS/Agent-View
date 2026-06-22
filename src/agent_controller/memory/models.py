"""Data model for recorded action trajectories.

A Trajectory is one successfully completed task: its description plus the
ordered steps that achieved it. Fields ``coords`` and ``outcome`` are recorded
now but unused in v1 — they make the model replay-ready for a future phase.
"""
from dataclasses import dataclass, field
from typing import List, Optional, Tuple


@dataclass
class TrajectoryStep:
    tool: str                                   # "click" | "type" | "press" | "launch_app"
    target: Optional[str] = None                # reference the LLM passed (ID/text/"x,y")
    text: Optional[str] = None                  # for "type"
    key: Optional[str] = None                   # for "press"
    app_name: Optional[str] = None              # for "launch_app"
    coords: Optional[Tuple[int, int]] = None    # resolved physical click point (replay hint)
    outcome: str = "unverified"                 # "changed" | "unchanged" | "unverified"

    def to_dict(self) -> dict:
        return {
            "tool": self.tool,
            "target": self.target,
            "text": self.text,
            "key": self.key,
            "app_name": self.app_name,
            "coords": list(self.coords) if self.coords is not None else None,
            "outcome": self.outcome,
        }

    @classmethod
    def from_dict(cls, d: dict) -> "TrajectoryStep":
        coords = d.get("coords")
        return cls(
            tool=d["tool"],
            target=d.get("target"),
            text=d.get("text"),
            key=d.get("key"),
            app_name=d.get("app_name"),
            coords=tuple(coords) if coords is not None else None,
            outcome=d.get("outcome", "unverified"),
        )


@dataclass
class Trajectory:
    task: str
    app: str = ""
    steps: List[TrajectoryStep] = field(default_factory=list)
    created_at: str = ""

    def to_dict(self) -> dict:
        return {
            "task": self.task,
            "app": self.app,
            "steps": [s.to_dict() for s in self.steps],
            "created_at": self.created_at,
        }

    @classmethod
    def from_dict(cls, d: dict) -> "Trajectory":
        return cls(
            task=d["task"],
            app=d.get("app", ""),
            steps=[TrajectoryStep.from_dict(s) for s in d.get("steps", [])],
            created_at=d.get("created_at", ""),
        )
