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
    # code / file / skill extensions
    code: Optional[str] = None                  # for "code"
    command: Optional[str] = None               # for "shell"
    path: Optional[str] = None                  # for "read_file" / "write_file"
    name: Optional[str] = None                  # for "skill"
    # extended action extensions (replay hints; unused in v1)
    end_target: Optional[str] = None            # for "drag" — destination reference
    end_coords: Optional[Tuple[int, int]] = None  # for "drag" — resolved destination point
    button: Optional[str] = None                # for "click" — "left"/"right"/"middle"
    clicks: Optional[int] = None                # for "click" — 1/2/3
    amount: Optional[int] = None                # for "scroll" — wheel notches (+up/-down)
    duration: Optional[float] = None            # for "long_press"/"drag" — seconds

    def to_dict(self) -> dict:
        return {
            "tool": self.tool,
            "target": self.target,
            "text": self.text,
            "key": self.key,
            "app_name": self.app_name,
            "coords": list(self.coords) if self.coords is not None else None,
            "outcome": self.outcome,
            "code": self.code,
            "command": self.command,
            "path": self.path,
            "name": self.name,
            "end_target": self.end_target,
            "end_coords": list(self.end_coords) if self.end_coords is not None else None,
            "button": self.button,
            "clicks": self.clicks,
            "amount": self.amount,
            "duration": self.duration,
        }

    @classmethod
    def from_dict(cls, d: dict) -> "TrajectoryStep":
        coords = d.get("coords")
        end_coords = d.get("end_coords")
        return cls(
            tool=d["tool"],
            target=d.get("target"),
            text=d.get("text"),
            key=d.get("key"),
            app_name=d.get("app_name"),
            coords=tuple(coords) if coords is not None else None,
            outcome=d.get("outcome", "unverified"),
            code=d.get("code"),
            command=d.get("command"),
            path=d.get("path"),
            name=d.get("name"),
            end_target=d.get("end_target"),
            end_coords=tuple(end_coords) if end_coords is not None else None,
            button=d.get("button"),
            clicks=d.get("clicks"),
            amount=d.get("amount"),
            duration=d.get("duration"),
        )


@dataclass
class Trajectory:
    task: str
    app: str = ""
    success: bool = True
    reflection: str = ""
    tags: List[str] = field(default_factory=list)
    steps: List[TrajectoryStep] = field(default_factory=list)
    created_at: str = ""

    def to_dict(self) -> dict:
        return {
            "task": self.task,
            "app": self.app,
            "success": self.success,
            "reflection": self.reflection,
            "tags": list(self.tags),
            "steps": [s.to_dict() for s in self.steps],
            "created_at": self.created_at,
        }

    @classmethod
    def from_dict(cls, d: dict) -> "Trajectory":
        return cls(
            task=d["task"],
            app=d.get("app", ""),
            success=d.get("success", True),
            reflection=d.get("reflection", ""),
            tags=d.get("tags", []),
            steps=[TrajectoryStep.from_dict(s) for s in d.get("steps", [])],
            created_at=d.get("created_at", ""),
        )
