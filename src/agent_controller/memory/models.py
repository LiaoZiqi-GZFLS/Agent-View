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
    tapped: bool = False

    def to_dict(self) -> dict:
        return {
            "task": self.task,
            "app": self.app,
            "success": self.success,
            "reflection": self.reflection,
            "tags": list(self.tags),
            "steps": [s.to_dict() for s in self.steps],
            "created_at": self.created_at,
            "tapped": self.tapped,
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
            tapped=d.get("tapped", False),
        )


@dataclass
class ExperienceSkill:
    name: str
    when: str
    tags: List[str]
    prerequisites: List[str]
    steps: List[str]
    source_tasks: List[str]
    success_count: int = 0
    failure_count: int = 0
    created_at: str = ""
    updated_at: str = ""

    def to_dict(self) -> dict:
        return {
            "name": self.name,
            "when": self.when,
            "tags": list(self.tags),
            "prerequisites": list(self.prerequisites),
            "steps": list(self.steps),
            "source_tasks": list(self.source_tasks),
            "success_count": self.success_count,
            "failure_count": self.failure_count,
            "created_at": self.created_at,
            "updated_at": self.updated_at,
        }

    @classmethod
    def from_dict(cls, d: dict) -> "ExperienceSkill":
        return cls(
            name=d["name"],
            when=d.get("when", ""),
            tags=d.get("tags", []),
            prerequisites=d.get("prerequisites", []),
            steps=d.get("steps", []),
            source_tasks=d.get("source_tasks", []),
            success_count=d.get("success_count", 0),
            failure_count=d.get("failure_count", 0),
            created_at=d.get("created_at", ""),
            updated_at=d.get("updated_at", ""),
        )


@dataclass
class AntiPattern:
    symptom: str
    cause: str
    workaround: str
    tags: List[str]
    source_task: str
    created_at: str

    def to_dict(self) -> dict:
        return {
            "symptom": self.symptom,
            "cause": self.cause,
            "workaround": self.workaround,
            "tags": list(self.tags),
            "source_task": self.source_task,
            "created_at": self.created_at,
        }

    @classmethod
    def from_dict(cls, d: dict) -> "AntiPattern":
        return cls(
            symptom=d["symptom"],
            cause=d.get("cause", ""),
            workaround=d.get("workaround", ""),
            tags=d.get("tags", []),
            source_task=d.get("source_task", ""),
            created_at=d.get("created_at", ""),
        )


@dataclass
class ExperienceRecallResult:
    skills: List[ExperienceSkill] = field(default_factory=list)
    trajectories: List[Trajectory] = field(default_factory=list)
    anti_patterns: List[AntiPattern] = field(default_factory=list)
