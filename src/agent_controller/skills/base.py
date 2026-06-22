"""Base class and result type for Agent-Controller skills."""
from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from typing import Any, Dict


@dataclass
class SkillResult:
    success: bool
    output: str
    artifacts: Dict[str, Any] = field(default_factory=dict)


class Skill(ABC):
    name: str = ""
    description: str = ""
    parameters: Dict[str, Any] | None = None

    @abstractmethod
    def run(self, args: Dict[str, Any]) -> SkillResult: ...
