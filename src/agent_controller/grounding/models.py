"""Data records passed between the router and the grounding experts."""
from dataclasses import dataclass, field
from typing import List, Optional, TYPE_CHECKING

if TYPE_CHECKING:  # avoid import cycles at runtime; these are type hints only
    from PIL import Image
    from agent_controller.perception.detector import UIElement
    from agent_controller.perception.window import WindowInfo
    from agent_controller.representation.formatter import ScreenRepresentation


@dataclass
class GroundingQuery:
    """A request to ground one target reference against the current screen."""

    target: str
    representation: "ScreenRepresentation"
    window: Optional["WindowInfo"] = None
    image: Optional["Image.Image"] = None  # lazy; only materialized for vision experts


@dataclass
class GroundingCandidate:
    """A located point produced by one expert. Coords are PHYSICAL-pixel center."""

    x: int
    y: int
    confidence: float
    expert: str
    element: Optional["UIElement"] = None  # threaded through for the UIA action channel
    note: str = ""


@dataclass
class GroundingResult:
    """The router's verdict: the chosen candidate (or None) plus telemetry."""

    candidate: Optional[GroundingCandidate]
    tried: List[str] = field(default_factory=list)
    escalated: bool = False
