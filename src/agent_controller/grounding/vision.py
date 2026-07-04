"""Backward-compatible re-export of the vision service engine."""
from agent_controller.services.vision.engine import (
    LocateResult,
    VisionModel,
    normalized_to_absolute,
)

__all__ = ["LocateResult", "VisionModel", "normalized_to_absolute"]
