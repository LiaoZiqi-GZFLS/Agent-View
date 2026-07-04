"""Backward-compatible re-export of the vision service engine.

The implementation lives in ``agent_controller.services.vision.engine`` so it
can be shared between the main process and the standalone vision MCP/HTTP
service. Importing from this module keeps existing callers
(``agent.tools``, ``grounding.experts``, ``perception.enhance``) working.
"""
from agent_controller.services.vision.engine import (
    LocateResult,
    VisionModel,
    normalized_to_absolute,
)

__all__ = ["LocateResult", "VisionModel", "normalized_to_absolute"]
