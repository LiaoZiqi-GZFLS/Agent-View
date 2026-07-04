"""Backward-compatible re-export of the vision service engine.

The implementation lives in ``agent_controller.services.vision.engine`` so it
can be shared between the main process and the standalone vision MCP/HTTP
service. ``agent_controller.grounding.vision`` is the preferred re-export shim;
this module keeps existing callers (``agent.tools``, ``grounding.experts``,
``perception.enhance``) working without modification.
"""
from agent_controller.grounding.vision import (
    LocateResult,
    VisionModel,
    normalized_to_absolute,
)

__all__ = ["LocateResult", "VisionModel", "normalized_to_absolute"]
