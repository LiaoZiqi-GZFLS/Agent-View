"""Mixture-of-Grounding: resolve a semantic target reference to physical-pixel
coordinates through a router that dispatches to specialized grounding experts.

Best-effort and gated (``grounding_enabled``): ``ground_target`` falls back to
``ScreenRepresentation.resolve()`` on disable or any error.
"""
from agent_controller.grounding.models import (
    GroundingQuery,
    GroundingCandidate,
    GroundingResult,
)
# from agent_controller.grounding.router import GroundingRouter, get_router, ground_target

__all__ = [
    "GroundingQuery",
    "GroundingCandidate",
    "GroundingResult",
    # "GroundingRouter",
    # "get_router",
    # "ground_target",
]
