"""Multimodal (vision) fallback model wrapper and coordinate helpers.

The agent's main loop runs on a text LLM over screen markup. When markup is
insufficient (icon with no text, chart, captcha, image-only UI), the LLM can
call the ``look`` tool, which routes a screenshot through this VisionModel.
Best-effort throughout: nothing here is on the hot path and failures degrade
to explanatory strings rather than exceptions.
"""
from dataclasses import dataclass
from typing import Optional, Tuple


def normalized_to_absolute(
    nx: float, ny: float, region: Tuple[int, int, int, int]
) -> Tuple[int, int]:
    """Map a model's normalized [0,1] coords (relative to the image it saw)
    back to absolute physical-pixel coords on the full screen.

    ``region`` is ``(left, top, width, height)`` in physical pixels describing
    the sub-image that was sent to the model. For a full-screen capture this is
    ``(0, 0, W, H)``. Out-of-range normals are clamped into the region.
    """
    rx, ry, rw, rh = region
    cx = min(max(nx, 0.0), 1.0)
    cy = min(max(ny, 0.0), 1.0)
    return (rx + round(cx * rw), ry + round(cy * rh))
