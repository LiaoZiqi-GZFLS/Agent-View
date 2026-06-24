"""Multimodal (vision) fallback model wrapper and coordinate helpers.

The agent's main loop runs on a text LLM over screen markup. When markup is
insufficient (icon with no text, chart, captcha, image-only UI), the LLM can
call the ``look`` tool, which routes a screenshot through this VisionModel.
Best-effort throughout: nothing here is on the hot path and failures degrade
to explanatory strings rather than exceptions.
"""
from dataclasses import dataclass
from typing import Optional, Tuple

import base64
import io

import litellm
from PIL import Image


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


def _image_to_data_uri(image: Image.Image) -> str:
    """Encode a PIL image as a base64 PNG data URI for multimodal messages."""
    buf = io.BytesIO()
    image.save(buf, format="PNG")
    b64 = base64.b64encode(buf.getvalue()).decode("ascii")
    return f"data:image/png;base64,{b64}"


@dataclass
class LocateResult:
    found: bool
    x: Optional[int] = None
    y: Optional[int] = None
    note: str = ""


class VisionModel:
    """Thin multimodal wrapper over ``litellm.completion``."""

    def __init__(self, model: str, api_key: Optional[str], base_url: str = ""):
        self.model = model
        self.api_key = api_key or None
        self.base_url = base_url or None

    def _complete(self, image: Image.Image, prompt: str) -> str:
        messages = [
            {
                "role": "user",
                "content": [
                    {"type": "text", "text": prompt},
                    {"type": "image_url", "image_url": {"url": _image_to_data_uri(image)}},
                ],
            }
        ]
        resp = litellm.completion(
            model=self.model,
            api_key=self.api_key,
            api_base=self.base_url,
            messages=messages,
        )
        return (resp.choices[0].message.content or "").strip()

    def describe(self, image: Image.Image, question: str) -> str:
        """Return the model's free-text answer about the image."""
        prompt = (
            "你在观察一张桌面截图。请用简洁中文回答关于它的问题，"
            "只描述你确实看到的内容。\n问题：" + question
        )
        return self._complete(image, prompt)
