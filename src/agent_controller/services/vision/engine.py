"""Pure business logic for the vision service; used by MCP and HTTP servers.

This module is intentionally free of heavy top-level imports so the service
package can be imported even when ``litellm`` is not installed.  ``litellm``
is loaded lazily inside :meth:`VisionModel.complete`.
"""
import base64
import io
import json
from dataclasses import dataclass
from typing import Optional, Tuple

from PIL import Image

from agent_controller.services.vision.schema import (
    HealthResponse,
    VisionCompleteRequest,
    VisionDescribeRequest,
    VisionLocateRequest,
    VisionLocateResponse,
    VisionTextResponse,
)


class VisionServiceError(RuntimeError):
    """Raised when the vision service cannot process a request."""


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

    def complete(self, image: Image.Image, prompt: str) -> str:
        """Send ``image`` + ``prompt`` to the multimodal model, return its text.

        Public so other callers (e.g. the UI-TARS grounding expert) can reuse the
        image-encode + litellm transport with their own prompt, without going
        through ``describe`` / ``locate``.
        """
        import litellm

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
        choice = resp.choices[0] if resp.choices else None
        message = getattr(choice, "message", None) if choice else None
        content = getattr(message, "content", None) if message else None
        return (content or "").strip()

    def _complete(self, image: Image.Image, prompt: str) -> str:
        """Back-compat alias for the now-public ``complete``."""
        return self.complete(image, prompt)

    def describe(self, image: Image.Image, question: str) -> str:
        """Return the model's free-text answer about the image."""
        prompt = (
            "你在观察一张桌面截图。请用简洁中文回答关于它的问题，"
            "只描述你确实看到的内容。\n问题：" + question
        )
        return self._complete(image, prompt)

    def locate(
        self, image: Image.Image, target: str, region: Tuple[int, int, int, int]
    ) -> LocateResult:
        """Locate ``target`` in the image; return absolute physical-pixel coords.

        Asks the model for normalized [0,1] coordinates relative to the image it
        sees, then maps them to full-screen physical pixels via
        ``normalized_to_absolute`` (adding the crop offset in ``region``).
        Unparseable replies degrade to ``found=False`` with the raw text in
        ``note`` so the caller can surface it as a description.
        """
        prompt = (
            "你在观察一张桌面截图。请定位下面描述的目标元素的中心点。\n"
            f"目标：{target}\n"
            "只输出一行 JSON，不要多余文字。找到则："
            '{"found": true, "x": <0到1之间的小数>, "y": <0到1之间的小数>}，'
            "其中 x,y 是目标中心相对当前图片宽高的归一化坐标（左上为0,0，右下为1,1）。"
            '找不到则：{"found": false}。'
        )
        raw = self._complete(image, prompt)
        cleaned = raw.strip()
        if cleaned.startswith("```"):
            # Strip a leading ```json / ``` fence and any trailing ``` fence.
            cleaned = cleaned[3:]
            if cleaned[:4].lower() == "json":
                cleaned = cleaned[4:]
            if cleaned.endswith("```"):
                cleaned = cleaned[:-3]
            cleaned = cleaned.strip()
        try:
            data = json.loads(cleaned)
        except Exception:  # noqa: BLE001 - degrade to description
            return LocateResult(found=False, note=raw)
        if not isinstance(data, dict) or not data.get("found"):
            return LocateResult(found=False, note=raw)
        try:
            x, y = normalized_to_absolute(float(data["x"]), float(data["y"]), region)
        except Exception:  # noqa: BLE001 - malformed numbers
            return LocateResult(found=False, note=raw)
        return LocateResult(found=True, x=x, y=y, note=raw)


def _decode_image(image_b64: str) -> Image.Image:
    try:
        raw = base64.b64decode(image_b64)
        image = Image.open(io.BytesIO(raw))
        if image.mode != "RGB":
            image = image.convert("RGB")
        return image
    except (ValueError, OSError) as exc:
        raise VisionServiceError(f"invalid image data: {exc}") from exc


def _vision_model_from_settings() -> VisionModel:
    """Build a VisionModel from the current settings."""
    from agent_controller.config import settings

    return VisionModel(
        model=settings.vision_model,
        api_key=settings.vision_api_key,
        base_url=settings.vision_base_url,
    )


def complete(req: VisionCompleteRequest) -> VisionTextResponse:
    image = _decode_image(req.image)
    vm = _vision_model_from_settings()
    return VisionTextResponse(text=vm.complete(image, req.prompt))


def describe(req: VisionDescribeRequest) -> VisionTextResponse:
    image = _decode_image(req.image)
    vm = _vision_model_from_settings()
    return VisionTextResponse(text=vm.describe(image, req.question))


def locate(req: VisionLocateRequest) -> VisionLocateResponse:
    image = _decode_image(req.image)
    vm = _vision_model_from_settings()
    res = vm.locate(image, req.target, region=req.region)
    return VisionLocateResponse(
        found=res.found,
        x=res.x,
        y=res.y,
        note=res.note,
    )


def health() -> HealthResponse:
    return HealthResponse()
