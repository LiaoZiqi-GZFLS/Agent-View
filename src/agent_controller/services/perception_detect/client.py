"""Client used by Agent Kernel to call the perception_detect service."""
import base64
import io
import json
from abc import ABC, abstractmethod

import httpx
from PIL import Image
from pydantic import ValidationError

from agent_controller.mcp.utils import (
    McpBackendError,
    parse_json_response,
)
from agent_controller.services.perception_detect.schema import (
    DetectRequest,
    DetectResponse,
    DetectedElement,
)


class DetectServiceError(RuntimeError):
    pass


def _build_detect_response(data) -> DetectResponse:
    """Build a DetectResponse from a raw array or legacy {"elements": [...]} shape.

    Raises DetectServiceError when the server returns an {"error": ...} payload.
    """
    if isinstance(data, dict):
        if "error" in data:
            raise DetectServiceError(data["error"])
        data = data.get("elements", [])
    elements = []
    for item in data:
        try:
            elements.append(DetectedElement(**item))
        except ValidationError as exc:
            raise DetectServiceError(f"malformed element {item!r}: {exc}") from exc
    return DetectResponse(elements=elements)


class BaseDetectClient(ABC):
    @abstractmethod
    def detect(
        self,
        image: Image.Image,
        backend: str = "omniparser",
        device: str = "auto",
        enable_caption: bool = False,
        weights_dir: str = "weights",
        classify: bool = False,
    ) -> DetectResponse:
        ...


class McpDetectClient(BaseDetectClient):
    def __init__(self, mcp_client):
        self._mcp = mcp_client

    def detect(
        self,
        image: Image.Image,
        backend: str = "omniparser",
        device: str = "auto",
        enable_caption: bool = False,
        weights_dir: str = "weights",
        classify: bool = False,
    ) -> DetectResponse:
        buf = io.BytesIO()
        image.save(buf, format="PNG")
        b64 = base64.b64encode(buf.getvalue()).decode("ascii")
        req = DetectRequest(
            image=b64,
            backend=backend,
            device=device,
            enable_caption=enable_caption,
            weights_dir=weights_dir,
            classify=classify,
        )
        try:
            result = self._mcp.call_tool_sync("detect_icons", req.model_dump())
        except Exception as exc:
            raise DetectServiceError(f"MCP detect call failed: {exc}") from exc
        try:
            data = parse_json_response(result)
        except McpBackendError as exc:
            raise DetectServiceError(str(exc)) from exc
        return _build_detect_response(data)


class HttpDetectClient(BaseDetectClient):
    def __init__(self, base_url: str, timeout: float = 30.0):
        self._base = base_url.rstrip("/")
        self._timeout = timeout

    def detect(
        self,
        image: Image.Image,
        backend: str = "omniparser",
        device: str = "auto",
        enable_caption: bool = False,
        weights_dir: str = "weights",
        classify: bool = False,
    ) -> DetectResponse:
        buf = io.BytesIO()
        image.save(buf, format="PNG")
        b64 = base64.b64encode(buf.getvalue()).decode("ascii")
        req = DetectRequest(
            image=b64,
            backend=backend,
            device=device,
            enable_caption=enable_caption,
            weights_dir=weights_dir,
            classify=classify,
        )
        try:
            r = httpx.post(
                f"{self._base}/detect",
                json=req.model_dump(),
                timeout=self._timeout,
            )
            r.raise_for_status()
        except httpx.HTTPError as exc:
            raise DetectServiceError(f"HTTP request failed: {exc}") from exc
        try:
            data = r.json()
        except json.JSONDecodeError as exc:
            snippet = r.text[:200]
            raise DetectServiceError(
                f"Non-JSON response from detect service: {snippet!r}"
            ) from exc
        return _build_detect_response(data)


def create_client(
    mode: str = "mcp",
    mcp_client=None,
    base_url: str = "",
    timeout: float = 30.0,
) -> BaseDetectClient:
    if mode == "mcp":
        if mcp_client is None:
            raise DetectServiceError("mcp_client is required for mode=mcp")
        return McpDetectClient(mcp_client)
    if mode == "http":
        return HttpDetectClient(base_url, timeout=timeout)
    raise DetectServiceError(f"unknown mode: {mode}")
