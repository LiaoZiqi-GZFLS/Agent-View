"""Client used by Agent Kernel to call the vision service."""
import base64
import io
import json
from abc import ABC, abstractmethod

import httpx
from PIL import Image

from agent_controller.mcp.utils import (
    McpBackendError,
    encode_image,
    parse_json_response,
)
from agent_controller.services.vision.engine import LocateResult
from agent_controller.services.vision.schema import (
    VisionCompleteRequest,
    VisionDescribeRequest,
    VisionLocateRequest,
    VisionLocateResponse,
    VisionTextResponse,
)


class VisionServiceError(RuntimeError):
    pass


class BaseVisionClient(ABC):
    @abstractmethod
    def complete(self, image: Image.Image, prompt: str) -> str:
        ...

    @abstractmethod
    def describe(self, image: Image.Image, question: str) -> str:
        ...

    @abstractmethod
    def locate(
        self,
        image: Image.Image,
        target: str,
        region: tuple[int, int, int, int] = (0, 0, 0, 0),
    ) -> LocateResult:
        ...


class McpVisionClient(BaseVisionClient):
    def __init__(self, mcp_client):
        self._mcp = mcp_client

    def complete(self, image: Image.Image, prompt: str) -> str:
        req = VisionCompleteRequest(image=encode_image(image), prompt=prompt)
        try:
            result = self._mcp.call_tool_sync("vision_complete", req.model_dump())
        except Exception as exc:
            raise VisionServiceError(f"MCP complete call failed: {exc}") from exc
        try:
            data = parse_json_response(result)
        except McpBackendError as exc:
            raise VisionServiceError(str(exc)) from exc
        if isinstance(data, dict) and "error" in data:
            raise VisionServiceError(data["error"])
        return VisionTextResponse(**data).text

    def describe(self, image: Image.Image, question: str) -> str:
        req = VisionDescribeRequest(image=encode_image(image), question=question)
        try:
            result = self._mcp.call_tool_sync("vision_describe", req.model_dump())
        except Exception as exc:
            raise VisionServiceError(f"MCP describe call failed: {exc}") from exc
        try:
            data = parse_json_response(result)
        except McpBackendError as exc:
            raise VisionServiceError(str(exc)) from exc
        if isinstance(data, dict) and "error" in data:
            raise VisionServiceError(data["error"])
        return VisionTextResponse(**data).text

    def locate(
        self,
        image: Image.Image,
        target: str,
        region: tuple[int, int, int, int] = (0, 0, 0, 0),
    ) -> LocateResult:
        req = VisionLocateRequest(
            image=encode_image(image), target=target, region=region
        )
        try:
            result = self._mcp.call_tool_sync("vision_locate", req.model_dump())
        except Exception as exc:
            raise VisionServiceError(f"MCP locate call failed: {exc}") from exc
        try:
            data = parse_json_response(result)
        except McpBackendError as exc:
            raise VisionServiceError(str(exc)) from exc
        if isinstance(data, dict) and "error" in data:
            raise VisionServiceError(data["error"])
        resp = VisionLocateResponse(**data)
        return LocateResult(found=resp.found, x=resp.x, y=resp.y, note=resp.note)


class HttpVisionClient(BaseVisionClient):
    def __init__(self, base_url: str, timeout: float = 30.0):
        self._base = base_url.rstrip("/")
        self._timeout = timeout

    def _post(self, path: str, req) -> dict:
        try:
            r = httpx.post(
                f"{self._base}{path}",
                json=req.model_dump(),
                timeout=self._timeout,
            )
            r.raise_for_status()
        except httpx.HTTPError as exc:
            raise VisionServiceError(f"HTTP request failed: {exc}") from exc
        try:
            data = r.json()
        except json.JSONDecodeError as exc:
            snippet = r.text[:200]
            raise VisionServiceError(
                f"Non-JSON response from vision service: {snippet!r}"
            ) from exc
        if isinstance(data, dict) and "error" in data:
            raise VisionServiceError(data["error"])
        return data

    def complete(self, image: Image.Image, prompt: str) -> str:
        buf = io.BytesIO()
        image.save(buf, format="PNG")
        b64 = base64.b64encode(buf.getvalue()).decode("ascii")
        req = VisionCompleteRequest(image=b64, prompt=prompt)
        return VisionTextResponse(**self._post("/complete", req)).text

    def describe(self, image: Image.Image, question: str) -> str:
        buf = io.BytesIO()
        image.save(buf, format="PNG")
        b64 = base64.b64encode(buf.getvalue()).decode("ascii")
        req = VisionDescribeRequest(image=b64, question=question)
        return VisionTextResponse(**self._post("/describe", req)).text

    def locate(
        self,
        image: Image.Image,
        target: str,
        region: tuple[int, int, int, int] = (0, 0, 0, 0),
    ) -> LocateResult:
        buf = io.BytesIO()
        image.save(buf, format="PNG")
        b64 = base64.b64encode(buf.getvalue()).decode("ascii")
        req = VisionLocateRequest(image=b64, target=target, region=region)
        resp = VisionLocateResponse(**self._post("/locate", req))
        return LocateResult(found=resp.found, x=resp.x, y=resp.y, note=resp.note)


def create_client(
    mode: str = "mcp",
    mcp_client=None,
    base_url: str = "",
    timeout: float = 30.0,
) -> BaseVisionClient:
    if mode == "mcp":
        if mcp_client is None:
            raise VisionServiceError("mcp_client is required for mode=mcp")
        return McpVisionClient(mcp_client)
    if mode == "http":
        return HttpVisionClient(base_url, timeout=timeout)
    raise VisionServiceError(f"unknown mode: {mode}")
