"""Client used by Agent Kernel to call the perception_ocr service."""
import base64
import io
from abc import ABC, abstractmethod
from typing import Optional

import httpx
from PIL import Image

from agent_controller.mcp.utils import (
    McpBackendError,
    parse_json_response,
)
from agent_controller.services.perception_ocr.schema import (
    OcrRecognizeRequest,
    OcrRecognizeResponse,
)


class OcrServiceError(RuntimeError):
    pass


class BaseOcrClient(ABC):
    @abstractmethod
    def recognize(
        self,
        image: Image.Image,
        backend: str = "paddleocr",
        device: str = "auto",
        lang: str = "chi_sim+eng",
    ) -> OcrRecognizeResponse:
        ...


class McpOcrClient(BaseOcrClient):
    def __init__(self, mcp_client):
        self._mcp = mcp_client

    def recognize(
        self,
        image: Image.Image,
        backend: str = "paddleocr",
        device: str = "auto",
        lang: str = "chi_sim+eng",
    ) -> OcrRecognizeResponse:
        buf = io.BytesIO()
        image.save(buf, format="PNG")
        b64 = base64.b64encode(buf.getvalue()).decode("ascii")
        req = OcrRecognizeRequest(image=b64, backend=backend, device=device, lang=lang)
        result = self._mcp.call_tool_sync("ocr_recognize", req.model_dump())
        try:
            data = parse_json_response(result)
        except McpBackendError as exc:
            raise OcrServiceError(str(exc)) from exc
        return OcrRecognizeResponse(**{"results": data})


class HttpOcrClient(BaseOcrClient):
    def __init__(self, base_url: str, timeout: float = 30.0):
        self._base = base_url.rstrip("/")
        self._timeout = timeout

    def recognize(
        self,
        image: Image.Image,
        backend: str = "paddleocr",
        device: str = "auto",
        lang: str = "chi_sim+eng",
    ) -> OcrRecognizeResponse:
        buf = io.BytesIO()
        image.save(buf, format="PNG")
        b64 = base64.b64encode(buf.getvalue()).decode("ascii")
        req = OcrRecognizeRequest(image=b64, backend=backend, device=device, lang=lang)
        r = httpx.post(
            f"{self._base}/recognize",
            json=req.model_dump(),
            timeout=self._timeout,
        )
        r.raise_for_status()
        return OcrRecognizeResponse(**r.json())


def create_client(
    mode: str = "mcp",
    mcp_client=None,
    base_url: str = "",
    timeout: float = 30.0,
) -> BaseOcrClient:
    if mode == "mcp":
        if mcp_client is None:
            raise OcrServiceError("mcp_client is required for mode=mcp")
        return McpOcrClient(mcp_client)
    if mode == "http":
        return HttpOcrClient(base_url, timeout=timeout)
    raise OcrServiceError(f"unknown mode: {mode}")
