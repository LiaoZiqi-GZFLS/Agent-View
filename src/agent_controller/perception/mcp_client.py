"""Shared helpers for perception MCP clients.

These utilities are kept lightweight and do not import heavy model libraries at
module load time. They are used by the thin MCP-backed wrappers in
``perception/ocr.py``, ``perception/detector.py``, and ``agent/vision.py``.
"""
import base64
import io
import json
import logging
from typing import Any, Dict, List, Optional

from PIL import Image

from agent_controller.mcp.client import McpClient
from agent_controller.perception.detector import UIElement
from agent_controller.perception.ocr import OCRResult

logger = logging.getLogger(__name__)


class McpBackendError(RuntimeError):
    """Raised when an MCP perception backend is unreachable or returns an error."""


def encode_image(image: Image.Image) -> str:
    """Encode a PIL image to a base64 PNG string."""
    buf = io.BytesIO()
    image.save(buf, format="PNG")
    return base64.b64encode(buf.getvalue()).decode("ascii")


def decode_ocr_result(obj: Dict[str, Any]) -> OCRResult:
    """Convert a JSON OCR result dict into an ``OCRResult``."""
    x, y, w, h = obj["bbox"]
    return OCRResult(
        text=str(obj["text"]),
        bbox=(int(x), int(y), int(w), int(h)),
        confidence=float(obj.get("confidence", 1.0)),
    )


def decode_uielement(obj: Dict[str, Any]) -> UIElement:
    """Convert a JSON UI element dict into a ``UIElement``."""
    x, y, w, h = obj["bbox"]
    return UIElement(
        type=str(obj["type"]),
        bbox=(int(x), int(y), int(w), int(h)),
        confidence=float(obj["confidence"]),
        text=str(obj.get("text", "")),
        state=str(obj.get("state", "")),
        parent_id=obj.get("parent_id"),
        meta=dict(obj.get("meta") or {}),
    )


def parse_json_response(result: Dict[str, Any]) -> Any:
    """Extract and parse the JSON payload from an MCP tool result.

    The MCP tool result has the shape returned by ``McpClient.call_tool_sync``:
    ``{"content": [{"type": "text", "text": "..."}], "isError": bool}``.
    """
    content = result.get("content") or []
    if not content:
        raise McpBackendError("empty response from MCP server")
    text = content[0].get("text", "")
    try:
        return json.loads(text)
    except json.JSONDecodeError as exc:
        raise McpBackendError(f"non-JSON response from MCP server: {text!r}") from exc


def get_mcp_client(name: str) -> Optional[McpClient]:
    """Return the named MCP client from the global manager, if available.

    The import of ``agent_controller.cli`` is deferred to avoid circular imports
    during module loading (CLI imports tools, which import perception).
    """
    try:
        # pylint: disable=import-outside-toplevel
        from agent_controller.mcp import get_mcp_manager

        manager = get_mcp_manager()
        return manager.get_client(name)
    except Exception as exc:  # noqa: BLE001
        logger.debug("MCP client '%s' not available: %s", name, exc)
        return None


def call_mcp_tool(name: str, tool: str, args: Dict[str, Any]) -> Any:
    """Call a tool on an MCP server and return the parsed JSON payload.

    Raises ``McpBackendError`` if the server is unavailable, the call fails, or
    the response contains an ``error`` field.
    """
    client = get_mcp_client(name)
    if client is None:
        raise McpBackendError(f"MCP server '{name}' is not available")
    try:
        result = client.call_tool_sync(tool, args)
    except Exception as exc:  # noqa: BLE001
        raise McpBackendError(f"MCP tool '{tool}' call failed: {exc}") from exc
    data = parse_json_response(result)
    if isinstance(data, dict) and "error" in data:
        raise McpBackendError(f"MCP tool '{tool}' error: {data['error']}")
    return data


def mcp_json_content(data: Any) -> List[Dict[str, Any]]:
    """Wrap a JSON-serializable value as MCP ``TextContent`` content."""
    return [{"type": "text", "text": json.dumps(data, ensure_ascii=False)}]
