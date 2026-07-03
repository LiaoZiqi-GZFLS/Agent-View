"""Shared helpers for perception MCP clients.

These utilities are kept lightweight and do not import heavy model libraries at
module load time. They are used by the thin MCP-backed wrappers in
``perception/ocr.py``, ``perception/detector.py``, and ``agent/vision.py``.
"""
import logging
from typing import Any, Dict, Optional

from agent_controller.mcp.client import McpClient
from agent_controller.mcp.utils import (
    McpBackendError,
    encode_image,
    mcp_json_content,
    parse_json_response,
)
from agent_controller.perception.detector import UIElement
from agent_controller.perception.ocr import OCRResult

logger = logging.getLogger(__name__)


__all__ = [
    "McpBackendError",
    "encode_image",
    "decode_ocr_result",
    "decode_uielement",
    "parse_json_response",
    "get_mcp_client",
    "call_mcp_tool",
    "mcp_json_content",
]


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


def get_mcp_client(name: str) -> Optional[McpClient]:
    """Return the named MCP client from the global manager, if available.

    The import of ``agent_controller.mcp`` is deferred to avoid circular imports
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
