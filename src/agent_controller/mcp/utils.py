"""Shared MCP JSON response utilities.

These helpers are dependency-light (only stdlib + PIL for image encoding) and
live in the ``mcp`` package so both Agent Kernel perception wrappers and
peripheral service clients can use them without cross-layer imports.
"""
import base64
import io
import json
from typing import Any, Dict, List

from PIL import Image


class McpBackendError(RuntimeError):
    """Raised when an MCP backend is unreachable or returns a non-JSON/error response."""


def encode_image(image: Image.Image) -> str:
    """Encode a PIL image to a base64 PNG string."""
    buf = io.BytesIO()
    image.save(buf, format="PNG")
    return base64.b64encode(buf.getvalue()).decode("ascii")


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


def mcp_json_content(data: Any) -> List[Dict[str, Any]]:
    """Wrap a JSON-serializable value as MCP ``TextContent`` content."""
    return [{"type": "text", "text": json.dumps(data, ensure_ascii=False)}]
