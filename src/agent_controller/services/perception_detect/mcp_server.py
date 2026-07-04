"""MCP stdio entry point for perception_detect."""
import asyncio
import json
from typing import Any

from mcp.server import Server
from mcp.server.stdio import stdio_server
from mcp.types import TextContent, Tool

from agent_controller.services.perception_detect import engine
from agent_controller.services.perception_detect.schema import DetectRequest

server = Server("agent-controller-perception-detect")


def _element_to_dict(element):
    return {
        "type": element.type,
        "bbox": list(element.bbox),
        "confidence": element.confidence,
        "text": element.text,
        "state": element.state,
        "meta": element.meta,
    }


@server.list_tools()
async def list_tools() -> list[Tool]:
    return [
        Tool(
            name="detect_icons",
            description="Run UI element detection on a base64 PNG image.",
            inputSchema={
                "type": "object",
                "properties": {
                    "image": {
                        "type": "string",
                        "description": "Base64-encoded PNG image",
                    },
                    "backend": {
                        "type": "string",
                        "enum": ["omniparser", "opencv"],
                        "default": "omniparser",
                        "description": "Detection backend to use",
                    },
                    "device": {
                        "type": "string",
                        "enum": ["auto", "cpu", "cuda"],
                        "default": "auto",
                        "description": "Device for the OmniParser backend",
                    },
                    "enable_caption": {
                        "type": "boolean",
                        "default": False,
                        "description": "Enable Florence-2 captioning for OmniParser",
                    },
                    "weights_dir": {
                        "type": "string",
                        "default": "weights",
                        "description": "Directory containing OmniParser weights",
                    },
                },
                "required": ["image"],
            },
        ),
        Tool(
            name="detect_list_backends",
            description="List the detection backends exposed by this server.",
            inputSchema={"type": "object", "properties": {}},
        ),
        Tool(
            name="detect_health",
            description="Health check for the detection MCP server.",
            inputSchema={"type": "object", "properties": {}},
        ),
    ]


@server.call_tool()
async def call_tool(name: str, arguments: dict[str, Any]):
    try:
        if name == "detect_icons":
            req = DetectRequest(**arguments)
            resp = await asyncio.to_thread(engine.detect, req)
            payload = [_element_to_dict(e) for e in resp.elements]
            text = json.dumps(payload, ensure_ascii=False)
        elif name == "detect_list_backends":
            resp = engine.list_backends()
            text = json.dumps(resp.backends, ensure_ascii=False)
        elif name == "detect_health":
            text = json.dumps(engine.health(), ensure_ascii=False)
        else:
            text = json.dumps({"error": f"Unknown tool: {name}"}, ensure_ascii=False)
        return [TextContent(type="text", text=text)]
    except Exception as exc:  # noqa: BLE001
        return [
            TextContent(
                type="text",
                text=json.dumps({"error": str(exc)}, ensure_ascii=False),
            )
        ]


async def main():
    async with stdio_server() as (read, write):
        await server.run(read, write, server.create_initialization_options())


if __name__ == "__main__":
    asyncio.run(main())
