"""MCP stdio entry point for the vision service."""
import asyncio
import json
from typing import Any

from mcp.server import Server
from mcp.server.stdio import stdio_server
from mcp.types import TextContent, Tool

from agent_controller.services.vision import engine
from agent_controller.services.vision.schema import (
    VisionCompleteRequest,
    VisionDescribeRequest,
    VisionLocateRequest,
)

server = Server("agent-controller-vision")


@server.list_tools()
async def list_tools() -> list[Tool]:
    return [
        Tool(
            name="vision_complete",
            description="Send a base64 PNG image and prompt to a multimodal model and return the model's text response.",
            inputSchema={
                "type": "object",
                "properties": {
                    "image": {
                        "type": "string",
                        "description": "Base64-encoded PNG image",
                    },
                    "prompt": {
                        "type": "string",
                        "description": "Prompt to send to the vision model",
                    },
                },
                "required": ["image", "prompt"],
            },
        ),
        Tool(
            name="vision_describe",
            description="Ask a multimodal model a free-text question about a base64 PNG image.",
            inputSchema={
                "type": "object",
                "properties": {
                    "image": {
                        "type": "string",
                        "description": "Base64-encoded PNG image",
                    },
                    "question": {
                        "type": "string",
                        "description": "Question about the image",
                    },
                },
                "required": ["image", "question"],
            },
        ),
        Tool(
            name="vision_locate",
            description="Locate a target described in natural language within a base64 PNG image.",
            inputSchema={
                "type": "object",
                "properties": {
                    "image": {
                        "type": "string",
                        "description": "Base64-encoded PNG image",
                    },
                    "target": {
                        "type": "string",
                        "description": "Natural-language description of the element to locate",
                    },
                    "region": {
                        "type": "array",
                        "items": {"type": "integer"},
                        "minItems": 4,
                        "maxItems": 4,
                        "default": [0, 0, 0, 0],
                        "description": "Optional crop region (left, top, width, height)",
                    },
                },
                "required": ["image", "target"],
            },
        ),
        Tool(
            name="vision_health",
            description="Health check for the vision MCP server.",
            inputSchema={"type": "object", "properties": {}},
        ),
    ]


@server.call_tool()
async def call_tool(name: str, arguments: dict[str, Any]):
    try:
        if name == "vision_complete":
            req = VisionCompleteRequest(**arguments)
            resp = await asyncio.to_thread(engine.complete, req)
            text = json.dumps({"text": resp.text}, ensure_ascii=False)
        elif name == "vision_describe":
            req = VisionDescribeRequest(**arguments)
            resp = await asyncio.to_thread(engine.describe, req)
            text = json.dumps({"text": resp.text}, ensure_ascii=False)
        elif name == "vision_locate":
            req = VisionLocateRequest(**arguments)
            resp = await asyncio.to_thread(engine.locate, req)
            text = json.dumps(
                {
                    "found": resp.found,
                    "x": resp.x,
                    "y": resp.y,
                    "note": resp.note,
                },
                ensure_ascii=False,
            )
        elif name == "vision_health":
            text = json.dumps(engine.health().model_dump(), ensure_ascii=False)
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
