"""MCP stdio entry point for perception_ocr."""
import asyncio
import json
from typing import Any

from mcp.server import Server
from mcp.server.stdio import stdio_server
from mcp.types import TextContent, Tool

from agent_controller.services.perception_ocr import engine
from agent_controller.services.perception_ocr.schema import OcrRecognizeRequest

server = Server("agent-controller-perception-ocr")


# Backward-compatible helpers exposed for tests and any external callers that
# depended on the original ``agent_controller.mcp.servers.perception_ocr_server``.
_decode_image = engine._decode_image


def _engine_for_request(backend: str, device: str | None, lang: str):
    """Return a cached OCR engine for the requested backend."""
    return engine._get_engine(backend, device or "auto", lang)


def _ocr_result_to_dict(result):
    return {
        "text": result.text,
        "bbox": list(result.bbox),
        "confidence": result.confidence,
    }


def _result_to_dict(result):
    return _ocr_result_to_dict(result)


@server.list_tools()
async def list_tools() -> list[Tool]:
    return [
        Tool(
            name="ocr_recognize",
            description="Run OCR on a base64 PNG image and return text regions.",
            inputSchema={
                "type": "object",
                "properties": {
                    "image": {
                        "type": "string",
                        "description": "Base64-encoded PNG image",
                    },
                    "backend": {
                        "type": "string",
                        "enum": ["paddleocr", "easyocr", "tesseract"],
                        "default": "paddleocr",
                        "description": "OCR backend to use",
                    },
                    "device": {
                        "type": "string",
                        "enum": ["auto", "cpu", "gpu"],
                        "default": "auto",
                        "description": "Device override for PaddleOCR",
                    },
                    "lang": {
                        "type": "string",
                        "default": "chi_sim+eng",
                        "description": "Language pack for Tesseract",
                    },
                },
                "required": ["image"],
            },
        ),
        Tool(
            name="ocr_list_backends",
            description="List the OCR backends exposed by this server.",
            inputSchema={"type": "object", "properties": {}},
        ),
        Tool(
            name="ocr_health",
            description="Health check for the OCR MCP server.",
            inputSchema={"type": "object", "properties": {}},
        ),
    ]


@server.call_tool()
async def call_tool(name: str, arguments: dict[str, Any]):
    try:
        if name == "ocr_recognize":
            req = OcrRecognizeRequest(**arguments)
            resp = await asyncio.to_thread(engine.recognize, req)
            payload = [_result_to_dict(r) for r in resp.results]
            text = json.dumps(payload, ensure_ascii=False)
        elif name == "ocr_list_backends":
            resp = engine.list_backends()
            text = json.dumps(resp.backends, ensure_ascii=False)
        elif name == "ocr_health":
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
