"""Playwright MCP server exposing browser automation tools."""
import asyncio
import base64
from typing import Any, Dict

from mcp.server import Server
from mcp.server.stdio import stdio_server
from mcp.types import ImageContent, TextContent, Tool
from playwright.async_api import async_playwright

server = Server("agent-controller-playwright")

_playwright = None
_browser = None
_context = None
_page = None


def _get_page():
    if _page is None:
        raise RuntimeError("Browser not launched. Call browser_launch first.")
    return _page


@server.list_tools()
async def list_tools() -> list[Tool]:
    return [
        Tool(
            name="browser_launch",
            description="Launch browser and navigate to URL",
            inputSchema={
                "type": "object",
                "properties": {
                    "url": {"type": "string"},
                    "browser_type": {
                        "type": "string",
                        "enum": ["chromium", "firefox", "webkit"],
                    },
                    "headless": {"type": "boolean"},
                },
                "required": ["url"],
            },
        ),
        Tool(
            name="browser_navigate",
            description="Navigate to URL",
            inputSchema={
                "type": "object",
                "properties": {"url": {"type": "string"}},
                "required": ["url"],
            },
        ),
        Tool(
            name="browser_screenshot",
            description="Capture screenshot",
            inputSchema={
                "type": "object",
                "properties": {
                    "selector": {"type": "string"},
                    "full_page": {"type": "boolean"},
                },
            },
        ),
        Tool(
            name="browser_click",
            description="Click element by selector",
            inputSchema={
                "type": "object",
                "properties": {"selector": {"type": "string"}},
                "required": ["selector"],
            },
        ),
        Tool(
            name="browser_click_text",
            description="Click element by text",
            inputSchema={
                "type": "object",
                "properties": {"text": {"type": "string"}},
                "required": ["text"],
            },
        ),
        Tool(
            name="browser_fill",
            description="Fill input by selector",
            inputSchema={
                "type": "object",
                "properties": {
                    "selector": {"type": "string"},
                    "value": {"type": "string"},
                },
                "required": ["selector", "value"],
            },
        ),
        Tool(
            name="browser_type",
            description="Type text into focused element or selector",
            inputSchema={
                "type": "object",
                "properties": {
                    "selector": {"type": "string"},
                    "text": {"type": "string"},
                },
                "required": ["text"],
            },
        ),
        Tool(
            name="browser_select",
            description="Select option by selector and value",
            inputSchema={
                "type": "object",
                "properties": {
                    "selector": {"type": "string"},
                    "value": {"type": "string"},
                },
                "required": ["selector", "value"],
            },
        ),
        Tool(
            name="browser_evaluate",
            description="Evaluate JavaScript in page",
            inputSchema={
                "type": "object",
                "properties": {"script": {"type": "string"}},
                "required": ["script"],
            },
        ),
        Tool(
            name="browser_get_text",
            description="Get element or page text",
            inputSchema={
                "type": "object",
                "properties": {"selector": {"type": "string"}},
            },
        ),
        Tool(
            name="browser_close",
            description="Close browser",
            inputSchema={"type": "object"},
        ),
    ]


@server.call_tool()
async def call_tool(name: str, arguments: Dict[str, Any]):
    try:
        result = await _dispatch(name, arguments)
        if isinstance(result, str):
            return [TextContent(type="text", text=result)]
        if isinstance(result, dict) and result.get("type") == "image":
            return [
                ImageContent(
                    type="image",
                    data=result["data"],
                    mimeType=result["mime_type"],
                )
            ]
        return [TextContent(type="text", text=str(result))]
    except Exception as exc:  # noqa: BLE001
        return [TextContent(type="text", text=f"Error: {exc}")]


async def _dispatch(name: str, args: Dict[str, Any]):
    global _playwright, _browser, _context, _page

    if name == "browser_launch":
        await _browser_close()
        _playwright = await async_playwright().start()
        browser_type = args.get("browser_type", "chromium")
        headless = args.get("headless", True)
        launch_func = getattr(_playwright, browser_type).launch
        try:
            _browser = await launch_func(headless=headless)
        except Exception as exc:  # noqa: BLE001
            msg = str(exc)
            if "executable" in msg.lower() or "browser" in msg.lower():
                raise RuntimeError(
                    f"Browser executable not found for {browser_type}. "
                    f"Please run: python -m playwright install {browser_type}"
                ) from exc
            raise
        _context = await _browser.new_context()
        _page = await _context.new_page()
        await _page.goto(args["url"])
        return f"Launched {browser_type} and navigated to {args['url']}"

    if name == "browser_navigate":
        await _get_page().goto(args["url"])
        return f"Navigated to {args['url']}"

    if name == "browser_screenshot":
        page = _get_page()
        selector = args.get("selector")
        if selector:
            element = await page.query_selector(selector)
            if element is None:
                raise RuntimeError(f"Element not found: {selector}")
            png_bytes = await element.screenshot()
        else:
            full_page = args.get("full_page", False)
            png_bytes = await page.screenshot(full_page=full_page)
        b64 = base64.b64encode(png_bytes).decode("utf-8")
        return {"type": "image", "data": b64, "mime_type": "image/png"}

    if name == "browser_click":
        await _get_page().click(args["selector"])
        return f"Clicked {args['selector']}"

    if name == "browser_click_text":
        await _get_page().get_by_text(args["text"]).click()
        return f"Clicked text '{args['text']}'"

    if name == "browser_fill":
        await _get_page().fill(args["selector"], args["value"])
        return f"Filled {args['selector']}"

    if name == "browser_type":
        selector = args.get("selector")
        if selector:
            await _get_page().type(selector, args["text"])
        else:
            await _get_page().keyboard.type(args["text"])
        return f"Typed '{args['text']}'"

    if name == "browser_select":
        await _get_page().select_option(args["selector"], args["value"])
        return f"Selected {args['value']} on {args['selector']}"

    if name == "browser_evaluate":
        value = await _get_page().evaluate(args["script"])
        return f"Result: {value}"

    if name == "browser_get_text":
        selector = args.get("selector")
        if selector:
            element = await _get_page().query_selector(selector)
            if element is None:
                raise RuntimeError(f"Element not found: {selector}")
            return await element.inner_text()
        return await _get_page().inner_text("body")

    if name == "browser_close":
        await _browser_close()
        return "Browser closed"

    raise RuntimeError(f"Unknown tool: {name}")


async def _browser_close():
    global _playwright, _browser, _context, _page
    if _page:
        try:
            await _page.close()
        except Exception:  # noqa: BLE001
            pass
        _page = None
    if _context:
        try:
            await _context.close()
        except Exception:  # noqa: BLE001
            pass
        _context = None
    if _browser:
        try:
            await _browser.close()
        except Exception:  # noqa: BLE001
            pass
        _browser = None
    if _playwright:
        try:
            await _playwright.stop()
        except Exception:  # noqa: BLE001
            pass
        _playwright = None


async def main():
    async with stdio_server() as (read, write):
        await server.run(read, write, server.create_initialization_options())


if __name__ == "__main__":
    asyncio.run(main())
