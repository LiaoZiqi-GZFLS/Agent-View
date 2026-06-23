import asyncio
import sys

import pytest

from agent_controller.mcp.client import McpClient


def _browser_installed():
    """Check if Playwright chromium browser is installed."""
    try:
        from playwright.sync_api import sync_playwright

        with sync_playwright() as p:
            try:
                browser = p.chromium.launch(headless=True)
                browser.close()
                return True
            except Exception:
                return False
    except Exception:
        return False


BROWSER_INSTALLED = _browser_installed()


@pytest.fixture
def playwright_server_cmd():
    return [sys.executable, "-m", "agent_controller.mcp.servers.playwright_server"]


@pytest.mark.integration
@pytest.mark.asyncio
async def test_playwright_server_tools_list(playwright_server_cmd):
    client = McpClient("playwright")
    await client.connect(playwright_server_cmd)
    try:
        tools = await client.list_tools()
        names = [t["name"] for t in tools]
        expected = [
            "browser_launch",
            "browser_navigate",
            "browser_screenshot",
            "browser_click",
            "browser_click_text",
            "browser_fill",
            "browser_type",
            "browser_select",
            "browser_evaluate",
            "browser_get_text",
            "browser_close",
        ]
        for name in expected:
            assert name in names, f"Missing tool: {name}"
    finally:
        await client.close()


@pytest.mark.integration
@pytest.mark.skipif(not BROWSER_INSTALLED, reason="Playwright browser not installed")
@pytest.mark.asyncio
async def test_playwright_server_launch_navigate_and_text(playwright_server_cmd):
    client = McpClient("playwright")
    await client.connect(playwright_server_cmd)
    try:
        result = await client.call_tool(
            "browser_launch",
            {"url": "data:text/html,<h1>Hello</h1>", "headless": True},
        )
        assert result["isError"] is False, result["content"][0]["text"]
        text = await client.call_tool("browser_get_text", {})
        assert "Hello" in text["content"][0]["text"]
        await client.call_tool("browser_close", {})
    finally:
        await client.close()


@pytest.mark.integration
@pytest.mark.skipif(not BROWSER_INSTALLED, reason="Playwright browser not installed")
@pytest.mark.asyncio
async def test_playwright_server_screenshot_returns_image(playwright_server_cmd):
    client = McpClient("playwright")
    await client.connect(playwright_server_cmd)
    try:
        await client.call_tool(
            "browser_launch",
            {"url": "data:text/html,<h1>Hello</h1>", "headless": True},
        )
        result = await client.call_tool("browser_screenshot", {})
        assert result["isError"] is False
        content = result["content"]
        assert len(content) == 1
        assert content[0]["type"] == "image"
        assert content[0]["mimeType"] == "image/png"
        assert content[0]["data"]  # base64 data present
        await client.call_tool("browser_close", {})
    finally:
        await client.close()


@pytest.mark.integration
@pytest.mark.skipif(not BROWSER_INSTALLED, reason="Playwright browser not installed")
@pytest.mark.asyncio
async def test_playwright_server_click_fill_type_evaluate(playwright_server_cmd):
    client = McpClient("playwright")
    await client.connect(playwright_server_cmd)
    try:
        html = (
            "data:text/html,"
            "<button id='btn'>Click me</button>"
            "<input id='inp' />"
            "<select id='sel'><option value='a'>A</option><option value='b'>B</option></select>"
            "<div id='out'></div>"
            "<script>"
            "document.getElementById('btn').onclick = function(){"
            "  document.getElementById('out').innerText = 'clicked';"
            "};"
            "</script>"
        )
        await client.call_tool("browser_launch", {"url": html, "headless": True})

        await client.call_tool("browser_click", {"selector": "#btn"})
        text = await client.call_tool("browser_get_text", {})
        assert "clicked" in text["content"][0]["text"]

        await client.call_tool("browser_fill", {"selector": "#inp", "value": "hello"})
        val = await client.call_tool("browser_evaluate", {"script": "document.getElementById('inp').value"})
        assert "hello" in val["content"][0]["text"]

        await client.call_tool("browser_type", {"selector": "#inp", "text": " world"})
        val = await client.call_tool("browser_evaluate", {"script": "document.getElementById('inp').value"})
        assert "hello world" in val["content"][0]["text"]

        await client.call_tool("browser_select", {"selector": "#sel", "value": "b"})
        val = await client.call_tool("browser_evaluate", {"script": "document.getElementById('sel').value"})
        assert "b" in val["content"][0]["text"]

        await client.call_tool("browser_click_text", {"text": "Click me"})
        text = await client.call_tool("browser_get_text", {})
        assert "clicked" in text["content"][0]["text"]

        await client.call_tool("browser_close", {})
    finally:
        await client.close()


@pytest.mark.integration
@pytest.mark.skipif(not BROWSER_INSTALLED, reason="Playwright browser not installed")
@pytest.mark.asyncio
async def test_playwright_server_navigate(playwright_server_cmd):
    client = McpClient("playwright")
    await client.connect(playwright_server_cmd)
    try:
        await client.call_tool(
            "browser_launch",
            {"url": "data:text/html,<h1>First</h1>", "headless": True},
        )
        result = await client.call_tool(
            "browser_navigate",
            {"url": "data:text/html,<h1>Second</h1>"},
        )
        assert result["isError"] is False
        text = await client.call_tool("browser_get_text", {})
        assert "Second" in text["content"][0]["text"]
        await client.call_tool("browser_close", {})
    finally:
        await client.close()


@pytest.mark.integration
@pytest.mark.asyncio
async def test_playwright_server_launch_missing_browser(playwright_server_cmd):
    client = McpClient("playwright")
    await client.connect(playwright_server_cmd)
    try:
        result = await client.call_tool(
            "browser_launch",
            {"url": "about:blank", "browser_type": "chromium", "headless": True},
        )
        # If browser is not installed, we expect isError=True with helpful message
        if result["isError"]:
            msg = result["content"][0]["text"].lower()
            assert "playwright install" in msg or "executable" in msg or "browser" in msg
    finally:
        await client.close()


@pytest.mark.integration
@pytest.mark.asyncio
async def test_playwright_server_close_without_launch(playwright_server_cmd):
    client = McpClient("playwright")
    await client.connect(playwright_server_cmd)
    try:
        result = await client.call_tool("browser_close", {})
        assert result["isError"] is False
    finally:
        await client.close()


@pytest.mark.integration
@pytest.mark.skipif(not BROWSER_INSTALLED, reason="Playwright browser not installed")
@pytest.mark.asyncio
async def test_playwright_server_get_text_with_selector(playwright_server_cmd):
    client = McpClient("playwright")
    await client.connect(playwright_server_cmd)
    try:
        await client.call_tool(
            "browser_launch",
            {"url": "data:text/html,<div id='a'>Alpha</div><div id='b'>Beta</div>", "headless": True},
        )
        result = await client.call_tool("browser_get_text", {"selector": "#a"})
        assert "Alpha" in result["content"][0]["text"]
        assert "Beta" not in result["content"][0]["text"]
        await client.call_tool("browser_close", {})
    finally:
        await client.close()


@pytest.mark.integration
@pytest.mark.skipif(not BROWSER_INSTALLED, reason="Playwright browser not installed")
@pytest.mark.asyncio
async def test_playwright_server_screenshot_selector(playwright_server_cmd):
    client = McpClient("playwright")
    await client.connect(playwright_server_cmd)
    try:
        await client.call_tool(
            "browser_launch",
            {"url": "data:text/html,<div id='a'>Alpha</div>", "headless": True},
        )
        result = await client.call_tool("browser_screenshot", {"selector": "#a"})
        assert result["isError"] is False
        content = result["content"]
        assert len(content) == 1
        assert content[0]["type"] == "image"
        await client.call_tool("browser_close", {})
    finally:
        await client.close()
