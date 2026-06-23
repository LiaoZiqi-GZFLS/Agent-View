"""Playwright browser automation skill via MCP."""
import asyncio
from typing import Any, Dict

from agent_controller.skills.base import Skill, SkillResult


def get_mcp_manager():
    """Imported lazily to avoid circular import; actual manager is created in cli.py."""
    from agent_controller.cli import get_mcp_manager as _get

    return _get()


class PlaywrightSkill(Skill):
    name = "playwright"
    description = (
        "Drive a web browser via the built-in Playwright MCP server. "
        "Available tools: browser_launch, browser_navigate, browser_screenshot, "
        "browser_click, browser_click_text, browser_fill, browser_type, "
        "browser_select, browser_evaluate, browser_get_text, browser_close."
    )
    parameters = {
        "type": "object",
        "properties": {
            "tool": {
                "type": "string",
                "description": "Tool name to call on the Playwright MCP server",
            },
            "tool_args": {"type": "object", "default": {}},
        },
        "required": ["tool"],
    }

    def run(self, args: Dict[str, Any]) -> SkillResult:
        client = get_mcp_manager().get_client("playwright")
        if client is None:
            return SkillResult(
                success=False, output="Playwright MCP server is not available"
            )
        tool_name = args["tool"]
        tool_args = args.get("tool_args", {})
        try:
            result = asyncio.run(client.call_tool(tool_name, tool_args))
        except Exception as exc:  # noqa: BLE001
            return SkillResult(
                success=False,
                output=f"Playwright tool '{tool_name}' failed: {exc}",
            )
        text_parts = [
            c.get("text", "")
            for c in result.get("content", [])
            if c.get("type") == "text"
        ]
        output = "\n".join(text_parts)
        return SkillResult(success=not result.get("isError"), output=output)
