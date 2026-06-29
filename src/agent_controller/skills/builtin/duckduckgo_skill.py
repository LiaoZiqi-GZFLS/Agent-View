"""DuckDuckGo web search skill via MCP."""
from typing import Any, Dict

from agent_controller.skills.base import Skill, SkillResult


def get_mcp_manager():
    """Imported lazily to avoid circular import; actual manager is created in cli.py."""
    from agent_controller.cli import get_mcp_manager as _get

    return _get()


class DuckDuckGoSkill(Skill):
    name = "duckduckgo"
    description = (
        "Free web search via the DuckDuckGo MCP server (no API key). "
        "Available tools: "
        "duckduckgo_search (query -> ranked title/URL/snippet list), "
        "duckduckgo_fetch_content (URL -> page text)."
    )
    parameters = {
        "type": "object",
        "properties": {
            "tool": {
                "type": "string",
                "description": "Tool name to call on the DuckDuckGo MCP server",
            },
            "tool_args": {"type": "object", "default": {}},
        },
        "required": ["tool"],
    }

    def run(self, args: Dict[str, Any]) -> SkillResult:
        client = get_mcp_manager().get_client("duckduckgo")
        if client is None:
            return SkillResult(
                success=False,
                output="DuckDuckGo MCP server is not available",
            )
        tool_name = args["tool"]
        tool_args = args.get("tool_args", {})
        try:
            result = client.call_tool_sync(tool_name, tool_args)
        except Exception as exc:  # noqa: BLE001
            return SkillResult(
                success=False,
                output=f"DuckDuckGo tool '{tool_name}' failed: {exc}",
            )
        text_parts = [
            c.get("text", "")
            for c in result.get("content", [])
            if c.get("type") == "text"
        ]
        output = "\n".join(text_parts)
        return SkillResult(success=not result.get("isError"), output=output)
