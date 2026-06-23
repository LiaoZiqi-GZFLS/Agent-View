"""Windows UI Automation skill via MCP."""
import asyncio
from typing import Any, Dict

from agent_controller.skills.base import Skill, SkillResult


def get_mcp_manager():
    """Imported lazily to avoid circular import; actual manager is created in cli.py."""
    from agent_controller.cli import get_mcp_manager as _get

    return _get()


class UiaSkill(Skill):
    name = "uia"
    description = (
        "Drive Windows native applications via the UIA accessibility tree. "
        "Available tools: uia_dump_tree, uia_click, uia_type, uia_get_value, "
        "uia_set_value, uia_select, uia_expand, uia_send_keys."
    )
    parameters = {
        "type": "object",
        "properties": {
            "tool": {
                "type": "string",
                "description": "Tool name to call on the UIA MCP server",
            },
            "tool_args": {"type": "object", "default": {}},
        },
        "required": ["tool"],
    }

    def run(self, args: Dict[str, Any]) -> SkillResult:
        client = get_mcp_manager().get_client("uia")
        if client is None:
            return SkillResult(
                success=False,
                output="UIA MCP server is not available (Windows only)",
            )
        tool_name = args["tool"]
        tool_args = args.get("tool_args", {})
        try:
            result = asyncio.run(client.call_tool(tool_name, tool_args))
        except Exception as exc:  # noqa: BLE001
            return SkillResult(
                success=False,
                output=f"UIA tool '{tool_name}' failed: {exc}",
            )
        text_parts = [
            c.get("text", "")
            for c in result.get("content", [])
            if c.get("type") == "text"
        ]
        output = "\n".join(text_parts)
        return SkillResult(success=not result.get("isError"), output=output)
