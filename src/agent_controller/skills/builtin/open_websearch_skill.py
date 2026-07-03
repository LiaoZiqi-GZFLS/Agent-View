"""Skill proxying tool calls to the Open-WebSearch MCP server."""
from typing import Any, Dict

from agent_controller.skills.base import Skill, SkillResult


def get_mcp_manager():
    """Imported lazily to avoid circular import; actual manager is created in cli.py."""
    from agent_controller.mcp import get_mcp_manager as _get

    return _get()


class OpenWebSearchSkill(Skill):
    name = "open_websearch"
    description = (
        "Free keyless multi-engine web search via the Open-WebSearch MCP server "
        "(default off; run 'open_websearch_setup' to enable). Tools: 'search' "
        "(query, limit, engines[], searchMode -> ranked "
        "title/url/description/source/engine), 'fetchWebContent' (url, maxChars -> "
        "page text), 'fetchGithubReadme' (url -> README), 'fetchCsdnArticle' (url), "
        "'fetchJuejinArticle' (url), 'fetchLinuxDoArticle' (url). Engines: bing, "
        "baidu, brave, exa, duckduckgo, csdn, juejin, startpage, sogou."
    )
    parameters = {
        "type": "object",
        "properties": {
            "tool": {
                "type": "string",
                "description": "The Open-WebSearch tool to call.",
            },
            "tool_args": {
                "type": "object",
                "description": "Arguments forwarded to the tool.",
                "default": {},
            },
        },
        "required": ["tool"],
    }

    def run(self, args: Dict[str, Any]) -> SkillResult:
        client = get_mcp_manager().get_client("open_websearch")
        if client is None:
            return SkillResult(
                success=False,
                output="Open-WebSearch MCP server is not available. Invoke the "
                "'open_websearch_setup' skill to learn how to enable and configure it.",
            )
        tool_name = args["tool"]
        tool_args = args.get("tool_args", {})
        try:
            result = client.call_tool_sync(tool_name, tool_args)
        except Exception as exc:  # noqa: BLE001
            return SkillResult(
                success=False,
                output=f"Open-WebSearch tool '{tool_name}' failed: {exc}",
            )
        text_parts = [
            c.get("text", "")
            for c in result.get("content", [])
            if c.get("type") == "text"
        ]
        return SkillResult(
            success=not result.get("isError"),
            output="\n".join(text_parts),
        )
