"""Firecrawl web scraping/crawling skill via MCP."""
from typing import Any, Dict

from agent_controller.skills.base import Skill, SkillResult


def get_mcp_manager():
    """Imported lazily to avoid circular import; actual manager is created in cli.py."""
    from agent_controller.mcp import get_mcp_manager as _get

    return _get()


class FirecrawlSkill(Skill):
    name = "firecrawl"
    description = (
        "Web scraping/crawling via the Firecrawl MCP server. Available tools: "
        "firecrawl_scrape (single URL -> markdown/structured content), "
        "firecrawl_search (web search), "
        "firecrawl_map (discover all URLs on a site), "
        "firecrawl_extract (LLM-structured extraction from pages), "
        "firecrawl_crawl (multi-page crawl, async -> returns a job id), "
        "firecrawl_check_crawl_status (poll a crawl job by id)."
    )
    parameters = {
        "type": "object",
        "properties": {
            "tool": {
                "type": "string",
                "description": "Tool name to call on the Firecrawl MCP server",
            },
            "tool_args": {"type": "object", "default": {}},
        },
        "required": ["tool"],
    }

    def run(self, args: Dict[str, Any]) -> SkillResult:
        client = get_mcp_manager().get_client("firecrawl")
        if client is None:
            return SkillResult(
                success=False,
                output="Firecrawl MCP server is not available",
            )
        tool_name = args["tool"]
        tool_args = args.get("tool_args", {})
        try:
            result = client.call_tool_sync(tool_name, tool_args)
        except Exception as exc:  # noqa: BLE001
            return SkillResult(
                success=False,
                output=f"Firecrawl tool '{tool_name}' failed: {exc}",
            )
        text_parts = [
            c.get("text", "")
            for c in result.get("content", [])
            if c.get("type") == "text"
        ]
        output = "\n".join(text_parts)
        return SkillResult(success=not result.get("isError"), output=output)
