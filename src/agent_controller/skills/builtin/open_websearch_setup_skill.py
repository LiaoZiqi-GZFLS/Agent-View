"""Always-on guidance skill explaining how to enable/configure Open-WebSearch."""
import shutil
from typing import Any, Dict

from agent_controller.skills.base import Skill, SkillResult


class OpenWebSearchSetupSkill(Skill):
    name = "open_websearch_setup"
    description = (
        "How to enable and configure the Open-WebSearch MCP server (keyless "
        "multi-engine web search). Returns step-by-step setup guidance: Node/npx "
        "prerequisites, the .env flags to set, the upstream `npx skills add` "
        "command, and proxy configuration for restricted regions. Takes no "
        "arguments."
    )
    parameters = {"type": "object", "properties": {}}

    def run(self, args: Dict[str, Any]) -> SkillResult:
        try:
            npx = "found" if shutil.which("npx") else "NOT FOUND"
            node = "found" if shutil.which("node") else "NOT FOUND"
            detected = f"Detected: npx={npx}, node={node}"
        except Exception:  # noqa: BLE001
            detected = "Detected: runtime status unknown (probe failed)"

        guidance = f"""Open-WebSearch MCP — setup guide

1. What & why
   Open-WebSearch is a free, keyless MCP server that scrapes multiple search
   engines (bing, baidu, brave, exa, duckduckgo, csdn, juejin, startpage,
   sogou). It is the go-to web-search path when DuckDuckGo is blocked (e.g.
   mainland China). No API key required.

2. Prerequisite — Node.js + npx
   The server runs via `npx -y open-websearch@latest`, so you need Node.js
   (check with `node -v` and `npx -v`).
   {detected}

3. Enable in this project
   In your .env set:
     MCP_OPEN_WEBSEARCH_ENABLED=true
   Optional tuning:
     OPEN_WEBSEARCH_DEFAULT_ENGINE=bing        # bing/baidu/brave/exa/duckduckgo/...
     OPEN_WEBSEARCH_ALLOWED_ENGINES=           # comma list; empty = all
     OPEN_WEBSEARCH_USE_PROXY=false
     OPEN_WEBSEARCH_PROXY_URL=
   Restart the agent, then call the `open_websearch` skill, e.g.
     {{"tool": "search", "tool_args": {{"query": "python asyncio", "limit": 5}}}}

4. Install the upstream agent skill (optional)
   npx skills add https://github.com/Aas-ee/open-webSearch --skill open-websearch

5. China proxy
   If engines are unreachable directly, route through a local proxy:
     OPEN_WEBSEARCH_USE_PROXY=true
     OPEN_WEBSEARCH_PROXY_URL=http://127.0.0.1:7890
"""
        return SkillResult(success=True, output=guidance)
