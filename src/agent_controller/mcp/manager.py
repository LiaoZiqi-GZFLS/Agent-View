"""Lifecycle manager for built-in MCP servers."""
import asyncio
import logging
import os
import sys
from pathlib import Path
from typing import Dict, Optional

from agent_controller.config import settings
from agent_controller.mcp.client import McpClient
from agent_controller.services.utils import find_service_python

logger = logging.getLogger(__name__)

# Pinned versions of external npx MCP servers. Must stay in sync with
# scripts/build_bundle.py so bundle-warmed npm caches are hit at runtime.
FIRECRAWL_MCP_VERSION = "1.12.0"
OPEN_WEBSEARCH_VERSION = "1.2.7"


def _bundled_npm_cache() -> Optional[Path]:
    """Return the npm cache directory when running from a bundle.

    Bundles set ``AGENT_CONTROLLER_HOME`` and ship a pre-warmed ``npm-cache``
    directory. When present, the manager routes npx to it so the cache is used
    at runtime.
    """
    home = os.environ.get("AGENT_CONTROLLER_HOME")
    if not home:
        return None
    cache = Path(home) / "npm-cache"
    return cache if cache.is_dir() else None


class McpManager:
    """Start, keep alive, and stop built-in MCP servers via stdio."""

    def __init__(self):
        self._servers: Dict[str, McpClient] = {}

    async def start(self) -> None:
        if settings.mcp_playwright_enabled:
            await self._start_server(
                "playwright",
                [sys.executable, "-m", "agent_controller.mcp.servers.playwright_server"],
            )
        if settings.mcp_uia_enabled and sys.platform == "win32":
            await self._start_server(
                "uia",
                [sys.executable, "-m", "agent_controller.mcp.servers.uia_server"],
            )
        if settings.mcp_context7_enabled:
            await self._start_server(
                "context7",
                [sys.executable, "-m", "agent_controller.mcp.servers.context7_server"],
            )
        if settings.mcp_duckduckgo_enabled:
            await self._start_server(
                "duckduckgo",
                [sys.executable, "-m", "agent_controller.mcp.servers.duckduckgo_server"],
            )
        if getattr(settings, "services_perception_ocr_enabled", False) is True or getattr(settings, "mcp_perception_ocr_enabled", False) is True:
            cmd = [sys.executable, "-m", "agent_controller.mcp.servers.perception_ocr_server"]
            service_python = getattr(settings, "services_perception_ocr_python", "")
            if not service_python:
                service_python = find_service_python("perception_ocr")
            if service_python:
                cmd[0] = service_python
            await self._start_server("perception_ocr", cmd)
        if getattr(settings, "services_perception_detect_enabled", False) is True or getattr(settings, "mcp_perception_detect_enabled", False) is True:
            cmd = [sys.executable, "-m", "agent_controller.services.perception_detect.mcp_server"]
            service_python = getattr(settings, "services_perception_detect_python", "")
            if not service_python:
                service_python = find_service_python("perception_detect")
            if service_python:
                cmd[0] = service_python
            await self._start_server("perception_detect", cmd)
        if getattr(settings, "services_vision_enabled", False) is True or getattr(settings, "mcp_vision_enabled", False) is True:
            cmd = [sys.executable, "-m", "agent_controller.services.vision.mcp_server"]
            service_python = getattr(settings, "services_vision_python", "")
            if not service_python:
                service_python = find_service_python("vision")
            if service_python:
                cmd[0] = service_python
            await self._start_server("vision", cmd)
        if settings.mcp_firecrawl_enabled and (
            settings.firecrawl_api_key or settings.firecrawl_api_url
        ):
            env = dict(os.environ)
            if settings.firecrawl_api_key:
                env["FIRECRAWL_API_KEY"] = settings.firecrawl_api_key
            if settings.firecrawl_api_url:
                env["FIRECRAWL_API_URL"] = settings.firecrawl_api_url
            if sys.platform == "win32":
                cmd = ["cmd", "/c", "npx", "--prefer-offline", "-y", f"firecrawl-mcp@{FIRECRAWL_MCP_VERSION}"]
            else:
                cmd = ["npx", "--prefer-offline", "-y", f"firecrawl-mcp@{FIRECRAWL_MCP_VERSION}"]
            await self._start_server("firecrawl", cmd, env)
        if settings.mcp_open_websearch_enabled:
            env = dict(os.environ)
            env["MODE"] = "stdio"
            if settings.open_websearch_default_engine:
                env["DEFAULT_SEARCH_ENGINE"] = settings.open_websearch_default_engine
            if settings.open_websearch_allowed_engines:
                env["ALLOWED_SEARCH_ENGINES"] = settings.open_websearch_allowed_engines
            if settings.open_websearch_use_proxy:
                env["USE_PROXY"] = "true"
                if settings.open_websearch_proxy_url:
                    env["PROXY_URL"] = settings.open_websearch_proxy_url
            if sys.platform == "win32":
                cmd = ["cmd", "/c", "npx", "--prefer-offline", "-y", f"open-websearch@{OPEN_WEBSEARCH_VERSION}"]
            else:
                cmd = ["npx", "--prefer-offline", "-y", f"open-websearch@{OPEN_WEBSEARCH_VERSION}"]
            await self._start_server("open_websearch", cmd, env)

    async def _start_server(self, name: str, cmd: list, env: Optional[dict] = None) -> None:
        if env is None:
            env = dict(os.environ)
        else:
            env = dict(env)
        cache = _bundled_npm_cache()
        has_cache = any(k.lower() == "npm_config_cache" for k in env)
        if cache and not has_cache:
            env["npm_config_cache"] = str(cache)
        client = McpClient(name)
        try:
            await client.connect(cmd, env)
            self._servers[name] = client
            logger.info("MCP server '%s' started", name)
        except Exception as exc:  # noqa: BLE001
            logger.warning("Failed to start MCP server '%s': %s", name, exc, exc_info=True)

    def get_client(self, name: str) -> Optional[McpClient]:
        return self._servers.get(name)

    async def stop(self) -> None:
        for name, client in list(self._servers.items()):
            try:
                await client.close()
                logger.info("MCP server '%s' stopped", name)
            except asyncio.CancelledError:
                # Process cleanup may raise CancelledError; swallow to keep
                # shutdown best-effort.
                pass
            except Exception as exc:  # noqa: BLE001
                logger.warning("Error stopping MCP server '%s': %s", name, exc)
        self._servers.clear()
