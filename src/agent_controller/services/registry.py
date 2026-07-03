"""Central registry for peripheral services."""
from typing import Any, Optional

from agent_controller.config import settings
from agent_controller.services.perception_ocr.client import create_client as create_ocr_client
from agent_controller.services.utils import find_service_python


class ServiceUnavailableError(RuntimeError):
    pass


def _default_mcp_manager():
    """Return the global MCP manager, importing cli lazily to avoid cycles."""
    from agent_controller.cli import get_mcp_manager

    return get_mcp_manager()


class ServiceRegistry:
    """Holds clients for enabled peripheral services.

    Supports both local MCP mode (starts subprocess) and remote HTTP mode.
    """

    def __init__(self, mcp_manager: Optional[Any] = None):
        self._mcp = mcp_manager
        self._clients: dict[str, Any] = {}

    def _get_mcp_manager(self):
        if self._mcp is None:
            self._mcp = _default_mcp_manager()
        return self._mcp

    def resolve_python_executable(self, name: str) -> Optional[str]:
        configured = getattr(settings, f"services_{name}_python", "")
        if configured:
            return configured
        return find_service_python(name)

    def get_client(self, name: str):
        if name in self._clients:
            return self._clients[name]

        enabled = getattr(settings, f"services_{name}_enabled", False)
        if not enabled:
            raise ServiceUnavailableError(f"service '{name}' is not enabled")

        mode = getattr(settings, f"services_{name}_mode", "mcp")
        if mode == "mcp":
            mcp_client = self._get_mcp_manager().get_client(name)
            if mcp_client is None:
                raise ServiceUnavailableError(f"MCP service '{name}' is not running")
            client = create_ocr_client("mcp", mcp_client=mcp_client)
        elif mode == "http":
            base_url = getattr(settings, f"services_{name}_url", "")
            if not base_url:
                raise ServiceUnavailableError(
                    f"services_{name}_url is required for http mode"
                )
            timeout = getattr(settings, f"services_{name}_timeout", 30)
            client = create_ocr_client("http", base_url=base_url, timeout=timeout)
        else:
            raise ServiceUnavailableError(
                f"unknown mode '{mode}' for service '{name}'"
            )

        self._clients[name] = client
        return client

    def warmup(self) -> None:
        """Best-effort warmup for all enabled services."""
        for name in ("perception_ocr",):
            if getattr(settings, f"services_{name}_enabled", False):
                try:
                    self.get_client(name)
                except ServiceUnavailableError:
                    pass
