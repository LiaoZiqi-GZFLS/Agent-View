"""Central registry for peripheral services.

The registry itself is generic: it discovers whether a service is enabled, which
mode it runs in, and which Python executable to use.  Each service package
registers a factory that knows how to build the concrete client for that service
(MCP vs HTTP, request/response schemas, etc.).
"""
from typing import Any, Callable, ClassVar, Optional

from agent_controller.services.utils import find_service_python


class ServiceUnavailableError(RuntimeError):
    pass


ServiceClientFactory = Callable[["ServiceRegistry", str, str], Any]
ServiceHealthChecker = Callable[["ServiceRegistry", str], tuple[Optional[bool], str]]


def _default_mcp_manager():
    """Return the global MCP manager."""
    from agent_controller.mcp import get_mcp_manager

    return get_mcp_manager()


def _settings():
    """Return the current settings object.

    Importing at call time keeps the registry resilient to config module reloads
    in tests and during hot-reload scenarios.
    """
    from agent_controller.config import settings

    return settings


class ServiceRegistry:
    """Holds clients for enabled peripheral services.

    Supports both local MCP mode (starts subprocess) and remote HTTP mode.
    Service packages register their client factories via :meth:`register`.
    """

    _factories: ClassVar[dict[str, ServiceClientFactory]] = {}
    _health_checkers: ClassVar[dict[str, ServiceHealthChecker]] = {}

    def __init__(self, mcp_manager: Optional[Any] = None):
        self._mcp = mcp_manager
        self._clients: dict[str, Any] = {}

    @classmethod
    def register(
        cls,
        name: str,
        factory: ServiceClientFactory,
        health_checker: Optional[ServiceHealthChecker] = None,
    ) -> None:
        """Register a factory that builds a client for ``name``.

        The factory receives the registry instance, service name, and mode
        (``"mcp"`` or ``"http"``) and must return a client object.
        An optional ``health_checker`` with the same ``(registry, name)``
        signature can be provided for service diagnostics.
        """
        cls._factories[name] = factory
        if health_checker is not None:
            cls._health_checkers[name] = health_checker

    @classmethod
    def get_health_checker(
        cls, name: str
    ) -> Optional[ServiceHealthChecker]:
        """Return the registered health checker for ``name``, if any."""
        return cls._health_checkers.get(name)

    @classmethod
    def registered_services(cls) -> tuple[str, ...]:
        """Return the names of all registered services."""
        return tuple(cls._factories.keys())

    def _get_mcp_manager(self):
        if self._mcp is None:
            self._mcp = _default_mcp_manager()
        return self._mcp

    def resolve_python_executable(self, name: str) -> Optional[str]:
        configured = getattr(_settings(), f"services_{name}_python", "")
        if configured:
            return configured
        return find_service_python(name)

    @classmethod
    def is_service_enabled(cls, name: str) -> bool:
        """Return whether a service is enabled.

        For the built-in perception services, the legacy ``mcp_<name>_enabled``
        flags are honored when the corresponding ``services_<name>_enabled`` flag
        is false so existing configurations keep working.
        """
        settings = _settings()
        services_enabled = getattr(settings, f"services_{name}_enabled", False)
        if services_enabled:
            return True
        if name in {"perception_ocr", "perception_detect", "vision"}:
            return getattr(settings, f"mcp_{name}_enabled", False)
        return False

    def get_client(self, name: str):
        if name in self._clients:
            return self._clients[name]

        if not self.is_service_enabled(name):
            raise ServiceUnavailableError(f"service '{name}' is not enabled")

        mode = getattr(_settings(), f"services_{name}_mode", "mcp")
        factory = self._factories.get(name)
        if factory is None:
            raise ServiceUnavailableError(
                f"no factory registered for service '{name}'"
            )

        client = factory(self, name, mode)
        self._clients[name] = client
        return client

    def warmup(self) -> None:
        """Best-effort warmup for all enabled registered services."""
        for name in self.registered_services():
            if self.is_service_enabled(name):
                try:
                    self.get_client(name)
                except ServiceUnavailableError:
                    pass
