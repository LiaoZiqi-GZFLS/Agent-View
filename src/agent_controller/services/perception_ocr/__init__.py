"""Peripheral OCR service package.

Provides both MCP and HTTP entry points, shared Pydantic schemas, the local
backend engines, and the client used by the Agent Kernel. Calling :func:`register`
adds the service client factory to :class:`ServiceRegistry`.
"""
from agent_controller.mcp.utils import McpBackendError, parse_json_response
from agent_controller.services.perception_ocr.client import (
    OcrServiceError,
    create_client as create_ocr_client,
)
from agent_controller.services.registry import ServiceRegistry


__all__ = [
    "OcrServiceError",
    "create_ocr_client",
    "register",
]


def _create_perception_ocr_client(
    registry: ServiceRegistry, name: str, mode: str
):
    """Build a perception_ocr client for the requested mode."""
    from agent_controller.config import settings
    from agent_controller.services.registry import ServiceUnavailableError

    if mode == "mcp":
        mcp_client = registry._get_mcp_manager().get_client(name)
        if mcp_client is None:
            raise ServiceUnavailableError(f"MCP service '{name}' is not running")
        return create_ocr_client("mcp", mcp_client=mcp_client)

    if mode == "http":
        base_url = getattr(settings, f"services_{name}_url", "")
        if not base_url:
            raise ServiceUnavailableError(
                f"services_{name}_url is required for http mode"
            )
        timeout = float(getattr(settings, f"services_{name}_timeout", 30))
        return create_ocr_client("http", base_url=base_url, timeout=timeout)

    raise ServiceUnavailableError(f"unknown mode '{mode}' for service '{name}'")


def _perception_ocr_health_check(
    registry: ServiceRegistry, name: str
) -> tuple[bool | None, str]:
    """Best-effort health check for the perception_ocr service."""
    from agent_controller.config import settings

    mode = getattr(settings, f"services_{name}_mode", "mcp")
    if mode == "mcp":
        manager = registry._get_mcp_manager()
        client = manager.get_client(name)
        if client is None:
            return False, "MCP client not connected"
        try:
            result = client.call_tool_sync("ocr_health", {})
            content = result.get("content") or []
            if not content:
                return False, "unexpected health response"
            try:
                payload = parse_json_response(result)
            except McpBackendError as exc:
                return False, f"health check failed: {exc}"
            if payload.get("status") == "ok":
                return True, "healthy"
            return False, "unexpected health response"
        except Exception as exc:  # noqa: BLE001
            return False, f"health check failed: {exc}"

    if mode == "http":
        import httpx

        base_url = getattr(settings, f"services_{name}_url", "")
        if not base_url:
            return False, "services_perception_ocr_url is required for http mode"
        timeout = float(getattr(settings, f"services_{name}_timeout", 30))
        try:
            response = httpx.get(
                f"{base_url.rstrip('/')}/health", timeout=timeout
            )
            response.raise_for_status()
            return True, f"HTTP {response.status_code}"
        except Exception as exc:  # noqa: BLE001
            return False, f"unreachable: {exc}"

    return False, f"unknown mode: {mode}"


def register() -> None:
    ServiceRegistry.register(
        "perception_ocr",
        _create_perception_ocr_client,
        _perception_ocr_health_check,
    )
