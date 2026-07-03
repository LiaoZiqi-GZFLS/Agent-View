"""Diagnostic helpers for peripheral services."""
import importlib
import logging
import subprocess
from dataclasses import dataclass, field
from typing import Optional

import httpx

from agent_controller.config import settings
from agent_controller.services.registry import ServiceRegistry
from agent_controller.services.utils import find_service_python

logger = logging.getLogger(__name__)

# Known services and the heavy dependencies they isolate.
_SERVICE_DEPENDENCIES: dict[str, list[str]] = {
    "perception_ocr": ["paddleocr", "easyocr", "pytesseract"],
}


@dataclass
class ServiceStatus:
    name: str
    enabled: bool
    mode: str = ""
    url: str = ""
    python: str = ""
    reachable: Optional[bool] = None
    message: str = ""
    dependencies: dict[str, bool] = field(default_factory=dict)


def _check_mcp_service(name: str, registry: ServiceRegistry) -> tuple[Optional[bool], str]:
    """Check whether an MCP service process is alive and responding."""
    manager = registry._get_mcp_manager()
    client = manager.get_client(name)
    if client is None:
        return False, "MCP client not connected"
    try:
        # McpClient exposes call_tool_sync; ping the service's health tool.
        result = client.call_tool_sync("ocr_health", {})
        content = result.get("content") or []
        if content and "ok" in content[0].get("text", ""):
            return True, "healthy"
        return False, "unexpected health response"
    except Exception as exc:  # noqa: BLE001
        return False, f"health check failed: {exc}"


def _check_http_service(url: str, timeout: float) -> tuple[Optional[bool], str]:
    """Check whether an HTTP service endpoint responds."""
    try:
        response = httpx.get(f"{url.rstrip('/')}/health", timeout=timeout)
        response.raise_for_status()
        return True, f"HTTP {response.status_code}"
    except Exception as exc:  # noqa: BLE001
        return False, f"unreachable: {exc}"


def _check_dependencies(dependencies: list[str]) -> dict[str, bool]:
    """Probe whether heavy dependencies can be imported in the current interpreter."""
    result: dict[str, bool] = {}
    for dep in dependencies:
        try:
            importlib.import_module(dep)
            result[dep] = True
        except Exception:  # noqa: BLE001
            result[dep] = False
    return result


def diagnose_service(name: str, registry: Optional[ServiceRegistry] = None) -> ServiceStatus:
    """Return a ``ServiceStatus`` for a single service."""
    enabled = getattr(settings, f"services_{name}_enabled", False)
    mode = getattr(settings, f"services_{name}_mode", "mcp")
    url = getattr(settings, f"services_{name}_url", "")
    python = getattr(settings, f"services_{name}_python", "")

    status = ServiceStatus(
        name=name,
        enabled=enabled,
        mode=mode,
        url=url,
        python=python,
    )

    if not enabled:
        status.message = "disabled"
        status.reachable = None
        return status

    if registry is None:
        registry = ServiceRegistry()

    resolved_python = python or find_service_python(name)
    status.python = resolved_python or python

    if mode == "mcp":
        reachable, message = _check_mcp_service(name, registry)
    elif mode == "http":
        timeout = float(getattr(settings, f"services_{name}_timeout", 30))
        reachable, message = _check_http_service(url, timeout)
    else:
        reachable, message = False, f"unknown mode: {mode}"

    status.reachable = reachable
    status.message = message

    # Dependency availability is only meaningful when the service runs in-process
    # or when diagnosing why an isolated venv may be missing packages.
    deps = _SERVICE_DEPENDENCIES.get(name, [])
    if deps:
        status.dependencies = _check_dependencies(deps)

    return status


def diagnose_all_services(registry: Optional[ServiceRegistry] = None) -> list[ServiceStatus]:
    """Diagnose all known services."""
    known = ("perception_ocr",)
    return [diagnose_service(name, registry) for name in known]


def _is_service_process_running(name: str) -> tuple[Optional[bool], str]:
    """Best-effort check whether a service subprocess is alive.

    Returns ``(None, ...)`` when the information cannot be determined.
    """
    try:
        result = subprocess.run(
            ["pgrep", "-f", f"{name}_server"],
            capture_output=True,
            text=True,
            timeout=2,
        )
        if result.returncode == 0:
            return True, "process found"
        return False, "process not found"
    except Exception as exc:  # noqa: BLE001
        return None, f"could not probe process: {exc}"


def format_status(status: ServiceStatus) -> str:
    """Return a one-line human-readable summary of a service status."""
    state = "ON" if status.enabled else "off"
    reach = "?"
    if status.reachable is True:
        reach = "reachable"
    elif status.reachable is False:
        reach = "unreachable"
    parts = [f"[{state}] {status.name} ({status.mode or 'n/a'}) {reach}"]
    if status.url:
        parts.append(f"url={status.url}")
    if status.python:
        parts.append(f"python={status.python}")
    if status.message:
        parts.append(f"- {status.message}")
    if status.dependencies:
        dep_str = ", ".join(
            f"{dep}: {'ok' if ok else 'missing'}"
            for dep, ok in status.dependencies.items()
        )
        parts.append(f"deps=[{dep_str}]")
    return " ".join(parts)
