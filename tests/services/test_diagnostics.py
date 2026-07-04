from unittest.mock import MagicMock, patch

import pytest

from agent_controller.services import register_builtin_services
from agent_controller.services.diagnostics import (
    ServiceStatus,
    _check_dependencies,
    _check_http_service,
    diagnose_all_services,
    diagnose_service,
    format_status,
)
from agent_controller.services.registry import ServiceRegistry


# Ensure built-in service factories are registered for isolated test runs.
register_builtin_services()


def _ocr_health_checker(registry, name):
    """Return the registered perception_ocr health checker."""
    checker = ServiceRegistry.get_health_checker(name)
    assert checker is not None
    return checker(registry, name)


def test_check_mcp_service_healthy():
    mcp_client = MagicMock()
    mcp_client.call_tool_sync.return_value = {
        "content": [{"type": "text", "text": '{"status": "ok"}'}]
    }
    manager = MagicMock()
    manager.get_client.return_value = mcp_client
    registry = ServiceRegistry(mcp_manager=manager)
    reachable, message = _ocr_health_checker(registry, "perception_ocr")
    assert reachable is True
    assert "healthy" in message


def test_check_mcp_service_not_running():
    manager = MagicMock()
    manager.get_client.return_value = None
    registry = ServiceRegistry(mcp_manager=manager)
    reachable, message = _ocr_health_checker(registry, "perception_ocr")
    assert reachable is False
    assert "not connected" in message


def test_check_http_service_healthy():
    fake_response = MagicMock()
    fake_response.status_code = 200
    fake_response.raise_for_status = MagicMock()
    with patch(
        "agent_controller.services.diagnostics.httpx.get",
        return_value=fake_response,
    ):
        reachable, message = _check_http_service("http://localhost:8001", 5)
    assert reachable is True
    assert "200" in message


def test_check_http_service_unreachable():
    with patch(
        "agent_controller.services.diagnostics.httpx.get",
        side_effect=Exception("connection refused"),
    ):
        reachable, message = _check_http_service("http://localhost:8001", 5)
    assert reachable is False
    assert "unreachable" in message


def test_check_dependencies_reports_import_status():
    deps = _check_dependencies(["os", "nonexistent_module_xyz"])
    assert deps["os"] is True
    assert deps["nonexistent_module_xyz"] is False


def test_diagnose_service_disabled():
    with patch("agent_controller.services.diagnostics.settings") as st:
        st.services_perception_ocr_enabled = False
        st.services_perception_ocr_mode = "mcp"
        st.services_perception_ocr_url = ""
        st.services_perception_ocr_python = ""
        status = diagnose_service("perception_ocr")
    assert status.enabled is False
    assert status.message == "disabled"
    assert status.reachable is None


def test_diagnose_service_mcp_unhealthy():
    manager = MagicMock()
    manager.get_client.return_value = None
    registry = ServiceRegistry(mcp_manager=manager)
    with patch("agent_controller.services.diagnostics.settings") as st:
        st.services_perception_ocr_enabled = True
        st.services_perception_ocr_mode = "mcp"
        st.services_perception_ocr_url = ""
        st.services_perception_ocr_python = ""
        status = diagnose_service("perception_ocr", registry)
    assert status.enabled is True
    assert status.reachable is False


def test_diagnose_all_services_returns_registered_services():
    statuses = diagnose_all_services()
    assert [s.name for s in statuses] == ["perception_ocr", "perception_detect", "vision"]


def test_format_status_disabled():
    status = ServiceStatus(name="perception_ocr", enabled=False)
    text = format_status(status)
    assert "off" in text
    assert "perception_ocr" in text


def test_format_status_reachable():
    status = ServiceStatus(
        name="perception_ocr",
        enabled=True,
        mode="mcp",
        reachable=True,
        message="healthy",
    )
    text = format_status(status)
    assert "ON" in text
    assert "reachable" in text
    assert "healthy" in text
