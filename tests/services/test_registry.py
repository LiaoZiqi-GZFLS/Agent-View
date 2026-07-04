from unittest.mock import MagicMock, patch

import pytest

from agent_controller.services import register_builtin_services
from agent_controller.services.registry import ServiceRegistry, ServiceUnavailableError


# Ensure built-in service factories are registered for isolated test runs.
register_builtin_services()


def test_registry_disabled_service_raises():
    with patch("agent_controller.services.registry.settings") as st:
        st.services_perception_ocr_enabled = False
        reg = ServiceRegistry()
        with pytest.raises(ServiceUnavailableError):
            reg.get_client("perception_ocr")


def test_registry_http_requires_url():
    with patch("agent_controller.services.registry.settings") as st:
        st.services_perception_ocr_enabled = True
        st.services_perception_ocr_mode = "http"
        st.services_perception_ocr_url = ""
        st.services_perception_ocr_timeout = 30
        reg = ServiceRegistry()
        with pytest.raises(ServiceUnavailableError):
            reg.get_client("perception_ocr")


def test_registry_mcp_requires_running_client():
    mcp = MagicMock()
    mcp.get_client.return_value = None
    with patch("agent_controller.services.registry.settings") as st:
        st.services_perception_ocr_enabled = True
        st.services_perception_ocr_mode = "mcp"
        reg = ServiceRegistry(mcp_manager=mcp)
        with pytest.raises(ServiceUnavailableError):
            reg.get_client("perception_ocr")


def test_registry_caches_client():
    fake_mcp_client = MagicMock()
    fake_mcp_client.call_tool_sync.return_value = {
        "content": [
            {
                "type": "text",
                "text": '[{"text": "x", "bbox": [0, 0, 1, 1], "confidence": 1.0}]',
            }
        ]
    }
    mcp = MagicMock()
    mcp.get_client.return_value = fake_mcp_client
    with patch("agent_controller.services.registry.settings") as st:
        st.services_perception_ocr_enabled = True
        st.services_perception_ocr_mode = "mcp"
        reg = ServiceRegistry(mcp_manager=mcp)
        c1 = reg.get_client("perception_ocr")
        c2 = reg.get_client("perception_ocr")
    assert c1 is c2
    mcp.get_client.assert_called_once_with("perception_ocr")
