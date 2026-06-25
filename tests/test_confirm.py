from agent_controller.config import settings


def test_dangerous_tools_confirm_defaults_true():
    assert settings.dangerous_tools_confirm is True
