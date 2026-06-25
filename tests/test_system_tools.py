def test_system_tools_enabled_defaults_true():
    from agent_controller.config import settings
    assert settings.system_tools_enabled is True
