def test_window_tools_enabled_defaults_true():
    from agent_controller.config import settings
    assert settings.window_tools_enabled is True
