def test_input_tools_enabled_defaults_true():
    from agent_controller.config import settings
    assert settings.input_tools_enabled is True
