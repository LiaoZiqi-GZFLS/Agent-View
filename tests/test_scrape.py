def test_batch5_tool_settings_defaults():
    from agent_controller.config import settings
    assert settings.filesystem_tool_enabled is True
    assert settings.scrape_tool_enabled is True
    assert settings.powershell_tool_enabled is False
