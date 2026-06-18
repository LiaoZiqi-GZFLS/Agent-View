from agent_controller.agent.tools import (
    ScreenshotTool,
    ClickTool,
    TypeTool,
    PressTool,
    LaunchAppTool,
)


def test_screenshot_tool_name():
    assert ScreenshotTool().name == "screenshot"


def test_click_tool_name():
    assert ClickTool().name == "click"


def test_type_tool_name():
    assert TypeTool().name == "type"


def test_press_tool_name():
    assert PressTool().name == "press"


def test_launch_app_tool_name():
    assert LaunchAppTool().name == "launch_app"
