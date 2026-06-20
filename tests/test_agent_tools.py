from agent_controller.agent.tools import (
    ScreenshotTool,
    ClickTool,
    TypeTool,
    PressTool,
    LaunchAppTool,
)
from unittest.mock import patch, MagicMock
from PIL import Image
from agent_controller.perception.detector import UIElement
from agent_controller.representation.registry import MarkedElement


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


def _fake_rep():
    rep = MagicMock()
    rep.resolve.return_value = MarkedElement(
        "btn_1", UIElement(type="button", bbox=(10, 10, 20, 20), confidence=1.0)
    )
    return rep


def test_click_appends_change_report_when_verify_on():
    tool = ClickTool()
    with patch.object(tool, "executor") as ex, \
         patch("agent_controller.agent.tools.get_screen_representation", _fake_rep), \
         patch("agent_controller.agent.tools._capture_screen",
               side_effect=[Image.new("RGB", (40, 40), "white"),
                            Image.new("RGB", (40, 40), "black")]), \
         patch("agent_controller.agent.tools.settings") as st:
        st.verify_actions = True
        result = tool.forward("btn_1")
    assert "screen changed" in result
    ex.click.assert_called_once()


def test_click_no_report_when_verify_off():
    tool = ClickTool()
    with patch.object(tool, "executor"), \
         patch("agent_controller.agent.tools.get_screen_representation", _fake_rep), \
         patch("agent_controller.agent.tools.settings") as st:
        st.verify_actions = False
        result = tool.forward("btn_1")
    assert "screen" not in result  # 无验证子句
    assert "Clicked" in result
