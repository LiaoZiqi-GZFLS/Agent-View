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
from agent_controller.memory.recorder import (
    TrajectoryRecorder,
    set_current_recorder,
    clear_current_recorder,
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


def test_click_records_step_with_outcome():
    tool = ClickTool()
    rec = TrajectoryRecorder(task="t", app="")
    set_current_recorder(rec)
    try:
        with patch.object(tool, "executor"), \
             patch("agent_controller.agent.tools.get_screen_representation", _fake_rep), \
             patch("agent_controller.agent.tools._capture_screen",
                   side_effect=[Image.new("RGB", (40, 40), "white"),
                                Image.new("RGB", (40, 40), "black")]), \
             patch("agent_controller.agent.tools.settings") as st:
            st.verify_actions = True
            tool.forward("btn_1")
    finally:
        clear_current_recorder()
    assert len(rec.steps) == 1
    step = rec.steps[0]
    assert step.tool == "click"
    assert step.target == "btn_1"
    assert step.coords == (20, 20)        # bbox (10,10,20,20) center
    assert step.outcome == "changed"


def test_press_records_step_without_recorder_is_noop():
    # No recorder set → forward must not raise and must not record anywhere.
    tool = PressTool()
    with patch.object(tool, "executor"):
        result = tool.forward("enter")
    assert "Pressed" in result


def test_launch_app_records_step_when_recorder_active():
    tool = LaunchAppTool()
    rec = TrajectoryRecorder(task="t", app="")
    set_current_recorder(rec)
    try:
        with patch.object(tool, "executor"):
            tool.forward("calc")
    finally:
        clear_current_recorder()
    assert len(rec.steps) == 1
    assert rec.steps[0].tool == "launch_app"
    assert rec.steps[0].app_name == "calc"


def test_type_records_step_with_outcome():
    tool = TypeTool()
    rec = TrajectoryRecorder(task="t", app="")
    set_current_recorder(rec)
    try:
        with patch.object(tool, "executor"), \
             patch("agent_controller.agent.tools.get_screen_representation", _fake_rep), \
             patch("agent_controller.agent.tools._capture_screen",
                   side_effect=[Image.new("RGB", (40, 40), "white"),
                                Image.new("RGB", (40, 40), "black")]), \
             patch("agent_controller.agent.tools.settings") as st:
            st.verify_actions = True
            tool.forward("input_1", "hello")
    finally:
        clear_current_recorder()
    assert len(rec.steps) == 1
    step = rec.steps[0]
    assert step.tool == "type"
    assert step.target == "input_1"
    assert step.text == "hello"
    assert step.coords == (20, 20)
    assert step.outcome == "changed"


def test_click_does_not_record_step_when_action_raises():
    # If the action itself raises, the step is recorded AFTER the action,
    # so nothing should be recorded and the exception propagates.
    import pytest
    tool = ClickTool()
    rec = TrajectoryRecorder(task="t", app="")
    set_current_recorder(rec)
    try:
        with patch.object(tool, "executor") as ex, \
             patch("agent_controller.agent.tools.get_screen_representation", _fake_rep), \
             patch("agent_controller.agent.tools.settings") as st:
            st.verify_actions = False
            ex.click.side_effect = RuntimeError("boom")
            with pytest.raises(RuntimeError):
                tool.forward("btn_1")
    finally:
        clear_current_recorder()
    assert rec.steps == []
