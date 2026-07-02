from agent_controller.recovery.models import Checkpoint
from agent_controller.agent.tools import (
    ScreenshotTool,
    ClickTool,
    TypeTool,
    PressTool,
    DragTool,
    ScrollTool,
    LongPressTool,
    LaunchAppTool,
    RecallTool,
    CheckpointTool,
    RestoreTool,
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
from agent_controller.recovery.stack import (
    CheckpointStack, set_current_stack, get_current_stack, clear_current_stack,
)


def test_screenshot_tool_name():
    assert ScreenshotTool().name == "screenshot"


def test_screenshot_tool_input_schema_has_scope():
    inputs = ScreenshotTool().inputs
    assert "scope" in inputs
    assert inputs["scope"]["default"] == "screen"
    assert inputs["scope"].get("nullable") is True


def test_screenshot_tool_scope_default_forwards_screen():
    with patch("agent_controller.perception.perceive_screen", return_value="ok") as mock:
        result = ScreenshotTool().forward()
    mock.assert_called_once_with(scope="screen", hide_self=True)
    assert result == "ok"


def test_screenshot_tool_scope_window_forwards():
    with patch("agent_controller.perception.perceive_screen", return_value="ok") as mock:
        result = ScreenshotTool().forward("window")
    mock.assert_called_once_with(scope="window", hide_self=True)
    assert result == "ok"


def test_screenshot_tool_scope_junk_defaults_to_screen():
    with patch("agent_controller.perception.perceive_screen", return_value="ok") as mock:
        result = ScreenshotTool().forward("garbage")
    mock.assert_called_once_with(scope="screen", hide_self=True)
    assert result == "ok"


def test_screenshot_tool_hide_self_default_true():
    with patch("agent_controller.perception.perceive_screen", return_value="ok") as mock:
        result = ScreenshotTool().forward()
    mock.assert_called_once_with(scope="screen", hide_self=True)
    assert result == "ok"


def test_screenshot_tool_hide_self_false():
    with patch("agent_controller.perception.perceive_screen", return_value="ok") as mock:
        result = ScreenshotTool().forward(hide_self=False)
    mock.assert_called_once_with(scope="screen", hide_self=False)
    assert result == "ok"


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
    # No recorder set -> forward must not raise and must not record anywhere.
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


def test_recall_tool_name():
    assert RecallTool().name == "recall"


def test_recall_disabled_returns_notice():
    tool = RecallTool()
    with patch("agent_controller.agent.tools.settings") as st:
        st.memory_enabled = False
        out = tool.forward("任何任务")
    assert "未启用" in out


def test_recall_empty_store_returns_notice(tmp_path):
    tool = RecallTool()
    with patch("agent_controller.agent.tools.settings") as st:
        st.memory_enabled = True
        st.memory_path = str(tmp_path / "empty.json")
        st.experience_store_path = str(tmp_path / "skills.json")
        st.anti_patterns_path = str(tmp_path / "anti.json")
        st.memory_recall_limit = 5
        st.memory_recall_strategy = "similarity"
        out = tool.forward("任何任务")
    assert "暂无历史记忆" in out


def test_recall_returns_markup_for_stored(tmp_path):
    from agent_controller.memory.models import Trajectory, TrajectoryStep
    from agent_controller.memory.store import MemoryStore
    p = str(tmp_path / "m.json")
    MemoryStore(p).add(Trajectory(
        task="open calc", app="Calculator",
        steps=[TrajectoryStep(tool="click", target="btn_1", outcome="changed")],
        created_at="2026-06-21T10:00:00"))
    tool = RecallTool()
    with patch("agent_controller.agent.tools.settings") as st:
        st.memory_enabled = True
        st.memory_path = p
        st.experience_store_path = str(tmp_path / "skills.json")
        st.anti_patterns_path = str(tmp_path / "anti.json")
        st.memory_recall_limit = 5
        st.memory_recall_strategy = "similarity"
        out = tool.forward("open calc")
    assert "open calc" in out
    assert "btn_1" in out


def test_recall_exception_returns_notice():
    tool = RecallTool()
    with patch("agent_controller.agent.tools.settings") as st, \
         patch("agent_controller.agent.tools.ExperienceStore", side_effect=RuntimeError("boom")):
        st.memory_enabled = True
        st.memory_path = "ignored.json"
        st.experience_store_path = "skills.json"
        st.anti_patterns_path = "anti.json"
        st.memory_recall_limit = 5
        st.memory_recall_strategy = "similarity"
        out = tool.forward("任何任务")
    assert "暂无历史记忆" in out


def test_checkpoint_and_restore_tool_names():
    assert CheckpointTool().name == "checkpoint"
    assert RestoreTool().name == "restore"


def test_checkpoint_pushes_when_stack_active():
    set_current_stack(CheckpointStack())
    try:
        with patch("agent_controller.agent.tools.perceive_screen",
                   return_value="[btn_1] button"):
            out = CheckpointTool().forward("阶段A")
        stack = get_current_stack()
        assert len(stack.entries) == 1
        assert stack.entries[0].label == "阶段A"
        assert stack.entries[0].markup == "[btn_1] button"
        assert "阶段A" in out
    finally:
        clear_current_stack()


def test_checkpoint_no_stack_is_notice():
    out = CheckpointTool().forward("阶段A")  # no stack set
    assert "未启用" in out or "无活动会话" in out


def test_restore_empty_stack_returns_notice():
    set_current_stack(CheckpointStack())
    try:
        out = RestoreTool().forward("")
    finally:
        clear_current_stack()
    assert "暂无安全点" in out


def test_restore_returns_compare_text_for_latest():
    stack = CheckpointStack()
    set_current_stack(stack)
    try:
        with patch("agent_controller.agent.tools.perceive_screen",
                   return_value="OLD-MARKUP"):
            CheckpointTool().forward("阶段A")
        with patch("agent_controller.agent.tools.perceive_screen",
                   return_value="NEW-MARKUP"):
            out = RestoreTool().forward("")
    finally:
        clear_current_stack()
    assert "阶段A" in out
    assert "OLD-MARKUP" in out
    assert "NEW-MARKUP" in out


def test_restore_unknown_label_returns_notice():
    stack = CheckpointStack()
    set_current_stack(stack)
    try:
        with patch("agent_controller.agent.tools.perceive_screen",
                   return_value="m"):
            CheckpointTool().forward("阶段A")
            out = RestoreTool().forward("不存在")
    finally:
        clear_current_stack()
    assert "未找到安全点" in out


def test_checkpoint_screenshot_failure_returns_notice_and_no_push():
    stack = CheckpointStack()
    set_current_stack(stack)
    try:
        with patch("agent_controller.agent.tools.perceive_screen",
                   side_effect=RuntimeError("boom")):
            out = CheckpointTool().forward("阶段A")
    finally:
        clear_current_stack()
    assert "截图失败" in out
    assert stack.entries == []


def test_restore_current_screenshot_failure_degrades():
    stack = CheckpointStack()
    set_current_stack(stack)
    try:
        with patch("agent_controller.agent.tools.perceive_screen",
                   return_value="OLD-MARKUP"):
            CheckpointTool().forward("阶段A")
        with patch("agent_controller.agent.tools.perceive_screen",
                   side_effect=RuntimeError("boom")):
            out = RestoreTool().forward("")
    finally:
        clear_current_stack()
    assert "OLD-MARKUP" in out
    assert "当前截图失败" in out


def test_click_appends_stuck_suggestion_at_threshold():
    stack = CheckpointStack(stuck_threshold=1)  # first unchanged trips it
    stack.push(Checkpoint(label="阶段A", markup="m", step_index=0,
                          created_at="2026-06-22T10:00:00"))
    set_current_stack(stack)
    tool = ClickTool()
    try:
        with patch.object(tool, "executor"), \
             patch("agent_controller.agent.tools.get_screen_representation", _fake_rep), \
             patch("agent_controller.agent.tools._capture_screen",
                   side_effect=[Image.new("RGB", (40, 40), "white"),
                                Image.new("RGB", (40, 40), "white")]), \
             patch("agent_controller.agent.tools.settings") as st:
            st.verify_actions = True   # unchanged (white==white) -> outcome "unchanged"
            result = tool.forward("btn_1")
    finally:
        clear_current_stack()
    assert "restore('阶段A')" in result


def test_click_no_suggestion_without_stack():
    tool = ClickTool()
    with patch.object(tool, "executor"), \
         patch("agent_controller.agent.tools.get_screen_representation", _fake_rep), \
         patch("agent_controller.agent.tools._capture_screen",
               side_effect=[Image.new("RGB", (40, 40), "white"),
                            Image.new("RGB", (40, 40), "white")]), \
         patch("agent_controller.agent.tools.settings") as st:
        st.verify_actions = True
        result = tool.forward("btn_1")  # no stack -> _note_recovery no-ops
    assert "restore" not in result


def test_recall_tool_uses_experience_store_by_default(tmp_path):
    with patch("agent_controller.agent.tools.settings") as st:
        st.memory_enabled = True
        st.memory_path = str(tmp_path / "m.json")
        st.experience_store_path = str(tmp_path / "s.json")
        st.anti_patterns_path = str(tmp_path / "a.json")
        st.memory_recall_limit = 5
        st.memory_recall_strategy = "similarity"
        mock_result = MagicMock()
        mock_result.skills = []
        mock_result.trajectories = []
        mock_result.anti_patterns = []
        with patch("agent_controller.agent.tools.ExperienceStore") as MockStore:
            MockStore.return_value.recall.return_value = mock_result
            RecallTool().forward("打开计算器")
            MockStore.assert_called_once_with(
                memory_path=str(tmp_path / "m.json"),
                skills_path=str(tmp_path / "s.json"),
                anti_patterns_path=str(tmp_path / "a.json"),
            )
            MockStore.return_value.recall.assert_called_once_with(
                "打开计算器", limit_skills=2, limit_trajs=5, limit_anti=1,
                strategy="similarity",
            )


def test_recall_tool_uses_recent_strategy_when_configured(tmp_path):
    with patch("agent_controller.agent.tools.settings") as st:
        st.memory_enabled = True
        st.memory_path = str(tmp_path / "m.json")
        st.experience_store_path = str(tmp_path / "s.json")
        st.anti_patterns_path = str(tmp_path / "a.json")
        st.memory_recall_limit = 5
        st.memory_recall_strategy = "recent"
        from agent_controller.memory.store import MemoryStore
        from agent_controller.memory.models import Trajectory, TrajectoryStep
        store = MemoryStore(str(tmp_path / "m.json"))
        store.add(
            Trajectory(
                task="打开计算器",
                app="App",
                steps=[TrajectoryStep(tool="click", target="btn_1")],
                created_at="2026-06-21T10:00:00",
            )
        )
        result = RecallTool().forward("打开计算器")
        assert "打开计算器" in result


# --- Extended action tools: Click params, Drag, Scroll, LongPress ----------

def test_drag_scroll_longpress_tool_names():
    assert DragTool().name == "drag"
    assert ScrollTool().name == "scroll"
    assert LongPressTool().name == "long_press"


def test_click_passes_button_and_clicks_to_executor():
    tool = ClickTool()
    with patch.object(tool, "executor") as ex, \
         patch("agent_controller.agent.tools.get_screen_representation", _fake_rep), \
         patch("agent_controller.agent.tools.settings") as st:
        st.verify_actions = False
        tool.forward("btn_1", button="right", clicks=2)
    ex.click.assert_called_once_with(20, 20, button="right", clicks=2, ui_element=_fake_rep().resolve().element)


def test_click_passes_ui_element_to_executor():
    tool = ClickTool()
    with patch.object(tool, "executor") as ex, \
         patch("agent_controller.agent.tools.get_screen_representation", _fake_rep), \
         patch("agent_controller.agent.tools.settings") as st:
        st.verify_actions = False
        tool.forward("btn_1")
    call_kwargs = ex.click.call_args[1]
    assert "ui_element" in call_kwargs
    assert call_kwargs["ui_element"].type == "button"


def test_type_passes_ui_element_to_executor():
    tool = TypeTool()
    with patch.object(tool, "executor") as ex, \
         patch("agent_controller.agent.tools.get_screen_representation", _fake_rep), \
         patch("agent_controller.agent.tools.settings") as st:
        st.verify_actions = False
        tool.forward("btn_1", "hello")
    call_kwargs = ex.type_text.call_args[1]
    assert "ui_element" in call_kwargs
    assert call_kwargs["ui_element"].type == "button"


def test_drag_passes_ui_element_to_executor():
    tool = DragTool()
    with patch.object(tool, "executor") as ex, \
         patch("agent_controller.agent.tools.get_screen_representation", _fake_rep), \
         patch("agent_controller.agent.tools.settings") as st:
        st.verify_actions = False
        tool.forward("scroll_1", "100,200")
    call_kwargs = ex.drag.call_args[1]
    assert "ui_element" in call_kwargs
    assert call_kwargs["ui_element"].type == "button"


def test_scroll_passes_ui_element_to_executor():
    tool = ScrollTool()
    with patch.object(tool, "executor") as ex, \
         patch("agent_controller.agent.tools.get_screen_representation", _fake_rep), \
         patch("agent_controller.agent.tools.settings") as st:
        st.verify_actions = False
        tool.forward(-3, target="btn_1")
    call_kwargs = ex.scroll.call_args[1]
    assert "ui_element" in call_kwargs
    assert call_kwargs["ui_element"].type == "button"


def test_long_press_passes_ui_element_to_executor():
    tool = LongPressTool()
    with patch.object(tool, "executor") as ex, \
         patch("agent_controller.agent.tools.get_screen_representation", _fake_rep), \
         patch("agent_controller.agent.tools.settings") as st:
        st.verify_actions = False
        tool.forward("btn_1")
    call_kwargs = ex.long_press.call_args[1]
    assert "ui_element" in call_kwargs
    assert call_kwargs["ui_element"].type == "button"


def test_click_records_button_and_clicks():
    tool = ClickTool()
    rec = TrajectoryRecorder(task="t", app="")
    set_current_recorder(rec)
    try:
        with patch.object(tool, "executor"), \
             patch("agent_controller.agent.tools.get_screen_representation", _fake_rep), \
             patch("agent_controller.agent.tools.settings") as st:
            st.verify_actions = False
            tool.forward("btn_1", button="middle", clicks=3)
    finally:
        clear_current_recorder()
    step = rec.steps[0]
    assert step.button == "middle"
    assert step.clicks == 3


def test_drag_resolves_both_ends_and_calls_executor():
    tool = DragTool()
    with patch.object(tool, "executor") as ex, \
         patch("agent_controller.agent.tools.get_screen_representation", _fake_rep), \
         patch("agent_controller.agent.tools.settings") as st:
        st.verify_actions = False
        result = tool.forward("scroll_1", "100,200", duration=0.6, button="left")
    ex.drag.assert_called_once_with((20, 20), (20, 20), duration=0.6, button="left", ui_element=_fake_rep().resolve().element)
    assert "Dragged" in result


def test_drag_records_step_with_end_fields():
    tool = DragTool()
    rec = TrajectoryRecorder(task="t", app="")
    set_current_recorder(rec)
    try:
        with patch.object(tool, "executor"), \
             patch("agent_controller.agent.tools.get_screen_representation", _fake_rep), \
             patch("agent_controller.agent.tools.settings") as st:
            st.verify_actions = False
            tool.forward("scroll_1", "100,200", duration=0.6)
    finally:
        clear_current_recorder()
    step = rec.steps[0]
    assert step.tool == "drag"
    assert step.target == "scroll_1"
    assert step.coords == (20, 20)
    assert step.end_target == "100,200"
    assert step.end_coords == (20, 20)
    assert step.duration == 0.6


def test_drag_unresolved_start_returns_error():
    tool = DragTool()
    rep = MagicMock()
    rep.resolve.return_value = None
    with patch("agent_controller.agent.tools.get_screen_representation", lambda: rep), \
         patch("agent_controller.agent.tools.settings") as st:
        st.verify_actions = False
        out = tool.forward("nope", "1,2")
    assert "could not resolve start" in out


def test_scroll_with_target_uses_scroll():
    tool = ScrollTool()
    with patch.object(tool, "executor") as ex, \
         patch("agent_controller.agent.tools.get_screen_representation", _fake_rep), \
         patch("agent_controller.agent.tools.settings") as st:
        st.verify_actions = False
        tool.forward(-3, target="btn_1")
    ex.scroll.assert_called_once_with(20, 20, -3, ui_element=_fake_rep().resolve().element)
    ex.scroll_current.assert_not_called()


def test_scroll_without_target_uses_scroll_current():
    tool = ScrollTool()
    with patch.object(tool, "executor") as ex, \
         patch("agent_controller.agent.tools.settings") as st:
        st.verify_actions = False
        tool.forward(5)
    ex.scroll_current.assert_called_once_with(5)
    ex.scroll.assert_not_called()


def test_scroll_records_amount():
    tool = ScrollTool()
    rec = TrajectoryRecorder(task="t", app="")
    set_current_recorder(rec)
    try:
        with patch.object(tool, "executor"), \
             patch("agent_controller.agent.tools.settings") as st:
            st.verify_actions = False
            tool.forward(-2)
    finally:
        clear_current_recorder()
    step = rec.steps[0]
    assert step.tool == "scroll"
    assert step.amount == -2
    assert step.target is None


def test_long_press_calls_executor_and_records():
    tool = LongPressTool()
    rec = TrajectoryRecorder(task="t", app="")
    set_current_recorder(rec)
    try:
        with patch.object(tool, "executor") as ex, \
             patch("agent_controller.agent.tools.get_screen_representation", _fake_rep), \
             patch("agent_controller.agent.tools.settings") as st:
            st.verify_actions = False
            tool.forward("btn_1", duration=1.5, button="left")
    finally:
        clear_current_recorder()
    ex.long_press.assert_called_once_with(20, 20, duration=1.5, button="left", ui_element=_fake_rep().resolve().element)
    step = rec.steps[0]
    assert step.tool == "long_press"
    assert step.duration == 1.5


# --- Task 10: ground_target routing tests ----------------------------------

def test_click_routes_through_ground_target():
    el = UIElement(type="button", bbox=(0, 0, 10, 10), confidence=0.9, text="OK")
    rep = MagicMock()
    rep.window = None
    with patch("agent_controller.agent.tools.get_screen_representation", return_value=rep), \
         patch("agent_controller.agent.tools.ground_target", return_value=(150, 250, el)) as gt, \
         patch("agent_controller.agent.tools.settings") as st:
        st.verify_actions = False
        tool = ClickTool()
        tool.executor = MagicMock()
        out = tool.forward("蓝色提交按钮")
    gt.assert_called_once()
    assert gt.call_args.args[1] == "蓝色提交按钮"
    tool.executor.click.assert_called_once()
    # center coords from ground_target are passed straight through
    cargs = tool.executor.click.call_args
    assert cargs.args[:2] == (150, 250)
    assert cargs.kwargs.get("ui_element") is el
    assert "at (150, 250)" in out


def test_click_unresolved_returns_error():
    rep = MagicMock()
    rep.window = None
    with patch("agent_controller.agent.tools.get_screen_representation", return_value=rep), \
         patch("agent_controller.agent.tools.ground_target", return_value=None), \
         patch("agent_controller.agent.tools.settings") as st:
        st.verify_actions = False
        tool = ClickTool()
        tool.executor = MagicMock()
        out = tool.forward("nonexistent")
    assert out == "Error: could not resolve target 'nonexistent'"
    tool.executor.click.assert_not_called()


# --- Task 11: GroundTool tests ---------------------------------------------

from agent_controller.agent.tools import GroundTool


def test_ground_tool_returns_coord_string():
    rep = MagicMock()
    rep.window = None
    with patch("agent_controller.agent.tools.get_screen_representation", return_value=rep), \
         patch("agent_controller.agent.tools.ground_target", return_value=(640, 360, None)):
        out = GroundTool().forward("蓝色提交按钮")
    assert "640,360" in out
    assert 'click("640,360")' in out


def test_ground_tool_miss_message():
    rep = MagicMock()
    rep.window = None
    with patch("agent_controller.agent.tools.get_screen_representation", return_value=rep), \
         patch("agent_controller.agent.tools.ground_target", return_value=None):
        out = GroundTool().forward("不存在")
    assert "未能定位" in out
    assert "不存在" in out


def test_recall_tool_uses_experience_store_and_returns_skills_block():
    with patch("agent_controller.agent.tools.settings") as st:
        st.memory_enabled = True
        st.memory_path = "m.json"
        st.experience_store_path = "s.json"
        st.anti_patterns_path = "a.json"
        st.memory_recall_limit = 5
        mock_result = MagicMock()
        mock_result.skills = [MagicMock(name="skill", when="calc", prerequisites=["Windows"], steps=["s1"], source_tasks=["t1"])]
        mock_result.trajectories = []
        mock_result.anti_patterns = []
        with patch("agent_controller.agent.tools.ExperienceStore") as MockStore:
            MockStore.return_value.recall.return_value = mock_result
            out = RecallTool().forward("打开计算器")
    assert "可复用经验" in out
