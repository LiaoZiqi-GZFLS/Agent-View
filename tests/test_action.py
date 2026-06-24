from agent_controller.action.executor import ActionExecutor
from agent_controller.action.retry import with_retry
from agent_controller.action.scaling import CoordinateScaler
from unittest.mock import patch, MagicMock
import pytest


def test_executor_can_be_initialized():
    executor = ActionExecutor()
    assert executor is not None


def test_click_moves_mouse_without_crash():
    executor = ActionExecutor()
    executor.move_to(100, 100)


def test_retry_succeeds_after_failures():
    call_count = 0

    @with_retry(max_retries=3, backoff=0.01)
    def flaky():
        nonlocal call_count
        call_count += 1
        if call_count < 3:
            raise RuntimeError("fail")
        return "ok"

    assert flaky() == "ok"
    assert call_count == 3


def test_retry_exhausts_and_raises():
    @with_retry(max_retries=2, backoff=0.01)
    def always_fail():
        raise RuntimeError("fail")

    try:
        always_fail()
        assert False, "should raise"
    except RuntimeError:
        pass


def test_retry_rejects_invalid_max_retries():
    with pytest.raises(ValueError):
        with_retry(max_retries=0)


def test_executor_scales_click_coordinates():
    executor = ActionExecutor(scaler=CoordinateScaler(scale=2.0))
    with patch("agent_controller.action.executor.pyautogui.click") as mock_click:
        executor.click(200, 100)
    mock_click.assert_called_once_with(x=100, y=50, button="left", clicks=1)


def test_executor_identity_scaler_no_change():
    executor = ActionExecutor(scaler=CoordinateScaler(scale=1.0))
    with patch("agent_controller.action.executor.pyautogui.moveTo") as mock_move:
        executor.move_to(300, 400)
    mock_move.assert_called_once_with(300, 400)


def test_click_passes_button_and_clicks():
    executor = ActionExecutor(scaler=CoordinateScaler(scale=1.0))
    with patch("agent_controller.action.executor.pyautogui.click") as mock_click:
        executor.click(10, 20, button="right", clicks=2)
    mock_click.assert_called_once_with(x=10, y=20, button="right", clicks=2)


def test_prefer_uia_click_invokes_pattern_and_skips_pyautogui():
    from agent_controller.perception.detector import UIElement

    executor = ActionExecutor(prefer_uia=True)
    element = UIElement(type="button", bbox=(10, 20, 20, 20), confidence=1.0, text="OK")
    mock_pattern = MagicMock()
    mock_node = MagicMock()
    mock_node.GetInvokePattern.return_value = mock_pattern
    with patch("agent_controller.action.executor._try_uia_action", return_value=True) as mock_try, \
         patch("agent_controller.action.executor.pyautogui.click") as mock_click:
        executor.click(20, 30, ui_element=element)
    mock_try.assert_called_once_with(element, "click")
    mock_click.assert_not_called()


def test_prefer_uia_click_falls_back_when_uia_fails():
    from agent_controller.perception.detector import UIElement

    executor = ActionExecutor(prefer_uia=True)
    element = UIElement(type="button", bbox=(10, 20, 20, 20), confidence=1.0, text="OK")
    with patch("agent_controller.action.executor._try_uia_action", return_value=False), \
         patch("agent_controller.action.executor.pyautogui.click") as mock_click:
        executor.click(20, 30, ui_element=element)
    mock_click.assert_called_once_with(x=20, y=30, button="left", clicks=1)


def test_prefer_uia_type_uses_value_pattern_for_input():
    from agent_controller.perception.detector import UIElement

    executor = ActionExecutor(prefer_uia=True)
    element = UIElement(type="input", bbox=(10, 20, 100, 20), confidence=1.0, text="Search")
    with patch("agent_controller.action.executor._try_uia_action", return_value=True) as mock_try, \
         patch("agent_controller.action.executor.pyautogui.typewrite") as mock_type:
        executor.type_text("hello", ui_element=element)
    mock_try.assert_called_once_with(element, "set_value", value="hello")
    mock_type.assert_not_called()


def test_prefer_uia_type_falls_back_for_non_input():
    from agent_controller.perception.detector import UIElement

    executor = ActionExecutor(prefer_uia=True)
    element = UIElement(type="button", bbox=(10, 20, 20, 20), confidence=1.0, text="OK")
    with patch("agent_controller.action.executor.pyautogui.typewrite") as mock_type:
        executor.type_text("hello", ui_element=element)
    mock_type.assert_called_once_with("hello", interval=0.01)


def test_executor_per_monitor_dpi_uses_for_point():
    with patch("agent_controller.action.scaling.CoordinateScaler.for_point") as mock_for_point:
        mock_for_point.return_value = CoordinateScaler(scale=2.0)
        executor = ActionExecutor(per_monitor_dpi=True)
        with patch("agent_controller.action.executor.pyautogui.click") as mock_click:
            executor.click(200, 100)
    mock_for_point.assert_called_once_with(200, 100)
    mock_click.assert_called_once_with(x=100, y=50, button="left", clicks=1)


def test_explicit_scaler_overrides_per_monitor_dpi():
    executor = ActionExecutor(scaler=CoordinateScaler(scale=3.0), per_monitor_dpi=True)
    with patch("agent_controller.action.scaling.CoordinateScaler.for_point") as mock_for_point, \
         patch("agent_controller.action.executor.pyautogui.click") as mock_click:
        executor.click(300, 150)
    mock_for_point.assert_not_called()
    mock_click.assert_called_once_with(x=100, y=50, button="left", clicks=1)


def test_drag_scales_endpoints_and_passes_duration_button():
    executor = ActionExecutor(scaler=CoordinateScaler(scale=2.0))
    with patch("agent_controller.action.executor.pyautogui.moveTo") as mock_move, \
         patch("agent_controller.action.executor.pyautogui.dragTo") as mock_drag:
        executor.drag((200, 100), (400, 300), duration=0.7, button="left")
    mock_move.assert_called_once_with(100, 50)
    mock_drag.assert_called_once_with(200, 150, duration=0.7, button="left")


def test_long_press_does_down_sleep_up_in_order():
    executor = ActionExecutor(scaler=CoordinateScaler(scale=1.0))
    calls = []
    with patch("agent_controller.action.executor.pyautogui.moveTo") as mock_move, \
         patch("agent_controller.action.executor.pyautogui.mouseDown",
               side_effect=lambda **k: calls.append(("down", k))), \
         patch("agent_controller.action.executor.pyautogui.mouseUp",
               side_effect=lambda **k: calls.append(("up", k))), \
         patch("agent_controller.action.executor.time.sleep",
               side_effect=lambda s: calls.append(("sleep", s))):
        executor.long_press(30, 40, duration=0.5, button="left")
    mock_move.assert_called_once_with(30, 40)
    assert [c[0] for c in calls] == ["down", "sleep", "up"]
    assert calls[0][1] == {"x": 30, "y": 40, "button": "left"}
    assert calls[1][1] == 0.5
    assert calls[2][1] == {"x": 30, "y": 40, "button": "left"}


def test_scroll_current_does_not_move_pointer():
    executor = ActionExecutor(scaler=CoordinateScaler(scale=1.0))
    with patch("agent_controller.action.executor.pyautogui.moveTo") as mock_move, \
         patch("agent_controller.action.executor.pyautogui.scroll") as mock_scroll:
        executor.scroll_current(-3)
    mock_move.assert_not_called()
    mock_scroll.assert_called_once_with(-3)
