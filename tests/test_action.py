from agent_controller.action.executor import ActionExecutor
from agent_controller.action.retry import with_retry
from agent_controller.action.scaling import CoordinateScaler
from unittest.mock import patch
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
