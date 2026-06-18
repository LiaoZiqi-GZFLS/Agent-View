from agent_controller.action.executor import ActionExecutor
from agent_controller.action.retry import with_retry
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
