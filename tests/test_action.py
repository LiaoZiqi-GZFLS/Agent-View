from agent_controller.action.executor import ActionExecutor


def test_executor_can_be_initialized():
    executor = ActionExecutor()
    assert executor is not None


def test_click_moves_mouse_without_crash():
    executor = ActionExecutor()
    executor.move_to(100, 100)
