"""#6: simple-task planning gate — _is_simple_task heuristic + run_task routing."""
from unittest.mock import patch, MagicMock

import pytest

from agent_controller.memory import runner
from agent_controller.memory.runner import run_task, _is_simple_task


# ---- _is_simple_task unit tests -------------------------------------------

@pytest.mark.parametrize("task", [
    "打开计算器",
    "open calculator",
    "click the OK button",
    "截图",
])
def test_simple_single_clause_is_simple(task):
    assert _is_simple_task(task) is True


def test_empty_or_blank_is_simple(task=""):
    assert _is_simple_task("") is True
    assert _is_simple_task("   ") is True
    assert _is_simple_task(None) is True


@pytest.mark.parametrize("task", [
    "打开计算器，然后计算 1+1",
    "先打开记事本，接着输入文字",
    "open notepad then type hello",
    "do A; do B",
    "step 1 -> step 2",
    "依次点击三个按钮",
])
def test_sequencing_markers_make_not_simple(task):
    assert _is_simple_task(task) is False


def test_long_task_is_not_simple():
    assert _is_simple_task("a" * 61) is False


def test_two_or_more_commas_is_not_simple():
    assert _is_simple_task("打开,输入,保存") is False
    assert _is_simple_task("open, type, save") is False


# ---- run_task routing -----------------------------------------------------

class _Agent:
    def __init__(self, result="flat"):
        self._result = result
        self.calls = 0

    def run(self, task, reset=True):
        self.calls += 1
        return self._result


def _patch(tmp_path, *, skip_simple):
    st = patch("agent_controller.memory.runner.settings").start()
    st.memory_enabled = False
    st.recovery_enabled = False
    st.planning_enabled = True
    st.planning_skip_simple = skip_simple
    st.reflection_min_steps = 0
    return st


def test_simple_task_skips_orchestrator_when_gate_on(tmp_path):
    _patch(tmp_path, skip_simple=True)
    try:
        with patch("agent_controller.memory.runner.Orchestrator") as MockOrch:
            agent = _Agent(result="flat")
            out = run_task(agent, "打开计算器")  # simple → flat path
        assert out == "flat"
        assert agent.calls == 1
        MockOrch.assert_not_called()
    finally:
        patch.stopall()


def test_complex_task_still_routes_to_orchestrator_when_gate_on(tmp_path):
    _patch(tmp_path, skip_simple=True)
    try:
        with patch("agent_controller.memory.runner.Orchestrator") as MockOrch:
            MockOrch.return_value.run.return_value = "planned"
            agent = _Agent()
            out = run_task(agent, "打开计算器，然后计算 1+1")  # marker → planning
        assert out == "planned"
        assert agent.calls == 0
        MockOrch.assert_called_once_with(agent)
    finally:
        patch.stopall()


def test_simple_task_still_plans_when_gate_off(tmp_path):
    _patch(tmp_path, skip_simple=False)
    try:
        with patch("agent_controller.memory.runner.Orchestrator") as MockOrch:
            MockOrch.return_value.run.return_value = "planned"
            agent = _Agent()
            out = run_task(agent, "打开计算器")  # gate off → planning even if simple
        assert out == "planned"
        MockOrch.assert_called_once_with(agent)
    finally:
        patch.stopall()


def test_explicit_planning_arg_bypasses_gate(tmp_path):
    # An explicit planning=True from the caller is never second-guessed by the gate.
    _patch(tmp_path, skip_simple=True)
    try:
        with patch("agent_controller.memory.runner.Orchestrator") as MockOrch:
            MockOrch.return_value.run.return_value = "planned"
            agent = _Agent()
            out = run_task(agent, "打开计算器", planning=True)
        assert out == "planned"
        MockOrch.assert_called_once_with(agent)
    finally:
        patch.stopall()
