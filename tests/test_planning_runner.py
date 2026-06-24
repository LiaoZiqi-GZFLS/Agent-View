from unittest.mock import patch

from agent_controller.memory.runner import run_task


class _Agent:
    def __init__(self, result="flat"):
        self._result = result
        self.calls = 0

    def run(self, task, reset=False):
        self.calls += 1
        return self._result


def _patch_runner_settings(tmp_path, planning):
    st = patch("agent_controller.memory.runner.settings").start()
    st.memory_enabled = False
    st.memory_path = str(tmp_path / "m.json")
    st.recovery_enabled = False
    st.recovery_stuck_threshold = 2
    st.planning_enabled = planning
    return st


def test_planning_on_routes_through_orchestrator(tmp_path):
    _patch_runner_settings(tmp_path, planning=True)
    try:
        with patch("agent_controller.memory.runner.Orchestrator") as MockOrch:
            MockOrch.return_value.run.return_value = "planned"
            agent = _Agent()
            out = run_task(agent, "do it")
            assert out == "planned"
            MockOrch.assert_called_once_with(agent)
            assert agent.calls == 0  # orchestrator handled it, no direct flat run
    finally:
        patch.stopall()


def test_planning_off_uses_flat_run(tmp_path):
    _patch_runner_settings(tmp_path, planning=False)
    try:
        agent = _Agent(result="flat")
        out = run_task(agent, "do it")
        assert out == "flat"
        assert agent.calls == 1
    finally:
        patch.stopall()


def test_all_disabled_bypasses_to_flat_run(tmp_path):
    # memory off + recovery off + planning off → early flat path
    _patch_runner_settings(tmp_path, planning=False)
    try:
        agent = _Agent(result="flat")
        out = run_task(agent, "do it")
        assert out == "flat"
        assert agent.calls == 1
    finally:
        patch.stopall()
