from unittest.mock import patch, MagicMock

from agent_controller.memory.runner import run_task
from agent_controller.memory.store import MemoryStore


class _Agent:
    def __init__(self, result="flat"):
        self._result = result
        self.calls = 0

    def run(self, task, reset=False):
        self.calls += 1
        return self._result


def _patch_runner_settings(tmp_path, planning, memory=False):
    st = patch("agent_controller.memory.runner.settings").start()
    st.memory_enabled = memory
    st.memory_path = str(tmp_path / "m.json")
    st.recovery_enabled = False
    st.recovery_stuck_threshold = 2
    st.planning_enabled = planning
    st.planning_skip_simple = False   # these tests assert the orchestrator path
    st.reflection_min_steps = 0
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


def test_planning_on_with_memory_records_trajectory(tmp_path):
    # Planning + memory both on: the runner must bracket the recorder around the
    # Orchestrator call so Worker actions still land in a persisted trajectory.
    st = _patch_runner_settings(tmp_path, planning=True, memory=True)
    try:
        def _orch_run(task):
            # Simulate a Worker action tool pushing a step mid-orchestration.
            from agent_controller.memory.recorder import get_current_recorder
            from agent_controller.memory.models import TrajectoryStep
            get_current_recorder().add_step(TrajectoryStep(tool="click", target="btn_1"))
            return "planned"

        with patch("agent_controller.memory.runner.get_active_window",
                   return_value=MagicMock(title="App")), \
             patch("agent_controller.memory.runner.Orchestrator") as MockOrch:
            MockOrch.return_value.run.side_effect = _orch_run
            out = run_task(_Agent(), "do it")
        assert out == "planned"
        loaded = MemoryStore(st.memory_path).load()
        assert len(loaded) == 1
        assert loaded[0].task == "do it"
    finally:
        patch.stopall()


def test_planning_failure_records_trajectory_as_failed(tmp_path):
    # A swallowed planning failure (Orchestrator.succeeded is False) must persist
    # the trajectory with success=False so the experience/skill layers don't learn
    # from a failed run — even though Orchestrator.run returned a normal string.
    st = _patch_runner_settings(tmp_path, planning=True, memory=True)
    st.reflection_enabled = False
    st.experience_auto_extract = False
    try:
        def _orch_run(task):
            from agent_controller.memory.recorder import get_current_recorder
            from agent_controller.memory.models import TrajectoryStep
            get_current_recorder().add_step(TrajectoryStep(tool="click", target="btn_1"))
            return "任务结束（max failures reached）"

        with patch("agent_controller.memory.runner.get_active_window",
                   return_value=MagicMock(title="App")), \
             patch("agent_controller.memory.runner.Orchestrator") as MockOrch:
            inst = MockOrch.return_value
            inst.run.side_effect = _orch_run
            inst.succeeded = False  # structured failure signal
            out = run_task(_Agent(), "do it")
        assert "max failures" in out
        loaded = MemoryStore(st.memory_path).load()
        assert len(loaded) == 1
        assert loaded[0].success is False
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
