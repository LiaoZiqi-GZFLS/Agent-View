from unittest.mock import patch, MagicMock

from agent_controller.memory.runner import run_task
from agent_controller.memory.store import MemoryStore


class _Agent:
    def __init__(self, result=None, exc=None):
        self.result = result
        self.exc = exc
        self.calls = 0

    def run(self, task):
        self.calls += 1
        if self.exc:
            raise self.exc
        return self.result


def _patch_settings(tmp_path, enabled=True):
    st = patch("agent_controller.memory.runner.settings").start()
    st.memory_enabled = enabled
    st.memory_path = str(tmp_path / "m.json")
    return st


def test_success_persists_one_trajectory(tmp_path):
    st = _patch_settings(tmp_path)
    try:
        with patch("agent_controller.memory.runner.get_active_window",
                   return_value=MagicMock(title="App")):
            agent = _Agent(result="done")
            out = run_task(agent, "do it")
        assert out == "done"
        loaded = MemoryStore(st.memory_path).load()
        assert len(loaded) == 1
        assert loaded[0].task == "do it"
        assert loaded[0].app == "App"
    finally:
        patch.stopall()


def test_failure_does_not_persist(tmp_path):
    st = _patch_settings(tmp_path)
    try:
        with patch("agent_controller.memory.runner.get_active_window",
                   return_value=MagicMock(title="App")):
            agent = _Agent(exc=RuntimeError("boom"))
            try:
                run_task(agent, "do it")
            except RuntimeError:
                pass
        assert MemoryStore(st.memory_path).load() == []
    finally:
        patch.stopall()


def test_disabled_bypasses_recording(tmp_path):
    st = _patch_settings(tmp_path, enabled=False)
    try:
        agent = _Agent(result="done")
        out = run_task(agent, "do it")
        assert out == "done"
        assert agent.calls == 1
        from pathlib import Path
        assert not Path(st.memory_path).exists()
    finally:
        patch.stopall()


def test_recorder_cleared_after_run(tmp_path):
    _patch_settings(tmp_path)
    try:
        with patch("agent_controller.memory.runner.get_active_window",
                   return_value=MagicMock(title="App")):
            run_task(_Agent(result="ok"), "t")
        from agent_controller.memory.recorder import get_current_recorder
        assert get_current_recorder() is None
    finally:
        patch.stopall()
