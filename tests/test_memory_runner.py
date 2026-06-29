from unittest.mock import patch, MagicMock

from agent_controller.memory.runner import run_task
from agent_controller.memory.store import MemoryStore
from agent_controller.memory.experience import ExperienceStore
from agent_controller.memory.models import TrajectoryStep, AntiPattern


class _Agent:
    def __init__(self, result=None, exc=None, record_step=True):
        self.result = result
        self.exc = exc
        self.record_step = record_step
        self.calls = 0

    def run(self, task, reset=True):
        self.calls += 1
        if self.record_step:
            from agent_controller.memory.recorder import get_current_recorder
            from agent_controller.memory.models import TrajectoryStep
            rec = get_current_recorder()
            if rec is not None:
                rec.add_step(TrajectoryStep(tool="click", target="btn_1"))
        if self.exc:
            raise self.exc
        return self.result


def _patch_settings(tmp_path, enabled=True, recovery=False, planning=False):
    st = patch("agent_controller.memory.runner.settings").start()
    st.memory_enabled = enabled
    st.memory_path = str(tmp_path / "m.json")
    st.experience_store_path = str(tmp_path / "skills.json")
    st.anti_patterns_path = str(tmp_path / "anti.json")
    st.reflection_enabled = False
    st.reflection_model = ""
    st.reflection_min_steps = 0
    st.experience_auto_extract = False
    st.experience_skill_extract_threshold = 3
    st.recovery_enabled = recovery
    st.recovery_stuck_threshold = 2
    st.planning_enabled = planning  # keep memory/recovery tests on the flat path
    st.planning_skip_simple = False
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


def test_empty_failed_trajectory_not_persisted(tmp_path):
    # Phase 3 persists failed runs with steps; empty trajectories still skip.
    st = _patch_settings(tmp_path)
    try:
        with patch("agent_controller.memory.runner.get_active_window",
                   return_value=MagicMock(title="App")):
            agent = _Agent(exc=RuntimeError("boom"), record_step=False)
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


def test_empty_trajectory_not_persisted(tmp_path):
    st = _patch_settings(tmp_path)
    try:
        with patch("agent_controller.memory.runner.get_active_window",
                   return_value=MagicMock(title="App")):
            agent = _Agent(result="done", record_step=False)  # records nothing
            out = run_task(agent, "noop task")
        assert out == "done"
        assert MemoryStore(st.memory_path).load() == []  # empty path not stored
    finally:
        patch.stopall()


def test_recovery_only_enters_wrapper_and_sets_stack(tmp_path):
    # memory off, recovery on: must still wrap the run and expose a stack.
    _patch_settings(tmp_path, enabled=False, recovery=True)
    seen = {}
    try:
        class _A:
            def run(self, task, reset=True):
                from agent_controller.recovery.stack import get_current_stack
                seen["stack"] = get_current_stack()
                return "ok"
        out = run_task(_A(), "t")
        assert out == "ok"
        assert seen["stack"] is not None
    finally:
        patch.stopall()


def test_stack_cleared_after_run(tmp_path):
    _patch_settings(tmp_path, enabled=False, recovery=True)
    try:
        class _A:
            def run(self, task, reset=True):
                return "ok"
        run_task(_A(), "t")
        from agent_controller.recovery.stack import get_current_stack
        assert get_current_stack() is None
    finally:
        patch.stopall()


def test_both_disabled_bypasses(tmp_path):
    _patch_settings(tmp_path, enabled=False, recovery=False)
    try:
        agent = _Agent(result="done")
        out = run_task(agent, "do it")
        assert out == "done"
        assert agent.calls == 1
        from agent_controller.recovery.stack import get_current_stack
        assert get_current_stack() is None
        from agent_controller.memory.recorder import get_current_recorder
        assert get_current_recorder() is None
    finally:
        patch.stopall()


def test_both_enabled_sets_stack_and_persists(tmp_path):
    st = _patch_settings(tmp_path, enabled=True, recovery=True)
    seen = {}
    try:
        with patch("agent_controller.memory.runner.get_active_window",
                   return_value=MagicMock(title="App")):
            class _A:
                def run(self, task, reset=True):
                    from agent_controller.recovery.stack import get_current_stack
                    from agent_controller.memory.recorder import get_current_recorder
                    from agent_controller.memory.models import TrajectoryStep
                    seen["stack"] = get_current_stack()
                    get_current_recorder().add_step(TrajectoryStep(tool="click", target="btn_1"))
                    return "done"
            out = run_task(_A(), "do it")
        assert out == "done"
        assert seen["stack"] is not None              # recovery stack was set
        loaded = ExperienceStore(st.memory_path, st.experience_store_path, st.anti_patterns_path).load_trajectories()
        assert len(loaded) == 1
        assert loaded[0].task == "do it"
    finally:
        patch.stopall()


def test_failure_persists_with_reflection(tmp_path):
    st = _patch_settings(tmp_path)
    st.reflection_enabled = True
    st.experience_auto_extract = False
    try:
        with patch("agent_controller.memory.runner.get_active_window",
                   return_value=MagicMock(title="App")), \
             patch("agent_controller.memory.runner.ReflectionEngine") as MockEngine:
            MockEngine.return_value.reflect.return_value = ("权限不足", ["permission"], None)
            agent = _Agent(exc=RuntimeError("权限不足"))
            try:
                run_task(agent, "do it")
            except RuntimeError:
                pass
        loaded = ExperienceStore(st.memory_path, st.experience_store_path, st.anti_patterns_path).load_trajectories()
        assert len(loaded) == 1
        assert loaded[0].success is False
        assert loaded[0].reflection == "权限不足"
        assert loaded[0].tags == ["permission"]
    finally:
        patch.stopall()


def test_reflection_disabled_skips_reflection(tmp_path):
    st = _patch_settings(tmp_path)
    st.reflection_enabled = False
    st.experience_auto_extract = False
    try:
        with patch("agent_controller.memory.runner.get_active_window",
                   return_value=MagicMock(title="App")), \
             patch("agent_controller.memory.runner.ReflectionEngine") as MockEngine:
            agent = _Agent(result="done")
            run_task(agent, "do it")
        MockEngine.assert_not_called()
    finally:
        patch.stopall()


def test_auto_extract_runs_after_success(tmp_path):
    st = _patch_settings(tmp_path)
    st.reflection_enabled = False
    st.experience_auto_extract = True
    st.experience_skill_extract_threshold = 1
    try:
        with patch("agent_controller.memory.runner.get_active_window",
                   return_value=MagicMock(title="App")), \
             patch("agent_controller.memory.runner.ExperienceSkillExtractor") as MockExtractor:
            MockExtractor.return_value.extract.return_value = ([], [])
            run_task(_Agent(result="done"), "do it")
        MockExtractor.assert_called_once()
    finally:
        patch.stopall()


class _MultiStepAgent:
    """Agent that records ``n_steps`` trajectory steps before returning."""

    def __init__(self, n_steps, result="done"):
        self.n_steps = n_steps
        self.result = result

    def run(self, task, reset=True):
        from agent_controller.memory.recorder import get_current_recorder
        from agent_controller.memory.models import TrajectoryStep
        rec = get_current_recorder()
        if rec is not None:
            for _ in range(self.n_steps):
                rec.add_step(TrajectoryStep(tool="click", target="btn_1"))
        return self.result


def test_reflection_skipped_for_short_successful_task(tmp_path):
    # #5: a successful run shorter than reflection_min_steps must not reflect.
    st = _patch_settings(tmp_path)
    st.reflection_enabled = True
    st.reflection_min_steps = 5
    st.experience_auto_extract = False
    try:
        with patch("agent_controller.memory.runner.get_active_window",
                   return_value=MagicMock(title="App")), \
             patch("agent_controller.memory.runner.ReflectionEngine") as MockEngine:
            run_task(_MultiStepAgent(n_steps=2, result="done"), "do it")
        MockEngine.assert_not_called()
    finally:
        patch.stopall()


def test_reflection_runs_for_long_successful_task(tmp_path):
    # #5: a successful run with steps >= reflection_min_steps still reflects.
    st = _patch_settings(tmp_path)
    st.reflection_enabled = True
    st.reflection_min_steps = 3
    st.experience_auto_extract = False
    try:
        with patch("agent_controller.memory.runner.get_active_window",
                   return_value=MagicMock(title="App")), \
             patch("agent_controller.memory.runner.ReflectionEngine") as MockEngine:
            MockEngine.return_value.reflect.return_value = ("经验", ["t"], None)
            run_task(_MultiStepAgent(n_steps=4, result="done"), "do it")
        MockEngine.return_value.reflect.assert_called_once()
    finally:
        patch.stopall()


def test_reflection_runs_on_failure_regardless_of_step_count(tmp_path):
    # #5: failures always reflect (we want the anti-pattern) even if short.
    st = _patch_settings(tmp_path)
    st.reflection_enabled = True
    st.reflection_min_steps = 99
    st.experience_auto_extract = False
    try:
        with patch("agent_controller.memory.runner.get_active_window",
                   return_value=MagicMock(title="App")), \
             patch("agent_controller.memory.runner.ReflectionEngine") as MockEngine:
            MockEngine.return_value.reflect.return_value = ("失败教训", ["x"], None)
            agent = _Agent(exc=RuntimeError("boom"))
            try:
                run_task(agent, "do it")
            except RuntimeError:
                pass
        MockEngine.return_value.reflect.assert_called_once()
    finally:
        patch.stopall()


def test_failed_run_extracts_anti_pattern(tmp_path):
    st = _patch_settings(tmp_path)
    st.reflection_enabled = True
    st.experience_auto_extract = False
    try:
        with patch("agent_controller.memory.runner.get_active_window",
                   return_value=MagicMock(title="App")), \
             patch("agent_controller.memory.runner.ReflectionEngine") as MockEngine:
            MockEngine.return_value.reflect.return_value = ("权限不足导致失败", ["permission"], AntiPattern(
                symptom="权限不足",
                cause="权限不足导致失败",
                workaround="以管理员运行",
                tags=["permission"],
                source_task="do it",
                created_at="2026-06-25T10:00:00",
            ))
            agent = _Agent(exc=RuntimeError("权限不足"))
            try:
                run_task(agent, "do it")
            except RuntimeError:
                pass
        store = ExperienceStore(st.memory_path, st.experience_store_path, st.anti_patterns_path)
        antis = store.load_anti_patterns()
        assert len(antis) == 1
        assert antis[0].tags == ["permission"]
        assert antis[0].workaround == "以管理员运行"
    finally:
        patch.stopall()
