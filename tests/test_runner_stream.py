"""run_task on_step streaming + abort + import-fallback behavior."""
import builtins

from smolagents import ActionStep, FinalAnswerStep
from smolagents.memory import Timing

from agent_controller.memory import runner
from agent_controller.repl_controls import ChatAbort


def _all_off(monkeypatch):
    monkeypatch.setattr(runner.settings, "memory_enabled", False)
    monkeypatch.setattr(runner.settings, "recovery_enabled", False)
    monkeypatch.setattr(runner.settings, "planning_enabled", False)


def _action(n):
    return ActionStep(
        step_number=n, timing=Timing(start_time=0.0), code_action=f"click('btn_{n}')"
    )


class FakeStreamAgent:
    def __init__(self, steps):
        self._steps = steps
        self.calls = []
        self.interrupted = 0

    def run(self, task, stream=False, reset=True):
        self.calls.append({"task": task, "stream": stream, "reset": reset})
        if not stream:
            return f"flat:{task}"

        def gen():
            for s in self._steps:
                yield s

        return gen()

    def interrupt(self):
        self.interrupted += 1


def test_on_step_none_uses_plain_run(monkeypatch):
    _all_off(monkeypatch)
    agent = FakeStreamAgent([])
    result = runner.run_task(agent, "t", reset=False, planning=False, on_step=None)
    assert result == "flat:t"
    assert agent.calls == [{"task": "t", "stream": False, "reset": False}]


def test_on_step_streams_and_returns_final(monkeypatch):
    _all_off(monkeypatch)
    steps = [_action(1), _action(2), FinalAnswerStep(output="done")]
    agent = FakeStreamAgent(steps)
    seen = []
    result = runner.run_task(agent, "t", planning=False, on_step=seen.append)
    assert result == "done"
    assert [s.step_number for s in seen] == [1, 2]
    assert agent.calls[0]["stream"] is True


def test_on_step_abort_interrupts_and_returns_sentinel(monkeypatch):
    _all_off(monkeypatch)
    steps = [_action(1), _action(2), FinalAnswerStep(output="done")]
    agent = FakeStreamAgent(steps)

    def boom(step):
        if step.step_number == 1:
            raise ChatAbort()

    result = runner.run_task(agent, "t", planning=False, on_step=boom)
    assert result == "⚠ 已中止当前任务"
    assert agent.interrupted == 1


def test_abort_on_main_path_with_memory_on(monkeypatch, tmp_path):
    # memory on (recovery/planning off) → exercises the main try/except ChatAbort
    monkeypatch.setattr(runner.settings, "memory_enabled", True)
    monkeypatch.setattr(runner.settings, "recovery_enabled", False)
    monkeypatch.setattr(runner.settings, "planning_enabled", False)
    monkeypatch.setattr(runner.settings, "memory_path", str(tmp_path / "m.json"))
    monkeypatch.setattr(runner.settings, "reflection_enabled", False)
    monkeypatch.setattr(runner.settings, "experience_auto_extract", False)
    agent = FakeStreamAgent([_action(1), FinalAnswerStep(output="done")])

    def boom(step):
        raise ChatAbort()

    result = runner.run_task(agent, "t", planning=False, on_step=boom)
    assert result == "⚠ 已中止当前任务"
    assert agent.interrupted == 1


def test_stream_import_failure_falls_back_to_plain(monkeypatch):
    _all_off(monkeypatch)
    agent = FakeStreamAgent([])
    real_import = builtins.__import__

    def fake_import(name, *a, **k):
        if name == "smolagents":
            raise ImportError("boom")
        return real_import(name, *a, **k)

    monkeypatch.setattr(builtins, "__import__", fake_import)
    result = runner.run_task(agent, "t", planning=False, on_step=lambda s: None)
    assert result == "flat:t"
    assert agent.calls[0]["stream"] is False
