"""run_task keyword-only param extensions for chat mode (reset / planning)."""
from agent_controller.memory import runner


class FakeAgent:
    def __init__(self):
        self.calls = []

    def run(self, task, reset=True):
        self.calls.append((task, reset))
        return f"ran:{task}:reset={reset}"


def _all_off(monkeypatch):
    monkeypatch.setattr(runner.settings, "memory_enabled", False)
    monkeypatch.setattr(runner.settings, "recovery_enabled", False)


def test_reset_passthrough_flat_path(monkeypatch):
    _all_off(monkeypatch)
    monkeypatch.setattr(runner.settings, "planning_enabled", False)
    agent = FakeAgent()
    result = runner.run_task(agent, "t", reset=False)
    assert agent.calls == [("t", False)]
    assert result == "ran:t:reset=False"


def test_planning_false_forces_flat_even_when_settings_enable_it(monkeypatch):
    _all_off(monkeypatch)
    monkeypatch.setattr(runner.settings, "planning_enabled", True)
    called = {"orch": False}

    class FakeOrch:
        def __init__(self, agent):
            called["orch"] = True

        def run(self, task):
            return "orch"

    monkeypatch.setattr(runner, "Orchestrator", FakeOrch)
    agent = FakeAgent()
    result = runner.run_task(agent, "t", planning=False)
    assert called["orch"] is False
    assert result == "ran:t:reset=True"


def test_default_planning_still_routes_to_orchestrator(monkeypatch):
    _all_off(monkeypatch)
    monkeypatch.setattr(runner.settings, "planning_enabled", True)
    monkeypatch.setattr(runner.settings, "planning_skip_simple", False)

    class FakeOrch:
        def __init__(self, agent):
            pass

        def run(self, task):
            return "orch-ran"

    monkeypatch.setattr(runner, "Orchestrator", FakeOrch)
    agent = FakeAgent()
    result = runner.run_task(agent, "t")
    assert result == "orch-ran"
    assert agent.calls == []
