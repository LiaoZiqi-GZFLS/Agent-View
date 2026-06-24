from agent_controller.config import Settings


def test_planning_defaults():
    s = Settings()
    assert s.planning_enabled is True          # on by default
    assert s.planning_model == ""
    assert s.planning_max_subtasks == 20
    assert s.planning_max_failures == 3
    assert s.planning_replan is True


def test_planning_env_override(monkeypatch):
    monkeypatch.setenv("PLANNING_ENABLED", "false")
    monkeypatch.setenv("PLANNING_MAX_SUBTASKS", "5")
    s = Settings()
    assert s.planning_enabled is False
    assert s.planning_max_subtasks == 5
