from agent_controller.planning.models import Subtask
from agent_controller.planning.worker import Worker, build_worker_prompt


class _FakeAgent:
    def __init__(self, result="done", raises=False):
        self._result = result
        self._raises = raises
        self.calls = []

    def run(self, prompt, reset=False):
        self.calls.append({"prompt": prompt, "reset": reset})
        if self._raises:
            raise RuntimeError("agent blew up")
        return self._result


def test_build_worker_prompt_includes_goal_and_context():
    sub = Subtask(goal="打开计算器", context="用开始菜单")
    prompt = build_worker_prompt(sub)
    assert "打开计算器" in prompt
    assert "用开始菜单" in prompt


def test_build_worker_prompt_explicit_context_overrides():
    sub = Subtask(goal="g", context="sub-ctx")
    prompt = build_worker_prompt(sub, context="explicit-ctx")
    assert "explicit-ctx" in prompt
    assert "sub-ctx" not in prompt


def test_worker_run_success_returns_outcome():
    agent = _FakeAgent(result="42")
    sub = Subtask(goal="g")
    outcome = Worker(agent).run(sub)
    assert outcome.error is False
    assert outcome.result == "42"
    assert outcome.subtask is sub


def test_worker_run_passes_reset_true():
    agent = _FakeAgent()
    Worker(agent).run(Subtask(goal="g"))
    assert agent.calls[0]["reset"] is True


def test_worker_run_agent_error_becomes_error_outcome():
    agent = _FakeAgent(raises=True)
    sub = Subtask(goal="g")
    outcome = Worker(agent).run(sub)
    assert outcome.error is True
    assert "agent blew up" in outcome.result
    assert outcome.subtask is sub
