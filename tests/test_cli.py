from agent_controller.cli import create_agent


def test_create_agent_has_desktop_tools():
    agent = create_agent()
    tool_names = set(agent.tools.keys())
    for name in ["screenshot", "click", "type", "press", "launch_app"]:
        assert name in tool_names


def test_create_agent_has_recall_tool():
    agent = create_agent()
    assert "recall" in set(agent.tools.keys())


def test_create_agent_has_recovery_tools():
    agent = create_agent()
    names = set(agent.tools.keys())
    assert "checkpoint" in names
    assert "restore" in names
