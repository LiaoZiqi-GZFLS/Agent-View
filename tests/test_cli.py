import shutil
import subprocess
from unittest.mock import AsyncMock, MagicMock, patch

import pytest

from agent_controller.cli import build_parser, configure_stdio_utf8, create_agent


def test_agent_controller_help_console_entry():
    """The installed console entry point must respond to --help."""
    exe = shutil.which("agent-controller")
    if exe:
        proc = subprocess.run(
            [exe, "--help"],
            capture_output=True,
            text=True,
        )
        assert proc.returncode == 0, proc.stderr
        assert "Agent Controller CLI" in proc.stdout
    else:
        # Script not on PATH (e.g. no editable install); at least verify the
        # parser would accept --help by catching the SystemExit argparse raises.
        with pytest.raises(SystemExit) as exc:
            build_parser().parse_args(["--help"])
        assert exc.value.code == 0


def test_create_agent_has_desktop_tools():
    agent = create_agent()
    tool_names = set(agent.tools.keys())
    for name in ["screenshot", "click", "type", "press", "launch_app"]:
        assert name in tool_names


def test_create_agent_has_extended_action_tools():
    agent = create_agent()
    names = set(agent.tools.keys())
    assert "drag" in names
    assert "scroll" in names
    assert "long_press" in names


def test_create_agent_has_recall_tool():
    agent = create_agent()
    assert "recall" in set(agent.tools.keys())


def test_create_agent_has_recovery_tools():
    agent = create_agent()
    names = set(agent.tools.keys())
    assert "checkpoint" in names
    assert "restore" in names

def test_create_agent_has_look_tool():
    agent = create_agent()
    assert "look" in set(agent.tools.keys())


def test_create_agent_has_code_and_skill_tools():
    agent = create_agent()
    names = set(agent.tools.keys())
    assert "code" in names
    assert "shell" in names
    assert "read_file" in names
    assert "write_file" in names
    assert "run_tests" in names
    assert "skill" in names
    assert "init" in names
    assert "compact" in names
    assert "context" in names


@patch("agent_controller.cli.create_agent")
@patch("agent_controller.cli.run_task")
@patch("agent_controller.cli.get_mcp_manager")
def test_cli_starts_mcp_manager(mock_get_mcp_manager, mock_run_task, mock_create_agent):
    """CLI should start MCP manager before running task and stop it after."""
    import asyncio

    mock_manager = AsyncMock()
    mock_get_mcp_manager.return_value = mock_manager

    mock_agent = MagicMock()
    mock_create_agent.return_value = mock_agent
    mock_run_task.return_value = "done"

    from agent_controller.cli import _run

    asyncio.run(_run("test task"))

    mock_manager.start.assert_awaited_once()
    mock_run_task.assert_called_once_with(mock_agent, "test task")
    mock_manager.stop.assert_awaited_once()


@patch("agent_controller.cli.settings")
@patch("agent_controller.cli.create_agent")
@patch("agent_controller.cli.run_task")
@patch("agent_controller.cli.get_mcp_manager")
def test_cli_debug_visual_flag_sets_settings(
    mock_get_mcp_manager, mock_run_task, mock_create_agent, mock_settings,
):
    """--debug-visual must enable settings.debug_visual in the run path."""
    import asyncio

    mock_manager = AsyncMock()
    mock_get_mcp_manager.return_value = mock_manager
    mock_agent = MagicMock()
    mock_create_agent.return_value = mock_agent
    mock_run_task.return_value = "done"
    mock_settings.debug_visual = False

    from agent_controller.cli import _run

    asyncio.run(_run("test task", debug_visual=True))
    assert mock_settings.debug_visual is True


def test_configure_stdio_utf8_reconfigures_streams():
    stream = MagicMock()
    configure_stdio_utf8([stream])
    stream.reconfigure.assert_called_once_with(encoding="utf-8", errors="replace")


def test_configure_stdio_utf8_ignores_streams_without_reconfigure():
    class NoReconfigureStream:
        pass

    # Should not raise.
    configure_stdio_utf8([NoReconfigureStream()])
