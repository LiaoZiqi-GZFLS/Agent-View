import json
from unittest.mock import MagicMock, patch

from agent_controller.agent.tools import (
    CodeTool,
    ShellTool,
    ReadFileTool,
    WriteFileTool,
    RunTestsTool,
    SkillTool,
)
from agent_controller.memory.recorder import (
    TrajectoryRecorder,
    set_current_recorder,
    clear_current_recorder,
)


def test_code_tool_calls_sandbox_and_records_step():
    tool = CodeTool()
    rec = TrajectoryRecorder(task="t", app="")
    set_current_recorder(rec)
    try:
        with patch("agent_controller.agent.tools.CodeSandbox") as MockSandbox:
            mock = MagicMock()
            mock.exec_python.return_value = {
                "success": True,
                "stdout": "hello",
                "stderr": "",
                "exit_code": 0,
                "duration_ms": 12,
            }
            MockSandbox.return_value = mock
            result = tool.forward("print('hello')")
        assert "hello" in result
        assert len(rec.steps) == 1
        assert rec.steps[0].tool == "code"
        assert rec.steps[0].code == "print('hello')"
    finally:
        clear_current_recorder()


def test_shell_tool_calls_sandbox_and_records_step():
    tool = ShellTool()
    rec = TrajectoryRecorder(task="t", app="")
    set_current_recorder(rec)
    try:
        with patch("agent_controller.agent.tools.CodeSandbox") as MockSandbox:
            mock = MagicMock()
            mock.exec_shell.return_value = {
                "success": True,
                "stdout": "dir\n",
                "stderr": "",
                "exit_code": 0,
                "duration_ms": 5,
            }
            MockSandbox.return_value = mock
            result = tool.forward("dir")
        assert "dir" in result
        assert len(rec.steps) == 1
        assert rec.steps[0].tool == "shell"
        assert rec.steps[0].command == "dir"
    finally:
        clear_current_recorder()


def test_read_file_tool_calls_files():
    tool = ReadFileTool()
    with patch("agent_controller.agent.tools.CodeFiles") as MockFiles:
        mock = MagicMock()
        mock.read_file.return_value = "   1 | hello world\n   2 | foo bar"
        MockFiles.return_value = mock
        result = tool.forward("test.txt", offset=0, limit=10)
    assert "hello world" in result
    mock.read_file.assert_called_once_with("test.txt", 0, 10)


def test_write_file_tool_calls_files_and_records_step():
    tool = WriteFileTool()
    rec = TrajectoryRecorder(task="t", app="")
    set_current_recorder(rec)
    try:
        with patch("agent_controller.agent.tools.CodeFiles") as MockFiles:
            mock = MagicMock()
            mock.write_file.return_value = "Written to 'out.txt' (5 chars, mode=overwrite)"
            MockFiles.return_value = mock
            result = tool.forward("out.txt", "hello", mode="overwrite")
        assert "Written" in result
        assert len(rec.steps) == 1
        assert rec.steps[0].tool == "write_file"
        assert rec.steps[0].path == "out.txt"
    finally:
        clear_current_recorder()


def test_run_tests_tool_calls_tests_and_records_step():
    tool = RunTestsTool()
    rec = TrajectoryRecorder(task="t", app="")
    set_current_recorder(rec)
    try:
        with patch("agent_controller.agent.tools.CodeTests") as MockTests:
            mock = MagicMock()
            mock.run_tests.return_value = {
                "success": True,
                "summary": "3 passed in 0.1s",
                "failures": [],
                "stdout": "...",
                "stderr": "",
            }
            MockTests.return_value = mock
            result = tool.forward(target="tests/foo.py", marker="not integration")
        assert "3 passed" in result
        assert len(rec.steps) == 1
        assert rec.steps[0].tool == "run_tests"
        assert rec.steps[0].target == "tests/foo.py"
    finally:
        clear_current_recorder()


def test_run_tests_tool_formats_failures():
    tool = RunTestsTool()
    with patch("agent_controller.agent.tools.CodeTests") as MockTests:
        mock = MagicMock()
        mock.run_tests.return_value = {
            "success": False,
            "summary": "1 failed, 2 passed",
            "failures": [
                {"file": "tests/a.py", "test": "test_x", "message": "assert 1 == 2"},
            ],
            "stdout": "F..",
            "stderr": "",
        }
        MockTests.return_value = mock
        result = tool.forward(target="tests/a.py")
    assert "1 failed" in result
    assert "test_x" in result
    assert "assert 1 == 2" in result


def test_skill_tool_invokes_registry_and_records_step():
    with patch("agent_controller.agent.tools.SkillRegistry") as MockReg:
        mock = MagicMock()
        mock.invoke.return_value = MagicMock(success=True, output="done")
        MockReg.return_value = mock
        tool = SkillTool()
        rec = TrajectoryRecorder(task="t", app="")
        set_current_recorder(rec)
        try:
            result = tool.forward("plan", args={"topic": "x"})
        finally:
            clear_current_recorder()
    assert "done" in result
    assert len(rec.steps) == 1
    assert rec.steps[0].tool == "skill"
    assert rec.steps[0].name == "plan"


def test_skill_tool_disabled_returns_notice():
    tool = SkillTool()
    with patch("agent_controller.agent.tools.settings") as st:
        st.skill_enabled = False
        result = tool.forward("plan", args={})
    assert "未启用" in result


def test_skill_tool_failure_returns_error():
    tool = SkillTool()
    with patch("agent_controller.agent.tools.SkillRegistry") as MockReg:
        mock = MagicMock()
        mock.invoke.return_value = MagicMock(success=False, output="not found")
        MockReg.return_value = mock
        result = tool.forward("missing", args={})
    assert "not found" in result


def test_skill_tool_parses_skill_paths():
    with patch("agent_controller.agent.tools.settings") as st:
        st.skill_enabled = True
        st.skill_paths = " /a , /b , "
        with patch("agent_controller.agent.tools.SkillRegistry") as MockReg:
            SkillTool()
            MockReg.assert_called_once()
            _, kwargs = MockReg.call_args
            assert kwargs["extra_paths"] == ["/a", "/b"]
