import os
import tempfile

import pytest

from agent_controller.code.sandbox import CodeSandbox


def test_exec_python_returns_success_and_stdout():
    sb = CodeSandbox()
    res = sb.exec_python("print('hello')")
    assert res["success"] is True
    assert "hello" in res["stdout"]
    assert res["exit_code"] == 0


def test_exec_python_returns_error_on_exception():
    sb = CodeSandbox()
    res = sb.exec_python("1/0")
    assert res["success"] is False
    assert res["exit_code"] != 0
    assert "ZeroDivisionError" in res["stderr"]


def test_exec_shell_returns_success_and_stdout():
    sb = CodeSandbox()
    res = sb.exec_shell("python -c \"print('hi')\"")
    assert res["success"] is True
    assert "hi" in res["stdout"]


def test_restricted_blocks_dangerous_shell(tmp_path, monkeypatch):
    monkeypatch.setattr("agent_controller.code.sandbox.settings.code_working_dir", str(tmp_path))
    sb = CodeSandbox()
    res = sb.exec_shell("rm -rf /")
    assert res["success"] is False
    assert "blocked" in res["stderr"].lower()


def test_restricted_blocks_dangerous_python(tmp_path, monkeypatch):
    monkeypatch.setattr("agent_controller.code.sandbox.settings.code_working_dir", str(tmp_path))
    sb = CodeSandbox()
    res = sb.exec_python('import os; os.system("rm -rf /")')
    assert res["success"] is False
    assert "blocked" in res["stderr"].lower()


def test_exec_timeout(tmp_path, monkeypatch):
    monkeypatch.setattr("agent_controller.code.sandbox.settings.code_exec_timeout", 1)
    sb = CodeSandbox()
    res = sb.exec_python("import time; time.sleep(10)")
    assert res["success"] is False
    assert "timed out" in res["stderr"].lower()
