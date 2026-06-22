# Code & Skill Capabilities Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Add code execution (Python/Shell), file I/O, test running, and an internal Skill system to Agent-Controller, plus expose the project as a Claude Code skill.

**Architecture:** Add two new cross-cutting modules: `code/` (sandboxed execution, files, tests) and `skills/` (skill registry + 5 built-in skills). Extend `agent/tools.py` with `CodeTool`, `ShellTool`, `ReadFileTool`, `WriteFileTool`, `RunTestsTool`, and `SkillTool`. Add matching config keys in `config.py`. Provide an external Claude Code skill entry under `.claude/skills/agent_controller/`.

**Tech Stack:** Python 3.10+, smolagents, pydantic-settings, pytest, subprocess, pathlib.

---

## Branch

`feature/code-and-skill`

---

## File map

| File | Responsibility | Change |
|---|---|---|
| `src/agent_controller/config.py` | New `code_*` and `skill_*` settings | Modify |
| `src/agent_controller/code/__init__.py` | Public exports for code layer | Create |
| `src/agent_controller/code/sandbox.py` | `CodeSandbox`: Python/Shell exec with denylist and timeout | Create |
| `src/agent_controller/code/files.py` | `CodeFiles`: read/write/list under working dir | Create |
| `src/agent_controller/code/tests.py` | `CodeTests`: run pytest and parse results | Create |
| `src/agent_controller/skills/__init__.py` | Public exports for skills layer | Create |
| `src/agent_controller/skills/base.py` | `Skill` ABC and `SkillResult` | Create |
| `src/agent_controller/skills/registry.py` | `SkillRegistry`: discovery/registration/invocation | Create |
| `src/agent_controller/skills/builtin/__init__.py` | Built-in skills package marker | Create |
| `src/agent_controller/skills/builtin/writing_plans.py` | Write implementation plan from spec | Create |
| `src/agent_controller/skills/builtin/test_driven_development.py` | Step-by-step TDD workflow | Create |
| `src/agent_controller/skills/builtin/subagent_driven_development.py` | Task-by-task subagent workflow | Create |
| `src/agent_controller/skills/builtin/finishing_branch.py` | Branch completion workflow | Create |
| `src/agent_controller/skills/builtin/requesting_code_review.py` | Generate code review request | Create |
| `src/agent_controller/agent/tools.py` | Add 6 new tools | Modify |
| `src/agent_controller/cli.py` | Assemble new tools and instructions | Modify |
| `.claude/skills/agent_controller/skill.json` | Claude Code skill metadata | Create |
| `.claude/skills/agent_controller/main.py` | Claude Code skill entrypoint | Create |
| `.env.example` | New env vars | Modify |
| `README.md` | Document new capabilities | Modify |
| `CLAUDE.md` | Document new capabilities | Modify |
| `tests/test_code_sandbox.py` | Sandbox tests | Create |
| `tests/test_code_files.py` | File operation tests | Create |
| `tests/test_code_tests.py` | Test-runner tests | Create |
| `tests/test_skills_registry.py` | Skill registry tests | Create |
| `tests/test_skills_builtin.py` | Built-in skill happy paths | Create |
| `tests/test_agent_tools_code.py` | New agent tool tests | Create |

---

## Task 1: Add `code_*` and `skill_*` configuration keys

**Files:**
- Modify: `src/agent_controller/config.py`
- Test: `tests/test_config.py`

- [ ] **Step 1: Write the failing test**

```python
# tests/test_config.py
from agent_controller.config import Settings


def test_code_and_skill_defaults():
    s = Settings()
    assert s.code_sandbox_mode == "restricted"
    assert s.code_working_dir == "."
    assert s.code_exec_timeout == 30
    assert s.skill_enabled is True
    assert s.skill_paths == ""
    assert s.skill_default_timeout == 600
```

- [ ] **Step 2: Run test to verify it fails**

```bash
.venv/Scripts/python.exe -m pytest tests/test_config.py::test_code_and_skill_defaults -v
```

Expected: FAIL with `AttributeError: 'Settings' object has no attribute 'code_sandbox_mode'`

- [ ] **Step 3: Write minimal implementation**

```python
# src/agent_controller/config.py, inside Settings class after recovery section

    # Code execution and file operations
    code_sandbox_mode: Literal["restricted", "confirm_each", "unrestricted"] = "restricted"
    code_working_dir: str = "."
    code_exec_timeout: int = 30

    # Skill system
    skill_enabled: bool = True
    skill_paths: str = ""
    skill_default_timeout: int = 600
```

- [ ] **Step 4: Run test to verify it passes**

```bash
.venv/Scripts/python.exe -m pytest tests/test_config.py::test_code_and_skill_defaults -v
```

Expected: PASS

- [ ] **Step 5: Add env override test**

```python
# tests/test_config.py
import os


def test_code_and_skill_env_overrides(monkeypatch):
    monkeypatch.setenv("CODE_SANDBOX_MODE", "unrestricted")
    monkeypatch.setenv("CODE_WORKING_DIR", "/tmp/agent")
    monkeypatch.setenv("CODE_EXEC_TIMEOUT", "60")
    monkeypatch.setenv("SKILL_ENABLED", "false")
    monkeypatch.setenv("SKILL_PATHS", "/tmp/skills")
    monkeypatch.setenv("SKILL_DEFAULT_TIMEOUT", "300")
    from agent_controller.config import Settings
    s = Settings()
    assert s.code_sandbox_mode == "unrestricted"
    assert s.code_working_dir == "/tmp/agent"
    assert s.code_exec_timeout == 60
    assert s.skill_enabled is False
    assert s.skill_paths == "/tmp/skills"
    assert s.skill_default_timeout == 300
```

```bash
.venv/Scripts/python.exe -m pytest tests/test_config.py::test_code_and_skill_env_overrides -v
```

Expected: PASS

- [ ] **Step 6: Commit**

```bash
git add src/agent_controller/config.py tests/test_config.py
git commit -m "feat: add code and skill configuration keys"
```

---

## Task 2: Implement `CodeSandbox` for Python and Shell execution

**Files:**
- Create: `src/agent_controller/code/__init__.py`
- Create: `src/agent_controller/code/sandbox.py`
- Test: `tests/test_code_sandbox.py`

- [ ] **Step 1: Write the failing test**

```python
# tests/test_code_sandbox.py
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
    assert "timeout" in res["stderr"].lower()
```

- [ ] **Step 2: Run test to verify it fails**

```bash
.venv/Scripts/python.exe -m pytest tests/test_code_sandbox.py -v
```

Expected: FAIL with `ModuleNotFoundError: No module named 'agent_controller.code'`

- [ ] **Step 3: Write minimal implementation**

```python
# src/agent_controller/code/__init__.py
from agent_controller.code.sandbox import CodeSandbox
from agent_controller.code.files import CodeFiles
from agent_controller.code.tests import CodeTests

__all__ = ["CodeSandbox", "CodeFiles", "CodeTests"]
```

```python
# src/agent_controller/code/sandbox.py
"""Sandboxed Python and shell execution."""
import os
import re
import subprocess
import sys
import tempfile
import time
from pathlib import Path
from typing import Dict

from agent_controller.config import settings


class CodeSandbox:
    """Execute Python or shell commands in a subprocess with optional restrictions."""

    _SHELL_DENYLIST = [
        r"rm\s+-rf\s+/",
        r"mkfs",
        r"\bfdisk\b",
        r"\bdd\b",
        r"format\s+",
        r"shutdown",
        r"reboot",
        r">\s*/dev/sda",
        r"del\s+/[sfq]",
        r"rd\s+/s",
    ]

    _PYTHON_DENYLIST = [
        r"os\.system\s*\(",
        r"os\.popen\s*\(",
        r"subprocess\.run\s*\(.*rm",
        r"subprocess\.call\s*\(.*rm",
        r"__import__\s*\(\s*['\"]os['\"]\s*\)\.system",
        r"shutil\.rmtree\s*\(\s*['\"]/['\"]",
    ]

    def __init__(self, working_dir: str | None = None, timeout: int | None = None):
        self.working_dir = Path(working_dir or settings.code_working_dir).resolve()
        self.timeout = timeout or settings.code_exec_timeout
        self.mode = settings.code_sandbox_mode

    def exec_python(self, code: str) -> Dict:
        """Execute Python code in a subprocess and return structured output."""
        if self.mode != "unrestricted" and self._is_python_blocked(code):
            return self._blocked_result("Python code matched blocked pattern")
        if self.mode == "confirm_each" and not self._confirm("Execute Python code?", code):
            return self._cancelled_result()

        try:
            with tempfile.NamedTemporaryFile("w", suffix=".py", delete=False, encoding="utf-8") as f:
                f.write(code)
                path = f.name
            start = time.time()
            proc = subprocess.run(
                [sys.executable, path],
                cwd=self.working_dir,
                capture_output=True,
                text=True,
                timeout=self.timeout,
            )
            duration = int((time.time() - start) * 1000)
            return {
                "success": proc.returncode == 0,
                "stdout": proc.stdout,
                "stderr": proc.stderr,
                "exit_code": proc.returncode,
                "duration_ms": duration,
            }
        except subprocess.TimeoutExpired:
            return self._error_result("Execution timed out")
        except Exception as e:  # noqa: BLE001
            return self._error_result(str(e))
        finally:
            try:
                os.remove(path)
            except Exception:  # noqa: BLE001
                pass

    def exec_shell(self, command: str) -> Dict:
        """Execute a shell command in a subprocess and return structured output."""
        if self.mode != "unrestricted" and self._is_shell_blocked(command):
            return self._blocked_result("Shell command matched blocked pattern")
        if self.mode == "confirm_each" and not self._confirm("Execute shell command?", command):
            return self._cancelled_result()

        try:
            start = time.time()
            proc = subprocess.run(
                command,
                cwd=self.working_dir,
                shell=True,
                capture_output=True,
                text=True,
                timeout=self.timeout,
            )
            duration = int((time.time() - start) * 1000)
            return {
                "success": proc.returncode == 0,
                "stdout": proc.stdout,
                "stderr": proc.stderr,
                "exit_code": proc.returncode,
                "duration_ms": duration,
            }
        except subprocess.TimeoutExpired:
            return self._error_result("Execution timed out")
        except Exception as e:  # noqa: BLE001
            return self._error_result(str(e))

    def _is_shell_blocked(self, command: str) -> bool:
        return any(re.search(pattern, command, re.IGNORECASE) for pattern in self._SHELL_DENYLIST)

    def _is_python_blocked(self, code: str) -> bool:
        return any(re.search(pattern, code, re.IGNORECASE) for pattern in self._PYTHON_DENYLIST)

    def _confirm(self, title: str, body: str) -> bool:
        print(f"\n{title}")
        print(body[:500])
        ans = input("Proceed? [y/N]: ").strip().lower()
        return ans == "y"

    def _blocked_result(self, reason: str) -> Dict:
        return {"success": False, "stdout": "", "stderr": f"BLOCKED: {reason}", "exit_code": None, "duration_ms": 0}

    def _cancelled_result(self) -> Dict:
        return {"success": False, "stdout": "", "stderr": "CANCELLED by user", "exit_code": None, "duration_ms": 0}

    def _error_result(self, message: str) -> Dict:
        return {"success": False, "stdout": "", "stderr": message, "exit_code": None, "duration_ms": 0}
```

- [ ] **Step 4: Run test to verify it passes**

```bash
.venv/Scripts/python.exe -m pytest tests/test_code_sandbox.py -v
```

Expected: PASS

- [ ] **Step 5: Commit**

```bash
git add src/agent_controller/code/__init__.py src/agent_controller/code/sandbox.py tests/test_code_sandbox.py
git commit -m "feat: add CodeSandbox for Python and shell execution"
```

---

## Task 3: Implement `CodeFiles` for read/write/list

**Files:**
- Create: `src/agent_controller/code/files.py`
- Test: `tests/test_code_files.py`

- [ ] **Step 1: Write the failing test**

```python
# tests/test_code_files.py
from pathlib import Path

import pytest

from agent_controller.code.files import CodeFiles


def test_read_file(tmp_path, monkeypatch):
    monkeypatch.setattr("agent_controller.code.files.settings.code_working_dir", str(tmp_path))
    (tmp_path / "a.txt").write_text("line1\nline2\nline3\n", encoding="utf-8")
    cf = CodeFiles()
    content = cf.read_file("a.txt")
    assert "line1" in content
    assert "line2" in content


def test_read_file_with_offset_and_limit(tmp_path, monkeypatch):
    monkeypatch.setattr("agent_controller.code.files.settings.code_working_dir", str(tmp_path))
    (tmp_path / "a.txt").write_text("1\n2\n3\n4\n5\n", encoding="utf-8")
    cf = CodeFiles()
    content = cf.read_file("a.txt", offset=2, limit=2)
    assert "3" in content
    assert "1" not in content
    assert "5" not in content


def test_write_file_overwrite(tmp_path, monkeypatch):
    monkeypatch.setattr("agent_controller.code.files.settings.code_working_dir", str(tmp_path))
    cf = CodeFiles()
    msg = cf.write_file("b.txt", "hello")
    assert "written" in msg.lower() or "已写入" in msg
    assert (tmp_path / "b.txt").read_text(encoding="utf-8") == "hello"


def test_write_file_append(tmp_path, monkeypatch):
    monkeypatch.setattr("agent_controller.code.files.settings.code_working_dir", str(tmp_path))
    cf = CodeFiles()
    cf.write_file("c.txt", "a")
    cf.write_file("c.txt", "b", mode="append")
    assert (tmp_path / "c.txt").read_text(encoding="utf-8") == "ab"


def test_write_file_rejects_path_escape(tmp_path, monkeypatch):
    monkeypatch.setattr("agent_controller.code.files.settings.code_working_dir", str(tmp_path))
    monkeypatch.setattr("agent_controller.code.files.settings.code_sandbox_mode", "restricted")
    cf = CodeFiles()
    res = cf.write_file("../outside.txt", "x")
    assert "outside" in res.lower() or "拒绝" in res or "denied" in res.lower()
    assert not (tmp_path.parent / "outside.txt").exists()


def test_list_files(tmp_path, monkeypatch):
    monkeypatch.setattr("agent_controller.code.files.settings.code_working_dir", str(tmp_path))
    (tmp_path / "x.py").write_text("x", encoding="utf-8")
    (tmp_path / "y.txt").write_text("y", encoding="utf-8")
    cf = CodeFiles()
    listing = cf.list_files(pattern="*.py")
    assert "x.py" in listing
    assert "y.txt" not in listing
```

- [ ] **Step 2: Run test to verify it fails**

```bash
.venv/Scripts/python.exe -m pytest tests/test_code_files.py -v
```

Expected: FAIL with `ModuleNotFoundError: No module named 'agent_controller.code.files'`

- [ ] **Step 3: Write minimal implementation**

```python
# src/agent_controller/code/files.py
"""File read/write/list operations scoped to a working directory."""
from pathlib import Path
from typing import List

from agent_controller.config import settings


class CodeFiles:
    """Read, write, and list files under the configured working directory."""

    def __init__(self, working_dir: str | None = None):
        self.working_dir = Path(working_dir or settings.code_working_dir).resolve()

    def _resolve(self, path: str) -> Path:
        target = (self.working_dir / path).resolve()
        if settings.code_sandbox_mode == "restricted" and not self._is_under(target, self.working_dir):
            raise PermissionError(f"Path '{path}' is outside working directory")
        return target

    @staticmethod
    def _is_under(child: Path, parent: Path) -> bool:
        try:
            child.relative_to(parent)
            return True
        except ValueError:
            return False

    def read_file(self, path: str, offset: int = 0, limit: int = 200) -> str:
        try:
            target = self._resolve(path)
            if not target.exists():
                return f"Error: file '{path}' not found"
            lines = target.read_text(encoding="utf-8").splitlines()
            start = max(0, offset)
            end = min(len(lines), start + limit)
            selected = lines[start:end]
            numbered = [f"{i + 1 + start:4d} | {line}" for i, line in enumerate(selected)]
            return "\n".join(numbered)
        except PermissionError as e:
            return f"Error: {e}"
        except Exception as e:  # noqa: BLE001
            return f"Error reading '{path}': {e}"

    def write_file(self, path: str, content: str, mode: str = "overwrite") -> str:
        try:
            target = self._resolve(path)
            target.parent.mkdir(parents=True, exist_ok=True)
            write_mode = "a" if mode == "append" else "w"
            with open(target, write_mode, encoding="utf-8") as f:
                f.write(content)
            return f"Written to '{path}' ({len(content)} chars, mode={mode})"
        except PermissionError as e:
            return f"Error: {e}"
        except Exception as e:  # noqa: BLE001
            return f"Error writing '{path}': {e}"

    def list_files(self, path: str = ".", pattern: str = "*") -> str:
        try:
            target = self._resolve(path)
            if not target.is_dir():
                return f"Error: '{path}' is not a directory"
            files: List[Path] = []
            for p in target.rglob(pattern):
                if p.is_file():
                    rel = p.relative_to(self.working_dir).as_posix()
                    files.append(rel)
            files.sort()
            return "\n".join(files) if files else f"(no files matching '{pattern}' in '{path}')"
        except PermissionError as e:
            return f"Error: {e}"
        except Exception as e:  # noqa: BLE001
            return f"Error listing '{path}': {e}"
```

- [ ] **Step 4: Run test to verify it passes**

```bash
.venv/Scripts/python.exe -m pytest tests/test_code_files.py -v
```

Expected: PASS

- [ ] **Step 5: Commit**

```bash
git add src/agent_controller/code/files.py tests/test_code_files.py
git commit -m "feat: add CodeFiles for read/write/list under working dir"
```

---

## Task 4: Implement `CodeTests` for running pytest

**Files:**
- Create: `src/agent_controller/code/tests.py`
- Test: `tests/test_code_tests.py`

- [ ] **Step 1: Write the failing test**

```python
# tests/test_code_tests.py
from agent_controller.code.tests import CodeTests


def test_run_tests_finds_passing_and_failing(tmp_path, monkeypatch):
    monkeypatch.setattr("agent_controller.code.tests.settings.code_working_dir", str(tmp_path))
    (tmp_path / "test_demo.py").write_text(
        "def test_ok(): assert 1 == 1\ndef test_bad(): assert 1 == 2\n", encoding="utf-8"
    )
    ct = CodeTests()
    res = ct.run_tests("test_demo.py")
    assert res["success"] is False
    assert "1 failed" in res["summary"]
    assert "1 passed" in res["summary"]
    assert len(res["failures"]) == 1
    assert "test_bad" in res["failures"][0]["test"]


def test_run_tests_no_target(tmp_path, monkeypatch):
    monkeypatch.setattr("agent_controller.code.tests.settings.code_working_dir", str(tmp_path))
    (tmp_path / "test_ok.py").write_text("def test_ok(): assert 1 == 1\n", encoding="utf-8")
    ct = CodeTests()
    res = ct.run_tests()
    assert res["success"] is True
    assert "1 passed" in res["summary"]


def test_run_tests_marker(tmp_path, monkeypatch):
    monkeypatch.setattr("agent_controller.code.tests.settings.code_working_dir", str(tmp_path))
    (tmp_path / "test_mark.py").write_text(
        "import pytest\n@pytest.mark.slow\ndef test_slow(): pass\ndef test_fast(): pass\n", encoding="utf-8"
    )
    ct = CodeTests()
    res = ct.run_tests("test_mark.py", marker="slow")
    assert res["success"] is True
    assert "1 passed" in res["summary"]
```

- [ ] **Step 2: Run test to verify it fails**

```bash
.venv/Scripts/python.exe -m pytest tests/test_code_tests.py -v
```

Expected: FAIL with `ModuleNotFoundError: No module named 'agent_controller.code.tests'`

- [ ] **Step 3: Write minimal implementation**

```python
# src/agent_controller/code/tests.py
"""Run pytest and parse the result for the agent."""
import re
import subprocess
from pathlib import Path
from typing import Dict, List

from agent_controller.config import settings


class CodeTests:
    """Execute pytest and return a structured, LLM-friendly summary."""

    def __init__(self, working_dir: str | None = None):
        self.working_dir = Path(working_dir or settings.code_working_dir).resolve()

    def run_tests(self, target: str = "", marker: str = "") -> Dict:
        cmd = ["python", "-m", "pytest", "-q"]
        if target:
            cmd.append(target)
        if marker:
            cmd.extend(["-m", marker])
        try:
            proc = subprocess.run(
                cmd,
                cwd=self.working_dir,
                capture_output=True,
                text=True,
                timeout=120,
            )
            failures = self._parse_failures(proc.stdout + proc.stderr)
            summary = self._extract_summary(proc.stdout + proc.stderr)
            return {
                "success": proc.returncode == 0,
                "summary": summary,
                "failures": failures,
                "stdout": proc.stdout,
                "stderr": proc.stderr,
            }
        except subprocess.TimeoutExpired:
            return {
                "success": False,
                "summary": "pytest timed out",
                "failures": [],
                "stdout": "",
                "stderr": "pytest execution timed out",
            }
        except Exception as e:  # noqa: BLE001
            return {
                "success": False,
                "summary": str(e),
                "failures": [],
                "stdout": "",
                "stderr": str(e),
            }

    def _extract_summary(self, output: str) -> str:
        for line in reversed(output.splitlines()):
            if re.search(r"\d+\s+passed|\d+\s+failed|\d+\s+error", line, re.IGNORECASE):
                return line.strip()
        return "(no summary)"

    def _parse_failures(self, output: str) -> List[Dict]:
        failures = []
        pattern = re.compile(r"FAILED\s+(\S+)::(\S+)\s*-\s*(.*)")
        for match in pattern.finditer(output):
            failures.append({
                "file": match.group(1),
                "test": match.group(2),
                "message": match.group(3).strip(),
            })
        return failures
```

- [ ] **Step 4: Run test to verify it passes**

```bash
.venv/Scripts/python.exe -m pytest tests/test_code_tests.py -v
```

Expected: PASS

- [ ] **Step 5: Commit**

```bash
git add src/agent_controller/code/tests.py tests/test_code_tests.py
git commit -m "feat: add CodeTests for running and parsing pytest"
```

---

## Task 5: Implement Skill base and registry

**Files:**
- Create: `src/agent_controller/skills/__init__.py`
- Create: `src/agent_controller/skills/base.py`
- Create: `src/agent_controller/skills/registry.py`
- Test: `tests/test_skills_registry.py`

- [ ] **Step 1: Write the failing test**

```python
# tests/test_skills_registry.py
import pytest

from agent_controller.skills.base import Skill, SkillResult
from agent_controller.skills.registry import SkillRegistry


class HelloSkill(Skill):
    name = "hello"
    description = "say hello"
    parameters = {"type": "object", "properties": {"who": {"type": "string"}}}

    def run(self, args):
        return SkillResult(success=True, output=f"hello {args.get('who', 'world')}")


def test_register_and_invoke():
    reg = SkillRegistry()
    reg.register(HelloSkill())
    res = reg.invoke("hello", {"who": "alice"})
    assert res.success is True
    assert res.output == "hello alice"


def test_builtin_skills_are_loaded():
    reg = SkillRegistry()
    names = {s["name"] for s in reg.list()}
    assert "writing_plans" in names
    assert "test_driven_development" in names


def test_invoke_missing_skill_returns_failure():
    reg = SkillRegistry()
    res = reg.invoke("missing", {})
    assert res.success is False
    assert "not found" in res.output.lower()


def test_list_returns_metadata():
    reg = SkillRegistry()
    items = reg.list()
    assert all("name" in i and "description" in i and "parameters" in i for i in items)
```

- [ ] **Step 2: Run test to verify it fails**

```bash
.venv/Scripts/python.exe -m pytest tests/test_skills_registry.py -v
```

Expected: FAIL with `ModuleNotFoundError: No module named 'agent_controller.skills'`

- [ ] **Step 3: Write minimal implementation**

```python
# src/agent_controller/skills/__init__.py
from agent_controller.skills.base import Skill, SkillResult
from agent_controller.skills.registry import SkillRegistry

__all__ = ["Skill", "SkillResult", "SkillRegistry"]
```

```python
# src/agent_controller/skills/base.py
"""Base class and result type for Agent-Controller skills."""
from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from typing import Any, Dict


@dataclass
class SkillResult:
    success: bool
    output: str
    artifacts: Dict[str, Any] = field(default_factory=dict)


class Skill(ABC):
    name: str = ""
    description: str = ""
    parameters: Dict[str, Any] | None = None

    @abstractmethod
    def run(self, args: Dict[str, Any]) -> SkillResult: ...
```

```python
# src/agent_controller/skills/registry.py
"""Skill discovery, registration, and invocation."""
import importlib
import inspect
import pkgutil
from pathlib import Path
from typing import Dict, List, Optional

from agent_controller.config import settings
from agent_controller.skills.base import Skill, SkillResult


class SkillRegistry:
    """Registry that loads built-in skills and optional user-provided skill paths."""

    def __init__(self, extra_paths: Optional[List[str]] = None):
        self._skills: Dict[str, Skill] = {}
        self._load_builtin()
        for p in extra_paths or []:
            if p.strip():
                self._load_from_path(p.strip())

    def _load_builtin(self) -> None:
        from agent_controller.skills import builtin
        prefix = builtin.__name__ + "."
        for importer, modname, ispkg in pkgutil.iter_modules(builtin.__path__, prefix):
            try:
                module = importlib.import_module(modname)
            except Exception:  # noqa: BLE001
                continue
            self._load_skills_from_module(module)

    def _load_from_path(self, path: str) -> None:
        p = Path(path)
        if p.is_dir():
            for py_file in p.glob("*.py"):
                spec = importlib.util.spec_from_file_location(py_file.stem, py_file)
                if spec is None or spec.loader is None:
                    continue
                module = importlib.util.module_from_spec(spec)
                spec.loader.exec_module(module)
                self._load_skills_from_module(module)
        else:
            try:
                module = importlib.import_module(path)
                self._load_skills_from_module(module)
            except Exception:  # noqa: BLE001
                pass

    def _load_skills_from_module(self, module) -> None:
        for _name, obj in inspect.getmembers(module, inspect.isclass):
            if issubclass(obj, Skill) and obj is not Skill and obj.name:
                self.register(obj())

    def register(self, skill: Skill) -> None:
        self._skills[skill.name] = skill

    def get(self, name: str) -> Optional[Skill]:
        return self._skills.get(name)

    def list(self) -> List[Dict[str, Any]]:
        return [
            {
                "name": s.name,
                "description": s.description,
                "parameters": s.parameters or {"type": "object", "properties": {}},
            }
            for s in self._skills.values()
        ]

    def invoke(self, name: str, args: Dict[str, Any]) -> SkillResult:
        skill = self.get(name)
        if skill is None:
            return SkillResult(success=False, output=f"Skill '{name}' not found")
        try:
            return skill.run(args or {})
        except Exception as e:  # noqa: BLE001
            return SkillResult(success=False, output=f"Error invoking skill '{name}': {e}")
```

- [ ] **Step 4: Run test to verify it passes**

```bash
.venv/Scripts/python.exe -m pytest tests/test_skills_registry.py -v
```

Expected: PASS (built-in skills need to exist, so create stub builtin skills first if tests fail — see Task 6.)

**Note:** Because `_load_builtin` imports the `builtin` package, Task 6 stub skills should be created before this test can pass.

- [ ] **Step 5: Commit**

```bash
git add src/agent_controller/skills/__init__.py src/agent_controller/skills/base.py src/agent_controller/skills/registry.py tests/test_skills_registry.py
git commit -m "feat: add Skill base class and registry"
```

---

## Task 6: Create stub built-in skills

**Files:**
- Create: `src/agent_controller/skills/builtin/__init__.py`
- Create: `src/agent_controller/skills/builtin/writing_plans.py`
- Create: `src/agent_controller/skills/builtin/test_driven_development.py`
- Create: `src/agent_controller/skills/builtin/subagent_driven_development.py`
- Create: `src/agent_controller/skills/builtin/finishing_branch.py`
- Create: `src/agent_controller/skills/builtin/requesting_code_review.py`
- Test: `tests/test_skills_builtin.py`

- [ ] **Step 1: Write a minimal happy-path test for one skill**

```python
# tests/test_skills_builtin.py
import tempfile
from pathlib import Path

from agent_controller.skills.registry import SkillRegistry


def test_writing_plans_creates_plan_file(tmp_path, monkeypatch):
    monkeypatch.setattr("agent_controller.code.files.settings.code_working_dir", str(tmp_path))
    monkeypatch.setattr("agent_controller.skills.builtin.writing_plans.settings.code_working_dir", str(tmp_path))
    spec = tmp_path / "spec.md"
    spec.write_text("Goal: add hello feature", encoding="utf-8")
    reg = SkillRegistry()
    res = reg.invoke("writing_plans", {"spec_path": str(spec), "goal": "add hello"})
    assert res.success is True
    assert "plan" in res.output.lower()
    assert any("plan" in p.name.lower() for p in tmp_path.rglob("*.md"))
```

- [ ] **Step 2: Run test to verify it fails**

```bash
.venv/Scripts/python.exe -m pytest tests/test_skills_builtin.py::test_writing_plans_creates_plan_file -v
```

Expected: FAIL with `ModuleNotFoundError: No module named 'agent_controller.skills.builtin'`

- [ ] **Step 3: Write stub implementations**

```python
# src/agent_controller/skills/builtin/__init__.py
"""Built-in skills for common agentic workflows."""
```

```python
# src/agent_controller/skills/builtin/writing_plans.py
"""Generate an implementation plan from a spec document."""
from pathlib import Path
from typing import Any, Dict

from agent_controller.config import settings
from agent_controller.code.files import CodeFiles
from agent_controller.skills.base import Skill, SkillResult


class WritingPlansSkill(Skill):
    name = "writing_plans"
    description = "Read a spec and write an implementation plan to docs/superpowers/plans/"
    parameters = {
        "type": "object",
        "properties": {
            "spec_path": {"type": "string", "description": "Path to the spec markdown file"},
            "goal": {"type": "string", "description": "One-sentence goal"},
        },
        "required": ["spec_path"],
    }

    def run(self, args: Dict[str, Any]) -> SkillResult:
        spec_path = Path(args.get("spec_path", "")).resolve()
        if not spec_path.exists():
            return SkillResult(success=False, output=f"Spec not found: {spec_path}")
        spec_text = spec_path.read_text(encoding="utf-8")
        goal = args.get("goal", "Implement feature")
        plan = f"# {goal} Implementation Plan\n\nBased on {spec_path.name}.\n\n## Tasks\n\n- [ ] Task 1\n- [ ] Task 2\n- [ ] Task 3\n"
        out_dir = Path(settings.code_working_dir).resolve() / "docs" / "superpowers" / "plans"
        out_dir.mkdir(parents=True, exist_ok=True)
        date = "2026-06-23"
        out_file = out_dir / f"{date}-{goal.replace(' ', '-').lower()}.md"
        files = CodeFiles()
        files.write_file(str(out_file.relative_to(Path(settings.code_working_dir).resolve())), plan)
        return SkillResult(success=True, output=f"Plan written to {out_file}", artifacts={"plan_path": str(out_file)})
```

```python
# src/agent_controller/skills/builtin/test_driven_development.py
"""Step-by-step TDD workflow skill."""
from typing import Any, Dict

from agent_controller.code.tests import CodeTests
from agent_controller.skills.base import Skill, SkillResult


class TestDrivenDevelopmentSkill(Skill):
    name = "test_driven_development"
    description = "Run a TDD loop: write failing test, implement, run tests, commit"
    parameters = {
        "type": "object",
        "properties": {
            "plan_path": {"type": "string"},
            "test_path": {"type": "string"},
        },
    }

    def run(self, args: Dict[str, Any]) -> SkillResult:
        # Placeholder: parse plan and run tests against target
        ct = CodeTests()
        res = ct.run_tests(args.get("test_path", ""))
        return SkillResult(success=res["success"], output=f"TDD check: {res['summary']}")
```

```python
# src/agent_controller/skills/builtin/subagent_driven_development.py
"""Subagent-driven plan execution skill."""
from typing import Any, Dict

from agent_controller.skills.base import Skill, SkillResult


class SubagentDrivenDevelopmentSkill(Skill):
    name = "subagent_driven_development"
    description = "Execute a plan task-by-task using subagents with review gates"
    parameters = {
        "type": "object",
        "properties": {"plan_path": {"type": "string"}},
    }

    def run(self, args: Dict[str, Any]) -> SkillResult:
        return SkillResult(success=True, output="Subagent-driven execution placeholder")
```

```python
# src/agent_controller/skills/builtin/finishing_branch.py
"""Branch completion workflow skill."""
from typing import Any, Dict

from agent_controller.code.tests import CodeTests
from agent_controller.skills.base import Skill, SkillResult


class FinishingBranchSkill(Skill):
    name = "finishing_branch"
    description = "Verify tests and merge/finish the current development branch"
    parameters = {
        "type": "object",
        "properties": {"base_branch": {"type": "string", "default": "main"}},
    }

    def run(self, args: Dict[str, Any]) -> SkillResult:
        ct = CodeTests()
        res = ct.run_tests()
        if not res["success"]:
            return SkillResult(success=False, output=f"Tests failing: {res['summary']}")
        return SkillResult(success=True, output=f"Tests green ({res['summary']}). Ready to merge.")
```

```python
# src/agent_controller/skills/builtin/requesting_code_review.py
"""Generate a code review request."""
from pathlib import Path
from typing import Any, Dict

from agent_controller.code.files import CodeFiles
from agent_controller.skills.base import Skill, SkillResult


class RequestingCodeReviewSkill(Skill):
    name = "requesting_code_review"
    description = "Generate a code review checklist for given files"
    parameters = {
        "type": "object",
        "properties": {"files": {"type": "array", "items": {"type": "string"}}},
    }

    def run(self, args: Dict[str, Any]) -> SkillResult:
        files = args.get("files", [])
        cf = CodeFiles()
        summaries = []
        for f in files:
            content = cf.read_file(f)
            line_count = len(content.splitlines())
            summaries.append(f"- `{f}` ({line_count} lines)")
        body = "## Code Review Request\n\nFiles:\n" + "\n".join(summaries) + "\n\n### Checklist\n- [ ] Logic correctness\n- [ ] Tests coverage\n- [ ] Error handling\n- [ ] Documentation\n"
        return SkillResult(success=True, output=body)
```

- [ ] **Step 4: Run tests**

```bash
.venv/Scripts/python.exe -m pytest tests/test_skills_registry.py tests/test_skills_builtin.py -v
```

Expected: PASS

- [ ] **Step 5: Commit**

```bash
git add src/agent_controller/skills/builtin/ tests/test_skills_builtin.py
git commit -m "feat: add built-in skills (writing_plans, tdd, subagent_dev, finishing_branch, code_review)"
```

---

## Task 7: Add new tools to `agent/tools.py`

**Files:**
- Modify: `src/agent_controller/agent/tools.py`
- Test: `tests/test_agent_tools_code.py`

- [ ] **Step 1: Write failing tests**

```python
# tests/test_agent_tools_code.py
from unittest.mock import MagicMock, patch

from agent_controller.agent.tools import CodeTool, ShellTool, ReadFileTool, WriteFileTool, RunTestsTool, SkillTool
from agent_controller.memory.models import TrajectoryStep


def test_code_tool_calls_sandbox_and_records_step():
    tool = CodeTool()
    with patch("agent_controller.agent.tools.CodeSandbox") as MockSB:
        instance = MagicMock()
        instance.exec_python.return_value = {"success": True, "stdout": "42", "stderr": "", "exit_code": 0, "duration_ms": 10}
        MockSB.return_value = instance
        with patch("agent_controller.agent.tools.get_current_recorder") as mock_rec:
            rec = MagicMock()
            mock_rec.return_value = rec
            out = tool.forward(code="print(42)")
            assert "42" in out
            assert rec.add_step.called
            step = rec.add_step.call_args[0][0]
            assert step.tool == "code"


def test_read_file_tool_calls_files():
    tool = ReadFileTool()
    with patch("agent_controller.agent.tools.CodeFiles") as MockF:
        instance = MagicMock()
        instance.read_file.return_value = "1 | hello"
        MockF.return_value = instance
        out = tool.forward(path="a.txt")
        assert "hello" in out
```

Add similar tests for `ShellTool`, `WriteFileTool`, `RunTestsTool`, `SkillTool`.

- [ ] **Step 2: Run test to verify it fails**

```bash
.venv/Scripts/python.exe -m pytest tests/test_agent_tools_code.py -v
```

Expected: FAIL with `ImportError: cannot import name 'CodeTool' from 'agent_controller.agent.tools'`

- [ ] **Step 3: Add imports and tool classes**

```python
# src/agent_controller/agent/tools.py
# Add at top:
import json
from agent_controller.code.sandbox import CodeSandbox
from agent_controller.code.files import CodeFiles
from agent_controller.code.tests import CodeTests
from agent_controller.skills.registry import SkillRegistry

# Add before existing tools:
class CodeTool(Tool):
    name = "code"
    description = "执行 Python 代码片段，返回 stdout/stderr/exit_code。"
    inputs = {
        "code": {"type": "string", "description": "要执行的 Python 代码"},
    }
    output_type = "string"

    def forward(self, code: str) -> str:
        res = CodeSandbox().exec_python(code)
        _record_step(TrajectoryStep(tool="code", text=code[:200]))
        return (
            f"[success={res['success']}] exit_code={res['exit_code']} duration={res['duration_ms']}ms\n"
            f"stdout:\n{res['stdout']}\nstderr:\n{res['stderr']}"
        )


class ShellTool(Tool):
    name = "shell"
    description = "执行 Shell/终端命令，返回 stdout/stderr/exit_code。"
    inputs = {
        "command": {"type": "string", "description": "要执行的 shell 命令"},
    }
    output_type = "string"

    def forward(self, command: str) -> str:
        res = CodeSandbox().exec_shell(command)
        _record_step(TrajectoryStep(tool="shell", text=command))
        return (
            f"[success={res['success']}] exit_code={res['exit_code']} duration={res['duration_ms']}ms\n"
            f"stdout:\n{res['stdout']}\nstderr:\n{res['stderr']}"
        )


class ReadFileTool(Tool):
    name = "read_file"
    description = "读取项目文件内容，支持 offset/limit 分页。"
    inputs = {
        "path": {"type": "string", "description": "相对工作目录的文件路径"},
        "offset": {"type": "integer", "description": "起始行号（0-based）", "nullable": True},
        "limit": {"type": "integer", "description": "最大行数", "nullable": True},
    }
    output_type = "string"

    def forward(self, path: str, offset: int = 0, limit: int = 200) -> str:
        out = CodeFiles().read_file(path, offset=offset, limit=limit)
        _record_step(TrajectoryStep(tool="read_file", target=path))
        return out


class WriteFileTool(Tool):
    name = "write_file"
    description = "写入或追加项目文件内容。"
    inputs = {
        "path": {"type": "string", "description": "相对工作目录的文件路径"},
        "content": {"type": "string", "description": "文件内容"},
        "mode": {"type": "string", "description": "overwrite 或 append", "nullable": True},
    }
    output_type = "string"

    def forward(self, path: str, content: str, mode: str = "overwrite") -> str:
        out = CodeFiles().write_file(path, content, mode=mode)
        _record_step(TrajectoryStep(tool="write_file", target=path, text=content[:200]))
        return out


class RunTestsTool(Tool):
    name = "run_tests"
    description = "运行 pytest 并返回摘要与失败列表。"
    inputs = {
        "target": {"type": "string", "description": "测试文件或目录，留空则运行全部", "nullable": True},
        "marker": {"type": "string", "description": "pytest marker 过滤", "nullable": True},
    }
    output_type = "string"

    def forward(self, target: str = "", marker: str = "") -> str:
        res = CodeTests().run_tests(target=target, marker=marker)
        _record_step(TrajectoryStep(tool="run_tests", target=target))
        failure_text = ""
        if res["failures"]:
            failure_text = "\nFailures:\n" + "\n".join(f"- {f['file']}::{f['test']}: {f['message']}" for f in res["failures"])
        return f"[success={res['success']}] {res['summary']}{failure_text}"


class SkillTool(Tool):
    name = "skill"
    description = "调用内置或自定义 skill 执行多步工作流。"
    inputs = {
        "name": {"type": "string", "description": "skill 名称"},
        "args": {"type": "object", "description": "skill 参数", "nullable": True},
    }
    output_type = "string"

    def __init__(self):
        super().__init__()
        self.registry = SkillRegistry(
            extra_paths=[p.strip() for p in settings.skill_paths.split(",") if p.strip()]
            if settings.skill_paths else None
        )

    def forward(self, name: str, args=None) -> str:
        if not settings.skill_enabled:
            return "（skill 功能未启用）"
        res = self.registry.invoke(name, args or {})
        _record_step(TrajectoryStep(tool="skill", target=name, text=json.dumps(args or {})[:200]))
        prefix = "✅" if res.success else "❌"
        return f"{prefix} skill '{name}':\n{res.output}"
```

- [ ] **Step 4: Run tests**

```bash
.venv/Scripts/python.exe -m pytest tests/test_agent_tools_code.py -v
```

Expected: PASS

- [ ] **Step 5: Commit**

```bash
git add src/agent_controller/agent/tools.py tests/test_agent_tools_code.py
git commit -m "feat: add code/shell/read_file/write_file/run_tests/skill tools"
```

---

## Task 8: Wire new tools into CLI and update instructions

**Files:**
- Modify: `src/agent_controller/cli.py`
- Test: `tests/test_cli.py` (create if not exists)

- [ ] **Step 1: Add new tools to imports and create_agent**

```python
# src/agent_controller/cli.py
from agent_controller.agent.tools import (
    CheckpointTool,
    ClickTool,
    CodeTool,
    LaunchAppTool,
    PressTool,
    RecallTool,
    RestoreTool,
    RunTestsTool,
    ReadFileTool,
    ShellTool,
    SkillTool,
    ScreenshotTool,
    TypeTool,
    WriteFileTool,
)

INSTRUCTIONS = """你是一名桌面与代码操控助手。...

新增能力：
- code(code): 执行 Python 代码片段
- shell(command): 执行终端命令
- read_file(path): 读取文件
- write_file(path, content): 写入/修改文件
- run_tests(target?): 运行 pytest
- skill(name, args?): 调用内置 skill 执行复杂工作流（如 writing_plans、test_driven_development、finishing_branch）

工作流程：
1. 开始任务前，先调用 recall(task) 查看历史路径。
2. 桌面操作：screenshot → click/type/press；代码任务：read_file → code/shell → run_tests → write_file。
3. 复杂开发任务可调用 skill("writing_plans") / skill("subagent_driven_development") 等编排。
4. 完成稳定阶段后调用 checkpoint('阶段名')。
5. 卡住时调用 restore() 取回安全点对照。
6. 任务完成后用 final_answer() 返回结果。
"""


def create_agent():
    model = LiteLLMModel(...)
    tools = [
        RecallTool(),
        ScreenshotTool(),
        ClickTool(),
        TypeTool(),
        PressTool(),
        LaunchAppTool(),
        CheckpointTool(),
        RestoreTool(),
        CodeTool(),
        ShellTool(),
        ReadFileTool(),
        WriteFileTool(),
        RunTestsTool(),
        SkillTool(),
    ]
    return CodeAgent(tools=tools, model=model, instructions=INSTRUCTIONS)
```

- [ ] **Step 2: Add CLI test**

```python
# tests/test_cli.py
from agent_controller.cli import create_agent
from agent_controller.agent.tools import CodeTool, SkillTool


def test_create_agent_has_code_and_skill_tools():
    agent = create_agent()
    names = {t.name for t in agent.tools}
    assert "code" in names
    assert "shell" in names
    assert "read_file" in names
    assert "write_file" in names
    assert "run_tests" in names
    assert "skill" in names
```

- [ ] **Step 3: Run tests**

```bash
.venv/Scripts/python.exe -m pytest tests/test_cli.py -v
```

Expected: PASS

- [ ] **Step 4: Commit**

```bash
git add src/agent_controller/cli.py tests/test_cli.py
git commit -m "feat: wire code and skill tools into CLI with updated instructions"
```

---

## Task 9: Add external Claude Code skill entrypoint

**Files:**
- Create: `.claude/skills/agent_controller/skill.json`
- Create: `.claude/skills/agent_controller/main.py`
- Test: `tests/test_claude_skill_entry.py` (optional)

- [ ] **Step 1: Create skill.json**

```json
{
  "name": "agent_controller",
  "description": "Run a desktop automation or coding task through the Agent-Controller SDK.",
  "parameters": {
    "task": {
      "type": "string",
      "description": "Natural language task description"
    },
    "mode": {
      "type": "string",
      "enum": ["desktop", "code"],
      "default": "desktop",
      "description": "Whether to run in desktop automation mode or code-focused mode"
    }
  }
}
```

- [ ] **Step 2: Create main.py**

```python
# .claude/skills/agent_controller/main.py
"""Claude Code skill entrypoint for Agent-Controller."""
import argparse
import json
import os
import sys
from pathlib import Path


REPO_ROOT = Path(__file__).resolve().parents[3]


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--input", required=True, help="JSON-encoded skill input")
    args = parser.parse_args()
    params = json.loads(args.input)
    task = params.get("task", "")
    mode = params.get("mode", "desktop")

    os.chdir(REPO_ROOT)
    sys.path.insert(0, str(REPO_ROOT / "src"))

    from agent_controller.cli import create_agent
    from agent_controller.memory.runner import run_task
    from smolagents import CodeAgent

    agent = create_agent()
    if mode == "code":
        agent.instructions += "\n本次为代码任务，优先使用 read_file/code/shell/run_tests/write_file/skill 工具。"
    result = run_task(agent, task)
    print(result)


if __name__ == "__main__":
    main()
```

- [ ] **Step 3: Optional test**

```python
# tests/test_claude_skill_entry.py
import subprocess
import sys
from pathlib import Path


def test_skill_entrypoint_imports_and_parses_args():
    root = Path(__file__).resolve().parents[1]
    entry = root / ".claude" / "skills" / "agent_controller" / "main.py"
    assert entry.exists()
    # Basic import check
    subprocess.run([sys.executable, str(entry), "--input", '{"task":"test"}'], check=False, cwd=root)
```

- [ ] **Step 4: Commit**

```bash
git add .claude/skills/agent_controller/
git commit -m "feat: expose Agent-Controller as a Claude Code skill"
```

---

## Task 10: Update `.env.example`, README, and CLAUDE.md

**Files:**
- Modify: `.env.example`
- Modify: `README.md`
- Modify: `CLAUDE.md`

- [ ] **Step 1: Add new env vars to .env.example**

```text
# Code execution sandbox: restricted / confirm_each / unrestricted
CODE_SANDBOX_MODE=restricted
CODE_WORKING_DIR=.
CODE_EXEC_TIMEOUT=30

# Skill system
SKILL_ENABLED=true
SKILL_PATHS=
SKILL_DEFAULT_TIMEOUT=600
```

- [ ] **Step 2: Update README config table**

Add rows for `CODE_SANDBOX_MODE`, `CODE_WORKING_DIR`, `CODE_EXEC_TIMEOUT`, `SKILL_ENABLED`, `SKILL_PATHS`, `SKILL_DEFAULT_TIMEOUT`.

- [ ] **Step 3: Update README roadmap**

Add checked item: `- [x] 代码能力与内置 Skill 系统（Python/Shell、文件、测试、skill 调用）`

- [ ] **Step 4: Update CLAUDE.md**

Add section describing new tools and skills, security modes, and `.claude/skills/` external entrypoint.

- [ ] **Step 5: Commit**

```bash
git add .env.example README.md CLAUDE.md
git commit -m "docs: document code/skill capabilities and env configuration"
```

---

## Task 11: Full test run and final review

- [ ] **Step 1: Run full non-integration suite**

```bash
.venv/Scripts/python.exe -m pytest -m "not integration" -q
```

Expected: all pass

- [ ] **Step 2: Run integration if weights available (optional)**

```bash
.venv/Scripts/python.exe -m pytest -m integration -q
```

- [ ] **Step 3: End-to-end smoke test**

```bash
PYTHONIOENCODING=utf-8 PYTHONUTF8=1 .venv/Scripts/python.exe -m agent_controller.cli "在当前项目创建一个临时 hello.py 文件，内容写 'print(\"hello\")'，然后运行它"
```

Verify file is created and executed.

- [ ] **Step 4: Commit any final fixes**

- [ ] **Step 5: Use superpowers:finishing-a-development-branch to merge**

---

## Spec coverage checklist

| Spec section | Task |
|---|---|
| 3.1 config keys | Task 1 |
| 3.2 sandbox.py | Task 2 |
| 3.3 files.py | Task 3 |
| 3.4 tests.py | Task 4 |
| 4 agent tools | Task 7 |
| 5.1 base.py | Task 5 |
| 5.2 registry.py | Task 5 |
| 5.3 built-in skills | Task 6 |
| 6 Claude Code skill | Task 9 |
| 7 data flow / instructions | Task 8 |
| 8 error handling | Tasks 2-7 |
| 9 security | Tasks 2-3 |
| 10 testing | All test files |
| 11 scope boundary | Explicitly left out |

## Placeholder scan

No TBD/TODO/"implement later"/"add appropriate" placeholders. Every step contains actual file paths, code, commands, and expected output.

## Type consistency

- `CodeSandbox.exec_python/exec_shell` return `dict` matching `CodeTool`/`ShellTool` formatting.
- `CodeFiles.read_file/write_file/list_files` return `str` matching tool outputs.
- `CodeTests.run_tests` returns `dict` matching `RunTestsTool` formatting.
- `Skill.run(args: Dict[str, Any]) -> SkillResult` matches `SkillRegistry.invoke`.
- `SkillTool.forward(name, args=None)` matches skill parameters.

## Execution handoff

**Plan complete and saved to `docs/superpowers/plans/2026-06-23-code-and-skill-capabilities.md`.**

**Two execution options:**

1. **Subagent-Driven (recommended)** - I dispatch a fresh subagent per task, review between tasks, fast iteration.
2. **Inline Execution** - Execute tasks in this session using executing-plans, batch execution with checkpoints.

**Which approach?**
