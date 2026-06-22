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
