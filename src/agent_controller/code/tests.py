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
