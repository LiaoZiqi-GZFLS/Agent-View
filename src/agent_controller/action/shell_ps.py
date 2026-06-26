"""Shared PowerShell executor. Best-effort: subprocess failure → (1, "", err)."""

from __future__ import annotations

import subprocess
from typing import Tuple


def ps_escape(s: str) -> str:
    """Escape a string for embedding inside a single-quoted PowerShell literal.

    PowerShell escapes a single quote by doubling it. Callers that interpolate
    user/LLM-controlled strings into `'...'` must pass them through this, or a
    stray quote turns into a parse error (the command silently fails).
    """
    return (s or "").replace("'", "''")


def run_powershell(command: str, timeout: int = 30) -> Tuple[int, str, str]:
    """Run a PowerShell command; return (returncode, stdout, stderr)."""
    try:
        proc = subprocess.run(
            ["powershell", "-NoProfile", "-NonInteractive", "-Command", command],
            capture_output=True, text=True, timeout=timeout,
        )
        return proc.returncode, proc.stdout or "", proc.stderr or ""
    except Exception as e:  # noqa: BLE001
        return 1, "", str(e)
