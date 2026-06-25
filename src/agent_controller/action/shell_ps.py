"""Shared PowerShell executor. Best-effort: subprocess failure → (1, "", err)."""

from __future__ import annotations

import subprocess
from typing import Tuple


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
