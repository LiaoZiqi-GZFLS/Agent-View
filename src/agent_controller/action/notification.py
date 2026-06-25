"""Windows toast/balloon notification via PowerShell. Best-effort, no new deps."""

from __future__ import annotations

import sys

from agent_controller.action.shell_ps import run_powershell


def _escape(s: str) -> str:
    return (s or "").replace("'", "''")


def notify(title: str, message: str) -> bool:
    """Show a balloon notification. False on non-Windows or any failure."""
    if sys.platform != "win32":
        return False
    ps = (
        "Add-Type -AssemblyName System.Windows.Forms; "
        "$n = New-Object System.Windows.Forms.NotifyIcon; "
        "$n.Icon = [System.Drawing.SystemIcons]::Information; "
        "$n.Visible = $true; "
        f"$n.BalloonTipTitle = '{_escape(title)}'; "
        f"$n.BalloonTipText = '{_escape(message)}'; "
        "$n.ShowBalloonTip(5000); Start-Sleep -Milliseconds 200; $n.Dispose()"
    )
    try:
        rc, _out, _err = run_powershell(ps)
        return rc == 0
    except Exception:  # noqa: BLE001
        return False
