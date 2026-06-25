"""Windows registry access via PowerShell PSDrive paths (HKCU:\\, HKLM:\\).
Read ops (get/list) are unguarded; write ops (set/delete) are gated at the
tool layer. Best-effort: returns error string / False on failure."""

from __future__ import annotations

from agent_controller.action.shell_ps import run_powershell


def reg_get(path: str, name: str) -> str:
    rc, out, err = run_powershell(
        f"(Get-ItemProperty -Path '{path}' -Name '{name}')."
        f"'{name}' 2>$null | Out-String"
    )
    return out.strip() if rc == 0 else f"Error: {err.strip() or 'registry get failed'}"


def reg_list(path: str) -> str:
    rc, out, err = run_powershell(f"Get-ChildItem -Path '{path}' | Out-String")
    return out.strip() if rc == 0 else f"Error: {err.strip() or 'registry list failed'}"


def reg_set(path: str, name: str, value: str, value_type: str = "String") -> bool:
    rc, _out, _err = run_powershell(
        f"Set-ItemProperty -Path '{path}' -Name '{name}' "
        f"-Value '{value}' -Type {value_type}"
    )
    return rc == 0


def reg_delete(path: str, name: str) -> bool:
    rc, _out, _err = run_powershell(
        f"Remove-ItemProperty -Path '{path}' -Name '{name}'"
    )
    return rc == 0
