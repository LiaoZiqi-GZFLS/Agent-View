"""Confirm-each gating for dangerous tools (Windows-MCP integration).

Dangerous tools (open PowerShell, registry write/delete, recursive file
delete, process kill) call ``require_confirm(description)`` *before* the
destructive op. Gated by ``settings.dangerous_tools_confirm``:

- ``False`` → trust the environment, always allow (no prompt).
- ``True`` (default) → route to the active confirmer. The CLI installs
  ``default_confirmer`` (interactive y/N). Tests inject a mock via
  ``set_confirmer``.

In a non-interactive process (MCP host / CI, ``stdin`` not a TTY) the
default confirmer *denies* so a destructive op never hangs waiting for
input — set ``DANGEROUS_TOOLS_CONFIRM=false`` to allow in trusted automation.

Best-effort: a confirmer that raises is treated as a denial.
"""

from __future__ import annotations

import sys
from contextvars import ContextVar
from typing import Callable

from agent_controller.config import settings

ConfirmFn = Callable[[str], bool]


def default_confirmer(description: str) -> bool:
    """Interactive CLI confirm. Non-TTY → deny (avoid hangs)."""
    try:
        if not sys.stdin.isatty():
            print(
                f"[confirm] 拒绝危险操作（非交互环境）：{description}\n"
                "          设 DANGEROUS_TOOLS_CONFIRM=false 可在可信环境放行。"
            )
            return False
        answer = input(f"[confirm] 执行危险操作？{description} [y/N] ").strip().lower()
        return answer in ("y", "yes")
    except Exception:  # noqa: BLE001 - any I/O error → deny
        return False


_confirmer: ContextVar[ConfirmFn] = ContextVar("_confirmer", default=default_confirmer)


def set_confirmer(fn: ConfirmFn):
    """Install a confirmer; returns a token for ``_confirmer.reset(token)``."""
    return _confirmer.set(fn)


def require_confirm(description: str) -> bool:
    """Return True iff the op may proceed.

    ``settings.dangerous_tools_confirm=False`` → always True. Otherwise ask
    the active confirmer; any error is a denial.
    """
    if not settings.dangerous_tools_confirm:
        return True
    try:
        return bool(_confirmer.get()(description))
    except Exception:  # noqa: BLE001 - confirmer failure → deny
        return False
