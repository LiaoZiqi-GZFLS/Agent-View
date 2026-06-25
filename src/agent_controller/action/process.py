"""Process management via psutil (cross-platform). Best-effort: any error
returns an empty list / False rather than raising."""

from __future__ import annotations

from typing import List, Optional

import psutil


def list_processes(sort_by: str = "memory_percent") -> List[dict]:
    """Return [{pid, name, cpu_percent, memory_percent}, ...]."""
    out: List[dict] = []
    try:
        for p in psutil.process_iter(
            attrs=["pid", "name", "cpu_percent", "memory_percent"]
        ):
            info = dict(p.info)
            out.append({
                "pid": info.get("pid"),
                "name": info.get("name"),
                "cpu_percent": info.get("cpu_percent"),
                "memory_percent": info.get("memory_percent"),
            })
    except Exception:  # noqa: BLE001
        return out
    try:
        out.sort(key=lambda d: d.get(sort_by) or 0, reverse=True)
    except Exception:  # noqa: BLE001
        pass
    return out


def kill_process(pid: Optional[int] = None, name: Optional[str] = None) -> bool:
    """Terminate by pid or by name (first match). Returns True on success."""
    try:
        if pid is not None:
            psutil.Process(int(pid)).terminate()
            return True
        if name:
            for p in psutil.process_iter(attrs=["pid", "name"]):
                if (p.info.get("name") or "") == name:
                    p.terminate()
                    return True
        return False
    except Exception:  # noqa: BLE001
        return False
