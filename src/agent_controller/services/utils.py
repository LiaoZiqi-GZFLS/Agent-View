"""Utilities for locating service virtualenvs and executables."""
import os
import subprocess
import sys
from pathlib import Path
from typing import Optional


DEFAULT_SERVICE_ENVS_DIR = Path("services")


def _is_windows() -> bool:
    return sys.platform == "win32"


def service_venv_dir(name: str, base_dir: Optional[Path] = None) -> Path:
    base = base_dir or DEFAULT_SERVICE_ENVS_DIR
    return Path(base) / f"env-{name}"


def find_service_python(name: str, base_dir: Optional[Path] = None) -> Optional[str]:
    """Return the Python interpreter for a service venv if it exists.

    When ``base_dir`` is omitted, checks the default project-local
    ``services/env-<name>/`` and, if ``AGENT_CONTROLLER_HOME`` is set, the
    bundled ``<home>/services/env-<name>/`` layout.
    """
    if base_dir is not None:
        candidates = [service_venv_dir(name, base_dir)]
    else:
        candidates = [service_venv_dir(name, DEFAULT_SERVICE_ENVS_DIR)]
        home = os.environ.get("AGENT_CONTROLLER_HOME")
        if home:
            candidates.append(service_venv_dir(name, Path(home) / "services"))
    for venv in candidates:
        if _is_windows():
            candidate = venv / "Scripts" / "python.exe"
        else:
            candidate = venv / "bin" / "python"
        if candidate.exists():
            return str(candidate.resolve())
    return None


def ensure_service_venv(
    name: str,
    service_root: Optional[Path] = None,
    base_dir: Optional[Path] = None,
    extras: str = "",
    project_root: Optional[Path] = None,
) -> str:
    """Create the service venv if missing and install the service dependencies.

    Services are implemented inside ``agent_controller.services.<name>`` but may
    be installed into an isolated venv. By default we install the editable
    ``agent-controller`` package with the appropriate OCR extras so the service
    module is available without duplicating packaging metadata.
    """
    venv = service_venv_dir(name, base_dir)
    python = find_service_python(name, base_dir)
    if python is not None:
        return python

    venv_python = str(venv / ("Scripts/python.exe" if _is_windows() else "bin/python"))
    subprocess.run(
        [sys.executable, "-m", "venv", str(venv), "--system-site-packages"],
        check=True,
    )

    pip = str(venv / ("Scripts/pip.exe" if _is_windows() else "bin/pip"))
    extras_str = f"[{extras}]" if extras else ""

    if project_root is None:
        # Default: repository root is three levels above this file
        # (src/agent_controller/services/utils.py -> repo root).
        project_root = Path(__file__).resolve().parents[3]
    install_target = str(project_root.resolve())

    subprocess.run(
        [pip, "install", "-e", f"{install_target}{extras_str}"],
        check=True,
    )
    return venv_python
