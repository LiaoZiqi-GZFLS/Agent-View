"""Shared helpers for the vision_status and vision_serve skills.

All helpers are lightweight and use only stdlib imports at module load time so
that importing the skills does not pull in litellm, paddle, or torch.
"""
import json
import logging
import platform
import shlex
import shutil
import socket
import subprocess
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple
from urllib.request import Request, urlopen

logger = logging.getLogger(__name__)


def find_llama_server_bin(configured_bin: str) -> Optional[str]:
    """Return the path to the llama-server binary.

    Prefer an explicitly configured path when it exists, otherwise look on PATH.
    """
    if configured_bin:
        p = Path(configured_bin)
        if p.exists():
            return str(p.resolve())
    return shutil.which("llama-server")


def is_port_free(host: str, port: int) -> bool:
    """Return True if the (host, port) can be bound right now."""
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as sock:
        sock.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
        try:
            sock.bind((host, port))
            return True
        except OSError:
            return False


def find_free_port(host: str) -> int:
    """Ask the OS for a free ephemeral port on ``host``."""
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as sock:
        sock.bind((host, 0))
        return int(sock.getsockname()[1])


def resolve_port(
    host: str, configured: int, override: Optional[int] = None
) -> int:
    """Pick a usable port.

    Priority: override parameter > configured default > OS-assigned free port.
    """
    if override is not None:
        if not is_port_free(host, override):
            raise RuntimeError(
                f"Requested port {override} is already in use on {host}"
            )
        return override
    if is_port_free(host, configured):
        return configured
    return find_free_port(host)


def _normalize_base_url(base_url: str) -> str:
    """Strip trailing slashes and ensure the OpenAI /v1 suffix is present."""
    url = base_url.rstrip("/")
    if not url.endswith("/v1"):
        url = url + "/v1"
    return url


def check_health(
    base_url: str, timeout: float = 10.0
) -> Tuple[bool, str, Optional[str]]:
    """GET /v1/models and return (ok, message, first_model_id)."""
    url = _normalize_base_url(base_url) + "/models"
    try:
        with urlopen(url, timeout=timeout) as resp:
            data = json.loads(resp.read().decode("utf-8"))
    except Exception as exc:  # noqa: BLE001
        return False, f"health check failed: {exc}", None

    models = data.get("data") if isinstance(data, dict) else None
    if not isinstance(models, list) or not models:
        return False, "empty or invalid /models response", None

    model_id = models[0].get("id") if isinstance(models[0], dict) else None
    return True, f"OK ({len(models)} models)", model_id


def smoke_test_chat(
    base_url: str, model_id: str, timeout: float = 10.0
) -> Tuple[bool, str]:
    """Run a cheap POST /v1/chat/completions smoke test."""
    url = _normalize_base_url(base_url) + "/chat/completions"
    payload = json.dumps(
        {
            "model": model_id,
            "messages": [{"role": "user", "content": "hi"}],
            "max_tokens": 1,
        },
        ensure_ascii=False,
    ).encode("utf-8")
    req = Request(
        url,
        data=payload,
        headers={"Content-Type": "application/json"},
        method="POST",
    )
    try:
        with urlopen(req, timeout=timeout) as resp:
            data = json.loads(resp.read().decode("utf-8"))
        if isinstance(data, dict) and data.get("choices"):
            return True, "chat completions smoke test OK"
        return False, "smoke test returned unexpected response"
    except Exception as exc:  # noqa: BLE001
        return False, f"smoke test failed: {exc}"


def wait_for_health(
    base_url: str, timeout: float, interval: float = 0.5
) -> Tuple[bool, str]:
    """Poll ``check_health`` until success or ``timeout`` seconds elapse."""
    deadline = time.time() + timeout
    last_msg = "not checked"
    while time.time() < deadline:
        ok, msg, _model_id = check_health(base_url, timeout=min(interval, 5.0))
        if ok:
            return True, msg
        last_msg = msg
        time.sleep(interval)
    return False, f"server did not become healthy within {timeout}s: {last_msg}"


def build_llama_server_command(
    bin: str,
    model_path: str,
    mmproj_path: str,
    host: str,
    port: int,
    ngl: int,
    ctx: int,
    extra_args: str,
) -> List[str]:
    """Build the argv list for launching llama-server."""
    cmd = [
        bin,
        "--model", str(model_path),
        "--mmproj", str(mmproj_path),
        "--ngl", str(ngl),
        "--ctx-size", str(ctx),
        "--host", host,
        "--port", str(port),
    ]
    if extra_args:
        cmd.extend(shlex.split(extra_args))
    return cmd


def spawn_server(cmd: List[str]) -> subprocess.Popen:
    """Spawn a detached llama-server subprocess.

    The child is detached from the agent's process group so it survives agent
    restarts and does not receive Ctrl-C meant for the agent.
    """
    kwargs: Dict[str, Any] = {
        "stdout": subprocess.DEVNULL,
        "stderr": subprocess.DEVNULL,
        "stdin": subprocess.DEVNULL,
        "close_fds": True,
    }
    if platform.system() == "Windows":
        kwargs["creationflags"] = (
            subprocess.DETACHED_PROCESS | subprocess.CREATE_NEW_PROCESS_GROUP
        )
    else:
        kwargs["start_new_session"] = True
    return subprocess.Popen(cmd, **kwargs)


def terminate_process(proc: Optional[subprocess.Popen]) -> None:
    """Gracefully terminate ``proc``; force-kill if it refuses."""
    if proc is None or proc.poll() is not None:
        return
    try:
        proc.terminate()
        proc.wait(timeout=5)
    except Exception:  # noqa: BLE001
        try:
            proc.kill()
        except Exception:
            pass


def write_serve_config(path: str, config: Dict[str, Any]) -> None:
    """Persist the launched-server metadata to JSON."""
    p = Path(path)
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text(json.dumps(config, ensure_ascii=False, indent=2), encoding="utf-8")


def load_serve_config(path: str) -> Optional[Dict[str, Any]]:
    """Load persisted server metadata, or None if missing/unreadable."""
    p = Path(path)
    if not p.exists():
        return None
    try:
        return json.loads(p.read_text(encoding="utf-8"))
    except Exception:  # noqa: BLE001
        return None


def utc_now_iso() -> str:
    """Return the current UTC time as an ISO-8601 string."""
    return datetime.now(timezone.utc).isoformat()
