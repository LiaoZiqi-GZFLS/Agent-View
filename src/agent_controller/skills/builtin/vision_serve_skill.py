"""Start local llama-server instances for the look / grounding backends."""
import logging
from pathlib import Path
from typing import Any, Dict, List

from agent_controller.config import settings
from agent_controller.skills.base import Skill, SkillResult
from agent_controller.skills.builtin import _vision_serve_utils as _utils

logger = logging.getLogger(__name__)


class VisionServeSkill(Skill):
    name = "vision_serve"
    description = (
        "Start local llama-server instances for the look and/or grounding "
        "vision backends. Auto-selects free ports, health-checks the endpoints, "
        "updates runtime settings, and persists the result to a JSON file."
    )
    parameters = {
        "type": "object",
        "properties": {
            "backend": {
                "type": "string",
                "enum": ["look", "grounding", "both"],
                "default": "both",
                "description": "Which backend to start.",
            },
            "look_port": {
                "type": "integer",
                "description": "Optional override port for the look backend.",
                "nullable": True,
            },
            "grounding_port": {
                "type": "integer",
                "description": "Optional override port for the grounding backend.",
                "nullable": True,
            },
        },
    }

    def run(self, args: Dict[str, Any]) -> SkillResult:
        bin_path = _utils.find_llama_server_bin(settings.vision_serve_bin)
        if not bin_path:
            return SkillResult(
                success=False,
                output=(
                    "llama-server binary not found. "
                    "Set VISION_SERVE_BIN or ensure llama-server is on PATH."
                ),
            )

        backend_filter = args.get("backend", "both")
        host = settings.vision_serve_host
        timeout = settings.vision_serve_timeout
        ngl = settings.vision_serve_ngl
        ctx = settings.vision_serve_ctx
        extra = settings.vision_serve_extra_args

        spawned: List[Dict[str, Any]] = []

        try:
            if backend_filter in ("look", "both"):
                self._start_one(
                    name="look",
                    host=host,
                    configured_port=settings.vision_look_port,
                    override_port=args.get("look_port"),
                    model_path=settings.vision_look_model_path,
                    mmproj_path=settings.vision_look_mmproj_path,
                    bin_path=bin_path,
                    ngl=ngl,
                    ctx=ctx,
                    extra=extra,
                    timeout=timeout,
                    spawned=spawned,
                )

            if backend_filter in ("grounding", "both"):
                self._start_one(
                    name="grounding",
                    host=host,
                    configured_port=settings.vision_grounding_port,
                    override_port=args.get("grounding_port"),
                    model_path=settings.vision_grounding_model_path,
                    mmproj_path=settings.vision_grounding_mmproj_path,
                    bin_path=bin_path,
                    ngl=ngl,
                    ctx=ctx,
                    extra=extra,
                    timeout=timeout,
                    spawned=spawned,
                )
        except Exception as exc:  # noqa: BLE001
            self._cleanup(spawned)
            return SkillResult(
                success=False,
                output=f"Failed to start vision servers: {exc}",
            )

        config: Dict[str, Any] = {}
        for s in spawned:
            if s["name"] == "look":
                settings.vision_base_url = s["url"]
                config["look"] = {
                    "url": s["url"],
                    "pid": s["proc"].pid,
                    "port": s["port"],
                    "started_at": s["started_at"],
                }
            else:
                settings.grounding_uitars_base_url = s["url"]
                config["grounding"] = {
                    "url": s["url"],
                    "pid": s["proc"].pid,
                    "port": s["port"],
                    "started_at": s["started_at"],
                }

        # UiTarsExpert captures settings in __init__; reset the cached router so
        # the next ground_target() builds a fresh expert with the new base URL.
        try:
            from agent_controller.grounding import router

            router._ROUTER = None
        except Exception:  # noqa: BLE001
            pass

        _utils.write_serve_config(settings.vision_serve_config_path, config)

        lines = [
            f"Started {s['name']} backend at {s['url']} (pid {s['proc'].pid})"
            for s in spawned
        ]
        return SkillResult(
            success=True,
            output="\n".join(lines),
            artifacts={
                "config_path": settings.vision_serve_config_path,
                "pids": [s["proc"].pid for s in spawned],
            },
        )

    def _start_one(
        self,
        name: str,
        host: str,
        configured_port: int,
        override_port: Any,
        model_path: str,
        mmproj_path: str,
        bin_path: str,
        ngl: int,
        ctx: int,
        extra: str,
        timeout: float,
        spawned: List[Dict[str, Any]],
    ) -> None:
        """Start one backend and append its metadata to ``spawned``."""
        if not model_path or not Path(model_path).exists():
            raise RuntimeError(
                f"{name} model path not found: {model_path or 'not set'}"
            )
        if not mmproj_path or not Path(mmproj_path).exists():
            raise RuntimeError(
                f"{name} mmproj path not found: {mmproj_path or 'not set'}"
            )

        port = _utils.resolve_port(host, configured_port, override_port)
        url = f"http://{host}:{port}/v1"

        cmd = _utils.build_llama_server_command(
            bin=bin_path,
            model_path=model_path,
            mmproj_path=mmproj_path,
            host=host,
            port=port,
            ngl=ngl,
            ctx=ctx,
            extra_args=extra,
        )

        proc = _utils.spawn_server(cmd)

        ok, msg = _utils.wait_for_health(url, timeout)
        if not ok:
            raise RuntimeError(
                f"{name} server did not become healthy at {url}: {msg}"
            )

        spawned.append(
            {
                "name": name,
                "url": url,
                "port": port,
                "proc": proc,
                "started_at": _utils.utc_now_iso(),
            }
        )

    def _cleanup(self, spawned: List[Dict[str, Any]]) -> None:
        """Terminate any processes that were already spawned during a failure."""
        for s in spawned:
            _utils.terminate_process(s["proc"])
