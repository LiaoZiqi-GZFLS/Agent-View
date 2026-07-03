"""Check health of local vision backends (look / grounding)."""
from typing import Any, Dict

from agent_controller.config import settings
from agent_controller.skills.base import Skill, SkillResult
from agent_controller.skills.builtin._vision_serve_utils import (
    check_health,
    smoke_test_chat,
)


def _backend_url(configured_url: str, host: str, port: int) -> str:
    """Return the effective backend URL."""
    if configured_url:
        return configured_url.rstrip("/")
    return f"http://{host}:{port}/v1"


def _check_backend(
    label: str,
    base_url: str,
    model_path: str,
    timeout: float = 10.0,
) -> Dict[str, Any]:
    """Health-check one backend and return structured result."""
    lines = [f"### {label} backend", f"- URL: {base_url}"]
    lines.append(
        f"- Model path configured: {'yes' if model_path else 'no'} "
        f"({model_path or 'not set'})"
    )

    ok, msg, model_id = check_health(base_url, timeout=timeout)
    lines.append(f"- Reachable: {'yes' if ok else 'no'}")
    lines.append(f"- /models: {msg}")

    if ok and model_id:
        smoke_ok, smoke_msg = smoke_test_chat(base_url, model_id, timeout=timeout)
        lines.append(f"- Smoke test: {'OK' if smoke_ok else 'failed'} ({smoke_msg})")

    return {"ok": ok, "text": "\n".join(lines)}


class VisionStatusSkill(Skill):
    name = "vision_status"
    description = (
        "Check whether local vision backends (look / grounding) are healthy. "
        "Reports endpoint reachability, configured model paths, and optionally "
        "runs a cheap chat-completion smoke test."
    )
    parameters = {
        "type": "object",
        "properties": {
            "backend": {
                "type": "string",
                "enum": ["look", "grounding", "both"],
                "default": "both",
                "description": "Which backend to check.",
            },
        },
    }

    def run(self, args: Dict[str, Any]) -> SkillResult:
        backend = args.get("backend", "both")
        host = settings.vision_serve_host
        results = []

        if backend in ("look", "both"):
            url = _backend_url(
                settings.vision_base_url, host, settings.vision_look_port
            )
            results.append(
                _check_backend("look", url, settings.vision_look_model_path)
            )

        if backend in ("grounding", "both"):
            url = _backend_url(
                settings.grounding_uitars_base_url,
                host,
                settings.vision_grounding_port,
            )
            results.append(
                _check_backend(
                    "grounding", url, settings.vision_grounding_model_path
                )
            )

        all_ok = all(r["ok"] for r in results)
        summary = (
            "All checked backends are healthy."
            if all_ok
            else "One or more backends are unreachable."
        )
        output = (
            "# Vision Backend Status\n\n"
            + "\n\n".join(r["text"] for r in results)
            + f"\n\n## Summary\n{summary}"
        )
        return SkillResult(success=all_ok, output=output)
