import json
import logging
import os
import subprocess
import sys
import tempfile
from pathlib import Path
from typing import Dict, List, Optional, Tuple

from PIL import Image

logger = logging.getLogger(__name__)

# Default per-caption bbox timeout. A single icon crop is small; 120s is generous
# even on CPU.
_CAPTION_TIMEOUT = int(os.environ.get("CAPTION_WORKER_TIMEOUT", "120"))


def _find_worker_script() -> Optional[str]:
    if os.environ.get("CAPTION_WORKER_SCRIPT"):
        return os.environ["CAPTION_WORKER_SCRIPT"]
    if os.environ.get("AGENT_CONTROLLER_HOME"):
        return os.path.join(os.environ["AGENT_CONTROLLER_HOME"], "scripts", "caption_worker.py")
    try:
        import agent_controller

        repo_root = Path(agent_controller.__file__).resolve().parents[2]
        candidate = repo_root / "scripts" / "caption_worker.py"
        if candidate.exists():
            return str(candidate)
    except Exception:  # noqa: BLE001
        pass
    return None


def _find_worker_python() -> Optional[str]:
    if os.environ.get("CAPTION_WORKER_PYTHON"):
        return os.environ["CAPTION_WORKER_PYTHON"]
    if os.environ.get("AGENT_CONTROLLER_HOME"):
        candidate = Path(os.environ["AGENT_CONTROLLER_HOME"]) / "env-caption" / "Scripts" / "python.exe"
        if candidate.exists():
            return str(candidate)
    # Development fallback: a local env-caption/ next to the working directory.
    candidate = Path("env-caption") / "Scripts" / "python.exe"
    if candidate.exists():
        return str(candidate)
    return None


class IconCaptioner:
    """Florence-2 (OmniParser icon_caption) wrapper using a subprocess worker.

    The worker runs in an isolated ``env-caption/`` venv with
    ``transformers==4.49.0``, so the main environment can keep a modern
    transformers version. Any worker failure degrades to empty captions.
    """

    def __init__(self, weights_path: str, device: str = "cpu"):
        self.weights_path = weights_path
        self.device = device

    def caption(
        self, image: Image.Image, bboxes: List[Tuple[int, int, int, int]]
    ) -> List[str]:
        """Return a functional caption for each (left, top, width, height) bbox."""
        if not bboxes:
            return []

        python_exe = _find_worker_python()
        worker_script = _find_worker_script()
        if python_exe is None or worker_script is None:
            logger.warning(
                "Caption worker unavailable (python=%s, script=%s); skipping captioning.",
                python_exe,
                worker_script,
            )
            return []

        if not os.path.isdir(self.weights_path):
            logger.warning(
                "Caption weights not found at %s; skipping captioning. "
                "Run scripts/download_omniparser_weights.py --caption.",
                self.weights_path,
            )
            return []

        with tempfile.NamedTemporaryFile(suffix=".png", delete=False) as tmp:
            image.save(tmp.name, format="PNG")
            image_path = tmp.name

        try:
            proc = subprocess.run(
                [
                    python_exe,
                    worker_script,
                    "--image",
                    image_path,
                    "--bboxes-json",
                    json.dumps(bboxes),
                    "--weights",
                    self.weights_path,
                    "--device",
                    self.device,
                ],
                capture_output=True,
                text=True,
                check=False,
                timeout=_CAPTION_TIMEOUT,
            )
            if proc.returncode != 0:
                logger.warning(
                    "Caption worker exited %d: %s", proc.returncode, proc.stderr
                )
                return []

            try:
                result = json.loads(proc.stdout)
            except json.JSONDecodeError as exc:
                logger.warning("Caption worker returned invalid JSON: %s", exc)
                return []

            if isinstance(result, dict) and "error" in result:
                logger.warning("Caption worker reported error: %s", result["error"])
                return []

            if isinstance(result, list):
                return [str(c) for c in result]

            logger.warning("Unexpected caption worker output type: %s", type(result))
            return []
        except subprocess.TimeoutExpired:
            logger.warning("Caption worker timed out after %ss", _CAPTION_TIMEOUT)
            return []
        except Exception as exc:  # noqa: BLE001
            logger.warning("Caption worker invocation failed: %s", exc)
            return []
        finally:
            try:
                os.unlink(image_path)
            except OSError:
                pass
