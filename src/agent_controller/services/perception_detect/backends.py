"""Detector backend implementations used by the perception_detect service.

These backends are intentionally kept in the service package so the standalone
``perception_detect`` venv does not need to import the full ``agent_controller``
package. The main process will route to the service client in a later phase.
"""
import json
import logging
import os
import subprocess
import tempfile
from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

from PIL import Image

logger = logging.getLogger(__name__)


@dataclass
class UIElement:
    """Lightweight service-side UI element (mirrors ``perception.detector``)."""

    type: str
    bbox: Tuple[int, int, int, int]
    confidence: float
    text: str = ""
    state: str = ""
    parent_id: Optional[str] = None
    meta: Dict[str, Any] = field(default_factory=dict)


class BaseDetector(ABC):
    """Interface for UI element detectors."""

    @abstractmethod
    def detect(self, image: Image.Image) -> List[UIElement]:
        ...


@dataclass
class Detection:
    bbox: Tuple[int, int, int, int]  # (left, top, width, height) in pixels
    confidence: float


def _yolo_xyxy_to_bbox(
    xyxy: Tuple[float, float, float, float], img_w: int, img_h: int
) -> Tuple[int, int, int, int]:
    """Convert normalized YOLO xyxy (0..1) to pixel (left, top, width, height)."""
    x1, y1, x2, y2 = xyxy
    left = int(x1 * img_w)
    top = int(y1 * img_h)
    right = int(x2 * img_w)
    bottom = int(y2 * img_h)
    return (left, top, right - left, bottom - top)


class IconDetector:
    """Raw YOLOv8 (OmniParser icon_detect) detector with lazy loading.

    Loads ``weights/icon_detect/model.pt`` on first ``detect`` call. Requires
    the ``ultralytics`` package; raises a clear RuntimeError when the package
    or weights are missing. This is a low-level detector that returns raw
    ``Detection`` objects; it is intentionally not a ``BaseDetector`` subclass.
    """

    def __init__(self, weights_path: str, device: str = "cpu", conf: float = 0.05):
        self.weights_path = weights_path
        self.device = device
        self.conf = conf
        self._model: Optional[object] = None

    def _load(self) -> object:
        if not os.path.exists(self.weights_path):
            raise RuntimeError(
                f"icon_detect weights not found at {self.weights_path}. "
                "Run scripts/download_omniparser_weights.py first."
            )
        try:
            from ultralytics import YOLO
        except ImportError as exc:
            raise RuntimeError(
                "ultralytics is required for the OmniParser detector backend. "
                "Install it with `pip install ultralytics`, or use "
                "DETECTOR_BACKEND=opencv as a fallback."
            ) from exc
        return YOLO(self.weights_path)

    def detect(self, image: Image.Image) -> List[Detection]:
        if self._model is None:
            self._model = self._load()
        img_w, img_h = image.size
        results = self._model.predict(
            image, conf=self.conf, device=self.device, verbose=False
        )
        detections: List[Detection] = []
        for r in results:
            boxes = getattr(r, "boxes", None)
            if boxes is None or len(boxes) == 0:
                continue
            for box in boxes:
                # ultralytics provides normalized xyxy: box.xyxyn -> tensor (1,4)
                xyxy = tuple(float(v) for v in box.xyxyn[0].tolist())
                conf = float(box.conf[0]) if box.conf is not None else 0.0
                detections.append(
                    Detection(
                        bbox=_yolo_xyxy_to_bbox(xyxy, img_w, img_h),
                        confidence=conf,
                    )
                )
        return detections


# Default per-caption bbox timeout. A single icon crop is small; 120s is generous
# even on CPU.
_CAPTION_TIMEOUT = int(os.environ.get("CAPTION_WORKER_TIMEOUT", "120"))


def _find_worker_script() -> Optional[str]:
    if os.environ.get("CAPTION_WORKER_SCRIPT"):
        return os.environ["CAPTION_WORKER_SCRIPT"]
    if os.environ.get("AGENT_CONTROLLER_HOME"):
        return os.path.join(
            os.environ["AGENT_CONTROLLER_HOME"], "scripts", "caption_worker.py"
        )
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
        candidate = (
            Path(os.environ["AGENT_CONTROLLER_HOME"])
            / "env-caption"
            / "Scripts"
            / "python.exe"
        )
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


class OpenCVDetector(BaseDetector):
    """Heuristic detector that finds clickable rectangular regions.

    Uses Canny edges + external contours to propose bounding boxes. Pure
    OpenCV, no model download. Lower precision than a trained detector but a
    zero-dependency default for getting a real screen into the SDK.
    """

    def __init__(
        self,
        min_width: int = 24,
        min_height: int = 16,
        max_area_ratio: float = 0.9,
        classify: bool = False,
    ):
        self.min_width = min_width
        self.min_height = min_height
        self.max_area_ratio = max_area_ratio
        self.classify = classify

    def _classify_shape(self, w: int, h: int) -> str:
        """Map a rectangle to a UI type using conservative geometry rules.

        Only promotes boxes with strong, unambiguous shapes; everything else
        stays ``element`` so a low-confidence guess never misleads the agent.
        ``input`` requires a longer aspect than ``button`` so the two wide
        cases stay disjoint (a 2:1 box is a button, a 5:1 box is an input).
        """
        if h <= 0:
            return "element"
        aspect = w / h

        # Button: short, wide-ish rectangle (typical push button).
        if 1.2 <= aspect <= 6.0 and 20 <= h <= 80:
            return "button"

        # Input: long, thin horizontal bar (text field / search box).
        if aspect >= 3.0 and 15 <= h <= 50:
            return "input"

        # Icon: roughly square and small.
        if 0.7 <= aspect <= 1.4 and w <= 80 and h <= 80:
            return "icon"

        return "element"

    def detect(self, image: Image.Image) -> List[UIElement]:
        import cv2
        import numpy as np

        rgb = np.asarray(image.convert("RGB"))
        gray = cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY)
        edges = cv2.Canny(gray, 50, 150)
        # Dilate so adjacent edges close into regions for external contours.
        kernel = np.ones((3, 3), np.uint8)
        dilated = cv2.dilate(edges, kernel, iterations=1)
        contours, _ = cv2.findContours(
            dilated, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE
        )

        img_area = rgb.shape[0] * rgb.shape[1]
        elements: List[UIElement] = []
        for c in contours:
            x, y, w, h = cv2.boundingRect(c)
            if w < self.min_width or h < self.min_height:
                continue
            if (w * h) > img_area * self.max_area_ratio:
                continue  # Skip boxes that cover nearly the whole screen.
            elem_type = self._classify_shape(w, h) if self.classify else "element"
            elements.append(
                UIElement(
                    type=elem_type,
                    bbox=(int(x), int(y), int(w), int(h)),
                    confidence=0.55 if elem_type != "element" else 0.5,
                    text="",
                    state="",
                    meta={},
                )
            )
        return elements


def _resolve_device(device: str) -> str:
    """Resolve "auto" to cuda when available, else cpu."""
    if device != "auto":
        return device
    try:
        import torch

        if torch.cuda.is_available():
            return "cuda"
    except Exception:  # noqa: BLE001
        pass
    return "cpu"


class OmniParserBackend(BaseDetector):
    """OmniParser v2 detector: YOLOv8 icon_detect + optional Florence-2 caption.

    Detection (YOLO) is always run; captioning (Florence-2) is optional and,
    if it fails, degrades to detection-only rather than failing the whole call.
    """

    def __init__(
        self,
        weights_dir: str,
        enable_caption: bool,
        device: str,
    ):
        resolved = _resolve_device(device)

        det_weights = os.path.join(weights_dir, "icon_detect", "model.pt")
        cap_weights = os.path.join(weights_dir, "icon_caption_florence")

        self.enable_caption = enable_caption
        self._detector = IconDetector(weights_path=det_weights, device=resolved)
        self._captioner: Optional[IconCaptioner] = None
        if enable_caption:
            self._captioner = IconCaptioner(weights_path=cap_weights, device=resolved)
        self._cap_weights = cap_weights
        self._device = resolved

    def detect(self, image: Image.Image) -> List[UIElement]:
        detections = self._detector.detect(image)
        if not detections:
            return []

        captions: List[str] = []
        if self.enable_caption:
            captioner = self._captioner
            if captioner is None:
                # Should not happen, but guard against partial init.
                captioner = IconCaptioner(
                    weights_path=self._cap_weights, device=self._device
                )
                self._captioner = captioner
            try:
                captions = captioner.caption(image, [d.bbox for d in detections])
            except Exception as exc:  # noqa: BLE001 - caption is best-effort
                logger.warning(
                    "Florence-2 captioning failed (%s); degrading to detection-only",
                    exc,
                )
                captions = []

        elements: List[UIElement] = []
        for i, d in enumerate(detections):
            text = captions[i] if i < len(captions) else ""
            elements.append(
                UIElement(
                    type="icon",
                    bbox=d.bbox,
                    confidence=d.confidence,
                    text=text,
                    state="",
                    meta={},
                )
            )
        return elements
