import base64
import io
import json
import logging
import os
import queue
import subprocess
import sys
import threading
import weakref
from dataclasses import dataclass
from pathlib import Path
from typing import List, Optional, Tuple

import numpy as np
from PIL import Image


logger = logging.getLogger(__name__)


class OCRSubprocessError(RuntimeError):
    """Raised when the isolated PaddleOCR worker fails or times out."""


def _bbox_from_polygon(points):
    """Convert a polygon (list of [x, y] points) to an AABB bounding box (x, y, w, h)."""
    xs = [int(p[0]) for p in points]
    ys = [int(p[1]) for p in points]
    x, y = min(xs), min(ys)
    w, h = max(xs) - x, max(ys) - y
    return x, y, w, h


@dataclass
class OCRResult:
    text: str
    bbox: Tuple[int, int, int, int]
    confidence: float = 1.0


class BaseOCREngine:
    def recognize(self, image: Image.Image) -> List[OCRResult]:
        raise NotImplementedError


class EasyOCREngine(BaseOCREngine):
    def __init__(self, force_device: Optional[str] = None):
        self._reader = None
        # force_device is accepted for API symmetry; EasyOCR is always CPU here.
        self._force_device = force_device

    def _lazy_init(self):
        if self._reader is None:
            import easyocr
            self._reader = easyocr.Reader(['ch_sim', 'en'])

    def recognize(self, image: Image.Image) -> List[OCRResult]:
        self._lazy_init()
        arr = np.array(image)
        raw_results = self._reader.readtext(arr)
        results = []
        for bbox, text, conf in raw_results:
            x, y, w, h = _bbox_from_polygon(bbox)
            results.append(OCRResult(text=text, bbox=(x, y, w, h), confidence=float(conf)))
        return results


class TesseractEngine(BaseOCREngine):
    """Pure-CPU OCR via the Tesseract engine (through ``pytesseract``).

    Positioned as a lightweight CPU fallback between EasyOCR and CPU PaddleOCR
    in the auto probe order. Recognizes Simplified Chinese + English by default
    (``chi_sim+eng``). This is a thin wrapper — it needs both the ``pytesseract``
    Python package *and* a system ``tesseract`` binary on PATH; when either is
    missing, ``recognize`` raises and the auto resolver degrades to the next
    backend, so nothing is bundled and no hard dependency is introduced.
    """

    def __init__(self, force_device: Optional[str] = None, lang: str = "chi_sim+eng"):
        # force_device is accepted for API symmetry; Tesseract is always CPU.
        self._force_device = force_device
        self._lang = lang
        self._pytesseract = None

    def _lazy_init(self):
        if self._pytesseract is None:
            import pytesseract

            self._pytesseract = pytesseract

    def recognize(self, image: Image.Image) -> List[OCRResult]:
        self._lazy_init()
        pt = self._pytesseract
        data = pt.image_to_data(
            image, lang=self._lang, output_type=pt.Output.DICT
        )
        results: List[OCRResult] = []
        n = len(data.get("text", []))
        for i in range(n):
            text = (data["text"][i] or "").strip()
            if not text:
                continue
            try:
                conf = float(data["conf"][i])
            except (TypeError, ValueError):
                conf = -1.0
            if conf < 0:  # -1 marks non-text layout regions
                continue
            x = int(data["left"][i])
            y = int(data["top"][i])
            w = int(data["width"][i])
            h = int(data["height"][i])
            results.append(
                OCRResult(text=text, bbox=(x, y, w, h), confidence=conf / 100.0)
            )
        return results


def _to_list(value):
    """Coerce a numpy array (or array-like) to a plain Python list; pass through."""
    if value is None:
        return None
    tolist = getattr(value, "tolist", None)
    if callable(tolist):
        return tolist()
    return value


def _parse_paddle_results(raw) -> List[OCRResult]:
    """Parse PaddleOCR output into OCRResults, tolerant of 3.x and 2.x shapes.

    PaddleOCR 3.x ``.predict()`` / ``.ocr()`` returns a list of dict-like result
    objects with parallel ``rec_texts`` / ``rec_scores`` / ``rec_polys`` (or
    ``dt_polys``) lists. PaddleOCR 2.x ``.ocr()`` returned one nested list per
    image of ``[box, (text, score)]`` lines. Best-effort: missing/empty entries
    are skipped and nothing raises.
    """
    results: List[OCRResult] = []
    if not raw:
        return results

    for item in raw:
        if item is None:
            continue

        # 3.x: dict-like result object with parallel arrays.
        get = getattr(item, "get", None)
        if callable(get) and (get("rec_texts") is not None or get("dt_polys") is not None):
            texts = _to_list(item.get("rec_texts")) or []
            scores = _to_list(item.get("rec_scores"))
            polys = _to_list(item.get("rec_polys"))
            if polys is None:
                polys = _to_list(item.get("dt_polys")) or []
            n = min(len(texts), len(polys))
            for i in range(n):
                poly = _to_list(polys[i])
                x, y, w, h = _bbox_from_polygon(poly)
                score = float(scores[i]) if scores is not None and i < len(scores) else 1.0
                results.append(
                    OCRResult(text=str(texts[i]), bbox=(x, y, w, h), confidence=score)
                )
            continue

        # 2.x: a list of [box, (text, score)] lines for one image.
        if isinstance(item, (list, tuple)):
            for line in item:
                if line is None:
                    continue
                box, (text, score) = line
                x, y, w, h = _bbox_from_polygon(box)
                results.append(
                    OCRResult(text=str(text), bbox=(x, y, w, h), confidence=float(score))
                )
    return results


def _terminate_worker_proc(holder: List[Optional[subprocess.Popen]]) -> None:
    """Terminate a worker process held in a mutable container; used by finalizer."""
    proc = holder[0] if holder else None
    if proc is None or proc.poll() is not None:
        return
    try:
        proc.terminate()
        proc.wait(timeout=2)
    except Exception:  # noqa: BLE001 - cleanup best-effort
        try:
            proc.kill()
        except Exception:
            pass


class _PaddleWorkerClient:
    """Isolated-subprocess client for PaddleOCR.

    Spawns ``scripts/paddleocr_worker.py`` and communicates over NDJSON on
    stdin/stdout. Stderr is drained to the warning log. The worker is terminated
    when the client is garbage-collected or the process exits.
    """

    def __init__(self, device: str, timeout: float, python_exe: Optional[str] = None):
        self.device = device
        self.timeout = float(timeout)
        self.python_exe = python_exe or sys.executable
        self._proc: Optional[subprocess.Popen] = None
        self._queue: queue.Queue = queue.Queue()
        self._lock = threading.Lock()
        self._stdout_thread: Optional[threading.Thread] = None
        self._stderr_thread: Optional[threading.Thread] = None
        self._proc_holder: List[Optional[subprocess.Popen]] = [None]
        self._worker_script = self._find_worker_script()
        self._finalizer = weakref.finalize(
            self, _terminate_worker_proc, self._proc_holder
        )

    def _find_worker_script(self) -> str:
        paths = [
            # Editable / source layout
            Path(__file__).resolve().parents[3] / "scripts" / "paddleocr_worker.py",
            # Installed wheel/data-files layout
            Path(sys.prefix) / "agent_controller" / "scripts" / "paddleocr_worker.py",
        ]
        env_path = os.environ.get("AGENT_CONTROLLER_PADDLEOCR_WORKER")
        if env_path:
            paths.insert(0, Path(env_path))
        for p in paths:
            if p.exists():
                return str(p)
        raise OCRSubprocessError(
            f"Cannot find paddleocr_worker.py; searched: {[str(p) for p in paths]}"
        )

    def start(self) -> None:
        """Start the worker subprocess if it is not already running."""
        if self._proc is not None and self._proc.poll() is None:
            return
        self.terminate()
        q = queue.Queue()
        self._queue = q
        env = os.environ.copy()
        env.setdefault("PYTHONIOENCODING", "utf-8")
        try:
            self._proc = subprocess.Popen(
                [self.python_exe, self._worker_script, "--device", self.device],
                stdin=subprocess.PIPE,
                stdout=subprocess.PIPE,
                stderr=subprocess.PIPE,
                bufsize=0,
                env=env,
            )
        except Exception as exc:  # noqa: BLE001 - worker spawn best-effort
            raise OCRSubprocessError(f"Failed to start PaddleOCR worker: {exc}")
        self._proc_holder[0] = self._proc
        self._stdout_thread = threading.Thread(
            target=self._read_stdout, args=(q, self._proc.stdout), daemon=True
        )
        self._stderr_thread = threading.Thread(
            target=self._read_stderr, args=(self._proc.stderr,), daemon=True
        )
        self._stdout_thread.start()
        self._stderr_thread.start()

        # Ensure the worker has finished model initialization and is reading stdin.
        try:
            proc = self._proc
            if proc is None or proc.stdin is None:
                raise OCRSubprocessError("PaddleOCR worker is not available")
            proc.stdin.write(b'{"type":"ping"}\n')
            proc.stdin.flush()
            line = q.get(timeout=self.timeout)
            response = json.loads(line)
            if response.get("type") != "pong":
                raise OCRSubprocessError(
                    f"PaddleOCR worker did not respond to ping: {response!r}"
                )
        except Exception as exc:
            self.terminate()
            raise OCRSubprocessError(f"PaddleOCR worker initialization failed: {exc}")

    def _read_stdout(self, q: queue.Queue, stdout) -> None:
        try:
            for line in stdout:
                try:
                    decoded = line.decode("utf-8", errors="replace").strip()
                except Exception:  # noqa: BLE001
                    continue
                if decoded:
                    q.put(decoded)
        except Exception as exc:  # noqa: BLE001 - reader best-effort
            logger.debug("PaddleOCR worker stdout reader ended: %s", exc)

    def _read_stderr(self, stderr) -> None:
        try:
            for line in stderr:
                try:
                    decoded = line.decode("utf-8", errors="replace").rstrip("\n")
                except Exception:  # noqa: BLE001
                    continue
                if decoded:
                    logger.warning("[paddleocr-worker stderr] %s", decoded)
        except Exception as exc:  # noqa: BLE001 - reader best-effort
            logger.debug("PaddleOCR worker stderr reader ended: %s", exc)

    def _drain_queue(self) -> None:
        while not self._queue.empty():
            try:
                self._queue.get_nowait()
            except queue.Empty:
                break

    def _send(self, request: dict) -> dict:
        """Send one NDJSON request and return the parsed response dict."""
        payload = (json.dumps(request, ensure_ascii=False) + "\n").encode("utf-8")
        with self._lock:
            for attempt in range(2):
                try:
                    self.start()
                    proc = self._proc
                    if proc is None or proc.stdin is None:
                        raise OCRSubprocessError("PaddleOCR worker is not available")
                    proc.stdin.write(payload)
                    proc.stdin.flush()
                    for _ in range(3):
                        line = self._queue.get(timeout=self.timeout)
                        try:
                            return json.loads(line)
                        except json.JSONDecodeError:
                            logger.warning(
                                "Skipping non-JSON line from PaddleOCR worker: %r", line
                            )
                    raise OCRSubprocessError(
                        "No valid JSON response from PaddleOCR worker"
                    )
                except queue.Empty:
                    logger.warning(
                        "PaddleOCR worker request timed out (attempt %d)", attempt + 1
                    )
                    self.terminate()
                    self._drain_queue()
                    if attempt == 0:
                        continue
                    raise OCRSubprocessError(
                        "PaddleOCR worker request timed out after retry"
                    )
                except (BrokenPipeError, OSError) as exc:
                    logger.warning(
                        "PaddleOCR worker pipe error: %s (attempt %d)", exc, attempt + 1
                    )
                    self.terminate()
                    self._drain_queue()
                    if attempt == 0:
                        continue
                    raise OCRSubprocessError(
                        f"PaddleOCR worker pipe error: {exc}"
                    )

    def ocr(self, image: Image.Image) -> List[OCRResult]:
        """Run OCR on a PIL image through the worker and return OCRResults."""
        buf = io.BytesIO()
        image.save(buf, format="PNG")
        b64_image = base64.b64encode(buf.getvalue()).decode("ascii")
        response = self._send({"type": "ocr", "image": b64_image})
        if response.get("type") == "error":
            raise OCRSubprocessError(
                response.get("error", "unknown PaddleOCR worker error")
            )
        if response.get("type") != "ocr":
            raise OCRSubprocessError(
                f"Unexpected response type from PaddleOCR worker: {response.get('type')!r}"
            )
        results: List[OCRResult] = []
        for item in response.get("results", []) or []:
            try:
                x, y, w, h = item["bbox"]
                results.append(
                    OCRResult(
                        text=str(item["text"]),
                        bbox=(int(x), int(y), int(w), int(h)),
                        confidence=float(item.get("confidence", 1.0)),
                    )
                )
            except Exception as exc:  # noqa: BLE001 - malformed item best-effort
                logger.debug("Skipping malformed worker OCR result: %s (%s)", item, exc)
        return results

    def ping(self) -> bool:
        """Send a ping and return True if a pong is received."""
        try:
            response = self._send({"type": "ping"})
            return response.get("type") == "pong"
        except Exception:  # noqa: BLE001 - ping best-effort
            return False

    def terminate(self) -> None:
        """Kill the worker process if it is still alive."""
        proc = self._proc
        stdout_thread = self._stdout_thread
        stderr_thread = self._stderr_thread
        self._proc = None
        self._stdout_thread = None
        self._stderr_thread = None
        self._proc_holder[0] = None
        if proc is None or proc.poll() is not None:
            return
        try:
            proc.terminate()
            proc.wait(timeout=2)
        except Exception:  # noqa: BLE001 - cleanup best-effort
            try:
                proc.kill()
            except Exception:
                pass
        for t in (stdout_thread, stderr_thread):
            if t is not None and t.is_alive():
                try:
                    t.join(timeout=1)
                except Exception:  # noqa: BLE001 - cleanup best-effort
                    pass


class PaddleOCREngine(BaseOCREngine):
    def __init__(self, force_device: Optional[str] = None):
        self._force_device = force_device
        self._client: Optional[_PaddleWorkerClient] = None

    def _resolve_device(self) -> str:
        """Resolve the OCR device from settings without importing paddle.

        ``cpu`` forces CPU. ``auto``/``gpu`` are passed to the worker, which
        performs the CUDA probe in isolation.
        """
        from agent_controller.config import settings

        pref = getattr(settings, "ocr_device", "auto")
        if self._force_device == "cpu" or pref == "cpu":
            return "cpu"
        return self._force_device or pref

    def _ensure_client(self) -> _PaddleWorkerClient:
        if self._client is None:
            from agent_controller.config import settings

            device = self._resolve_device()
            timeout = float(getattr(settings, "ocr_paddle_worker_timeout", 120))
            self._client = _PaddleWorkerClient(device=device, timeout=timeout)
        return self._client

    def recognize(self, image: Image.Image) -> List[OCRResult]:
        return self._ensure_client().ocr(image)


class ServicesOcrEngine(BaseOCREngine):
    """OCR engine that delegates recognition to the ``perception_ocr`` service.

    The service is discovered through ``ServiceRegistry`` and may be backed by
    either a local MCP server or a remote HTTP endpoint, depending on
    ``SERVICES_PERCEPTION_OCR_*`` configuration. If the service is unavailable,
    ``recognize`` raises ``ServiceUnavailableError`` and the auto backend resolver
    falls back to a local engine.
    """

    def __init__(
        self,
        backend: str = "auto",
        device: Optional[str] = None,
        lang: str = "chi_sim+eng",
    ):
        self.backend = backend
        self.device = device
        self.lang = lang

    def recognize(self, image: Image.Image) -> List[OCRResult]:
        # Lazy import to avoid pulling the services registry (and therefore the CLI
        # manager) into modules that only use local OCR backends.
        from agent_controller.services.registry import (
            ServiceRegistry,
            ServiceUnavailableError,
        )

        client = ServiceRegistry().get_client("perception_ocr")
        server_backend = self.backend if self.backend != "auto" else "paddleocr"
        try:
            resp = client.recognize(
                image,
                backend=server_backend,
                device=self.device or "auto",
                lang=self.lang,
            )
        except ServiceUnavailableError:
            raise
        except Exception as exc:  # noqa: BLE001
            raise ServiceUnavailableError(
                f"perception_ocr service call failed: {exc}"
            ) from exc
        return [
            OCRResult(text=r.text, bbox=r.bbox, confidence=r.confidence)
            for r in resp.results
        ]


class McpOCREngine(BaseOCREngine):
    """OCR engine that delegates recognition to the ``perception_ocr`` MCP server.

    This keeps the heavy OCR dependencies out of the main agent process. The MCP
    server is started by ``McpManager`` when ``mcp_perception_ocr_enabled`` is
    ``True``; if the server is unavailable, ``recognize`` raises
    ``McpBackendError`` and the auto backend resolver falls back to a local
    engine.

    .. deprecated::
        Use ``ServicesOcrEngine`` with ``SERVICES_PERCEPTION_OCR_ENABLED=true``
        instead. ``McpOCREngine`` is kept for backward compatibility with the
        legacy ``MCP_PERCEPTION_OCR_ENABLED`` flag.
    """

    def __init__(
        self,
        backend: str = "auto",
        device: Optional[str] = None,
        lang: str = "chi_sim+eng",
    ):
        self.backend = backend
        self.device = device
        self.lang = lang

    def recognize(self, image: Image.Image) -> List[OCRResult]:
        # Lazy import to avoid pulling the MCP client (and therefore the CLI
        # manager) into modules that only use local OCR backends.
        from agent_controller.perception.mcp_client import (
            McpBackendError,
            call_mcp_tool,
            decode_ocr_result,
            encode_image,
        )

        b64 = encode_image(image)
        # The MCP server does not accept "auto"; default to paddleocr there and
        # let its own device resolution pick GPU/CPU.
        server_backend = self.backend if self.backend != "auto" else "paddleocr"
        data = call_mcp_tool(
            "perception_ocr",
            "ocr_recognize",
            {
                "image": b64,
                "backend": server_backend,
                "device": self.device or "auto",
                "lang": self.lang,
            },
        )
        if not isinstance(data, list):
            raise McpBackendError(f"unexpected OCR response shape: {data!r}")
        return [decode_ocr_result(item) for item in data]


_ENGINE_CACHE: dict[str, BaseOCREngine] = {}


def _probe_engine(engine: BaseOCREngine) -> bool:
    """Force a lazy engine to initialize by running it on a tiny probe image.

    Returns True if the engine survives construction + one inference. This lets
    the auto backend pick the first healthy engine up front, so the agent loop
    never pays a cold-start timeout on a broken backend.
    """
    probe = Image.new("RGB", (32, 32), "white")
    try:
        engine.recognize(probe)
        return True
    except Exception as exc:  # noqa: BLE001 - probe is best-effort
        logger.warning("OCR engine probe failed: %s", exc)
        return False


def _resolve_auto_backend() -> tuple[BaseOCREngine, bool]:
    """Pick the first working OCR backend in priority order.

    Order: services OCR (when enabled) -> legacy MCP OCR (when enabled) -> GPU
    PaddleOCR -> CPU EasyOCR -> Tesseract -> CPU PaddleOCR. The GPU paddle probe
    uses ``force_device="gpu"`` and therefore does *not* silently fall back to
    CPU inside PaddleOCREngine; if it raises (no CUDA, OOM, WinError 127 DLL
    collision, etc.) we jump to EasyOCR, then to the lightweight Tesseract
    fallback (skipped when ``pytesseract``/the tesseract binary are absent),
    keeping the CPU paddle path last.

    Returns ``(engine, probed)``. ``probed`` is ``True`` when the returned engine
    survived construction + a probe inference; ``False`` only for the absolute
    fallback (all candidates failed), so callers can avoid memoizing a known-bad
    engine.
    """
    from agent_controller.config import settings

    candidates: list[tuple[str, ...]] = []
    if getattr(settings, "services_perception_ocr_enabled", False):
        candidates.append(("services-ocr", ServicesOcrEngine))
    if getattr(settings, "mcp_perception_ocr_enabled", False):
        candidates.append(("mcp-ocr", McpOCREngine))
    candidates.extend(
        [
            ("paddleocr-gpu", lambda: PaddleOCREngine(force_device="gpu")),
            ("easyocr-cpu", EasyOCREngine),
            ("tesseract-cpu", TesseractEngine),
            ("paddleocr-cpu", lambda: PaddleOCREngine(force_device="cpu")),
        ]
    )
    for name, factory in candidates:
        try:
            engine = factory()
            if _probe_engine(engine):
                logger.info("Auto-selected OCR backend: %s", name)
                return engine, True
        except Exception as exc:  # noqa: BLE001 - backend probe is best-effort
            logger.warning("OCR backend '%s' failed to initialize: %s", name, exc)
    logger.error(
        "All OCR backends failed; returning unprobed EasyOCREngine "
        "(will not be cached so the next call retries)"
    )
    return EasyOCREngine(), False


def get_ocr_engine(backend: str | None = None) -> BaseOCREngine:
    """Return a cached OCR engine instance based on the backend or settings.

    ``backend`` can be ``"auto"`` (default), ``"paddleocr"``, ``"easyocr"``,
    ``"tesseract"``, or ``"mcp"``. ``"auto"`` probes GPU PaddleOCR, then CPU
    EasyOCR, then Tesseract, then CPU PaddleOCR, and caches the first survivor so
    the heavy model cold start happens once. If all candidates fail, the fallback
    engine is returned but *not* cached, so the next call retries rather than
    permanently memoizing a broken engine.

    The engine is memoized per backend at module level so the heavy model is
    built only once per process — re-creating a ``PaddleOCREngine`` on every
    screenshot would rebuild the PP-OCRv6 models each call (a >30s cold start
    that trips the code-sandbox timeout). Call :func:`warmup_perception` once at
    startup to pay that cold start outside the agent loop.
    """
    from agent_controller.config import settings

    backend = backend or settings.ocr_backend
    cached = _ENGINE_CACHE.get(backend)
    if cached is not None:
        return cached
    if backend == "auto":
        engine, probed = _resolve_auto_backend()
        if probed:
            _ENGINE_CACHE[backend] = engine
        return engine
    if backend == "easyocr":
        engine: BaseOCREngine = EasyOCREngine()
    elif backend == "tesseract":
        engine = TesseractEngine()
    elif backend == "mcp":
        engine = McpOCREngine()
    else:
        engine = PaddleOCREngine()
    _ENGINE_CACHE[backend] = engine
    return engine
