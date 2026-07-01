import logging
from dataclasses import dataclass
from typing import List, Optional, Tuple

import numpy as np
from PIL import Image


logger = logging.getLogger(__name__)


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


class PaddleOCREngine(BaseOCREngine):
    def __init__(self, force_device: Optional[str] = None):
        self._ocr = None
        self._force_device = force_device

    def _resolve_device(self) -> str:
        """Resolve the OCR device from settings, degrading to CPU when no GPU.

        ``cpu`` forces CPU. ``auto``/``gpu`` use the GPU only when a CUDA-enabled
        paddle build with a visible device is present; otherwise they fall back
        to CPU (a forced ``gpu`` logs a warning on fallback). Best-effort — any
        probe failure is treated as "no GPU".
        """
        from agent_controller.config import settings

        pref = getattr(settings, "ocr_device", "auto")
        if pref == "cpu":
            return "cpu"
        has_cuda = False
        try:
            import paddle

            if paddle.is_compiled_with_cuda():
                try:
                    has_cuda = paddle.device.cuda.device_count() > 0
                except Exception:  # noqa: BLE001 - count probe is best-effort
                    has_cuda = True
        except Exception:  # noqa: BLE001 - paddle import/probe failure => CPU
            has_cuda = False
        if not has_cuda and pref == "gpu":
            import logging

            logging.getLogger(__name__).warning(
                "ocr_device=gpu requested but no CUDA paddle/GPU available; using CPU"
            )
        return "gpu" if has_cuda else "cpu"

    def _lazy_init(self):
        if self._ocr is None:
            import os
            import sys
            import types
            # Disable PaddlePaddle's new PIR executor and MKL-DNN to avoid
            # compatibility issues on Windows and reduce startup warnings.
            os.environ["FLAGS_enable_pir_api"] = "0"
            os.environ["FLAGS_use_mkldnn"] = "0"

            device = self._force_device or self._resolve_device()
            if device == "gpu":
                # Only ~free VRAM may be available (the vision servers hold the
                # rest), and paddle's default allocator pre-reserves a large
                # fraction up front, which would OOM. Force incremental
                # auto-growth so OCR takes only what it needs and can coexist.
                os.environ["FLAGS_allocator_strategy"] = "auto_growth"
                os.environ.setdefault("FLAGS_fraction_of_gpu_memory_to_use", "0")

            # PaddleX imports ``modelscope`` unconditionally at module load, and
            # modelscope imports ``torch``. On Windows, torch's bundled cuDNN 9.x
            # (cu118) collides *by DLL base name* with paddle-gpu's cuDNN 9.x
            # (cu126) once paddle adds its nvidia libs to the DLL search path —
            # the loader resolves torch's ``cudnn_cnn64_9.dll`` siblings against
            # paddle's incompatible set and raises ``OSError [WinError 127]``,
            # killing OCR before it starts. We never use modelscope (models are
            # cached locally / fetched via HuggingFace), so insert a lightweight
            # stub *before* importing paddleocr to keep torch out of this process.
            # Best-effort and only when neither is loaded yet: if torch is
            # already imported (e.g. an omniparser detector ran first) the stub
            # can't help and we leave both untouched.
            if "modelscope" not in sys.modules and "torch" not in sys.modules:
                stub = types.ModuleType("modelscope")
                stub.__path__ = []  # mark as a package so submodule imports miss cleanly
                sys.modules["modelscope"] = stub

            from paddleocr import PaddleOCR

            common = dict(
                lang="ch",
                use_doc_orientation_classify=False,
                use_doc_unwarping=False,
                use_textline_orientation=False,
            )
            try:
                # PaddleOCR 3.x: angle classification is now
                # ``use_textline_orientation``; the doc-scan preprocessing steps
                # are irrelevant for screenshots, so disable them to skip extra
                # model downloads and reduce latency. ``enable_mkldnn=False`` is
                # required on Windows — the 3.x PaddleX/PIR executor otherwise
                # hits an unimplemented onednn attribute conversion (the legacy
                # ``FLAGS_use_mkldnn`` env flag is ignored by this path).
                self._ocr = PaddleOCR(device=device, enable_mkldnn=False, **common)
            except Exception:
                # When force_device="gpu", do NOT fall back to CPU here; let the
                # auto-backend resolver catch the failure and try EasyOCR instead.
                if self._force_device == "gpu":
                    raise
                if device == "gpu":
                    logger.warning(
                        "PaddleOCR GPU init failed; falling back to CPU"
                    )
                try:
                    self._ocr = PaddleOCR(device="cpu", enable_mkldnn=False, **common)
                except TypeError:
                    # PaddleOCR 2.x signature.
                    self._ocr = PaddleOCR(use_angle_cls=True, lang="ch")

    def recognize(self, image: Image.Image) -> List[OCRResult]:
        self._lazy_init()
        arr = np.array(image)
        # PaddleOCR expects OpenCV (BGR) channel order; PIL gives us RGB.
        if arr.ndim == 3 and arr.shape[2] == 3:
            arr = np.ascontiguousarray(arr[:, :, ::-1])
        predict = getattr(self._ocr, "predict", None)
        if callable(predict):
            raw_results = predict(arr)
        else:
            raw_results = self._ocr.ocr(arr)
        return _parse_paddle_results(raw_results)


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

    Order: GPU PaddleOCR -> CPU EasyOCR -> Tesseract -> CPU PaddleOCR. The GPU
    paddle probe uses ``force_device="gpu"`` and therefore does *not* silently
    fall back to CPU inside PaddleOCREngine; if it raises (no CUDA, OOM, WinError
    127 DLL collision, etc.) we jump to EasyOCR, then to the lightweight
    Tesseract fallback (skipped when ``pytesseract``/the tesseract binary are
    absent), keeping the CPU paddle path last.

    Returns ``(engine, probed)``. ``probed`` is ``True`` when the returned engine
    survived construction + a probe inference; ``False`` only for the absolute
    fallback (all candidates failed), so callers can avoid memoizing a known-bad
    engine.
    """
    candidates = [
        ("paddleocr-gpu", lambda: PaddleOCREngine(force_device="gpu")),
        ("easyocr-cpu", EasyOCREngine),
        ("tesseract-cpu", TesseractEngine),
        ("paddleocr-cpu", lambda: PaddleOCREngine(force_device="cpu")),
    ]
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

    ``backend`` can be ``"auto"`` (default), ``"paddleocr"``, ``"easyocr"``, or
    ``"tesseract"``. ``"auto"`` probes GPU PaddleOCR, then CPU EasyOCR, then
    Tesseract, then CPU PaddleOCR, and caches the first survivor so the heavy
    model cold start happens once. If all candidates fail, the fallback engine is
    returned but *not* cached, so the next call retries rather than permanently
    memoizing a broken engine.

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
    else:
        engine = PaddleOCREngine()
    _ENGINE_CACHE[backend] = engine
    return engine
