#!/usr/bin/env python3
"""Standalone, long-running PaddleOCR worker process.

Runs in an isolated Python interpreter so that PaddleOCR's bundled cuDNN DLLs
do not collide with PyTorch (loaded by the OmniParser detector in the main
process). Reads newline-delimited JSON requests from stdin and writes NDJSON
responses to stdout. All diagnostics go to stderr.

Request format (one JSON object per line):
    {"type": "ocr", "image": "<base64-encoded PNG>"}
    {"type": "ping"}

Response format:
    {"type": "ocr", "results": [{"text": "...", "bbox": [x, y, w, h], "confidence": 0.95}]}
    {"type": "pong"}
    {"type": "error", "error": "..."}

This worker intentionally does not import anything from ``agent_controller``
so that the parent process can safely run it without transitively importing
torch into the OCR interpreter.
"""
import argparse
import base64
import io
import json
import logging
import os
import sys
import types
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
from PIL import Image

logging.basicConfig(stream=sys.stderr, level=logging.INFO)
logger = logging.getLogger(__name__)


def _to_list(value: Any) -> Optional[List[Any]]:
    """Coerce a numpy array (or array-like) to a plain Python list; pass through."""
    if value is None:
        return None
    tolist = getattr(value, "tolist", None)
    if callable(tolist):
        return tolist()
    return value


def _bbox_from_polygon(points: List[Any]) -> Tuple[int, int, int, int]:
    """Convert a polygon (list of [x, y] points) to an AABB bounding box (x, y, w, h)."""
    xs: List[int] = []
    ys: List[int] = []
    for p in points:
        try:
            xs.append(int(p[0]))
            ys.append(int(p[1]))
        except Exception:
            continue
    if not xs or not ys:
        return (0, 0, 0, 0)
    x, y = min(xs), min(ys)
    w, h = max(xs) - x, max(ys) - y
    return x, y, w, h


def _parse_paddle_results(raw: Any) -> List[Dict[str, Any]]:
    """Parse PaddleOCR output, tolerant of 3.x and 2.x shapes.

    PaddleOCR 3.x ``.predict()`` / ``.ocr()`` returns a list of dict-like result
    objects with parallel ``rec_texts`` / ``rec_scores`` / ``rec_polys`` (or
    ``dt_polys``) lists. PaddleOCR 2.x ``.ocr()`` returned one nested list per
    image of ``[box, (text, score)]`` lines. Missing/empty entries are skipped.
    """
    results: List[Dict[str, Any]] = []
    if not raw:
        return results

    for item in raw:
        if item is None:
            continue

        # PaddleOCR 3.x: dict-like result object with parallel arrays.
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
                results.append({"text": str(texts[i]), "bbox": [x, y, w, h], "confidence": score})
            continue

        # PaddleOCR 2.x: a list of [box, (text, score)] lines for one image.
        if isinstance(item, (list, tuple)):
            for line in item:
                if line is None:
                    continue
                try:
                    box, (text, score) = line
                except Exception:
                    continue
                x, y, w, h = _bbox_from_polygon(box)
                results.append({"text": str(text), "bbox": [x, y, w, h], "confidence": float(score)})

    return results


def _resolve_device(pref: str) -> str:
    """Resolve the OCR device preference, degrading to CPU when no GPU.

    ``cpu`` forces CPU. ``auto``/``gpu`` use the GPU only when a CUDA-enabled
    paddle build with a visible device is present; otherwise they fall back
    to CPU (a forced ``gpu`` logs a warning on fallback).
    """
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
        logger.warning("device=gpu requested but no CUDA paddle/GPU available; using CPU")

    return "gpu" if has_cuda else "cpu"


def _init_ocr(device_pref: str) -> Any:
    """Construct and return a PaddleOCR instance.

    Applies the same environment flags and modelscope stubbing as the in-process
    ``PaddleOCREngine`` in ``agent_controller.perception.ocr``.
    """
    os.environ["FLAGS_enable_pir_api"] = "0"
    os.environ["FLAGS_use_mkldnn"] = "0"

    device = _resolve_device(device_pref)
    if device == "gpu":
        # Only free VRAM may be available; force incremental auto-growth so OCR
        # takes only what it needs and can coexist with vision servers.
        os.environ["FLAGS_allocator_strategy"] = "auto_growth"
        os.environ.setdefault("FLAGS_fraction_of_gpu_memory_to_use", "0")

    # Keep modelscope (and the torch it imports) out of this process to avoid
    # Windows cuDNN DLL collisions between torch and paddle-gpu.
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
        # PaddleOCR 3.x signature.
        ocr = PaddleOCR(device=device, enable_mkldnn=False, **common)
    except Exception:
        if device_pref == "gpu":
            raise
        if device == "gpu":
            logger.warning("PaddleOCR GPU init failed; falling back to CPU")
        try:
            ocr = PaddleOCR(device="cpu", enable_mkldnn=False, **common)
        except TypeError:
            # PaddleOCR 2.x signature.
            ocr = PaddleOCR(use_angle_cls=True, lang="ch")

    return ocr


def _ocr_image(ocr: Any, image: Image.Image) -> List[Dict[str, Any]]:
    """Run PaddleOCR on a PIL image and return parsed results."""
    arr = np.array(image)
    # PaddleOCR expects OpenCV (BGR) channel order; PIL gives us RGB.
    if arr.ndim == 3 and arr.shape[2] == 3:
        arr = np.ascontiguousarray(arr[:, :, ::-1])

    predict = getattr(ocr, "predict", None)
    if callable(predict):
        raw_results = predict(arr)
    else:
        raw_results = ocr.ocr(arr)

    return _parse_paddle_results(raw_results)


def _write_json(obj: Dict[str, Any]) -> None:
    """Write a JSON object to stdout as a single NDJSON line and flush."""
    try:
        data = (json.dumps(obj, ensure_ascii=False) + "\n").encode("utf-8")
        sys.stdout.buffer.write(data)
        sys.stdout.buffer.flush()
    except (BrokenPipeError, OSError):
        # Parent process exited; terminate the worker cleanly.
        sys.exit(0)


def _handle_request(ocr: Any, request: Dict[str, Any]) -> Dict[str, Any]:
    """Process one request dict and return a response dict."""
    req_type = request.get("type")

    if req_type == "ping":
        return {"type": "pong"}

    if req_type == "ocr":
        image_b64 = request.get("image")
        if not image_b64 or not isinstance(image_b64, str):
            return {"type": "error", "error": "ocr request missing 'image' base64 string"}

        try:
            image_bytes = base64.b64decode(image_b64)
            image = Image.open(io.BytesIO(image_bytes)).convert("RGB")
        except Exception as exc:  # noqa: BLE001
            return {"type": "error", "error": f"failed to decode image: {exc}"}

        try:
            results = _ocr_image(ocr, image)
            return {"type": "ocr", "results": results}
        except Exception as exc:  # noqa: BLE001
            return {"type": "error", "error": f"ocr failed: {exc}"}

    return {"type": "error", "error": f"unknown request type: {req_type!r}"}


def main(argv: Optional[List[str]] = None) -> int:
    parser = argparse.ArgumentParser(description="Standalone PaddleOCR worker")
    parser.add_argument(
        "--device",
        default="auto",
        choices=["cpu", "gpu", "auto"],
        help="OCR device preference (default: auto)",
    )
    args = parser.parse_args(argv)

    try:
        logger.info("Initializing PaddleOCR (device=%s)...", args.device)
        ocr = _init_ocr(args.device)
        logger.info("PaddleOCR initialized; waiting for requests on stdin")
    except KeyboardInterrupt:
        return 0
    except Exception as exc:  # noqa: BLE001
        logger.exception("Failed to initialize PaddleOCR")
        _write_json({"type": "error", "error": f"initialization failed: {exc}"})
        return 1

    try:
        for line in sys.stdin:
            line = line.strip()
            if not line:
                continue

            try:
                request = json.loads(line)
            except json.JSONDecodeError as exc:
                _write_json({"type": "error", "error": f"invalid JSON: {exc}"})
                continue

            if not isinstance(request, dict):
                _write_json({"type": "error", "error": "request must be a JSON object"})
                continue

            try:
                response = _handle_request(ocr, request)
            except Exception as exc:  # noqa: BLE001
                logger.exception("Unexpected error handling request")
                response = {"type": "error", "error": f"unexpected error: {exc}"}

            _write_json(response)
    except KeyboardInterrupt:
        return 0

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
