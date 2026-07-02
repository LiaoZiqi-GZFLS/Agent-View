"""Tests for the standalone PaddleOCR worker script.

These tests exercise ``scripts/paddleocr_worker.py`` in a real subprocess, but
with a fake ``paddleocr`` package injected via ``PYTHONPATH`` so no real model
weights or GPU are needed.
"""

import base64
import io
import json
import os
import subprocess
import sys
from pathlib import Path

from PIL import Image
import pytest


WORKER_SCRIPT = Path(__file__).resolve().parents[1] / "scripts" / "paddleocr_worker.py"


_FAKE_PADDLEOCR_PACKAGE = """
import os

class PaddleOCR:
    def __init__(self, device=None, enable_mkldnn=None, **kwargs):
        if device == "gpu" and os.environ.get("_FAKE_PADDLEOCR_GPU_FAIL"):
            raise RuntimeError("simulated GPU not available")
        self.device = device

    def predict(self, arr):
        # PaddleOCR 3.x dict-like result shape.
        return [{
            "rec_texts": ["Hello", "世界"],
            "rec_scores": [0.97, 0.88],
            "rec_polys": [
                [[10, 10], [60, 10], [60, 40], [10, 40]],
                [[70, 20], [110, 20], [110, 45], [70, 45]],
            ],
        }]
"""


@pytest.fixture
def fake_paddleocr_dir(tmp_path):
    pkg = tmp_path / "fakepaddle"
    pkg.mkdir()
    init = pkg / "paddleocr.py"
    init.write_text(_FAKE_PADDLEOCR_PACKAGE, encoding="utf-8")
    return pkg


def _worker_env(fake_pkg_dir):
    env = os.environ.copy()
    existing = env.get("PYTHONPATH", "")
    env["PYTHONPATH"] = str(fake_pkg_dir) + (os.pathsep + existing if existing else "")
    return env


def _start_worker(device, fake_pkg_dir):
    env = _worker_env(fake_pkg_dir)
    return subprocess.Popen(
        [sys.executable, str(WORKER_SCRIPT), "--device", device],
        stdin=subprocess.PIPE,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        bufsize=0,
        env=env,
    )


def _send(proc, obj):
    data = (json.dumps(obj, ensure_ascii=False) + "\n").encode("utf-8")
    proc.stdin.write(data)
    proc.stdin.flush()
    line = proc.stdout.readline()
    if not line:
        raise RuntimeError("worker closed stdout without responding")
    return json.loads(line.decode("utf-8", errors="replace"))


def _image_to_b64(image: Image.Image) -> str:
    buf = io.BytesIO()
    image.save(buf, format="PNG")
    return base64.b64encode(buf.getvalue()).decode("ascii")


@pytest.mark.parametrize("device", ["cpu", "auto"])
def test_worker_ocr_request_returns_results(device, fake_paddleocr_dir):
    """An OCR request gets a parsed, JSON-serializable response."""
    proc = _start_worker(device, fake_paddleocr_dir)
    try:
        image = Image.new("RGB", (100, 50), color="white")
        response = _send(proc, {"type": "ocr", "image": _image_to_b64(image)})

        assert response.get("type") == "ocr"
        results = response.get("results", [])
        assert len(results) == 2
        assert results[0]["text"] == "Hello"
        assert results[0]["bbox"] == [10, 10, 50, 30]
        assert results[0]["confidence"] == 0.97
        assert results[1]["text"] == "世界"
    finally:
        proc.terminate()
        proc.wait(timeout=5)


def test_worker_ping_request(fake_paddleocr_dir):
    """A ping request returns a pong response."""
    proc = _start_worker("cpu", fake_paddleocr_dir)
    try:
        response = _send(proc, {"type": "ping"})
        assert response == {"type": "pong"}
    finally:
        proc.terminate()
        proc.wait(timeout=5)


def test_worker_invalid_request_returns_error(fake_paddleocr_dir):
    """Unknown request types produce an error response, not a crash."""
    proc = _start_worker("cpu", fake_paddleocr_dir)
    try:
        response = _send(proc, {"type": "unknown"})
        assert response.get("type") == "error"
        assert "unknown request type" in response.get("error", "").lower()
    finally:
        proc.terminate()
        proc.wait(timeout=5)


def test_worker_missing_image_returns_error(fake_paddleocr_dir):
    """An OCR request without an image field returns a clear error."""
    proc = _start_worker("cpu", fake_paddleocr_dir)
    try:
        response = _send(proc, {"type": "ocr"})
        assert response.get("type") == "error"
        assert "missing 'image'" in response.get("error", "")
    finally:
        proc.terminate()
        proc.wait(timeout=5)


def test_worker_broken_image_returns_error(fake_paddleocr_dir):
    """A malformed base64/image payload returns an error response."""
    proc = _start_worker("cpu", fake_paddleocr_dir)
    try:
        response = _send(proc, {"type": "ocr", "image": "not-valid-base64!!!"})
        assert response.get("type") == "error"
        assert "failed to decode image" in response.get("error", "")
    finally:
        proc.terminate()
        proc.wait(timeout=5)


def test_worker_gpu_init_failure_propagates(fake_paddleocr_dir):
    """When --device gpu and initialization fails, the worker emits an error
    response and exits non-zero rather than hanging."""
    env = _worker_env(fake_paddleocr_dir)
    env["_FAKE_PADDLEOCR_GPU_FAIL"] = "1"
    proc = subprocess.Popen(
        [sys.executable, str(WORKER_SCRIPT), "--device", "gpu"],
        stdin=subprocess.PIPE,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        bufsize=0,
        env=env,
    )
    try:
        line = proc.stdout.readline()
        # The worker may exit before writing anything if import itself fails.
        if line:
            response = json.loads(line.decode("utf-8", errors="replace"))
            assert response.get("type") == "error"
        # It must not hang; give it a moment then assert a non-zero exit.
        try:
            proc.wait(timeout=10)
        except subprocess.TimeoutExpired:
            proc.terminate()
            proc.wait(timeout=5)
            pytest.fail("worker with --device gpu should have exited quickly")
        assert proc.returncode != 0
    finally:
        if proc.poll() is None:
            proc.terminate()
            proc.wait(timeout=5)
