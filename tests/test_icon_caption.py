import json
import os
import sys
from pathlib import Path
from unittest.mock import patch

import pytest
from PIL import Image

from agent_controller.perception.detectors.icon_caption import IconCaptioner


def _fake_worker_script(captions):
    """Return a tiny Python script path that emulates the caption worker."""
    import tempfile

    code = (
        "import json, sys\n"
        "print(json.dumps({data}), end='')\n"
    ).format(data=json.dumps(captions))
    tmp = tempfile.NamedTemporaryFile("w", suffix=".py", delete=False)
    tmp.write(code)
    tmp.close()
    return tmp.name


def test_captioner_empty_bboxes_returns_empty(tmp_path):
    cap = IconCaptioner(weights_path=str(tmp_path / "nope"))
    img = Image.new("RGB", (100, 100), color="white")
    assert cap.caption(img, []) == []


def test_captioner_degrades_when_worker_unavailable(tmp_path):
    cap = IconCaptioner(weights_path=str(tmp_path / "nope"))
    img = Image.new("RGB", (100, 100), color="white")
    with patch.dict(os.environ, {"CAPTION_WORKER_PYTHON": ""}, clear=False):
        assert cap.caption(img, [(10, 10, 20, 20)]) == []


def test_captioner_degrades_when_worker_script_missing(tmp_path):
    cap = IconCaptioner(weights_path=str(tmp_path / "nope"))
    img = Image.new("RGB", (100, 100), color="white")
    with patch.dict(
        os.environ,
        {"CAPTION_WORKER_PYTHON": sys.executable, "CAPTION_WORKER_SCRIPT": ""},
        clear=False,
    ):
        assert cap.caption(img, [(10, 10, 20, 20)]) == []


def test_captioner_degrades_on_worker_nonzero_exit(tmp_path):
    cap = IconCaptioner(weights_path=str(tmp_path / "nope"))
    img = Image.new("RGB", (100, 100), color="white")
    # A script that exits 1 and prints invalid JSON.
    bad_script = tmp_path / "bad_worker.py"
    bad_script.write_text("import sys; sys.exit(1)\n", encoding="utf-8")
    with patch.dict(
        os.environ,
        {
            "CAPTION_WORKER_PYTHON": sys.executable,
            "CAPTION_WORKER_SCRIPT": str(bad_script),
        },
        clear=False,
    ):
        assert cap.caption(img, [(10, 10, 20, 20)]) == []


def test_captioner_returns_worker_output(tmp_path):
    weights = tmp_path / "icon_caption_florence"
    weights.mkdir()
    cap = IconCaptioner(weights_path=str(weights))
    img = Image.new("RGB", (100, 100), color="white")
    worker = _fake_worker_script(["关闭", "保存"])
    try:
        with patch.dict(
            os.environ,
            {
                "CAPTION_WORKER_PYTHON": sys.executable,
                "CAPTION_WORKER_SCRIPT": worker,
            },
            clear=False,
        ):
            assert cap.caption(img, [(0, 0, 10, 10), (10, 10, 20, 20)]) == ["关闭", "保存"]
    finally:
        os.unlink(worker)
