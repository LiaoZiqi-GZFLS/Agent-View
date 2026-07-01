import sys
from pathlib import Path
from unittest.mock import patch

import pytest

from scripts.build_bundle import render_template


def test_render_template_replaces_placeholders(tmp_path):
    src = tmp_path / "src.txt"
    dst = tmp_path / "dst.txt"
    src.write_text("hello {{NAME}} {{NUM}}", encoding="utf-8")
    render_template(src, dst, {"NAME": "world", "NUM": 42})
    assert dst.read_text(encoding="utf-8") == "hello world 42"


def test_copy_vision_assets_requires_env_vars(monkeypatch, tmp_path):
    from scripts.build_bundle import copy_vision_assets

    monkeypatch.delenv("VISION_GROUNDING_GGUF", raising=False)
    with pytest.raises(SystemExit):
        copy_vision_assets(tmp_path)
