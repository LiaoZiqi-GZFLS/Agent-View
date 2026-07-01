import re
from pathlib import Path


def test_start_vision_templates_have_placeholders():
    template = Path("scripts/bundle_templates/start-vision.cmd").read_text(encoding="utf-8")
    assert "{{VISION_GROUNDING_GGUF}}" in template
    assert "{{VISION_LOOK_GGUF}}" in template
    assert "{{VISION_GROUNDING_MMPROJ}}" in template
    assert "{{VISION_LOOK_MMPROJ}}" in template


def test_agent_controller_cmd_uses_bundle_home():
    template = Path("scripts/bundle_templates/agent-controller.cmd").read_text(encoding="utf-8")
    assert "AGENT_CONTROLLER_HOME" in template
    assert "conda-unpack.exe" in template
    assert ".env.example" in template
