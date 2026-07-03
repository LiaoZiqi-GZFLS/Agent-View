"""Tests for vision_status skill."""
import json
from unittest.mock import patch

import pytest

from agent_controller.skills.builtin.vision_status_skill import VisionStatusSkill


@pytest.fixture
def skill():
    return VisionStatusSkill()


@pytest.fixture
def mock_settings(monkeypatch):
    """Provide a minimal settings object for tests."""
    class _Settings:
        vision_serve_host = "127.0.0.1"
        vision_base_url = ""
        grounding_uitars_base_url = ""
        vision_look_port = 8001
        vision_grounding_port = 8000
        vision_look_model_path = "/models/look.gguf"
        vision_grounding_model_path = "/models/ground.gguf"

    instance = _Settings()
    monkeypatch.setattr(
        "agent_controller.skills.builtin.vision_status_skill.settings", instance
    )
    return instance


def _models_response(model_id: str = "kimi-vl"):
    return json.dumps({"data": [{"id": model_id}]}).encode("utf-8")


def test_status_both_healthy(skill, mock_settings):
    def fake_urlopen(req, timeout=None):
        from io import BytesIO

        return BytesIO(_models_response("kimi-vl"))

    with patch(
        "agent_controller.skills.builtin._vision_serve_utils.urlopen", fake_urlopen
    ):
        result = skill.run({"backend": "both"})

    assert result.success is True
    assert "look" in result.output
    assert "grounding" in result.output
    assert "All checked backends are healthy" in result.output


def test_status_look_only(skill, mock_settings):
    def fake_urlopen(req, timeout=None):
        from io import BytesIO

        return BytesIO(_models_response("ui-tars"))

    with patch(
        "agent_controller.skills.builtin._vision_serve_utils.urlopen", fake_urlopen
    ):
        result = skill.run({"backend": "look"})

    assert result.success is True
    assert "look" in result.output
    assert "grounding" not in result.output


def test_status_unreachable_reports_failure(skill, mock_settings):
    with patch(
        "agent_controller.skills.builtin._vision_serve_utils.urlopen",
        side_effect=OSError("connection refused"),
    ):
        result = skill.run({"backend": "both"})

    assert result.success is False
    assert "unreachable" in result.output


def test_status_empty_models_response_is_unhealthy(skill, mock_settings):
    def fake_urlopen(req, timeout=None):
        from io import BytesIO

        return BytesIO(json.dumps({"data": []}).encode("utf-8"))

    with patch(
        "agent_controller.skills.builtin._vision_serve_utils.urlopen", fake_urlopen
    ):
        result = skill.run({"backend": "look"})

    assert result.success is False
    assert "empty or invalid" in result.output


def test_status_uses_configured_urls(skill, mock_settings):
    mock_settings.vision_base_url = "http://custom-look:9000/v1"
    mock_settings.grounding_uitars_base_url = "http://custom-ground:9001/v1"

    seen_urls = []

    def fake_urlopen(req, timeout=None):
        from io import BytesIO

        seen_urls.append(req if isinstance(req, str) else req.full_url)
        return BytesIO(_models_response())

    with patch(
        "agent_controller.skills.builtin._vision_serve_utils.urlopen", fake_urlopen
    ):
        result = skill.run({"backend": "both"})

    assert result.success is True
    assert any("custom-look" in str(u) for u in seen_urls)
    assert any("custom-ground" in str(u) for u in seen_urls)
