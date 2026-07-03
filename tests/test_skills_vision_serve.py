"""Tests for vision_serve skill."""
from pathlib import Path
from unittest.mock import MagicMock, patch

import pytest

from agent_controller.skills.builtin.vision_serve_skill import VisionServeSkill


@pytest.fixture
def skill():
    return VisionServeSkill()


@pytest.fixture
def mock_settings(monkeypatch, tmp_path):
    """Provide a minimal settings object and writable config path."""
    config_path = tmp_path / "vision_servers.json"
    # Dummy llama-server binary so find_llama_server_bin() succeeds in tests.
    dummy_bin = tmp_path / "llama-server"
    dummy_bin.write_text("dummy")

    class _Settings:
        vision_serve_bin = str(dummy_bin)
        vision_serve_host = "127.0.0.1"
        vision_serve_timeout = 30
        vision_serve_ngl = 99
        vision_serve_ctx = 4096
        vision_serve_extra_args = "--jinja"
        vision_serve_config_path = str(config_path)
        vision_look_port = 8001
        vision_look_model_path = ""
        vision_look_mmproj_path = ""
        vision_grounding_port = 8000
        vision_grounding_model_path = ""
        vision_grounding_mmproj_path = ""
        vision_base_url = ""
        grounding_uitars_base_url = ""

    instance = _Settings()
    monkeypatch.setattr(
        "agent_controller.skills.builtin.vision_serve_skill.settings", instance
    )
    return instance


def _make_dummy_files(tmp_path: Path, name: str) -> tuple[str, str]:
    model = tmp_path / f"{name}.gguf"
    mmproj = tmp_path / f"{name}.mmproj"
    model.write_text("dummy")
    mmproj.write_text("dummy")
    return str(model), str(mmproj)


def test_starts_look_only(skill, mock_settings, tmp_path):
    model_path, mmproj_path = _make_dummy_files(tmp_path, "look")
    mock_settings.vision_look_model_path = model_path
    mock_settings.vision_look_mmproj_path = mmproj_path

    fake_proc = MagicMock()
    fake_proc.pid = 12345
    fake_proc.poll.return_value = None

    with patch(
        "agent_controller.skills.builtin._vision_serve_utils.subprocess.Popen",
        return_value=fake_proc,
    ), patch(
        "agent_controller.skills.builtin._vision_serve_utils.wait_for_health",
        return_value=(True, "OK"),
    ), patch(
        "agent_controller.grounding.router._ROUTER",
        None,
        create=True,
    ):
        result = skill.run({"backend": "look"})

    assert result.success is True
    assert "look" in result.output
    assert "pid 12345" in result.output
    assert mock_settings.vision_base_url == "http://127.0.0.1:8001/v1"


def test_starts_both_backends(skill, mock_settings, tmp_path):
    look_model, look_mmproj = _make_dummy_files(tmp_path, "look")
    ground_model, ground_mmproj = _make_dummy_files(tmp_path, "ground")
    mock_settings.vision_look_model_path = look_model
    mock_settings.vision_look_mmproj_path = look_mmproj
    mock_settings.vision_grounding_model_path = ground_model
    mock_settings.vision_grounding_mmproj_path = ground_mmproj

    pids = [111, 222]

    def make_proc(*args, **kwargs):
        proc = MagicMock()
        proc.pid = pids.pop(0)
        proc.poll.return_value = None
        return proc

    with patch(
        "agent_controller.skills.builtin._vision_serve_utils.subprocess.Popen",
        side_effect=make_proc,
    ), patch(
        "agent_controller.skills.builtin._vision_serve_utils.wait_for_health",
        return_value=(True, "OK"),
    ), patch(
        "agent_controller.grounding.router._ROUTER",
        None,
        create=True,
    ):
        result = skill.run({"backend": "both"})

    assert result.success is True
    assert "look" in result.output
    assert "grounding" in result.output
    assert "pid 111" in result.output
    assert "pid 222" in result.output
    assert mock_settings.vision_base_url == "http://127.0.0.1:8001/v1"
    assert mock_settings.grounding_uitars_base_url == "http://127.0.0.1:8000/v1"


def test_missing_binary_returns_clear_error(skill, mock_settings):
    mock_settings.vision_serve_bin = ""
    with patch(
        "agent_controller.skills.builtin._vision_serve_utils.shutil.which",
        return_value=None,
    ):
        result = skill.run({"backend": "look"})

    assert result.success is False
    assert "llama-server binary not found" in result.output


def test_missing_model_path_fails_before_spawn(skill, mock_settings, tmp_path):
    mock_settings.vision_look_model_path = str(tmp_path / "missing.gguf")
    mock_settings.vision_look_mmproj_path = str(tmp_path / "missing.mmproj")

    with patch(
        "agent_controller.skills.builtin._vision_serve_utils.subprocess.Popen"
    ) as mock_popen:
        result = skill.run({"backend": "look"})

    assert result.success is False
    assert "model path not found" in result.output
    mock_popen.assert_not_called()


def test_failure_on_second_backend_cleans_up_first(skill, mock_settings, tmp_path):
    look_model, look_mmproj = _make_dummy_files(tmp_path, "look")
    ground_model, ground_mmproj = _make_dummy_files(tmp_path, "ground")
    mock_settings.vision_look_model_path = look_model
    mock_settings.vision_look_mmproj_path = look_mmproj
    mock_settings.vision_grounding_model_path = ground_model
    mock_settings.vision_grounding_mmproj_path = ground_mmproj

    procs = []

    def make_proc(*args, **kwargs):
        proc = MagicMock()
        proc.pid = len(procs) + 1
        proc.poll.return_value = None
        procs.append(proc)
        return proc

    def fake_wait(url, timeout):
        # First backend succeeds, second fails.
        return (len(procs) == 1, "OK" if len(procs) == 1 else "timeout")

    with patch(
        "agent_controller.skills.builtin._vision_serve_utils.subprocess.Popen",
        side_effect=make_proc,
    ), patch(
        "agent_controller.skills.builtin._vision_serve_utils.wait_for_health",
        side_effect=fake_wait,
    ):
        result = skill.run({"backend": "both"})

    assert result.success is False
    # The first spawned process should have been terminated during cleanup.
    procs[0].terminate.assert_called_once()


def test_port_override_is_respected(skill, mock_settings, tmp_path):
    model_path, mmproj_path = _make_dummy_files(tmp_path, "look")
    mock_settings.vision_look_model_path = model_path
    mock_settings.vision_look_mmproj_path = mmproj_path

    fake_proc = MagicMock()
    fake_proc.pid = 42
    fake_proc.poll.return_value = None

    captured_cmd = []

    def capture_popen(cmd, **kwargs):
        captured_cmd.extend(cmd)
        return fake_proc

    with patch(
        "agent_controller.skills.builtin._vision_serve_utils.subprocess.Popen",
        side_effect=capture_popen,
    ), patch(
        "agent_controller.skills.builtin._vision_serve_utils.wait_for_health",
        return_value=(True, "OK"),
    ), patch(
        "agent_controller.grounding.router._ROUTER",
        None,
        create=True,
    ):
        result = skill.run({"backend": "look", "look_port": 9123})

    assert result.success is True
    assert "--port" in captured_cmd
    assert captured_cmd[captured_cmd.index("--port") + 1] == "9123"
    assert mock_settings.vision_base_url == "http://127.0.0.1:9123/v1"


def test_writes_config_file(skill, mock_settings, tmp_path):
    model_path, mmproj_path = _make_dummy_files(tmp_path, "look")
    mock_settings.vision_look_model_path = model_path
    mock_settings.vision_look_mmproj_path = mmproj_path

    fake_proc = MagicMock()
    fake_proc.pid = 777
    fake_proc.poll.return_value = None

    with patch(
        "agent_controller.skills.builtin._vision_serve_utils.subprocess.Popen",
        return_value=fake_proc,
    ), patch(
        "agent_controller.skills.builtin._vision_serve_utils.wait_for_health",
        return_value=(True, "OK"),
    ), patch(
        "agent_controller.grounding.router._ROUTER",
        None,
        create=True,
    ):
        result = skill.run({"backend": "look"})

    assert result.success is True
    config_path = Path(mock_settings.vision_serve_config_path)
    assert config_path.exists()
    data = __import__("json").loads(config_path.read_text(encoding="utf-8"))
    assert data["look"]["pid"] == 777
    assert data["look"]["url"] == "http://127.0.0.1:8001/v1"
