from pathlib import Path
from unittest.mock import patch

from scripts.bootstrap_service_envs import SERVICE_EXTRAS, main


def test_service_extras_known():
    assert set(SERVICE_EXTRAS) == {
        "perception_ocr",
        "perception_detect",
        "vision",
    }


def test_main_bootstraps_requested_service(tmp_path, monkeypatch):
    monkeypatch.setattr(
        "scripts.bootstrap_service_envs.ensure_service_venv",
        lambda name, service_root=None, base_dir=None, extras="", project_root=None: str(tmp_path / "python"),
    )
    with patch("sys.argv", ["bootstrap", "--service", "perception_ocr"]):
        assert main() == 0


def test_main_bootstraps_all_services_when_no_service_arg(tmp_path, monkeypatch):
    captured = []

    def fake_ensure(name, service_root=None, base_dir=None, extras="", project_root=None):
        captured.append(name)
        return str(tmp_path / name / "python")

    monkeypatch.setattr(
        "scripts.bootstrap_service_envs.ensure_service_venv",
        fake_ensure,
    )
    with patch("sys.argv", ["bootstrap"]):
        assert main() == 0
    assert set(captured) == set(SERVICE_EXTRAS)
