from pathlib import Path
from unittest.mock import patch

from scripts.bootstrap_service_envs import SERVICE_ROOTS, main


def test_service_roots_points_to_existing_paths():
    for name, path in SERVICE_ROOTS.items():
        assert path.exists(), f"{name} root missing: {path}"


def test_main_bootstraps_requested_service(tmp_path, monkeypatch):
    monkeypatch.setattr(
        "scripts.bootstrap_service_envs.ensure_service_venv",
        lambda name, root, base_dir=None, extras="": str(tmp_path / "python"),
    )
    with patch("sys.argv", ["bootstrap", "--service", "perception_ocr"]):
        assert main() == 0


def test_main_bootstraps_all_services_when_no_service_arg(tmp_path, monkeypatch):
    captured = []

    def fake_ensure(name, root, base_dir=None, extras=""):
        captured.append(name)
        return str(tmp_path / name / "python")

    monkeypatch.setattr(
        "scripts.bootstrap_service_envs.ensure_service_venv",
        fake_ensure,
    )
    with patch("sys.argv", ["bootstrap"]):
        assert main() == 0
    assert "perception_ocr" in captured
