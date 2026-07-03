from pathlib import Path

from agent_controller.services.utils import find_service_python, service_venv_dir


def test_service_venv_dir_default():
    assert service_venv_dir("ocr") == Path("services/env-ocr")


def test_find_service_python_missing_returns_none(tmp_path):
    assert find_service_python("ocr", tmp_path) is None


def test_find_service_python_windows(tmp_path):
    venv = tmp_path / "env-ocr" / "Scripts"
    venv.mkdir(parents=True)
    (venv / "python.exe").write_text("")
    path = find_service_python("ocr", tmp_path)
    assert path is not None
    assert path.endswith("env-ocr\\Scripts\\python.exe")
