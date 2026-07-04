import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from bump_version import bump


@pytest.fixture
def temp_pyproject(tmp_path):
    path = tmp_path / "pyproject.toml"
    path.write_text(
        '[build-system]\nrequires = ["setuptools>=61.0"]\n\n[project]\nname = "test"\nversion = "0.1.0"\n',
        encoding="utf-8",
    )
    return path


def _version(path: Path) -> str:
    for line in path.read_text(encoding="utf-8").splitlines():
        if line.startswith("version"):
            return line.split("=", 1)[1].strip().strip('"\'')
    raise AssertionError("version line missing")


def test_bump_patch(temp_pyproject):
    bump("patch", temp_pyproject)
    assert _version(temp_pyproject) == "0.1.1"


def test_bump_minor(temp_pyproject):
    bump("minor", temp_pyproject)
    assert _version(temp_pyproject) == "0.2.0"


def test_bump_major(temp_pyproject):
    bump("major", temp_pyproject)
    assert _version(temp_pyproject) == "1.0.0"


def test_bump_preserves_single_quotes(tmp_path):
    path = tmp_path / "pyproject.toml"
    path.write_text(
        "[project]\nname = 'test'\nversion = '0.5.0'\n",
        encoding="utf-8",
    )
    bump("patch", path)
    assert _version(path) == "0.5.1"
    text = path.read_text(encoding="utf-8")
    assert "version = '0.5.1'" in text


def test_bump_rejects_missing_version(tmp_path):
    path = tmp_path / "pyproject.toml"
    path.write_text("[project]\nname = 'test'\n", encoding="utf-8")
    with pytest.raises(SystemExit):
        bump("patch", path)
