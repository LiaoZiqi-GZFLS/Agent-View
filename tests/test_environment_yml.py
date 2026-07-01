from pathlib import Path

import pytest


def _load_yaml(name: str):
    text = Path(name).read_text(encoding="utf-8")
    try:
        import yaml
        return yaml.safe_load(text)
    except ImportError:
        return None


def test_environment_cpu_references_all_cpu_extra():
    data = _load_yaml("environment-cpu.yml")
    if data is None:
        text = Path("environment-cpu.yml").read_text(encoding="utf-8")
        assert "[all-cpu]" in text
        return
    assert data["name"] == "agent-controller-cpu"
    deps = data["dependencies"]
    assert any(dep == "python=3.11" for dep in deps)
    pip_deps = next(dep["pip"] for dep in deps if isinstance(dep, dict) and "pip" in dep)
    assert any("[all-cpu]" in dep for dep in pip_deps)


def test_environment_gpu_references_all_gpu_extra():
    data = _load_yaml("environment-gpu.yml")
    if data is None:
        text = Path("environment-gpu.yml").read_text(encoding="utf-8")
        assert "[all-gpu]" in text
        return
    assert data["name"] == "agent-controller-gpu"
    deps = data["dependencies"]
    assert any(dep == "python=3.11" for dep in deps)
    pip_deps = next(dep["pip"] for dep in deps if isinstance(dep, dict) and "pip" in dep)
    assert any("[all-gpu]" in dep for dep in pip_deps)
