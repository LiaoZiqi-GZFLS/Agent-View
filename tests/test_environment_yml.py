from pathlib import Path


def test_environment_cpu_references_all_cpu_extra():
    text = Path("environment-cpu.yml").read_text(encoding="utf-8")
    assert "[all-cpu]" in text


def test_environment_gpu_references_all_gpu_extra():
    text = Path("environment-gpu.yml").read_text(encoding="utf-8")
    assert "[all-gpu]" in text
