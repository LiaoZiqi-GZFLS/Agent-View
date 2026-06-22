from agent_controller.code.tests import CodeTests


def test_run_tests_finds_passing_and_failing(tmp_path, monkeypatch):
    monkeypatch.setattr("agent_controller.code.tests.settings.code_working_dir", str(tmp_path))
    (tmp_path / "test_demo.py").write_text(
        "def test_ok(): assert 1 == 1\ndef test_bad(): assert 1 == 2\n", encoding="utf-8"
    )
    ct = CodeTests()
    res = ct.run_tests("test_demo.py")
    assert res["success"] is False
    assert "1 failed" in res["summary"]
    assert "1 passed" in res["summary"]
    assert len(res["failures"]) == 1
    assert "test_bad" in res["failures"][0]["test"]


def test_run_tests_no_target(tmp_path, monkeypatch):
    monkeypatch.setattr("agent_controller.code.tests.settings.code_working_dir", str(tmp_path))
    (tmp_path / "test_ok.py").write_text("def test_ok(): assert 1 == 1\n", encoding="utf-8")
    ct = CodeTests()
    res = ct.run_tests()
    assert res["success"] is True
    assert "1 passed" in res["summary"]


def test_run_tests_marker(tmp_path, monkeypatch):
    monkeypatch.setattr("agent_controller.code.tests.settings.code_working_dir", str(tmp_path))
    (tmp_path / "test_mark.py").write_text(
        "import pytest\n@pytest.mark.slow\ndef test_slow(): pass\ndef test_fast(): pass\n", encoding="utf-8"
    )
    ct = CodeTests()
    res = ct.run_tests("test_mark.py", marker="slow")
    assert res["success"] is True
    assert "1 passed" in res["summary"]
