from pathlib import Path

import pytest

from agent_controller.code.files import CodeFiles


def test_read_file(tmp_path, monkeypatch):
    monkeypatch.setattr("agent_controller.code.files.settings.code_working_dir", str(tmp_path))
    (tmp_path / "a.txt").write_text("line1\nline2\nline3\n", encoding="utf-8")
    cf = CodeFiles()
    content = cf.read_file("a.txt")
    assert "line1" in content
    assert "line2" in content


def test_read_file_with_offset_and_limit(tmp_path, monkeypatch):
    monkeypatch.setattr("agent_controller.code.files.settings.code_working_dir", str(tmp_path))
    (tmp_path / "a.txt").write_text("1\n2\n3\n4\n5\n", encoding="utf-8")
    cf = CodeFiles()
    content = cf.read_file("a.txt", offset=2, limit=2)
    assert "3" in content
    assert "1" not in content
    assert "5" not in content


def test_write_file_overwrite(tmp_path, monkeypatch):
    monkeypatch.setattr("agent_controller.code.files.settings.code_working_dir", str(tmp_path))
    cf = CodeFiles()
    msg = cf.write_file("b.txt", "hello")
    assert "written" in msg.lower() or "已写入" in msg
    assert (tmp_path / "b.txt").read_text(encoding="utf-8") == "hello"


def test_write_file_append(tmp_path, monkeypatch):
    monkeypatch.setattr("agent_controller.code.files.settings.code_working_dir", str(tmp_path))
    cf = CodeFiles()
    cf.write_file("c.txt", "a")
    cf.write_file("c.txt", "b", mode="append")
    assert (tmp_path / "c.txt").read_text(encoding="utf-8") == "ab"


def test_write_file_rejects_path_escape(tmp_path, monkeypatch):
    monkeypatch.setattr("agent_controller.code.files.settings.code_working_dir", str(tmp_path))
    monkeypatch.setattr("agent_controller.code.files.settings.code_sandbox_mode", "restricted")
    cf = CodeFiles()
    res = cf.write_file("../outside.txt", "x")
    assert "outside" in res.lower() or "拒绝" in res or "denied" in res.lower()
    assert not (tmp_path.parent / "outside.txt").exists()


def test_list_files(tmp_path, monkeypatch):
    monkeypatch.setattr("agent_controller.code.files.settings.code_working_dir", str(tmp_path))
    (tmp_path / "x.py").write_text("x", encoding="utf-8")
    (tmp_path / "y.txt").write_text("y", encoding="utf-8")
    cf = CodeFiles()
    listing = cf.list_files(pattern="*.py")
    assert "x.py" in listing
    assert "y.txt" not in listing


def test_copy_file(tmp_path):
    (tmp_path / "a.txt").write_text("hello", encoding="utf-8")
    cf = CodeFiles(working_dir=str(tmp_path))
    out = cf.copy_path("a.txt", "b.txt")
    assert (tmp_path / "b.txt").read_text(encoding="utf-8") == "hello"
    assert "Copied" in out


def test_move_file(tmp_path):
    (tmp_path / "a.txt").write_text("x", encoding="utf-8")
    cf = CodeFiles(working_dir=str(tmp_path))
    cf.move_path("a.txt", "sub/c.txt")
    assert (tmp_path / "sub" / "c.txt").exists()
    assert not (tmp_path / "a.txt").exists()


def test_info_reports_size(tmp_path):
    (tmp_path / "a.txt").write_text("12345", encoding="utf-8")
    cf = CodeFiles(working_dir=str(tmp_path))
    out = cf.info("a.txt")
    assert "5" in out and "file" in out.lower()


def test_search_finds_by_glob(tmp_path):
    (tmp_path / "x.py").write_text("", encoding="utf-8")
    (tmp_path / "y.txt").write_text("", encoding="utf-8")
    cf = CodeFiles(working_dir=str(tmp_path))
    out = cf.search("*.py")
    assert "x.py" in out and "y.txt" not in out


def test_delete_file_non_recursive(tmp_path):
    (tmp_path / "a.txt").write_text("x", encoding="utf-8")
    cf = CodeFiles(working_dir=str(tmp_path))
    out = cf.delete_path("a.txt", recursive=False)
    assert not (tmp_path / "a.txt").exists()
    assert "Deleted" in out
