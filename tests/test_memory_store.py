from pathlib import Path

from agent_controller.memory.models import Trajectory, TrajectoryStep
from agent_controller.memory.store import MemoryStore, _MAX_ENTRIES


def _traj(task, created_at, app="A"):
    return Trajectory(task=task, app=app,
                      steps=[TrajectoryStep(tool="click", target="btn_1")],
                      created_at=created_at)


def test_missing_file_loads_empty(tmp_path):
    store = MemoryStore(str(tmp_path / "nope.json"))
    assert store.load() == []


def test_corrupt_file_loads_empty(tmp_path):
    p = tmp_path / "bad.json"
    p.write_text("{ not json", encoding="utf-8")
    assert MemoryStore(str(p)).load() == []


def test_add_then_load_roundtrip(tmp_path):
    p = str(tmp_path / "mem.json")
    store = MemoryStore(p)
    store.add(_traj("t1", "2026-06-21T10:00:00"))
    loaded = store.load()
    assert len(loaded) == 1
    assert loaded[0].task == "t1"


def test_add_creates_parent_dirs(tmp_path):
    p = str(tmp_path / "nested" / "dir" / "mem.json")
    MemoryStore(p).add(_traj("t1", "2026-06-21T10:00:00"))
    assert Path(p).exists()


def test_same_task_replaced(tmp_path):
    p = str(tmp_path / "mem.json")
    store = MemoryStore(p)
    store.add(_traj("dup", "2026-06-21T10:00:00", app="old"))
    store.add(_traj("dup", "2026-06-21T11:00:00", app="new"))
    loaded = store.load()
    assert len(loaded) == 1
    assert loaded[0].app == "new"


def test_recent_sorted_desc_and_limited(tmp_path):
    p = str(tmp_path / "mem.json")
    store = MemoryStore(p)
    store.add(_traj("a", "2026-06-21T10:00:00"))
    store.add(_traj("b", "2026-06-21T12:00:00"))
    store.add(_traj("c", "2026-06-21T11:00:00"))
    recent = store.recent(limit=2)
    assert [t.task for t in recent] == ["b", "c"]


def test_cap_evicts_oldest(tmp_path):
    p = str(tmp_path / "mem.json")
    store = MemoryStore(p)
    for i in range(_MAX_ENTRIES + 5):
        # zero-padded so lexicographic == chronological
        store.add(_traj(f"task-{i:04d}", f"2026-06-21T00:{i // 60:02d}:{i % 60:02d}"))
    loaded = store.load()
    assert len(loaded) == _MAX_ENTRIES
    tasks = {t.task for t in loaded}
    assert "task-0000" not in tasks          # oldest evicted
    assert f"task-{_MAX_ENTRIES + 4:04d}" in tasks  # newest kept


def test_add_many_single_write_merges_batch(tmp_path):
    p = str(tmp_path / "mem.json")
    store = MemoryStore(p)
    store.add(_traj("seed", "2026-06-21T09:00:00"))
    store.add_many([
        _traj("a", "2026-06-21T10:00:00"),
        _traj("b", "2026-06-21T11:00:00"),
    ])
    tasks = sorted(t.task for t in store.load())
    assert tasks == ["a", "b", "seed"]


def test_add_many_replaces_same_task_last_wins(tmp_path):
    p = str(tmp_path / "mem.json")
    store = MemoryStore(p)
    store.add(_traj("dup", "2026-06-21T10:00:00", app="old"))
    store.add_many([
        _traj("dup", "2026-06-21T11:00:00", app="mid"),
        _traj("dup", "2026-06-21T12:00:00", app="new"),
    ])
    loaded = store.load()
    assert len(loaded) == 1
    assert loaded[0].app == "new"          # last in batch wins, prior replaced


def test_add_many_empty_is_noop(tmp_path):
    p = str(tmp_path / "mem.json")
    store = MemoryStore(p)
    store.add_many([])
    assert not Path(p).exists()            # nothing written


def test_add_many_respects_cap(tmp_path):
    p = str(tmp_path / "mem.json")
    store = MemoryStore(p)
    batch = [
        _traj(f"task-{i:04d}", f"2026-06-21T00:{i // 60:02d}:{i % 60:02d}")
        for i in range(_MAX_ENTRIES + 5)
    ]
    store.add_many(batch)
    loaded = store.load()
    assert len(loaded) == _MAX_ENTRIES
    tasks = {t.task for t in loaded}
    assert "task-0000" not in tasks
    assert f"task-{_MAX_ENTRIES + 4:04d}" in tasks

