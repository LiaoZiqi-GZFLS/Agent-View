from agent_controller.memory.models import Trajectory, TrajectoryStep
from agent_controller.memory.store import MemoryStore
from agent_controller.memory.recall import (
    get_recall_strategy,
    recent_n,
    render_markup,
    similarity_n,
)
from agent_controller.memory.similarity import task_similarity


def _traj(task, created_at):
    return Trajectory(task=task, app="App",
                      steps=[TrajectoryStep(tool="click", target="btn_1", outcome="changed")],
                      created_at=created_at)


def test_recent_n_returns_newest_first_limited(tmp_path):
    store = MemoryStore(str(tmp_path / "m.json"))
    store.add(_traj("a", "2026-06-21T10:00:00"))
    store.add(_traj("b", "2026-06-21T12:00:00"))
    store.add(_traj("c", "2026-06-21T11:00:00"))
    got = recent_n(store, "anything", limit=2)
    assert [t.task for t in got] == ["b", "c"]


def test_render_markup_contains_task_and_steps():
    md = render_markup([_traj("open calc", "2026-06-21T10:00:00")])
    assert "open calc" in md
    assert "click" in md
    assert "btn_1" in md


def test_render_markup_empty_list():
    assert render_markup([]) == ""


def test_render_markup_multiple_separated_by_blank_line():
    md = render_markup([
        _traj("task one", "2026-06-21T10:00:00"),
        _traj("task two", "2026-06-21T11:00:00"),
    ])
    assert "task one" in md
    assert "task two" in md
    assert "\n\n" in md  # blocks separated by blank line


def test_render_markup_omits_window_line_when_app_empty():
    traj = Trajectory(
        task="no app",
        app="",
        steps=[TrajectoryStep(tool="press", key="enter", outcome="unverified")],
        created_at="2026-06-21T10:00:00",
    )
    md = render_markup([traj])
    assert "no app" in md
    assert "# 窗口" not in md  # window line skipped when app is empty


def test_similarity_n_orders_most_relevant_first(tmp_path):
    store = MemoryStore(str(tmp_path / "m.json"))
    store.add(_traj("打开计算器", "2026-06-21T10:00:00"))
    store.add(_traj("打开记事本", "2026-06-21T11:00:00"))
    got = similarity_n(store, "打开计算器", limit=1)
    assert [t.task for t in got] == ["打开计算器"]


def test_similarity_n_filters_zero_overlap(tmp_path):
    store = MemoryStore(str(tmp_path / "m.json"))
    store.add(_traj("打开计算器", "2026-06-21T10:00:00"))
    store.add(_traj("abc xyz", "2026-06-21T11:00:00"))
    got = similarity_n(store, "打开计算器", limit=5)
    assert [t.task for t in got] == ["打开计算器"]


def test_similarity_n_tiebreaks_by_newest_first(tmp_path):
    store = MemoryStore(str(tmp_path / "m.json"))
    store.add(_traj("打开计算器A", "2026-06-21T10:00:00"))
    store.add(_traj("打开计算器B", "2026-06-21T12:00:00"))
    got = similarity_n(store, "打开计算器", limit=5)
    assert [t.created_at for t in got] == ["2026-06-21T12:00:00", "2026-06-21T10:00:00"]


def test_similarity_n_skips_entry_that_raises(tmp_path, monkeypatch):
    store = MemoryStore(str(tmp_path / "m.json"))
    store.add(_traj("打开计算器", "2026-06-21T10:00:00"))
    store.add(_traj("打开记事本", "2026-06-21T11:00:00"))

    def _fake_similarity(query, task):
        if task == "打开计算器":
            raise RuntimeError("boom")
        return 0.5

    monkeypatch.setattr("agent_controller.memory.recall.task_similarity", _fake_similarity)
    got = similarity_n(store, "打开记事本", limit=5)
    assert [t.task for t in got] == ["打开记事本"]


def test_similarity_n_empty_store_returns_empty(tmp_path):
    store = MemoryStore(str(tmp_path / "m.json"))
    assert similarity_n(store, "anything", limit=5) == []


def test_similarity_n_respects_limit(tmp_path):
    store = MemoryStore(str(tmp_path / "m.json"))
    store.add(_traj("aaa", "2026-06-21T10:00:00"))
    store.add(_traj("aab", "2026-06-21T11:00:00"))
    store.add(_traj("abb", "2026-06-21T12:00:00"))
    got = similarity_n(store, "aaa", limit=2)
    assert len(got) == 2


def test_get_recall_strategy_returns_recent():
    assert get_recall_strategy("recent") is recent_n


def test_get_recall_strategy_returns_similarity():
    assert get_recall_strategy("similarity") is similarity_n


def test_get_recall_strategy_unknown_fallback_similarity():
    assert get_recall_strategy("unknown") is similarity_n
