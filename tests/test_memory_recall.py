from agent_controller.memory.models import Trajectory, TrajectoryStep
from agent_controller.memory.store import MemoryStore
from agent_controller.memory.recall import recent_n, render_markup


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
