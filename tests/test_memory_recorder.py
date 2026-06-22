from agent_controller.memory.models import TrajectoryStep
from agent_controller.memory.recorder import (
    TrajectoryRecorder,
    get_current_recorder,
    set_current_recorder,
    clear_current_recorder,
)


def test_recorder_accumulates_and_builds_trajectory():
    rec = TrajectoryRecorder(task="t", app="App")
    rec.add_step(TrajectoryStep(tool="click", target="btn_1"))
    rec.add_step(TrajectoryStep(tool="type", target="input_1", text="hi"))
    traj = rec.to_trajectory(created_at="2026-06-21T10:00:00")
    assert traj.task == "t"
    assert traj.app == "App"
    assert traj.created_at == "2026-06-21T10:00:00"
    assert [s.tool for s in traj.steps] == ["click", "type"]


def test_contextvar_set_get_clear():
    assert get_current_recorder() is None
    rec = TrajectoryRecorder(task="t", app="")
    set_current_recorder(rec)
    assert get_current_recorder() is rec
    clear_current_recorder()
    assert get_current_recorder() is None


def test_current_recorder_visible_across_threads():
    """The session recorder must be visible from a worker thread.

    smolagents runs tool calls in a separate worker thread; a ContextVar would
    read None there, so action tools would record nothing and no trajectory
    would ever persist. The session holder must be plain process-global state.
    """
    import threading

    set_current_recorder(TrajectoryRecorder(task="t", app=""))
    seen = {}
    try:
        t = threading.Thread(target=lambda: seen.update(rec=get_current_recorder()))
        t.start()
        t.join()
        assert seen["rec"] is not None
    finally:
        clear_current_recorder()
