from agent_controller.memory.models import TrajectoryStep, Trajectory


def test_step_roundtrip_with_coords():
    step = TrajectoryStep(tool="click", target="btn_1", coords=(12, 34), outcome="changed")
    d = step.to_dict()
    assert d["coords"] == [12, 34]
    back = TrajectoryStep.from_dict(d)
    assert back == step
    assert back.coords == (12, 34)


def test_step_roundtrip_without_coords():
    step = TrajectoryStep(tool="press", key="enter")
    back = TrajectoryStep.from_dict(step.to_dict())
    assert back == step
    assert back.coords is None
    assert back.outcome == "unverified"


def test_trajectory_roundtrip():
    traj = Trajectory(
        task="open calc",
        app="Calculator",
        steps=[TrajectoryStep(tool="click", target="btn_1", coords=(1, 2), outcome="changed")],
        created_at="2026-06-21T10:00:00",
    )
    d = traj.to_dict()
    back = Trajectory.from_dict(d)
    assert back == traj
    assert back.steps[0].coords == (1, 2)


def test_trajectory_roundtrip_with_new_fields():
    traj = Trajectory(
        task="open calc",
        app="Calculator",
        success=False,
        reflection="权限不足导致失败",
        tags=["open-app", "calc"],
        steps=[TrajectoryStep(tool="click", target="btn_1", outcome="changed")],
        created_at="2026-06-25T10:00:00",
    )
    d = traj.to_dict()
    restored = Trajectory.from_dict(d)
    assert restored.success is False
    assert restored.reflection == "权限不足导致失败"
    assert restored.tags == ["open-app", "calc"]
    assert restored.task == traj.task
