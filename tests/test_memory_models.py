from agent_controller.memory.models import TrajectoryStep, Trajectory, ExperienceSkill, AntiPattern


def test_experience_skill_roundtrip():
    skill = ExperienceSkill(
        name="打开 Windows 计算器",
        when="用户要求打开计算器或类似系统应用",
        tags=["open-app", "calc"],
        prerequisites=["开始菜单可见", "Windows 系统"],
        steps=["点击开始按钮", "输入 calc", "按回车"],
        source_tasks=["打开计算器", "用计算器算 1+1"],
        success_count=2,
        created_at="2026-06-25T10:00:00",
        updated_at="2026-06-25T10:00:00",
    )
    d = skill.to_dict()
    restored = ExperienceSkill.from_dict(d)
    assert restored.name == skill.name
    assert restored.tags == skill.tags
    assert restored.steps == skill.steps


def test_anti_pattern_roundtrip():
    ap = AntiPattern(
        symptom="应用启动后窗口未出现",
        cause="缺少管理员权限",
        workaround="右键以管理员身份运行，或确认 UAC 弹窗",
        tags=["open-app", "permission"],
        source_task="打开计算器",
        created_at="2026-06-25T10:00:00",
    )
    d = ap.to_dict()
    restored = AntiPattern.from_dict(d)
    assert restored.symptom == ap.symptom
    assert restored.tags == ap.tags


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
