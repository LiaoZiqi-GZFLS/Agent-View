from agent_controller.memory.models import (
    AntiPattern,
    ExperienceSkill,
    Trajectory,
    TrajectoryStep,
)
from agent_controller.memory.experience import ExperienceStore


def _traj(task, success=True, tags=None, created_at="2026-06-25T10:00:00"):
    return Trajectory(
        task=task,
        app="App",
        success=success,
        tags=tags or [],
        steps=[TrajectoryStep(tool="click", target="btn_1", outcome="changed")],
        created_at=created_at,
    )


def test_store_adds_and_loads_trajectory(tmp_path):
    store = ExperienceStore(
        memory_path=str(tmp_path / "m.json"),
        skills_path=str(tmp_path / "s.json"),
        anti_patterns_path=str(tmp_path / "a.json"),
    )
    t = _traj("open calc", tags=["calc"])
    store.add_trajectory(t)
    loaded = store.load_trajectories()
    assert len(loaded) == 1
    assert loaded[0].task == "open calc"


def test_store_recall_returns_skills_by_tag(tmp_path):
    store = ExperienceStore(
        memory_path=str(tmp_path / "m.json"),
        skills_path=str(tmp_path / "s.json"),
        anti_patterns_path=str(tmp_path / "a.json"),
    )
    skill = ExperienceSkill(
        name="Open Calc",
        when="calc",
        tags=["calc"],
        prerequisites=["Windows"],
        steps=["press win", "type calc"],
        source_tasks=["open calc"],
        success_count=1,
    )
    store.add_skill(skill)
    result = store.recall("open calc", limit_skills=2, limit_trajs=3, limit_anti=1)
    assert len(result.skills) == 1
    assert result.skills[0].name == "Open Calc"


def test_store_recall_filters_zero_overlap_skills(tmp_path):
    store = ExperienceStore(
        memory_path=str(tmp_path / "m.json"),
        skills_path=str(tmp_path / "s.json"),
        anti_patterns_path=str(tmp_path / "a.json"),
    )
    store.add_skill(ExperienceSkill(
        name="Notepad",
        when="note",
        tags=["notepad"],
        prerequisites=[],
        steps=[],
        source_tasks=[],
    ))
    result = store.recall("open calc", limit_skills=2, limit_trajs=3, limit_anti=1)
    assert len(result.skills) == 0
