from datetime import datetime

from agent_controller.memory.models import ExperienceSkill, Trajectory, TrajectoryStep
from agent_controller.memory.skill_extractor import ExperienceSkillExtractor


def _traj(task, tags, tapped=False, created_at="2026-06-25T10:00:00"):
    return Trajectory(
        task=task,
        app="App",
        success=True,
        reflection="ok",
        tags=tags,
        steps=[TrajectoryStep(tool="click", target="btn_1", outcome="changed")],
        created_at=created_at,
        tapped=tapped,
    )


def test_extractor_creates_skill_when_threshold_met():
    extractor = ExperienceSkillExtractor(threshold=2)
    extractor._complete = lambda prompt, system: '{"name": "打开计算器", "when": "打开计算器", "tags": ["calc"], "prerequisites": [], "steps": ["点开始", "输入calc"], "source_tasks": ["打开计算器"]}'

    trajs = [
        _traj("打开计算器", ["calc"]),
        _traj("用计算器算 1+1", ["calc"]),
    ]
    skills, tapped = extractor.extract(trajs)
    assert len(skills) == 1
    assert skills[0].name == "打开计算器"
    assert skills[0].tags == ["calc"]
    assert len(tapped) == 2
    assert all(t.tapped for t in tapped)


def test_extractor_returns_empty_below_threshold():
    extractor = ExperienceSkillExtractor(threshold=3)
    trajs = [_traj("打开计算器", ["calc"])]
    skills, tapped = extractor.extract(trajs)
    assert skills == []
    assert tapped == []


def test_extractor_skips_already_tapped_trajectories():
    extractor = ExperienceSkillExtractor(threshold=2)
    extractor._complete = lambda prompt, system: '{"name": "x", "when": "x", "tags": ["calc"], "prerequisites": [], "steps": ["s"], "source_tasks": ["x"]}'
    trajs = [
        _traj("a", ["calc"], tapped=True),
        _traj("b", ["calc"]),
    ]
    skills, tapped = extractor.extract(trajs)
    assert skills == []
    assert tapped == []
