from agent_controller.memory.models import (
    AntiPattern,
    ExperienceRecallResult,
    ExperienceSkill,
    Trajectory,
    TrajectoryStep,
)
from agent_controller.memory.recall import render_experience

def test_render_experience_includes_skills_and_trajectories():
    skill = ExperienceSkill(
        name="打开计算器",
        when="打开计算器",
        tags=["calc"],
        prerequisites=["Windows"],
        steps=["点开始", "输入 calc"],
        source_tasks=["打开计算器"],
    )
    traj = Trajectory(
        task="打开计算器",
        app="Calculator",
        success=True,
        reflection="直接搜索最快",
        steps=[TrajectoryStep(tool="click", target="start", outcome="changed")],
        created_at="2026-06-25T10:00:00",
    )
    result = ExperienceRecallResult(skills=[skill], trajectories=[traj])
    md = render_experience(result)
    assert "可复用经验" in md
    assert "打开计算器" in md
    assert "历史任务" in md
    assert "直接搜索最快" in md

def test_render_experience_includes_anti_patterns():
    ap = AntiPattern(
        symptom="窗口没出现",
        cause="权限不足",
        workaround="以管理员运行",
        tags=["permission"],
        source_task="打开计算器",
        created_at="2026-06-25T10:00:00",
    )
    result = ExperienceRecallResult(anti_patterns=[ap])
    md = render_experience(result)
    assert "避坑提示" in md
    assert "窗口没出现" in md


from agent_controller.config import settings
from agent_controller.memory.recall import (
    get_recall_strategy,
    info_theoretic_n,
    similarity_n,
)
from agent_controller.memory.store import MemoryStore


def test_default_strategy_is_info_theoretic():
    assert settings.memory_recall_strategy == "info_theoretic"


def test_get_recall_strategy_returns_info_theoretic():
    assert get_recall_strategy("info_theoretic") is info_theoretic_n


def test_get_recall_strategy_unknown_falls_back_to_similarity():
    assert get_recall_strategy("nonsense") is similarity_n


def test_info_theoretic_n_ranks_relevant_first(tmp_path):
    store = MemoryStore(str(tmp_path / "t.json"))
    store.add(Trajectory(task="打开浏览器搜天气", created_at="2026-06-25T10:00:00"))
    store.add(Trajectory(task="打开计算器算 1+1", created_at="2026-06-25T10:01:00"))
    out = info_theoretic_n(store, "打开计算器", limit=2)
    assert out[0].task == "打开计算器算 1+1"


def test_info_theoretic_n_empty_store_returns_empty(tmp_path):
    store = MemoryStore(str(tmp_path / "empty.json"))
    assert info_theoretic_n(store, "打开计算器", limit=5) == []
