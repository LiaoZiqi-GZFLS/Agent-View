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


def _store(tmp_path):
    return ExperienceStore(
        memory_path=str(tmp_path / "m.json"),
        skills_path=str(tmp_path / "s.json"),
        anti_patterns_path=str(tmp_path / "a.json"),
    )


def _skill(name, tags):
    return ExperienceSkill(
        name=name, when="w", tags=tags, prerequisites=[],
        steps=[], source_tasks=[], success_count=1,
    )


def test_add_trajectories_batch_merges_and_replaces(tmp_path):
    # #5: batch trajectory write merges new tasks and last-wins replaces same task.
    store = _store(tmp_path)
    store.add_trajectory(_traj("seed"))
    store.add_trajectories([
        _traj("a", created_at="2026-06-25T11:00:00"),
        _traj("seed", created_at="2026-06-25T12:00:00", tags=["new"]),
    ])
    loaded = {t.task: t for t in store.load_trajectories()}
    assert set(loaded) == {"seed", "a"}
    assert loaded["seed"].tags == ["new"]      # replaced by batch version


def test_add_trajectories_empty_is_noop(tmp_path):
    store = _store(tmp_path)
    store.add_trajectory(_traj("seed"))
    store.add_trajectories([])
    assert [t.task for t in store.load_trajectories()] == ["seed"]


def test_add_skills_batch_replaces_by_name(tmp_path):
    # #5: batch skill write replaces same-named skills, keeps the rest.
    store = _store(tmp_path)
    store.add_skill(_skill("Open Calc", ["calc"]))
    store.add_skills([
        _skill("Open Calc", ["calc", "v2"]),   # replaces existing
        _skill("Open Notepad", ["notepad"]),    # new
    ])
    by_name = {s.name: s for s in store.load_skills()}
    assert set(by_name) == {"Open Calc", "Open Notepad"}
    assert by_name["Open Calc"].tags == ["calc", "v2"]


def test_add_skills_empty_is_noop(tmp_path):
    store = _store(tmp_path)
    store.add_skill(_skill("Open Calc", ["calc"]))
    store.add_skills([])
    assert [s.name for s in store.load_skills()] == ["Open Calc"]


def test_info_theoretic_recall_ranks_relevant_trajectory_first(tmp_path):
    store = _store(tmp_path)
    store.add_trajectory(Trajectory(task="打开浏览器搜天气", created_at="2026-06-25T10:00:00"))
    store.add_trajectory(Trajectory(task="打开计算器算 1+1", created_at="2026-06-25T10:01:00"))
    result = store.recall("打开计算器", limit_trajs=2, strategy="info_theoretic")
    assert result.trajectories[0].task == "打开计算器算 1+1"


def test_info_theoretic_recall_falls_back_on_engine_error(tmp_path, monkeypatch):
    store = _store(tmp_path)
    store.add_trajectory(Trajectory(task="打开计算器算 1+1", created_at="2026-06-25T10:01:00"))

    def boom(*a, **k):
        raise RuntimeError("engine down")

    monkeypatch.setattr(
        "agent_controller.memory.experience.InformationTheoreticRetrieval", boom
    )
    # Must not raise; degrades to Jaccard scoring and still returns the match.
    result = store.recall("打开计算器", limit_trajs=2, strategy="info_theoretic")
    assert result.trajectories[0].task == "打开计算器算 1+1"


def test_similarity_strategy_unchanged(tmp_path):
    store = _store(tmp_path)
    store.add_trajectory(Trajectory(task="打开计算器算 1+1", created_at="2026-06-25T10:01:00"))
    result = store.recall("打开计算器", limit_trajs=2, strategy="similarity")
    assert result.trajectories[0].task == "打开计算器算 1+1"


def test_info_theoretic_recall_uses_engine_scores(tmp_path, monkeypatch):
    # "aaa" is added FIRST (older created_at) and shares no tokens with the
    # query, so under the Jaccard fallback or recency tie-break it would NOT
    # rank first. A spy engine forces it to the top, proving the engine path
    # (not the fallback) drove the ranking.
    store = _store(tmp_path)
    store.add_trajectory(Trajectory(task="aaa", created_at="2026-06-25T10:00:00"))
    store.add_trajectory(Trajectory(task="bbb", created_at="2026-06-25T10:01:00"))

    calls = {"n": 0}

    class SpyEngine:
        def __init__(self, *a, **k):
            self._texts = []

        def fit(self, texts):
            self._texts = list(texts)
            return self

        def score_all(self, query):
            calls["n"] += 1
            return [0.9 if t == "aaa" else 0.1 for t in self._texts]

    monkeypatch.setattr(
        "agent_controller.memory.experience.InformationTheoreticRetrieval", SpyEngine
    )
    result = store.recall("zzz unrelated query", limit_trajs=2, strategy="info_theoretic")
    assert calls["n"] >= 1  # engine path was actually exercised
    assert result.trajectories[0].task == "aaa"  # engine score drove order
