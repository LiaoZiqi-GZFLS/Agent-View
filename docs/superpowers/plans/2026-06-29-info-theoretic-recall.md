# Info-Theoretic Recall Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Add a third memory-recall scoring strategy `info_theoretic` (pure-statistical, [0,1], CJK-aware) and make it the default, coexisting with `recent`/`similarity`.

**Architecture:** A new zero-dependency engine `memory/its_retrieval.py` ports the user's `InformationTheoreticRetrieval` (Dirichlet-smoothed language-model IR), adds CJK char-bigram tokenization and a bounded `source_mi` scorer = `1 − JSD(P_Q,P_D)/ln2`. It is wired into the **active** recall path (`experience.py::ExperienceStore.recall`) and the strategy registry (`recall.py`), gated by `settings.memory_recall_strategy`, with best-effort fallback to the existing Jaccard `task_similarity` on any error.

**Tech Stack:** Python stdlib only (`math`, `collections`, `re`), pytest, pydantic-settings.

**Spec:** `docs/superpowers/specs/2026-06-29-info-theoretic-recall-design.md`

**Scope note (YAGNI deviation from spec §3.1):** The spec said keep "all 6" of the original engine's scoring methods. This plan implements the required `source_mi` (default) plus the three cheap alternatives that reuse the same language models — `query_likelihood`, `kl_divergence`, `mutual_information`. It omits `tfidf`/`information_gain`/`jensen_shannon` because they require extra state (document frequencies) or duplicate `source_mi`, and nothing in the recall path uses them. Flag this at handoff; they can be added later if wanted.

---

## File Structure

| File | Action | Responsibility |
|------|--------|----------------|
| `src/agent_controller/memory/its_retrieval.py` | Create | `tokenize()` + `InformationTheoreticRetrieval` engine (LMs + scoring) |
| `src/agent_controller/config.py` | Modify (line 103) | extend `Literal` + default → `info_theoretic` |
| `src/agent_controller/memory/recall.py` | Modify | add `info_theoretic_n` + register in `get_recall_strategy` |
| `src/agent_controller/memory/experience.py` | Modify | `_text_scores()` helper + route `_ranked_*` through it |
| `.env.example` | Modify (line 77-78) | document new strategy values + default |
| `CLAUDE.md` | Modify | memory-layer doc bullet |
| `tests/test_memory_its_retrieval.py` | Create | engine unit tests |
| `tests/test_memory_recall.py` | Modify | strategy-dispatch tests |
| `tests/test_memory_experience.py` | Modify | active-path integration tests |

---

## Task 1: Tokenizer (`tokenize`)

**Files:**
- Create: `src/agent_controller/memory/its_retrieval.py`
- Test: `tests/test_memory_its_retrieval.py`

- [ ] **Step 1: Write the failing tests**

Create `tests/test_memory_its_retrieval.py`:

```python
from agent_controller.memory.its_retrieval import tokenize


def test_tokenize_mixes_words_and_cjk_bigrams():
    toks = tokenize("打开计算器 calc")
    assert "calc" in toks
    assert "打开" in toks and "开计" in toks and "计算" in toks and "算器" in toks


def test_tokenize_keeps_term_frequency():
    toks = tokenize("计算 计算 计算")
    # 计算 bigram should repeat once per occurrence (frequency preserved)
    assert toks.count("计算") == 3


def test_tokenize_single_cjk_char_kept_as_unigram():
    assert tokenize("好") == ["好"]


def test_tokenize_drops_short_ascii_and_stopwords():
    toks = tokenize("the a 1 open")
    assert "the" not in toks and "a" not in toks and "1" not in toks
    assert "open" in toks


def test_tokenize_non_string_returns_empty():
    assert tokenize(None) == []
```

- [ ] **Step 2: Run tests to verify they fail**

Run: `pytest tests/test_memory_its_retrieval.py -q`
Expected: FAIL with `ModuleNotFoundError: No module named 'agent_controller.memory.its_retrieval'`

- [ ] **Step 3: Write the minimal implementation**

Create `src/agent_controller/memory/its_retrieval.py`:

```python
"""Information-theoretic retrieval scorer for memory recall.

Zero-dependency port of a Dirichlet-smoothed language-model IR engine
(Zhai & Lafferty 2001) with CJK char-bigram tokenization. The default
`source_mi` score is bounded to [0, 1]:

    relevance(Q, D) = 1 - JSD(P_Q, P_D) / ln 2

modelling query/document as a binary information source. No vectors, no
embeddings, no API calls — pure word-frequency + character-distribution stats.
"""
import math
import re
from collections import Counter
from typing import Dict, List, Optional, Tuple

_STOPWORDS = frozenset({
    "the", "a", "an", "and", "or", "but", "is", "are", "was", "were", "be",
    "to", "of", "in", "on", "at", "for", "with", "by", "from", "as", "it",
    "this", "that",
})

_WORD_RE = re.compile(r"[a-z0-9]+")
_CJK_RUN_RE = re.compile(r"[一-鿿]+")


def tokenize(
    text: str, min_token_length: int = 2, remove_stopwords: bool = True
) -> List[str]:
    """Tokenize into ASCII words (frequency-preserving) + CJK char bigrams.

    Returns a list (repeats kept) so callers get term frequency via Counter.
    Non-string input returns []. CJK runs yield overlapping 2-char bigrams; a
    length-1 run is kept as a unigram so single characters are not lost.
    """
    if not isinstance(text, str):
        return []
    low = text.lower()
    words = _WORD_RE.findall(low)
    if remove_stopwords:
        words = [w for w in words if w not in _STOPWORDS]
    tokens = [w for w in words if len(w) >= min_token_length]
    for run in _CJK_RUN_RE.findall(low):
        if len(run) == 1:
            tokens.append(run)
        else:
            tokens.extend(run[i : i + 2] for i in range(len(run) - 1))
    return tokens
```

- [ ] **Step 4: Run tests to verify they pass**

Run: `pytest tests/test_memory_its_retrieval.py -q`
Expected: PASS (5 passed)

- [ ] **Step 5: Commit**

```bash
git add src/agent_controller/memory/its_retrieval.py tests/test_memory_its_retrieval.py
git commit -m "feat(memory): add CJK-aware tokenizer for info-theoretic recall"
```

---

## Task 2: Engine — language models + scoring

**Files:**
- Modify: `src/agent_controller/memory/its_retrieval.py`
- Test: `tests/test_memory_its_retrieval.py`

- [ ] **Step 1: Write the failing tests**

Append to `tests/test_memory_its_retrieval.py`:

```python
from agent_controller.memory.its_retrieval import InformationTheoreticRetrieval


def _fit(docs):
    return InformationTheoreticRetrieval().fit(docs)


def test_score_all_in_unit_interval():
    eng = _fit(["打开计算器算 1+1", "打开浏览器搜天气", "关闭记事本"])
    scores = eng.score_all("打开计算器")
    assert len(scores) == 3
    assert all(0.0 <= s <= 1.0 for s in scores)


def test_identical_text_scores_high():
    eng = _fit(["打开计算器算 99+99", "完全无关的内容文本"])
    scores = eng.score_all("打开计算器算 99+99")
    assert scores[0] > 0.9
    assert scores[0] > scores[1]


def test_disjoint_text_scores_lower_than_overlap():
    eng = _fit(["打开计算器算账", "晴天去公园散步"])
    scores = eng.score_all("打开计算器")
    assert scores[0] > scores[1]


def test_common_term_downweighted():
    # "打开" is everywhere in the corpus → background-suppressed; the
    # discriminative "计算器" should make A outrank B.
    corpus = [
        "打开计算器算 1+1",      # A — shares 计算器 with query
        "打开浏览器搜天气",       # B — shares only 打开
        "打开记事本写字",
        "打开画图工具",
    ]
    eng = _fit(corpus)
    scores = eng.score_all("打开计算器")
    assert scores[0] > scores[1]


def test_score_all_aligns_with_fit_order():
    eng = _fit(["aaa bbb", "ccc ddd", "eee fff"])
    assert len(eng.score_all("aaa")) == 3


def test_empty_corpus_returns_empty():
    eng = InformationTheoreticRetrieval().fit([])
    assert eng.score_all("打开计算器") == []


def test_empty_query_does_not_raise():
    eng = _fit(["打开计算器"])
    scores = eng.score_all("")
    assert len(scores) == 1 and 0.0 <= scores[0] <= 1.0


def test_search_returns_sorted_top_k():
    eng = _fit(["打开计算器算账", "晴天去公园散步", "打开计算器加法"])
    top = eng.search("打开计算器", top_k=2)
    assert len(top) == 2
    assert top[0][1] >= top[1][1]


def test_alternative_method_query_likelihood_runs():
    eng = InformationTheoreticRetrieval(scoring_method="query_likelihood").fit(
        ["打开计算器", "关闭窗口"]
    )
    scores = eng.score_all("打开计算器")
    assert len(scores) == 2  # unbounded values, just must compute
```

- [ ] **Step 2: Run tests to verify they fail**

Run: `pytest tests/test_memory_its_retrieval.py -q`
Expected: FAIL with `AttributeError`/`ImportError` for `InformationTheoreticRetrieval`

- [ ] **Step 3: Write the minimal implementation**

Append to `src/agent_controller/memory/its_retrieval.py`:

```python
_LN2 = math.log(2)


class InformationTheoreticRetrieval:
    """Corpus-based scorer. Call ``fit(documents)`` once, then ``score_all``.

    ``scoring_method`` selects the per-(query, doc) score:
      - ``source_mi`` (default): bounded [0,1] = 1 - JSD(P_Q, P_D)/ln2.
      - ``query_likelihood`` / ``kl_divergence`` / ``mutual_information``:
        unbounded ranking scores (for debugging/experimentation only).
    """

    _VALID = frozenset(
        {"source_mi", "query_likelihood", "kl_divergence", "mutual_information"}
    )

    def __init__(
        self,
        scoring_method: str = "source_mi",
        mu: Optional[float] = None,
        min_token_length: int = 2,
        remove_stopwords: bool = True,
    ):
        if scoring_method not in self._VALID:
            scoring_method = "source_mi"
        self.scoring_method = scoring_method
        self.mu = mu
        self.min_token_length = min_token_length
        self.remove_stopwords = remove_stopwords
        self._doc_tf: List[Counter] = []
        self._doc_len: List[int] = []
        self._collection_tf: Counter = Counter()
        self._collection_len: int = 0
        self._vocab_size: int = 0
        self._mu: float = 0.0

    def _tok(self, text: str) -> List[str]:
        return tokenize(text, self.min_token_length, self.remove_stopwords)

    def fit(self, documents: List[str]) -> "InformationTheoreticRetrieval":
        self._doc_tf = [Counter(self._tok(d)) for d in documents]
        self._doc_len = [sum(tf.values()) for tf in self._doc_tf]
        self._collection_tf = Counter()
        for tf in self._doc_tf:
            self._collection_tf.update(tf)
        self._collection_len = sum(self._collection_tf.values())
        self._vocab_size = len(self._collection_tf)
        if self.mu is None:
            n = len(self._doc_len)
            self._mu = (sum(self._doc_len) / n) if n else 0.0
        else:
            self._mu = float(self.mu)
        return self

    def _p_collection(self, w: str) -> float:
        denom = self._collection_len + self._vocab_size
        if denom <= 0:
            return 0.0
        return (self._collection_tf.get(w, 0) + 1) / denom

    def _p_doc(self, w: str, idx: int) -> float:
        tf = self._doc_tf[idx].get(w, 0)
        denom = self._doc_len[idx] + self._mu
        if denom <= 0:
            return self._p_collection(w)
        return (tf + self._mu * self._p_collection(w)) / denom

    def _score_source_mi(self, q_tf: Counter, idx: int) -> float:
        vocab = set(q_tf) | set(self._doc_tf[idx])
        if not vocab:
            return 0.0
        qlen = sum(q_tf.values())
        v = len(vocab)
        pq_raw: Dict[str, float] = {}
        pd_raw: Dict[str, float] = {}
        for w in vocab:
            pq_raw[w] = (q_tf.get(w, 0) + 1) / (qlen + v)  # Laplace
            pd_raw[w] = self._p_doc(w, idx)                # Dirichlet
        zq = sum(pq_raw.values())
        zd = sum(pd_raw.values())
        if zq <= 0 or zd <= 0:
            return 0.0
        jsd = 0.0
        for w in vocab:
            pq = pq_raw[w] / zq
            pd = pd_raw[w] / zd
            m = 0.5 * (pq + pd)
            if pq > 0:
                jsd += 0.5 * pq * math.log(pq / m)
            if pd > 0:
                jsd += 0.5 * pd * math.log(pd / m)
        rel = 1.0 - jsd / _LN2
        return max(0.0, min(1.0, rel))

    def _score_query_likelihood(self, q_tf: Counter, idx: int) -> float:
        return sum(c * math.log(self._p_doc(w, idx)) for w, c in q_tf.items())

    def _score_kl_divergence(self, q_tf: Counter, idx: int) -> float:
        qlen = sum(q_tf.values()) or 1
        return sum(
            (c / qlen) * math.log(self._p_doc(w, idx)) for w, c in q_tf.items()
        )

    def _score_mutual_information(self, q_tf: Counter, idx: int) -> float:
        qlen = sum(q_tf.values()) or 1
        total = 0.0
        for w, c in q_tf.items():
            pwc = self._p_collection(w)
            if pwc > 0:
                total += (c / qlen) * math.log(self._p_doc(w, idx) / pwc)
        return total

    def _score_one(self, q_tf: Counter, idx: int) -> float:
        if self.scoring_method == "query_likelihood":
            return self._score_query_likelihood(q_tf, idx)
        if self.scoring_method == "kl_divergence":
            return self._score_kl_divergence(q_tf, idx)
        if self.scoring_method == "mutual_information":
            return self._score_mutual_information(q_tf, idx)
        return self._score_source_mi(q_tf, idx)

    def score_all(self, query: str) -> List[float]:
        if not self._doc_tf:
            return []
        q_tf = Counter(self._tok(query))
        return [self._score_one(q_tf, i) for i in range(len(self._doc_tf))]

    def search(self, query: str, top_k: int) -> List[Tuple[int, float]]:
        scored = list(enumerate(self.score_all(query)))
        scored.sort(key=lambda x: x[1], reverse=True)
        return scored[:top_k]
```

- [ ] **Step 4: Run tests to verify they pass**

Run: `pytest tests/test_memory_its_retrieval.py -q`
Expected: PASS (14 passed)

- [ ] **Step 5: Commit**

```bash
git add src/agent_controller/memory/its_retrieval.py tests/test_memory_its_retrieval.py
git commit -m "feat(memory): info-theoretic engine with bounded source_mi scorer"
```

---

## Task 3: Config default + recall.py strategy registration

**Files:**
- Modify: `src/agent_controller/config.py:103`
- Modify: `src/agent_controller/memory/recall.py`
- Test: `tests/test_memory_recall.py`

- [ ] **Step 1: Write the failing tests**

Append to `tests/test_memory_recall.py`:

```python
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
```

Note: `Trajectory` is already imported at the top of `tests/test_memory_recall.py`.

- [ ] **Step 2: Run tests to verify they fail**

Run: `pytest tests/test_memory_recall.py -q`
Expected: FAIL — `ImportError: cannot import name 'info_theoretic_n'` and the default assertion fails (still `similarity`).

- [ ] **Step 3a: Change the config default**

In `src/agent_controller/config.py`, line 103, replace:

```python
    memory_recall_strategy: Literal["recent", "similarity"] = "similarity"
```

with:

```python
    memory_recall_strategy: Literal["recent", "similarity", "info_theoretic"] = "info_theoretic"
```

- [ ] **Step 3b: Add the strategy to recall.py**

In `src/agent_controller/memory/recall.py`, add the import near the top (after the `task_similarity` import on line 21):

```python
from agent_controller.memory.its_retrieval import InformationTheoreticRetrieval
```

Add this function immediately after `similarity_n` (after line 46):

```python
def info_theoretic_n(store: MemoryStore, task: str, limit: int) -> List[Trajectory]:
    """Rank trajectories by the bounded info-theoretic score, Jaccard fallback."""
    entries = store.load()
    if not entries:
        return []
    try:
        eng = InformationTheoreticRetrieval(scoring_method="source_mi")
        eng.fit([t.task for t in entries])
        scores = eng.score_all(task)
    except Exception:  # noqa: BLE001 - recall must never break the task
        return similarity_n(store, task, limit)
    scored = [(s, t) for s, t in zip(scores, entries) if s > 0.0]
    scored.sort(key=lambda item: (item[0], item[1].created_at), reverse=True)
    return [traj for _score, traj in scored[:limit]]
```

In the same file, update `get_recall_strategy` (lines 120-125) to register the new strategy. Replace:

```python
    if name == "recent":
        return recent_n
    if name == "similarity":
        return similarity_n
    logger.warning("Unknown recall strategy %r; falling back to similarity", name)
    return similarity_n
```

with:

```python
    if name == "recent":
        return recent_n
    if name == "similarity":
        return similarity_n
    if name == "info_theoretic":
        return info_theoretic_n
    logger.warning("Unknown recall strategy %r; falling back to similarity", name)
    return similarity_n
```

- [ ] **Step 4: Run tests to verify they pass**

Run: `pytest tests/test_memory_recall.py -q`
Expected: PASS (all, including the 5 new tests)

- [ ] **Step 5: Commit**

```bash
git add src/agent_controller/config.py src/agent_controller/memory/recall.py tests/test_memory_recall.py
git commit -m "feat(memory): register info_theoretic strategy and default to it"
```

---

## Task 4: Active recall path (`experience.py`)

**Files:**
- Modify: `src/agent_controller/memory/experience.py` (`_ranked_*` methods, lines 116-154; add `_text_scores`)
- Test: `tests/test_memory_experience.py`

- [ ] **Step 1: Write the failing tests**

Append to `tests/test_memory_experience.py`:

```python
from agent_controller.memory.experience import ExperienceStore
from agent_controller.memory.models import Trajectory


def _store(tmp_path):
    return ExperienceStore(
        memory_path=str(tmp_path / "traj.json"),
        skills_path=str(tmp_path / "skills.json"),
        anti_patterns_path=str(tmp_path / "anti.json"),
    )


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
```

- [ ] **Step 2: Run tests to verify they fail**

Run: `pytest tests/test_memory_experience.py -q`
Expected: FAIL — `info_theoretic` strategy currently routes to the `else` branch using `task_similarity` (works), but `test_info_theoretic_recall_falls_back_on_engine_error` fails with `AttributeError` because `InformationTheoreticRetrieval` is not yet imported/used in `experience.py`.

- [ ] **Step 3a: Add the import**

In `src/agent_controller/memory/experience.py`, replace the import on line 18:

```python
from agent_controller.memory.similarity import tag_overlap_score, task_similarity
```

with:

```python
from agent_controller.memory.its_retrieval import InformationTheoreticRetrieval
from agent_controller.memory.similarity import tag_overlap_score, task_similarity
```

- [ ] **Step 3b: Add the `_text_scores` helper**

In `src/agent_controller/memory/experience.py`, add this method to `ExperienceStore` immediately before `_ranked_skills` (before line 116):

```python
    def _text_scores(self, query: str, texts: List[str], strategy: str) -> List[float]:
        """Per-text relevance in [0,1]; best-effort with Jaccard fallback."""
        if strategy == "info_theoretic" and texts:
            try:
                eng = InformationTheoreticRetrieval(scoring_method="source_mi")
                eng.fit(texts)
                return eng.score_all(query)
            except Exception:  # noqa: BLE001 - never let recall break the task
                pass
        return [task_similarity(query, t) for t in texts]
```

- [ ] **Step 3c: Thread `strategy` into the ranking calls**

In `recall()` (lines 105-114), replace:

```python
        skills = self._ranked_skills(task, query_tags)[:limit_skills]
        if strategy == "recent":
            trajs = self.recent_trajectories(limit_trajs)
        else:
            trajs = self._ranked_trajectories(task)[:limit_trajs]
        anti = self._ranked_anti_patterns(task, query_tags)[:limit_anti]
```

with:

```python
        skills = self._ranked_skills(task, query_tags, strategy)[:limit_skills]
        if strategy == "recent":
            trajs = self.recent_trajectories(limit_trajs)
        else:
            trajs = self._ranked_trajectories(task, strategy)[:limit_trajs]
        anti = self._ranked_anti_patterns(task, query_tags, strategy)[:limit_anti]
```

- [ ] **Step 3d: Rewrite the three `_ranked_*` methods to use `_text_scores`**

Replace `_ranked_skills` (lines 116-126):

```python
    def _ranked_skills(
        self, task: str, query_tags: List[str], strategy: str = "similarity"
    ) -> List[ExperienceSkill]:
        entries = self.load_skills()
        text_scores = self._text_scores(task, [s.when for s in entries], strategy)
        scored = []
        for skill, text_score in zip(entries, text_scores):
            tag_score = tag_overlap_score(query_tags, skill.tags)
            score = max(text_score, tag_score)
            if score > 0.0:
                scored.append((score, skill))
        scored.sort(key=lambda item: (item[0], item[1].updated_at), reverse=True)
        return [skill for _score, skill in scored]
```

Replace `_ranked_trajectories` (lines 128-139):

```python
    def _ranked_trajectories(
        self, task: str, strategy: str = "similarity"
    ) -> List[Trajectory]:
        entries = self.load_trajectories()
        scores = self._text_scores(task, [t.task for t in entries], strategy)
        scored = [(s, t) for s, t in zip(scores, entries) if s > 0.0]
        scored.sort(key=lambda item: (item[0], item[1].created_at), reverse=True)
        return [traj for _score, traj in scored]
```

Replace `_ranked_anti_patterns` (lines 141-154):

```python
    def _ranked_anti_patterns(
        self, task: str, query_tags: List[str], strategy: str = "similarity"
    ) -> List[AntiPattern]:
        entries = self.load_anti_patterns()
        texts = [f"{ap.symptom} {ap.workaround}" for ap in entries]
        text_scores = self._text_scores(task, texts, strategy)
        scored = []
        for ap, text_score in zip(entries, text_scores):
            tag_score = tag_overlap_score(query_tags, ap.tags)
            score = max(text_score, tag_score)
            if score > 0.0:
                scored.append((score, ap))
        scored.sort(key=lambda item: (item[0], item[1].created_at), reverse=True)
        return [ap for _score, ap in scored]
```

- [ ] **Step 4: Run tests to verify they pass**

Run: `pytest tests/test_memory_experience.py -q`
Expected: PASS (all, including the 3 new tests)

- [ ] **Step 5: Commit**

```bash
git add src/agent_controller/memory/experience.py tests/test_memory_experience.py
git commit -m "feat(memory): route active recall path through info-theoretic scorer"
```

---

## Task 5: Docs + full regression

**Files:**
- Modify: `.env.example` (lines 77-78)
- Modify: `CLAUDE.md`

- [ ] **Step 1: Update `.env.example`**

In `.env.example`, replace lines 77-78:

```
# 动作记忆召回策略：recent（最近 N 条）/ similarity（按任务相似度排序）
MEMORY_RECALL_STRATEGY=similarity
```

with:

```
# 动作记忆召回策略：recent（最近 N 条）/ similarity（字符 bigram Jaccard）/
# info_theoretic（信息论打分，条件熵+互信息→[0,1]，CJK 友好，默认）
MEMORY_RECALL_STRATEGY=info_theoretic
```

- [ ] **Step 2: Update `CLAUDE.md`**

In `CLAUDE.md`, find the memory-layer bullet describing `memory_recall_strategy` (the line containing ``RecallTool` uses `memory_recall_strategy` (`recent`/`similarity`, default `similarity`)``). Replace that sentence with:

```
`RecallTool` uses `memory_recall_strategy` (`recent`/`similarity`/`info_theoretic`, default `info_theoretic`): `info_theoretic` scores each candidate with `memory/its_retrieval.py` (`InformationTheoreticRetrieval`, a zero-dependency Dirichlet-smoothed language-model IR with CJK char-bigram tokenization; the bounded `source_mi` score `1 − JSD(P_Q,P_D)/ln2 ∈ [0,1]` uses word frequency + character distribution, no vectors/embeddings/API); `similarity` keeps the char-bigram Jaccard `task_similarity`; `recent` keeps the v1 newest-N behavior. The engine is wired into the active `ExperienceStore.recall` path (trajectories/skills/anti-patterns all rank through `_text_scores`) and the `recall.py` strategy registry, best-effort falling back to `task_similarity` on any error.
```

- [ ] **Step 3: Run the full memory test suite**

Run: `pytest tests/test_memory_its_retrieval.py tests/test_memory_recall.py tests/test_memory_experience.py tests/test_memory_similarity.py -q`
Expected: PASS (all)

- [ ] **Step 4: Run the non-integration regression**

Run: `pytest -m "not integration" -q`
Expected: PASS except the two known pre-existing env-only failures noted in prior work (`test_uitars_settings_defaults`, `test_ocr_recognizes_text_in_image`). No memory/recall regressions.

- [ ] **Step 5: Commit**

```bash
git add .env.example CLAUDE.md
git commit -m "docs(memory): document info_theoretic recall strategy and default"
```

---

## Self-Review Notes

- **Spec coverage:** C1 词频 → Task1 `test_tokenize_keeps_term_frequency`; C2 字符分布/CJK → Task1 bigram tests; C3 条件熵+互信息 / C4 [0,1] → Task2 `_score_source_mi` + `test_score_all_in_unit_interval`; C5 zero-dep → stdlib-only engine; C6 best-effort → Task3/Task4 fallback tests. Default switch (§3.4) → Task3 `test_default_strategy_is_info_theoretic`. Active path (§3.2) → Task4. Registry (§3.3) → Task3. Docs (§3) → Task5.
- **YAGNI deviation:** `tfidf`/`information_gain`/`jensen_shannon` methods omitted (need extra `df` state or duplicate `source_mi`); flagged in header. `explain()` omitted (debug-only, not in recall path).
- **Type consistency:** `tokenize(text, min_token_length=2, remove_stopwords=True)`, `InformationTheoreticRetrieval(scoring_method="source_mi")`, `.fit(list[str])`, `.score_all(str)->list[float]`, `.search(str,int)->list[tuple]`, `_text_scores(query,texts,strategy)->list[float]` — used identically across Tasks 2-4.
