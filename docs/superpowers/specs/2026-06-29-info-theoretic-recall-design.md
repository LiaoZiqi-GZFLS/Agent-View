# 信息论召回打分（Info-Theoretic Recall）设计

> 把记忆召回的相关性打分从「字符 bigram 集合的 Jaccard 重叠率」升级为「带语料背景的信息论概率打分」，作为可切换的第三种召回策略 `info_theoretic`，并设为默认。纯统计、零新依赖、Windows 原生、best-effort 不破坏现状。

**日期**: 2026-06-29
**状态**: 设计待评审
**关联**: memanto / Moorcheh ITS 引擎调研（`docs/moorcheh_its_analysis_report.md`，embedding 版分析，本设计是其**无 embedding 纯统计**对应物）

---

## 一、范围（Scope）

**本 spec 只覆盖一个子系统：召回相关性打分器（retrieval scorer）。**

明确**不**包含、留作独立后续 spec 的 memanto 衍生项：
- **D3 置信度排序**（最终排序 = 相关性 × confidence）
- **D5 冲突感知**（contradiction / supersede 标注）
- **D2 时间衰减**（recency decay）

本设计只产出 `info_theoretic` 这一打分策略，自身即可独立工作、独立测试。上述三项与本打分器**正交**：它们改的是「排序时如何复合/过滤」，本 spec 改的是「单条相关性怎么算」。复合点（`final_rank = relevance × confidence`）在本设计中仅作为前向接口预留，不实现。

---

## 二、目标与硬约束

来自用户的硬规格（逐字）：

> 只统计**词频**、**字符分布**，计算**香农条件熵**、**互信息**。输入是原始文本字符串，输出 **0~1** 相关性分数。全程无向量、无 Embedding、无 API 调用，纯统计计算。

由此推导的不可协商约束：

| # | 约束 | 设计落点 |
|---|------|---------|
| C1 | 统计**词频** | 用 term frequency（多重集计数），不用集合 |
| C2 | 统计**字符分布** | ASCII 走词 token，CJK 走字符 bigram（顺带解决中文，无需分词） |
| C3 | 香农**条件熵** + **互信息** | 二元信源公式：`relevance = 1 − I(T;S)/log2`（见 §四） |
| C4 | 输出严格 **[0,1]** | 用 JSD/log2 归一化，天然有界，无需任意缩放参数 |
| C5 | 无向量 / 无 Embedding / 无 API | 纯 stdlib（`math`/`collections`/`re`），不引 numpy |
| C6 | best-effort | 任何异常回退到现有 `task_similarity`（Jaccard），最坏即今天行为 |

---

## 三、组件与文件结构

| 文件 | 动作 | 职责 |
|------|------|------|
| `src/agent_controller/memory/its_retrieval.py` | 新建 | 信息论检索引擎：分词、语料/文档语言模型、打分 |
| `src/agent_controller/memory/recall.py` | 改 | 新增 `info_theoretic_n` 策略 + 注册进 `get_recall_strategy`，文档串同步 |
| `src/agent_controller/memory/experience.py` | 改 | 活跃召回路径：`_ranked_*` 在 `info_theoretic` 策略下走引擎打分 |
| `src/agent_controller/config.py` | 改 | `memory_recall_strategy` 扩枚举值 + 默认改 `info_theoretic` |
| `.env.example` | 改 | 记录新默认与可选值 |
| `CLAUDE.md` | 改 | memory 层文档同步 |
| `tests/test_memory_its_retrieval.py` | 新建 | 引擎单元测试（分词/打分/[0,1]/CJK/退化） |
| `tests/test_memory_recall.py`（若存在则扩，否则新建） | 改/建 | 策略分派 + 活跃路径集成测试 |

### 3.1 `its_retrieval.py` —— 引擎

忠实移植用户提供的 `InformationTheoreticRetrieval`（Zhai & Lafferty 2001 Dirichlet 平滑语言模型 IR），改为**纯 stdlib**（去 numpy），并做两处适配：

**(a) 分词 `_tokenize(text) -> List[str]`（C1+C2）**

```
text = text.lower()
words   = re.findall(r"[a-z0-9]+", text)                 # ASCII 词（词频）
cjk_runs = re.findall(r"[一-鿿]+", text)          # 连续中文段
bigrams = [run[i:i+2] for run in cjk_runs for i in range(len(run)-1)]
unigrams = [run for run in cjk_runs if len(run) == 1]     # 单字兜底，避免丢失
tokens = [w for w in words if len(w) >= min_token_length] + bigrams + unigrams
```

- 返回 **list（保留重复）** → `Counter` 得到词频，满足 C1。
- CJK → 字符 bigram，满足 C2 与中文，无需 jieba。
- 与现有 `similarity.py::_bigrams` 同源思路，但作用于「CJK 子串」而非整串，避免把空格/标点夹进 bigram。

**(b) 默认打分方法 `source_mi`（C3+C4，见 §四）** —— 新增 `_score_source_mi`，作为引擎默认 `scoring_method`。用户原引擎的 6 种方法（`kl_divergence` / `query_likelihood` / `jensen_shannon` / `mutual_information` / `tfidf` / `information_gain`）**全部保留**作可切换备选（它们是无界排序分，非 [0,1]，仅供实验/调试/`explain`）。

引擎公开 API（被 recall 调用的最小面）：

```python
class InformationTheoreticRetrieval:
    def __init__(self, scoring_method: str = "source_mi",
                 mu: float | None = None, min_token_length: int = 1,
                 remove_stopwords: bool = True): ...
    def fit(self, documents: list[str]) -> "InformationTheoreticRetrieval": ...
    def score_all(self, query: str) -> list[float]:   # 与 fit 的 documents 顺序对齐
        ...
    def search(self, query: str, top_k: int) -> list[tuple[int, float]]: ...
    def explain(self, query: str, doc_index: int) -> dict:  # 词级贡献，调试用
        ...
```

`fit` 构建：每文档 token 多重集 `doc_tf`、文档长度、集合背景 `P(w|C)`（Laplace 平滑）、每文档 Dirichlet 平滑语言模型 `P(w|θ_D)=(tf_{w,D}+μ·P(w|C))/(|D|+μ)`；`mu` 缺省 = 平均文档长度。

### 3.2 `experience.py` —— 活跃召回路径接入

`ExperienceStore.recall(strategy=…)` 是 `RecallTool` 实际走的路径。新增私有打分助手，按策略选打分器：

```python
def _text_scores(self, query: str, texts: list[str], strategy: str) -> list[float]:
    """Return per-text relevance in [0,1]; best-effort with Jaccard fallback."""
    if strategy == "info_theoretic" and texts:
        try:
            eng = InformationTheoreticRetrieval(scoring_method="source_mi")
            eng.fit(texts)
            return eng.score_all(query)
        except Exception:  # noqa: BLE001 — 退回 Jaccard，绝不让召回炸
            pass
    return [task_similarity(query, t) for t in texts]
```

三个 `_ranked_*` 改为用它（语料 = 被排序项的文本集，从而获得「背景压制常见词」效应）：
- `_ranked_trajectories`: texts = `[t.task for t in entries]`
- `_ranked_skills`: texts = `[s.when for s in entries]`，仍与 `tag_overlap_score` 取 `max`
- `_ranked_anti_patterns`: texts = `[f"{ap.symptom} {ap.workaround}" for ap in entries]`，仍与 `tag_overlap_score` 取 `max`

`strategy == "recent"` 行为不变（`_ranked_trajectories` 不参与，直接 `recent_trajectories`）。`strategy in {"similarity", 未知}` → 走 Jaccard（今天行为）。

### 3.3 `recall.py` —— 策略注册（一致性）

虽然 `get_recall_strategy`/`similarity_n` 目前未被 src 调用，但作为模块对外的策略注册表（测试与潜在直接调用方依赖），同步加入新策略以免文档与行为脱节：

```python
def info_theoretic_n(store: MemoryStore, task: str, limit: int) -> List[Trajectory]:
    entries = store.load()
    if not entries:
        return []
    try:
        eng = InformationTheoreticRetrieval(scoring_method="source_mi")
        eng.fit([t.task for t in entries])
        scores = eng.score_all(task)
    except Exception:  # noqa: BLE001
        return similarity_n(store, task, limit)   # 退回 Jaccard
    scored = [(s, t) for s, t in zip(scores, entries) if s > 0.0]
    scored.sort(key=lambda it: (it[0], it[1].created_at), reverse=True)
    return [t for _s, t in scored[:limit]]
```

`get_recall_strategy` 增加 `info_theoretic` 分支；未知名仍回退 `similarity_n`（保持「召回绝不 fail-fast」语义）。

### 3.4 `config.py`

```python
memory_recall_strategy: Literal["recent", "similarity", "info_theoretic"] = "info_theoretic"
```

默认从 `similarity` 改为 `info_theoretic`（用户决定：三者并存、默认 info_theoretic）。

---

## 四、核心打分公式（`source_mi`）

把一次「查询 Q vs 文档 D」的比较建模成**二元信源** S∈{Q, D}（等先验 ½）。设 `P_Q`、`P_D` 为各自在词表 `V = vocab(Q) ∪ vocab(D)` 上的平滑词分布（`P_D` 用 Dirichlet 平滑、含集合背景 `P(w|C)`；`P_Q` 用轻量 Laplace；二者各自在 V 上归一）。令混合分布 `M = ½P_Q + ½P_D`。

$$
\begin{aligned}
\text{条件熵}\quad H(T\mid S) &= \tfrac12 H(P_Q) + \tfrac12 H(P_D)\\
\text{互信息}\quad I(T;S) &= H(M) - H(T\mid S) \;=\; \mathrm{JSD}(P_Q, P_D)\ \in[0,\ \log 2]\\
\textbf{relevance}(Q,D) &= 1 - \frac{I(T;S)}{H(S)} \;=\; 1 - \frac{\mathrm{JSD}(P_Q,P_D)}{\log 2}\ \in[0,1]
\end{aligned}
$$

其中 `H(S) = log 2`（二元等先验信源熵）= `JSD` 的理论上界，故归一化后严格落 [0,1]。

**性质 / 自检**：
- `P_Q = P_D` ⟹ `I=0` ⟹ relevance `=1`（内容完全一致）。
- 支撑完全不相交 ⟹ `JSD=log2` ⟹ relevance `=0`。
- 对称（JSD 对称）；确定性（同输入恒同输出），符合 ITS「可复现检索」精神。
- **背景压制常见词**：到处都出现的词在 `P_Q`、`P_D` 中近似相等 → 对 JSD 贡献小；稀有判别词驱动分数。Dirichlet 背景使「查询有、文档无」的常见词获非平凡 `P_D` 质量（惩罚小）、稀有词质量小（惩罚大）——即 IDF 效应。

> **为何不用 `1 − H(Q|θ_D)/H(Q)`**：交叉熵 `H(Q|θ_D) = −Σ P_Q log P_D ≥ H(Q)`（Gibbs 不等式），该式恒 ≤ 0，不可用。`source_mi`（= 归一化 JSD）是同时承载「条件熵 + 互信息」且严格 [0,1] 的正确形式。

---

## 五、数据流

```
RecallTool.forward(task)
  └─ ExperienceStore.recall(task, strategy=settings.memory_recall_strategy)
       ├─ _ranked_skills(task)        ─┐
       ├─ _ranked_trajectories(task)   ├─ 各自: texts → _text_scores(task, texts, strategy)
       └─ _ranked_anti_patterns(task) ─┘        │
                                                ├─ strategy=info_theoretic →
                                                │     ITS.fit(texts).score_all(task)  ∈[0,1]
                                                └─ 否则/异常 → task_similarity (Jaccard)
  └─ render_experience(result)  →  「可复用经验 → 历史任务 → 避坑提示」markup
```

性能：语料 = `MemoryStore` 全量（上限 200 条）+ 技能/避坑（更少）。每次召回 `fit` 一遍，纯计数，开销可忽略；确定、离线。

---

## 六、错误处理（best-effort 分层）

1. 引擎构造/`fit`/打分任何异常 → 该调用点回退 `task_similarity`（§3.2/§3.3 已含 try/except）。
2. 空语料 → 直接返回空/Jaccard，不调引擎。
3. 单词查询致 `H(P_Q)` 退化 → `source_mi` 仍定义良好（JSD 对单点分布成立）；若数值异常按 1 回退。
4. 未知 `memory_recall_strategy` → `get_recall_strategy` 回退 `similarity_n` 并告警（沿用现状）。
5. 整体仍受 `memory_enabled` 总开关；关则 `RecallTool` 早返回，引擎不触发。

**绝不**因召回打分让主任务失败——与 memory 层既有契约一致。

---

## 七、测试策略

### `tests/test_memory_its_retrieval.py`（引擎单元，无网络/模型）
- `test_tokenize_mixes_words_and_cjk_bigrams` — `"打开计算器 calc"` → 含 `打开/开计/计算/算器` 与 `calc`。
- `test_tokenize_keeps_term_frequency` — 重复词在 `Counter` 计数 >1（验证 C1）。
- `test_score_in_unit_interval` — 任意 query/doc，`source_mi` 分数 ∈ [0,1]。
- `test_identical_text_scores_one` — query 与 doc 文本相同 → ≈1.0。
- `test_disjoint_text_scores_low` — 完全不相交词 → ≈0.0。
- `test_common_term_downweighted` — 构造「查询=打开计算器」，候选 A=「打开计算器…」、B=「打开浏览器…」，语料里「打开」遍布 ⟹ `score(A) > score(B)`（验证背景压制）。
- `test_score_all_aligns_with_fit_order` — `score_all` 长度/顺序与 `fit` 文档一致。
- `test_empty_corpus_or_query_degrades` — 空语料/空查询不抛异常。

### `tests/test_memory_recall.py`（策略 + 活跃路径）
- `test_get_recall_strategy_returns_info_theoretic` — name=`info_theoretic` → `info_theoretic_n`。
- `test_get_recall_strategy_unknown_falls_back` — 未知名 → `similarity_n`（不变）。
- `test_experience_recall_info_theoretic_ranks` — `ExperienceStore` 指向 `tmp_path`，塞入若干轨迹，`strategy="info_theoretic"` 召回顺序符合相关性。
- `test_experience_recall_fallback_on_engine_error` — monkeypatch 引擎抛异常 → 仍返回（走 Jaccard），不抛。
- `test_default_strategy_is_info_theoretic` — `settings.memory_recall_strategy == "info_theoretic"`。

### 回归
```bash
pytest tests/test_memory_its_retrieval.py tests/test_memory_recall.py -q
pytest -m "not integration" -q   # 确认未破坏既有 memory/recall/experience 测试
```

---

## 八、验收

1. 单元 + 回归测试通过（上述）。
2. `python -m agent_controller.cli context` 显示 recall 策略为 `info_theoretic`。
3. 烟测：连续跑两个相似中文任务（如先「打开计算器算 1+1」后「打开计算器算 99+99」），第二个任务 `recall` 能召回第一个的轨迹，且对「打开浏览器…」类无关历史不误召回。
4. 设 `MEMORY_RECALL_STRATEGY=similarity`（或 `recent`）→ 行为回到旧策略，证明三者并存可切换。
