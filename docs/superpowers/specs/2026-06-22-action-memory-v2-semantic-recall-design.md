# 动作记忆层 v2：语义召回设计文档

> **主题**：Action Memory 动作记忆层 v2
> **日期**：2026-06-22
> **版本**：v2.0
> **状态**：已通过头脑风暴确认，待写实现计划
> **范围**：仅语义召回（相似任务排序检索）；轨迹重放留作下一期独立循环。

---

## 1. 目标与定位

在 v1「顾问式」基础上，把 `recall` 工具从**最近 N 条**升级为**按任务相似度排序返回最相关 N 条**，让 LLM 在记忆库变大时仍能优先看到与当前任务语义最接近的历史成功路径。

延续 v1 原则：
- **顾问优先、LLM 主导**：召回只是排序，不改变工具调用和决策主体。
- **可扩展性一等目标**：召回策略通过统一签名函数 + 配置选择，后续可替换为 embedding/向量库而不改调用方。
- **best-effort 隔离**：任何召回策略失败都降级，不拖垮主任务。
- **零重依赖**：v2 默认实现纯 Python，无 embedding 模型、无网络调用、无额外第三方库。

---

## 2. 架构与文件结构

v1 数据流与数据模型完全保留。本次只新增一个召回策略实现，并把硬编码的 `recent_n` 改为可配置选择。

| 文件 | 职责 | 增/改 |
|------|------|------|
| `src/agent_controller/memory/similarity.py` | 纯函数 `task_similarity(a, b) -> float`：字符 bigram + Jaccard，零依赖 | 建 |
| `src/agent_controller/memory/recall.py` | 新增 `similarity_n` 策略；新增 `get_recall_strategy` 选择器；保留 `recent_n`、`render_markup` | 改 |
| `src/agent_controller/config.py` | 新增 `memory_recall_strategy: Literal["recent", "similarity"] = "similarity"` | 改 |
| `src/agent_controller/agent/tools.py` | `RecallTool` 由硬编码 `recent_n` 改为 `get_recall_strategy()(...)` | 改 |
| `.env.example` | 配置示例 | 改 |
| `README.md` / `docs/superpowers/specs/2026-06-21-action-memory-design.md` | 文档同步 | 改 |

### 2.1 与既有架构的关系

`memory/` 仍是第五个横切模块；v2 只改其内部 **召回策略** 子模块，不影响记录、存储、会话边界。核心四层、动作工具 `_record_step`、CLI 提示语均不变。

---

## 3. 召回策略统一签名

所有召回策略保持同一签名：

```python
def strategy(store: MemoryStore, task: str, limit: int) -> List[Trajectory]: ...
```

`RecallTool` 通过选择器拿到该函数后直接调用：

```python
strategy = get_recall_strategy()
trajs = strategy(MemoryStore(settings.memory_path), task, settings.memory_recall_limit)
```

调用点一次改动后，后续新增策略只需：写新函数 → 在选择器注册 → 用户改配置即可，无需再动 `RecallTool`。

---

## 4. 相似度算法

### 4.1 `task_similarity(a: str, b: str) -> float`

- 把字符串切成**字符 bigram**集合（overlapping 2-char tokens）。
  - 例：`"打开计算器"` → `{"打开", "开计", "计算", "算器"}`
- 计算两个集合的 **Jaccard 相似度**：`|A ∩ B| / |A ∪ B|`。
- 边界：空串或单字符无法形成 bigram → 返回 `0.0`。
- 零依赖、无需分词、对中文友好、可离线、可独立测。

> 不选 TF-IDF / 编辑距离 / 词袋的原因：任务描述短（通常 5~20 字），bigram 对顺序和局部共现敏感，对中文无需分词，且无超参数。

### 4.2 `similarity_n(store, task, limit)`

1. 加载所有轨迹。
2. 对每条 `traj` 计算 `task_similarity(task, traj.task)`。
3. **丢弃相似度 `0.0` 的条目**（纯噪声过滤，无魔数阈值）。
4. 剩余按相似度 **降序** 排列；同分按 `created_at` **新→旧** 作为 tie-break（保证最新成功路径优先）。
5. 取前 `limit` 条。

---

## 5. 可插拔策略选择器

新增 `get_recall_strategy(name: Optional[str] = None) -> Callable[..., List[Trajectory]]`：

- `name` 默认取 `settings.memory_recall_strategy`。
- `"similarity"` → 返回 `similarity_n`。
- `"recent"` → 返回 `recent_n`（v1 行为，可回退）。
- 未知值 → 回退到 `similarity_n`，并 `logger.warning` 提示（best-effort）。

风格仿 `perception/detector.py` 的 `get_detector(backend)` 和 `ocr.py` 的 `get_ocr_engine()`：用 `Literal` + `if/elif/else` 分支，清晰可扩展。

---

## 6. 配置

`config.py` 的 `Settings` 新增一项：

```python
# Action memory recall strategy
memory_recall_strategy: Literal["recent", "similarity"] = "similarity"
```

`.env.example` 对应追加：

```text
# 动作记忆召回策略：recent（最近 N 条）/ similarity（按任务相似度排序）
MEMORY_RECALL_STRATEGY=similarity
```

v1 已有的 `memory_enabled`、`memory_path`、`memory_recall_limit` 不变。

---

## 7. 错误处理

- `similarity_n` 内部某条轨迹计算出错（理论上仅当 task 非字符串时）→ 跳过该条，继续。
- `get_recall_strategy` 遇到未知配置 → 回退 `similarity_n`，log 警告。
- `MemoryStore.load()` 失败 → `RecallTool` 仍按 v1 现有路径降级为 "（暂无历史记忆）"。
- 全程不向上抛异常，不拖垮主任务。

---

## 8. 可扩展性（v2 后的演进路径）

| 维度 | v2 实现 | 未来替换方式 |
|------|---------|--------------|
| 召回策略 | `similarity_n`（bigram-Jaccard） | 新增 `embedding_n` / `llm_menu` 函数，在选择器注册；调用方不变 |
| 存储索引 | 无；全库线性扫描（200 条上限，O(N) 足够） | 如需上万条，可给 `MemoryStore` 加内存索引或换 SQLite/向量库 |
| 重放 | 不做 | 独立 spec → `memory/replay.py` |
| 字段级脱敏 | 不做 | 在 `_record_step` 或序列化处插入 redactor 钩子 |

---

## 9. 测试策略

零屏幕 / 零 LLM / 零模型：

- `tests/test_memory_similarity.py`：
  - 完全相同的任务 → 相似度 1.0
  - 部分重叠 → 0.0 < sim < 1.0
  - 零重叠 → 0.0
  - 空串 / 单字符 → 0.0
  - 一个字符差异的任务保持较高相似度

- `tests/test_memory_recall.py` 追加：
  - `similarity_n` 返回顺序：最相关排最前、零重叠被过滤
  - `similarity_n` 同分按 `created_at` 新→旧
  - `get_recall_strategy("recent")` / `("similarity")` / (未知值) 返回正确函数
  - `RecallTool` 按 `memory_recall_strategy` 选择策略（patch settings）

- 原有 `recent_n` 测试保持绿色（作为 `"recent"` 策略）。

---

## 10. v2 范围边界（YAGNI）

**做**：`similarity.py` 算法、`similarity_n` 策略、`get_recall_strategy` 选择器、`memory_recall_strategy` 配置、`RecallTool` 调用点改一行、文档。

**不做（后续）**：轨迹重放、embedding 向量、字段级脱敏、持久化索引、命名技能/宏、跨设备同步。

---

## 11. 自我审查

- **占位符**：无 TBD/TODO。
- **一致性**：策略签名保持 `(store, task, limit) -> List[Trajectory]`，与 v1 预留的替换缝一致；选择器模式仿 `get_detector`/`get_ocr_engine`。
- **范围**：仅语义召回，重放明确划出。
- **歧义**：默认策略为 `similarity`；`recent` 可回退；未知配置回退 `similarity` 并 warning。
