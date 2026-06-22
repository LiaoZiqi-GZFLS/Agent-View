# 动作记忆层设计文档（v1：顾问式，重放就绪）

> **主题**：Action Memory 动作记忆层
> **日期**：2026-06-21
> **版本**：v1.0
> **状态**：v1 已实现；v2 语义召回见 [./2026-06-22-action-memory-v2-semantic-recall-design.md](./2026-06-22-action-memory-v2-semantic-recall-design.md)

---

## 1. 目标与定位

让 Agent **记住成功完成过的任务路径，并在相似任务时复用**，减少重复试错与 token 消耗。

第一版（v1）只做**顾问式**：成功任务的动作轨迹自动落盘，`recall` 工具把历史轨迹注入给 LLM 作参考，**由 LLM 自行决定是否模仿**。不做自动重放——重放对界面变化脆弱、测试面大，留作下一期。但 **v1 的数据模型设计成「重放就绪」**：重放所需的字段（解析坐标、每步验证结论）现在就记录下来，下一期接重放时数据无需迁移。

### 1.1 设计原则（贯穿全文）

1. **顾问优先、LLM 主导**：记忆是建议而非强制，LLM 看到历史后自主决策。
2. **可扩展性是一等目标**（用户明确要求）：召回策略、存储后端、是否重放，都通过清晰接口隔离，v1 给最简实现，后续可逐项替换而不动调用方。见 §7。
3. **best-effort 隔离**：记忆是旁路增强，任何记忆相关失败都**绝不**拖垮主任务。沿用已落地的动作验证层风格。
4. **只记成功路径**：失败 run 丢弃，不污染记忆。

### 1.2 与现有架构的关系

当前 `CodeAgent` 每次 `agent.run(task)` 无状态、从零开始。记忆层作为**第五个横切模块** `memory/`，与感知/表示/执行/Agent 四层解耦：动作工具在执行时把步骤推给会话级 recorder，外层 `run_task()` 负责起止与落盘，新增 `recall` 工具供 LLM 召回。核心四层不依赖 memory，memory 可整体关闭或移除而不影响主流程。

---

## 2. 架构与组件

新增独立模块 `src/agent_controller/memory/`：

| 文件 | 职责 | 依赖 |
|------|------|------|
| `memory/models.py` | `TrajectoryStep` / `Trajectory` 数据类（纯结构 + 序列化） | 无 |
| `memory/store.py` | `MemoryStore`：JSON 文件读/写/去重/上限淘汰（纯 I/O） | models |
| `memory/recorder.py` | `TrajectoryRecorder` 会话缓冲 + 模块级 contextvar（`set/get/clear` 当前 recorder） | models |
| `memory/recall.py` | 召回策略：`recent_n`（v1 默认），接口预留替换 | store, models |
| `memory/runner.py` | `run_task(agent, task)`：建 recorder → 跑 → 成功落盘 → 必清理 | store, recorder, perception.window, config |

改动点：

- `agent/tools.py`：
  - 新增 `RecallTool`（工具名 `recall`，入参 `task`）。
  - 4 个动作工具（`Click`/`Type`/`Press`/`LaunchApp`）执行后调用 `_record_step(...)`：若存在「当前 recorder」则推一步，否则什么都不做（recorder 为 None 时零侵入，现有测试不受影响）。
- `cli.py`：`agent.run(task)` → `run_task(agent, task)`。
- `config.py`：新增三项配置（§5）。

### 2.1 循环依赖核查

`memory` 单向依赖 `perception.window`、`config`、`models`；`agent.tools` 依赖 `memory`。`perception`/`config` 不反向依赖 `agent`/`memory`。模块级 import 安全，无环。

---

## 3. 数据模型（重放就绪）

```python
# memory/models.py
from dataclasses import dataclass, field
from typing import Optional, Tuple, List


@dataclass
class TrajectoryStep:
    tool: str                                   # "click" | "type" | "press" | "launch_app"
    target: Optional[str] = None                # LLM 传入的引用(ID/文本/"x,y")——重放据此重解析
    text: Optional[str] = None                  # type 的输入文本
    key: Optional[str] = None                   # press 的按键
    app_name: Optional[str] = None              # launch_app 的应用名
    coords: Optional[Tuple[int, int]] = None    # 解析出的物理点击点（重放兜底提示）
    outcome: str = "unverified"                 # "changed"|"unchanged"|"unverified"（复用动作验证层）


@dataclass
class Trajectory:
    task: str                                   # 用户任务描述（recall 菜单键 / 去重键）
    app: str                                    # 任务开始时活动窗口标题（上下文）
    steps: List[TrajectoryStep] = field(default_factory=list)
    created_at: str = ""                        # ISO 8601 时间戳
```

落盘为 JSON 数组（`List[Trajectory]` 的 dict 形式）。

**字段取舍说明：**

- `target`（引用字符串）：v1 顾问展示的核心；下一期重放据此**重解析**（文本/坐标引用对 ID 不稳定天然鲁棒；纯 ID 引用因每次截图重置无法跨会话复用，重放时回退到 `coords` 或重新检测）。
- `coords`、`outcome`：**v1 记录但不使用**，专为重放预留。`outcome` 复用 `VERIFY_ACTIONS` 动作验证层的「changed/unchanged」结论——下一期重放可据此判断某步是否本应改变屏幕，作为重放的验证信号。
- `created_at`：用于上限淘汰排序与展示。由 `runner` 在 Python 侧用 `datetime` 生成。

---

## 4. 数据流

### 4.1 记录（成功才存）

```
run_task(agent, task) -> result:
    if not settings.memory_enabled:
        return agent.run(task)                       # 完全旁路

    rec = TrajectoryRecorder(task=task, app=get_active_window().title)
    set_current_recorder(rec)
    try:
        result = agent.run(task)                     # 工具执行时逐步 push 进 rec
    except Exception:
        raise                                        # 失败 → finally 清理，不保存
    finally:
        clear_current_recorder()

    try:
        MemoryStore(settings.memory_path).add(rec.to_trajectory())   # 仅成功到达此处
    except Exception:
        logger.warning(...)                          # best-effort：落盘失败不影响已完成的任务
    return result
```

动作工具内（以 click 为例）：

```
def forward(self, target):
    ... 解析、点击、（verify_actions 时）验证 ...
    _record_step(TrajectoryStep(
        tool="click", target=target, coords=(cx, cy), outcome=<验证结论或 "unverified">,
    ))
    return msg
```

`_record_step` 实现：

```
def _record_step(step):
    rec = get_current_recorder()
    if rec is None:
        return                                       # 非记录场景（含测试）零侵入
    try:
        rec.add_step(step)
    except Exception:
        pass                                         # 记录失败绝不拖垮动作
```

### 4.2 召回（LLM 自选）

```
recall(task) 工具:
    if not settings.memory_enabled:
        return "（记忆功能未启用）"
    try:
        entries = recall_strategy(MemoryStore(settings.memory_path),
                                  task, limit=settings.memory_recall_limit)
    except Exception:
        return "（暂无历史记忆）"                       # best-effort
    if not entries:
        return "（暂无历史记忆）"
    return render_markup(entries)                     # 任务 + app + 编号步骤的可读文本
```

v1 的 `recall_strategy = recent_n`：返回**最近 N 条**轨迹，不做服务端语义排序（贯彻「LLM 自选」——由 LLM 读完菜单自行判断哪条相关、是否模仿）。

**已知局限**：库变大后「最近 N」可能漏掉真正相关项。这是 v1 的有意取舍；§7 给出扩展路径（替换 `recall_strategy` 即可，调用方不变）。

### 4.3 LLM 如何被引导使用

`cli.py` 的 `INSTRUCTIONS` 增补一句：开始新任务时可先调用 `recall(task)` 查看是否有相似任务的历史成功路径，有则参考、无则正常执行。

---

## 5. 配置项

`config.py` 的 `Settings` 新增（沿用 snake_case 字段 / 大写 env 约定）：

```python
    # Action memory
    memory_enabled: bool = True
    memory_path: str = "memory/trajectories.json"
    memory_recall_limit: int = 5
```

`.env.example` 对应追加：

```text
# 动作记忆：记录成功任务路径，相似任务时供 LLM 参考（true/false）
MEMORY_ENABLED=true
# 记忆库 JSON 路径
MEMORY_PATH=memory/trajectories.json
# recall 一次返回的历史轨迹条数上限
MEMORY_RECALL_LIMIT=5
```

总条数上限（淘汰阈值）为 `store.py` 内模块常量 `_MAX_ENTRIES = 200`，避免配置膨胀；如需可后续提升为配置项。

> 注：`memory/` 默认落盘目录建议加入 `.gitignore`（记忆是运行期数据，不入库）。

---

## 6. 错误处理与隐私

### 6.1 best-effort 隔离

- store 读/写、recorder 推步、recall 查询的所有异常都被捕获并降级（log 警告或返回软提示），**绝不向上抛**到主任务。
- 文件缺失或 JSON 损坏 → 视为空库（recall 返回「暂无记忆」，写入照常新建）。
- 只记录成功 run；抛异常的 run 丢弃缓冲，不落盘。
- `memory_enabled=false` 完全旁路记录与召回。

### 6.2 去重与增长

- `MemoryStore.add(traj)`：若已存在 `task` 字符串完全相同的条目，**替换**为新条（保留最新成功路径）；否则追加。
- 超过 `_MAX_ENTRIES` → 按 `created_at` 淘汰最旧，保最近。

### 6.3 隐私

`type` 的文本原样记录，可能含密码等敏感内容。v1 处理：

- 文档明确风险；提供 `MEMORY_ENABLED=false` 全局关闭。
- 字段级脱敏（如按目标字段名遮罩、敏感词过滤）列为后续增强，不在 v1。

---

## 7. 可扩展性（明确的演进路径）

v1 给最简实现，但每个易变维度都留了替换缝，调用方不变：

| 维度 | v1 实现 | 未来替换方式 |
|------|---------|--------------|
| **召回策略** | `memory/recall.py` 的 `recent_n(store, task, limit)` | 新增 `similarity_n` / `embedding_n` / `llm_menu` 函数，`recall` 工具按配置选策略（参照 `get_detector`/`get_ocr_engine` 的可插拔后端模式）。数据模型不变。v2 已引入 `similarity_n`（bigram-Jaccard）作为零依赖默认策略，策略选择器 `get_recall_strategy` 预留了 embedding 替换缝。 |
| **存储后端** | `MemoryStore` 封装 JSON 文件 I/O | 抽 `BaseMemoryStore` 接口，加 `SQLiteMemoryStore` / 向量库实现；`runner`/`recall` 只依赖接口。 |
| **重放** | 不做（数据已就绪：`coords`+`outcome`+`target`） | 新增 `memory/replay.py`：逐步重解析 `target`→执行→用动作验证层确认→失败交回 LLM。数据无需迁移。 |
| **隐私脱敏** | 仅可关闭 | 在 `_record_step` 或 `Trajectory` 序列化处插入 redactor 钩子。 |
| **记忆粒度** | 整条任务轨迹 | 数据模型可加 `tags`/`window`/参数化字段，支持子轨迹或命名技能而不破坏现有条目。 |

设计约束：**新增能力靠加文件/加分支，不靠改调用方**。`run_task`、`recall` 工具、动作工具的 `_record_step` 调用点保持稳定。

---

## 8. 测试策略

全部不触真实屏幕/真实 LLM：

- **store**：存读往返、同任务替换去重、超限淘汰最旧、文件缺失/JSON 损坏 → 空库。
- **recorder**：推步、`to_trajectory` 形状正确、contextvar `set/get/clear` 隔离（一个 run 的 recorder 不泄漏到下一个）。
- **recall 策略**：`recent_n` 返回顺序与 limit。
- **动作工具**：recorder 激活时各工具推出正确的 `TrajectoryStep`（含 coords/outcome）；recorder 为 None 时不推（断言现有工具测试仍绿）。
- **recall 工具**：空库软提示、有库返回含任务+步骤的标记文本、遵守 `memory_recall_limit`、`memory_enabled=false` 旁路。
- **runner**：成功（mock `agent.run` 正常返回）落盘一条；`agent.run` 抛异常 → 不落盘且 recorder 被清理；`memory_enabled=false` → 直接旁路不建 recorder。用 tmp 路径 + mock agent。

---

## 9. v1 范围边界（YAGNI）

**做**：数据模型、JSON store（去重+上限）、会话 recorder + contextvar、4 个动作工具记录、`recall` 工具（recent_n）、`run_task` 包装、config 三项、cli 接线与提示语、文档。

**不做（后续）**：自动重放、相似度/embedding 召回、字段级脱敏、SQLite/向量存储、命名技能/宏、跨设备同步。

---

## 10. 自我审查

- **占位符**：无 TBD/TODO。
- **一致性**：架构（§2）、数据模型（§3）、数据流（§4）、测试（§8）相互对齐；`coords`/`outcome` 在 §3 定义、§4 写入、§7 重放消费，链条闭合。
- **范围**：聚焦单一可实现计划（v1 顾问式），重放等明确划出。
- **歧义**：召回 v1 明确为「最近 N 条、无语义排序」；去重明确为「同 task 替换」；记录明确为「仅成功」。
