# Checkpoint 与状态恢复（错误恢复 Level 4）设计文档

> 状态：已通过头脑风暴确认，待转写实现计划。
> 日期：2026-06-22

## 1. 目标

实现错误恢复 **Level 4**：在桌面任务执行卡住时，让 Agent 能回到此前的一个「安全点」重新决策并重做该阶段，而不是只能终止（Level 5）。补齐设计文档 §6.2 恢复层级表中唯一未落地的一档。

## 2. 核心语义：安全点 + 重做阶段（不撤销副作用）

桌面 UI 操作大多**不可逆**——点了「发送」、删了文件，没有通用的撤销键。因此 Level 4 的「回退到 checkpoint」**不采用数据库事务式的回滚副作用**语义，而是：

- 把任务过程切成若干**阶段**，每个稳定阶段处打一个 **checkpoint（安全点）**，记录当时的屏幕状态。
- 某步卡住时，**不撤销已发生的副作用**，而是：重新截图确认当前所在 → 取回最近安全点的状态作参照 → 让 LLM 对比后**重新决策并重做该阶段**。

本质是「**分段重试**」，而非「回滚」。

## 3. 架构现实约束（决定「自动」能做到什么程度）

Agent 基于 smolagents `CodeAgent`，**控制流在 LLM 手里**（它自己写 Python 代码循环调用 tool）。框架**无法**在不经过 LLM 的情况下强行回退屏幕。因此本设计中「框架自动兜底」的真实形态是：

- **框架自动检测**：复用现有动作验证（`agent/verify.classify_change` 的 `changed`/`unchanged`/`unverified`），统计连续卡住次数。
- **框架自动建议**：达到阈值时，在动作工具的返回串里**自动追加一句** restore 建议；**执行仍由 LLM 发起**。

这与「混合」诉求一致（自动检测兜底 + 显式打点工具），且延续 Level 3「只报告不自动重试，由 LLM 决策」的一贯哲学。真正的强制回退需在 CodeAgent 外再包一层非-LLM 控制循环，复杂度大且偏离现有哲学，**不在本期范围**。

## 4. 生命周期

checkpoint **仅活在单次任务运行期的内存中**（一个栈），任务结束即弃，**不落盘、不跨会话**。理由：安全点服务于「当前任务出错时回到本任务的某阶段」；下次任务屏幕状态已变，旧安全点失效。这也使 recovery 与 memory（成功才落盘、跨会话）在生命周期上彻底分离。

## 5. 模块结构

新增横切模块 `src/agent_controller/recovery/`，与 `memory/` 平级、互不依赖：

| 文件 | 职责 | 增/改 |
|------|------|------|
| `recovery/__init__.py` | 包入口（轻量说明） | 建 |
| `recovery/models.py` | `Checkpoint` 数据类 | 建 |
| `recovery/stack.py` | `CheckpointStack` + contextvar set/get/clear（仿 `memory/recorder.py` 的 ContextVar 模式） | 建 |
| `agent/tools.py` | 新增 `CheckpointTool`/`RestoreTool` + `_note_recovery` helper + click/type 接入 | 改 |
| `memory/runner.py` | `run_task` 重构：同时承载 memory 与 recovery 两个会话级关注点 | 改 |
| `config.py` | 新增 `recovery_enabled`、`recovery_stuck_threshold` | 改 |
| `cli.py` | 注册两个 tool + 提示语引导 | 改 |
| `.env.example` | 配置示例 | 改 |

## 6. 数据模型

```python
@dataclass
class Checkpoint:
    label: str          # LLM 给安全点起的名字，如 "已打开计算器"
    markup: str         # 打点时的屏幕元素 markup（perceive_screen 的文本）
    step_index: int     # 打点时已累计的动作步数（来自 CheckpointStack.actions_seen）
    created_at: str      # ISO 8601 时间戳
```

**关键取舍：只存 markup 文本，不存截图二进制。** markup 已是 LLM 能读的文本表示，省内存且足够;「重做阶段」靠 LLM 重新决策，不需要像素级回放。

## 7. CheckpointStack（会话内栈）

`recovery/stack.py` 提供会话级栈，经模块级 `ContextVar` 暴露（仿 `memory/recorder.py`）：

- 状态：`entries: List[Checkpoint]`、`actions_seen: int`、`consecutive_unchanged: int`。
- `push(cp: Checkpoint)`：压栈。
- `peek() -> Optional[Checkpoint]`：取栈顶（最近安全点）。
- `find(label: str) -> Optional[Checkpoint]`：按 label 自栈顶向下查找最近匹配。
- `note_outcome(outcome: str) -> Optional[str]`：`actions_seen += 1`;`outcome == "changed"` 清零 `consecutive_unchanged`，`outcome == "unchanged"` 累加;累加后达到阈值则返回建议串（含栈顶 label），否则返回 `None`。`unverified` 既不累加也不清零。
- 模块级：`set_current_stack(s)` / `get_current_stack()` / `clear_current_stack()`，默认 `None`（无栈时调用方 no-op）。

## 8. 两个 tool 的行为契约

- **`checkpoint(label: str) -> str`**
  截当前屏（`perceive_screen`）→ 构造 `Checkpoint(label, markup, step_index=stack.actions_seen, created_at=now)` → 压栈 → 返回 `"已记录安全点 'label'（第 N 个）"`。
  无栈（recovery 关或在测试外）：no-op 提示。截图失败：返回失败提示且**不压空栈**。

- **`restore(label: str = "") -> str`**
  从栈取回目标安全点（`label` 为空取 `peek()`，否则 `find(label)`）→ 截当前屏 → 返回一段**对照文本**：
  ```
  # 安全点 '<label>'（打点时屏幕）
  <checkpoint.markup>

  # 当前屏幕
  <当前 markup>

  请对比两者，重新决策如何完成该阶段并继续操作。
  ```
  **`restore` 自身不点击、不打字**——只回放上下文，真正的重做动作由 LLM 接着自己发出。
  栈空：返回 `"（暂无安全点可恢复）"`。指定 label 未命中：返回 `"（未找到安全点 'label'）"`，**不静默回退到其它点**（避免回到错误的阶段）。

## 9. 自动卡住检测

click/type 在 `verify_actions` 算出 `outcome` 后调用 `_note_recovery(outcome)`：
- 从 contextvar 取栈，无栈则返回空串（no-op）。
- 调 `stack.note_outcome(outcome)`，若返回建议串则由工具**追加到返回值**，例如：
  `"; ⚠️ 已连续 2 次屏幕无变化，可 restore('已打开计算器') 回到安全点重新决策"`。
- 全程吞错：检测失败绝不拖垮已执行的动作。

阈值由 `settings.recovery_stuck_threshold`（默认 2）控制。顾问式提示，不强制执行。

## 10. 集成

### 10.1 run_task 重构（memory/runner.py）

现状：`if not settings.memory_enabled: return agent.run(task)` 直接旁路。
改为「memory 与 recovery **任一开启**就进入包装」，各自按开关 set/clear 自己的 contextvar，互不耦合：

```
if not memory_enabled and not recovery_enabled:
    return agent.run(task)

if memory_enabled:   set_current_recorder(...)
if recovery_enabled: set_current_stack(CheckpointStack())
try:
    result = agent.run(task)
finally:
    clear_current_recorder()    # 若曾设置
    clear_current_stack()       # 若曾设置
# memory：成功且非空轨迹才落盘（不变）
```

### 10.2 动作工具（agent/tools.py）

仿 `_record_step` 增 `_note_recovery(outcome) -> str`;click/type 把其返回串追加到 msg。`CheckpointTool`/`RestoreTool` 新增为独立工具类。

### 10.3 CLI（cli.py）

`create_agent` 的 tools 列表加入 `CheckpointTool()` / `RestoreTool()`;`INSTRUCTIONS` 工作流程增引导：完成一个稳定阶段后用 `checkpoint('阶段名')` 打点;若收到「连续无变化」提示或自觉卡住，用 `restore()` 回到安全点重新决策。

### 10.4 配置（config.py / .env.example）

```python
# Error recovery Level 4 (checkpoint & restore)
recovery_enabled: bool = True
recovery_stuck_threshold: int = 2
```

## 11. 错误处理（全程 best-effort）

- `recovery_enabled=false`：整体旁路，不建栈、工具给出「未启用」提示。
- 截图/栈操作异常：一律吞掉，绝不拖垮已执行的动作（仿 memory 层）。
- `checkpoint` 截图失败：不压空栈，返回失败提示。
- `restore` 栈空：返回「暂无安全点可恢复」。
- 无 contextvar 栈（测试、未包装运行）：`_note_recovery` / 工具均 no-op。

## 12. 可扩展缝

- **检测信号可换**：`note_outcome` 目前只看 `unchanged` 连击;未来可纳入异常/超时/弹窗检测等其它「卡住」信号，签名不变。
- **checkpoint 内容可增**：`Checkpoint` 现仅存 markup;未来若需像素级回放，可加截图字段，tool 与栈接口不变。
- **恢复策略可升级**：本期 `restore` 为顾问式回放;未来如需框架强制回退，可在 CodeAgent 外加控制循环，复用同一 `CheckpointStack`。

## 13. 与既有部分的关系

- **与 memory 层独立**：两者都是「任务会话」级横切关注点，共享 `run_task` 边界，但各有独立 contextvar、独立开关、独立生命周期（recovery 仅内存、memory 落盘跨会话）。互不 import。
- **与 Level 1-3 衔接**：Level 1（`with_retry`）、Level 2（`resolve` 引用降级）、Level 3（verify 回报 LLM）不变;Level 4 复用 Level 3 的 `classify_change` 输出作为「卡住」信号来源。

## 14. 测试策略（不触真实屏幕/模型）

- `recovery/models`：`Checkpoint` 字段与默认值。
- `recovery/stack`：push/peek/find(by label)/`note_outcome` 的累加、清零、阈值返回、`unverified` 既不加也不清;contextvar set/get/clear。
- 两个 tool：注入 contextvar 栈、patch `perceive_screen`/截图，验证返回串与压栈行为;栈空/截图失败分支。
- 动作工具自动检测：连续 `unchanged` 达阈值时 msg 追加建议、`changed` 清零后不再追加。
- `run_task`：memory 关 / recovery 开仍进入包装并建栈;两者皆关时直接旁路;栈在 finally 被 clear。
- `cli`：`create_agent().tools` 含 `checkpoint` / `restore`。

## 15. 验收

- 上述单测全绿，`pytest -m "not integration" -q` 通过。
- 设计文档 §6.2 把 Level 4 由 `⏳ 第二阶段` 改为 `✅`;§8.2 勾选「checkpoint 与状态恢复」;README 路线图勾选对应项并在配置表补 recovery 两项。
