# 交互模式(Interactive Chat Mode)设计

- 日期:2026-06-28
- 分支:`perception-optimization`
- 状态:已通过设计评审,待写实现计划

## 1. 背景与目标

当前 `python -m agent_controller.cli` 是一次性命令式:传一个任务字符串 → 跑完打印结果 → 进程退出。每跑一个任务都要重新启动 MCP 子进程、重建 agent、付一次 PaddleOCR 冷启动(`warmup_perception`,>30s)。

目标:增加一个**交互模式(REPL)**,让进程常驻,用户一句句敲任务、连续响应,且 **同一次会话内 agent 能"记得"上一轮的对话/操作**(可接"再点一下那个按钮"这类指代)。

非目标(本期不做):

- 不改变现有单次 `run` 模式的任何行为。
- 不让 `:context`/`:compact` 反映 agent 的跨轮对话上下文(见 §5 局限)。
- 不为 Ctrl-C 状态机写脆弱的 stdin 模拟单测(靠手动验收)。

## 2. 关键约束:连续记忆 ↔ 分层规划冲突

连续记忆依赖 smolagents 的 `agent.run(reset=False)`——下一轮不清空 LLM 对话历史。但默认开启的 `Orchestrator`→`Worker` 每个子任务都 `agent.run(prompt, reset=True)`,会在每轮内部反复清空上下文,跨轮连续记忆无法存活。

**结论:chat 模式强制走扁平单 agent 路径(`planning=False`),连续记忆才成立。** 单次 `run` 模式不受影响,`planning` 照旧。这也符合交互场景——"规划"由用户逐句输入承担,扁平单 agent 更贴合。

两种"记忆"各司其职、语义不冲突:

- **连续的**:LLM 对话上下文(`agent.memory`,靠 `reset=False`)。
- **按轮独立的**:动作轨迹记录 + recovery checkpoint(每次 `run_task` 调用新建);磁盘记忆库(trajectories.json)照常跨轮累积。

## 3. 架构与模块划分

I/O 与编排放 `cli.py`,可单测的判定逻辑抽到新模块 `src/agent_controller/repl.py`。

### 3.1 `ChatSession`(`src/agent_controller/repl.py`)

纯逻辑,不碰 stdin/stdout / 真 LLM / 真 MCP。

- 状态:`agent`、`_reset_next: bool`(首轮 `True`)、`_run_task`(默认指向 `memory.runner.run_task`,可注入便于测试)。
- `dispatch(line: str) -> DispatchResult`:
  1. 空行 / 纯空白 → 忽略(`output=""`,`should_exit=False`)。
  2. 元命令(先于任务判定):
     - `exit` / `quit` → `should_exit=True`。
     - `:reset` → `_reset_next=True`,返回提示 `✓ 会话记忆已清空,下一轮重新开始`,**不调用 agent**。
     - `:context` → `ContextSkill().run({})`,返回其输出。
     - `:compact` → `CompactSkill().run({})`,返回其输出。
  3. 其它 → 任务:`self._run_task(agent, line, reset=self._reset_next, planning=False)`;
     - 成功 → 把 `_reset_next` 置 `False`,返回结果文本。
     - 抛异常 → 捕获,返回带错误文本的 `DispatchResult`、`should_exit=False`,**且不翻转 `_reset_next`**(会话继续,下一轮仍延续之前上下文)。
- `DispatchResult`(小数据类):`output: str`、`should_exit: bool`。
- `dispatch` 只返回结果、不 print —— 测试时喂字符串、断返回值即可。

### 3.2 `_run_chat()`(`src/agent_controller/cli.py`)

负责真实 I/O 与生命周期:

1. 起 MCP manager(`await manager.start()`)、`create_agent()`、`warmup_perception()` —— 各一次。
2. 建 `ChatSession(agent)`。
3. `while` 循环:`input(prompt)` → `session.dispatch(line)` → print `output` → 按 `should_exit` 决定退出。
4. `finally`:`await manager.stop()`。
5. Ctrl-C / Ctrl-D 状态机(见 §4)在这层处理。

## 4. Ctrl-C / Ctrl-D 状态机

- **任务执行中**(`session.dispatch` 抛 `KeyboardInterrupt`):捕获,打印 `⚠ 已中断当前任务`,回到提示符(**不退出**)。该轮未正常完成,`_reset_next` 不翻转。
- **空提示符等待输入时**按 Ctrl-C(`input()` 抛 `KeyboardInterrupt`):
  - 若 `_interrupt_armed` 已为 `True` → 退出。
  - 否则打印 `再按一次 Ctrl-C 退出`,置 `_interrupt_armed=True`。
  - **任何正常输入(含回车/任务/元命令)都把 `_interrupt_armed` 清回 `False`** → 必须"连续两次"才退出,避免误退。
- **Ctrl-D / EOF**(`input()` 抛 `EOFError`):直接优雅退出(EOF 是明确结束信号,无需二次确认)。

注:`_interrupt_armed` 是 `_run_chat` 循环的本地状态,不属于 `ChatSession`。

## 5. 元命令 `:context` / `:compact` 的局限(已知、刻意)

这两个 skill 通过 contextvar 读"当前 `TrajectoryRecorder`",而 recorder 只在 `run_task` 执行期间存在。在 REPL 轮次**之间**(提示符等待时)没有活动 recorder,所以它们反映的是 skill 的独立视图(与现有 `cli.py compact` / `context` 子命令一致),**不会**显示 agent 的跨轮对话上下文大小。让它们反映对话上下文需额外接线,属后续增强,本期不做。

## 6. `run_task` 参数扩展(`src/agent_controller/memory/runner.py`)

```python
def run_task(agent, task: str, *, reset: bool = True, planning: bool | None = None):
```

- `reset: bool = True` —— 透传给扁平路径 `agent.run(task, reset=reset)`。默认 `True` = 现有行为(smolagents 默认即 `reset=True`)。
- `planning: bool | None = None` —— `None` 沿用 `settings.planning_enabled`(现有行为);chat 显式传 `False` 强制扁平路径。

改动点:

- `plan_on = settings.planning_enabled if planning is None else planning`(原直接读 settings)。
- 扁平分支 `result = agent.run(task)` → `result = agent.run(task, reset=reset)`。
- planning 分支 `Orchestrator(agent).run(task)` 不变(chat 传 `planning=False` 不会走到;`reset` 对其无意义,忽略)。
- recorder / checkpoint per-call、反思、经验提取、`finally` 持久化 —— **完全不动**。

所有现有调用(`*` 之后为 keyword-only,默认值不变)逐字节兼容。

> 实现前先核对当前安装的 smolagents 版本 `MultiStepAgent.run` 是否接受 `reset` kwarg。若不接受,降级为在 chat 内手动保留/清空 `agent.memory`。

## 7. 入口(`main()`,`cli.py`)

- 新增 `chat` 子命令 → `_run_chat()`。
- 加入 `known_commands`:`{"run", "init", "compact", "context", "chat"}`。
- **裸命令默认进 chat**:`raw_args` 为空时,进入 `chat` 而非打印帮助(现有"裸任务字符串→隐式 run"的兼容逻辑保留:首参非已知子命令且非 `-` 开头时前置 `run`)。
- 现有 `"任务字符串"` 单次模式完全保留。

## 8. 测试策略

新增 `tests/test_repl.py`,针对 `ChatSession.dispatch`(注入假 `run_task`):

- **元命令路由**:`exit`/`quit` → `should_exit=True`;`:reset` → 置位 `_reset_next` 且不调用 `run_task`;`:context`/`:compact` → 调对应 skill(mock,断言被调用)、不当作任务。
- **空行**:忽略,不调用 `run_task`。
- **reset 翻转**:首轮以 `reset=True` 调;成功后第二轮 `reset=False`;`:reset` 后下一轮又 `reset=True`。
- **planning 强制关**:断言 `run_task` 始终以 `planning=False` 被调用。
- **任务异常不崩会话**:`run_task` 抛异常 → `dispatch` 捕获、返回错误文本、`should_exit=False`,且不翻转 `_reset_next`。
- **`run_task` 参数扩展**(`tests/test_memory_*` 或新用例):默认 `reset=True`/`planning=None` 行为不变;`planning=False` 强制扁平 `agent.run`(假 agent 断言 `reset` 透传、`Orchestrator` 未被调用)。

Ctrl-C / Ctrl-D 状态机在 I/O 层,靠手动验收(实现后跑一次真实交互演示)。

## 9. 受影响文件

- 新增:`src/agent_controller/repl.py`、`tests/test_repl.py`、本 spec。
- 修改:`src/agent_controller/cli.py`(`chat` 子命令 + `_run_chat` + 裸命令默认进 chat)、`src/agent_controller/memory/runner.py`(`run_task` 加 `reset`/`planning` 参数)。
- 文档:实现后在 `README.md` / `CLAUDE.md` 补一句 chat 模式用法。
