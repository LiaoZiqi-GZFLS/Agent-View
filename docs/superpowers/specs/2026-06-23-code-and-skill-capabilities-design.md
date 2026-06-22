# Agent-Controller 代码能力与 Skill 系统设计文档

> **主题**：代码执行、文件操作、测试运行 + 内置 Skill 调用机制
> **日期**：2026-06-23
> **版本**：v1.0
> **状态**：已确认设计，待写实现计划
> **范围**：新增 `code/` 与 `skills/` 两个模块，扩展 Agent 工具集；使 Agent-Controller 既可被内部 LLM 通过 `skill()` 工具调用高阶工作流，也可作为 Claude Code skill 被外部调用。

---

## 1. 目标与定位

在现有桌面自动化能力基础上，让 Agent-Controller 同时具备**代码任务能力**和**高阶 Skill 编排能力**：

- **代码能力**：在受限/确认/无限制三种安全策略下，执行 Python / Shell、读写项目文件、运行 pytest。
- **Skill 能力**：内置一组类似 superpowers 工作流的 skills（写计划、TDD、subagent 驱动开发、分支收尾、代码审查），并允许用户扩展自定义 skills。
- **对外能力**：项目本身可被 Claude Code 当作一个 skill 调用，实现「打开 Claude Code → 让 Agent-Controller 完成代码/桌面任务」。

延续现有原则：
- **顾问优先、LLM 主导**：工具只提供能力，决策权在 LLM。
- **可扩展性一等目标**：skill 系统通过统一接口 + 注册表，新增 skill 无需改动调用方。
- **best-effort 隔离**：任何代码/skill 失败都返回结构化结果，不拖垮主任务。
- **记忆兼容**：所有新工具步骤都进入 `TrajectoryRecorder`，支持 memory 召回。

---

## 2. 架构与文件结构

在现有 `src/agent_controller/` 下新增两个平级模块，与 `memory/`、`recovery/` 风格一致：

```
src/agent_controller/
├── code/                      # 代码能力层（新）
│   ├── __init__.py            # 暴露 Sandbox / Files / Tests 入口
│   ├── sandbox.py             # Python / Shell 受限执行
│   ├── files.py               # 文件读/写/列目录
│   └── tests.py               # pytest 运行与结果解析
├── skills/                    # Skill 系统层（新）
│   ├── __init__.py            # 暴露 SkillRegistry、SkillResult、Skill
│   ├── base.py                # Skill 抽象基类 + 元数据
│   ├── registry.py            # 发现、注册、调用
│   └── builtin/               # 内置 skills
│       ├── __init__.py
│       ├── writing_plans.py
│       ├── test_driven_development.py
│       ├── subagent_driven_development.py
│       ├── finishing_branch.py
│       └── requesting_code_review.py
├── agent/
│   └── tools.py               # 新增 code / shell / read_file / write_file / run_tests / skill 工具
├── config.py                  # 新增 code_* 与 skill_* 配置
├── cli.py                     # 装配新增工具，保持入口不变
└── ...
```

对外 Claude Code skill 入口：

```
.claude/
└── skills/
    └── agent_controller/
        ├── skill.json
        └── main.py
```

### 2.1 与既有架构的关系

- 感知层、表示层、动作层完全不变。
- `memory/` 和 `recovery/` 已改为进程级全局 holder，新工具直接复用 `_record_step` / `_note_recovery`。
- Agent 层工具表扩展，装配逻辑不变。
- CLI 入口不变，仅 `create_agent()` 的 tools 列表加长。

---

## 3. code/ 模块设计

### 3.1 配置项

`config.py` 新增：

```python
# Code execution sandbox
# restricted: denylist + working-dir 限制（默认）
# confirm_each: 每次执行前用户确认
# unrestricted: 仅子进程 + 超时，denylist 不生效
code_sandbox_mode: Literal["restricted", "confirm_each", "unrestricted"] = "restricted"
code_working_dir: str = "."
code_exec_timeout: int = 30
```

### 3.2 sandbox.py

```python
class CodeSandbox:
    def exec_python(self, code: str) -> dict: ...
    def exec_shell(self, command: str) -> dict: ...
```

返回统一结构：

```python
{
    "success": bool,
    "stdout": str,
    "stderr": str,
    "exit_code": int | None,
    "duration_ms": int,
}
```

执行细节：
- Python 代码写入临时 `.py` 文件，用 `subprocess.run([sys.executable, path], ...)` 执行。
- Shell 命令用 `subprocess.run(command, shell=True, ...)` 执行。
- 都受 `code_exec_timeout` 限制。
- `restricted` 模式启用 denylist 和路径检查。

Denylist 覆盖（不完全列表）：
- Shell：`rm -rf /`、`mkfs`、`dd`、`fdisk`、`format`、`shutdown`、`reboot`、`del /`、`rd /s`、`> /dev/sda`、`<(:)` 等。
- Python：`__import__("os").system`、`subprocess.run("rm -rf /")`、`os.remove("/")`、`shutil.rmtree("/")`、裸 `open("/etc/passwd")` 写入系统路径等。
- 路径检查：所有文件写操作的目标必须落在 `code_working_dir` 内（`Path.resolve()` 检查）。

`confirm_each` 模式：执行前打印 `command/code 摘要`，等待用户输入 `y/n`。
`unrestricted` 模式：denylist 关闭，仅保留超时和子进程隔离。

### 3.3 files.py

```python
class CodeFiles:
    def read_file(self, path: str, offset: int = 0, limit: int = 200) -> str: ...
    def write_file(self, path: str, content: str, mode: Literal["overwrite", "append"] = "overwrite") -> str: ...
    def list_files(self, path: str = ".", pattern: str = "*") -> str: ...
```

- 路径统一基于 `code_working_dir` 解析；`restricted` 模式下拒绝越界。
- `read_file` 返回带行号的内容片段；越界 offset 返回空字符串。
- `write_file` 在 `mode="append"` 时追加，否则覆盖；自动创建父目录。
- `list_files` 返回相对路径列表，递归一层或两层（默认一层，可通过参数调整）。

### 3.4 tests.py

```python
class CodeTests:
    def run_tests(self, target: str = "", marker: str = "") -> dict: ...
```

底层调用：
- 无 target：`.venv/Scripts/python.exe -m pytest -q`
- 有 target：`.venv/Scripts/python.exe -m pytest -q {target}`
- 有 marker：追加 `-m {marker}`

返回结构：

```python
{
    "success": bool,
    "summary": str,              # e.g. "5 passed, 1 failed in 0.12s"
    "failures": list[dict],      # [{"file": "tests/xxx.py", "test": "test_name", "message": "..."}]
    "stdout": str,
    "stderr": str,
}
```

失败解析：从 pytest 输出提取 `FAILED tests/xxx.py::test_name - message` 行。

---

## 4. Agent 工具层扩展

在 `agent/tools.py` 新增以下工具：

### 4.1 CodeTool

- name: `code`
- inputs: `code: str`（Python 代码）
- output_type: `string`
- 调用 `CodeSandbox.exec_python`，返回格式化结果。
- 记录 `TrajectoryStep(tool="code", text=code[:200])`。

### 4.2 ShellTool

- name: `shell`
- inputs: `command: str`
- output_type: `string`
- 调用 `CodeSandbox.exec_shell`，返回格式化结果。
- 记录 `TrajectoryStep(tool="shell", text=command)`。

### 4.3 ReadFileTool

- name: `read_file`
- inputs: `path: str`, `offset: int`（可选）, `limit: int`（可选）
- output_type: `string`
- 记录 `TrajectoryStep(tool="read_file", target=path)`。

### 4.4 WriteFileTool

- name: `write_file`
- inputs: `path: str`, `content: str`, `mode: str`（可选，默认 overwrite）
- output_type: `string`
- 记录 `TrajectoryStep(tool="write_file", target=path, text=content[:200])`。

### 4.5 RunTestsTool

- name: `run_tests`
- inputs: `target: str`（可选）, `marker: str`（可选）
- output_type: `string`
- 记录 `TrajectoryStep(tool="run_tests", target=target)`。

### 4.6 SkillTool

- name: `skill`
- inputs: `name: str`, `args: dict`（可选，默认 `{}`）
- output_type: `string`
- 通过 `SkillRegistry` 查找并调用 skill，返回 `SkillResult.output`。
- 失败返回 `（skill 'xxx' 调用失败：...）`。
- 记录 `TrajectoryStep(tool="skill", target=name, text=json.dumps(args))`。

---

## 5. skills/ 模块设计

### 5.1 base.py

```python
from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from typing import Any, Dict


@dataclass
class SkillResult:
    success: bool
    output: str
    artifacts: Dict[str, Any] = field(default_factory=dict)


class Skill(ABC):
    name: str = ""
    description: str = ""
    parameters: Dict[str, Any] | None = None  # JSON Schema for args

    @abstractmethod
    def run(self, args: Dict[str, Any]) -> SkillResult: ...
```

### 5.2 registry.py

```python
class SkillRegistry:
    def __init__(self, extra_paths: list[str] | None = None):
        self._skills: Dict[str, Skill] = {}
        self._load_builtin()
        self._load_from_paths(extra_paths or [])

    def register(self, skill: Skill) -> None: ...
    def get(self, name: str) -> Skill | None: ...
    def list(self) -> list[dict]: ...
    def invoke(self, name: str, args: dict) -> SkillResult: ...
```

发现机制：
- 内置 skills：遍历 `skills.builtin` 包，导入所有 `Skill` 子类并实例化。
- 自定义 skills：从 `settings.skill_paths`（逗号分隔的 Python 模块路径或目录）加载。
- 重名时自定义覆盖内置（用户可替换）。

### 5.3 内置 skills

| Skill | 输入参数 | 功能 |
|---|---|---|
| `writing_plans` | `spec_path: str`, `goal: str` | 读取 spec，生成实现计划保存到 `docs/superpowers/plans/` |
| `test_driven_development` | `plan_path: str`, `test_path: str` | 按 plan 单步执行 TDD：写失败测试→最小实现→运行测试→提交 |
| `subagent_driven_development` | `plan_path: str` | 读取 plan，逐任务调度 subagent 实现并 review |
| `finishing_branch` | `base_branch: str = "main"` | 验证测试→merge 回 base/创建 PR→清理分支 |
| `requesting_code_review` | `files: list[str]` | 生成代码审查请求与检查清单 |

这些 skills 是 Agent-Controller 内部用 Python 实现的同名工作流，**不依赖** Claude Code superpowers 插件。它们可以调用 `code/` 模块和现有 agent 工具完成工作。

### 5.4 配置项

```python
skill_enabled: bool = True
skill_paths: str = ""   # 逗号分隔的自定义 skill 搜索路径
skill_default_timeout: int = 600
```

---

## 6. 对外 Claude Code skill

### 6.1 `.claude/skills/agent_controller/skill.json`

```json
{
  "name": "agent_controller",
  "description": "Run a desktop automation or coding task through the Agent-Controller SDK.",
  "parameters": {
    "task": {
      "type": "string",
      "description": "Natural language task description"
    },
    "mode": {
      "type": "string",
      "enum": ["desktop", "code"],
      "default": "desktop",
      "description": "Whether to run in desktop automation mode or code-focused mode"
    }
  }
}
```

### 6.2 `.claude/skills/agent_controller/main.py`

入口脚本职责：
1. 解析 `task` 和 `mode` 参数。
2. 加载项目 `.env`。
3. 调用 `agent_controller.cli.create_agent()` 并根据 mode 调整 tools/INSTRUCTIONS。
4. 调用 `run_task(agent, task)`。
5. 输出结果。

`mode=code` 时，INSTRUCTIONS 偏向代码任务；`mode=desktop` 时保持现有桌面任务指令。

---

## 7. 数据流与 LLM 引导

扩展后的 `INSTRUCTIONS` 引导 LLM：

- **简单桌面任务**：`recall → screenshot → click/type/press → checkpoint/restore → final_answer`
- **代码任务**：`recall → read_file → code/shell → run_tests → write_file → final_answer`
- **复杂开发任务**：`recall → skill(name="writing_plans") → skill(name="subagent_driven_development") → run_tests → skill(name="finishing_branch") → final_answer`

防递归约定：
- skill 描述中明确：skill 用于多步工作流，简单单步请用底层工具。
- skill 内部自行负责循环/子调用，不暴露给外层 LLM 反复触发。
- skill 独立超时（默认 10 分钟），与单个工具超时隔离。

Trajectory 记录：
- 所有新工具都通过 `_record_step` 记录。
- `skill` 步骤记录 name 和 args，便于 memory 召回时参考历史工作流。

---

## 8. 错误处理

| 场景 | 行为 |
|---|---|
| Python/Shell 执行失败 | 返回 `success=False` + stdout/stderr/exit_code，LLM 自行修正 |
| 超时 | `success=False`，`stderr` 包含 timeout 信息 |
| 文件越界（restricted） | 返回错误字符串，不抛异常 |
| Skill 不存在 | `SkillTool` 返回 `（未找到 skill 'xxx'）` |
| Skill 内部失败 | 返回 `SkillResult(success=False, output=...)`，不崩溃主任务 |
| skill 调用被禁用 | `（skill 功能未启用）` |

---

## 9. 安全策略

- 默认 `code_sandbox_mode=restricted`。
- Python/Shell 在子进程执行，有超时。
- denylist 覆盖常见危险命令与 Python 危险模式。
- 文件写操作默认限制在 `code_working_dir` 内。
- `confirm_each` 模式：执行前打印摘要并等待用户确认。
- `unrestricted` 模式：关闭 denylist，仅保留超时和子进程隔离，用于完全受信场景。

---

## 10. 测试策略

零屏幕 / 零 LLM（工具层集成测试用 fake sandbox/registry）：

- `tests/test_code_sandbox.py`：Python/shell 执行、超时、denylist、restricted 越界、confirm_each 模式。
- `tests/test_code_files.py`：读/写/列表、越界拒绝、append/overwrite、自动创建目录。
- `tests/test_code_tests.py`：pytest 成功/失败解析、marker 过滤。
- `tests/test_skills_registry.py`：注册、发现、调用、列表、重名覆盖。
- `tests/test_skills_builtin.py`：每个内置 skill 的 happy path（tmp_path 隔离）。
- `tests/test_agent_tools_code.py`：CodeTool/ShellTool/ReadFileTool/WriteFileTool/RunTestsTool/SkillTool 的行为与 trajectory 记录。
- `tests/test_cli_code_mode.py`（可选）：验证 `mode=code` 能装配完整工具集。

---

## 11. 范围边界（YAGNI）

**做**：
- code/ 模块：sandbox、files、tests。
- skills/ 模块：基类、注册表、5 个内置 skill。
- agent/tools.py：6 个新工具。
- config.py：4 个新配置项。
- .claude/skills/agent_controller/：对外 Claude Code skill 入口。
- 文档与测试。

**不做（后续）**：
- 真正的 Docker / 容器沙箱（先用子进程 + denylist）。
- 分布式 subagent（内置 skill 用本地 Python 模拟 subagent）。
- 远程 skill 注册中心。
- GUI skill 编辑器。

---

## 12. 自我审查

- **占位符**：无 TBD/TODO。
- **一致性**：skill 基类 `run(args)` 与 `SkillTool` 调用签名一致；code 返回结构与现有工具字符串输出一致。
- **范围**：一次可实现的完整扩展，包含 code + skills + 对外入口。
- **歧义**：`code_sandbox_mode` 三种模式已明确；`skill_paths` 为逗号分隔的模块路径/目录。
