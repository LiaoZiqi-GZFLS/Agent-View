from datetime import datetime
import json
from smolagents import Tool

from agent_controller.action import window, process
from agent_controller.action import notification, registry
from agent_controller.action import scrape
from agent_controller.action.executor import ActionExecutor
from agent_controller.action.shell_ps import run_powershell
from agent_controller.agent.confirm import require_confirm
from agent_controller.agent.verify import classify_change, describe_change
from agent_controller.config import settings
from agent_controller.memory.models import TrajectoryStep
from agent_controller.memory.recorder import get_current_recorder
from agent_controller.memory.experience import ExperienceStore
from agent_controller.memory.recall import render_experience
from agent_controller.recovery.models import Checkpoint
from agent_controller.recovery.stack import get_current_stack

from agent_controller.agent.vision import VisionModel

from agent_controller.perception import (
    _capture_screen,
    get_screen_representation,
    perceive_screen,
)

from agent_controller.grounding.experts import _default_vision_client
from agent_controller.grounding.router import ground_target
from agent_controller.code.sandbox import CodeSandbox
from agent_controller.code.files import CodeFiles
from agent_controller.code.tests import CodeTests
from agent_controller.skills.builtin.compact_skill import CompactSkill
from agent_controller.skills.builtin.context_skill import ContextSkill
from agent_controller.skills.builtin.init_skill import InitSkill
from agent_controller.skills.registry import SkillRegistry

# Shared executor instance: actions are stateless w.r.t. each other, and a
# single instance avoids re-configuring pyautogui in every tool.
_EXECUTOR = ActionExecutor(
    prefer_uia=settings.action_prefer_uia,
    per_monitor_dpi=settings.action_per_monitor_dpi,
)

_CODE_FILES = CodeFiles()


def _debug_visual(tool_name: str, payload: str) -> None:
    """Print raw visual-tool output when debug_visual is enabled.

    This is intentionally a plain stdout print (not logging) so users can see
    the payload inline in the terminal/REPL regardless of LOG_LEVEL. The header
    makes it easy to spot and grep.
    """
    if not getattr(settings, "debug_visual", False):
        return
    sep = "\n" + "=" * 60
    print(
        f"\n[DEBUG] {tool_name} raw output{sep}\n{payload}\n{sep} [DEBUG] end {tool_name}\n",
        flush=True,
    )


def _capture_or_none():
    """Best-effort screenshot: never raises, returns None on failure."""
    try:
        return _capture_screen()
    except Exception:  # noqa: BLE001 - verification is best-effort
        return None


def _verify_clause(before) -> str:
    """Capture an 'after' screenshot and describe the change vs ``before``.

    Best-effort: returns a "could not verify" clause when ``before`` is None
    (pre-capture failed) or the post-capture fails, so verification never
    masks the fact that the action already ran.
    """
    if before is None:
        return "; could not verify (screenshot failed)"
    after = _capture_or_none()
    return "; " + describe_change(before, after)


def _record_step(step: TrajectoryStep) -> None:
    """Push a step onto the current recorder, if a recorded run is active.

    Best-effort: no recorder (e.g. outside run_task, or in tests) is a no-op,
    and a recording failure must never break the action that just ran.
    """
    rec = get_current_recorder()
    if rec is None:
        return
    try:
        rec.add_step(step)
    except Exception:  # noqa: BLE001 - recording must never fail the action
        pass


def _note_recovery(outcome: str) -> str:
    """Feed an action outcome to the current checkpoint stack for stuck-detection.

    Best-effort: no stack (recovery off / outside run_task / tests) is a no-op
    returning "", and a stack error must never break the action that just ran.
    Returns a "; <suggestion>" clause to append, or "" when nothing to add.
    """
    stack = get_current_stack()
    if stack is None:
        return ""
    try:
        suggestion = stack.note_outcome(outcome)
    except Exception:  # noqa: BLE001 - detection must never fail the action
        return ""
    return ("; " + suggestion) if suggestion else ""


class CodeTool(Tool):
    name = "code"
    description = "执行 Python 代码并返回输出。"
    inputs = {
        "code": {
            "type": "string",
            "description": "要执行的 Python 代码",
        }
    }
    output_type = "string"

    def forward(self, code: str) -> str:
        result = CodeSandbox().exec_python(code)
        msg = f"Code execution: success={result['success']}, exit_code={result['exit_code']}, duration_ms={result['duration_ms']}\nstdout:\n{result['stdout']}\nstderr:\n{result['stderr']}"
        _record_step(TrajectoryStep(tool="code", code=code))
        return msg


class ShellTool(Tool):
    name = "shell"
    description = "执行 shell 命令并返回输出。"
    inputs = {
        "command": {
            "type": "string",
            "description": "要执行的 shell 命令",
        }
    }
    output_type = "string"

    def forward(self, command: str) -> str:
        result = CodeSandbox().exec_shell(command)
        msg = f"Shell execution: success={result['success']}, exit_code={result['exit_code']}, duration_ms={result['duration_ms']}\nstdout:\n{result['stdout']}\nstderr:\n{result['stderr']}"
        _record_step(TrajectoryStep(tool="shell", command=command))
        return msg


class ReadFileTool(Tool):
    name = "read_file"
    description = "读取指定文件内容，支持偏移和行数限制。"
    inputs = {
        "path": {
            "type": "string",
            "description": "文件路径（相对于工作目录）",
        },
        "offset": {
            "type": "integer",
            "description": "起始行偏移（从 0 开始）",
            "default": 0,
            "nullable": True,
        },
        "limit": {
            "type": "integer",
            "description": "最多读取行数",
            "default": 200,
            "nullable": True,
        },
    }
    output_type = "string"

    def forward(self, path: str, offset: int = 0, limit: int = 200) -> str:
        content = CodeFiles().read_file(path, offset, limit)
        _record_step(TrajectoryStep(tool="read_file", path=path))
        return content


class WriteFileTool(Tool):
    name = "write_file"
    description = "写入内容到指定文件，支持覆盖或追加模式。"
    inputs = {
        "path": {
            "type": "string",
            "description": "文件路径（相对于工作目录）",
        },
        "content": {
            "type": "string",
            "description": "要写入的内容",
        },
        "mode": {
            "type": "string",
            "description": "写入模式：overwrite 或 append",
            "default": "overwrite",
            "nullable": True,
        },
    }
    output_type = "string"

    def forward(self, path: str, content: str, mode: str = "overwrite") -> str:
        result = CodeFiles().write_file(path, content, mode)
        _record_step(TrajectoryStep(tool="write_file", path=path))
        return result


class RunTestsTool(Tool):
    name = "run_tests"
    description = "运行 pytest 测试并返回结果摘要。"
    inputs = {
        "target": {
            "type": "string",
            "description": "测试目标路径或文件",
            "default": "",
            "nullable": True,
        },
        "marker": {
            "type": "string",
            "description": "pytest marker 过滤条件",
            "default": "",
            "nullable": True,
        },
    }
    output_type = "string"

    def forward(self, target: str = "", marker: str = "") -> str:
        result = CodeTests().run_tests(target, marker)
        lines = [f"Test result: success={result['success']}", f"Summary: {result['summary']}"]
        if result["failures"]:
            lines.append("Failures:")
            for f in result["failures"]:
                lines.append(f"  - {f['file']}::{f['test']} - {f['message']}")
        lines.append(f"stdout:\n{result['stdout']}")
        if result["stderr"]:
            lines.append(f"stderr:\n{result['stderr']}")
        msg = "\n".join(lines)
        _record_step(TrajectoryStep(tool="run_tests", target=target))
        return msg


class SkillTool(Tool):
    name = "skill"
    description = "调用已注册的技能。"
    inputs = {
        "name": {
            "type": "string",
            "description": "技能名称",
        },
        "args": {
            "type": "object",
            "description": "技能参数（JSON 对象）",
            "default": {},
            "nullable": True,
        },
    }
    output_type = "string"

    def __init__(self):
        super().__init__()
        paths = [p.strip() for p in settings.skill_paths.split(",") if p.strip()]
        self._registry = SkillRegistry(extra_paths=paths)

    def forward(self, name: str, args: dict = None) -> str:
        if not settings.skill_enabled:
            return "（技能功能未启用）"
        result = self._registry.invoke(name, args or {})
        msg = result.output if result.success else f"Error: {result.output}"
        _record_step(TrajectoryStep(tool="skill", name=name))
        return msg


class InitTool(Tool):
    name = "init"
    description = (
        "Analyze the current codebase and generate or refresh CONTROLLER.md. "
        "If CONTROLLER.md already exists, detects recent changes and uses the "
        "configured LLM to decide whether the document needs incremental improvement."
    )
    inputs = {
        "output_path": {
            "type": "string",
            "description": "Path for the generated CONTROLLER.md file",
            "default": "CONTROLLER.md",
            "nullable": True,
        },
        "overwrite": {
            "type": "boolean",
            "description": "If true, regenerate from scratch instead of incrementally improving",
            "default": False,
            "nullable": True,
        },
    }
    output_type = "string"

    def forward(self, output_path: str = "CONTROLLER.md", overwrite: bool = False) -> str:
        result = InitSkill().run({"output_path": output_path, "overwrite": overwrite})
        return result.output if result.success else f"Error: {result.output}"


class CompactTool(Tool):
    name = "compact"
    description = "Summarize the current session's action history to reduce token usage."
    inputs = {
        "keep_recent": {
            "type": "integer",
            "description": "Number of most recent steps to preserve uncompressed",
            "default": 0,
            "nullable": True,
        },
    }
    output_type = "string"

    def forward(self, keep_recent: int = 0) -> str:
        result = CompactSkill().run({"keep_recent": keep_recent})
        return result.output if result.success else f"Error: {result.output}"


class ContextTool(Tool):
    name = "context"
    description = "Show current context usage, loaded skills, and active configuration."
    inputs = {}
    output_type = "string"

    def forward(self) -> str:
        result = ContextSkill().run({})
        return result.output if result.success else f"Error: {result.output}"


class ScreenshotTool(Tool):
    name = "screenshot"
    description = (
        "截取屏幕并返回带 ID 的文本化元素列表。"
        "scope='screen'（默认）截取整个屏幕；scope='window' 只截取当前活动窗口"
        "（更快、更聚焦；无可用前台窗口时自动回退全屏）。"
        "hide_self=true（默认）会先隐藏本 agent 的终端窗口。"
    )
    inputs = {
        "scope": {
            "type": "string",
            "description": "screen（默认，整屏）或 window（仅当前活动窗口）",
            "default": "screen",
            "nullable": True,
        },
        "hide_self": {
            "type": "boolean",
            "description": "是否先隐藏本 agent 的终端窗口再截图，默认 true",
            "default": True,
            "nullable": True,
        },
    }
    output_type = "string"

    def forward(self, scope: str = "screen", hide_self: bool = True) -> str:
        from agent_controller.perception import perceive_screen

        scope = scope if scope in ("screen", "window") else "screen"
        markup = perceive_screen(scope=scope, hide_self=hide_self)
        _debug_visual("screenshot", markup)
        return markup


def _parse_region(region):
    """Parse a "x,y,w,h" physical-pixel string into a 4-int tuple, or None.

    Returns None for empty, malformed, wrong-arity, or non-positive-size input
    so a bad region string never crashes the crop (best-effort).
    """
    if not region:
        return None
    try:
        parts = [int(p.strip()) for p in str(region).split(",")]
    except ValueError:
        return None
    if len(parts) != 4:
        return None
    x, y, w, h = parts
    if w <= 0 or h <= 0:
        return None
    return (x, y, w, h)


class LookTool(Tool):
    name = "look"
    description = (
        "多模态兜底：当文字标记里找不到目标元素、或需要理解图像内容"
        "（图标含义、图表、验证码、纯图界面）时调用。"
        "mode='describe' 描述/回答；mode='locate' 定位目标并返回可点击坐标 (x,y)，"
        "随后用 click(\"x,y\") 操作。仅在文字标记不够用时调用，不要每步都用。"
    )
    inputs = {
        "question": {
            "type": "string",
            "description": "describe 模式下要问的问题；locate 模式下要定位的目标描述",
        },
        "mode": {
            "type": "string",
            "description": "describe（默认，返回文字）或 locate（返回坐标）",
            "default": "describe",
            "nullable": True,
        },
        "region": {
            "type": "string",
            "description": "可选，只看某区域，物理像素 \"x,y,w,h\"",
            "default": None,
            "nullable": True,
        },
    }
    output_type = "string"

    def forward(self, question: str, mode: str = "describe", region: str = None) -> str:
        if not settings.vision_model:
            return "vision 未配置（设置 VISION_MODEL/VISION_API_KEY 后可用）"

        image = _capture_or_none()
        if image is None:
            return "vision 截图失败，无法分析"

        width, height = image.size
        rect = _parse_region(region)
        if rect is not None:
            rx, ry, rw, rh = rect
            sub = image.crop((rx, ry, rx + rw, ry + rh))
        else:
            rx, ry, rw, rh = 0, 0, width, height
            sub = image

        vm = _default_vision_client() or VisionModel(
            model=settings.vision_model,
            api_key=settings.vision_api_key,
            base_url=settings.vision_base_url,
        )

        try:
            if mode == "locate":
                res = vm.locate(sub, question, region=(rx, ry, rw, rh))
                if res.found:
                    _record_step(
                        TrajectoryStep(tool="look", target=question, coords=(res.x, res.y))
                    )
                    answer = f"已定位「{question}」。候选坐标: ({res.x},{res.y})，可用 click(\"{res.x},{res.y}\") 点击。"
                else:
                    _record_step(TrajectoryStep(tool="look", target=question))
                    answer = f"未能定位「{question}」。模型原话：{res.note or '（无）'}"
                _debug_visual("look", answer)
                return answer
            text = vm.describe(sub, question)
            _record_step(TrajectoryStep(tool="look", target=question))
            _debug_visual("look", text)
            return text
        except Exception as exc:  # noqa: BLE001 - vision is best-effort
            return f"vision 调用失败: {exc}"


class GroundTool(Tool):
    name = "ground"
    description = (
        "把自然语言目标描述解析为可点击的屏幕坐标。"
        "当你不想记元素 ID、想直接描述要点的东西（如「蓝色的提交按钮」）时调用；"
        "返回候选坐标后用 click(\"x,y\") 操作。也可直接对 click/type 传描述，"
        "动作工具内部同样会调用定位路由。"
    )
    inputs = {
        "target": {
            "type": "string",
            "description": "目标的自然语言描述、文本标签、元素 ID 或 x,y 坐标",
        }
    }
    output_type = "string"

    def forward(self, target: str) -> str:
        rep = get_screen_representation()
        g = ground_target(rep, target, window=rep.window)
        if g is None:
            answer = f"未能定位「{target}」"
            _debug_visual("ground", answer)
            return answer
        x, y, _ = g
        _record_step(TrajectoryStep(tool="ground", target=target, coords=(x, y)))
        answer = f'候选坐标: ({x},{y})  ← 可直接用 click("{x},{y}")'
        _debug_visual("ground", answer)
        return answer


class RecallTool(Tool):
    name = "recall"
    description = "查询是否有相似历史任务的成功操作路径，返回历史轨迹供参考。开始新任务前可先调用。"
    inputs = {
        "task": {
            "type": "string",
            "description": "当前任务描述",
        }
    }
    output_type = "string"

    def forward(self, task: str) -> str:
        if not settings.memory_enabled:
            return "（记忆功能未启用）"
        try:
            store = ExperienceStore(
                memory_path=settings.memory_path,
                skills_path=settings.experience_store_path,
                anti_patterns_path=settings.anti_patterns_path,
            )
            result = store.recall(
                task,
                limit_skills=2,
                limit_trajs=settings.memory_recall_limit,
                limit_anti=1,
                strategy=settings.memory_recall_strategy,
            )
        except Exception:  # noqa: BLE001
            return "（暂无历史记忆）"
        if not result.skills and not result.trajectories and not result.anti_patterns:
            return "（暂无历史记忆）"
        return render_experience(result)


class CheckpointTool(Tool):
    name = "checkpoint"
    description = "记录一个安全点：完成一个稳定阶段（如已打开目标应用/进入目标页面）后调用，卡住时可回到此处。"
    inputs = {
        "label": {
            "type": "string",
            "description": "安全点名称，如 '已打开计算器'",
        }
    }
    output_type = "string"

    def forward(self, label: str) -> str:
        stack = get_current_stack()
        if stack is None:
            return "（恢复功能未启用或无活动会话，无法记录安全点）"
        try:
            markup = perceive_screen()
        except Exception:  # noqa: BLE001 - checkpoint is best-effort
            return f"无法记录安全点 '{label}'：截图失败"
        stack.push(Checkpoint(
            label=label,
            markup=markup,
            step_index=stack.actions_seen,
            created_at=datetime.now().isoformat(timespec="seconds"),
        ))
        return f"已记录安全点 '{label}'（第 {len(stack.entries)} 个）"


class RestoreTool(Tool):
    name = "restore"
    description = "回到安全点：返回该安全点当时的屏幕与当前屏幕对照，供你重新决策、重做该阶段。不会自动点击或输入。"
    inputs = {
        "label": {
            "type": "string",
            "description": "要回到的安全点名称；留空则取最近一个",
            "nullable": True,
        }
    }
    output_type = "string"

    def forward(self, label: str = "") -> str:
        stack = get_current_stack()
        if stack is None or not stack.entries:
            return "（暂无安全点可恢复）"
        cp = stack.peek() if not label else stack.find(label)
        if cp is None:
            return f"（未找到安全点 '{label}'）"
        try:
            current = perceive_screen()
        except Exception:  # noqa: BLE001 - restore is best-effort
            current = "（当前截图失败）"
        return (
            f"# 安全点 '{cp.label}'（打点时屏幕）\n{cp.markup}\n\n"
            f"# 当前屏幕\n{current}\n\n"
            "请对比两者，重新决策如何完成该阶段并继续操作。"
        )


class ClickTool(Tool):
    name = "click"
    description = (
        "点击屏幕上的目标元素或坐标。"
        "双击传 clicks=2，连击传 clicks=3，右键传 button='right'，中键传 button='middle'。"
        "窗口的最小化/最大化/关闭按钮在 markup 中显示为 wbtn_*，可直接点击。"
    )
    inputs = {
        "target": {
            "type": "string",
            "description": "元素 ID、文本标签或 x,y 坐标",
        },
        "button": {
            "type": "string",
            "description": "鼠标键：left（默认）/right/middle",
            "default": "left",
            "nullable": True,
        },
        "clicks": {
            "type": "integer",
            "description": "点击次数：1（默认单击）/2（双击）/3（连击）",
            "default": 1,
            "nullable": True,
        },
    }
    output_type = "string"

    def __init__(self):
        super().__init__()
        self.executor = _EXECUTOR

    def forward(self, target: str, button: str = "left", clicks: int = 1) -> str:
        rep = get_screen_representation()
        g = ground_target(rep, target, window=rep.window)
        if g is None:
            return f"Error: could not resolve target '{target}'"
        cx, cy, element = g

        before = _capture_or_none() if settings.verify_actions else None
        self.executor.click(cx, cy, button=button, clicks=clicks, ui_element=element)
        msg = f"Clicked target '{target}' at ({cx}, {cy}) [button={button}, clicks={clicks}]"
        outcome = "unverified"
        if settings.verify_actions:
            after = _capture_or_none()
            msg += "; " + describe_change(before, after)
            outcome = classify_change(before, after)
        _record_step(TrajectoryStep(
            tool="click", target=target, coords=(cx, cy),
            button=button, clicks=clicks, outcome=outcome,
        ))
        msg += _note_recovery(outcome)
        return msg


class TypeTool(Tool):
    name = "type"
    description = "在目标元素处点击聚焦后输入文本。"
    inputs = {
        "target": {
            "type": "string",
            "description": "元素 ID、文本标签或 x,y 坐标",
        },
        "text": {
            "type": "string",
            "description": "要输入的文本",
        },
    }
    output_type = "string"

    def __init__(self):
        super().__init__()
        self.executor = _EXECUTOR

    def forward(self, target: str, text: str) -> str:
        rep = get_screen_representation()
        g = ground_target(rep, target, window=rep.window)
        if g is None:
            return f"Error: could not resolve target '{target}'"
        cx, cy, element = g

        before = _capture_or_none() if settings.verify_actions else None
        # For input/combobox, the executor may use ValuePattern.SetValue directly
        # without a preceding click; for other targets it clicks then types.
        self.executor.click(cx, cy, ui_element=element)
        self.executor.type_text(text, ui_element=element)
        msg = f"Typed '{text}' into target '{target}' at ({cx}, {cy})"
        outcome = "unverified"
        if settings.verify_actions:
            after = _capture_or_none()
            msg += "; " + describe_change(before, after)
            outcome = classify_change(before, after)
        _record_step(TrajectoryStep(tool="type", target=target, text=text, coords=(cx, cy), outcome=outcome))
        msg += _note_recovery(outcome)
        return msg


class PressTool(Tool):
    name = "press"
    description = "按下单个按键或组合键（如 ctrl+c）。"
    inputs = {
        "key": {
            "type": "string",
            "description": "按键名称，组合键用 + 分隔，如 'ctrl+c'",
        }
    }
    output_type = "string"

    def __init__(self):
        super().__init__()
        self.executor = _EXECUTOR

    def forward(self, key: str) -> str:
        if "+" in key:
            keys = [k.strip() for k in key.split("+")]
            self.executor.hotkey(keys)
        else:
            self.executor.press_key(key)
        _record_step(TrajectoryStep(tool="press", key=key))
        return f"Pressed key '{key}'"


class LaunchAppTool(Tool):
    name = "launch_app"
    description = "启动指定应用程序。"
    inputs = {
        "app_name": {
            "type": "string",
            "description": "应用程序名称或路径",
        }
    }
    output_type = "string"

    def __init__(self):
        super().__init__()
        self.executor = _EXECUTOR

    def forward(self, app_name: str) -> str:
        self.executor.launch_app(app_name)
        _record_step(TrajectoryStep(tool="launch_app", app_name=app_name))
        return f"Launched application '{app_name}'"


def _resolve_center(rep, target: str):
    """Resolve a reference to its center physical coords, or None if unresolved."""
    g = ground_target(rep, target, window=rep.window)
    if g is None:
        return None
    cx, cy, _ = g
    return (cx, cy)


class DragTool(Tool):
    name = "drag"
    description = (
        "从起点按下、平滑移动到终点后释放（拖动）。"
        "拖动滚动条：start 传 scroll_* 元素 ID，end 传目标 x,y 坐标。"
        "duration 控制拖动时长（秒），越大越平滑。"
    )
    inputs = {
        "start": {
            "type": "string",
            "description": "起点：元素 ID、文本标签或 x,y 坐标",
        },
        "end": {
            "type": "string",
            "description": "终点：元素 ID、文本标签或 x,y 坐标",
        },
        "duration": {
            "type": "number",
            "description": "拖动时长（秒），默认 0.4",
            "default": 0.4,
            "nullable": True,
        },
        "button": {
            "type": "string",
            "description": "鼠标键：left（默认）/right/middle",
            "default": "left",
            "nullable": True,
        },
    }
    output_type = "string"

    def __init__(self):
        super().__init__()
        self.executor = _EXECUTOR

    def forward(self, start: str, end: str, duration: float = 0.4, button: str = "left") -> str:
        rep = get_screen_representation()
        g_start = ground_target(rep, start, window=rep.window)
        if g_start is None:
            return f"Error: could not resolve start '{start}'"
        sx, sy, start_element = g_start
        start_pt = (sx, sy)
        end_pt = _resolve_center(rep, end)
        if end_pt is None:
            return f"Error: could not resolve end '{end}'"

        before = _capture_or_none() if settings.verify_actions else None
        self.executor.drag(start_pt, end_pt, duration=duration, button=button, ui_element=start_element)
        msg = f"Dragged from '{start}' {start_pt} to '{end}' {end_pt} [button={button}]"
        outcome = "unverified"
        if settings.verify_actions:
            after = _capture_or_none()
            msg += "; " + describe_change(before, after)
            outcome = classify_change(before, after)
        _record_step(TrajectoryStep(
            tool="drag", target=start, coords=start_pt,
            end_target=end, end_coords=end_pt,
            button=button, duration=duration, outcome=outcome,
        ))
        msg += _note_recovery(outcome)
        return msg


class ScrollTool(Tool):
    name = "scroll"
    description = (
        "滚动鼠标滚轮。amount 为正向上滚、为负向下滚。"
        "传 target 在该元素/坐标处滚动；不传则在当前指针位置滚动。"
    )
    inputs = {
        "amount": {
            "type": "integer",
            "description": "滚动量（滚轮格数）：正=向上，负=向下",
        },
        "target": {
            "type": "string",
            "description": "滚动位置：元素 ID、文本标签或 x,y 坐标；留空则用当前指针位置",
            "default": "",
            "nullable": True,
        },
    }
    output_type = "string"

    def __init__(self):
        super().__init__()
        self.executor = _EXECUTOR

    def forward(self, amount: int, target: str = "") -> str:
        resolved_element = None
        coords = None
        if target:
            rep = get_screen_representation()
            g = ground_target(rep, target, window=rep.window)
            if g is None:
                return f"Error: could not resolve target '{target}'"
            cx, cy, resolved_element = g
            coords = (cx, cy)

        before = _capture_or_none() if settings.verify_actions else None
        if coords is None:
            self.executor.scroll_current(amount)
            where = "current pointer"
        else:
            self.executor.scroll(coords[0], coords[1], amount, ui_element=resolved_element)
            where = f"'{target}' {coords}"
        msg = f"Scrolled {amount} at {where}"
        outcome = "unverified"
        if settings.verify_actions:
            after = _capture_or_none()
            msg += "; " + describe_change(before, after)
            outcome = classify_change(before, after)
        _record_step(TrajectoryStep(
            tool="scroll", target=target or None, coords=coords,
            amount=amount, outcome=outcome,
        ))
        msg += _note_recovery(outcome)
        return msg


class LongPressTool(Tool):
    name = "long_press"
    description = "在目标元素或坐标处长按鼠标（按住一段时间后释放）。duration 为按住秒数。"
    inputs = {
        "target": {
            "type": "string",
            "description": "元素 ID、文本标签或 x,y 坐标",
        },
        "duration": {
            "type": "number",
            "description": "按住时长（秒），默认 1.0",
            "default": 1.0,
            "nullable": True,
        },
        "button": {
            "type": "string",
            "description": "鼠标键：left（默认）/right/middle",
            "default": "left",
            "nullable": True,
        },
    }
    output_type = "string"

    def __init__(self):
        super().__init__()
        self.executor = _EXECUTOR

    def forward(self, target: str, duration: float = 1.0, button: str = "left") -> str:
        rep = get_screen_representation()
        g = ground_target(rep, target, window=rep.window)
        if g is None:
            return f"Error: could not resolve target '{target}'"
        cx, cy, element = g
        coords = (cx, cy)

        before = _capture_or_none() if settings.verify_actions else None
        self.executor.long_press(coords[0], coords[1], duration=duration, button=button, ui_element=element)
        msg = f"Long-pressed '{target}' {coords} for {duration}s [button={button}]"
        outcome = "unverified"
        if settings.verify_actions:
            after = _capture_or_none()
            msg += "; " + describe_change(before, after)
            outcome = classify_change(before, after)
        _record_step(TrajectoryStep(
            tool="long_press", target=target, coords=coords,
            button=button, duration=duration, outcome=outcome,
        ))
        msg += _note_recovery(outcome)
        return msg


class MoveTool(Tool):
    name = "move"
    description = "将鼠标指针移动到目标元素或坐标，不点击。"
    inputs = {
        "target": {
            "type": "string",
            "description": "元素 ID、文本标签或 x,y 坐标",
        }
    }
    output_type = "string"

    def __init__(self):
        super().__init__()
        self.executor = _EXECUTOR

    def forward(self, target: str) -> str:
        try:
            rep = get_screen_representation()
            g = ground_target(rep, target, window=rep.window)
            if g is None:
                return f"Error: could not resolve target '{target}'"
            cx, cy, _ = g
            self.executor.move_to(cx, cy)
            return f"Moved mouse to '{target}' at ({cx}, {cy})"
        except Exception as exc:  # noqa: BLE001
            return f"Error: {exc}"


class ShortcutTool(Tool):
    name = "shortcut"
    description = "发送键盘快捷键，如 ctrl+c、ctrl+v、alt+f4 等。"
    inputs = {
        "keys": {
            "type": "string",
            "description": "快捷键组合，用 + 分隔，如 'ctrl+c'",
        }
    }
    output_type = "string"

    def __init__(self):
        super().__init__()
        self.executor = _EXECUTOR

    def forward(self, keys: str) -> str:
        try:
            parts = [k.strip() for k in keys.split("+") if k.strip()]
            if not parts:
                return "Error: empty shortcut"
            self.executor.hotkey(parts)
            return f"Sent shortcut '{keys}'"
        except Exception as exc:  # noqa: BLE001
            return f"Error: {exc}"


class WaitTool(Tool):
    name = "wait"
    description = "等待指定秒数（被动阻塞）。"
    inputs = {
        "seconds": {
            "type": "number",
            "description": "等待秒数",
        }
    }
    output_type = "string"

    def __init__(self):
        super().__init__()
        self.executor = _EXECUTOR

    def forward(self, seconds: float) -> str:
        try:
            self.executor.wait(seconds)
            return f"Waited {seconds}s"
        except Exception as exc:  # noqa: BLE001
            return f"Error: {exc}"


class WaitForTool(Tool):
    name = "wait_for"
    description = "主动等待直到目标出现：按文本、元素 ID 或窗口标题轮询屏幕。"
    inputs = {
        "kind": {
            "type": "string",
            "description": "等待类型：text / element / window（focus 等同 element）",
        },
        "value": {
            "type": "string",
            "description": "要等待的目标值（文本片段、元素 ID 或窗口标题）",
        },
        "timeout": {
            "type": "number",
            "description": "最长等待秒数，默认 10",
            "default": 10,
            "nullable": True,
        },
        "interval": {
            "type": "number",
            "description": "轮询间隔秒数，默认 0.5",
            "default": 0.5,
            "nullable": True,
        },
    }
    output_type = "string"

    def __init__(self):
        super().__init__()
        self.executor = _EXECUTOR

    def forward(self, kind: str, value: str, timeout: float = 10, interval: float = 0.5) -> str:
        try:
            kind = kind.lower()
            if kind == "focus":
                kind = "element"
            timeout = float(timeout)
            # 防止 interval<=0 时 elapsed 不前进而死循环挂起。
            interval = max(float(interval), 0.01)
            elapsed = 0.0
            while True:
                try:
                    rep = get_screen_representation()
                except Exception:  # noqa: BLE001
                    rep = None
                if rep is not None:
                    if kind == "text":
                        markup = rep.to_markup() or ""
                        if value in markup:
                            return f"found: '{value}' (text) after {elapsed:.1f}s"
                    elif kind == "element":
                        if ground_target(rep, value, window=rep.window) is not None:
                            return f"found: '{value}' (element) after {elapsed:.1f}s"
                    elif kind == "window":
                        window = getattr(rep, "window", None)
                        title = getattr(window, "title", "")
                        if value in title:
                            return f"found: '{value}' (window) after {elapsed:.1f}s"
                if elapsed >= timeout:
                    return f"timeout: {value} not found in {timeout}s"
                self.executor.wait(interval)
                elapsed += interval
        except Exception as exc:  # noqa: BLE001
            return f"Error: {exc}"


class MultiSelectTool(Tool):
    name = "multi_select"
    description = "批量点击多个目标元素。press_ctrl=True 时在每次点击前发送一次 Ctrl 作为多选触发的近似（executor 暂无按住语义，跨点击保持需后续扩展）。"
    inputs = {
        "targets": {
            "type": "array",
            "description": "目标列表：元素 ID、文本标签或 x,y 坐标数组",
        },
        "press_ctrl": {
            "type": "boolean",
            "description": "是否按住 Ctrl 进行多选",
            "default": False,
            "nullable": True,
        },
    }
    output_type = "string"

    def __init__(self):
        super().__init__()
        self.executor = _EXECUTOR

    def forward(self, targets: list, press_ctrl: bool = False) -> str:
        try:
            done = 0
            failed = []
            for target in targets:
                try:
                    rep = get_screen_representation()
                    g = ground_target(rep, target, window=rep.window)
                    if g is None:
                        failed.append(target)
                        continue
                    cx, cy, element = g
                    if press_ctrl:
                        self.executor.hotkey(["ctrl"])
                    self.executor.click(cx, cy, ui_element=element)
                    done += 1
                except Exception:  # noqa: BLE001 - 单项失败不拖垮整批
                    failed.append(target)
            msg = f"Selected {done} target(s)"
            if failed:
                msg += f"; could not resolve: {failed}"
            return msg
        except Exception as exc:  # noqa: BLE001
            return f"Error: {exc}"


class MultiEditTool(Tool):
    name = "multi_edit"
    description = "批量编辑多个输入框。每个条目为 [target, text] 对，先点击聚焦再输入文本。"
    inputs = {
        "edits": {
            "type": "array",
            "description": "编辑列表，每项为 [target, text] 数组",
        },
    }
    output_type = "string"

    def __init__(self):
        super().__init__()
        self.executor = _EXECUTOR

    def forward(self, edits: list) -> str:
        try:
            done = 0
            failed = []
            for item in edits:
                if not isinstance(item, (list, tuple)) or len(item) < 2:
                    failed.append(str(item))
                    continue
                target = item[0]
                text = "" if item[1] is None else str(item[1])
                try:
                    rep = get_screen_representation()
                    g = ground_target(rep, target, window=rep.window)
                    if g is None:
                        failed.append(target)
                        continue
                    cx, cy, element = g
                    self.executor.click(cx, cy, ui_element=element)
                    self.executor.type_text(text, ui_element=element)
                    done += 1
                except Exception:  # noqa: BLE001 - 单项失败不拖垮整批
                    failed.append(target)
            msg = f"Edited {done} field(s)"
            if failed:
                msg += f"; could not resolve: {failed}"
            return msg
        except Exception as exc:  # noqa: BLE001
            return f"Error: {exc}"


class AppTool(Tool):
    name = "app"
    description = (
        "窗口与应用管理：启动应用、切换窗口、调整窗口大小、列出当前可见窗口。"
    )
    inputs = {
        "mode": {
            "type": "string",
            "description": "模式：launch / switch / resize / list",
        },
        "name": {
            "type": "string",
            "description": "应用名称或窗口标题（launch/switch/resize 用）",
            "default": "",
            "nullable": True,
        },
        "x": {
            "type": "integer",
            "description": "resize 时窗口左上角 x",
            "default": 0,
            "nullable": True,
        },
        "y": {
            "type": "integer",
            "description": "resize 时窗口左上角 y",
            "default": 0,
            "nullable": True,
        },
        "width": {
            "type": "integer",
            "description": "resize 时窗口宽度",
            "default": 800,
            "nullable": True,
        },
        "height": {
            "type": "integer",
            "description": "resize 时窗口高度",
            "default": 600,
            "nullable": True,
        },
    }
    output_type = "string"

    def __init__(self):
        super().__init__()
        self.executor = _EXECUTOR

    def forward(
        self,
        mode: str,
        name: str = "",
        x: int = 0,
        y: int = 0,
        width: int = 800,
        height: int = 600,
    ) -> str:
        try:
            if mode == "launch":
                self.executor.launch_app(name)
                _record_step(TrajectoryStep(tool="app", app_name=name))
                return f"Launched application '{name}'"
            if mode == "switch":
                if not name:
                    return "Error: name is required for switch mode"
                ok = window.focus_window(name)
                _record_step(TrajectoryStep(tool="app", app_name=name))
                return f"Switched to window '{name}'" if ok else f"Window '{name}' not found"
            if mode == "resize":
                ok = window.resize_window(name, x, y, width, height)
                _record_step(TrajectoryStep(tool="app", app_name=name))
                return f"Resized window '{name or '(foreground)'}' to ({x},{y},{width},{height})" if ok else f"Window '{name or '(foreground)'}' not found"
            if mode == "list":
                wins = window.list_windows()
                lines = [f"Visible windows ({len(wins)}):"]
                for hwnd, title in wins[:50]:
                    lines.append(f"  [{hwnd}] {title}")
                return "\n".join(lines)
            return f"Error: unknown mode '{mode}'"
        except Exception as exc:  # noqa: BLE001
            return f"Error: {exc}"


class ProcessTool(Tool):
    name = "process"
    description = (
        "进程管理：列出系统进程（CPU/内存占用）或终止指定进程。"
        "kill 模式受危险工具确认门控保护。"
    )
    inputs = {
        "mode": {
            "type": "string",
            "description": "模式：list / kill",
        },
        "pid": {
            "type": "integer",
            "description": "kill 时指定进程 PID",
            "default": None,
            "nullable": True,
        },
        "name": {
            "type": "string",
            "description": "kill 时指定进程名称（与 pid 二选一）",
            "default": "",
            "nullable": True,
        },
    }
    output_type = "string"

    def forward(
        self,
        mode: str,
        pid: int = None,
        name: str = "",
    ) -> str:
        try:
            if mode == "list":
                procs = process.list_processes()
                lines = [f"Top processes (sorted by memory, showing up to 30):"]
                for p in procs[:30]:
                    lines.append(
                        f"  [{p.get('pid')}] {p.get('name')}  CPU={p.get('cpu_percent')}  MEM={p.get('memory_percent')}"
                    )
                return "\n".join(lines)
            if mode == "kill":
                desc = f"终止进程 pid={pid}" if pid is not None else f"终止进程 name={name}"
                if not require_confirm(desc):
                    return "Operation cancelled by user"
                ok = process.kill_process(pid=pid, name=name or None)
                _record_step(TrajectoryStep(tool="process", target=str(pid) if pid is not None else None, app_name=name))
                return f"Killed process pid={pid} name={name}" if ok else f"Failed to kill process pid={pid} name={name}"
            return f"Error: unknown mode '{mode}'"
        except Exception as exc:  # noqa: BLE001
            return f"Error: {exc}"


class ClipboardTool(Tool):
    name = "clipboard"
    description = "剪贴板。mode='get' 读取当前剪贴板文本；'set' 写入文本（text）。"
    inputs = {
        "mode": {"type": "string", "description": "get / set"},
        "text": {"type": "string", "description": "set 模式要写入的文本", "nullable": True},
    }
    output_type = "string"

    def __init__(self):
        super().__init__()
        self.executor = _EXECUTOR

    def forward(self, mode: str, text: str = "") -> str:
        try:
            mode = (mode or "").strip().lower()
            if mode == "get":
                return f"Clipboard: {self.executor.get_clipboard() or ''}"
            if mode == "set":
                self.executor.set_clipboard(text)
                return "Clipboard set"
            return f"Error: unknown mode '{mode}'"
        except Exception as e:  # noqa: BLE001
            return f"Error: {e}"


class NotificationTool(Tool):
    name = "notification"
    description = "弹出系统通知气泡（Windows）。失败时降级为提示，不影响任务。"
    inputs = {
        "title": {"type": "string", "description": "通知标题"},
        "message": {"type": "string", "description": "通知正文"},
    }
    output_type = "string"

    def forward(self, title: str, message: str) -> str:
        try:
            ok = notification.notify(title, message)
            return "Notification shown" if ok else "Notification unavailable (non-Windows or failed)"
        except Exception as e:  # noqa: BLE001
            return f"Error: {e}"


class RegistryTool(Tool):
    name = "registry"
    description = (
        "Windows 注册表。mode='get'/'list' 读取（path 用 PS 格式如 'HKCU:\\Software\\X'）；"
        "'set'（name,value,type）/'delete'（name）写删——危险操作，需确认。"
    )
    inputs = {
        "mode": {"type": "string", "description": "get / set / delete / list"},
        "path": {"type": "string", "description": "PS 注册表路径，如 HKCU:\\Software\\X"},
        "name": {"type": "string", "description": "值名", "nullable": True},
        "value": {"type": "string", "description": "set 的值", "nullable": True},
        "type": {"type": "string", "description": "值类型（默认 String）", "nullable": True},
    }
    output_type = "string"

    def forward(self, mode: str, path: str, name: str = "", value: str = "",
                type: str = "String") -> str:
        try:
            mode = (mode or "").strip().lower()
            if mode == "get":
                return registry.reg_get(path, name)
            if mode == "list":
                return registry.reg_list(path)
            if mode == "set":
                if not require_confirm(f"写注册表 {path}\\{name} = {value}"):
                    return "Operation cancelled by user"
                ok = registry.reg_set(path, name, value, type)
                return "Registry value set" if ok else "Error: registry set failed"
            if mode == "delete":
                if not require_confirm(f"删除注册表值 {path}\\{name}"):
                    return "Operation cancelled by user"
                ok = registry.reg_delete(path, name)
                return "Registry value deleted" if ok else "Error: registry delete failed"
            return f"Error: unknown mode '{mode}'"
        except Exception as e:  # noqa: BLE001
            return f"Error: {e}"


class FileSystemTool(Tool):
    name = "filesystem"
    description = (
        "文件系统（限工作目录内）。mode: read/write/copy/move/delete/list/search/info。"
        "递归 delete 是危险操作，需确认。"
    )
    inputs = {
        "mode": {"type": "string", "description": "read/write/copy/move/delete/list/search/info"},
        "path": {"type": "string", "description": "目标路径（相对工作目录）"},
        "dst": {"type": "string", "description": "copy/move 的目标路径", "nullable": True},
        "content": {"type": "string", "description": "write 的内容", "nullable": True},
        "pattern": {"type": "string", "description": "list/search 的 glob", "nullable": True},
        "recursive": {"type": "boolean", "description": "delete 是否递归", "nullable": True},
    }
    output_type = "string"

    def forward(self, mode: str, path: str, dst: str = "", content: str = "",
                pattern: str = "*", recursive: bool = False) -> str:
        try:
            mode = (mode or "").strip().lower()
            cf = _CODE_FILES
            if mode == "read":
                return cf.read_file(path)
            if mode == "write":
                return cf.write_file(path, content)
            if mode == "copy":
                return cf.copy_path(path, dst)
            if mode == "move":
                return cf.move_path(path, dst)
            if mode == "list":
                return cf.list_files(path, pattern)
            if mode == "search":
                return cf.search(pattern, path)
            if mode == "info":
                return cf.info(path)
            if mode == "delete":
                if recursive and not require_confirm(f"递归删除 '{path}'"):
                    return "Operation cancelled by user"
                return cf.delete_path(path, recursive=recursive)
            return f"Error: unknown mode '{mode}'"
        except Exception as e:  # noqa: BLE001
            return f"Error: {e}"


class ScrapeTool(Tool):
    name = "scrape"
    description = (
        "抓取网页文本（轻量 HTTP GET）。私网/loopback/凭据/非 HTTP URL 被阻断，"
        "重定向逐跳复检。query 聚焦提取。"
        "use_dom=true 不在本工具实现——需要实时 DOM 请改用 skill(name='playwright')。"
    )
    inputs = {
        "url": {"type": "string", "description": "要抓取的 http(s) URL"},
        "query": {"type": "string", "description": "聚焦关键词（可选）", "nullable": True},
        "use_dom": {"type": "boolean", "description": "true 时返回改用 playwright 的提示（DOM 未在本工具实现）", "nullable": True},
    }
    output_type = "string"

    def forward(self, url: str, query: str = "", use_dom: bool = False) -> str:
        try:
            if use_dom:
                return (
                    "DOM 模式请改用 skill(name='playwright', ...) 取当前标签内容；"
                    "本工具的 HTTP 模式已可用：use_dom=false。"
                )
            return scrape.fetch(url, query)
        except Exception as e:  # noqa: BLE001
            return f"Error: {e}"


class ServiceStatusTool(Tool):
    name = "service_status"
    description = (
        "诊断外围服务状态。返回每个服务的启用状态、模式（mcp/http）、是否可达、"
        "以及依赖包是否安装。用于排查 OCR/检测/视觉等服务为什么不可用。"
    )
    inputs = {
        "service": {
            "type": "string",
            "description": "服务名（如 perception_ocr），留空则检查全部已知服务",
            "nullable": True,
        }
    }
    output_type = "string"

    def forward(self, service: str = "") -> str:
        try:
            from agent_controller.services.diagnostics import (
                diagnose_all_services,
                diagnose_service,
                format_status,
            )

            if service:
                statuses = [diagnose_service(service)]
            else:
                statuses = diagnose_all_services()
            return "\n".join(format_status(s) for s in statuses)
        except Exception as e:  # noqa: BLE001
            return f"Error: {e}"


class PowerShellTool(Tool):
    name = "powershell"
    description = (
        "执行任意 PowerShell 命令（全开放，高权能）。每次执行前需确认。"
        "与沙箱 shell 工具并存，用于沙箱外的系统操作。"
    )
    inputs = {
        "command": {"type": "string", "description": "要执行的 PowerShell 命令"}
    }
    output_type = "string"

    def forward(self, command: str) -> str:
        try:
            if not require_confirm(f"执行 PowerShell: {command}"):
                return "Operation cancelled by user"
            rc, out, err = run_powershell(command)
            if rc == 0:
                return out.strip() or "(no output)"
            return f"Error (rc={rc}): {err.strip() or out.strip()}"
        except Exception as e:  # noqa: BLE001
            return f"Error: {e}"
