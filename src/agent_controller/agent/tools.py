from datetime import datetime
from smolagents import Tool

from agent_controller.action.executor import ActionExecutor
from agent_controller.agent.verify import classify_change, describe_change
from agent_controller.config import settings
from agent_controller.memory.models import TrajectoryStep
from agent_controller.memory.recorder import get_current_recorder
from agent_controller.memory.store import MemoryStore
from agent_controller.memory.recall import get_recall_strategy, render_markup
from agent_controller.recovery.models import Checkpoint
from agent_controller.recovery.stack import get_current_stack

from agent_controller.perception import (
    _capture_screen,
    get_screen_representation,
    perceive_screen,
)

# Shared executor instance: actions are stateless w.r.t. each other, and a
# single instance avoids re-configuring pyautogui in every tool.
_EXECUTOR = ActionExecutor()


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


class ScreenshotTool(Tool):
    name = "screenshot"
    description = "截取当前屏幕并返回带 ID 的文本化元素列表。"
    inputs = {}
    output_type = "string"

    def forward(self) -> str:
        from agent_controller.perception import perceive_screen

        return perceive_screen()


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
            strategy = get_recall_strategy()
            trajs = strategy(
                MemoryStore(settings.memory_path), task, settings.memory_recall_limit
            )
        except Exception:  # noqa: BLE001 - recall is best-effort
            return "（暂无历史记忆）"
        if not trajs:
            return "（暂无历史记忆）"
        return render_markup(trajs)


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
    description = "点击屏幕上的目标元素或坐标。"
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
        rep = get_screen_representation()
        resolved = rep.resolve(target)
        if resolved is None:
            return f"Error: could not resolve target '{target}'"
        x, y, w, h = resolved.element.bbox
        cx = x + w // 2
        cy = y + h // 2

        before = _capture_or_none() if settings.verify_actions else None
        self.executor.click(cx, cy)
        msg = f"Clicked target '{target}' at ({cx}, {cy})"
        outcome = "unverified"
        if settings.verify_actions:
            after = _capture_or_none()
            msg += "; " + describe_change(before, after)
            outcome = classify_change(before, after)
        _record_step(TrajectoryStep(tool="click", target=target, coords=(cx, cy), outcome=outcome))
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
        resolved = rep.resolve(target)
        if resolved is None:
            return f"Error: could not resolve target '{target}'"
        x, y, w, h = resolved.element.bbox
        cx = x + w // 2
        cy = y + h // 2

        before = _capture_or_none() if settings.verify_actions else None
        self.executor.click(cx, cy)
        self.executor.type_text(text)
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
