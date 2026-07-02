"""Interactive REPL session logic for chat mode.

Pure dispatch logic, decoupled from stdin/stdout so it can be unit-tested by
feeding strings and asserting on returned DispatchResult. Real I/O and the
Ctrl-C/EOF state machine live in cli._run_chat.
"""
from dataclasses import dataclass
from typing import Callable

from agent_controller.config import settings
from agent_controller.memory.runner import run_task as _default_run_task
from agent_controller.skills.builtin.context_skill import ContextSkill
from agent_controller.skills.builtin.compact_skill import CompactSkill


@dataclass
class DispatchResult:
    output: str
    should_exit: bool = False


class ChatSession:
    """Holds REPL state and routes one input line to a meta-command or task."""

    def __init__(self, agent, run_task: Callable = _default_run_task,
                 on_step: Callable | None = None, fresh: bool = False):
        self._agent = agent
        self._run_task = run_task
        self._on_step = on_step
        self._fresh = fresh
        self._reset_next = True  # first turn starts fresh

    def dispatch(self, line: str) -> DispatchResult:
        text = line.strip()
        if not text:
            return DispatchResult(output="")
        if text in ("exit", "quit"):
            return DispatchResult(output="", should_exit=True)
        if text == ":reset":
            self._reset_next = True
            return DispatchResult(output="✓ 会话记忆已清空，下一轮重新开始")
        if text == ":debug":
            settings.debug_visual = not settings.debug_visual
            state = "开启" if settings.debug_visual else "关闭"
            return DispatchResult(output=f"✓ 视觉工具调试模式已{state}（screenshot/look/ground 会输出原始结果）")
        if text == ":context":
            return DispatchResult(output=self._run_skill(ContextSkill()))
        if text == ":compact":
            return DispatchResult(output=self._run_skill(CompactSkill()))
        return DispatchResult(output=self._run_turn(text))

    def _run_skill(self, skill) -> str:
        try:
            result = skill.run({})
        except Exception as exc:  # noqa: BLE001 - a skill crash must not kill the session
            return f"⚠ 命令执行出错：{exc}"
        return result.output if result.success else f"Error: {result.output}"

    def _run_turn(self, task: str) -> str:
        reset = True if self._fresh else self._reset_next
        try:
            result = self._run_task(
                self._agent, task, reset=reset, planning=False,
                on_step=self._on_step,
            )
        except Exception as exc:  # noqa: BLE001 - a failed turn must not kill the session
            return f"⚠ 任务执行出错：{exc}"
        self._reset_next = False
        return str(result)
