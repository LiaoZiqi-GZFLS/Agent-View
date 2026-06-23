"""Minimal CLI agent that drives the desktop via vision + smolagents.

Usage:
    python -m agent_controller.cli "打开计算器，计算 1 + 1"
    python -m agent_controller.cli init
    python -m agent_controller.cli compact
    python -m agent_controller.cli context
"""

import argparse
import asyncio
import sys
from typing import Optional

from smolagents import CodeAgent, LiteLLMModel

from agent_controller.agent.tools import (
    CheckpointTool,
    ClickTool,
    CodeTool,
    CompactTool,
    ContextTool,
    InitTool,
    LaunchAppTool,
    PressTool,
    RecallTool,
    RestoreTool,
    RunTestsTool,
    ReadFileTool,
    ShellTool,
    SkillTool,
    ScreenshotTool,
    TypeTool,
    WriteFileTool,
)
from agent_controller.config import settings
from agent_controller.memory.runner import run_task
from agent_controller.mcp.manager import McpManager


from agent_controller.skills.builtin.compact_skill import CompactSkill
from agent_controller.skills.builtin.context_skill import ContextSkill
from agent_controller.skills.builtin.init_skill import InitSkill


INSTRUCTIONS = """你是一名桌面与代码操控助手。你可以通过截图观察屏幕，并通过鼠标、键盘操作电脑；也可以执行代码、读写文件、运行测试。

新增能力：
- code(code): 执行 Python 代码片段
- shell(command): 执行终端命令
- read_file(path): 读取文件
- write_file(path, content): 写入/修改文件
- run_tests(target?): 运行 pytest
- skill(name, args?): 调用内置 skill 执行复杂工作流（如 writing_plans、test_driven_development、finishing_branch、init、compact、context）
- playwright(tool, tool_args?): 通过内置 Playwright MCP server 驱动浏览器
- uia(tool, tool_args?): 通过内置 UIA MCP server 驱动 Windows 原生应用
- context7(tool, tool_args?): 通过 Context7 API 检索技术库文档（无需 API key，支持 resolve_library / query_docs）
- init(output_path?, overwrite?): 分析当前代码库并生成/刷新 CONTROLLER.md。若文件已存在，会查找最近改动并询问 LLM 是否需要增量改进文档
- compact(keep_recent?): 压缩当前会话的操作历史，减少上下文占用
- context(): 查看当前上下文使用情况、已加载技能与配置

工作流程：
1. 开始任务前，先调用 recall(task) 查看是否有相似历史任务的成功路径，有则参考、无则正常进行。
2. 桌面操作：screenshot → click/type/press；代码任务：read_file → code/shell → run_tests → write_file。
3. 复杂开发任务可调用 skill("writing_plans") / skill("subagent_driven_development") 等编排。
4. 完成一个稳定阶段（如已打开目标应用、已进入目标页面）后，调用 checkpoint('阶段名') 记录安全点。
5. 若收到「连续无变化」提示或发现卡住，调用 restore() 取回最近安全点与当前屏幕对照，重新决策后重做该阶段。
6. 当会话上下文变长时，调用 compact(keep_recent=3) 保留最近几步并压缩早期历史。
7. 完成任务后用 final_answer() 返回结果。
"""


_mcp_manager: Optional[McpManager] = None


def get_mcp_manager() -> McpManager:
    """Return the global MCP manager, creating it on first call."""
    global _mcp_manager
    if _mcp_manager is None:
        _mcp_manager = McpManager()
    return _mcp_manager


def set_mcp_manager(manager: McpManager) -> None:
    """Replace the global MCP manager (useful for tests / alternate hosts)."""
    global _mcp_manager
    _mcp_manager = manager


def create_agent() -> CodeAgent:
    """Build the CodeAgent wired with desktop control tools."""
    model = LiteLLMModel(
        model_id=settings.llm_model,
        api_key=settings.llm_api_key or None,
        api_base=settings.llm_base_url or None,
    )
    tools = [
        RecallTool(),
        ScreenshotTool(),
        ClickTool(),
        TypeTool(),
        PressTool(),
        LaunchAppTool(),
        CheckpointTool(),
        RestoreTool(),
        CodeTool(),
        ShellTool(),
        ReadFileTool(),
        WriteFileTool(),
        RunTestsTool(),
        SkillTool(),
        InitTool(),
        CompactTool(),
        ContextTool(),
    ]
    return CodeAgent(tools=tools, model=model, instructions=INSTRUCTIONS)


async def _run(task: str) -> None:
    """Async body: start MCP manager, run task, stop manager."""
    manager = get_mcp_manager()
    await manager.start()
    try:
        agent = create_agent()
        result = run_task(agent, task)
        print(result)
    finally:
        await manager.stop()


def _run_init(args: argparse.Namespace) -> int:
    skill = InitSkill()
    result = skill.run({"output_path": args.output, "overwrite": args.overwrite})
    print(result.output if result.success else f"Error: {result.output}")
    return 0 if result.success else 1


def _run_compact(args: argparse.Namespace) -> int:
    skill = CompactSkill()
    result = skill.run({"keep_recent": args.keep_recent})
    print(result.output if result.success else f"Error: {result.output}")
    return 0 if result.success else 1


def _run_context(args: argparse.Namespace) -> int:
    skill = ContextSkill()
    result = skill.run({})
    print(result.output if result.success else f"Error: {result.output}")
    return 0 if result.success else 1


def main() -> int:
    parser = argparse.ArgumentParser(description="Agent Controller CLI")
    subparsers = parser.add_subparsers(dest="command", help="Available commands")

    run_parser = subparsers.add_parser("run", help="Run an agent task (default)")
    run_parser.add_argument("task", nargs=argparse.REMAINDER, help="Task description")

    init_parser = subparsers.add_parser("init", help="Generate CONTROLLER.md for the current project")
    init_parser.add_argument("--output", default="CONTROLLER.md", help="Output path for CONTROLLER.md")
    init_parser.add_argument("--overwrite", action="store_true", help="Regenerate from scratch instead of incrementally improving")
    init_parser.set_defaults(handler=_run_init)

    compact_parser = subparsers.add_parser("compact", help="Compact the current session trajectory")
    compact_parser.add_argument(
        "--keep-recent",
        type=int,
        default=0,
        help="Number of recent steps to preserve uncompressed",
    )
    compact_parser.set_defaults(handler=_run_compact)

    context_parser = subparsers.add_parser("context", help="Show current context usage")
    context_parser.set_defaults(handler=_run_context)

    raw_args = sys.argv[1:]
    known_commands = {"run", "init", "compact", "context"}
    # Backward compatibility: a bare task like "打开计算器" is not a subcommand,
    # so prepend the implicit "run" subcommand before parsing.
    if raw_args and raw_args[0] not in known_commands and not raw_args[0].startswith("-"):
        raw_args = ["run"] + raw_args

    args = parser.parse_args(raw_args)

    if args.command == "run":
        task = " ".join(args.task)
        if not task.strip():
            run_parser.print_help()
            return 1
        asyncio.run(_run(task))
        return 0

    handler = getattr(args, "handler", None)
    if handler is None:
        parser.print_help()
        return 1
    return handler(args)


if __name__ == "__main__":
    raise SystemExit(main())
