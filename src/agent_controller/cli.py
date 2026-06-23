"""Minimal CLI agent that drives the desktop via vision + smolagents.

Usage:
    python -m agent_controller.cli "打开计算器，计算 1 + 1"
"""

import argparse
import asyncio
from typing import Optional

from smolagents import CodeAgent, LiteLLMModel

from agent_controller.agent.tools import (
    CheckpointTool,
    ClickTool,
    CodeTool,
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


INSTRUCTIONS = """你是一名桌面与代码操控助手。你可以通过截图观察屏幕，并通过鼠标、键盘操作电脑；也可以执行代码、读写文件、运行测试。

新增能力：
- code(code): 执行 Python 代码片段
- shell(command): 执行终端命令
- read_file(path): 读取文件
- write_file(path, content): 写入/修改文件
- run_tests(target?): 运行 pytest
- skill(name, args?): 调用内置 skill 执行复杂工作流（如 writing_plans、test_driven_development、finishing_branch）
- playwright(tool, tool_args?): 通过内置 Playwright MCP server 驱动浏览器
- uia(tool, tool_args?): 通过内置 UIA MCP server 驱动 Windows 原生应用
- context7(tool, tool_args?): 通过 Context7 API 检索技术库文档（无需 API key，支持 resolve_library / query_docs）

工作流程：
1. 开始任务前，先调用 recall(task) 查看是否有相似历史任务的成功路径，有则参考、无则正常进行。
2. 桌面操作：screenshot → click/type/press；代码任务：read_file → code/shell → run_tests → write_file。
3. 复杂开发任务可调用 skill("writing_plans") / skill("subagent_driven_development") 等编排。
4. 完成一个稳定阶段（如已打开目标应用、已进入目标页面）后，调用 checkpoint('阶段名') 记录安全点。
5. 若收到「连续无变化」提示或发现卡住，调用 restore() 取回最近安全点与当前屏幕对照，重新决策后重做该阶段。
6. 完成任务后用 final_answer() 返回结果。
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


def main() -> None:
    parser = argparse.ArgumentParser(description="Agent Controller CLI")
    parser.add_argument("task", help="要执行的任务描述")
    args = parser.parse_args()

    asyncio.run(_run(args.task))


if __name__ == "__main__":
    main()
