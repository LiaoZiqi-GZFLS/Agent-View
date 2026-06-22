"""Minimal CLI agent that drives the desktop via vision + smolagents.

Usage:
    python -m agent_controller.cli "打开计算器，计算 1 + 1"
"""

import argparse

from smolagents import CodeAgent, LiteLLMModel

from agent_controller.agent.tools import (
    CheckpointTool,
    ClickTool,
    LaunchAppTool,
    PressTool,
    RecallTool,
    RestoreTool,
    ScreenshotTool,
    TypeTool,
)
from agent_controller.config import settings
from agent_controller.memory.runner import run_task


INSTRUCTIONS = """你是一名桌面操控助手。你可以通过截图观察屏幕，并通过鼠标、键盘操作电脑。

工作流程：
1. 开始任务前，先调用 recall(task) 查看是否有相似历史任务的成功路径，有则参考、无则正常进行。
2. 操作前先调用 screenshot() 观察当前屏幕，它会返回带 ID 的元素列表。
3. 点击或输入时，优先使用元素 ID（如 btn_1）；找不到时可用文本标签或 "x,y" 坐标。
4. 每次操作后再次截图确认结果，必要时重试。
5. 完成一个稳定阶段（如已打开目标应用、已进入目标页面）后，调用 checkpoint('阶段名') 记录安全点。
6. 若收到「连续无变化」提示或发现卡住，调用 restore() 取回最近安全点与当前屏幕对照，重新决策后重做该阶段。
7. 完成任务后用 final_answer() 返回结果。
"""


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
    ]
    return CodeAgent(tools=tools, model=model, instructions=INSTRUCTIONS)


def main() -> None:
    parser = argparse.ArgumentParser(description="Agent Controller CLI")
    parser.add_argument("task", help="要执行的任务描述")
    args = parser.parse_args()

    agent = create_agent()
    result = run_task(agent, args.task)
    print(result)


if __name__ == "__main__":
    main()
