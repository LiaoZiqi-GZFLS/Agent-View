# CONTROLLER.md

This file provides guidance to Claude Code (claude.ai/code) when working with code in this repository.

## What this is

通用 AI 桌面操控 SDK。通过 OCR + 视觉元素检测把屏幕画面转换成**文本大模型能直接理解并操作**的结构化表示，从而仅用文字大模型完成大部分桌面操作，仅在需要理解图片内容时才使用多模态大模型。

## Commands

```bash
pip install -r requirements.txt        # install the package
pytest -q            # run tests
```

## Architecture

Key modules:

- `agent_controller`
- `agent_controller.action`
- `agent_controller.action.executor`
- `agent_controller.action.retry`
- `agent_controller.action.scaling`
- `agent_controller.agent`
- `agent_controller.agent.tools`
- `agent_controller.agent.verify`
- `agent_controller.cli`
- `agent_controller.code`
- `agent_controller.code.files`
- `agent_controller.code.sandbox`
- `agent_controller.code.tests`
- `agent_controller.config`
- `agent_controller.mcp`
- `agent_controller.mcp.client`
- `agent_controller.mcp.host`
- `agent_controller.mcp.manager`
- `agent_controller.mcp.servers`
- `agent_controller.mcp.servers.context7_server`
- `agent_controller.mcp.servers.playwright_server`
- `agent_controller.mcp.servers.uia_server`
- `agent_controller.memory`
- `agent_controller.memory.models`
- `agent_controller.memory.recall`
- `agent_controller.memory.recorder`
- `agent_controller.memory.runner`
- `agent_controller.memory.similarity`
- `agent_controller.memory.store`
- `agent_controller.perception`

## Testing notes

- Run `pytest -q` to execute the test suite.
