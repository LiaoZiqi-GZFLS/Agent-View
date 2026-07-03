# Agent-Controller 微服务化架构设计

## 1. 设计目标

将 Agent-Controller 从“单体重模型 SDK”演进为：

> **一个轻量级的本地 Agent Kernel + 一组可选的外围服务（Peripheral Services），每个重服务运行在独立 Python venv/进程中，通过 MCP（本地）或 HTTP/gRPC（远程）暴露能力。**

这样可以在保持本地开发体验的同时，实现：

- 进程/依赖隔离，避免 cuDNN、transformers 等版本冲突；
- 重服务可独立升级、替换、横向扩展；
- 多 Agent 实例可共享同一个远端服务实例；
- Bundle 打包清晰，按服务分 venv，问题定位更容易。

## 2. 核心原则

1. **Agent Kernel 只保留不可外包的部分**

   - LLM 编排与工具调用循环
   - 本地动作执行（鼠标/键盘/剪贴板，pyautogui 必须本地）
   - 状态管理：Checkpoint/Restore、会话级记忆上下文
   - 多专家 grounding 路由决策（调用远端服务，但路由逻辑本地）
2. **重服务按“依赖岛”拆分，每个服务独立 venv**

   - 避免 torch / paddle / transformers / ultralytics / llama-cpp 等互相冲突。
   - 每个服务可独立选择 Python 版本、CUDA 版本、依赖版本。
3. **同一服务支持两种部署形态**

   - **本地 MCP 模式**：Agent Kernel 通过 `McpManager` 用 stdio 启动服务子进程。
   - **远程 HTTP/gRPC 模式**：服务独立部署，Agent Kernel 通过 URL 连接。
   - 两种模式使用同一套业务接口语义。
4. **默认向后兼容**

   - 所有新服务默认关闭；不启用时，Agent-Controller 行为与今天一致。
   - 本地/远程切换通过 `.env` 配置，不改代码。

## 3. 模块重新规划

### 3.1 Agent Kernel（保留在主进程）

| 模块           | 新职责                                                      | 不做什么                                      |
| -------------- | ----------------------------------------------------------- | --------------------------------------------- |
| `agent/`     | LLM 编排、工具分发、规划循环（Manager/Worker/Orchestrator） | 不加载任何模型                                |
| `action/`    | 鼠标/键盘/剪贴板执行、DPI 缩放、动作验证                    | 不做视觉感知                                  |
| `memory/`    | 轨迹记录、经验召回、反思、ExperienceSkill 提取              | 默认本地文件实现，可配置远程 memory 服务      |
| `recovery/`  | Checkpoint/Restore 栈                                       | 不落盘，纯会话内存                            |
| `grounding/` | 多专家路由决策、目标解析                                    | 视觉专家调用外部`vision_*` 服务，但路由本地 |
| `skills/`    | Skill 注册与调用代理                                        | 具体能力委托给服务                            |
| `cli.py`     | 启动 Agent Kernel、启动/发现外围服务、交互 REPL             | —                                            |

### 3.2 外围服务层（Peripheral Services）

每个服务是一个独立 Python 包，可独立安装、启动、扩展。

| 服务名                     | 职责                                                | 隔离级别                               | 已有/新建              |
| -------------------------- | --------------------------------------------------- | -------------------------------------- | ---------------------- |
| `perception_ocr`         | 截图 OCR（PaddleOCR / EasyOCR / Tesseract）         | 独立 venv`env-ocr`                   | 已做 POC               |
| `perception_detect`      | 视觉元素检测（OmniParser YOLO / OpenCV 容器）       | 独立 venv`env-detect`                | 新建                   |
| `perception_caption`     | 图标 Caption（Florence-2）                          | 独立 venv`env-caption`（复用现有）   | 改造                   |
| `vision_look`            | 多模态 Vision LLM（Kimi-VL / Qwen-VL 等）           | 独立 venv`env-vision`                | 新建                   |
| `vision_grounding`       | UI-TARS 视觉 Grounding                              | 独立 venv`env-vision` 或与 look 合并 | 新建                   |
| `browser`                | Playwright 浏览器控制                               | 可选独立 venv / 复用 Node              | 已有 MCP，扩展远程模式 |
| `uia`                    | Windows 原生 UI 控制                                | 共享主环境                             | 已有 MCP               |
| `websearch`              | 网络搜索（DuckDuckGo / Open-WebSearch / Firecrawl） | 共享主环境 / Node                      | 已有 MCP               |
| `knowledge`              | Context7 知识检索                                   | 共享主环境                             | 已有 MCP               |
| `memory`（可选 Phase 2） | 共享记忆服务                                        | 共享主环境或独立轻 venv                | 可选新建               |

### 3.3 服务包组织（统一模板）

每个新建/改造的服务统一放在 `src/agent_controller/services/<name>/`：

```
src/agent_controller/services/<name>/
├── __init__.py
├── README.md                    # 服务说明、安装、启动方式
├── pyproject.toml / requirements.txt   # 独立依赖
├── engine.py                    # 纯业务逻辑（可被 MCP/HTTP 共用）
├── schema.py                    # Pydantic 请求/响应模型
├── mcp_server.py                # MCP stdio 入口
├── http_server.py               # HTTP/gRPC 入口（可选，远程模式）
├── client.py                    # Agent Kernel 调用该服务的客户端
└── tests/                       # 服务级测试
```

这种组织方式保证：

- 业务逻辑只写一次；
- MCP/HTTP 只是薄包装；
- 主进程只依赖 `client.py` 和 `schema.py`，不依赖服务内部依赖。

## 4. 配置体系

统一采用 `SERVICES_<NAME>_*` 前缀配置每个服务。

### 4.1 通用配置项

| 环境变量                    | 类型               | 说明                                                 |
| --------------------------- | ------------------ | ---------------------------------------------------- |
| `SERVICES_<NAME>_ENABLED` | bool               | 是否启用该服务                                       |
| `SERVICES_<NAME>_MODE`    | `mcp` / `http` | 连接方式                                             |
| `SERVICES_<NAME>_URL`     | str                | 远程 HTTP 端点（mode=http 时必填）                   |
| `SERVICES_<NAME>_PYTHON`  | str                | 服务解释器路径（mode=mcp 时可选，默认自动选择 venv） |
| `SERVICES_<NAME>_TIMEOUT` | int                | 调用超时                                             |

### 4.2 示例配置

**本地模式：自动启动独立 venv**

```env
SERVICES_PERCEPTION_OCR_ENABLED=true
SERVICES_PERCEPTION_OCR_MODE=mcp
# PYTHON 留空：开发环境自动创建 env-ocr，bundle 使用预建 env-ocr
```

**远程模式：连接独立部署的服务**

```env
SERVICES_PERCEPTION_OCR_ENABLED=true
SERVICES_PERCEPTION_OCR_MODE=http
SERVICES_PERCEPTION_OCR_URL=http://gpu-workstation:8001
```

**完全关闭（回退到今天行为）**

```env
SERVICES_PERCEPTION_OCR_ENABLED=false
```

### 4.3 与现有配置兼容

保留旧的 MCP 开关一段时间（如 `MCP_PERCEPTION_OCR_ENABLED`），但标记为 deprecated，最终统一迁移到 `SERVICES_*`。CLI/文档优先推荐新配置。

## 5. 服务发现与启动流程

### 5.1 启动时

1. Agent Kernel 读取 `SERVICES_*` 配置。
2. 对 `mode=mcp` 的服务：
   - 若配置了 `PYTHON`，用该解释器启动服务；
   - 否则检查是否存在预建 venv（`env-<name>/`），存在则用之；
   - 否则在开发环境自动创建 venv 并安装依赖（首次启动较慢，可提示用户）。
3. 对 `mode=http` 的服务：不启动本地进程，只做健康检查。
4. 所有启用服务注册到 `ServiceRegistry`，Agent Kernel 通过统一客户端调用。

### 5.2 运行时

- 主进程内使用 `ServiceRegistry.get_client("perception_ocr")` 获取客户端。
- 客户端根据 mode 自动选择 MCP 调用或 HTTP 调用。
- 调用失败统一抛出 `ServiceUnavailableError`，由调用方决定回退策略。

## 6. 各服务接口示例

### 6.1 perception_ocr

工具：`ocr_recognize`

请求：

```json
{
  "image": "base64 PNG",
  "backend": "paddleocr",
  "device": "auto",
  "lang": "chi_sim+eng"
}
```

响应：

```json
[
  {"text": "确定", "bbox": [100, 200, 50, 30], "confidence": 0.97}
]
```

### 6.2 perception_detect

工具：`detect_icons`

请求：

```json
{
  "image": "base64 PNG",
  "weights_dir": "weights",
  "device": "auto",
  "enable_caption": false
}
```

响应：

```json
[
  {"type": "icon", "bbox": [100, 200, 50, 50], "confidence": 0.88, "text": "", "state": "", "meta": {}}
]
```

### 6.3 vision_look

工具：`vision_describe` / `vision_locate`

请求：

```json
{
  "image": "base64 PNG",
  "question": "页面上有什么按钮？"
}
```

响应：

```json
"页面上有确定、取消两个按钮。"
```

### 6.4 vision_grounding

工具：`vision_ground`

请求：

```json
{
  "image": "base64 PNG",
  "target": "确定按钮"
}
```

响应：

```json
{"x": 125, "y": 215, "confidence": 0.85}
```

## 7. 依赖与 venv 规划

### 7.1 venv 列表

| venv            | 服务                                  | 核心依赖                                           |
| --------------- | ------------------------------------- | -------------------------------------------------- |
| `env-ocr`     | `perception_ocr`                    | paddlepaddle-gpu / paddleocr, easyocr, pytesseract |
| `env-detect`  | `perception_detect`                 | torch, ultralytics, opencv                         |
| `env-caption` | `perception_caption`                | transformers==4.49, torch                          |
| `env-vision`  | `vision_look`, `vision_grounding` | llama-cpp-python / vllm / sglang, openai           |
| 主环境          | Agent Kernel + 轻服务                 | smolagents, litellm, pydantic, pyautogui, mcp      |

### 7.2 开发环境自动创建

提供 `scripts/bootstrap_service_envs.py`：

- 检查每个服务 venv 是否存在；
- 不存在则创建并 `pip install -e services/<name>[cpu]/[gpu]`；
- 支持 `--service <name>` 单独创建。

### 7.3 Bundle 打包

改造 `scripts/build_bundle.py`：

- 每个重服务 venv 单独打包；
- 主环境不安装 torch/paddle/transformers；
- Bundle 结构示例：
  ```
  dist/agent-controller-cpu/
  ├── python/                    # 主环境
  ├── services/
  │   ├── env-ocr/
  │   ├── env-detect/
  │   ├── env-caption/
  │   └── env-vision/
  ├── weights/                   # 模型权重
  └── npm-cache/                 # Node MCP 服务缓存
  ```

## 8. 迁移路径

建议分阶段迁移，而不是一次性重写：

### Phase 1：OCR 服务化（已完成 POC）

- 迁移 `perception_ocr` 到 `services/perception_ocr/`，支持独立 venv。

### Phase 2：检测 + Caption 服务化

- 迁移 `perception_detect` / `perception_caption`。

### Phase 3：Vision 服务化

- 迁移 `vision_look` / `vision_grounding`，替代当前 `VisionModel` 直接调用 litellm 的方式。

### Phase 4：Browser / UIA 扩展远程模式

- 给现有 `browser`、`uia` MCP 服务增加 HTTP/gRPC 远程入口。

### Phase 5：可选 Memory 服务

- 将 `memory/` 抽象出本地/远程两种后端，支持多 Agent 共享。

### Phase 6：统一 ServiceRegistry 与配置迁移

- 用 `ServiceRegistry` 替代 `McpManager` 的中心化注册；
- 所有 MCP/HTTP 服务统一走 `SERVICES_*` 配置；
- 移除旧的 `MCP_*_ENABLED` 配置（保留兼容读取）。

## 9. 风险与缓解

| 风险                       | 影响 | 缓解                                                                              |
| -------------------------- | ---- | --------------------------------------------------------------------------------- |
| 多个 venv 增大 bundle 体积 | 高   | GPU bundle 按需包含 venv；CPU bundle 可跳过 vision/caption；提供`--skip-*` 参数 |
| 首次启动创建 venv 慢       | 中   | 开发环境提供`bootstrap_service_envs.py`；bundle 预建                            |
| HTTP 模式增加延迟          | 中   | 本地仍用 MCP；远程场景可接受                                                      |
| 服务进程崩溃               | 中   | 健康检查 + 自动重启；失败回退到本地降级或报错                                     |
| 配置迁移成本               | 低   | 保留旧配置兼容读取，文档优先推荐新配置                                            |

## 10. 推荐决策

- 采用 **Agent Kernel + 外围服务** 架构；
- 重服务按 **依赖岛** 拆分，每个服务 **独立 venv**；
- 统一服务包组织在 `src/agent_controller/services/<name>/`；
- 统一配置前缀 `SERVICES_<NAME>_ENABLED/MODE/URL/PYTHON/TIMEOUT`；
- 本地默认走 MCP stdio，远程走 HTTP/gRPC；
- 按 Phase 1~6 渐进迁移，已完成 Phase 1 POC。

---

*下一步：基于此 spec 编写详细 implementation plan，开始 Phase 1 落地。*
