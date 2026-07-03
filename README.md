# Agent Controller

通用 AI 桌面操控 SDK。通过 OCR + 视觉元素检测把屏幕画面转换成**文本大模型能直接理解并操作**的结构化表示，从而仅用文字大模型完成大部分桌面操作，仅在需要理解图片内容时才使用多模态大模型。

> 不是浏览器插件，而是面向任意桌面应用的通用图像操作能力。

## 架构

四层分层 SDK，每层边界清晰、可独立替换：

| 层       | 模块                    | 职责                                      |
| -------- | ----------------------- | ----------------------------------------- |
| 感知层   | `perception/`         | 截图（mss）、UI 元素检测、OCR、窗口信息   |
| 表示层   | `representation/`     | 元素 ID 注册、生成文本标记、解析 LLM 引用 |
| 执行层   | `action/`             | 鼠标、键盘、剪贴板、启动应用、重试        |
| Agent 层 | `agent/` + `cli.py` | smolagents CodeAgent 工具封装与编排       |

屏幕被转换成带 ID 的文本标记，例如：

```
[btn_1] button "发布" at (120,300,60,28)
[input_1] input "标题" at (100,200,400,32)
[txt_1] text "推荐" at (50,150,40,20)
```

LLM 基于此输出动作，执行层把元素引用（ID / 文本 / 坐标）解析为真实坐标后操作。

## 快速开始

### 0. 前置要求

- **Python 3.10+**（在 3.13 上验证）。
- **操作系统**：目前仅在 **Windows** 上验证（UIA、DPI 换算等为 Windows 实现）；纯视觉路径设计上跨平台。
- 一个可用的 **LLM**（任意 litellm 兼容 provider：DeepSeek / Qwen / OpenAI / Claude / Kimi 等），需要 API Key。
- 可选：本地视觉模型（Kimi-VL / UI-TARS）、Node.js（仅 `open_websearch`、`firecrawl` 这类 npx MCP 需要）。

### 1. 安装

```bash
git clone <repo-url> && cd Agent-Controller

# 推荐：可编辑安装（src 布局，含 mcp/playwright/uiautomation 等可选依赖）
pip install -e .

# 或仅装核心依赖（不含 mcp/playwright/uiautomation）
pip install -r requirements.txt
```

### 2. 配置

```bash
cp .env.example .env
```

最少只需在 `.env` 中填这三项即可跑起来（其余都有合理默认）：

```bash
LLM_MODEL=deepseek/deepseek-chat        # litellm 模型 ID
LLM_API_KEY=sk-xxxxxxxx                  # 你的 API Key
LLM_BASE_URL=                            # 可选：自定义/兼容端点，官方源可留空
```

> 首次运行 OCR 会自动下载模型（几十 MB），请保持联网。元素检测默认用零依赖的 OpenCV 启发式，开箱即用；无需下载 OmniParser 权重也能工作。

### 3. 运行

**单次任务**——把自然语言目标直接作为参数：

```bash
python -m agent_controller.cli "打开计算器，计算 1 + 1"
python -m agent_controller.cli "读取当前目录 README.md，统计行数并输出"

# 与上面等价的显式子命令写法：
python -m agent_controller.cli run "打开记事本，输入 hello 并保存"
```

**交互模式（REPL）**——进程常驻，同一会话内跨轮保留对话记忆，适合连续操作：

```bash
python -m agent_controller.cli chat          # 或不带任何参数：python -m agent_controller.cli
python -m agent_controller.cli chat --fresh  # 每轮重置上下文，不跨轮保留对话记忆
```

REPL 内交互：

- `exit` / `quit` 退出（空提示符下连按两次 Ctrl-C 亦可，Ctrl-D 同样退出）
- `:reset` 清空当前会话记忆；`:context` 查看上下文占用；`:compact` 压缩历史步骤
- 任务执行时每步打印 `Step N · 动作摘要`
- 执行中按 **Ctrl-C** 在下一步边界暂停：`Esc` 继续 / `a` 或 `Enter` 中止回到提示符 / 再按 `Ctrl-C` 退出

**跑示例脚本**：

```bash
python examples/calculator_example.py     # 与 CLI 相同流程的脚本版
```

### 常用命令速查

| 命令                                              | 作用                                                       |
| ------------------------------------------------- | ---------------------------------------------------------- |
| `python -m agent_controller.cli "<任务>"`       | 执行一次自然语言任务                                       |
| `python -m agent_controller.cli chat`           | 启动交互式 REPL                                            |
| `python -m agent_controller.cli init`           | 为当前项目生成 / 增量改进 `CONTROLLER.md`                |
| `python -m agent_controller.cli init --overwrite` | 从零重新生成 `CONTROLLER.md`                             |
| `python -m agent_controller.cli context`        | 查看当前上下文占用与已加载 Skill                           |
| `python -m agent_controller.cli compact`        | 压缩当前会话轨迹以降低上下文增长                           |
| `python -m agent_controller.cli services`       | 诊断外围服务状态（OCR、视觉后端等）                        |
| `python -m agent_controller.mcp.host`           | 把 Agent-Controller 作为 MCP server 经 stdio 对外暴露      |
| `pytest -q`                                        | 运行测试（缺权重的集成测试自动跳过）                       |

## 技术栈

- **Agent 框架**：[smolagents](https://github.com/huggingface/smolagents)（CodeAgent 模式）
- **LLM 统一调用**：[litellm](https://docs.litellm.ai/)（参考 AIRI / xsai 的统一 provider 思路）
- **截图**：mss + Pillow
- **OCR**：`auto`（默认，依次探测 services OCR → 旧 MCP OCR → GPU PaddleOCR → CPU EasyOCR → Tesseract → CPU PaddleOCR，取首个可用）；也可用 `OCR_BACKEND` 显式指定 `paddleocr`（中文优，PaddleOCR 3.x API）、`easyocr`、`tesseract`（纯 CPU 轻量兜底，识别 `chi_sim+eng`，需另装 pytesseract 及系统 tesseract 二进制，缺失时 auto 自动跳过）或 `mcp`。重型 OCR 可选地走 `perception_ocr` 服务（独立 venv / MCP / HTTP），由 `SERVICES_PERCEPTION_OCR_*` 控制。
- **本地视觉增强（可选）：**

  - **Kimi-VL 作为 `look` 后端** —— 无需改代码。把 `VISION_MODEL` / `VISION_BASE_URL` /
    `VISION_API_KEY` 指向本地 Kimi-VL 的 OpenAI 兼容端点（vLLM/SGLang），`look` 工具
    与通用视觉 grounding 即自动改用 Kimi-VL：

    ```
    VISION_MODEL=openai/<kimi-vl-model>
    VISION_BASE_URL=http://localhost:8000/v1
    ```
  - **UI-TARS-1.5 作为 grounding 专家** —— `GROUNDING_UITARS_ENABLED=true` 并配置
    `GROUNDING_UITARS_MODEL` / `GROUNDING_UITARS_BASE_URL` 后，"自然语言目标 → 坐标"
    的视觉 grounding 在升级相位优先走 UI-TARS（置信度高于通用 VisionLLM）。坐标空间默认
    `[0,1000]` 归一化，可用 `GROUNDING_UITARS_COORD_SPACE` 切换。默认关闭。
  - **本地 llama-server 自托管** —— `vision_serve` skill 可自动查找空闲端口、拉起 llama-server、
    健康检查并把生效的 URL 写回运行时配置；`vision_status` skill 用于体检 look / grounding 后端。
    配置项：`VISION_SERVE_BIN`、`VISION_LOOK_*`、`VISION_GROUNDING_*`。

- **元素检测**：OpenCV 启发式（默认，零模型依赖）/ OmniParser（可选，需本地模型）/ mock；通过 `DETECTOR_BACKEND` 切换
- **执行**：pyautogui + pyperclip（点击前按显示器 DPI 做物理→逻辑坐标换算）

## 配置项

`.env` 支持的关键变量（见 `.env.example`）：

| 变量                                   | 默认                              | 说明                                                               |
| -------------------------------------- | --------------------------------- | ------------------------------------------------------------------ |
| `LLM_MODEL`                          | `deepseek/deepseek-chat`        | litellm 模型 ID                                                    |
| `LLM_API_KEY`                        | —                                | LLM API Key                                                        |
| `LLM_BASE_URL`                       | —                                | 可选自定义 base url                                                |
| `OCR_BACKEND`                        | `auto`                          | `auto`（GPU paddle→CPU easyocr→tesseract→CPU paddle）/ `paddleocr` / `easyocr` / `tesseract` |
| `DETECTOR_BACKEND`                   | `opencv`                        | `opencv` / `omniparser` / `mock`                             |
| `VERIFY_ACTIONS`                     | `true`                          | 动作后截图对比，向 LLM 报告是否生效                                |
| `MEMORY_ENABLED`                     | `true`                          | 记录成功任务路径，相似任务时供 LLM 参考                            |
| `MEMORY_PATH`                        | `memory/trajectories.json`      | 记忆库 JSON 路径                                                   |
| `MEMORY_RECALL_LIMIT`                | `5`                             | recall 一次返回的历史轨迹条数上限                                  |
| `MEMORY_RECALL_STRATEGY`             | `info_theoretic`                | `recent`（最近 N 条）/ `similarity`（字符 bigram Jaccard）/ `info_theoretic`（信息论打分，CJK 友好，默认） |
| `RECOVERY_ENABLED`                   | `true`                          | 卡住时回到安全点重新决策（错误恢复 Level 4）                       |
| `RECOVERY_STUCK_THRESHOLD`           | `2`                             | 连续多少次屏幕无变化判定为卡住并提示 restore                       |
| `PLANNING_ENABLED`                   | `true`                          | 分层规划（Manager/Worker）总开关；`false` 回退到扁平单智能体循环 |
| `PLANNING_MODEL`                     | —                                | 规划用模型，空则用`LLM_MODEL`                                    |
| `PLANNING_MAX_SUBTASKS`              | `20`                            | 子任务循环硬上限                                                   |
| `PLANNING_MAX_FAILURES`              | `3`                             | 连续子任务失败次数上限，达到则中止                                 |
| `PLANNING_REPLAN`                    | `true`                          | 每个子任务后重规划（PHP）；`false` 为一次性规划                  |
| `PLANNING_BON_ENABLED`               | `false`                         | 计划级 Behavior Best-of-N（仅首次规划，默认关）                    |
| `PLANNING_BON_N`                     | `3`                             | 采样的候选计划数                                                   |
| `PLANNING_BON_TEMPERATURE`           | `0.7`                           | 候选多样性采样温度                                                 |
| `PLANNING_JUDGE_MODEL`               | —                                | 评审模型，空则回退`PLANNING_MODEL` → `LLM_MODEL`              |
| `REFLECTION_ENABLED`                 | `true`                          | 每次任务结束后自动调用 LLM 生成反思与标签                          |
| `REFLECTION_MODEL`                   | —                                | 反思专用模型，空则用`LLM_MODEL`                                  |
| `EXPERIENCE_AUTO_EXTRACT`            | `true`                          | 自动从成功轨迹簇中提取可复用`ExperienceSkill`                    |
| `EXPERIENCE_SKILL_EXTRACT_THRESHOLD` | `3`                             | 触发技能提取的同类成功轨迹数量阈值                                 |
| `EXPERIENCE_STORE_PATH`              | `memory/experience_skills.json` | 可复用技能库路径                                                   |
| `ANTI_PATTERNS_PATH`                 | `memory/anti_patterns.json`     | 避坑模式库路径                                                     |
| `GROUNDING_ENABLED`                  | `true`                          | 启用 Mixture-of-Grounding 路由（关闭则回退到 resolve()）           |
| `GROUNDING_CONFIDENCE_THRESHOLD`     | `0.6`                           | 路由短路阈值：高于此置信度即采用，不再升级到视觉                   |
| `GROUNDING_ESCALATE_TO_VISION`       | `true`                          | 启发式全部低于阈值时升级到 Vision LLM 专家                         |
| `CODE_SANDBOX_MODE`                  | `restricted`                    | 代码沙箱模式：`restricted` / `confirm_each` / `unrestricted` |
| `CODE_WORKING_DIR`                   | `.`                             | 代码执行的工作目录                                                 |
| `CODE_EXEC_TIMEOUT`                  | `30`                            | 代码执行超时（秒）                                                 |
| `SKILL_ENABLED`                      | `true`                          | 是否启用 Skill 系统                                                |
| `SKILL_PATHS`                        | —                                | 额外的 Skill 搜索路径（逗号分隔）                                  |
| `SKILL_DEFAULT_TIMEOUT`              | `600`                           | Skill 默认超时（秒）                                               |
| `MCP_PLAYWRIGHT_ENABLED`             | `true`                          | 内置 Playwright MCP server                                         |
| `MCP_UIA_ENABLED`                    | `true`                          | 内置 UIA MCP server（仅 Windows）                                  |
| `MCP_HOST_ENABLED`                   | `false`                         | 对外暴露 Agent-Controller 为 MCP host                              |
| `MCP_CONTEXT7_ENABLED`               | `true`                          | 内置 Context7 MCP（库文档检索，公共 REST API，无 key 可用）        |
| `MCP_DUCKDUCKGO_ENABLED`             | `true`                          | 内置 DuckDuckGo 搜索 MCP（自写 Python server，基于 `ddgs`，免 key） |
| `MCP_FIRECRAWL_ENABLED`              | `false`                         | 内置 Firecrawl MCP（外部 npx，需 `FIRECRAWL_API_KEY` 或自托管 URL） |
| `MCP_OPEN_WEBSEARCH_ENABLED`         | `false`                         | 内置 Open-WebSearch MCP（外部 npx，免 key 多引擎，需 Node/npx）    |
| `SERVICES_PERCEPTION_OCR_ENABLED`    | `false`                         | OCR 服务化总开关；开启后走独立 venv/MCP/HTTP，服务不可达时自动回退本地 OCR |
| `SERVICES_PERCEPTION_OCR_MODE`       | `mcp`                           | `mcp`（本地 stdio 子进程）或 `http`（远程端点）                    |
| `SERVICES_PERCEPTION_OCR_URL`        | —                                | `http` 模式必填，如 `http://localhost:8001`                       |
| `SERVICES_PERCEPTION_OCR_PYTHON`     | —                                | 服务 venv 的 Python 路径；留空自动查找 `services/env-perception_ocr` |
| `SERVICES_PERCEPTION_OCR_TIMEOUT`    | `120`                           | 服务调用超时（秒）                                                 |
| `VISION_SERVE_BIN`                   | —                                | llama-server 二进制路径（用于 `vision_serve` skill）              |
| `VISION_LOOK_MODEL_PATH`             | —                                | look 后端 Kimi-VL 模型路径                                        |
| `VISION_GROUNDING_MODEL_PATH`        | —                                | grounding 后端 UI-TARS 模型路径                                   |
| `PERCEPTION_UIA_FULL_TREE`           | `false`                         | 注入完整 UIA 可交互树（纯 UIA 快速感知开关）                       |
| `PERCEPTION_UIA_SCROLLABLE`          | `true`                          | 注入可滚动区域 + 当前滚动位置                                      |
| `PERCEPTION_UIA_MAX_ITEMS`           | `0`                             | list/tree items 注入上限（0=不注入）                               |
| `INPUT_TOOLS_ENABLED`                | `true`                          | Move/Shortcut/Wait/WaitFor/Multi* 输入工具组                       |
| `WINDOW_TOOLS_ENABLED`               | `true`                          | App（启动/切换/缩放/列窗）+ Process（列举/终止）工具组             |
| `SYSTEM_TOOLS_ENABLED`               | `true`                          | Clipboard/Notification/Registry 工具组                             |
| `FILESYSTEM_TOOL_ENABLED`            | `true`                          | FileSystem 扩展（copy/move/delete/search/info）                    |
| `SCRAPE_TOOL_ENABLED`                | `true`                          | Scrape 网页抓取（私网阻断）                                        |
| `POWERSHELL_TOOL_ENABLED`            | `false`                         | 全开放 PowerShell（默认关；开启后逐次确认）                        |
| `DANGEROUS_TOOLS_CONFIRM`            | `true`                          | 危险工具逐次确认；`false`=信任环境全放行                         |

## 测试

```bash
pytest -q
```

## OmniParser 权重（可选，仅 `DETECTOR_BACKEND=omniparser`）

OpenCV 检测器零模型依赖、开箱即用；需要更高精度时切换到 OmniParser，需准备本地权重，放在 `weights/` 下（已加入 `.gitignore`，不入库）。最终目录结构：

```
weights/
├── icon_detect/                  # YOLOv8 检测（必需）
│   ├── model.pt
│   ├── model.yaml
│   └── train_args.yaml
└── icon_caption_florence/        # Florence-2 描述（仅开启 caption 时需要）
    ├── model.safetensors         # OmniParser 微调权重
    ├── config.json               # auto_map 需去掉 microsoft/Florence-2-base-ft-- 前缀
    ├── configuration_florence2.py / modeling_florence2.py / processing_florence2.py
    ├── preprocessor_config.json / tokenizer.json / tokenizer_config.json / vocab.json
    └── generation_config.json
```

下载脚本默认从 GitHub Release 拉取预打包的权重 zip（快、无 HF 限流、国内可达），并自动修正 caption 的 `auto_map` 为本地引用：

```bash
python scripts/download_omniparser_weights.py            # 仅检测，拉 ~36MB
python scripts/download_omniparser_weights.py --caption  # 检测 + Florence-2，额外 ~900MB

# 默认仓库 LiaoZiqi-GZFLS/omniparser-weights@v2.0；自建可覆盖：
#   --release-base https://github.com/<owner>/<repo>/releases/download/<tag>
#   或设环境变量 OMNIPARSER_RELEASE_BASE
```

也可回退到 Hugging Face 源（仅检测权重完整，caption 需另行补全代码文件）：

```bash
python scripts/download_omniparser_weights.py --source hf
# 国内加速：先 set HF_ENDPOINT=https://hf-mirror.com
```

打包/发布权重（维护者用）：`python scripts/package_weights.py` 生成 `dist/*.zip`，再 `gh release upload` 到权重仓。

### 启用 caption（Florence-2）

Florence-2 的 remote 代码与 `transformers >= 4.50` 不兼容（KV-cache 格式变更），需**独立 venv** 固定 `transformers==4.49.0`，避免污染全局环境（验证于 Python 3.13 + CUDA）：

```bash
python -m venv .venv --system-site-packages
.venv/Scripts/python -m pip install -r requirements-caption.txt   # transformers==4.49.0 + timm + einops

# .env 中开启
#   DETECTOR_BACKEND=omniparser
#   OMNIPARSER_ENABLE_CAPTION=true
HF_HUB_OFFLINE=1 .venv/Scripts/python -m agent_controller.cli "你的任务"
```

权重就位后可跑集成测试验证真实推理：`pytest -m integration -q`。

## 内置 MCP server 与外围服务

Agent-Controller 内置多个 MCP server，作为普通 Skill 暴露给 LLM，通过 `skill(name="<server>", args={...})` 调用：

| Server         | 能力                                              | 默认  | 依赖 / 门控                                          |
| -------------- | ------------------------------------------------- | ----- | ---------------------------------------------------- |
| `playwright`   | 浏览器自动化（Chromium/Firefox/WebKit）           | 开    | `MCP_PLAYWRIGHT_ENABLED`                             |
| `uia`          | Windows 原生应用无障碍树自动化                     | 开    | `MCP_UIA_ENABLED`（仅 Windows）                     |
| `context7`     | 库 / 框架文档检索                                 | 开    | `MCP_CONTEXT7_ENABLED`（公共 API，可选 key 提额度）  |
| `duckduckgo`   | 免 key 网页搜索 + 取正文                           | 开    | `MCP_DUCKDUCKGO_ENABLED`（`ddgs` 库）               |
| `open_websearch` | 免 key 多引擎搜索（bing/baidu/brave… 大陆兜底）  | 关    | `MCP_OPEN_WEBSEARCH_ENABLED`（需 Node/npx）         |
| `firecrawl`    | 网页抓取 / 搜索 / 抽取 / 爬取                      | 关    | `MCP_FIRECRAWL_ENABLED` + `FIRECRAWL_API_KEY`/URL   |
| `perception_ocr` | 独立 OCR 服务（PaddleOCR/EasyOCR/Tesseract）     | 关    | `SERVICES_PERCEPTION_OCR_ENABLED` + 可选 `ocr-cpu`/`ocr-gpu` extras |

### 服务化 OCR（perception_ocr，可选）

把重型 OCR 依赖放到独立 venv / 进程 / 远程节点，主进程不可达时自动回退本地 OCR：

```bash
# 1. 创建独立 venv（首次）
python scripts/bootstrap_service_envs.py --service perception_ocr

# 2. 在 .env 中开启 MCP 模式
SERVICES_PERCEPTION_OCR_ENABLED=true
SERVICES_PERCEPTION_OCR_MODE=mcp
# SERVICES_PERCEPTION_OCR_PYTHON=services/env-perception_ocr/Scripts/python.exe  # 可选

# 或直接启动 MCP 子进程测试
python -m agent_controller.services.perception_ocr.mcp_server

# 远程 HTTP 模式
SERVICES_PERCEPTION_OCR_ENABLED=true
SERVICES_PERCEPTION_OCR_MODE=http
SERVICES_PERCEPTION_OCR_URL=http://gpu-workstation:8001
```

HTTP 模式启动：

```bash
python -m uvicorn agent_controller.services.perception_ocr.http_server:app --port 8001
```

## Web 搜索与联网

Agent 可通过多个 Skill 联网。按「是否可达 / 是否需要 key 或运行时」选择，LLM 会自行挑选，也可在任务里指定：

- **`duckduckgo`**（默认开，免 key）——首选。`duckduckgo_search`（查询→标题/URL/摘要）、`duckduckgo_fetch_content`（URL→正文）。基于 `ddgs` 库，无需任何配置。
- **`open_websearch`**（默认关，免 key，多引擎）——DuckDuckGo 被墙（如中国大陆）时的兜底。覆盖 bing/baidu/brave/exa/duckduckgo/csdn/juejin/startpage/sogou。需要 Node/npx 运行时，`.env` 里置 `MCP_OPEN_WEBSEARCH_ENABLED=true` 后经 `npx -y open-websearch@latest` 启动。工具：`search`、`fetchWebContent`、`fetchGithubReadme`、`fetchCsdnArticle`、`fetchJuejinArticle`、`fetchLinuxDoArticle`。
- **`open_websearch_setup`**（常驻，无需 MCP）——当 `open_websearch` 报告不可用时调用它，会返回体检结果（Node/npx 是否就绪）+ `.env` 配置 + 代理设置指引。
- **`firecrawl`**（默认关，需 key）——高质量抓取/搜索/抽取/爬取。需 `FIRECRAWL_API_KEY`（云端）或 `FIRECRAWL_API_URL`（自托管），二者皆空则不启动。
- **`ScrapeTool`**（零依赖兜底）——已知单个 URL 时的轻量抓取，私网地址被阻断。

> 首次启用 `open_websearch` / `firecrawl` 时，`npx` 会先下载对应包（冷启动较慢，属正常）；下载缓存后启动降到数秒内。

Agent-Controller 也可反过来作为 MCP server 被 Claude Desktop 调用：

```json
{
  "mcpServers": {
    "agent-controller": {
      "command": "python",
      "args": ["-m", "agent_controller.mcp.host"]
    }
  }
}
```

## 代码与 Skill 能力

Agent 内置代码执行与 Skill 调用能力，LLM 可在任务中直接运行 Python/Shell 脚本、读写文件、执行测试，或调用预置 Skill：

```bash
python -m agent_controller.cli "读取当前目录的 README.md，统计行数并输出"
python -m agent_controller.cli "运行 pytest tests/test_memory_store.py -v"
```

安全模式通过 `CODE_SANDBOX_MODE` 控制：

- `restricted`（默认）：仅允许白名单内模块，禁止网络与文件系统越界访问
- `confirm_each`：每次执行前需用户确认
- `unrestricted`：完全开放（仅限可信环境）

Skill 系统支持从 `.claude/skills/agent_controller/` 加载外部 Skill 入口，也可通过 `SKILL_PATHS` 指定额外搜索路径。

- 当前仅在 Windows 上验证；纯视觉方案设计上跨平台，后续可扩展 macOS/Linux。
- 首次运行 OCR 会自动下载模型。
- 默认 OpenCV 启发式检测器可在真实界面上工作；需要更高精度时切换 `DETECTOR_BACKEND=omniparser`（需配置本地模型，见上）。
- `launch_app` 启动需要管理员权限的应用时可能受限。

## 路线图

- [X] 接入真实 UI 元素检测模型（OpenCV 启发式已落地；OmniParser 骨架就绪，待接入推理）
- [X] DPI / 缩放坐标换算
- [X] 感知去重与确定性元素 ID
- [X] OmniParser 真实推理映射
- [X] 操作前后截图对比接入工具层（动作后向 LLM 报告是否生效，只报告不自动重试）
- [X] 动作记忆层 v1（记录成功路径 + recall 工具顾问式召回；重放就绪，待下期）
- [X] 动作记忆层 v2（语义召回：按任务相似度排序历史路径）
- [X] 动作记忆层 v2（语义召回：按任务相似度排序历史路径）
- [X] checkpoint 与状态恢复 v1（错误恢复 Level 4：安全点+重做阶段，顾问式）
- [X] 代码能力与内置 Skill 系统（Python/Shell、文件、测试、skill 调用）
- [X] Playwright/UIA MCP 内置 skill 与对外 MCP host
- [X] 感知服务化 Phase 1：OCR 服务独立 venv/MCP/HTTP，服务诊断与状态工具
- [ ] 跨平台执行层（macOS / Linux）
- [ ] 感知服务化 Phase 2：检测 / Caption / Vision 服务化

## 打包与分发

项目支持在 **Windows** 上生成自包含的可迁移包（目标机无需 `pip install`）。构建需要本机已安装 `conda` 与 `conda-pack`，并联网下载便携 Node.js 和模型权重。

```bash
# CPU 包：默认包含 easyocr + Florence-2 caption 权重，不包含 OmniParser 检测权重
python scripts/build_bundle.py --profile cpu --output dist

# CPU 最小包：同时跳过 caption 权重（如果不需要图标描述）
python scripts/build_bundle.py --profile cpu --output dist --no-caption

# GPU 全量包（含本地视觉模型 llama-server + Kimi-VL/UI-TARS）
# 需要以下 5 个环境变量全部指向实际文件，否则改用 --skip-vision
set VISION_GROUNDING_GGUF=path\to\ui-tars-q4.gguf
set VISION_GROUNDING_MMPROJ=path\to\ui-tars-mmproj.gguf
set VISION_LOOK_GGUF=path\to\kimi-vl-q4.gguf
set VISION_LOOK_MMPROJ=path\to\kimi-vl-mmproj.gguf
set LLAMA_SERVER_BIN=path\to\llama-server.exe
python scripts/build_bundle.py --profile gpu --output dist

# GPU 包但跳过本地视觉模型（仍然包含 OmniParser 检测/描述权重）
python scripts/build_bundle.py --profile gpu --output dist --skip-vision
```

产物：

- `dist/agent-controller-cpu-win64.zip`
- `dist/agent-controller-gpu-win64.zip`

目标机使用：

1. 解压 zip 到任意目录（路径不要含中文或空格）。
2. 双击包内的 `agent-controller.cmd`，首次会自动 `conda-unpack` 并复制 `.env.example -> .env`，然后退出提示你编辑配置。
3. 编辑 `.env` 填入 `LLM_API_KEY`；GPU 全量包默认已把视觉服务指向 `localhost:8000`（UI-TARS grounding）和 `:8001`（Kimi-VL look）。
4. 再次双击 `agent-controller.cmd` 即可运行；GPU 全量包如需本地视觉服务，先运行 `start-vision.cmd`。
5. 命令行（在 cmd 中）：`agent-controller "打开计算器，计算 1+1"` 或 `agent-controller chat`。

> 注意：
> - `.env` 不会被打进包；随包只有 `.env.example`，避免泄漏密钥。
> - `--caption` / `--no-caption` 控制是否下载 Florence-2 图标描述权重（默认下载）。
> - `--skip-vision` 仅对 GPU 有意义；跳过本地视觉模型后 `start-vision.cmd` 无效。
