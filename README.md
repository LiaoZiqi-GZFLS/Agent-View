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

1. 安装依赖

```bash
pip install -r requirements.txt
# 或安装为可编辑包
pip install -e .
```

2. 配置环境变量

```bash
cp .env.example .env
# 编辑 .env，填入 LLM_MODEL、LLM_API_KEY（通过 litellm 调用，支持 DeepSeek/Qwen/OpenAI/Claude 等）
```

3. 运行示例

```bash
python examples/calculator_example.py
# 或直接用 CLI
python -m agent_controller.cli "打开计算器，计算 1 + 1"

# 交互模式（REPL，进程常驻，同一会话内连续对话记忆）
python -m agent_controller.cli chat          # 或不带参数直接 python -m agent_controller.cli
python -m agent_controller.cli chat --fresh  # 每轮重置上下文，不跨轮保留对话记忆
# REPL 内：exit/quit 退出（空提示符下连按两次 Ctrl-C 亦可），:reset 清空会话记忆，:context/:compact 查看/压缩
# 任务执行时每步打印 Step N · 动作摘要；执行中按 Ctrl-C 在下一步边界暂停（Esc 继续 / a / Enter 中止回到提示符 / 再按 Ctrl-C 退出）
```

## 技术栈

- **Agent 框架**：[smolagents](https://github.com/huggingface/smolagents)（CodeAgent 模式）
- **LLM 统一调用**：[litellm](https://docs.litellm.ai/)（参考 AIRI / xsai 的统一 provider 思路）
- **截图**：mss + Pillow
- **OCR**：PaddleOCR（默认，中文优，PaddleOCR 3.x API）/ EasyOCR（可选，通过 `OCR_BACKEND` 切换）
- **多模态兜底**：通过 `VISION_MODEL` 配置的 `look` 工具，markup 不够用时由 LLM 主动调用，可描述图像或定位元素坐标

**本地视觉增强（可选）：**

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
- **元素检测**：OpenCV 启发式（默认，零模型依赖）/ OmniParser（可选，需本地模型）/ mock；通过 `DETECTOR_BACKEND` 切换
- **执行**：pyautogui + pyperclip（点击前按显示器 DPI 做物理→逻辑坐标换算）

## 配置项

`.env` 支持的关键变量（见 `.env.example`）：

| 变量                                   | 默认                              | 说明                                                               |
| -------------------------------------- | --------------------------------- | ------------------------------------------------------------------ |
| `LLM_MODEL`                          | `deepseek/deepseek-chat`        | litellm 模型 ID                                                    |
| `LLM_API_KEY`                        | —                                | LLM API Key                                                        |
| `LLM_BASE_URL`                       | —                                | 可选自定义 base url                                                |
| `OCR_BACKEND`                        | `paddleocr`                     | `paddleocr` 或 `easyocr`                                       |
| `DETECTOR_BACKEND`                   | `opencv`                        | `opencv` / `omniparser` / `mock`                             |
| `VERIFY_ACTIONS`                     | `true`                          | 动作后截图对比，向 LLM 报告是否生效                                |
| `MEMORY_ENABLED`                     | `true`                          | 记录成功任务路径，相似任务时供 LLM 参考                            |
| `MEMORY_PATH`                        | `memory/trajectories.json`      | 记忆库 JSON 路径                                                   |
| `MEMORY_RECALL_LIMIT`                | `5`                             | recall 一次返回的历史轨迹条数上限                                  |
| `MEMORY_RECALL_STRATEGY`             | `similarity`                    | `recent`（最近 N 条）/ `similarity`（按任务相似度排序）        |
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

Agent-Controller 内置两个 MCP server：

- `playwright`：浏览器自动化（Chromium/Firefox/WebKit）。
- `uia`：Windows 原生应用无障碍树自动化。

Agent 通过 `skill(name="playwright", args={...})` / `skill(name="uia", args={...})` 调用。

同时，Agent-Controller 也可作为 MCP server 被 Claude Desktop 调用：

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
- [X] checkpoint 与状态恢复 v1（错误恢复 Level 4：安全点+重做阶段，顾问式）
- [X] 代码能力与内置 Skill 系统（Python/Shell、文件、测试、skill 调用）
- [X] Playwright/UIA MCP 内置 skill 与对外 MCP host
- [ ] 跨平台执行层（macOS / Linux）
