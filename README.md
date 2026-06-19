# Agent Controller

通用 AI 桌面操控 SDK。通过 OCR + 视觉元素检测把屏幕画面转换成**文本大模型能直接理解并操作**的结构化表示，从而仅用文字大模型完成大部分桌面操作，仅在需要理解图片内容时才使用多模态大模型。

> 不是浏览器插件，而是面向任意桌面应用的通用图像操作能力。

## 架构

四层分层 SDK，每层边界清晰、可独立替换：

| 层 | 模块 | 职责 |
|----|------|------|
| 感知层 | `perception/` | 截图（mss）、UI 元素检测、OCR、窗口信息 |
| 表示层 | `representation/` | 元素 ID 注册、生成文本标记、解析 LLM 引用 |
| 执行层 | `action/` | 鼠标、键盘、剪贴板、启动应用、重试 |
| Agent 层 | `agent/` + `cli.py` | smolagents CodeAgent 工具封装与编排 |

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
```

## 技术栈

- **Agent 框架**：[smolagents](https://github.com/huggingface/smolagents)（CodeAgent 模式）
- **LLM 统一调用**：[litellm](https://docs.litellm.ai/)（参考 AIRI / xsai 的统一 provider 思路）
- **截图**：mss + Pillow
- **OCR**：EasyOCR（默认，中英文）/ PaddleOCR（可选，通过 `OCR_BACKEND` 切换）
- **元素检测**：OpenCV 启发式（默认，零模型依赖）/ OmniParser（可选，需本地模型）/ mock；通过 `DETECTOR_BACKEND` 切换
- **执行**：pyautogui + pyperclip（点击前按显示器 DPI 做物理→逻辑坐标换算）

## 配置项

`.env` 支持的关键变量（见 `.env.example`）：

| 变量 | 默认 | 说明 |
|------|------|------|
| `LLM_MODEL` | `deepseek/deepseek-chat` | litellm 模型 ID |
| `LLM_API_KEY` | — | LLM API Key |
| `LLM_BASE_URL` | — | 可选自定义 base url |
| `OCR_BACKEND` | `easyocr` | `easyocr` 或 `paddleocr` |
| `DETECTOR_BACKEND` | `opencv` | `opencv` / `omniparser` / `mock` |

## 测试

```bash
pytest -q
```

## 注意事项

- 当前仅在 Windows 上验证；纯视觉方案设计上跨平台，后续可扩展 macOS/Linux。
- 首次运行 OCR 会自动下载模型。
- 默认 OpenCV 启发式检测器可在真实界面上工作；需要更高精度时切换 `DETECTOR_BACKEND=omniparser`（需配置本地模型）。
- `launch_app` 启动需要管理员权限的应用时可能受限。

## 路线图

- [x] 接入真实 UI 元素检测模型（OpenCV 启发式已落地；OmniParser 骨架就绪，待接入推理）
- [x] DPI / 缩放坐标换算
- [x] 感知去重与确定性元素 ID
- [ ] OmniParser 真实推理映射
- [ ] 操作前后截图对比接入工具层（比较工具已实现）
- [ ] 动作记忆层（记录成功路径，相似任务复用）
- [ ] checkpoint 与状态恢复（错误恢复 Level 4）
- [ ] 跨平台执行层（macOS / Linux）
