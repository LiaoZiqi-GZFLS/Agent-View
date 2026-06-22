# Agent Controller — 通用 AI 桌面操控 SDK 设计文档

> **主题**：通用 AI 桌面操控能力特化框架  
> **日期**：2026-06-18  
> **版本**：v1.0  
> **状态**：设计已确认，待进入实现阶段

---

## 1. 项目定位与目标

### 1.1 核心目标

构建一个**通用的 AI 桌面操控 SDK**，不是基于浏览器插件的特化方案。通过 OCR + YOLO + OpenCV 预处理电脑桌面图像，将屏幕画面转换为**文本大模型能够直接理解并操作的版本**，从而：

- **大部分操作由文本大模型完成**，仅在需要对图片内容进行深度理解时才调用多模态大模型。
- 上层套一个基于开源 Agent 框架的最小 CLI Agent，作为示例和验证。

### 1.2 与现有项目的关系

原有 Agent-Controller 项目针对三个特定平台（知乎网页、WPS 客户端、微信客户端）做了技术预研和基线测试，技术选型偏向 `uiautomation + pyautogui`。

本次设计升级为**通用视觉驱动方案**：

- 不依赖平台控件树，优先通过计算机视觉理解屏幕。
- 原有平台任务（知乎/WPS/微信）可作为 SDK 上层的第一批验证场景，而非底层耦合。

### 1.3 设计原则

1. **纯视觉优先**：第一版不依赖 Windows UIA 等控件树，统一通过图像感知。
2. **分层清晰**：感知 / 表示 / 执行 / Agent 四层边界明确，每层可独立替换。
3. **文本 LLM 优先**：屏幕表示为结构化文本，降低 Token 成本和多模态依赖。
4. **渐进增强**：先跑通 MVP，再逐步加入记忆、checkpoint、自训练 YOLO。

---

## 2. 架构设计

### 2.1 总体架构

```
┌─────────────────────────────────────────────────────────────┐
│                     User / CLI / API                        │
└─────────────────────────────────────────────────────────────┘
                              │
                              ▼
┌─────────────────────────────────────────────────────────────┐
│  Agent Layer (smolagents)                                   │
│  ┌───────────────────────────────────────────────────────┐  │
│  │ CodeAgent                                             │  │
│  │  • screenshot()   → 返回标记化屏幕                     │  │
│  │  • click(id)      → 点击元素                           │  │
│  │  • type(id, text) → 输入文本                           │  │
│  │  • press(key)     → 按键                               │  │
│  │  • launch_app()   → 启动应用                           │  │
│  └───────────────────────────────────────────────────────┘  │
└─────────────────────────────────────────────────────────────┘
                              │
        ┌─────────────────────┼─────────────────────┐
        │                     │                     │
        ▼                     ▼                     ▼
┌───────────────┐   ┌─────────────────┐   ┌─────────────────┐
│  Perception   │   │ Representation  │   │    Action       │
│   Layer       │   │    Layer        │   │    Layer        │
│               │   │                 │   │                 │
│ • Screenshot  │   │ • Element       │   │ • Mouse         │
│ • OmniParser  │──▶│   Formatter     │──▶│ • Keyboard      │
│ • OCR         │   │ • Text Markup   │   │ • Clipboard     │
│ • Window Info │   │ • ID Registry   │   │ • App Launcher  │
└───────────────┘   └─────────────────┘   └─────────────────┘
        │                                           │
        └─────────────────────┬─────────────────────┘
                              │
                              ▼
                    ┌─────────────────┐
                    │  Windows/macOS  │
                    │   Desktop UI    │
                    └─────────────────┘
```

### 2.2 各层职责

| 层级 | 模块 | 职责 | 可替换性 |
|------|------|------|----------|
| **Agent 层** | `agent/` | 任务规划、推理、调用 tools | smolagents → 其他框架 |
| **表示层** | `representation/` | 把感知结果转成 LLM 可读的文本标记 | 文本/JSON/坐标格式可换 |
| **感知层** | `perception/` | 截图、元素检测、OCR、窗口信息 | OmniParser → 自训练 YOLO |
| **执行层** | `action/` | 鼠标、键盘、剪贴板、启动应用 | pyautogui → pydirectinput / 平台原生 |

---

## 3. 核心设计决策

### 3.1 产品定位

- **选择**：SDK 能力层 + 最小 CLI Agent 示例
- **原因**：既要保证通用图像操作能力可复用，又要有一个可运行的端到端示例验证效果。

### 3.2 目标平台

- **选择**：纯视觉优先，Windows 先落地，架构按跨平台设计
- **原因**：现有环境和目标应用（WPS/微信）都在 Windows；纯视觉方案天然跨平台，后续替换平台实现成本低。

### 3.3 视觉模型

- **选择**：现成预训练模型 + OCR 兜底 + 后续可自训练 YOLO
- **候选模型**：OmniParser / ShowUI / Qwen2.5-VL
- **OCR**：PaddleOCR（中文优）/ EasyOCR（安装简单）
- **原因**：第一版无需训练即可落地；后续根据中文软件识别效果决定是否微调 YOLO。

### 3.4 屏幕表示形式

- **选择**：文本标记语言
- **格式示例**：

```text
[btn_5] button "发布" at (120,300,60,28)
[input_2] input "搜索知乎内容" at (520,80,240,28)
[txt_1] text "推荐" at (100,150)
```

- **原因**：纯文本 LLM 直接理解，Token 可控，便于压缩和过滤，执行层容易映射回真实坐标。

### 3.5 Agent 框架

- **选择**：smolagents
- **原因**：代码极简，Tool 定义直接，CodeAgent 模式可让 LLM 一次性输出多步 Python 代码，减少 API 调用次数。

### 3.6 原子操作空间

第一版实现：

- **基础交互**：点击（左/右/双击）、悬停、拖拽、滚动
- **键盘输入**：文本输入、单键、组合键
- **屏幕感知**：截图并返回标记化表示、获取屏幕尺寸、当前窗口
- **系统级操作**：启动应用、等待、剪贴板读写、执行 shell 命令

第二阶段加入：

- **记忆与元认知**：remember / recall / think

### 3.7 元素引用方式

- **选择**：混合引用，以元素 ID 为主，文本和坐标兜底
- **原因**：ID 稳定精确，文本自然易懂，坐标可处理检测失败场景。

---

## 4. 数据流

### 4.1 完整任务流程

以「在知乎写文章并发布」为例：

```
1. User: "打开知乎，写一篇文章标题为'AI 桌面操控'，然后发布"
        │
        ▼
2. Agent Layer (smolagents CodeAgent)
   Prompt: "你是桌面操控助手... 当前可用工具: screenshot, click, type, press, launch_app"
        │
        ▼
3. LLM 输出 Python 代码:
   launch_app("Chrome")
   screenshot()  # 观察
   click("btn_5")  # 点击知乎标签
   ...
        │
        ▼
4. screenshot() tool 被调用
   ├── Perception Layer 截图 (PIL Image)
   ├── OmniParser 检测元素 → [button, input, text, icon]
   ├── OCR 识别文字 → [(x,y,w,h,"知乎"), ...]
   └── Window Info 获取窗口标题/尺寸
        │
        ▼
5. Representation Layer 合并结果
   [btn_5] button "知乎" at (345, 82, 45, 24)
   [input_2] input "搜索知乎内容" at (520, 80, 240, 28)
   ...
        │
        ▼
6. Agent Layer 把标记文本返回给 LLM
   LLM 看到屏幕后决定下一步动作
        │
        ▼
7. click("btn_5") tool 被调用
   ├── Representation Layer 解析 ID → 坐标 (367, 94)
   └── Action Layer 调用 pyautogui.click(367, 94)
        │
        ▼
8. 循环 3-7，直到任务完成或出错
```

### 4.2 关键数据格式

**感知层输出：**

```json
{
  "type": "button",
  "bbox": [120, 300, 60, 28],
  "confidence": 0.94,
  "text": "发布"
}
```

**表示层输出：**

```text
[btn_5] button "发布" at (120,300,60,28)
[input_2] input "搜索知乎内容" at (520,80,240,28)
```

**Agent 动作输出（CodeAgent 风格）：**

```python
click("btn_5")
type("input_2", "AI 桌面操控")
press("enter")
```

---

## 5. 核心模块接口

### 5.1 感知层

```python
from dataclasses import dataclass
from typing import List, Tuple, Optional
from PIL import Image

@dataclass
class UIElement:
    type: str                       # button, input, text, icon, image, checkbox...
    bbox: Tuple[int, int, int, int] # x, y, width, height
    confidence: float
    text: Optional[str] = None

@dataclass
class WindowInfo:
    title: str
    rect: Tuple[int, int, int, int]
    is_active: bool

class ScreenPerception:
    def capture(self) -> Image.Image: ...
    def detect_elements(self, image: Image.Image) -> List[UIElement]: ...
    def recognize_text(self, image: Image.Image) -> List[UIElement]: ...
    def get_active_window(self) -> WindowInfo: ...
```

### 5.2 表示层

```python
from typing import List, Optional

class MarkedElement:
    def __init__(self, element_id: str, element: UIElement):
        self.element_id = element_id
        self.element = element

class ElementRegistry:
    def assign_ids(self, elements: List[UIElement]) -> List[MarkedElement]: ...
    def get_by_id(self, element_id: str) -> Optional[MarkedElement]: ...
    def get_by_text(self, text: str) -> List[MarkedElement]: ...

class ScreenRepresentation:
    def __init__(self, elements: List[UIElement]):
        self.registry = ElementRegistry()
        self.marked = self.registry.assign_ids(elements)

    def to_markup(self, include_coords: bool = True) -> str: ...
    def resolve(self, ref: str) -> Optional[MarkedElement]: ...
```

### 5.3 执行层

```python
from typing import Tuple, List

class ActionExecutor:
    def click(self, x: int, y: int, button: str = "left", clicks: int = 1) -> None: ...
    def move_to(self, x: int, y: int) -> None: ...
    def drag(self, start: Tuple[int, int], end: Tuple[int, int]) -> None: ...
    def scroll(self, x: int, y: int, clicks: int) -> None: ...
    def type_text(self, text: str, interval: float = 0.01) -> None: ...
    def press_key(self, key: str) -> None: ...
    def hotkey(self, keys: List[str]) -> None: ...
    def launch_app(self, name_or_path: str) -> None: ...
    def get_clipboard(self) -> str: ...
    def set_clipboard(self, text: str) -> None: ...
    def wait(self, seconds: float) -> None: ...
```

### 5.4 Agent 工具层

```python
from smolagents import Tool

class ScreenshotTool(Tool):
    name = "screenshot"
    description = "截取当前屏幕并返回标记化元素列表"
    inputs = {}
    output_type = "string"

    def forward(self) -> str: ...

class ClickTool(Tool):
    name = "click"
    description = "点击屏幕上的元素，target 可以是元素 ID、文本或坐标"
    inputs = {"target": {"type": "string", "description": "元素 ID、文本或 x,y 坐标"}}
    output_type = "string"

    def forward(self, target: str) -> str: ...

class TypeTool(Tool):
    name = "type"
    description = "在指定输入框中输入文本"
    inputs = {
        "target": {"type": "string", "description": "元素 ID、文本或坐标"},
        "text": {"type": "string", "description": "要输入的文本"}
    }
    output_type = "string"

    def forward(self, target: str, text: str) -> str: ...

class PressTool(Tool):
    name = "press"
    description = "按下键盘按键或组合键，如 'enter', 'ctrl+s'"
    inputs = {"key": {"type": "string"}}
    output_type = "string"

    def forward(self, key: str) -> str: ...

class LaunchAppTool(Tool):
    name = "launch_app"
    description = "启动指定应用程序"
    inputs = {"app_name": {"type": "string"}}
    output_type = "string"

    def forward(self, app_name: str) -> str: ...
```

---

## 6. 错误处理与重试策略

### 6.1 常见失败类型

| 失败类型 | 检测方式 | 恢复策略 |
|----------|----------|----------|
| 元素未找到 | ID/text/coordinate 都解析失败 | 重试截图 → 文本匹配 → 坐标兜底 → 报错 |
| 点击未生效 | 点击后屏幕未变化 | 等待后重试；检查弹窗遮挡；尝试坐标微调 |
| 弹窗遮挡 | 检测到 dialog / alert / 异常按钮 | 关闭弹窗或处理，回到 checkpoint 重试 |
| 应用未启动 | 找不到窗口/进程 | 尝试启动应用；失败则提示用户 |
| OCR/YOLO 漏检 | 关键元素未出现在标记文本中 | 降级到坐标猜测；提示 LLM 使用坐标 |
| 操作超时 | 单步超过阈值（如 30 秒） | 中断当前步骤，让 LLM 重新决策 |

### 6.2 恢复层级

| 层级 | 策略 | 第一版实现 |
|------|------|------------|
| Level 1 | 重试同一动作（最多 3 次，指数退避） | ✅ |
| Level 2 | 用同一元素的不同引用方式（ID → 文本 → 坐标） | ✅ |
| Level 3 | 重新截图，让 LLM 基于最新状态重新决策 | ✅ |
| Level 4 | 回到最近安全点重新决策并重做该阶段（顾问式，不撤销副作用） | ✅ |
| Level 5 | 终止任务并返回错误信息 | ✅ |

### 6.3 关键设计点

1. **Tool 调用幂等**：`click` 前先 `move_to`，`type` 前先点击聚焦。
2. **操作前后对比截图**：检测操作是否生效。
3. **异常注入 prompt**：发生错误时，把错误信息 + 最新截图一起喂给 LLM。

---

## 7. 技术栈

### 7.1 核心依赖

| 用途 | 库 | 说明 |
|------|-----|------|
| Agent 框架 | `smolagents` | Hugging Face 出品，轻量，CodeAgent 模式 |
| LLM 统一调用 | `litellm` | Python 版 xsai 等价物，支持 100+ provider |
| 截图 | `Pillow`, `mss` | mss 跨平台性能高 |
| 元素检测 | `OmniParser`, `Qwen2.5-VL` | 专用 UI 检测模型 / 多模态 grounding |
| OCR | `PaddleOCR`, `EasyOCR` | 中文识别 / 简单安装 |
| 执行层 | `pyautogui`, `pydirectinput` | 鼠标键盘模拟 |
| 窗口信息 | `pygetwindow`, `pywin32` | 窗口标题、位置、激活状态 |
| 配置 | `pydantic-settings` | 类型安全配置 |
| 日志 | `loguru` | 结构化日志 |

### 7.2 LLM 选型

- **文本 LLM（主）**：DeepSeek-V3 / Qwen-Plus / GPT-4o-mini
- **多模态 LLM（备用）**：GPT-4o / Qwen2.5-VL / Kimi-VL

推荐第一版使用 **DeepSeek-V3** 或 **Qwen-Plus** 通过 litellm 调用，成本低且中文效果好。

---

## 8. 第一版 MVP 范围

### 8.1 必须实现

- [ ] 四层 SDK 骨架和核心接口
- [ ] 屏幕截图 → 元素检测 → OCR → 文本标记化
- [ ] 原子 tools：`screenshot`, `click`, `type`, `press`, `launch_app`
- [ ] 基于 smolagents 的 CLI Agent，能完成简单任务
- [ ] 基础错误处理和重试（Level 1-3）
- [ ] 最小可运行示例（如：打开计算器并计算 1+1）

### 8.2 第二阶段加入

- [x] Action Memory 记忆层 v1（2026-06-21）：成功任务自动记录轨迹，`recall` 工具顾问式召回供 LLM 参考；数据模型重放就绪（`coords`/`outcome`），重放留作下期。由 `MEMORY_ENABLED` 控制。
- [x] checkpoint 与状态恢复 v1（2026-06-22）：安全点+重做阶段语义，checkpoint/restore 工具 + 连续卡住自动建议；仅会话内存，由 RECOVERY_ENABLED 控制。
- [ ] 更复杂的跨应用工作流（知乎/WPS/微信）
- [ ] 自训练 YOLO（如需要）

### 8.3 接入真实检测器前必须处理（来自最终代码评审的遗留项）

第一版用 mock 检测器跑通了骨架。第二阶段（2026-06-19）已落地 OpenCV/OmniParser 双后端检测器，并处理了以下遗留项：

- [x] **感知去重**：`get_screen_representation()` 现用 `deduplicate_elements()` 按 bbox IoU 合并视觉元素与 OCR 文本，带文字者优先保留。
- [x] **元素 ID 稳定性**：`ElementRegistry.assign_ids()` 改为按阅读顺序（y 行带 + x）确定性排序后分配，检测器返回顺序不影响 ID。
- [x] **DPI / 缩放换算**：`CoordinateScaler` 探测物理/逻辑像素比，`ActionExecutor` 所有坐标动作点击前换算。
- [x] **动作重试接线**：截图捕获经 `with_retry` 包裹（`_capture_screen`），处理瞬时 grab 失败。
- [x] **窗口信息纳入表示**：`ScreenRepresentation` 接受 `WindowInfo`，`to_markup()` 输出 `# window:` 头部。
- [x] **截图差异比较工具**：`perception/compare.images_differ` 已实现，已接入工具层做操作后验证。
- [x] **操作前后截图对比接入工具层**（2026-06-20）：`ClickTool`/`TypeTool` 动作后截图对比，把「屏幕已变化/无变化」反馈给 LLM（错误恢复 Level 3，只报告不自动重试，由 `VERIFY_ACTIONS` 控制）。
- [x] **OmniParser 真实推理映射**：已接入 YOLOv8 检测 + 可选 Florence-2 描述（2026-06-20）。权重经 `scripts/download_omniparser_weights.py` 从 GitHub Release（`LiaoZiqi-GZFLS/omniparser-weights`）下载，caption 需独立 venv（`transformers==4.49.0`，见 `requirements-caption.txt`）。

---

## 9. 风险与应对

| 风险 | 影响 | 应对 |
|------|------|------|
| OmniParser 对中文 UI 识别不准 | 元素检测失败率高 | 用 PaddleOCR 补充文本；必要时微调 YOLO |
| LLM 输出错误动作 | 误操作 | 小步验证、操作前后对比、异常注入 prompt |
| pyautogui 被风控/检测 | 部分应用限制自动化 | 控制频率、加入随机延迟、必要时换 pydirectinput |
| DPI/分辨率变化 | 坐标偏移 | 初始化时检测缩放比例，坐标按比例换算 |
| 多模态模型成本高 | 预算超支 | 仅在复杂图片理解时调用，默认走文本 LLM |

---

## 10. 文件结构规划

```
Agent-Controller/
├── docs/
│   └── superpowers/
│       └── specs/
│           └── 2026-06-18-desktop-agent-design.md   # 本文档
├── src/
│   └── agent_controller/
│       ├── __init__.py
│       ├── config.py              # pydantic-settings 配置
│       ├── perception/
│       │   ├── __init__.py
│       │   ├── screenshot.py      # 截图封装
│       │   ├── detector.py        # 元素检测（OmniParser 等）
│       │   ├── ocr.py             # OCR 封装
│       │   └── window.py          # 窗口信息
│       ├── representation/
│       │   ├── __init__.py
│       │   ├── registry.py        # 元素 ID 注册表
│       │   └── formatter.py       # 文本标记格式化
│       ├── action/
│       │   ├── __init__.py
│       │   ├── mouse.py           # 鼠标操作
│       │   ├── keyboard.py        # 键盘操作
│       │   ├── clipboard.py       # 剪贴板
│       │   └── app.py             # 应用启动
│       ├── agent/
│       │   ├── __init__.py
│       │   └── tools.py           # smolagents tools
│       └── cli.py                 # 最小 CLI Agent
├── tests/
│   └── test_perception.py
├── examples/
│   └── calculator_example.py
├── requirements.txt
├── .env.example
└── README.md
```

---

## 11. 参考资源

- [smolagents 文档](https://huggingface.co/docs/smolagents)
- [litellm 文档](https://docs.litellm.ai/)
- [OmniParser 仓库](https://github.com/microsoft/OmniParser)
- [PaddleOCR 仓库](https://github.com/PaddlePaddle/PaddleOCR)
- [pyautogui 文档](https://pyautogui.readthedocs.io/)
- [AIRI / xsai 项目](https://github.com/moeru-ai/airi)

---

> **文档版本**：v1.0  
> **编制日期**：2026-06-18  
> **状态**：设计已确认，待进入实现阶段
