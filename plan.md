# 实习项目执行计划

> 基于项目描述文档制定，针对「Agent Controller - 多平台自动化任务」实习项目
> 当前时间：由 Agent 根据实际执行日期填写
> 计划版本：v1.0

---

## 一、项目概述

本项目目标是构建一个 **Agent Controller**，能够驱动 AI Agent 完成以下三类自动化任务：

- **一阶段：知乎（网页）** — 登录、写文章、生成配图、发布、搜索、评论、点赞/收藏
- **二阶段：WPS（客户端）** — 打开客户端、新建文档、写文章、样式设置、保存、导出PDF
- **三阶段：微信（客户端）** — 打开客户端、搜索服务号、关注、发送私信

核心优化目标：解决 **慢、错、贵、无进步** 四大问题，达成 **高速度、低Token、高稳定性、可扩展** 的评价标准。

---

## 二、总体架构设计

### 2.1 系统架构图

```
┌─────────────────────────────────────────────────────────────┐
│                      Agent Controller                         │
│  (任务编排引擎 + 状态机 + 错误恢复 + 性能监控)                  │
└─────────────────────────────────────────────────────────────┘
                              │
        ┌─────────────────────┼─────────────────────┐
        │                     │                     │
        ▼                     ▼                     ▼
┌───────────────┐   ┌─────────────────┐   ┌─────────────────┐
│  Web Adapter  │   │ Desktop Adapter │   │  Image Engine   │
│  (Kimi        │   │  (UIAutomation/ │   │  (文生图/Canvas/│
│   WebBridge)  │   │   PyAutoGUI)    │   │   SVG)          │
└───────────────┘   └─────────────────┘   └─────────────────┘
        │                     │                     │
        ▼                     ▼                     ▼
   ┌──────────┐        ┌──────────┐         ┌──────────┐
   │ 知乎网页  │        │ WPS客户端 │         │ 配图生成  │
   │ 浏览器    │        │ 微信客户端 │         │          │
   └──────────┘        └──────────┘         └──────────┘
                              │
                              ▼
┌─────────────────────────────────────────────────────────────┐
│                    Action Memory (学习层)                    │
│  - 成功动作序列缓存                                           │
│  - 元素定位特征库                                             │
│  - 页面状态模板库                                             │
│  - 错误恢复策略库                                             │
└─────────────────────────────────────────────────────────────┘
```

### 2.2 核心模块划分

| 模块 | 职责 | 对应挑战 |
|------|------|----------|
| **Task Orchestrator** | 任务解析、工作流编排、状态机管理 | 稳定性、速度 |
| **Web Adapter** | 封装 Kimi WebBridge API，提供浏览器操作原子能力 | 知乎阶段 |
| **Desktop Adapter** | 封装 Windows UI 自动化（uiautomation/pyautogui），提供桌面客户端操作能力 | WPS、微信阶段 |
| **Image Engine** | 文章内容分析 + 配图生成（文生图 / HTML Canvas / SVG） | 知乎配图 |
| **Action Memory** | 缓存成功操作序列、记录元素定位特征、支持复用 | 解决「不会进步」 |
| **Error Recovery** | 弹窗检测、异常处理、重试策略、状态恢复 | 解决「容易错」 |
| **Token Optimizer** | 操作摘要、批量决策、减少 API 调用次数 | 解决「太贵」 |
| **Extensibility Plugin** | 插件注册机制、新任务快速接入 | 解决「扩展性」 |

---

## 三、阶段执行计划

### Stage 1：第 1 周 — 技术预研 + 环境搭建 + 基线测试

**目标**：完成《系统设计文档》，搭建开发环境，完成各平台基线自动化测试。

| 子任务 | 负责人 | 交付物 | 说明 |
|--------|--------|--------|------|
| 1.1 技术选型调研 | Main Agent | 技术选型报告 | WebBridge API 调研、Windows UI 自动化库对比（uiautomation vs pywinauto vs pyautogui）、文生图方案对比 |
| 1.2 环境搭建 | Main Agent | 可运行的基线代码 | Python 环境、依赖安装、WebBridge 连接测试、WPS/微信窗口探测测试 |
| 1.3 知乎基线测试 | 子 Agent | 基线测试脚本 | 登录→发文章→评论→点赞的最简流程，记录耗时和 Token |
| 1.4 WPS 基线测试 | 子 Agent | 基线测试脚本 | 打开→新建→写内容→保存→导出的最简流程 |
| 1.5 微信基线测试 | 子 Agent | 基线测试脚本 | 打开→搜索→关注→发送消息的最简流程 |
| 1.6 架构设计与文档 | Main Agent | 《系统设计文档》 | 架构图、模块设计、接口定义、数据流、错误处理策略 |

**技能加载**：`kimi-webbridge`

**文件传播**：基线测试脚本 → Stage 2 的各模块开发 Agent

---

### Stage 2：第 2 周 — 核心开发（知乎 + WPS）

**目标**：完成知乎网页端和 WPS 客户端的自动化流程，接入配图生成能力。

#### 2.1 知乎模块开发

| 子任务 | 交付物 | 说明 |
|--------|--------|------|
| 2.1.1 知乎登录流程 | `adapters/zhihu/login.py` | 使用 WebBridge 完成登录态获取/保持 |
| 2.1.2 文章编辑器操作 | `adapters/zhihu/editor.py` | 使用 `fill` 写入标题和正文，支持 `contenteditable` 编辑器 |
| 2.1.3 配图生成模块 | `image_engine/generator.py` | 分析文章关键词，调用文生图 API / 生成 HTML Canvas / SVG |
| 2.1.4 文章发布流程 | `adapters/zhihu/publish.py` | 点击发布、选择话题、确认发布 |
| 2.1.5 互动操作 | `adapters/zhihu/interact.py` | 搜索文章、评论、点赞、收藏 |
| 2.1.6 知乎完整工作流 | `workflows/zhihu_article.py` | 编排完整的 写文章→配图→发布→互动 流程 |

#### 2.2 WPS 模块开发

| 子任务 | 交付物 | 说明 |
|--------|--------|------|
| 2.2.1 WPS 客户端控制 | `adapters/wps/app.py` | 使用 UIAutomation 启动/连接 WPS 进程 |
| 2.2.2 文档新建与写入 | `adapters/wps/document.py` | 新建文字文档、写入内容 |
| 2.2.3 样式格式设置 | `adapters/wps/formatting.py` | 设置标题、字体、字号、序号、段落样式 |
| 2.2.4 保存与导出 | `adapters/wps/export.py` | 保存文档、导出为 PDF |
| 2.2.5 WPS 完整工作流 | `workflows/wps_document.py` | 编排完整流程 |

**技能加载**：`swarm-coding`

**并行策略**：知乎模块和 WPS 模块可以并行开发，由两个独立的 `coder` 子 Agent 分别负责。开发前需明确共享的接口契约（如 `ImageEngine` 的输入输出格式）。

---

### Stage 3：第 3 周 — 微信模块 + 优化层（记忆/缓存/扩展性）

**目标**：完成微信客户端自动化，并实现「解决四大问题」的优化层。

#### 3.1 微信模块开发

| 子任务 | 交付物 | 说明 |
|--------|--------|------|
| 3.1.1 微信客户端控制 | `adapters/wechat/app.py` | 使用 UIAutomation 连接微信窗口 |
| 3.1.2 搜索服务号 | `adapters/wechat/search.py` | 搜索「火眼审阅」，过滤类型为服务号 |
| 3.1.3 关注与私信 | `adapters/wechat/interact.py` | 关注服务号、发送文字私信 |
| 3.1.4 微信完整工作流 | `workflows/wechat_follow.py` | 编排完整流程 |

#### 3.2 优化层开发（核心——解决四大问题）

| 问题 | 解决方案 | 交付物 | 说明 |
|------|----------|--------|------|
| **太慢** | 批量决策 + 并行执行 + 减少截图轮询 | `optimizer/batch_decision.py` | 一次性获取多个元素状态，减少 API 调用次数；预加载页面 |
| **容易错** | 弹窗检测 + 元素特征库 + 自动重试 + 状态恢复 | `error_recovery/detector.py` | 每次操作前检测异常弹窗；元素定位失败后回退到备用定位策略；记录状态快照 |
| **太贵** | 操作缓存 + 动作记忆 + Token 压缩 | `action_memory/cache.py` | 成功的操作序列（如「知乎发文章」整套动作）缓存为可复用模板；下次执行时直接复用而非重新推理 |
| **不会进步** | 学习层：记录成功路径 + 自适应调整 | `action_memory/learner.py` | 每次成功执行后，记录「页面特征→操作序列」映射；下次遇到相似页面直接匹配历史模板 |

#### 3.3 扩展性框架

| 子任务 | 交付物 | 说明 |
|--------|--------|------|
| 3.3.1 插件注册机制 | `extensibility/plugin_registry.py` | 新任务通过配置文件/代码快速注册，无需修改核心 |
| 3.3.2 任务模板定义 | `templates/` | 定义新任务的 YAML/JSON 模板，包括步骤、预期页面、元素定位策略 |
| 3.3.3 示例：朋友圈点赞 | `templates/moments_like.yaml` | 作为扩展性验证示例 |
| 3.3.4 示例：知乎热搜分析 | `templates/zhihu_hot_search.yaml` | 作为扩展性验证示例 |

**技能加载**：`swarm-coding`

**并行策略**：微信模块开发和优化层开发可以并行。微信模块是独立的 `coder`；优化层（Action Memory、Error Recovery、Token Optimizer）是基础设施，可以独立开发。

---

### Stage 4：第 4 周 — 集成测试 + 文档 + 答辩准备

**目标**：完成端到端测试，产出总结报告和答辩 PPT。

| 子任务 | 交付物 | 说明 |
|--------|--------|------|
| 4.1 端到端集成测试 | 测试报告 | 跑 N 次完整流程，统计成功率、耗时、Token 消耗 |
| 4.2 性能优化调参 | 优化报告 | 基于测试结果，调整缓存策略、重试阈值、批处理大小 |
| 4.3 扩展性验证 | 验证报告 | 测试「朋友圈点赞」「知乎热搜分析」等新任务能否在 30 分钟内接入 |
| 4.4 总结报告 | `docs/总结报告.md` | 技术方案、实现细节、测试结果、问题与展望 |
| 4.5 可运行代码 | 完整代码仓库 | 包含 README、安装说明、运行示例 |
| 4.6 答辩 PPT | `docs/答辩PPT.pptx` | 项目概述、技术架构、核心创新、演示效果、未来规划 |

**技能加载**：`pptx-swarm`（如 PPT 超过 20 页）、`docx`（总结报告输出为 Word 文档）

---

## 四、技术栈选型

| 领域 | 选型 | 理由 |
|------|------|------|
| 核心语言 | Python 3.11+ | 丰富的自动化库生态，WebBridge 脚本原生支持 |
| 网页自动化 | Kimi WebBridge | 利用用户真实登录态，无需处理验证码和 Cookie |
| 桌面自动化 | `uiautomation` + `pyautogui` | uiautomation 对 Windows 原生控件支持好；pyautogui 作为 fallback |
| 配图生成 | Pillow (Canvas/SVG) + 可选 AI 文生图 API | 本地生成无额外 API 费用；需要高质量时调用文生图 |
| 工作流引擎 | 自研状态机 | 轻量，可精确控制每个步骤的容错和重试 |
| 数据存储 | JSON / SQLite | 缓存动作模板和页面特征，无需外部数据库 |
| 配置管理 | Pydantic Settings | 类型安全，环境变量支持 |
| 日志 | loguru | 结构化日志，便于调试和性能分析 |
| 测试 | pytest | 单元测试 + 集成测试 |

---

## 五、关键接口契约（Stage 1 确定，Stage 2/3 遵守）

### 5.1 WebBridge 适配器接口

```python
class WebAdapter:
    async def navigate(url: str, session: str) -> str: ...  # 返回 tabId
    async def snapshot() -> AccessibilityTree: ...
    async def click(selector: str) -> bool: ...
    async def fill(selector: str, value: str) -> bool: ...
    async def evaluate(js: str) -> Any: ...
    async def screenshot(path: str = None) -> str: ...
```

### 5.2 桌面适配器接口

```python
class DesktopAdapter:
    async def launch(app_name: str) -> WindowHandle: ...
    async def find_window(title_pattern: str) -> WindowHandle: ...
    async def click_element(handle: WindowHandle, automation_id: str) -> bool: ...
    async def send_text(handle: WindowHandle, text: str) -> bool: ...
    async def invoke_menu(handle: WindowHandle, menu_path: List[str]) -> bool: ...
```

### 5.3 配图引擎接口

```python
class ImageEngine:
    async def generate_image(text: str, style: str = "default") -> bytes: ...
    async def generate_canvas(text: str, width: int, height: int) -> bytes: ...
    async def generate_svg(text: str) -> str: ...
```

### 5.4 动作记忆接口

```python
class ActionMemory:
    async def record(task_type: str, context_hash: str, actions: List[Action]) -> None: ...
    async def recall(task_type: str, context_hash: str) -> Optional[List[Action]]: ...
    async def update_success_rate(task_type: str, context_hash: str, success: bool) -> None: ...
```

---

## 六、风险与应对

| 风险 | 影响 | 应对措施 |
|------|------|----------|
| 知乎网页结构变化 | 元素定位失效 | 使用 WebBridge 的 `@e` 语义引用 + 多策略 fallback + 定期更新特征库 |
| WPS/微信版本差异 | UI 控件变化 | 基于窗口标题和控件类型的模糊匹配，而非硬编码 ID |
| WebBridge 不可用 | 网页阶段阻塞 | 提供 Selenium/Playwright 降级方案 |
| 微信反自动化检测 | 账号风险 | 控制操作频率，模拟人类操作间隔，使用 UIAutomation 而非键盘钩子 |
| Token 费用超预期 | 项目成本 | 优先实现本地缓存和动作记忆，减少 LLM API 调用次数 |
| 扩展性验证时间不足 | 第四周压力过大 | 在第三周就准备好扩展性框架，第四周只做验证 |

---

## 七、文件结构规划

```
Agent-Controller/
├── docs/                          # 文档产出
│   ├── 系统设计文档.md              # Stage 1 产出
│   ├── 阶段性开发汇报_week2.md     # Stage 2 产出
│   ├── 阶段性开发汇报_week3.md     # Stage 3 产出
│   ├── 总结报告.md                # Stage 4 产出
│   └── 答辩PPT.pptx               # Stage 4 产出
├── src/
│   ├── core/
│   │   ├── task_orchestrator.py   # 任务编排引擎
│   │   ├── state_machine.py       # 状态机
│   │   └── config.py              # 配置管理
│   ├── adapters/
│   │   ├── web_bridge.py          # WebBridge 适配器
│   │   ├── desktop.py             # 桌面适配器
│   │   ├── zhihu/
│   │   │   ├── login.py
│   │   │   ├── editor.py
│   │   │   ├── publish.py
│   │   │   └── interact.py
│   │   ├── wps/
│   │   │   ├── app.py
│   │   │   ├── document.py
│   │   │   ├── formatting.py
│   │   │   └── export.py
│   │   └── wechat/
│   │       ├── app.py
│   │       ├── search.py
│   │       └── interact.py
│   ├── image_engine/
│   │   ├── generator.py           # 配图生成器
│   │   ├── canvas_generator.py    # HTML Canvas 生成
│   │   └── svg_generator.py       # SVG 生成
│   ├── optimizer/
│   │   ├── batch_decision.py      # 批量决策
│   │   └── token_compressor.py    # Token 压缩
│   ├── error_recovery/
│   │   ├── detector.py            # 异常检测
│   │   ├── retry.py               # 重试策略
│   │   └── snapshot.py            # 状态快照
│   ├── action_memory/
│   │   ├── cache.py               # 动作缓存
│   │   ├── learner.py             # 学习层
│   │   └── storage.py             # 存储层
│   ├── extensibility/
│   │   ├── plugin_registry.py     # 插件注册
│   │   └── template_loader.py     # 模板加载
│   ├── workflows/
│   │   ├── zhihu_article.py       # 知乎完整工作流
│   │   ├── wps_document.py        # WPS 完整工作流
│   │   └── wechat_follow.py       # 微信完整工作流
│   └── templates/                  # 任务模板
│       ├── moments_like.yaml
│       └── zhihu_hot_search.yaml
├── tests/
│   ├── baseline/                  # 基线测试
│   ├── unit/                      # 单元测试
│   └── integration/               # 集成测试
├── scripts/
│   └── webbridge_requests.py      # WebBridge 请求封装
├── data/                          # 运行时数据
│   └── action_memory.db           # 动作记忆数据库
├── .env.example                   # 环境变量示例
├── requirements.txt               # Python 依赖
├── README.md                      # 项目说明
└── plan.md                        # 本文件
```

---

## 八、评价标准验证方案

| 维度 | 验证方法 | 目标值（第 4 周） |
|------|----------|-------------------|
| **速度** | 完整流程耗时（从指令下发到任务完成） | 知乎 < 2 分钟；WPS < 1.5 分钟；微信 < 1 分钟 |
| **Token 消耗** | 记录每次 LLM API 调用次数和 Token 数 | 相比纯推理方案降低 60% 以上（借助缓存） |
| **稳定性** | 每个流程跑 10 次，统计成功率 | 成功率 ≥ 80%（知乎 ≥ 70%，WPS ≥ 80%，微信 ≥ 90%） |
| **扩展性** | 新增任务从需求到可运行的实现时间 | 新任务（如朋友圈点赞）30 分钟内可接入并运行 |

---

## 九、下一步行动

1. **Main Agent**：初始化项目仓库结构，创建基础目录和文件
2. **并行启动**：
   - 子 Agent 1：调研 Windows UI 自动化库（uiautomation vs pywinauto），产出选型报告
   - 子 Agent 2：完成知乎基线测试脚本（WebBridge 登录→发文章流程）
   - 子 Agent 3：完成 WPS 基线测试脚本（窗口探测→新建文档）
3. **集成点**：基线测试完成后，汇总结果到《系统设计文档》
4. **里程碑检查**：第 1 周末必须产出可运行的基线测试代码 + 系统设计文档

---

> 计划制定完成。请确认后进入 Stage 1 执行。
