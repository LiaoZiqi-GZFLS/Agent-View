# 设计：多模态兜底 `look` 工具（vision fallback）

日期：2026-06-24
状态：已批准设计，待出实现计划

## 背景与目标

`VISION_MODEL` / `VISION_API_KEY` / `VISION_BASE_URL` 三个配置项已存在于
`config.py` 与 `.env.example`，CLAUDE.md 也把多模态描述为「fallback for
understanding image content」，但**目前没有任何代码真正调用多模态模型**——纯属
占位、未接线。

本设计把多模态大模型作为**按需兜底工具**接入感知与操控流程：当文字 markup
（OCR + 视觉检测 + UIA 注入）不足以完成任务时，LLM 主动调用一个 `look` 工具，
把屏幕截图（或裁剪区域）交给多模态模型，得到**文字描述**或**目标元素坐标**，
后者可被现有 `click("x,y")` 直接消费，从而打通「感知 → 操控」。

完全契合项目「文字优先、多模态兜底」哲学：主流程不变，多模态只在被显式调用时介入。

## 设计决策（已与用户确认）

- **角色 = 按需兜底工具**：主流程仍走文字 markup，仅在 LLM 判断「找不到目标 /
  看不懂图像」时调用。不接入每帧自动增强（排除了「感知增强层」「vision detector
  后端」两种自动触发方案）。
- **产出 = 描述 + 定位坐标**：`describe` 模式返回文字回答；`locate` 模式返回目标
  的全屏物理像素坐标，agent 随后 `click("x,y")`。
- **触发 = 仅 LLM 自主**：由 INSTRUCTIONS 引导何时调用，不挂接 recovery/verify 的
  自动触发。与现有 recovery「只报告不自动重试」一致。
- **坐标用归一化 [0,1]**：要求模型返回相对其所见图像的归一化坐标，我方反算成
  绝对物理像素，避免模型猜绝对像素或被下采样影响。
- **复用现有 3 个 `VISION_*` 配置，不加新开关**：`vision_model` 为空即视为关闭。
- **`region` 用物理像素 `"x,y,w,h"`**：与全局 bbox 约定一致。
- **全程 best-effort**：未配置 / 调用失败 / 解析失败均降级为返回说明串，绝不抛异常
  中断 agent。

## 架构与组件

两个新单元 + 三处接线，零侵入现有 `get_screen_representation` 流水线：

| 单元 | 职责 | 依赖 |
|------|------|------|
| `agent/vision.py`（新） | `VisionModel`：封装 `litellm.completion`，截图转 base64 data-URI 发给多模态模型。方法 `describe(image, question)->str`、`locate(image, target)->LocateResult` | litellm、config |
| `agent/tools.py::LookTool`（新增类） | 截屏 → 可选裁剪 region → 调 `VisionModel` → 组装 markup 友好返回串 | VisionModel、`_capture_screen`、CoordinateScaler |
| cli.py / mcp/host.py / config.py | 注册工具、INSTRUCTIONS 增补；config 无新增字段（复用 VISION_*） | — |

职责分离：`VisionModel` 只管「图 + 问 → 模型答」，可 mock litellm 独立单测；
`LookTool` 只管「截屏 / 裁剪 / 坐标换算 / 组装串」。

## 工具接口

```python
look(question: str, mode: str = "describe", region: str | None = None) -> str
```

- `mode="describe"`：返回对图像/问题的文字回答。
- `mode="locate"`：返回目标的全屏物理像素坐标，格式 `候选坐标: (x,y)`（外加可选
  bbox 与一句描述）。
- `region`（可选）：`"x,y,w,h"` 物理像素，只把该区域裁剪后发给模型，省 token、提精度。

`output_type="string"`，遵循现有 smolagents `Tool` 约定（`name`/`description`/
`inputs`/`forward`）。

## 数据流（坐标空间是关键）

**describe**：`_capture_screen()`（物理像素）→ [可选裁剪 region] → base64 →
`litellm.completion`（含 image_url）→ 文字，原样返回。

**locate**（坐标必须与 markup 同空间，才能被 `click("x,y")` 正确解析）：

1. `_capture_screen()` 得物理截图 `W×H`。
2. 若有 `region(rx,ry,rw,rh)`，裁出子图 `rw×rh`；否则 `rx=ry=0, rw=W, rh=H`。
3. 发子图，**要求模型返回归一化坐标** `nx,ny ∈ [0,1]`（相对它看到的子图）。
4. 反算全屏物理坐标：`abs_x = rx + nx*rw`、`abs_y = ry + ny*rh`。
5. 返回 `候选坐标: (abs_x, abs_y)`。agent `click("abs_x,abs_y")` → `resolve` 成
   `type="coordinate"` 合成元素（bbox `(x,y,0,0)`）→ executor 按显示器 DPI 除以
   scale → 点准。

> 要点：返回**物理像素**而非逻辑像素，与 detector / OCR / UIA 注入全程一致；
> 裁剪偏移 `rx,ry` 必须加回，否则点偏。

## 错误处理与开关（全程 best-effort）

- **开关**：`settings.vision_model` 为空 ⇒ 工具返回
  `"vision 未配置（设置 VISION_MODEL/VISION_API_KEY 后可用）"`，不报错不崩。
- **调用失败**（网络/超时/模型不支持图像）：捕获异常，返回
  `"vision 调用失败: <原因>"`，绝不抛出中断 agent。
- **locate 解析失败**（模型未按格式返回坐标）：降级为把模型原文当 describe 返回，
  并提示「未能解析坐标」。
- **轨迹**：`_record_step(TrajectoryStep(tool="look", ...))` 记一步；不接入坐标
  重放（与 memory v1 一致，coords 字段已存在但 v1 不重放）。

## INSTRUCTIONS 增补（cli.py）

新增工具说明 + 使用时机指引（贴合「LLM 自主、兜底」）：

> `look(question, mode?, region?)`：当 markup 里找不到目标元素、或需要理解图像
> 内容（图标含义、图表、验证码、纯图界面）时调用。`mode='locate'` 让它定位目标
> 并返回可点击坐标；`mode='describe'` 让它描述/回答。仅在文字 markup 不够用时
> 调用，不要每步都用。

## 测试

`tests/test_vision.py`（新）：

- `VisionModel.describe` / `locate`：mock `litellm.completion` 返回固定内容，
  断言消息体含 image_url data-URI；断言归一化坐标被正确反算成绝对物理坐标
  （含 region 偏移用例）。
- `LookTool`：mock `_capture_screen` + `VisionModel`，断言 describe / locate
  两模式返回串格式；断言 `vision_model` 为空时返回「未配置」；断言异常被吞、
  返回失败串。
- 坐标换算纯函数（归一化 + 偏移 → 绝对）拆出来做无 mock 的精确断言。

`tests/test_cli.py`：补一条 `look` 已注册到 agent。

## 复用的现有代码

- `_capture_screen()`（perception/__init__.py）—— 带重试的物理像素截图，不改。
- `ScreenRepresentation.resolve()` 的 `"x,y"` 合成元素路径 —— locate 返回坐标的
  落点，不改。
- `CoordinateScaler` —— 点击边界的物理→逻辑换算，由现有 executor 承担，不改。
- `VISION_MODEL/VISION_API_KEY/VISION_BASE_URL` 配置 —— 直接复用，不加字段。
- smolagents `Tool` 基类 + `_record_step` —— 沿用现有工具模式。

## 风险与缓解

| 风险 | 缓解 |
|------|------|
| 多模态坐标精度不如 markup+UIA | 仅作兜底，主路径仍走 markup；定位返回是「候选坐标」，由 LLM 决定是否采纳 |
| 模型不按归一化格式返回 | locate 解析失败降级为 describe 原文 + 提示，不崩 |
| region 偏移漏加导致点偏 | 坐标换算抽成纯函数 + 专门单测（含偏移用例） |
| 大图 token 成本 | 支持 region 裁剪；且仅 LLM 显式调用，非每帧 |
| 未配置 vision 仍被调用 | 空 model 直接返回「未配置」说明串 |
| 模型不支持图像输入 | 调用失败被捕获，返回失败串 |

## 验证（手动）

```bash
# .env 配置 VISION_MODEL=openai/gpt-4o（或任意 litellm 多模态模型）+ VISION_API_KEY
python -m agent_controller.cli "识别屏幕上那个没有文字的图标是什么功能并点击它"
# 期望：LLM 在 markup 找不到目标时调用 look(mode='locate')，拿到坐标后 click
```
