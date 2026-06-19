# OmniParser 真实推理映射设计文档

> **主题**：为 OmniParserDetector 接入真实的 YOLOv8 + Florence-2 推理
> **日期**：2026-06-20
> **版本**：v1.0
> **状态**：设计已确认，待写实现计划

---

## 1. 背景与目标

第二阶段把 `OmniParserDetector` 实现为懒加载骨架：构造不触发模型加载，`detect()` 抛出清晰的降级错误。骨架里的 `_load_model` 用了 `AutoModelForObjectDetection`，这是**错误的**——OmniParser v2 不是单一目标检测模型。

OmniParser v2 实际是**两阶段管线**：

- **icon_detect**：在微软自建数据集上微调的 **YOLOv8** 模型，检测可交互元素（按钮、图标、输入框），返回 bbox + clickable 标志。**AGPL 许可。**
- **icon_caption**：微调的 **Florence-2** 基础模型，为每个检测到的元素生成功能描述（如「关闭窗口」「打开设置」），而非外观描述。**MIT 许可。**

官方用自己的 `util.utils` 胶水代码（`get_som_labeled_img` / `get_yolo_model` / `get_caption_model_processor`）拼接两者，不是一个干净的 pip 包。

**本设计目标**：用真实推理替换骨架，把 OmniParser 输出映射为 SDK 的 `UIElement`，作为可选检测后端接入现有感知管线。

### 1.1 已确认的关键决策

| 决策 | 选择 | 理由 |
|------|------|------|
| 集成方式 | **自实现，只用权重** | 不 vendor 官方 util.utils；用 ultralytics 加载 YOLOv8、transformers 加载 Florence-2，自己写推理与映射。依赖最少、可控、可单元测试。 |
| AGPL 约束 | **可接受** | 项目为开源/内部/实习项目。OmniParser 作为可选后端，权重运行时下载，不进仓库。 |
| Florence-2 描述 | **可开关，默认关** | 描述是管线最慢部分（逐元素生成）。默认只给 bbox + OCR 文字；需要语义时开启。 |
| Python 3.13 兼容 | **主动解决，软降级兜底** | 实现阶段在真实权重上验证 Florence-2 跑通并就地修复，而非仅靠运行时降级。 |

### 1.2 环境前提（已验证）

- GPU：RTX 4090 Laptop，17.2 GB VRAM，CUDA 可用（torch 2.7.1+cu118）
- transformers 4.57.6 已装，torch 已装
- ultralytics **未装**，需加入可选依赖
- Python 3.13.9 —— Florence-2 的主要兼容风险点

---

## 2. 组件与文件结构

替换现有 `detectors/omniparser.py` 骨架，拆为职责清晰的三部分 + 权重下载脚本：

```
src/agent_controller/perception/detectors/
├── omniparser.py        # OmniParserDetector：编排 YOLO + 可选 Florence-2，输出 UIElement
├── icon_detect.py       # IconDetector：ultralytics YOLOv8 包装，返回 bbox + confidence
└── icon_caption.py      # IconCaptioner：Florence-2 包装，bbox 区域 → 功能描述
scripts/
└── download_omniparser_weights.py   # 用 huggingface_hub 下载权重到 weights/
```

### 2.1 各组件职责

| 组件 | 职责 | 依赖 |
|------|------|------|
| `IconDetector` | 懒加载 `weights/icon_detect/model.pt`；`detect(image) -> List[Detection]`，每项含像素 bbox 与 confidence | ultralytics |
| `IconCaptioner` | 懒加载 `weights/icon_caption_florence`；`caption(image, bboxes) -> List[str]`，逐 bbox 裁剪后跑 Florence-2 `<CAPTION>` | transformers, torch |
| `OmniParserDetector` | 组合两者，按 config 决定是否调用 captioner，把检测结果映射为 `List[UIElement]` | 上两者 |
| `download_omniparser_weights.py` | 从 `microsoft/OmniParser-v2.0` 下载 icon_detect 与 icon_caption 权重，并把 caption 目录命名为 `icon_caption_florence` | huggingface_hub |

### 2.2 数据类

```python
# icon_detect.py
@dataclass
class Detection:
    bbox: Tuple[int, int, int, int]  # (left, top, width, height) 像素
    confidence: float
```

---

## 3. 数据流与 UIElement 映射

`OmniParserDetector.detect(image)` 流程：

```
image (PIL)
  │
  ▼
IconDetector.detect(image)                       # YOLOv8 推理
  → [Detection(bbox=(x,y,w,h), confidence), ...] # YOLO xyxy 归一化 → 像素 (x,y,w,h)
  │
  ├─ caption 关闭（默认）:
  │     每个 → UIElement(type="icon", bbox, confidence, text="")
  │
  └─ caption 开启:
        IconCaptioner.caption(image, bboxes)     # 逐 bbox 裁剪 → Florence-2 <CAPTION>
        → ["关闭窗口", "搜索", ...]
        每个 → UIElement(type="icon", bbox, confidence, text=描述)
```

### 3.1 关键映射细节

- **坐标换算**：YOLOv8 输出归一化 xyxy → 乘图像宽高得像素 xyxy → 转 `(left, top, width, height)`，与现有 `UIElement.bbox` 语义一致。抽成纯函数 `_yolo_xyxy_to_bbox(xyxy, img_w, img_h)` 便于单测。
- **type**：统一为 `"icon"`（YOLO 只检测「可交互元素」，不分按钮/输入框）。注册表 `_prefix_for_type` 已有 `icon` 前缀。
- **confidence**：用 YOLO 检测置信度。
- **text**：caption 关闭时为 `""`，由感知层 OCR 在 `get_screen_representation` 中通过 IoU 去重补充文字（复用第二阶段的 `deduplicate_elements`）。

### 3.2 与现有管线的衔接

**无需改动 `perception/__init__.py`。** 它已经 `get_detector()` → `detect()` → 合并 OCR → `deduplicate_elements` → `ScreenRepresentation`。OmniParser 只是 `get_detector("omniparser")` 返回的实现之一。

---

## 4. 配置与错误处理

### 4.1 Config 新增（`config.py`）

```python
# OmniParser
omniparser_weights_dir: str = "weights"                       # 权重根目录
omniparser_enable_caption: bool = False                       # Florence-2 描述开关（默认关）
omniparser_device: Literal["auto", "cuda", "cpu"] = "auto"    # auto: 有 GPU 用 GPU，否则 CPU
```

`.env.example` 同步增加三项说明。

### 4.2 错误处理（分层降级）

| 情况 | 行为 |
|------|------|
| 缺 `ultralytics` | 懒加载时抛 `RuntimeError`，提示 `pip install ultralytics`，建议 `DETECTOR_BACKEND=opencv` 兜底 |
| 缺权重文件 | 懒加载时检查路径，抛 `RuntimeError`，提示运行 `scripts/download_omniparser_weights.py` |
| Florence-2 加载/推理失败 | caption 开启时若失败，**软降级为不带描述**（记 warning），检测结果仍返回 |
| `device="auto"` 且无 CUDA | 自动回落 CPU，记 warning 提示会慢 |

**核心原则**：检测（YOLO）失败才是硬失败；描述（Florence-2）失败软降级。即使 Florence-2 在 Python 3.13 出兼容问题，YOLO 检测依然可用。

### 4.3 Python 3.13 / Florence-2 兼容（主动解决）

Florence-2 是 `trust_remote_code` 模型，新版 transformers/Python 上有已知坑，对策：

| 问题 | 对策 |
|------|------|
| 远程代码硬依赖 `flash_attn` 导致 import 失败 | 加载时显式 `attn_implementation="sdpa"`，规避 flash_attn 路径 |
| transformers 4.57 对 Florence-2 远程代码的 API 漂移 | 在 `IconCaptioner` 固定已知可用加载路径，加载后做一次冒烟推理验证 |
| Python 3.13 下 einops/timm 等间接依赖缺轮子 | 依赖检查时明确报缺哪个，给精确 `pip install` 提示 |

加载调用形如：

```python
from transformers import AutoModelForCausalLM, AutoProcessor

model = AutoModelForCausalLM.from_pretrained(
    weights_path,
    trust_remote_code=True,
    attn_implementation="sdpa",
    torch_dtype=torch_dtype,   # cuda 用 float16，cpu 用 float32
).to(device)
processor = AutoProcessor.from_pretrained(weights_path, trust_remote_code=True)
```

**首要目标是让 Florence-2 在本机真实跑通**；若集成自检发现真实 API 不兼容，在实现阶段就地修复（如适配 processor 调用方式），软降级仅作最后兜底。

---

## 5. 测试策略

分两层：权重 2-3GB 不进 CI，也不作为单元测试前置。

### 5.1 单元测试（无权重，默认跑，进 CI）—— mock

- `IconDetector` / `IconCaptioner` 缺依赖、缺权重时抛带提示的 `RuntimeError`
- **坐标换算纯函数** `_yolo_xyxy_to_bbox`：喂假数据验证归一化 xyxy → 像素 `(left, top, width, height)`
- `OmniParserDetector` 编排逻辑：mock 两个子模型，验证
  - caption 关：`text=""`、`type="icon"`
  - caption 开：`text=描述`
  - 降级：caption 抛错时仍返回检测结果（不带描述）
- `get_detector("omniparser")` 工厂返回正确类型

### 5.2 集成测试（需权重，默认 skip）—— 真实模型

- 标记 `@pytest.mark.integration`，`weights/` 不存在则 `pytest.skip`
- **Florence-2 兼容性自检**：真实加载 + 对合成图跑一次 `<CAPTION>`，确认本机 Python 3.13 + transformers 4.57 + torch 2.7 跑通
- **YOLO 真实检测**：对画了按钮的合成图，确认返回非空 bbox

---

## 6. 依赖变更

`requirements.txt` 增加（作为可选后端依赖，但仍声明）：

```text
ultralytics>=8.0.0
huggingface_hub>=0.20.0
```

transformers / torch 已在环境中（torch 需 CUDA 轮子，已是 cu118）。

---

## 7. 验收标准

- [ ] `OmniParserDetector.detect()` 在有权重时返回真实 `UIElement` 列表（不再抛 NotImplementedError）
- [ ] caption 关闭时只返回 bbox + `type="icon"`；开启时带 Florence-2 描述
- [ ] 坐标换算纯函数单测通过
- [ ] 缺依赖/缺权重时报清晰可操作的错误
- [ ] Florence-2 在本机 Python 3.13 实际跑通（集成测试验证）
- [ ] 单元测试全部进 CI 且不需权重
- [ ] `DETECTOR_BACKEND=omniparser` 可经现有感知管线端到端工作

---

## 8. 范围外（本设计不含）

- OmniParser 权重不进仓库（运行时下载）
- 不实现跨平台 GPU 优化、量化、批处理加速
- 不改动感知管线、表示层、执行层（仅新增检测器后端）
- set-of-marks 可视化叠加（官方 demo 有，本 SDK 用文本表示，不需要）

---

> **文档版本**：v1.0
> **编制日期**：2026-06-20
> **状态**：设计已确认，待写实现计划
