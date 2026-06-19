# OmniParser 真实推理映射实现计划

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** 用真实的 YOLOv8（icon_detect）+ 可选 Florence-2（icon_caption）推理替换 `OmniParserDetector` 骨架，把检测结果映射为 SDK 的 `UIElement`，作为可选检测后端接入现有感知管线。

**Architecture:** 三组件拆分——`IconDetector`(ultralytics YOLOv8) 返回 bbox+confidence；`IconCaptioner`(transformers Florence-2) 把 bbox 区域转功能描述；`OmniParserDetector` 编排两者并按 config 决定是否描述，输出 `List[UIElement]`。坐标换算抽成纯函数便于单测，权重 2-3GB 运行时下载、不进仓库。

**Tech Stack:** Python 3.13, ultralytics, transformers 4.57, torch 2.7+cu118, huggingface_hub, PIL, pytest。

---

## 背景：现有真实签名（实现时遵守）

- `UIElement(type: str, bbox: (left, top, width, height), confidence: float, text: str = "")` —— `src/agent_controller/perception/detector.py`
- `BaseDetector(ABC)` 有抽象方法 `detect(self, image: Image.Image) -> List[UIElement]` —— 同上
- `get_detector(backend=None)` 工厂：`backend == "omniparser"` 时 `from agent_controller.perception.detectors.omniparser import OmniParserDetector; return OmniParserDetector()` —— 同上
- 现有 `detectors/omniparser.py` 是骨架：`OmniParserDetector(model_id=...)`，`_load_model()` 抛 ImportError，`detect()` 抛 RuntimeError。本计划将重写它。
- config（`src/agent_controller/config.py`）当前有 `detector_backend: Literal["mock","opencv","omniparser"] = "opencv"`，使用 `pydantic_settings`，字段用 snake_case，env 用大写。
- `Settings` 默认值测试在 `tests/test_config.py::test_settings_default_values`，只断言 `detector_backend == "opencv"` 与 `log_level == "INFO"`。

---

## 文件结构（本计划新增/修改）

```
src/agent_controller/perception/detectors/
├── icon_detect.py       # 新增：IconDetector + Detection + _yolo_xyxy_to_bbox
├── icon_caption.py      # 新增：IconCaptioner（Florence-2）
└── omniparser.py        # 重写：OmniParserDetector 编排
src/agent_controller/config.py   # 修改：增加 omniparser_* 三项
scripts/
└── download_omniparser_weights.py   # 新增：权重下载脚本
tests/
├── test_icon_detect.py      # 新增：坐标换算 + 依赖/权重错误（mock）
├── test_icon_caption.py     # 新增：依赖/权重错误（mock）
├── test_omniparser.py       # 新增：编排逻辑（mock）+ 集成测试（标记 integration）
└── test_config.py           # 修改：omniparser config 默认值
requirements.txt             # 修改：ultralytics, huggingface_hub
.env.example                 # 修改：omniparser 三项说明
pyproject.toml               # 修改：注册 integration marker
```

---

### Task 1: 坐标换算纯函数 + Detection 数据类

**Files:**
- Create: `src/agent_controller/perception/detectors/icon_detect.py`
- Create: `tests/test_icon_detect.py`

- [ ] **Step 1: 写失败测试**

```python
# tests/test_icon_detect.py
from agent_controller.perception.detectors.icon_detect import (
    Detection,
    _yolo_xyxy_to_bbox,
)


def test_yolo_normalized_xyxy_to_pixel_bbox():
    # 归一化 xyxy (0.1,0.2,0.5,0.6) 在 200x100 图上
    # → 像素 x1=20,y1=20,x2=100,y2=60 → (left=20, top=20, w=80, h=40)
    bbox = _yolo_xyxy_to_bbox((0.1, 0.2, 0.5, 0.6), img_w=200, img_h=100)
    assert bbox == (20, 20, 80, 40)


def test_yolo_xyxy_full_image():
    bbox = _yolo_xyxy_to_bbox((0.0, 0.0, 1.0, 1.0), img_w=300, img_h=150)
    assert bbox == (0, 0, 300, 150)


def test_yolo_xyxy_rounds_to_int():
    bbox = _yolo_xyxy_to_bbox((0.123, 0.0, 0.456, 1.0), img_w=100, img_h=50)
    # x1=12.3→12, x2=45.6→45 → w=33
    assert bbox == (12, 0, 33, 50)


def test_detection_dataclass_fields():
    d = Detection(bbox=(10, 20, 30, 40), confidence=0.9)
    assert d.bbox == (10, 20, 30, 40)
    assert d.confidence == 0.9
```

- [ ] **Step 2: 运行确认失败**

Run: `pytest tests/test_icon_detect.py -v`
Expected: FAIL（模块不存在）

- [ ] **Step 3: 实现 icon_detect.py（先只放数据类与纯函数）**

```python
# src/agent_controller/perception/detectors/icon_detect.py
import logging
import os
from dataclasses import dataclass
from typing import List, Optional, Tuple

from PIL import Image

logger = logging.getLogger(__name__)


@dataclass
class Detection:
    bbox: Tuple[int, int, int, int]  # (left, top, width, height) in pixels
    confidence: float


def _yolo_xyxy_to_bbox(
    xyxy: Tuple[float, float, float, float], img_w: int, img_h: int
) -> Tuple[int, int, int, int]:
    """Convert normalized YOLO xyxy (0..1) to pixel (left, top, width, height)."""
    x1, y1, x2, y2 = xyxy
    left = int(x1 * img_w)
    top = int(y1 * img_h)
    right = int(x2 * img_w)
    bottom = int(y2 * img_h)
    return (left, top, right - left, bottom - top)
```

- [ ] **Step 4: 运行确认通过**

Run: `pytest tests/test_icon_detect.py -v`
Expected: PASS

- [ ] **Step 5: 提交**

```bash
git add src/agent_controller/perception/detectors/icon_detect.py tests/test_icon_detect.py
git commit -m "feat: YOLO 坐标换算纯函数与 Detection 数据类"
```

---

### Task 2: IconDetector（YOLOv8 包装，懒加载 + 错误处理）

**Files:**
- Modify: `src/agent_controller/perception/detectors/icon_detect.py`
- Modify: `tests/test_icon_detect.py`
- Modify: `requirements.txt`

- [ ] **Step 1: 追加失败测试**

```python
# tests/test_icon_detect.py (append)
import pytest
from agent_controller.perception.detectors.icon_detect import IconDetector


def test_icon_detector_missing_weights_raises(tmp_path):
    # 指向不存在的权重路径
    det = IconDetector(weights_path=str(tmp_path / "nope.pt"))
    img = Image.new("RGB", (100, 100), color="white")
    with pytest.raises(RuntimeError) as exc:
        det.detect(img)
    assert "download_omniparser_weights" in str(exc.value)


def test_icon_detector_missing_ultralytics_raises(tmp_path, monkeypatch):
    # 造一个存在的权重文件，但让 ultralytics 导入失败
    weights = tmp_path / "model.pt"
    weights.write_bytes(b"fake")
    det = IconDetector(weights_path=str(weights))

    import builtins
    real_import = builtins.__import__

    def fake_import(name, *args, **kwargs):
        if name == "ultralytics":
            raise ImportError("no ultralytics")
        return real_import(name, *args, **kwargs)

    monkeypatch.setattr(builtins, "__import__", fake_import)
    with pytest.raises(RuntimeError) as exc:
        det.detect(img := Image.new("RGB", (50, 50), color="white"))
    assert "ultralytics" in str(exc.value)
```

- [ ] **Step 2: 运行确认失败**

Run: `pytest tests/test_icon_detect.py::test_icon_detector_missing_weights_raises -v`
Expected: FAIL（`IconDetector` 不存在）

- [ ] **Step 3: 在 icon_detect.py 追加 IconDetector**

```python
# src/agent_controller/perception/detectors/icon_detect.py (append)


class IconDetector:
    """YOLOv8 (OmniParser icon_detect) wrapper with lazy loading.

    Loads ``weights/icon_detect/model.pt`` on first ``detect`` call. Requires
    the ``ultralytics`` package; raises a clear RuntimeError when the package
    or weights are missing.
    """

    def __init__(self, weights_path: str, device: str = "cpu", conf: float = 0.05):
        self.weights_path = weights_path
        self.device = device
        self.conf = conf
        self._model: Optional[object] = None

    def _load(self) -> object:
        if not os.path.exists(self.weights_path):
            raise RuntimeError(
                f"icon_detect weights not found at {self.weights_path}. "
                "Run scripts/download_omniparser_weights.py first."
            )
        try:
            from ultralytics import YOLO
        except ImportError as exc:
            raise RuntimeError(
                "ultralytics is required for the OmniParser detector backend. "
                "Install it with `pip install ultralytics`, or use "
                "DETECTOR_BACKEND=opencv as a fallback."
            ) from exc
        return YOLO(self.weights_path)

    def detect(self, image: Image.Image) -> List[Detection]:
        if self._model is None:
            self._model = self._load()
        img_w, img_h = image.size
        results = self._model.predict(
            image, conf=self.conf, device=self.device, verbose=False
        )
        detections: List[Detection] = []
        for r in results:
            boxes = getattr(r, "boxes", None)
            if boxes is None:
                continue
            for box in boxes:
                # ultralytics 提供归一化 xyxy: box.xyxyn -> tensor shape (1,4)
                xyxy = tuple(float(v) for v in box.xyxyn[0].tolist())
                conf = float(box.conf[0]) if box.conf is not None else 0.0
                detections.append(
                    Detection(
                        bbox=_yolo_xyxy_to_bbox(xyxy, img_w, img_h),
                        confidence=conf,
                    )
                )
        return detections
```

- [ ] **Step 4: 运行确认通过**

Run: `pytest tests/test_icon_detect.py -v`
Expected: PASS（坐标换算 4 个 + 错误处理 2 个）

- [ ] **Step 5: 在 requirements.txt 增加 ultralytics**

在 `opencv-python>=4.8.0` 之后插入：

```text
ultralytics>=8.0.0
```

- [ ] **Step 6: 提交**

```bash
git add src/agent_controller/perception/detectors/icon_detect.py tests/test_icon_detect.py requirements.txt
git commit -m "feat: IconDetector（YOLOv8 懒加载 + 清晰错误）"
```

---

### Task 3: IconCaptioner（Florence-2 包装，懒加载 + 兼容性处理）

**Files:**
- Create: `src/agent_controller/perception/detectors/icon_caption.py`
- Create: `tests/test_icon_caption.py`

- [ ] **Step 1: 写失败测试**

```python
# tests/test_icon_caption.py
import pytest
from PIL import Image
from agent_controller.perception.detectors.icon_caption import IconCaptioner


def test_captioner_missing_weights_raises(tmp_path):
    cap = IconCaptioner(weights_path=str(tmp_path / "nope"))
    img = Image.new("RGB", (100, 100), color="white")
    with pytest.raises(RuntimeError) as exc:
        cap.caption(img, [(10, 10, 20, 20)])
    assert "download_omniparser_weights" in str(exc.value)


def test_captioner_empty_bboxes_returns_empty(tmp_path):
    # 没有 bbox 时不应触发模型加载，直接返回空
    cap = IconCaptioner(weights_path=str(tmp_path / "nope"))
    img = Image.new("RGB", (100, 100), color="white")
    assert cap.caption(img, []) == []
```

- [ ] **Step 2: 运行确认失败**

Run: `pytest tests/test_icon_caption.py -v`
Expected: FAIL（模块不存在）

- [ ] **Step 3: 实现 icon_caption.py**

```python
# src/agent_controller/perception/detectors/icon_caption.py
import logging
import os
from typing import List, Optional, Tuple

from PIL import Image

logger = logging.getLogger(__name__)

_CAPTION_PROMPT = "<CAPTION>"


class IconCaptioner:
    """Florence-2 (OmniParser icon_caption) wrapper with lazy loading.

    Loads ``weights/icon_caption_florence`` on first ``caption`` call.
    Florence-2 is a trust_remote_code model; we force ``attn_implementation=
    "sdpa"`` to avoid a hard flash_attn dependency on Python 3.13.
    """

    def __init__(self, weights_path: str, device: str = "cpu"):
        self.weights_path = weights_path
        self.device = device
        self._model: Optional[object] = None
        self._processor: Optional[object] = None

    def _load(self) -> None:
        if not os.path.exists(self.weights_path):
            raise RuntimeError(
                f"icon_caption weights not found at {self.weights_path}. "
                "Run scripts/download_omniparser_weights.py first."
            )
        try:
            import torch
            from transformers import AutoModelForCausalLM, AutoProcessor
        except ImportError as exc:
            raise RuntimeError(
                "transformers and torch are required for OmniParser captioning. "
                "Install them, or disable captioning via "
                "OMNIPARSER_ENABLE_CAPTION=false."
            ) from exc

        dtype = torch.float16 if self.device == "cuda" else torch.float32
        self._model = AutoModelForCausalLM.from_pretrained(
            self.weights_path,
            trust_remote_code=True,
            attn_implementation="sdpa",
            torch_dtype=dtype,
        ).to(self.device)
        self._processor = AutoProcessor.from_pretrained(
            self.weights_path, trust_remote_code=True
        )

    def caption(
        self, image: Image.Image, bboxes: List[Tuple[int, int, int, int]]
    ) -> List[str]:
        """Return a functional caption for each (left, top, width, height) bbox."""
        if not bboxes:
            return []
        if self._model is None:
            self._load()

        captions: List[str] = []
        for (left, top, w, h) in bboxes:
            crop = image.crop((left, top, left + w, top + h))
            captions.append(self._caption_one(crop))
        return captions

    def _caption_one(self, crop: Image.Image) -> str:
        import torch

        inputs = self._processor(
            text=_CAPTION_PROMPT, images=crop, return_tensors="pt"
        ).to(self.device)
        with torch.no_grad():
            generated_ids = self._model.generate(
                input_ids=inputs["input_ids"],
                pixel_values=inputs["pixel_values"],
                max_new_tokens=64,
                num_beams=1,
                do_sample=False,
            )
        text = self._processor.batch_decode(
            generated_ids, skip_special_tokens=True
        )[0]
        return text.strip()
```

- [ ] **Step 4: 运行确认通过**

Run: `pytest tests/test_icon_caption.py -v`
Expected: PASS

- [ ] **Step 5: 提交**

```bash
git add src/agent_controller/perception/detectors/icon_caption.py tests/test_icon_caption.py
git commit -m "feat: IconCaptioner（Florence-2 懒加载 + sdpa 兼容）"
```

---

### Task 4: config 增加 omniparser 三项

**Files:**
- Modify: `src/agent_controller/config.py`
- Modify: `.env.example`
- Modify: `tests/test_config.py`

- [ ] **Step 1: 追加失败测试**

```python
# tests/test_config.py (append)
def test_omniparser_defaults():
    s = Settings()
    assert s.omniparser_weights_dir == "weights"
    assert s.omniparser_enable_caption is False
    assert s.omniparser_device == "auto"
```

- [ ] **Step 2: 运行确认失败**

Run: `pytest tests/test_config.py::test_omniparser_defaults -v`
Expected: FAIL（字段不存在）

- [ ] **Step 3: 修改 config.py**

在 `Settings` 类的 OCR 段之后、Logging 段之前插入：

```python
    # OmniParser
    omniparser_weights_dir: str = "weights"
    omniparser_enable_caption: bool = False
    omniparser_device: Literal["auto", "cuda", "cpu"] = "auto"
```

- [ ] **Step 4: 修改 .env.example**

在 `OCR_BACKEND=easyocr` 之后追加：

```text

# OmniParser（仅当 DETECTOR_BACKEND=omniparser 时使用）
OMNIPARSER_WEIGHTS_DIR=weights
OMNIPARSER_ENABLE_CAPTION=false
OMNIPARSER_DEVICE=auto
```

- [ ] **Step 5: 运行确认通过**

Run: `pytest tests/test_config.py -v`
Expected: PASS

- [ ] **Step 6: 提交**

```bash
git add src/agent_controller/config.py .env.example tests/test_config.py
git commit -m "feat: config 增加 omniparser 三项"
```

---

### Task 5: OmniParserDetector 编排（重写骨架）

**Files:**
- Modify: `src/agent_controller/perception/detectors/omniparser.py`
- Create: `tests/test_omniparser.py`

- [ ] **Step 1: 写失败测试（mock 两个子模型，验证编排）**

```python
# tests/test_omniparser.py
from PIL import Image
from agent_controller.perception.detector import UIElement
from agent_controller.perception.detectors.icon_detect import Detection
from agent_controller.perception.detectors.omniparser import OmniParserDetector


class _FakeDetector:
    def __init__(self, detections):
        self._d = detections

    def detect(self, image):
        return list(self._d)


class _FakeCaptioner:
    def __init__(self, captions=None, raises=False):
        self._c = captions or []
        self._raises = raises

    def caption(self, image, bboxes):
        if self._raises:
            raise RuntimeError("florence boom")
        return list(self._c)


def _img():
    return Image.new("RGB", (200, 200), color="white")


def test_detect_without_caption_returns_icons_no_text():
    det = OmniParserDetector(enable_caption=False)
    det._detector = _FakeDetector([Detection(bbox=(10, 10, 20, 20), confidence=0.8)])
    elements = det.detect(_img())
    assert len(elements) == 1
    assert elements[0].type == "icon"
    assert elements[0].bbox == (10, 10, 20, 20)
    assert elements[0].confidence == 0.8
    assert elements[0].text == ""


def test_detect_with_caption_sets_text():
    det = OmniParserDetector(enable_caption=True)
    det._detector = _FakeDetector([Detection(bbox=(10, 10, 20, 20), confidence=0.8)])
    det._captioner = _FakeCaptioner(captions=["关闭窗口"])
    elements = det.detect(_img())
    assert elements[0].text == "关闭窗口"


def test_caption_failure_degrades_to_no_text():
    det = OmniParserDetector(enable_caption=True)
    det._detector = _FakeDetector([Detection(bbox=(10, 10, 20, 20), confidence=0.8)])
    det._captioner = _FakeCaptioner(raises=True)
    elements = det.detect(_img())
    # 描述失败软降级：仍返回检测元素，text 为空
    assert len(elements) == 1
    assert elements[0].text == ""


def test_no_detections_returns_empty():
    det = OmniParserDetector(enable_caption=True)
    det._detector = _FakeDetector([])
    det._captioner = _FakeCaptioner(captions=[])
    assert det.detect(_img()) == []
```

- [ ] **Step 2: 运行确认失败**

Run: `pytest tests/test_omniparser.py -v`
Expected: FAIL（现有骨架的 `OmniParserDetector` 无 `_detector`/`_captioner`/`enable_caption`）

- [ ] **Step 3: 重写 omniparser.py**

```python
# src/agent_controller/perception/detectors/omniparser.py
import logging
import os
from typing import List, Optional

from PIL import Image

from agent_controller.perception.detector import BaseDetector, UIElement
from agent_controller.perception.detectors.icon_caption import IconCaptioner
from agent_controller.perception.detectors.icon_detect import IconDetector

logger = logging.getLogger(__name__)


def _resolve_device(device: str) -> str:
    """Resolve "auto" to cuda when available, else cpu."""
    if device != "auto":
        return device
    try:
        import torch

        if torch.cuda.is_available():
            return "cuda"
    except Exception:  # noqa: BLE001
        pass
    return "cpu"


class OmniParserDetector(BaseDetector):
    """OmniParser v2 detector: YOLOv8 icon_detect + optional Florence-2 caption.

    Detection (YOLO) is always run; captioning (Florence-2) is optional and,
    if it fails, degrades to detection-only rather than failing the whole call.
    """

    def __init__(
        self,
        weights_dir: Optional[str] = None,
        enable_caption: Optional[bool] = None,
        device: Optional[str] = None,
    ):
        from agent_controller.config import settings

        weights_dir = weights_dir if weights_dir is not None else settings.omniparser_weights_dir
        self.enable_caption = (
            enable_caption if enable_caption is not None else settings.omniparser_enable_caption
        )
        resolved = _resolve_device(device or settings.omniparser_device)

        det_weights = os.path.join(weights_dir, "icon_detect", "model.pt")
        cap_weights = os.path.join(weights_dir, "icon_caption_florence")

        self._detector = IconDetector(weights_path=det_weights, device=resolved)
        self._captioner = IconCaptioner(weights_path=cap_weights, device=resolved)

    def detect(self, image: Image.Image) -> List[UIElement]:
        detections = self._detector.detect(image)
        if not detections:
            return []

        captions: List[str] = []
        if self.enable_caption:
            try:
                captions = self._captioner.caption(
                    image, [d.bbox for d in detections]
                )
            except Exception as exc:  # noqa: BLE001 - caption is best-effort
                logger.warning("Florence-2 captioning failed (%s); degrading to detection-only", exc)
                captions = []

        elements: List[UIElement] = []
        for i, d in enumerate(detections):
            text = captions[i] if i < len(captions) else ""
            elements.append(
                UIElement(type="icon", bbox=d.bbox, confidence=d.confidence, text=text)
            )
        return elements
```

- [ ] **Step 4: 运行确认通过**

Run: `pytest tests/test_omniparser.py -v`
Expected: PASS（4 个编排测试）

- [ ] **Step 5: 确认工厂仍可用**

Run: `pytest tests/test_detectors.py -v`
Expected: PASS（`get_detector` 等不受影响）

- [ ] **Step 6: 提交**

```bash
git add src/agent_controller/perception/detectors/omniparser.py tests/test_omniparser.py
git commit -m "feat: OmniParserDetector 编排（YOLO + 可选 Florence-2 + 软降级）"
```

---

### Task 6: 权重下载脚本

**Files:**
- Create: `scripts/download_omniparser_weights.py`
- Modify: `requirements.txt`

- [ ] **Step 1: 在 requirements.txt 增加 huggingface_hub**

在 `ultralytics>=8.0.0` 之后插入：

```text
huggingface_hub>=0.20.0
```

- [ ] **Step 2: 实现下载脚本**

```python
# scripts/download_omniparser_weights.py
"""Download OmniParser v2 weights into the local weights/ directory.

Usage:
    python scripts/download_omniparser_weights.py [--weights-dir weights]

Downloads icon_detect (YOLOv8, AGPL) and icon_caption (Florence-2, MIT) from
microsoft/OmniParser-v2.0, and renames the caption folder to
icon_caption_florence as the inference code expects.
"""
import argparse
import os
import shutil


REPO_ID = "microsoft/OmniParser-v2.0"
_FILES = [
    "icon_detect/train_args.yaml",
    "icon_detect/model.pt",
    "icon_detect/model.yaml",
    "icon_caption/config.json",
    "icon_caption/generation_config.json",
    "icon_caption/model.safetensors",
]


def main() -> None:
    parser = argparse.ArgumentParser(description="Download OmniParser v2 weights")
    parser.add_argument("--weights-dir", default="weights")
    args = parser.parse_args()

    from huggingface_hub import hf_hub_download

    for f in _FILES:
        print(f"Downloading {f} ...")
        hf_hub_download(repo_id=REPO_ID, filename=f, local_dir=args.weights_dir)

    # 推理代码期望 caption 目录名为 icon_caption_florence
    src = os.path.join(args.weights_dir, "icon_caption")
    dst = os.path.join(args.weights_dir, "icon_caption_florence")
    if os.path.isdir(src):
        if os.path.isdir(dst):
            shutil.rmtree(dst)
        shutil.move(src, dst)
        print(f"Renamed {src} -> {dst}")

    print("Done. Weights are in", args.weights_dir)


if __name__ == "__main__":
    main()
```

- [ ] **Step 3: 冒烟验证脚本可解析参数（不实际下载）**

Run: `python scripts/download_omniparser_weights.py --help`
Expected: 打印 usage，退出码 0

- [ ] **Step 4: 提交**

```bash
git add scripts/download_omniparser_weights.py requirements.txt
git commit -m "feat: OmniParser 权重下载脚本"
```

---

### Task 7: 集成测试（需权重，默认 skip）

**Files:**
- Modify: `tests/test_omniparser.py`
- Modify: `pyproject.toml`

- [ ] **Step 1: 在 pyproject.toml 注册 integration marker**

在 `[tool.pytest.ini_options]` 段内（若无则新建）加入：

```toml
[tool.pytest.ini_options]
markers = [
    "integration: tests that require OmniParser weights and real models (deselect with '-m \"not integration\"')",
]
```

注意：若该段已存在其他键（如 `pythonpath`），只追加 `markers`，不要覆盖既有键。

- [ ] **Step 2: 在 tests/test_omniparser.py 追加集成测试**

```python
# tests/test_omniparser.py (append)
import os
import pytest

from agent_controller.config import settings


def _weights_present() -> bool:
    base = settings.omniparser_weights_dir
    det = os.path.join(base, "icon_detect", "model.pt")
    cap = os.path.join(base, "icon_caption_florence")
    return os.path.exists(det) and os.path.isdir(cap)


@pytest.mark.integration
@pytest.mark.skipif(not _weights_present(), reason="OmniParser weights not downloaded")
def test_real_yolo_detection_returns_boxes():
    from PIL import ImageDraw
    from agent_controller.perception.detectors.omniparser import OmniParserDetector

    img = Image.new("RGB", (640, 480), color="white")
    draw = ImageDraw.Draw(img)
    # 画几个类似按钮的方块
    draw.rectangle([50, 50, 180, 110], fill="lightgray", outline="black", width=2)
    draw.rectangle([250, 200, 380, 260], fill="lightgray", outline="black", width=2)

    det = OmniParserDetector(enable_caption=False)
    elements = det.detect(img)
    assert isinstance(elements, list)
    assert all(e.type == "icon" for e in elements)


@pytest.mark.integration
@pytest.mark.skipif(not _weights_present(), reason="OmniParser weights not downloaded")
def test_real_florence2_caption_runs_on_python_313():
    # Florence-2 兼容性自检：在本机真实加载并对一张小图生成描述
    from agent_controller.perception.detectors.icon_caption import IconCaptioner
    from agent_controller.perception.detectors.omniparser import _resolve_device

    cap = IconCaptioner(
        weights_path=os.path.join(
            settings.omniparser_weights_dir, "icon_caption_florence"
        ),
        device=_resolve_device("auto"),
    )
    img = Image.new("RGB", (64, 64), color="white")
    results = cap.caption(img, [(0, 0, 64, 64)])
    assert len(results) == 1
    assert isinstance(results[0], str)
```

- [ ] **Step 3: 确认单元测试仍默认跑、集成测试被 skip**

Run: `pytest tests/test_omniparser.py -v`
Expected: 4 个编排单测 PASS；2 个集成测试 SKIPPED（无权重）

- [ ] **Step 4: 确认 marker 生效**

Run: `pytest -m "not integration" -q`
Expected: 全量单测 PASS，集成测试不被收集

- [ ] **Step 5: 提交**

```bash
git add tests/test_omniparser.py pyproject.toml
git commit -m "test: OmniParser 集成测试（需权重，默认 skip）"
```

---

### Task 8: 文档更新

**Files:**
- Modify: `README.md`
- Modify: `docs/superpowers/specs/2026-06-18-desktop-agent-design.md`

- [ ] **Step 1: 更新 README 元素检测说明**

把 README 技术栈中「元素检测」一行替换为：

```markdown
- **元素检测**：OpenCV 启发式（默认，零模型依赖）/ OmniParser（YOLOv8 检测 + 可选 Florence-2 描述，需 `python scripts/download_omniparser_weights.py` 下载权重）/ mock；通过 `DETECTOR_BACKEND` 切换
```

并在「配置项」表追加三行：

```markdown
| `OMNIPARSER_WEIGHTS_DIR` | `weights` | OmniParser 权重目录 |
| `OMNIPARSER_ENABLE_CAPTION` | `false` | 是否启用 Florence-2 功能描述 |
| `OMNIPARSER_DEVICE` | `auto` | `auto` / `cuda` / `cpu` |
```

并把「路线图」中 OmniParser 相关行更新为：

```markdown
- [x] OmniParser 真实推理映射（YOLOv8 + 可选 Florence-2）
```

- [ ] **Step 2: 更新设计文档 §8.3**

在 `docs/superpowers/specs/2026-06-18-desktop-agent-design.md` §8.3 中，把：

```markdown
- [ ] **OmniParser 真实推理映射**：当前为懒加载骨架 + 清晰降级错误，待接入权重与输出映射。
```

替换为：

```markdown
- [x] **OmniParser 真实推理映射**：已接入 YOLOv8 检测 + 可选 Florence-2 描述（2026-06-20），权重经 `scripts/download_omniparser_weights.py` 下载。
```

- [ ] **Step 3: 提交**

```bash
git add README.md docs/superpowers/specs/2026-06-18-desktop-agent-design.md
git commit -m "docs: 更新 README 与设计文档（OmniParser 推理已接入）"
```

---

## 自我审查

### Spec 覆盖检查

| Spec 要求 | 对应 Task |
|-----------|-----------|
| 三组件拆分（icon_detect / icon_caption / omniparser） | Task 1-3, 5 |
| 坐标换算纯函数 | Task 1 |
| YOLOv8 懒加载 + 错误处理 | Task 2 |
| Florence-2 懒加载 + sdpa 兼容 | Task 3 |
| config 三项 | Task 4 |
| 编排 + caption 开关 + 软降级 | Task 5 |
| 权重下载脚本 | Task 6 |
| 单元测试（mock，进 CI） | Task 1-5 |
| 集成测试（需权重，默认 skip）+ Florence-2 3.13 自检 | Task 7 |
| 依赖变更（ultralytics, huggingface_hub） | Task 2, 6 |
| 文档 | Task 8 |
| 不改感知/表示/执行层 | 全程遵守（OmniParser 只作 get_detector 后端） |

### Placeholder 扫描

- 无 TBD/TODO。所有步骤含完整代码或精确命令。
- 错误处理均为具体实现（带提示文案），非「add error handling」式占位。

### 类型一致性

- `Detection(bbox=(left,top,width,height), confidence)` 在 Task 1 定义，Task 2/5 一致使用。
- `_yolo_xyxy_to_bbox(xyxy, img_w, img_h)` 在 Task 1 定义，Task 2 调用一致。
- `IconDetector(weights_path, device, conf).detect(image) -> List[Detection]` Task 2 定义，Task 5 用 `_detector.detect`。
- `IconCaptioner(weights_path, device).caption(image, bboxes) -> List[str]` Task 3 定义，Task 5 用 `_captioner.caption`。
- `OmniParserDetector(weights_dir, enable_caption, device)` Task 5 定义；测试通过直接赋值 `_detector`/`_captioner` 注入 mock，与实现的属性名一致。
- `UIElement(type="icon", bbox, confidence, text)` 全程与既有 `UIElement` 签名一致。

### 风险备注

- Task 5 的 `OmniParserDetector.__init__` 在构造时即创建 `IconDetector`/`IconCaptioner`（但它们懒加载，不触发模型下载），因此 mock 测试可直接覆盖 `_detector`/`_captioner` 属性。
- Task 7 集成测试依赖真实权重；无权重环境自动 skip，不影响 CI。
- Florence-2 在 Python 3.13 的真实兼容性由 Task 7 的自检测试验证；若失败需在 Task 3 的 `_load`/`_caption_one` 就地适配（如 processor 调用方式），这是预期的实现期工作。
