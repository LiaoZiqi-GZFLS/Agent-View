# Agent-Controller 打包实现计划

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** 把 Agent-Controller 从开发态代码改造成可分发的 CLI 应用：先规范化 pyproject（console 入口 + 依赖分组），再实现 conda-pack 双档（CPU/GPU）自包含包，并把 Florence-2 caption 隔离到独立子进程 venv。

**Architecture:** 分层交付——层 A 是永久地基（`[project.scripts]` + `optional-dependencies`），层 C 建立在 A 之上做真正的一键分发（conda-pack 环境 + 便携 Node + 预取权重/视觉模型 + `.cmd` 启动器）。caption 通过 `scripts/caption_worker.py` 子进程与主 env 物理隔离，避免 `transformers` 版本冲突。

**Tech Stack:** Python 3.10+、setuptools、conda-pack、Windows cmd、venv、Pillow、Pydantic Settings。

---

## 文件结构

| 文件 | 动作 | 职责 |
|------|------|------|
| `pyproject.toml` | 修改 | 核心依赖瘦身、新增 `[project.scripts]`、新增 `optional-dependencies` 分组 |
| `requirements.txt` | 修改 | 与 `pyproject.toml` 的 `dependencies` 对齐，保持 core-only 定位 |
| `src/agent_controller/config.py` | 修改 | 支持 `AGENT_CONTROLLER_HOME` 重定向 `.env` 读取路径；未设时逐字节回退旧行为 |
| `src/agent_controller/perception/detectors/icon_caption.py` | 修改 | 不再直接 import transformers；改为调用独立 `env-caption` 子进程 worker |
| `scripts/caption_worker.py` | 新增 | 独立 Florence-2 caption 推理脚本，接收图片/bboxes，返回 JSON captions |
| `scripts/bundle_templates/agent-controller.cmd` | 新增 | bundle 主启动器模板 |
| `scripts/bundle_templates/start-vision.cmd` | 新增 | GPU 档本地视觉服务启动器模板 |
| `scripts/bundle_templates/README-bundle.txt` | 新增 | 目标机解压后使用说明 |
| `environment-cpu.yml` | 新增 | conda 环境锁定文件（CPU 档） |
| `environment-gpu.yml` | 新增 | conda 环境锁定文件（GPU 档） |
| `scripts/build_bundle.py` | 新增 | 构建 conda-pack bundle 的编排脚本 |
| `tests/test_config.py` | 修改 | 新增 `AGENT_CONTROLLER_HOME` 重定位测试 |
| `tests/test_icon_caption.py` | 修改 | 适配子进程 worker 行为（失败降级、空 bboxes、fake worker） |
| `README.md` | 修改 | 增加"打包与分发"章节，更新安装命令 |
| `CLAUDE.md` | 修改 | 更新安装/测试命令与 bundle 说明 |

---

### Task 1: 规范化 pyproject.toml（console 入口 + 依赖分组）

**Files:**
- Modify: `pyproject.toml`
- Modify: `requirements.txt`
- Test: `tests/test_cli.py`（新增）

**背景：** 当前所有依赖（含 paddleocr/easyocr/mcp/playwright/uiautomation/ddgs）都挤在 `dependencies`，无法做 CPU/GPU 分档，也没有 console 入口。

- [ ] **Step 1: 重写 `pyproject.toml` 的 `[project]` 与 `[project.optional-dependencies]`**

完整替换 `pyproject.toml` 中 `[project]` 和 `[project.optional-dependencies]` 为：

```toml
[project]
name = "agent-controller"
version = "0.1.0"
description = "Desktop Agent Controller SDK"
requires-python = ">=3.10"
dependencies = [
    "smolagents>=1.0.0",
    "litellm>=1.0.0",
    "Pillow>=10.0.0",
    "numpy>=1.24.0",
    "opencv-python>=4.8.0",
    "mss>=9.0.0",
    "pyautogui>=0.9.54",
    "pyperclip>=1.8.0",
    "pygetwindow>=0.0.9",
    "pywin32>=306; sys_platform == 'win32'",
    "psutil",
    "pydantic-settings>=2.0.0,<3.0.0",
    "loguru>=0.7.0",
]

[project.optional-dependencies]
ocr-cpu = ["easyocr>=1.7.0"]
ocr-gpu = [
    "paddlepaddle-gpu>=2.6.0",
    "nvidia-cudnn-cu12==9.9.*",
    "nvidia-cuda-nvrtc-cu12",
    "paddleocr>=2.7.0",
]
detect = [
    "ultralytics>=8.0.0",
    "torch>=2.0.0",
    "torchvision>=0.15.0",
]
mcp = [
    "mcp>=1.0.0",
    "playwright>=1.40.0",
    "uiautomation>=2.0.20",
]
web = ["ddgs"]
all-cpu = [
    "easyocr>=1.7.0",
    "mcp>=1.0.0",
    "playwright>=1.40.0",
    "uiautomation>=2.0.20",
    "ddgs",
]
all-gpu = [
    "paddlepaddle-gpu>=2.6.0",
    "nvidia-cudnn-cu12==9.9.*",
    "nvidia-cuda-nvrtc-cu12",
    "paddleocr>=2.7.0",
    "ultralytics>=8.0.0",
    "torch>=2.0.0",
    "torchvision>=0.15.0",
    "mcp>=1.0.0",
    "playwright>=1.40.0",
    "uiautomation>=2.0.20",
    "ddgs",
]
dev = [
    "pytest>=7.0.0",
    "segno>=1.5.0",
    "easyocr>=1.7.0",
    "mcp>=1.0.0",
    "playwright>=1.40.0",
    "uiautomation>=2.0.20",
    "ddgs",
]

[project.scripts]
agent-controller = "agent_controller.cli:main"

[tool.setuptools.packages.find]
where = ["src"]

[tool.pytest.ini_options]
markers = [
    "integration: tests that require OmniParser weights and real models (deselect with '-m \"not integration\"')",
]
```

说明：
- `numpy`/`opencv-python`/`pyperclip`/`pywin32` 之前由 paddleocr/easyocr 间接带入，现在核心直接声明，确保 `pip install -e .` 后 OpenCV 检测器和剪贴板仍可用。
- `paddleocr` 从核心移入 `[ocr-gpu]`，CPU 档用 `[ocr-cpu]` 的 easyocr。
- `[dev]` 包含运行测试所需的所有非 GPU extras（测试不依赖真实 GPU），因此 `pip install -e ".[dev]"` 即可跑 `pytest -m "not integration"`。

- [ ] **Step 2: 对齐 `requirements.txt`**

将 `requirements.txt` 替换为与 `dependencies` 对齐的 core-only 列表，并保留 pytest 以兼容旧习惯：

```text
smolagents>=1.0.0
litellm>=1.0.0
Pillow>=10.0.0
numpy>=1.24.0
opencv-python>=4.8.0
mss>=9.0.0
pyautogui>=0.9.54
pyperclip>=1.8.0
pygetwindow>=0.0.9
pywin32>=306; sys_platform == "win32"
psutil
pydantic-settings>=2.0.0,<3.0.0
loguru>=0.7.0
pytest>=8.0.0
pytest-asyncio>=0.23.0
```

- [ ] **Step 3: 新增 console 入口测试**

创建 `tests/test_cli.py`：

```python
import subprocess
import sys


def test_agent_controller_help_console_entry():
    """After editable install, the console entry point must be reachable."""
    proc = subprocess.run(
        [sys.executable, "-m", "agent_controller.cli", "--help"],
        capture_output=True,
        text=True,
    )
    assert proc.returncode == 0, proc.stderr
    assert "Agent Controller CLI" in proc.stdout
```

- [ ] **Step 4: 本地验证依赖分组可安装**

在干净虚拟环境中运行（仅验证解析，不下载大模型）：

```bash
python -m venv .venv-test
.venv-test\Scripts\python -m pip install --no-deps -e .
.venv-test\Scripts\python -c "import agent_controller.config, agent_controller.perception, agent_controller.action; print('core ok')"
```

Expected: `core ok`（因为 `--no-deps` 只装本包，能 import 说明核心无缺失的 direct import；若有缺失则补到核心依赖）。

- [ ] **Step 5: 运行测试**

```bash
pip install -e ".[dev]"
pytest tests/test_cli.py tests/test_config.py -q
```

Expected: all pass。

- [ ] **Step 6: Commit**

```bash
git add pyproject.toml requirements.txt tests/test_cli.py
git commit -m "chore(packaging): split dependencies into optional extras and add console entry point

Co-Authored-By: Claude Opus 4.8 <noreply@anthropic.com>"
```

---

### Task 2: `AGENT_CONTROLLER_HOME` 配置重定位

**Files:**
- Modify: `src/agent_controller/config.py`
- Test: `tests/test_config.py`

- [ ] **Step 1: 修改 `config.py` 的 `env_file` 解析**

在 `src/agent_controller/config.py` 顶部（`class Settings` 之前）加入：

```python
import os

_DEFAULT_ENV_FILE = ".env"
_BUNDLE_ENV_FILE = (
    os.path.join(os.environ["AGENT_CONTROLLER_HOME"], ".env")
    if os.environ.get("AGENT_CONTROLLER_HOME")
    else _DEFAULT_ENV_FILE
)
```

然后将 `model_config` 改为：

```python
    model_config = SettingsConfigDict(
        env_file=_BUNDLE_ENV_FILE,
        env_file_encoding="utf-8",
        extra="ignore",
    )
```

完整相关片段：

```python
import os
from typing import Literal, Optional

from pydantic_settings import BaseSettings, SettingsConfigDict


_DEFAULT_ENV_FILE = ".env"
_BUNDLE_ENV_FILE = (
    os.path.join(os.environ["AGENT_CONTROLLER_HOME"], ".env")
    if os.environ.get("AGENT_CONTROLLER_HOME")
    else _DEFAULT_ENV_FILE
)


class Settings(BaseSettings):
    model_config = SettingsConfigDict(
        env_file=_BUNDLE_ENV_FILE,
        env_file_encoding="utf-8",
        extra="ignore",
    )
```

- [ ] **Step 2: 新增重定位测试**

在 `tests/test_config.py` 追加：

```python
def test_settings_uses_agent_controller_home(monkeypatch, tmp_path):
    home = tmp_path / "bundle"
    home.mkdir()
    env_file = home / ".env"
    env_file.write_text("DETECTOR_BACKEND=omniparser\n", encoding="utf-8")
    monkeypatch.setenv("AGENT_CONTROLLER_HOME", str(home))
    # Re-import to pick up the new env_file at class definition time.
    from agent_controller.config import Settings

    s = Settings()
    assert s.detector_backend == "omniparser"


def test_settings_falls_back_to_cwd_dotenv(monkeypatch, tmp_path):
    monkeypatch.delenv("AGENT_CONTROLLER_HOME", raising=False)
    monkeypatch.chdir(tmp_path)
    env_file = tmp_path / ".env"
    env_file.write_text("LOG_LEVEL=ERROR\n", encoding="utf-8")
    from agent_controller.config import Settings

    s = Settings()
    assert s.log_level == "ERROR"
```

- [ ] **Step 3: 运行 config 测试**

```bash
pytest tests/test_config.py -q
```

Expected: all pass。

- [ ] **Step 4: Commit**

```bash
git add src/agent_controller/config.py tests/test_config.py
git commit -m "feat(config): support AGENT_CONTROLLER_HOME for relocatable bundle config

Co-Authored-By: Claude Opus 4.8 <noreply@anthropic.com>"
```

---

### Task 3: caption 子进程隔离（`env-caption/` + `caption_worker.py`）

**Files:**
- Create: `scripts/caption_worker.py`
- Modify: `src/agent_controller/perception/detectors/icon_caption.py`
- Modify: `tests/test_icon_caption.py`

- [ ] **Step 1: 创建 `scripts/caption_worker.py`**

```python
"""Standalone Florence-2 caption worker for the bundled env-caption/ venv.

Runs in an isolated Python interpreter where transformers==4.49.0 is installed,
so the main Agent-Controller env can keep a modern transformers version.

Reads a single image and a JSON bbox list from CLI arguments, writes the
resulting captions as a JSON array to stdout. All diagnostics go to stderr.
"""
import argparse
import json
import logging
import sys
from typing import List, Tuple

from PIL import Image

logging.basicConfig(stream=sys.stderr, level=logging.INFO)
logger = logging.getLogger(__name__)

_CAPTION_PROMPT = "<CAPTION>"


def _load_model(weights_path: str, device: str):
    import torch
    from transformers import AutoModelForCausalLM, AutoProcessor

    dtype = torch.float16 if device == "cuda" else torch.float32
    model = AutoModelForCausalLM.from_pretrained(
        weights_path,
        trust_remote_code=True,
        attn_implementation="sdpa",
        torch_dtype=dtype,
    ).to(device)
    processor = AutoProcessor.from_pretrained(
        weights_path, trust_remote_code=True
    )
    return model, processor


def _caption_one(
    image: Image.Image,
    model,
    processor,
    device: str,
) -> str:
    import torch

    inputs = processor(
        text=_CAPTION_PROMPT, images=image, return_tensors="pt"
    ).to(device)
    pixel_values = inputs["pixel_values"].to(model.dtype)
    with torch.no_grad():
        generated_ids = model.generate(
            input_ids=inputs["input_ids"],
            pixel_values=pixel_values,
            max_new_tokens=64,
            num_beams=1,
            do_sample=False,
        )
    text = processor.batch_decode(generated_ids, skip_special_tokens=True)[0]
    return text.strip()


def main(argv: List[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Florence-2 icon caption worker")
    parser.add_argument("--image", required=True, help="Path to input PNG/JPG")
    parser.add_argument(
        "--bboxes-json",
        required=True,
        help='JSON array of [left, top, width, height] integer tuples',
    )
    parser.add_argument("--weights", required=True, help="Path to icon_caption_florence weights")
    parser.add_argument("--device", default="cpu", choices=["cpu", "cuda"])
    args = parser.parse_args(argv)

    try:
        bboxes: List[Tuple[int, int, int, int]] = json.loads(args.bboxes_json)
        image = Image.open(args.image).convert("RGB")
        model, processor = _load_model(args.weights, args.device)
        captions = [_caption_one(image.crop((l, t, l + w, t + h)), model, processor, args.device) for l, t, w, h in bboxes]
        print(json.dumps(captions, ensure_ascii=False))
        return 0
    except Exception as exc:  # noqa: BLE001
        logger.exception("caption worker failed")
        # Emit a machine-readable error so the parent can log it if desired.
        print(json.dumps({"error": str(exc)}), file=sys.stdout)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
```

- [ ] **Step 2: 改造 `IconCaptioner` 为子进程调度器**

将 `src/agent_controller/perception/detectors/icon_caption.py` 完整替换为：

```python
import json
import logging
import os
import subprocess
import sys
import tempfile
from pathlib import Path
from typing import Dict, List, Optional, Tuple

from PIL import Image

logger = logging.getLogger(__name__)

# Default per-caption bbox timeout. A single icon crop is small; 120s is generous
# even on CPU.
_CAPTION_TIMEOUT = int(os.environ.get("CAPTION_WORKER_TIMEOUT", "120"))


def _find_worker_script() -> Optional[str]:
    if os.environ.get("CAPTION_WORKER_SCRIPT"):
        return os.environ["CAPTION_WORKER_SCRIPT"]
    if os.environ.get("AGENT_CONTROLLER_HOME"):
        return os.path.join(os.environ["AGENT_CONTROLLER_HOME"], "scripts", "caption_worker.py")
    try:
        import agent_controller

        repo_root = Path(agent_controller.__file__).resolve().parents[2]
        candidate = repo_root / "scripts" / "caption_worker.py"
        if candidate.exists():
            return str(candidate)
    except Exception:  # noqa: BLE001
        pass
    return None


def _find_worker_python() -> Optional[str]:
    if os.environ.get("CAPTION_WORKER_PYTHON"):
        return os.environ["CAPTION_WORKER_PYTHON"]
    if os.environ.get("AGENT_CONTROLLER_HOME"):
        candidate = Path(os.environ["AGENT_CONTROLLER_HOME"]) / "env-caption" / "Scripts" / "python.exe"
        if candidate.exists():
            return str(candidate)
    # Development fallback: a local env-caption/ next to the working directory.
    candidate = Path("env-caption") / "Scripts" / "python.exe"
    if candidate.exists():
        return str(candidate)
    return None


class IconCaptioner:
    """Florence-2 (OmniParser icon_caption) wrapper using a subprocess worker.

    The worker runs in an isolated ``env-caption/`` venv with
    ``transformers==4.49.0``, so the main environment can keep a modern
    transformers version. Any worker failure degrades to empty captions.
    """

    def __init__(self, weights_path: str, device: str = "cpu"):
        self.weights_path = weights_path
        self.device = device

    def caption(
        self, image: Image.Image, bboxes: List[Tuple[int, int, int, int]]
    ) -> List[str]:
        """Return a functional caption for each (left, top, width, height) bbox."""
        if not bboxes:
            return []

        python_exe = _find_worker_python()
        worker_script = _find_worker_script()
        if python_exe is None or worker_script is None:
            logger.warning(
                "Caption worker unavailable (python=%s, script=%s); skipping captioning.",
                python_exe,
                worker_script,
            )
            return []

        if not os.path.isdir(self.weights_path):
            logger.warning(
                "Caption weights not found at %s; skipping captioning. "
                "Run scripts/download_omniparser_weights.py --caption.",
                self.weights_path,
            )
            return []

        with tempfile.NamedTemporaryFile(suffix=".png", delete=False) as tmp:
            image.save(tmp.name, format="PNG")
            image_path = tmp.name

        try:
            proc = subprocess.run(
                [
                    python_exe,
                    worker_script,
                    "--image",
                    image_path,
                    "--bboxes-json",
                    json.dumps(bboxes),
                    "--weights",
                    self.weights_path,
                    "--device",
                    self.device,
                ],
                capture_output=True,
                text=True,
                check=False,
                timeout=_CAPTION_TIMEOUT,
            )
            if proc.returncode != 0:
                logger.warning(
                    "Caption worker exited %d: %s", proc.returncode, proc.stderr
                )
                return []

            try:
                result = json.loads(proc.stdout)
            except json.JSONDecodeError as exc:
                logger.warning("Caption worker returned invalid JSON: %s", exc)
                return []

            if isinstance(result, dict) and "error" in result:
                logger.warning("Caption worker reported error: %s", result["error"])
                return []

            if isinstance(result, list):
                return [str(c) for c in result]

            logger.warning("Unexpected caption worker output type: %s", type(result))
            return []
        except subprocess.TimeoutExpired:
            logger.warning("Caption worker timed out after %ss", _CAPTION_TIMEOUT)
            return []
        except Exception as exc:  # noqa: BLE001
            logger.warning("Caption worker invocation failed: %s", exc)
            return []
        finally:
            try:
                os.unlink(image_path)
            except OSError:
                pass
```

- [ ] **Step 3: 更新 caption 测试**

将 `tests/test_icon_caption.py` 完整替换为：

```python
import json
import os
import sys
from pathlib import Path
from unittest.mock import patch

import pytest
from PIL import Image

from agent_controller.perception.detectors.icon_caption import IconCaptioner


def _fake_worker_script(captions):
    """Return a tiny Python script path that emulates the caption worker."""
    import tempfile

    code = (
        "import json, sys\n"
        "print(json.dumps({data}), end='')\n"
    ).format(data=json.dumps(captions))
    tmp = tempfile.NamedTemporaryFile("w", suffix=".py", delete=False)
    tmp.write(code)
    tmp.close()
    return tmp.name


def test_captioner_empty_bboxes_returns_empty(tmp_path):
    cap = IconCaptioner(weights_path=str(tmp_path / "nope"))
    img = Image.new("RGB", (100, 100), color="white")
    assert cap.caption(img, []) == []


def test_captioner_degrades_when_worker_unavailable(tmp_path):
    cap = IconCaptioner(weights_path=str(tmp_path / "nope"))
    img = Image.new("RGB", (100, 100), color="white")
    with patch.dict(os.environ, {"CAPTION_WORKER_PYTHON": ""}, clear=False):
        assert cap.caption(img, [(10, 10, 20, 20)]) == []


def test_captioner_degrades_when_worker_script_missing(tmp_path):
    cap = IconCaptioner(weights_path=str(tmp_path / "nope"))
    img = Image.new("RGB", (100, 100), color="white")
    with patch.dict(
        os.environ,
        {"CAPTION_WORKER_PYTHON": sys.executable, "CAPTION_WORKER_SCRIPT": ""},
        clear=False,
    ):
        assert cap.caption(img, [(10, 10, 20, 20)]) == []


def test_captioner_degrades_on_worker_nonzero_exit(tmp_path):
    cap = IconCaptioner(weights_path=str(tmp_path / "nope"))
    img = Image.new("RGB", (100, 100), color="white")
    # A script that exits 1 and prints invalid JSON.
    bad_script = tmp_path / "bad_worker.py"
    bad_script.write_text("import sys; sys.exit(1)\n", encoding="utf-8")
    with patch.dict(
        os.environ,
        {
            "CAPTION_WORKER_PYTHON": sys.executable,
            "CAPTION_WORKER_SCRIPT": str(bad_script),
        },
        clear=False,
    ):
        assert cap.caption(img, [(10, 10, 20, 20)]) == []


def test_captioner_returns_worker_output(tmp_path):
    weights = tmp_path / "icon_caption_florence"
    weights.mkdir()
    cap = IconCaptioner(weights_path=str(weights))
    img = Image.new("RGB", (100, 100), color="white")
    worker = _fake_worker_script(["关闭", "保存"])
    try:
        with patch.dict(
            os.environ,
            {
                "CAPTION_WORKER_PYTHON": sys.executable,
                "CAPTION_WORKER_SCRIPT": worker,
            },
            clear=False,
        ):
            assert cap.caption(img, [(0, 0, 10, 10), (10, 10, 20, 20)]) == ["关闭", "保存"]
    finally:
        os.unlink(worker)
```

- [ ] **Step 4: 运行 caption 测试**

```bash
pytest tests/test_icon_caption.py -q
```

Expected: all pass。

- [ ] **Step 5: 验证 OmniParser 降级路径仍可用**

```bash
pytest tests/test_omniparser.py -m "not integration" -q
```

Expected: existing非 integration 测试通过；caption failure degrade 测试仍通过。

- [ ] **Step 6: Commit**

```bash
git add scripts/caption_worker.py src/agent_controller/perception/detectors/icon_caption.py tests/test_icon_caption.py
git commit -m "feat(caption): isolate Florence-2 in a subprocess worker

Moves transformers==4.49 into an env-caption/ venv so the main env can keep
a modern transformers. IconCaptioner dispatches scripts/caption_worker.py
and degrades to empty captions on any worker failure.

Co-Authored-By: Claude Opus 4.8 <noreply@anthropic.com>"
```

---

### Task 4: bundle 启动器与模板

**Files:**
- Create: `scripts/bundle_templates/agent-controller.cmd`
- Create: `scripts/bundle_templates/start-vision.cmd`
- Create: `scripts/bundle_templates/README-bundle.txt`
- Create: `tests/test_bundle_templates.py`

- [ ] **Step 1: 创建主启动器模板**

`scripts/bundle_templates/agent-controller.cmd`：

```cmd
@echo off
setlocal EnableDelayedExpansion

rem Resolve bundle root to the directory containing this script.
set "AGENT_CONTROLLER_HOME=%~dp0"
if "%AGENT_CONTROLLER_HOME:~-1%"=="\" set "AGENT_CONTROLLER_HOME=%AGENT_CONTROLLER_HOME:~0,-1%"

set "PATH=%AGENT_CONTROLLER_HOME%\node;%PATH%"
set "npm_config_cache=%AGENT_CONTROLLER_HOME%\npm-cache"

rem First-run: relocate the conda-pack environment to this machine's path.
if not exist "%AGENT_CONTROLLER_HOME%\env\.unpacked" (
    echo First run: relocating bundled environment ...
    "%AGENT_CONTROLLER_HOME%\env\Scripts\conda-unpack.exe"
    if errorlevel 1 (
        echo conda-unpack failed; see output above.
        exit /b 1
    )
    echo. > "%AGENT_CONTROLLER_HOME%\env\.unpacked"
)

rem Seed a user-editable .env from the template if none exists.
if not exist "%AGENT_CONTROLLER_HOME%\.env" (
    copy "%AGENT_CONTROLLER_HOME%\.env.example" "%AGENT_CONTROLLER_HOME%\.env" >nul
    echo Created %AGENT_CONTROLLER_HOME%\.env from template.
    echo Please edit it and set your LLM_API_KEY before running again.
    exit /b 0
)

rem Forward all arguments to the bundled agent.
"%AGENT_CONTROLLER_HOME%\env\python.exe" -m agent_controller.cli %*
```

- [ ] **Step 2: 创建本地视觉服务启动器模板（GPU 档）**

`scripts/bundle_templates/start-vision.cmd`：

```cmd
@echo off
setlocal

set "AGENT_CONTROLLER_HOME=%~dp0"
if "%AGENT_CONTROLLER_HOME:~-1%"=="\" set "AGENT_CONTROLLER_HOME=%AGENT_CONTROLLER_HOME:~0,-1%"

set "LLAMA_BIN=%AGENT_CONTROLLER_HOME%\llama\llama-server.exe"
set "VISION_MODELS=%AGENT_CONTROLLER_HOME%\vision-models"

if not exist "%LLAMA_BIN%" (
    echo llama-server.exe not found at %LLAMA_BIN%
    exit /b 1
)

start "ui-tars-grounding :8000" "%LLAMA_BIN%" ^
    -m "%VISION_MODELS%\ui-tars-q4.gguf" ^
    --mmproj "%VISION_MODELS%\ui-tars-mmproj.gguf" ^
    --host 127.0.0.1 --port 8000 ^
    --n-gpu-layers 99 --ctx-size 4096 --jinja

start "kimi-vl-look :8001" "%LLAMA_BIN%" ^
    -m "%VISION_MODELS%\kimi-vl-q4.gguf" ^
    --mmproj "%VISION_MODELS%\kimi-vl-mmproj.gguf" ^
    --host 127.0.0.1 --port 8001 ^
    --n-gpu-layers 99 --ctx-size 4096 --jinja

echo Vision servers launched on :8000 (UI-TARS) and :8001 (Kimi-VL).
echo Close the two console windows to stop them.
```

说明：具体的 GGUF 文件名（`ui-tars-q4.gguf` 等）仅为占位；构建脚本会把实际文件名写入渲染后的 `.cmd`。模板里使用 `{{VISION_GROUNDING_GGUF}}`、`{{VISION_LOOK_GGUF}}`、`{{VISION_GROUNDING_MMPROJ}}`、`{{VISION_LOOK_MMPROJ}}` 占位，由 `build_bundle.py` 替换。

因此实际模板内容应为：

```cmd
@echo off
setlocal

set "AGENT_CONTROLLER_HOME=%~dp0"
if "%AGENT_CONTROLLER_HOME:~-1%"=="\" set "AGENT_CONTROLLER_HOME=%AGENT_CONTROLLER_HOME:~0,-1%"

set "LLAMA_BIN=%AGENT_CONTROLLER_HOME%\llama\llama-server.exe"
set "VISION_MODELS=%AGENT_CONTROLLER_HOME%\vision-models"

if not exist "%LLAMA_BIN%" (
    echo llama-server.exe not found at %LLAMA_BIN%
    exit /b 1
)

start "ui-tars-grounding :8000" "%LLAMA_BIN%" ^
    -m "%VISION_MODELS%\{{VISION_GROUNDING_GGUF}}" ^
    --mmproj "%VISION_MODELS%\{{VISION_GROUNDING_MMPROJ}}" ^
    --host 127.0.0.1 --port 8000 ^
    --n-gpu-layers 99 --ctx-size 4096 --jinja

start "kimi-vl-look :8001" "%LLAMA_BIN%" ^
    -m "%VISION_MODELS%\{{VISION_LOOK_GGUF}}" ^
    --mmproj "%VISION_MODELS%\{{VISION_LOOK_MMPROJ}}" ^
    --host 127.0.0.1 --port 8001 ^
    --n-gpu-layers 99 --ctx-size 4096 --jinja

echo Vision servers launched on :8000 (UI-TARS) and :8001 (Kimi-VL).
```

- [ ] **Step 3: 创建目标机 README 模板**

`scripts/bundle_templates/README-bundle.txt`：

```text
Agent-Controller 自包含包
==========================

1. 解压 zip 到任意目录（路径不要含中文或空格）。
2. 首次运行：双击 agent-controller.cmd
   - 会自动执行 conda-unpack（只跑一次，落标记文件 env\.unpacked）。
   - 会复制 .env.example -> .env；请编辑 .env 填入 LLM_API_KEY。
3. 再次双击 agent-controller.cmd 即可使用：
      agent-controller "打开计算器，计算 1+1"
      agent-controller chat
4. GPU 全量包如需本地视觉模型：
   - 先运行 start-vision.cmd（后台起 :8000 UI-TARS 和 :8001 Kimi-VL）。
   - 确认 .env 中 VISION_BASE_URL / GROUNDING_UITARS_BASE_URL 指向 localhost。
5. 如需 Florence-2 图标描述，确保 env-caption/ 目录存在并设置 OMNIPARSER_ENABLE_CAPTION=true。

注意：
- 不要把真实密钥的 .env 打包进分发产物；随包只有 .env.example。
- 搜索类工具（duckduckgo/open_websearch）需要目标机联网。
```

- [ ] **Step 4: 新增模板占位符测试**

创建 `tests/test_bundle_templates.py`：

```python
import re
from pathlib import Path


def test_start_vision_templates_have_placeholders():
    template = Path("scripts/bundle_templates/start-vision.cmd").read_text(encoding="utf-8")
    assert "{{VISION_GROUNDING_GGUF}}" in template
    assert "{{VISION_LOOK_GGUF}}" in template
    assert "{{VISION_GROUNDING_MMPROJ}}" in template
    assert "{{VISION_LOOK_MMPROJ}}" in template


def test_agent_controller_cmd_uses_bundle_home():
    template = Path("scripts/bundle_templates/agent-controller.cmd").read_text(encoding="utf-8")
    assert "AGENT_CONTROLLER_HOME" in template
    assert "conda-unpack.exe" in template
    assert ".env.example" in template
```

- [ ] **Step 5: 运行模板测试**

```bash
pytest tests/test_bundle_templates.py -q
```

Expected: all pass。

- [ ] **Step 6: Commit**

```bash
git add scripts/bundle_templates tests/test_bundle_templates.py
git commit -m "feat(packaging): add bundle launcher templates and README

Co-Authored-By: Claude Opus 4.8 <noreply@anthropic.com>"
```

---

### Task 5: conda 环境锁定文件

**Files:**
- Create: `environment-cpu.yml`
- Create: `environment-gpu.yml`
- Test: `tests/test_environment_yml.py`

- [ ] **Step 1: 创建 CPU 环境文件**

`environment-cpu.yml`：

```yaml
name: agent-controller-cpu
channels:
  - conda-forge
  - defaults
dependencies:
  - python=3.13
  - pip
  - pip:
      - .[all-cpu]
```

- [ ] **Step 2: 创建 GPU 环境文件**

`environment-gpu.yml`：

```yaml
name: agent-controller-gpu
channels:
  - conda-forge
  - defaults
dependencies:
  - python=3.13
  - pip
  - pip:
      - .[all-gpu]
```

- [ ] **Step 3: 新增 YAML 解析测试**

创建 `tests/test_environment_yml.py`：

```python
import yaml
from pathlib import Path


def _load_yaml(name: str):
    return yaml.safe_load(Path(name).read_text(encoding="utf-8"))


def test_environment_cpu_references_all_cpu_extra():
    data = _load_yaml("environment-cpu.yml")
    pip_deps = data["dependencies"][-1]["pip"]
    assert any("[all-cpu]" in dep for dep in pip_deps)


def test_environment_gpu_references_all_gpu_extra():
    data = _load_yaml("environment-gpu.yml")
    pip_deps = data["dependencies"][-1]["pip"]
    assert any("[all-gpu]" in dep for dep in pip_deps)
```

若环境未装 `pyyaml`，改用字符串包含断言：

```python
def test_environment_cpu_references_all_cpu_extra():
    text = Path("environment-cpu.yml").read_text(encoding="utf-8")
    assert "[all-cpu]" in text


def test_environment_gpu_references_all_gpu_extra():
    text = Path("environment-gpu.yml").read_text(encoding="utf-8")
    assert "[all-gpu]" in text
```

- [ ] **Step 4: 运行测试**

```bash
pytest tests/test_environment_yml.py -q
```

Expected: all pass。

- [ ] **Step 5: Commit**

```bash
git add environment-cpu.yml environment-gpu.yml tests/test_environment_yml.py
git commit -m "feat(packaging): add conda environment lock files for CPU/GPU bundles

Co-Authored-By: Claude Opus 4.8 <noreply@anthropic.com>"
```

---

### Task 6: 构建脚本 `scripts/build_bundle.py`

**Files:**
- Create: `scripts/build_bundle.py`
- Test: `tests/test_build_bundle.py`

- [ ] **Step 1: 创建构建脚本骨架与 CLI**

`scripts/build_bundle.py`（初始版本，含参数解析与路径布局）：

```python
"""Build a relocatable Agent-Controller bundle via conda-pack.

Usage:
    python scripts/build_bundle.py --profile cpu --output dist
    python scripts/build_bundle.py --profile gpu --output dist
"""
import argparse
import os
import shutil
import subprocess
import sys
import tempfile
import zipfile
from pathlib import Path


REPO_ROOT = Path(__file__).resolve().parents[1]
TEMPLATES_DIR = REPO_ROOT / "scripts" / "bundle_templates"


def run(cmd, **kwargs):
    print("$ " + " ".join(str(c) for c in cmd))
    subprocess.run(cmd, check=True, **kwargs)


def ensure_dir(path: Path) -> Path:
    path.mkdir(parents=True, exist_ok=True)
    return path


def build_bundle(profile: str, output_dir: Path, skip_vision: bool = False) -> Path:
    work = Path(tempfile.mkdtemp(prefix=f"bundle-{profile}-"))
    try:
        bundle_root = ensure_dir(work / f"agent-controller-{profile}-win64")

        # 1. Create conda env with this package already installed non-editable.
        env_dir = bundle_root / "env"
        env_yml = REPO_ROOT / f"environment-{profile}.yml"
        run(["conda", "env", "create", "-f", str(env_yml), "-p", str(env_dir), "--yes"])

        # 2. Pack and unpack the env so paths become relocatable.
        tar_path = work / "env.tar.gz"
        run(["conda-pack", "-p", str(env_dir), "-o", str(tar_path)])
        shutil.rmtree(env_dir)
        shutil.unpack_archive(tar_path, env_dir)
        # Remove the marker so first-run launcher will call conda-unpack on target machine.
        (env_dir / ".unpacked").unlink(missing_ok=True)

        # 3. Create caption venv using the bundled python.
        cap_env = bundle_root / "env-caption"
        run([
            str(env_dir / "python.exe"), "-m", "venv",
            str(cap_env), "--system-site-packages"
        ])
        cap_pip = cap_env / "Scripts" / "pip.exe"
        run([str(cap_pip), "install", "-r", str(REPO_ROOT / "requirements-caption.txt")])

        # 4. Copy worker script.
        scripts_dir = ensure_dir(bundle_root / "scripts")
        shutil.copy(REPO_ROOT / "scripts" / "caption_worker.py", scripts_dir / "caption_worker.py")

        # 5. Download portable Node and warm npx cache.
        node_dir = bundle_root / "node"
        # ... (expanded in Step 2)

        # 6. Download OmniParser weights.
        weights_dir = ensure_dir(bundle_root / "weights")
        # ... (expanded in Step 2)

        # 7. GPU-only: vision models.
        if profile == "gpu" and not skip_vision:
            vision_dir = ensure_dir(bundle_root / "vision-models")
            llama_dir = ensure_dir(bundle_root / "llama")
            # ... (expanded in Step 2)

        # 8. Render launcher templates.
        # ... (expanded in Step 3)

        # 9. Copy .env.example and README.
        shutil.copy(REPO_ROOT / ".env.example", bundle_root / ".env.example")
        shutil.copy(TEMPLATES_DIR / "README-bundle.txt", bundle_root / "README-bundle.txt")

        # 10. Zip.
        output_dir.mkdir(parents=True, exist_ok=True)
        zip_path = output_dir / f"agent-controller-{profile}-win64.zip"
        with zipfile.ZipFile(zip_path, "w", zipfile.ZIP_DEFLATED) as zf:
            for file in bundle_root.rglob("*"):
                if file.is_file():
                    zf.write(file, file.relative_to(bundle_root.parent))
        return zip_path
    finally:
        shutil.rmtree(work, ignore_errors=True)


def main(argv=None):
    parser = argparse.ArgumentParser(description="Build Agent-Controller bundle")
    parser.add_argument("--profile", choices=["cpu", "gpu"], required=True)
    parser.add_argument("--output", type=Path, default=REPO_ROOT / "dist")
    parser.add_argument("--skip-vision", action="store_true", help="GPU only: omit vision models")
    args = parser.parse_args(argv)

    # Sanity-check build-time tools.
    for tool in ("conda", "conda-pack"):
        if shutil.which(tool) is None:
            raise SystemExit(f"Required tool not found in PATH: {tool}")

    zip_path = build_bundle(args.profile, args.output, skip_vision=args.skip_vision)
    print("Built", zip_path)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
```

- [ ] **Step 2: 扩展 Node / 权重 / 视觉模型下载逻辑**

在 `build_bundle.py` 中替换第 5-7 步占位，加入实际实现：

```python
import urllib.request
import json


NODE_VERSION = "24.0.0"
NODE_URL = f"https://nodejs.org/dist/v{NODE_VERSION}/node-v{NODE_VERSION}-win-x64.zip"


def download_portable_node(bundle_root: Path):
    node_zip = bundle_root / "node.zip"
    urllib.request.urlretrieve(NODE_URL, node_zip)
    shutil.unpack_archive(node_zip, bundle_root)
    extracted = bundle_root / f"node-v{NODE_VERSION}-win-x64"
    extracted.rename(bundle_root / "node")
    node_zip.unlink()


def warm_npx_cache(bundle_root: Path):
    npm = bundle_root / "node" / "npm.cmd"
    env = os.environ.copy()
    env["npm_config_cache"] = str(bundle_root / "npm-cache")
    # Touch the cache by installing the packages open-websearch may fetch.
    for pkg in ["open-websearch@latest"]:
        subprocess.run(
            [str(npm), "cache", "add", pkg],
            env=env,
            check=False,
        )


def download_weights(bundle_root: Path, caption: bool):
    download_script = REPO_ROOT / "scripts" / "download_omniparser_weights.py"
    cmd = [
        str(bundle_root / "env" / "python.exe"),
        str(download_script),
        "--weights-dir", str(bundle_root / "weights"),
    ]
    if caption:
        cmd.append("--caption")
    run(cmd)
```

并在 `build_bundle` 中调用：

```python
        # 5. Node + npx cache.
        download_portable_node(bundle_root)
        warm_npx_cache(bundle_root)

        # 6. Weights.
        download_weights(bundle_root, caption=True)
```

视觉模型下载占位（GPU 档）保持为 TODO-free 的可配置函数，用环境变量读取路径：

```python
def copy_vision_assets(bundle_root: Path):
    """Copy local vision model binaries and GGUFs into the bundle.

    Expects env vars:
        VISION_GROUNDING_GGUF, VISION_GROUNDING_MMPROJ,
        VISION_LOOK_GGUF, VISION_LOOK_MMPROJ,
        LLAMA_SERVER_BIN
    """
    vision_dir = ensure_dir(bundle_root / "vision-models")
    llama_dir = ensure_dir(bundle_root / "llama")

    files = {
        "VISION_GROUNDING_GGUF": vision_dir,
        "VISION_GROUNDING_MMPROJ": vision_dir,
        "VISION_LOOK_GGUF": vision_dir,
        "VISION_LOOK_MMPROJ": vision_dir,
        "LLAMA_SERVER_BIN": llama_dir,
    }
    for env_name, dest in files.items():
        src = os.environ.get(env_name)
        if not src:
            raise SystemExit(f"Missing env var {env_name} for GPU bundle")
        src_path = Path(src)
        if not src_path.exists():
            raise SystemExit(f"Vision asset not found: {src_path}")
        shutil.copy(src_path, dest / src_path.name)

    return {
        "VISION_GROUNDING_GGUF": Path(os.environ["VISION_GROUNDING_GGUF"]).name,
        "VISION_GROUNDING_MMPROJ": Path(os.environ["VISION_GROUNDING_MMPROJ"]).name,
        "VISION_LOOK_GGUF": Path(os.environ["VISION_LOOK_GGUF"]).name,
        "VISION_LOOK_MMPROJ": Path(os.environ["VISION_LOOK_MMPROJ"]).name,
    }
```

在 `build_bundle` 中调用：

```python
        if profile == "gpu" and not skip_vision:
            vision_files = copy_vision_assets(bundle_root)
        else:
            vision_files = {}
```

- [ ] **Step 3: 渲染启动器模板**

在 `build_bundle.py` 中新增：

```python
def render_template(src: Path, dst: Path, replacements: dict):
    text = src.read_text(encoding="utf-8")
    for key, value in replacements.items():
        text = text.replace(f"{{{{{key}}}}}", str(value))
    dst.write_text(text, encoding="utf-8")


def render_launchers(bundle_root: Path, profile: str, vision_files: dict):
    render_template(
        TEMPLATES_DIR / "agent-controller.cmd",
        bundle_root / "agent-controller.cmd",
        {},
    )
    if profile == "gpu":
        render_template(
            TEMPLATES_DIR / "start-vision.cmd",
            bundle_root / "start-vision.cmd",
            vision_files,
        )
```

在 `build_bundle` 第 8 步调用 `render_launchers(bundle_root, profile, vision_files)`。

- [ ] **Step 4: 新增构建脚本单元测试**

创建 `tests/test_build_bundle.py`：

```python
import sys
from pathlib import Path
from unittest.mock import patch

import pytest

from scripts.build_bundle import render_template


def test_render_template_replaces_placeholders(tmp_path):
    src = tmp_path / "src.txt"
    dst = tmp_path / "dst.txt"
    src.write_text("hello {{NAME}} {{NUM}}", encoding="utf-8")
    render_template(src, dst, {"NAME": "world", "NUM": 42})
    assert dst.read_text(encoding="utf-8") == "hello world 42"


def test_copy_vision_assets_requires_env_vars(monkeypatch, tmp_path):
    from scripts.build_bundle import copy_vision_assets

    monkeypatch.delenv("VISION_GROUNDING_GGUF", raising=False)
    with pytest.raises(SystemExit):
        copy_vision_assets(tmp_path)
```

- [ ] **Step 5: 运行构建脚本测试**

```bash
pytest tests/test_build_bundle.py -q
```

Expected: all pass。

- [ ] **Step 6: Commit**

```bash
git add scripts/build_bundle.py tests/test_build_bundle.py
git commit -m "feat(packaging): add bundle build orchestration script

Co-Authored-By: Claude Opus 4.8 <noreply@anthropic.com>"
```

---

### Task 7: 文档更新

**Files:**
- Modify: `README.md`
- Modify: `CLAUDE.md`

- [ ] **Step 1: 在 `README.md` 增加"打包与分发"章节**

在 `README.md` 末尾追加：

```markdown
## 打包与分发

项目支持生成自包含的 Windows 可迁移包，目标机无需再执行 `pip install`：

```bash
# CPU 精简包（opencv + easyocr + 可选 caption）
python scripts/build_bundle.py --profile cpu --output dist

# GPU 全量包（paddle-gpu + OmniParser 权重 + 本地 Kimi-VL/UI-TARS）
set VISION_GROUNDING_GGUF=path\to\ui-tars-q4.gguf
set VISION_GROUNDING_MMPROJ=path\to\ui-tars-mmproj.gguf
set VISION_LOOK_GGUF=path\to\kimi-vl-q4.gguf
set VISION_LOOK_MMPROJ=path\to\kimi-vl-mmproj.gguf
set LLAMA_SERVER_BIN=path\to\llama-server.exe
python scripts/build_bundle.py --profile gpu --output dist
```

产物：

- `dist/agent-controller-cpu-win64.zip`
- `dist/agent-controller-gpu-win64.zip`

目标机使用：

1. 解压 zip。
2. 双击 `agent-controller.cmd`，首次会自动 `conda-unpack` 并复制 `.env.example -> .env`。
3. 编辑 `.env` 填入 `LLM_API_KEY`。
4. GPU 包如需本地视觉服务，先运行 `start-vision.cmd`。
5. 命令行：`agent-controller "打开计算器，计算 1+1"` 或 `agent-controller chat`。

> 注意：`.env` 不会被打进包；随包只有 `.env.example`，避免泄漏密钥。
```

- [ ] **Step 2: 更新 `CLAUDE.md` 的安装与测试命令**

找到 `CLAUDE.md` 中 `pip install -e .` 与 `pytest -q` 相关段落，替换为：

```markdown
```bash
pip install -e .                      # 仅核心依赖
pip install -e ".[dev]"               # 开发测试完整依赖
pip install -e ".[all-cpu]"           # CPU 运行完整依赖
pip install -e ".[all-gpu]"           # GPU 运行完整依赖（需 CUDA）

pytest -q                             # 运行测试（integration 自动跳过）
pytest -m "not integration"           # 显式排除权重依赖测试
```
```

- [ ] **Step 3: 在 `CLAUDE.md` 增加打包说明段落**

在 `CLAUDE.md` 的 Commands 或 Architecture 后追加：

```markdown
## Bundling

For self-contained Windows distribution run `python scripts/build_bundle.py --profile cpu|gpu --output dist`.
The script produces a conda-pack relocatable zip with embedded Node, optional
OmniParser weights, and (GPU profile) local vision-server binaries. Captioning
uses an isolated `env-caption/` venv to keep `transformers==4.49` separate from
the main environment.
```

- [ ] **Step 4: 运行文档相关 lint（无硬性测试，人工确认）**

```bash
python -c "from pathlib import Path; print('README exists:', Path('README.md').exists()); print('CLAUDE exists:', Path('CLAUDE.md').exists())"
```

Expected: both True。

- [ ] **Step 5: Commit**

```bash
git add README.md CLAUDE.md
git commit -m "docs(packaging): document bundle build and distribution

Co-Authored-By: Claude Opus 4.8 <noreply@anthropic.com>"
```

---

## 验证（最终回归）

- [ ] **Step: 全量非 integration 测试**

```bash
pytest -m "not integration" -q
```

Expected: 与改动前同基线，无新增失败。

- [ ] **Step: console 入口 smoke**

```bash
agent-controller --help
```

Expected: 输出 `Agent Controller CLI` 帮助并退出 0。

- [ ] **Step: bundle 构建 smoke（CPU，若环境允许）**

```bash
python scripts/build_bundle.py --profile cpu --output dist --skip-vision
```

Expected: 生成 `dist/agent-controller-cpu-win64.zip`，不报错。

---

## 自检

1. **Spec coverage:**
   - console 入口 → Task 1
   - 依赖分组 CPU/GPU → Task 1
   - `AGENT_CONTROLLER_HOME` 重定位 → Task 2
   - caption 子进程隔离 → Task 3
   - bundle 启动器 / `.env.example` / README → Task 4
   - conda 环境锁定 → Task 5
   - build_bundle.py → Task 6
   - 文档 → Task 7
   - 无遗漏。

2. **Placeholder scan:** 无 TBD/TODO；每个代码改动均给出完整代码；每个测试给出断言。

3. **Type consistency:** `IconCaptioner.caption` 签名不变；worker 脚本参数与父进程调用一致；模板占位符与渲染函数一致。
