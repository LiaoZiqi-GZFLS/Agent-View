# Agent-Controller 微服务化 Phase 1：perception_ocr 服务化

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** 将现有的 `perception_ocr` MCP 能力从临时 POC 改造为符合微服务规范的独立服务包，支持独立 venv、本地 MCP 启动、远程 HTTP 调用，并建立统一的 `services/` 目录模板和 `ServiceRegistry` 雏形。

**Architecture:** 在 `src/agent_controller/services/perception_ocr/` 下建立包含 `engine.py` / `schema.py` / `mcp_server.py` / `http_server.py` / `client.py` 的完整服务包。主进程通过新的 `ServiceRegistry` 根据 `SERVICES_PERCEPTION_OCR_*` 配置自动选择 MCP 或 HTTP 客户端调用服务。保留现有 `McpManager` 作为 MCP 启动器，但新增独立 venv 自动检测/创建逻辑。

**Tech Stack:** Python 3.11+, FastAPI (HTTP 入口), MCP Python SDK (stdio 入口), Pydantic (schema), `venv` + `pip` (环境管理), pytest + pytest-asyncio (测试)。

---

## 文件结构

### 新增

- `src/agent_controller/services/perception_ocr/__init__.py`
- `src/agent_controller/services/perception_ocr/schema.py`
- `src/agent_controller/services/perception_ocr/engine.py`
- `src/agent_controller/services/perception_ocr/mcp_server.py`
- `src/agent_controller/services/perception_ocr/http_server.py`
- `src/agent_controller/services/perception_ocr/client.py`
- `src/agent_controller/services/perception_ocr/README.md`
- `src/agent_controller/services/perception_ocr/pyproject.toml`
- `src/agent_controller/services/__init__.py`
- `src/agent_controller/services/registry.py`
- `src/agent_controller/services/utils.py`
- `scripts/bootstrap_service_envs.py`
- `tests/services/test_perception_ocr_schema.py`
- `tests/services/test_perception_ocr_engine.py`
- `tests/services/test_perception_ocr_client.py`
- `tests/services/test_registry.py`
- `tests/services/test_utils.py`

### 修改

- `src/agent_controller/perception/ocr.py`：移除 `McpOCREngine` 对旧 MCP 调用的直接依赖，改为通过 `ServiceRegistry.get_client("perception_ocr")` 获取客户端。
- `src/agent_controller/perception/mcp_client.py`：保留通用序列化 helper，逐步 deprecation 标注为仅供旧代码兼容。
- `src/agent_controller/mcp/manager.py`：启动 `perception_ocr` 服务时优先使用 `ServiceRegistry.resolve_python_executable("perception_ocr")` 找到的服务解释器。
- `src/agent_controller/config.py`：新增 `SERVICES_PERCEPTION_OCR_ENABLED/MODE/URL/PYTHON/TIMEOUT`，保留 `MCP_PERCEPTION_OCR_ENABLED` 作为 deprecated 兼容。
- `src/agent_controller/cli.py`：在 `_startup()` 中调用 `ServiceRegistry().warmup()` 预热已启用的服务。
- `pyproject.toml`：根项目移除对 OCR 重依赖的硬依赖（保持 optional / service 级别依赖）。

---

## Task 1: 定义 perception_ocr 的 Pydantic schema

**Files:**
- Create: `src/agent_controller/services/perception_ocr/schema.py`
- Test: `tests/services/test_perception_ocr_schema.py`

- [ ] **Step 1: 编写 schema 与测试**

`src/agent_controller/services/perception_ocr/schema.py`:
```python
"""Shared request/response schemas for the perception_ocr service."""
from typing import Literal

from pydantic import BaseModel, Field


class OcrRecognizeRequest(BaseModel):
    image: str = Field(..., description="Base64-encoded PNG image")
    backend: Literal["paddleocr", "easyocr", "tesseract"] = "paddleocr"
    device: Literal["auto", "cpu", "gpu"] = "auto"
    lang: str = "chi_sim+eng"


class OcrResultItem(BaseModel):
    text: str
    bbox: tuple[int, int, int, int]
    confidence: float = 1.0


class OcrRecognizeResponse(BaseModel):
    results: list[OcrResultItem]


class OcrBackendsResponse(BaseModel):
    backends: list[str]


class HealthResponse(BaseModel):
    status: str = "ok"
```

`tests/services/test_perception_ocr_schema.py`:
```python
from agent_controller.services.perception_ocr.schema import (
    OcrRecognizeRequest,
    OcrRecognizeResponse,
    OcrResultItem,
)


def test_request_defaults():
    req = OcrRecognizeRequest(image="iVBORw0KGgo=")
    assert req.backend == "paddleocr"
    assert req.device == "auto"
    assert req.lang == "chi_sim+eng"


def test_response_roundtrip():
    resp = OcrRecognizeResponse(
        results=[OcrResultItem(text="hello", bbox=(1, 2, 3, 4), confidence=0.9)]
    )
    data = resp.model_dump()
    assert data["results"][0]["text"] == "hello"
```

- [ ] **Step 2: 运行测试**

Run: `pytest tests/services/test_perception_ocr_schema.py -v`
Expected: PASS

- [ ] **Step 3: Commit**

```bash
git add src/agent_controller/services/perception_ocr/schema.py tests/services/test_perception_ocr_schema.py
git commit -m "feat(services/perception_ocr): add Pydantic schemas"
```

---

## Task 2: 实现 perception_ocr engine

**Files:**
- Create: `src/agent_controller/services/perception_ocr/engine.py`
- Test: `tests/services/test_perception_ocr_engine.py`

- [ ] **Step 1: 实现 engine**

`src/agent_controller/services/perception_ocr/engine.py`:
```python
"""Pure business logic for OCR; used by both MCP and HTTP servers."""
import base64
import io
from typing import Optional

from PIL import Image

from agent_controller.services.perception_ocr.schema import (
    OcrBackendsResponse,
    OcrRecognizeRequest,
    OcrRecognizeResponse,
    OcrResultItem,
)


_BACKEND_CACHE: dict[tuple, object] = {}


def _decode_image(image_b64: str) -> Image.Image:
    raw = base64.b64decode(image_b64)
    image = Image.open(io.BytesIO(raw))
    if image.mode != "RGB":
        image = image.convert("RGB")
    return image


def _get_engine(backend: str, device: str, lang: str):
    # Keep the import lazy so the service module loads without torch/paddle.
    from agent_controller.perception.ocr import (
        EasyOCREngine,
        PaddleOCREngine,
        TesseractEngine,
    )

    key = (backend, device, lang)
    cached = _BACKEND_CACHE.get(key)
    if cached is not None:
        return cached

    if backend == "paddleocr":
        force_device: Optional[str] = None if device == "auto" else device
        engine = PaddleOCREngine(force_device=force_device)
    elif backend == "easyocr":
        engine = EasyOCREngine()
    elif backend == "tesseract":
        engine = TesseractEngine(lang=lang)
    else:
        raise ValueError(f"unsupported backend: {backend}")

    _BACKEND_CACHE[key] = engine
    return engine


def recognize(req: OcrRecognizeRequest) -> OcrRecognizeResponse:
    image = _decode_image(req.image)
    engine = _get_engine(req.backend, req.device, req.lang)
    raw_results = engine.recognize(image)
    results = [
        OcrResultItem(text=r.text, bbox=r.bbox, confidence=r.confidence)
        for r in raw_results
    ]
    return OcrRecognizeResponse(results=results)


def list_backends() -> OcrBackendsResponse:
    return OcrBackendsResponse(backends=["paddleocr", "easyocr", "tesseract"])


def health() -> dict:
    return {"status": "ok"}
```

- [ ] **Step 2: 编写 engine 测试**

`tests/services/test_perception_ocr_engine.py`:
```python
import base64
import io
from unittest.mock import patch

import pytest
from PIL import Image

from agent_controller.perception.ocr import OCRResult
from agent_controller.services.perception_ocr.engine import (
    list_backends,
    recognize,
)
from agent_controller.services.perception_ocr.schema import OcrRecognizeRequest


def _b64_white_png():
    buf = io.BytesIO()
    Image.new("RGB", (32, 32), "white").save(buf, format="PNG")
    return base64.b64encode(buf.getvalue()).decode("ascii")


def test_list_backends():
    resp = list_backends()
    assert resp.backends == ["paddleocr", "easyocr", "tesseract"]


def test_recognize_uses_mock_engine():
    fake = [OCRResult(text="hi", bbox=(1, 2, 3, 4), confidence=0.95)]
    with patch(
        "agent_controller.services.perception_ocr.engine._get_engine",
        return_value=type("E", (), {"recognize": lambda self, img: fake})(),
    ):
        resp = recognize(OcrRecognizeRequest(image=_b64_white_png()))
    assert len(resp.results) == 1
    assert resp.results[0].text == "hi"
    assert resp.results[0].bbox == (1, 2, 3, 4)
```

- [ ] **Step 3: 运行测试**

Run: `pytest tests/services/test_perception_ocr_engine.py -v`
Expected: PASS

- [ ] **Step 4: Commit**

```bash
git add src/agent_controller/services/perception_ocr/engine.py tests/services/test_perception_ocr_engine.py
git commit -m "feat(services/perception_ocr): add engine with lazy backend imports"
```

---

## Task 3: 实现 perception_ocr MCP 入口

**Files:**
- Create: `src/agent_controller/services/perception_ocr/mcp_server.py`
- Modify: `src/agent_controller/mcp/servers/perception_ocr_server.py`（改为薄包装，保留向后兼容）

- [ ] **Step 1: 实现新的 MCP 入口**

`src/agent_controller/services/perception_ocr/mcp_server.py`:
```python
"""MCP stdio entry point for perception_ocr."""
import asyncio
from typing import Any

from mcp.server import Server
from mcp.server.stdio import stdio_server
from mcp.types import TextContent, Tool

from agent_controller.services.perception_ocr import engine
from agent_controller.services.perception_ocr.schema import OcrRecognizeRequest

server = Server("agent-controller-perception-ocr")


@server.list_tools()
async def list_tools() -> list[Tool]:
    return [
        Tool(
            name="ocr_recognize",
            description="Run OCR on a base64 PNG image.",
            inputSchema=OcrRecognizeRequest.model_json_schema(),
        ),
        Tool(
            name="ocr_list_backends",
            description="List supported OCR backends.",
            inputSchema={"type": "object", "properties": {}},
        ),
        Tool(
            name="ocr_health",
            description="Health check.",
            inputSchema={"type": "object", "properties": {}},
        ),
    ]


@server.call_tool()
async def call_tool(name: str, arguments: dict[str, Any]):
    try:
        if name == "ocr_recognize":
            req = OcrRecognizeRequest(**arguments)
            resp = await asyncio.to_thread(engine.recognize, req)
            text = resp.model_dump_json()
        elif name == "ocr_list_backends":
            resp = engine.list_backends()
            text = resp.model_dump_json()
        elif name == "ocr_health":
            text = '{"status": "ok"}'
        else:
            text = '{"error": f"Unknown tool: {name}"}'
        return [TextContent(type="text", text=text)]
    except Exception as exc:  # noqa: BLE001
        return [TextContent(type="text", text=f'{{"error": "{exc}"}}')]


async def main():
    async with stdio_server() as (read, write):
        await server.run(read, write, server.create_initialization_options())


if __name__ == "__main__":
    asyncio.run(main())
```

- [ ] **Step 2: 修改旧入口为转发**

`src/agent_controller/mcp/servers/perception_ocr_server.py`:
```python
"""Backward-compatible MCP entry point.

New code should use ``agent_controller.services.perception_ocr.mcp_server``.
This module re-exports the new server so existing ``mcp.manager`` wiring keeps
working without changes.
"""
from agent_controller.services.perception_ocr.mcp_server import (
    call_tool,
    list_tools,
    main,
    server,
)

__all__ = ["server", "list_tools", "call_tool", "main"]
```

- [ ] **Step 3: 更新测试**

修改 `tests/test_mcp_perception_ocr_server.py` 中的 import，将 `from agent_controller.mcp.servers import perception_ocr_server as ocr_server` 改为 `from agent_controller.services.perception_ocr import mcp_server as ocr_server`。

- [ ] **Step 4: 运行测试**

Run: `pytest tests/test_mcp_perception_ocr_server.py -v`
Expected: PASS

- [ ] **Step 5: Commit**

```bash
git add src/agent_controller/services/perception_ocr/mcp_server.py src/agent_controller/mcp/servers/perception_ocr_server.py tests/test_mcp_perception_ocr_server.py
git commit -m "feat(services/perception_ocr): add MCP entry point and keep old path compatible"
```

---

## Task 4: 实现 perception_ocr HTTP 入口

**Files:**
- Create: `src/agent_controller/services/perception_ocr/http_server.py`
- Test: `tests/services/test_perception_ocr_http_server.py`

- [ ] **Step 1: 实现 HTTP 入口**

`src/agent_controller/services/perception_ocr/http_server.py`:
```python
"""FastAPI HTTP entry point for perception_ocr (remote mode)."""
from fastapi import FastAPI

from agent_controller.services.perception_ocr import engine
from agent_controller.services.perception_ocr.schema import (
    HealthResponse,
    OcrBackendsResponse,
    OcrRecognizeRequest,
    OcrRecognizeResponse,
)

app = FastAPI(title="Agent-Controller perception_ocr service")


@app.post("/recognize", response_model=OcrRecognizeResponse)
def recognize(req: OcrRecognizeRequest):
    return engine.recognize(req)


@app.get("/backends", response_model=OcrBackendsResponse)
def list_backends():
    return engine.list_backends()


@app.get("/health", response_model=HealthResponse)
def health():
    return HealthResponse()
```

- [ ] **Step 2: 编写 HTTP 测试**

`tests/services/test_perception_ocr_http_server.py`:
```python
import base64
import io
from unittest.mock import patch

import pytest
from fastapi.testclient import TestClient
from PIL import Image

from agent_controller.perception.ocr import OCRResult
from agent_controller.services.perception_ocr.http_server import app
from agent_controller.services.perception_ocr.schema import OcrRecognizeRequest


def _b64_white_png():
    buf = io.BytesIO()
    Image.new("RGB", (32, 32), "white").save(buf, format="PNG")
    return base64.b64encode(buf.getvalue()).decode("ascii")


@pytest.fixture
def client():
    return TestClient(app)


def test_health(client):
    r = client.get("/health")
    assert r.status_code == 200
    assert r.json() == {"status": "ok"}


def test_backends(client):
    r = client.get("/backends")
    assert r.status_code == 200
    assert r.json()["backends"] == ["paddleocr", "easyocr", "tesseract"]


def test_recognize(client):
    fake = [OCRResult(text="hi", bbox=(1, 2, 3, 4), confidence=0.95)]
    with patch(
        "agent_controller.services.perception_ocr.http_server.engine.recognize",
        return_value=type(
            "R",
            (),
            {
                "model_dump": lambda: {
                    "results": [{"text": "hi", "bbox": [1, 2, 3, 4], "confidence": 0.95}]
                }
            },
        )(),
    ):
        r = client.post("/recognize", json=OcrRecognizeRequest(image=_b64_white_png()).model_dump())
    assert r.status_code == 200
    assert r.json()["results"][0]["text"] == "hi"
```

- [ ] **Step 3: 运行测试**

Run: `pytest tests/services/test_perception_ocr_http_server.py -v`
Expected: PASS

- [ ] **Step 4: Commit**

```bash
git add src/agent_controller/services/perception_ocr/http_server.py tests/services/test_perception_ocr_http_server.py
git commit -m "feat(services/perception_ocr): add FastAPI HTTP entry point"
```

---

## Task 5: 实现 perception_ocr 客户端

**Files:**
- Create: `src/agent_controller/services/perception_ocr/client.py`
- Test: `tests/services/test_perception_ocr_client.py`

- [ ] **Step 1: 实现客户端**

`src/agent_controller/services/perception_ocr/client.py`:
```python
"""Client used by Agent Kernel to call the perception_ocr service."""
import base64
import io
from abc import ABC, abstractmethod
from typing import Optional

import httpx
from PIL import Image

from agent_controller.services.perception_ocr.schema import (
    OcrRecognizeRequest,
    OcrRecognizeResponse,
)


class OcrServiceError(RuntimeError):
    pass


class BaseOcrClient(ABC):
    @abstractmethod
    def recognize(
        self,
        image: Image.Image,
        backend: str = "paddleocr",
        device: str = "auto",
        lang: str = "chi_sim+eng",
    ) -> OcrRecognizeResponse:
        ...


class McpOcrClient(BaseOcrClient):
    def __init__(self, mcp_client):
        self._mcp = mcp_client

    def recognize(
        self,
        image: Image.Image,
        backend: str = "paddleocr",
        device: str = "auto",
        lang: str = "chi_sim+eng",
    ) -> OcrRecognizeResponse:
        buf = io.BytesIO()
        image.save(buf, format="PNG")
        b64 = base64.b64encode(buf.getvalue()).decode("ascii")
        req = OcrRecognizeRequest(image=b64, backend=backend, device=device, lang=lang)
        result = self._mcp.call_tool_sync("ocr_recognize", req.model_dump())
        content = result.get("content") or []
        if not content:
            raise OcrServiceError("empty response from perception_ocr MCP service")
        import json

        data = json.loads(content[0]["text"])
        return OcrRecognizeResponse(**data)


class HttpOcrClient(BaseOcrClient):
    def __init__(self, base_url: str, timeout: float = 30.0):
        self._base = base_url.rstrip("/")
        self._timeout = timeout

    def recognize(
        self,
        image: Image.Image,
        backend: str = "paddleocr",
        device: str = "auto",
        lang: str = "chi_sim+eng",
    ) -> OcrRecognizeResponse:
        buf = io.BytesIO()
        image.save(buf, format="PNG")
        b64 = base64.b64encode(buf.getvalue()).decode("ascii")
        req = OcrRecognizeRequest(image=b64, backend=backend, device=device, lang=lang)
        r = httpx.post(
            f"{self._base}/recognize",
            json=req.model_dump(),
            timeout=self._timeout,
        )
        r.raise_for_status()
        return OcrRecognizeResponse(**r.json())


def create_client(mode: str = "mcp", mcp_client=None, base_url: str = "", timeout: float = 30.0) -> BaseOcrClient:
    if mode == "mcp":
        if mcp_client is None:
            raise OcrServiceError("mcp_client is required for mode=mcp")
        return McpOcrClient(mcp_client)
    if mode == "http":
        return HttpOcrClient(base_url, timeout=timeout)
    raise OcrServiceError(f"unknown mode: {mode}")
```

- [ ] **Step 2: 编写客户端测试**

`tests/services/test_perception_ocr_client.py`:
```python
import io
from unittest.mock import MagicMock

import pytest
from PIL import Image

from agent_controller.services.perception_ocr.client import (
    HttpOcrClient,
    McpOcrClient,
    OcrServiceError,
    create_client,
)
from agent_controller.services.perception_ocr.schema import OcrRecognizeResponse


def _white_image():
    return Image.new("RGB", (32, 32), "white")


def test_create_client_mcp_requires_mcp_client():
    with pytest.raises(OcrServiceError):
        create_client("mcp")


def test_mcp_client_parses_response():
    mcp = MagicMock()
    mcp.call_tool_sync.return_value = {
        "content": [{"type": "text", "text": '{"results": [{"text": "hi", "bbox": [1,2,3,4], "confidence": 0.9}]}'}]
    }
    client = McpOcrClient(mcp)
    resp = client.recognize(_white_image())
    assert resp.results[0].text == "hi"
    assert mcp.call_tool_sync.call_args[0][0] == "ocr_recognize"


def test_http_client_parses_response(httpx_mock):
    httpx_mock.add_response(
        url="http://localhost:8001/recognize",
        json={"results": [{"text": "hi", "bbox": [1, 2, 3, 4], "confidence": 0.9}]},
    )
    client = HttpOcrClient("http://localhost:8001")
    resp = client.recognize(_white_image())
    assert resp.results[0].text == "hi"
```

注意：测试需要 `pytest-httpx` 或手动 patch `httpx.post`。

- [ ] **Step 3: 运行测试**

Run: `pytest tests/services/test_perception_ocr_client.py -v`
Expected: PASS

- [ ] **Step 4: Commit**

```bash
git add src/agent_controller/services/perception_ocr/client.py tests/services/test_perception_ocr_client.py
git commit -m "feat(services/perception_ocr): add MCP and HTTP clients"
```

---

## Task 6: 实现通用服务注册表与工具函数

**Files:**
- Create: `src/agent_controller/services/registry.py`
- Create: `src/agent_controller/services/utils.py`
- Create: `src/agent_controller/services/__init__.py`
- Test: `tests/services/test_registry.py`
- Test: `tests/services/test_utils.py`

- [ ] **Step 1: 实现 utils（venv 路径解析）**

`src/agent_controller/services/utils.py`:
```python
"""Utilities for locating service virtualenvs and executables."""
import os
import subprocess
import sys
from pathlib import Path
from typing import Optional


DEFAULT_SERVICE_ENVS_DIR = Path("services")


def _is_windows() -> bool:
    return sys.platform == "win32"


def service_venv_dir(name: str, base_dir: Optional[Path] = None) -> Path:
    base = base_dir or DEFAULT_SERVICE_ENVS_DIR
    return Path(base) / f"env-{name}"


def find_service_python(name: str, base_dir: Optional[Path] = None) -> Optional[str]:
    """Return the Python interpreter for a service venv if it exists."""
    venv = service_venv_dir(name, base_dir)
    if _is_windows():
        candidate = venv / "Scripts" / "python.exe"
    else:
        candidate = venv / "bin" / "python"
    return str(candidate.resolve()) if candidate.exists() else None


def ensure_service_venv(
    name: str,
    service_root: Path,
    base_dir: Optional[Path] = None,
    extras: str = "",
) -> str:
    """Create the service venv if missing and install the service package."""
    venv = service_venv_dir(name, base_dir)
    python = find_service_python(name, base_dir)
    if python is not None:
        return python

    venv_python = str(venv / ("Scripts/python.exe" if _is_windows() else "bin/python"))
    subprocess.run([sys.executable, "-m", "venv", str(venv)], check=True)

    pip = str(venv / ("Scripts/pip.exe" if _is_windows() else "bin/pip"))
    extras_str = f"[{extras}]" if extras else ""
    subprocess.run(
        [pip, "install", "-e", f"{service_root}{extras_str}"],
        check=True,
    )
    return venv_python
```

- [ ] **Step 2: 实现 ServiceRegistry**

`src/agent_controller/services/registry.py`:
```python
"""Central registry for peripheral services."""
from typing import Any, Optional

from agent_controller.config import settings
from agent_controller.mcp.manager import McpManager
from agent_controller.services.perception_ocr.client import create_client as create_ocr_client
from agent_controller.services.utils import find_service_python


class ServiceUnavailableError(RuntimeError):
    pass


class ServiceRegistry:
    """Holds clients for enabled peripheral services.

    Supports both local MCP mode (starts subprocess) and remote HTTP mode.
    """

    def __init__(self, mcp_manager: Optional[McpManager] = None):
        self._mcp = mcp_manager
        self._clients: dict[str, Any] = {}

    def resolve_python_executable(self, name: str) -> Optional[str]:
        configured = getattr(settings, f"services_{name}_python", "")
        if configured:
            return configured
        return find_service_python(name)

    def get_client(self, name: str):
        if name in self._clients:
            return self._clients[name]

        enabled = getattr(settings, f"services_{name}_enabled", False)
        if not enabled:
            raise ServiceUnavailableError(f"service '{name}' is not enabled")

        mode = getattr(settings, f"services_{name}_mode", "mcp")
        if mode == "mcp":
            if self._mcp is None:
                raise ServiceUnavailableError(f"no MCP manager for service '{name}'")
            mcp_client = self._mcp.get_client(name)
            if mcp_client is None:
                raise ServiceUnavailableError(f"MCP service '{name}' is not running")
            client = create_ocr_client("mcp", mcp_client=mcp_client)
        elif mode == "http":
            base_url = getattr(settings, f"services_{name}_url", "")
            if not base_url:
                raise ServiceUnavailableError(f"services_{name}_url is required for http mode")
            timeout = getattr(settings, f"services_{name}_timeout", 30)
            client = create_ocr_client("http", base_url=base_url, timeout=timeout)
        else:
            raise ServiceUnavailableError(f"unknown mode '{mode}' for service '{name}'")

        self._clients[name] = client
        return client

    def warmup(self) -> None:
        """Best-effort warmup for all enabled services."""
        for name in ("perception_ocr",):
            if getattr(settings, f"services_{name}_enabled", False):
                try:
                    self.get_client(name)
                except ServiceUnavailableError:
                    pass
```

- [ ] **Step 3: 测试 utils 与 registry**

`tests/services/test_utils.py`:
```python
import sys
from pathlib import Path

from agent_controller.services.utils import find_service_python, service_venv_dir


def test_service_venv_dir_default():
    assert service_venv_dir("ocr") == Path("services/env-ocr")


def test_find_service_python_missing_returns_none(tmp_path):
    assert find_service_python("ocr", tmp_path) is None
```

`tests/services/test_registry.py`:
```python
from unittest.mock import MagicMock, patch

import pytest

from agent_controller.services.registry import ServiceRegistry, ServiceUnavailableError


def test_registry_disabled_service_raises():
    with patch("agent_controller.services.registry.settings") as st:
        st.services_perception_ocr_enabled = False
        reg = ServiceRegistry()
        with pytest.raises(ServiceUnavailableError):
            reg.get_client("perception_ocr")


def test_registry_http_requires_url():
    with patch("agent_controller.services.registry.settings") as st:
        st.services_perception_ocr_enabled = True
        st.services_perception_ocr_mode = "http"
        st.services_perception_ocr_url = ""
        st.services_perception_ocr_timeout = 30
        reg = ServiceRegistry()
        with pytest.raises(ServiceUnavailableError):
            reg.get_client("perception_ocr")
```

- [ ] **Step 4: 运行测试**

Run: `pytest tests/services/test_utils.py tests/services/test_registry.py -v`
Expected: PASS

- [ ] **Step 5: Commit**

```bash
git add src/agent_controller/services/__init__.py src/agent_controller/services/utils.py src/agent_controller/services/registry.py tests/services/test_utils.py tests/services/test_registry.py
git commit -m "feat(services): add ServiceRegistry and venv discovery utilities"
```

---

## Task 7: 改造主进程 OCR 调用走 ServiceRegistry

**Files:**
- Modify: `src/agent_controller/perception/ocr.py`
- Modify: `tests/test_perception_mcp_ocr.py`

- [ ] **Step 1: 修改 `get_ocr_engine` 支持 services 配置**

在 `src/agent_controller/perception/ocr.py` 中：
- `_resolve_auto_backend()` 优先判断 `settings.services_perception_ocr_enabled`。
- 当 services OCR 启用时，返回一个适配 `BaseOCREngine` 的包装器，内部调用 `ServiceRegistry().get_client("perception_ocr").recognize(...)`。
- 保留 `ocr_backend == "mcp"` 的旧行为，但标记 deprecation 日志。

示例补丁：
```python
class ServicesOcrEngine(BaseOCREngine):
    """Adapter that exposes the perception_ocr service through the BaseOCREngine interface."""

    def recognize(self, image: Image.Image) -> list[OCRResult]:
        from agent_controller.services.registry import ServiceRegistry

        client = ServiceRegistry().get_client("perception_ocr")
        resp = client.recognize(image)
        return [
            OCRResult(text=r.text, bbox=r.bbox, confidence=r.confidence)
            for r in resp.results
        ]
```

- [ ] **Step 2: 更新测试**

`tests/test_perception_mcp_ocr.py`：
- 将 `McpOCREngine` 相关测试改为 `ServicesOcrEngine` 或新 registry 客户端测试。
- 保留 `test_resolve_auto_backend_prefers_mcp_when_enabled` 语义，但改为 services 配置。

- [ ] **Step 3: 运行测试**

Run: `pytest tests/test_perception_mcp_ocr.py tests/services/test_perception_ocr_client.py -v`
Expected: PASS

- [ ] **Step 4: Commit**

```bash
git add src/agent_controller/perception/ocr.py tests/test_perception_mcp_ocr.py
git commit -m "refactor(perception/ocr): route OCR through ServiceRegistry when services mode enabled"
```

---

## Task 8: 配置统一化（SERVICES_*）

**Files:**
- Modify: `src/agent_controller/config.py`
- Modify: `src/agent_controller/mcp/manager.py`
- Modify: `tests/test_mcp_manager.py`

- [ ] **Step 1: 新增 SERVICES_* 配置项**

在 `src/agent_controller/config.py` 的 MCP 配置块中新增：
```python
# Services configuration (microservices architecture)
services_perception_ocr_enabled: bool = False
services_perception_ocr_mode: Literal["mcp", "http"] = "mcp"
services_perception_ocr_url: str = ""
services_perception_ocr_python: str = ""
services_perception_ocr_timeout: int = 120
```

保留旧配置并添加注释说明 deprecated：
```python
# Deprecated: use SERVICES_PERCEPTION_OCR_ENABLED instead.
mcp_perception_ocr_enabled: bool = False
```

- [ ] **Step 2: McpManager 读取 services 配置启动服务**

修改 `src/agent_controller/mcp/manager.py`：
- 当 `settings.services_perception_ocr_enabled` 或 `settings.mcp_perception_ocr_enabled` 为真时启动 `perception_ocr`。
- 启动命令的 Python 解释器优先使用 `ServiceRegistry().resolve_python_executable("perception_ocr")`，回退 `sys.executable`。

- [ ] **Step 3: 更新测试 fake settings**

`tests/test_mcp_manager.py` 的 `_fake_settings` 增加：
```python
"services_perception_ocr_enabled": False,
"services_perception_ocr_mode": "mcp",
"services_perception_ocr_url": "",
"services_perception_ocr_python": "",
"services_perception_ocr_timeout": 120,
```

- [ ] **Step 4: 运行测试**

Run: `pytest tests/test_mcp_manager.py tests/test_mcp_manager_firecrawl.py tests/services/test_registry.py -v`
Expected: PASS

- [ ] **Step 5: Commit**

```bash
git add src/agent_controller/config.py src/agent_controller/mcp/manager.py tests/test_mcp_manager.py
git commit -m "feat(config, mcp): add SERVICES_* config and wire perception_ocr through it"
```

---

## Task 9: 开发环境 venv 自动创建脚本

**Files:**
- Create: `scripts/bootstrap_service_envs.py`
- Test: `tests/test_bootstrap_service_envs.py`

- [ ] **Step 1: 实现脚本**

`scripts/bootstrap_service_envs.py`:
```python
#!/usr/bin/env python
"""Bootstrap isolated virtualenvs for Agent-Controller peripheral services."""
import argparse
import sys
from pathlib import Path

from agent_controller.services.utils import ensure_service_venv


SERVICE_ROOTS = {
    "perception_ocr": Path("src/agent_controller/services/perception_ocr"),
}


def main():
    parser = argparse.ArgumentParser(description="Bootstrap service venvs")
    parser.add_argument("--service", choices=list(SERVICE_ROOTS), help="Bootstrap a single service")
    parser.add_argument("--extras", default="", help="pip extras to install, e.g. 'gpu'")
    args = parser.parse_args()

    services = {args.service: SERVICE_ROOTS[args.service]} if args.service else SERVICE_ROOTS
    for name, root in services.items():
        print(f"Bootstrapping env for {name}...")
        python = ensure_service_venv(name, root.resolve(), extras=args.extras)
        print(f"  -> {python}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
```

- [ ] **Step 2: 编写测试**

`tests/test_bootstrap_service_envs.py`:
```python
from unittest.mock import patch

from scripts.bootstrap_service_envs import SERVICE_ROOTS, main


def test_service_roots_points_to_existing_paths():
    for name, path in SERVICE_ROOTS.items():
        assert path.exists(), f"{name} root missing: {path}"


def test_main_bootstraps_requested_service(tmp_path, monkeypatch):
    monkeypatch.setattr(
        "scripts.bootstrap_service_envs.ensure_service_venv",
        lambda name, root, base_dir=None, extras="": str(tmp_path / "python"),
    )
    with patch("sys.argv", ["bootstrap", "--service", "perception_ocr"]):
        assert main() == 0
```

- [ ] **Step 3: 运行测试**

Run: `pytest tests/test_bootstrap_service_envs.py -v`
Expected: PASS

- [ ] **Step 4: Commit**

```bash
git add scripts/bootstrap_service_envs.py tests/test_bootstrap_service_envs.py
git commit -m "feat(scripts): add bootstrap_service_envs for isolated service venvs"
```

---

## Task 10: 文档与 README

**Files:**
- Create: `src/agent_controller/services/perception_ocr/README.md`
- Modify: `docs/perception_mcp.md`（如果存在）或创建新文档

- [ ] **Step 1: 编写服务 README**

`src/agent_controller/services/perception_ocr/README.md`:
```markdown
# perception_ocr service

Isolated OCR service for Agent-Controller.

## Install

```bash
python scripts/bootstrap_service_envs.py --service perception_ocr
```

## Run MCP mode

```bash
python -m agent_controller.services.perception_ocr.mcp_server
```

## Run HTTP mode

```bash
python -m agent_controller.services.perception_ocr.http_server
# or
uvicorn agent_controller.services.perception_ocr.http_server:app --port 8001
```

## Configure Agent Kernel

```env
SERVICES_PERCEPTION_OCR_ENABLED=true
SERVICES_PERCEPTION_OCR_MODE=mcp   # or http
SERVICES_PERCEPTION_OCR_URL=http://localhost:8001  # only for http
```
```

- [ ] **Step 2: Commit**

```bash
git add src/agent_controller/services/perception_ocr/README.md
git commit -m "docs(services/perception_ocr): add service README"
```

---

## Task 11: 全量回归验证

**Files:**
- All tests

- [ ] **Step 1: 运行服务级测试**

Run: `pytest tests/services/ tests/test_mcp_perception_ocr_server.py tests/test_perception_mcp_ocr.py -q`
Expected: PASS

- [ ] **Step 2: 运行非集成全量回归**

Run: `pytest -m "not integration" -q --tb=short`
Expected: 只保留 pre-existing 的 `test_config.py::test_settings_default_values` 失败（本地 `.env` 覆盖）。

- [ ] **Step 3: Commit 任何测试修复**

```bash
git add -A
git commit -m "test: verify perception_ocr service integration and regression"
```

---

## 自我检查

1. **Spec coverage**
   - 独立服务包 ✅（Task 1-5）
   - 统一配置体系 ✅（Task 8）
   - ServiceRegistry ✅（Task 6）
   - 独立 venv / bootstrap 脚本 ✅（Task 9）
   - MCP + HTTP 双模式 ✅（Task 3-4）
   - 主进程调用改造 ✅（Task 7）
   - 文档 ✅（Task 10）

2. **Placeholder 扫描**
   - 无 TBD/TODO。
   - 每个 Task 包含具体代码、测试、命令。

3. **类型一致性**
   - `OcrRecognizeRequest` / `OcrRecognizeResponse` 在 schema/engine/mcp/http/client 中一致使用。
   - `ServiceRegistry.get_client("perception_ocr")` 返回 `BaseOcrClient`。
   - 主进程 `ServicesOcrEngine` 适配 `BaseOCREngine` 接口。

---

## 执行方式

Plan complete and saved to `docs/superpowers/plans/2026-07-03-agent-controller-microservices-phase1.md`.

Two execution options:

**1. Subagent-Driven (recommended)** — I dispatch a fresh subagent per task, review between tasks, fast iteration.

**2. Inline Execution** — Execute tasks in this session using `superpowers:executing-plans`, batch execution with checkpoints.

Which approach?
