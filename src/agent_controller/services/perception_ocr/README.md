# perception_ocr service

Isolated OCR service for Agent-Controller.

## Install

Bootstrap the dedicated venv from the project root:

```bash
python scripts/bootstrap_service_envs.py --service perception_ocr
```

This creates `services/env-perception_ocr/` and installs the service package in
editable mode.

## Run MCP mode

```bash
python -m agent_controller.services.perception_ocr.mcp_server
```

Or via the backward-compatible entry point:

```bash
python -m agent_controller.mcp.servers.perception_ocr_server
```

## Run HTTP mode

```bash
python -m uvicorn agent_controller.services.perception_ocr.http_server:app --port 8001
```

## Tools / endpoints

| MCP tool / HTTP path | Input | Output |
|---|---|---|
| `ocr_recognize` / `POST /recognize` | `{"image": "base64 PNG", "backend": "paddleocr", "device": "auto", "lang": "chi_sim+eng"}` | `[{"text": "...", "bbox": [x, y, w, h], "confidence": 0.95}]` |
| `ocr_list_backends` / `GET /backends` | - | `["paddleocr", "easyocr", "tesseract"]` |
| `ocr_health` / `GET /health` | - | `{"status": "ok"}` |

## Configure Agent Kernel

```env
SERVICES_PERCEPTION_OCR_ENABLED=true
SERVICES_PERCEPTION_OCR_MODE=mcp   # or http
SERVICES_PERCEPTION_OCR_URL=http://localhost:8001  # only for http
SERVICES_PERCEPTION_OCR_PYTHON=services/env-perception_ocr/Scripts/python.exe  # optional
```

When `MODE=mcp` and `PYTHON` is empty, the launcher looks for
`services/env-perception_ocr/Scripts/python.exe` (Windows) or
`services/env-perception_ocr/bin/python` (POSIX) and falls back to the current
interpreter.

## Notes

- The service shares `agent_controller.perception.ocr` engine implementations,
  so behavior is identical to in-process OCR.
- Heavy backends (PaddleOCR, EasyOCR) are imported lazily inside the tool
  handlers.
