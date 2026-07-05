# Agent-Controller Services

Agent-Controller can offload its heaviest perception and model workloads to
**local-only peripheral services**. Each service is a plain Python package that
runs in its own isolated virtualenv and exposes either:

- an **MCP stdio** server (launched as a subprocess by the main process), or
- an **HTTP** server (started manually and pointed at by URL).

No Docker is required — isolation is achieved with Python venvs + MCP stdio +
HTTP, which keeps deployment, packaging, and version management simple on
Windows (and portable to other platforms).

## Why services?

| Problem | Service isolation solves it |
|---|---|
| `torch`/`paddle`/`transformers` cuDNN DLL collisions | Each heavy dependency island lives in its own process |
| Main process bloat | OCR/detector/vision models are loaded only when enabled |
| Independent upgrades | Bump one service's dependencies without touching the agent kernel |
| Bundle size / runtime choice | Enable only the services a deployment needs |

The default is **off**. Existing local backends (`perception/ocr.py`,
`perception/detector.py`, `agent/vision.py`) remain unchanged and are used
automatically when a service is disabled or unreachable.

## Available services

| Service | Package | Isolates | Replaces local |
|---|---|---|---|
| `perception_ocr` | `agent_controller.services.perception_ocr` | PaddleOCR, EasyOCR, Tesseract | `get_ocr_engine()` |
| `perception_detect` | `agent_controller.services.perception_detect` | OmniParser YOLO + Florence-2 caption | `get_detector()` |
| `vision` | `agent_controller.services.vision` | Vision-model / UI-TARS calls | `VisionModel` (`look`, `ground`) |

The services are registered centrally via
`agent_controller.services.register_builtin_services()` and consumed through
`ServiceRegistry`.

## Configuration

All service flags default to `false`. Set them in `.env` or via environment
variables. Legacy `MCP_PERCEPTION_*_ENABLED` / `MCP_VISION_ENABLED` flags are
still honored for backward compatibility, but new deployments should prefer the
`SERVICES_*` names.

```bash
# OCR service (default: true)
SERVICES_PERCEPTION_OCR_ENABLED=true
SERVICES_PERCEPTION_OCR_MODE=mcp          # mcp | http
SERVICES_PERCEPTION_OCR_URL=              # required when mode=http
SERVICES_PERCEPTION_OCR_PYTHON=           # optional: explicit python executable
SERVICES_PERCEPTION_OCR_TIMEOUT=30
MCP_PERCEPTION_OCR_ENABLED=false          # legacy alias

# Detection service (default: false)
SERVICES_PERCEPTION_DETECT_ENABLED=false
SERVICES_PERCEPTION_DETECT_MODE=mcp
SERVICES_PERCEPTION_DETECT_URL=
SERVICES_PERCEPTION_DETECT_PYTHON=
SERVICES_PERCEPTION_DETECT_TIMEOUT=120
MCP_PERCEPTION_DETECT_ENABLED=false

# Vision / UI-TARS grounding service (default: false)
SERVICES_VISION_ENABLED=false
SERVICES_VISION_MODE=mcp
SERVICES_VISION_URL=
SERVICES_VISION_PYTHON=
SERVICES_VISION_TIMEOUT=120
MCP_VISION_ENABLED=false
```

All service flags default to `false` except `SERVICES_PERCEPTION_OCR_ENABLED`,
which is `true` so that OCR runs isolated by default. Set it to `false` to fall
back to the legacy in-process OCR path.

When `MODE=mcp` and `PYTHON` is empty, the launcher discovers the service
interpreter in this order:

1. `services/env-<name>/Scripts/python.exe` (project-local venv)
2. `$AGENT_CONTROLLER_HOME/services/env-<name>/Scripts/python.exe` (bundled
   distribution)
3. Falls back to the current interpreter.

## Bootstrapping service virtualenvs

Each service needs its own venv under `services/env-<name>/` so that heavy
dependencies do not pollute the main environment.

```bash
# Bootstrap all three service venvs
python scripts/bootstrap_service_envs.py

# Or just one
python scripts/bootstrap_service_envs.py --service perception_ocr
python scripts/bootstrap_service_envs.py --service perception_detect
python scripts/bootstrap_service_envs.py --service vision
```

The script installs the editable `agent-controller` package with the correct
extra:

| Service | Default extras |
|---|---|
| `perception_ocr` | `ocr-cpu` (use `ocr-gpu` on CUDA machines) |
| `perception_detect` | `detect` |
| `vision` | `vision` |

To override extras (e.g. GPU OCR):

```bash
python scripts/bootstrap_service_envs.py --service perception_ocr --extras ocr-gpu
```

## Running services

### MCP mode (default)

When a service is enabled with `MODE=mcp`, `McpManager` starts it automatically
as a stdio subprocess. Manual start is only needed for debugging:

```bash
python -m agent_controller.services.perception_ocr.mcp_server
python -m agent_controller.services.perception_detect.mcp_server
python -m agent_controller.services.vision.mcp_server
```

### HTTP mode

Start the service manually and point the agent at it:

```bash
# OCR
python -m uvicorn agent_controller.services.perception_ocr.http_server:app --port 8001

# Detection
python -m uvicorn agent_controller.services.perception_detect.http_server:app --port 8002

# Vision
python -m uvicorn agent_controller.services.vision.http_server:app --port 8003
```

Then set the matching `SERVICES_*_URL` and `SERVICES_*_MODE=http`.

### Service endpoints

Each HTTP server exposes a health endpoint and service-specific endpoints:

| Service | Endpoints |
|---|---|
| `perception_ocr` | `POST /recognize`, `GET /backends`, `GET /health` |
| `perception_detect` | `POST /detect`, `GET /backends`, `GET /health` |
| `vision` | `POST /complete`, `POST /describe`, `POST /locate`, `GET /health` |

## How the agent routes to services

1. `register_builtin_services()` registers a factory and health checker for each
   service in `ServiceRegistry`.
2. At runtime, `ServiceRegistry.get_client("<name>")` checks whether the
   service is enabled and builds either an `Mcp*Client` or `Http*Client`.
3. The agent's normal call sites transparently use the returned client:
   - `get_ocr_engine()` → `ServiceOcrEngine`
   - `get_detector()` → `ServiceDetector`
   - `LookTool` / `VisionLLMExpert` / `UiTarsExpert` → service vision client
4. If the service fails or is unreachable, the code logs a warning and falls
   back to the local in-process implementation.

## Diagnostics

Check service status from the CLI:

```bash
python -m agent_controller.cli services
```

This reports whether each service is enabled, which mode/python/URL it uses,
whether it is reachable, and whether its heavy dependencies can be imported.

Programmatic access:

```python
from agent_controller.services import register_builtin_services
from agent_controller.services.diagnostics import diagnose_all_services
from agent_controller.services.registry import ServiceRegistry

register_builtin_services()
for status in diagnose_all_services():
    print(status)
```

## Bundle integration

`scripts/build_bundle.py` creates relocatable Windows bundles. It now builds a
service venv for each enabled service under `services/env-<name>/` inside the
bundle:

```bash
python scripts/build_bundle.py --profile cpu --output dist
python scripts/build_bundle.py --profile gpu --output dist
```

The bundle launchers set `AGENT_CONTROLLER_HOME` so `find_service_python()`
discovers `AGENT_CONTROLLER_HOME/services/env-<name>/` automatically. The OCR
service extra is chosen based on profile: `ocr-cpu` for CPU bundles, `ocr-gpu`
for GPU bundles.

## Version management and CI

A small helper keeps `pyproject.toml` version bumps mechanical and reviewable:

```bash
python scripts/bump_version.py patch   # 0.1.0 -> 0.1.1
python scripts/bump_version.py minor   # 0.1.1 -> 0.2.0
python scripts/bump_version.py major   # 0.2.0 -> 1.0.0
```

CI (`.github/workflows/ci.yml`) runs the non-integration test suite on
Windows and lints with `ruff` on Ubuntu:

```bash
pytest -m "not integration" -q
ruff check src tests scripts
```

## Backward compatibility

- Services are opt-in; every code path falls back to the legacy local
  implementation when a service is disabled or unreachable.
- Legacy `MCP_PERCEPTION_OCR_ENABLED`, `MCP_PERCEPTION_DETECT_ENABLED`, and
  `MCP_VISION_ENABLED` flags are still read by `McpManager`.
- Local module paths (`agent_controller.agent.vision`,
  `agent_controller.grounding.vision`) remain as re-export shims so external
  callers do not need to change imports.

## Troubleshooting

| Symptom | Likely cause | Fix |
|---|---|---|
| "service is not enabled" | Flag is false | Set `SERVICES_*_ENABLED=true` |
| "MCP service not running" | Venv missing or server crashed | Run `bootstrap_service_envs.py` and check logs |
| Service unreachable in HTTP mode | Wrong URL / server not started | Verify `SERVICES_*_URL` and the uvicorn port |
| Local fallback is slow | Service failed silently | Check stderr / set `LOG_LEVEL=DEBUG` |
| cuDNN collision on Windows | Heavy libs loaded in same process | Keep services enabled so each runs in its own process |
