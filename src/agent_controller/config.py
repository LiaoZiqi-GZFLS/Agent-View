import os
from typing import Literal, Optional

from pydantic import field_validator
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

    # LLM
    llm_model: str = "deepseek/deepseek-chat"
    llm_api_key: str | None = None
    llm_base_url: str = ""

    # LLM call bounds (#7): a stuck provider must never block a task forever.
    # Applied to every litellm call (Manager/Reflection/skill-extraction) and to
    # the agent's LiteLLMModel. timeout is per-call seconds (0 => no timeout,
    # litellm default); num_retries caps automatic retries (0 => none).
    llm_timeout: int = 60
    llm_num_retries: int = 1

    # Local-only model cost map: avoids litellm blocking startup while fetching
    # https://raw.githubusercontent.com/BerriAI/litellm/main/...
    litellm_local_model_cost_map: bool = True

    # Vision LLM (fallback)
    vision_model: str = ""
    vision_api_key: str | None = None
    vision_base_url: str = ""

    # Local vision model self-hosting (vision_status / vision_serve skills)
    vision_serve_bin: str = ""                       # VISION_SERVE_BIN
    vision_serve_ngl: int = 99                       # VISION_SERVE_NGL
    vision_serve_ctx: int = 4096                     # VISION_SERVE_CTX
    vision_serve_host: str = "127.0.0.1"             # VISION_SERVE_HOST
    vision_serve_extra_args: str = "--jinja"         # VISION_SERVE_EXTRA_ARGS
    vision_serve_config_path: str = "memory/vision_servers.json"  # VISION_SERVE_CONFIG_PATH
    vision_serve_timeout: int = 300                  # VISION_SERVE_TIMEOUT

    # look backend (Kimi-VL / multimodal fallback) -> drives VISION_BASE_URL
    vision_look_model_path: str = ""                 # VISION_LOOK_MODEL_PATH
    vision_look_mmproj_path: str = ""                # VISION_LOOK_MMPROJ_PATH
    vision_look_port: int = 8001                     # VISION_LOOK_PORT

    # grounding backend (UI-TARS) -> drives GROUNDING_UITARS_BASE_URL
    vision_grounding_model_path: str = ""            # VISION_GROUNDING_MODEL_PATH
    vision_grounding_mmproj_path: str = ""           # VISION_GROUNDING_MMPROJ_PATH
    vision_grounding_port: int = 8000                # VISION_GROUNDING_PORT


    # Detection
    detector_backend: Literal["mock", "opencv", "omniparser"] = "opencv"

    # Heuristic type classification for the OpenCV detector: relabel generic
    # "element" boxes as button/input/icon by geometry. Experimental, opt-in;
    # off => every OpenCV box stays "element" (byte-for-byte today's behavior).
    detector_opencv_classify: bool = False

    # UIA-augmented perception (inject native scrollbar/window-button/slider
    # controls into the screen markup; Windows-only, best-effort, no-op elsewhere)
    perception_uia_controls: bool = True

    # UIA state injection: broaden the above enumeration to stateful controls
    # (checkbox/radio/edit/combobox) and attach each control's UIA pattern state
    # (checked / value="…" / scroll % / slider value / expand-collapse) to the
    # markup. Windows-only, best-effort; off => the 3-control path above, no state.
    perception_uia_state: bool = True

    # Windows-MCP 感知增强：完整 UIA 树 + 可滚动区域。
    perception_uia_full_tree: bool = False   # 注入完整可交互树（默认仅精简补漏）
    perception_uia_scrollable: bool = True   # 注入可滚动容器 + 滚动位置
    perception_uia_max_items: int = 0        # list/tree items 注入上限（0=不注入 items）

    # OCR
    # OCR: "auto" selects GPU PaddleOCR -> CPU EasyOCR -> Tesseract -> CPU
    # PaddleOCR. Explicit "paddleocr"/"easyocr"/"tesseract" bypasses
    # auto-detection. "tesseract" is a pure-CPU lightweight fallback (chi_sim+eng)
    # that requires pytesseract + a system tesseract binary.
    ocr_backend: Literal["auto", "paddleocr", "easyocr", "tesseract", "mcp"] = "auto"

    # OCR device for PaddleOCR: "auto" uses GPU when a CUDA-enabled paddle build
    # is present (else CPU), "gpu" forces GPU, "cpu" forces CPU. Best-effort —
    # an unavailable GPU degrades to CPU rather than raising.
    ocr_device: Literal["auto", "gpu", "cpu"] = "auto"

    # Subprocess worker timeout (seconds) for the isolated PaddleOCR worker.
    # Covers initialization + one OCR request; the worker is restarted on timeout.
    ocr_paddle_worker_timeout: int = 120

    @field_validator("ocr_paddle_worker_timeout")
    @classmethod
    def _validate_paddle_worker_timeout(cls, v: int) -> int:
        if v < 5:
            raise ValueError("ocr_paddle_worker_timeout must be at least 5 seconds")
        return v

    # OCR only the active (foreground) window region instead of the whole
    # desktop. On CPU, full-screen OCR runs ~0.8s per text region (60-100s on a
    # busy desktop, tripping the sandbox timeout); cropping to the foreground
    # window cuts that to the handful of regions the agent actually acts on.
    # Best-effort: no usable foreground window => full-screen OCR (the fallback).
    perception_ocr_active_window_only: bool = True

    # OpenCV screenshot preprocessing: cap tall screenshots to 1080p height and
    # apply light denoising before detector / OCR. Master switch; when False the
    # pipeline is byte-for-byte the previous behavior.
    perception_preprocess_enabled: bool = True

    # Maximum screenshot height in pixels. Images taller than this are uniformly
    # scaled down so height == max_height, preserving aspect. <= 0 disables only
    # the resize (denoising still runs if the master switch is on).
    perception_max_height: int = 1080

    # OCR branch: enable adaptive threshold + invert + morphology opening to
    # remove fine specks. Default is grayscale + Gaussian denoise only, because
    # binarization can hurt deep-learning OCR on many real UIs.
    perception_ocr_binarize: bool = False

    # Layer 1: QR-code detection
    perception_qrcode_enabled: bool = True

    # Layer 2: async enhancement master switch
    perception_async_enhance_enabled: bool = True

    # Layer 2: UI-TARS binding
    perception_uitars_add_new_elements: bool = False  # conservative default

    # Layer 2: OpenCV container filtering. Area ratios are fractions of total
    # screen area; aspect is width/height; edge ratio is edge-pixel coverage
    # along the candidate perimeter.
    perception_container_min_area_ratio: float = 0.001
    perception_container_max_area_ratio: float = 0.80
    perception_container_min_aspect: float = 0.1
    perception_container_max_aspect: float = 10.0
    perception_container_min_edge_ratio: float = 0.30

    # OmniParser
    omniparser_weights_dir: str = "weights"
    omniparser_enable_caption: bool = False
    omniparser_device: Literal["auto", "cuda", "cpu"] = "auto"

    # Action verification (post-action screenshot diff)
    verify_actions: bool = True

    # Native UIA action channel: use UIA patterns before pyautogui for native
    # controls. Windows-only, best-effort, falls back to mouse.
    action_prefer_uia: bool = True

    # Per-monitor DPI scaling: pick the scale of the monitor containing the target
    # window/point instead of assuming the primary monitor. Windows-only.
    action_per_monitor_dpi: bool = True

    # Mixture-of-Grounding (Phase 2): route action-tool targets through a
    # multi-expert router (Explicit/Text/UIA/Detector/Playwright/VisionLLM).
    # On by default (full takeover); falls back to resolve() on disable/error.
    grounding_enabled: bool = True               # GROUNDING_ENABLED
    grounding_confidence_threshold: float = 0.6  # short-circuit bar in the router
    grounding_escalate_to_vision: bool = True    # escalate to the Vision LLM expert

    # UI-TARS grounding expert (Phase: local-model vision grounding). Off by
    # default ⇒ applicability 0.0 ⇒ no behavior change. Served behind a local
    # OpenAI-compatible endpoint (vLLM/SGLang). Confidence 0.85 >= the 0.6
    # threshold so a hit short-circuits the generic VisionLLM expert.
    grounding_uitars_enabled: bool = False         # GROUNDING_UITARS_ENABLED
    grounding_uitars_model: str = ""               # served UI-TARS model name
    grounding_uitars_base_url: str = ""            # OpenAI-compatible endpoint
    grounding_uitars_api_key: str = ""
    grounding_uitars_coord_space: str = "normalized_1000"  # normalized_1000 / normalized_1 / absolute
    grounding_uitars_confidence: float = 0.85      # candidate confidence
    grounding_uitars_applicability: float = 0.2    # router try-order weight (> VisionLLM's 0.1)

    # Action memory (record successful trajectories, recall on similar tasks)
    memory_enabled: bool = True
    memory_path: str = "memory/trajectories.json"
    memory_recall_limit: int = 5
    memory_recall_strategy: Literal["recent", "similarity", "info_theoretic"] = "info_theoretic"

    # Error recovery Level 4 (checkpoint & restore)
    recovery_enabled: bool = True
    recovery_stuck_threshold: int = 2

    # Hierarchical planning (Agent-S Manager/Worker; Phase 1). On by default;
    # planning_enabled=False restores today's flat agent.run loop.
    planning_enabled: bool = True           # on by default; False → flat loop escape hatch
    planning_skip_simple: bool = True       # #6: bypass planning for trivially simple tasks
    planning_model: str = ""                # "" → use llm_model
    planning_max_subtasks: int = 20         # hard loop ceiling
    planning_max_failures: int = 3          # consecutive subtask failures → abort
    planning_replan: bool = True            # PHP; false = plan-once

    # Phase 4: plan-level Behavior Best-of-N (opt-in; adds N-1 LLM calls).
    planning_bon_enabled: bool = False       # master switch (default off — extra cost)
    planning_bon_n: int = 3                   # candidate plans to sample
    planning_bon_temperature: float = 0.7     # sampling temperature for diversity
    planning_judge_model: str = ""            # "" → planning_model → llm_model

    # Phase 3: experience memory + reflection
    reflection_enabled: bool = True                  # REFLECTION_ENABLED
    # #5: only reflect (an extra LLM call) when the run failed OR accumulated at
    # least this many steps. Short successful tasks (the common case) skip it.
    # 0 => reflect on every recorded run (the pre-#5 behavior).
    reflection_min_steps: int = 5                    # REFLECTION_MIN_STEPS
    reflection_model: Optional[str] = None           # REFLECTION_MODEL
    experience_auto_extract: bool = True             # EXPERIENCE_AUTO_EXTRACT
    experience_skill_extract_threshold: int = 3      # EXPERIENCE_SKILL_EXTRACT_THRESHOLD
    experience_store_path: str = "memory/experience_skills.json"  # EXPERIENCE_STORE_PATH
    anti_patterns_path: str = "memory/anti_patterns.json"         # ANTI_PATTERNS_PATH

    # Windows-MCP 工具集成：危险工具逐次确认门控（confirm_each）。
    # true=默认每次确认；false=信任环境全放行。
    dangerous_tools_confirm: bool = True

    # Windows-MCP 工具组开关
    input_tools_enabled: bool = True       # Move/Shortcut/Wait/WaitFor/Multi*
    window_tools_enabled: bool = True      # App/Process 工具组
    system_tools_enabled: bool = True      # Clipboard/Notification/Registry

    # FileSystem 扩展工具
    filesystem_tool_enabled: bool = True   # FileSystem 扩展工具
    scrape_tool_enabled: bool = True       # Scrape 网页抓取
    powershell_tool_enabled: bool = False  # 全开放 PowerShell（默认关，需显式开 + 确认）

    # Code execution and file operations
    code_sandbox_mode: Literal["restricted", "confirm_each", "unrestricted"] = "restricted"
    code_working_dir: str = "."
    code_exec_timeout: int = 30

    # Skill system
    skill_enabled: bool = True
    skill_paths: str = ""
    skill_default_timeout: int = 600

    # Built-in MCP servers
    mcp_playwright_enabled: bool = True
    mcp_uia_enabled: bool = True
    mcp_context7_enabled: bool = True
    mcp_host_enabled: bool = False
    mcp_firecrawl_enabled: bool = False
    firecrawl_api_key: str = ""
    firecrawl_api_url: str = ""
    mcp_duckduckgo_enabled: bool = True

    # Perception MCP servers (optional; off by default so existing local backends
    # remain unchanged). Each server runs in its own stdio subprocess to keep
    # heavy OCR/detector/vision dependencies out of the main agent process.
    #
    # DEPRECATED: prefer SERVICES_PERCEPTION_OCR_* below. These flags are kept
    # for backward compatibility and are honored if the services flags are off.
    mcp_perception_ocr_enabled: bool = False
    mcp_perception_detect_enabled: bool = False
    mcp_vision_enabled: bool = False

    # Services configuration (microservices architecture).
    # Each peripheral service can run in-process (default/legacy), via local MCP
    # stdio, or via remote HTTP. Mode is "mcp" or "http". When mode=mcp and
    # services_<name>_python is empty, the launcher looks for a pre-built venv at
    # services/env-<name>/ and falls back to the current interpreter.
    services_perception_ocr_enabled: bool = False
    services_perception_ocr_mode: Literal["mcp", "http"] = "mcp"
    services_perception_ocr_url: str = ""
    services_perception_ocr_python: str = ""
    services_perception_ocr_timeout: int = 120

    # Perception detection service (local venv / MCP / HTTP)
    services_perception_detect_enabled: bool = False
    services_perception_detect_mode: Literal["mcp", "http"] = "mcp"
    services_perception_detect_url: str = ""
    services_perception_detect_python: str = ""
    services_perception_detect_timeout: int = 120

    # Vision / UI-TARS grounding service (local venv / MCP / HTTP)
    services_vision_enabled: bool = False
    services_vision_mode: Literal["mcp", "http"] = "mcp"
    services_vision_url: str = ""
    services_vision_python: str = ""
    services_vision_timeout: int = 120

    # Open-WebSearch MCP server (external, npx/Node). Keyless multi-engine web
    # search (bing/baidu/brave/exa/duckduckgo/csdn/juejin/startpage/sogou).
    # Useful where DuckDuckGo is unreachable (e.g. mainland China). Default off
    # because it needs a Node/npx runtime.
    mcp_open_websearch_enabled: bool = False
    open_websearch_default_engine: str = "bing"      # -> DEFAULT_SEARCH_ENGINE
    open_websearch_allowed_engines: str = ""          # -> ALLOWED_SEARCH_ENGINES (empty = all)
    open_websearch_use_proxy: bool = False            # -> USE_PROXY (restricted regions)
    open_websearch_proxy_url: str = ""                # -> PROXY_URL

    # Logging
    log_level: Literal["DEBUG", "INFO", "WARNING", "ERROR", "CRITICAL"] = "INFO"

    # glog (Google Logging) verbosity for PaddlePaddle/PaddleOCR. Paddle emits a
    # benign "WARNING: Logging before InitGoogleLogging() is written to STDERR"
    # line (and a paired W-level gpu_resources.cc note) at import/init. This maps
    # to GLOG_minloglevel (0=INFO, 1=WARNING, 2=ERROR, 3=FATAL); default 2 hides
    # those W-level lines for a clean startup. Set to 0 to restore full paddle
    # logging. Only applied via os.environ.setdefault, so an explicitly exported
    # GLOG_minloglevel always wins.
    glog_minloglevel: int = 2

    # Debug output for visual tools (screenshot / look / ground). When enabled,
    # the raw output of these tools is printed to stdout with a [DEBUG] header
    # so users can inspect exactly what perception/vision returns. Controlled by
    # the --debug-visual CLI flag or the DEBUG_VISUAL environment variable.
    debug_visual: bool = False


settings = Settings()
