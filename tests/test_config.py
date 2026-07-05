import tempfile
from pathlib import Path

from agent_controller.config import Settings


def test_settings_default_values():
    s = Settings(_env_file=None)
    assert s.detector_backend == "opencv"
    assert s.log_level == "INFO"


def test_settings_env_override(monkeypatch):
    monkeypatch.setenv("DETECTOR_BACKEND", "omniparser")
    monkeypatch.setenv("LOG_LEVEL", "DEBUG")
    monkeypatch.setenv("LLM_API_KEY", "test-key")
    s = Settings()
    assert s.detector_backend == "omniparser"
    assert s.log_level == "DEBUG"
    assert s.llm_api_key == "test-key"


def test_settings_dotenv_loading():
    with tempfile.TemporaryDirectory() as tmpdir:
        env_file = Path(tmpdir) / ".env"
        env_file.write_text(
            "DETECTOR_BACKEND=omniparser\nLOG_LEVEL=WARNING\nVISION_API_KEY=vision-secret\n",
            encoding="utf-8",
        )
        s = Settings(_env_file=str(env_file))
        assert s.detector_backend == "omniparser"
        assert s.log_level == "WARNING"
        assert s.vision_api_key == "vision-secret"


def test_omniparser_defaults():
    s = Settings(_env_file=None)
    assert s.omniparser_weights_dir == "weights"
    assert s.omniparser_enable_caption is False
    assert s.omniparser_device == "auto"


def test_verify_actions_default_true():
    s = Settings()
    assert s.verify_actions is True


def test_memory_defaults():
    s = Settings()
    assert s.memory_enabled is True
    assert s.memory_path == "memory/trajectories.json"
    assert s.memory_recall_limit == 5
    assert s.memory_recall_strategy == "info_theoretic"


def test_recovery_defaults():
    s = Settings()
    assert s.recovery_enabled is True
    assert s.recovery_stuck_threshold == 2


def test_memory_recall_strategy_env_override(monkeypatch):
    monkeypatch.setenv("MEMORY_RECALL_STRATEGY", "recent")
    s = Settings()
    assert s.memory_recall_strategy == "recent"


def test_code_and_skill_defaults():
    s = Settings()
    assert s.code_sandbox_mode == "restricted"
    assert s.code_working_dir == "."
    assert s.code_exec_timeout == 30
    assert s.skill_enabled is True
    assert s.skill_paths == ""
    assert s.skill_default_timeout == 600


def test_code_and_skill_env_overrides(monkeypatch):
    monkeypatch.setenv("CODE_SANDBOX_MODE", "unrestricted")
    monkeypatch.setenv("CODE_WORKING_DIR", "/tmp/agent")
    monkeypatch.setenv("CODE_EXEC_TIMEOUT", "60")
    monkeypatch.setenv("SKILL_ENABLED", "false")
    monkeypatch.setenv("SKILL_PATHS", "/tmp/skills")
    monkeypatch.setenv("SKILL_DEFAULT_TIMEOUT", "300")
    from agent_controller.config import Settings
    s = Settings()
    assert s.code_sandbox_mode == "unrestricted"
    assert s.code_working_dir == "/tmp/agent"
    assert s.code_exec_timeout == 60
    assert s.skill_enabled is False
    assert s.skill_paths == "/tmp/skills"
    assert s.skill_default_timeout == 300


def test_mcp_defaults():
    s = Settings()
    assert s.mcp_playwright_enabled is True
    assert s.mcp_uia_enabled is True
    assert s.mcp_host_enabled is False


def test_mcp_env_overrides(monkeypatch):
    monkeypatch.setenv("MCP_PLAYWRIGHT_ENABLED", "false")
    monkeypatch.setenv("MCP_UIA_ENABLED", "false")
    monkeypatch.setenv("MCP_HOST_ENABLED", "true")
    from agent_controller.config import Settings
    s = Settings()
    assert s.mcp_playwright_enabled is False
    assert s.mcp_uia_enabled is False
    assert s.mcp_host_enabled is True


def test_mcp_context7_default():
    s = Settings()
    assert s.mcp_context7_enabled is True


def test_mcp_context7_env_override(monkeypatch):
    monkeypatch.setenv("MCP_CONTEXT7_ENABLED", "false")
    from agent_controller.config import Settings
    s = Settings()
    assert s.mcp_context7_enabled is False


def test_services_perception_ocr_defaults():
    s = Settings(_env_file=None)
    assert s.services_perception_ocr_enabled is True
    assert s.services_perception_ocr_mode == "mcp"
    assert s.services_perception_ocr_url == ""
    assert s.services_perception_ocr_python == ""
    assert s.services_perception_ocr_timeout == 120


def test_services_perception_ocr_env_overrides(monkeypatch):
    monkeypatch.setenv("SERVICES_PERCEPTION_OCR_ENABLED", "false")
    monkeypatch.setenv("SERVICES_PERCEPTION_OCR_MODE", "http")
    monkeypatch.setenv("SERVICES_PERCEPTION_OCR_URL", "http://localhost:8001")
    monkeypatch.setenv("SERVICES_PERCEPTION_OCR_PYTHON", ".venv/python")
    monkeypatch.setenv("SERVICES_PERCEPTION_OCR_TIMEOUT", "60")
    from agent_controller.config import Settings

    s = Settings()
    assert s.services_perception_ocr_enabled is False
    assert s.services_perception_ocr_mode == "http"
    assert s.services_perception_ocr_url == "http://localhost:8001"
    assert s.services_perception_ocr_python == ".venv/python"
    assert s.services_perception_ocr_timeout == 60


def test_services_perception_detect_defaults():
    s = Settings()
    assert s.services_perception_detect_enabled is False
    assert s.services_perception_detect_mode == "mcp"
    assert s.services_perception_detect_url == ""
    assert s.services_perception_detect_python == ""
    assert s.services_perception_detect_timeout == 120


def test_services_perception_detect_env_overrides(monkeypatch):
    monkeypatch.setenv("SERVICES_PERCEPTION_DETECT_ENABLED", "true")
    monkeypatch.setenv("SERVICES_PERCEPTION_DETECT_MODE", "http")
    monkeypatch.setenv("SERVICES_PERCEPTION_DETECT_URL", "http://localhost:8002")
    monkeypatch.setenv("SERVICES_PERCEPTION_DETECT_PYTHON", ".venv/python")
    monkeypatch.setenv("SERVICES_PERCEPTION_DETECT_TIMEOUT", "60")
    from agent_controller.config import Settings
    s = Settings()
    assert s.services_perception_detect_enabled is True
    assert s.services_perception_detect_mode == "http"
    assert s.services_perception_detect_url == "http://localhost:8002"
    assert s.services_perception_detect_python == ".venv/python"
    assert s.services_perception_detect_timeout == 60


def test_services_vision_defaults():
    s = Settings()
    assert s.services_vision_enabled is False
    assert s.services_vision_mode == "mcp"
    assert s.services_vision_url == ""
    assert s.services_vision_python == ""
    assert s.services_vision_timeout == 120


def test_services_vision_env_overrides(monkeypatch):
    monkeypatch.setenv("SERVICES_VISION_ENABLED", "true")
    monkeypatch.setenv("SERVICES_VISION_MODE", "http")
    monkeypatch.setenv("SERVICES_VISION_URL", "http://localhost:8003")
    monkeypatch.setenv("SERVICES_VISION_PYTHON", ".venv/python")
    monkeypatch.setenv("SERVICES_VISION_TIMEOUT", "90")
    from agent_controller.config import Settings
    s = Settings()
    assert s.services_vision_enabled is True
    assert s.services_vision_mode == "http"
    assert s.services_vision_url == "http://localhost:8003"
    assert s.services_vision_python == ".venv/python"
    assert s.services_vision_timeout == 90


def test_legacy_mcp_perception_detect_and_vision_defaults():
    s = Settings()
    assert s.mcp_perception_detect_enabled is False
    assert s.mcp_vision_enabled is False


def test_phase3_config_defaults():
    from agent_controller.config import settings

    assert settings.reflection_enabled is True
    assert settings.experience_auto_extract is True
    assert settings.experience_skill_extract_threshold == 3
    assert settings.experience_store_path.endswith("experience_skills.json")
    assert settings.anti_patterns_path.endswith("anti_patterns.json")


def test_phase4_bon_config_defaults():
    s = Settings()
    assert s.planning_bon_enabled is False
    assert s.planning_bon_n == 3
    assert s.planning_bon_temperature == 0.7
    assert s.planning_judge_model == ""


def test_phase4_bon_env_overrides(monkeypatch):
    monkeypatch.setenv("PLANNING_BON_ENABLED", "true")
    monkeypatch.setenv("PLANNING_BON_N", "5")
    monkeypatch.setenv("PLANNING_BON_TEMPERATURE", "0.9")
    monkeypatch.setenv("PLANNING_JUDGE_MODEL", "gpt-4o")
    from agent_controller.config import Settings
    s = Settings()
    assert s.planning_bon_enabled is True
    assert s.planning_bon_n == 5
    assert s.planning_bon_temperature == 0.9
    assert s.planning_judge_model == "gpt-4o"


def test_preprocess_settings_defaults():
    s = Settings()
    assert s.perception_preprocess_enabled is True
    assert s.perception_max_height == 1080
    assert s.perception_ocr_binarize is False


def test_settings_uses_agent_controller_home(monkeypatch, tmp_path):
    import importlib
    import sys

    home = tmp_path / "bundle"
    home.mkdir()
    env_file = home / ".env"
    env_file.write_text("DETECTOR_BACKEND=omniparser\n", encoding="utf-8")
    monkeypatch.setenv("AGENT_CONTROLLER_HOME", str(home))

    config_module = sys.modules["agent_controller.config"]
    original = config_module
    try:
        reloaded = importlib.reload(config_module)
        assert reloaded._BUNDLE_ENV_FILE == str(env_file)
        s = reloaded.Settings()
        assert s.detector_backend == "omniparser"
    finally:
        sys.modules["agent_controller.config"] = original
        importlib.reload(original)


def test_settings_falls_back_to_cwd_dotenv(monkeypatch, tmp_path):
    import importlib
    import sys

    monkeypatch.delenv("AGENT_CONTROLLER_HOME", raising=False)
    monkeypatch.chdir(tmp_path)
    env_file = tmp_path / ".env"
    env_file.write_text("LOG_LEVEL=ERROR\n", encoding="utf-8")

    config_module = sys.modules["agent_controller.config"]
    original = config_module
    try:
        reloaded = importlib.reload(config_module)
        # Fallback branch: relative ".env" resolved against the chdir'd cwd.
        assert reloaded._BUNDLE_ENV_FILE == ".env"
        s = reloaded.Settings()
        assert s.log_level == "ERROR"
    finally:
        sys.modules["agent_controller.config"] = original
        importlib.reload(original)
