import tempfile
from pathlib import Path

from agent_controller.config import Settings


def test_settings_default_values():
    s = Settings()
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
    s = Settings()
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
    assert s.memory_recall_strategy == "similarity"


def test_recovery_defaults():
    s = Settings()
    assert s.recovery_enabled is True
    assert s.recovery_stuck_threshold == 2


def test_memory_recall_strategy_env_override(monkeypatch):
    monkeypatch.setenv("MEMORY_RECALL_STRATEGY", "recent")
    s = Settings()
    assert s.memory_recall_strategy == "recent"
