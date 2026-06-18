from agent_controller.config import Settings


def test_settings_default_values():
    s = Settings()
    assert s.detector_backend == "mock"
    assert s.log_level == "INFO"
