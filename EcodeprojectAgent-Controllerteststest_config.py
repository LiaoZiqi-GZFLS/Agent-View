from agent_controller.config import settings


def test_phase3_config_defaults():
    assert settings.reflection_enabled is True
    assert settings.experience_auto_extract is True
    assert settings.experience_skill_extract_threshold == 3
    assert settings.experience_store_path.endswith("experience_skills.json")
    assert settings.anti_patterns_path.endswith("anti_patterns.json")
