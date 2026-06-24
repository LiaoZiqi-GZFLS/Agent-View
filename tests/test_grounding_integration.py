from agent_controller.config import Settings


def test_grounding_defaults():
    s = Settings()
    assert s.grounding_enabled is True
    assert s.grounding_confidence_threshold == 0.6
    assert s.grounding_escalate_to_vision is True
