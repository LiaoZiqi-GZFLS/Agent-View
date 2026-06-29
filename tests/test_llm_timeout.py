"""#7: every litellm call is bounded by llm_timeout / llm_num_retries."""
from unittest.mock import patch

from agent_controller.memory.reflection import ReflectionEngine
from agent_controller.memory.skill_extractor import ExperienceSkillExtractor
from agent_controller.planning.manager import Manager


class _Resp:
    """Minimal litellm response stand-in with one choice whose content is '[]'."""

    def __init__(self):
        msg = type("M", (), {"content": "[]"})()
        choice = type("C", (), {"message": msg})()
        self.choices = [choice]


def test_manager_complete_passes_timeout_and_retries():
    seen = {}

    def fake_completion(**kwargs):
        seen.update(kwargs)
        return _Resp()

    with patch("agent_controller.planning.manager.settings") as st, \
         patch("agent_controller.planning.manager.litellm.completion", side_effect=fake_completion):
        st.planning_model = ""
        st.llm_model = "m"
        st.llm_api_key = "k"
        st.llm_base_url = ""
        st.llm_timeout = 90
        st.llm_num_retries = 2
        Manager(model="m", api_key="k")._complete("p", "s")

    assert seen["timeout"] == 90
    assert seen["num_retries"] == 2


def test_manager_complete_omits_bounds_when_zero():
    seen = {}

    def fake_completion(**kwargs):
        seen.update(kwargs)
        return _Resp()

    with patch("agent_controller.planning.manager.settings") as st, \
         patch("agent_controller.planning.manager.litellm.completion", side_effect=fake_completion):
        st.llm_timeout = 0
        st.llm_num_retries = 0
        Manager(model="m", api_key="k")._complete("p", "s")

    assert "timeout" not in seen
    assert "num_retries" not in seen


def test_reflection_complete_passes_timeout_and_retries():
    seen = {}

    def fake_completion(**kwargs):
        seen.update(kwargs)
        msg = type("M", (), {"content": "{}"})()
        return type("R", (), {"choices": [type("C", (), {"message": msg})()]})()

    with patch("agent_controller.memory.reflection.settings") as st, \
         patch("litellm.completion", side_effect=fake_completion):
        st.llm_model = "m"
        st.llm_api_key = "k"
        st.llm_base_url = ""
        st.llm_timeout = 75
        st.llm_num_retries = 3
        ReflectionEngine(model="m", api_key="k")._complete("p", "s")

    assert seen["timeout"] == 75
    assert seen["num_retries"] == 3


def test_skill_extractor_complete_passes_timeout_and_retries():
    seen = {}

    def fake_completion(**kwargs):
        seen.update(kwargs)
        msg = type("M", (), {"content": "{}"})()
        return type("R", (), {"choices": [type("C", (), {"message": msg})()]})()

    with patch("agent_controller.memory.skill_extractor.settings") as st, \
         patch("litellm.completion", side_effect=fake_completion):
        st.llm_model = "m"
        st.llm_api_key = "k"
        st.llm_base_url = ""
        st.llm_timeout = 50
        st.llm_num_retries = 1
        ExperienceSkillExtractor(model="m", api_key="k")._complete("p", "s")

    assert seen["timeout"] == 50
    assert seen["num_retries"] == 1
