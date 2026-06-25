from agent_controller.config import Settings


def test_grounding_defaults():
    s = Settings()
    assert s.grounding_enabled is True
    assert s.grounding_confidence_threshold == 0.6
    assert s.grounding_escalate_to_vision is True


from unittest.mock import patch

from agent_controller.grounding.router import ground_target
from agent_controller.grounding.models import GroundingCandidate, GroundingResult
from agent_controller.perception.detector import UIElement
from agent_controller.representation.formatter import ScreenRepresentation


def _rep_with(el):
    return ScreenRepresentation([el])


def test_disabled_uses_resolve_path():
    el = UIElement(type="button", bbox=(10, 20, 40, 20), confidence=0.9, text="OK")
    rep = _rep_with(el)
    with patch("agent_controller.grounding.router.settings") as st:
        st.grounding_enabled = False
        out = ground_target(rep, "btn_1")
    assert out == (30, 30, el)  # center of (10,20,40,20)


def test_enabled_routes_through_router_and_threads_element():
    el = UIElement(type="button", bbox=(0, 0, 10, 10), confidence=0.9, text="OK")
    rep = _rep_with(el)
    cand = GroundingCandidate(111, 222, 0.9, "text", element=el)
    with patch("agent_controller.grounding.router.settings") as st, \
         patch("agent_controller.grounding.router.get_router") as get_r:
        st.grounding_enabled = True
        get_r.return_value.resolve.return_value = GroundingResult(candidate=cand)
        out = ground_target(rep, "OK")
    assert out == (111, 222, el)


def test_router_error_falls_back_to_resolve():
    el = UIElement(type="button", bbox=(10, 20, 40, 20), confidence=0.9, text="OK")
    rep = _rep_with(el)
    with patch("agent_controller.grounding.router.settings") as st, \
         patch("agent_controller.grounding.router.get_router") as get_r:
        st.grounding_enabled = True
        get_r.return_value.resolve.side_effect = RuntimeError("router broke")
        out = ground_target(rep, "btn_1")
    assert out == (30, 30, el)  # fell back to resolve()


def test_miss_returns_none():
    el = UIElement(type="button", bbox=(0, 0, 10, 10), confidence=0.9, text="OK")
    rep = _rep_with(el)
    with patch("agent_controller.grounding.router.settings") as st, \
         patch("agent_controller.grounding.router.get_router") as get_r:
        st.grounding_enabled = True
        get_r.return_value.resolve.return_value = GroundingResult(candidate=None)
        out = ground_target(rep, "不存在的东西")
    assert out is None
