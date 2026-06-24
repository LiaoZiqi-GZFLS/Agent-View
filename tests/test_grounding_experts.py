# tests/test_grounding_experts.py
from agent_controller.grounding.experts import (
    ExplicitReferenceExpert,
    TextExpert,
)
from agent_controller.grounding.models import GroundingQuery
from agent_controller.perception.detector import UIElement
from agent_controller.representation.formatter import ScreenRepresentation


def _rep(elements):
    return ScreenRepresentation(elements)


def _query(target, elements):
    rep = _rep(elements)
    return GroundingQuery(target=target, representation=rep)


def test_explicit_grounds_by_id():
    el = UIElement(type="button", bbox=(100, 200, 40, 20), confidence=0.95, text="OK")
    q = _query("btn_1", [el])
    exp = ExplicitReferenceExpert()
    assert exp.applicability(q) == 1.0
    cand = exp.ground(q)
    assert (cand.x, cand.y) == (120, 210)  # center
    assert cand.confidence == 1.0
    assert cand.element is el


def test_explicit_grounds_by_coordinate():
    q = _query("300,400", [])
    exp = ExplicitReferenceExpert()
    assert exp.applicability(q) == 1.0
    cand = exp.ground(q)
    assert (cand.x, cand.y) == (300, 400)
    assert cand.confidence == 1.0


def test_explicit_skips_plain_text():
    q = _query("提交", [])
    assert ExplicitReferenceExpert().applicability(q) == 0.0


def test_text_exact_match_high_confidence():
    el = UIElement(type="button", bbox=(0, 0, 10, 10), confidence=0.9, text="提交")
    q = _query("提交", [el])
    exp = TextExpert()
    assert exp.applicability(q) > 0.0
    cand = exp.ground(q)
    assert cand.confidence == 0.9
    assert cand.element is el


def test_text_substring_match_lower_confidence():
    el = UIElement(type="button", bbox=(0, 0, 10, 10), confidence=0.9, text="提交订单")
    q = _query("提交", [el])
    cand = TextExpert().ground(q)
    assert cand.confidence == 0.6


def test_text_no_match_returns_none():
    q = _query("不存在", [UIElement(type="button", bbox=(0, 0, 10, 10), confidence=0.9, text="OK")])
    assert TextExpert().ground(q) is None


def test_text_skips_id_and_coord_targets():
    exp = TextExpert()
    assert exp.applicability(_query("btn_1", [])) == 0.0
    assert exp.applicability(_query("12,34", [])) == 0.0


from agent_controller.grounding.experts import UIAExpert


def _uia_el(text, bbox=(0, 0, 20, 20)):
    # UIA-injected controls carry confidence 0.99.
    return UIElement(type="window_button", bbox=bbox, confidence=0.99, text=text)


def test_uia_disabled_off_windows():
    q = _query("Close", [_uia_el("Close")])
    assert UIAExpert(is_windows=False).applicability(q) == 0.0


def test_uia_exact_match_high_confidence():
    el = _uia_el("Close", bbox=(500, 0, 40, 30))
    q = _query("Close", [el])
    exp = UIAExpert(is_windows=True)
    assert exp.applicability(q) > 0.0
    cand = exp.ground(q)
    assert cand.confidence == 0.95
    assert (cand.x, cand.y) == (520, 15)
    assert cand.element is el


def test_uia_partial_match_lower_confidence():
    el = _uia_el("Minimize Window")
    q = _query("Minimize", [el])
    cand = UIAExpert(is_windows=True).ground(q)
    assert cand.confidence == 0.7


def test_uia_ignores_non_uia_elements():
    # A normal detector element (confidence < 0.99) is not a UIA control.
    el = UIElement(type="button", bbox=(0, 0, 10, 10), confidence=0.9, text="Close")
    q = _query("Close", [el])
    assert UIAExpert(is_windows=True).ground(q) is None


# tests/test_grounding_experts.py  (append)
from agent_controller.grounding.experts import VisionDetectorExpert


def test_detector_zero_applicability_without_captions():
    # icon with empty text => no caption => not applicable
    el = UIElement(type="icon", bbox=(0, 0, 10, 10), confidence=0.6, text="")
    q = _query("settings gear", [el])
    assert VisionDetectorExpert().applicability(q) == 0.0


def test_detector_matches_captioned_icon():
    el = UIElement(type="icon", bbox=(40, 40, 20, 20), confidence=0.6, text="settings gear")
    q = _query("settings gear", [el])
    exp = VisionDetectorExpert()
    assert exp.applicability(q) > 0.0
    cand = exp.ground(q)
    assert (cand.x, cand.y) == (50, 50)
    assert cand.confidence == 0.7  # exact caption match
    assert cand.element is el


def test_detector_substring_caption_lower_confidence():
    el = UIElement(type="icon", bbox=(0, 0, 10, 10), confidence=0.6, text="settings gear icon")
    q = _query("gear", [el])
    cand = VisionDetectorExpert().ground(q)
    assert cand.confidence == 0.5


def test_detector_ignores_non_icon_elements():
    el = UIElement(type="button", bbox=(0, 0, 10, 10), confidence=0.9, text="gear")
    q = _query("gear", [el])
    assert VisionDetectorExpert().ground(q) is None
