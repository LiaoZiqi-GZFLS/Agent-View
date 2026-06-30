from agent_controller.grounding.experts import ExplicitReferenceExpert
from agent_controller.grounding.models import GroundingQuery
from agent_controller.perception.detector import UIElement
from agent_controller.representation.formatter import ScreenRepresentation


def test_explicit_expert_uses_click_point_meta():
    btn = UIElement(
        type="button",
        bbox=(100, 100, 60, 30),
        confidence=0.9,
        meta={"click_point": (200, 250)},
    )
    rep = ScreenRepresentation([btn])
    query = GroundingQuery(target="btn_1", representation=rep, window=None, image=None)
    cand = ExplicitReferenceExpert().ground(query)
    assert cand.x == 200
    assert cand.y == 250


def test_center_falls_back_to_bbox_when_no_click_point():
    btn = UIElement(type="button", bbox=(100, 100, 60, 30), confidence=0.9)
    rep = ScreenRepresentation([btn])
    query = GroundingQuery(target="btn_1", representation=rep, window=None, image=None)
    cand = ExplicitReferenceExpert().ground(query)
    assert (cand.x, cand.y) == (130, 115)  # 100+60//2, 100+30//2
