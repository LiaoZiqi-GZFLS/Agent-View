# tests/test_grounding_models.py
from agent_controller.grounding.models import (
    GroundingQuery,
    GroundingCandidate,
    GroundingResult,
)


def test_query_defaults():
    q = GroundingQuery(target="btn_1", representation=object())
    assert q.target == "btn_1"
    assert q.window is None
    assert q.image is None


def test_candidate_fields_and_defaults():
    c = GroundingCandidate(x=10, y=20, confidence=0.9, expert="text")
    assert (c.x, c.y) == (10, 20)
    assert c.confidence == 0.9
    assert c.expert == "text"
    assert c.element is None
    assert c.note == ""


def test_result_defaults():
    r = GroundingResult(candidate=None)
    assert r.candidate is None
    assert r.tried == []
    assert r.escalated is False
