from agent_controller.grounding.models import GroundingCandidate, GroundingQuery
from agent_controller.grounding.router import GroundingRouter, ground_target
from agent_controller.perception.detector import UIElement
from agent_controller.representation.formatter import ScreenRepresentation


class _StubExpert:
    def __init__(self, name, applic, cand=None, is_vision=False, raises=False):
        self.name = name
        self._applic = applic
        self._cand = cand
        self.is_vision = is_vision
        self._raises = raises
        self.grounded = False

    def applicability(self, query):
        return self._applic

    def ground(self, query):
        self.grounded = True
        if self._raises:
            raise RuntimeError("boom")
        return self._cand


def _q(target="x"):
    return GroundingQuery(target=target, representation=ScreenRepresentation([]))


def _cand(conf, name):
    return GroundingCandidate(1, 2, conf, name)


def test_heuristic_short_circuits_on_high_confidence():
    hi = _StubExpert("hi", 0.9, _cand(0.95, "hi"))
    lo = _StubExpert("lo", 0.5, _cand(0.6, "lo"))
    r = GroundingRouter(experts=[lo, hi], threshold=0.6, escalate=True)
    out = r.resolve(_q())
    assert out.candidate.expert == "hi"
    assert lo.grounded is False  # short-circuited before the lower-applicability expert


def test_escalates_to_vision_when_all_below_threshold():
    weak = _StubExpert("weak", 0.5, _cand(0.5, "weak"))
    vis = _StubExpert("vision", 0.1, _cand(0.7, "vision"), is_vision=True)
    r = GroundingRouter(experts=[weak, vis], threshold=0.6, escalate=True)
    out = r.resolve(_q())
    assert out.escalated is True
    assert out.candidate.expert == "vision"


def test_no_escalation_when_disabled_returns_best_below_threshold():
    weak = _StubExpert("weak", 0.5, _cand(0.5, "weak"))
    vis = _StubExpert("vision", 0.1, _cand(0.7, "vision"), is_vision=True)
    r = GroundingRouter(experts=[weak, vis], threshold=0.6, escalate=False)
    out = r.resolve(_q())
    assert out.escalated is False
    assert out.candidate.expert == "weak"  # best available, below threshold
    assert vis.grounded is False


def test_arbitration_picks_max_confidence_on_escalation():
    weak = _StubExpert("weak", 0.5, _cand(0.55, "weak"))
    vis = _StubExpert("vision", 0.1, _cand(0.5, "vision"), is_vision=True)
    r = GroundingRouter(experts=[weak, vis], threshold=0.6, escalate=True)
    out = r.resolve(_q())
    assert out.candidate.expert == "weak"  # 0.55 > 0.5 even after escalation


def test_all_miss_returns_none():
    a = _StubExpert("a", 0.5, None)
    r = GroundingRouter(experts=[a], threshold=0.6, escalate=False)
    out = r.resolve(_q())
    assert out.candidate is None


def test_raising_expert_is_skipped():
    bad = _StubExpert("bad", 0.9, None, raises=True)
    good = _StubExpert("good", 0.5, _cand(0.9, "good"))
    r = GroundingRouter(experts=[bad, good], threshold=0.6, escalate=False)
    out = r.resolve(_q())
    assert out.candidate.expert == "good"
    assert "bad" in out.tried


def test_zero_applicability_expert_not_consulted():
    skip = _StubExpert("skip", 0.0, _cand(1.0, "skip"))
    r = GroundingRouter(experts=[skip], threshold=0.6, escalate=False)
    out = r.resolve(_q())
    assert out.candidate is None
    assert skip.grounded is False


def test_uitars_short_circuits_before_vision_llm():
    # Both are vision experts; UI-TARS has higher applicability (tried first) and
    # returns 0.85 >= threshold, so the generic VisionLLM expert is never run.
    uitars = _StubExpert("uitars", 0.2, _cand(0.85, "uitars"), is_vision=True)
    vision_llm = _StubExpert("vision", 0.1, _cand(0.7, "vision"), is_vision=True)
    r = GroundingRouter(experts=[vision_llm, uitars], threshold=0.6, escalate=True)
    out = r.resolve(_q())
    assert out.escalated is True
    assert out.candidate.expert == "uitars"
    assert vision_llm.grounded is False


def test_vision_llm_fallback_when_uitars_misses():
    # UI-TARS returns None (parse miss / endpoint error) ⇒ VisionLLM provides
    # the candidate.
    uitars = _StubExpert("uitars", 0.2, None, is_vision=True)
    vision_llm = _StubExpert("vision", 0.1, _cand(0.7, "vision"), is_vision=True)
    r = GroundingRouter(experts=[uitars, vision_llm], threshold=0.6, escalate=True)
    out = r.resolve(_q())
    assert out.candidate.expert == "vision"
    assert uitars.grounded is True
