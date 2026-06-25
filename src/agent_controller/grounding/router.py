"""GroundingRouter: hybrid heuristic-then-escalate policy, plus the
``ground_target`` seam used by the action tools. Best-effort end to end —
``ground_target`` falls back to ``ScreenRepresentation.resolve()`` on disable or
any error, so the worst case is exactly today's behavior.
"""
import logging
from typing import List, Optional, Tuple

from agent_controller.config import settings
from agent_controller.grounding.experts import default_experts
from agent_controller.grounding.models import (
    GroundingCandidate,
    GroundingQuery,
    GroundingResult,
)

logger = logging.getLogger(__name__)


def _safe_ground(expert, query) -> Optional[GroundingCandidate]:
    try:
        return expert.ground(query)
    except Exception:  # noqa: BLE001 - an expert must never break the router
        logger.debug("expert %s raised in ground()", getattr(expert, "name", "?"), exc_info=True)
        return None


def _capture_screen_or_none():
    try:
        from agent_controller.perception import _capture_screen

        return _capture_screen()
    except Exception:  # noqa: BLE001 - screenshot is best-effort
        return None


class GroundingRouter:
    def __init__(self, experts=None, threshold=None, escalate=None):
        self.experts = experts if experts is not None else default_experts()
        self.threshold = (
            settings.grounding_confidence_threshold if threshold is None else threshold
        )
        self.escalate = (
            settings.grounding_escalate_to_vision if escalate is None else escalate
        )

    def resolve(self, query: GroundingQuery) -> GroundingResult:
        tried: List[str] = []
        best: Optional[GroundingCandidate] = None

        scored = [(e.applicability(query), e) for e in self.experts]
        scored = [(a, e) for a, e in scored if a > 0.0]
        scored.sort(key=lambda t: t[0], reverse=True)

        # HEURISTIC PHASE — non-vision experts only, cheap, no screenshot.
        for _, expert in scored:
            if getattr(expert, "is_vision", False):
                continue
            cand = _safe_ground(expert, query)
            tried.append(expert.name)
            if cand is not None:
                if best is None or cand.confidence > best.confidence:
                    best = cand
                if cand.confidence >= self.threshold:
                    return GroundingResult(candidate=cand, tried=tried, escalated=False)

        # ESCALATION PHASE — vision experts, only if nothing cleared threshold.
        escalated = False
        if self.escalate:
            for _, expert in scored:
                if not getattr(expert, "is_vision", False):
                    continue
                if query.image is None:
                    query.image = _capture_screen_or_none()
                cand = _safe_ground(expert, query)
                tried.append(expert.name)
                escalated = True
                if cand is not None:
                    if best is None or cand.confidence > best.confidence:
                        best = cand
                    if cand.confidence >= self.threshold:
                        return GroundingResult(candidate=cand, tried=tried, escalated=True)

        # ARBITRATION — best available, even below threshold; None if nothing.
        return GroundingResult(candidate=best, tried=tried, escalated=escalated)


_ROUTER: Optional[GroundingRouter] = None


def get_router() -> GroundingRouter:
    global _ROUTER
    if _ROUTER is None:
        _ROUTER = GroundingRouter()
    return _ROUTER


def _from_marked(marked) -> Optional[Tuple[int, int, object]]:
    """Convert a resolve() MarkedElement to the ground_target tuple, or None."""
    if marked is None:
        return None
    x, y, w, h = marked.element.bbox
    return (x + w // 2, y + h // 2, marked.element)


def ground_target(rep, target: str, window=None) -> Optional[Tuple[int, int, object]]:
    """Single seam used by the action tools. Returns (cx, cy, element) or None.

    Falls back to ``rep.resolve()`` when grounding is disabled or on any error,
    so the takeover can never make a click worse than today.
    """
    if not settings.grounding_enabled:
        return _from_marked(rep.resolve(target))
    try:
        result = get_router().resolve(GroundingQuery(target, rep, window))
        if result.candidate is not None:
            c = result.candidate
            return (c.x, c.y, c.element)
    except Exception:  # noqa: BLE001 - router must never break a click
        logger.warning("grounding router failed; falling back to resolve()", exc_info=True)
        return _from_marked(rep.resolve(target))
    # Router ran but found nothing → mirror resolve()'s miss (also None).
    return _from_marked(rep.resolve(target))
