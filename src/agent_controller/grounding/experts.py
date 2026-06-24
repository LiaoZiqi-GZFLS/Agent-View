"""Grounding experts. Each maps a target reference to a physical-pixel center.

Contract: ``applicability(query) -> float`` (0.0 = skip, higher = try earlier;
cheap, no side effects) and ``ground(query) -> Optional[GroundingCandidate]``
(best-effort; returns None on miss; never raises — the router also wraps it).
"""
import logging
import platform
import re
from typing import List, Optional

from agent_controller.grounding.models import GroundingCandidate, GroundingQuery

logger = logging.getLogger(__name__)

# An element ID looks like "btn_1" / "input_12"; a coord looks like "300,400".
_ID_PATTERN = re.compile(r"^\w+_\d+$")
_COORD_PATTERN = re.compile(r"^\s*(-?\d+)\s*,\s*(-?\d+)\s*$")


def _center(bbox) -> tuple:
    x, y, w, h = bbox
    return (x + w // 2, y + h // 2)


class GroundingExpert:
    """Base contract. Subclasses set ``name`` and override the two methods."""

    name: str = "base"
    is_vision: bool = False  # router runs vision experts only in the escalation phase

    def applicability(self, query: GroundingQuery) -> float:
        return 0.0

    def ground(self, query: GroundingQuery) -> Optional[GroundingCandidate]:
        return None


class ExplicitReferenceExpert(GroundingExpert):
    """Wraps resolve()'s ID + coordinate branches (confidence 1.0)."""

    name = "explicit"

    def applicability(self, query: GroundingQuery) -> float:
        t = query.target.strip()
        if _ID_PATTERN.match(t) or _COORD_PATTERN.match(t):
            return 1.0
        return 0.0

    def ground(self, query: GroundingQuery) -> Optional[GroundingCandidate]:
        t = query.target.strip()
        rep = query.representation
        by_id = rep.registry.get_by_id(t)
        if by_id is not None:
            cx, cy = _center(by_id.element.bbox)
            return GroundingCandidate(cx, cy, 1.0, self.name, element=by_id.element)
        m = _COORD_PATTERN.match(t)
        if m:
            x, y = int(m.group(1)), int(m.group(2))
            # Synthetic element mirrors resolve()'s coordinate branch.
            from agent_controller.perception.detector import UIElement

            el = UIElement(type="coordinate", bbox=(x, y, 0, 0), confidence=1.0)
            return GroundingCandidate(x, y, 1.0, self.name, element=el)
        return None


class TextExpert(GroundingExpert):
    """Wraps registry.get_by_text() (exact 0.9 / substring 0.6)."""

    name = "text"

    def applicability(self, query: GroundingQuery) -> float:
        t = query.target.strip()
        if not t or _ID_PATTERN.match(t) or _COORD_PATTERN.match(t):
            return 0.0
        return 0.8

    def ground(self, query: GroundingQuery) -> Optional[GroundingCandidate]:
        t = query.target.strip()
        matches = query.representation.registry.get_by_text(t)
        if not matches:
            return None
        el = matches[0].element
        exact = el.text.lower().strip() == t.lower()
        conf = 0.9 if exact else 0.6
        cx, cy = _center(el.bbox)
        return GroundingCandidate(cx, cy, conf, self.name, element=el)
