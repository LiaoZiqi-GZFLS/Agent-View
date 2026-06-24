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


class UIAExpert(GroundingExpert):
    """Matches UIA-injected controls already in the representation by label.

    Cheap: reads ``rep.marked`` (controls injected by uia_controls.py during
    perception), it does not re-walk the live tree. Windows-only.
    """

    name = "uia"

    def __init__(self, is_windows: Optional[bool] = None):
        self._is_windows = (
            platform.system() == "Windows" if is_windows is None else is_windows
        )

    def _uia_marked(self, query: GroundingQuery) -> List:
        return [m for m in query.representation.marked if m.element.confidence >= 0.99]

    def applicability(self, query: GroundingQuery) -> float:
        if not self._is_windows:
            return 0.0
        t = query.target.strip()
        if not t or _ID_PATTERN.match(t) or _COORD_PATTERN.match(t):
            return 0.0
        return 0.7 if self._uia_marked(query) else 0.0

    def ground(self, query: GroundingQuery) -> Optional[GroundingCandidate]:
        if not self._is_windows:
            return None
        t = query.target.lower().strip()
        marked = self._uia_marked(query)
        # Exact label match first (confidence 0.95), then substring (0.7).
        for conf, predicate in (
            (0.95, lambda s: s == t),
            (0.7, lambda s: t in s),
        ):
            for m in marked:
                if predicate(m.element.text.lower().strip()):
                    cx, cy = _center(m.element.bbox)
                    return GroundingCandidate(cx, cy, conf, self.name, element=m.element)
        return None


# src/agent_controller/grounding/experts.py  (append)
_CAPTION_TYPES = {"icon", "image"}


class VisionDetectorExpert(GroundingExpert):
    """Matches captioned detector icons/images against the target text.

    Only meaningful when captioning is on (an element carries caption text);
    a bare detector box has nothing to match an NL target, so applicability is 0.
    """

    name = "detector"

    def _captioned(self, query: GroundingQuery) -> List:
        return [
            m
            for m in query.representation.marked
            if m.element.type in _CAPTION_TYPES and m.element.text.strip()
        ]

    def applicability(self, query: GroundingQuery) -> float:
        t = query.target.strip()
        if not t or _ID_PATTERN.match(t) or _COORD_PATTERN.match(t):
            return 0.0
        return 0.55 if self._captioned(query) else 0.0

    def ground(self, query: GroundingQuery) -> Optional[GroundingCandidate]:
        t = query.target.lower().strip()
        captioned = self._captioned(query)
        for conf, predicate in (
            (0.7, lambda s: s == t),
            (0.5, lambda s: t in s),
        ):
            for m in captioned:
                if predicate(m.element.text.lower().strip()):
                    cx, cy = _center(m.element.bbox)
                    return GroundingCandidate(cx, cy, conf, self.name, element=m.element)
        return None
