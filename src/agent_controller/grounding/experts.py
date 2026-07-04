"""Grounding experts. Each maps a target reference to a physical-pixel center.

Contract: ``applicability(query) -> float`` (0.0 = skip, higher = try earlier;
cheap, no side effects) and ``ground(query) -> Optional[GroundingCandidate]``
(best-effort; returns None on miss; never raises — the router also wraps it).
"""
import logging
import platform
import re
from typing import List, Optional

from agent_controller.config import settings
from agent_controller.grounding.models import GroundingCandidate, GroundingQuery

logger = logging.getLogger(__name__)

# An element ID looks like "btn_1" / "input_12"; a coord looks like "300,400".
_ID_PATTERN = re.compile(r"^\w+_\d+$")
_COORD_PATTERN = re.compile(r"^\s*(-?\d+)\s*,\s*(-?\d+)\s*$")


def _center(element) -> tuple:
    """Return the UI-TARS click point if present, else the bbox geometric center.

    Accepts a UIElement (preferred) so it can read meta["click_point"].
    """
    meta = getattr(element, "meta", None)
    if meta:
        cp = meta.get("click_point")
        if cp is not None and len(cp) == 2:
            return (int(cp[0]), int(cp[1]))
    x, y, w, h = element.bbox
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
            cx, cy = _center(by_id.element)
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
        cx, cy = _center(el)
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
                    cx, cy = _center(m.element)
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
                    cx, cy = _center(m.element)
                    return GroundingCandidate(cx, cy, conf, self.name, element=m.element)
        return None


# src/agent_controller/grounding/experts.py  (append)
import json as _json

_BROWSER_HINTS = ("chrome", "edge", "firefox", "chromium", "opera", "brave")

# JS evaluated in the page: find the first element whose visible text contains
# `target`, return its viewport-center {found,x,y}. Defined as a template so the
# target is injected as a JSON string literal (safe quoting).
_FIND_JS = (
    "() => {{"
    "  const t = {target}.toLowerCase();"
    "  const els = Array.from(document.querySelectorAll('a,button,input,[role],label,span,div'));"
    "  for (const el of els) {{"
    "    const s = (el.innerText || el.value || el.getAttribute('aria-label') || '').toLowerCase();"
    "    if (s && s.includes(t)) {{"
    "      const r = el.getBoundingClientRect();"
    "      if (r.width > 0 && r.height > 0)"
    "        return {{found: true, x: Math.round(r.left + r.width/2), y: Math.round(r.top + r.height/2)}};"
    "    }}"
    "  }}"
    "  return {{found: false}};"
    "}}"
)


def _default_playwright_client():
    """Fetch the live Playwright MCP client, or None if unavailable."""
    try:
        from agent_controller.mcp import get_mcp_manager

        return get_mcp_manager().get_client("playwright")
    except Exception:  # noqa: BLE001 - MCP is optional
        return None


class PlaywrightDomExpert(GroundingExpert):
    """Locates an in-browser element via the Playwright MCP DOM snapshot.

    Returns viewport-center coords offset by the window's screen position — a
    coarse mapping adequate for a confirm-and-click; gated to browser windows
    with an available MCP client.
    """

    name = "playwright"

    def __init__(self, get_client=None, is_browser=None):
        self._get_client = get_client or _default_playwright_client
        self._is_browser_override = is_browser

    def _is_browser(self, query: GroundingQuery) -> bool:
        if self._is_browser_override is not None:
            return self._is_browser_override
        win = query.window
        title = (getattr(win, "title", "") or "").lower()
        return any(h in title for h in _BROWSER_HINTS)

    def applicability(self, query: GroundingQuery) -> float:
        t = query.target.strip()
        if not t or _ID_PATTERN.match(t) or _COORD_PATTERN.match(t):
            return 0.0
        if not self._is_browser(query):
            return 0.0
        return 0.5 if self._get_client() is not None else 0.0

    def ground(self, query: GroundingQuery) -> Optional[GroundingCandidate]:
        client = self._get_client()
        if client is None:
            return None
        try:
            js = _FIND_JS.format(target=_json.dumps(query.target))
            raw = client.call_tool_sync("browser_evaluate", {"function": js})
            parts = [
                c.get("text", "")
                for c in raw.get("content", [])
                if c.get("type") == "text"
            ]
            data = _json.loads(parts[0]) if parts else {}
        except Exception:  # noqa: BLE001 - DOM grounding is best-effort
            logger.debug("PlaywrightDomExpert failed", exc_info=True)
            return None
        if not data.get("found"):
            return None
        wx, wy = 0, 0
        if query.window is not None and getattr(query.window, "rect", None):
            wx, wy = query.window.rect[0], query.window.rect[1]
        x = int(data["x"]) + wx
        y = int(data["y"]) + wy
        return GroundingCandidate(x, y, 0.85, self.name, note="dom")


# src/agent_controller/grounding/experts.py  (append)
_BROWSER_HINTS = ("chrome", "edge", "firefox", "chromium", "opera", "brave")

# Module-level flag so built-in service registration happens at most once.
_SERVICES_REGISTERED = False


def _ensure_service_registry_populated() -> None:
    """Lazily register built-in service client factories.

    Avoids import-time side effects; called just before ServiceRegistry is used.
    Idempotent because ServiceRegistry.register replaces the factory by name.
    """
    global _SERVICES_REGISTERED
    if _SERVICES_REGISTERED:
        return
    from agent_controller.services import register_builtin_services

    register_builtin_services()
    _SERVICES_REGISTERED = True


def _default_vision_client():
    """Return the enabled vision service client, or None to fall back local.

    Honors both ``services_vision_enabled`` and the legacy
    ``mcp_vision_enabled`` flag. Any failure is logged at debug level and
    returns None so callers can build a local VisionModel instead.
    """
    if getattr(settings, "services_vision_enabled", False) or getattr(
        settings, "mcp_vision_enabled", False
    ):
        try:
            from agent_controller.services.registry import ServiceRegistry

            _ensure_service_registry_populated()
            return ServiceRegistry().get_client("vision")
        except Exception:  # noqa: BLE001 - service is optional
            logger.debug(
                "vision service unavailable; falling back to local VisionModel",
                exc_info=True,
            )
    return None


class VisionLLMExpert(GroundingExpert):
    """Escalation expert: VisionModel.locate() over a screenshot.

    Only run by the router in the escalation phase (``is_vision``). Needs
    ``query.image``; the router lazily captures it just before invoking.
    """

    name = "vision"
    is_vision = True

    def __init__(self, model_name=None, vision_factory=None):
        self._model_name = settings.vision_model if model_name is None else model_name
        self._vision_factory = vision_factory

    def applicability(self, query: GroundingQuery) -> float:
        return 0.1 if self._model_name else 0.0

    def _vision(self):
        if self._vision_factory is not None:
            return self._vision_factory()
        client = _default_vision_client()
        if client is not None:
            return client
        from agent_controller.grounding.vision import VisionModel

        return VisionModel(
            model=settings.vision_model,
            api_key=settings.vision_api_key,
            base_url=settings.vision_base_url,
        )

    def ground(self, query: GroundingQuery) -> Optional[GroundingCandidate]:
        if query.image is None:
            return None
        try:
            w, h = query.image.size
            res = self._vision().locate(query.image, query.target, region=(0, 0, w, h))
        except Exception:  # noqa: BLE001 - vision is best-effort
            logger.debug("VisionLLMExpert failed", exc_info=True)
            return None
        if not getattr(res, "found", False):
            return None
        return GroundingCandidate(
            int(res.x), int(res.y), 0.7, self.name, note=getattr(res, "note", "")
        )


from agent_controller.grounding.uitars import build_uitars_prompt, parse_uitars_coords


class UiTarsExpert(GroundingExpert):
    """UI-TARS grounding via a local OpenAI-compatible endpoint.

    Escalation-phase only (``is_vision``). Default-off: when
    ``grounding_uitars_enabled`` is False or no model is configured,
    ``applicability`` is 0.0 and the expert never runs — today's behavior.
    """

    name = "uitars"
    is_vision = True

    def __init__(
        self,
        model_name=None,
        base_url=None,
        api_key=None,
        coord_space=None,
        confidence=None,
        applicability=None,
        enabled=None,
        vision_factory=None,
    ):
        self._model_name = (
            settings.grounding_uitars_model if model_name is None else model_name
        )
        self._base_url = (
            settings.grounding_uitars_base_url if base_url is None else base_url
        )
        self._api_key = (
            settings.grounding_uitars_api_key if api_key is None else api_key
        )
        self._coord_space = (
            settings.grounding_uitars_coord_space if coord_space is None else coord_space
        )
        self._confidence = (
            settings.grounding_uitars_confidence if confidence is None else confidence
        )
        self._applicability = (
            settings.grounding_uitars_applicability
            if applicability is None
            else applicability
        )
        self._enabled = (
            settings.grounding_uitars_enabled if enabled is None else enabled
        )
        self._vision_factory = vision_factory

    def applicability(self, query: GroundingQuery) -> float:
        if not query.target.strip() or not self._enabled or not self._model_name:
            return 0.0
        return self._applicability

    def _vision(self):
        if self._vision_factory is not None:
            return self._vision_factory()
        client = _default_vision_client()
        if client is not None:
            return client
        from agent_controller.grounding.vision import VisionModel

        return VisionModel(
            model=self._model_name, api_key=self._api_key, base_url=self._base_url
        )

    def ground(self, query: GroundingQuery) -> Optional[GroundingCandidate]:
        if query.image is None:
            return None
        try:
            prompt = build_uitars_prompt(query.target)
            raw = self._vision().complete(query.image, prompt)
            coords = parse_uitars_coords(raw, query.image.size, self._coord_space)
        except Exception:  # noqa: BLE001 - UI-TARS grounding is best-effort
            logger.debug("UiTarsExpert failed", exc_info=True)
            return None
        if coords is None:
            return None
        return GroundingCandidate(coords[0], coords[1], self._confidence, self.name)


def default_experts() -> List[GroundingExpert]:
    """The experts, constructed cheaply (no model load until ground())."""
    return [
        ExplicitReferenceExpert(),
        TextExpert(),
        UIAExpert(),
        VisionDetectorExpert(),
        PlaywrightDomExpert(),
        UiTarsExpert(),
        VisionLLMExpert(),
    ]
