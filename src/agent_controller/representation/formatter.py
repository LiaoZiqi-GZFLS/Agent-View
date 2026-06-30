import re
from typing import List, Optional

from agent_controller.perception.detector import UIElement
from agent_controller.perception.window import WindowInfo
from agent_controller.representation.registry import ElementRegistry, MarkedElement

# Matches a coordinate reference like "100,200" with optional whitespace and
# optional negative sign. Exactly two integer components are required.
_COORD_PATTERN = re.compile(r"^\s*(-?\d+)\s*,\s*(-?\d+)\s*$")


class ScreenRepresentation:
    def __init__(self, elements: List[UIElement], window: Optional[WindowInfo] = None):
        self.window = window
        self.registry = ElementRegistry()
        self.marked = self.registry.assign_ids(elements)

    def to_markup(self, include_coords: bool = True) -> str:
        """Render elements as LLM-readable text markup.

        When an active window is known, the first line is a context header:
            # window: "<title>" at (x,y,w,h)

        Element lines follow the grammar:
            [<id>] <type> "<text>" [<state>] at (<x>,<y>,<w>,<h>)
        `<type>` is quoted only if it contains a space; the `"<text>"`,
        ` [<state>]`, and ` at (...)` segments are omitted when empty /
        include_coords is False. Coordinates are (left, top, width, height).

        Elements bound to a container via `parent_id` render nested under that
        container with 2-space indentation per nesting level. An element whose
        `parent_id` is None — or points outside this representation — renders at
        the top level.
        """
        lines = []
        if self.window is not None and self.window.title:
            wx, wy, ww, wh = self.window.rect
            lines.append(f'# window: "{self.window.title}" at ({wx},{wy},{ww},{wh})')

        ids = {m.element_id for m in self.marked}
        by_parent: dict = {}
        top_level = []
        for m in self.marked:
            pid = getattr(m.element, "parent_id", None)
            if pid is None or pid not in ids:
                top_level.append(m)
            else:
                by_parent.setdefault(pid, []).append(m)

        def _render(m, indent=""):
            el = m.element
            x, y, w, h = el.bbox
            coord = f" at ({x},{y},{w},{h})" if include_coords else ""
            text_part = f' "{el.text}"' if el.text else ""
            state = getattr(el, "state", "")
            state_part = f" [{state}]" if state else ""
            type_part = f'"{el.type}"' if " " in el.type else el.type
            lines.append(f"{indent}[{m.element_id}] {type_part}{text_part}{state_part}{coord}")
            for child in by_parent.get(m.element_id, []):
                _render(child, indent + "  ")

        for m in top_level:
            _render(m)
        return "\n".join(lines)

    def resolve(self, ref: str) -> Optional[MarkedElement]:
        """Resolve an LLM reference to a marked element.

        Priority: element ID → coordinate "x,y" (synthetic element, type
        "coordinate", bbox (x,y,0,0)) → exact text → substring text. Returns
        None when nothing matches.
        """
        ref = ref.strip()

        by_id = self.registry.get_by_id(ref)
        if by_id:
            return by_id

        coord_match = _COORD_PATTERN.match(ref)
        if coord_match:
            x = int(coord_match.group(1))
            y = int(coord_match.group(2))
            fake = UIElement(type="coordinate", bbox=(x, y, 0, 0), confidence=1.0)
            return MarkedElement(ref, fake)

        matches = self.registry.get_by_text(ref)
        if matches:
            return matches[0]

        return None
