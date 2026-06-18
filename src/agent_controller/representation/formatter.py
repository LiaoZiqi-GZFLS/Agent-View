import re
from typing import List, Optional

from agent_controller.perception.detector import UIElement
from agent_controller.representation.registry import ElementRegistry, MarkedElement

# Matches a coordinate reference like "100,200" with optional whitespace and
# optional negative sign. Exactly two integer components are required.
_COORD_PATTERN = re.compile(r"^\s*(-?\d+)\s*,\s*(-?\d+)\s*$")


class ScreenRepresentation:
    def __init__(self, elements: List[UIElement]):
        self.registry = ElementRegistry()
        self.marked = self.registry.assign_ids(elements)

    def to_markup(self, include_coords: bool = True) -> str:
        """Render elements as LLM-readable text markup.

        Grammar (one element per line):
            [<id>] <type> "<text>" at (<x>,<y>,<w>,<h>)

        - `<id>` is the type-prefixed element ID (e.g. btn_1).
        - `<type>` is the element type. It is quoted only if it contains a
          space, so simple types stay unquoted for readability.
        - The `"<text>"` segment is omitted when the element has no text.
        - The ` at (...)` coordinate segment is omitted when
          `include_coords` is False. Coordinates are (left, top, width, height).
        """
        lines = []
        for m in self.marked:
            el = m.element
            x, y, w, h = el.bbox
            coord = f" at ({x},{y},{w},{h})" if include_coords else ""
            text_part = f' "{el.text}"' if el.text else ""
            type_part = f'"{el.type}"' if " " in el.type else el.type
            lines.append(f"[{m.element_id}] {type_part}{text_part}{coord}")
        return "\n".join(lines)

    def resolve(self, ref: str) -> Optional[MarkedElement]:
        """Resolve an LLM reference to a marked element.

        Resolution is tried in priority order:
        1. Element ID (e.g. "btn_1").
        2. Coordinate "x,y" — returns a synthetic MarkedElement whose
           element has type "coordinate" and bbox (x, y, 0, 0).
        3. Text label — exact match preferred, then substring; the first
           match is returned.

        Returns None when nothing matches.
        """
        ref = ref.strip()

        # 1. ID reference
        by_id = self.registry.get_by_id(ref)
        if by_id:
            return by_id

        # 2. Coordinate reference, strictly "x,y"
        coord_match = _COORD_PATTERN.match(ref)
        if coord_match:
            x = int(coord_match.group(1))
            y = int(coord_match.group(2))
            fake = UIElement(type="coordinate", bbox=(x, y, 0, 0), confidence=1.0)
            return MarkedElement(ref, fake)

        # 3. Text reference
        matches = self.registry.get_by_text(ref)
        if matches:
            return matches[0]

        return None
