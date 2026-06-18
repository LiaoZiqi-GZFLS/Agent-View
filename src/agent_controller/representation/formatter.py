from typing import List, Optional

from agent_controller.perception.detector import UIElement
from agent_controller.representation.registry import ElementRegistry, MarkedElement


class ScreenRepresentation:
    def __init__(self, elements: List[UIElement]):
        self.registry = ElementRegistry()
        self.marked = self.registry.assign_ids(elements)

    def to_markup(self, include_coords: bool = True) -> str:
        lines = []
        for m in self.marked:
            el = m.element
            x, y, w, h = el.bbox
            coord = f" at ({x},{y},{w},{h})" if include_coords else ""
            text_part = f' "{el.text}"' if el.text else ""
            lines.append(f"[{m.element_id}] {el.type}{text_part}{coord}")
        return "\n".join(lines)

    def resolve(self, ref: str) -> Optional[MarkedElement]:
        ref = ref.strip()

        # 1. ID 引用
        by_id = self.registry.get_by_id(ref)
        if by_id:
            return by_id

        # 2. 坐标引用，格式 "x,y"
        if "," in ref:
            try:
                parts = ref.split(",")
                x = int(parts[0].strip())
                y = int(parts[1].strip())
                fake = UIElement(type="coordinate", bbox=(x, y, 0, 0), confidence=1.0)
                return MarkedElement(ref, fake)
            except ValueError:
                pass

        # 3. 文本引用
        matches = self.registry.get_by_text(ref)
        if matches:
            return matches[0]

        return None
