from typing import List, Optional

from agent_controller.perception.detector import UIElement


class MarkedElement:
    def __init__(self, element_id: str, element: UIElement):
        self.element_id = element_id
        self.element = element


class ElementRegistry:
    def __init__(self):
        self._elements: dict = {}
        self._type_counters: dict = {}

    def assign_ids(self, elements: List[UIElement]) -> List[MarkedElement]:
        self._elements.clear()
        self._type_counters.clear()
        marked = []
        for el in elements:
            prefix = self._prefix_for_type(el.type)
            count = self._type_counters.get(prefix, 0) + 1
            self._type_counters[prefix] = count
            eid = f"{prefix}_{count}"
            marked_el = MarkedElement(eid, el)
            marked.append(marked_el)
            self._elements[eid] = marked_el
        return marked

    def _prefix_for_type(self, element_type: str) -> str:
        mapping = {
            "button": "btn",
            "input": "input",
            "text": "txt",
            "icon": "icon",
            "image": "img",
            "checkbox": "chk",
        }
        return mapping.get(element_type, "el")

    def get_by_id(self, element_id: str) -> Optional[MarkedElement]:
        return self._elements.get(element_id)

    def get_by_text(self, text: str) -> List[MarkedElement]:
        text_lower = text.lower()
        return [m for m in self._elements.values() if text_lower in m.element.text.lower()]
