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
        """Assign deterministic, type-prefixed IDs in reading order.

        Elements are sorted top-to-bottom then left-to-right before IDs are
        assigned, so the same on-screen layout yields the same IDs regardless
        of the order the detector returns them in. The registry resets state
        on every call: each screenshot is an independent observation.
        """
        self._elements.clear()
        self._type_counters.clear()
        ordered = sorted(
            elements,
            # Quantize y into 20px row bands so elements on roughly the same
            # row are ordered left-to-right by x.
            key=lambda el: (round(el.bbox[1] / 20), el.bbox[0]),
        )
        marked = []
        for el in ordered:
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
            "radio": "radio",
            "combobox": "combo",
            "scrollbar": "scroll",
            "window_button": "wbtn",
            "slider": "sld",
            "scrollable": "scroll_area",
            "container": "container",
            "qrcode": "qr",
        }
        return mapping.get(element_type, "el")

    def get_by_id(self, element_id: str) -> Optional[MarkedElement]:
        return self._elements.get(element_id)

    def get_by_text(self, text: str) -> List[MarkedElement]:
        """Find elements by their text label.

        Prefers exact (case-insensitive) matches. If no element matches
        exactly, falls back to case-insensitive substring matching so that
        partial labels still resolve. Returns all matches; the caller decides
        how to disambiguate.
        """
        text_lower = text.lower().strip()
        exact = [
            m for m in self._elements.values()
            if m.element.text.lower().strip() == text_lower
        ]
        if exact:
            return exact
        return [
            m for m in self._elements.values()
            if text_lower in m.element.text.lower()
        ]
