from agent_controller.perception.detector import UIElement
from agent_controller.representation.registry import ElementRegistry
from agent_controller.representation.formatter import ScreenRepresentation


def test_registry_assigns_unique_ids():
    elements = [
        UIElement(type="button", bbox=(10, 10, 50, 20), confidence=0.9, text="OK"),
        UIElement(type="button", bbox=(10, 40, 50, 20), confidence=0.9, text="Cancel"),
    ]
    registry = ElementRegistry()
    marked = registry.assign_ids(elements)
    assert len(marked) == 2
    assert marked[0].element_id != marked[1].element_id


def test_formatter_outputs_markup():
    elements = [
        UIElement(type="button", bbox=(10, 10, 50, 20), confidence=0.9, text="OK"),
    ]
    rep = ScreenRepresentation(elements)
    markup = rep.to_markup()
    assert "button" in markup
    assert "OK" in markup
    assert "btn_" in markup
