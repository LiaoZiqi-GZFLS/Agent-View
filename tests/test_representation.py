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


def test_registry_get_by_id():
    elements = [
        UIElement(type="button", bbox=(10, 10, 50, 20), confidence=0.9, text="OK"),
    ]
    registry = ElementRegistry()
    registry.assign_ids(elements)
    found = registry.get_by_id("btn_1")
    assert found is not None
    assert found.element.text == "OK"
    assert registry.get_by_id("missing") is None


def test_registry_get_by_text_prefers_exact_match():
    elements = [
        UIElement(type="button", bbox=(0, 0, 10, 10), confidence=0.9, text="OK"),
        UIElement(type="button", bbox=(0, 20, 10, 10), confidence=0.9, text="OK to all"),
    ]
    registry = ElementRegistry()
    registry.assign_ids(elements)
    matches = registry.get_by_text("OK")
    assert len(matches) == 1
    assert matches[0].element.text == "OK"


def test_registry_get_by_text_substring_fallback():
    elements = [
        UIElement(type="button", bbox=(0, 0, 10, 10), confidence=0.9, text="Cancel all"),
    ]
    registry = ElementRegistry()
    registry.assign_ids(elements)
    matches = registry.get_by_text("Cancel")
    assert len(matches) == 1
    assert matches[0].element.text == "Cancel all"


def test_registry_unknown_type_prefix():
    elements = [
        UIElement(type="totally_unknown", bbox=(0, 0, 10, 10), confidence=0.9, text="x"),
    ]
    registry = ElementRegistry()
    marked = registry.assign_ids(elements)
    assert marked[0].element_id == "el_1"


def test_registry_native_control_prefixes():
    elements = [
        UIElement(type="scrollbar", bbox=(0, 0, 10, 100), confidence=0.99, text=""),
        UIElement(type="window_button", bbox=(0, 200, 10, 10), confidence=0.99, text="Close"),
        UIElement(type="slider", bbox=(0, 400, 10, 10), confidence=0.99, text="vol"),
    ]
    registry = ElementRegistry()
    ids = {m.element.type: m.element_id for m in registry.assign_ids(elements)}
    assert ids["scrollbar"] == "scroll_1"
    assert ids["window_button"] == "wbtn_1"
    assert ids["slider"] == "sld_1"


def test_registry_stateful_control_prefixes():
    elements = [
        UIElement(type="radio", bbox=(0, 0, 10, 10), confidence=0.99, text="A"),
        UIElement(type="combobox", bbox=(0, 40, 10, 10), confidence=0.99, text="Sort"),
    ]
    registry = ElementRegistry()
    ids = {m.element.type: m.element_id for m in registry.assign_ids(elements)}
    assert ids["radio"] == "radio_1"
    assert ids["combobox"] == "combo_1"


def test_formatter_renders_state_between_text_and_coords():
    elements = [
        UIElement(
            type="checkbox", bbox=(10, 10, 20, 20), confidence=0.99,
            text="记住我", state="unchecked",
        ),
    ]
    rep = ScreenRepresentation(elements)
    markup = rep.to_markup()
    line = markup.splitlines()[0]
    assert '"记住我" [unchecked] at (' in line


def test_formatter_omits_empty_state():
    elements = [
        UIElement(type="button", bbox=(10, 10, 50, 20), confidence=0.9, text="OK"),
    ]
    rep = ScreenRepresentation(elements)
    markup = rep.to_markup()
    assert "[]" not in markup


def test_resolve_window_button_by_text():
    elements = [
        UIElement(type="window_button", bbox=(0, 0, 10, 10), confidence=0.99, text="Close"),
    ]
    rep = ScreenRepresentation(elements)
    resolved = rep.resolve("Close")
    assert resolved is not None
    assert resolved.element.type == "window_button"


def test_formatter_outputs_markup():
    elements = [
        UIElement(type="button", bbox=(10, 10, 50, 20), confidence=0.9, text="OK"),
    ]
    rep = ScreenRepresentation(elements)
    markup = rep.to_markup()
    assert "button" in markup
    assert "OK" in markup
    assert "btn_" in markup


def test_formatter_markup_without_coords():
    elements = [
        UIElement(type="button", bbox=(10, 10, 50, 20), confidence=0.9, text="OK"),
    ]
    rep = ScreenRepresentation(elements)
    markup = rep.to_markup(include_coords=False)
    assert "at (" not in markup
    assert "OK" in markup


def test_resolve_by_id():
    elements = [
        UIElement(type="button", bbox=(10, 10, 50, 20), confidence=0.9, text="OK"),
    ]
    rep = ScreenRepresentation(elements)
    resolved = rep.resolve("btn_1")
    assert resolved is not None
    assert resolved.element.text == "OK"


def test_resolve_by_text():
    elements = [
        UIElement(type="button", bbox=(10, 10, 50, 20), confidence=0.9, text="Submit"),
    ]
    rep = ScreenRepresentation(elements)
    resolved = rep.resolve("Submit")
    assert resolved is not None
    assert resolved.element.type == "button"


def test_resolve_by_coordinate():
    rep = ScreenRepresentation([])
    resolved = rep.resolve("120, 300")
    assert resolved is not None
    assert resolved.element.type == "coordinate"
    assert resolved.element.bbox == (120, 300, 0, 0)


def test_resolve_invalid_coordinate_returns_none():
    rep = ScreenRepresentation([])
    # Three components is not a valid coordinate and there is no matching text.
    assert rep.resolve("10,20,30") is None


def test_resolve_unknown_returns_none():
    elements = [
        UIElement(type="button", bbox=(10, 10, 50, 20), confidence=0.9, text="OK"),
    ]
    rep = ScreenRepresentation(elements)
    assert rep.resolve("nonexistent") is None


def test_assign_ids_is_order_independent():
    a = UIElement(type="button", bbox=(10, 10, 40, 20), confidence=0.9, text="A")
    b = UIElement(type="button", bbox=(10, 60, 40, 20), confidence=0.9, text="B")
    reg1 = ElementRegistry()
    ids_forward = {m.element.text: m.element_id for m in reg1.assign_ids([a, b])}
    reg2 = ElementRegistry()
    ids_reversed = {m.element.text: m.element_id for m in reg2.assign_ids([b, a])}
    assert ids_forward == ids_reversed
    assert ids_forward["A"] == "btn_1"
    assert ids_forward["B"] == "btn_2"


def test_assign_ids_reading_order_left_to_right():
    left = UIElement(type="button", bbox=(10, 10, 40, 20), confidence=0.9, text="L")
    right = UIElement(type="button", bbox=(200, 12, 40, 20), confidence=0.9, text="R")
    reg = ElementRegistry()
    ids = {m.element.text: m.element_id for m in reg.assign_ids([right, left])}
    assert ids["L"] == "btn_1"
    assert ids["R"] == "btn_2"


from agent_controller.perception.window import WindowInfo


def test_markup_includes_window_header():
    elements = [
        UIElement(type="button", bbox=(10, 10, 50, 20), confidence=0.9, text="OK"),
    ]
    window = WindowInfo(title="Calculator", rect=(0, 0, 400, 600), is_active=True)
    rep = ScreenRepresentation(elements, window=window)
    markup = rep.to_markup()
    assert "Calculator" in markup
    assert markup.splitlines()[0].startswith("# window")


def test_markup_without_window_has_no_header():
    elements = [
        UIElement(type="button", bbox=(10, 10, 50, 20), confidence=0.9, text="OK"),
    ]
    rep = ScreenRepresentation(elements)
    markup = rep.to_markup()
    assert not markup.startswith("# window")


def test_scrollable_element_gets_scroll_area_prefix_and_state():
    from agent_controller.perception.detector import UIElement
    from agent_controller.representation.registry import ElementRegistry
    from agent_controller.representation.formatter import ScreenRepresentation

    el = UIElement(type="scrollable", bbox=(0, 0, 100, 200),
                   confidence=0.99, text="内容区", state="v=62%")
    reg = ElementRegistry()
    marked = reg.assign_ids([el])
    assert marked[0].element_id == "scroll_area_1"

    markup = ScreenRepresentation([el]).to_markup()
    assert "[scroll_area_1] scrollable" in markup
    assert '"内容区"' in markup
    assert "[v=62%]" in markup


def test_formatter_indents_children_under_container():
    from agent_controller.perception.detector import UIElement
    from agent_controller.representation.formatter import ScreenRepresentation
    outer = UIElement(type="container", bbox=(0, 0, 300, 300), confidence=0.6)
    btn = UIElement(type="button", bbox=(50, 50, 60, 30), confidence=0.9)
    rep = ScreenRepresentation([outer, btn])
    # Bind the button to the container's assigned id, then re-render.
    container_m = next(m for m in rep.marked if m.element.type == "container")
    btn_m = next(m for m in rep.marked if m.element.type == "button")
    btn_m.element.parent_id = container_m.element_id
    markup = rep.to_markup()
    lines = markup.splitlines()
    btn_line = next(l for l in lines if btn_m.element_id in l)
    assert btn_line.startswith("  ")  # child is indented
    assert "container" in markup and "button" in markup


def test_formatter_renders_qrcode():
    from agent_controller.perception.detector import UIElement
    from agent_controller.representation.formatter import ScreenRepresentation
    qr = UIElement(type="qrcode", bbox=(10, 10, 80, 80), confidence=0.95, text="hello")
    rep = ScreenRepresentation([qr])
    markup = rep.to_markup()
    assert "qrcode" in markup
    assert "hello" in markup
