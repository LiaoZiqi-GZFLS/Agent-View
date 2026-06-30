from agent_controller.perception.detector import UIElement


def test_uielement_has_parent_id_and_meta_defaults():
    el = UIElement(type="button", bbox=(10, 20, 30, 40), confidence=0.9)
    assert el.parent_id is None
    assert el.meta == {}


def test_uielement_can_set_parent_id_and_click_point():
    el = UIElement(
        type="button",
        bbox=(10, 20, 30, 40),
        confidence=0.9,
        parent_id="container_1",
        meta={"click_point": (25, 35)},
    )
    assert el.parent_id == "container_1"
    assert el.meta["click_point"] == (25, 35)
