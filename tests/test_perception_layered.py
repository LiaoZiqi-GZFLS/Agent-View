from agent_controller.config import Settings
from agent_controller.perception.detector import UIElement


def test_new_perception_flags_exist_and_defaults():
    s = Settings()
    assert s.perception_qrcode_enabled is True
    assert s.perception_async_enhance_enabled is True
    assert s.perception_uitars_add_new_elements is False
    assert s.perception_container_min_area_ratio == 0.001
    assert s.perception_container_max_area_ratio == 0.80
    assert s.perception_container_min_aspect == 0.1
    assert s.perception_container_max_aspect == 10.0
    assert s.perception_container_min_edge_ratio == 0.30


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
