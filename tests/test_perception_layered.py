from agent_controller.config import Settings
from agent_controller.perception.detector import UIElement
from agent_controller.perception.enhance import enhance_representation
from agent_controller.representation.registry import ElementRegistry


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


def test_enhance_binds_uitars_click_point_to_button():
    button = UIElement(type="button", bbox=(100, 100, 40, 40), confidence=0.9)
    marked = ElementRegistry().assign_ids([button])

    # UI-TARS detection overlapping the button with IoU >= 0.75.
    tars_el = UIElement(type="button", bbox=(102, 102, 40, 40), confidence=0.8)
    uitars_source = lambda image: [(tars_el, (120, 120))]
    container_source = lambda image: []

    result = enhance_representation(
        marked, image=None,
        uitars_source=uitars_source,
        container_source=container_source,
    )

    btn = next(m for m in result if m.element.type == "button")
    assert btn.element.meta.get("click_point") == (120, 120)


def test_enhance_adds_container_and_binds_child():
    button = UIElement(type="button", bbox=(110, 110, 20, 20), confidence=0.9)
    marked = ElementRegistry().assign_ids([button])

    container = UIElement(type="container", bbox=(100, 100, 200, 200), confidence=0.5)
    container_source = lambda image: [container]
    uitars_source = lambda image: []

    result = enhance_representation(
        marked, image=None,
        uitars_source=uitars_source,
        container_source=container_source,
    )

    # The container got an ID.
    containers = [m for m in result if m.element.type == "container"]
    assert len(containers) == 1
    container_id = containers[0].element_id

    # The button was rebound as a child of the container.
    btn = next(m for m in result if m.element.type == "button")
    assert btn.element.parent_id == container_id


def test_enhance_disabled_returns_original_unchanged():
    from agent_controller.config import settings
    button = UIElement(type="button", bbox=(10, 10, 20, 20), confidence=0.9)
    marked = ElementRegistry().assign_ids([button])

    original = settings.perception_async_enhance_enabled
    try:
        settings.perception_async_enhance_enabled = False
        result = enhance_representation(
            marked, image=None,
            uitars_source=lambda image: [],
            container_source=lambda image: [],
        )
    finally:
        settings.perception_async_enhance_enabled = original

    assert result is marked
    assert result[0].element.meta == {}


def test_enhance_adds_new_uitars_element_when_enabled():
    from agent_controller.config import settings
    button = UIElement(type="button", bbox=(10, 10, 20, 20), confidence=0.9)
    marked = ElementRegistry().assign_ids([button])

    new_el = UIElement(type="element", bbox=(200, 200, 20, 20), confidence=0.8)
    original = settings.perception_uitars_add_new_elements
    try:
        settings.perception_uitars_add_new_elements = True
        result = enhance_representation(
            marked, image=None,
            uitars_source=lambda image: [(new_el, (210, 210))],
            container_source=lambda image: [],
        )
    finally:
        settings.perception_uitars_add_new_elements = original

    added = [m for m in result if m.element_id not in {x.element_id for x in marked}]
    assert len(added) == 1
    assert added[0].element.type == "element"
    assert added[0].element.meta["click_point"] == (210, 210)


def test_enhance_best_effort_on_exception():
    button = UIElement(type="button", bbox=(10, 10, 20, 20), confidence=0.9)
    marked = ElementRegistry().assign_ids([button])

    def boom(image):
        raise RuntimeError("simulated")

    result = enhance_representation(
        marked, image=None,
        uitars_source=boom,
        container_source=lambda image: [],
    )

    assert result is marked
    assert result[0].element.meta == {}
