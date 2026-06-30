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


def test_layer1_includes_qrcode_when_enabled(monkeypatch):
    import agent_controller.perception as perception
    from PIL import Image

    monkeypatch.setattr(perception.settings, "perception_qrcode_enabled", True)
    monkeypatch.setattr(perception.settings, "perception_preprocess_enabled", False)
    monkeypatch.setattr(perception.settings, "perception_ocr_active_window_only", False)
    monkeypatch.setattr(perception.settings, "perception_uia_controls", False)
    monkeypatch.setattr(perception, "_capture_screen", lambda: Image.new("RGB", (400, 400), "white"))
    monkeypatch.setattr(perception, "get_active_window", lambda: None)
    monkeypatch.setattr(perception, "get_detector", lambda: type("D", (), {"detect": lambda self, image: []})())
    monkeypatch.setattr(perception, "get_ocr_engine", lambda: type("E", (), {"recognize": lambda self, image: []})())

    fake_qr = [UIElement(type="qrcode", bbox=(10, 10, 80, 80), confidence=0.95, text="hello")]

    def fake_detect_qrcodes(image):
        return fake_qr

    monkeypatch.setattr(
        "agent_controller.perception.qrcode.detect_qrcodes", fake_detect_qrcodes
    )

    rep = perception.get_screen_representation()
    assert any(m.element.type == "qrcode" for m in rep.marked)


def test_layer1_scales_qrcode_bboxes_with_preprocessing(monkeypatch):
    import agent_controller.perception as perception
    from PIL import Image

    monkeypatch.setattr(perception.settings, "perception_qrcode_enabled", True)
    monkeypatch.setattr(perception.settings, "perception_preprocess_enabled", True)
    monkeypatch.setattr(perception.settings, "perception_max_height", 1080)
    monkeypatch.setattr(perception.settings, "perception_ocr_active_window_only", False)
    monkeypatch.setattr(perception.settings, "perception_uia_controls", False)

    # 1920x1200 screen -> work image 1728x1080, inv = 1200/1080.
    fake_screen = Image.new("RGB", (1920, 1200), "white")
    monkeypatch.setattr(perception, "_capture_screen", lambda: fake_screen)
    monkeypatch.setattr(perception, "get_active_window", lambda: None)
    monkeypatch.setattr(perception, "get_detector", lambda: type("D", (), {"detect": lambda self, image: []})())
    monkeypatch.setattr(perception, "get_ocr_engine", lambda: type("E", (), {"recognize": lambda self, image: []})())

    monkeypatch.setattr(
        "agent_controller.perception.qrcode.detect_qrcodes",
        lambda image: [UIElement(type="qrcode", bbox=(10, 10, 80, 80), confidence=0.95, text="x")],
    )

    rep = perception.get_screen_representation()
    qr = next(m for m in rep.marked if m.element.type == "qrcode")
    x, y, w, h = qr.element.bbox
    inv = 1200 / 1080
    assert (x, y, w, h) == (
        int(round(10 * inv)),
        int(round(10 * inv)),
        int(round(80 * inv)),
        int(round(80 * inv)),
    )


def test_async_enhance_updates_representation(monkeypatch):
    import agent_controller.perception as perception
    from PIL import Image, ImageDraw

    monkeypatch.setattr(perception.settings, "perception_qrcode_enabled", False)
    monkeypatch.setattr(perception.settings, "perception_preprocess_enabled", False)
    monkeypatch.setattr(perception.settings, "perception_ocr_active_window_only", False)
    monkeypatch.setattr(perception.settings, "perception_uia_controls", False)
    monkeypatch.setattr(perception.settings, "perception_async_enhance_enabled", True)
    monkeypatch.setattr(perception.settings, "perception_container_min_area_ratio", 0.001)
    # Pin UI-TARS off so Layer 2 is deterministic container-only work and does
    # not depend on the ambient .env (an enabled UI-TARS source imports litellm
    # in the worker thread, which flakes under pytest output capture).
    monkeypatch.setattr(perception.settings, "grounding_uitars_enabled", False)

    # Draw a bordered panel so OpenCV container detection (Layer 2) finds a
    # container enclosing the detected button.
    def _capture():
        image = Image.new("RGB", (400, 400), "white")
        ImageDraw.Draw(image).rectangle([100, 100, 300, 300], outline="black", width=2)
        return image

    monkeypatch.setattr(perception, "_capture_screen", _capture)
    monkeypatch.setattr(perception, "get_active_window", lambda: None)
    monkeypatch.setattr(perception, "get_detector", lambda: type("D", (), {"detect": lambda self, image: [UIElement(type="button", bbox=(110, 110, 40, 40), confidence=0.9)]})())
    monkeypatch.setattr(perception, "get_ocr_engine", lambda: type("E", (), {"recognize": lambda self, image: []})())

    v1, future = perception.get_screen_representation_async()
    assert any(m.element.type == "button" for m in v1.marked)
    assert all(m.element.parent_id is None for m in v1.marked)

    v2 = future.result(timeout=5)
    container_m = next((m for m in v2.marked if m.element.type == "container"), None)
    assert container_m is not None
    btn_m = next(m for m in v2.marked if m.element.type == "button")
    assert btn_m.element.parent_id == container_m.element_id


def test_layer1_skips_qrcode_when_disabled(monkeypatch):
    import agent_controller.perception as perception
    from PIL import Image

    monkeypatch.setattr(perception.settings, "perception_qrcode_enabled", False)
    monkeypatch.setattr(perception.settings, "perception_preprocess_enabled", False)
    monkeypatch.setattr(perception.settings, "perception_ocr_active_window_only", False)
    monkeypatch.setattr(perception.settings, "perception_uia_controls", False)
    monkeypatch.setattr(perception, "_capture_screen", lambda: Image.new("RGB", (400, 400), "white"))
    monkeypatch.setattr(perception, "get_active_window", lambda: None)
    monkeypatch.setattr(perception, "get_detector", lambda: type("D", (), {"detect": lambda self, image: []})())
    monkeypatch.setattr(perception, "get_ocr_engine", lambda: type("E", (), {"recognize": lambda self, image: []})())

    calls = []
    monkeypatch.setattr(
        "agent_controller.perception.qrcode.detect_qrcodes",
        lambda image: calls.append(image) or [],
    )

    rep = perception.get_screen_representation()
    assert not any(m.element.type == "qrcode" for m in rep.marked)
    assert calls == []


def test_async_enhance_uses_physical_coords_with_preprocessing(monkeypatch):
    """Layer 2 must bind in physical-pixel space even when the work image is
    1080p-capped.

    Regression for the bug where Layer 2 ran on the downscaled work image while
    Layer 1 markup was already scaled back to physical pixels: on a >1080p
    display the container came out in downscaled coordinates and either failed
    internal-element validation or produced a mis-scaled bbox / click point.
    """
    import agent_controller.perception as perception
    from PIL import Image, ImageDraw

    from agent_controller.perception.containers import _iou

    monkeypatch.setattr(perception.settings, "perception_qrcode_enabled", False)
    monkeypatch.setattr(perception.settings, "perception_preprocess_enabled", True)
    monkeypatch.setattr(perception.settings, "perception_max_height", 1080)
    monkeypatch.setattr(perception.settings, "perception_ocr_active_window_only", False)
    monkeypatch.setattr(perception.settings, "perception_uia_controls", False)
    monkeypatch.setattr(perception.settings, "perception_async_enhance_enabled", True)
    monkeypatch.setattr(perception.settings, "perception_container_min_area_ratio", 0.001)
    # Pin UI-TARS off so Layer 2 is deterministic container-only work (see
    # test_async_enhance_updates_representation for why).
    monkeypatch.setattr(perception.settings, "grounding_uitars_enabled", False)

    # 1920x2160 screen -> work image 960x1080, inv = 2.0 (a meaningful cap).
    panel = (200, 200, 600, 600)  # drawn in physical pixels

    def _capture():
        image = Image.new("RGB", (1920, 2160), "white")
        x, y, w, h = panel
        ImageDraw.Draw(image).rectangle(
            [x, y, x + w, y + h], outline="black", width=6
        )
        return image

    monkeypatch.setattr(perception, "_capture_screen", _capture)
    monkeypatch.setattr(perception, "get_active_window", lambda: None)
    # The detector output is scaled by inv (=2.0) back to physical pixels, so a
    # work-space (125,125,60,30) button lands at physical (250,250,120,60),
    # inside the physical panel.
    monkeypatch.setattr(
        perception,
        "get_detector",
        lambda: type("D", (), {"detect": lambda self, image: [UIElement(type="button", bbox=(125, 125, 60, 30), confidence=0.9)]})(),
    )
    monkeypatch.setattr(perception, "get_ocr_engine", lambda: type("E", (), {"recognize": lambda self, image: []})())

    v1, future = perception.get_screen_representation_async()
    v2 = future.result(timeout=5)

    containers = [m for m in v2.marked if m.element.type == "container"]
    assert containers, "Layer 2 should detect the drawn panel in physical space"
    # The container bbox must overlap the PHYSICAL panel, not a downscaled copy
    # (a downscaled container would sit at ~(100,100,300,300), IoU < 0.5).
    assert any(_iou(c.element.bbox, panel) > 0.5 for c in containers)


def test_all_new_flags_off_resembles_legacy_pipeline(monkeypatch):
    import agent_controller.perception as perception
    from PIL import Image

    monkeypatch.setattr(perception.settings, "perception_qrcode_enabled", False)
    monkeypatch.setattr(perception.settings, "perception_async_enhance_enabled", False)
    monkeypatch.setattr(perception.settings, "perception_preprocess_enabled", False)
    monkeypatch.setattr(perception.settings, "perception_ocr_active_window_only", False)
    monkeypatch.setattr(perception.settings, "perception_uia_controls", False)

    monkeypatch.setattr(perception, "_capture_screen", lambda: Image.new("RGB", (640, 480), "white"))
    monkeypatch.setattr(perception, "get_active_window", lambda: None)
    fake_btn = UIElement(type="button", bbox=(100, 100, 60, 30), confidence=0.9)
    monkeypatch.setattr(perception, "get_detector", lambda: type("D", (), {"detect": lambda self, image: [fake_btn]})())
    monkeypatch.setattr(perception, "get_ocr_engine", lambda: type("E", (), {"recognize": lambda self, image: []})())

    rep = perception.get_screen_representation()
    assert len(rep.marked) == 1
    assert rep.marked[0].element.type == "button"
    assert rep.marked[0].element.parent_id is None
    assert rep.marked[0].element.meta == {}
