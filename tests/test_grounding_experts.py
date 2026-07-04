# tests/test_grounding_experts.py
from agent_controller.grounding.experts import (
    ExplicitReferenceExpert,
    TextExpert,
)
from agent_controller.grounding.models import GroundingQuery
from agent_controller.perception.detector import UIElement
from agent_controller.representation.formatter import ScreenRepresentation


def _rep(elements):
    return ScreenRepresentation(elements)


def _query(target, elements):
    rep = _rep(elements)
    return GroundingQuery(target=target, representation=rep)


def test_explicit_grounds_by_id():
    el = UIElement(type="button", bbox=(100, 200, 40, 20), confidence=0.95, text="OK")
    q = _query("btn_1", [el])
    exp = ExplicitReferenceExpert()
    assert exp.applicability(q) == 1.0
    cand = exp.ground(q)
    assert (cand.x, cand.y) == (120, 210)  # center
    assert cand.confidence == 1.0
    assert cand.element is el


def test_explicit_grounds_by_coordinate():
    q = _query("300,400", [])
    exp = ExplicitReferenceExpert()
    assert exp.applicability(q) == 1.0
    cand = exp.ground(q)
    assert (cand.x, cand.y) == (300, 400)
    assert cand.confidence == 1.0


def test_explicit_skips_plain_text():
    q = _query("提交", [])
    assert ExplicitReferenceExpert().applicability(q) == 0.0


def test_text_exact_match_high_confidence():
    el = UIElement(type="button", bbox=(0, 0, 10, 10), confidence=0.9, text="提交")
    q = _query("提交", [el])
    exp = TextExpert()
    assert exp.applicability(q) > 0.0
    cand = exp.ground(q)
    assert cand.confidence == 0.9
    assert cand.element is el


def test_text_substring_match_lower_confidence():
    el = UIElement(type="button", bbox=(0, 0, 10, 10), confidence=0.9, text="提交订单")
    q = _query("提交", [el])
    cand = TextExpert().ground(q)
    assert cand.confidence == 0.6


def test_text_no_match_returns_none():
    q = _query("不存在", [UIElement(type="button", bbox=(0, 0, 10, 10), confidence=0.9, text="OK")])
    assert TextExpert().ground(q) is None


def test_text_skips_id_and_coord_targets():
    exp = TextExpert()
    assert exp.applicability(_query("btn_1", [])) == 0.0
    assert exp.applicability(_query("12,34", [])) == 0.0


from agent_controller.grounding.experts import UIAExpert


def _uia_el(text, bbox=(0, 0, 20, 20)):
    # UIA-injected controls carry confidence 0.99.
    return UIElement(type="window_button", bbox=bbox, confidence=0.99, text=text)


def test_uia_disabled_off_windows():
    q = _query("Close", [_uia_el("Close")])
    assert UIAExpert(is_windows=False).applicability(q) == 0.0


def test_uia_exact_match_high_confidence():
    el = _uia_el("Close", bbox=(500, 0, 40, 30))
    q = _query("Close", [el])
    exp = UIAExpert(is_windows=True)
    assert exp.applicability(q) > 0.0
    cand = exp.ground(q)
    assert cand.confidence == 0.95
    assert (cand.x, cand.y) == (520, 15)
    assert cand.element is el


def test_uia_partial_match_lower_confidence():
    el = _uia_el("Minimize Window")
    q = _query("Minimize", [el])
    cand = UIAExpert(is_windows=True).ground(q)
    assert cand.confidence == 0.7


def test_uia_ignores_non_uia_elements():
    # A normal detector element (confidence < 0.99) is not a UIA control.
    el = UIElement(type="button", bbox=(0, 0, 10, 10), confidence=0.9, text="Close")
    q = _query("Close", [el])
    assert UIAExpert(is_windows=True).ground(q) is None


# tests/test_grounding_experts.py  (append)
from agent_controller.grounding.experts import VisionDetectorExpert


def test_detector_zero_applicability_without_captions():
    # icon with empty text => no caption => not applicable
    el = UIElement(type="icon", bbox=(0, 0, 10, 10), confidence=0.6, text="")
    q = _query("settings gear", [el])
    assert VisionDetectorExpert().applicability(q) == 0.0


def test_detector_matches_captioned_icon():
    el = UIElement(type="icon", bbox=(40, 40, 20, 20), confidence=0.6, text="settings gear")
    q = _query("settings gear", [el])
    exp = VisionDetectorExpert()
    assert exp.applicability(q) > 0.0
    cand = exp.ground(q)
    assert (cand.x, cand.y) == (50, 50)
    assert cand.confidence == 0.7  # exact caption match
    assert cand.element is el


def test_detector_substring_caption_lower_confidence():
    el = UIElement(type="icon", bbox=(0, 0, 10, 10), confidence=0.6, text="settings gear icon")
    q = _query("gear", [el])
    cand = VisionDetectorExpert().ground(q)
    assert cand.confidence == 0.5


def test_detector_ignores_non_icon_elements():
    el = UIElement(type="button", bbox=(0, 0, 10, 10), confidence=0.9, text="gear")
    q = _query("gear", [el])
    assert VisionDetectorExpert().ground(q) is None


# tests/test_grounding_experts.py  (append)
import json
from agent_controller.grounding.experts import PlaywrightDomExpert
from agent_controller.perception.window import WindowInfo


class _FakeClient:
    def __init__(self, payload):
        self._payload = payload
        self.calls = []

    def call_tool_sync(self, tool, args):
        self.calls.append((tool, args))
        return {"content": [{"type": "text", "text": json.dumps(self._payload)}]}


def _browser_query(target, window):
    rep = _rep([])
    return GroundingQuery(target=target, representation=rep, window=window)


def test_playwright_inapplicable_without_client():
    win = WindowInfo(title="App - Google Chrome", rect=(0, 0, 800, 600))
    q = _browser_query("Login", win)
    exp = PlaywrightDomExpert(get_client=lambda: None)
    assert exp.applicability(q) == 0.0


def test_playwright_inapplicable_when_not_browser():
    win = WindowInfo(title="计算器", rect=(0, 0, 400, 600))
    q = _browser_query("Login", win)
    exp = PlaywrightDomExpert(get_client=lambda: _FakeClient({"x": 1, "y": 2}))
    assert exp.applicability(q) == 0.0


def test_playwright_grounds_with_window_offset():
    win = WindowInfo(title="App - Google Chrome", rect=(100, 50, 800, 600))
    q = _browser_query("Login", win)
    # DOM viewport center (200, 120) -> screen (100+200, 50+120)
    client = _FakeClient({"found": True, "x": 200, "y": 120})
    exp = PlaywrightDomExpert(get_client=lambda: client)
    assert exp.applicability(q) == 0.5
    cand = exp.ground(q)
    assert (cand.x, cand.y) == (300, 170)
    assert cand.confidence == 0.85
    assert client.calls and client.calls[0][0] == "browser_evaluate"


def test_playwright_returns_none_when_not_found():
    win = WindowInfo(title="App - Google Chrome", rect=(0, 0, 800, 600))
    q = _browser_query("Nope", win)
    exp = PlaywrightDomExpert(get_client=lambda: _FakeClient({"found": False}))
    assert exp.ground(q) is None


def test_playwright_swallows_client_error():
    class _Boom:
        def call_tool_sync(self, tool, args):
            raise RuntimeError("mcp down")

    win = WindowInfo(title="App - Google Chrome", rect=(0, 0, 800, 600))
    q = _browser_query("Login", win)
    exp = PlaywrightDomExpert(get_client=lambda: _Boom())
    assert exp.ground(q) is None


from agent_controller.grounding.experts import VisionLLMExpert


class _FakeLocate:
    def __init__(self, found, x=0, y=0, note=""):
        self.found = found
        self.x = x
        self.y = y
        self.note = note


class _FakeVision:
    def __init__(self, result):
        self._result = result
        self.calls = []

    def locate(self, image, target, region=None):
        self.calls.append((target, region))
        return self._result


def test_vision_is_vision_flag():
    assert VisionLLMExpert().is_vision is True


def test_vision_inapplicable_without_model():
    q = _query("blue submit button", [])
    exp = VisionLLMExpert(model_name="")  # no VISION_MODEL configured
    assert exp.applicability(q) == 0.0


def test_vision_applicable_with_model():
    q = _query("blue submit button", [])
    exp = VisionLLMExpert(model_name="gpt-4o")
    assert exp.applicability(q) == 0.1  # lowest priority


def test_vision_grounds_when_found():
    fake = _FakeVision(_FakeLocate(True, x=321, y=654))

    class _Img:
        size = (1920, 1080)

    q = GroundingQuery(target="blue submit button", representation=_rep([]), image=_Img())
    exp = VisionLLMExpert(model_name="gpt-4o", vision_factory=lambda: fake)
    cand = exp.ground(q)
    assert (cand.x, cand.y) == (321, 654)
    assert cand.confidence == 0.7
    assert fake.calls and fake.calls[0][1] == (0, 0, 1920, 1080)


def test_vision_returns_none_when_not_found():
    fake = _FakeVision(_FakeLocate(False, note="not visible"))

    class _Img:
        size = (800, 600)

    q = GroundingQuery(target="x", representation=_rep([]), image=_Img())
    exp = VisionLLMExpert(model_name="gpt-4o", vision_factory=lambda: fake)
    assert exp.ground(q) is None


def test_vision_returns_none_without_image():
    q = GroundingQuery(target="x", representation=_rep([]), image=None)
    exp = VisionLLMExpert(model_name="gpt-4o", vision_factory=lambda: _FakeVision(_FakeLocate(True)))
    assert exp.ground(q) is None


from agent_controller.grounding.experts import (
    UiTarsExpert,
    default_experts,
    VisionLLMExpert as _VisionLLMExpert,
)


class _FakeUiTarsVision:
    def __init__(self, raw):
        self._raw = raw
        self.calls = []

    def complete(self, image, prompt):
        self.calls.append(prompt)
        return self._raw


class _ImgSized:
    def __init__(self, size):
        self.size = size


def test_uitars_is_vision_flag():
    assert UiTarsExpert(enabled=True, model_name="ui-tars").is_vision is True


def test_uitars_inapplicable_when_disabled():
    q = _query("提交按钮", [])
    exp = UiTarsExpert(enabled=False, model_name="ui-tars")
    assert exp.applicability(q) == 0.0


def test_uitars_inapplicable_without_model():
    q = _query("提交按钮", [])
    exp = UiTarsExpert(enabled=True, model_name="")
    assert exp.applicability(q) == 0.0


def test_uitars_applicable_when_enabled_with_model():
    q = _query("提交按钮", [])
    exp = UiTarsExpert(enabled=True, model_name="ui-tars", applicability=0.2)
    assert exp.applicability(q) == 0.2


def test_uitars_grounds_with_mapped_coords():
    fake = _FakeUiTarsVision("(500,300)")
    q = GroundingQuery(
        target="提交按钮", representation=_rep([]), image=_ImgSized((1000, 1000))
    )
    exp = UiTarsExpert(
        enabled=True,
        model_name="ui-tars",
        coord_space="normalized_1000",
        confidence=0.85,
        applicability=0.2,
        vision_factory=lambda: fake,
    )
    cand = exp.ground(q)
    assert (cand.x, cand.y) == (500, 300)
    assert cand.confidence == 0.85
    assert cand.expert == "uitars"
    assert cand.element is None
    assert fake.calls  # the model was actually invoked


def test_uitars_returns_none_without_image():
    q = GroundingQuery(target="x", representation=_rep([]), image=None)
    exp = UiTarsExpert(
        enabled=True, model_name="ui-tars",
        vision_factory=lambda: _FakeUiTarsVision("(1,1)"),
    )
    assert exp.ground(q) is None


def test_uitars_returns_none_on_unparseable_reply():
    fake = _FakeUiTarsVision("I cannot locate it")
    q = GroundingQuery(target="x", representation=_rep([]), image=_ImgSized((100, 100)))
    exp = UiTarsExpert(
        enabled=True, model_name="ui-tars", vision_factory=lambda: fake
    )
    assert exp.ground(q) is None


def test_uitars_swallows_vision_error():
    class _Boom:
        def complete(self, image, prompt):
            raise RuntimeError("endpoint down")

    q = GroundingQuery(target="x", representation=_rep([]), image=_ImgSized((100, 100)))
    exp = UiTarsExpert(
        enabled=True, model_name="ui-tars", vision_factory=lambda: _Boom()
    )
    assert exp.ground(q) is None


def test_default_experts_orders_uitars_before_vision_llm():
    types = [type(e) for e in default_experts()]
    assert UiTarsExpert in types and _VisionLLMExpert in types
    assert types.index(UiTarsExpert) < types.index(_VisionLLMExpert)


def test_uitars_settings_defaults():
    from agent_controller.config import Settings

    s = Settings(_env_file=None)
    assert s.grounding_uitars_enabled is False
    assert s.grounding_uitars_model == ""
    assert s.grounding_uitars_coord_space == "normalized_1000"
    assert s.grounding_uitars_confidence == 0.85
    assert s.grounding_uitars_applicability == 0.2


# --- Service-routing tests -------------------------------------------------
from unittest.mock import patch


class _FakeServiceClient:
    def __init__(self, locate_result=None, complete_text=""):
        self._locate_result = locate_result
        self._complete_text = complete_text
        self.locate_calls = []
        self.complete_calls = []

    def locate(self, image, target, region=None):
        self.locate_calls.append((target, region))
        return self._locate_result

    def complete(self, image, prompt):
        self.complete_calls.append(prompt)
        return self._complete_text


def _image_of_size(size):
    class _Img:
        pass

    img = _Img()
    img.size = size
    return img


def test_vision_llm_routes_through_service_when_enabled(monkeypatch):
    monkeypatch.setattr(
        "agent_controller.grounding.experts.settings.services_vision_enabled",
        True,
        raising=False,
    )
    monkeypatch.setattr(
        "agent_controller.grounding.experts.settings.mcp_vision_enabled",
        False,
        raising=False,
    )
    fake = _FakeServiceClient(locate_result=_FakeLocate(True, x=111, y=222))
    with patch("agent_controller.services.registry.ServiceRegistry") as MockReg:
        MockReg.return_value.get_client.return_value = fake
        q = GroundingQuery(
            target="blue button", representation=_rep([]), image=_image_of_size((800, 600))
        )
        exp = VisionLLMExpert(model_name="openai/gpt-4o")
        cand = exp.ground(q)
    assert (cand.x, cand.y) == (111, 222)
    assert fake.locate_calls
    assert fake.locate_calls[0][0] == "blue button"


def test_vision_llm_routes_through_service_via_mcp_flag(monkeypatch):
    monkeypatch.setattr(
        "agent_controller.grounding.experts.settings.services_vision_enabled",
        False,
        raising=False,
    )
    monkeypatch.setattr(
        "agent_controller.grounding.experts.settings.mcp_vision_enabled",
        True,
        raising=False,
    )
    fake = _FakeServiceClient(locate_result=_FakeLocate(True, x=555, y=666))
    with patch("agent_controller.services.registry.ServiceRegistry") as MockReg:
        MockReg.return_value.get_client.return_value = fake
        q = GroundingQuery(
            target="blue button", representation=_rep([]), image=_image_of_size((800, 600))
        )
        exp = VisionLLMExpert(model_name="openai/gpt-4o")
        cand = exp.ground(q)
    assert (cand.x, cand.y) == (555, 666)
    assert fake.locate_calls


def test_vision_llm_falls_back_to_local_when_service_fails(monkeypatch):
    monkeypatch.setattr(
        "agent_controller.grounding.experts.settings.services_vision_enabled",
        True,
        raising=False,
    )
    local_fake = _FakeVision(_FakeLocate(True, x=333, y=444))
    with patch("agent_controller.services.registry.ServiceRegistry") as MockReg, \
         patch("agent_controller.grounding.vision.VisionModel", return_value=local_fake):
        MockReg.return_value.get_client.side_effect = RuntimeError("service down")
        q = GroundingQuery(
            target="blue button", representation=_rep([]), image=_image_of_size((800, 600))
        )
        exp = VisionLLMExpert(model_name="openai/gpt-4o")
        cand = exp.ground(q)
    assert (cand.x, cand.y) == (333, 444)
    assert local_fake.calls


def test_uitars_routes_through_service_when_enabled(monkeypatch):
    monkeypatch.setattr(
        "agent_controller.grounding.experts.settings.services_vision_enabled",
        True,
        raising=False,
    )
    monkeypatch.setattr(
        "agent_controller.grounding.experts.settings.mcp_vision_enabled",
        False,
        raising=False,
    )
    fake = _FakeServiceClient(complete_text="(400,300)")
    with patch("agent_controller.services.registry.ServiceRegistry") as MockReg:
        MockReg.return_value.get_client.return_value = fake
        q = GroundingQuery(
            target="提交按钮",
            representation=_rep([]),
            image=_ImgSized((1000, 1000)),
        )
        exp = UiTarsExpert(
            enabled=True,
            model_name="ui-tars",
            coord_space="normalized_1000",
            confidence=0.85,
            applicability=0.2,
        )
        cand = exp.ground(q)
    assert (cand.x, cand.y) == (400, 300)
    assert fake.complete_calls


def test_uitars_falls_back_to_local_when_service_fails(monkeypatch):
    monkeypatch.setattr(
        "agent_controller.grounding.experts.settings.services_vision_enabled",
        True,
        raising=False,
    )
    local_fake = _FakeUiTarsVision("(700,800)")
    with patch("agent_controller.services.registry.ServiceRegistry") as MockReg, \
         patch("agent_controller.grounding.vision.VisionModel", return_value=local_fake):
        MockReg.return_value.get_client.side_effect = RuntimeError("service down")
        q = GroundingQuery(
            target="提交按钮",
            representation=_rep([]),
            image=_ImgSized((1000, 1000)),
        )
        exp = UiTarsExpert(
            enabled=True,
            model_name="ui-tars",
            coord_space="normalized_1000",
            confidence=0.85,
            applicability=0.2,
        )
        cand = exp.ground(q)
    assert (cand.x, cand.y) == (700, 800)
    assert local_fake.calls
