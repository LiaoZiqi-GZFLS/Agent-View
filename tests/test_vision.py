from agent_controller.agent.vision import normalized_to_absolute


def test_normalized_to_absolute_full_screen():
    # No crop: region covers the whole WxH image at origin.
    x, y = normalized_to_absolute(0.5, 0.25, region=(0, 0, 800, 400))
    assert (x, y) == (400, 100)


def test_normalized_to_absolute_with_region_offset():
    # Cropped region at (100,200) sized 50x80; center of crop.
    x, y = normalized_to_absolute(0.5, 0.5, region=(100, 200, 50, 80))
    assert (x, y) == (125, 240)


def test_normalized_to_absolute_clamps_out_of_range():
    # Model may return slightly out-of-[0,1]; clamp into the region.
    x, y = normalized_to_absolute(1.5, -0.2, region=(0, 0, 100, 100))
    assert (x, y) == (100, 0)


from unittest.mock import patch, MagicMock
from PIL import Image
from agent_controller.agent.vision import VisionModel


def _fake_completion_returning(text):
    resp = MagicMock()
    resp.choices = [MagicMock()]
    resp.choices[0].message.content = text
    return resp


def test_describe_sends_image_and_returns_text():
    img = Image.new("RGB", (40, 20), color="white")
    vm = VisionModel(model="openai/gpt-4o", api_key="k", base_url="")
    with patch("litellm.completion") as mock_c:
        mock_c.return_value = _fake_completion_returning("a red error dialog")
        out = vm.describe(img, "what is on screen?")
    assert out == "a red error dialog"
    # The user message must carry an image_url data URI.
    _, kwargs = mock_c.call_args
    content = kwargs["messages"][0]["content"]
    image_parts = [p for p in content if p.get("type") == "image_url"]
    assert image_parts and image_parts[0]["image_url"]["url"].startswith("data:image/png;base64,")


import json as _json
from agent_controller.agent.vision import LocateResult


def test_locate_parses_normalized_json_and_offsets():
    img = Image.new("RGB", (200, 100), color="white")
    vm = VisionModel(model="openai/gpt-4o", api_key="k")
    payload = _json.dumps({"found": True, "x": 0.5, "y": 0.5})
    with patch("litellm.completion") as mock_c:
        mock_c.return_value = _fake_completion_returning(payload)
        res = vm.locate(img, "提交按钮", region=(100, 200, 200, 100))
    assert isinstance(res, LocateResult)
    assert res.found is True
    assert (res.x, res.y) == (200, 250)  # 100+0.5*200, 200+0.5*100


def test_locate_not_found_returns_found_false():
    img = Image.new("RGB", (200, 100), color="white")
    vm = VisionModel(model="openai/gpt-4o", api_key="k")
    with patch("litellm.completion") as mock_c:
        mock_c.return_value = _fake_completion_returning('{"found": false}')
        res = vm.locate(img, "不存在的东西", region=(0, 0, 200, 100))
    assert res.found is False
    assert res.x is None and res.y is None


def test_locate_unparseable_degrades_to_note():
    img = Image.new("RGB", (200, 100), color="white")
    vm = VisionModel(model="openai/gpt-4o", api_key="k")
    with patch("litellm.completion") as mock_c:
        mock_c.return_value = _fake_completion_returning("我看到一个蓝色按钮在右下角")
        res = vm.locate(img, "按钮", region=(0, 0, 200, 100))
    assert res.found is False
    assert "蓝色按钮" in res.note


def test_locate_strips_markdown_fenced_json():
    img = Image.new("RGB", (200, 100), color="white")
    vm = VisionModel(model="openai/gpt-4o", api_key="k")
    fenced = "```json\n{\"found\": true, \"x\": 0.5, \"y\": 0.5}\n```"
    with patch("litellm.completion") as mock_c:
        mock_c.return_value = _fake_completion_returning(fenced)
        res = vm.locate(img, "按钮", region=(0, 0, 200, 100))
    assert res.found is True
    assert (res.x, res.y) == (100, 50)


def test_locate_non_dict_json_degrades():
    img = Image.new("RGB", (200, 100), color="white")
    vm = VisionModel(model="openai/gpt-4o", api_key="k")
    with patch("litellm.completion") as mock_c:
        mock_c.return_value = _fake_completion_returning("[1, 2, 3]")
        res = vm.locate(img, "按钮", region=(0, 0, 200, 100))
    assert res.found is False


from agent_controller.agent.tools import LookTool
from agent_controller.agent.vision import LocateResult as _LR


def test_looktool_locate_returns_clickable_coords(monkeypatch):
    monkeypatch.setattr("agent_controller.agent.tools.settings.vision_model", "openai/gpt-4o", raising=False)
    img = Image.new("RGB", (300, 200), color="white")
    monkeypatch.setattr("agent_controller.agent.tools._capture_or_none", lambda: img)

    class FakeVM:
        def __init__(self, *a, **k): pass
        def locate(self, image, target, region):
            return _LR(found=True, x=150, y=100, note="ok")

    monkeypatch.setattr("agent_controller.agent.tools.VisionModel", FakeVM)
    out = LookTool().forward(question="提交按钮", mode="locate")
    assert "150,100" in out
    assert 'click("150,100")' in out


def test_looktool_unconfigured_returns_notice(monkeypatch):
    monkeypatch.setattr("agent_controller.agent.tools.settings.vision_model", "", raising=False)
    out = LookTool().forward(question="这是什么", mode="describe")
    assert "未配置" in out


def test_looktool_describe_returns_model_text(monkeypatch):
    monkeypatch.setattr("agent_controller.agent.tools.settings.vision_model", "openai/gpt-4o", raising=False)
    monkeypatch.setattr("agent_controller.agent.tools.settings.vision_api_key", "k", raising=False)
    img = Image.new("RGB", (100, 50), color="white")
    monkeypatch.setattr("agent_controller.agent.tools._capture_or_none", lambda: img)

    class FakeVM:
        def __init__(self, *a, **k): pass
        def describe(self, image, question): return "一个登录框"

    monkeypatch.setattr("agent_controller.agent.tools.VisionModel", FakeVM)
    out = LookTool().forward(question="屏幕上是什么", mode="describe")
    assert "一个登录框" in out


def test_looktool_capture_failure_returns_notice(monkeypatch):
    monkeypatch.setattr("agent_controller.agent.tools.settings.vision_model", "openai/gpt-4o", raising=False)
    monkeypatch.setattr("agent_controller.agent.tools._capture_or_none", lambda: None)
    out = LookTool().forward(question="x", mode="describe")
    assert "截图失败" in out


from agent_controller.agent.tools import _parse_region


def test_parse_region_rejects_non_positive_size():
    assert _parse_region("10,10,0,0") is None
    assert _parse_region("10,10,-5,30") is None
    assert _parse_region("10,10,50,-1") is None


def test_parse_region_accepts_valid():
    assert _parse_region("10,20,30,40") == (10, 20, 30, 40)
    assert _parse_region("bad") is None
    assert _parse_region("1,2,3") is None


def test_complete_is_public_and_delegates():
    img = Image.new("RGB", (10, 10), color="white")
    vm = VisionModel(model="openai/gpt-4o", api_key="k")
    with patch("litellm.completion") as mock_c:
        mock_c.return_value = _fake_completion_returning("hello there")
        out = vm.complete(img, "describe this")
    assert out == "hello there"
    # The public method must still attach the image as a data URI.
    _, kwargs = mock_c.call_args
    content = kwargs["messages"][0]["content"]
    image_parts = [p for p in content if p.get("type") == "image_url"]
    assert image_parts and image_parts[0]["image_url"]["url"].startswith("data:image/png;base64,")


# --- LookTool service-routing tests ----------------------------------------
from unittest.mock import patch


def test_looktool_locate_uses_vision_service_when_enabled(monkeypatch):
    monkeypatch.setattr("agent_controller.agent.tools.settings.vision_model", "openai/gpt-4o", raising=False)
    img = Image.new("RGB", (300, 200), color="white")
    monkeypatch.setattr("agent_controller.agent.tools._capture_or_none", lambda: img)

    class FakeServiceClient:
        def __init__(self):
            self.calls = []

        def locate(self, image, target, region):
            self.calls.append((target, region))
            return _LR(found=True, x=150, y=100, note="ok")

    fake = FakeServiceClient()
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
    with patch("agent_controller.services.registry.ServiceRegistry") as MockReg:
        MockReg.return_value.get_client.return_value = fake
        out = LookTool().forward(question="提交按钮", mode="locate")
    assert "150,100" in out
    assert 'click("150,100")' in out
    assert fake.calls


def test_looktool_describe_uses_vision_service_when_enabled(monkeypatch):
    monkeypatch.setattr("agent_controller.agent.tools.settings.vision_model", "openai/gpt-4o", raising=False)
    img = Image.new("RGB", (100, 50), color="white")
    monkeypatch.setattr("agent_controller.agent.tools._capture_or_none", lambda: img)

    class FakeServiceClient:
        def __init__(self):
            self.calls = []

        def describe(self, image, question):
            self.calls.append(question)
            return "一个登录框"

    fake = FakeServiceClient()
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
    with patch("agent_controller.services.registry.ServiceRegistry") as MockReg:
        MockReg.return_value.get_client.return_value = fake
        out = LookTool().forward(question="屏幕上是什么", mode="describe")
    assert "一个登录框" in out
    assert fake.calls


def test_looktool_falls_back_to_local_vision_when_service_fails(monkeypatch):
    monkeypatch.setattr("agent_controller.agent.tools.settings.vision_model", "openai/gpt-4o", raising=False)
    img = Image.new("RGB", (300, 200), color="white")
    monkeypatch.setattr("agent_controller.agent.tools._capture_or_none", lambda: img)

    monkeypatch.setattr(
        "agent_controller.grounding.experts.settings.services_vision_enabled",
        True,
        raising=False,
    )
    with patch("agent_controller.services.registry.ServiceRegistry") as MockReg, \
         patch("agent_controller.agent.tools.VisionModel") as MockVM:
        MockReg.return_value.get_client.side_effect = RuntimeError("service down")
        MockVM.return_value.locate.return_value = _LR(found=True, x=99, y=88, note="local")
        out = LookTool().forward(question="提交按钮", mode="locate")
    assert "99,88" in out
    assert 'click("99,88")' in out
    MockVM.assert_called_once()
    _, kwargs = MockVM.call_args
    assert kwargs["model"] == "openai/gpt-4o"
