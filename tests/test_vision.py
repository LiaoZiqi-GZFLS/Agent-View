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
    with patch("agent_controller.agent.vision.litellm.completion") as mock_c:
        mock_c.return_value = _fake_completion_returning("a red error dialog")
        out = vm.describe(img, "what is on screen?")
    assert out == "a red error dialog"
    # The user message must carry an image_url data URI.
    _, kwargs = mock_c.call_args
    content = kwargs["messages"][0]["content"]
    image_parts = [p for p in content if p.get("type") == "image_url"]
    assert image_parts and image_parts[0]["image_url"]["url"].startswith("data:image/png;base64,")
