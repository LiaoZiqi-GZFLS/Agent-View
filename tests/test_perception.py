from PIL import Image
from agent_controller.perception.screenshot import ScreenshotCapture


def test_capture_returns_pil_image():
    cap = ScreenshotCapture()
    img = cap.capture()
    assert isinstance(img, Image.Image)
    assert img.width > 0
    assert img.height > 0
