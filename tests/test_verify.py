from PIL import Image
from agent_controller.agent.verify import describe_change


def _img(color):
    return Image.new("RGB", (40, 40), color=color)


def test_describe_change_detects_difference():
    msg = describe_change(_img("white"), _img("black"))
    assert "changed" in msg
    assert "took effect" in msg


def test_describe_change_detects_no_difference():
    msg = describe_change(_img("white"), _img("white"))
    assert "unchanged" in msg


def test_describe_change_handles_none_after():
    # 截图失败时 after 为 None → 返回“无法验证”，不抛错
    msg = describe_change(_img("white"), None)
    assert "could not verify" in msg
