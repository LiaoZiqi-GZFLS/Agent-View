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


from agent_controller.agent.verify import classify_change


def test_classify_change_changed():
    assert classify_change(_img("white"), _img("black")) == "changed"


def test_classify_change_unchanged():
    assert classify_change(_img("white"), _img("white")) == "unchanged"


def test_classify_change_unverified_on_none():
    assert classify_change(_img("white"), None) == "unverified"
