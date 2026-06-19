import pytest
from PIL import Image
from agent_controller.perception.detectors.icon_caption import IconCaptioner


def test_captioner_missing_weights_raises(tmp_path):
    cap = IconCaptioner(weights_path=str(tmp_path / "nope"))
    img = Image.new("RGB", (100, 100), color="white")
    with pytest.raises(RuntimeError) as exc:
        cap.caption(img, [(10, 10, 20, 20)])
    assert "download_omniparser_weights" in str(exc.value)


def test_captioner_empty_bboxes_returns_empty(tmp_path):
    cap = IconCaptioner(weights_path=str(tmp_path / "nope"))
    img = Image.new("RGB", (100, 100), color="white")
    assert cap.caption(img, []) == []
