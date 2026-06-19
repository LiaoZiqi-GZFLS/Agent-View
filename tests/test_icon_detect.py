from PIL import Image
from agent_controller.perception.detectors.icon_detect import (
    Detection,
    _yolo_xyxy_to_bbox,
)


def test_yolo_normalized_xyxy_to_pixel_bbox():
    bbox = _yolo_xyxy_to_bbox((0.1, 0.2, 0.5, 0.6), img_w=200, img_h=100)
    assert bbox == (20, 20, 80, 40)


def test_yolo_xyxy_full_image():
    bbox = _yolo_xyxy_to_bbox((0.0, 0.0, 1.0, 1.0), img_w=300, img_h=150)
    assert bbox == (0, 0, 300, 150)


def test_yolo_xyxy_rounds_to_int():
    bbox = _yolo_xyxy_to_bbox((0.123, 0.0, 0.456, 1.0), img_w=100, img_h=50)
    assert bbox == (12, 0, 33, 50)


def test_detection_dataclass_fields():
    d = Detection(bbox=(10, 20, 30, 40), confidence=0.9)
    assert d.bbox == (10, 20, 30, 40)
    assert d.confidence == 0.9
