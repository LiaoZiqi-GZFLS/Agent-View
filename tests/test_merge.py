from agent_controller.perception.detector import UIElement
from agent_controller.perception.merge import deduplicate_elements


def test_drops_high_overlap_keeping_text():
    visual = UIElement(type="button", bbox=(100, 100, 80, 30), confidence=0.9, text="")
    ocr = UIElement(type="text", bbox=(102, 101, 78, 29), confidence=0.95, text="OK")
    result = deduplicate_elements([visual, ocr])
    assert len(result) == 1
    assert result[0].text == "OK"


def test_keeps_non_overlapping():
    a = UIElement(type="button", bbox=(0, 0, 50, 20), confidence=0.9, text="A")
    b = UIElement(type="button", bbox=(200, 200, 50, 20), confidence=0.9, text="B")
    result = deduplicate_elements([a, b])
    assert len(result) == 2


def test_empty_input_returns_empty():
    assert deduplicate_elements([]) == []


def test_deduplicate_merges_uia_and_opencv_boxes():
    bbox = (100, 200, 40, 30)
    opencv = UIElement(type="button", bbox=bbox, confidence=0.55, text="")
    uia = UIElement(type="window_button", bbox=bbox, confidence=0.99, text="Close")
    result = deduplicate_elements([opencv, uia])
    assert len(result) == 1
    assert result[0].type == "window_button"  # UIA wins on confidence/text
