from PIL import Image
from agent_controller.perception.compare import images_differ


def test_identical_images_do_not_differ():
    a = Image.new("RGB", (100, 100), color="white")
    b = Image.new("RGB", (100, 100), color="white")
    assert images_differ(a, b) is False


def test_fully_changed_images_differ():
    a = Image.new("RGB", (100, 100), color="white")
    b = Image.new("RGB", (100, 100), color="black")
    assert images_differ(a, b) is True


def test_tiny_change_below_threshold_is_not_difference():
    a = Image.new("RGB", (100, 100), color="white")
    b = a.copy()
    b.putpixel((0, 0), (0, 0, 0))
    assert images_differ(a, b, threshold=0.02) is False


def test_mismatched_sizes_are_resized_before_compare():
    a = Image.new("RGB", (100, 100), color="white")
    b = Image.new("RGB", (50, 50), color="white")
    assert images_differ(a, b) is False
