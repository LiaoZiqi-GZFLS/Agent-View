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
