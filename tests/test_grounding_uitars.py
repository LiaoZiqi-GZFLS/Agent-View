from agent_controller.grounding.uitars import build_uitars_prompt, parse_uitars_coords


def test_build_prompt_contains_target():
    p = build_uitars_prompt("the blue Submit button")
    assert "the blue Submit button" in p


def test_parse_normalized_1000():
    # 500/1000*1000 = 500, 300/1000*1000 = 300
    assert parse_uitars_coords("(500,300)", (1000, 1000), "normalized_1000") == (500, 300)


def test_parse_normalized_1000_scales_to_image():
    # 500/1000*1920 = 960, 300/1000*1080 = 324
    assert parse_uitars_coords("(500,300)", (1920, 1080), "normalized_1000") == (960, 324)


def test_parse_absolute_passthrough():
    assert parse_uitars_coords("(500,300)", (1920, 1080), "absolute") == (500, 300)


def test_parse_normalized_1():
    assert parse_uitars_coords("(0.5,0.3)", (1000, 1000), "normalized_1") == (500, 300)


def test_autodetect_value_over_1000_is_absolute():
    # Under normalized_1000 but value > 1000 ⇒ treat as pixels.
    assert parse_uitars_coords("(1500,800)", (1920, 1080), "normalized_1000") == (1500, 800)


def test_autodetect_small_values_are_normalized_1():
    # Under normalized_1000 but both <= 1.0 ⇒ treat as [0,1] normalized.
    assert parse_uitars_coords("(0.5,0.3)", (1000, 1000), "normalized_1000") == (500, 300)


def test_parse_action_wrapper_format():
    raw = "Action: click(start_box='(500,300)')"
    assert parse_uitars_coords(raw, (1000, 1000), "normalized_1000") == (500, 300)


def test_parse_box_token_format():
    raw = "<|box_start|>(500,300)<|box_end|>"
    assert parse_uitars_coords(raw, (1000, 1000), "normalized_1000") == (500, 300)


def test_parse_json_format():
    raw = '{"x": 500, "y": 300}'
    assert parse_uitars_coords(raw, (1000, 1000), "normalized_1000") == (500, 300)


def test_parse_unparseable_returns_none():
    assert parse_uitars_coords("I cannot find it", (1000, 1000), "normalized_1000") is None


def test_parse_empty_returns_none():
    assert parse_uitars_coords("", (1000, 1000), "normalized_1000") is None


def test_parse_whitespace_only_returns_none():
    assert parse_uitars_coords("   \n\t ", (1000, 1000), "normalized_1000") is None


def test_legit_normalized_1000_x_one_not_flipped():
    # (1, 500): x<=1.0 but y=500>1.0, so the AND guard keeps it normalized_1000
    # (NOT misdetected as normalized_1). 1/1000*1000=1, 500/1000*1000=500.
    assert parse_uitars_coords("(1,500)", (1000, 1000), "normalized_1000") == (1, 500)
