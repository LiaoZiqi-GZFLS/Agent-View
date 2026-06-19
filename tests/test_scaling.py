from agent_controller.action.scaling import CoordinateScaler


def test_identity_scale_returns_same_coords():
    scaler = CoordinateScaler(scale=1.0)
    assert scaler.to_logical(200, 100) == (200, 100)


def test_scale_2x_halves_coords():
    scaler = CoordinateScaler(scale=2.0)
    assert scaler.to_logical(200, 100) == (100, 50)


def test_scale_1_5x_rounds_to_int():
    scaler = CoordinateScaler(scale=1.5)
    lx, ly = scaler.to_logical(150, 300)
    assert (lx, ly) == (100, 200)


def test_detect_falls_back_to_identity_on_error(monkeypatch):
    import agent_controller.action.scaling as scaling

    def boom(*a, **k):
        raise RuntimeError("no display")

    monkeypatch.setattr(scaling, "_measure_scale", boom)
    scaler = CoordinateScaler.detect()
    assert scaler.scale == 1.0
