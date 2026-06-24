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


def test_for_window_uses_per_window_dpi_when_available(monkeypatch):
    import agent_controller.action.scaling as scaling

    monkeypatch.setattr(scaling, "_scale_for_window", lambda hwnd: 2.0 if hwnd == 42 else None)
    scaler = CoordinateScaler.for_window(42)
    assert scaler.scale == 2.0


def test_for_window_falls_back_to_detect(monkeypatch):
    import agent_controller.action.scaling as scaling

    monkeypatch.setattr(scaling, "_scale_for_window", lambda hwnd: None)
    monkeypatch.setattr(scaling, "_measure_scale", lambda: 1.5)
    scaler = CoordinateScaler.for_window(0)
    assert scaler.scale == 1.5


def test_for_point_uses_per_point_dpi_when_available(monkeypatch):
    import agent_controller.action.scaling as scaling

    monkeypatch.setattr(scaling, "_scale_for_point", lambda x, y: 2.0 if (x, y) == (100, 200) else None)
    scaler = CoordinateScaler.for_point(100, 200)
    assert scaler.scale == 2.0


def test_for_point_falls_back_to_detect(monkeypatch):
    import agent_controller.action.scaling as scaling

    monkeypatch.setattr(scaling, "_scale_for_point", lambda x, y: None)
    monkeypatch.setattr(scaling, "_measure_scale", lambda: 1.5)
    scaler = CoordinateScaler.for_point(0, 0)
    assert scaler.scale == 1.5
