from agent_controller import perception
from agent_controller.perception import get_screen_representation, perceive_screen
from agent_controller.representation.formatter import ScreenRepresentation


def _no_ocr(monkeypatch):
    """Patch the OCR factory so integration tests don't run slow real OCR."""
    class _EmptyOCR:
        def recognize(self, image):
            return []

    monkeypatch.setattr(perception, "get_ocr_engine", lambda *a, **k: _EmptyOCR())


def test_perceive_screen_returns_markup(monkeypatch):
    _no_ocr(monkeypatch)
    markup = perceive_screen()
    assert isinstance(markup, str)
    assert "btn_" in markup or "input_" in markup


def test_get_screen_representation_returns_object(monkeypatch):
    _no_ocr(monkeypatch)
    rep = get_screen_representation()
    assert isinstance(rep, ScreenRepresentation)
    assert len(rep.marked) > 0
