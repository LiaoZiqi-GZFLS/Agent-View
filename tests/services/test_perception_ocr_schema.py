from agent_controller.services.perception_ocr.schema import (
    HealthResponse,
    OcrBackendsResponse,
    OcrRecognizeRequest,
    OcrRecognizeResponse,
    OcrResultItem,
)


def test_request_defaults():
    req = OcrRecognizeRequest(image="iVBORw0KGgo=")
    assert req.backend == "paddleocr"
    assert req.device == "auto"
    assert req.lang == "chi_sim+eng"


def test_response_roundtrip():
    resp = OcrRecognizeResponse(
        results=[OcrResultItem(text="hello", bbox=(1, 2, 3, 4), confidence=0.9)]
    )
    data = resp.model_dump()
    assert data["results"][0]["text"] == "hello"


def test_backends_response():
    resp = OcrBackendsResponse(backends=["paddleocr", "easyocr"])
    assert resp.model_dump()["backends"] == ["paddleocr", "easyocr"]


def test_health_response():
    resp = HealthResponse()
    assert resp.model_dump()["status"] == "ok"
