"""FastAPI HTTP entry point for perception_ocr (remote mode)."""
from fastapi import FastAPI

from agent_controller.services.perception_ocr import engine
from agent_controller.services.perception_ocr.schema import (
    HealthResponse,
    OcrBackendsResponse,
    OcrRecognizeRequest,
    OcrRecognizeResponse,
)

app = FastAPI(title="Agent-Controller perception_ocr service")


@app.post("/recognize", response_model=OcrRecognizeResponse)
def recognize(req: OcrRecognizeRequest):
    return engine.recognize(req)


@app.get("/backends", response_model=OcrBackendsResponse)
def list_backends():
    return engine.list_backends()


@app.get("/health", response_model=HealthResponse)
def health():
    return HealthResponse()
