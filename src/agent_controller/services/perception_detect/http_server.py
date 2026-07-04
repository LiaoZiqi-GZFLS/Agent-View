"""FastAPI HTTP entry point for perception_detect (remote mode)."""
from fastapi import FastAPI, HTTPException

from agent_controller.services.perception_detect import engine
from agent_controller.services.perception_detect.client import DetectServiceError
from agent_controller.services.perception_detect.schema import (
    DetectBackendsResponse,
    DetectRequest,
    DetectedElement,
    HealthResponse,
)

app = FastAPI(title="Agent-Controller perception_detect service")


@app.post("/detect", response_model=list[DetectedElement])
def detect(req: DetectRequest):
    try:
        return engine.detect(req).elements
    except DetectServiceError as exc:
        raise HTTPException(status_code=422, detail=str(exc)) from exc


@app.get("/backends", response_model=DetectBackendsResponse)
def list_backends():
    return engine.list_backends()


@app.get("/health", response_model=HealthResponse)
def health():
    return HealthResponse()
