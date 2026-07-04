"""FastAPI HTTP entry point for perception_detect (remote mode)."""
from fastapi import FastAPI

from agent_controller.services.perception_detect import engine
from agent_controller.services.perception_detect.schema import (
    DetectBackendsResponse,
    DetectRequest,
    DetectResponse,
    HealthResponse,
)

app = FastAPI(title="Agent-Controller perception_detect service")


@app.post("/detect", response_model=DetectResponse)
def detect(req: DetectRequest):
    return engine.detect(req)


@app.get("/backends", response_model=DetectBackendsResponse)
def list_backends():
    return engine.list_backends()


@app.get("/health", response_model=HealthResponse)
def health():
    return HealthResponse()
