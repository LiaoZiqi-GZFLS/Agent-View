"""FastAPI HTTP entry point for the vision service (remote mode)."""
import logging

from fastapi import FastAPI, HTTPException

from agent_controller.services.vision import engine
from agent_controller.services.vision.client import VisionServiceError
from agent_controller.services.vision.schema import (
    HealthResponse,
    VisionCompleteRequest,
    VisionDescribeRequest,
    VisionLocateRequest,
    VisionLocateResponse,
    VisionTextResponse,
)

logger = logging.getLogger(__name__)

app = FastAPI(title="Agent-Controller vision service")


@app.post("/complete", response_model=VisionTextResponse)
def complete(req: VisionCompleteRequest):
    try:
        return engine.complete(req)
    except VisionServiceError as exc:
        raise HTTPException(status_code=422, detail=str(exc)) from exc
    except Exception as exc:  # noqa: BLE001
        logger.exception("Unexpected error in /complete")
        raise HTTPException(status_code=500, detail="internal server error") from exc


@app.post("/describe", response_model=VisionTextResponse)
def describe(req: VisionDescribeRequest):
    try:
        return engine.describe(req)
    except VisionServiceError as exc:
        raise HTTPException(status_code=422, detail=str(exc)) from exc
    except Exception as exc:  # noqa: BLE001
        logger.exception("Unexpected error in /describe")
        raise HTTPException(status_code=500, detail="internal server error") from exc


@app.post("/locate", response_model=VisionLocateResponse)
def locate(req: VisionLocateRequest):
    try:
        return engine.locate(req)
    except VisionServiceError as exc:
        raise HTTPException(status_code=422, detail=str(exc)) from exc
    except Exception as exc:  # noqa: BLE001
        logger.exception("Unexpected error in /locate")
        raise HTTPException(status_code=500, detail="internal server error") from exc


@app.get("/health", response_model=HealthResponse)
def health():
    return HealthResponse()
