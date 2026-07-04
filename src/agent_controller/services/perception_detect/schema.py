"""Shared request/response schemas for the perception_detect service."""
from typing import Any, Literal, Optional

from pydantic import BaseModel, Field


class DetectRequest(BaseModel):
    image: str = Field(..., description="Base64-encoded PNG image")
    backend: Literal["omniparser", "opencv"] = "omniparser"
    device: Literal["auto", "cpu", "cuda"] = "auto"
    enable_caption: bool = False
    weights_dir: str = "weights"
    classify: bool = False


class DetectedElement(BaseModel):
    type: str
    bbox: tuple[int, int, int, int]
    confidence: float = 1.0
    text: str = ""
    state: str = ""
    parent_id: Optional[str] = None
    meta: dict[str, Any] = Field(default_factory=dict)


class DetectResponse(BaseModel):
    elements: list[DetectedElement]


class DetectBackendsResponse(BaseModel):
    backends: list[str]


class HealthResponse(BaseModel):
    status: str = "ok"
