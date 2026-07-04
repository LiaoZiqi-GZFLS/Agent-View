"""Shared request/response schemas for the vision service."""
from pydantic import BaseModel, Field


class VisionCompleteRequest(BaseModel):
    image: str = Field(..., description="Base64-encoded PNG")
    prompt: str


class VisionDescribeRequest(BaseModel):
    image: str
    question: str


class VisionLocateRequest(BaseModel):
    image: str
    target: str
    region: tuple[int, int, int, int] = (0, 0, 0, 0)


class VisionLocateResponse(BaseModel):
    found: bool
    x: int | None = None
    y: int | None = None
    note: str = ""


class VisionTextResponse(BaseModel):
    text: str


class HealthResponse(BaseModel):
    status: str = "ok"
