"""Shared request/response schemas for the perception_ocr service."""
from typing import Literal

from pydantic import BaseModel, Field


class OcrRecognizeRequest(BaseModel):
    image: str = Field(..., description="Base64-encoded PNG image")
    backend: Literal["paddleocr", "easyocr", "tesseract"] = "paddleocr"
    device: Literal["auto", "cpu", "gpu"] = "auto"
    lang: str = "chi_sim+eng"


class OcrResultItem(BaseModel):
    text: str
    bbox: tuple[int, int, int, int]
    confidence: float = 1.0


class OcrRecognizeResponse(BaseModel):
    results: list[OcrResultItem]


class OcrBackendsResponse(BaseModel):
    backends: list[str]


class HealthResponse(BaseModel):
    status: str = "ok"
