"""QR-code detection via OpenCV.

Detects and decodes QR codes in a screenshot and surfaces each as a
``UIElement`` so the agent can read embedded payloads (URLs, tokens, etc.)
that OCR cannot recover from the dense module pattern. Pure OpenCV, no model
download. Best-effort: any failure (bad input, decode error) returns ``[]``.
"""

from typing import List

import cv2
import numpy as np
from PIL import Image

from agent_controller.perception.detector import UIElement


def detect_qrcodes(image: Image.Image) -> List[UIElement]:
    """Detect and decode QR codes in ``image``.

    Converts the PIL image to grayscale, runs ``cv2.QRCodeDetector`` to detect
    and decode every QR code, and returns one ``UIElement`` per code with type
    ``"qrcode"``, confidence ``0.95``, the decoded text, and a bbox of
    ``(left, top, width, height)`` in the image's pixel space.

    Args:
        image: A PIL image to scan.

    Returns:
        A list of detected QR-code elements, or ``[]`` on any failure or when
        no codes are found.
    """
    try:
        gray = np.asarray(image.convert("L"))
    except Exception:
        return []

    try:
        detector = cv2.QRCodeDetector()
        ok, decoded_texts, points, _ = detector.detectAndDecodeMulti(gray)
    except Exception:
        return []

    if not ok or points is None:
        return []

    elements: List[UIElement] = []
    for text, quad in zip(decoded_texts, points):
        try:
            pts = np.asarray(quad, dtype=float).reshape(-1, 2)
            if pts.size == 0:
                continue
            xs = pts[:, 0]
            ys = pts[:, 1]
            left = int(np.floor(xs.min()))
            top = int(np.floor(ys.min()))
            width = int(np.ceil(xs.max())) - left
            height = int(np.ceil(ys.max())) - top
            if width <= 0 or height <= 0:
                continue
            elements.append(
                UIElement(
                    type="qrcode",
                    bbox=(left, top, width, height),
                    # cv2 gives no real confidence; 0.95 is a fixed heuristic
                    # so QR codes win IoU dedup ties against low-confidence boxes.
                    confidence=0.95,
                    text=text or "",
                )
            )
        except Exception:
            continue

    return elements
