"""OpenCV preprocessing helpers for the perception pipeline.

Pure functions over PIL Images. Any caller that needs best-effort behavior
can fall back to identity on exception.
"""

from typing import Tuple

from PIL import Image


def cap_to_height(image: Image.Image, max_height: int) -> Tuple[Image.Image, float]:
    """Uniform-resize an image so its height is at most ``max_height``.

    If ``max_height`` is non-positive or the image is already short enough,
    returns ``(image, 1.0)`` unchanged. Otherwise scales by
    ``s = max_height / H0`` using INTER_AREA and returns ``(resized, inv)``
    where ``inv = 1/s = H0 / max_height`` is the factor that maps bboxes back
    to the original physical pixel space.
    """
    if max_height <= 0 or image.height <= max_height:
        return image, 1.0

    import cv2
    import numpy as np

    s = max_height / image.height
    new_w = max(1, int(round(image.width * s)))
    new_h = max_height
    arr = np.array(image)
    resized = cv2.resize(arr, (new_w, new_h), interpolation=cv2.INTER_AREA)
    return Image.fromarray(resized), float(1.0 / s)


def denoise_light(image: Image.Image) -> Image.Image:
    """Light, edge-preserving denoise for the detector branch.

    Input/output are 3-channel RGB, dimensions unchanged. Uses a small
    median blur to remove screen speckle without destroying the edges the
    OpenCV detector depends on.
    """
    import cv2
    import numpy as np

    arr = np.array(image)
    out = cv2.medianBlur(arr, 3)
    return Image.fromarray(out)


def preprocess_for_ocr(image: Image.Image, binarize: bool) -> Image.Image:
    """OCR branch preprocessing.

    Always converts RGB to grayscale and applies a light Gaussian blur to
    suppress screen noise. If ``binarize`` is true, also applies adaptive
    threshold + invert and an opening morph to remove fine specks.

    Returns a 3-channel image so the downstream OCR engines (which expect
    RGB/BGR arrays) receive the channel count they need without branching
    their internals.
    """
    import cv2
    import numpy as np

    arr = np.array(image)
    gray = cv2.cvtColor(arr, cv2.COLOR_RGB2GRAY)
    blurred = cv2.GaussianBlur(gray, (3, 3), 0)

    if binarize:
        binary = cv2.adaptiveThreshold(
            blurred,
            255,
            cv2.ADAPTIVE_THRESH_GAUSSIAN_C,
            cv2.THRESH_BINARY_INV,
            11,
            2,
        )
        kernel = np.ones((2, 2), dtype=np.uint8)
        cleaned = cv2.morphologyEx(binary, cv2.MORPH_OPEN, kernel)
    else:
        cleaned = blurred

    # Replicate to 3 channels so the rest of the pipeline stays RGB-compatible.
    three = cv2.cvtColor(cleaned, cv2.COLOR_GRAY2RGB)
    return Image.fromarray(three)


def scale_bbox(bbox: Tuple[int, int, int, int], factor: float) -> Tuple[int, int, int, int]:
    """Scale a ``(left, top, width, height)`` box by ``factor``.

    Rounds each component to the nearest integer. A factor of 1.0 is a
    no-op, so callers can always call it without branching.
    """
    l, t, w, h = bbox
    return (
        int(round(l * factor)),
        int(round(t * factor)),
        int(round(w * factor)),
        int(round(h * factor)),
    )
