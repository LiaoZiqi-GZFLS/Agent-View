import numpy as np
from PIL import Image


def images_differ(
    before: Image.Image, after: Image.Image, threshold: float = 0.02
) -> bool:
    """Return True if more than ``threshold`` fraction of pixels changed.

    Used to verify an action took effect (pre/post screenshot comparison).
    Images of different sizes are resized to ``before``'s size before diffing.
    A pixel counts as changed if any RGB channel differs by more than 16.
    """
    if after.size != before.size:
        after = after.resize(before.size)

    a = np.asarray(before.convert("RGB"), dtype=np.int16)
    b = np.asarray(after.convert("RGB"), dtype=np.int16)

    per_pixel_max_diff = np.abs(a - b).max(axis=2)
    changed = np.count_nonzero(per_pixel_max_diff > 16)
    fraction = changed / per_pixel_max_diff.size
    return bool(fraction > threshold)
