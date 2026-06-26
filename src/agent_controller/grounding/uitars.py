"""UI-TARS grounding helpers: prompt builder + coordinate parser.

Pure functions, no model dependency, so they unit-test without any inference.
UI-TARS variants emit coordinates in different spaces (normalized [0,1000],
normalized [0,1], or absolute pixels); ``parse_uitars_coords`` maps any of them
to absolute physical pixels, with a defensive auto-detect that guards against a
served model whose space differs from the configured one.
"""
from __future__ import annotations

import json
import re
from typing import Optional, Tuple

# Matches signed integers and decimals; the first two are taken as (x, y).
_NUM_RE = re.compile(r"-?\d+(?:\.\d+)?")


def build_uitars_prompt(target: str) -> str:
    """Instruction asking UI-TARS to output the center coordinate of ``target``."""
    return (
        "You are a GUI visual grounding model. Locate the single UI element "
        "described below in the screenshot and output ONLY the click coordinate "
        "of its center.\n"
        f"Target: {target}\n"
        "Answer with the coordinate as (x,y) and nothing else."
    )


def _extract_pair(raw: str) -> Optional[Tuple[float, float]]:
    """First (x, y) numeric pair from a UI-TARS reply, tolerant of formats."""
    if not raw:
        return None
    # JSON object {"x": .., "y": ..}
    try:
        data = json.loads(raw.strip())
        if isinstance(data, dict) and "x" in data and "y" in data:
            return float(data["x"]), float(data["y"])
    except Exception:  # noqa: BLE001 - not JSON; fall through to regex
        pass
    # First two numbers anywhere — covers (x,y), click(start_box='(x,y)'),
    # <|box_start|>(x,y)<|box_end|>, "x y", etc. Accepted risk: a verbose reply
    # with incidental leading numbers could mis-parse, but build_uitars_prompt
    # constrains UI-TARS to emit only the coordinate, and the grounding router's
    # confidence gate + fallback cover a stray misparse (best-effort layer).
    nums = _NUM_RE.findall(raw)
    if len(nums) >= 2:
        return float(nums[0]), float(nums[1])
    return None


def parse_uitars_coords(
    raw: str, image_size: Tuple[int, int], coord_space: str = "normalized_1000"
) -> Optional[Tuple[int, int]]:
    """Parse ``raw`` into absolute physical-pixel ``(x, y)``, or None.

    ``image_size`` is ``(W, H)`` of the screenshot sent to the model.
    """
    pair = _extract_pair(raw)
    if pair is None:
        return None
    x, y = pair
    w, h = image_size

    space = coord_space
    # Defensive auto-detect only when the caller expected normalized_1000. The
    # OR/AND asymmetry is intentional: any value > 1000 cannot be [0,1000]-
    # normalized, so a single out-of-range axis flips the whole pair to absolute;
    # whereas only *both* axes <= 1.0 signals [0,1] normalization (a legit
    # coordinate like (1, 500) keeps normalized_1000 because y=500 > 1.0).
    if space == "normalized_1000":
        if x > 1000 or y > 1000:
            space = "absolute"
        elif x <= 1.0 and y <= 1.0:
            space = "normalized_1"

    if space == "normalized_1000":
        return round(x / 1000 * w), round(y / 1000 * h)
    if space == "normalized_1":
        return round(x * w), round(y * h)
    # absolute (or anything unrecognized) → treat as pixels.
    return round(x), round(y)
