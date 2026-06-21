"""Post-action verification helpers.

Compares a before/after screenshot pair and produces a short human-readable
clause that gets appended to a tool's return string, so the LLM can judge
whether an action took effect (error-recovery Level 3).
"""
from typing import Optional

from PIL import Image

from agent_controller.perception.compare import images_differ


def classify_change(
    before: Optional[Image.Image], after: Optional[Image.Image]
) -> str:
    """Classify a before/after pair as 'changed' / 'unchanged' / 'unverified'.

    Best-effort: a missing image or a comparison error yields 'unverified'
    rather than raising. This is the machine-readable counterpart to
    ``describe_change`` and is what gets recorded as a step's outcome.
    """
    if before is None or after is None:
        return "unverified"
    try:
        return "changed" if images_differ(before, after) else "unchanged"
    except Exception:  # noqa: BLE001 - verification is best-effort
        return "unverified"


_CLAUSE = {
    "changed": "screen changed (action took effect)",
    "unchanged": "screen unchanged (action may not have taken effect)",
    "unverified": "could not verify (screenshot failed)",
}


def describe_change(
    before: Optional[Image.Image], after: Optional[Image.Image]
) -> str:
    """Return a clause describing whether the screen changed.

    Either image being None (e.g. a screenshot failure) yields a
    "could not verify" clause rather than raising — verification is
    best-effort and must never mask the fact that the action ran.
    """
    return _CLAUSE[classify_change(before, after)]
