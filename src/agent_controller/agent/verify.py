"""Post-action verification helpers.

Compares a before/after screenshot pair and produces a short human-readable
clause that gets appended to a tool's return string, so the LLM can judge
whether an action took effect (error-recovery Level 3).
"""
from typing import Optional

from PIL import Image

from agent_controller.perception.compare import images_differ


def describe_change(
    before: Optional[Image.Image], after: Optional[Image.Image]
) -> str:
    """Return a clause describing whether the screen changed.

    Either image being None (e.g. a screenshot failure) yields a
    "could not verify" clause rather than raising — verification is
    best-effort and must never mask the fact that the action ran.
    """
    if before is None or after is None:
        return "could not verify (screenshot failed)"
    try:
        if images_differ(before, after):
            return "screen changed (action took effect)"
        return "screen unchanged (action may not have taken effect)"
    except Exception:  # noqa: BLE001 - verification is best-effort
        return "could not verify (comparison failed)"
