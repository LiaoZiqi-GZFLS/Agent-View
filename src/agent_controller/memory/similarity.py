"""Semantic similarity for task recall.

Zero-dependency character bigram + Jaccard. Works for Chinese without
segmentation and stays fully offline.
"""
from typing import List


def _bigrams(text: str) -> set:
    """Return the set of overlapping 2-character tokens."""
    return {text[i : i + 2] for i in range(len(text) - 1)}


def task_similarity(a: str, b: str) -> float:
    """Jaccard similarity between the character bigram sets of ``a`` and ``b``.

    Returns ``0.0`` when either input is ``None``, not a string, or cannot form
    any bigram (empty or single character).
    """
    if not isinstance(a, str) or not isinstance(b, str):
        return 0.0
    grams_a = _bigrams(a)
    grams_b = _bigrams(b)
    if not grams_a or not grams_b:
        return 0.0
    intersection = len(grams_a & grams_b)
    union = len(grams_a | grams_b)
    return intersection / union


def tag_overlap_score(a: List[str], b: List[str]) -> float:
    """Jaccard overlap between two tag sets."""
    if not a or not b:
        return 0.0
    set_a = set(a)
    set_b = set(b)
    intersection = len(set_a & set_b)
    union = len(set_a | set_b)
    return intersection / union if union else 0.0
