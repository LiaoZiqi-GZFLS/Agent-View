"""Information-theoretic retrieval scorer for memory recall.

Zero-dependency port of a Dirichlet-smoothed language-model IR engine
(Zhai & Lafferty 2001) with CJK char-bigram tokenization. The default
`source_mi` score is bounded to [0, 1]:

    relevance(Q, D) = 1 - JSD(P_Q, P_D) / ln 2

modelling query/document as a binary information source. No vectors, no
embeddings, no API calls — pure word-frequency + character-distribution stats.
"""
import math
import re
from collections import Counter
from typing import Dict, List, Optional, Tuple

_STOPWORDS = frozenset({
    "the", "a", "an", "and", "or", "but", "is", "are", "was", "were", "be",
    "to", "of", "in", "on", "at", "for", "with", "by", "from", "as", "it",
    "this", "that",
})

_WORD_RE = re.compile(r"[a-z0-9]+")
_CJK_RUN_RE = re.compile(r"[一-鿿]+")


def tokenize(
    text: str, min_token_length: int = 2, remove_stopwords: bool = True
) -> List[str]:
    """Tokenize into ASCII words (frequency-preserving) + CJK char bigrams.

    Returns a list (repeats kept) so callers get term frequency via Counter.
    Non-string input returns []. CJK runs yield overlapping 2-char bigrams; a
    length-1 run is kept as a unigram so single characters are not lost.
    """
    if not isinstance(text, str):
        return []
    low = text.lower()
    words = _WORD_RE.findall(low)
    if remove_stopwords:
        words = [w for w in words if w not in _STOPWORDS]
    tokens = [w for w in words if len(w) >= min_token_length]
    for run in _CJK_RUN_RE.findall(low):
        if len(run) == 1:
            tokens.append(run)
        else:
            tokens.extend(run[i : i + 2] for i in range(len(run) - 1))
    return tokens
