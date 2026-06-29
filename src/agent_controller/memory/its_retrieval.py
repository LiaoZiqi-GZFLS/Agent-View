"""Information-theoretic retrieval scorer for memory recall.

Zero-dependency port of a Dirichlet-smoothed language-model IR engine
(Zhai & Lafferty 2001) with CJK char-bigram tokenization. The default
`source_mi` score is bounded to [0, 1] and is the Jensen-Shannon divergence
between the query and document term distributions, mapped to a similarity:

    relevance(Q, D) = 1 - JSD(P_Q, P_D) / ln 2

modelling query/document as a binary information source (JSD is the mutual
information between that source indicator and the term). A true pointwise
`mutual_information` score is also selectable. No vectors, no embeddings, no
API calls — pure word-frequency + character-distribution stats.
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


_LN2 = math.log(2)


def _safe_log(p: float) -> float:
    """Natural log that floors a non-positive probability to -inf instead of
    raising. Reachable only by the non-default debug scorers when ``mu == 0``
    leaves an OOV term with zero mass."""
    return math.log(p) if p > 0 else float("-inf")


class InformationTheoreticRetrieval:
    """Corpus-based scorer. Call ``fit(documents)`` once, then ``score_all``.

    ``scoring_method`` selects the per-(query, doc) score:
      - ``source_mi`` (default): bounded [0,1] = 1 - JSD(P_Q, P_D)/ln2.
      - ``query_likelihood`` / ``kl_divergence`` / ``mutual_information``:
        unbounded ranking scores (for debugging/experimentation only).
    """

    _VALID = frozenset(
        {"source_mi", "query_likelihood", "kl_divergence", "mutual_information"}
    )

    def __init__(
        self,
        scoring_method: str = "source_mi",
        mu: Optional[float] = None,
        min_token_length: int = 2,
        remove_stopwords: bool = True,
    ):
        if scoring_method not in self._VALID:
            scoring_method = "source_mi"
        self.scoring_method = scoring_method
        self.mu = mu
        self.min_token_length = min_token_length
        self.remove_stopwords = remove_stopwords
        self._doc_tf: List[Counter] = []
        self._doc_len: List[int] = []
        self._collection_tf: Counter = Counter()
        self._collection_len: int = 0
        self._vocab_size: int = 0
        self._mu: float = 0.0

    def _tok(self, text: str) -> List[str]:
        return tokenize(text, self.min_token_length, self.remove_stopwords)

    def fit(self, documents: List[str]) -> "InformationTheoreticRetrieval":
        self._doc_tf = [Counter(self._tok(d)) for d in documents]
        self._doc_len = [sum(tf.values()) for tf in self._doc_tf]
        self._collection_tf = Counter()
        for tf in self._doc_tf:
            self._collection_tf.update(tf)
        self._collection_len = sum(self._collection_tf.values())
        self._vocab_size = len(self._collection_tf)
        if self.mu is None:
            n = len(self._doc_len)
            self._mu = (sum(self._doc_len) / n) if n else 0.0
        else:
            self._mu = float(self.mu)
        return self

    def _p_collection(self, w: str) -> float:
        denom = self._collection_len + self._vocab_size
        if denom <= 0:
            return 0.0
        return (self._collection_tf.get(w, 0) + 1) / denom

    def _p_doc(self, w: str, idx: int) -> float:
        tf = self._doc_tf[idx].get(w, 0)
        denom = self._doc_len[idx] + self._mu
        if denom <= 0:
            return self._p_collection(w)
        return (tf + self._mu * self._p_collection(w)) / denom

    def _score_source_mi(self, q_tf: Counter, idx: int) -> float:
        vocab = set(q_tf) | set(self._doc_tf[idx])
        if not vocab:
            return 0.0
        qlen = sum(q_tf.values())
        v = len(vocab)
        pq_raw: Dict[str, float] = {}
        pd_raw: Dict[str, float] = {}
        for w in vocab:
            pq_raw[w] = (q_tf.get(w, 0) + 1) / (qlen + v)  # Laplace
            pd_raw[w] = self._p_doc(w, idx)                # Dirichlet
        zq = sum(pq_raw.values())
        zd = sum(pd_raw.values())
        if zq <= 0 or zd <= 0:
            return 0.0
        jsd = 0.0
        for w in vocab:
            pq = pq_raw[w] / zq
            pd = pd_raw[w] / zd
            m = 0.5 * (pq + pd)
            if pq > 0:
                jsd += 0.5 * pq * math.log(pq / m)
            if pd > 0:
                jsd += 0.5 * pd * math.log(pd / m)
        rel = 1.0 - jsd / _LN2
        return max(0.0, min(1.0, rel))

    def _score_query_likelihood(self, q_tf: Counter, idx: int) -> float:
        return sum(c * _safe_log(self._p_doc(w, idx)) for w, c in q_tf.items())

    def _score_kl_divergence(self, q_tf: Counter, idx: int) -> float:
        qlen = sum(q_tf.values()) or 1
        return sum(
            (c / qlen) * _safe_log(self._p_doc(w, idx)) for w, c in q_tf.items()
        )

    def _score_mutual_information(self, q_tf: Counter, idx: int) -> float:
        qlen = sum(q_tf.values()) or 1
        total = 0.0
        for w, c in q_tf.items():
            pwc = self._p_collection(w)
            if pwc > 0:
                total += (c / qlen) * _safe_log(self._p_doc(w, idx) / pwc)
        return total

    def _score_one(self, q_tf: Counter, idx: int) -> float:
        if self.scoring_method == "query_likelihood":
            return self._score_query_likelihood(q_tf, idx)
        if self.scoring_method == "kl_divergence":
            return self._score_kl_divergence(q_tf, idx)
        if self.scoring_method == "mutual_information":
            return self._score_mutual_information(q_tf, idx)
        return self._score_source_mi(q_tf, idx)

    def score_all(self, query: str) -> List[float]:
        if not self._doc_tf:
            return []
        q_tf = Counter(self._tok(query))
        # A query with no usable terms (blank task, or only stopwords/short
        # tokens) carries zero relevance signal. Returning all-zeros keeps the
        # "blank task recalls nothing" semantics callers rely on via their
        # ``score > 0`` filter; without this guard an empty query degenerates
        # to ~uniform and scores ~1.0 against every document.
        if not q_tf:
            return [0.0] * len(self._doc_tf)
        return [self._score_one(q_tf, i) for i in range(len(self._doc_tf))]

    def search(self, query: str, top_k: int) -> List[Tuple[int, float]]:
        scored = list(enumerate(self.score_all(query)))
        scored.sort(key=lambda x: x[1], reverse=True)
        return scored[:top_k]
