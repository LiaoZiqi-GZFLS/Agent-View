from agent_controller.memory.its_retrieval import tokenize


def test_tokenize_mixes_words_and_cjk_bigrams():
    toks = tokenize("打开计算器 calc")
    assert "calc" in toks
    assert "打开" in toks and "开计" in toks and "计算" in toks and "算器" in toks


def test_tokenize_keeps_term_frequency():
    toks = tokenize("计算 计算 计算")
    # 计算 bigram should repeat once per occurrence (frequency preserved)
    assert toks.count("计算") == 3


def test_tokenize_single_cjk_char_kept_as_unigram():
    assert tokenize("好") == ["好"]


def test_tokenize_drops_short_ascii_and_stopwords():
    toks = tokenize("the a 1 open")
    assert "the" not in toks and "a" not in toks and "1" not in toks
    assert "open" in toks


def test_tokenize_non_string_returns_empty():
    assert tokenize(None) == []


from agent_controller.memory.its_retrieval import InformationTheoreticRetrieval


def _fit(docs):
    return InformationTheoreticRetrieval().fit(docs)


def test_score_all_in_unit_interval():
    eng = _fit(["打开计算器算 1+1", "打开浏览器搜天气", "关闭记事本"])
    scores = eng.score_all("打开计算器")
    assert len(scores) == 3
    assert all(0.0 <= s <= 1.0 for s in scores)


def test_identical_text_scores_high():
    eng = _fit(["打开计算器算 99+99", "完全无关的内容文本"])
    scores = eng.score_all("打开计算器算 99+99")
    assert scores[0] > 0.9
    assert scores[0] > scores[1]


def test_disjoint_text_scores_lower_than_overlap():
    eng = _fit(["打开计算器算账", "晴天去公园散步"])
    scores = eng.score_all("打开计算器")
    assert scores[0] > scores[1]


def test_common_term_downweighted():
    # "打开" is everywhere in the corpus → background-suppressed; the
    # discriminative "计算器" should make A outrank B.
    corpus = [
        "打开计算器算 1+1",      # A — shares 计算器 with query
        "打开浏览器搜天气",       # B — shares only 打开
        "打开记事本写字",
        "打开画图工具",
    ]
    eng = _fit(corpus)
    scores = eng.score_all("打开计算器")
    assert scores[0] > scores[1]


def test_score_all_aligns_with_fit_order():
    eng = _fit(["aaa bbb", "ccc ddd", "eee fff"])
    assert len(eng.score_all("aaa")) == 3


def test_empty_corpus_returns_empty():
    eng = InformationTheoreticRetrieval().fit([])
    assert eng.score_all("打开计算器") == []


def test_empty_query_scores_zero():
    # A query with no usable terms must carry zero relevance, so callers'
    # `score > 0` filter trims it (restores "blank task recalls nothing").
    eng = _fit(["打开计算器", "关闭窗口"])
    assert eng.score_all("") == [0.0, 0.0]


def test_stopword_only_query_scores_zero():
    # Only stopwords / sub-min-length tokens → empty token set → all-zero.
    eng = _fit(["打开计算器", "关闭窗口"])
    assert eng.score_all("the a 1") == [0.0, 0.0]


def test_search_returns_sorted_top_k():
    eng = _fit(["打开计算器算账", "晴天去公园散步", "打开计算器加法"])
    top = eng.search("打开计算器", top_k=2)
    assert len(top) == 2
    assert top[0][1] >= top[1][1]


def test_alternative_method_query_likelihood_runs():
    eng = InformationTheoreticRetrieval(scoring_method="query_likelihood").fit(
        ["打开计算器", "关闭窗口"]
    )
    scores = eng.score_all("打开计算器")
    assert len(scores) == 2  # unbounded values, just must compute


def test_query_likelihood_oov_with_zero_mu_does_not_raise():
    # All-empty corpus → mu == 0; an OOV term has zero mass, so a naive
    # math.log would raise. _safe_log floors it to -inf instead.
    eng = InformationTheoreticRetrieval(scoring_method="query_likelihood").fit(
        ["", ""]
    )
    scores = eng.score_all("xyz")
    assert len(scores) == 2 and all(s == float("-inf") for s in scores)
