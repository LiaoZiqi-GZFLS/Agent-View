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
