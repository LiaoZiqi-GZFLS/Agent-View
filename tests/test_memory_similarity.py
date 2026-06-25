from agent_controller.memory.similarity import task_similarity


def test_identical_tasks_have_similarity_one():
    assert task_similarity("打开计算器", "打开计算器") == 1.0


def test_partial_overlap_has_intermediate_similarity():
    score = task_similarity("打开计算器", "打开计算机")
    assert 0.0 < score < 1.0


def test_no_overlap_returns_zero():
    assert task_similarity("abc", "xyz") == 0.0


def test_empty_string_returns_zero():
    assert task_similarity("", "打开计算器") == 0.0


def test_single_character_returns_zero():
    assert task_similarity("a", "打开计算器") == 0.0
    assert task_similarity("打开计算器", "a") == 0.0


def test_none_input_returns_zero():
    assert task_similarity(None, "打开计算器") == 0.0
    assert task_similarity("打开计算器", None) == 0.0


def test_non_string_input_returns_zero():
    assert task_similarity(123, "打开计算器") == 0.0
    assert task_similarity("打开计算器", ["打开"]) == 0.0


def test_one_character_difference_still_high():
    # Actual bigram-Jaccard for this pair is ~0.636, so 0.6 is a safe threshold.
    score = task_similarity("打开计算器，计算1加1", "打开计算器，计算2加1")
    assert score > 0.6


from agent_controller.memory.similarity import tag_overlap_score


def test_tag_overlap_score():
    assert tag_overlap_score(["a", "b"], ["b", "c"]) == 1 / 3
    assert tag_overlap_score(["a"], ["b"]) == 0.0
    assert tag_overlap_score([], ["a"]) == 0.0
    assert tag_overlap_score(["a", "a"], ["a"]) == 1.0
