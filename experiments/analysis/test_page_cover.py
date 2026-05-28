from page_cover import min_cover


def test_empty():
    assert min_cover({}) == []


def test_single_metric():
    assert min_cover({"a": [5]}) == [5]


def test_one_page_covers_all():
    assert min_cover({"a": [5], "b": [5], "c": [5]}) == [5]


def test_disjoint_metrics():
    assert sorted(min_cover({"a": [1], "b": [2], "c": [3]})) == [1, 2, 3]


def test_prefers_singleton_cover():
    # Page 3 covers all three metrics; minimum is [3].
    assert min_cover({"a": [1, 3], "b": [1, 3], "c": [2, 3]}) == [3]


def test_two_when_no_singleton():
    # Page 1 covers {a, b}; page 2 covers {c}. Minimum is two pages.
    assert sorted(min_cover({"a": [1], "b": [1], "c": [2]})) == [1, 2]
