from finextract.evaluation.gold_pages import _value_present, find_gold_pages


def test_raw_value():
    assert _value_present(327100000, "Revenue 327,100,000 EUR")


def test_thousands_form():
    assert _value_present(327100000, "Revenue 327,100")


def test_millions_form():
    assert _value_present(327100000, "Revenue 327.1")


def test_nordic_millions():
    assert _value_present(327100000, "Liikevaihto 327,1")


def test_billions_form():
    assert _value_present(327100000000, "Revenue 327.1")


def test_negative_parens():
    assert _value_present(-23200000, "Investing activities (23,200)")


def test_negative_minus():
    assert _value_present(-23200000, "Investing activities -23,200")


def test_within_tolerance():
    assert _value_present(327100000, "Revenue 327.0")


def test_outside_tolerance():
    assert not _value_present(327100000, "Revenue 320.1")


def test_no_match():
    assert not _value_present(327100000, "The report covers 2024 results")


def test_zero_gold_exact_match():
    assert _value_present(0, "Cash and equivalents 0")


def test_zero_gold_no_match():
    assert not _value_present(0, "Revenue 327,100")


def test_adjacent_numbers():
    # The value to find should be picked out even when adjacent to another number
    assert _value_present(327100000, "Revenue 328,000 327,100")


def test_nordic_space_thousands():
    # "22 759" in MSEK → 22,759,000,000
    assert _value_present(22759000000, "Net sales 22 759 SEKm 22 795")


def test_nordic_space_thousands_with_decimal():
    assert _value_present(1234567890, "Total 1 234 567,89 millions")


def test_nordic_space_does_not_merge_unrelated_pair():
    # "22 759" should match as one token; the trailing "22 795" should match
    # as a separate token. Neither should swallow the other.
    assert _value_present(22795000000, "22 759 22 795")


def test_mojibake_minus_sign():
    # pypdf often renders Unicode minus (U+2212) as the U+FFFD replacement
    # char; we should still locate the value (sign-handling is downstream).
    assert _value_present(-22336000000, "Cash flow from financing �22,336 �11,551")


def test_negative_gold_positive_value_at_same_scale():
    # Absolute matching: a positive on-page number at the same scale as a
    # negative gold counts as the value being findable.
    assert _value_present(-22336000000, "Loss 22,336 MSEK")


def test_find_gold_pages_null_excluded():
    json_small = {
        "company": "test", "fiscal_year": 2024, "currency": "EUR",
        "revenue": 327100000, "operating_profit": None, "total_assets": 521600000,
    }
    pages_data = {
        "page_count": 3,
        "pages": [
            {"page_no": 1, "lines": ["ANNUAL REPORT 2024"]},
            {"page_no": 2, "lines": ["Revenue 327.1", "Operating profit 78.0"]},
            {"page_no": 3, "lines": ["Total assets 521.6"]},
        ],
    }
    result = find_gold_pages(json_small, pages_data)
    assert "operating_profit" not in result
    assert result["revenue"] == [2]
    assert result["total_assets"] == [3]


def test_find_gold_pages_multi_page():
    json_small = {
        "company": "test", "fiscal_year": 2024, "currency": "EUR",
        "revenue": 327100000,
    }
    pages_data = {
        "page_count": 3,
        "pages": [
            {"page_no": 1, "lines": ["Revenue 327.1"]},
            {"page_no": 2, "lines": ["Five-year summary: 327,100"]},
            {"page_no": 3, "lines": ["No relevant numbers here"]},
        ],
    }
    result = find_gold_pages(json_small, pages_data)
    assert result["revenue"] == [1, 2]
