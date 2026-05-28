from finextract.evaluation.score import (
    Outcome,
    normalize_value,
    score_cell,
    value_on_line,
)


def cell(value=None, multiplier=None, currency=None):
    return {"value": value, "multiplier": multiplier, "currency": currency, "line": None, "page": None}


class TestNormalizeValue:
    def test_us_thousand_separator(self):
        assert normalize_value("327,100,000") == 327100000

    def test_european_thousand_separator(self):
        assert normalize_value("327.100.000") == 327100000

    def test_space_thousand_separator(self):
        assert normalize_value("327 100 000") == 327100000

    def test_us_decimal(self):
        assert normalize_value("1,234.56") == 1234.56

    def test_european_decimal(self):
        assert normalize_value("1.234,56") == 1234.56

    def test_nordic_short_decimal(self):
        assert normalize_value("327,1") == 327.1

    def test_period_short_decimal(self):
        assert normalize_value("0.66") == 0.66

    def test_paren_negative(self):
        assert normalize_value("(23,200)") == -23200

    def test_sign_negative(self):
        assert normalize_value("-23,200") == -23200

    def test_irregular_grouping_collapses_spaces(self):
        # All whitespace stripped unconditionally
        assert normalize_value("1230 1234 3123") == 123012343123


class TestValueOnLine:
    def test_exact_match(self):
        assert value_on_line("91,860", "Net sales 91,860 99,337") is True

    def test_no_match(self):
        assert value_on_line("999", "Net sales 91,860 99,337") is False

    def test_separator_stripped_literal_matches_spaced_line(self):
        # Mistral-style: returns '54878' (no space) for line containing '54 878'
        assert value_on_line("54878", "Profit before tax 54 878 51 845") is True

    def test_minus_literal_matches_paren_line(self):
        # DeepSeek-style: returns '-156 444' for line containing '(156 444)'
        assert value_on_line("-156 444", "Cash flow operating (156 444) (148 220)") is True

    def test_paren_literal_matches_minus_line(self):
        # Symmetric: literal '(156,444)' matches a line that uses '-156,444'
        assert value_on_line("(156,444)", "Cash flow operating -156,444") is True

    def test_comma_literal_matches_space_line(self):
        # DeepSeek/Mistral-style: returns '54,878' for line containing '54 878'
        assert value_on_line("54,878", "Profit before tax 54 878 51 845") is True

    def test_minus_comma_literal_matches_paren_space_line(self):
        # DeepSeek-style: returns '-156,444' for line containing '(156 444)'
        assert value_on_line("-156,444", "Cash flow operating (156 444) (148 220)") is True


class TestScoreCell:
    def test_null_pred_null_gold_correct(self):
        assert score_cell(cell(), None, None, None) == Outcome.CORRECT

    def test_null_pred_with_gold_missed(self):
        assert score_cell(cell(), 327100000, "EUR", None) == Outcome.MISSED

    def test_pred_value_with_null_gold_wrong(self):
        # null-gold policy: banks/insurers' revenue
        assert score_cell(
            cell(value="86,537", multiplier=1_000_000, currency="NOK"),
            None, "NOK", "Total income 86,537",
        ) == Outcome.WRONG

    def test_value_not_on_line_hallucinated(self):
        assert score_cell(
            cell(value="999", multiplier=1, currency="EUR"),
            327100000, "EUR", "Revenue 327,100",
        ) == Outcome.HALLUCINATED

    def test_no_line_text_hallucinated(self):
        assert score_cell(
            cell(value="327,100", multiplier=1000, currency="EUR"),
            327100000, "EUR", None,
        ) == Outcome.HALLUCINATED

    def test_currency_mismatch_wrong(self):
        assert score_cell(
            cell(value="327,100", multiplier=1000, currency="USD"),
            327100000, "EUR", "Revenue 327,100",
        ) == Outcome.WRONG

    def test_pred_currency_null_does_not_penalise(self):
        assert score_cell(
            cell(value="327,100", multiplier=1000, currency=None),
            327100000, "EUR", "Revenue 327,100",
        ) == Outcome.CORRECT

    def test_correct_with_thousand_multiplier(self):
        assert score_cell(
            cell(value="91,860", multiplier=1000, currency="EUR"),
            91860000, "EUR", "Net sales 91,860 99,337",
        ) == Outcome.CORRECT

    def test_correct_raw_value(self):
        assert score_cell(
            cell(value="327,100,000", multiplier=1, currency="EUR"),
            327100000, "EUR", "Revenue 327,100,000",
        ) == Outcome.CORRECT

    def test_null_multiplier_defaults_to_1(self):
        assert score_cell(
            cell(value="327,100,000", multiplier=None, currency="EUR"),
            327100000, "EUR", "Revenue 327,100,000",
        ) == Outcome.CORRECT

    def test_wrong_value_on_line_but_mismatched(self):
        # LLM grabbed a different (existing) column from the same row
        assert score_cell(
            cell(value="312,700", multiplier=1000, currency="EUR"),
            327100000, "EUR", "Net sales 327,100   312,700",
        ) == Outcome.WRONG

    def test_wrong_multiplier_is_wrong(self):
        # Value on line, currency matches, multiplier misread → 1000x off
        assert score_cell(
            cell(value="91,860", multiplier=1, currency="EUR"),
            91860000, "EUR", "Net sales 91,860",
        ) == Outcome.WRONG

    def test_negative_paren_value_correct(self):
        assert score_cell(
            cell(value="(23.2)", multiplier=1_000_000, currency="EUR"),
            -23200000, "EUR", "Cash flow investing (23.2)",
        ) == Outcome.CORRECT
