"""Per-(doc, metric) error-mode classification."""
from __future__ import annotations

import re
from enum import Enum

_PAREN_NUM = re.compile(r"\(([\d ,. ]+)\)")


class Outcome(str, Enum):
    CORRECT = "correct"
    MISSED = "missed"
    WRONG = "wrong"
    HALLUCINATED = "hallucinated"


def normalize_value(s: str) -> float | int | None:
    """Parse a number string into a number, Nordic/US separator aware.

    Used to convert the LLM's literal value string into a comparable number
    against the gold json_small value.
    """
    s = s.strip()
    negative = False
    if s.startswith("(") and s.endswith(")"):
        negative, s = True, s[1:-1]
    if s.startswith("-"):
        negative, s = True, s[1:]
    body = re.sub(r"[^\d.,]", "", s)
    if not body:
        return None

    has_dot = "." in body
    has_comma = "," in body
    if has_dot and has_comma:
        if body.find(".") < body.find(","):
            body = body.replace(".", "").replace(",", ".")
        else:
            body = body.replace(",", "")
    elif has_dot or has_comma:
        sep = "." if has_dot else ","
        groups = body.split(sep)
        if all(len(g) == 3 for g in groups[1:]):
            body = body.replace(sep, "")
        elif sep == ",":
            body = body.replace(",", ".")

    try:
        value = float(body) if "." in body else int(body)
    except ValueError:
        return None
    return -value if negative else value


def _canonical_digits(s: str) -> str:
    """Reduce to a digits-and-minus canonical form: parens-negatives become
    minus-prefixed, then every non-digit-non-minus character is stripped.
    Handles ',' / '.' / ' ' / ' ' separator variance uniformly."""
    s = _PAREN_NUM.sub(lambda m: "-" + m.group(1), s)
    return "".join(c for c in s if c.isdigit() or c == "-")


def value_on_line(literal: str, line_text: str) -> bool:
    """Hallucination check: the literal's digits (with sign) must appear on
    the cited line. Tolerant of whitespace, thousand-separator-character
    differences (',' vs '.' vs ' '), and parens-vs-minus negative conventions.
    The check is "is this value really on the page?", not "did the LLM mimic
    the exact format?" — different models normalise format differently and
    that is value-preserving, not a hallucination."""
    canon_literal = _canonical_digits(literal)
    if not canon_literal.lstrip("-"):
        return False
    return canon_literal in _canonical_digits(line_text)


def score_cell(
    pred: dict | None,
    gold: int | float | None,
    gold_currency: str | None,
    line_text: str | None,
    tolerance: float = 0.005,
) -> Outcome:
    pred_value = pred.get("value") if pred else None
    if pred_value is None:
        return Outcome.CORRECT if gold is None else Outcome.MISSED
    if gold is None:
        return Outcome.WRONG

    pred_currency = pred.get("currency") if pred else None
    if pred_currency is not None and gold_currency is not None and pred_currency != gold_currency:
        return Outcome.WRONG

    if line_text is None or not value_on_line(pred_value, line_text):
        return Outcome.HALLUCINATED

    parsed = normalize_value(pred_value)
    if parsed is None:
        return Outcome.WRONG

    multiplier = pred.get("multiplier") or 1
    normalised = parsed * multiplier
    if gold == 0:
        return Outcome.CORRECT if normalised == 0 else Outcome.WRONG
    if abs(normalised - gold) <= abs(gold) * tolerance:
        return Outcome.CORRECT
    return Outcome.WRONG
