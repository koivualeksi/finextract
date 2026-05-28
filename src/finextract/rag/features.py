from __future__ import annotations

import re

NUM_RE = re.compile(r"\d+(?:[.,\s]\d+)*")
DIGIT_RE = re.compile(r"\d")

# Currency / scale tokens. Split into two patterns because \b only behaves
# correctly around word-chars: it works for ISO codes and "kr" but fails on
# Unicode symbols (€, $) which are non-word chars themselves.
CCY_WORD_RE = re.compile(
    r"\b(EUR|SEK|NOK|MEUR|MSEK|MNOK|TEUR|TSEK|TNOK|kr)\b",
    re.IGNORECASE,
)
CCY_SYM_RE = re.compile(r"[€$]")


def page_features(lines: list[str]) -> dict:
    text = "\n".join(lines)
    chars = len(text)
    words = len(text.split())
    digits = len(DIGIT_RE.findall(text))
    num_tokens = len(NUM_RE.findall(text))
    ccy = len(CCY_WORD_RE.findall(text)) + len(CCY_SYM_RE.findall(text))
    per_line_numbers = [len(NUM_RE.findall(ln)) for ln in lines]
    lines_with_num = sum(1 for n in per_line_numbers if n > 0)
    max_nums = max(per_line_numbers) if per_line_numbers else 0
    return {
        "chars": chars,
        "words": words,
        "digits": digits,
        "digit_ratio": (digits / chars) if chars else 0.0,
        "num_tokens": num_tokens,
        "nums_per_word": (num_tokens / words) if words else 0.0,
        "lines_with_num": lines_with_num,
        "max_nums_per_line": max_nums,
        "ccy_hits": ccy,
    }


def percentile_rank(values: list[float]) -> list[float]:
    # Fraction of values <= each value, in original order; ties share the upper rank.
    n = len(values)
    if n == 0:
        return []
    sv = sorted(values)
    last_idx: dict[float, int] = {}
    for i, v in enumerate(sv):
        last_idx[v] = i + 1
    return [last_idx[v] / n for v in values]
