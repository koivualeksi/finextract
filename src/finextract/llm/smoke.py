"""Smoke-test the OpenRouter connection across the benchmarked model slate.

Runs one tiny extraction prompt against each model to verify creds, routing,
and basic response shape. Not part of the operating or eval pipelines — a
one-shot "is my setup working?" check.

Usage:
    python -m finextract.llm.smoke
"""
from __future__ import annotations

import dspy

from finextract.llm.client import lm

SLATE = [
    "google/gemini-2.5-flash",
    "qwen/qwen3.6-27b",
    "deepseek/deepseek-v4-flash",
    "moonshotai/kimi-k2.6",
    "mistralai/mistral-small-2603",
]


class _SmokeSig(dspy.Signature):
    """Extract the revenue figure: the literal value as displayed, the scaling
    multiplier word as an integer (1 / 1000 / 1_000_000 / 1_000_000_000), and
    the ISO-4217 currency code. Do not apply the multiplier to the value."""

    text: str = dspy.InputField()
    value: str = dspy.OutputField(desc="literal value as displayed in the text")
    multiplier: int = dspy.OutputField(desc="1, 1000, 1000000, or 1000000000")
    currency: str = dspy.OutputField(desc="ISO-4217 code, e.g. EUR USD SEK NOK")


def _smoke(model: str) -> tuple[str, str]:
    dspy.configure(lm=lm(model))
    try:
        result = dspy.Predict(_SmokeSig)(text="The reported revenue was 91860 thousand EUR.")
        ok = (isinstance(result.value, str)
              and isinstance(result.multiplier, int)
              and isinstance(result.currency, str))
        return ("OK" if ok else "WRONG-TYPE",
                f"value={result.value!r} mult={result.multiplier!r} ccy={result.currency!r}")
    except Exception as e:
        return "ERROR", f"{type(e).__name__}: {e}"


def main() -> None:
    for model in SLATE:
        tag, summary = _smoke(model)
        print(f"  [{tag}] {model}: {summary}")


if __name__ == "__main__":
    main()
