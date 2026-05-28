from __future__ import annotations

from typing import Optional

import dspy
from pydantic import BaseModel

from finextract.llm.client import lm
from finextract.parsing.esef import METRICS

METRIC_NAMES = list(METRICS.keys())


class MetricFact(BaseModel):
    value: str
    multiplier: int
    currency: str
    page: int
    line: int


class PageBundleExtract(dspy.Signature):
    """Extract the 10 IFRS metrics from the page bundle.

    For each metric: value is the literal as displayed (digits + thousand-
    separators only, no multiplier applied; e.g. "91,860"). multiplier is the
    table's stated unit scaling (1 for raw / 1000 for "EUR thousand" /
    1000000 for millions / 1000000000 for billions). currency is the ISO-4217
    code. page is the page where the value appears. line is the 1-indexed
    line within that page.

    Pick the consolidated-group current-period value (not parent-only,
    not prior-year comparative). Do not compute values from other values —
    extract what is literally on the page. Return null for metrics not
    present in the bundle.

    Financial institutions (banks, insurers) — return null for revenue AND
    operating_profit. These IFRS concepts (ifrs-full:Revenue,
    ifrs-full:ProfitLossFromOperatingActivities) do not apply to banks or
    insurers; their income statements use 'net interest income', 'fee and
    commission income', 'total income', or similar under different IFRS
    tags. Identify a financial institution by income-statement structure
    (interest / fee income lines, no sales / cost-of-sales)."""

    bundle_text: str = dspy.InputField(
        desc="line-numbered text from selected pages of an annual report, "
             "with === Page N === headers separating each page"
    )
    # Optional[...] not `X | None`: DSPy's load_state rejects PEP 604 unions
    # when reconstructing the signature, which would break compiled programs.
    revenue: Optional[MetricFact] = dspy.OutputField(
        desc="net sales / turnover (consolidated income statement). Null for banks/insurers."
    )
    operating_profit: Optional[MetricFact] = dspy.OutputField(
        desc="operating profit / EBIT (consolidated income statement). Null for banks/insurers."
    )
    profit_before_tax: Optional[MetricFact] = dspy.OutputField(
        desc="profit/loss before tax (consolidated income statement)"
    )
    profit_for_period: Optional[MetricFact] = dspy.OutputField(
        desc="profit/loss for the period (consolidated income statement)"
    )
    total_assets: Optional[MetricFact] = dspy.OutputField(
        desc="total assets (consolidated balance sheet)"
    )
    total_equity: Optional[MetricFact] = dspy.OutputField(
        desc="total equity (consolidated balance sheet)"
    )
    cash_and_equivalents: Optional[MetricFact] = dspy.OutputField(
        desc="cash and cash equivalents (balance sheet)"
    )
    cash_flow_operating: Optional[MetricFact] = dspy.OutputField(
        desc="net cash from/used in operating activities"
    )
    cash_flow_investing: Optional[MetricFact] = dspy.OutputField(
        desc="net cash from/used in investing activities"
    )
    cash_flow_financing: Optional[MetricFact] = dspy.OutputField(
        desc="net cash from/used in financing activities"
    )


def format_bundle(pages: list[dict]) -> str:
    """Render selected pages as one line-numbered bundle: each page a
    `=== Page N ===` block, each line prefixed with its 1-indexed `[i]`."""
    sections = []
    for page in pages:
        body = "\n".join(f"[{i + 1}] {line}" for i, line in enumerate(page["lines"]))
        sections.append(f"=== Page {page['page_no']} ===\n{body}")
    return "\n\n".join(sections)


def extract(model: str, bundle_text: str) -> dict[str, MetricFact | None]:
    """One LLM call over the bundle: all 10 metrics as MetricFact | None."""
    dspy.configure(lm=lm(model))
    result = dspy.Predict(PageBundleExtract)(bundle_text=bundle_text)
    return {m: getattr(result, m) for m in METRIC_NAMES}
