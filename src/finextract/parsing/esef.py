"""Pick the 10 IFRS metrics from xBRL-JSON ESEF filings into json_small.json.

Usage:
    python -m finextract.parsing.esef [--year 2024]
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

METRICS: dict[str, str] = {
    "revenue": "ifrs-full:Revenue",
    "operating_profit": "ifrs-full:ProfitLossFromOperatingActivities",
    "profit_before_tax": "ifrs-full:ProfitLossBeforeTax",
    "profit_for_period": "ifrs-full:ProfitLoss",
    "total_assets": "ifrs-full:Assets",
    "total_equity": "ifrs-full:Equity",
    "cash_and_equivalents": "ifrs-full:CashAndCashEquivalents",
    "cash_flow_operating": "ifrs-full:CashFlowsFromUsedInOperatingActivities",
    "cash_flow_investing": "ifrs-full:CashFlowsFromUsedInInvestingActivities",
    "cash_flow_financing": "ifrs-full:CashFlowsFromUsedInFinancingActivities",
}

_CORE_DIMS = frozenset({"concept", "entity", "period", "unit"})


def _matches_year(period: str, year: int) -> bool:
    # Duration income/cash-flow facts: `<year>-01-01T.../<year+1>-01-01T...`
    # Instant balance-sheet facts use exclusive-end: `<year+1>-01-01T...`
    start_marker = f"{year}-01-01T"
    end_marker = f"{year + 1}-01-01T"
    if "/" in period:
        start, end = period.split("/", 1)
        return start.startswith(start_marker) and end.startswith(end_marker)
    return period.startswith(end_marker)


def pick(json_full: dict, year: int) -> dict:
    concept_to_key = {v: k for k, v in METRICS.items()}
    metrics: dict[str, float | int | None] = {k: None for k in METRICS}
    currency: str | None = None
    for fact in json_full.get("facts", {}).values():
        dims = fact.get("dimensions", {})
        if set(dims) != _CORE_DIMS:
            continue
        concept = dims.get("concept")
        if concept not in concept_to_key:
            continue
        if not _matches_year(dims.get("period", ""), year):
            continue
        value = float(fact["value"])
        metrics[concept_to_key[concept]] = int(value) if value == int(value) else value
        unit = dims.get("unit", "")
        if unit.startswith("iso4217:"):
            currency = unit.removeprefix("iso4217:")
    return {"currency": currency, **metrics}


def _process(folder: Path) -> dict:
    ticker, _, year_str = folder.name.rpartition("-")
    year = int(year_str)
    full = json.loads((folder / "json_full.json").read_text(encoding="utf-8"))
    return {"company": ticker, "fiscal_year": year, **pick(full, year)}


def main() -> None:
    parser = argparse.ArgumentParser(description="Pick 10 IFRS metrics into json_small.json per filing.")
    parser.add_argument("--year", type=int, help="Only process folders ending in -<year>. Defaults to all.")
    parser.add_argument("--root", type=Path, default=Path("data/companies"))
    args = parser.parse_args()

    folders = sorted(p for p in args.root.glob("*-*") if p.is_dir())
    for folder in folders:
        if args.year is not None and not folder.name.endswith(f"-{args.year}"):
            continue
        if not (folder / "json_full.json").exists():
            continue
        small = _process(folder)
        (folder / "json_small.json").write_text(json.dumps(small, indent=2) + "\n", encoding="utf-8")
        tagged = sum(1 for k in METRICS if small.get(k) is not None)
        print(f"  {folder.name}: {tagged}/10 metrics tagged, currency={small.get('currency')}")


if __name__ == "__main__":
    main()
