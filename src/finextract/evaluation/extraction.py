"""Single-model extraction accuracy over the page bundles.

Reads the unified page selections, runs one LLM call per (folder, lang) via
llm.extract, and scores each cell CORRECT/MISSED/WRONG/HALLUCINATED against the
ESEF gold. Reports cell-% and doc-% with the three error modes, plus per-metric
and per-language breakdowns. One model, one run — the multi-model benchmark and
its run-to-run variance are documented in docs/, not re-run here.

Usage:
    python -m finextract.evaluation.extraction
    python -m finextract.evaluation.extraction --model deepseek/deepseek-v4-flash
"""
from __future__ import annotations

import argparse
import json
from collections import defaultdict
from pathlib import Path

from finextract.evaluation.score import Outcome, score_cell
from finextract.llm.extract import METRIC_NAMES, extract, format_bundle

LANGS = ("eng", "fin", "swe", "nor")


def load_bundle(folder: str, lang: str, selections: dict, data_root: Path):
    chosen = sorted(selections[f"{folder}|{lang}"])
    pages_data = json.loads((data_root / folder / f"pages_{lang}.json").read_text(encoding="utf-8"))
    pages_by_no = {p["page_no"]: p for p in pages_data["pages"]}
    return format_bundle([pages_by_no[n] for n in chosen]), pages_by_no


def score_predictions(folder, predictions, pages_by_no, data_root):
    """Per-cell outcome vs ESEF gold. Returns (counts, {metric: Outcome})."""
    gold = json.loads((data_root / folder / "json_small.json").read_text(encoding="utf-8"))
    gold_currency = gold.get("currency")
    counts = {o: 0 for o in Outcome}
    outcomes: dict[str, Outcome] = {}
    for metric in METRIC_NAMES:
        pred = predictions.get(metric)
        if pred is None:
            pred_dict = None
            line_text = None
        else:
            pred_dict = {"value": pred.value, "multiplier": pred.multiplier, "currency": pred.currency}
            page = pages_by_no.get(pred.page)
            line_text = (page["lines"][pred.line - 1]
                         if page and 1 <= pred.line <= len(page["lines"]) else None)
        outcome = score_cell(pred_dict, gold.get(metric), gold_currency, line_text)
        counts[outcome] += 1
        outcomes[metric] = outcome
    return counts, outcomes


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--model", default="google/gemini-2.5-flash")
    ap.add_argument("--data-root", type=Path, default=Path("data/companies"))
    ap.add_argument("--selections", type=Path,
                    default=Path("data/cache/unified_selections.json"))
    args = ap.parse_args()

    selections = json.loads(args.selections.read_text(encoding="utf-8"))["selections"]
    pairs = sorted(tuple(k.split("|", 1)) for k in selections)

    print(f"model={args.model}  pairs={len(pairs)}\n")
    print(f"  {'pair':<22} {'OK':>5} {'miss':>5} {'wrong':>6} {'hall':>5}")
    print("  " + "-" * 46)

    totals = {o: 0 for o in Outcome}
    n_perfect = 0
    per_metric: dict[str, list[int]] = defaultdict(lambda: [0, 0])  # metric -> [correct, total]
    per_lang: dict[str, list[int]] = defaultdict(lambda: [0, 0])    # lang -> [correct, total]

    for folder, lang in pairs:
        bundle, pages_by_no = load_bundle(folder, lang, selections, args.data_root)
        counts, outcomes = score_predictions(
            folder, extract(args.model, bundle), pages_by_no, args.data_root
        )
        for o in Outcome:
            totals[o] += counts[o]
        if counts[Outcome.CORRECT] == len(METRIC_NAMES):
            n_perfect += 1
        for metric, outcome in outcomes.items():
            per_metric[metric][1] += 1
            per_lang[lang][1] += 1
            if outcome == Outcome.CORRECT:
                per_metric[metric][0] += 1
                per_lang[lang][0] += 1
        print(f"  {folder + '|' + lang:<22} {counts[Outcome.CORRECT]:>5} "
              f"{counts[Outcome.MISSED]:>5} {counts[Outcome.WRONG]:>6} "
              f"{counts[Outcome.HALLUCINATED]:>5}")

    n = sum(totals.values())
    print(f"\n  cell-%: {100 * totals[Outcome.CORRECT] / n:.1f}  "
          f"doc-%: {100 * n_perfect / len(pairs):.1f}  "
          f"(miss={totals[Outcome.MISSED]}, wrong={totals[Outcome.WRONG]}, "
          f"hall={totals[Outcome.HALLUCINATED]})")

    print("\n  per metric:")
    for metric in METRIC_NAMES:
        c, t = per_metric[metric]
        print(f"    {metric:<24} {100 * c / t:5.1f}%  ({c}/{t})")
    print("\n  per language:")
    for lang in LANGS:
        c, t = per_lang[lang]
        if t:
            print(f"    {lang:<6} {100 * c / t:5.1f}%  ({c}/{t})")


if __name__ == "__main__":
    main()
