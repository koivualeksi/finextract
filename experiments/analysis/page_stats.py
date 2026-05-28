"""One-off: page-level stats across the corpus, gold vs non-gold.

Reads:
  data/companies/<folder>/pages_<lang>.json
  data/companies/<folder>/pages_with_gold_<lang>_validated.json

For each page computes:
  chars, words, digits, digit_ratio (digits/chars), number_tokens,
  numbers_per_word, lines_with_number, max_numbers_per_line, currency_hits

Tags page as gold if it appears in the union of any metric's validated pages
for that (folder, lang). Reports percentile distributions overall,
per language, and gold vs non-gold.
"""
from __future__ import annotations

import json
import statistics
from pathlib import Path

from finextract.rag.features import page_features

ROOT = Path("data/companies")  # relative to repo root (where the script is run)
LANG_SUFFIXES = ("eng", "fin", "swe", "nor")


def percentiles(values: list[float], ps: list[int]) -> dict[int, float]:
    if not values:
        return {p: 0.0 for p in ps}
    sv = sorted(values)
    out = {}
    for p in ps:
        idx = min(len(sv) - 1, max(0, round((p / 100) * (len(sv) - 1))))
        out[p] = sv[idx]
    return out


def summarise(name: str, rows: list[dict]) -> None:
    ps = [25, 50, 75, 90, 95, 99]
    print(f"\n=== {name} (n={len(rows)} pages) ===")
    if not rows:
        return
    fields = ["chars", "digits", "digit_ratio", "num_tokens", "nums_per_word",
              "lines_with_num", "max_nums_per_line", "ccy_hits"]
    for f in fields:
        vals = [r[f] for r in rows]
        pc = percentiles(vals, ps)
        is_ratio = f in ("digit_ratio", "nums_per_word")
        fmt = (lambda x: f"{x:.3f}") if is_ratio else (lambda x: f"{int(x)}")
        mean = statistics.mean(vals)
        mean_s = f"{mean:.3f}" if is_ratio else f"{int(mean)}"
        print(f"  {f:18s} mean={mean_s:>7s} "
              f"p25={fmt(pc[25]):>7s} p50={fmt(pc[50]):>7s} "
              f"p75={fmt(pc[75]):>7s} p90={fmt(pc[90]):>7s} "
              f"p95={fmt(pc[95]):>7s} p99={fmt(pc[99]):>7s}")


def main() -> None:
    all_rows: list[dict] = []

    for folder in sorted(ROOT.iterdir()):
        if not folder.is_dir():
            continue
        for suffix in LANG_SUFFIXES:
            pf = folder / f"pages_{suffix}.json"
            if not pf.exists():
                continue
            pages = json.loads(pf.read_text(encoding="utf-8"))["pages"]

            gold_pages: set[int] = set()
            gf = folder / f"pages_with_gold_{suffix}_validated.json"
            if gf.exists():
                gold_data = json.loads(gf.read_text(encoding="utf-8"))
                for metric_pages in gold_data.values():
                    for p in metric_pages:
                        gold_pages.add(int(p))

            for page in pages:
                feat = page_features(page["lines"])
                feat["folder"] = folder.name
                feat["lang"] = suffix
                feat["page_no"] = page["page_no"]
                feat["is_gold"] = page["page_no"] in gold_pages
                all_rows.append(feat)

    summarise("OVERALL", all_rows)
    summarise("GOLD pages", [r for r in all_rows if r["is_gold"]])
    summarise("NON-GOLD pages", [r for r in all_rows if not r["is_gold"]])

    print("\n=== per-language gold vs non-gold (key metrics) ===")
    for lang in LANG_SUFFIXES:
        for tag, sel in (("gold", True), ("non-gold", False)):
            rows = [r for r in all_rows if r["lang"] == lang and r["is_gold"] == sel]
            if not rows:
                continue
            d = percentiles([r["digit_ratio"] for r in rows], [50, 95])
            n = percentiles([r["num_tokens"] for r in rows], [50, 95])
            print(f"  lang={lang:3s} {tag:8s} n={len(rows):4d}  "
                  f"digit_ratio p50={d[50]:.3f} p95={d[95]:.3f}  "
                  f"num_tokens p50={int(n[50]):4d} p95={int(n[95]):4d}")

    # How many gold pages would various pre-filter thresholds drop?
    print("\n=== pre-filter feasibility (loss on gold pages) ===")
    gold_rows = [r for r in all_rows if r["is_gold"]]
    print(f"  total gold pages: {len(gold_rows)}")
    for thresh in (1, 2, 3, 5, 10, 20):
        lost = sum(1 for r in gold_rows if r["num_tokens"] < thresh)
        print(f"    drop pages with num_tokens < {thresh:>3d}: lose {lost} gold pages "
              f"({100*lost/len(gold_rows):.2f}%)")
    for thresh in (0.005, 0.01, 0.02, 0.03, 0.05):
        lost = sum(1 for r in gold_rows if r["digit_ratio"] < thresh)
        print(f"    drop pages with digit_ratio < {thresh:.3f}: lose {lost} gold pages "
              f"({100*lost/len(gold_rows):.2f}%)")


if __name__ == "__main__":
    main()
