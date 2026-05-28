"""Locate gold values across pages — retrieval-recall ground truth.

For each (doc, metric) with non-null gold, list the pages where the value
appears in any plausible display form (raw, thousands, millions, billions),
within the same tolerance the scorer uses.
"""
from __future__ import annotations

import argparse
import json
import re
from pathlib import Path

from finextract.evaluation.score import normalize_value

# First alt: Nordic space-thousands ("22 759", "1 234 567,89"). Second alt:
# plain digit runs ("327,100", "(23,200)", "327.1"). Tried left-to-right.
_TOKEN_RE = re.compile(
    r"[\(\-]?\d{1,3}(?:[  ]\d{3})+(?:[,.]\d+)?\)?"
    r"|[\(\-]?\d[\d,.]*\d?\)?"
)

_MULTIPLIERS = (1, 1_000, 1_000_000, 1_000_000_000)

_FIXED_KEYS = frozenset({"company", "fiscal_year", "currency"})


def _value_present(gold: float, line: str, tolerance: float = 0.005) -> bool:
    # Absolute-value matching: sign rendering is unreliable (pypdf often emits
    # U+FFFD for Unicode minus / en-dash). For retrieval recall, what matters
    # is that the magnitude appears at the right scale; the LLM extraction
    # stage handles sign from surrounding context.
    gold_abs = abs(gold)
    tol = gold_abs * tolerance
    for match in _TOKEN_RE.finditer(line):
        parsed = normalize_value(match.group())
        if parsed is None:
            continue
        for mult in _MULTIPLIERS:
            if abs(abs(parsed) * mult - gold_abs) <= tol:
                return True
    return False


def find_gold_pages(json_small: dict, pages_data: dict) -> dict[str, list[int]]:
    metric_keys = [
        k for k in json_small if k not in _FIXED_KEYS and json_small[k] is not None
    ]
    result: dict[str, list[int]] = {k: [] for k in metric_keys}
    for page in pages_data["pages"]:
        page_no = page["page_no"]
        for metric in metric_keys:
            gold = json_small[metric]
            for line in page["lines"]:
                if _value_present(gold, line):
                    result[metric].append(page_no)
                    break
    return result


def main() -> None:
    parser = argparse.ArgumentParser(description="Locate gold values across PDF pages.")
    parser.add_argument("--year", type=int)
    parser.add_argument("--root", type=Path, default=Path("data/companies"))
    args = parser.parse_args()

    folders = sorted(p for p in args.root.glob("*-*") if p.is_dir())
    coverage: dict[tuple[str, str], list[bool]] = {}
    for folder in folders:
        if args.year is not None and not folder.name.endswith(f"-{args.year}"):
            continue
        json_small_path = folder / "json_small.json"
        if not json_small_path.exists():
            continue
        json_small = json.loads(json_small_path.read_text(encoding="utf-8"))
        for pages_file in sorted(folder.glob("pages_*.json")):
            lang = pages_file.stem.split("_", 1)[1]
            if lang.startswith("with_gold_"):
                continue
            pages_data = json.loads(pages_file.read_text(encoding="utf-8"))
            gold_pages = find_gold_pages(json_small, pages_data)
            out = folder / f"pages_with_gold_{lang}.json"
            out.write_text(json.dumps(gold_pages, indent=2) + "\n", encoding="utf-8")
            for metric, pages in gold_pages.items():
                coverage.setdefault((lang, metric), []).append(bool(pages))
            print(f"  {folder.name}/{lang}: {sum(bool(p) for p in gold_pages.values())}/{len(gold_pages)} metrics located")

    print("\nCoverage by language × metric (found/total):")
    for (lang, metric), hits in sorted(coverage.items()):
        print(f"  {lang:>4} {metric:<22} {sum(hits):>2}/{len(hits)}")


if __name__ == "__main__":
    main()
