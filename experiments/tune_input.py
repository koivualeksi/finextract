"""Construct tuning-pair page bundles for v0 prompt iteration.

Per (folder, lang) tuning pair, output a 15-page bundle:
- 10 gold pages via greedy set cover over `pages_with_gold_<lang>_validated.json`
  (max overlap: every non-null metric is guaranteed ≥1 page; continued past
  min-cover until 10 picks or pool exhausted)
- 5 high-cosine non-gold pages from `data/cache/v3_topk.json`, ranked by max
  cosine across metric retrievals, excluding the entire validated-gold union

Matches production noise distribution: high-cosine false positives the
density-boost layer surfaces, NOT uniform random.

PARKED — see experiments/README.md. Builds the tuning surface for the DSPy
compile (experiments/compile.py). Needs data/cache/v3_topk.json, which the
operating pipeline no longer produces — rebuild it first if reviving.

Usage:
    python experiments/tune_input.py
"""
from __future__ import annotations

import json
from collections import defaultdict
from pathlib import Path

TUNING_PAIRS = [
    ("dnb-2024", "eng"),
    ("dnb-2024", "nor"),
    ("holmen-2024", "eng"),
    ("holmen-2024", "swe"),
    ("qt_group-2025", "eng"),
    ("qt_group-2025", "fin"),
    ("tele2-2024", "eng"),
    ("tele2-2024", "swe"),
    ("kongsberg-2024", "nor"),
    ("alma_media-2025", "fin"),
    ("seb-2024", "swe"),
    ("essity-2024", "swe"),
]

N_GOLD = 10
N_NOISE = 5
DATA_ROOT = Path("data/companies")
CACHE_ROOT = Path("data/cache")


def greedy_gold_cover(gold_by_metric: dict[str, list[int]], k: int) -> list[int]:
    """Greedy set cover, continued past min-cover. Score is (newly-covered
    metrics, total metrics touched by the page); lexicographic max wins, with
    smaller page_no as final tie-break (document-order convention)."""
    uncovered = {m for m, pages in gold_by_metric.items() if pages}
    pool = {p for pages in gold_by_metric.values() for p in pages}
    by_metric_set = {m: set(pages) for m, pages in gold_by_metric.items()}
    selected: list[int] = []
    while pool and len(selected) < k:
        def score(p: int) -> tuple[int, int, int]:
            new = sum(1 for m in uncovered if p in by_metric_set[m])
            total = sum(1 for m in by_metric_set if p in by_metric_set[m])
            return (new, total, -p)
        best = max(pool, key=score)
        selected.append(best)
        pool.discard(best)
        uncovered -= {m for m in list(uncovered) if best in by_metric_set[m]}
    return selected


def high_cosine_noise(
    v3_topk_pair: dict[str, list[dict]], exclude: set[int], n: int
) -> list[int]:
    """Top-N pages by max cosine across metric retrievals, minus `exclude`."""
    by_page: dict[int, float] = {}
    for entries in v3_topk_pair.values():
        for entry in entries:
            p = entry["page_no"]
            if p in exclude:
                continue
            c = entry["cosine"]
            if p not in by_page or c > by_page[p]:
                by_page[p] = c
    ranked = sorted(by_page.items(), key=lambda kv: (-kv[1], kv[0]))
    return [p for p, _ in ranked[:n]]


def _index_v3(v3: dict) -> dict[tuple[str, str], dict[str, list[dict]]]:
    out: dict[tuple[str, str], dict[str, list[dict]]] = defaultdict(dict)
    for r in v3["results"]:
        out[(r["folder"], r["lang"])][r["metric"]] = r["topk"]
    return out


def _load_validated(folder: str, lang: str) -> dict[str, list[int]]:
    path = DATA_ROOT / folder / f"pages_with_gold_{lang}_validated.json"
    return json.loads(path.read_text(encoding="utf-8"))


def main() -> None:
    v3 = json.loads((CACHE_ROOT / "v3_topk.json").read_text(encoding="utf-8"))
    v3_idx = _index_v3(v3)

    selections: dict[str, dict[str, list[int]]] = {}
    for folder, lang in TUNING_PAIRS:
        gold_by_metric = _load_validated(folder, lang)
        gold_union = {p for pages in gold_by_metric.values() for p in pages}
        gold_pick = greedy_gold_cover(gold_by_metric, N_GOLD)
        noise_pick = high_cosine_noise(v3_idx[(folder, lang)], gold_union, N_NOISE)
        key = f"{folder}|{lang}"
        selections[key] = {"gold": gold_pick, "noise": noise_pick}
        print(
            f"  {key}: gold={len(gold_pick)}/{len(gold_union)} union, "
            f"noise={len(noise_pick)} (pages {gold_pick} + {noise_pick})"
        )

    out = {
        "config": {
            "n_gold": N_GOLD,
            "n_noise": N_NOISE,
            "tuning_pairs": [list(p) for p in TUNING_PAIRS],
        },
        "selections": selections,
    }
    out_path = CACHE_ROOT / "tuning_pages.json"
    out_path.write_text(json.dumps(out, indent=2) + "\n", encoding="utf-8")
    print(f"\nwrote {out_path}")


if __name__ == "__main__":
    main()
