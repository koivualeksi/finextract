"""Retrieval recall harness for the v3 per-(metric, language) queries.

For each (folder, language) pair and each metric with non-null gold, fetch the
top-N pages from pgvector and check overlap with the agent-validated gold.
Reports hit-rate@K per (language, metric) and min-K-to-cover per pair.

Usage:
    python -m finextract.evaluation.retrieval
    python -m finextract.evaluation.retrieval --top-n 100
"""
from __future__ import annotations

import argparse
import json
import os
import re
import time
from pathlib import Path

import psycopg
from pgvector.psycopg import register_vector
from sentence_transformers import SentenceTransformer

from finextract.rag.queries import PER_METRIC_LANG_QUERIES
from finextract.rag.retrieve import (
    DEFAULT_DB_URL,
    METRICS,
    MODEL_NAME,
    embed_queries,
    top_k,
)

LANGS = ("eng", "fin", "swe", "nor")
KS = (1, 3, 5, 10, 20)
FOLDER_RE = re.compile(r"^(?P<company>[a-z0-9_]+)-(?P<year>\d{4})$")


def iter_pairs(data_root: Path):
    """Yield (company, year, lang, json_small, validated_gold) for every (folder, lang) pair."""
    for folder in sorted(data_root.iterdir()):
        if not folder.is_dir():
            continue
        m = FOLDER_RE.match(folder.name)
        if not m:
            continue
        company, year = m["company"], int(m["year"])
        small_path = folder / "json_small.json"
        if not small_path.exists():
            continue
        small = json.loads(small_path.read_text(encoding="utf-8"))
        for lang in LANGS:
            gold_path = folder / f"pages_with_gold_{lang}_validated.json"
            if not gold_path.exists():
                continue
            gold = json.loads(gold_path.read_text(encoding="utf-8"))
            yield company, year, lang, small, gold


def first_hit_rank(top_pages: list[int], valid: set[int]) -> int | None:
    """1-based rank of first top-page that's in `valid`. None if no hit."""
    for i, p in enumerate(top_pages, 1):
        if p in valid:
            return i
    return None


def fmt_pct(x: float) -> str:
    return f"{x * 100:5.1f}"


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--db-url", default=os.environ.get("FINEXTRACT_DB_URL", DEFAULT_DB_URL))
    ap.add_argument("--data-root", type=Path, default=Path("data/companies"))
    ap.add_argument("--top-n", type=int, default=50,
                    help="page count fetched per query (caps the measurable min-k)")
    args = ap.parse_args()

    pairs = list(iter_pairs(args.data_root))
    print(f"pairs: {len(pairs)}  (one per (folder, language) with validated gold)")

    print(f"loading {MODEL_NAME} ...")
    t0 = time.time()
    model = SentenceTransformer(MODEL_NAME)
    keys = [(lang, m) for lang in LANGS for m in METRICS]
    query_embs = dict(zip(keys, embed_queries(model, [PER_METRIC_LANG_QUERIES[l][m] for l, m in keys])))
    print(f"  {len(keys)} per-(metric, language) queries embedded in {time.time() - t0:.1f}s")

    ranks: dict[tuple[str, int, str], dict[str, int | None]] = {}
    denom: dict[tuple[str, str], int] = {}
    hits: dict[tuple[str, str, int], int] = {}

    print(f"running {len(pairs) * len(METRICS)} top-{args.top_n} queries ...")
    t0 = time.time()
    with psycopg.connect(args.db_url) as conn:
        register_vector(conn)
        with conn.cursor() as cur:
            for company, year, lang, small, gold in pairs:
                pair_ranks: dict[str, int | None] = {}
                for metric in METRICS:
                    if small.get(metric) is None:
                        continue
                    valid = set(gold.get(metric, []))
                    denom[(lang, metric)] = denom.get((lang, metric), 0) + 1
                    if not valid:
                        pair_ranks[metric] = None
                        continue
                    rows = top_k(cur, query_embs[(lang, metric)], company, year, lang, args.top_n)
                    rank = first_hit_rank([p for p, _ in rows], valid)
                    pair_ranks[metric] = rank
                    if rank is not None:
                        for k in KS:
                            if rank <= k:
                                hits[(lang, metric, k)] = hits.get((lang, metric, k), 0) + 1
                ranks[(company, year, lang)] = pair_ranks
    print(f"  done in {time.time() - t0:.1f}s")

    # --- Table 1: hit-rate@k by (lang, metric) ---
    print()
    print(f"Hit-rate@K -- fraction of folders where top-K contains >=1 validated page (top-N={args.top_n})")
    print()
    header = f"{'lang':<5} {'metric':<22} {'n':>3}  " + "  ".join(f"@{k:<3}" for k in KS)
    print(header)
    print("-" * len(header))
    for lang in LANGS:
        any_row = False
        for metric in METRICS:
            n = denom.get((lang, metric), 0)
            if n == 0:
                continue
            any_row = True
            cells = [fmt_pct(hits.get((lang, metric, k), 0) / n) for k in KS]
            print(f"{lang:<5} {metric:<22} {n:>3}  " + "  ".join(cells))
        if any_row:
            print()

    # Aggregated by metric.
    print("Aggregated across languages (per metric):")
    print(f"{'metric':<22} {'n':>3}  " + "  ".join(f"@{k:<3}" for k in KS))
    print("-" * 60)
    for metric in METRICS:
        n = sum(denom.get((l, metric), 0) for l in LANGS)
        if n == 0:
            continue
        cells = [fmt_pct(sum(hits.get((l, metric, k), 0) for l in LANGS) / n) for k in KS]
        print(f"{metric:<22} {n:>3}  " + "  ".join(cells))

    print()
    print("Aggregated across metrics (per language):")
    print(f"{'lang':<5} {'n':>4}  " + "  ".join(f"@{k:<3}" for k in KS))
    print("-" * 50)
    for lang in LANGS:
        n = sum(denom.get((lang, m), 0) for m in METRICS)
        if n == 0:
            continue
        cells = [fmt_pct(sum(hits.get((lang, m, k), 0) for m in METRICS) / n) for k in KS]
        print(f"{lang:<5} {n:>4}  " + "  ".join(cells))

    # --- Table 2: min-k-to-cover per pair ---
    print()
    print(f"Min-K to cover ALL non-null metrics per (folder, language) — measurable up to K={args.top_n}")
    print()
    print(f"{'company':<16} {'year':>4} {'lang':<5} {'metrics':>7} {'min_k':>6}  worst")
    print("-" * 70)
    distribution: list[int] = []
    unreachable_pairs: list[tuple[str, int, str, list[str]]] = []
    for (company, year, lang), pair_ranks in ranks.items():
        unreachable = [m for m, r in pair_ranks.items() if r is None]
        reachable = {m: r for m, r in pair_ranks.items() if r is not None}
        n_metrics = len(pair_ranks)
        if unreachable:
            print(f"{company:<16} {year:>4} {lang:<5} {n_metrics:>7} {'inf':>6}  unreachable: {','.join(unreachable)}")
            unreachable_pairs.append((company, year, lang, unreachable))
            continue
        if not reachable:
            continue
        worst_metric, worst_rank = max(reachable.items(), key=lambda kv: kv[1])
        distribution.append(worst_rank)
        print(f"{company:<16} {year:>4} {lang:<5} {n_metrics:>7} {worst_rank:>6}  {worst_metric}")

    if distribution:
        d = sorted(distribution)
        n = len(d)
        print()
        print(f"min-k distribution over {n} fully-covered pairs: "
              f"min={d[0]}, p25={d[n // 4]}, median={d[n // 2]}, "
              f"p75={d[3 * n // 4]}, max={d[-1]}, mean={sum(d) / n:.1f}")
    if unreachable_pairs:
        print()
        print(f"{len(unreachable_pairs)} pair(s) have >=1 metric unreachable within top-{args.top_n}")


if __name__ == "__main__":
    main()
