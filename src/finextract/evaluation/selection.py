"""Unified-cover evaluation of the page selection, and selections-artifact builder.

Runs the locked two-stage selection over the corpus, scores unified-cov (every
non-null metric must have an agent-validated gold page in the selected set),
and optionally writes the per-pair selections JSON that llm.extract consumes.

Usage:
    python -m finextract.evaluation.selection
    python -m finextract.evaluation.selection --out data/cache/unified_selections.json
"""
from __future__ import annotations

import argparse
import json
import os
from pathlib import Path

import psycopg
from pgvector.psycopg import register_vector
from sentence_transformers import SentenceTransformer

from finextract.evaluation.retrieval import iter_pairs
from finextract.rag.queries import PER_METRIC_LANG_QUERIES
from finextract.rag.retrieve import DEFAULT_DB_URL, METRICS, MODEL_NAME, embed_queries
from finextract.rag.select import (
    ALPHA, CAP, K_BUDGET, K_POOL, LAM, TAU, WC, WD, WN, select_pages,
)

LANGS = ("eng", "fin", "swe", "nor")


def evaluate_selections(
    selections: dict[tuple[str, str], list[int]],
    gold_by_pair: dict[tuple[str, str], dict[str, list[int]]],
    small_by_pair: dict[tuple[str, str], dict],
) -> dict:
    """unified-cov: a pair is covered iff every non-null metric has >=1
    agent-validated gold page in the selected set."""
    n_pairs = 0
    n_covered = 0
    sizes: list[int] = []
    misses: list[tuple[str, str, list[str]]] = []
    for (folder, lang), pages in selections.items():
        small = small_by_pair.get((folder, lang)) or {}
        gold = gold_by_pair.get((folder, lang)) or {}
        non_null = [m for m in METRICS if small.get(m) is not None]
        if not non_null:
            continue
        n_pairs += 1
        sel_set = set(pages)
        missing: list[str] = []
        for m in non_null:
            valid = set(gold.get(m, []))
            if not valid:
                missing.append(f"{m}(no_gold)")
                continue
            if not (sel_set & valid):
                missing.append(m)
        sizes.append(len(pages))
        if not missing:
            n_covered += 1
        else:
            misses.append((folder, lang, missing))
    return {
        "n_pairs": n_pairs,
        "n_covered": n_covered,
        "sizes": sizes,
        "misses": misses,
    }


def fmt_sizes(sizes: list[int]) -> str:
    if not sizes:
        return "n/a"
    sv = sorted(sizes)
    n = len(sv)
    return (f"min={sv[0]:>2} p25={sv[n // 4]:>2} med={sv[n // 2]:>2} "
            f"p75={sv[3 * n // 4]:>2} max={sv[-1]:>2} mean={sum(sv) / n:4.1f}")


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--db-url", default=os.environ.get("FINEXTRACT_DB_URL", DEFAULT_DB_URL))
    ap.add_argument("--data-root", type=Path, default=Path("data/companies"))
    ap.add_argument("--out", default=None,
                    help="write selections JSON (consumed by llm.extract --source unified)")
    args = ap.parse_args()

    pairs = list(iter_pairs(args.data_root))
    print(f"loading {MODEL_NAME} ...")
    model = SentenceTransformer(MODEL_NAME)
    keys = [(lang, m) for lang in LANGS for m in METRICS]
    query_embs = dict(zip(keys, embed_queries(model, [PER_METRIC_LANG_QUERIES[l][m] for l, m in keys])))

    selections: dict[tuple[str, str], list[int]] = {}
    small_by_pair: dict[tuple[str, str], dict] = {}
    gold_by_pair: dict[tuple[str, str], dict] = {}
    with psycopg.connect(args.db_url) as conn:
        register_vector(conn)
        with conn.cursor() as cur:
            for company, year, lang, small, gold in pairs:
                folder = f"{company}-{year}"
                small_by_pair[(folder, lang)] = small
                gold_by_pair[(folder, lang)] = gold
                pages = json.loads(
                    (args.data_root / folder / f"pages_{lang}.json").read_text(encoding="utf-8")
                )["pages"]
                non_null = [m for m in METRICS if small.get(m) is not None]
                selections[(folder, lang)] = select_pages(
                    cur, query_embs, pages, non_null, company, year, lang
                )

    res = evaluate_selections(selections, gold_by_pair, small_by_pair)
    print(f"unified-cov: {res['n_covered']}/{res['n_pairs']}")
    print(f"selected-set size:  {fmt_sizes(res['sizes'])}")
    if res["misses"]:
        print(f"\nfailing pairs ({len(res['misses'])}):")
        for folder, lang, m in res["misses"]:
            print(f"  {folder:<22} {lang:<4} {','.join(m)}")
    if args.out:
        out_path = Path(args.out)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        out_path.write_text(json.dumps({
            "config": {"k_pool": K_POOL, "k_budget": K_BUDGET, "tau_rank": TAU,
                       "alpha": ALPHA, "cap": CAP, "lam": LAM, "w_d": WD, "w_n": WN, "w_c": WC},
            "selections": {f"{f}|{l}": s for (f, l), s in selections.items()},
        }, indent=2), encoding="utf-8")
        print(f"\nwrote {out_path}")


if __name__ == "__main__":
    main()
