"""Within-doc top-k pgvector lookup over the v3 per-(metric, language) queries.

Usage:
    python -m finextract.rag.retrieve --company <company> --year <year> --lang eng --metric revenue --k 10
"""
from __future__ import annotations

import argparse
import os
from typing import Sequence

import numpy as np
import psycopg
from dotenv import load_dotenv
from pgvector.psycopg import register_vector
from sentence_transformers import SentenceTransformer

from finextract.rag.queries import PER_METRIC_LANG_QUERIES

load_dotenv()

MODEL_NAME = "BAAI/bge-m3"
DEFAULT_DB_URL = (
    f"postgresql://{os.environ.get('POSTGRES_USER', 'finextract')}"
    f":{os.environ.get('POSTGRES_PASSWORD', 'dev')}"
    f"@{os.environ.get('POSTGRES_HOST', 'localhost')}"
    f":{os.environ.get('POSTGRES_PORT', '5433')}"
    f"/{os.environ.get('POSTGRES_DB', 'finextract')}"
)

METRICS = list(PER_METRIC_LANG_QUERIES["eng"])

TOPK_SQL = """
SELECT page_no, 1 - (embedding <=> %s) AS similarity
FROM pages
WHERE company = %s AND fiscal_year = %s AND language = %s
ORDER BY embedding <=> %s
LIMIT %s;
"""


def embed_queries(model: SentenceTransformer, queries: Sequence[str]) -> np.ndarray:
    return model.encode(list(queries), normalize_embeddings=True, show_progress_bar=False)


def top_k(
    cur: psycopg.Cursor,
    query_emb: np.ndarray,
    company: str,
    fiscal_year: int,
    language: str,
    k: int,
) -> list[tuple[int, float]]:
    cur.execute(TOPK_SQL, (query_emb, company, fiscal_year, language, query_emb, k))
    return [(int(row[0]), float(row[1])) for row in cur.fetchall()]


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--db-url", default=os.environ.get("FINEXTRACT_DB_URL", DEFAULT_DB_URL))
    ap.add_argument("--company", required=True)
    ap.add_argument("--year", type=int, required=True)
    ap.add_argument("--lang", required=True, choices=["eng", "fin", "swe", "nor"])
    ap.add_argument("--metric", required=True, choices=METRICS)
    ap.add_argument("--k", type=int, default=10)
    args = ap.parse_args()

    query = PER_METRIC_LANG_QUERIES[args.lang][args.metric]
    print(f"query: {query!r}")
    print(f"loading {MODEL_NAME} ...")
    model = SentenceTransformer(MODEL_NAME)
    emb = embed_queries(model, [query])[0]

    with psycopg.connect(args.db_url) as conn:
        register_vector(conn)
        with conn.cursor() as cur:
            rows = top_k(cur, emb, args.company, args.year, args.lang, args.k)

    for rank, (page_no, sim) in enumerate(rows, 1):
        print(f"  {rank:2d}. page {page_no:>4d}  cos={sim:.4f}")


if __name__ == "__main__":
    main()
