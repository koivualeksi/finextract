"""Embed corpus pages with bge-m3 and upsert into pgvector.

Walks data/companies/<company>-<year>/pages_<lang>.json, embeds each page's
joined-line text with BAAI/bge-m3 (normalized), and UPSERTs into the
`pages` table. Idempotent via the (company, fiscal_year, language, page_no)
unique constraint.

Run:
    python -m finextract.rag.ingest
    python -m finextract.rag.ingest --batch-size 32 --data-root data/companies
"""
from __future__ import annotations

import argparse
import json
import os
import re
import time
from pathlib import Path

import psycopg
from dotenv import load_dotenv
from pgvector.psycopg import register_vector
from sentence_transformers import SentenceTransformer

load_dotenv()

MODEL_NAME = "BAAI/bge-m3"
EMBED_DIM = 1024
LANGS = ("eng", "fin", "swe", "nor")
FOLDER_RE = re.compile(r"^(?P<company>[a-z0-9_]+)-(?P<year>\d{4})$")
DEFAULT_DB_URL = (
    f"postgresql://{os.environ.get('POSTGRES_USER', 'finextract')}"
    f":{os.environ.get('POSTGRES_PASSWORD', 'dev')}"
    f"@{os.environ.get('POSTGRES_HOST', 'localhost')}"
    f":{os.environ.get('POSTGRES_PORT', '5433')}"
    f"/{os.environ.get('POSTGRES_DB', 'finextract')}"
)

UPSERT_SQL = """
INSERT INTO pages (company, fiscal_year, language, page_no, page_text, embedding)
VALUES (%s, %s, %s, %s, %s, %s)
ON CONFLICT (company, fiscal_year, language, page_no) DO UPDATE
SET page_text = EXCLUDED.page_text,
    embedding = EXCLUDED.embedding;
"""


def iter_pages(data_root: Path):
    """Yield (company, year, lang, page_no, text) for every page in the corpus."""
    for folder in sorted(data_root.iterdir()):
        if not folder.is_dir():
            continue
        m = FOLDER_RE.match(folder.name)
        if not m:
            continue
        company, year = m["company"], int(m["year"])
        for lang in LANGS:
            f = folder / f"pages_{lang}.json"
            if not f.exists():
                continue
            data = json.loads(f.read_text(encoding="utf-8"))
            for page in data["pages"]:
                text = "\n".join(page["lines"])
                yield company, year, lang, int(page["page_no"]), text


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--db-url", default=os.environ.get("FINEXTRACT_DB_URL", DEFAULT_DB_URL))
    ap.add_argument("--data-root", type=Path, default=Path("data/companies"))
    ap.add_argument("--batch-size", type=int, default=16)
    args = ap.parse_args()

    rows = list(iter_pages(args.data_root))
    total = len(rows)
    print(f"corpus: {total} pages across {len({(c, y, l) for c, y, l, *_ in rows})} (company, year, lang) tuples")

    print(f"loading model: {MODEL_NAME}")
    model = SentenceTransformer(MODEL_NAME)
    print(f"  max_seq_length={model.max_seq_length}  device={model.device}")

    print(f"connecting: {args.db_url}")
    with psycopg.connect(args.db_url) as conn:
        register_vector(conn)
        with conn.cursor() as cur:
            t0 = time.time()
            done = 0
            for i in range(0, total, args.batch_size):
                batch = rows[i : i + args.batch_size]
                texts = [r[4] for r in batch]
                embs = model.encode(texts, normalize_embeddings=True, show_progress_bar=False)
                params = [
                    (company, year, lang, page_no, text, emb)
                    for (company, year, lang, page_no, text), emb in zip(batch, embs)
                ]
                cur.executemany(UPSERT_SQL, params)
                conn.commit()
                done += len(batch)
                elapsed = time.time() - t0
                rate = done / elapsed if elapsed > 0 else 0
                eta = (total - done) / rate if rate > 0 else 0
                print(f"  {done:>5d}/{total} | {rate:5.1f} pages/s | elapsed {elapsed:6.1f}s | eta {eta:6.1f}s")

    print(f"done: {done} pages upserted in {time.time() - t0:.1f}s")


if __name__ == "__main__":
    main()
