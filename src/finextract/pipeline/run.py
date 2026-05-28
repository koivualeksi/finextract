"""End-to-end runner for a user-supplied annual-report PDF.

Walks data/input/<company>-<year>/ (or a single folder named on the CLI),
runs parse -> ingest to pgvector -> 15-page selection -> LLM extraction,
and -- if an xbrl-json gold file is present alongside the PDF -- scores the
predictions against ESEF gold. Each stage skips its work when the cached
output already exists; --force redoes everything.

Usage:
    finextract                       # walk data/input/*
    finextract <company>-<year>      # single folder
    finextract --force               # redo all stages
    finextract --model <slug>        # default: google/gemini-2.5-flash
    python -m finextract.pipeline    # equivalent
"""
from __future__ import annotations

import argparse
import json
import os
from pathlib import Path

import psycopg
from pgvector.psycopg import register_vector
from sentence_transformers import SentenceTransformer

from finextract.evaluation.score import Outcome, score_cell
from finextract.llm.extract import METRIC_NAMES, extract, format_bundle
from finextract.parsing.esef import pick as pick_small
from finextract.parsing.pdf import extract_pages
from finextract.pipeline.language import detect_lang
from finextract.rag.ingest import DEFAULT_DB_URL, FOLDER_RE, MODEL_NAME, UPSERT_SQL
from finextract.rag.queries import PER_METRIC_LANG_QUERIES
from finextract.rag.retrieve import embed_queries
from finextract.rag.select import select_pages

LANGS = ("eng", "fin", "swe", "nor")
EMBED_BATCH = 16


def find_pdf(folder: Path) -> Path:
    pdfs = sorted(folder.glob("*.pdf"))
    if not pdfs:
        raise SystemExit(f"no PDF in {folder}")
    return pdfs[0]


def find_gold_json(folder: Path) -> Path | None:
    reserved = {"predictions.json", "scores.json"}
    cands = [
        p for p in sorted(folder.glob("*.json"))
        if not p.name.startswith("pages_") and p.name not in reserved
    ]
    return cands[0] if cands else None


def ensure_pages(folder: Path, pdf: Path, force: bool) -> tuple[list[dict], str]:
    """Parse PDF + sniff language; skip if pages_<lang>.json already exists."""
    if not force:
        cached = sorted(folder.glob("pages_*.json"))
        if cached:
            lang = cached[0].stem.removeprefix("pages_")
            data = json.loads(cached[0].read_text(encoding="utf-8"))
            print(f"  parse: cached ({cached[0].name}, {data['page_count']} pages)")
            return data["pages"], lang
    pages = extract_pages(pdf)

    # For langdetect first 3 pages are fetched but content is limited to 500 characters
    sample = "\n".join("\n".join(p["lines"]) for p in pages[:3])[:500]
    lang = detect_lang(sample)
    out_path = folder / f"pages_{lang}.json"
    out_path.write_text(
        json.dumps({"page_count": len(pages), "pages": pages}, indent=2) + "\n",
        encoding="utf-8",
    )
    print(f"  parse: {len(pages)} pages, lang={lang} -> {out_path.name}")
    return pages, lang


def ensure_ingested(
    conn, cur, embed_model, company: str, year: int, lang: str,
    pages: list[dict], force: bool,
) -> None:
    """Embed + upsert; skip if pgvector already holds len(pages) rows for the tuple."""
    cur.execute(
        "SELECT COUNT(*) FROM pages WHERE company=%s AND fiscal_year=%s AND language=%s",
        (company, year, lang),
    )
    n_existing = cur.fetchone()[0]
    if n_existing == len(pages) and not force:
        print(f"  ingest: cached ({n_existing} rows in pgvector)")
        return
    print(f"  ingest: embedding {len(pages)} pages...")
    for i in range(0, len(pages), EMBED_BATCH):
        batch = pages[i : i + EMBED_BATCH]
        texts = ["\n".join(p["lines"]) for p in batch]
        embs = embed_model.encode(texts, normalize_embeddings=True, show_progress_bar=False)
        params = [
            (company, year, lang, int(p["page_no"]), t, e)
            for p, t, e in zip(batch, texts, embs)
        ]
        cur.executemany(UPSERT_SQL, params)
        conn.commit()
    print(f"  ingest: {len(pages)} rows upserted")


def score_against_gold(
    predictions: dict, pages_by_no: dict[int, dict], gold_path: Path, year: int,
) -> tuple[dict[str, Outcome], dict[Outcome, int]]:
    json_full = json.loads(gold_path.read_text(encoding="utf-8"))
    gold = pick_small(json_full, year)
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
            line_text = (
                page["lines"][pred.line - 1]
                if page and 1 <= pred.line <= len(page["lines"]) else None
            )
        outcome = score_cell(pred_dict, gold.get(metric), gold_currency, line_text)
        counts[outcome] += 1
        outcomes[metric] = outcome
    return outcomes, counts


def print_score_table(outcomes: dict[str, Outcome], counts: dict[Outcome, int]) -> None:
    print(f"\n  {'metric':<24} {'outcome':<14}")
    print("  " + "-" * 38)
    for metric in METRIC_NAMES:
        print(f"  {metric:<24} {outcomes[metric].name:<14}")
    print("  " + "-" * 38)
    total = sum(counts.values())
    print(
        f"  cell-%: {100 * counts[Outcome.CORRECT] / total:.0f}  "
        f"(correct={counts[Outcome.CORRECT]}, missed={counts[Outcome.MISSED]}, "
        f"wrong={counts[Outcome.WRONG]}, hall={counts[Outcome.HALLUCINATED]})"
    )


def run_folder(
    folder: Path, model_slug: str, force: bool,
    conn, cur, embed_model, query_embs: dict,
) -> None:
    m = FOLDER_RE.match(folder.name)
    if not m:
        raise SystemExit(f"folder {folder.name!r} must match <snake_case>-<YYYY>")
    company, year = m["company"], int(m["year"])

    pdf = find_pdf(folder)
    pages, lang = ensure_pages(folder, pdf, force)
    ensure_ingested(conn, cur, embed_model, company, year, lang, pages, force)

    selected = select_pages(cur, query_embs, pages, list(METRIC_NAMES), company, year, lang)
    print(f"  select: {len(selected)} pages -> {sorted(selected)}")

    pages_by_no = {p["page_no"]: p for p in pages}
    bundle = format_bundle([pages_by_no[n] for n in sorted(selected)])
    print(f"  extract: calling {model_slug}...")
    predictions = extract(model_slug, bundle)

    pred_out = {
        "model": model_slug,
        "selected_pages": sorted(selected),
        "metrics": {m: (f.model_dump() if f else None) for m, f in predictions.items()},
    }
    (folder / "predictions.json").write_text(
        json.dumps(pred_out, indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
    )
    print(f"  extract: wrote predictions.json")

    gold_path = find_gold_json(folder)
    if gold_path is None:
        print("  score: no gold json present, skipping")
        return
    outcomes, counts = score_against_gold(predictions, pages_by_no, gold_path, year)
    print_score_table(outcomes, counts)
    (folder / "scores.json").write_text(
        json.dumps({
            "gold_file": gold_path.name,
            "outcomes": {m: o.name for m, o in outcomes.items()},
            "counts": {o.name: c for o, c in counts.items()},
        }, indent=2) + "\n",
        encoding="utf-8",
    )


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("folder", nargs="?", help="single folder under --input-root; omit to walk all")
    ap.add_argument("--input-root", type=Path, default=Path("data/input"))
    ap.add_argument("--db-url", default=os.environ.get("FINEXTRACT_DB_URL", DEFAULT_DB_URL))
    ap.add_argument("--model", default="google/gemini-2.5-flash")
    ap.add_argument("--force", action="store_true", help="redo all stages, ignore cached outputs")
    args = ap.parse_args()

    if args.folder:
        target = args.input_root / args.folder
        if not target.is_dir():
            raise SystemExit(f"not a folder: {target}")
        folders = [target]
    else:
        if not args.input_root.is_dir():
            raise SystemExit(f"input root does not exist: {args.input_root}")
        folders = sorted(
            p for p in args.input_root.iterdir()
            if p.is_dir() and FOLDER_RE.match(p.name)
        )
        if not folders:
            print(f"no <company>-<year>/ folders under {args.input_root}")
            return

    print(f"loading embedder: {MODEL_NAME}")
    embed_model = SentenceTransformer(MODEL_NAME)
    keys = [(lang, m) for lang in LANGS for m in METRIC_NAMES]
    query_embs = dict(zip(
        keys,
        embed_queries(embed_model, [PER_METRIC_LANG_QUERIES[l][m] for l, m in keys]),
    ))

    print(f"connecting: {args.db_url}")
    with psycopg.connect(args.db_url) as conn:
        register_vector(conn)
        with conn.cursor() as cur:
            for folder in folders:
                print(f"\n=== {folder.name} ===")
                run_folder(folder, args.model, args.force, conn, cur, embed_model, query_embs)


if __name__ == "__main__":
    main()
