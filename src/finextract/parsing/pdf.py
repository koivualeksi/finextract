"""Extract PDFs to per-page line-keyed text.

Usage:
    python -m finextract.parsing.pdf [--year 2024]
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

from pypdf import PdfReader

# Dash variants Nordic/EU annual reports use as the minus sign for negative
# figures. pypdf preserves them verbatim; downstream sign handling and the
# hallucination check expect ASCII '-'. Audited 2026-05-27: en-dash is the
# only unhandled minus on statement lines (ASCII '-' and parens already work);
# U+2212/U+2012 gate no gold cell but are normalised as insurance. Deliberately
# NOT touched: soft-hyphen (U+00AD), non-breaking hyphen (U+2011), no-break
# space (U+00A0) — hyphenation/separator artifacts, not signs — and U+FFFD,
# an ambiguous decode-failure that is decorative (never a minus) in this corpus.
_MINUS_DASHES = str.maketrans({0x2013: "-", 0x2212: "-", 0x2012: "-"})


def normalize_minus(text: str) -> str:
    return text.translate(_MINUS_DASHES)


def extract_pages(pdf_path: Path) -> list[dict]:
    reader = PdfReader(pdf_path)
    return [
        {"page_no": i, "lines": normalize_minus(page.extract_text() or "").split("\n")}
        for i, page in enumerate(reader.pages, start=1)
    ]


def main() -> None:
    parser = argparse.ArgumentParser(description="Extract PDFs to per-page line-keyed JSON.")
    parser.add_argument("--year", type=int, help="Only process folders ending in -<year>. Defaults to all.")
    parser.add_argument("--root", type=Path, default=Path("data/companies"))
    args = parser.parse_args()

    folders = sorted(p for p in args.root.glob("*-*") if p.is_dir())
    for folder in folders:
        if args.year is not None and not folder.name.endswith(f"-{args.year}"):
            continue
        for pdf in sorted(folder.glob("report_*.pdf")):
            lang = pdf.stem.split("_", 1)[1]
            pages = extract_pages(pdf)
            out = {"page_count": len(pages), "pages": pages}
            (folder / f"pages_{lang}.json").write_text(
                json.dumps(out, indent=2) + "\n", encoding="utf-8"
            )
            print(f"  {folder.name}/{pdf.name}: {len(pages)} pages")


if __name__ == "__main__":
    main()
