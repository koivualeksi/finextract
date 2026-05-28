"""Minimum-page-cover analysis over pages_with_gold_<lang>.json.

For each (folder, lang), find the smallest set of pages such that every
metric has at least one of its candidate pages in the chosen set. Gives
a hard lower bound on top-k retrieval needed to reach 100% recall.

Exact via BFS over a metric-coverage bitmask — tractable since ≤10 metrics.
"""
from __future__ import annotations

import argparse
import json
from collections import deque
from pathlib import Path


def min_cover(gold_pages: dict[str, list[int]]) -> list[int]:
    metrics = sorted(gold_pages)
    if not metrics:
        return []
    target = (1 << len(metrics)) - 1

    page_mask: dict[int, int] = {}
    for i, m in enumerate(metrics):
        for page in gold_pages[m]:
            page_mask[page] = page_mask.get(page, 0) | (1 << i)

    parent: dict[int, tuple[int, int]] = {0: (-1, -1)}
    queue = deque([0])
    while queue:
        state = queue.popleft()
        if state == target:
            pages: list[int] = []
            while state != 0:
                prev, page = parent[state]
                pages.append(page)
                state = prev
            return sorted(pages)
        for page, mask in page_mask.items():
            new_state = state | mask
            if new_state == state or new_state in parent:
                continue
            parent[new_state] = (state, page)
            queue.append(new_state)
    return []  # unreachable: some metric has no candidate pages


def main() -> None:
    parser = argparse.ArgumentParser(description="Compute minimum page-cover per (folder, lang).")
    parser.add_argument("--year", type=int)
    parser.add_argument("--root", type=Path, default=Path("data/companies"))
    parser.add_argument(
        "--source", default="pages_with_gold",
        help="Filename prefix to load (e.g. pages_with_gold or pages_with_gold_validated)",
    )
    args = parser.parse_args()

    folders = sorted(p for p in args.root.glob("*-*") if p.is_dir())
    print(f"Minimum page-cover (source: {args.source}_<lang>.json)\n")
    print(f"  {'folder':<24} {'lang':<4} {'metrics':>7} {'cover':>6}  pages")
    print(f"  {'-'*24} {'-'*4} {'-'*7} {'-'*6}  {'-'*30}")
    cover_sizes: list[int] = []
    for folder in folders:
        if args.year is not None and not folder.name.endswith(f"-{args.year}"):
            continue
        for gp_file in sorted(folder.glob(f"{args.source}_*.json")):
            lang = gp_file.stem.removeprefix(f"{args.source}_")
            gp = json.loads(gp_file.read_text(encoding="utf-8"))
            pages = min_cover(gp)
            cover_sizes.append(len(pages))
            print(f"  {folder.name:<24} {lang:<4} {len(gp):>7} {len(pages):>6}  {pages}")

    if cover_sizes:
        print(f"\n  cover-size distribution: min={min(cover_sizes)} "
              f"max={max(cover_sizes)} mean={sum(cover_sizes)/len(cover_sizes):.1f}")


if __name__ == "__main__":
    main()
