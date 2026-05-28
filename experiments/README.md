# experiments/ — parked methodology

Not part of the operating pipeline. Kept for reference and easy revival; the
operating extraction in `src/finextract` runs a base model and depends on
nothing here.

## DSPy per-model prompt optimization

`compile.py` runs `BootstrapFewShotWithRandomSearch` (teacher = Gemini) on a
12-pair tuning surface to bootstrap few-shot demos for a student model. It
produced the compiled artefacts in `data/cache/dspy_compiled/`. The finding:
demos fixed Mistral's one systematic convention error (`SEKm` → ×1e6, +26
cells) but gave zero lift to DeepSeek/Kimi, whose errors are scattered
judgment calls rather than one wrong rule. Full results in `docs/extraction.md`.

`tune_input.py` builds that tuning surface (`tuning_pages.json`): 10 gold pages
via greedy set-cover + 5 high-cosine noise pages per pair.

### Reviving

1. Rebuild `data/cache/v3_topk.json` (the operating pipeline dropped the cache
   step `tune_input.py` reads from).
2. `python experiments/tune_input.py` → `tuning_pages.json`
3. `python experiments/compile.py --model <slug>` → `data/cache/dspy_compiled/<slug>.json`

Run with the `finextract` package importable (`pip install -e .` or `PYTHONPATH=src`).

## analysis/ — one-off corpus analyses (kept with their tests)

`page_cover.py` — minimum page-cover from validated gold (the theoretical
compression floor; cited as min=2 / max=4 / mean=2.7 in
`docs/retrieval.md`). Tested in `test_page_cover.py` alongside.

`page_stats.py` — page-level density statistics gold vs non-gold (the
motivation for the density-boost features: digit-ratio 3.6x separation,
num-tokens 2x, ccy-flag binary). Cited in `docs/retrieval.md`.

Both are runnable from the repo root and their tests are part of the suite
(`pytest` discovers `experiments/analysis/test_*.py`).
