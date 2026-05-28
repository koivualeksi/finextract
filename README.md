# finextract

RAG-grounded IFRS metric extraction from EU annual-report PDFs. Per-document retrieval + a cheap commodity LLM delivers flagship-class accuracy at ~120–280× lower cost.

- **4-doc held-out set** (out-of-distribution issuers, one per language) · Gemini **95.0 %** / DeepSeek **97.5 %** · **40/40 cells reachable by retrieval** - every miss was an LLM issue, not a retrieval failure
- **30-pair dev set** (tuned-on-eval, 3 runs, provider-pinned) · Gemini 2.5 Flash **99.3 %** / DeepSeek v4 Flash **98.3 %** cell-accuracy · 0 hallucinations - every miss was an LLM issue, not a retrieval failure
- **Page selection at 100 % unified coverage at K=15** — 15 pages per doc replace 200+, reducing LLM cost by ~85 % vs naive per-metric extraction
- **$0.003 / doc** with DeepSeek + RAG vs **~$0.94 / doc** with Opus 4.7 on full PDF (modeled)

## Cost-vs-accuracy frontier

### Measured

Real OpenRouter spend × 3 dev-set runs averaged per doc. Accuracy is dev-set cell-%.

| Provider | Model | Strategy | Accuracy (dev cell-%) | $ / doc |
|---|---|---|---:|---:|
| Google | gemini-2.5-flash | + RAG (15-pg bundle) | **99.3 %** | **$0.008** |
| DeepSeek | deepseek-v4-flash | + RAG (15-pg bundle) | **98.3 %** | **$0.003** |

### Modeled upper bounds

Real measured token counts (22.7 k input avg for the 15-page bundle; 185.8 k for full PDF; 440 output) × current official API list prices (May 2026). **No accuracy run** — flagship credit was reserved for the dev sweeps. Accuracy is *granted* a charitable 100 % ceiling, which is a true upper bound: a real full-doc run would likely score below 100 % because distractor tables (segments, parent-only, prior-year columns) bleed into the input that focused RAG filters out.

| Provider | Model | Strategy | $ / doc |
|---|---|---|---:|
| Anthropic | claude-opus-4.7 | + RAG (15-pg bundle) | ~$0.13 |
| Anthropic | claude-opus-4.7 | full PDF | ~$0.94 |
| OpenAI | gpt-5.5 | + RAG (15-pg bundle) | ~$0.13 |
| OpenAI | gpt-5.5 | full PDF | ~$0.94 |
| Google | gemini-2.5-pro | + RAG (15-pg bundle) | ~$0.03 |
| Google | gemini-2.5-pro | full PDF | ~$0.24–0.50 † |

† Gemini 2.5 Pro applies 2× pricing above 200 k input tokens; ~half the 30-doc corpus exceeds that threshold.

The full-doc cost gap decomposes as **price-per-token × tokens-per-doc**: DeepSeek+RAG vs Opus full-doc ≈ 280× cheaper = ~36× cheaper model × ~8× fewer tokens. Even if the flagship gets the same 15-page bundle the cheap model gets, the cheap-model + RAG combination is still 16–40× cheaper than flagship + same bundle. Retrieval and a small model compound.

## Try it

```bash
pip install -e .
docker compose up -d
mkdir -p data/input/<your_company>-<year>
# drop report.pdf into the folder; xbrl-json optional (for scoring)
finextract <your_company>-<year>
```

Where to find the inputs:
- **PDF** — the issuer's investor-relations page (the official annual report)
- **xbrl-json gold file (optional)** — [filings.xbrl.org](https://filings.xbrl.org/), search by company name or LEI, download the JSON. With this present, the runner scores the extracted values against the ESEF iXBRL ground truth and prints a per-metric outcome table.

Writes `predictions.json` + (if an xbrl gold file is present) `scores.json` next to the PDF. Cache hits on parse + embed on re-runs — only the LLM call re-executes. Default model is `google/gemini-2.5-flash`; override with `--model <openrouter_slug>`.

## Problem

Annual reports are messy PDFs that vary in layout, language, and IFRS-tag presence. Reading the full 200-page doc into a flagship LLM works but is expensive and confounded by distractor content (segment tables, parent-only filings, prior-year columns). A focused retrieve-then-extract pipeline is cheaper *and* potentially more accurate because it filters out the noise the LLM otherwise has to ignore.

The task: extract 10 standard IFRS metrics (revenue, operating profit, profit before tax, profit for period, total assets, total equity, cash & equivalents, three cash-flow lines) from EU annual-report PDFs in 4 languages, with ESEF iXBRL filings as ground truth (via [filings.xbrl.org](https://filings.xbrl.org/)).

## Corpus

15 hand-curated bilingual company-year pairs — every doc available in both English and the local language:

- 5 Finnish issuers (FY2025) — industrial, tech, consumer
- 5 Swedish issuers (FY2024) — industrial, defence, banking, telecom, consumer
- 5 Norwegian issuers (FY2024) — banking, insurance, defence, telecom, construction

30 (company, language) pairs total · 288 non-null metric cells. The mixed-year shape reflects aggregator lag at filings.xbrl.org and doesn't affect the within-company language comparison. Bank/insurer `revenue` and `operating_profit` cells are null by construction — the IFRS concepts (`ifrs-full:Revenue`, `ifrs-full:ProfitLossFromOperatingActivities`) don't apply to financial institutions.

## Retrieval — the methodology contribution

See [docs/retrieval.md](docs/retrieval.md) for the full story.

Three-stage pipeline, locked at 30/30 dev-pair coverage:

1. **Per-(metric × language) native-vocab queries.** 40 strings (10 metrics × 4 langs), each anchoring native statement vocabulary + IFRS line-item label + the English term (for `bge-m3` cross-lingual carry). Dense top-50 per query from pgvector.

2. **Density-boost rerank.** Page-level numeric-density features (`digit_ratio`, `num_tokens`, `currency-flag`) fused into the cosine score:
   ```
   score = cosine_norm + 1.25 · (0.45·digit_pct + 0.40·num_pct + 0.15·ccy_flag)
   ```
   Percentile ranks are per-document — "this page is denser than the rest of *this* document," not corpus-wide. Lifts per-metric recall@10 to **100 % across all 4 languages**.

   This heuristic is created on the assumption that pages containing financial data will have higher digit to letter ratio, currency flags (EUR, SEK, etc) and have less text on the page due to financial data being often in table format. The multipliers were brute-forced against full the corpus to find weights where each of the 30 dev had every metric land in its respective top 10.

3. **Greedy weighted max-coverage selection.** 10 metric pools of top-10 pages each (mean 27.8 unique pages per pair) compressed to a single 15-page bundle via greedy set cover with α-decay and per-page contribution cap. **30/30 unified coverage** — every non-null metric has its agent-validated gold page in the selected set.

   This heuristic is based on the assumption that financial statement pages bundle up multiple metrics on the same page (one balance sheet covers x, y, z and so on). During testing it turned out that on average all the information sits in as few as 2.7 (max 4) pages of an annual report, but pinning down exactly which 2-4 pages those are, automatically, turned out to be impossible. So the algorithm instead picks 15 pages from the 17-41 unique candidates that density-boost surfaces, one at a time, each step choosing whichever page contributes the most to the metrics not yet covered. Once a metric has a page picked for it, that metric's weight is decayed rather than dropped — because the top-ranked page is actually the gold page only ~65-75 % of the time, so the algorithm needs the freedom to come back and pick a backup page for the same metric later.

   A second guard caps how much a single page can contribute to its own selection score. Front-of-report "key figures" pages tend to touch many metrics at once but only carry compact versions of the values, while the actual gold values usually live on the longer statement pages that touch fewer metrics each. Without the cap, a broad summary page would dominate the first iterations and the real statement pages would never get picked. Counting only a page's two strongest metric-scores toward its selection score keeps the narrow statement pages competitive.

Tested ablation: cross-encoder rerank with `bge-reranker-v2-m3` (568 M params). Lifts per-metric recall@1 from 64 % to 76 % but does **not** improve unified coverage at K=15 (28/30 vs custom's 30/30). The cross-encoder's text-attention strength is orthogonal to the density-boost's "find me the financial-table pages" signal. Hand-crafted density features beat the cross-encoder at ~750× less inference cost.


## Extraction

See [docs/extraction.md](docs/extraction.md) for the full story.

One LLM call per 15-page bundle. The prompt asks for all 10 metrics as Pydantic-typed `MetricFact | None` — each fact carries `value` (literal as displayed), `multiplier`, `currency`, plus the cited `page` and `line`. The cited line is substring-matched against the canonical-digit form of the value (format-tolerant: paren-negatives, Nordic space-thousands, US comma-thousands all canonicalise to the same digits-only form) — hallucinations fail the check by construction.

5 models tested via OpenRouter, each pinned to a specific backend with `allow_fallbacks=false`. Pinning is mandatory for reproducible benchmarks: OpenRouter's default routing swaps backends across sessions, and I discovered this when whole documents reproducibly flipped from correct to wrong on re-runs, with multipliers off by 1000× and per-call cost changed — different provider, same slug.

DSPy `BootstrapFewShotWithRandomSearch` compiled on the 3 lagging models. **Mistral lifted +26 cells** when the optimizer found one English demo that taught the `SEKm → multiplier=1_000_000` convention; the lesson generalised cleanly to other documents without seeing those documents. **DeepSeek and Kimi saw zero lift** — their failures are scattered judgment calls without a shared root cause, so demos don't transfer. The rule of thumb: Bootstrap fixes *conventions* (one wrong rule applied in many cells), not *judgment* (one wrong cell in many places).

## Results

### 4-doc held-out set — the clean read

Fresh issuers *not* in the dev corpus, one per language, single LLM run each. This is the cleanest generalisation evidence in the repo: nothing here was used to tune any parameter.

| # | Lang | Pages | Gemini 2.5 Flash | DeepSeek v4 Flash |
|---:|---|---:|---|---|
| 1 | eng | 220 | 9/10 (MISSED `cash_flow_investing`) | 9/10 (MISSED `cash_flow_investing`) |
| 2 | fin | 87 | 10/10 ✓ | 10/10 ✓ |
| 3 | swe | 92 | 10/10 ✓ | 10/10 ✓ |
| 4 | nor | 146 | 9/10 (WRONG `profit_for_period`) | 10/10 ✓ |
| **total** | | | **38/40 (95.0 %)** | **39/40 (97.5 %)** |

**Retrieval delivered 40/40 cells of gold-value reachability.** Both residuals were verified as LLM judgment errors by running the scale-aware locatability check from `evaluation/gold_pages.py` over the 15 selected pages: in both cases the gold value was present in the bundle, the LLM picked a different line.

Both models miss the same English-doc cell — `cash_flow_investing` with a gold value of -709 M SEK, an unusually small magnitude for a Group-level cash-flow line (issuer had large 2024 disposals offsetting most of the year's capex). Both preferred null over "looks-wrong." On the Norwegian doc's `profit_for_period`, DeepSeek correctly picked the bare `ifrs-full:ProfitLoss` total (1,894 M NOK) from the income statement, one of three selected pages containing it; Gemini grabbed the more prominent front-of-AR "Årsresultat majoritetens andel" KPI of 1,945 M — the attributable-to-parent figure, not the total.

The held-out result is a tiny-sample read: 40 cells, 4 docs. DeepSeek's 1-cell lead over Gemini doesn't survive any statistical test. Honest read: at this corpus's noise level the two are tied on accuracy, and DeepSeek wins on cost (~2.6× cheaper per doc).

### Dev set (30 pairs, 3 runs, provider-pinned) — tuned-on-eval reference

Parameters were tuned on this same 30-pair set, so these are dev-set numbers, not generalisation evidence. Reported for slate comparison and for the Mistral v0b→v1a methodology delta.

| Model | Backend | Cell % | Doc % | $ / doc |
|---|---|---:|---:|---:|
| gemini-2.5-flash | Google (Vertex) | **99.3** | **93.3** | $0.0079 |
| deepseek-v4-flash | Novita fp8 | **98.3** | **90.0** | $0.0033 |
| mistral-small-2603 [v1a compiled] | Mistral (first-party) | 91.3 | 56.7 | $0.0099 |
| qwen3.6-27b | DeepInfra fp8 | 84.0 | 76.7 | $0.0245 |
| mistral-small-2603 [v0b base] | Mistral (first-party) | 56.3 | — | — |

`cell-%` = correct cells / total cells across 30 pairs × 10 metrics × 3 runs (900 cells per model-variant).  
`doc-%` = pairs where all 10 metrics scored CORRECT, averaged across 3 runs.  
`$/doc` is measured per-call OpenRouter spend.

## Claim

Page-level retrieval over EU annual reports is solved at this corpus's noise level: 100 % gold-reachability at 15 pages per document across two language families (Indo-European + Finnish-Uralic). The remaining error budget lives entirely in the language-model layer, and even there a lower tier model lands within 1–2 pp of where a flagship-on-full-doc most likely would, at 1/280 the cost.

The methodology contribution is the retrieval pipeline (per-metric × native-vocab queries, density-boost rerank, greedy weighted set-cover). The model choice is the application layer.

## Honest-number caveats

- **Dev-set parameters were tuned on the same 30 pairs used to evaluate them.** Wide robustness regions soften this — 623 of 1,849 density-boost weight configs satisfy both bars; 3 set-cover configs hit 30/30 at K=15 — but the dev numbers are dev numbers. The 4-doc held-out is the cleaner read on out-of-distribution performance.
- **Held-out sample is small (40 cells, 4 docs).** Treat the DeepSeek-leads-Gemini result as suggestive, not significant.
- **3-run variance check is within-session only.** Cross-session reproducibility comes from the OpenRouter provider pin documented in `docs/extraction.md`. Without pinning, default routing reintroduces variance.
- **Flagship full-doc costs are modeled, not measured.** Token counts are real; prices are current official API list prices; accuracy on full docs is assumed to be 100 % - never run. A real flagship run might also score below the ceiling because distractor tables (segments, parent-only, prior years) bleed into the input.
- **Bank `revenue` / `operating_profit` cells are null by construction.** Getting the null right inflates `cell-%` slightly on the 3 banks in the corpus; the model's job there is to recognise a financial institution and return null, which is a correctness check more than a hard extraction task.

## Repo layout

```
src/finextract/
  parsing/       PDF → page-line JSON; xbrl-json → 10-metric pick
  rag/           bge-m3 embeddings; pgvector ingest; queries; density-boost + set-cover selection
  llm/           DSPy signature, OpenRouter client, provider pins
  evaluation/    score primitives; retrieval recall harness; selection harness; extraction eval
  pipeline/      end-to-end runner (parse → ingest → select → extract → score)

experiments/     parked methodology (DSPy compile, corpus EDA)
tests/           pytest, 56 green
docs/
  retrieval.md   the RAG pipeline in detail
  extraction.md  the LLM extraction + provider-pinning story
docker-compose.yml + docker/init.sql   pgvector stack
```
