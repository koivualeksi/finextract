# Retrieval and page selection

The retrieval side of the pipeline: turn a 200-360-page annual report into a 15-page bundle that contains every IFRS metric value the downstream LLM needs to extract. Page-level dense retrieval, lightweight numeric-density reranking, and a greedy selection step that unifies ten per-metric candidate lists into one shared input.

## Task

For each `(company, fiscal_year, language)` pair, the goal is the smallest top-K page set such that every non-null metric's canonical page is in the set. The downstream LLM reads pages, not metric cells, so per-metric retrieval quality alone isn't enough — what matters is the *unified* set the LLM call sees.

Ten metrics (`revenue`, `operating_profit`, `profit_before_tax`, `profit_for_period`, `total_assets`, `total_equity`, `cash_and_equivalents`, three cash-flow lines). Ground truth comes from ESEF iXBRL filings via filings.xbrl.org, plus an agent-validated map of which page numbers each gold value actually appears on (the same value can appear on multiple pages — KPI summary, statement, segment table).

Dev set: 30 `(company, language)` pairs across 15 bilingual annual-report pairs (5 FI FY2025, 5 SE FY2024, 5 NO FY2024). 288 non-null metric cells.

## Corpus shape

The corpus is heterogeneous enough that aggregate numbers hide the failure modes. Per-document totals:

| stat | mean | median | min | max |
|---|---:|---:|---:|---:|
| pages / doc | 217 | 202 | 103 | 360 |
| chars / doc | 759,482 | 744,447 | 239,699 | 1,424,875 |
| tokens / doc (approx) | 209,889 | 199,959 | 63,551 | 425,540 |
| avg tokens / page | 947 | 927 | 550 | 1,354 |

Tokens approximated as `chars / 4.0` for English and `chars / 3.3` for Nordic languages (Finnish/Swedish/Norwegian compounds and morphology bump per-character BPE counts ~20%). Real tokenizer counts vary ±15% by tokenizer family.

Per language:

| lang | docs | pages | tokens (full) | avg t/page |
|---|---:|---:|---:|---:|
| eng | 15 | 3,259 | 2,864,954 | 879 |
| fin | 5 |   781 |   667,465 | 855 |
| swe | 5 | 1,074 | 1,367,146 | 1,273 |
| nor | 5 | 1,399 | 1,397,098 |   999 |

Swedish pages are 45% denser than English on average. Banking pairs (nor-1, swe-3) and the largest conglomerates (swe-2, swe-4) dominate the upper tail — nor-1|nor alone is 425k tokens.

### Gold vs non-gold page density

Median across the agent-validated gold pages vs the rest of the corpus:

| feature | gold p50 | non-gold p50 | ratio |
|---|---:|---:|---:|
| digit_ratio (digits / total chars) | 0.107 | 0.030 | 3.6× |
| num_tokens (number-tokens / page) | 54 | 27 | 2× |
| ccy_hits (`EUR` / `SEK` / `kr` / `MEUR` mentions) | binary | 0 at p25 | structural |

Gold pages are also *shorter* on average (median 2,671 chars vs 3,313). Statements are short, table-dense, with column headers that declare a unit. Narrative pages are longer, prose-dominant, and reuse statement vocabulary without statement structure. This is the signal that the density-boost stage promotes from observation to ranker.

## Embedder and storage

`BAAI/bge-m3` — multilingual, 8192-token context, 1024-dim dense, cosine, L2-normalized. The 8k context matters here: 76% of pages exceed 2k chars (≈ a 512-token embedder's truncation point), and gold-page p95 is ~5,700 chars. A 512-token embedder would lose statement-page tails on the majority of documents.

`bge-m3`'s sparse channel was reserved for hybrid retrieval but never needed at the final result.

Storage: Postgres + pgvector. One table `pages (company, fiscal_year, language, page_no, page_text, embedding vector(1024))` with a `UNIQUE` on the four-tuple and an HNSW index on the embedding column. 6,513 rows for the full corpus.

## Stage 1 — pure-cosine query designs

Four query designs were swept end-to-end with `bge-m3` dense retrieval, top-50 per query. The goal of this stage was to find out how far query engineering alone goes.

The bar: `recall@5 ≥ 0.90` per language, `recall@10 ≥ 0.95` per language, `min-cover@10 ≥ 27/30` pairs (90% of dev set fully covered at K=10).

### v0 — per-metric English queries (10 queries)

Analyst-style English queries, one per metric. Same query for all 30 pairs; bge-m3's cross-lingual semantics carry English to Nordic pages.

`revenue` → `"consolidated income statement revenue net sales turnover"`.

| lang | n   | @1   | @3   | @5   | @10  | @20  |
|------|----:|-----:|-----:|-----:|-----:|-----:|
| eng  | 144 | 52.8 | 81.9 | 88.2 | **97.2** |  99.3 |
| fin  |  50 | 34.0 | 68.0 | 82.0 | **90.0** |  96.0 |
| swe  |  48 | 29.2 | 70.8 | 87.5 | **97.9** | 100.0 |
| nor  |  46 | 39.1 | 73.9 | 87.0 | **97.8** | 100.0 |

Min-K-to-cover (per pair): min=1, p25=4, median=7, p75=11, max=25. **21/30 fully covered at K=10**.

Misses the bar but only just. Three failure clusters surface here and persist across every pure-cosine design: defence-sector phrasing (swe-5), bank balance-sheet structure (nor-1 / swe-3 cash), and front-of-AR KPI placements (fin-1 / swe-1 / fin-3 revenue).

### v1 — single shared query per language (1 query, all 10 metrics)

One curated query per language listing three statements + signature line-items. Same retrieval reused for all 10 metrics. Tests whether a single embedding can rank 3 different statement pages in its own top-10.

| lang | @5   | @10  | @20  |
|------|-----:|-----:|-----:|
| eng  | 57.6 | 85.4 | 95.1 |
| fin  | 40.0 | 80.0 | 88.0 |
| swe  | 37.5 | 72.9 | 93.8 |
| nor  | 37.0 | 52.2 | 93.5 |

Min-K-to-cover median = 16. **0/30 fully covered at K=10.**

The failure pattern is balance-sheet starvation: `total_assets` is the worst metric in 14 of 30 pairs. A single-query embedding is a weighted average of all line-item tokens; balance-sheet pages contain heterogeneous content (assets / liabilities / equity), so their page embedding aligns less with any individual line-item label than dedicated statement queries would. Cash flow does well because all three cash-flow metrics share one page.

The structural diagnosis is that a single shared candidate pool can't simultaneously rank three different statement pages in its top-10. Re-balancing the query string helps `total_assets` at the cost of starving something else.

### v2 — per-statement queries (12 queries: 4 langs × 3 statements)

Each of income / balance / cashflow gets its own native-language query, listing line-items native to *only* that statement. A metric uses the retrieval for its own statement.

| lang | @5   | @10  | @20  |
|------|-----:|-----:|-----:|
| eng  | 86.1 | 93.8 |  98.6 |
| fin  | 78.0 | 94.0 | 100.0 |
| swe  | 75.0 | 91.7 |  97.9 |
| nor  | 76.1 | 87.0 |  97.8 |

Min-K-to-cover median = 7. **20/30 covered at K=10. One pair (nor-1|eng cash) unreachable in top-50** — banks place "cash and balances with central banks" on a separate page from the standard balance sheet, and a `balance` query never surfaces it.

Balance-sheet starvation resolved. Per-metric failures remain.

### v3 — per-(metric × language) native vocab (40 queries)

Each `(language, metric)` gets its own query: native statement anchor + native line-item label + 1-2 native synonyms + the English term (preserves bge-m3's cross-lingual carry).

`(nor, revenue)` → `"konsernets resultatregnskap driftsinntekter salgsinntekter sum inntekter revenue net sales"`.

| lang | @5   | @10  | @20  |
|------|-----:|-----:|-----:|
| eng  | 86.1 | 96.5 |  99.3 |
| fin  | 80.0 | 92.0 |  96.0 |
| swe  | 91.7 | 95.8 | 100.0 |
| nor  | 84.8 | 93.5 | 100.0 |

Min-K-to-cover median = 7. **20/30 covered at K=10.**

A counter-intuitive null result on pure cosine: v3 *ties* v0 on aggregate and *loses* on Swedish (-2.1) and Norwegian (-4.3). bge-m3's cross-lingual carry from English queries was unexpectedly strong on Nordic docs in v0; v3's native phrasing landed on a narrower page set per metric.

### Stage 1 summary

| design | queries/pair | recall@10 (eng/fin/swe/nor) | cov@10 | bar hit? |
|--------|---:|---|---:|:--:|
| v0 per-metric EN | 10 | 97.2 / 90.0 / 97.9 / 97.8 | 22/30 | no |
| v1 per-lang shared | 1 | 85.4 / 80.0 / 72.9 / 52.2 |  7/30 | no |
| v2 per-statement | 3 | 93.8 / 94.0 / 91.7 / 87.0 | 18/30 | no |
| v3 per-metric × native | 10 | 96.5 / 92.0 / 95.8 / 93.5 | 20/30 | no |

Across v0/v2/v3 the same ~5-6 stubborn pairs persistently miss K=10:

| pair         | best K seen | failing metric |
|--------------|---:|---|
| swe-5 \| eng   | 18 | operating_profit |
| swe-5 \| swe   | 12 | operating_profit |
| swe-3 \| eng   | 17 | cash_and_equivalents |
| swe-3 \| swe   | 11 | total_equity |
| nor-1 \| eng   | 12 | cash_and_equivalents |
| fin-1 \| fin   | 22 | revenue |
| swe-1 \| eng   | 12 | revenue |
| fin-3 \| eng   | 13 | revenue |

The same documents fail across every query design. These are dense-retrieval-ceiling cases at this corpus's noise level: defence-sector phrasing (swe-5), bank balance-sheet structure (nor-1, swe-3), front-of-AR KPI placements (fin-1), segment-narrative dominance (swe-1, fin-3). No amount of query iteration moves them.

## Stage 2 — density-boost fusion

The residual failures are not vocabulary problems — a hybrid sparse retrieval would only help some — but ranking problems. The structural insight from the gold/non-gold density separation (3.6× on `digit_ratio`, 2× on `num_tokens`, binary on `ccy_hits`) suggests the missing signal is "is this a statement-shaped page" rather than "does this page mention the metric." Density-boost promotes that signal from observation into the ranker.

### Fusion form

For each `(folder, lang, metric)` retrieval, take the top-50 candidates and rerank:

```
cosine_norm  = min-max of cosine within the top-50                     in [0, 1]
digit_pct    = percentile rank of digit_ratio within (folder, lang)    in [0, 1]
num_pct      = percentile rank of num_tokens   within (folder, lang)   in [0, 1]
ccy_flag     = 1 if ccy_hits >= 1 else 0                               in {0, 1}

boost        = w_d · digit_pct + w_n · num_pct + w_c · ccy_flag
score        = cosine_norm + λ · boost
```

with `w_d + w_n + w_c = 1`. Swept `λ ∈ {0, 0.5, 0.75, 1.0, 1.25, 1.5, 1.75, 2.0, 2.5}` × `(w_d, w_n, w_c)` on the 3-simplex with step 0.05 → 1,849 configs per method.

Two design choices that mattered:

**Per-document normalisation, not corpus-wide.** Companies differ in baseline verbosity — nor-1's 38k-char sustainability KPI table would warp any corpus-wide statistic. The within-doc framing — "this page is denser than the rest of *this* document" — captures the right invariant.

**`ccy_flag` is binary, not a count.** Statements declare a unit once (`Amounts in MSEK` / `EUR million`) at the top of the page; narrative pages don't bother. The signal is "does this page declare a unit at all," not "how often." Treating it as a count over-weights repeated headers in multi-column tables.

### Per-method results

| method | pure cov@10 | + boost cov@10 | uplift | + boost recall@10 (eng/fin/swe/nor) | dual-bar configs |
|--------|------:|------:|------:|---|---:|
| v0 per-metric EN              | 22/30 | 28/30 |  +6 | 100.0 / 98.0 / 100.0 / 97.8 |   21 |
| v1 per-lang shared            |  7/30 | 24/30 | +17 |  93.8 / 98.0 / 100.0 / 95.7 |    0 |
| v2 per-statement              | 18/30 | 26/30 |  +8 |  98.6 / 100.0 / 97.9 / 97.8 |    0 |
| **v3 per-metric × native**    | 20/30 | **30/30** | **+10** | **100.0 / 100.0 / 100.0 / 100.0** | **623** |

The more discriminating the query design, the more headroom density-boost reranking has — until the candidate-pool ceiling caps it. v2 hits a hard cap at 29/30 because nor-1|eng cash is unreachable in v2's balance-sheet top-50, and reranking can't add a page that isn't in the pool. v1's single shared pool sees the biggest absolute uplift (+17) — density-boost is exactly the rebalancing v1's averaged-embedding needed — but cannot break the dual-bar because all 10 metrics share one top-50 and one boost ordering.

**The required boost magnitude is inverse to the query design's discriminating power:**

| method | best-@10 λ | reading |
|--------|---:|---|
| v2 | 0.75 | per-statement queries already strong; small boost completes |
| v0 | 1.00 | English queries serviceable; moderate boost |
| v3 | 1.25 | native queries good; moderate boost lifts to perfect |
| v1 | 2.50 | shared-pool queries weak; boost has to dominate (still insufficient) |

**Methodology takeaway: the best pure-cosine method was not the best after fusion.** v0 led pure-cosine on cov@10 (22/30 vs v3's 20/30) but v3 + boost reaches 30/30 while v0 + boost reaches 28/30. Candidate-pool *quality* matters more than candidate-pool *ordering* when downstream reranking is available — pick the base retrieval after evaluating it under the rerank, not on cosine alone.

### Locked configuration

**v3 native queries + density boost,** `λ=1.25, w_d=0.45, w_n=0.40, w_c=0.15`:

| lang | n   | @1   | @3   | @5    | @10    | @20   |
|------|----:|-----:|-----:|------:|-------:|------:|
| eng  | 144 | 65.3 | 92.4 |  94.4 | **100.0** | 100.0 |
| fin  |  50 | 64.0 | 90.0 |  98.0 | **100.0** | 100.0 |
| swe  |  48 | 64.6 | 91.7 | 100.0 | **100.0** | 100.0 |
| nor  |  46 | 67.4 | 89.1 |  93.5 | **100.0** | 100.0 |

- recall@10 = 100% per language
- recall@5 ≥ 90% per language
- cov@10 = 30/30
- 288/288 metric cells = 100.0% recall@10
- Failing pairs: 0

**Winning region:** 623 of 1,849 configs satisfy both bars (recall@10 ≥ 95% all langs AND recall@5 ≥ 90% all langs AND cov@10 ≥ 27/30). A third of the entire grid works — the result is structural, not a lucky weight choice.

## Stage 3 — unified candidate selection

Stage 2 closes the per-metric problem (every metric has its gold in its own top-10). But downstream LLM extraction reads pages, not metric cells, and the *union* of 10 metric top-10s per pair is mean 27.8, median 26, max 41 distinct pages. Naive per-metric × per-page extraction would be ~833 calls across the dev set; the design target was ~10-15 pages per pair.

The compression floor is known: the minimum page-cover from agent-validated gold is min=2, max=4, mean=2.7 pages per pair. So 3 pages is enough *in principle* — the question is whether the retrieval scores can pick those 3 without knowing the gold.

**Union-size distribution at locked v3 + boost, per-metric top-K:**

| K (per-metric) | min | p25 | median | p75 | max | mean |
|---|---:|---:|---:|---:|---:|---:|
|  3 |  9 | 10 | 12 | 14 | 18 | 12.1 |
|  5 | 12 | 15 | 17 | 19 | 26 | 17.5 |
| 10 | 17 | 23 | 26 | 31 | 41 | 27.8 |

### Algorithm — greedy weighted max-coverage

Per `(folder, lang)` with non-null metrics M:

```
candidates  = ⋃_m top-10_boost(m)        # 17-41 pages
score_m(p)  = boosted_score if p ∈ m's top-10 pool, else 0
need[m]     = 1.0 for each m ∈ M

while len(selected) < k_budget:
    for each p ∉ selected:
        contribs = [(need[m] · score_m(p), score_m(p)) for m if score_m(p) > 0]
        sort contribs descending
        keep top-`cap`             # or all if cap=0
        key = (sum decayed of keep, sum raw of keep, -p)
    selected.append(argmax-by-key)
    for each m where rank_m(picked) ≤ tau_rank:
        need[m] *= alpha
```

Three knobs with distinct purposes:

- **`tau_rank`** — what counts as "covering" a metric. Strict (`tau=1`) means only the page at rank-1 in m's pool decays m's need; permissive (`tau=5`) treats top-5 picks as covering.
- **`alpha`** — weight decay on covered metrics. `alpha=0` is classical set-cover (covered metrics drop out completely). `alpha=1` is no decay (pure weighted sum, no diversity push). Intermediate `alpha` lets the algorithm revisit "covered" metrics as backup picks — the safety net for when rank-1 isn't actually gold (~25-35% of cells).
- **`cap`** — limits per-page contribution to its top-`cap` metric scores. Counters broad-page dominance: a page that's rank-1 in 7 metrics contributes 7 strong scores uncapped, beating narrow pages in 1-3 metric pools; capped at 2, only its top-2 contributions count.

The greedy always fills `k_budget` — no early termination — because "covered by proxy" is noisy and the extra picks beyond the proxy-cover are the safety net.

### Sweep — `k_budget × tau_rank × alpha × cap`

3 × 3 × 4 × 4 = 144 configs, milliseconds total.

| K_budget | best config                          | unified-cov | fails |
|---------:|:-------------------------------------|------------:|------:|
|    10    | tau=3, alpha=0.30, cap=0             | 26/30       |  4    |
|    12    | tau=3, alpha=0.70, cap=3             | 28/30       |  2    |
|    15    | tau=1, alpha ∈ {0.3, 0.5, 0.7}, cap=2 | **30/30**   |  0    |

The K=10 ceiling at 26/30 is structural (see worked example below). K=15 with `cap=2, tau=1` has three configs in the 30/30 slab — the result is a robustness region, not a single sharp peak.

### Why K=10 caps at 26/30 — worked example

swe-1|eng `cash_flow_financing` has exactly one validated-gold page: `[63]`. Page 63 sits at rank-7 in its own boosted pool, score 1.65. Meanwhile page 76 (a KPI summary listing every metric in compact form) is rank-1 in 7 of the 10 metrics with scores ~2.1 each. Uncapped, page 76's selection score is ~21 vs page 63's ~5 — page 76 wins iteration 1 and decays 7 metrics' needs. Subsequent picks favour other broad pages; page 63 never beats them on weighted sum, even with `cap=2` trimming the broad pages' contributions.

`cap=2` lifts narrow pages closer to competitive but doesn't close K=10 to 30/30. K=15 absorbs the gap: with 5 extra budget slots, the algorithm eventually picks narrow gold pages after the broad-page picks have all decayed.

### Locked configuration

**`k_budget=15, tau_rank=1, alpha=0.5, cap=2`** → unified-cov = 30/30, set size = exactly 15 pages per pair.

```
v3 native queries (per metric × lang)
  → bge-m3 dense top-50 (pgvector)
  → density-boost rerank → top-10 per metric
  → greedy weighted max-coverage (alpha-decay + per-page cap)
  → 15 pages per pair → LLM extraction
```

## Cross-encoder rerank ablation

Tested `BAAI/bge-reranker-v2-m3` (568M parameters, multilingual cross-encoder) over the v3 + boost top-10 to see whether attention-based joint `(query, page)` scoring could simplify the pipeline (drop the set-cover step, use a simple union) or improve unified-cov.

288 cells × 10 candidates = 2,880 cross-encoder forward passes, ~840 unique pages, ~3 hours on CPU.

**Per-metric recall@K — cross-encoder does concentrate gold at low ranks:**

| @K  | v3 + boost | + rerank | Δ |
|-----|---------:|---------:|---:|
| @1  | 64.2%    | 76.0%    | +11.8 |
| @3  | 89.9%    | 95.8%    | +5.9  |
| @5  | 95.8%    | 98.3%    | +2.5  |
| @10 | 100.0%   | 100.0%   | 0     |

Real text-relevance lift at @1/@3. @10 is the pool ceiling — the cross-encoder cannot add gold that wasn't already in v3 + boost's top-10. It only reorders.

**Unified-cov — the actual quality metric:**

| Method | Pages/pair (mean) | Total LLM calls | Unified-cov |
|---|---:|---:|---:|
| **v3 + boost + greedy set-cover (K=15)** | **15.0** | **450** | **30/30** |
| v3 + boost + rerank + simple per-metric union (K=10) | 27.1 | 813 | 30/30 |
| v3 + boost + rerank + set-cover (K=15, best config) | 15.0 | 450 | 28/30 |

Cross-encoder **does not improve unified-cov**. Set-cover over reranked scores is actually *worse* (28/30 vs 30/30); simple per-metric union still needs ~27 pages to hit 30/30, the same as before reranking.

The 2 failures introduced by reranking are exactly the persistent narrative-dominant cases: `fin-1|fin revenue` and `fin-3|eng revenue`. Both are segment-discussion pages with small embedded numeric tables — high numeric density (digit_ratio, num_tokens) but middling text-relevance signal (the page reads like prose; the value sits in a tucked-away table). Density-boost catches them via its numeric features; the cross-encoder doesn't because it reads tokens with attention but has no "this is a financial-table page" prior from its pretraining.

**Structural insight — density signal and text-attention signal are orthogonal.** Cross-encoder strength (attention over text) and density-boost strength (numeric structure) are doing different jobs. Hand-crafted density features beat a 568M-parameter model specifically because the model wasn't trained on "find pages with tables of numbers." A cross-encoder fine-tuned on financial-document retrieval would likely learn this implicitly; out-of-the-box it doesn't.

**Verdict:** the lightweight lexical-density signal beats out-of-the-box cross-encoder reranking for this task, at ~750× less inference cost (≈10 ms/pair via NumPy vs ~5 min/pair on CPU). The cross-encoder ablation stands as the methodology comparison row.

## Token-cost story

K=15 selection delivers ~20× input-token reduction vs full-document extraction (5.4% of full doc on average). The compression is biggest on the largest documents:

| doc | full tokens | K=15 tokens | K=15 share |
|---|---:|---:|---:|
| nor-1 \| nor | 425k | 14.9k | 3.5% |
| swe-3 \| swe | 405k | 16.7k | 4.1% |
| nor-3 \| eng | 238k | 7.5k | 3.2% |

LLM-call cost in the dev set:

| Strategy | Calls | Unified-cov |
|---|---:|---:|
| Per-metric × per-page (10 metrics × 10 pages) | 3,000 | 30/30 |
| Per-metric top-10 union (no selection) | 833 | 30/30 |
| **K=15 selection (locked)** | **450** | **30/30** |
| K=10 selection (no-deficit ship) | 300 | 26/30 |

K=15 selection drops 85% of the naive cost and 46% of the union cost at 100% unified-cov. K=10 saves another third on top, at the price of 4 pairs of coverage — the tradeoff is explicit.

## Honest-number caveats

- **All parameters were tuned on the same 30 pairs used to evaluate.** The wide winning region (33.7% of the boost grid satisfies both bars; three set-cover configs hit 30/30 at K=15) softens this — no single weight is load-bearing — but the honest number waits for a held-out test set of 5-10 new companies that has not yet been collected.
- **Absolute-value matching** in the gold-page finder ignores sign, because pypdf often loses minus signs to mojibake before they reach the matcher. Sign handling is a downstream LLM-extraction concern. The dash-minus normalisation (`U+2013` / `U+2212` / `U+2012` → ASCII `-`) in PDF extraction recovers sign on statement lines; soft hyphens and decode-failure replacements (`U+00AD`, `U+FFFD`) are left alone because converting them injects spurious characters into adjacent text.
- **Agent validation was instructed "when in doubt, spurious."** The validated ground-truth pages are an honest *lower bound* on what's reachable, biased toward conservative scoring. Real retrieval recall numbers are likely a percentage point higher than reported.
