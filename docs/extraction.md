# LLM extraction

Per-bundle extraction: one LLM call reads the 15-page selection from the [retrieval stage](retrieval.md) and emits all 10 IFRS metrics as a structured Pydantic object. This document covers the model slate, the prompt iteration that landed on the operating baseline, the DSPy compile step, the OpenRouter provider pinning that made benchmark numbers reproducible, and the canonical cost-vs-accuracy frontier.

## Pipeline summary

| stage | input | output |
|---|---|---|
| Retrieval | full annual-report PDF | 15-page selection per (folder, lang) — see [retrieval.md](retrieval.md) |
| **Extraction** | **15 selected pages, line-numbered** | **10 metrics × `MetricFact \| None`** |
| Scoring | predicted metrics + ESEF iXBRL gold | per-cell CORRECT / MISSED / WRONG / HALLUCINATED |

Bundle format: each page is a `=== Page N ===` block, each line prefixed with its 1-indexed `[i]`. The LLM sees raw extracted text — no re-flowing, no whitespace normalisation, no per-cell preprocessing.

Per-metric output schema (locked):

```python
class MetricFact(BaseModel):
    value: str        # literal as displayed: "91,860" / "1 234 567" / "(156 444)"
    multiplier: int   # table unit scaling: 1 / 1000 / 1_000_000 / 1_000_000_000
    currency: str     # ISO-4217 code: EUR / SEK / NOK / USD
    page: int         # page in the bundle where the value appears
    line: int         # 1-indexed line within that page
```

`value` is the literal as displayed — digits and separators only, no arithmetic. The eval side parses the canonical digit form and applies the multiplier; the LLM never has to compute. `MetricFact | None` per metric ("not present in the bundle" is a valid output).

## Per-bundle, not per-page

The original design picked per-page calls (15 calls × 1 page each, then deterministic composition across pages). The switch to per-bundle (one call × 15 pages) happened during prompt iteration:

- ~30% cheaper input tokens (no prompt-overhead duplication across 15 calls), **5× fewer calls** (~€0.33 full eval vs ~€1.65)
- No composition step needed — the LLM does cross-page resolution implicitly (KPI page → statement page, prior-year column → current-year column)
- The hallucination guard still works per-line via `value_on_line` lookup against the cited `(page, line)`

The composition-row ablation ("per-page + deterministic composer vs per-bundle direct") remains a clean comparison if the writeup needs it; it's not part of the operating pipeline.

## Hallucination guard

After extraction, every non-null cell is checked by looking up the cited `(page, line)` in the bundle's source text and asking *"is this value's canonical digit form actually on that line?"* — not a literal string match. Format normalisation:

- Strip all non-digit, non-minus characters: `'54,878'` and `'54 878'` and `'54878'` all canonicalise to `54878`
- Convert paren-negatives to minus-prefix: `'(156 444)'` → `-156444`
- Compare prediction's canonical against the line's canonical

This catches the worst hallucinations (a value cited to a page where it doesn't appear) while accepting the format variations that different models default to. Mistral tends to drop separators, DeepSeek tends to use minus signs over parens, Gemini tends to mirror the source format — the canonical-digit check is value-preserving and treats those as equivalent.

A genuine hallucination — a citation to a line that doesn't contain the value at all — fails the check and is classified as `HALLUCINATED`.

## Slate — 5 models via OpenRouter

OpenRouter as the provider abstraction: prepay credit, single API key across Anthropic / Google / OpenAI / open-weight hosts, stable model slugs. Native structured output is enforced via DSPy's default `ChatAdapter` (markdown markers around each output field, JSON per field value) rather than provider-side schema enforcement, because `JSONAdapter` silently returns empty content on Qwen via OpenRouter.

| Slug | Tier | Role |
|---|---|---|
| `google/gemini-2.5-flash` | cheap frontier | primary, used as DSPy teacher |
| `qwen/qwen3.6-27b` | open-weight dense | primary |
| `deepseek/deepseek-v4-flash` | open-weight cheap | primary |
| `moonshotai/kimi-k2.6` | open-weight MoE | primary |
| `mistralai/mistral-small-2603` | European house | primary |

`google/gemini-2.5-flash` is the teacher for the DSPy compile step (80/80 on the original 8-pair tuning surface, so its perfect traces become eligible demo candidates).

## v0 — shared zero-shot prompt

A single hand-written prompt (a DSPy Signature with a docstring and per-field descriptions) shared across all 5 models. Same input bundles, same scorer. Runs are deterministic within a session (DSPy + LiteLLM + OpenRouter via `ChatAdapter`, `max_tokens=20000`, no temperature override) — re-runs are byte-identical.

### The prompt

`PageBundleExtract` from `src/finextract/llm/extract.py`:

```python
class PageBundleExtract(dspy.Signature):
    """Extract the 10 IFRS metrics from the page bundle.

    For each metric: value is the literal as displayed (digits +
    thousand-separators only, no multiplier applied; e.g. "91,860").
    multiplier is the table's stated unit scaling (1 for raw / 1000 for
    "EUR thousand" / 1000000 for millions / 1000000000 for billions).
    currency is the ISO-4217 code. page is the page where the value
    appears. line is the 1-indexed line within that page.

    Pick the consolidated-group current-period value (not parent-only,
    not prior-year comparative). Do not compute values from other values
    — extract what is literally on the page. Return null for metrics
    not present in the bundle.

    Financial institutions (banks, insurers) — return null for revenue
    AND operating_profit. These IFRS concepts (ifrs-full:Revenue,
    ifrs-full:ProfitLossFromOperatingActivities) do not apply to banks
    or insurers; their income statements use 'net interest income',
    'fee and commission income', 'total income', or similar under
    different IFRS tags. Identify a financial institution by income-
    statement structure (interest / fee income lines, no sales /
    cost-of-sales)."""

    bundle_text:          str = dspy.InputField(desc="line-numbered text from selected pages of an annual report, with === Page N === headers separating each page")
    revenue:              Optional[MetricFact] = dspy.OutputField(desc="net sales / turnover (consolidated income statement). Null for banks/insurers.")
    operating_profit:     Optional[MetricFact] = dspy.OutputField(desc="operating profit / EBIT (consolidated income statement). Null for banks/insurers.")
    profit_before_tax:    Optional[MetricFact] = dspy.OutputField(desc="profit/loss before tax (consolidated income statement)")
    profit_for_period:    Optional[MetricFact] = dspy.OutputField(desc="profit/loss for the period (consolidated income statement)")
    total_assets:         Optional[MetricFact] = dspy.OutputField(desc="total assets (consolidated balance sheet)")
    total_equity:         Optional[MetricFact] = dspy.OutputField(desc="total equity (consolidated balance sheet)")
    cash_and_equivalents: Optional[MetricFact] = dspy.OutputField(desc="cash and cash equivalents (balance sheet)")
    cash_flow_operating:  Optional[MetricFact] = dspy.OutputField(desc="net cash from/used in operating activities")
    cash_flow_investing:  Optional[MetricFact] = dspy.OutputField(desc="net cash from/used in investing activities")
    cash_flow_financing:  Optional[MetricFact] = dspy.OutputField(desc="net cash from/used in financing activities")
```

DSPy renders the docstring as the system instruction and each `OutputField`'s `desc` as a labelled output slot. Four of the five models in the final benchmark run this exact prompt zero-shot (the exception is Mistral — see v1a below).

### Two surfaces — what the numbers in this section mean

Before the numbers: prompt iteration happens on a **tuning surface** that is *deliberately harder* than the canonical 30-pair evaluation surface used in the headline results. Two differences:

- **Pairs.** Tuning uses 8 or 12 hand-curated pairs picked to hit failure-mode hotspots — banks, SEK-million issuers, narrative-dominant docs. The 30-pair eval is the full corpus including the clean baselines that pull averages up.
- **Bundles.** Tuning bundles are synthetic: 10 validated-gold pages + 5 high-cosine no-gold distractor pages per bundle, matching the false-positive distribution density-boost surfaces in production. The 30-pair eval uses production bundles straight out of the page-selection algorithm (`unified_selections.json`).

So tuning scores in this section will look *worse* than the 99.3 % / 98.3 % headline numbers in the canonical benchmark further down — that's by design, debugging convention errors against a harder surface surfaces them more cleanly than averaging them away against the easy pairs.

### Prompt sweep on an 8-pair exploration surface

Two shared-prompt variants compared — v0b (the minimal locked baseline) against v0d (v0b plus two extra paragraphs of guidance):

| Variant | What it adds to the base | Total | Per-model |
|---|---|---|---|
| **v0b** | base + bank-null policy (minimal) | **383/400** | Gem 80 / Qwen 80 / DS 79 / Kimi 78 / Mistral 66 |
| v0d | + bank-cash discrimination + unit-abbreviation table | 371/400 | Gem 80 / Qwen 70 / DS 70 / Kimi 72 / Mistral 79 |

**v0d's nudges helped Mistral (+13 cells) but degraded every other model** — Qwen −10, DeepSeek −9, Kimi −6, Gemini ±0. The four "stronger" models lose more cells than Mistral gains. The minimal v0b prompt kept them at or above 78/80 and concentrated residual failures squarely on Mistral.

The lesson isn't *"less prompt is better"* universally — it's that **one shared prompt can't be optimal for all 5 models at once**. A model that doesn't need a nudge can be actively harmed by it. This is the structural argument for per-model prompt optimization, which v1a (next section) picks up.

The bank-null policy stays in v0b because it encodes a real semantic constraint — `ifrs-full:Revenue` and `ifrs-full:ProfitLossFromOperatingActivities` don't apply to banks or insurers, whose income statements use different IFRS tags. Without it, all five models over-extract on bank income statements.

### v0b on the 12-pair evaluation surface

The 12-pair surface is the 8-pair set plus four pairs held out of the prompt sweep — two banks and two SEK-million issuers. It's the surface v1a's DSPy compile uses as train/val, and the baseline that v1a's lift gets measured against.

```
  pair          Gemini    Qwen          DeepSeek    Kimi        Mistral
  ------------- --------  ------------  ----------  ----------  ------------
  nor-1 | eng   10        10            10           9 (-1W)     9 (-1W)
  nor-1 | nor   10        10             9 (-1W)     9 (-1W)     9 (-1W)
  swe-1 | eng   10        10            10          10           0 (-10W)
  swe-1 | swe   10        10            10          10          10
  fin-1 | eng   10        10            10          10          10
  fin-1 | fin   10        10            10          10          10
  swe-2 | eng   10        10            10          10          10
  swe-2 | swe   10        10            10          10           8 (-2H)
  nor-2 | nor   10        10            10          10          10
  fin-2 | fin   10        10            10          10          10
  swe-3 | swe    7 (-3H)   2 (-8M)       5 (-5H)     6 (-4W)     2 (-5W,-3H)
  swe-4 | swe    8 (-1W,-1H) 8 (-1W,-1H) 9 (-1H)     9 (-1W)     0 (-9W,-1H)
  ------------- --------  ------------  ----------  ----------  ------------
  per-model     115/120   110/120       113/120     113/120     88/120
```

`W` = WRONG, `H` = HALLUCINATED, `M` = MISSED. Aggregate: **539/600**.

Sector legend for the labels above — **nor-1 and swe-3 are banks**; **swe-1 and swe-4 are SEK-million issuers** (their income statements declare values in `SEKm`, the unit string at the root of Mistral's failure mode).

**Mistral's 32 wrong cells concentrate on the two SEK-million Swedish reports**: swe-1|eng (10 wrong, all multiplier errors — Mistral reads `SEKm` as SEK-thousand instead of SEK-million), swe-4|swe (9 wrong), swe-3|swe (5 wrong). Three pairs account for 27 of 32 wrong cells. **One well-defined convention error replicated across many cells** — exactly the structural shape Bootstrap demos are best at fixing.

The other models' failures are scattered single-cell judgement calls: the wrong cash-related line on a bank balance sheet (nor-1, swe-3), a prior-year value where the current was intended. No shared root cause across cells.

### What v0 settles for the final benchmark

| Model | Final prompt | Why |
|---|---|---|
| Gemini 2.5 Flash | v0b zero-shot | Already at 115/120 on the harder surface; no convention error to fix |
| Qwen 3.6-27b | v0b zero-shot | Failures are scatter, not convention — Bootstrap inapplicable |
| DeepSeek v4 Flash | v0b zero-shot | Bootstrap was attempted (see v1a) but the optimizer kept the zero-shot program |
| Kimi K2.6 | v0b zero-shot | Same — Bootstrap attempted, zero-shot kept |
| **Mistral Small** | **v1a compiled** (2 demos) | Bootstrap baked the `SEKm = 1_000_000` rule into the prompt → +26 cells |

Four of the five models run v0b zero-shot; only Mistral runs a compiled prompt. The 99.3 % / 98.3 % headlines further down are the same models, same prompts, evaluated on the easier 30-pair surface with production bundles.

## v1a — DSPy `BootstrapFewShotWithRandomSearch`

Applied to the three lagging models (Mistral, DeepSeek, Kimi):

- **7 train / 5 val partition** over the 12-pair surface
- **Teacher = Gemini 2.5 Flash** — perfect traces become demo candidates
- **Strict 10/10 demo acceptance** — only fully-correct teacher traces are eligible; the optimizer never teaches a wrong cell
- **`max_bootstrapped_demos=2`, `num_candidate_programs=6`, `seed=0`**

### Random-search val scores per model (max 50)

```
  seed         -3   -2   -1    0    1    2    3    4    5    best   baseline
  -----------  ---  ---  ---   ---  ---  ---  ---  ---  ---  ----   --------
  demos used   0    0    2     2    1    1    1    1    2
  -----------  ---  ---  ---   ---  ---  ---  ---  ---  ---  ----   --------
  Mistral      28   28   43    41   29   23   42   41   42   43     28
  DeepSeek     46   46   44    45   46   46   44   44   41   46     46
  Kimi         43   43   43    43   43   43   30*  42   40   43     43
```

`*` Kimi seed 3 hit `max_tokens=20000` truncation mid-output (the demo-loaded prompt pushed the reasoning trace past the budget). DSPy's metric correctly ranked it last.

**Mistral lifted +15 val cells.** **DeepSeek and Kimi both saw zero lift** — every demo combination scored at or below their zero-shot baselines. The optimizer correctly selected zero-shot programs as the "compiled" artefact for DS and Kimi, so loading those artefacts is identical to base behaviour.

### Mistral compile delta — SEKm transfer hypothesis confirmed

| pair          | v0b   | v1a   |  Δ   | failure mode resolved                          |
|---------------|------:|------:|-----:|------------------------------------------------|
| nor-1 \| eng    |  9/10 | 10/10 |  +1  | single-cell scatter cleaned up                 |
| swe-1 \| eng    |  0/10 | 10/10 | +10  | SEKm convention (10 multiplier errors)         |
| swe-2 \| swe    |  8/10 | 10/10 |  +2  | 2 hallucinations gone                          |
| swe-3 \| swe    |  2/10 |  7/10 |  +5  | SEKm transfer (residual: bank layout)          |
| swe-4 \| swe    |  0/10 |  8/10 |  +8  | SEKm transfer (residual: 1 wrong pick, 1 hall) |
| **TOTAL**     | 88/120 | 114/120 | **+26** | 73.3% → 95.0% |

A single swe-1|eng demo teaches Mistral the `SEKm → multiplier=1_000_000` convention; the demo *generalises* to the other SEK-million Swedish reports (swe-4|swe, swe-3|swe) without seeing those documents during compile. Zero regressions on the 7 pairs where baseline Mistral was already at 10/10. v1a closes 26 of the 32 baseline error cells.

### Cross-model interpretation — Bootstrap fixes conventions, not judgment

| Model | Failure structure | Demos helped? | Mechanism |
|---|---|:---:|---|
| **Mistral** | One systematic convention error (`SEKm → multiplier=1000`) across many cells, all on Swedish SEK-million reports | **+26 cells** | Single swe-1|eng demo encodes `SEKm = 1_000_000`; pattern is page-format-bound and transfers cleanly |
| **DeepSeek** | Scattered judgment calls: prior-year pick, bank line ambiguity, citation mismatch — no shared root cause | **0** | No single demo captures a general rule applicable to all error cells |
| **Kimi** | Same scatter shape as DS, plus prompt-length sensitivity (one candidate hit `max_tokens` truncation) | **0** | Same reason; demos crowd the context against Kimi's reasoning trace |

The rule of thumb: **Bootstrap is the right tool when a model has one wrong assumption visible in many cells. It is not the right tool for one wrong cell in many places.** Scatter-pattern errors need either an instruction-tuning optimizer (MIPROv2) or per-pair fine-tuning. Whether either is worth running for 4-7 residual cells per model is a cost-vs-marginal-cell question, not a methodology one.

## Provider pinning — reproducibility, not correctness

After v0b and v1a settled the prompt question, a different problem surfaced: cross-session benchmark numbers drifted in ways that within-session 3-run variance checks couldn't catch. Re-running the same compiled artefact on a different day flipped whole documents from correct to wrong — identical digits, but multiplier off by 1000×, and per-call cost changed. The same model slug had been served by a different OpenRouter provider snapshot.

**OpenRouter's default routing swaps provider/quantisation across sessions.** Routing is opaque from the caller's side: the response `provider` field reveals which backend served the request, but the routing decision is made by OpenRouter based on availability, pricing, and load. For benchmark numbers, this means "the model" isn't a stable function — it's an envelope of providers, each potentially serving a different quantisation of the same weights.

### Pinning

Each slug pinned to one OpenRouter provider with `allow_fallbacks=False`. Open-weight models pinned to a known **fp8** endpoint — the disclosed, documentable serving quant — rather than `"unknown"`-quantisation hosts that can't be characterised:

| model | backend | quant |
|---|---|---|
| `google/gemini-2.5-flash` | `google-vertex` | N/A (proprietary) |
| `qwen/qwen3.6-27b` | `deepinfra` | fp8 |
| `deepseek/deepseek-v4-flash` | `novita` | fp8 |
| `mistralai/mistral-small-2603` | `mistral` (first-party) | undisclosed |

Mistral is the exception to the fp8 policy. Its only fp8 host (Venice) empirically degraded output — intermittent format failures (ChatAdapter falling back to JSON-mode mid-bundle), one all-null document, corrupted values with correct multipliers. The first-party `mistral` endpoint (quant undisclosed) was clean across all problem pairs, lifted +24 cells on the residual set, and is honestly reportable as "author-served, quant undisclosed."

### Pinning gives reproducibility, not correctness

Provider-capture (reading `response.provider` from LiteLLM's `ModelResponse`) confirms every call hits the pinned backend. Cross-session routing variance is gone. But pinning doesn't make a borderline scale judgment correct — it makes the *same* wrong-or-right judgment happen every time.

Several SEK-million documents still flip to `×1000` under Qwen on DeepInfra fp8 — now *reproducibly* wrong. The within-company eng-vs-swe split (swe-4|eng OK, swe-4|swe flipped) proves these are genuine model misreads at fp8, not routing noise. The fix for those is more prompt engineering or per-model demos, not a different backend.

## Canonical pinned benchmark — 30 pairs, 3 runs

The headline table, with every backend provider-verified:

| model [variant] | backend | cell-% | doc-% | $/doc (measured) |
|---|---|---:|---:|---:|
| **gemini-2.5-flash** | Google | **99.3** | **93.3** | $0.0079 |
| **deepseek-v4-flash** | Novita fp8 | **98.3** | **90.0** | $0.0033 |
| mistral-small [v1a compiled] | Mistral (author) | 91.3 | 56.7 | $0.0099 |
| qwen3.6-27b | DeepInfra fp8 | 84.0 | 76.7 | $0.0245 |
| mistral-small [v0b base] | Mistral (author) | 56.3 | — | — |

`cell-%` = correct cells / total cells across 30 pairs × 10 metrics × 3 runs (= 900 cells per model-variant). `doc-%` = pairs where all 10 metrics scored CORRECT, out of 30 pairs averaged across 3 runs. `$/doc` is measured per-call OpenRouter spend, including input + output tokens, averaged across the 30 pairs.

A few observations:

- **Gemini Flash and DeepSeek v4 Flash are the cost-accuracy winners.** Gemini leads on accuracy (99.3 cell, 93.3 doc), DeepSeek leads on price ($0.0033/doc).
- **Mistral's v0b → v1a delta (56.3 → 91.3) is the largest single methodology gain in the benchmark.** Two demos baked into the prompt close a 35-percentage-point cell gap. This is the strongest evidence in the benchmark that BootstrapFewShot fits convention-error failure modes.
- **Mistral's doc-% (56.7) lags its cell-% (91.3).** The residual 26 wrong cells cluster in 4-5 documents rather than spreading across 30 — the unfixed scale-flips are concentrated, not distributed. doc-% penalises that pattern; cell-% averages over it.
- **Qwen is the most expensive open-weight model in the slate at fp8** despite being cheap on paper. Its reasoning-trace output (filling 20k+ tokens before the answer block) drives the cost; `max_tokens=60000` is required to avoid mid-output truncation on the 10-metric schema.

## Cost-vs-accuracy frontier

The portfolio claim: small open-weight + RAG sits dramatically left on cost, only slightly down on accuracy, vs flagships on the full document. Quantified:

| pipeline | $/doc | accuracy |
|---|---:|---:|
| DeepSeek + RAG | 0.0033 | 98.3% (measured) |
| Gemini Flash + RAG | 0.0079 | 99.3% (measured) |
| Opus 4.6 + full-doc | 0.944 | ≤100% (granted upper bound, modeled cost) |
| Gemini 2.5 Pro + full-doc | 0.238 | ≤100% (granted upper bound, modeled cost) |

The flagship rows are **modeled**, not measured. The flagships were never run — the credit was reserved for the dev-set sweeps, and the structural point doesn't need a flagship measurement to land. Cost is real (real tokens × list price for each flagship on full documents). Accuracy is *granted* a charitable 100% ceiling: a genuine upper bound, since full documents carry distractor tables (segment / parent-co / prior-year columns) that focused RAG filters out, so a real flagship run on full docs would likely score *below* the 100% ceiling.

### Decomposing the gap

DeepSeek + RAG vs Opus 4.6 + full-document is ~280× cheaper per doc. Decomposing:

| flagship-on-bundle (same 15 pages) | DeepSeek+RAG ratio | Gemini Flash+RAG ratio |
|---|---:|---:|
| vs Opus 4.6 | 38× cheaper | 16× cheaper |
| vs GPT-5.5 | 38× cheaper | 16× cheaper |
| vs Gemini 2.5 Pro | 9.9× cheaper | 4.1× cheaper |

The full-doc advantage = price-gap × token-gap. Opus is ~36× DeepSeek's per-token price; RAG sends 22.7k vs 185.8k tok ≈ 8.2× fewer tokens; 38 × 8.2 ≈ ~290×. **In cost terms, the win is ~⅛ cheaper model, ~⅞ retrieval filtering the document.**

The price-side decomposition is interesting on its own terms: even if RAG hands the flagship the exact 15-page bundle the cheap model gets, the cheap-model + RAG combination is still 16-40× cheaper than the flagship on the same bundle. Retrieval and a small model compound.

## Data-quality note — the en-dash minus

During hallucination triage, 35 of 47 reported "hallucinations" were false positives. Root cause: certain documents typeset negatives with `U+2013` EN DASH (`–22,336`) instead of ASCII `-`. pypdf preserves the character verbatim. The hallucination check kept the prediction's ASCII `-` but the page line canonicalised to digits-only (en-dash stripped from non-digit chars), so a correct, gold-matching negative failed the substring check. Models extracted the right value (sign inferred from context); the guard couldn't verify the minus.

A scale-aware audit of negative-sign typesetting on every gold cell confirmed the set of dash variants used: ASCII `-`, parens `(...)`, and `U+2013`. ASCII and parens were already handled; en-dash was the only gap. The PDF extraction layer now normalises `{U+2013, U+2212, U+2012} → "-"` per line.

Deliberately *not* normalised: soft-hyphen (`U+00AD`), no-break space (`U+00A0`), non-breaking hyphen (`U+2011`), `U+FFFD`. Soft-hyphen is an invisible word-hyphenation artefact and converting it injects spurious `-` into organisation numbers; `U+FFFD` is an ambiguous decode-failure that never represents a minus in this corpus.

## Honest-number caveats

- **Tuned on the same 30 pairs used to evaluate.** The DSPy compile step used a 7/5 train/val partition over a 12-pair subset; the eval set is the full 30 pairs. There's no held-out test set yet. Public numbers should be read as dev-set upper bounds.
- **3-run variance check is within-session only.** Cross-session reproducibility comes from the provider pin; without the pin, OpenRouter's default routing reintroduces variance even on identical prompts. Anyone reproducing the numbers needs the same pin.
- **Bank cell% understates the metric's discriminative weight.** The three banks in the corpus have null `revenue` and `operating_profit` in their ESEF gold (the IFRS concepts don't apply to banks or insurers). The slate's job on those metrics is to return null — a trivial-looking 100% on null cells that nevertheless counts in `cell-%`.
- **Doc-% is harsh and informative.** A doc with 9/10 correct cells fails the doc-% bar; a doc with 10/10 cells passes. This is the right shape for the downstream use case (a user wants every cell on every document right) but it amplifies the cost of any residual scale-flip or wrong-line pick.
