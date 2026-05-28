from __future__ import annotations

from finextract.rag.features import page_features, percentile_rank
from finextract.rag.retrieve import top_k

TOP_N = 50  # cosine candidates fetched per metric before boosting

# Stage 1 — density-boost fusion (locked).
LAM = 1.25
WD = 0.45
WN = 0.40
WC = 0.15
K_POOL = 10  # boosted candidates kept per metric

# Stage 2 — coverage selection (locked).
K_BUDGET = 15
TAU = 1
ALPHA = 0.5
CAP = 2


def page_density(pages: list[dict]) -> dict[int, dict]:
    """Per-page boost signals with within-document percentile ranks — "denser
    than the rest of THIS document" is the invariant, so ranks are per-doc."""
    raw = [(p["page_no"], page_features(p["lines"])) for p in pages]
    digit_pct = percentile_rank([f["digit_ratio"] for _, f in raw])
    num_pct = percentile_rank([f["num_tokens"] for _, f in raw])
    return {
        page_no: {"digit_pct": dp, "num_pct": npc, "ccy_flag": 1 if f["ccy_hits"] >= 1 else 0}
        for (page_no, f), dp, npc in zip(raw, digit_pct, num_pct)
    }


def density_boost(
    candidates: list[tuple[int, float]],
    density: dict[int, dict],
    k_pool: int = K_POOL,
    lam: float = LAM,
    w_d: float = WD,
    w_n: float = WN,
    w_c: float = WC,
) -> list[tuple[int, float]]:
    """Stage 1: rerank one metric's cosine candidates, keep the top k_pool.
    Cosine is min-max normalized within the candidate set so it is comparable
    to the boost; score = cosine_norm + lam * (w_d*digit + w_n*num + w_c*ccy)."""
    if not candidates:
        return []
    cosines = [c for _, c in candidates]
    lo, hi = min(cosines), max(cosines)
    span = (hi - lo) or 1.0
    scored: list[tuple[int, float]] = []
    for page_no, cos in candidates:
        cnorm = (cos - lo) / span
        f = density.get(page_no, {"digit_pct": 0, "num_pct": 0, "ccy_flag": 0})
        boost = w_d * f["digit_pct"] + w_n * f["num_pct"] + w_c * f["ccy_flag"]
        scored.append((page_no, cnorm + lam * boost))
    scored.sort(key=lambda x: -x[1])
    return scored[:k_pool]


def cover_metrics(
    metric_pools: dict[str, list[tuple[int, float]]],
    target_metrics: list[str],
    k_budget: int = K_BUDGET,
    tau_rank: int = TAU,
    alpha: float = ALPHA,
    cap: int = CAP,
) -> list[int]:
    """Stage 2: weighted greedy max-coverage with `alpha`-decay and optional
    `cap` on per-page contributions; always fills k_budget.

    Each metric starts with `need[m] = 1.0`. For the next pick, a page p's
    contributions are `{need[m] · boosted_m(p) : m in p's pools}`. The score
    is the sum of the top-`cap` contributions (or all of them when cap=0).
    After picking p, every metric m where rank_m(p) ≤ tau_rank has
    `need[m] *= alpha`.

    The cap limits dominance of broad pages that appear in many metric pools.
    A page rank-1 in 7 metrics gets 7 strong contributions; capped at 3, it
    keeps only its top-3. A narrow page in 3 metric pools is unaffected.
    """
    rank_of: dict[str, dict[int, int]] = {}
    score_of: dict[str, dict[int, float]] = {}
    candidates: set[int] = set()
    for m in target_metrics:
        pool = metric_pools.get(m, [])
        rank_of[m] = {p: i + 1 for i, (p, _) in enumerate(pool)}
        score_of[m] = {p: s for p, s in pool}
        candidates.update(rank_of[m].keys())

    selected: list[int] = []
    need: dict[str, float] = {m: 1.0 for m in target_metrics}

    while len(selected) < k_budget:
        best_page: int | None = None
        best_key: tuple | None = None
        for p in candidates:
            if p in selected:
                continue
            contribs: list[tuple[float, float]] = []
            for m in target_metrics:
                s = score_of[m].get(p, 0.0)
                if s > 0:
                    contribs.append((need[m] * s, s))
            if not contribs:
                continue
            contribs.sort(reverse=True)
            keep = contribs[:cap] if cap > 0 else contribs
            decayed = sum(d for d, _ in keep)
            raw = sum(r for _, r in keep)
            key = (decayed, raw, -p)
            if best_key is None or key > best_key:
                best_key = key
                best_page = p
        if best_page is None or best_key[0] <= 0.0:
            break  # no remaining candidate adds any (decayed) value
        selected.append(best_page)
        for m in target_metrics:
            if rank_of[m].get(best_page, 10**9) <= tau_rank:
                need[m] *= alpha

    return selected


def select_pages(cur, query_embs, pages, target_metrics, company, year, lang) -> list[int]:
    """Live two-stage selection for one (company, year, lang): density_boost
    each metric's pgvector top-TOP_N to a top-K_POOL pool, then cover_metrics
    over the pools. `query_embs` maps (lang, metric) -> query embedding."""
    density = page_density(pages)
    pools = {
        m: density_boost(top_k(cur, query_embs[(lang, m)], company, year, lang, TOP_N), density)
        for m in target_metrics
    }
    return cover_metrics(pools, target_metrics)
