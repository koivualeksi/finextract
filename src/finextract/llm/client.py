from __future__ import annotations

import os

import dspy
from dotenv import load_dotenv

load_dotenv()

OPENROUTER_BASE = "https://openrouter.ai/api/v1"


# Reasoning-trace models need extra headroom: Qwen3.6-27b on the 10-metric
# bundle schema fills the 20k output budget with reasoning_content before
# emitting any answer.
MAX_TOKENS_OVERRIDES = {
    "qwen/qwen3.6-27b": 60000,
}

# Pin each slug to one OpenRouter provider + quantization (allow_fallbacks=False)
# for cross-session reproducibility. Default routing swaps provider/quant between
# sessions; Qwen/Mistral then flip whole-document scale judgments (x1000 vs x1e6).
#
# Open-weight models are pinned to a known fp8 endpoint — the realistic, disclosed
# serving quant — so the benchmark is reproducible and documentable, avoiding
# "unknown"-quant hosts whose precision can't be characterised. Gemini is
# proprietary single-backend (quant N/A); pinned to Google for form.
#
# Mistral is the exception: its only fp8 host (Venice) empirically degraded
# output (intermittent ChatAdapter parse failures, an all-null doc, corrupted
# values). The first-party `mistral` endpoint (quant undisclosed) is clean, so
# Mistral is pinned there despite the undisclosed quant — "author-served, quant
# undisclosed" is itself honestly reportable.
PROVIDER_PIN = {
    "google/gemini-2.5-flash": {"order": ["google-vertex"], "allow_fallbacks": False},
    "qwen/qwen3.6-27b": {"order": ["deepinfra"], "allow_fallbacks": False, "quantizations": ["fp8"]},
    "deepseek/deepseek-v4-flash": {"order": ["novita"], "allow_fallbacks": False, "quantizations": ["fp8"]},
    "mistralai/mistral-small-2603": {"order": ["mistral"], "allow_fallbacks": False},
}


def lm(model: str, max_tokens: int | None = None, timeout: int = 180,
       pin_provider: bool = True, **kwargs) -> dspy.LM:
    """DSPy LM for an OpenRouter model slug, e.g. 'google/gemini-2.5-flash'.

    max_tokens defaults to 20000 (LiteLLM's 4000 truncates reasoning models
    mid-output) with per-model overrides in MAX_TOKENS_OVERRIDES. pin_provider
    pins the slug to its PROVIDER_PIN backend with allow_fallbacks=False, so a
    run always hits the same provider/quantization — required for reproducible
    benchmark numbers. timeout=180s prevents indefinite hangs on stalled
    requests (LiteLLM has no default timeout).

    DSPy's default adapter (ChatAdapter) is load-bearing — JSONAdapter
    silently returns empty content on Qwen via OpenRouter.
    """
    api_key = os.environ["OPENROUTER_API_KEY"]
    if max_tokens is None:
        max_tokens = MAX_TOKENS_OVERRIDES.get(model, 20000)
    pin = PROVIDER_PIN.get(model) if pin_provider else None
    if pin:
        extra_body = dict(kwargs.pop("extra_body", {}))
        extra_body["provider"] = dict(pin)
        kwargs["extra_body"] = extra_body
    return dspy.LM(
        f"openrouter/{model}",
        api_key=api_key,
        api_base=OPENROUTER_BASE,
        max_tokens=max_tokens,
        timeout=timeout,
        **kwargs,
    )
