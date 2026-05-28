from __future__ import annotations

from langdetect import DetectorFactory, detect

# Seed makes langdetect's randomized n-gram sampler reproducible across runs.
DetectorFactory.seed = 0

# ISO 639-1 → corpus 3-letter codes. Norwegian Bokmål/Nynorsk both map to nor.
_ISO_MAP = {"en": "eng", "fi": "fin", "sv": "swe", "no": "nor", "nb": "nor", "nn": "nor"}


def detect_lang(text: str) -> str:
    """Return one of eng/fin/swe/nor for the given text. Raises ValueError with
    the detected ISO code if the language isn't in the supported set —
    extending support also needs query strings in rag/queries.py."""
    iso = detect(text)
    try:
        return _ISO_MAP[iso]
    except KeyError as e:
        raise ValueError(
            f"detected language {iso!r} not in supported set "
            f"{sorted(set(_ISO_MAP.values()))}"
        ) from e
