"""Compile a slate model with DSPy BootstrapFewShotWithRandomSearch on the
12-pair tuning surface. Teacher = Gemini, so demos for failure modes the
student can't solve zero-shot (e.g. Mistral x holmen-eng SEKm) make it into
the candidate pool.

PARKED — not part of the operating pipeline (see experiments/README.md). The
operating extraction runs a base model; this is the optimization step that
produced the compiled artefacts. Needs data/cache/tuning_pages.json (rebuild
via experiments/tune_input.py) and the finextract package importable.

Train (7): holmen-eng, holmen-swe, qt_group-eng, qt_group-fin, tele2-eng,
           kongsberg-nor, alma_media-fin
Val   (5): dnb-eng, dnb-nor, tele2-swe, seb-swe, essity-swe

Usage:
    python experiments/compile.py --model mistralai/mistral-small-2603
    python experiments/compile.py --model mistralai/mistral-small-2603 --dry-run
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import dspy

from finextract.evaluation.score import Outcome, score_cell
from finextract.llm.client import lm
from finextract.llm.extract import METRIC_NAMES, PageBundleExtract, format_bundle

TEACHER_MODEL = "google/gemini-2.5-flash"
DATA_ROOT = Path("data/companies")
CACHE_ROOT = Path("data/cache")
COMPILED_DIR = CACHE_ROOT / "dspy_compiled"

TRAIN_PAIRS = [
    ("holmen-2024", "eng"),
    ("holmen-2024", "swe"),
    ("qt_group-2025", "eng"),
    ("qt_group-2025", "fin"),
    ("tele2-2024", "eng"),
    ("kongsberg-2024", "nor"),
    ("alma_media-2025", "fin"),
]
VAL_PAIRS = [
    ("dnb-2024", "eng"),
    ("dnb-2024", "nor"),
    ("tele2-2024", "swe"),
    ("seb-2024", "swe"),
    ("essity-2024", "swe"),
]

# pair_key -> (gold, pages_by_no) for the metric closure, keeping dspy.Example
# objects free of bulky payload so saved demos serialise cleanly.
PAIR_INDEX: dict[str, tuple[dict, dict[int, dict]]] = {}


class BundleProgram(dspy.Module):
    """Wraps PageBundleExtract as a Module so the compiled artefact (with demos)
    and the base zero-shot version share one save/load path, and so student and
    teacher have matching predictor structure during bootstrap."""

    def __init__(self):
        super().__init__()
        self.predict = dspy.Predict(PageBundleExtract)

    def forward(self, **kwargs):
        return self.predict(**kwargs)


def _load_pair(folder: str, lang: str) -> tuple[str, dict[int, dict]]:
    sel = json.loads((CACHE_ROOT / "tuning_pages.json").read_text(encoding="utf-8"))["selections"]
    entry = sel[f"{folder}|{lang}"]
    chosen = sorted(set(entry["gold"] + entry["noise"]))
    pages_data = json.loads((DATA_ROOT / folder / f"pages_{lang}.json").read_text(encoding="utf-8"))
    pages_by_no = {p["page_no"]: p for p in pages_data["pages"]}
    return format_bundle([pages_by_no[n] for n in chosen]), pages_by_no


def _load_gold(folder: str) -> dict:
    return json.loads((DATA_ROOT / folder / "json_small.json").read_text(encoding="utf-8"))


def _make_example(folder: str, lang: str) -> dspy.Example:
    bundle, pages_by_no = _load_pair(folder, lang)
    key = f"{folder}|{lang}"
    PAIR_INDEX[key] = (_load_gold(folder), pages_by_no)
    return dspy.Example(bundle_text=bundle, pair_key=key).with_inputs("bundle_text")


def score_metric(example, pred, trace=None):
    """Per-cell CORRECT count out of 10. In trace mode (demo acceptance),
    require a perfect 10/10 — partial demos would teach wrong cells."""
    gold, pages_by_no = PAIR_INDEX[example.pair_key]
    gold_currency = gold.get("currency")
    correct = 0
    for m in METRIC_NAMES:
        fact = getattr(pred, m, None)
        if fact is None:
            pred_dict = None
            line_text = None
        else:
            pred_dict = {"value": fact.value, "multiplier": fact.multiplier, "currency": fact.currency}
            page_obj = pages_by_no.get(fact.page)
            if page_obj and 1 <= fact.line <= len(page_obj["lines"]):
                line_text = page_obj["lines"][fact.line - 1]
            else:
                line_text = None
        if score_cell(pred_dict, gold.get(m), gold_currency, line_text) == Outcome.CORRECT:
            correct += 1
    if trace is not None:
        return correct == len(METRIC_NAMES)
    return correct


class _TeacherProgram(BundleProgram):
    """BundleProgram bound to a fixed teacher LM via dspy.context — matches the
    student's predictor structure so bootstrap's structural check passes, while
    routing its own forward() calls through the teacher LM."""

    def __init__(self, teacher_lm: dspy.LM):
        super().__init__()
        self._lm = teacher_lm

    def forward(self, **kwargs):
        with dspy.context(lm=self._lm):
            return self.predict(**kwargs)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", required=True, help="OpenRouter model slug for the student")
    parser.add_argument("--teacher", default=TEACHER_MODEL, help="OpenRouter model slug for the teacher")
    parser.add_argument("--max-demos", type=int, default=2)
    parser.add_argument("--num-candidates", type=int, default=6)
    parser.add_argument("--dry-run", action="store_true",
                        help="build train/val and print partitioning, skip compile")
    args = parser.parse_args()

    trainset = [_make_example(*p) for p in TRAIN_PAIRS]
    valset = [_make_example(*p) for p in VAL_PAIRS]
    print(f"  student={args.model}  teacher={args.teacher}")
    print(f"  train={len(trainset)} pairs  val={len(valset)} pairs")
    print(f"  max_bootstrapped_demos={args.max_demos}  num_candidate_programs={args.num_candidates}")

    if args.dry_run:
        print("\n  --dry-run: skipping compile")
        return

    dspy.configure(lm=lm(args.model))
    student = BundleProgram()
    teacher = _TeacherProgram(lm(args.teacher))

    optimizer = dspy.BootstrapFewShotWithRandomSearch(
        metric=score_metric,
        max_bootstrapped_demos=args.max_demos,
        max_labeled_demos=0,
        num_candidate_programs=args.num_candidates,
        num_threads=1,
    )
    compiled = optimizer.compile(student, teacher=teacher, trainset=trainset, valset=valset)

    COMPILED_DIR.mkdir(parents=True, exist_ok=True)
    out_path = COMPILED_DIR / f"{args.model.replace('/', '-')}.json"
    compiled.save(str(out_path))
    print(f"\n  wrote {out_path}")


if __name__ == "__main__":
    main()
