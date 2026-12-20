"""The paired contamination delta — exposed-train probe minus test-split pilot.

    python -m analysis.paired_contamination_delta
    python -m analysis.paired_contamination_delta --contrast sonnet55-cc2025   # the same probes, Sonnet 5.5
    python -m analysis.paired_contamination_delta --contrast sonnet55-cc2026   # the train-2026 pilot

This is the number both contamination probes exist to produce: **ΔBA = BA(exposed
train-2025 pairs) − BA(contamination-protected test-split pairs)**, same detector, same
arm, cluster bootstrap on both sides. A positive delta is consistent with contamination
inflating measured performance; an interval covering zero means the data does not
support that claim at this sample size.

It exists as a module rather than an ad-hoc script so that every number appearing in a
table is traceable to code. Draw 1's delta was first computed by calling `delta_with_ci`
by hand; this reproduces that figure and computes draw 2's the same way, so the two are
comparable by construction rather than by assertion.

**Three things it reports that a single delta would hide:**

* **Both scopes, S3 and S1.** S3 (three classes) is the headline; S1 is reported beside
  it because draw 1's *only* interval excluding zero was S3, and a reader who sees one
  scope cannot tell whether that was robust. S2 (gold `not_mentioned` dropped) has been
  removed; it was the headline when the two draws were first scored.
* **Draw 2 twice**: over all 300, and over the 280 with the neighbour-bin top-up filtered
  out. If those two disagree, the weakened length match is doing the work and the 280
  figure is the defensible one.
* **Parse failures per side**, since a stratum above 5% is void and they are excluded
  from metrics rather than counted as errors.

The intervals are not independent between draws. Draw 1 and draw 2 share 81% of their
claims (the pool held only 40 unused ones), so agreement between them is largely expected
by construction and is weak evidence of robustness; see
`analysis/ceiling_contamination_draw2.py`. Disagreement is the informative outcome.

Makes no API call; reads committed predictions and item files only.
"""

from __future__ import annotations

import argparse
import json
import logging
from pathlib import Path
from typing import Any, Final, Sequence

from src.artifacts import read_items
from src.parse import UNSURE
from src.schema import GOLD_3CLASS
from src.score import (
    SCOPES,
    SEED,
    Interval,
    _balanced_accuracy,
    _confusion,
    delta_with_ci,
    select_scope,
)

logger = logging.getLogger(__name__)

__all__ = ["SETS", "compare", "load_predictions", "scored_triples"]

PILOT_ITEMS: Final[Path] = Path("items/items_pilot.jsonl")

#: The test-split reference: the pilot's ClimateCheck half under the same arm. Both
#: probes are compared against this, which is what makes them comparable to each other.
PILOT_PRED: Final[Path] = Path(
    "results/predictions/predictions_20260804T204759Z_condA_reasoning_max.jsonl")

#: (label, item file, predictions file, keep-only-exactly-length-matched)
SETS: Final[tuple[tuple[str, Path, Path, bool], ...]] = (
    ("draw 1",
     Path("items/items_contamination_cc2025.jsonl"),
     Path("results/predictions/predictions_20260810T190526Z_condA_reasoning_max.jsonl"),
     False),
    ("draw 2, all 300",
     Path("items/items_contamination_cc2025_draw2.jsonl"),
     Path("results/predictions/predictions_20260811T202136Z_condA_reasoning_max.jsonl"),
     False),
    ("draw 2, 280 ex-topup",
     Path("items/items_contamination_cc2025_draw2.jsonl"),
     Path("results/predictions/predictions_20260811T202136Z_condA_reasoning_max.jsonl"),
     True),
)


#: The named contrasts. The default is the two-draw comparison above, byte-for-byte.
#: `sonnet55-cc2026` sets raw Sonnet 5.5 on the train-2026 pilot (labels public 2025-12-15)
#: against the same configuration's mirror run 1, scientific half. The reference is always
#: cut to `benchmark == "climatecheck"`, which on the mirror drops its 36 CovidQA rows:
#: they are filed under TRIVIA+ and have no counterpart in a ClimateCheck train draw.
#: `sonnet55-cc2025` is the default's items (both train-2025 draws, the original pilot's
#: ClimateCheck half) under raw Sonnet 5.5, original prompt, effort_high: the probes re-run on a
#: detector the paper reports, against that configuration's own original-pilot run.
CONTRASTS: Final[dict[str, dict[str, Any]]] = {
    "nemotron-cc2025": {
        "title": "Paired ΔBA — exposed train-2025 probe minus contamination-protected test pilot",
        "detector": "Nemotron 3 Ultra / reasoning_max on both sides",
        "reference_items": PILOT_ITEMS,
        "reference_predictions": PILOT_PRED,
        "reference_label": "pilot reference",
        "columns": ("BA probe", "BA pilot"),
        "sets": SETS,
        "check_same_config": False,
        "notes": (
            "  ! The two draws share 81% of their claims (the pool held only 40 unused",
            "    ones), so agreement between them is expected by construction and is WEAK",
            "    evidence of robustness. Disagreement is the informative outcome.",
            "  ! Both deltas are UPPER BOUNDS on contamination inflation: test labels are",
            "    noisier (kappa 0.66 vs train 0.73) and test pairs were competition-pooled",
            "    while train pairs are organiser-retrieved at <=5 per claim.",
        ),
    },
    "sonnet55-cc2026": {
        "title": "Paired ΔBA — exposed train-2026 pilot minus the mirror's test-split ClimateCheck rows",
        "detector": "Sonnet 5.5 (claude-sonnet-5-5-cc) / effort_high on both sides",
        "reference_items": Path("items/items_mirror_pilot_scientific.jsonl"),
        "reference_predictions": Path(
            "results/predictions/predictions_20260928T203019Z_condA_effort_high.jsonl"),
        "reference_label": "mirror reference (ClimateCheck rows)",
        "columns": ("BA train", "BA test"),
        "sets": (
            ("train 2026",
             Path("items/items_contamination_cc2026.jsonl"),
             Path("results/predictions/predictions_20260930T214925Z_condA_effort_high.jsonl"),
             False),
        ),
        "check_same_config": True,
        "notes": (
            "  ! An UPPER BOUND on contamination inflation: train pairs are",
            "    organiser-retrieved at <=5 per claim and annotated at kappa 0.73, test pairs",
            "    were competition-pooled at kappa 0.66, and 7% of train claims mix supported",
            "    and contradicted abstracts against 20% of the mirror's.",
            "  ! It reads as exposure only if Sonnet 5.5's training data runs past",
            "    2025-12-15 (train labels public) and stops before 2026-06-19 (test labels).",
        ),
    },
    "sonnet55-cc2025": {
        "title": "Paired ΔBA — exposed train-2025 probes minus the original pilot's test-split ClimateCheck half",
        "detector": "Sonnet 5.5 (claude-sonnet-5-5-cc) / effort_high on both sides",
        "reference_items": PILOT_ITEMS,
        "reference_predictions": Path(
            "results/predictions/predictions_20261005T160540Z_condA_effort_high.jsonl"),
        "reference_label": "pilot reference",
        "columns": ("BA probe", "BA pilot"),
        "sets": (
            ("draw 1",
             Path("items/items_contamination_cc2025.jsonl"),
             Path("results/predictions/predictions_20261017T181054Z_condA_effort_high.jsonl"),
             False),
            ("draw 2, all 300",
             Path("items/items_contamination_cc2025_draw2.jsonl"),
             Path("results/predictions/predictions_20261017T181412Z_condA_effort_high.jsonl"),
             False),
            ("draw 2, 280 ex-topup",
             Path("items/items_contamination_cc2025_draw2.jsonl"),
             Path("results/predictions/predictions_20261017T181412Z_condA_effort_high.jsonl"),
             True),
        ),
        "check_same_config": True,
        "notes": (
            "  ! The default contrast's items, so the same caveats: the two draws share 81% of",
            "    their claims, and both deltas are UPPER BOUNDS (test labels noisier, kappa 0.66",
            "    vs train 0.73; test pairs competition-pooled, train pairs organiser-retrieved",
            "    at <=5 per claim).",
            "  ! Sonnet 5.5's cutoff (June 2026) is after the train labels (2025-04-01) and in",
            "    the same month as the test labels (2026-06-19): the test side may not be unseen.",
            "  ! The pilot reference ran on the Max seat (2026-10-05), the probes on Team",
            "    (2026-10-17); same CLI 2.1.286, model, prompt and arm.",
        ),
    },
}

#: The manifest fields that must agree for two runs to differ in their items alone.
SAME_CONFIG_FIELDS: Final[tuple[str, ...]] = (
    "model_key", "provider", "prompt_condition", "sub_condition", "prompt_sha256")


def _same_config(reference: Path, probe: Path) -> None:
    """Refuse a contrast whose two runs differ in anything but their items."""
    def manifest(pred: Path) -> dict[str, Any]:
        run_id = pred.stem.removeprefix("predictions_")
        return json.loads(Path("manifest", f"{run_id}.json").read_text(encoding="utf-8"))
    a, b = manifest(reference), manifest(probe)
    diff = {f: (a.get(f), b.get(f)) for f in SAME_CONFIG_FIELDS if a.get(f) != b.get(f)}
    if diff:
        raise ValueError(f"{reference.name} and {probe.name} differ in {diff}; the contrast would "
                         f"measure the configuration, not the items")


def load_predictions(path: Path) -> dict[str, dict[str, Any]]:
    return {r["item_id"]: r for r in (
        json.loads(line) for line in path.read_text(encoding="utf-8").splitlines()
        if line.strip())}


def scored_triples(
    items: Sequence[dict[str, Any]], preds: dict[str, dict[str, Any]]
) -> tuple[list[tuple[str, str, str]], int, int]:
    """``(gold, pred, cluster)`` for scored items, the parse-failure count, and the
    declared-`unsure` count.

    Parse failures are **excluded from metrics and reported separately**:
    `pred_3class` carries the literal ``"parse_failure"``, which is not a label and must
    never be scored as one.

    `unsure` is excluded too, and it is counted separately rather than added to the
    failures. One combined number is wrong on a condition-`UN` run: every abstention
    would inflate the parse-failure rate, so an arm that abstained on more than 5% of
    a stratum would be marked VOID (a banner printed into the published markdown),
    attributing a deliberate answer to the error path. The three buckets are never summed.
    """
    triples: list[tuple[str, str, str]] = []
    failures = 0
    unsure = 0
    for item in items:
        record = preds.get(item["item_id"])
        if record is None:
            continue
        pred = record.get("pred_3class")
        if pred == UNSURE:
            unsure += 1
            continue
        if pred not in GOLD_3CLASS:
            failures += 1
            continue
        triples.append((item["gold_3class"], pred, item["cluster_id"]))
    return triples, failures, unsure


def _project(
    triples: Sequence[tuple[str, str, str]], scope: str
) -> tuple[tuple[list[str], list[str], list[str]], list[str]]:
    """Project onto a scope, keeping cluster ids aligned with the rows.

    Every scope keeps every row (S2, the one scope that dropped rows on gold, was removed),
    so the cluster list is the triples' own; the check below still guards the alignment.
    """
    pairs = [(g, p) for g, p, _ in triples]
    clusters = [c for _, _, c in triples]
    gold, pred, labels = select_scope(pairs, scope)
    if len(gold) != len(clusters):  # pragma: no cover - guards a silent misalignment
        raise AssertionError(
            f"{scope}: {len(gold)} scored rows against {len(clusters)} cluster ids")
    return (gold, pred, clusters), labels


def _metric(gold: Sequence[str], pred: Sequence[str],
            labels: Sequence[str]) -> float:
    return _balanced_accuracy(_confusion(gold, pred, labels))


def _ba(triples: Sequence[tuple[str, str, str]], scope: str) -> float:
    (gold, pred, _), labels = _project(triples, scope)
    return _metric(gold, pred, labels)


def compare(*, seed: int = SEED, resamples: int | None = None,
            contrast: str = "nemotron-cc2025") -> dict[str, Any]:
    """Compute every (set × scope) delta against the contrast's test-split reference."""
    config = CONTRASTS[contrast]
    if config["check_same_config"]:
        for _, _, preds_path, _ in config["sets"]:
            _same_config(config["reference_predictions"], preds_path)
    pilot_items = [i for i in read_items(config["reference_items"])
                   if i["benchmark"] == "climatecheck"]
    pilot_triples, pilot_failures, pilot_unsure = scored_triples(
        pilot_items, load_predictions(config["reference_predictions"]))

    out: dict[str, Any] = {
        "seed": seed,
        "pilot_reference": {
            "predictions": str(config["reference_predictions"]),
            "n_items": len(pilot_items),
            "n_scored": len(pilot_triples),
            "parse_failures": pilot_failures,
            # 0 on every condition-A run; its own key, never added above.
            "n_unsure": pilot_unsure,
        },
        "sets": [],
    }

    for name, items_path, preds_path, exclude_topup in config["sets"]:
        items = read_items(items_path)
        if exclude_topup:
            items = [i for i in items
                     if not i["strata"].get("topup_from_neighbour_bin")]
        triples, failures, n_unsure = scored_triples(
            items, load_predictions(preds_path))

        entry: dict[str, Any] = {
            "name": name,
            "items": str(items_path),
            "predictions": str(preds_path),
            "excludes_topup": exclude_topup,
            "n_items": len(items),
            "n_scored": len(triples),
            "parse_failures": failures,
            "parse_failure_rate": failures / max(len(items), 1),
            # Its own key and its own rate. Never added into
            # `parse_failure_rate` above: that rate is what the 5% void rule judges,
            # and an abstention is a successful forced tool call.
            "n_unsure": n_unsure,
            "unsure_rate": n_unsure / max(len(items), 1),
            "scopes": {},
        }
        for scope in SCOPES:
            a, labels = _project(triples, scope)
            b, _ = _project(pilot_triples, scope)
            kwargs: dict[str, Any] = {"seed": seed}
            if resamples is not None:
                kwargs["resamples"] = resamples
            interval: Interval = delta_with_ci(a, b, labels, _metric, **kwargs)
            entry["scopes"][scope] = {
                "ba_probe": _ba(triples, scope),
                "ba_pilot": _ba(pilot_triples, scope),
                "delta": interval.point,
                "ci_lo": interval.lo,
                "ci_hi": interval.hi,
                "se": interval.se,
                "excludes_zero": interval.lo > 0 or interval.hi < 0,
            }
        out["sets"].append(entry)
    return out


def render(result: dict[str, Any], contrast: str = "nemotron-cc2025") -> str:
    config = CONTRASTS[contrast]
    probe_col, ref_col = config["columns"]
    lines = [
        config["title"],
        f"{config['detector']} · cluster bootstrap · seed {result['seed']}",
        "",
        f"  {config['reference_label']}: scored {result['pilot_reference']['n_scored']} of "
        f"{result['pilot_reference']['n_items']}, "
        f"{result['pilot_reference']['parse_failures']} parse failures",
    ]
    for entry in result["sets"]:
        lines.append(f"  {entry['name']:22s} scored {entry['n_scored']:3d} of "
                     f"{entry['n_items']:3d}, {entry['parse_failures']} parse failures "
                     f"({entry['parse_failure_rate']:.1%})")
    lines += ["", f"  {'set':22s} {'scope':5s} {probe_col:>9s} {ref_col:>9s} "
                  f"{'dBA':>8s}  95% CI"]
    for entry in result["sets"]:
        for scope, s in entry["scopes"].items():
            star = "  <- excludes zero" if s["excludes_zero"] else ""
            lines.append(
                f"  {entry['name']:22s} {scope:5s} {s['ba_probe']:9.3f} "
                f"{s['ba_pilot']:9.3f} {s['delta']:+8.3f}  "
                f"[{s['ci_lo']:+.3f}, {s['ci_hi']:+.3f}]{star}")
    lines += ["", *config["notes"]]
    return "\n".join(lines) + "\n"


def _main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--seed", type=int, default=SEED)
    parser.add_argument("--resamples", type=int, default=None,
                        help="bootstrap resamples; defaults to score.py's 10,000")
    parser.add_argument("--contrast", default="nemotron-cc2025", choices=sorted(CONTRASTS),
                        help="which exposed/protected pair (default: the two train-2025 draws)")
    parser.add_argument("--json-out", default=None,
                        help="also write the raw numbers to this path")
    args = parser.parse_args(argv)

    logging.basicConfig(level=logging.WARNING,
                        format="%(levelname)s %(name)s: %(message)s")
    result = compare(seed=args.seed, resamples=args.resamples, contrast=args.contrast)
    print(render(result, args.contrast))
    if args.json_out:
        from src.artifacts import write_text_retry

        write_text_retry(Path(args.json_out),
                         json.dumps(result, indent=2, sort_keys=True) + "\n")
        print(f"  wrote {args.json_out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(_main())
