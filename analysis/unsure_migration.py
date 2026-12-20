"""Where `not_mentioned` goes when the detector is allowed to say `unsure`.

    python -m analysis.unsure_migration --unsure results/predictions/predictions_<run>.jsonl

**This is the deliverable of condition `UN`, not the balanced accuracy.** The over-call check
has measured on every arm this project has run that the detector over-calls
`not_mentioned`, and an over-call *rate* cannot say why. Two mechanisms are
indistinguishable inside it:

1. the detector read the source, understood it, and found it genuinely silent, which is
   what the verdict `not_mentioned` is *for*; or
2. the detector could not work out how the two texts relate, and `not_mentioned` was the
   nearest thing to *"I don't know"* a three-value enum offers. A **scapegoat**.

Condition `UN` adds the fourth option. This module measures what migrated into it, and
whether the migrating items are the ones the baseline was getting wrong.

**The noise floor is not optional, and it is printed beside every migration figure.**
This endpoint is not deterministic at `temperature 0`: two greedy condition-A
`reasoning_max` runs of the identical configuration on these identical 600 items disagree
on a measurable share of verdicts. **A migration smaller than that floor is not a
finding**, and no movement may be attributed to the fourth option that re-asking the same
prompt would have produced anyway. The floor is computed here from the two committed
baselines rather than quoted from an earlier record.

**The BA comparison is deliberately the last section, and it is not a like-for-like
accuracy.** Condition `UN` is scored on a smaller, self-selected set: the items that
left are the ones the model said it could not judge. So the baseline is recomputed **on
that same remainder** beside its own full 600: the gap between those two baseline figures
is how much of any apparent `UN` gain is simply the hard items leaving, and it is
reported explicitly rather than left for the reader to infer.

Reads committed predictions only. Makes no API call.
"""

from __future__ import annotations

import argparse
import json
import logging
from collections import Counter
from math import comb
from pathlib import Path
from typing import Any, Final, Sequence

import numpy as np

from analysis.replicate_delta_ci import (
    METRICS, _codes, _matrix, load_predictions, mcnemar_exact_two_sided,
    paired_cluster_delta_ci,
)
from src.artifacts import configure_console, read_items
from src.parse import PARSE_FAILURE, UNSURE
from src.paths import comparison_json, comparison_md
from src.schema import GOLD_3CLASS
from src.score import (
    BOOTSTRAP_RESAMPLES, SCOPES, SEED, Interval, length_band, score_cell, select_scope,
)

logger = logging.getLogger(__name__)

__all__ = [
    "baseline_accuracy_split",
    "compare",
    "migration_matrix",
    "noise_floor",
    "render",
    "scapegoat",
    "unsure_breakdown",
]

PILOT_ITEMS: Final[Path] = Path("items/items_pilot.jsonl")

#: The condition-A `reasoning_max` run condition `UN` is paired against — same model,
#: same arm, same items, same greedy decoding.
BASELINE: Final[Path] = Path(
    "results/predictions/predictions_20260804T204759Z_condA_reasoning_max.jsonl")

#: The re-ask of that same configuration, 11 days later. It exists here for exactly one
#: purpose: it is the only way to know how much of any movement is the endpoint rather
#: than the fourth verdict.
REPLICATE: Final[Path] = Path(
    "results/predictions/predictions_20260815T131025Z_condA_reasoning_max.jsonl")

JSON_STEM: Final[str] = "unsure_migration_nemotron_600"
MD_STEM: Final[str] = "unsure-condition-analysis"

_LABELS: Final[tuple[str, ...]] = tuple(GOLD_3CLASS)
_UN_LABELS: Final[tuple[str, ...]] = (*GOLD_3CLASS, UNSURE)
_BENCHMARKS: Final[tuple[str, ...]] = ("climatecheck", "triviaplus", "pooled")

#: No S2 (intrinsic only, gold not_mentioned dropped); S3 is the headline.
_SCOPE_NAME: Final[dict[str, str]] = {
    "S1": "S1 binary, all classes",
    "S3": "S3 native 3-class (headline)",
}


# ---------------------------------------------------------------------------------
# loading, and refusing to score a partial join
# ---------------------------------------------------------------------------------
def _verdict(record: dict[str, Any] | None) -> str | None:
    """The scored 3-class verdict, or ``None`` when the run did not score this item.

    A parse failure, a client error, a missing row **and a declared `unsure`** all return
    ``None``: none of them is a verdict. They are counted separately everywhere in
    this module; this function exists only to answer "is there a verdict here".
    """
    if record is None:
        return None
    pred = record.get("pred_3class")
    return pred if pred in _LABELS else None


def _un_verdict(record: dict[str, Any] | None) -> str | None:
    """The condition-`UN` answer, which may legitimately be ``unsure``.

    ``None`` only for a genuine non-answer: a parse failure, a client error or a missing
    row. Never ``None`` for `unsure`: that is the whole point of the arm.
    """
    if record is None:
        return None
    pred = record.get("pred_3class")
    return pred if pred in _UN_LABELS else None


def paired_rows(
    items_path: Path, baseline_path: Path, replicate_path: Path, unsure_path: Path
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    """One row per item, carrying all three runs' answers, plus the join accounting.

    **Refuses rather than scoring a partial join.** Every figure in this module is a
    difference between runs over the same items, so a run that covers 253 of 600 items
    would produce a plausible table describing a different population. A run that exits
    0 is not evidence that every item was attempted.
    """
    items = list(read_items(items_path))
    baseline = load_predictions(baseline_path)
    replicate = load_predictions(replicate_path)
    unsure = load_predictions(unsure_path)

    item_ids = {i["item_id"] for i in items}
    problems: list[str] = []
    for name, preds, path in (("baseline", baseline, baseline_path),
                              ("replicate", replicate, replicate_path),
                              ("unsure", unsure, unsure_path)):
        extra = sorted(set(preds) - item_ids)
        missing = sorted(item_ids - set(preds))
        if len(preds) != len(items):
            problems.append(
                f"{name} ({path.name}) has {len(preds)} row(s) against "
                f"{len(items)} item(s) in {items_path.name}")
        if extra:
            problems.append(
                f"{name} ({path.name}) carries {len(extra)} item_id(s) absent from "
                f"{items_path.name}, first: {extra[:3]}")
        if missing:
            problems.append(
                f"{name} ({path.name}) is MISSING {len(missing)} item(s) present in "
                f"{items_path.name}, first: {missing[:3]}")
    if problems:
        raise ValueError(
            "refusing to score a partial join — every figure here is a difference "
            "between runs over the same items, and a partial join would describe a "
            "different population without saying so:\n  - " + "\n  - ".join(problems)
            + "\n\n⚠️ If a run was resumed, every resume mints a NEW predictions file "
            "holding every item finished so far. Report from the NEWEST alone."
        )

    rows: list[dict[str, Any]] = []
    for item in items:
        b_row = baseline.get(item["item_id"])
        r_row = replicate.get(item["item_id"])
        u_row = unsure.get(item["item_id"])
        rows.append({
            "item_id": item["item_id"],
            "benchmark": item["benchmark"],
            "cluster_id": item["cluster_id"],
            "gold_3class": item["gold_3class"],
            "evidence_chars": item["evidence_chars"],
            "length_band": length_band(item["evidence_chars"]),
            "baseline": _verdict(b_row),
            "replicate": _verdict(r_row),
            "unsure_run": _un_verdict(u_row),
            "un_declared_unsure": (u_row or {}).get("pred_3class") == UNSURE,
            "baseline_raw": (b_row or {}).get("pred_3class"),
            "un_raw": (u_row or {}).get("pred_3class"),
        })
    rows.sort(key=lambda r: r["item_id"])

    accounting = {
        "n_items": len(items),
        "n_baseline_rows": len(baseline),
        "n_replicate_rows": len(replicate),
        "n_unsure_rows": len(unsure),
        "baseline_unscored": sum(1 for r in rows if r["baseline"] is None),
        "replicate_unscored": sum(1 for r in rows if r["replicate"] is None),
        # Three numbers for the UN run, never one. A row can fail to carry a verdict
        # for two completely different reasons, and they must never be merged.
        "un_scored": sum(1 for r in rows if r["unsure_run"] in _LABELS),
        "un_declared_unsure": sum(1 for r in rows if r["un_declared_unsure"]),
        "un_parse_failures": sum(1 for r in rows if r["unsure_run"] is None),
    }
    return rows, accounting


# ---------------------------------------------------------------------------------
# the cluster bootstrap, for a statistic that is not a confusion-matrix metric
# ---------------------------------------------------------------------------------
def _cluster_bootstrap(
    rows: Sequence[dict[str, Any]],
    statistic,
    *,
    resamples: int = BOOTSTRAP_RESAMPLES,
    seed: int = SEED,
    alpha: float = 0.05,
) -> Interval:
    """Percentile CI for any scalar function of a row list, resampling **clusters**.

    The bootstrap's unit is the cluster, not the item, and it applies to the proportions in this
    module exactly as it applies to a balanced accuracy: ClimateCheck's items sit ~10.8
    to a claim, so a detector that finds one claim confusing plausibly abstains on all of
    its abstracts. An item bootstrap here would give an interval that is far too narrow
    and would make a within-noise migration look decisive.

    ``score.bootstrap_metric`` is not reusable for this: it takes gold/pred label arrays
    and a confusion-matrix function, and these statistics are neither.
    """
    by_cluster: dict[str, list[dict[str, Any]]] = {}
    for row in rows:
        by_cluster.setdefault(row["cluster_id"], []).append(row)
    clusters = list(by_cluster.values())
    point = statistic(list(rows))
    if not clusters:
        return Interval(float("nan"), float("nan"), float("nan"), float("nan"))

    rng = np.random.default_rng(seed)
    draws: list[float] = []
    n = len(clusters)
    for _ in range(resamples):
        picked = rng.integers(0, n, size=n)
        sample = [row for i in picked for row in clusters[i]]
        value = statistic(sample)
        if value is not None and np.isfinite(value):
            draws.append(float(value))
    if not draws:
        return Interval(point, float("nan"), float("nan"), float("nan"))
    arr = np.asarray(draws)
    lo, hi = np.percentile(arr, [100 * alpha / 2, 100 * (1 - alpha / 2)])
    return Interval(point, float(lo), float(hi), float(arr.std(ddof=1)))


def exact_binomial_two_sided(k: int, n: int, p: float) -> float:
    """Two-sided exact binomial test of ``k`` successes in ``n`` against ``p``.

    **Ignores clustering, and is reported only as a secondary figure.** The bootstrap's unit is
    the cluster; this treats items as independent, so it is anti-conservative here by an
    unmeasured amount. The primary statement is always the cluster-bootstrap interval
    beside it.
    """
    if n <= 0 or not 0.0 < p < 1.0:
        return float("nan")

    def pmf(i: int) -> float:
        return comb(n, i) * (p ** i) * ((1 - p) ** (n - i))

    observed = pmf(k)
    # The standard "sum every outcome at most as likely as the observed one" rule.
    total = sum(pmf(i) for i in range(n + 1) if pmf(i) <= observed * (1 + 1e-12))
    return float(min(1.0, total))


# ---------------------------------------------------------------------------------
# 1. the migration matrix
# ---------------------------------------------------------------------------------
def migration_matrix(rows: Sequence[dict[str, Any]]) -> dict[str, Any]:
    """Baseline verdict (3 classes) x condition-`UN` verdict (4), counts and row %.

    Only items **both** runs answered enter the matrix: an item the baseline failed to
    parse has no "before" to migrate from. Those are counted in the accounting block, not
    folded into a cell.
    """
    out: dict[str, Any] = {}
    for benchmark in _BENCHMARKS:
        group = [r for r in rows
                 if (benchmark == "pooled" or r["benchmark"] == benchmark)
                 and r["baseline"] is not None and r["unsure_run"] is not None]
        counts = Counter((r["baseline"], r["unsure_run"]) for r in group)
        cells: dict[str, dict[str, Any]] = {}
        for before in _LABELS:
            total = sum(counts[(before, after)] for after in _UN_LABELS)
            cells[before] = {
                "n": total,
                "counts": {after: int(counts[(before, after)]) for after in _UN_LABELS},
                "row_pct": {after: (counts[(before, after)] / total if total else None)
                            for after in _UN_LABELS},
            }
        moved = sum(v for (b, a), v in counts.items() if b != a)
        out[benchmark] = {
            "n_paired": len(group),
            "rows": cells,
            "n_moved": int(moved),
            "moved_rate": moved / len(group) if group else 0.0,
            "n_to_unsure": int(sum(counts[(b, UNSURE)] for b in _LABELS)),
        }
    return out


# ---------------------------------------------------------------------------------
# 2. the scapegoat test
# ---------------------------------------------------------------------------------
def scapegoat(
    rows: Sequence[dict[str, Any]], *, resamples: int, seed: int
) -> dict[str, Any]:
    """Is `unsure` drawn disproportionately from what the baseline called
    `not_mentioned`?

    **The null is the baseline's own `not_mentioned` rate**, on the same items. If
    `unsure` were drawn evenly from all three verdicts, the flagged group's
    `not_mentioned` share would match that rate; a large excess is the positive result,
    and parity means the scapegoat hypothesis is not supported.

    Parity is a real possible answer here and must not be read as a failed experiment.
    """
    out: dict[str, Any] = {}
    for benchmark in _BENCHMARKS:
        group = [r for r in rows
                 if (benchmark == "pooled" or r["benchmark"] == benchmark)
                 and r["baseline"] is not None and r["unsure_run"] is not None]
        flagged = [r for r in group if r["unsure_run"] == UNSURE]

        def _nm_share(sample: Sequence[dict[str, Any]]) -> float | None:
            sub = [r for r in sample if r["unsure_run"] == UNSURE]
            if not sub:
                return None
            return sum(1 for r in sub if r["baseline"] == "not_mentioned") / len(sub)

        def _null_rate(sample: Sequence[dict[str, Any]]) -> float | None:
            if not sample:
                return None
            return sum(1 for r in sample
                       if r["baseline"] == "not_mentioned") / len(sample)

        def _excess(sample: Sequence[dict[str, Any]]) -> float | None:
            share, null = _nm_share(sample), _null_rate(sample)
            if share is None or null is None:
                return None
            return share - null

        n_flagged = len(flagged)
        share = _nm_share(group)
        null = _null_rate(group)
        entry: dict[str, Any] = {
            "n_paired": len(group),
            "n_flagged_unsure": n_flagged,
            "flagged_rate": n_flagged / len(group) if group else 0.0,
            "baseline_nm_among_flagged": share,
            "baseline_nm_rate_overall": null,
            "excess_pp": (share - null) * 100 if share is not None and null else None,
            "ratio": (share / null) if share is not None and null else None,
            "flagged_by_baseline_verdict": {
                label: sum(1 for r in flagged if r["baseline"] == label)
                for label in _LABELS
            },
        }
        if n_flagged and null:
            interval = _cluster_bootstrap(group, _excess, resamples=resamples, seed=seed)
            entry["excess_ci_pp"] = {"point": interval.point * 100,
                                     "lo": interval.lo * 100,
                                     "hi": interval.hi * 100,
                                     "se": interval.se * 100}
            entry["excludes_zero"] = interval.lo > 0 or interval.hi < 0
            # Secondary, ignores clustering: see the function's own note.
            entry["exact_binomial_p_ignoring_clusters"] = exact_binomial_two_sided(
                sum(1 for r in flagged if r["baseline"] == "not_mentioned"),
                n_flagged, null)
        out[benchmark] = entry
    return out


# ---------------------------------------------------------------------------------
# 3. was the baseline actually wrong on the flagged items?
# ---------------------------------------------------------------------------------
def baseline_accuracy_split(
    rows: Sequence[dict[str, Any]], *, resamples: int, seed: int
) -> dict[str, Any]:
    """Baseline 3-class accuracy on the items `UN` flagged `unsure` vs on the rest.

    **This is what decides whether the escape hatch is finding real confusion.** If the
    baseline is near chance on exactly the flagged items, the fourth option is picking
    out cases the three-value arm was guessing on. If it is as accurate there as
    elsewhere, the model is abstaining on items it could in fact do.

    Chance on a 3-class task is ~33.3%, but the pilot is balanced by construction so
    that is the right reference here; it would not be on the census.
    """
    out: dict[str, Any] = {}
    for benchmark in _BENCHMARKS:
        group = [r for r in rows
                 if (benchmark == "pooled" or r["benchmark"] == benchmark)
                 and r["baseline"] is not None and r["unsure_run"] is not None]

        def _acc(sample: Sequence[dict[str, Any]], flagged: bool) -> float | None:
            sub = [r for r in sample
                   if (r["unsure_run"] == UNSURE) is flagged]
            if not sub:
                return None
            return sum(1 for r in sub
                       if r["baseline"] == r["gold_3class"]) / len(sub)

        def _diff(sample: Sequence[dict[str, Any]]) -> float | None:
            a, b = _acc(sample, True), _acc(sample, False)
            if a is None or b is None:
                return None
            return a - b

        n_flagged = sum(1 for r in group if r["unsure_run"] == UNSURE)
        entry: dict[str, Any] = {
            "n_paired": len(group),
            "n_flagged": n_flagged,
            "n_unflagged": len(group) - n_flagged,
            "baseline_accuracy_on_flagged": _acc(group, True),
            "baseline_accuracy_on_unflagged": _acc(group, False),
            "chance_3class": 1.0 / 3.0,
        }
        if n_flagged and n_flagged < len(group):
            interval = _cluster_bootstrap(group, _diff, resamples=resamples, seed=seed)
            entry["difference_ci_pp"] = {"point": interval.point * 100,
                                         "lo": interval.lo * 100,
                                         "hi": interval.hi * 100,
                                         "se": interval.se * 100}
            entry["excludes_zero"] = interval.lo > 0 or interval.hi < 0
        out[benchmark] = entry
    return out


# ---------------------------------------------------------------------------------
# 4. the abstention rate, broken out
# ---------------------------------------------------------------------------------
def unsure_breakdown(rows: Sequence[dict[str, Any]]) -> dict[str, Any]:
    """`unsure` rate by benchmark x gold class x length band.

    The three axes are reported separately as well as crossed, because the crossed
    cells are thin: 600 items over 2 benchmarks x 3 classes x 5 bands is ~20 per cell at
    best and 0 in several. A rate from a thin cell is printed, never suppressed (its
    absence would read as coverage), but `n` is printed beside every one of them.

    The whole point is to separate "science is harder" from "long documents are
    harder", and this module cannot fully do that: ClimateCheck is an abstract corpus, so
    benchmark and length are correlated in the pilot by construction. The crossed table
    is the evidence; the caveat travels with it.
    """
    def _rate(group: Sequence[dict[str, Any]]) -> dict[str, Any]:
        n = len(group)
        k = sum(1 for r in group if r["un_declared_unsure"])
        return {"n": n, "n_unsure": k, "unsure_rate": k / n if n else None}

    out: dict[str, Any] = {
        "by_benchmark": {}, "by_gold_class": {}, "by_length_band": {}, "crossed": {},
    }
    scored_any = [r for r in rows if r["un_raw"] not in (None, PARSE_FAILURE)]
    for benchmark in _BENCHMARKS:
        group = [r for r in scored_any
                 if benchmark == "pooled" or r["benchmark"] == benchmark]
        out["by_benchmark"][benchmark] = _rate(group)
        for label in _LABELS:
            out["by_gold_class"].setdefault(benchmark, {})[label] = _rate(
                [r for r in group if r["gold_3class"] == label])
        for band in sorted({r["length_band"] for r in scored_any}):
            out["by_length_band"].setdefault(benchmark, {})[band] = _rate(
                [r for r in group if r["length_band"] == band])
        for label in _LABELS:
            for band in sorted({r["length_band"] for r in scored_any}):
                cell = [r for r in group
                        if r["gold_3class"] == label and r["length_band"] == band]
                out["crossed"].setdefault(benchmark, {}).setdefault(
                    label, {})[band] = _rate(cell)
    return out


# ---------------------------------------------------------------------------------
# 5. BA on the remainder, with the baseline recomputed on the same remainder
# ---------------------------------------------------------------------------------
def _cell_rows(rows: Sequence[dict[str, Any]], which: str) -> list[dict[str, Any]]:
    """Rows shaped for ``score.score_cell``, taking ``which`` run's answer as the pred."""
    return [{"gold_3class": r["gold_3class"],
             "pred_3class": r[which] if r[which] is not None else PARSE_FAILURE,
             "cluster_id": r["cluster_id"]}
            for r in rows]


def _ba(rows: Sequence[dict[str, Any]], which: str, scope: str,
        *, resamples: int, seed: int) -> dict[str, Any]:
    cell = score_cell(_cell_rows(rows, which), scope=scope,
                      resamples=resamples, seed=seed)
    ci = cell.ci.get("balanced_accuracy")
    return {
        "n": cell.n, "n_scored": cell.n_scored, "n_clusters": cell.n_clusters,
        "n_parse_failures": cell.n_parse_failures,
        "n_unsure": cell.n_unsure,
        "balanced_accuracy": cell.balanced_accuracy,
        "ci_lo": ci.lo if ci else None, "ci_hi": ci.hi if ci else None,
        "design_effect": cell.design_effect.get("balanced_accuracy"),
        "effective_n": cell.effective_n.get("balanced_accuracy"),
    }


def accuracy_on_the_remainder(
    rows: Sequence[dict[str, Any]], *, resamples: int, seed: int
) -> dict[str, Any]:
    """The three BA figures a reader needs, and the paired delta between two of them.

    **Three figures, not two, and the third is the point.** `UN` on its remainder
    against the baseline on its own full 600 is not a like-for-like comparison: the
    remainder is self-selected. So the baseline is also recomputed **on that same
    remainder**, and the gap between the two baseline figures is how much of any apparent
    `UN` gain is simply the hard items leaving.

    The `UN`-vs-baseline delta is computed on the remainder only, where the two runs
    answer the same items and the comparison is genuinely paired (one cluster draw
    applied to both sides).
    """
    out: dict[str, Any] = {}
    for benchmark in _BENCHMARKS:
        group = [r for r in rows
                 if benchmark == "pooled" or r["benchmark"] == benchmark]
        # The remainder: items condition UN actually scored, i.e. answered with one of
        # the three verdicts. An item it declared `unsure` on, or failed to parse, is not
        # in it. The baseline must also have scored the item, or there is nothing to pair.
        remainder = [r for r in group
                     if r["unsure_run"] in _LABELS and r["baseline"] is not None]
        entry: dict[str, Any] = {
            "n_group": len(group),
            "n_remainder": len(remainder),
            "n_left_by_unsure": sum(1 for r in group if r["un_declared_unsure"]),
            "scopes": {},
        }
        for scope in SCOPES:
            scopes = entry["scopes"].setdefault(scope, {})
            scopes["unsure_run_on_remainder"] = _ba(
                remainder, "unsure_run", scope, resamples=resamples, seed=seed)
            scopes["baseline_on_remainder"] = _ba(
                remainder, "baseline", scope, resamples=resamples, seed=seed)
            baseline_all = [r for r in group if r["baseline"] is not None]
            scopes["baseline_on_full_set"] = _ba(
                baseline_all, "baseline", scope, resamples=resamples, seed=seed)
            # How much of any apparent gain is the hard items leaving, stated as a
            # number rather than left to be inferred from two intervals.
            scopes["selection_effect_pp"] = (
                scopes["baseline_on_remainder"]["balanced_accuracy"]
                - scopes["baseline_on_full_set"]["balanced_accuracy"]) * 100

            pairs = [(r["gold_3class"], r["baseline"]) for r in remainder]
            clusters = [r["cluster_id"] for r in remainder]
            gold, pred_b, labels = select_scope(pairs, scope)
            _g2, pred_u, _l2 = select_scope(
                [(r["gold_3class"], r["unsure_run"]) for r in remainder], scope)
            # Every scope keeps every row (there is no S2), so `clusters` stays aligned.
            if gold:
                metric = METRICS["balanced_accuracy"]
                interval = paired_cluster_delta_ci(
                    gold, pred_b, pred_u, clusters, labels, metric,
                    resamples=resamples, seed=seed)
                scopes["paired_delta_pp"] = {
                    "point": interval.point * 100, "lo": interval.lo * 100,
                    "hi": interval.hi * 100, "se": interval.se * 100,
                    "excludes_zero": interval.lo > 0 or interval.hi < 0,
                }
                if scope == "S3":
                    g_c = _codes(gold, labels)
                    right_b = g_c == _codes(pred_b, labels)
                    right_u = g_c == _codes(pred_u, labels)
                    b_count = int(np.sum(right_b & ~right_u))
                    c_count = int(np.sum(~right_b & right_u))
                    scopes["mcnemar_3class"] = {
                        "broke": b_count, "fixed": c_count,
                        "net": c_count - b_count,
                        "p_value": mcnemar_exact_two_sided(b_count, c_count),
                    }
        out[benchmark] = entry
    return out


# ---------------------------------------------------------------------------------
# 6. the noise floor
# ---------------------------------------------------------------------------------
def noise_floor(rows: Sequence[dict[str, Any]]) -> dict[str, Any]:
    """The baseline-vs-replicate verdict flip rate, on these exact items.

    **The number every migration figure in this module must be read against.** Two
    greedy runs of the identical configuration (same model, same arm, same prompt hash,
    same items, `temperature 0`) on this endpoint. Whatever they disagree about is what
    re-asking buys, and a migration smaller than it is not a finding.

    Cohen's κ is reported beside the raw rate because the raw rate flatters an agreement
    on a skewed label distribution.
    """
    out: dict[str, Any] = {}
    for benchmark in _BENCHMARKS:
        group = [r for r in rows
                 if (benchmark == "pooled" or r["benchmark"] == benchmark)
                 and r["baseline"] is not None and r["replicate"] is not None]
        n = len(group)
        flipped = sum(1 for r in group if r["baseline"] != r["replicate"])
        entry: dict[str, Any] = {
            "n_both_scored": n,
            "n_flipped": flipped,
            "flip_rate": flipped / n if n else None,
            "agreement": (n - flipped) / n if n else None,
        }
        if n:
            a = Counter(r["baseline"] for r in group)
            b = Counter(r["replicate"] for r in group)
            expected = sum((a[label] / n) * (b[label] / n) for label in _LABELS)
            observed = (n - flipped) / n
            entry["cohens_kappa"] = ((observed - expected) / (1 - expected)
                                     if expected < 1 else None)
            entry["flips_involving_not_mentioned"] = sum(
                1 for r in group if r["baseline"] != r["replicate"]
                and "not_mentioned" in (r["baseline"], r["replicate"]))
        out[benchmark] = entry
    return out


# ---------------------------------------------------------------------------------
# the whole comparison
# ---------------------------------------------------------------------------------
def compare(
    *,
    items_path: Path = PILOT_ITEMS,
    baseline_path: Path = BASELINE,
    replicate_path: Path = REPLICATE,
    unsure_path: Path,
    resamples: int = BOOTSTRAP_RESAMPLES,
    seed: int = SEED,
) -> dict[str, Any]:
    rows, accounting = paired_rows(
        items_path, baseline_path, replicate_path, unsure_path)
    return {
        "seed": seed,
        "resamples": resamples,
        "items": str(items_path),
        "baseline": str(baseline_path),
        "replicate": str(replicate_path),
        "unsure_run": str(unsure_path),
        "accounting": accounting,
        "noise_floor": noise_floor(rows),
        "migration": migration_matrix(rows),
        "scapegoat": scapegoat(rows, resamples=resamples, seed=seed),
        "baseline_accuracy_split": baseline_accuracy_split(
            rows, resamples=resamples, seed=seed),
        "unsure_breakdown": unsure_breakdown(rows),
        "accuracy": accuracy_on_the_remainder(rows, resamples=resamples, seed=seed),
    }


# ---------------------------------------------------------------------------------
# rendering
# ---------------------------------------------------------------------------------
def _pct(value: float | None, digits: int = 1) -> str:
    return "—" if value is None else f"{value * 100:.{digits}f}%"


def _pp(value: float | None) -> str:
    return "—" if value is None else f"{value:+.1f} pp"


def _n(value: Any) -> str:
    return "—" if value is None else str(value)


def _table(headers: Sequence[str], rows: Sequence[Sequence[str]]) -> str:
    out = ["| " + " | ".join(headers) + " |",
           "|" + "|".join("---" for _ in headers) + "|"]
    out += ["| " + " | ".join(r) + " |" for r in rows]
    return "\n".join(out)


def render(result: dict[str, Any]) -> str:
    acc = result["accounting"]
    floor = result["noise_floor"]["pooled"]
    out: list[str] = [
        "# Condition `UN` — where `not_mentioned` goes when the detector may say "
        "`unsure`",
        "",
        "⛔ **The migration is the finding. The balanced accuracy is not.** Condition "
        "`UN` is scored on a smaller, SELF-SELECTED set than the baseline's — the items "
        "that left are the ones the model said it could not judge — so its BA is not a "
        "like-for-like accuracy. The last section recomputes the baseline on that same "
        "remainder so the selection effect is visible as a number.",
        "",
        f"Nemotron 3 Ultra / `reasoning_max`, greedy (`temperature 0`, `top_p 1`, seed "
        f"{result['seed']}) on both sides · cluster bootstrap, {result['resamples']:,} "
        f"resamples",
        "",
        f"* items      `{result['items']}`",
        f"* baseline   `{Path(result['baseline']).name}` (condition A)",
        f"* replicate  `{Path(result['replicate']).name}` (condition A, the re-ask)",
        f"* condition `UN`  `{Path(result['unsure_run']).name}`",
        "",
        "## The three buckets",
        "",
        "⛔ Never summed. A declared `unsure` is a *successful* forced tool call whose "
        "value is inside the four-value enum this condition sends — the tool bound, and "
        "the model answered the question it was asked. It is not a parse failure, and "
        "the 5% void rule still judges the parse-failure rate alone.",
        "",
        _table(("bucket", "n", "of items"), [
            ["scored verdict", _n(acc["un_scored"]),
             _pct(acc["un_scored"] / acc["n_items"])],
            ["**declared `unsure`**", _n(acc["un_declared_unsure"]),
             _pct(acc["un_declared_unsure"] / acc["n_items"])],
            ["parse failure", _n(acc["un_parse_failures"]),
             _pct(acc["un_parse_failures"] / acc["n_items"])],
            ["baseline unscored (for reference)", _n(acc["baseline_unscored"]),
             _pct(acc["baseline_unscored"] / acc["n_items"])],
        ]),
        "",
        "## ⛔ The noise floor — read every figure below against this",
        "",
        "Two greedy condition-A runs of the **identical** configuration on these exact "
        "items. This endpoint does not honour `seed` and is not deterministic at "
        "`temperature 0`, so whatever these two disagree about is what re-asking the "
        "same prompt buys. **A migration smaller than this is not a finding.**",
        "",
        _table(("set", "n", "verdicts flipped", "flip rate", "agreement", "κ"), [
            [b, _n(floor_b["n_both_scored"]), _n(floor_b["n_flipped"]),
             _pct(floor_b["flip_rate"]), _pct(floor_b["agreement"]),
             "—" if floor_b.get("cohens_kappa") is None
             else f"{floor_b['cohens_kappa']:.3f}"]
            for b, floor_b in result["noise_floor"].items()
        ]),
        "",
    ]

    # ---- 1. migration ----------------------------------------------------------
    out += ["## 1. The migration matrix", "",
            "Baseline verdict (rows) x condition-`UN` verdict (columns), row "
            "percentages. Only items **both** runs answered are in it.", ""]
    for benchmark, block in result["migration"].items():
        out += [f"### {benchmark}  (n={block['n_paired']}, "
                f"{block['n_to_unsure']} -> `unsure`, "
                f"{block['n_moved']} moved = {_pct(block['moved_rate'])})", ""]
        rows_md = []
        for before in _LABELS:
            cell = block["rows"][before]
            rows_md.append([
                f"baseline `{before}`", _n(cell["n"]),
                *[f"{cell['counts'][a]} ({_pct(cell['row_pct'][a], 0)})"
                  for a in _UN_LABELS],
            ])
        out += [_table(("", "n", *[f"-> `{a}`" for a in _UN_LABELS]), rows_md), ""]
    out += [f"⚠️ Compare `moved` against the {_pct(floor['flip_rate'])} noise floor "
            f"above before calling any of it an effect of the fourth option.", ""]

    # ---- 2. scapegoat ----------------------------------------------------------
    out += ["## 2. ⭐ The scapegoat test", "",
            "Of the items condition `UN` calls `unsure`, what share did the baseline "
            "call `not_mentioned`? **The null is the baseline's own `not_mentioned` "
            "rate on the same items** — if `unsure` drew evenly from all three "
            "verdicts, the two would match. A large excess is the positive result; "
            "parity means the scapegoat hypothesis is not supported, which is a real "
            "answer and not a failed experiment.", ""]
    rows_md = []
    for benchmark, block in result["scapegoat"].items():
        ci = block.get("excess_ci_pp") or {}
        rows_md.append([
            benchmark, _n(block["n_flagged_unsure"]),
            _pct(block["baseline_nm_among_flagged"]),
            _pct(block["baseline_nm_rate_overall"]),
            "—" if block.get("excess_pp") is None else f"{block['excess_pp']:+.1f} pp",
            "—" if not ci else f"[{ci['lo']:+.1f}, {ci['hi']:+.1f}]",
            "—" if block.get("ratio") is None else f"{block['ratio']:.2f}x",
            "YES" if block.get("excludes_zero") else "covers zero"
            if "excludes_zero" in block else "—",
        ])
    out += [_table(("set", "n flagged `unsure`", "of those, baseline said `nm`",
                    "baseline `nm` rate (the null)", "excess", "95% CI", "ratio",
                    "excludes 0?"), rows_md), ""]
    out += ["⚠️ The CI is a **cluster** bootstrap. An exact binomial p is in the "
            "JSON as `exact_binomial_p_ignoring_clusters` and is secondary: it treats "
            "items as independent, which they are not.", "",
            "**Where the flagged items came from:**", ""]
    rows_md = [[benchmark] + [_n(block["flagged_by_baseline_verdict"][label])
                              for label in _LABELS]
               for benchmark, block in result["scapegoat"].items()]
    out += [_table(("set", *[f"baseline `{label}`" for label in _LABELS]), rows_md), ""]

    # ---- 3. was the baseline wrong there? --------------------------------------
    out += ["## 3. ⭐ Was the baseline actually wrong on the flagged items?", "",
            "Baseline 3-class accuracy on the items `UN` flagged, against the items it "
            "did not. **Near chance on exactly the flagged items** means the escape "
            "hatch is finding real confusion; **as accurate there as elsewhere** means "
            "the model is abstaining on items it could in fact do.", ""]
    rows_md = []
    for benchmark, block in result["baseline_accuracy_split"].items():
        ci = block.get("difference_ci_pp") or {}
        rows_md.append([
            benchmark, _n(block["n_flagged"]), _n(block["n_unflagged"]),
            _pct(block["baseline_accuracy_on_flagged"]),
            _pct(block["baseline_accuracy_on_unflagged"]),
            "—" if not ci else f"{ci['point']:+.1f} pp [{ci['lo']:+.1f}, {ci['hi']:+.1f}]",
            _pct(block["chance_3class"]),
        ])
    out += [_table(("set", "n flagged", "n not flagged", "baseline acc. on flagged",
                    "baseline acc. elsewhere", "difference [95% CI]", "chance"),
                   rows_md), ""]

    # ---- 4. the breakdown ------------------------------------------------------
    breakdown = result["unsure_breakdown"]
    out += ["## 4. The `unsure` rate, broken out", "",
            "⚠️ The denominator is items the run ANSWERED (parse failures removed), "
            "because an abstention rate is a property of what was asked.", "",
            "### by benchmark", ""]
    out += [_table(("set", "n", "n `unsure`", "rate"),
                   [[b, _n(v["n"]), _n(v["n_unsure"]), _pct(v["unsure_rate"])]
                    for b, v in breakdown["by_benchmark"].items()]), ""]
    out += ["### by gold class", ""]
    rows_md = [[b] + [f"{breakdown['by_gold_class'][b][label]['n_unsure']}/"
                      f"{breakdown['by_gold_class'][b][label]['n']} "
                      f"({_pct(breakdown['by_gold_class'][b][label]['unsure_rate'], 0)})"
                      for label in _LABELS]
               for b in breakdown["by_gold_class"]]
    out += [_table(("set", *[f"gold `{label}`" for label in _LABELS]), rows_md), ""]
    out += ["### by length band", ""]
    bands = sorted({band for v in breakdown["by_length_band"].values() for band in v})
    rows_md = [[b] + [f"{breakdown['by_length_band'][b][band]['n_unsure']}/"
                      f"{breakdown['by_length_band'][b][band]['n']} "
                      f"({_pct(breakdown['by_length_band'][b][band]['unsure_rate'], 0)})"
                      if band in breakdown["by_length_band"][b] else "—"
                      for band in bands]
               for b in breakdown["by_length_band"]]
    out += [_table(("set", *[f"`{band}`" for band in bands]), rows_md), "",
            "⛔ **This cannot fully separate \"science is harder\" from \"long documents "
            "are harder.\"** ClimateCheck is an abstract corpus, so in the pilot "
            "benchmark and length are correlated by construction. The crossed "
            "benchmark x class x band cells are in the JSON under "
            "`unsure_breakdown.crossed`; several are empty and several hold fewer than "
            "10 items, so read `n` before reading any rate from them.", ""]

    # ---- 5. accuracy -----------------------------------------------------------
    out += ["## 5. Balanced accuracy on the remainder — and the selection effect", "",
            "⛔ **Three figures, and the third is why the first two cannot be compared "
            "naively.** `UN` on its remainder, the baseline on that SAME remainder, and "
            "the baseline on its own full set. The gap between the two baseline figures "
            "is the **selection effect**: how much apparent accuracy the remainder gains "
            "purely from the hard items having left.", ""]
    for benchmark, block in result["accuracy"].items():
        out += [f"### {benchmark}  (n={block['n_group']}, remainder "
                f"{block['n_remainder']}, {block['n_left_by_unsure']} left by "
                f"`unsure`)", ""]
        rows_md = []
        for scope in SCOPES:
            sc = block["scopes"][scope]
            delta = sc.get("paired_delta_pp") or {}
            rows_md.append([
                _SCOPE_NAME[scope],
                f"{sc['unsure_run_on_remainder']['balanced_accuracy']:.3f}",
                f"{sc['baseline_on_remainder']['balanced_accuracy']:.3f}",
                f"{sc['baseline_on_full_set']['balanced_accuracy']:.3f}",
                f"{sc['selection_effect_pp']:+.1f} pp",
                "—" if not delta
                else f"{delta['point']:+.1f} [{delta['lo']:+.1f}, {delta['hi']:+.1f}]",
                "YES" if delta.get("excludes_zero") else "covers zero" if delta else "—",
            ])
        out += [_table(("scope", "`UN` on remainder", "baseline on remainder",
                        "baseline on full set", "selection effect",
                        "`UN` − baseline, paired [95% CI]", "excludes 0?"),
                       rows_md), ""]
        mc = block["scopes"]["S3"].get("mcnemar_3class")
        if mc:
            out += [f"S3 2x2 on the remainder: **{mc['fixed']} fixed / {mc['broke']} "
                    f"broke, net {mc['net']:+d}**, exact McNemar p={mc['p_value']:.3f}.",
                    ""]

    out += ["## What this does and does not establish", "",
            "* ⛔ **`unsure` is never a label and never a failure.** It is excluded from "
            "every metric above, counted on its own, and nowhere mapped onto "
            "`not_mentioned` — telling those two apart is the whole point of the "
            "condition.",
            "* ⛔ **No figure here may be compared with a condition-A table's BA.** The "
            "denominators differ, and by a self-selected amount. Section 5's selection "
            "effect is the only honest bridge between them.",
            "* ⚠️ **One wording, one run, one seed.** The prompt was frozen before it was "
            "written and has never been iterated against anything. "
            "Whatever this measures is one wording's result, not the design's.",
            "* ⚠️ **The abstention rate is not comparable to gate 4's over-call ratio** "
            "across conditions: that ratio's denominator is the scored set, which shrinks "
            "here by exactly the abstention rate — the trimmed-arm lesson).",
            ""]
    return "\n".join(out) + "\n"


# ---------------------------------------------------------------------------------
def main(argv: Sequence[str] | None = None) -> int:
    configure_console()
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--unsure", required=True, type=Path,
                        help="the condition UN predictions file (newest only — a resume "
                             "mints a new file holding every item finished so far)")
    parser.add_argument("--items", type=Path, default=PILOT_ITEMS)
    parser.add_argument("--baseline", type=Path, default=BASELINE)
    parser.add_argument("--replicate", type=Path, default=REPLICATE)
    parser.add_argument("--resamples", type=int, default=BOOTSTRAP_RESAMPLES)
    parser.add_argument("--seed", type=int, default=SEED)
    parser.add_argument("--json-out", type=Path, default=None,
                        help=f"default: the derived {comparison_json(JSON_STEM)}; "
                             f"pass - to skip writing")
    parser.add_argument("--md-out", type=Path, default=None,
                        help=f"default: the derived {comparison_md(MD_STEM)}; "
                             f"pass - to skip writing")
    args = parser.parse_args(argv)

    result = compare(
        items_path=args.items, baseline_path=args.baseline,
        replicate_path=args.replicate, unsure_path=args.unsure,
        resamples=args.resamples, seed=args.seed,
    )
    text = render(result)
    print(text)

    # Both paths derived from src/paths.py rather than typed, so the convention and
    # the repository cannot drift (tests/test_paths.py pins it).
    if str(args.json_out) != "-":
        path = args.json_out or comparison_json(JSON_STEM)
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(result, indent=2, sort_keys=True) + "\n",
                        encoding="utf-8")
        print(f"wrote {path}")
    if str(args.md_out) != "-":
        path = args.md_out or comparison_md(MD_STEM)
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(text, encoding="utf-8")
        print(f"wrote {path}")
    return 0


if __name__ == "__main__":  # pragma: no cover
    raise SystemExit(main())
