"""Confidence intervals on the run-to-run difference — one item set, asked twice.

    python -m analysis.replicate_delta_ci

`analysis/replicate_agreement.py` measures **how often** the verdict moved between two
identical runs (91.9% agreement, Cohen's kappa 0.876) and reports each run's balanced
accuracy on the shared items, but it stops at a **point difference** with no interval,
because `score.delta_with_ci` resamples the two sides' clusters *independently*: correct
for two different item sets, wrong for one item set measured twice. This module computes
the interval the correct way.

**This is a new bootstrap design and therefore a deviation from the protocol.** Nothing
existing changed: `score.delta_with_ci` is untouched and every published interval stands.

## The two intervals, and why one number cannot answer the question

A reader asking "how much would this number move if I re-ran it?" and a reader asking
"how much would this number move on a fresh sample of claims?" are asking different
things, and the second interval is always the wider one. Both are reported.

**1. Paired cluster bootstrap: `cluster_ci`.** Draw the cluster list **once** and apply
the *same* draw to both runs, so a claim that enters a resample enters it for both sides.
That is what makes the comparison paired: the shared item-sampling noise cancels inside
each resample instead of being added twice. The resampling unit is unchanged: the
`cluster_id`, not the item. This generalises over claims **and** re-ask noise together,
and it is the interval to quote next to any published delta.

**2. Conditional (fixed-item) bootstrap: `conditional_ci`.** Hold the item set fixed and
resample **only the items whose verdict actually moved**, with replacement, keeping the
items both runs agreed on exactly as they are. Concordant items contribute identically to
both sides and carry no information about the difference; that is McNemar's conditioning
argument, and for an exact-match metric this bootstrap reproduces it. This is the direct
answer to "if I press go again on *these* items, how far does the number drift?"

**The two are not nested, and the conditional one is not automatically the narrower.**
They differ by a few tenths of a point in either direction here, and the reason is
measurable: the 48 moved verdicts sit in **47 distinct clusters** out of 454, so cluster
resampling and moved-item resampling reach almost the same set. `moved_clusters` in the
output is that number. Clustering is load-bearing for a *level* (where a misread claim
drags all ~11 of its pairs together, giving the design effects of 0.80–1.04 in T1) and
very nearly inert for this *delta*, because run-to-run flips scatter one to a claim
instead of clumping. Do not carry the levels' intuition over to the difference.

**3. Exact McNemar** on the discordant counts, for the exact-match metrics only. Balanced
accuracy is not a mean of per-item correct/wrong, so no McNemar table exists for it; its
`b`/`c`/`p` fields are `None` rather than a fabricated approximation.

## Reading the delta

`delta = replicate - original` throughout, so a positive number means the second run
scored higher. Two flavours are reported and they are not the same quantity:

* **`delta`: paired**, both runs restricted to the items **both** scored. This is the
  honest difference: the two sides share a denominator, so it is attributable to verdicts
  moving rather than to one run having scored more items.
* **`delta_as_published`: unpaired**, each run on its own scored set, which is what
  `report.py`'s T1/T11 print. Reported so the published figures are reproducible from
  this module, not to be compared against.

Makes no API call; reads committed predictions and item files only.
"""

from __future__ import annotations

import argparse
import json
import logging
from dataclasses import asdict, dataclass
from math import comb, sqrt
from pathlib import Path
from typing import Any, Callable, Final, Sequence

import numpy as np

from src.artifacts import read_items
from src.manifest import MANIFEST_DIR
from src.report import run_id_from_predictions
from src.schema import GOLD_3CLASS
from src.parse import UNSURE
from src.score import (
    BOOTSTRAP_RESAMPLES,
    SCOPES,
    SEED,
    Interval,
    _balanced_accuracy,
    select_scope,
)

logger = logging.getLogger(__name__)

__all__ = [
    "METRICS",
    "PairedCell",
    "compare",
    "conditional_delta_ci",
    "mcnemar_exact_two_sided",
    "paired_cluster_delta_ci",
    "render",
]

PILOT_ITEMS: Final[Path] = Path("items/items_pilot.jsonl")

#: The two `reasoning_max` runs of Nemotron 3 Ultra over all 600 pilot items — same
#: model, arm, prompt hash and items, eleven days apart.
ORIGINAL_PRED: Final[Path] = Path(
    "results/predictions/predictions_20260804T204759Z_condA_reasoning_max.jsonl")
REPLICATE_PRED: Final[Path] = Path(
    "results/predictions/predictions_20260815T131025Z_condA_reasoning_max.jsonl")

_LABELS: Final[tuple[str, ...]] = tuple(GOLD_3CLASS)

#: Metric name -> callable over a confusion matrix. Both are computed for every scope.
#: ``exact_match`` is the diagonal share: 3-class exact match at S3, and the binary
#: "grounded vs not" accuracy at S1 (S2, the "dropping the silent class" scope, was removed).
METRICS: Final[dict[str, Callable[[np.ndarray], float]]] = {
    "exact_match": lambda m: float(np.trace(m) / m.sum()) if m.sum() else float("nan"),
    "balanced_accuracy": _balanced_accuracy,
}

#: Metrics that are a mean of per-item correct/wrong, so McNemar's table is defined.
_DECOMPOSABLE: Final[frozenset[str]] = frozenset({"exact_match"})


# ---------------------------------------------------------------------------------
# loading and projection
# ---------------------------------------------------------------------------------
def load_predictions(path: Path) -> dict[str, dict[str, Any]]:
    """``item_id`` -> prediction row. Raises on a duplicate id."""
    rows: dict[str, dict[str, Any]] = {}
    for line in path.read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        record = json.loads(line)
        item_id = record["item_id"]
        if item_id in rows:
            raise ValueError(f"{path}: duplicate item_id {item_id!r}")
        rows[item_id] = record
    return rows


def items_from_manifests(*predictions: Path,
                         manifest_dir: Path = MANIFEST_DIR) -> Path | None:
    """The item file the runs behind these predictions were made on, read from their
    manifests; ``None`` when no manifest names one.

    Why this is the default rather than ``items/items_pilot.jsonl``: on runs over any
    other item file, the pilot default compared only the rows the two files happen to
    share and dropped the rest with no error (47 of 300 on the mirrored pilot's
    scientific half). Raises when two manifests name different item files,
    because then no single default is right and the caller must choose with ``--items``.
    """
    found: dict[Path, str] = {}
    for path in predictions:
        run_id = run_id_from_predictions(path)
        manifest = manifest_dir / f"{run_id}.json" if run_id else None
        if manifest is None or not manifest.exists():
            continue
        named = json.loads(manifest.read_text(encoding="utf-8")).get("items_path")
        if named:
            # Manifests written on Windows record `items\x.jsonl`.
            found.setdefault(Path(str(named).replace("\\", "/")), path.name)
    if len(found) > 1:
        detail = "; ".join(f"{pred} -> {items}" for items, pred in found.items())
        raise ValueError(f"the two runs were made on different item files ({detail}). "
                         f"Pass --items with the one to compare on.")
    return next(iter(found), None)


def _verdict(record: dict[str, Any] | None) -> str | None:
    """The 3-class verdict, or None when the run did not score this item.

    A `parse_failure`, a `client_error` and a missing row are all "not scored" (missing data,
    never a label), so the item cannot enter a paired comparison at all.

    A declared `unsure` returns None here too, and that is correct: an abstention
    genuinely cannot enter a paired verdict comparison, because there is no verdict to
    pair. But it is not the same thing as a parse failure, and
    :func:`compare` counts the two separately for exactly that reason: a run that
    abstained 80 times and one that failed to parse 80 times are different findings, and
    a single "not scored" tally cannot tell them apart. Use
    :func:`is_declared_unsure` to make the distinction.
    """
    if record is None:
        return None
    pred = record.get("pred_3class")
    return pred if pred in _LABELS else None


def is_declared_unsure(record: dict[str, Any] | None) -> bool:
    """Did this row declare `unsure` rather than fail to produce a verdict?

    False for a missing row, a parse failure and every condition but `UN`.
    """
    return record is not None and record.get("pred_3class") == UNSURE


def _codes(values: Sequence[str], labels: Sequence[str]) -> np.ndarray:
    index = {label: i for i, label in enumerate(labels)}
    return np.asarray([index[v] for v in values], dtype=np.int64)


def _matrix(gold: np.ndarray, pred: np.ndarray, n_labels: int) -> np.ndarray:
    """Confusion matrix from integer label codes — the vectorised `score._confusion`."""
    flat = np.bincount(gold * n_labels + pred, minlength=n_labels * n_labels)
    return flat.reshape(n_labels, n_labels)


def _cluster_index(cluster_ids: Sequence[str]) -> list[np.ndarray]:
    """Item positions grouped by cluster, in first-appearance order (the bootstrap's unit)."""
    order: dict[str, list[int]] = {}
    for i, cid in enumerate(cluster_ids):
        order.setdefault(cid, []).append(i)
    return [np.asarray(v, dtype=np.int64) for v in order.values()]


# ---------------------------------------------------------------------------------
# the two interval designs
# ---------------------------------------------------------------------------------
def paired_cluster_delta_ci(
    gold: Sequence[str],
    pred_original: Sequence[str],
    pred_replicate: Sequence[str],
    cluster_ids: Sequence[str],
    labels: Sequence[str],
    metric: Callable[[np.ndarray], float],
    *,
    resamples: int = BOOTSTRAP_RESAMPLES,
    seed: int = SEED,
    alpha: float = 0.05,
) -> Interval:
    """Percentile CI for ``metric(replicate) - metric(original)``, paired on clusters.

    **One draw, both sides.** The cluster list is resampled once per iteration and the
    identical index array is applied to both runs. Resampling the two sides independently
    (what `score.delta_with_ci` does, correctly, for two *different* item sets) would
    count the shared item-sampling noise twice and inflate this interval.
    """
    n_labels = len(labels)
    gold_c = _codes(gold, labels)
    a_c = _codes(pred_original, labels)
    b_c = _codes(pred_replicate, labels)
    point = (metric(_matrix(gold_c, b_c, n_labels))
             - metric(_matrix(gold_c, a_c, n_labels)))
    if len(gold_c) == 0:
        nan = float("nan")
        return Interval(nan, nan, nan, nan)

    groups = _cluster_index(cluster_ids)
    rng = np.random.default_rng(seed)
    values = np.empty(resamples, dtype=float)
    for i in range(resamples):
        drawn = rng.integers(0, len(groups), size=len(groups))
        idx = np.concatenate([groups[k] for k in drawn])
        g = gold_c[idx]
        values[i] = (metric(_matrix(g, b_c[idx], n_labels))
                     - metric(_matrix(g, a_c[idx], n_labels)))
    values = values[~np.isnan(values)]
    lo, hi = np.percentile(values, [100 * alpha / 2, 100 * (1 - alpha / 2)])
    return Interval(point, float(lo), float(hi), float(values.std(ddof=1)))


def conditional_delta_ci(
    gold: Sequence[str],
    pred_original: Sequence[str],
    pred_replicate: Sequence[str],
    labels: Sequence[str],
    metric: Callable[[np.ndarray], float],
    *,
    resamples: int = BOOTSTRAP_RESAMPLES,
    seed: int = SEED,
    alpha: float = 0.05,
) -> Interval:
    """Percentile CI for the delta with the **item set held fixed**.

    Only the items whose projected verdict differs between the runs are resampled (with
    replacement, count preserved); items the two runs agreed on are held exactly as
    observed. Those concordant items contribute the same amount to both sides and so
    carry no information about the difference — McNemar's argument, applied to any
    metric rather than only to a mean of per-item correctness.

    Answers "re-ask *these* items; how far does the number drift?" It must not be quoted
    as a generalising CI — but note it is **not** guaranteed narrower than the cluster
    interval, and on this data it is sometimes slightly wider. See the module docstring:
    the moved items sit almost one to a cluster, so the two designs resample nearly the
    same thing.
    """
    n_labels = len(labels)
    gold_c = _codes(gold, labels)
    a_c = _codes(pred_original, labels)
    b_c = _codes(pred_replicate, labels)
    point = (metric(_matrix(gold_c, b_c, n_labels))
             - metric(_matrix(gold_c, a_c, n_labels)))
    if len(gold_c) == 0:
        nan = float("nan")
        return Interval(nan, nan, nan, nan)

    moved = np.flatnonzero(a_c != b_c)
    stayed = np.flatnonzero(a_c == b_c)
    if moved.size == 0:
        # Nothing moved, so no re-ask drift is observable: a degenerate interval at 0
        # is the honest report, not a missing value.
        return Interval(point, point, point, 0.0)

    rng = np.random.default_rng(seed)
    values = np.empty(resamples, dtype=float)
    for i in range(resamples):
        idx = np.concatenate([stayed, rng.choice(moved, size=moved.size, replace=True)])
        g = gold_c[idx]
        values[i] = (metric(_matrix(g, b_c[idx], n_labels))
                     - metric(_matrix(g, a_c[idx], n_labels)))
    values = values[~np.isnan(values)]
    lo, hi = np.percentile(values, [100 * alpha / 2, 100 * (1 - alpha / 2)])
    return Interval(point, float(lo), float(hi), float(values.std(ddof=1)))


def mcnemar_exact_two_sided(b: int, c: int) -> float:
    """Exact two-sided McNemar = binomial sign test on the discordant pairs, p = 0.5.

    Exact rather than the chi-square approximation, which is not trustworthy at the
    counts seen here. Same implementation as `analysis.paired_refchecker_mcnemar`.
    """
    n = b + c
    if n == 0:
        return 1.0
    k = min(b, c)
    tail = sum(comb(n, i) for i in range(k + 1)) / (2 ** n)
    return min(1.0, 2 * tail)


# ---------------------------------------------------------------------------------
# one cell of the report
# ---------------------------------------------------------------------------------
@dataclass(frozen=True)
class PairedCell:
    """One (benchmark, scope, metric) comparison of the two runs."""

    benchmark: str
    scope: str
    metric: str
    n: int
    n_clusters: int
    point_original: float
    point_replicate: float
    delta: float
    cluster_ci: Interval
    conditional_ci: Interval
    n_moved: int
    #: original right / replicate wrong, and the reverse. `None` for balanced accuracy.
    b_original_right: int | None
    c_replicate_right: int | None
    mcnemar_p: float | None
    #: Each run scored on its own set — what T1/T11 and the slides print.
    point_original_as_published: float
    point_replicate_as_published: float
    delta_as_published: float

    @property
    def single_run_se(self) -> float:
        """Re-ask noise on **one** run's number, from the paired-delta spread.

        Two runs of the identical configuration are exchangeable, so if each carries
        independent re-ask noise of standard deviation ``s`` their difference carries
        ``s * sqrt(2)``. Inverting gives the drift to expect on a single reported figure
        from re-asking alone — the quantity a reader of one table actually needs.
        """
        return self.conditional_ci.se / sqrt(2)

    def to_dict(self) -> dict[str, Any]:
        out = asdict(self)
        out["cluster_ci"] = asdict(self.cluster_ci)
        out["conditional_ci"] = asdict(self.conditional_ci)
        out["single_run_se"] = self.single_run_se
        return out


def _project(
    pairs: Sequence[tuple[str, str]], clusters: Sequence[str], scope: str
) -> tuple[list[str], list[str], list[str], list[str]]:
    """Apply a scope, returning ``(gold, pred, labels, clusters)``.

    Every scope keeps every item (S2, the one scope that dropped items on gold, was
    removed), so both sides keep the same items and the pairing survives the projection
    intact.
    """
    gold, pred, labels = select_scope(pairs, scope)
    kept = list(clusters)
    assert len(kept) == len(gold), "cluster list and label list are out of step"
    return gold, pred, labels, kept


def _cell(
    *,
    benchmark: str,
    scope: str,
    metric_name: str,
    gold: Sequence[str],
    pred_a: Sequence[str],
    pred_b: Sequence[str],
    clusters: Sequence[str],
    labels: Sequence[str],
    published_a: tuple[Sequence[str], Sequence[str]],
    published_b: tuple[Sequence[str], Sequence[str]],
    resamples: int,
    seed: int,
    alpha: float,
) -> PairedCell:
    metric = METRICS[metric_name]
    n_labels = len(labels)
    gold_c, a_c, b_c = (_codes(gold, labels), _codes(pred_a, labels),
                        _codes(pred_b, labels))
    point_a = metric(_matrix(gold_c, a_c, n_labels))
    point_b = metric(_matrix(gold_c, b_c, n_labels))

    b_count = c_count = None
    p_value = None
    if metric_name in _DECOMPOSABLE:
        right_a = gold_c == a_c
        right_b = gold_c == b_c
        b_count = int(np.sum(right_a & ~right_b))
        c_count = int(np.sum(~right_a & right_b))
        p_value = mcnemar_exact_two_sided(b_count, c_count)

    def _published(side: tuple[Sequence[str], Sequence[str]]) -> float:
        g, p = side
        if not g:
            return float("nan")
        return metric(_matrix(_codes(g, labels), _codes(p, labels), n_labels))

    pub_a, pub_b = _published(published_a), _published(published_b)

    return PairedCell(
        benchmark=benchmark,
        scope=scope,
        metric=metric_name,
        n=len(gold),
        n_clusters=len(set(clusters)),
        point_original=point_a,
        point_replicate=point_b,
        delta=point_b - point_a,
        cluster_ci=paired_cluster_delta_ci(
            gold, pred_a, pred_b, clusters, labels, metric,
            resamples=resamples, seed=seed, alpha=alpha),
        conditional_ci=conditional_delta_ci(
            gold, pred_a, pred_b, labels, metric,
            resamples=resamples, seed=seed, alpha=alpha),
        n_moved=int(np.sum(a_c != b_c)),
        b_original_right=b_count,
        c_replicate_right=c_count,
        mcnemar_p=p_value,
        point_original_as_published=pub_a,
        point_replicate_as_published=pub_b,
        delta_as_published=pub_b - pub_a,
    )


# ---------------------------------------------------------------------------------
# the public entry point
# ---------------------------------------------------------------------------------
def compare(
    *,
    original: Path = ORIGINAL_PRED,
    replicate: Path = REPLICATE_PRED,
    items_path: Path | None = None,
    resamples: int = BOOTSTRAP_RESAMPLES,
    seed: int = SEED,
    alpha: float = 0.05,
) -> dict[str, Any]:
    """Every paired figure for two runs of the identical configuration.

    ``items_path=None`` takes the item file the runs' manifests name, and
    ``items/items_pilot.jsonl`` only when no manifest names one.
    """
    items_source = "given"
    if items_path is None:
        items_path = items_from_manifests(original, replicate)
        items_source = "from the runs' manifests"
        if items_path is None:
            items_path, items_source = PILOT_ITEMS, "default: no manifest names one"
    items = read_items(items_path)
    preds_a = load_predictions(original)
    preds_b = load_predictions(replicate)
    # Refuse a partial join rather than scoring one: a prediction row whose item is not
    # in the item file would otherwise be skipped by the loop below without a trace.
    known = {item["item_id"] for item in items}
    stray = {side: sorted(set(rows) - known)
             for side, rows in (("original", preds_a), ("replicate", preds_b))}
    if stray["original"] or stray["replicate"]:
        first = (stray["original"] or stray["replicate"])[0]
        raise ValueError(
            f"{len(stray['original'])} original and {len(stray['replicate'])} replicate "
            f"prediction row(s) are not in {items_path} (first: {first}); comparing would "
            f"silently drop them. Pass --items with the item file the runs were made on.")

    shared: list[dict[str, Any]] = []
    own_a: list[dict[str, Any]] = []
    own_b: list[dict[str, Any]] = []
    excluded = {"original_only": 0, "replicate_only": 0, "neither": 0}
    # Counted alongside `excluded`, never inside it. An abstention and a parse
    # failure both leave the pairing, but they leave it for opposite reasons (one is a
    # deliberate answer, the other is missing data), and a single tally would report a
    # condition-`UN` run's most interesting behaviour as an error rate. 0 on every
    # condition-A comparison, so nothing existing changes.
    unsure_counts = {"original": 0, "replicate": 0, "both": 0}
    for item in items:
        row_a = preds_a.get(item["item_id"])
        row_b = preds_b.get(item["item_id"])
        ua, ub = is_declared_unsure(row_a), is_declared_unsure(row_b)
        if ua and ub:
            unsure_counts["both"] += 1
        elif ua:
            unsure_counts["original"] += 1
        elif ub:
            unsure_counts["replicate"] += 1
        va = _verdict(row_a)
        vb = _verdict(row_b)
        base = {
            "item_id": item["item_id"],
            "benchmark": item["benchmark"],
            "gold_3class": item["gold_3class"],
            "cluster_id": item["cluster_id"],
        }
        if va is not None:
            own_a.append(base | {"pred": va})
        if vb is not None:
            own_b.append(base | {"pred": vb})
        if va is not None and vb is not None:
            shared.append(base | {"original": va, "replicate": vb})
        elif va is not None:
            excluded["original_only"] += 1
        elif vb is not None:
            excluded["replicate_only"] += 1
        else:
            excluded["neither"] += 1

    benchmarks = sorted({r["benchmark"] for r in shared})
    cells: list[PairedCell] = []
    for benchmark in [*benchmarks, "pooled"]:
        def _keep(rows: list[dict[str, Any]]) -> list[dict[str, Any]]:
            return rows if benchmark == "pooled" else [
                r for r in rows if r["benchmark"] == benchmark]

        rows = _keep(shared)
        rows_a, rows_b = _keep(own_a), _keep(own_b)
        for scope in SCOPES:
            gold, pred_a, labels, clusters = _project(
                [(r["gold_3class"], r["original"]) for r in rows],
                [r["cluster_id"] for r in rows], scope)
            _, pred_b, _, _ = _project(
                [(r["gold_3class"], r["replicate"]) for r in rows],
                [r["cluster_id"] for r in rows], scope)

            pub_a = select_scope(
                [(r["gold_3class"], r["pred"]) for r in rows_a], scope)[:2]
            pub_b = select_scope(
                [(r["gold_3class"], r["pred"]) for r in rows_b], scope)[:2]

            for metric_name in METRICS:
                cells.append(_cell(
                    benchmark=benchmark, scope=scope, metric_name=metric_name,
                    gold=gold, pred_a=pred_a, pred_b=pred_b, clusters=clusters,
                    labels=labels, published_a=pub_a, published_b=pub_b,
                    resamples=resamples, seed=seed, alpha=alpha))

    # ---- verdict movement, the raw 3-class flip rate -----------------------------
    flips: dict[str, dict[str, Any]] = {}
    for benchmark in [*benchmarks, "pooled"]:
        rows = shared if benchmark == "pooled" else [
            r for r in shared if r["benchmark"] == benchmark]
        moved = [r for r in rows if r["original"] != r["replicate"]]
        interval = _flip_rate_ci(rows, resamples=resamples, seed=seed, alpha=alpha)
        flips[benchmark] = {
            "n": len(rows),
            "n_moved": len(moved),
            "flip_rate": len(moved) / len(rows) if rows else float("nan"),
            "ci_lo": interval.lo,
            "ci_hi": interval.hi,
            "se": interval.se,
            "involving_not_mentioned": sum(
                1 for r in moved
                if "not_mentioned" in (r["original"], r["replicate"])),
            # Near-equal to n_moved means the flips scatter one to a claim rather than
            # clumping, which is why clustering barely moves the delta's interval even
            # though it matters for the levels.
            "moved_clusters": len({r["cluster_id"] for r in moved}),
            "n_clusters": len({r["cluster_id"] for r in rows}),
        }

    return {
        "original": str(original),
        "replicate": str(replicate),
        "items": str(items_path),
        "items_source": items_source,
        "n_items": len(items),
        "n_shared": len(shared),
        "n_scored_original": len(own_a),
        "n_scored_replicate": len(own_b),
        "excluded": excluded,
        # Its own key beside `excluded`, never inside it.
        "declared_unsure": unsure_counts,
        "resamples": resamples,
        "seed": seed,
        "alpha": alpha,
        "flips": flips,
        "cells": [c.to_dict() for c in cells],
    }


def _flip_rate_ci(
    rows: Sequence[dict[str, Any]], *, resamples: int, seed: int, alpha: float
) -> Interval:
    """Cluster-bootstrap CI on the share of items whose verdict moved."""
    if not rows:
        nan = float("nan")
        return Interval(nan, nan, nan, nan)
    moved = np.asarray(
        [r["original"] != r["replicate"] for r in rows], dtype=float)
    groups = _cluster_index([r["cluster_id"] for r in rows])
    rng = np.random.default_rng(seed)
    values = np.empty(resamples, dtype=float)
    for i in range(resamples):
        drawn = rng.integers(0, len(groups), size=len(groups))
        idx = np.concatenate([groups[k] for k in drawn])
        values[i] = float(moved[idx].mean())
    lo, hi = np.percentile(values, [100 * alpha / 2, 100 * (1 - alpha / 2)])
    return Interval(float(moved.mean()), float(lo), float(hi),
                    float(values.std(ddof=1)))


# ---------------------------------------------------------------------------------
# rendering
# ---------------------------------------------------------------------------------
#: No S2 (the binary scope that dropped the silent class); S3 is the headline.
_SCOPE_NAME: Final[dict[str, str]] = {
    "S1": "S1 — binary, grounded vs not",
    "S3": "S3 — native 3-class exact match (headline)",
}
_METRIC_NAME: Final[dict[str, str]] = {
    "exact_match": "accuracy (exact match)",
    "balanced_accuracy": "balanced accuracy",
}


def _pp(value: float) -> str:
    """Percentage points, signed — the unit the slides quote deltas in."""
    return f"{value * 100:+.1f}"


def render(result: dict[str, Any]) -> str:
    lines = [
        "# Run-to-run confidence intervals — the same items, asked twice",
        "",
        f"* original  : `{Path(result['original']).name}`",
        f"* replicate : `{Path(result['replicate']).name}`",
        f"* items     : `{result['items']}` (n={result['n_items']}"
        + (f"; {result['items_source']})" if result.get("items_source") else ")"),
        f"* compared on **{result['n_shared']} items scored by BOTH runs** "
        f"(original scored {result['n_scored_original']}, "
        f"replicate {result['n_scored_replicate']}; excluded "
        f"{result['excluded']['original_only']} original-only, "
        f"{result['excluded']['replicate_only']} replicate-only, "
        f"{result['excluded']['neither']} neither)",
        f"* {result['resamples']:,} bootstrap resamples, seed {result['seed']}, "
        f"{(1 - result['alpha']) * 100:.0f}% percentile intervals",
        "",
        "`delta = replicate − original`, in percentage points.",
        "",
        "## How much do the answers themselves move?",
        "",
        "| set | items | verdicts changed | flip rate [95% CI] | of which involve "
        "`not_mentioned` | clusters holding a change |",
        "|---|---:|---:|---|---:|---|",
    ]
    for name, cell in result["flips"].items():
        lines.append(
            f"| {name} | {cell['n']} | {cell['n_moved']} | "
            f"{cell['flip_rate']:.1%} [{cell['ci_lo']:.1%}, {cell['ci_hi']:.1%}] | "
            f"{cell['involving_not_mentioned']} | "
            f"{cell['moved_clusters']} of {cell['n_clusters']} |")

    lines += [
        "",
        "## Reproducing the published figures",
        "",
        "Each run on **its own** scored set, which is what `report.py` prints and what the "
        "Week-4 slides quote. Unpaired, so the two sides do not share a denominator — "
        "shown to make the slide numbers traceable, not to be compared against.",
        "",
        "| set | scope | original | replicate | Δ (pp) |",
        "|---|---|---:|---:|---:|",
    ]
    for cell in result["cells"]:
        if cell["metric"] != "exact_match" or cell["benchmark"] == "pooled":
            continue
        lines.append(
            f"| {cell['benchmark']} | {cell['scope']} | "
            f"{cell['point_original_as_published']:.1%} | "
            f"{cell['point_replicate_as_published']:.1%} | "
            f"{_pp(cell['delta_as_published'])} |")

    lines += [
        "",
        "## The metric deltas",
        "",
        "`cluster` generalises over claims **and** re-asking (quote this one next to a "
        "published delta). `fixed-item` holds the items constant and resamples only the "
        "verdicts that moved — the drift to expect from pressing go again.",
        "",
    ]
    for benchmark in result["flips"]:
        cells = [c for c in result["cells"] if c["benchmark"] == benchmark]
        if not cells:
            continue
        lines += [
            f"### {benchmark}",
            "",
            "| scope | metric | n | original | replicate | Δ (pp) | "
            "Δ 95% CI, cluster | Δ 95% CI, fixed-item | McNemar |",
            "|---|---|---:|---:|---:|---:|---|---|---|",
        ]
        for cell in cells:
            mc = (f"b={cell['b_original_right']} c={cell['c_replicate_right']} "
                  f"p={cell['mcnemar_p']:.3f}"
                  if cell["mcnemar_p"] is not None else "—")
            lines.append(
                f"| {cell['scope']} | {_METRIC_NAME[cell['metric']]} | {cell['n']} | "
                f"{cell['point_original']:.3f} | {cell['point_replicate']:.3f} | "
                f"{_pp(cell['delta'])} | "
                f"[{_pp(cell['cluster_ci']['lo'])}, {_pp(cell['cluster_ci']['hi'])}] | "
                f"[{_pp(cell['conditional_ci']['lo'])}, "
                f"{_pp(cell['conditional_ci']['hi'])}] | {mc} |")
        lines.append("")

    lines += [
        "## Re-ask noise on a single reported number",
        "",
        "Two runs of one configuration are exchangeable, so a paired-delta spread of "
        "`s√2` implies `s` on either run alone. Read this as the ± to attach to any one "
        "figure **from re-asking**, on top of the sampling interval already in T1.",
        "",
        "| set | scope | metric | ± 1 SD (pp) | ≈ 95% band (pp) |",
        "|---|---|---|---:|---:|",
    ]
    for cell in result["cells"]:
        se = cell["single_run_se"]
        lines.append(
            f"| {cell['benchmark']} | {cell['scope']} | {_METRIC_NAME[cell['metric']]} "
            f"| {se * 100:.2f} | ±{1.96 * se * 100:.2f} |")

    lines += [
        "",
        "> ⚠️ The `fixed-item` interval conditions on this exact item set. It answers "
        "\"re-run these items\"; it does **not** generalise to other claims and must "
        "never be quoted as a confidence interval on the metric itself. It is also "
        "**not** guaranteed narrower than the `cluster` interval, and here it is "
        "sometimes slightly wider — the changed verdicts sit almost one to a cluster "
        "(see the table above), so the two designs resample nearly the same items and "
        "clustering has almost nothing left to inflate.",
        "",
        "> ⚠️ Both intervals rest on **n=2 runs**. They estimate re-ask spread from a "
        "single observed difference, so they are indicative, not tight. A third run "
        "would bound them directly.",
    ]
    return "\n".join(lines)


def _final_benchmark(originals: Sequence[Path], replicates: Sequence[Path], args: argparse.Namespace,
                     FS: Any) -> int:
    """Two runs on the final matched benchmark, paired on the statements both answered, on both
    versions with every grading, per arm and pooled, plus how many verdicts differ. Each run is both halves'
    files. Writes only to an output path given explicitly."""
    from src.artifacts import configure_console, write_text_retry
    configure_console()
    if not all(FS.is_final_run(p) for p in (*originals, *replicates)):
        print("\nREFUSED: a run on the final matched benchmark can only be compared with another run on it.")
        return 1
    try:
        # --bigpilot scores both runs on the big pilot, cutting a full-benchmark run's rows to it
        a = FS.load_run(originals, cut=args.bigpilot, allow_routes=args.allow_mixed_routes)
        b = FS.load_run(replicates, cut=args.bigpilot, allow_routes=args.allow_mixed_routes)
    except FS.FinalStatsError as exc:
        print(f"\nREFUSED: {exc}")
        return 1
    for run in (a, b):
        problem = FS.require_complete(run, allow_partial=args.allow_partial)
        if problem:
            print(f"\nREFUSED: {problem}\nNothing was written.")
            return 1
    try:      # two runs on different statement sets are refused here, not by a traceback
        text, result = FS.render_paired(a, b, resamples=args.resamples, seed=args.seed,
                                        names=("original", "replicate"))
    except FS.FinalStatsError as exc:
        print(f"\nREFUSED: {exc}\nNothing was written.")
        return 1
    print(text)
    for target, payload in ((args.json_out, FS.to_json(result) + "\n"), (args.markdown_out, text)):
        if target is not None:
            write_text_retry(target, payload)
            print(f"wrote {target}")
    return 0


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    # One file per run, as always; a run on the final matched benchmark gives both halves'
    # files (scientific, general) and is compared through analysis.final_benchmark_stats.
    parser.add_argument("--original", type=Path, nargs="+", default=ORIGINAL_PRED)
    parser.add_argument("--replicate", type=Path, nargs="+", default=REPLICATE_PRED)
    parser.add_argument("--allow-partial", action="store_true",
                        help="final matched benchmark only: compare runs missing statements, on purpose")
    parser.add_argument("--bigpilot", action="store_true",
                        help="compare on the BIG PILOT, cutting a full-benchmark run's rows to its statements "
                             "(every one must have a row); runs made on the big pilot are compared there without it")
    parser.add_argument("--allow-mixed-routes", action="store_true",
                        help="a run's answers may come through two routes of one model")
    parser.add_argument(
        "--items", dest="items_path", type=Path, default=None,
        help="default: the item file both runs' manifests name (items/items_pilot.jsonl "
             "when none does). Refused if any prediction row is not in it.")
    parser.add_argument("--resamples", type=int, default=BOOTSTRAP_RESAMPLES)
    parser.add_argument("--seed", type=int, default=SEED)
    parser.add_argument("--alpha", type=float, default=0.05)
    parser.add_argument("--json-out", type=Path, default=None)
    parser.add_argument("--markdown-out", type=Path, default=None)
    args = parser.parse_args(argv)
    originals = args.original if isinstance(args.original, list) else [args.original]
    replicates = args.replicate if isinstance(args.replicate, list) else [args.replicate]

    from analysis import final_benchmark_stats as FS
    if any(FS.is_final_run(p) for p in (*originals, *replicates)):
        return _final_benchmark(originals, replicates, args, FS)
    if len(originals) != 1 or len(replicates) != 1:
        parser.error("several predictions files per run are for a run on the final matched benchmark (one per "
                     "half); every other run is one file")

    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(name)s: %(message)s")
    result = compare(
        original=originals[0],
        replicate=replicates[0],
        items_path=args.items_path,
        resamples=args.resamples,
        seed=args.seed,
        alpha=args.alpha,
    )
    document = render(result)
    print(document)

    if args.json_out:
        args.json_out.parent.mkdir(parents=True, exist_ok=True)
        args.json_out.write_text(
            json.dumps(result, indent=2, sort_keys=True) + "\n", encoding="utf-8")
        print(f"\nwrote {args.json_out}")
    if args.markdown_out:
        args.markdown_out.parent.mkdir(parents=True, exist_ok=True)
        args.markdown_out.write_text(document + "\n", encoding="utf-8")
        print(f"wrote {args.markdown_out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
