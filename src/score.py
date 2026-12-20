"""Metrics, comparison scopes and the cluster bootstrap.

**Headline metric is balanced accuracy, not F1.** Base rates differ enormously across
benchmarks and strata: ClimateCheck test is 60.7% positive under S1, TRIVIA+ is ~34.8%
overall but 14.4% on CovidQA and 50.0% on DROP. Binary F1 with "unsupported" as the
positive class is not comparable across different base rates, so it cannot carry the
domain-shift claim.

**Two scopes, not three, and no MCC.** The old S2 (supported
vs. contradicted, every statement whose gold is ``not_mentioned`` left out) is gone: on the
final matched benchmark it threw away part of the statements for no reason. Every score
keeps every statement: S1 (supported vs. unsupported) and S3 (three classes, whose
balanced accuracy is the headline). The Matthews correlation coefficient is no longer
computed anywhere.

**The bootstrap resamples clusters, not items**. ClimateCheck's 1,904 test pairs
sit over 176 claims at ~10.8 pairs each; the claim text is identical across a claim's
rows, so a detector that misreads a claim plausibly errs on all of them. An item-level
bootstrap gives intervals that are far too narrow and is simply wrong here. The same
applies to TRIVIA+ at the sentence unit, where sentences of one response share an article.

The design effect is measured, not assumed: both bootstraps are run and
``deff = (se_cluster / se_item) ** 2``, with ``n_eff = n / deff``. That is directly
interpretable and needs no ICC estimate.
"""

from __future__ import annotations

import logging
from collections import Counter
from dataclasses import asdict, dataclass, field
from typing import Any, Callable, Final, Iterable, Sequence

import numpy as np

from src.parse import PARSE_FAILURE, UNSURE
from src.schema import GOLD_3CLASS

logger = logging.getLogger(__name__)

__all__ = [
    "BOOTSTRAP_RESAMPLES",
    "LENGTH_BANDS",
    "LENGTH_BAND_NAMES",
    "LENGTH_BAND_TO_T7",
    "PARSE_FAILURE_VOID_THRESHOLD",
    "SCOPES",
    "SCOPE_TWO_CLASS",
    "SEED",
    "TWO_CLASS_LABELS",
    "CellResult",
    "Interval",
    "bootstrap_metric",
    "delta_with_ci",
    "label_scores",
    "length_band",
    "score_cell",
    "select_scope",
    "select_two_class",
    "two_class_gold",
]

SEED: Final[int] = 20260731
BOOTSTRAP_RESAMPLES: Final[int] = 10_000

#: The comparison scopes, both computed from the same 3-class predictions. One call
#: yields every scope; they are not separate conditions.
#:
#: The old S2 is removed. It dropped every statement whose gold
#: is ``not_mentioned`` and graded supported vs. contradicted on the rest, which threw away
#: part of the final matched benchmark for no reason. Both scopes left keep every statement.
#: The names stay S1 / S3 so every older table and record still reads the same.
SCOPES: Final[tuple[str, str]] = ("S1", "S3")
#: The removed scope, named only so a stale caller is told what happened to it.
_REMOVED_SCOPES: Final[dict[str, str]] = {
    "S2": ("S2 (supported vs. contradicted, statements whose gold is not_mentioned left out) was "
           "removed: every score keeps every statement. Use S3 (three "
           "classes, the headline) or S1 (supported vs. unsupported)"),
}

#: Above this, a stratum's comparison is void.
PARSE_FAILURE_VOID_THRESHOLD: Final[float] = 0.05

#: The complete version's one grading: two classes over every statement, the gold read
#: from ``gold_binary`` so a binary-only CAP answer is scored on its own label
#: (supported -> supported; contradicted and not mentioned -> unsupported; CAP's ``n`` -> supported,
#: ``y`` -> unsupported). Not one of the comparison scopes and never routed through ``select_scope``, whose
#: refusal of a gold outside the three classes stands. On a three-class row it equals S1 exactly.
SCOPE_TWO_CLASS: Final[str] = "two_class"
#: The two classes' names, in table order; ``"0"`` / ``"1"`` inside the metrics, as at S1.
TWO_CLASS_LABELS: Final[tuple[str, str]] = ("supported", "unsupported")

_POSITIVE: Final[int] = 1   # 1 = unsupported, 0 = grounded. No exceptions.


# ---------------------------------------------------------------------------------
# length bands: the standing check on the length confound
# ---------------------------------------------------------------------------------
#: Five fixed cut points on ``evidence_chars``, half-open ``[lo, hi)``.
#:
#: **Constants, never quantiles.** Quantile bands recompute when the population
#: changes, so adding the census's 139 CovidQA rows (median 25,132 chars against
#: DROP's 1,093) would silently shift every boundary and make new tables
#: incomparable with old ones. Fixed cut points survive population change.
#:
#: Banding is on the **source**, not the candidate: the hypothesis is about finding a
#: needle in a haystack, which is a property of the haystack.
LENGTH_BANDS: Final[tuple[tuple[str, int, int | None], ...]] = (
    ("<1K", 0, 1_000),
    ("1K-2.5K", 1_000, 2_500),
    ("2.5K-5K", 2_500, 5_000),
    ("5K-20K", 5_000, 20_000),
    (">=20K", 20_000, None),
)

LENGTH_BAND_NAMES: Final[tuple[str, ...]] = tuple(name for name, _, _ in LENGTH_BANDS)

#: The five bands **nest exactly** inside T7's three protocol bands: collapsing
#: 2+3 gives T7's ``1K-5K`` and 4+5 gives its ``>5K``. T7's ``strata.len_band`` is
#: written at load time and is TRIVIA+-only; this scheme is computed at scoring time,
#: covers both benchmarks, and is additional rather than a replacement. The nesting is
#: asserted by the tests.
LENGTH_BAND_TO_T7: Final[dict[str, str]] = {
    "<1K": "short_lt1k",
    "1K-2.5K": "medium_1k_5k",
    "2.5K-5K": "medium_1k_5k",
    "5K-20K": "long_gt5k",
    ">=20K": "long_gt5k",
}


def length_band(evidence_chars: int) -> str:
    """Band an item by the length of its **source document**.

    A pure function of ``evidence_chars`` with no branching on benchmark, source or
    dataset, so CovidQA (whose articles are ~23x DROP's) bands by exactly the same
    rule as everything else and needs no code change to appear.

    Half-open and low-inclusive: ``evidence_chars == 1000`` is ``1K-2.5K``, never
    ``<1K``.
    """
    if evidence_chars < 0:
        raise ValueError(f"evidence_chars must be non-negative, got {evidence_chars}")
    for name, lo, hi in LENGTH_BANDS:
        if lo <= evidence_chars and (hi is None or evidence_chars < hi):
            return name
    raise AssertionError(  # pragma: no cover - the bands cover [0, inf)
        f"length bands do not cover {evidence_chars}"
    )


@dataclass(frozen=True)
class Interval:
    """A point estimate with a percentile bootstrap CI."""

    point: float
    lo: float
    hi: float
    se: float

    def __str__(self) -> str:
        return f"{self.point:.3f} [{self.lo:.3f}, {self.hi:.3f}]"


@dataclass
class CellResult:
    """Everything reported for one cell of one table."""

    scope: str
    n: int
    n_scored: int
    n_parse_failures: int
    parse_failure_rate: float
    stratum_void: bool
    balanced_accuracy: float
    macro_f1: float
    binary_f1: float
    binary_precision: float
    binary_recall: float
    accuracy: float
    confusion: dict[str, dict[str, int]]
    labels: list[str]
    support: dict[str, int]
    #: Condition ``UN``'s third bucket. Items on which the model declared
    #: ``unsure``: excluded from every metric here, counted and rated on their own.
    #:
    #: **Never summed with ``n_parse_failures``, and deliberately not inside it.** The pipeline
    #: voids a stratum whose *parse-failure* rate exceeds 5%, and an abstention is a
    #: successful forced tool call, so folding the two would void an arm at any
    #: abstention rate above 5%, on evidence the error path invented. ``stratum_void``
    #: above is computed from :attr:`parse_failure_rate` alone.
    #:
    #: Note: ``n`` is every row; ``n_scored`` is what reached the metrics; the three buckets
    #: are ``n_scored``, ``n_unsure`` and ``n_parse_failures``. **Do not read
    #: ``n - n_scored`` as "failures"**: on this condition it is failures *plus* abstentions.
    n_unsure: int = 0
    #: :attr:`n_unsure` over **every** row in the cell, including parse failures. An
    #: abstention rate is a property of what was asked, not of what happened to parse.
    unsure_rate: float = 0.0
    base_rate_positive: float | None = None
    weighted_precision: float | None = None
    weighted_recall: float | None = None
    weighted_f1: float | None = None
    n_clusters: int | None = None
    ci: dict[str, Interval] = field(default_factory=dict)
    design_effect: dict[str, float] = field(default_factory=dict)
    effective_n: dict[str, float] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        out = asdict(self)
        out["ci"] = {k: asdict(v) for k, v in self.ci.items()}
        return out


# ---------------------------------------------------------------------------------
# scope selection
# ---------------------------------------------------------------------------------
def select_scope(
    pairs: Sequence[tuple[str, str]], scope: str
) -> tuple[list[str], list[str], list[str]]:
    """Project ``(gold_3class, pred_3class)`` pairs onto one comparison scope.

    * ``S1``: binary, all classes. ``supported`` -> 0; ``contradicted`` u
      ``not_mentioned`` -> 1. Maximally powered, most confounded by class composition.
    * ``S3``: native 3-class, reported as-is. Its balanced accuracy is the headline.

    Both keep every statement. ``S2`` (gold ``not_mentioned`` dropped) was removed
    and is refused with a message saying so.

    Returns ``(gold, pred, labels)``, where labels is the label space for the scope.
    A ``not_mentioned`` prediction is mapped to 1 (unsupported) at S1, since that is what
    the prediction asserts on the binary question.
    """
    if scope in _REMOVED_SCOPES:
        raise ValueError(_REMOVED_SCOPES[scope])
    if scope not in SCOPES:
        raise ValueError(f"scope must be one of {SCOPES}, got {scope!r}")

    # A declared `unsure` (condition UN) must never reach here, and this refuses it loudly
    # rather than folding it away. The S1 projection below is `"1" if p !=
    # "supported"`, which is true for `unsure`, so without this guard an abstention
    # would be silently scored as the assertion "not grounded", landing in exactly the
    # binary cell as `not_mentioned` and destroying the one distinction condition UN
    # exists to measure. No error, no trace.
    #
    # S3 would have failed anyway (`_confusion` raises a bare `KeyError: 'unsure'`),
    # but a KeyError three frames down naming no condition is not the failure this
    # deserves, and S1 never reaches it.
    #
    # The correct call site filters first: `score_cell` above, and `report.scored_rows`
    # for the handful of places that project without going through it.
    unsure_preds = sum(1 for _, p in pairs if p == UNSURE)
    if unsure_preds:
        raise ValueError(
            f"{unsure_preds} of {len(pairs)} prediction(s) are {UNSURE!r}, which has no "
            f"place in any scope: at S1 it would be folded into '1' (unsupported) and "
            f"become indistinguishable from `not_mentioned`, which is the one distinction "
            f"condition UN exists to measure. Filter it out first — "
            f"`score.score_cell` and `report.scored_rows` both do — and report it as its "
            f"own rate."
        )

    # The same hole on the gold side. A binary-only item (CAP: `gold_3class` None,
    # `strata.gold_scheme` "binary_only") has no three-class label, and `g != "supported"` is true
    # for None: S1 would score every such item as '1' (unsupported), a supported CAP answer
    # counted as unsupported, with no error. Refused, with any other gold outside the three
    # classes. Binary-only items are scored on their `gold_binary` by ``select_two_class``.
    bad_gold = [g for g, _ in pairs if g not in GOLD_3CLASS]
    if bad_gold:
        raise ValueError(
            f"{len(bad_gold)} of {len(pairs)} gold label(s) are outside {GOLD_3CLASS} "
            f"(first: {bad_gold[0]!r}). A gold of None is a BINARY-ONLY item (CAP): it has no "
            f"three-class label, and at S1 it would be folded into '1' (unsupported) whatever "
            f"its own label says. Score such items on their `gold_binary`, never through this "
            f"projection."
        )

    if scope == "S3":
        return ([g for g, _ in pairs], [p for _, p in pairs], list(GOLD_3CLASS))

    gold = ["1" if g != "supported" else "0" for g, _ in pairs]
    pred = ["1" if p != "supported" else "0" for _, p in pairs]
    return gold, pred, ["0", "1"]


def two_class_gold(row: dict[str, Any]) -> str:
    """A row's two-class gold, ``"0"`` (supported) or ``"1"`` (unsupported), from
    ``gold_binary``. On a row that has a three-class label it must equal what that label derives
    to (supported -> 0, anything else -> 1), or the row is refused: two gold fields that disagree
    are a corrupt row, not a choice between them."""
    binary = row.get("gold_binary")
    if not isinstance(binary, int) or isinstance(binary, bool) or binary not in (0, 1):
        raise ValueError(f"{row.get('item_id')}: gold_binary {binary!r} is not 0 or 1")
    gold3 = row.get("gold_3class")
    if gold3 is not None:
        if gold3 not in GOLD_3CLASS:
            raise ValueError(f"{row.get('item_id')}: gold_3class {gold3!r} is outside {GOLD_3CLASS}")
        if binary != (0 if gold3 == "supported" else 1):
            raise ValueError(f"{row.get('item_id')}: gold_binary {binary} does not follow gold_3class "
                             f"{gold3!r} — a corrupt row")
    return str(binary)


def select_two_class(rows: Sequence[dict[str, Any]]) -> tuple[list[str], list[str], list[str]]:
    """Project scored rows onto the complete version's two classes.

    Gold from ``gold_binary`` (:func:`two_class_gold`); prediction ``supported`` -> ``"0"``,
    ``contradicted`` or ``not_mentioned`` -> ``"1"`` (both say the statement is not supported).
    A declared ``unsure`` and anything outside the three labels are refused, never folded in.
    Returns ``(gold, pred, ["0", "1"])``.
    """
    gold, pred = [], []
    for row in rows:
        p = row.get("pred_3class")
        if p == UNSURE or p not in GOLD_3CLASS:
            raise ValueError(f"{row.get('item_id')}: prediction {p!r} has no place in the two-class "
                             f"grading — filter unscored rows first (score_cell does)")
        gold.append(two_class_gold(row))
        pred.append("0" if p == "supported" else "1")
    return gold, pred, ["0", "1"]


# ---------------------------------------------------------------------------------
# metrics
# ---------------------------------------------------------------------------------
def _confusion(gold: Sequence[str], pred: Sequence[str],
               labels: Sequence[str]) -> np.ndarray:
    index = {label: i for i, label in enumerate(labels)}
    k = len(labels)
    # Counted in plain lists and converted once: per-cell numpy item assignment is
    # ~10x slower, and this runs twice per bootstrap resample. Same int64 matrix.
    counts = [[0] * k for _ in range(k)]
    for g, p in zip(gold, pred, strict=True):
        counts[index[g]][index[p]] += 1
    return np.asarray(counts, dtype=np.int64).reshape(k, k)


def _balanced_accuracy(matrix: np.ndarray) -> float:
    """Mean per-class recall, over classes that actually occur in gold."""
    support = matrix.sum(axis=1)
    present = support > 0
    if not present.any():
        return float("nan")
    recalls = np.divide(
        np.diag(matrix)[present], support[present],
        out=np.zeros(int(present.sum()), dtype=float), where=support[present] > 0,
    )
    return float(recalls.mean())


def _prf(matrix: np.ndarray, idx: int) -> tuple[float, float, float]:
    tp = float(matrix[idx, idx])
    fp = float(matrix[:, idx].sum() - tp)
    fn = float(matrix[idx, :].sum() - tp)
    precision = tp / (tp + fp) if (tp + fp) else 0.0
    recall = tp / (tp + fn) if (tp + fn) else 0.0
    f1 = 2 * precision * recall / (precision + recall) if (precision + recall) else 0.0
    return precision, recall, f1


def _macro_f1(matrix: np.ndarray) -> float:
    support = matrix.sum(axis=1)
    scores = [_prf(matrix, i)[2] for i in range(matrix.shape[0]) if support[i] > 0]
    return float(np.mean(scores)) if scores else float("nan")


def _weighted_prf(matrix: np.ndarray) -> tuple[float, float, float]:
    support = matrix.sum(axis=1)
    total = support.sum()
    if not total:
        return float("nan"), float("nan"), float("nan")
    p = r = f = 0.0
    for i in range(matrix.shape[0]):
        if not support[i]:
            continue
        pi, ri, fi = _prf(matrix, i)
        weight = support[i] / total
        p += weight * pi
        r += weight * ri
        f += weight * fi
    return float(p), float(r), float(f)


def _metrics(gold: Sequence[str], pred: Sequence[str],
             labels: Sequence[str]) -> dict[str, Any]:
    # No MCC: the Matthews correlation coefficient is not computed anywhere.
    matrix = _confusion(gold, pred, labels)
    out: dict[str, Any] = {
        "balanced_accuracy": _balanced_accuracy(matrix),
        "macro_f1": _macro_f1(matrix),
        "accuracy": float(np.trace(matrix) / matrix.sum()) if matrix.sum() else float("nan"),
        "confusion": {
            g: {p: int(matrix[i, j]) for j, p in enumerate(labels)}
            for i, g in enumerate(labels)
        },
        "support": {label: int(matrix[i].sum()) for i, label in enumerate(labels)},
    }
    if list(labels) == ["0", "1"]:
        precision, recall, f1 = _prf(matrix, labels.index("1"))
        out |= {"binary_precision": precision, "binary_recall": recall, "binary_f1": f1}
        total = matrix.sum()
        out["base_rate_positive"] = (
            float(matrix[labels.index("1")].sum() / total) if total else float("nan")
        )
    else:
        precision, recall, f1 = _weighted_prf(matrix)
        out |= {
            "binary_precision": float("nan"), "binary_recall": float("nan"),
            "binary_f1": float("nan"),
            "weighted_precision": precision, "weighted_recall": recall,
            "weighted_f1": f1,
        }
    return out


# ---------------------------------------------------------------------------------
# cluster bootstrap
# ---------------------------------------------------------------------------------
def _cluster_groups(cluster_ids: Sequence[str]) -> list[np.ndarray]:
    """Row indices of each cluster, clusters in first-appearance order.

    Built once per bootstrap, not once per resample: it depends only on the cluster ids,
    and rebuilding it 10,000 times was two-thirds of every bootstrap's runtime. The
    order is load-bearing: ``_resample_indices`` draws cluster positions, so a
    different order would pick different clusters from the same random numbers.
    """
    order: dict[str, list[int]] = {}
    for i, cid in enumerate(cluster_ids):
        order.setdefault(cid, []).append(i)
    return [np.asarray(rows, dtype=np.int64) for rows in order.values()]


def _resample_indices(
    groups: list[np.ndarray], n_rows: int, rng: np.random.Generator, *, by_cluster: bool
) -> np.ndarray:
    """One bootstrap draw. Consumes the generator exactly as it always has (one
    ``integers`` call of size ``n_rows`` (items) or ``len(groups)`` (clusters)), so a
    given seed still yields the same intervals to the last bit."""
    if not by_cluster:
        return rng.integers(0, n_rows, size=n_rows)
    drawn = rng.integers(0, len(groups), size=len(groups))
    if not len(drawn):
        return np.asarray([], dtype=np.int64)
    return np.concatenate([groups[k] for k in drawn.tolist()])


def bootstrap_metric(
    gold: Sequence[str],
    pred: Sequence[str],
    cluster_ids: Sequence[str],
    labels: Sequence[str],
    metric: Callable[[Sequence[str], Sequence[str], Sequence[str]], float],
    *,
    resamples: int = BOOTSTRAP_RESAMPLES,
    seed: int = SEED,
    alpha: float = 0.05,
) -> tuple[Interval, float, float]:
    """Percentile CI by cluster bootstrap, plus the measured design effect.

    For ClimateCheck this draws 176 ``cluster_id``s with replacement and takes **all**
    rows of each drawn cluster.

    Returns ``(interval, design_effect, effective_n)``.
    """
    gold_arr = np.asarray(gold, dtype=object)
    pred_arr = np.asarray(pred, dtype=object)
    point = metric(gold, pred, labels)
    n = len(gold_arr)
    if n == 0:
        nan = float("nan")
        return Interval(nan, nan, nan, nan), nan, nan

    groups = _cluster_groups(cluster_ids)
    draws: dict[bool, np.ndarray] = {}
    for by_cluster in (True, False):
        rng = np.random.default_rng(seed)
        values = np.empty(resamples, dtype=float)
        for i in range(resamples):
            idx = _resample_indices(groups, len(cluster_ids), rng, by_cluster=by_cluster)
            values[i] = metric(gold_arr[idx].tolist(), pred_arr[idx].tolist(), labels)
        draws[by_cluster] = values[~np.isnan(values)]

    cluster_draws = draws[True]
    item_draws = draws[False]
    lo, hi = np.percentile(cluster_draws, [100 * alpha / 2, 100 * (1 - alpha / 2)])
    se_cluster = float(cluster_draws.std(ddof=1))
    se_item = float(item_draws.std(ddof=1))

    # A metric that is constant under resampling has no variance to inflate, so the
    # design effect is 1 by definition, not undefined. Only a cluster-varying metric
    # against a constant item-level one is genuinely unbounded.
    if se_item == 0.0:
        deff = 1.0 if se_cluster == 0.0 else float("inf")
    else:
        deff = (se_cluster / se_item) ** 2

    n_eff = n / deff if deff > 0 and np.isfinite(deff) else float("nan")
    return Interval(point, float(lo), float(hi), se_cluster), float(deff), float(n_eff)


def delta_with_ci(
    a: tuple[Sequence[str], Sequence[str], Sequence[str]],
    b: tuple[Sequence[str], Sequence[str], Sequence[str]],
    labels: Sequence[str],
    metric: Callable[[Sequence[str], Sequence[str], Sequence[str]], float],
    *,
    resamples: int = BOOTSTRAP_RESAMPLES,
    seed: int = SEED,
    alpha: float = 0.05,
) -> Interval:
    """Bootstrap CI for ``metric(a) - metric(b)``, resampling each side's clusters.

    The rule: "Every cross-domain delta gets a 95% CI, reported as
    ``Δ BA = -0.083 [-0.171, +0.006]``."
    """
    gold_a, pred_a, clusters_a = a
    gold_b, pred_b, clusters_b = b
    point = metric(gold_a, pred_a, labels) - metric(gold_b, pred_b, labels)

    ga, pa = np.asarray(gold_a, dtype=object), np.asarray(pred_a, dtype=object)
    gb, pb = np.asarray(gold_b, dtype=object), np.asarray(pred_b, dtype=object)
    groups_a, groups_b = _cluster_groups(clusters_a), _cluster_groups(clusters_b)
    rng = np.random.default_rng(seed)
    values = np.empty(resamples, dtype=float)
    for i in range(resamples):
        ia = _resample_indices(groups_a, len(clusters_a), rng, by_cluster=True)
        ib = _resample_indices(groups_b, len(clusters_b), rng, by_cluster=True)
        values[i] = (metric(ga[ia].tolist(), pa[ia].tolist(), labels)
                     - metric(gb[ib].tolist(), pb[ib].tolist(), labels))
    values = values[~np.isnan(values)]
    lo, hi = np.percentile(values, [100 * alpha / 2, 100 * (1 - alpha / 2)])
    return Interval(point, float(lo), float(hi), float(values.std(ddof=1)))


# ---------------------------------------------------------------------------------
# the public entry point
# ---------------------------------------------------------------------------------
def score_cell(
    records: Iterable[dict[str, Any]],
    *,
    scope: str,
    with_ci: bool = True,
    resamples: int = BOOTSTRAP_RESAMPLES,
    seed: int = SEED,
) -> CellResult:
    """Score one cell of one table.

    Args:
        records: dicts carrying at least ``gold_3class``, ``pred_3class`` and
            ``cluster_id``. A ``pred_3class`` of ``parse_failure`` (or ``None``) is
            counted and **excluded from the metrics**. So is a
            ``pred_3class`` of ``unsure``, but in its own counter, never summed
            with the parse failures and never mapped onto ``not_mentioned``. Only
            condition ``UN`` can produce one.
        scope: ``S1`` or ``S3``, or ``SCOPE_TWO_CLASS``, the complete version's
            two-class grading on ``gold_binary``, which also scores binary-only rows. Every
            scope keeps every scored row (S2, the one that dropped rows on gold, was removed).
    """
    rows = list(records)
    n_total = len(rows)
    # Condition UN's third bucket (declared `unsure`), removed here and counted on its own:
    # never merged with the parse failures below and never mapped onto `not_mentioned`.
    #
    # It is filtered explicitly, and in front of the `pred_3class not in GOLD_3CLASS`
    # guard further down, rather than by relaxing that guard to admit a fourth value.
    # The guard is what stops a stray label reaching a confusion matrix (for every
    # condition, not just this one), so widening it to let `unsure` through would remove
    # the protection everywhere in order to serve one arm. Filtering in front of it is
    # the narrower change, and the guard still fires on anything genuinely unexpected.
    #
    # It is not inside `n_failures`, and that is the whole point. The pipeline voids a stratum
    # whose parse-failure rate exceeds 5%; an `unsure` is a *successful* forced tool call
    # whose value is inside the enum condition UN sends, so counting it as a failure
    # would void an arm at any abstention rate above 5% on evidence the error path
    # invented. `stratum_void` below is still computed from `failure_rate` alone.
    #
    # Zero rows on every other condition, so `unsure` is `[]`, `scored` is
    # exactly the full list, and this cell is byte-for-byte unchanged
    # (pinned by `tests/test_condition_unsure.py`).
    unsure = [r for r in rows if r.get("pred_3class") == UNSURE]
    n_unsure = len(unsure)
    unsure_rate = n_unsure / n_total if n_total else 0.0
    scored = [
        r for r in rows
        if r.get("pred_3class") not in (None, PARSE_FAILURE, UNSURE)
    ]
    n_failures = n_total - len(scored) - n_unsure
    failure_rate = n_failures / n_total if n_total else 0.0
    if failure_rate > PARSE_FAILURE_VOID_THRESHOLD:
        logger.warning(
            "parse-failure rate %.1f%% exceeds the %.0f%% threshold — this stratum's "
            "comparison is VOID", failure_rate * 100,
            PARSE_FAILURE_VOID_THRESHOLD * 100,
        )

    for record in scored:
        if record["pred_3class"] not in GOLD_3CLASS:
            raise ValueError(
                f"pred_3class {record['pred_3class']!r} is outside {GOLD_3CLASS}; "
                f"the parser should have emitted {PARSE_FAILURE!r}"
            )

    if scope == SCOPE_TWO_CLASS:
        # The two-class grading: every scored row, binary-only ones included, on its gold_binary.
        gold, pred, labels = select_two_class(scored)
    else:
        pairs = [(r["gold_3class"], r["pred_3class"]) for r in scored]
        gold, pred, labels = select_scope(pairs, scope)
    # Every scope keeps every scored row, so the cluster list is the rows'.
    clusters = [r["cluster_id"] for r in scored]
    assert len(clusters) == len(gold), "cluster list and label list are out of step"

    metrics = _metrics(gold, pred, labels)
    result = CellResult(
        scope=scope,
        n=n_total,
        n_scored=len(gold),
        n_parse_failures=n_failures,
        parse_failure_rate=failure_rate,
        stratum_void=failure_rate > PARSE_FAILURE_VOID_THRESHOLD,
        # Condition UN's abstentions: 0 / 0.0 on every other condition.
        n_unsure=n_unsure,
        unsure_rate=unsure_rate,
        balanced_accuracy=metrics["balanced_accuracy"],
        macro_f1=metrics["macro_f1"],
        binary_f1=metrics["binary_f1"],
        binary_precision=metrics["binary_precision"],
        binary_recall=metrics["binary_recall"],
        accuracy=metrics["accuracy"],
        confusion=metrics["confusion"],
        labels=list(labels),
        support=metrics["support"],
        base_rate_positive=metrics.get("base_rate_positive"),
        weighted_precision=metrics.get("weighted_precision"),
        weighted_recall=metrics.get("weighted_recall"),
        weighted_f1=metrics.get("weighted_f1"),
        n_clusters=len(set(clusters)) if clusters else 0,
    )

    if with_ci and gold:
        for name, fn in (
            ("balanced_accuracy", lambda g, p, l: _balanced_accuracy(_confusion(g, p, l))),
            ("macro_f1", lambda g, p, l: _macro_f1(_confusion(g, p, l))),
        ):
            interval, deff, n_eff = bootstrap_metric(
                gold, pred, clusters, labels, fn, resamples=resamples, seed=seed
            )
            result.ci[name] = interval
            result.design_effect[name] = deff
            result.effective_n[name] = n_eff
    return result


def label_scores(cell: CellResult) -> dict[str, dict[str, float | int]]:
    """Each label's precision, recall and F1 with its gold count (``support``) and how often
    it was predicted, read off a cell's confusion matrix with the same per-class formula macro-F1
    averages (``_prf``), so the parts and the average cannot disagree. Shown beside every
    equal-weight score, so a label with very few statements is visible instead of averaged in
    silently. ``precision`` is NaN when the label was never predicted and ``recall`` NaN when it has
    no gold statement; the F1 is then ``_prf``'s 0.0, exactly what macro-F1 counts."""
    labels = list(cell.labels)
    matrix = np.asarray([[cell.confusion[g][q] for q in labels] for g in labels], dtype=np.int64)
    out: dict[str, dict[str, float | int]] = {}
    for i, label in enumerate(labels):
        precision, recall, f1 = _prf(matrix, i)
        predicted, support = int(matrix[:, i].sum()), int(matrix[i].sum())
        out[label] = {"precision": precision if predicted else float("nan"),
                      "recall": recall if support else float("nan"),
                      "f1": f1, "support": support, "predicted": predicted}
    return out


def summarise_predictions(records: Iterable[dict[str, Any]]) -> dict[str, Any]:
    """Quick census of a predictions file: counts, parse failures, prediction rates.

    The ``predicted_rate`` block is the over-call check: the detector is a trained abstainer,
    so its ``not_mentioned`` rate must be compared against the base rate per benchmark
    **before** any headline table.
    """
    rows = list(records)
    out: dict[str, Any] = {"n": len(rows)}
    by_benchmark: dict[str, list[dict[str, Any]]] = {}
    for record in rows:
        by_benchmark.setdefault(record.get("benchmark", "?"), []).append(record)

    out["benchmarks"] = {}
    for benchmark, group in sorted(by_benchmark.items()):
        preds = [r.get("pred_3class") for r in group]
        golds = [r.get("gold_3class") for r in group]
        n_fail = sum(1 for p in preds if p in (None, PARSE_FAILURE))
        # Condition UN's third bucket, split out of `valid` so `predicted_rate` keeps
        # meaning "the rate among the three scored labels" and gate 4's over-call ratio
        # is computed over the same denominator as on every other condition. 0 on every
        # other condition, so `valid` and `predicted_rate` are unchanged there.
        #
        # `unsure_rate`'s denominator is every row in the group, not `valid`. An
        # abstention rate is a property of what was asked, and dividing it by the scored
        # set would make it move when the parse-failure rate moved.
        n_unsure = sum(1 for p in preds if p == UNSURE)
        valid = [p for p in preds if p not in (None, PARSE_FAILURE, UNSURE)]
        out["benchmarks"][benchmark] = {
            "n": len(group),
            "parse_failures": n_fail,
            "parse_failure_rate": n_fail / len(group) if group else 0.0,
            "n_unsure": n_unsure,
            "unsure_rate": n_unsure / len(group) if group else 0.0,
            "gold_rate": {k: v / len(golds) for k, v in Counter(golds).items()},
            "predicted_rate": {k: v / len(valid) for k, v in Counter(valid).items()}
            if valid else {},
        }
    return out
