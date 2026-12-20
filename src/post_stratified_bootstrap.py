"""The final benchmark's intervals: a post-stratified cluster bootstrap, a cluster bootstrap
whose every redraw is reweighted so each box (arm x gold label x length band) keeps its real count. Post-stratified,
not stratified: the groups are drawn freely and the box counts fixed afterwards by weights, because drawing inside
each box would split groups that span several boxes.

A redraw draws whole groups with replacement, as the plain cluster bootstrap does: a ClimateCheck claim
with all its abstracts, an MSumBench article, a CAP paper and, for TRIVIA+ and CovidQA, a document with every
sentence written from it. The document, not the benchmark's ``cluster_id`` (one answer): sentences from one TRIVIA+
document go wrong together beyond what their labels and length explain, and an answer almost never holds more than
one sentence (measured by ``analysis.cluster_error_bunching``). The document is the sha256 of the source text in
the committed text digests (``attach_documents``).

Each statement of the redraw then counts with its box's weight, (real count) / (count in this redraw). So every box
gets back its real count, and with them the label mix, the length mix and the label mix inside every length band:
what the benchmark fixed by design. A group stays whole; its statements may sit in different boxes and take
different weights.

* Boxes: the arm (so a score pooled over both arms keeps each arm's counts), the gold label of the grading and the
  benchmark's six length bands (``strata.arm_band``). A box holding fewer than ``MIN_GROUPS`` groups is merged into
  the next band of the same arm and label (the last one backward): a box that small is often empty in a redraw.
* A box still empty in some redraw is merged, for that redraw only, with its neighbour of the same arm and label; a
  label empty in a redraw drops out of that redraw's score, as it does in the plain cluster bootstrap. No redraw is
  skipped.
* The design effect is what the groups add with the mix held fixed: (standard error over group redraws / over
  statement redraws, the same boxes)^2.
* Seeds and draw order are the plain bootstrap's (``weighted_scores.draw``, one call per side per redraw), so a
  redraw picks the same groups the plain cluster bootstrap would, given the same groups.

Used by ``src.report_final`` (every interval of the final benchmark's and its pilot's tables) and
``analysis.final_benchmark_stats`` (the domain gap and the paired comparisons of the comparisons list): one
function, so the report and the main list cannot disagree. Every other report keeps ``src.score``'s plain cluster
bootstrap.

Every score gets an interval, not only balanced accuracy and macro-F1. The other scores
(accuracy; each label's precision, recall, F1 and label rate) are stacked metrics (``stacked``): they score all of a
chunk's redrawn matrices in one array operation, on the same redraws, so they cost almost nothing. Balanced accuracy
and macro-F1 keep their one-matrix-at-a-time functions, so their intervals stay unchanged to the bit.
``paired_gap`` compares two runs' domain gaps on shared redraws (does a configuration narrow the gap?).
"""

from __future__ import annotations

import functools
from dataclasses import dataclass
from typing import Any, Callable, Final, Mapping, Sequence

import numpy as np

from src.sample_matched_arms import ARM_BAND_NAMES
from src.score import BOOTSTRAP_RESAMPLES, SEED, Interval
from src.weighted_scores import draw

__all__ = ["DOC_SOURCES", "MIN_GROUPS", "Side", "PostStratifiedBootstrapError", "accuracy", "attach_documents",
           "build_side", "gap", "group_key", "interval", "label_metric", "p_two_sided", "paired", "paired_gap",
           "stacked"]

#: Sources whose statements are grouped by the document they were written from.
DOC_SOURCES: Final[frozenset[str]] = frozenset({"triviaplus_general", "covidqa"})
#: A box with fewer groups than this is merged into its neighbouring band.
MIN_GROUPS: Final[int] = 10
_BAND_INDEX: Final[dict[str, int]] = {name: i for i, name in enumerate(ARM_BAND_NAMES)}
_CHUNK: Final[int] = 500

Metric = Callable[[np.ndarray], float]


class PostStratifiedBootstrapError(ValueError):
    """A row cannot be placed in a group or a box. Stop: an interval drawn without it would be quietly wrong."""


# ---------------------------------------------------------------------------------------
# groups
# ---------------------------------------------------------------------------------------
@functools.lru_cache(maxsize=1)
def _documents() -> dict[str, str]:
    from src import final_benchmark as FB

    return {item_id: rec["evidence_sha256"] for item_id, rec in FB.read_text_digests().items()}


def attach_documents(rows: Sequence[Mapping[str, Any]]) -> list[dict[str, Any]]:
    """``rows`` with every TRIVIA+ / CovidQA row carrying ``evidence_sha256``, its source text's sha256 from the
    committed text digests. A row that carries one keeps it; a row whose id the digests do not hold stops."""
    out = []
    for r in rows:
        if r["strata"]["arm_source"] in DOC_SOURCES and not r.get("evidence_sha256"):
            sha = _documents().get(r["item_id"])
            if sha is None:
                raise PostStratifiedBootstrapError(f"{r['item_id']}: not in the text digests, so its document is unknown")
            r = {**r, "evidence_sha256": sha}
        out.append(dict(r) if not isinstance(r, dict) else r)
    return out


def group_key(row: Mapping[str, Any]) -> str:
    """The group a statement is drawn with: its document on TRIVIA+ and CovidQA, its ``cluster_id`` elsewhere."""
    if row["strata"]["arm_source"] in DOC_SOURCES:
        sha = row.get("evidence_sha256")
        if not sha:
            raise PostStratifiedBootstrapError(f"{row['item_id']}: a {row['strata']['arm_source']} row is drawn by its "
                                           "document and needs evidence_sha256 (attach_documents)")
        return f"document:{sha}"
    return str(row["cluster_id"])


# ---------------------------------------------------------------------------------------
# boxes
# ---------------------------------------------------------------------------------------
@dataclass(frozen=True)
class Boxes:
    of_row: np.ndarray                 # each row's box
    label: np.ndarray                  # each box's gold label (code)
    target: np.ndarray                 # each box's real count
    series: tuple[np.ndarray, ...]     # the boxes of one arm and label, shortest band first
    onehot: np.ndarray                 # (boxes, k): box -> its gold label

    @property
    def n(self) -> int:
        return len(self.target)


def _band(row: Mapping[str, Any]) -> int:
    band = row["strata"].get("arm_band")
    if band not in _BAND_INDEX:
        raise PostStratifiedBootstrapError(f"{row.get('item_id')}: length band {band!r} is not one of {ARM_BAND_NAMES}")
    return _BAND_INDEX[band]


def make_boxes(gold: np.ndarray, k: int, rows: Sequence[Mapping[str, Any]], keys: Sequence[str], *,
               min_groups: int = MIN_GROUPS) -> Boxes:
    """Arm x gold label x length band, a box with fewer than ``min_groups`` groups merged into the next band (the
    last backward)."""
    series_rows: dict[tuple[str, int], dict[int, list[int]]] = {}
    for i, r in enumerate(rows):
        series_rows.setdefault((str(r["strata"]["arm"]), int(gold[i])), {}).setdefault(_band(r), []).append(i)
    of_row = np.full(len(rows), -1, dtype=np.int64)
    label, target, series = [], [], []
    for (_, lab), by_band in sorted(series_rows.items()):
        made: list[list[int]] = []          # each box: its rows
        cur: list[int] = []
        groups: set[str] = set()
        for band in sorted(by_band):
            cur += by_band[band]
            groups |= {keys[i] for i in by_band[band]}
            if len(groups) >= min_groups:
                made.append(cur)
                cur, groups = [], set()
        if cur:
            if made:
                made[-1] += cur
            else:
                made.append(cur)
        ids = []
        for members in made:
            box = len(target)
            of_row[members] = box
            label.append(lab)
            target.append(float(len(members)))
            ids.append(box)
        series.append(np.asarray(ids, dtype=np.int64))
    assert (of_row >= 0).all()
    lab_arr = np.asarray(label, dtype=np.int64)
    onehot = np.zeros((len(label), k))
    onehot[np.arange(len(label)), lab_arr] = 1.0
    return Boxes(of_row=of_row, label=lab_arr, target=np.asarray(target), series=tuple(series), onehot=onehot)


def _collapse(boxes: Boxes, counts: np.ndarray) -> np.ndarray:
    """One redraw's weights when a box came out empty: inside each arm and label, an empty box joins the next one
    holding statements (the last backward), and a joined box takes (real counts) / (redrawn counts) of its parts."""
    w = np.zeros(boxes.n)
    for s in boxes.series:
        if (counts[s] > 0).all():
            w[s] = boxes.target[s] / counts[s]
            continue
        joined: list[list[int]] = []
        cur: list[int] = []
        for b in s.tolist():
            cur.append(b)
            if counts[cur].sum() > 0:
                joined.append(cur)
                cur = []
        if cur and joined:
            joined[-1] += cur                 # trailing empty boxes join the last one; an all-empty label stays 0
        for members in joined:
            w[members] = boxes.target[members].sum() / counts[members].sum()
    return w


def _weights(boxes: Boxes, counts: np.ndarray) -> np.ndarray:
    """(redraws, boxes) redrawn counts -> (redraws, boxes) weights."""
    with np.errstate(divide="ignore", invalid="ignore"):
        w = boxes.target / counts
    for r in np.flatnonzero(~np.isfinite(w).all(axis=1)):
        w[r] = _collapse(boxes, counts[r])
    return w


# ---------------------------------------------------------------------------------------
# a scored set, ready for redraws
# ---------------------------------------------------------------------------------------
@dataclass
class Side:
    """One scored set: its groups, its boxes, and per prediction set the counts every redraw multiplies."""

    k: int
    boxes: Boxes
    groups: list[np.ndarray]                 # row positions per group, first-appearance order
    counts: dict[str, np.ndarray]            # name -> (groups, boxes * k)
    items: dict[str, np.ndarray]             # name -> (rows, boxes * k): the statement redraws
    point: dict[str, np.ndarray]             # name -> the real k x k matrix (gold x answer)

    @property
    def n(self) -> int:
        return len(self.boxes.of_row)

    def matrices(self, mults: np.ndarray, name: str, *, by_statement: bool = False) -> np.ndarray:
        """(redraws, k, k): each redraw's weighted gold x answer matrix."""
        base = self.items[name] if by_statement else self.counts[name]
        x = (mults @ base).reshape(len(mults), self.boxes.n, self.k)
        w = _weights(self.boxes, x.sum(axis=2))
        return np.einsum("bl,rbk->rlk", self.boxes.onehot, x * w[:, :, None])


def build_side(gold: Sequence[int] | np.ndarray, preds: Mapping[str, Sequence[int] | np.ndarray], k: int,
               rows: Sequence[Mapping[str, Any]]) -> Side:
    """``gold`` and every prediction set as label codes (0..k-1), aligned with ``rows`` (the scored statements, each
    with ``strata.arm``, ``strata.arm_band``, ``strata.arm_source`` and its group key)."""
    gold_arr = np.asarray(gold, dtype=np.int64)
    if len(gold_arr) != len(rows):
        raise PostStratifiedBootstrapError(f"{len(gold_arr)} gold labels for {len(rows)} rows")
    keys = [group_key(r) for r in rows]
    order: dict[str, list[int]] = {}
    for i, key in enumerate(keys):
        order.setdefault(key, []).append(i)
    groups = [np.asarray(v, dtype=np.int64) for v in order.values()]
    group_of_row = np.empty(len(rows), dtype=np.int64)
    for g, members in enumerate(groups):
        group_of_row[members] = g
    boxes = make_boxes(gold_arr, k, rows, keys)
    width = boxes.n * k
    counts, items, point = {}, {}, {}
    for name, pred in preds.items():
        pred_arr = np.asarray(pred, dtype=np.int64)
        flat = boxes.of_row * k + pred_arr
        c = np.zeros((len(groups), width))
        np.add.at(c, (group_of_row, flat), 1.0)
        it = np.zeros((len(rows), width))
        it[np.arange(len(rows)), flat] = 1.0
        m = np.zeros((k, k))
        np.add.at(m, (gold_arr, pred_arr), 1.0)
        counts[name], items[name], point[name] = c, it, m
    return Side(k=k, boxes=boxes, groups=groups, counts=counts, items=items, point=point)


# ---------------------------------------------------------------------------------------
# stacked metrics: one array operation scores every redrawn matrix of a chunk
# ---------------------------------------------------------------------------------------
def stacked(fn: Metric) -> Metric:
    """Mark ``fn`` as taking a stack of matrices (..., k, k) and returning one score per matrix. On a single k x k
    matrix it must return a plain float, so the point estimate reads it like any other metric."""
    fn.stacked = True          # type: ignore[attr-defined]
    return fn


def _is_stacked(fn: Metric) -> bool:
    return bool(getattr(fn, "stacked", False))


def _scores(fn: Metric, mats: np.ndarray) -> np.ndarray:
    """One score per matrix of ``mats`` (redraws, k, k), stacked or one at a time."""
    if _is_stacked(fn):
        return np.asarray(fn(mats), dtype=float)
    return np.asarray([fn(x) for x in mats], dtype=float)


def _out(values: np.ndarray, m: np.ndarray) -> Any:
    return float(values) if m.ndim == 2 else values


@stacked
def accuracy(m: np.ndarray) -> Any:
    """The share of right answers: trace / total (NaN with no statement), as ``src.score``'s accuracy."""
    m = np.asarray(m, dtype=float)
    total = m.sum(axis=(-2, -1))
    right = np.trace(m, axis1=-2, axis2=-1)
    with np.errstate(divide="ignore", invalid="ignore"):
        return _out(np.where(total > 0, right / np.where(total > 0, total, 1.0), np.nan), m)


#: what ``label_metric`` can score for one label
LABEL_METRICS: Final[tuple[str, ...]] = ("precision", "recall", "f1", "label_rate")


def label_metric(kind: str, i: int) -> Metric:
    """One label's score, stacked, by ``src.score._prf``'s formulas and ``score.label_scores``'s conventions:
    precision = right / said (NaN when the label was never said), recall = right / gold (NaN when the label has no
    gold statement), F1 = 2PR / (P + R) with precision 0 when never said and F1 0 when both are 0 (NaN when the label
    has no gold statement: it drops out of that redraw, as in balanced accuracy), label rate = said / gold (NaN when
    the label has no gold statement). A NaN redraw is left out of the interval."""
    if kind not in LABEL_METRICS:
        raise ValueError(f"label metric {kind!r} is not one of {LABEL_METRICS}")

    @stacked
    def fn(m: np.ndarray) -> Any:
        m = np.asarray(m, dtype=float)
        right = m[..., i, i]
        gold = m[..., i, :].sum(axis=-1)
        said = m[..., :, i].sum(axis=-1)
        with np.errstate(divide="ignore", invalid="ignore"):
            precision = right / np.where(said > 0, said, 1.0)
            recall = right / np.where(gold > 0, gold, 1.0)
            if kind == "precision":
                v = np.where(said > 0, precision, np.nan)
            elif kind == "recall":
                v = np.where(gold > 0, recall, np.nan)
            elif kind == "label_rate":
                v = np.where(gold > 0, said / np.where(gold > 0, gold, 1.0), np.nan)
            else:
                p = np.where(said > 0, precision, 0.0)
                den = p + recall
                f1 = np.where(den > 0, 2 * p * recall / np.where(den > 0, den, 1.0), 0.0)
                v = np.where(gold > 0, f1, np.nan)
        return _out(v, m)

    fn.__name__ = f"{kind}_{i}"
    return fn


# ---------------------------------------------------------------------------------------
# the three uses
# ---------------------------------------------------------------------------------------
def _percentiles(values: np.ndarray, alpha: float) -> tuple[float, float]:
    v = values[np.isfinite(values)]
    if not v.size:
        return float("nan"), float("nan")
    lo, hi = np.percentile(v, [100 * alpha / 2, 100 * (1 - alpha / 2)])
    return float(lo), float(hi)


def _se(values: np.ndarray) -> float:
    v = values[np.isfinite(values)]
    return float(v.std(ddof=1)) if v.size > 1 else float("nan")


def p_two_sided(values: np.ndarray) -> float:
    """Two-sided bootstrap p-value: twice the smaller share of resampled differences on either side of 0."""
    v = values[np.isfinite(values)]
    if not v.size:
        return float("nan")
    return float(min(1.0, 2 * min(np.mean(v <= 0), np.mean(v >= 0))))


def _values(side: Side, metrics: Mapping[str, Metric], name: str, *, resamples: int, seed: int,
            by_statement: bool) -> dict[str, np.ndarray]:
    units = side.n if by_statement else len(side.groups)
    rng = np.random.default_rng(seed)
    out = {m: np.empty(resamples) for m in metrics}
    for start in range(0, resamples, _CHUNK):
        stop = min(start + _CHUNK, resamples)
        mults = np.stack([draw(rng, units) for _ in range(stop - start)]).astype(float)
        mats = side.matrices(mults, name, by_statement=by_statement)
        for m, fn in metrics.items():
            out[m][start:stop] = _scores(fn, mats)
    return out


def interval(side: Side, metrics: Mapping[str, Metric], *, name: str = "pred", resamples: int = BOOTSTRAP_RESAMPLES,
             seed: int = SEED, alpha: float = 0.05,
             deff_for: Sequence[str] | None = None) -> dict[str, tuple[Interval, float, float]]:
    """Per metric: (the interval over group redraws, the design effect, the effective n). Group and statement
    redraws each start from ``seed``, as ``score.bootstrap_metric``'s two passes do. ``deff_for`` names the metrics
    that get a design effect (the statement redraws, the second pass, are made for them only; every other metric's
    design effect and effective n are NaN); None = every metric. A metric's interval never depends on it."""
    grouped = _values(side, metrics, name, resamples=resamples, seed=seed, by_statement=False)
    wanted = {m: fn for m, fn in metrics.items() if deff_for is None or m in deff_for}
    single = _values(side, wanted, name, resamples=resamples, seed=seed, by_statement=True) if wanted else {}
    out = {}
    for m, fn in metrics.items():
        lo, hi = _percentiles(grouped[m], alpha)
        se_g = _se(grouped[m])
        if m not in single:
            deff = float("nan")
        else:
            se_s = _se(single[m])
            if se_s == 0.0:
                deff = 1.0 if se_g == 0.0 else float("inf")
            elif se_s != se_s or se_g != se_g:
                deff = float("nan")
            else:
                deff = (se_g / se_s) ** 2
        n_eff = side.n / deff if deff > 0 and np.isfinite(deff) else float("nan")
        out[m] = (Interval(fn(side.point[name]), lo, hi, se_g), float(deff), float(n_eff))
    return out


def gap(first: Side, second: Side, metric: Metric, *, name: str = "pred", resamples: int = BOOTSTRAP_RESAMPLES,
        seed: int = SEED, alpha: float = 0.05) -> dict[str, Any]:
    """``metric(first) - metric(second)`` on two different sets of statements (the domain gap), each redrawn by its
    own groups: one generator, ``first`` then ``second`` in every redraw (``analysis.final_benchmark_stats.arm_delta``'s
    order)."""
    point = metric(first.point[name]) - metric(second.point[name])
    rng = np.random.default_rng(seed)
    values = np.empty(resamples)
    for start in range(0, resamples, _CHUNK):
        stop = min(start + _CHUNK, resamples)
        m1, m2 = [], []
        for _ in range(stop - start):
            m1.append(draw(rng, len(first.groups)))
            m2.append(draw(rng, len(second.groups)))
        a = first.matrices(np.stack(m1).astype(float), name)
        b = second.matrices(np.stack(m2).astype(float), name)
        values[start:stop] = _scores(metric, a) - _scores(metric, b)
    lo, hi = _percentiles(values, alpha)
    return {"point": point, "lo": lo, "hi": hi, "se": _se(values), "p": p_two_sided(values), "values": values}


def paired(side: Side, metric: Metric, *, names: tuple[str, str] = ("a", "b"), resamples: int = BOOTSTRAP_RESAMPLES,
           seed: int = SEED, alpha: float = 0.05) -> dict[str, Any]:
    """``metric(b) - metric(a)`` on the same statements: one group draw and one set of weights per redraw, both
    prediction sets scored on it."""
    a, b = names
    point = metric(side.point[b]) - metric(side.point[a])
    rng = np.random.default_rng(seed)
    values = np.empty(resamples)
    for start in range(0, resamples, _CHUNK):
        stop = min(start + _CHUNK, resamples)
        mults = np.stack([draw(rng, len(side.groups)) for _ in range(stop - start)]).astype(float)
        ma, mb = side.matrices(mults, a), side.matrices(mults, b)
        values[start:stop] = _scores(metric, mb) - _scores(metric, ma)
    lo, hi = _percentiles(values, alpha)
    return {"point": point, "lo": lo, "hi": hi, "se": _se(values), "p": p_two_sided(values), "values": values}


def paired_gap(first: Side, second: Side, metric: Metric, *, names: tuple[str, str] = ("a", "b"),
               resamples: int = BOOTSTRAP_RESAMPLES, seed: int = SEED, alpha: float = 0.05) -> dict[str, Any]:
    """(B's gap) − (A's gap), each gap ``metric(first) − metric(second)`` (the domain gap, scientific minus general),
    on two sets of statements that both runs answered: in every redraw one draw of ``first``'s groups and one
    of ``second``'s (in ``gap``'s order), each side reweighted once, both runs scored on the same redraws. So the
    variation the two runs share cancels, as in ``paired``; does B narrow or widen the gap A has?"""
    a, b = names
    gap_a = metric(first.point[a]) - metric(second.point[a])
    gap_b = metric(first.point[b]) - metric(second.point[b])
    rng = np.random.default_rng(seed)
    values = np.empty(resamples)
    for start in range(0, resamples, _CHUNK):
        stop = min(start + _CHUNK, resamples)
        m1, m2 = [], []
        for _ in range(stop - start):
            m1.append(draw(rng, len(first.groups)))
            m2.append(draw(rng, len(second.groups)))
        f, s = np.stack(m1).astype(float), np.stack(m2).astype(float)
        gaps_b = _scores(metric, first.matrices(f, b)) - _scores(metric, second.matrices(s, b))
        gaps_a = _scores(metric, first.matrices(f, a)) - _scores(metric, second.matrices(s, a))
        values[start:stop] = gaps_b - gaps_a
    lo, hi = _percentiles(values, alpha)
    return {"point": gap_b - gap_a, "gap_a": gap_a, "gap_b": gap_b, "lo": lo, "hi": hi, "se": _se(values),
            "p": p_two_sided(values), "values": values}
