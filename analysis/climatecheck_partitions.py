"""Sonnet 5.5 on ClimateCheck's two partitions of the final matched benchmark: test vs. train-2026.

The final benchmark's scientific half holds two ClimateCheck partitions: the test split
(``strata.arm_source == "climatecheck_test"``) and the 2026 portion of the train split
(``"climatecheck_train2026"``). On Sonnet 5.5's final run train-2026 scores higher, and the two also differ in
label mix (test holds far more contradicted statements) and a little in source length. This asks whether
Sonnet is better on train-2026 or whether that mix accounts for the gap.

* **Version 1** scores each partition as it is.
* **Version 2** cuts each partition into label x length cells (three bands built from ``strata.arm_band``:
  under 2.5K, 2.5K-5K, 5K and over) and weights every train-2026 statement by (test's share of its cell) /
  (train-2026's share of its cell), so the weighted train-2026 has test's mix exactly (direct
  standardisation), then scores it again. Checks: the benchmark's own six bands; five bands (5K-12K and
  12K-20K as one, which is ``score.LENGTH_BANDS``); and test weighted to train-2026's mix instead.

Scores: three-class accuracy (the headline), three-class macro-F1, and precision / recall / F1 for each label
(no balanced accuracy on supported vs. contradicted with the silent statements left out; every score keeps every
statement). Every one is computed from one
(weighted) three-by-three confusion matrix with ``src.score``'s own metric functions; on unit weights they
are checked against ``src.score`` on the row lists before anything is written.

**Intervals**: a cluster bootstrap, 10,000 resamples, seed 20260731, whole claims drawn with replacement,
each partition resampled by its own claims (train-2026's draw first, then test's, from one generator, as
``score.delta_with_ci`` draws its two sides), every score computed from the same draws. In version 2 and
the checks the weights are recomputed inside every resample; a resample that leaves a target cell with no
statement on the weighted side is skipped and counted. Every claim of a partition is drawn. Version 1's
three-class accuracy and macro-F1 intervals are the same to the last bit as ``score.delta_with_ci``'s:
``--verify-bootstrap`` re-derives them through it and stops on any difference.

Renders a write-up of this comparison (``src.paths.final_md``). Reads committed files only; makes no API call.

    python -m analysis.climatecheck_partitions                     # writes the doc
    python -m analysis.climatecheck_partitions --dry-run           # prints it, writes nothing
    python -m analysis.climatecheck_partitions --verify-bootstrap  # also re-derives version 1's intervals
"""

from __future__ import annotations

import argparse
import json
import logging
import math
from collections import Counter
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Final, Mapping, Sequence

import numpy as np

from analysis.final_benchmark_stats import _groups, load_run
from src.artifacts import configure_console, read_items, sha256_file, write_text_retry
from src.paths import FINAL_BENCHMARK_ITEMS, FINAL_BENCHMARK_SHA256, final_md
from src.report import run_id_from_predictions
from src.sample_matched_arms import ARM_BAND_NAMES, ARM_BANDS
from src.schema import GOLD_3CLASS
from src.score import (BOOTSTRAP_RESAMPLES, SEED, _confusion, _macro_f1, _metrics, _prf, delta_with_ci,
                       length_band)
from src.weighted_scores import confusion_of, kish, scores, weights_to
from src.weighted_scores import draw as _draw

__all__ = ["ANALYSES", "BANDINGS", "EXPECTED", "PartitionCheckError", "compute", "main", "render"]

logger = logging.getLogger(__name__)

# ---------------------------------------------------------------------------------------
# what is compared
# ---------------------------------------------------------------------------------------
TEST: Final[str] = "climatecheck_test"
TRAIN: Final[str] = "climatecheck_train2026"
PARTS: Final[tuple[str, str]] = (TEST, TRAIN)
SHORT: Final[dict[str, str]] = {TEST: "test", TRAIN: "train-2026"}

#: The expected counts: statements, claims and the three labels per partition. Checked before anything is
#: scored; any difference stops the run.
EXPECTED: Final[dict[str, dict[str, Any]]] = {
    TEST: {"statements": 539, "claims": 176,
           "labels": {"supported": 261, "contradicted": 254, "not_mentioned": 24}},
    TRAIN: {"statements": 733, "claims": 445,
            "labels": {"supported": 479, "contradicted": 205, "not_mentioned": 49}},
}

DEFAULT_ITEMS: Final[Path] = FINAL_BENCHMARK_ITEMS["scientific"]
DEFAULT_PREDICTIONS: Final[Path] = Path(
    "results/predictions/predictions_20261014T040709Z_condAN_effort_high.jsonl")
DOC_STEM: Final[str] = "climatecheck-test-vs-train2026-sonnet55"
#: The first line of every render: a re-run may replace its own doc, never another file of that name.
MARKER: Final[str] = ("<!-- Rendered by `python -m analysis.climatecheck_partitions`: "
                      "edit the script, not this file. -->")

#: The configuration the doc is about; anything else in the manifest stops the run.
MODEL_NAME: Final[dict[str, str]] = {"claude-sonnet-5-5-cc": "Sonnet 5.5"}
CONDITION_NAME: Final[dict[str, str]] = {"AN": "the lenient prompt"}
EFFORT_NAME: Final[dict[str, str]] = {"effort_high": "effort high"}


LABELS: Final[tuple[str, str, str]] = GOLD_3CLASS
LABEL_WORDS: Final[dict[str, str]] = {"supported": "supported", "contradicted": "contradicted",
                                      "not_mentioned": "not mentioned"}
#: No balanced accuracy on supported vs. contradicted: that score left the silent statements out.
HEADLINE_KEYS: Final[tuple[str, str]] = ("accuracy", "macro_f1")
PER_LABEL: Final[tuple[str, str, str]] = ("precision", "recall", "f1")
LABEL_KEYS: Final[tuple[str, ...]] = tuple(f"{lab}:{m}" for lab in LABELS for m in PER_LABEL)
SCORE_KEYS: Final[tuple[str, ...]] = HEADLINE_KEYS + LABEL_KEYS
SCORE_WORDS: Final[dict[str, str]] = {
    "accuracy": "Three-class accuracy",
    "macro_f1": "Three-class macro-F1",
}
#: A cell this small or smaller is "a handful" when the doc says why the control uses three bands.
SMALL_CELL: Final[int] = 5
NAN: Final[float] = float("nan")


class PartitionCheckError(RuntimeError):
    """The item file, the predictions or the counts are not what is expected. Stop and report."""


# ---------------------------------------------------------------------------------------
# length bands
# ---------------------------------------------------------------------------------------
@dataclass(frozen=True)
class Banding:
    key: str
    short: str                         # "six length bands"
    bands: tuple[str, ...]             # display names, short to long
    of_arm_band: Mapping[str, str]     # strata.arm_band -> display name


_SIX_WORDS: Final[dict[str, str]] = dict(zip(
    ARM_BAND_NAMES, ("under 1K", "1K–2.5K", "2.5K–5K", "5K–12K", "12K–20K", "20K and over"), strict=True))
THREE: Final[Banding] = Banding(
    "three", "three length bands", ("under 2.5K", "2.5K–5K", "5K and over"),
    {"<1K": "under 2.5K", "1K-2.5K": "under 2.5K", "2.5K-5K": "2.5K–5K",
     "5K-12K": "5K and over", "12K-20K": "5K and over", ">=20K": "5K and over"})
SIX: Final[Banding] = Banding("six", "six length bands", tuple(_SIX_WORDS.values()), _SIX_WORDS)
FIVE: Final[Banding] = Banding(
    "five", "five length bands", ("under 1K", "1K–2.5K", "2.5K–5K", "5K–20K", "20K and over"),
    {**_SIX_WORDS, "5K-12K": "5K–20K", "12K-20K": "5K–20K"})
BANDINGS: Final[tuple[Banding, Banding, Banding]] = (THREE, SIX, FIVE)
#: score.LENGTH_BANDS' names in FIVE's words: FIVE must band every statement exactly as the scorer does.
_SCORER_FIVE: Final[dict[str, str]] = {"<1K": "under 1K", "1K-2.5K": "1K–2.5K", "2.5K-5K": "2.5K–5K",
                                       "5K-20K": "5K–20K", ">=20K": "20K and over"}

for _b in BANDINGS:
    if set(_b.of_arm_band) != set(ARM_BAND_NAMES) or set(_b.of_arm_band.values()) != set(_b.bands):
        raise AssertionError(f"banding {_b.key} does not map the six arm bands onto its own bands")


def _arm_band_of_chars(chars: int) -> str:
    for name, lo, hi in ARM_BANDS:
        if lo <= chars and (hi is None or chars < hi):
            return name
    raise AssertionError(f"no arm band covers {chars}")  # pragma: no cover - the bands cover [0, inf)


# ---------------------------------------------------------------------------------------
# the data
# ---------------------------------------------------------------------------------------
@dataclass
class Side:
    """One partition: every statement (for the mix tables) and the answered ones, ready for the bootstrap."""

    part: str
    statements: list[dict[str, Any]]   # every statement of the partition, item-file order
    rows: list[dict[str, Any]]         # the answered ones, item-file order
    gold: np.ndarray                   # label codes, LABELS order
    pred: np.ndarray
    groups: list[np.ndarray]           # row positions per claim, claims in first-appearance order
    cells: dict[str, np.ndarray]       # banding -> per claim, statements per (cell, predicted label)
    missing: Counter                   # missing answers by kind

    @property
    def n_claims(self) -> int:
        return len({r["cluster_id"] for r in self.statements})

    def cell_matrix(self, banding: Banding, mult: np.ndarray | None = None) -> np.ndarray:
        """(cells, 3): answered statements per label x length cell and predicted label; ``mult`` = how often
        each claim is drawn (``None``: the partition as it is). Cells are label-major: gold x band."""
        counts = self.cells[banding.key]
        x = counts.sum(axis=0) if mult is None else mult @ counts
        return x.reshape(len(LABELS) * len(banding.bands), len(LABELS)).astype(float)


def load_items(path: Path) -> list[dict[str, Any]]:
    """The frozen scientific half; refused if its sha256 is not the pinned one."""
    got = sha256_file(path)
    if got != FINAL_BENCHMARK_SHA256["scientific"]:
        raise PartitionCheckError(f"{path} has sha256 {got}, not the frozen scientific half "
                                  f"({FINAL_BENCHMARK_SHA256['scientific']})")
    return read_items(path)


def check_counts(items: Sequence[Mapping[str, Any]]) -> dict[str, dict[str, Any]]:
    """Each partition's statements, claims and labels, against the expected counts; then every length band
    against its statement's source length. Raises on any difference."""
    found: dict[str, dict[str, Any]] = {}
    for part in PARTS:
        rows = [r for r in items if r["strata"].get("arm_source") == part]
        found[part] = {"statements": len(rows), "claims": len({r["cluster_id"] for r in rows}),
                       "labels": {lab: sum(1 for r in rows if r["gold_3class"] == lab) for lab in LABELS}}
    if found != EXPECTED:
        raise PartitionCheckError(f"the partitions are not what the brief says: found {found}, "
                                  f"expected {EXPECTED}. Stop and report before scoring anything.")
    for r in items:
        if r["strata"].get("arm_source") not in PARTS:
            continue
        band = r["strata"].get("arm_band")
        if band not in ARM_BAND_NAMES:
            raise PartitionCheckError(f"{r['item_id']}: arm_band {band!r} is not one of {ARM_BAND_NAMES}")
        if _arm_band_of_chars(r["evidence_chars"]) != band:
            raise PartitionCheckError(f"{r['item_id']}: arm_band {band!r} does not fit its "
                                      f"{r['evidence_chars']:,} source characters")
        if FIVE.of_arm_band[band] != _SCORER_FIVE[length_band(r["evidence_chars"])]:
            raise PartitionCheckError(f"{r['item_id']}: the five bands disagree with score.LENGTH_BANDS")
    return found


def load_predictions(path: Path, manifest_dir: Path) -> tuple[dict[str, str | None], dict[str, Any],
                                                               dict[str, dict[str, Any]]]:
    """(verdict per item id, None = missing; the run's manifest; each prediction row by item id)."""
    run = load_run([path], manifest_dir=manifest_dir)       # final-benchmark manifest, no repeats, one config
    manifest = json.loads((manifest_dir / f"{run_id_from_predictions(path)}.json").read_text(encoding="utf-8"))
    items_path = Path(str(manifest.get("items_path", "")).replace("\\", "/"))
    if items_path.name != DEFAULT_ITEMS.name:
        raise PartitionCheckError(f"{path}: its run was made on {items_path}, not {DEFAULT_ITEMS}")
    for field, names in (("model_key", MODEL_NAME), ("prompt_condition", CONDITION_NAME),
                         ("sub_condition", EFFORT_NAME)):
        if manifest.get(field) not in names:
            raise PartitionCheckError(f"{path}: {field} {manifest.get(field)!r} is not this doc's "
                                      f"configuration ({sorted(names)})")
    rows = {}
    for line in path.read_text(encoding="utf-8").splitlines():
        if line.strip():
            row = json.loads(line)
            rows[row["item_id"]] = row
    return dict(run.verdicts), manifest, rows


def build_side(part: str, items: Sequence[Mapping[str, Any]], verdicts: Mapping[str, str | None],
               pred_rows: Mapping[str, Mapping[str, Any]]) -> Side:
    statements = [dict(r) for r in items if r["strata"]["arm_source"] == part]
    missing: Counter = Counter()
    rows = []
    for r in statements:
        row = pred_rows.get(r["item_id"])
        if row is not None and row.get("gold_3class") != r["gold_3class"]:
            raise PartitionCheckError(f"{r['item_id']}: the prediction row's gold {row.get('gold_3class')!r} "
                                      f"is not the item file's {r['gold_3class']!r}")
        if verdicts.get(r["item_id"]) is None:
            missing["no prediction row" if row is None
                    else str(row.get("failure_kind") or row.get("parse_status") or row.get("pred_3class"))] += 1
            continue
        rows.append(r)
    index = {lab: i for i, lab in enumerate(LABELS)}
    gold = np.asarray([index[r["gold_3class"]] for r in rows], dtype=np.int64)
    pred = np.asarray([index[verdicts[r["item_id"]]] for r in rows], dtype=np.int64)
    groups = _groups([r["cluster_id"] for r in rows])
    cells: dict[str, np.ndarray] = {}
    for banding in BANDINGS:
        nb = len(banding.bands)
        band = np.asarray([banding.bands.index(banding.of_arm_band[r["strata"]["arm_band"]]) for r in rows],
                          dtype=np.int64)
        flat = (gold * nb + band) * len(LABELS) + pred
        width = len(LABELS) * nb * len(LABELS)
        counts = np.zeros((len(groups), width), dtype=np.int64)
        for c, members in enumerate(groups):
            counts[c] = np.bincount(flat[members], minlength=width)
        cells[banding.key] = counts
    return Side(part=part, statements=statements, rows=rows, gold=gold, pred=pred, groups=groups, cells=cells,
                missing=missing)


# ---------------------------------------------------------------------------------------
# scores from a (weighted) confusion matrix: confusion_of, scores, weights_to and kish live in
# src/weighted_scores.py, so the final report's T2 runs the same functions
# ---------------------------------------------------------------------------------------


# ---------------------------------------------------------------------------------------
# the comparisons
# ---------------------------------------------------------------------------------------
@dataclass(frozen=True)
class Analysis:
    key: str
    name: str
    banding: Banding
    weighted: str | None               # None: as is; "train": train-2026 to test's mix; "test": the reverse


ANALYSES: Final[tuple[Analysis, ...]] = (
    Analysis("v1", "each partition as it is", THREE, None),
    Analysis("v2", "three length bands, train-2026 weighted to test's mix (the control above)", THREE, "train"),
    Analysis("six", "the benchmark's own six length bands", SIX, "train"),
    Analysis("five", "five length bands (5K–12K and 12K–20K as one)", FIVE, "train"),
    Analysis("reverse", "three length bands, test weighted to train-2026's mix instead", THREE, "test"),
)
CHECKS: Final[tuple[Analysis, ...]] = ANALYSES[2:]


def evaluate(a: Analysis, train_cells: np.ndarray, test_cells: np.ndarray
             ) -> tuple[dict[str, float], dict[str, float], np.ndarray | None] | None:
    """(train-2026's scores, test's scores, the weights) for one comparison; ``None`` = cannot be weighted."""
    nb = len(a.banding.bands)
    if a.weighted == "train":
        w = weights_to(test_cells, train_cells)
        if w is None:
            return None
        return scores(confusion_of(train_cells, nb, w)), scores(confusion_of(test_cells, nb)), w
    if a.weighted == "test":
        w = weights_to(train_cells, test_cells)
        if w is None:
            return None
        return scores(confusion_of(train_cells, nb)), scores(confusion_of(test_cells, nb, w)), w
    return scores(confusion_of(train_cells, nb)), scores(confusion_of(test_cells, nb)), None


@dataclass
class Result:
    analysis: Analysis
    train: dict[str, float]            # point scores; the weighted side's are weighted
    test: dict[str, float]
    weights: np.ndarray | None
    ess: float | None                  # Kish, of the weighted side
    n_weighted_side: int | None
    lo: dict[str, float]
    hi: dict[str, float]
    used: int                          # resamples that could be scored
    skipped: int                       # resamples a target cell left with no statement on the weighted side
    undefined: dict[str, int]          # scored resamples where a score had nothing in its denominator
    skip_cells: dict[int, int]         # cell -> skipped resamples in which it was the target cell left empty

    def delta(self, key: str) -> tuple[float, float, float]:
        return self.train[key] - self.test[key], self.lo[key], self.hi[key]


def _check_against_score(side: Side) -> None:
    """On unit weights the matrix route must give ``src.score``'s own numbers on the row lists."""
    gold = [LABELS[g] for g in side.gold]
    pred = [LABELS[p] for p in side.pred]
    mine = scores(confusion_of(side.cell_matrix(THREE), len(THREE.bands)))
    ref3 = _metrics(gold, pred, list(LABELS))
    want = {"accuracy": ref3["accuracy"], "macro_f1": ref3["macro_f1"]}
    matrix = _confusion(gold, pred, list(LABELS))
    for i, lab in enumerate(LABELS):
        want |= dict(zip((f"{lab}:precision", f"{lab}:recall", f"{lab}:f1"), _prf(matrix, i)))
    for key, value in want.items():
        if not math.isclose(mine[key], value, rel_tol=0, abs_tol=1e-12):
            raise AssertionError(f"{side.part} {key}: matrix route {mine[key]!r} != src.score {value!r}")


def _check_weighted(a: Analysis, train_cells: np.ndarray, test_cells: np.ndarray, res: Result) -> None:
    """The weighted side must carry the other side's cell shares exactly, keep its own statement total, and
    (direct standardisation) its accuracy must be the target-share-weighted mean of its own cell recalls."""
    if res.weights is None:
        return
    target, source = (test_cells, train_cells) if a.weighted == "train" else (train_cells, test_cells)
    n_t, n_s = target.sum(axis=1), source.sum(axis=1)
    weighted = n_s * res.weights
    if not np.allclose(weighted / weighted.sum(), n_t / n_t.sum(), rtol=0, atol=1e-12):
        raise AssertionError(f"{a.key}: the weighted cell shares are not the target's")
    if not math.isclose(float(weighted.sum()), float(n_s.sum()), rel_tol=1e-12):
        raise AssertionError(f"{a.key}: the weights do not keep the side's statement total")
    nb = len(a.banding.bands)
    correct = np.asarray([source[cell, cell // nb] for cell in range(len(n_s))], dtype=float)
    recall = np.divide(correct, n_s, out=np.zeros(len(n_s)), where=n_s > 0)
    standardised = float((n_t / n_t.sum()) @ recall)
    side = res.train if a.weighted == "train" else res.test
    if not math.isclose(side["accuracy"], standardised, rel_tol=0, abs_tol=1e-12):
        raise AssertionError(f"{a.key}: weighted accuracy {side['accuracy']} != standardised {standardised}")


def compute(train: Side, test: Side, *, resamples: int = BOOTSTRAP_RESAMPLES, seed: int = SEED,
            alpha: float = 0.05) -> dict[str, Result]:
    """Every comparison's point scores and intervals, from one sequence of claim draws."""
    for side in (train, test):
        _check_against_score(side)
    full = {b.key: (train.cell_matrix(b), test.cell_matrix(b)) for b in BANDINGS}
    nan_scores = {k: NAN for k in SCORE_KEYS}
    points = {a.key: evaluate(a, *full[a.banding.key]) or (dict(nan_scores), dict(nan_scores), None)
              for a in ANALYSES}

    draws = {a.key: np.full((resamples, len(SCORE_KEYS)), NAN) for a in ANALYSES}
    skipped: Counter = Counter()
    skip_cells: dict[str, Counter] = {a.key: Counter() for a in ANALYSES}
    rng = np.random.default_rng(seed)
    for i in range(resamples):
        m_train = _draw(rng, len(train.groups))      # train-2026 first, then test: score.delta_with_ci's order
        m_test = _draw(rng, len(test.groups))
        cells = {b.key: (train.cell_matrix(b, m_train), test.cell_matrix(b, m_test)) for b in BANDINGS}
        for a in ANALYSES:
            got = evaluate(a, *cells[a.banding.key])
            if got is None:
                skipped[a.key] += 1
                tr_c, te_c = cells[a.banding.key]
                target, source = (te_c, tr_c) if a.weighted == "train" else (tr_c, te_c)
                for cell in np.flatnonzero((target.sum(axis=1) > 0) & (source.sum(axis=1) == 0)):
                    skip_cells[a.key][int(cell)] += 1
                continue
            draws[a.key][i] = [got[0][k] - got[1][k] for k in SCORE_KEYS]

    results = {}
    for a in ANALYSES:
        tr, te, w = points[a.key]
        scored = resamples - skipped[a.key]
        lo, hi, undefined = {}, {}, {}
        for j, key in enumerate(SCORE_KEYS):
            col = draws[a.key][:, j]
            finite = col[np.isfinite(col)]
            undefined[key] = int(scored - finite.size)
            if finite.size:
                q_lo, q_hi = np.percentile(finite, [100 * alpha / 2, 100 * (1 - alpha / 2)])
                lo[key], hi[key] = float(q_lo), float(q_hi)
            else:
                lo[key] = hi[key] = NAN
        ess = n_side = None
        if w is not None:
            side_cells = full[a.banding.key][0 if a.weighted == "train" else 1]
            ess, n_side = kish(side_cells, w), int(side_cells.sum())
        res = Result(analysis=a, train=tr, test=te, weights=w, ess=ess, n_weighted_side=n_side, lo=lo, hi=hi,
                     used=scored, skipped=skipped[a.key], undefined=undefined, skip_cells=dict(skip_cells[a.key]))
        _check_weighted(a, *full[a.banding.key], res)
        results[a.key] = res
    return results


def verify_bootstrap(train: Side, test: Side, results: Mapping[str, Result], *,
                     resamples: int = BOOTSTRAP_RESAMPLES, seed: int = SEED) -> dict[str, Any]:
    """Re-derive version 1's three-class accuracy and macro-F1 intervals with ``score.delta_with_ci`` (they
    must agree to 1e-12)."""
    def accuracy(g: Sequence[str], p: Sequence[str], labels: Sequence[str]) -> float:
        m = _confusion(g, p, labels)
        return float(np.trace(m) / m.sum())

    def macro(g: Sequence[str], p: Sequence[str], labels: Sequence[str]) -> float:
        return _macro_f1(_confusion(g, p, labels))

    def three(side: Side) -> tuple[list[str], list[str], list[str]]:
        return ([LABELS[g] for g in side.gold], [LABELS[p] for p in side.pred],
                [r["cluster_id"] for r in side.rows])

    v1 = results["v1"]
    out: dict[str, Any] = {}
    for key, metric in (("accuracy", accuracy), ("macro_f1", macro)):
        ref = delta_with_ci(three(train), three(test), list(LABELS), metric, resamples=resamples, seed=seed)
        d, lo, hi = v1.delta(key)
        for name, mine, theirs in (("point", d, ref.point), ("lo", lo, ref.lo), ("hi", hi, ref.hi)):
            if not math.isclose(mine, theirs, rel_tol=0, abs_tol=1e-12):
                raise AssertionError(f"version 1 {key} {name}: {mine!r} here, {theirs!r} from score.delta_with_ci")
        out[key] = {"point": ref.point, "lo": ref.lo, "hi": ref.hi}
    return out


# ---------------------------------------------------------------------------------------
# rendering
# ---------------------------------------------------------------------------------------
MINUS: Final[str] = "−"
NOT_COMPUTED: Final[str] = "not computed"


def _ok(*xs: float | None) -> bool:
    return all(x is not None and math.isfinite(x) for x in xs)


def _signed(x: float, spec: str) -> str:
    return format(x, "+" + spec).replace("-", MINUS)


def pct(x: float) -> str:
    return f"{100 * x:.1f}%" if _ok(x) else NOT_COMPUTED


def num(x: float) -> str:
    return f"{x:.3f}" if _ok(x) else NOT_COMPUTED


def points_text(x: float) -> str:
    return _signed(100 * x, ".1f") if _ok(x) else NOT_COMPUTED


def diff_text(key: str, d: float, lo: float, hi: float) -> str:
    """A difference with its interval: percentage points for accuracy, the 0-1 scale for everything else."""
    if not _ok(d):
        return NOT_COMPUTED
    if key == "accuracy":
        point, span = f"{points_text(d)} points", f"[{points_text(lo)}, {points_text(hi)}]"
    else:
        point, span = _signed(d, ".3f"), f"[{_signed(lo, '.3f')}, {_signed(hi, '.3f')}]" if _ok(lo, hi) else ""
    return f"{point} {span}" if _ok(lo, hi) else f"{point} [interval {NOT_COMPUTED}]"


def value_text(key: str, x: float) -> str:
    return pct(x) if key == "accuracy" else num(x)


def score_name(key: str) -> str:
    if key in SCORE_WORDS:
        return SCORE_WORDS[key]
    lab, metric = key.split(":")
    return f"{LABEL_WORDS[lab].capitalize()}: {'F1' if metric == 'f1' else metric}"


def reading(res: Result, key: str = "accuracy") -> str:
    """What the interval says: which side is higher, or no clear difference."""
    d, lo, hi = res.delta(key)
    if not _ok(d, lo, hi):
        return "undetermined"
    if lo > 0:
        return "train-2026 higher"
    if hi < 0:
        return "test higher"
    return "no clear difference"


#: The quoted result sentence of the earlier train-2026 check, as the deviation log words it.
D93_QUOTE: Final[str] = ("Statements whose gold labels had been public since December 2025 score exactly as well as "
                         "statements whose labels went public in June 2026 — the same 166 of 264 — and every "
                         "interval covers zero.")


def d93_sentence() -> str:
    """The quoted result sentence of the earlier train-2026 check (:data:`D93_QUOTE`)."""
    return D93_QUOTE


def _table(header: Sequence[str], rows: Sequence[Sequence[str]], align: str) -> list[str]:
    out = ["| " + " | ".join(header) + " |", "|" + "|".join("---:" if a == "r" else "---" for a in align) + "|"]
    return out + ["| " + " | ".join(row) + " |" for row in rows]


def _share(n: float, total: float) -> str:
    return f"{100 * n / total:.1f}%" if total else NOT_COMPUTED


def _n_label(rows: Sequence[Mapping[str, Any]], label: str) -> int:
    return sum(1 for r in rows if r["gold_3class"] == label)


#: A change in three-class accuracy smaller than this (half a percentage point) is called "essentially unchanged",
#: and two recalls closer than ``ABOUT_AS_OFTEN`` "about as often": reading aids beside numbers always printed.
UNCHANGED: Final[float] = 0.005
ABOUT_AS_OFTEN: Final[float] = 0.03


@dataclass(frozen=True)
class CellGap:
    """One label x length cell's part of the controlled accuracy gap: its target share times the recall gap."""

    label: str
    band: str
    share: float                       # of test (the target)
    recall_test: float
    recall_train: float
    contribution: float                # share x (recall_train - recall_test); they sum to the controlled gap


def cell_gaps(train: Side, test: Side, banding: Banding = THREE) -> list[CellGap]:
    """Weighted to test's mix, three-class accuracy is the test-share-weighted mean of the cell recalls, so the
    controlled gap splits exactly into one part per cell (cells test does not hold contribute nothing)."""
    nb = len(banding.bands)
    tr, te = train.cell_matrix(banding), test.cell_matrix(banding)
    n_tr, n_te = tr.sum(axis=1), te.sum(axis=1)
    out = []
    for cell in range(len(n_te)):
        if not n_te[cell]:
            continue
        gold = cell // nb
        r_te = te[cell, gold] / n_te[cell]
        r_tr = tr[cell, gold] / n_tr[cell] if n_tr[cell] else NAN
        share = n_te[cell] / n_te.sum()
        out.append(CellGap(LABELS[gold], banding.bands[cell % nb], float(share), float(r_te), float(r_tr),
                           float(share * (r_tr - r_te))))
    return out


def cell_facts(side: Side, banding: Banding, cell: int) -> tuple[str, str, int, int]:
    """(label, band, answered statements, their claims) of one label x length cell of a partition."""
    nb = len(banding.bands)

    def cell_of(r: Mapping[str, Any]) -> int:
        return LABELS.index(r["gold_3class"]) * nb + banding.bands.index(banding.of_arm_band[r["strata"]["arm_band"]])

    members = [r for r in side.rows if cell_of(r) == cell]
    return LABELS[cell // nb], banding.bands[cell % nb], len(members), len({r["cluster_id"] for r in members})


def _label_statements(label: str) -> str:
    return f"{LABEL_WORDS[label].replace(' ', '-')} statements"


def _cell_words(g: CellGap) -> str:
    band = {"under 2.5K": "under 2.5K characters", "2.5K–5K": "of 2.5K–5K characters",
            "5K and over": "of 5K characters and over"}.get(g.band, g.band)
    return f"{_label_statements(g.label)} with sources {band}"


def answer(results: Mapping[str, Result], train: Side, test: Side, model: str) -> str:
    """The opening paragraph (3-5 sentences): is there a difference, how big, how much is left after the
    control, and whether the checks agree. Every claim in it is read off the numbers it prints."""
    v1, v2 = results["v1"], results["v2"]
    d1, l1, h1 = v1.delta("accuracy")
    d2, l2, h2 = v2.delta("accuracy")
    lead = {"train-2026 higher": "Yes, before any control:", "test higher": "Yes, but the other way round:",
            "no clear difference": "Not clearly, even before any control:",
            "undetermined": "It cannot be said, even before any control:"}[reading(v1)]
    direction = "higher" if d1 > 0 else "lower"
    out = [f"{lead} {model} gives the right one of the three labels (supported, contradicted, not mentioned) "
           f"to {pct(v1.train['accuracy'])} of train-2026's statements and {pct(v1.test['accuracy'])} of the test "
           f"split's, so its three-class accuracy is {abs(100 * d1):.1f} percentage points {direction} on "
           f"train-2026 (95% interval for train-2026 minus test: {points_text(l1)} to {points_text(h1)})."]

    left = d2 / d1 if _ok(d1, d2) and d1 else NAN
    if not _ok(left):
        opening, rest = "The control cannot be read:", f"how much of the gap is left is {NOT_COMPUTED}"
    elif abs(d2 - d1) < UNCHANGED:
        opening, rest = ("The label and length mix does not account for the gap:",
                         "so essentially all of the gap is left")
    elif left < 0:
        opening, rest = "The label and length mix more than accounts for the gap:", "so the gap reverses"
    elif left > 1:
        opening, rest = "The label and length mix does not account for the gap:", "so the gap grows"
    else:
        opening = ("The label and length mix accounts for most of the gap:" if left < 0.5
                   else "The label and length mix accounts for part of the gap:")
        rest = f"so about {round(100 * left)}% of the gap is left"
    out.append(f"{opening} weighted so that train-2026 has exactly test's mix of labels and source lengths, "
               f"train-2026 scores {pct(v2.train['accuracy'])} against test's {pct(v2.test['accuracy'])}, a gap of "
               f"{points_text(d2)} points (95% interval {points_text(l2)} to {points_text(h2)}), {rest}.")

    moved = v2.train["accuracy"] - v1.train["accuracy"]
    r_c, r_s = v1.train["contradicted:recall"], v1.train["supported:recall"]
    if _ok(moved, r_c, r_s) and abs(moved) < UNCHANGED and abs(r_c - r_s) < ABOUT_AS_OFTEN:
        gaps = [g for g in cell_gaps(train, test) if _ok(g.contribution)]
        top = max(gaps, key=lambda g: g.contribution if d2 > 0 else -g.contribution)
        out.append(
            f"Weighting barely moves train-2026's own score ({pct(v1.train['accuracy'])} before, "
            f"{pct(v2.train['accuracy'])} after), mainly because Sonnet finds contradicted statements there about as "
            f"often as supported ones (recall {num(r_c)} against {num(r_s)}); the gap lies within statements of the "
            f"same label and length, above all among {_cell_words(top)} ({pct(top.share)} of test), where Sonnet's "
            f"recall is {num(top.recall_test)} on test against {num(top.recall_train)} on train-2026.")

    main = reading(v2)
    changed = [a for a in CHECKS if reading(results[a.key]) != main]
    checks = "the benchmark's own six length bands, five bands, or test weighted to train-2026's mix instead"
    if not changed:
        out.append(f"None of the three checks ({checks}) changes this: "
                   + {"no clear difference": "every interval includes zero.",
                      "train-2026 higher": "every interval stays above zero.",
                      "test higher": "every interval stays below zero.",
                      "undetermined": "none of them can be computed."}[main])
    elif len(changed) == len(CHECKS) and main == "train-2026 higher" and all(
            reading(results[a.key]) == "no clear difference" for a in CHECKS):
        gaps = [results[a.key].delta("accuracy") for a in CHECKS]
        out.append(
            f"That remaining gap is borderline, though: its interval starts at {points_text(l2)} points, while all "
            f"three checks ({checks}) give gaps of {points_text(min(g[0] for g in gaps))} to "
            f"{points_text(max(g[0] for g in gaps))} points whose intervals start just below zero "
            f"({points_text(min(g[1] for g in gaps))} to {points_text(max(g[1] for g in gaps))} points). So the "
            f"checks change the conclusion: whether a gap remains beyond what the draw of claims could produce "
            f"depends on how the control is set up.")
    else:
        out.append("The checks do not all agree: " + "; ".join(
            f"under {a.name} the gap is {diff_text('accuracy', *results[a.key].delta('accuracy'))}"
            for a in CHECKS) + f", against {diff_text('accuracy', d2, l2, h2)} under the main control.")
    return " ".join(out)


def interval_summary(res: Result, keys: Sequence[str] = HEADLINE_KEYS) -> str:
    """Which of the scores' intervals exclude zero, in words."""
    names = {"accuracy": "three-class accuracy", "macro_f1": "three-class macro-F1"}
    excl = [names[k] for k in keys if reading(res, k) in ("train-2026 higher", "test higher")]
    incl = [names[k] for k in keys if reading(res, k) == "no clear difference"]

    def join(xs: list[str]) -> str:
        return xs[0] if len(xs) == 1 else ", ".join(xs[:-1]) + " and " + xs[-1]

    parts = []
    if excl:
        parts.append(f"the interval{'s' if len(excl) > 1 else ''} of {join(excl)} "
                     f"exclude{'' if len(excl) > 1 else 's'} zero")
    if incl and excl:
        parts.append(f"{'that' if len(incl) == 1 else 'those'} of {join(incl)} "
                     f"include{'s' if len(incl) == 1 else ''} it")
    elif incl:
        parts.append(f"the interval{'s' if len(incl) > 1 else ''} of {join(incl)} "
                     f"include{'' if len(incl) > 1 else 's'} zero")
    text = "; ".join(parts)
    return text[:1].upper() + text[1:] + "." if text else ""


def _score_table(res: Result, keys: Sequence[str], *, weighted: bool, before: Result | None = None) -> list[str]:
    head = ["Score", "Test", "Train-2026, weighted" if weighted else "Train-2026",
            "Train-2026 minus test [95% interval]"]
    if before is not None:
        head.append("Before the control")
    rows = []
    for key in keys:
        row = [score_name(key), value_text(key, res.test[key]), value_text(key, res.train[key]),
               diff_text(key, *res.delta(key))]
        if before is not None:
            d = before.delta(key)[0]
            row.append(f"{points_text(d)} points" if key == "accuracy" and _ok(d)
                       else _signed(d, ".3f") if _ok(d) else NOT_COMPUTED)
        rows.append(row)
    return _table(head, rows, "lrrr" + ("r" if before is not None else ""))


def _skipped_text(res: Result, resamples: int) -> str:
    if not res.skipped:
        return f"No redraw left a test cell without a train-2026 statement, so all {resamples:,} are used."
    return (f"Of the {resamples:,} redraws, {res.skipped:,} left a test cell without a train-2026 statement and "
            f"{'was' if res.skipped == 1 else 'were'} skipped, so the intervals use the other {res.used:,}.")


def render(results: Mapping[str, Result], train: Side, test: Side, *, items_path: Path, predictions: Path,
           manifest: Mapping[str, Any], resamples: int, seed: int, quote: str) -> str:
    v1, v2 = results["v1"], results["v2"]
    model = MODEL_NAME[manifest["model_key"]]
    config = (f"{model} with {CONDITION_NAME[manifest['prompt_condition']]} at "
              f"{EFFORT_NAME[manifest['sub_condition']]}")
    lines = [MARKER, "", f"# {model} on ClimateCheck's two partitions: the test split and train-2026", "",
             answer(results, train, test, model), "",
             f"This is one run of one configuration ({config}): the intervals show how much the result depends on "
             f"which claims happened to be drawn, not how much it would move if the run were repeated. An earlier "
             f"comparison of these two partitions, on statements drawn so that both sides had the same mix of "
             f"labels and lengths ({model}, original prompt), found: \"{quote}\".", ""]

    # --- the two partitions --------------------------------------------------------------
    sides = (test, train)
    head = ["", "Test", "Train-2026"]
    lines += ["## The two partitions", "",
              "The final benchmark's scientific half holds two parts of ClimateCheck: its **test split** and the "
              "**2026 portion of its training split** (train-2026 here). Each **statement** pairs a claim about "
              "the climate with one scientific abstract, its source; one **claim** can appear with several "
              "abstracts. Each statement carries a gold **label**: the source supports the claim, contradicts it, "
              "or does not mention it.", ""]
    label_rows = [["Statements", *(f"{len(s.statements):,}" for s in sides)],
                  ["Claims", *(f"{s.n_claims:,}" for s in sides)]]
    for lab in LABELS:
        label_rows.append([LABEL_WORDS[lab].capitalize(),
                           *(f"{_n_label(s.statements, lab):,} "
                             f"({_share(_n_label(s.statements, lab), len(s.statements))})" for s in sides)])
    lines += ["**Label mix.**", ""] + _table(head, label_rows, "lrr") + [""]
    lines += ["**Length mix.** Length is the number of characters in the source abstract (1K = 1,000 "
              "characters).", ""]
    length_rows = []
    for band in THREE.bands:
        cells = []
        for s in sides:
            n = sum(1 for r in s.statements if THREE.of_arm_band[r["strata"]["arm_band"]] == band)
            cells.append(f"{n:,} ({_share(n, len(s.statements))})")
        length_rows.append([band[0].upper() + band[1:], *cells])
    for name, fn in (("Median length", np.median), ("Mean length", np.mean)):
        length_rows.append([name, *(f"{fn([r['evidence_chars'] for r in s.statements]):,.0f} characters"
                                    for s in sides)])
    lines += _table(head, length_rows, "lrr") + [""]

    # --- version 1 -------------------------------------------------------------------------
    lines += ["## Version 1: each partition as it is", "",
              "- **Three-class accuracy** is the share of statements given the right label out of the three. It "
              "counts every statement once, so it weighs each label by how common it is: of all the scores here, "
              "it moves most with the label mix.",
              "- For each label, **precision** is the share of the statements Sonnet gave that label which truly "
              "have it, **recall** the share of the statements that truly have it which Sonnet found, and **F1** "
              "combines the two (their harmonic mean), all from 0 to 1. **Three-class macro-F1** is the average of "
              "the three labels' F1, each label counting equally.",
              f"- The **95% interval** shows how much a difference depends on which claims happened to be drawn. "
              f"Each partition's claims were redrawn at random with replacement, {resamples:,} times, a claim "
              f"always taken with all of its statements (a **cluster bootstrap**: statements about one claim tend "
              f"to be right or wrong together); the interval holds the middle 95% of the {resamples:,} "
              f"differences. An interval that excludes zero means the difference is unlikely to come from the draw "
              f"alone.", ""]
    lines += _score_table(v1, HEADLINE_KEYS, weighted=False) + ["", interval_summary(v1)]
    lines += ["", "**Each label.**", ""] + _score_table(v1, LABEL_KEYS, weighted=False) + [""]

    # --- version 2 -------------------------------------------------------------------------
    nb3 = len(THREE.bands)
    train_cells, test_cells = train.cell_matrix(THREE), test.cell_matrix(THREE)
    six_n = np.minimum(train.cell_matrix(SIX).sum(axis=1), test.cell_matrix(SIX).sum(axis=1))
    n_small = int(np.sum(six_n <= SMALL_CELL))
    lines += ["## Version 2: controlled for label and length", "",
              f"Each partition is cut into **cells**: one per label and length band, with three bands (under 2.5K, "
              f"2.5K–5K, and 5K and over). Finer bands leave cells with only a handful of statements: with the "
              f"benchmark's own six bands, {n_small} of the {len(six_n)} cells hold {SMALL_CELL} statements or "
              f"fewer in at least one partition. The table gives each cell's statements, its share of the "
              f"partition, and Sonnet's **recall** there (the share of the cell's statements given the right "
              f"label).", ""]
    cell_rows = []
    for cell in range(len(LABELS) * nb3):
        row = [LABEL_WORDS[LABELS[cell // nb3]].capitalize(), THREE.bands[cell % nb3]]
        for cells, n_total in ((test_cells, len(test.rows)), (train_cells, len(train.rows))):
            n, right = cells[cell].sum(), cells[cell][cell // nb3]
            row += [f"{n:,.0f}", _share(n, n_total),
                    f"{right / n:.3f} ({right:,.0f}/{n:,.0f})" if n else NOT_COMPUTED]
        row.append(f"{v2.weights[cell]:.2f}" if v2.weights is not None else NOT_COMPUTED)
        cell_rows.append(row)
    lines += _table(["Label", "Length", "Test: statements", "Test: share", "Test: recall",
                     "Train-2026: statements", "Train-2026: share", "Train-2026: recall", "Weight on train-2026"],
                    cell_rows, "llrrrrrrr") + [""]
    ess_text = f"{v2.ess:,.0f}" if _ok(v2.ess) else NOT_COMPUTED
    lines += [
        "Each train-2026 statement is then **weighted** by test's share of its cell divided by train-2026's "
        "share (the last column), so that, weighted, train-2026 has exactly test's mix of labels and lengths: a "
        "cell holding twice the share in test that it holds in train-2026 counts each of its train-2026 "
        "statements twice. Every score is recomputed on the weighted train-2026 and compared with test.", "",
        f"Weighting has a cost. Kish's **effective sample size**, (Σw)² / Σw² over the weights w, says the "
        f"weighted train-2026 carries about as much information as {ess_text} equally weighted statements, "
        f"against its {v2.n_weighted_side:,}. The weights are recomputed inside every redraw. "
        f"{_skipped_text(v2, resamples)}", ""]
    lines += _score_table(v2, HEADLINE_KEYS, weighted=True, before=v1) + ["", interval_summary(v2)]
    gaps = cell_gaps(train, test)
    d2 = v2.delta("accuracy")[0]
    if _ok(d2, *(g.contribution for g in gaps)):
        if not math.isclose(sum(g.contribution for g in gaps), d2, rel_tol=0, abs_tol=1e-12):
            raise AssertionError("the cell parts do not add up to the controlled accuracy gap")
        ordered = sorted(gaps, key=lambda g: -abs(g.contribution))
        top, rest = ordered[:2], ordered[2:]
        lines += ["", f"Weighted to test's mix, three-class accuracy is the average of the cell recalls weighted by "
                  f"test's shares, so the controlled gap of {points_text(d2)} points splits exactly by cell: "
                  + ", ".join(f"{points_text(g.contribution)} from {_cell_words(g)}" for g in top)
                  + f", and {points_text(sum(g.contribution for g in rest))} from the other {len(rest)} cells "
                    f"together."]
    lines += ["", "**Each label, train-2026 weighted to test's mix.**", ""]
    lines += _score_table(v2, LABEL_KEYS, weighted=True, before=v1) + [""]

    # --- checks ----------------------------------------------------------------------------
    lines += ["**Checks.** The same control with finer length bands, and the other way round (test weighted to "
              "train-2026's mix, train-2026 as it is). Each entry is train-2026 minus test with its 95% interval.",
              ""]
    check_rows = []
    for a in ANALYSES[1:]:
        res = results[a.key]
        weighted_side = "train-2026" if a.weighted == "train" else "test"
        ess = f"{res.ess:,.0f} of {res.n_weighted_side:,} ({weighted_side})" if _ok(res.ess) else NOT_COMPUTED
        check_rows.append([a.name[0].upper() + a.name[1:], *(diff_text(k, *res.delta(k)) for k in HEADLINE_KEYS),
                           f"{res.skipped:,}", ess])
    lines += _table(["Comparison", *(SCORE_WORDS[k] for k in HEADLINE_KEYS),
                     f"Redraws skipped (of {resamples:,})", "Effective sample size"],
                    check_rows, "l" + "r" * (len(HEADLINE_KEYS) + 2)) + [""]
    main = reading(v2)
    changed = [a for a in CHECKS if reading(results[a.key]) != main]
    span = [results[a.key].delta("accuracy")[0] for a in ANALYSES[1:]]
    spread = (f"In three-class accuracy the four comparisons put the gap between {points_text(min(span))} and "
              f"{points_text(max(span))} points. " if _ok(*span) else "")
    if not changed:
        lines += [spread + "None of the checks changes the conclusion: "
                  + {"no clear difference": "every interval includes zero.",
                     "train-2026 higher": "every interval stays above zero.",
                     "test higher": "every interval stays below zero.",
                     "undetermined": "none of them can be computed."}[main], ""]
    elif len(changed) == len(CHECKS) and len({reading(results[a.key]) for a in CHECKS}) == 1:
        new = reading(results[CHECKS[0].key])
        los = [results[a.key].delta("accuracy")[1] for a in CHECKS]
        where = {"no clear difference": f"each check's interval includes zero (lower ends {points_text(min(los))} "
                                        f"to {points_text(max(los))} points)",
                 "train-2026 higher": "each check's interval stays above zero",
                 "test higher": "each check's interval stays below zero",
                 "undetermined": "no check can be computed"}[new]
        lines += [spread + f"All three checks change the conclusion in three-class accuracy: {where}, where the "
                  f"main control's runs from {points_text(v2.lo['accuracy'])} to {points_text(v2.hi['accuracy'])} "
                  f"points.", ""]
    else:
        lines += [spread + "The checks do not all agree with the main control: "
                  + "; ".join(f"under {a.name}, {diff_text('accuracy', *results[a.key].delta('accuracy'))}"
                              for a in changed) + ".", ""]
    finer = [a for a in CHECKS if a.weighted == "train" and results[a.key].skipped > resamples // 10]
    reasons = {}
    for a in finer:
        res = results[a.key]
        cell, n_cell = max(res.skip_cells.items(), key=lambda kv: (kv[1], -kv[0]))
        label, band, n_tr, k = cell_facts(train, a.banding, cell)
        reasons[a.key] = (label, band, n_tr, k, cell_facts(test, a.banding, cell)[2], n_cell)
    if finer and len(set(reasons.values())) == 1:
        label, band, n_tr, k, n_te, n_cell = reasons[finer[0].key]
        both = len(finer) > 1
        lines += [f"With {' and '.join(a.banding.short for a in finer)}, "
                  f"{' and '.join(f'{results[a.key].skipped:,}' for a in finer)} of the {resamples:,} redraws "
                  f"{'respectively ' if both else ''}are skipped. In {n_cell:,} of {'each' if both else 'them'} the "
                  f"cell left empty is that of {_label_statements(label)} with sources {band}, which holds {n_tr} "
                  f"train-2026 statement{'s' if n_tr != 1 else ''} from {k} claim{'s' if k != 1 else ''} (test holds "
                  f"{n_te}): a redraw that leaves {'that claim' if k == 1 else 'those claims'} out while keeping one "
                  f"of test's cannot be weighted. {'Those intervals rest' if both else 'That interval rests'} on the "
                  f"other {' and '.join(f'{results[a.key].used:,}' for a in finer)} redraws only.", ""]
    else:
        for a in finer:
            label, band, n_tr, k, n_te, n_cell = reasons[a.key]
            lines += [f"With {a.banding.short}, {results[a.key].skipped:,} of the {resamples:,} redraws are "
                      f"skipped. In {n_cell:,} of them the cell left empty is that of {_label_statements(label)} with "
                      f"sources {band}, which holds {n_tr} train-2026 statement{'s' if n_tr != 1 else ''} from {k} "
                      f"claim{'s' if k != 1 else ''} (test holds {n_te}). That interval rests on the other "
                      f"{results[a.key].used:,} redraws only.", ""]
    not_weighted = [a for a in ANALYSES[1:] if results[a.key].weights is None]
    if not_weighted:
        lines += ["Not computed: " + ", ".join(a.name for a in not_weighted) + ", because a cell of the target "
                  "holds statements and the same cell of the weighted side holds none, so no weight can give the "
                  "weighted side the target's mix.", ""]
    undefined = {(a.key, k): n for a in ANALYSES for k, n in results[a.key].undefined.items() if n}
    if undefined:
        lines += ["Some redraws left a score with nothing to divide by (for example no statement of a label), and "
                  "were left out of that score's interval: "
                  + "; ".join(f"{results[a].analysis.name}, {score_name(k).lower()}: {n:,}"
                              for (a, k), n in sorted(undefined.items())) + ".", ""]

    # --- how this was computed -------------------------------------------------------------
    run_id = run_id_from_predictions(predictions)
    missing = {s.part: sum(s.missing.values()) for s in sides}
    if not any(missing.values()):
        missing_text = "none (Sonnet gave one of the three labels to every statement of both partitions)"
    else:
        missing_text = "; ".join(f"{SHORT[s.part]} {missing[s.part]:,} ("
                                 + ", ".join(f"{k}: {v}" for k, v in sorted(s.missing.items())) + ")"
                                 for s in sides if missing[s.part]) + ", left out of every score"
    lines += ["## How this was computed", "",
              f"- **Items**: `{items_path.as_posix()}` (the final benchmark's scientific half), the rows whose "
              f"`strata.arm_source` is `{TEST}` (test) or `{TRAIN}` (train-2026). Label from `gold_3class`, claim "
              f"from `cluster_id`, length band from `strata.arm_band`, its six bands grouped into three: `<1K` and "
              f"`1K-2.5K` as under 2.5K, `2.5K-5K` alone, and `5K-12K`, `12K-20K` and `>=20K` as 5K and over.",
              f"- **Predictions**: `{predictions.as_posix()}`, run `{run_id}`: {config} (`{manifest['model_key']}`, "
              f"condition `{manifest['prompt_condition']}`, `{manifest['sub_condition']}`), joined on `item_id`. "
              f"Missing answers: {missing_text}.",
              "- **Scores**: from each partition's three-by-three table of gold label against Sonnet's answer "
              "(weighted in version 2), through `src/score.py`'s own functions for macro-F1 and precision / recall / "
              "F1; checked against `src/score.py` on the statement lists before anything is written.",
              f"- **Intervals**: cluster bootstrap, {resamples:,} redraws, seed {seed}, whole claims drawn with "
              f"replacement, each partition from its own claims, the same redraws for every score; the 2.5th and "
              f"97.5th percentiles of the differences.",
              "- **Weighting**: weight = (target's share of the cell) / (weighted side's share of the cell), "
              "recomputed inside every redraw. A redraw that leaves a target cell with no statement on the weighted "
              "side is skipped; a cell with no target statement gets weight 0.",
              "- **Rendered by** `python -m analysis.climatecheck_partitions`, which reads the files above and makes no "
              "API call.", ""]
    return "\n".join(lines)


# ---------------------------------------------------------------------------------------
# entry point
# ---------------------------------------------------------------------------------------
def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--items", type=Path, default=DEFAULT_ITEMS)
    parser.add_argument("--predictions", type=Path, default=DEFAULT_PREDICTIONS)
    parser.add_argument("--manifest-dir", type=Path, default=Path("manifest"))
    parser.add_argument("--out", type=Path, default=final_md(DOC_STEM))
    parser.add_argument("--resamples", type=int, default=BOOTSTRAP_RESAMPLES)
    parser.add_argument("--seed", type=int, default=SEED)
    parser.add_argument("--dry-run", action="store_true", help="print the doc, write nothing")
    parser.add_argument("--verify-bootstrap", action="store_true",
                        help="re-derive version 1's intervals with score.delta_with_ci (slow)")
    args = parser.parse_args(argv)
    configure_console()
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(name)s: %(message)s")

    try:
        items = load_items(args.items)
        check_counts(items)
        verdicts, manifest, pred_rows = load_predictions(args.predictions, args.manifest_dir)
        train = build_side(TRAIN, items, verdicts, pred_rows)
        test = build_side(TEST, items, verdicts, pred_rows)
        quote = d93_sentence()
    except PartitionCheckError as exc:
        logger.error("%s", exc)
        return 2
    for side in (test, train):
        logger.info("%s: %d statements, %d answered, %d claims, missing %s", SHORT[side.part],
                    len(side.statements), len(side.rows), side.n_claims, dict(side.missing) or "none")

    results = compute(train, test, resamples=args.resamples, seed=args.seed)
    for a in ANALYSES:
        res = results[a.key]
        logger.info("%-8s accuracy %s | skipped %d", a.key, diff_text("accuracy", *res.delta("accuracy")),
                    res.skipped)
    if args.verify_bootstrap:
        checked = verify_bootstrap(train, test, results, resamples=args.resamples, seed=args.seed)
        logger.info("score.delta_with_ci on version 1: %s", json.dumps(checked))

    text = render(results, train, test, items_path=args.items, predictions=args.predictions, manifest=manifest,
                  resamples=args.resamples, seed=args.seed, quote=quote)
    if args.dry_run:
        print(text)
        return 0
    if args.out.exists() and not args.out.read_text(encoding="utf-8").startswith(MARKER):
        logger.error("%s exists and was not rendered by this script; refusing to overwrite it", args.out)
        return 2
    write_text_retry(args.out, text + "\n")
    logger.info("wrote %s", args.out)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
