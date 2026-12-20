"""The paper's contamination check (Section 5.8, H6): ClimateCheck's 2026 training portion against its test split.

ClimateCheck's gold labels went public in batches, two of which the big pilot holds: the 2026 training portion's on
15 December 2025, five to six months before the three detectors' training-data cutoffs, and the test split's on
19 June 2026, at or after them. If seeing the labels in training raised scores, the 2026 portion would score above the
test split. This compares the two on the big pilot's ClimateCheck statements (``strata.arm_source``
``climatecheck_train2026`` and ``climatecheck_test``), reused as they are: no new draw and no new call. The detectors
are the three plain ones (lenient prompt, effort high, one run each): Claude Sonnet 5.5 and Claude Opus 5.5, their
full-benchmark Claude Code CLI runs cut to the big pilot (``src.bigpilot_reuse.REUSED``, Sonnet's declared re-ask
applied, as every big-pilot table does), and GPT-6 Luna, its big-pilot run on the OpenAI API.

Every difference is the 2026 portion's score minus the test split's, on the three-class version's three headline scores
(balanced accuracy, the headline; accuracy; macro-F1), in two versions:

* **Version 1, as they are**: each part with its own label and length mix. Each part's interval and the difference come
  from ``src.post_stratified_bootstrap`` (``build_side``, ``interval``, ``gap``), so every per-part number is the
  run's T1 ("Split by source part"); ``check_t1`` compares them and stops on any difference.
* **Version 2, the same label mix and lengths (H6's test)**: the 2026 portion reweighted by direct standardisation to
  the test split's mix of gold label x length band (three bands: under 2.5K, 2.5K-5K, 5K and over), then scored. Its
  bootstrap boxes are those nine cells, each holding the test split's share of the 2026 portion's statements in every
  redraw (the post-stratification target), so the point estimate is exactly the standardised score. A box a redraw
  leaves empty joins its neighbour for that redraw, as the module does (``_collapse``); no redraw is dropped, and the
  redraws it touched are counted. The test split keeps version 1's side.
* **Checks**: the benchmark's six length bands (computed only when every cell holds statements in both parts, else
  reported as not computable, naming the unmatched cells), and the reverse direction (the test split reweighted to the
  2026 portion's mix).
* **Appendix numbers**: each label's precision, recall and F1 per part (both versions); the same three scores on the
  complete two-label version (supported against unsupported; version 2 with the three-class cells' weights); GPT-6
  Luna's run-to-run standard deviation from its three runs on the final-benchmark pilot, whose ClimateCheck statements
  all lie in the big pilot, and the difference's as Section 4.4 defines it, sqrt(SD_a^2 + SD_b^2); and Section 4.4's
  rule for H6, per detector and score.

Intervals: 95% percentile, 10,000 redraws, seed 20260731, whole claims redrawn, each part on its own; two-sided
bootstrap p-values. Reads committed files only (the items, predictions, manifests, the runs' T1 tables and the
self-contained benchmark file for the claim-text check), makes no API call and writes nothing: it prints its numbers.
Its numbers feed the hand-written ``Contamination Check.md``.

    python -m analysis.contamination_check                    # every number (about 20 s), T1 check included
    python -m analysis.contamination_check --check-doc        # the doc's 141 numeric table rows = this computation?
    python -m analysis.contamination_check --resamples 1000   # a quick look; skips the T1 check (T1 is at 10,000)
"""

from __future__ import annotations

import argparse
import json
import math
from collections import Counter
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable, Final, Mapping, Sequence

import numpy as np

from analysis import final_benchmark_stats as FBS
from analysis.climatecheck_partitions import SIX, TEST, THREE, TRAIN, Banding
from src import final_benchmark as FB
from src import post_stratified_bootstrap as SB
from src.artifacts import configure_console
from src.bigpilot_reuse import REUSED
from src.paths import FINAL_BENCHMARK_FILE, final_md
from src.report_final import _ci_text, _f, _pct_ci_text
from src.schema import GOLD_3CLASS
from src.score import BOOTSTRAP_RESAMPLES, SEED, _balanced_accuracy, _macro_f1, two_class_gold
from src.weighted_scores import draw

__all__ = ["DETECTORS", "EXPECTED", "ContaminationCheckError", "Grading", "Part", "Standardised", "check_counts",
           "check_t1", "differences", "h6_rule", "main", "sd_of_difference", "standardise"]

PREDICTIONS: Final[Path] = Path("results/predictions")
MANIFESTS: Final[Path] = Path("manifest")

# ---------------------------------------------------------------------------------------
# what is compared
# ---------------------------------------------------------------------------------------
#: every difference is FIRST minus SECOND: the 2026 training portion minus the test split
PARTS: Final[tuple[str, str]] = (TRAIN, TEST)
PART_NAME: Final[dict[str, str]] = {TRAIN: "2026 training portion", TEST: "test split"}

#: The expected counts: the big pilot's ClimateCheck statements per part. Any difference stops the run.
EXPECTED: Final[dict[str, dict[str, Any]]] = {
    TEST: {"statements": 132, "claims": 43,
           "labels": {"supported": 64, "contradicted": 62, "not_mentioned": 6}},
    TRAIN: {"statements": 180, "claims": 109,
            "labels": {"supported": 118, "contradicted": 50, "not_mentioned": 12}},
}

#: The configuration every run must be: the plain detector on the lenient prompt at effort high.
CONFIGURATION: Final[dict[str, str]] = {"prompt_condition": "AN", "sub_condition": "effort_high", "detector": "direct"}


@dataclass(frozen=True)
class Detector:
    key: str
    name: str
    model_key: str
    route: str
    run_ids: tuple[str, ...]
    cut: bool                          # a full-benchmark run cut to the big pilot
    reask: tuple[str, ...]             # declared re-asks of its refusals
    tables: Path                       # its big-pilot tables (T1 is checked against them)


def _reused(key: str, name: str) -> Detector:
    spec = REUSED[key]
    return Detector(key.split(":", 1)[0], name, spec["model"], "Claude Code CLI", tuple(spec["run_ids"]), True,
                    tuple(spec.get("reasked", ())), Path(spec["tables"]))


#: GPT-6 Luna's plain detector on the big pilot: its scientific half (the general half holds no ClimateCheck statement).
LUNA_RUN: Final[str] = "20261030T000738Z_condAN_effort_high"
DETECTORS: Final[tuple[Detector, ...]] = (
    _reused("sonnet55:plain", "Claude Sonnet 5.5"),
    _reused("opus55:plain", "Claude Opus 5.5"),
    Detector("luna", "GPT-6 Luna", "gpt-6-luna", "OpenAI API", (LUNA_RUN,), False, (),
             Path("results/full_final_bigpilot_runs/raw_llm/tables_effort_high_lenient2_final_bigpilot_luna_run1")),
)
#: GPT-6 Luna's plain detector run three times on the final-benchmark pilot (analysis/sd_three_runs.py's FINAL list,
#: "GPT-6 Luna"): run 1 is its big-pilot run cut to the pilot's statements, runs 2 and 3 its runs on the pilot. The
#: scientific halves only. Sonnet 5.5's and Opus 5.5's three-run sets are on the mirrored pilot, whose ClimateCheck
#: statements are all test-split ones, so they give no figure for the 2026 portion.
LUNA_PILOT_RUNS: Final[tuple[str, str, str]] = (
    LUNA_RUN, "20261030T120046Z_condAN_effort_high", "20261030T125151Z_condAN_effort_high")


class ContaminationCheckError(RuntimeError):
    """The items, the runs or the tables are not what is expected. Stop and report."""


# ---------------------------------------------------------------------------------------
# gradings and scores
# ---------------------------------------------------------------------------------------
@dataclass(frozen=True)
class Grading:
    key: str
    version: str                       # analysis.final_benchmark_stats' version the rows come from
    labels: tuple[str, ...]            # label codes in order
    words: tuple[str, ...]             # the labels' names, as T1 prints them


THREE_CLASS: Final[Grading] = Grading("three", "three_class", GOLD_3CLASS, ("supported", "contradicted", "not mentioned"))
TWO_LABEL: Final[Grading] = Grading("two", "complete", ("0", "1"), ("supported", "unsupported"))
GRADINGS: Final[tuple[Grading, Grading]] = (THREE_CLASS, TWO_LABEL)
assert GOLD_3CLASS[0] == "supported", "the two-label projection below assumes supported is the first label"

HEADLINE: Final[dict[str, Callable[[np.ndarray], Any]]] = {
    "balanced_accuracy": _balanced_accuracy, "accuracy": SB.accuracy, "macro_f1": _macro_f1}
HEADLINE_WORDS: Final[dict[str, str]] = {"balanced_accuracy": "balanced accuracy", "accuracy": "accuracy",
                                         "macro_f1": "macro F1"}
PER_LABEL: Final[tuple[str, str, str]] = ("precision", "recall", "f1")
NAN: Final[float] = float("nan")
CHUNK: Final[int] = 500


def label_metrics(k: int, kinds: Sequence[str] = PER_LABEL) -> dict[str, Callable[[np.ndarray], Any]]:
    return {f"{kind}:{i}": SB.label_metric(kind, i) for i in range(k) for kind in kinds}


def all_metrics(k: int) -> dict[str, Callable[[np.ndarray], Any]]:
    """The headline scores, each label's precision / recall / F1, and each label's rate (for the T1 check)."""
    return {**HEADLINE, **label_metrics(k), **label_metrics(k, ("label_rate",))}


def comparison_metrics(k: int) -> dict[str, Callable[[np.ndarray], Any]]:
    return {**HEADLINE, **label_metrics(k)}


def gold_of(g: Grading, row: Mapping[str, Any]) -> str:
    return row["gold_3class"] if g.key == "three" else two_class_gold(dict(row))


def pred_of(g: Grading, verdict: str) -> str:
    return verdict if g.key == "three" else ("0" if verdict == "supported" else "1")


def _codes(values: Sequence[str], labels: Sequence[str]) -> np.ndarray:
    index = {label: i for i, label in enumerate(labels)}
    return np.asarray([index[v] for v in values], dtype=np.int64)


# ---------------------------------------------------------------------------------------
# the statements
# ---------------------------------------------------------------------------------------
def statements(version: str) -> dict[str, list[dict[str, Any]]]:
    """The big pilot's ClimateCheck statements of one version, per part, in item-file order (the order T1 scores in:
    the bootstrap picks claim positions, so the order decides which claims a seed draws)."""
    rows = FBS.version_items(version, "bigpilot")
    return {part: [r for r in rows if r["strata"]["arm_source"] == part] for part in PARTS}


def check_counts(parts: Mapping[str, Sequence[Mapping[str, Any]]]) -> dict[str, dict[str, Any]]:
    """Each part's statements, claims and labels against the expected counts; and no claim in both parts. Raises on
    any difference."""
    found = {part: {"statements": len(rows), "claims": len({r["cluster_id"] for r in rows}),
                    "labels": {lab: sum(1 for r in rows if r["gold_3class"] == lab) for lab in GOLD_3CLASS}}
             for part, rows in parts.items()}
    if found != EXPECTED:
        raise ContaminationCheckError(f"the parts are not what the brief says: found {found}, expected {EXPECTED}. "
                                      "Stop and report before scoring anything.")
    shared = {r["cluster_id"] for r in parts[TEST]} & {r["cluster_id"] for r in parts[TRAIN]}
    if shared:
        raise ContaminationCheckError(f"{len(shared)} claim(s) are in both parts (first: {sorted(shared)[:3]})")
    return found


def text_overlap(parts: Mapping[str, Sequence[Mapping[str, Any]]],
                 path: Path = FINAL_BENCHMARK_FILE) -> dict[str, Any] | None:
    """Claim texts and abstracts the two parts share, from the self-contained benchmark file (None when it is absent).
    A shared claim text stops the run: the two parts are meant to hold different claims."""
    if not Path(path).is_file():
        return None
    texts = {r["item_id"]: r for r in FB.texts_from_file(path, [r for part in PARTS for r in parts[part]])}

    def norm(text: str) -> str:
        return " ".join(text.lower().split())

    claims = {part: {norm(texts[r["item_id"]]["candidate"]) for r in parts[part]} for part in PARTS}
    abstracts = {part: {norm(texts[r["item_id"]]["evidence"]) for r in parts[part]} for part in PARTS}
    if claims[TEST] & claims[TRAIN]:
        raise ContaminationCheckError(f"{len(claims[TEST] & claims[TRAIN])} claim text(s) are in both parts")
    return {"claim_texts": {p: len(claims[p]) for p in PARTS}, "shared_claim_texts": 0,
            "abstracts": {p: len(abstracts[p]) for p in PARTS},
            "shared_abstracts": len(abstracts[TEST] & abstracts[TRAIN])}


# ---------------------------------------------------------------------------------------
# the runs
# ---------------------------------------------------------------------------------------
def _manifest(run_id: str) -> dict[str, Any]:
    path = MANIFESTS / f"{run_id}.json"
    if not path.exists():
        raise ContaminationCheckError(f"{run_id}: no manifest")
    return json.loads(path.read_text(encoding="utf-8"))


def check_configuration(run_id: str, model_key: str, items_name: str | None = None) -> dict[str, Any]:
    """The run must be ``model_key``'s plain detector on the lenient prompt at effort high (and, when given, made on the
    item file ``items_name``)."""
    m = _manifest(run_id)
    want = {"model_key": model_key, **CONFIGURATION}
    got = {f: m.get(f, "direct" if f == "detector" else None) for f in want}
    if got != want:
        raise ContaminationCheckError(f"{run_id}: {got} is not the plain detector this check uses ({want})")
    if items_name is not None:
        made_on = Path(str(m.get("items_path", "")).replace("\\", "/")).name
        if made_on != items_name:
            raise ContaminationCheckError(f"{run_id}: made on {made_on}, not {items_name}")
    return m


def load_detector(det: Detector) -> FBS.Run:
    for rid in det.run_ids:
        check_configuration(rid, det.model_key)
    return FBS.load_run([PREDICTIONS / f"predictions_{rid}.jsonl" for rid in det.run_ids], name=det.key,
                        statement_set="bigpilot", cut=det.cut,
                        reask=[PREDICTIONS / f"predictions_{rid}.jsonl" for rid in det.reask])


@dataclass
class Part:
    """One part's statements under one run: every statement, the answered ones and their verdicts."""

    part: str
    statements: list[dict[str, Any]]
    rows: list[dict[str, Any]]
    verdicts: list[str]
    missing: Counter

    @property
    def claims(self) -> int:
        return len({r["cluster_id"] for r in self.statements})

    @property
    def n_missing(self) -> int:
        return sum(self.missing.values())

    @property
    def void(self) -> bool:
        """Section 4.4: a part with more than 5% of its statements unanswered is void."""
        return self.n_missing > 0.05 * len(self.statements)


def part_of(part: str, rows: Sequence[Mapping[str, Any]], verdicts: Mapping[str, str | None]) -> Part:
    answered, preds, missing = [], [], Counter()
    for r in rows:
        if r["item_id"] not in verdicts:
            missing["no row"] += 1
        elif verdicts[r["item_id"]] not in GOLD_3CLASS:
            missing["no valid verdict"] += 1
        else:
            answered.append(dict(r))
            preds.append(str(verdicts[r["item_id"]]))
    return Part(part=part, statements=[dict(r) for r in rows], rows=answered, verdicts=preds, missing=missing)


# ---------------------------------------------------------------------------------------
# sides: the module's own (version 1), and the standardised one (version 2)
# ---------------------------------------------------------------------------------------
def side_of(part: Part, g: Grading) -> SB.Side:
    """Version 1: the part as it is, ``src.post_stratified_bootstrap.build_side`` (T1's side)."""
    gold = _codes([gold_of(g, r) for r in part.rows], g.labels)
    pred = _codes([pred_of(g, v) for v in part.verdicts], g.labels)
    return SB.build_side(gold, {"pred": pred}, len(g.labels), part.rows)


def cells_of(part: Part, banding: Banding) -> np.ndarray:
    """Each answered statement's cell: three-class gold label x length band, label-major (``gold * bands + band``)."""
    nb = len(banding.bands)
    gold = _codes([r["gold_3class"] for r in part.rows], GOLD_3CLASS)
    band = np.asarray([banding.bands.index(banding.of_arm_band[r["strata"]["arm_band"]]) for r in part.rows],
                      dtype=np.int64)
    return gold * nb + band


def cell_counts(part: Part, banding: Banding) -> np.ndarray:
    return np.bincount(cells_of(part, banding), minlength=len(GOLD_3CLASS) * len(banding.bands)).astype(float)


def cell_claims(part: Part, banding: Banding) -> np.ndarray:
    cells = cells_of(part, banding)
    out = np.zeros(len(GOLD_3CLASS) * len(banding.bands), dtype=np.int64)
    for c in np.unique(cells):
        out[c] = len({part.rows[i]["cluster_id"] for i in np.flatnonzero(cells == c)})
    return out


def cell_name(cell: int, banding: Banding) -> str:
    nb = len(banding.bands)
    return f"{THREE_CLASS.words[cell // nb]}, {banding.bands[cell % nb]}"


@dataclass
class Standardised:
    """A part reweighted to another part's cell mix: its bootstrap side (boxes = the cells, targets = the other part's
    shares of this part's statements), the per-statement and per-cell weights, and Kish's effective sample size."""

    side: SB.Side
    weights: np.ndarray                # per answered statement
    cell_weight: np.ndarray            # per cell (NaN where the part has none)
    ess: float
    target_share: np.ndarray           # the other part's cell shares


def standardise(source: Part, target: Part, g: Grading, banding: Banding) -> Standardised | str:
    """``source`` reweighted to ``target``'s mix of three-class gold label x length band (direct standardisation),
    as a bootstrap side whose boxes are the cells and whose box targets are ``target``'s shares of ``source``'s
    statements. Graded on ``g`` (the two-label grading keeps the three-class cells, so its unsupported class has the
    target's contradicted / not-mentioned split too). Both parts must hold statements in the same cells; otherwise the
    reason, naming the unmatched cells, is returned and nothing is reweighted (a cell is never dropped)."""
    cs, ct = cell_counts(source, banding), cell_counts(target, banding)
    no_source = [cell_name(c, banding) for c in np.flatnonzero((ct > 0) & (cs == 0))]
    no_target = [cell_name(c, banding) for c in np.flatnonzero((cs > 0) & (ct == 0))]
    if no_source or no_target:
        parts = []
        if no_source:
            parts.append(f"the {PART_NAME[target.part]} has statements where the {PART_NAME[source.part]} has none ("
                         + "; ".join(no_source) + ")")
        if no_target:
            parts.append(f"the {PART_NAME[source.part]} has statements where the {PART_NAME[target.part]} has none ("
                         + "; ".join(no_target) + ")")
        return "not computable: " + ", and ".join(parts)
    nb = len(banding.bands)
    k = len(g.labels)
    present = np.flatnonzero(cs > 0)                       # label-major, so each label's cells in band order
    box_of_cell = np.full(len(cs), -1, dtype=np.int64)
    box_of_cell[present] = np.arange(len(present))
    of_row = box_of_cell[cells_of(source, banding)]
    n = float(len(source.rows))
    share_t = ct / ct.sum()
    target_counts = n * share_t[present]
    three_label = present // nb
    label = three_label if g.key == "three" else (three_label != 0).astype(np.int64)
    series = tuple(np.flatnonzero(three_label == lab).astype(np.int64) for lab in range(len(GOLD_3CLASS))
                   if (three_label == lab).any())
    onehot = np.zeros((len(present), k))
    onehot[np.arange(len(present)), label] = 1.0
    boxes = SB.Boxes(of_row=of_row, label=label, target=target_counts, series=series, onehot=onehot)
    keys = [SB.group_key(r) for r in source.rows]
    groups = FBS._groups(keys)
    group_of_row = np.empty(len(source.rows), dtype=np.int64)
    for gi, members in enumerate(groups):
        group_of_row[members] = gi
    pred = _codes([pred_of(g, v) for v in source.verdicts], g.labels)
    flat = of_row * k + pred
    counts = np.zeros((len(groups), boxes.n * k))
    np.add.at(counts, (group_of_row, flat), 1.0)
    items = np.zeros((len(source.rows), boxes.n * k))
    items[np.arange(len(source.rows)), flat] = 1.0
    side = SB.Side(k=k, boxes=boxes, groups=groups, counts={"pred": counts}, items={"pred": items}, point={})
    side.point["pred"] = side.matrices(np.ones((1, len(groups))), "pred")[0]
    per_cell = np.full(len(cs), NAN)
    per_cell[present] = target_counts / cs[present]
    weights = per_cell[cells_of(source, banding)]
    ess = float(weights.sum() ** 2 / (weights ** 2).sum())
    out = Standardised(side=side, weights=weights, cell_weight=per_cell, ess=ess, target_share=share_t)
    _check_standardised(out, source, banding, g)
    return out


def _check_standardised(st: Standardised, source: Part, banding: Banding, g: Grading) -> None:
    """The weighted part must carry the target's cell shares exactly and keep its own statement total; on three
    classes its accuracy must be the target-share-weighted mean of its own cell recalls (direct standardisation)."""
    cells = cells_of(source, banding)
    weighted = np.bincount(cells, weights=st.weights, minlength=len(st.target_share))
    if not np.allclose(weighted / weighted.sum(), st.target_share, rtol=0, atol=1e-12):
        raise AssertionError("the weighted cell shares are not the target's")
    if not math.isclose(float(weighted.sum()), float(len(source.rows)), rel_tol=1e-12):
        raise AssertionError("the weights do not keep the part's statement total")
    m = st.side.point["pred"]
    if not math.isclose(float(m.sum()), float(len(source.rows)), rel_tol=1e-12):
        raise AssertionError("the weighted matrix does not keep the part's statement total")
    if g.key == "three":
        nb = len(banding.bands)
        gold = cells // nb
        right = np.asarray([GOLD_3CLASS.index(v) for v in source.verdicts]) == gold
        n_cell = np.bincount(cells, minlength=len(st.target_share)).astype(float)
        recall = np.divide(np.bincount(cells, weights=right.astype(float), minlength=len(n_cell)), n_cell,
                           out=np.zeros(len(n_cell)), where=n_cell > 0)
        if not math.isclose(float(SB.accuracy(m)), float(st.target_share @ recall), rel_tol=0, abs_tol=1e-12):
            raise AssertionError("weighted accuracy is not the standardised accuracy")


# ---------------------------------------------------------------------------------------
# intervals
# ---------------------------------------------------------------------------------------
def _empty(side: SB.Side, mults: np.ndarray) -> dict[str, np.ndarray]:
    """Per redraw: a box left empty (the module joins it to its neighbour for that redraw), a gold label of the
    grading with no statement (it drops out of that redraw's balanced accuracy and macro F1), and a three-class label's
    cells all empty (on a two-label side built on three-class cells, its share then goes unfilled)."""
    x = (mults @ side.counts["pred"]).reshape(len(mults), side.boxes.n, side.k).sum(axis=2)
    per_label = x @ side.boxes.onehot
    series = np.stack([x[:, s].sum(axis=1) == 0 for s in side.boxes.series], axis=1)
    return {"box": (x == 0).any(axis=1), "label": (per_label == 0).any(axis=1), "series": series.any(axis=1)}


def part_interval(side: SB.Side, metrics: Mapping[str, Callable], *, resamples: int = BOOTSTRAP_RESAMPLES,
                  seed: int = SEED) -> tuple[dict[str, tuple[Any, float, float]], dict[str, int]]:
    """``post_stratified_bootstrap.interval`` (T1's call: the design effect for balanced accuracy), and how many of its
    group redraws left a box empty, a label absent or a three-class label's cells empty (its draws replayed)."""
    res = SB.interval(side, metrics, resamples=resamples, seed=seed, deff_for=("balanced_accuracy",))
    rng = np.random.default_rng(seed)
    touched = Counter()
    for start in range(0, resamples, CHUNK):
        stop = min(start + CHUNK, resamples)
        mults = np.stack([draw(rng, len(side.groups)) for _ in range(stop - start)]).astype(float)
        for kind, flags in _empty(side, mults).items():
            touched[kind] += int(flags.sum())
    return res, dict(touched)


def differences(first: SB.Side, second: SB.Side, metrics: Mapping[str, Callable], *,
                resamples: int = BOOTSTRAP_RESAMPLES, seed: int = SEED, alpha: float = 0.05
                ) -> tuple[dict[str, dict[str, float]], dict[str, int]]:
    """``metric(first) - metric(second)`` for every metric, on two different sets of statements, each redrawn by its own
    claims: ``post_stratified_bootstrap.gap``'s draws (one generator, ``first`` then ``second`` in every redraw), scored
    for all metrics at once, so each metric's numbers are ``gap``'s to the bit. Also counts the redraws that left a box
    empty, a label absent or a three-class label's cells empty on each side."""
    point = {m: float(fn(first.point["pred"])) - float(fn(second.point["pred"])) for m, fn in metrics.items()}
    rng = np.random.default_rng(seed)
    values = {m: np.empty(resamples) for m in metrics}
    touched = Counter()
    for start in range(0, resamples, CHUNK):
        stop = min(start + CHUNK, resamples)
        m1, m2 = [], []
        for _ in range(stop - start):
            m1.append(draw(rng, len(first.groups)))
            m2.append(draw(rng, len(second.groups)))
        f, s = np.stack(m1).astype(float), np.stack(m2).astype(float)
        a, b = first.matrices(f, "pred"), second.matrices(s, "pred")
        for m, fn in metrics.items():
            values[m][start:stop] = SB._scores(fn, a) - SB._scores(fn, b)
        for tag, side, mults in (("first", first, f), ("second", second, s)):
            for kind, flags in _empty(side, mults).items():
                touched[f"{tag}_{kind}"] += int(flags.sum())
            # a redraw touched on either side
        both = _empty(first, f)["box"] | _empty(second, s)["box"]
        touched["either_box"] += int(both.sum())
    out = {}
    for m in metrics:
        lo, hi = SB._percentiles(values[m], alpha)
        out[m] = {"point": point[m], "lo": lo, "hi": hi, "p": SB.p_two_sided(values[m]),
                  "finite": int(np.isfinite(values[m]).sum())}
    return out, dict(touched)


# ---------------------------------------------------------------------------------------
# T1: version 1's per-part numbers must be the run's tables'
# ---------------------------------------------------------------------------------------
T1_SECTIONS: Final[dict[str, tuple[str, str, str]]] = {
    # grading -> (T1 file, the section heading's start, the marker before the label table)
    "three": ("three_class_version/T1.md", "## Split by source part", "Each label, per source part (three classes):"),
    "two": ("complete_version/T1.md", "## By source part", "Each label, per source part:"),
}


def _section(text: str, heading: str) -> list[str]:
    lines = text.splitlines()
    start = next((i for i, line in enumerate(lines) if line.startswith(heading)), None)
    if start is None:
        raise ContaminationCheckError(f"no section {heading!r} in the T1 table")
    end = next((i for i in range(start + 1, len(lines)) if lines[i].startswith("## ")), len(lines))
    return lines[start:end]


def _table_after(lines: Sequence[str], start: int) -> list[list[str]]:
    """The cells of the first markdown table at or after line ``start`` (header and divider skipped)."""
    i = start
    while i < len(lines) and not lines[i].startswith("|"):
        i += 1
    rows = []
    for line in lines[i + 2:]:
        if not line.startswith("|"):
            break
        rows.append([c.strip() for c in line.strip().strip("|").split("|")])
    return rows


def t1_rows(text: str, grading: str) -> tuple[list[list[str]], list[list[str]]]:
    """(score rows, label rows) of T1's per-source-part tables for one grading."""
    _, heading, marker = T1_SECTIONS[grading]
    lines = _section(text, heading)
    if grading == "three":
        first = next(i for i, line in enumerate(lines) if line.startswith("**three classes"))
    else:
        first = 1
    label_at = next((i for i, line in enumerate(lines) if line.startswith(marker)), None)
    if label_at is None:
        raise ContaminationCheckError(f"no label table ({marker!r}) in T1's {heading!r}")
    return _table_after(lines, first), _table_after(lines, label_at)


def expected_rows(part: Part, g: Grading, res: Mapping[str, tuple[Any, float, float]],
                  side: SB.Side) -> tuple[list[str], list[list[str]]]:
    """Version 1's per-part numbers as T1 prints them: (score row, label rows), the cells T1's check compares."""
    name = FB.SOURCE_PARTS[part.part][0]
    deff, n_eff = res["balanced_accuracy"][1], res["balanced_accuracy"][2]
    score = [name, str(len(part.rows)), str(len(side.groups)),
             _f(deff, 2) if math.isfinite(deff) else "—", _f(n_eff, 0) if math.isfinite(n_eff) else "—",
             _ci_text(res["balanced_accuracy"][0].point, res["balanced_accuracy"][0]),
             _ci_text(res["macro_f1"][0].point, res["macro_f1"][0]),
             _pct_ci_text(res["accuracy"][0].point, res["accuracy"][0])]
    m = side.point["pred"]
    labels = []
    for i, word in enumerate(g.words):
        support, said = int(round(m[i].sum())), int(round(m[:, i].sum()))
        rate = said / support if support else NAN
        labels.append([name, word, str(support), str(said),
                       _ci_text(rate, res[f"label_rate:{i}"][0], 2),
                       _ci_text(res[f"precision:{i}"][0].point, res[f"precision:{i}"][0]),
                       _ci_text(res[f"recall:{i}"][0].point, res[f"recall:{i}"][0]),
                       _ci_text(res[f"f1:{i}"][0].point, res[f"f1:{i}"][0])])
    return score, labels


def check_t1(text: str, g: Grading, expected: Mapping[str, tuple[list[str], list[list[str]]]]) -> int:
    """Every ClimateCheck row of T1's per-source-part tables must read exactly as version 1's numbers print. Returns
    the number of rows compared; raises on the first difference."""
    score_rows, label_rows = t1_rows(text, g.key)
    compared = 0
    for part, (score, labels) in expected.items():
        name = FB.SOURCE_PARTS[part][0]
        got = [r[:len(score)] for r in score_rows if r and r[0] == name]
        if got != [score]:
            raise ContaminationCheckError(f"T1 ({g.key}) {name}: the table reads {got}, version 1 gives {score}")
        compared += 1
        got_labels = [r[:8] for r in label_rows if r and r[0] == name]
        if got_labels != labels:
            raise ContaminationCheckError(f"T1 ({g.key}) {name} labels: the table reads {got_labels}, version 1 "
                                          f"gives {labels}")
        compared += len(labels)
    return compared


# ---------------------------------------------------------------------------------------
# run-to-run (Section 4.4) and the rule for H6
# ---------------------------------------------------------------------------------------
def sd_of_difference(sd_first: float, sd_second: float) -> float:
    """Section 4.4: the standard deviation of a difference, the square root of the sum of its two scores' squared
    run-to-run standard deviations."""
    return math.sqrt(sd_first ** 2 + sd_second ** 2)


def h6_rule(diff: Mapping[str, float], sd_diff: float | None) -> dict[str, Any]:
    """Section 4.4's rule for an expectation with a positive predicted sign (H6: the 2026 portion above the test
    split): the difference above zero, its 95% interval excluding zero, and, where both scores have a run-to-run
    standard deviation, the difference larger than the difference's (``sd_diff``; None: the condition does not
    apply)."""
    sign = diff["point"] > 0
    excludes = diff["lo"] > 0 or diff["hi"] < 0
    sd_ok = None if sd_diff is None else diff["point"] > sd_diff
    return {"sign": sign, "excludes_zero": excludes, "beyond_sd": sd_ok,
            "supported": bool(sign and diff["lo"] > 0 and (sd_ok is None or sd_ok))}


def _matrix(gold: np.ndarray, pred: np.ndarray, k: int, w: np.ndarray | None = None) -> np.ndarray:
    m = np.zeros((k, k))
    np.add.at(m, (gold, pred), 1.0 if w is None else w)
    return m


def scores_of(part: Part, g: Grading, w: np.ndarray | None = None) -> dict[str, float]:
    """The headline scores of one part on one grading, each statement counted ``w`` times."""
    gold = _codes([gold_of(g, r) for r in part.rows], g.labels)
    pred = _codes([pred_of(g, v) for v in part.verdicts], g.labels)
    m = _matrix(gold, pred, len(g.labels), w)
    return {name: float(fn(m)) for name, fn in HEADLINE.items()}


def luna_run_to_run(target_test: Part) -> dict[str, Any]:
    """GPT-6 Luna's plain detector, three runs on the final-benchmark pilot: each part's headline scores per run (on
    the pilot's statements of that part, every one a big-pilot statement) and their sample standard deviations; the
    2026 portion also reweighted, on the pilot's statements, to the big pilot's test-split mix (version 2's target).
    ``target_test``: the big pilot's test split as the main comparison scores it."""
    pilot = FB.set_items("pilot")["scientific"]
    big = {r["item_id"]: r for r in FB.set_items("bigpilot")["scientific"]}
    pilot_parts = {part: [r for r in pilot if r["strata"]["arm_source"] == part] for part in PARTS}
    for rows in pilot_parts.values():
        for r in rows:
            if big.get(r["item_id"]) != r:
                raise ContaminationCheckError(f"{r['item_id']}: a pilot ClimateCheck statement that is not a verbatim "
                                              "big-pilot statement")
    prompts = set()
    per_run: list[dict[str, Any]] = []
    for i, rid in enumerate(LUNA_PILOT_RUNS):
        items_name = ("items_final_bigpilot_scientific.jsonl" if i == 0 else "items_final_pilot_scientific.jsonl")
        prompts.add(check_configuration(rid, "gpt-6-luna", items_name).get("prompt_sha256"))
        verdicts: dict[str, str | None] = {}
        for line in (PREDICTIONS / f"predictions_{rid}.jsonl").read_text(encoding="utf-8").splitlines():
            if line.strip():
                row = json.loads(line)
                if row["item_id"] in verdicts:
                    raise ContaminationCheckError(f"{rid}: {row['item_id']} twice")
                pred = row.get("pred_3class")
                verdicts[row["item_id"]] = pred if pred in GOLD_3CLASS else None
        parts = {part: part_of(part, pilot_parts[part], verdicts) for part in PARTS}
        st = {g.key: standardise(parts[TRAIN], target_test, g, THREE) for g in GRADINGS}
        if any(isinstance(v, str) for v in st.values()):
            raise ContaminationCheckError(f"{rid}: the pilot's 2026 statements cannot be reweighted: {st}")
        per_run.append({
            "run_id": rid, "missing": {p: parts[p].n_missing for p in PARTS},
            "n": {p: len(parts[p].rows) for p in PARTS},
            "claims": {p: parts[p].claims for p in PARTS},
            "scores": {g.key: {"v1": {p: scores_of(parts[p], g) for p in PARTS},
                               "v2": {TRAIN: scores_of(parts[TRAIN], g, st[g.key].weights),
                                      TEST: scores_of(parts[TEST], g)}} for g in GRADINGS}})
    if len(prompts) != 1:
        raise ContaminationCheckError(f"GPT-6 Luna's three pilot runs used {len(prompts)} prompts")
    sd: dict[str, Any] = {}
    for g in GRADINGS:
        for version in ("v1", "v2"):
            for p in PARTS:
                for name in HEADLINE:
                    values = [r["scores"][g.key][version][p][name] for r in per_run]
                    sd[(g.key, version, p, name)] = float(np.std(values, ddof=1))
    return {"runs": per_run, "sd": sd}


# ---------------------------------------------------------------------------------------
# printing
# ---------------------------------------------------------------------------------------
MINUS: Final[str] = "−"


def _signed(x: float, spec: str) -> str:
    return f"{x:{spec}}".replace("-", MINUS)


def val(name: str, x: float) -> str:
    """A score: accuracy as a percentage, everything else on the 0-1 scale."""
    if x != x:
        return "—"
    return f"{100 * x:.1f}%" if name == "accuracy" else f"{x:.3f}"


def val_ci(name: str, x: float, lo: float, hi: float) -> str:
    if name == "accuracy":
        return f"{100 * x:.1f}% [{100 * lo:.1f}%, {100 * hi:.1f}%]"
    return f"{x:.3f} [{lo:.3f}, {hi:.3f}]"


def dif(name: str, d: float) -> str:
    """A difference: accuracy in percentage points, everything else on the 0-1 scale."""
    if d != d:
        return "—"
    return _signed(100 * d, "+.1f") if name == "accuracy" else _signed(d, "+.3f")


def dif_ci(name: str, d: Mapping[str, float]) -> str:
    if d["point"] != d["point"]:
        return "—"
    if name == "accuracy":
        return (f"{_signed(100 * d['point'], '+.1f')} [{_signed(100 * d['lo'], '+.1f')}, "
                f"{_signed(100 * d['hi'], '+.1f')}]")
    return f"{_signed(d['point'], '+.3f')} [{_signed(d['lo'], '+.3f')}, {_signed(d['hi'], '+.3f')}]"


def _table(header: Sequence[str], rows: Sequence[Sequence[str]]) -> str:
    lines = ["| " + " | ".join(header) + " |", "|" + "|".join("---" for _ in header) + "|"]
    lines += ["| " + " | ".join(str(c) for c in row) + " |" for row in rows]
    return "\n".join(lines)


def _metric_word(name: str, g: Grading) -> str:
    if name in HEADLINE_WORDS:
        return HEADLINE_WORDS[name]
    kind, i = name.split(":")
    return f"{g.words[int(i)]}: {'F1' if kind == 'f1' else kind}"


# ---------------------------------------------------------------------------------------
# the whole check
# ---------------------------------------------------------------------------------------
def run_detector(det: Detector, parts_by_grading: Mapping[str, Mapping[str, list[dict[str, Any]]]], *,
                 resamples: int, seed: int, check_tables: bool) -> dict[str, Any]:
    run = load_detector(det)
    out: dict[str, Any] = {"detector": det, "route": FBS.route_text(run), "run_ids": run.run_ids}
    for g in GRADINGS:
        parts = {p: part_of(p, parts_by_grading[g.version][p], run.verdicts) for p in PARTS}
        k = len(g.labels)
        sides = {p: side_of(parts[p], g) for p in PARTS}
        intervals = {p: part_interval(sides[p], all_metrics(k), resamples=resamples, seed=seed) for p in PARTS}
        if check_tables:
            text = (det.tables / T1_SECTIONS[g.key][0]).read_text(encoding="utf-8")
            out[f"{g.key}_t1_rows_checked"] = check_t1(
                text, g, {p: expected_rows(parts[p], g, intervals[p][0], sides[p]) for p in PARTS})
        v1 = differences(sides[TRAIN], sides[TEST], comparison_metrics(k), resamples=resamples, seed=seed)
        st = standardise(parts[TRAIN], parts[TEST], g, THREE)
        res: dict[str, Any] = {"parts": parts, "sides": sides, "intervals": intervals, "v1": v1, "standardised": st}
        if isinstance(st, Standardised):
            res["v2_interval"] = part_interval(st.side, all_metrics(k), resamples=resamples, seed=seed)
            res["v2"] = differences(st.side, sides[TEST], comparison_metrics(k), resamples=resamples, seed=seed)
        if g.key == "three":
            six = standardise(parts[TRAIN], parts[TEST], g, SIX)
            res["six"] = six
            if isinstance(six, Standardised):
                res["six_diff"] = differences(six.side, sides[TEST], HEADLINE, resamples=resamples, seed=seed)
            reverse = standardise(parts[TEST], parts[TRAIN], g, THREE)
            res["reverse"] = reverse
            if isinstance(reverse, Standardised):
                res["reverse_interval"] = part_interval(reverse.side, HEADLINE, resamples=resamples, seed=seed)
                res["reverse_diff"] = differences(sides[TRAIN], reverse.side, HEADLINE, resamples=resamples, seed=seed)
        out[g.key] = res
    return out


def describe_boxes(part: Part, side: SB.Side, g: Grading) -> list[str]:
    """Version 1's boxes (``post_stratified_bootstrap.make_boxes``): per gold label, the length bands each box covers
    and its count, a box of fewer than 10 claims having been merged into the next band."""
    bands = [r["strata"]["arm_band"] for r in part.rows]
    out = []
    for lab_i, word in enumerate(g.words):
        boxes = [b for b in range(side.boxes.n) if side.boxes.label[b] == lab_i]
        pieces = []
        for b in boxes:
            members = np.flatnonzero(side.boxes.of_row == b)
            covered = [name for name in SIX.of_arm_band if any(bands[i] == name for i in members)]
            pieces.append(f"{'+'.join(SIX.of_arm_band[n] for n in covered)}: {int(side.boxes.target[b])}")
        out.append(f"{word}: " + "; ".join(pieces))
    return out


def _print_cells(parts: Mapping[str, Part], banding: Banding, st: Standardised | str | None) -> None:
    ct, cs = cell_counts(parts[TEST], banding), cell_counts(parts[TRAIN], banding)
    kt, ks = cell_claims(parts[TEST], banding), cell_claims(parts[TRAIN], banding)
    header = ["gold label, length band", "test split: statements (claims)", "test split share",
              "2026 portion: statements (claims)", "2026 portion share"]
    if isinstance(st, Standardised):
        header.append("weight on each 2026 statement")
    rows = []
    for c in range(len(ct)):
        row = [cell_name(c, banding), f"{int(ct[c])} ({kt[c]})", f"{100 * ct[c] / ct.sum():.1f}%",
               f"{int(cs[c])} ({ks[c]})", f"{100 * cs[c] / cs.sum():.1f}%"]
        if isinstance(st, Standardised):
            row.append(f"{st.cell_weight[c]:.3f}" if st.cell_weight[c] == st.cell_weight[c] else "—")
        rows.append(row)
    print(_table(header, rows))


def report(results: Sequence[dict[str, Any]], counts: Mapping[str, Any], overlap: Mapping[str, Any] | None,
           luna: Mapping[str, Any] | None, *, resamples: int, seed: int) -> None:
    print("# Contamination check (H6): the 2026 training portion against the test split, on the big pilot")
    print(f"\n{resamples:,} redraws, seed {seed}; every difference is the 2026 training portion minus the test split.")
    print("\n## The statements\n")
    print(_table(["part", "statements", "claims", "supported", "contradicted", "not mentioned"],
                 [[PART_NAME[p], counts[p]["statements"], counts[p]["claims"],
                   *[f"{counts[p]['labels'][lab]} ({100 * counts[p]['labels'][lab] / counts[p]['statements']:.1f}%)"
                     for lab in GOLD_3CLASS]] for p in (TEST, TRAIN)]))
    print("\nClaims in both parts: 0 (by claim id).")
    if overlap is None:
        print("Claim texts: not checked (the self-contained benchmark file is absent).")
    else:
        print(f"Claim texts: {overlap['claim_texts'][TEST]} (test) and {overlap['claim_texts'][TRAIN]} (2026), "
              f"0 shared. Abstracts: {overlap['abstracts'][TEST]} and {overlap['abstracts'][TRAIN]} distinct, "
              f"{overlap['shared_abstracts']} in both parts (paired with different claims).")
    first = results[0]["three"]
    print("\nClaims holding each gold label: " + "; ".join(
        f"{PART_NAME[p]} " + ", ".join(
            f"{THREE_CLASS.words[i]} {len({r['cluster_id'] for r in first['parts'][p].statements if r['gold_3class'] == lab})}"
            for i, lab in enumerate(GOLD_3CLASS)) for p in (TEST, TRAIN)))
    print("\n## Version 1's bootstrap boxes (gold label x length band, a box of fewer than 10 claims merged)\n")
    for g in GRADINGS:
        for p in (TEST, TRAIN):
            r = results[0][g.key]
            print(f"- {g.key}, {PART_NAME[p]}: " + " | ".join(describe_boxes(r["parts"][p], r["sides"][p], g)))
    print("\n## Cells: gold label x length band (three bands)\n")
    _print_cells(first["parts"], THREE, first["standardised"])
    st = first["standardised"]
    if isinstance(st, Standardised):
        print(f"\nKish's effective sample size of the reweighted 2026 portion: {st.ess:.1f} of {len(st.weights)}.")
    print("\n## Cells: the benchmark's six length bands\n")
    _print_cells(first["parts"], SIX, first["six"])
    print(f"\nSix bands: {first['six'] if isinstance(first['six'], str) else 'computable'}")
    rev = first["reverse"]
    print("\n## Reverse direction (the test split reweighted to the 2026 portion's mix, three bands)\n")
    if isinstance(rev, Standardised):
        print(f"Kish's effective sample size of the reweighted test split: {rev.ess:.1f} of {len(rev.weights)}.")
        print(_table(["cell", "weight on each test statement"],
                     [[cell_name(c, THREE), f"{rev.cell_weight[c]:.3f}"] for c in range(len(rev.cell_weight))]))
    else:
        print(rev)

    for res in results:
        det = res["detector"]
        print(f"\n\n# {det.name} (plain detector, lenient prompt, effort high; {res['route']})")
        print(f"\nRuns: {', '.join(res['run_ids'])}")
        for key, words in (("three_t1_rows_checked", "three-class version"),
                           ("two_t1_rows_checked", "complete two-label version")):
            if key in res:
                print(f"T1 check, {words}: {res[key]} ClimateCheck rows (score and label rows) identical to the run's T1")
        for g in GRADINGS:
            r = res[g.key]
            title = "three-class version" if g.key == "three" else "complete two-label version"
            print(f"\n## {title}\n")
            rows = []
            for p in (TEST, TRAIN):
                part, (iv, touched) = r["parts"][p], r["intervals"][p]
                rows.append([PART_NAME[p], len(part.rows), part.n_missing, "void" if part.void else "",
                             len(r["sides"][p].groups), f"{iv['balanced_accuracy'][1]:.2f}",
                             f"{iv['balanced_accuracy'][2]:.0f}",
                             *[val_ci(m, iv[m][0].point, iv[m][0].lo, iv[m][0].hi) for m in HEADLINE],
                             f"box {touched['box']}, label {touched['label']}"])
            st = r["standardised"]
            if isinstance(st, Standardised):
                iv, touched = r["v2_interval"]
                rows.append(["2026 portion, reweighted to the test split's mix", len(st.weights), "", "",
                             len(st.side.groups), f"{iv['balanced_accuracy'][1]:.2f}",
                             f"{iv['balanced_accuracy'][2]:.0f}",
                             *[val_ci(m, iv[m][0].point, iv[m][0].lo, iv[m][0].hi) for m in HEADLINE],
                             f"box {touched['box']}, label {touched['label']}, series {touched['series']}"])
            print(_table(["part", "answered", "missing", "", "claims", "design effect (BA)", "effective n",
                          *[HEADLINE_WORDS[m] + " [95% CI]" for m in HEADLINE], "redraws touched (own interval)"],
                         rows))
            print()
            diff_rows = []
            for version in ("v1", "v2"):
                if version not in r:
                    diff_rows.append([version, "not computable: " + str(st)])
                    continue
                d, touched = r[version]
                diff_rows.append([("as they are" if version == "v1" else "same label mix and lengths"),
                                  *[f"{dif_ci(m, d[m])}, p {FBS.p_text(d[m]['p'], resamples)}" for m in HEADLINE],
                                  f"2026 box {touched['first_box']} / label {touched['first_label']} / series "
                                  f"{touched['first_series']}; test box {touched['second_box']} / label "
                                  f"{touched['second_label']}; either box {touched['either_box']}"])
            print(_table(["difference (2026 − test)", *[HEADLINE_WORDS[m] for m in HEADLINE], "redraws touched"],
                         diff_rows))
            if g.key == "three":
                print()
                check_rows = []
                for key, words in (("six_diff", "six length bands"), ("reverse_diff", "reverse direction")):
                    if key not in r:
                        src = r["six" if key == "six_diff" else "reverse"]
                        check_rows.append([words, str(src), "", "", ""])
                        continue
                    d, touched = r[key]
                    check_rows.append([words, *[f"{dif_ci(m, d[m])}, p {FBS.p_text(d[m]['p'], resamples)}"
                                                for m in HEADLINE], str(touched)])
                print(_table(["check", *[HEADLINE_WORDS[m] for m in HEADLINE], "redraws touched"], check_rows))
                if "reverse_interval" in r:
                    iv, touched = r["reverse_interval"]
                    print(f"\nTest split reweighted to the 2026 mix: "
                          + "; ".join(f"{HEADLINE_WORDS[m]} {val_ci(m, iv[m][0].point, iv[m][0].lo, iv[m][0].hi)}"
                                      for m in HEADLINE)
                          + f" (redraws touched: {touched})")
            print(f"\n### Each label ({title})\n")
            label_rows = []
            k = len(g.labels)
            for i, word in enumerate(g.words):
                for kind in PER_LABEL:
                    name = f"{kind}:{i}"
                    cells = [f"{word}: {'F1' if kind == 'f1' else kind}"]
                    for p in (TEST, TRAIN):
                        iv = r["intervals"][p][0][name][0]
                        cells.append(val_ci(name, iv.point, iv.lo, iv.hi))
                    d1 = r["v1"][0][name]
                    cells.append(f"{dif_ci(name, d1)}, p {FBS.p_text(d1['p'], resamples)}")
                    if "v2" in r:
                        iv = r["v2_interval"][0][name][0]
                        d2 = r["v2"][0][name]
                        cells += [val_ci(name, iv.point, iv.lo, iv.hi),
                                  f"{dif_ci(name, d2)}, p {FBS.p_text(d2['p'], resamples)}"]
                    label_rows.append(cells)
            print(_table(["label: score", "test split", "2026 portion", "difference, as they are",
                          "2026 portion reweighted", "difference, same mix"], label_rows))
            said = []
            for p in (TEST, TRAIN):
                m = r["sides"][p].point["pred"]
                said.append(f"{PART_NAME[p]}: " + ", ".join(
                    f"{g.words[i]} gold {int(m[i].sum())} said {int(m[:, i].sum())}" for i in range(k)))
            print("\n" + "; ".join(said))

    if luna is not None:
        print("\n\n# GPT-6 Luna, run to run (three runs on the final-benchmark pilot)\n")
        runs = luna["runs"]
        print("Pilot statements: " + ", ".join(f"{PART_NAME[p]} {runs[0]['n'][p]} on {runs[0]['claims'][p]} claims"
                                               for p in (TEST, TRAIN))
              + "; missing per run: " + "; ".join(str(r["missing"]) for r in runs))
        for g in GRADINGS:
            rows = []
            for version in ("v1", "v2"):
                for p in (TEST, TRAIN):
                    label = PART_NAME[p] + (" (reweighted)" if version == "v2" and p == TRAIN else "")
                    for m in HEADLINE:
                        values = [r["scores"][g.key][version][p][m] for r in runs]
                        rows.append([version, label, HEADLINE_WORDS[m], ", ".join(val(m, v) for v in values),
                                     f"{100 * luna['sd'][(g.key, version, p, m)]:.2f} pp" if m == "accuracy"
                                     else f"{luna['sd'][(g.key, version, p, m)]:.4f}"])
            print(f"\n{g.key}-class grading\n" if g.key == "three" else "\ntwo-label grading\n")
            print(_table(["version", "part", "score", "runs 1 / 2 / 3", "SD"], rows))
            diff_rows = []
            for version in ("v1", "v2"):
                for m in HEADLINE:
                    sd_d = sd_of_difference(luna["sd"][(g.key, version, TRAIN, m)],
                                            luna["sd"][(g.key, version, TEST, m)])
                    diff_rows.append([version, HEADLINE_WORDS[m],
                                      f"{100 * sd_d:.2f} pp" if m == "accuracy" else f"{sd_d:.4f}"])
            print()
            print(_table(["version", "score", "SD of the difference (Section 4.4)"], diff_rows))

    print("\n\n# Section 4.4's rule for H6 (version 2, three-class version)\n")
    rows = []
    for res in results:
        det = res["detector"]
        r = res["three"]
        if "v2" not in r:
            rows.append([det.name, "version 2 not computable", "", "", "", ""])
            continue
        d = r["v2"][0]
        for m in HEADLINE:
            sd_d = None
            if det.key == "luna" and luna is not None:
                sd_d = sd_of_difference(luna["sd"][("three", "v2", TRAIN, m)], luna["sd"][("three", "v2", TEST, m)])
            rule = h6_rule(d[m], sd_d)
            rows.append([det.name, HEADLINE_WORDS[m], dif_ci(m, d[m]),
                         "yes" if rule["sign"] else "no", "yes" if rule["excludes_zero"] else "no",
                         "does not apply" if rule["beyond_sd"] is None else ("yes" if rule["beyond_sd"] else "no"),
                         "supported" if rule["supported"] else "not supported"])
    print(_table(["detector", "score", "difference [95% CI]", "above zero", "interval excludes zero",
                  "larger than the SD of the difference", "H6"], rows))


# ---------------------------------------------------------------------------------------
# the hand-written doc: every table row it holds, regenerated (--check-doc)
# ---------------------------------------------------------------------------------------
DOC: Final[Path] = final_md("Contamination Check")
DOC_SCORE: Final[dict[str, str]] = {"balanced_accuracy": "Balanced accuracy", "accuracy": "Accuracy",
                                    "macro_f1": "Macro F1"}
DOC_LABEL: Final[tuple[str, str, str]] = ("Supported", "Contradicted", "Not mentioned")
DOC_KIND: Final[dict[str, str]] = {"precision": "Precision", "recall": "Recall", "f1": "F1"}


def _doc_signed(x: float, places: int) -> str:
    """A signed number as the doc writes it: U+2212 for minus, and a difference that is zero up to rounding noise
    unsigned (two equal scores computed by different routes)."""
    if abs(x) < 5e-10:
        return f"{0:.{places}f}"
    return f"{x:+.{places}f}".replace("-", MINUS)


def _doc_value(name: str, x: float, *, ci: tuple[float, float] | None = None) -> str:
    if name == "accuracy":
        out = f"{100 * x:.1f}%"
        return out if ci is None else f"{out} [{100 * ci[0]:.1f}%, {100 * ci[1]:.1f}%]"
    return f"{x:.3f}" if ci is None else f"{x:.3f} [{ci[0]:.3f}, {ci[1]:.3f}]"


def _doc_diff(name: str, d: Mapping[str, float], *, ci: bool) -> str:
    scale, places = (100.0, 1) if name == "accuracy" else (1.0, 3)
    out = _doc_signed(scale * d["point"], places)
    if not ci:
        return out
    return (f"{out} [{_doc_signed(scale * d['lo'], places)}, {_doc_signed(scale * d['hi'], places)}], "
            f"p = {d['p']:.3f}")


def _doc_row(cells: Sequence[str]) -> str:
    return "| " + " | ".join(cells) + " |"


def doc_rows(results: Sequence[Mapping[str, Any]], luna: Mapping[str, Any] | None) -> list[str]:
    """Every table row of the hand-written doc that holds a number, in the doc's own format."""
    rows: list[str] = []
    for g_key in ("three", "two"):                                  # Tables 3-4 and 13-14
        for res in results:
            r = res[g_key]
            for j, m in enumerate(HEADLINE):
                first = res["detector"].name if j == 0 else ""
                t, tr = r["intervals"][TEST][0][m][0], r["intervals"][TRAIN][0][m][0]
                w = r["v2_interval"][0][m][0]
                for ci in (False, True):
                    rows.append(_doc_row([first, DOC_SCORE[m],
                                          *[_doc_value(m, iv.point, ci=(iv.lo, iv.hi) if ci else None)
                                            for iv in (t, tr)],
                                          _doc_diff(m, r["v1"][0][m], ci=ci),
                                          _doc_value(m, w.point, ci=(w.lo, w.hi) if ci else None),
                                          _doc_diff(m, r["v2"][0][m], ci=ci)]))
    for res in results:                                             # Tables 7-8: the reverse direction
        r = res["three"]
        for j, m in enumerate(HEADLINE):
            first = res["detector"].name if j == 0 else ""
            rv, tr = r["reverse_interval"][0][m][0], r["intervals"][TRAIN][0][m][0]
            for ci in (False, True):
                rows.append(_doc_row([first, DOC_SCORE[m],
                                      *[_doc_value(m, iv.point, ci=(iv.lo, iv.hi) if ci else None) for iv in (rv, tr)],
                                      _doc_diff(m, r["reverse_diff"][0][m], ci=ci)]))
    for res in results:                                             # Tables 10-12: each label
        r = res["three"]
        for i, lab in enumerate(DOC_LABEL):
            for j, kind in enumerate(PER_LABEL):
                n = f"{kind}:{i}"
                t, tr = r["intervals"][TEST][0][n][0], r["intervals"][TRAIN][0][n][0]
                w = r["v2_interval"][0][n][0]
                for ci in (False, True):
                    rows.append(_doc_row([lab if j == 0 else "", DOC_KIND[kind],
                                          *[_doc_value(n, iv.point, ci=(iv.lo, iv.hi) if ci else None)
                                            for iv in (t, tr)],
                                          _doc_diff(n, r["v1"][0][n], ci=ci),
                                          _doc_value(n, w.point, ci=(w.lo, w.hi) if ci else None),
                                          _doc_diff(n, r["v2"][0][n], ci=ci)]))
    for res in results:                                             # Table 9: verdicts given
        for j, p in enumerate((TEST, TRAIN)):
            m = res["three"]["sides"][p].point["pred"]
            rows.append(_doc_row([res["detector"].name if j == 0 else "",
                                  "Test split" if p == TEST else "2026 training portion",
                                  *[f"{int(m[:, i].sum())} / {int(m[i].sum())}" for i in range(3)]]))
    for res in results:                                             # the design effects
        cells = [res["detector"].name]
        for iv in (res["three"]["intervals"][TEST][0]["balanced_accuracy"],
                   res["three"]["intervals"][TRAIN][0]["balanced_accuracy"],
                   res["three"]["v2_interval"][0]["balanced_accuracy"]):
            cells.append(f"{iv[1]:.2f} ({iv[2]:.0f})")
        rows.append(_doc_row(cells))
    first = results[0]["three"]                                     # Table 2: the two parts
    nb = len(THREE.bands)
    for p, words in ((TEST, "Test split"), (TRAIN, "2026 training portion")):
        part = first["parts"][p]
        n = len(part.statements)
        by_label = [sum(1 for r in part.statements if r["gold_3class"] == lab) for lab in GOLD_3CLASS]
        by_band = cell_counts(part, THREE).reshape(len(GOLD_3CLASS), nb).sum(axis=0)
        rows.append(_doc_row([words, str(n), str(part.claims),
                              *[f"{k} ({100 * k / n:.1f}%)" for k in by_label],
                              *[f"{int(k)} ({100 * k / n:.1f}%)" for k in by_band]]))
    st = first["standardised"]                                      # Table 6: the cells
    ct, cs = cell_counts(first["parts"][TEST], THREE), cell_counts(first["parts"][TRAIN], THREE)
    kt, ks = cell_claims(first["parts"][TEST], THREE), cell_claims(first["parts"][TRAIN], THREE)
    for c in range(len(ct)):
        name = cell_name(c, THREE)
        rows.append(_doc_row([name[0].upper() + name[1:], f"{int(ct[c])} ({kt[c]})", f"{100 * ct[c] / ct.sum():.1f}%",
                              f"{int(cs[c])} ({ks[c]})", f"{100 * cs[c] / cs.sum():.1f}%", f"{st.cell_weight[c]:.3f}"]))
    if luna is not None:                                            # Tables 15-16: GPT-6 Luna, run to run
        for version, p, label in (("v1", TEST, "Test split"), ("v1", TRAIN, "2026 training portion"),
                                  ("v2", TRAIN, "2026 training portion, same mix")):
            for j, m in enumerate(HEADLINE):
                sd = luna["sd"][("three", version, p, m)]
                rows.append(_doc_row([label if j == 0 else "", DOC_SCORE[m],
                                      *[_doc_value(m, r["scores"]["three"][version][p][m]) for r in luna["runs"]],
                                      f"{100 * sd:.1f} points" if m == "accuracy" else f"{sd:.3f}"]))
        for g_key, words in (("three", "Three-class"), ("two", "Two-label")):
            for version, vw in (("v1", "as they are"), ("v2", "same label mix and lengths")):
                cells = [f"{words}, {vw}"]
                for m in HEADLINE:
                    sd = sd_of_difference(luna["sd"][(g_key, version, TRAIN, m)], luna["sd"][(g_key, version, TEST, m)])
                    cells.append(f"{100 * sd:.1f} points" if m == "accuracy" else f"{sd:.3f}")
                rows.append(_doc_row(cells))
    return rows


def _norm(line: str) -> str:
    return " ".join(line.split())


def check_doc(text: str, rows: Sequence[str]) -> list[str]:
    """The regenerated rows the doc does not hold verbatim (whitespace aside)."""
    have = {_norm(line) for line in text.splitlines()}
    return [r for r in rows if _norm(r) not in have]


def main(argv: Sequence[str] | None = None) -> int:
    configure_console()
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--resamples", type=int, default=BOOTSTRAP_RESAMPLES)
    ap.add_argument("--seed", type=int, default=SEED)
    ap.add_argument("--no-run-to-run", action="store_true", help="skip GPT-6 Luna's three pilot runs")
    ap.add_argument("--check-doc", type=Path, nargs="?", const=DOC, default=None,
                    help=f"check that every numeric table row of the hand-written doc (default {DOC}) is what this "
                         "computes, and print nothing else; exit 1 on any difference")
    args = ap.parse_args(argv)
    if args.check_doc is not None and (args.resamples != BOOTSTRAP_RESAMPLES or args.seed != SEED
                                       or args.no_run_to_run):
        raise SystemExit("--check-doc needs the paper's 10,000 redraws, seed 20260731 and the run-to-run figures")
    parts_by_version = {g.version: statements(g.version) for g in GRADINGS}
    counts = check_counts(parts_by_version["three_class"])
    if {p: [r["item_id"] for r in v] for p, v in parts_by_version["complete"].items()} != \
            {p: [r["item_id"] for r in v] for p, v in parts_by_version["three_class"].items()}:
        raise ContaminationCheckError("the two versions do not hold the same ClimateCheck statements")
    overlap = text_overlap(parts_by_version["three_class"])
    check_tables = args.resamples == BOOTSTRAP_RESAMPLES and args.seed == SEED
    results = [run_detector(det, parts_by_version, resamples=args.resamples, seed=args.seed,
                            check_tables=check_tables) for det in DETECTORS]
    luna = None
    if not args.no_run_to_run:
        luna_res = next(r for r in results if r["detector"].key == "luna")
        luna = luna_run_to_run(luna_res["three"]["parts"][TEST])
    if args.check_doc is not None:
        rows = doc_rows(results, luna)
        missing = check_doc(args.check_doc.read_text(encoding="utf-8"), rows)
        print(f"{args.check_doc}: {len(rows) - len(missing)} of {len(rows)} numeric table rows match this computation")
        for row in missing:
            print(f"  not in the doc: {row}")
        return 1 if missing else 0
    report(results, counts, overlap, luna, resamples=args.resamples, seed=args.seed)
    if not check_tables:
        print("\n(T1 check skipped: T1 is at 10,000 redraws and seed 20260731.)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
