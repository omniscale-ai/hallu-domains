"""CovidQA against the weighted rest of TRIVIA+ (the final reports' T2): the intervals and p-values T2 does not
print, from T2's own redraws. Built for the paper's Section 5.6 context file.

T2 (``src.report_final.t2_covidqa``) prints each side's balanced accuracy with its 95% interval and the gap in
balanced accuracy and macro-F1 with theirs; each side's macro-F1, accuracy and every label's scores it prints as
points only, and it prints no p-value. This module:

1. rebuilds T2 from a run's two predictions files as ``src.report`` does: ``join_predictions`` on the complete
   version's two item files (scientific first, in each predictions file's row order), then
   ``src.report_final._t2_compute`` (10,000 redraws, seed 20260731);
2. checks that the rebuilt T2 equals the committed ``T2.md`` of both versions byte for byte (the report appends only
   its notes, ``>`` lines, after it), so the rows and the redraws are the report's own;
3. repeats T2's redraw loop with the same seed and the same draws (CovidQA's documents first, then TRIVIA+'s; the
   weights recomputed in every redraw; a redraw that leaves a CovidQA group with no TRIVIA+ statement skipped) and
   scores more on each redraw: accuracy, and each label's precision, recall, F1, label rate (said / gold) and share of
   the answers. Its balanced accuracy and macro-F1 must equal T2's redraws exactly, or it stops;
4. prints, for both versions: each side's balanced accuracy, macro-F1 and accuracy with 95% intervals, and CovidQA
   minus the weighted TRIVIA+ for each with its interval and two-sided bootstrap p-value
   (``src.post_stratified_bootstrap.p_two_sided``: twice the smaller share of redrawn gaps on either side of 0); each
   label's scores and their differences the same way; by length, each side's balanced accuracy and macro-F1 with
   intervals and each gap's p-value.

Every interval is T2's: a percentile interval over the redraws that were not skipped (``_t2_interval``). It is not the
post-stratified bootstrap of the final reports' other tables (T2 keeps its own weighting to CovidQA's label and length
mix and redraws documents).

``--post-stratified`` prints the intervals Section 5.6 reports, and only prints them. The same redraws (checked against
T2's), each side reweighted in every redraw to its real label-and-length counts: CovidQA in the post-stratified
bootstrap's own boxes (``SB.make_boxes``: gold label x length band, a box under 10 documents merged into the next band),
the rest of TRIVIA+ to CovidQA's real counts in T2's cells (so the point estimates stay T2's, checked); an empty box or
cell joins its neighbour for that redraw (``SB._weights``), so no redraw is skipped for a missing cell. One rule goes
beyond the post-stratified bootstrap: a gold label one side lacks in a redraw is left out of both sides' scores in it,
so the two are always scored on the same labels (without it, a length holding one contradicted CovidQA statement
compares, in the third of the redraws that miss its document, CovidQA's supported statements with the rest of
TRIVIA+'s supported and contradicted ones). It prints the full tables post-stratified (with each side's design effect
from single-statement redraws), then every
difference's T2 and post-stratified interval and p side by side, flagging any that moved across zero.

Writes nothing: it prints. Reads the committed item files, predictions and T2 tables only; makes no API call.

    python -m analysis.covidqa_t2_intervals \\
        --predictions results/predictions/predictions_20261014T040709Z_condAN_effort_high.jsonl \\
        --predictions results/predictions/predictions_20261014T042818Z_condAN_effort_high.jsonl \\
        --tables-dir results/full_benchmarks_run/raw_llm/tables_effort_high_lenient2_final_four_sonnet55_run1
"""

from __future__ import annotations

import argparse
import math
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Final, Mapping, Sequence

import numpy as np

from analysis.final_benchmark_stats import p_text
from src import final_benchmark as FB
from src import post_stratified_bootstrap as SB
from src import report_final as RF
from src.paths import FINAL_BENCHMARK_ITEMS
from src.report import join_predictions, run_id_from_predictions
from src.schema import GOLD_3CLASS
from src.weighted_scores import confusion_of, draw, scores

__all__ = ["CovidqaT2Error", "Extra", "check_t2", "coverage", "extra_redraws", "load_rows", "post_stratified_redraws",
           "render", "render_post_stratified", "score_names", "score_vector"]

NAN: Final[float] = float("nan")
#: Each version's matrix labels, in the order of its rows and columns (T2's own: ``t2_covidqa``'s ``labels``).
LABELS: Final[dict[str, list[str]]] = {"three_class": list(GOLD_3CLASS), "complete": ["0", "1"]}
#: The per-label scores, in the order ``score_vector`` stores them after balanced accuracy, macro-F1 and accuracy.
PER_LABEL: Final[tuple[str, ...]] = ("precision", "recall", "f1", "rate", "share")
#: How each score is written: 0-1 with three decimals, a percentage (differences in points), or a ratio.
_PERCENT: Final[frozenset[str]] = frozenset({"accuracy", "share"})
_RATIO: Final[frozenset[str]] = frozenset({"rate"})
_WORDS: Final[dict[str, str]] = {"balanced_accuracy": "Balanced accuracy", "macro_f1": "Macro-F1",
                                 "accuracy": "Accuracy", "precision": "precision", "recall": "recall", "f1": "F1",
                                 "rate": "label rate (said / gold)", "share": "share of the answers"}


class CovidqaT2Error(RuntimeError):
    """The predictions do not rebuild the committed T2, or the redraws are not T2's own."""


def score_names(version: str) -> list[str]:
    """The scores ``score_vector`` returns for a version, in order."""
    names = ["balanced_accuracy", "macro_f1", "accuracy"]
    for lab in LABELS[version]:
        names += [f"{lab}:{k}" for k in PER_LABEL]
    return names


def score_vector(m3: np.ndarray, version: str) -> np.ndarray:
    """Every score of one side from its (weighted) 3x3 over ``GOLD_3CLASS``, graded as ``version`` grades it (the
    complete version on T2's own 2x2, ``_two_class``): balanced accuracy and macro-F1 through the functions T2's
    redraws use, accuracy as T2's ``_t2_metrics`` computes it, and per label precision / recall / F1 through
    ``src.weighted_scores.scores`` (NaN with nothing in a denominator), the label rate (said / gold) and the label's
    share of the answers. No score depends on the weights' scale."""
    m = m3 if version == "three_class" else RF._two_class(m3)
    total = float(m.sum())
    sc = scores(m, LABELS[version])
    out = [RF._balanced_accuracy(m), RF._macro_f1(m), float(np.trace(m)) / total if total else NAN]
    for i, lab in enumerate(LABELS[version]):
        gold, said = float(m[i].sum()), float(m[:, i].sum())
        out += [sc[f"{lab}:precision"], sc[f"{lab}:recall"], sc[f"{lab}:f1"],
                said / gold if gold else NAN, said / total if total else NAN]
    return np.asarray(out, dtype=float)


def load_rows(predictions: Sequence[Path], items: Sequence[Path] | None = None) -> list[dict[str, Any]]:
    """A run's joined rows as ``src.report`` joins them for the final benchmark: each predictions file onto its item
    file (the complete version's scientific file, then its general file), in the predictions file's row order, every
    TRIVIA+ / CovidQA row carrying its document (the post-stratified bootstrap's grouping)."""
    items = list(items) if items is not None else [FINAL_BENCHMARK_ITEMS[arm] for arm in FB.ARMS]
    if len(predictions) != len(items):
        raise CovidqaT2Error(f"{len(predictions)} predictions file(s) for {len(items)} item file(s): give the "
                             "scientific half's file, then the general half's")
    rows: list[dict[str, Any]] = []
    seen: set[str] = set()
    for one_items, one_predictions in zip(items, predictions):
        for row in join_predictions(Path(one_items), Path(one_predictions)):
            if row["item_id"] in seen:
                raise CovidqaT2Error(f"{row['item_id']} appears in two predictions files")
            seen.add(row["item_id"])
            rows.append(row)
    return SB.attach_documents(rows)


def _only_notes(rest: str) -> bool:
    """What the report may append after T2's own text: nothing, or its notes (``>`` lines and blank lines)."""
    return all(not line.strip() or line.startswith(">") for line in rest.splitlines())


def check_t2(res: RF._T2Result, tables_dir: Path) -> list[Path]:
    """Stop unless T2 rebuilt from ``res`` is, byte for byte, the start of the committed ``T2.md`` of both versions
    and the rest is only the report's notes: then these are the rows and the redraws behind those tables."""
    checked = []
    for version in RF._T2_ORDER:
        path = Path(tables_dir) / RF.SET_DIRS[version] / "T2.md"
        if not path.exists():
            raise CovidqaT2Error(f"{path}: no T2 to check against")
        disk, mine = path.read_text(encoding="utf-8"), RF.t2_covidqa(res, version)
        if not disk.startswith(mine) or not _only_notes(disk[len(mine):]):
            raise CovidqaT2Error(f"{path}: the T2 rebuilt from these predictions differs from the committed one, so "
                                 "these are not the rows or the redraws behind it")
        checked.append(path)
    return checked


@dataclass
class Extra:
    """Every score of both sides, at the point and in every redraw, for each length T2 computes."""

    res: RF._T2Result
    #: key -> version -> (side, score) at the point
    points: dict[str, dict[str, np.ndarray]]
    #: key -> version -> (redraw, side, score); NaN where T2 skipped the redraw
    draws: dict[str, dict[str, np.ndarray]]
    #: version -> (redraw, side): balanced accuracy over all lengths with single statements redrawn (the design effect)
    item_ba: dict[str, np.ndarray] = field(default_factory=dict)
    #: post-stratified only: key -> per gold label, how many redraws the added rule left it out of (one side lacked it)
    rule_drops: dict[str, np.ndarray] = field(default_factory=dict)


def extra_redraws(res: RF._T2Result) -> Extra:
    """T2's redraw loop again, same seed, same draws, same skips, scoring every score of ``score_vector`` on both
    sides of every length T2 computes. Stops unless its balanced accuracy and macro-F1 equal T2's own redraws (and
    points) exactly."""
    keys = list(res.draws)
    points: dict[str, dict[str, np.ndarray]] = {}
    for k in keys:
        got = res.points[k][2]
        points[k] = {version: np.stack([score_vector(got[s], version) for s in (0, 1)]) for version in LABELS}
    out = {k: {version: np.full((res.resamples, 2, len(score_names(version))), NAN) for version in LABELS}
           for k in keys}
    rng = np.random.default_rng(res.seed)
    for i in range(res.resamples):
        m_cc = draw(rng, len(res.cc.groups))      # CovidQA first, then TRIVIA+: _t2_compute's order, nothing else
        m_tp = draw(rng, len(res.tp.groups))
        x_cc, x_tp = res.cc.cells(m_cc), res.tp.cells(m_tp)
        for k in keys:
            cells = res.analyses[k]
            got = RF._t2_pair(x_cc[cells], x_tp[cells], len(cells) // RF._NC)
            if got is None:
                continue
            for version in LABELS:
                for s in (0, 1):
                    out[k][version][i, s] = score_vector(got[s], version)
    for k in keys:
        for v, version in enumerate(RF._T2_ORDER):
            if not np.array_equal(out[k][version][:, :, :2], res.draws[k][:, v], equal_nan=True):
                raise CovidqaT2Error(f"{k}, {version}: the redraws' balanced accuracy and macro-F1 are not T2's own")
            got = res.points[k][2]
            ref = RF._t2_draw_row(got)[v]
            if not np.array_equal(points[k][version][:, :2], ref):
                raise CovidqaT2Error(f"{k}, {version}: the point balanced accuracy and macro-F1 are not T2's own")
    return Extra(res=res, points=points, draws=out,
                 item_ba={version: res.item_draws[:, v] for v, version in enumerate(RF._T2_ORDER)})


# ---------------------------------------------------------------------------------------
# the post-stratified check: T2's own redraws, each side held at its real mix
# ---------------------------------------------------------------------------------------
@dataclass
class _PSKey:
    """One length's post-stratification. CovidQA: its answered statements there, in the post-stratified bootstrap's own
    boxes (gold label x length band, a box under ``SB.MIN_GROUPS`` documents merged into the next band). The rest of
    TRIVIA+: one box per label-and-length cell CovidQA holds there, its target CovidQA's real count in that cell (T2's
    design weights, held fixed), each label's cells a series in length order so an empty cell joins its neighbour as
    the post-stratified bootstrap's boxes do."""

    cells: list[int]                 # the length's cells (gold-major), as T2's ``analyses``
    n_bands: int
    cc_boxes: SB.Boxes
    cc_counts: np.ndarray            # (CovidQA groups, cc boxes * 3): answered statements per group, box and answer
    cc_items: np.ndarray             # (CovidQA answered statements, cc boxes * 3): the same, one row per statement
    tp_used: np.ndarray              # positions within ``cells`` that CovidQA holds
    tp_boxes: SB.Boxes               # one box per used cell; ``of_row`` unused (no rows: T2's cells carry them)


def _ps_key(res: RF._T2Result, key: str) -> _PSKey:
    cells = res.analyses[key]
    nb = len(cells) // RF._NC
    inside = set(cells)
    idx = np.asarray([i for i, c in enumerate(res.cc.cell_of_row) if int(c) in inside], dtype=np.int64)
    rows = [res.cc.rows[i] for i in idx]
    gold = np.asarray([GOLD_3CLASS.index(r["gold_3class"]) for r in rows], dtype=np.int64)
    pred = np.asarray([GOLD_3CLASS.index(r["pred_3class"]) for r in rows], dtype=np.int64)
    cc_boxes = SB.make_boxes(gold, RF._NC, rows, [SB.group_key(r) for r in rows])
    group_of = np.empty(len(res.cc.rows), dtype=np.int64)
    for g, members in enumerate(res.cc.groups):
        group_of[members] = g
    cc_counts = np.zeros((len(res.cc.groups), cc_boxes.n * RF._NC))
    np.add.at(cc_counts, (group_of[idx], cc_boxes.of_row * RF._NC + pred), 1.0)
    cc_items = np.zeros((len(res.cc.rows), cc_boxes.n * RF._NC))
    cc_items[idx, cc_boxes.of_row * RF._NC + pred] = 1.0
    target = res.points[key][0].sum(axis=1)          # CovidQA's real (answered) count per cell of this length
    used = np.flatnonzero(target > 0)
    label = (used // nb).astype(np.int64)
    onehot = np.zeros((len(used), RF._NC))
    onehot[np.arange(len(used)), label] = 1.0
    series = tuple(np.flatnonzero(label == lab) for lab in range(RF._NC) if (label == lab).any())
    tp_boxes = SB.Boxes(of_row=np.zeros(0, dtype=np.int64), label=label, target=target[used].astype(float),
                        series=series, onehot=onehot)
    return _PSKey(cells=cells, n_bands=nb, cc_boxes=cc_boxes, cc_counts=cc_counts, cc_items=cc_items, tp_used=used,
                  tp_boxes=tp_boxes)


def _ps_pair(ps: _PSKey, m_cc: np.ndarray, x_tp_all: np.ndarray, *, by_statement: bool = False,
             report: bool = False, label_rule: bool = True) -> tuple[np.ndarray, ...] | None:
    """One redraw's post-stratified 3x3 matrices (CovidQA, the rest of TRIVIA+), or ``None`` when either side has no
    statement in this length: CovidQA reweighted to its own real box counts, the rest of TRIVIA+ to CovidQA's real cell
    counts, an empty box or cell joining its neighbour for this redraw (``SB._weights``, the post-stratified
    bootstrap's rule).

    The added rule: a gold label that one side lacks in this redraw is left out of both sides'
    matrices, so the two are always scored on the same labels. Without it, a length holding one contradicted CovidQA
    statement compares, in every redraw that misses its document, CovidQA's supported statements alone with the rest of
    TRIVIA+'s supported and contradicted ones (the fixed target keeps both). ``by_statement``: ``m_cc`` counts CovidQA's
    answered statements, not its documents (the design effect's statement redraws; ``x_tp_all`` is then
    ``res.tp.cells(m, by_statement=True)``). ``report``: also return which labels the rule left out (a mask).
    ``label_rule=False`` drops the rule (``--without-label-rule``: only to show what it prevents; never reported)."""
    x_cc = (m_cc @ (ps.cc_items if by_statement else ps.cc_counts)).reshape(ps.cc_boxes.n, RF._NC)
    n_cc = x_cc.sum(axis=1)
    x_tp = x_tp_all[ps.cells]
    n_tp = x_tp.sum(axis=1)[ps.tp_used]
    if not n_cc.any() or not n_tp.any():
        return None
    w_cc = SB._weights(ps.cc_boxes, n_cc[None, :])[0]
    m_c = np.zeros((RF._NC, RF._NC))
    np.add.at(m_c, ps.cc_boxes.label, x_cc * w_cc[:, None])
    w = np.zeros(len(ps.cells))
    w[ps.tp_used] = SB._weights(ps.tp_boxes, n_tp[None, :])[0]
    m_t = confusion_of(x_tp, ps.n_bands, w)
    held_c, held_t = m_c.sum(axis=1) > 0, m_t.sum(axis=1) > 0
    both = held_c & held_t                                     # the labels both sides hold in this redraw
    if not label_rule:
        both = np.ones(RF._NC, dtype=bool)
    if not both.any():
        return None
    pair = (m_c * both[:, None], m_t * both[:, None])
    return (*pair, (held_c ^ held_t) & label_rule) if report else pair


def post_stratified_redraws(res: RF._T2Result, plain: Extra, *, label_rule: bool = True) -> Extra:
    """The post-stratified version of every score, on T2's own redraws (same seed, same document draws, CovidQA's
    first): each side's statements reweighted in every redraw so its label-and-length counts are the real ones,
    CovidQA's by the post-stratified bootstrap's own boxes and the rest of TRIVIA+'s by CovidQA's real counts in T2's
    cells. No redraw is skipped
    for a missing cell (an empty one joins its neighbour); only a length with no statement on a side gives NaN there.
    At the point it gives T2's own scores (``plain.points``), and it stops unless its draws are T2's: the plain pair is
    recomputed on every redraw and must equal T2's balanced accuracy and macro-F1."""
    keys = list(res.draws)
    pss = {k: _ps_key(res, k) for k in keys}
    ones_cc, ones_tp = np.ones(len(res.cc.groups)), np.ones(len(res.tp.groups))
    points: dict[str, dict[str, np.ndarray]] = {}
    for k in keys:
        got = _ps_pair(pss[k], ones_cc, res.tp.cells(ones_tp), label_rule=label_rule)
        points[k] = {version: np.stack([score_vector(got[s], version) for s in (0, 1)]) for version in LABELS}
        for version in LABELS:
            if not np.allclose(points[k][version], plain.points[k][version], rtol=0, atol=1e-12, equal_nan=True):
                raise CovidqaT2Error(f"{k}, {version}: the post-stratified point is not T2's own")
    out = {k: {version: np.full((res.resamples, 2, len(score_names(version))), NAN) for version in LABELS}
           for k in keys}
    check = np.full((res.resamples, len(RF._T2_ORDER), 2, len(RF._T2_KEYS)), NAN)
    drops = {k: np.zeros(RF._NC, dtype=np.int64) for k in keys}
    rng = np.random.default_rng(res.seed)
    for i in range(res.resamples):
        m_cc = draw(rng, len(res.cc.groups))      # _t2_compute's draws, in its order
        m_tp = draw(rng, len(res.tp.groups))
        x_tp_all = res.tp.cells(m_tp)
        plain_pair = RF._t2_pair(res.cc.cells(m_cc)[res.analyses["all"]], x_tp_all[res.analyses["all"]],
                                 len(res.analyses["all"]) // RF._NC)
        if plain_pair is not None:
            check[i] = RF._t2_draw_row(plain_pair)
        for k in keys:
            got = _ps_pair(pss[k], m_cc, x_tp_all, report=True, label_rule=label_rule)
            if got is None:
                continue
            drops[k] += got[2].astype(np.int64)
            for version in LABELS:
                for s in (0, 1):
                    out[k][version][i, s] = score_vector(got[s], version)
    if not np.array_equal(check, res.draws["all"], equal_nan=True):
        raise CovidqaT2Error("the post-stratified loop did not redraw T2's own documents")
    # the design effect's denominator: single statements redrawn, as T2's own (same seed, CovidQA's first), the same
    # boxes and rules
    item_ba = {version: np.full((res.resamples, 2), NAN) for version in LABELS}
    rng = np.random.default_rng(res.seed)
    for i in range(res.resamples):
        m_cc = draw(rng, len(res.cc.rows))
        m_tp = draw(rng, len(res.tp.rows))
        got = _ps_pair(pss["all"], m_cc, res.tp.cells(m_tp, by_statement=True), by_statement=True,
                       label_rule=label_rule)
        if got is None:
            continue
        for version in LABELS:
            for s in (0, 1):
                m = got[s] if version == "three_class" else RF._two_class(got[s])
                item_ba[version][i, s] = RF._balanced_accuracy(m)
    return Extra(res=res, points=points, draws=out, item_ba=item_ba, rule_drops=drops)


def _zero_inside(values: np.ndarray) -> bool | None:
    lo, hi = RF._t2_interval(values)
    return None if not (math.isfinite(lo) and math.isfinite(hi)) else bool(lo <= 0 <= hi)


def render_post_stratified(plain: Extra, ps: Extra) -> str:
    """The check's printout: per version, every score of both sides with its post-stratified interval, and every
    difference with T2's (plain) interval and p beside the post-stratified ones, flagging any whose interval moved
    across zero."""
    res = plain.res
    parts = ["# CovidQA against the weighted rest of TRIVIA+: the post-stratified intervals beside T2's", "",
             f"Redraws: {res.resamples:,}, seed {res.seed}, the same document draws as T2 (checked). Post-stratified: in "
             "every redraw CovidQA is reweighted to its own real counts in the post-stratified boxes (gold label x length band, a "
             f"box under {SB.MIN_GROUPS} documents merged into the next band), and the rest of TRIVIA+ to CovidQA's real "
             "counts in T2's label-and-length cells; an empty box or cell joins its neighbour for that redraw; a gold "
             "label one side lacks in a redraw is left out of both sides' scores in it. The point estimates are T2's "
             "own (checked).", "", coverage(res), ""]
    flips: list[str] = []
    for version in RF._T2_ORDER:
        names = score_names(version)
        idx = {n: j for j, n in enumerate(names)}
        parts += [f"## {RF.VERSION_NAMES[version].capitalize()}", ""]
        pt, dr, pl = ps.points["all"][version], ps.draws["all"][version], plain.draws["all"][version]
        rows = []
        for name in ("balanced_accuracy", "macro_f1", "accuracy"):
            j, kind = idx[name], _kind(name)
            rows.append([_WORDS[name], _with_ci(pt[0, j], dr[:, 0, j], kind), _with_ci(pt[1, j], dr[:, 1, j], kind),
                         _with_ci(pt[0, j] - pt[1, j], dr[:, 0, j] - dr[:, 1, j], kind, signed=True),
                         _p(dr[:, 0, j] - dr[:, 1, j])])
        parts += ["### Post-stratified: both sides and the difference", "",
                  _table(["score", "CovidQA [95% CI]", "TRIVIA+, weighted [95% CI]", "CovidQA minus TRIVIA+ [95% CI]",
                          "p"], rows), ""]
        diff_rows = []
        wanted = [("all", n) for n in ("balanced_accuracy", "macro_f1", "accuracy")]
        wanted += [("all", f"{lab}:{s}") for lab in _shown_labels(plain, version) for s in PER_LABEL]
        if version == "three_class":
            wanted.append(("all", "not_mentioned:share"))
        wanted += [(k, n) for n in ("balanced_accuracy", "macro_f1") for k in _lengths(plain) if k != "all"]
        for k, name in wanted:
            j, kind = idx[name], _kind(name)
            p_k = plain.points[k][version]
            g_pl = plain.draws[k][version][:, 0, j] - plain.draws[k][version][:, 1, j]
            g_ps = ps.draws[k][version][:, 0, j] - ps.draws[k][version][:, 1, j]
            d = p_k[0, j] - p_k[1, j]
            z_pl, z_ps = _zero_inside(g_pl), _zero_inside(g_ps)
            moved = z_pl is not None and z_ps is not None and z_pl != z_ps
            label = name.split(":")
            what = (_WORDS[name] if len(label) == 1 else f"{_label_name(version, label[0])} {_WORDS[label[1]]}")
            where = "" if k == "all" else f", {RF._t2_length_name(k).strip('*')}"
            diff_rows.append([what + where, _num(d, kind, signed=True), _ci_only(g_pl, kind), _p(g_pl),
                              _ci_only(g_ps, kind), _p(g_ps), f"{int(np.isfinite(g_ps).sum()):,}",
                              "MOVED ACROSS ZERO" if moved else ""])
            if moved:
                flips.append(f"{RF.VERSION_NAMES[version]}: {what + where} (zero inside: T2 {z_pl}, "
                             f"post-stratified {z_ps})")
        j = idx["accuracy"]
        ends = [RF._t2_interval(x.draws["all"][version][:, 0, j] - x.draws["all"][version][:, 1, j]) for x in (plain, ps)]
        parts += ["### Every difference: T2's interval beside the post-stratified one", "",
                  _table(["difference", "point", "T2 [95% CI]", "T2 p", "post-stratified [95% CI]",
                          "post-stratified p", "redraws used", ""], diff_rows), "",
                  "Accuracy difference's interval ends, to a thousandth of a point: T2 "
                  + ", post-stratified ".join(f"[{100 * lo:+.3f}, {100 * hi:+.3f}]" for lo, hi in ends) + ".", ""]
    parts += ["## Intervals that moved across zero", "", *(f"- {f}" for f in flips or ["none"]), ""]
    return "\n".join(parts) + "\n"


# ---------------------------------------------------------------------------------------
# printing
# ---------------------------------------------------------------------------------------
def _kind(name: str) -> str:
    base = name.split(":")[-1]
    return "percent" if base in _PERCENT else "ratio" if base in _RATIO else "unit"


def _num(x: float, kind: str, signed: bool = False) -> str:
    if not math.isfinite(x):
        return "—"
    if kind == "percent":
        return f"{100 * x:+.1f} pp" if signed else f"{100 * x:.1f}%"
    spec = ".2f" if kind == "ratio" else ".3f"
    return format(x, ("+" if signed else "") + spec)


def _with_ci(point: float, values: np.ndarray, kind: str, signed: bool = False) -> str:
    lo, hi = RF._t2_interval(values)
    if not math.isfinite(point):
        return "—"
    if not (math.isfinite(lo) and math.isfinite(hi)):
        return _num(point, kind, signed)
    if kind == "percent":
        if signed:
            return f"{100 * point:+.1f} pp [{100 * lo:+.1f}, {100 * hi:+.1f}]"
        return f"{100 * point:.1f}% [{100 * lo:.1f}, {100 * hi:.1f}]"
    return f"{_num(point, kind, signed)} [{_num(lo, kind, signed)}, {_num(hi, kind, signed)}]"


def _ci_only(values: np.ndarray, kind: str) -> str:
    """A difference's 95% interval alone, signed, on its score's scale (percentage points for a percentage)."""
    lo, hi = RF._t2_interval(values)
    if not (math.isfinite(lo) and math.isfinite(hi)):
        return "—"
    if kind == "percent":
        return f"[{100 * lo:+.1f}, {100 * hi:+.1f}] pp"
    return f"[{_num(lo, kind, signed=True)}, {_num(hi, kind, signed=True)}]"


def _p(values: np.ndarray) -> str:
    finite = int(np.isfinite(values).sum())
    return p_text(SB.p_two_sided(values), resamples=finite) if finite else "—"


def _table(headers: Sequence[str], body: Sequence[Sequence[str]]) -> str:
    lines = ["| " + " | ".join(headers) + " |", "|" + "---|" * len(headers)]
    return "\n".join([*lines, *("| " + " | ".join(row) + " |" for row in body)])


def _label_name(version: str, lab: str) -> str:
    return RF.GRADINGS[RF._T2_SCOPE[version]][1][lab]


def _shown_labels(extra: Extra, version: str) -> list[str]:
    """The labels with gold statements on CovidQA's side at the point (T2's per-label table: no row for a label
    neither side has)."""
    m_cc3 = extra.res.points["all"][2][0]
    m = m_cc3 if version == "three_class" else RF._two_class(m_cc3)
    return [lab for i, lab in enumerate(LABELS[version]) if m[i].sum()]


def _lengths(extra: Extra) -> list[str]:
    order = [f"step:{s}" for s in RF.STEPS] + [f"group:{k}" for k, *_ in RF.PAPER_GROUPS] + ["all"]
    return [k for k in order if k in extra.draws]


def coverage(res: RF._T2Result) -> str:
    """CovidQA's statements and documents behind the comparison: all of them, the answered ones, the contradicted
    ones (the rarer label every score's interval rests on) and the missing answers, with the documents left with no
    answer at all."""
    docs = lambda rows: len({SB.group_key(r) for r in rows})            # noqa: E731
    contradicted = [r for r in res.cc.rows if r["gold_3class"] == "contradicted"]
    contra_docs = {SB.group_key(r) for r in contradicted}
    supported_docs = {SB.group_key(r) for r in res.cc.rows if r["gold_3class"] == "supported"}
    mixed = contra_docs & supported_docs          # documents a label-by-label draw would split
    in_mixed = sum(1 for r in contradicted if SB.group_key(r) in mixed)
    missing = [r for r in res.cc.statements if r.get("pred_3class") not in GOLD_3CLASS]
    answered_docs = {SB.group_key(r) for r in res.cc.rows}
    lost = {SB.group_key(r) for r in missing} - answered_docs
    kinds = ", ".join(f"{k} {n}" for k, n in sorted(
        {k: sum(1 for r in missing if (r.get("parse_status") or "absent") == k)
         for k in {(r.get("parse_status") or "absent") for r in missing}}.items()))
    # per length step: the missing answers against all the step's CovidQA statements (Section 4.4's 5% void rule)
    by_step = ", ".join(
        f"{step} {sum(1 for r in missing if r['strata']['arm_step'] == step):,} of "
        f"{sum(1 for r in res.cc.statements if r['strata']['arm_step'] == step):,}"
        for step in RF.STEPS if any(r["strata"]["arm_step"] == step for r in missing))
    return (f"CovidQA: {len(res.cc.statements):,} statements on {docs(res.cc.statements):,} documents; "
            f"{len(res.cc.rows):,} answered on {len(answered_docs):,} documents, {len(contradicted):,} of them "
            f"contradicted on {docs(contradicted):,} documents ({len(mixed):,} of these documents also hold supported "
            f"statements, with {in_mixed:,} of the {len(contradicted):,} contradicted ones); {len(missing):,} missing "
            f"({kinds or 'none'}), "
            f"leaving {len(lost):,} document(s) with no answered statement"
            + (f"; missing answers by length step: {by_step}" if by_step else "") + ". TRIVIA+ (the general arm): "
            f"{len(res.tp.statements):,} statements, {len(res.tp.rows):,} answered on {len(res.tp.groups):,} documents "
            "(the weighted side uses those in CovidQA's label-and-length groups).")


def render(extra: Extra, *, run_ids: Sequence[str | None] = (), checked: Sequence[Path] = (),
           method: str = "t2") -> str:
    """The printout: per version, the headline scores, each label and each length, every score with its interval and
    every difference with its interval and p-value. ``method``: ``"t2"`` (T2's own redraws, as T2 weights them) or
    ``"post_stratified"`` (the same redraws post-stratified, ``post_stratified_redraws``)."""
    res = extra.res
    used_all = int(np.isfinite(extra.draws["all"]["three_class"][:, 0, 0]).sum())
    if method == "t2":
        title = "intervals and p-values from T2's own redraws"
        how = ("CovidQA's documents drawn first, then TRIVIA+'s; the weights recomputed in every redraw; a redraw that "
               "leaves a CovidQA group with no TRIVIA+ statement is skipped (all lengths: "
               f"{res.skipped['all']:,} skipped, {used_all:,} used).")
    elif method == "post_stratified":
        title = "post-stratified intervals and p-values, on T2's own redraws"
        how = ("the same document draws as T2 (checked); in every redraw CovidQA is reweighted to its own real counts in "
               f"the post-stratified boxes (gold label x length band, a box under {SB.MIN_GROUPS} documents merged into the next "
               "band) and the rest of TRIVIA+ to CovidQA's real counts in T2's label-and-length cells; an empty box or "
               "cell joins its neighbour for that redraw; a gold label one side lacks in a redraw is left out of both "
               f"sides' scores in it (all lengths: {used_all:,} redraws used).")
    else:
        raise ValueError(f"unknown method {method!r}")
    parts = [f"# CovidQA against the weighted rest of TRIVIA+: {title}", "",
             f"Run(s): {', '.join(str(r) for r in run_ids) or 'not named'}.",
             *(f"T2 rebuilt from these rows equals `{p.as_posix()}` (its report notes aside)." for p in checked),
             f"Redraws: {res.resamples:,}, seed {res.seed}; {how}",
             "Intervals: 2.5th to 97.5th percentile of the redraws used. p: two-sided, twice the smaller share of the "
             "redrawn differences on either side of 0.", "", coverage(res), ""]
    if method == "post_stratified":
        boxes = _ps_key(res, "all").cc_boxes
        per_label = "; ".join(
            f"{_label_name('three_class', GOLD_3CLASS[lab])} "
            + ", ".join(f"{int(t):,}" for t in boxes.target[boxes.label == lab])
            for lab in range(RF._NC) if (boxes.label == lab).any())
        parts += [f"CovidQA's boxes over all lengths, shortest band first (statements in each): {per_label}.", ""]
    for v, version in enumerate(RF._T2_ORDER):
        names = score_names(version)
        idx = {n: j for j, n in enumerate(names)}
        pt, dr = extra.points["all"][version], extra.draws["all"][version]
        parts += [f"## {RF.VERSION_NAMES[version].capitalize()}", ""]
        if version in extra.item_ba:
            deff = [RF._t2_deff(dr[:, s, 0], extra.item_ba[version][:, s]) for s in (0, 1)]
            parts += ["Design effect (balanced accuracy, document redraws over single-statement redraws): CovidQA "
                      f"{deff[0]:.2f}, TRIVIA+ weighted {deff[1]:.2f}.", ""]
        # headline scores, without and with intervals
        plain, ci = [], []
        for name in ("balanced_accuracy", "macro_f1", "accuracy"):
            j, kind = idx[name], _kind(name)
            gap = dr[:, 0, j] - dr[:, 1, j]
            plain.append([_WORDS[name], _num(pt[0, j], kind), _num(pt[1, j], kind),
                          _num(pt[0, j] - pt[1, j], kind, signed=True)])
            ci.append([_WORDS[name], _with_ci(pt[0, j], dr[:, 0, j], kind), _with_ci(pt[1, j], dr[:, 1, j], kind),
                       _with_ci(pt[0, j] - pt[1, j], gap, kind, signed=True), _p(gap)])
        parts += ["### Headline scores", "",
                  _table(["score", "CovidQA", "TRIVIA+, weighted", "CovidQA minus TRIVIA+"], plain), "",
                  _table(["score", "CovidQA [95% CI]", "TRIVIA+, weighted [95% CI]",
                          "CovidQA minus TRIVIA+ [95% CI]", "p"], ci), ""]
        # each label
        plain, ci = [], []
        for lab in _shown_labels(extra, version):
            for k in PER_LABEL:
                name = f"{lab}:{k}"
                j, kind = idx[name], _kind(name)
                gap = dr[:, 0, j] - dr[:, 1, j]
                row = [_label_name(version, lab), _WORDS[k]]
                plain.append(row + [_num(pt[0, j], kind), _num(pt[1, j], kind),
                                    _num(pt[0, j] - pt[1, j], kind, signed=True)])
                ci.append(row + [_with_ci(pt[0, j], dr[:, 0, j], kind), _with_ci(pt[1, j], dr[:, 1, j], kind),
                                 _with_ci(pt[0, j] - pt[1, j], gap, kind, signed=True), _p(gap)])
        if version == "three_class":           # the label no gold statement carries: how often it was said
            name = "not_mentioned:share"
            j, kind = idx[name], _kind(name)
            gap = dr[:, 0, j] - dr[:, 1, j]
            row = [_label_name(version, "not_mentioned"), _WORDS["share"]]
            plain.append(row + [_num(pt[0, j], kind), _num(pt[1, j], kind),
                                _num(pt[0, j] - pt[1, j], kind, signed=True)])
            ci.append(row + [_with_ci(pt[0, j], dr[:, 0, j], kind), _with_ci(pt[1, j], dr[:, 1, j], kind),
                             _with_ci(pt[0, j] - pt[1, j], gap, kind, signed=True), _p(gap)])
        nan_note = []
        ba_ok = np.isfinite(dr[:, 0, 0] - dr[:, 1, 0])           # the redraws this version scores at all
        for lab in _shown_labels(extra, version):
            for k in ("precision", "recall"):
                j = idx[f"{lab}:{k}"]
                lost = int((ba_ok & ~np.isfinite(dr[:, 0, j] - dr[:, 1, j])).sum())
                if lost:
                    nan_note.append(f"{_label_name(version, lab)} {k}: {lost:,} further redraw(s) with an empty "
                                    "denominator left out")
        parts += ["### Each label", "",
                  _table(["label", "score", "CovidQA", "TRIVIA+, weighted", "CovidQA minus TRIVIA+"], plain), "",
                  _table(["label", "score", "CovidQA [95% CI]", "TRIVIA+, weighted [95% CI]",
                          "CovidQA minus TRIVIA+ [95% CI]", "p"], ci), "",
                  *([("; ".join(nan_note) + "."), ""] if nan_note else [])]
        # by length: balanced accuracy and macro-F1, as T2's by-length rows
        for name in ("balanced_accuracy", "macro_f1"):
            j, kind = idx[name], _kind(name)
            plain, ci = [], []
            for k in _lengths(extra):
                p_k, d_k = extra.points[k][version], extra.draws[k][version]
                gap = d_k[:, 0, j] - d_k[:, 1, j]
                xc = res.points[k][0]
                used = xc.sum(axis=1) > 0
                n = f"{int(xc.sum()):,} / {int(res.points[k][1][used].sum()):,}"
                length = RF._t2_length_name(k).strip("*")
                plain.append([length, n, _num(p_k[0, j], kind), _num(p_k[1, j], kind),
                              _num(p_k[0, j] - p_k[1, j], kind, signed=True)])
                row = [length, n, _with_ci(p_k[0, j], d_k[:, 0, j], kind), _with_ci(p_k[1, j], d_k[:, 1, j], kind),
                       _with_ci(p_k[0, j] - p_k[1, j], gap, kind, signed=True), _p(gap),
                       f"{int(np.isfinite(gap).sum()):,}"]
                if method == "post_stratified":
                    counts = extra.rule_drops.get(k, np.zeros(RF._NC, dtype=np.int64))
                    row.append("; ".join(f"{_label_name('three_class', GOLD_3CLASS[lab])} {int(c):,}"
                                         for lab, c in enumerate(counts) if c) or "none")
                ci.append(row)
            parts += [f"### By length: {_WORDS[name]}", "",
                      _table(["length", "statements (CovidQA / TRIVIA+)", "CovidQA", "TRIVIA+, weighted",
                              "CovidQA minus TRIVIA+"], plain), "",
                      _table(["length", "statements (CovidQA / TRIVIA+)", "CovidQA [95% CI]",
                              "TRIVIA+, weighted [95% CI]", "CovidQA minus TRIVIA+ [95% CI]", "p", "redraws used",
                              *(["redraws with a label left out, per label"] if method == "post_stratified"
                                else [])],
                             ci), ""]
    return "\n".join(parts) + "\n"


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0],
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--predictions", type=Path, action="append", required=True,
                        help="the run's scientific half's predictions file, then its general half's")
    parser.add_argument("--tables-dir", type=Path, required=True,
                        help="the run's final-report folder, whose two T2.md files the rebuilt T2 must equal")
    parser.add_argument("--resamples", type=int, default=RF.BOOTSTRAP_RESAMPLES,
                        help="redraws (T2's own: 10,000); another number cannot match the committed T2")
    parser.add_argument("--post-stratified", action="store_true",
                        help="print the post-stratified intervals instead (the ones the paper reports): every "
                             "interval on T2's own redraws with each side held at its real label-and-length counts, "
                             "then each difference beside T2's")
    parser.add_argument("--without-label-rule", action="store_true",
                        help="with --post-stratified: leave out the added rule (a label one side lacks in a redraw "
                             "left out of both), only to show what the rule prevents; never the reported numbers")
    args = parser.parse_args(argv)
    if args.without_label_rule and not args.post_stratified:
        parser.error("--without-label-rule goes with --post-stratified")
    rows = load_rows(args.predictions)
    res = RF._t2_compute(rows, FB.three_class_ids(), resamples=args.resamples)
    if isinstance(res, str):
        raise CovidqaT2Error(f"T2 is not computed for these predictions: {res}")
    checked = check_t2(res, args.tables_dir)
    extra = extra_redraws(res)
    if args.post_stratified:
        ps = post_stratified_redraws(res, extra, label_rule=not args.without_label_rule)
        if args.without_label_rule:
            print("> WITHOUT the added label rule: shown only to see what the rule prevents; not the reported "
                  "numbers.\n")
        print(render(ps, run_ids=[run_id_from_predictions(p) for p in args.predictions], checked=checked,
                     method="post_stratified"), end="")
        print("\n" + render_post_stratified(extra, ps), end="")
        return 0
    print(render(extra, run_ids=[run_id_from_predictions(p) for p in args.predictions], checked=checked), end="")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
