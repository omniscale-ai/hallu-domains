"""Sonnet 5.5's domain gap on the least-exposed statements: ClimateCheck test vs. TRIVIA+, short sources.

The question: compare the parts of the final matched benchmark least exposed to contamination, matched on
label and length, over the first length bands only (ClimateCheck's test split has almost nothing above 5K).

* Scientific side: ClimateCheck's test split (``strata.arm_source == "climatecheck_test"``); train-2026 is out.
* General side: every TRIVIA+ statement of the three-class version (``triviaplus_general``). TRIVIA+ was released as
  one file holding all its splits, so no part of it is less exposed than another.
* Bands (``strata.arm_band``): ``<1K``, ``1K-2.5K``, ``2.5K-5K`` (the main cut); ``5K-12K`` added as a check. Every
  statement above the cut has weight 0 on both sides (left out), so the two mixes can match.
* TRIVIA+ is weighted so that it has exactly ClimateCheck test's label x band mix (inside one band: its label mix),
  the weights recomputed inside every bootstrap redraw; check: ClimateCheck test weighted to TRIVIA+'s mix instead.
* Scores: three-class accuracy and three-class macro-F1, through ``src.score``'s functions
  (``analysis.climatecheck_partitions.scores``), checked against ``src.score`` on the statement lists.
* Intervals: cluster bootstrap, 10,000 redraws, seed 20260731, ClimateCheck claims drawn first, then TRIVIA+
  documents (the post-stratified bootstrap's grouping, ``src.post_stratified_bootstrap.group_key``: a document with
  every sentence written from it; the benchmark's ``cluster_id`` was one response); the domain gap is ClimateCheck
  test minus TRIVIA+.

Renders a write-up of this comparison (``src.paths.final_md``). Reads committed files only; makes no API call.

    python -m analysis.domain_gap_least_exposed            # writes the doc
    python -m analysis.domain_gap_least_exposed --dry-run  # prints it, writes nothing
"""

from __future__ import annotations

import argparse
import json
import logging
import math
from collections import Counter
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Final, Mapping, Sequence

import numpy as np

from analysis.climatecheck_partitions import (LABEL_WORDS, LABELS, NOT_COMPUTED, _ok, _share, _signed, _table,
                                              diff_text, num, pct, points_text)
from analysis.final_benchmark_stats import _groups, load_run
from src import final_benchmark as FB
from src import post_stratified_bootstrap as SB
from src.artifacts import configure_console, write_text_retry
from src.paths import final_md
from src.report import run_id_from_predictions
from src.sample_matched_arms import ARM_BAND_NAMES
from src.score import BOOTSTRAP_RESAMPLES, SEED, _confusion, _metrics
from src.weighted_scores import confusion_of, kish, scores, weights_to
from src.weighted_scores import draw as _draw

__all__ = ["BANDINGS", "compute", "main", "render"]

logger = logging.getLogger(__name__)

SCI_PREDICTIONS: Final[Path] = Path("results/predictions/predictions_20261014T040709Z_condAN_effort_high.jsonl")
GEN_PREDICTIONS: Final[Path] = Path("results/predictions/predictions_20261014T042818Z_condAN_effort_high.jsonl")
CONFIG: Final[dict[str, str]] = {"model_key": "claude-sonnet-5-5-cc", "prompt_condition": "AN",
                                 "sub_condition": "effort_high"}
CONFIG_WORDS: Final[str] = "Sonnet 5.5 with the lenient prompt at effort high"
DOC_STEM: Final[str] = "domain-gap-least-exposed-sonnet55"
MARKER: Final[str] = ("<!-- Rendered by `python -m analysis.domain_gap_least_exposed`: "
                      "edit the script, not this file. -->")

CC_SOURCE: Final[str] = "climatecheck_test"
TP_SOURCE: Final[str] = "triviaplus_general"
KEYS: Final[tuple[str, str]] = ("accuracy", "macro_f1")
KEY_WORDS: Final[dict[str, str]] = {"accuracy": "Three-class accuracy", "macro_f1": "Three-class macro-F1"}
BAND_WORDS: Final[dict[str, str]] = dict(zip(
    ARM_BAND_NAMES, ("under 1K", "1K–2.5K", "2.5K–5K", "5K–12K", "12K–20K", "20K and over"), strict=True))

#: Publication dates quoted in the doc: ClimateCheck's test labels, its 2026 training labels, the TRIVIA+ paper.
FACTS: Final[dict[str, str]] = {"cc_test": "19 June 2026", "cc_train2026": "15 December 2025",
                                "triviaplus": "11 May 2026"}


class LeastExposedError(RuntimeError):
    """The runs or the items are not what this doc is about. Stop and report."""


@dataclass(frozen=True)
class Banding:
    key: str
    name: str
    bands: tuple[str, ...]           # strata.arm_band values kept, short to long; everything else has weight 0


MAIN: Final[Banding] = Banding("three", "the first three length bands (sources under 5K characters)",
                               ("<1K", "1K-2.5K", "2.5K-5K"))
FOUR: Final[Banding] = Banding("four", "the first four length bands (sources under 12K characters)",
                               ("<1K", "1K-2.5K", "2.5K-5K", "5K-12K"))
BANDINGS: Final[tuple[Banding, Banding]] = (MAIN, FOUR)


# ---------------------------------------------------------------------------------------
# data
# ---------------------------------------------------------------------------------------
@dataclass
class Side:
    """One domain's answered statements inside a banding, ready for the bootstrap."""

    name: str
    statements: list[dict[str, Any]]     # every statement of the source in the banding, answered or not
    rows: list[dict[str, Any]]           # the answered ones, item-file order
    groups: list[np.ndarray]             # row positions per cluster, first-appearance order
    counts: np.ndarray                   # per cluster: statements per (cell, predicted label); cell = label x band
    n_bands: int
    missing: Counter = field(default_factory=Counter)
    gold: np.ndarray | None = None
    pred: np.ndarray | None = None

    def cells(self, mult: np.ndarray | None = None) -> np.ndarray:
        x = self.counts.sum(axis=0) if mult is None else mult @ self.counts
        return x.reshape(len(LABELS) * self.n_bands, len(LABELS)).astype(float)


def load(sci: Path, gen: Path, manifest_dir: Path) -> tuple[dict[str, list[dict[str, Any]]], dict[str, str | None],
                                                             dict[str, dict[str, Any]], list[str]]:
    """(all statements per source; verdict per item id, None = missing; prediction rows; run ids)."""
    run = load_run([sci, gen], manifest_dir=manifest_dir)            # final benchmark, one configuration, no repeats
    for path in (sci, gen):
        manifest = json.loads((manifest_dir / f"{run_id_from_predictions(path)}.json").read_text(encoding="utf-8"))
        for field_name, want in CONFIG.items():
            if manifest.get(field_name) != want:
                raise LeastExposedError(f"{path}: {field_name} is {manifest.get(field_name)!r}, not {want!r}")
    rows = {}
    for path in (sci, gen):
        for line in path.read_text(encoding="utf-8").splitlines():
            if line.strip():
                row = json.loads(line)
                rows[row["item_id"]] = row
    items = FB.complete_items()                                      # pinned by sha256
    three = FB.three_class_ids()
    sources = {CC_SOURCE: [r for r in items["scientific"] if r["strata"]["arm_source"] == CC_SOURCE],
               TP_SOURCE: [r for r in items["general"] if r["strata"]["arm_source"] == TP_SOURCE
                           and r["item_id"] in three]}
    if len(sources[CC_SOURCE]) != 539:
        raise LeastExposedError(f"ClimateCheck test holds {len(sources[CC_SOURCE])} statements, not 539")
    left_out = [r for r in items["general"] if r["item_id"] not in three and r["strata"]["arm_band"] in FOUR.bands]
    if left_out:
        raise LeastExposedError(f"{len(left_out)} general statement(s) in the compared bands are not in the "
                                "three-class version")
    return sources, dict(run.verdicts), rows, list(run.run_ids)


def build_side(name: str, statements: Sequence[Mapping[str, Any]], banding: Banding,
               verdicts: Mapping[str, str | None], pred_rows: Mapping[str, Mapping[str, Any]]) -> Side:
    kept = [dict(r) for r in statements if r["strata"]["arm_band"] in banding.bands]
    missing: Counter = Counter()
    rows = []
    for r in kept:
        row = pred_rows.get(r["item_id"])
        if row is not None and row.get("gold_3class") != r["gold_3class"]:
            raise LeastExposedError(f"{r['item_id']}: prediction row gold {row.get('gold_3class')!r} != item file's")
        if verdicts.get(r["item_id"]) is None:
            missing["no prediction row" if row is None else str(row.get("failure_kind") or row.get("parse_status"))] += 1
            continue
        rows.append(r)
    index = {lab: i for i, lab in enumerate(LABELS)}
    nb = len(banding.bands)
    gold = np.asarray([index[r["gold_3class"]] for r in rows], dtype=np.int64)
    pred = np.asarray([index[verdicts[r["item_id"]]] for r in rows], dtype=np.int64)
    band = np.asarray([banding.bands.index(r["strata"]["arm_band"]) for r in rows], dtype=np.int64)
    groups = _groups([SB.group_key(r) for r in SB.attach_documents(rows)])   # TRIVIA+ grouped by document
    flat = (gold * nb + band) * len(LABELS) + pred
    width = len(LABELS) * nb * len(LABELS)
    counts = np.zeros((len(groups), width), dtype=np.int64)
    for c, members in enumerate(groups):
        counts[c] = np.bincount(flat[members], minlength=width)
    side = Side(name=name, statements=kept, rows=rows, groups=groups, counts=counts, n_bands=nb, missing=missing,
                gold=gold, pred=pred)
    # unit weights: the matrix route must give src.score's own numbers on the statement lists
    g = [LABELS[i] for i in gold]
    p = [LABELS[i] for i in pred]
    mine = scores(confusion_of(side.cells(), nb))
    ref = _metrics(g, p, list(LABELS))
    for key in KEYS:
        if not math.isclose(mine[key], ref[key], rel_tol=0, abs_tol=1e-12):
            raise AssertionError(f"{name} {key}: matrix route {mine[key]} != src.score {ref[key]}")
    if not np.array_equal(confusion_of(side.cells(), nb), _confusion(g, p, list(LABELS))):
        raise AssertionError(f"{name}: confusion matrices differ")
    return side


# ---------------------------------------------------------------------------------------
# the comparisons
# ---------------------------------------------------------------------------------------
def _band_cells(nb: int, b: int) -> list[int]:
    return [g * nb + b for g in range(len(LABELS))]


def compare(x_cc: np.ndarray, x_tp: np.ndarray, nb: int, weighted: str | None
            ) -> tuple[dict[str, float], dict[str, float], np.ndarray | None] | None:
    """(ClimateCheck test's scores, TRIVIA+'s scores, the weights). ``weighted``: "tp" = TRIVIA+ to ClimateCheck
    test's mix, "cc" = the reverse, None = as is. ``None`` when a target cell has no statement on the weighted side."""
    if weighted == "tp":
        w = weights_to(x_cc, x_tp)
        if w is None:
            return None
        return scores(confusion_of(x_cc, nb)), scores(confusion_of(x_tp, nb, w)), w
    if weighted == "cc":
        w = weights_to(x_tp, x_cc)
        if w is None:
            return None
        return scores(confusion_of(x_cc, nb, w)), scores(confusion_of(x_tp, nb)), w
    return scores(confusion_of(x_cc, nb)), scores(confusion_of(x_tp, nb)), None


@dataclass
class Result:
    cc: dict[str, float]
    tp: dict[str, float]
    weights: np.ndarray | None
    ess: float | None
    n_weighted: int | None
    lo: dict[str, float]
    hi: dict[str, float]
    skipped: int
    used: int

    def gap(self, key: str) -> tuple[float, float, float]:
        return self.cc[key] - self.tp[key], self.lo[key], self.hi[key]


def _analyses(banding: Banding) -> list[tuple[str, list[int] | None, int, str | None]]:
    """(key, cells or None for all, bands in it, weighting) for one banding."""
    nb = len(banding.bands)
    out: list[tuple[str, list[int] | None, int, str | None]] = [
        ("all", None, nb, "tp"), ("all_unweighted", None, nb, None)]
    if banding is MAIN:
        out.append(("all_reverse", None, nb, "cc"))
        out += [(f"band:{b}", _band_cells(nb, i), 1, "tp") for i, b in enumerate(banding.bands)]
    return out


def compute(cc: Side, tp: Side, banding: Banding, *, resamples: int = BOOTSTRAP_RESAMPLES, seed: int = SEED,
            alpha: float = 0.05) -> dict[str, Result]:
    analyses = _analyses(banding)

    def run(x_cc: np.ndarray, x_tp: np.ndarray, cells: list[int] | None, nb: int, weighted: str | None):
        if cells is not None:
            x_cc, x_tp = x_cc[cells], x_tp[cells]
        return compare(x_cc, x_tp, nb, weighted), x_cc, x_tp

    full_cc, full_tp = cc.cells(), tp.cells()
    points = {}
    for key, cells, nb, weighted in analyses:
        got, x_cc, x_tp = run(full_cc, full_tp, cells, nb, weighted)
        if got is None:
            raise LeastExposedError(f"{banding.key}/{key}: a target cell has no statement on the weighted side")
        cc_s, tp_s, w = got
        if w is not None:   # the weighted side must carry the target's cell shares exactly
            target, source = (x_cc, x_tp) if weighted == "tp" else (x_tp, x_cc)
            n_t, n_s = target.sum(axis=1), source.sum(axis=1)
            if not np.allclose(n_s * w / (n_s * w).sum(), n_t / n_t.sum(), rtol=0, atol=1e-12):
                raise AssertionError(f"{banding.key}/{key}: weighted shares are not the target's")
        points[key] = (cc_s, tp_s, w, x_tp if weighted == "tp" else x_cc)

    draws = {key: np.full((resamples, len(KEYS)), np.nan) for key, *_ in analyses}
    skipped: Counter = Counter()
    rng = np.random.default_rng(seed)
    for i in range(resamples):
        m_cc = _draw(rng, len(cc.groups))           # scientific first, then general: arm_delta's order
        m_tp = _draw(rng, len(tp.groups))
        x_cc, x_tp = cc.cells(m_cc), tp.cells(m_tp)
        for key, cells, nb, weighted in analyses:
            got, _, _ = run(x_cc, x_tp, cells, nb, weighted)
            if got is None:
                skipped[key] += 1
                continue
            draws[key][i] = [got[0][k] - got[1][k] for k in KEYS]

    out = {}
    for key, cells, nb, weighted in analyses:
        cc_s, tp_s, w, side_cells = points[key]
        lo, hi = {}, {}
        for j, k in enumerate(KEYS):
            col = draws[key][:, j]
            col = col[np.isfinite(col)]
            if col.size:
                q_lo, q_hi = np.percentile(col, [100 * alpha / 2, 100 * (1 - alpha / 2)])
                lo[k], hi[k] = float(q_lo), float(q_hi)
            else:
                lo[k] = hi[k] = float("nan")
        out[key] = Result(cc=cc_s, tp=tp_s, weights=w,
                          ess=kish(side_cells, w) if w is not None else None,
                          n_weighted=int(side_cells.sum()) if w is not None else None,
                          lo=lo, hi=hi, skipped=skipped[key], used=resamples - skipped[key])
    return out


# ---------------------------------------------------------------------------------------
# rendering
# ---------------------------------------------------------------------------------------
def reading(res: Result, key: str) -> str:
    d, lo, hi = res.gap(key)
    if not _ok(d, lo, hi):
        return "undetermined"
    return "ClimateCheck test higher" if lo > 0 else "TRIVIA+ higher" if hi < 0 else "no clear difference"


def _facts() -> dict[str, str]:
    return dict(FACTS)


def _band_trend(results: Mapping[str, Result], banding: Banding, side: str) -> str:
    vals = [getattr(results[f"band:{b}"], side)["macro_f1"] for b in banding.bands]
    return ", ".join(num(v) for v in vals)


def answer(main: Mapping[str, Result], four: Mapping[str, Result]) -> str:
    res = main["all"]
    d_a, lo_a, hi_a = res.gap("accuracy")
    d_f, lo_f, hi_f = res.gap("macro_f1")
    out = [f"On sources under 5,000 characters, with TRIVIA+ weighted to ClimateCheck test's exact mix of labels and "
           f"lengths, Sonnet 5.5 gives the right label (supported, contradicted or not mentioned) to "
           f"{pct(res.cc['accuracy'])} of ClimateCheck test's statements and {pct(res.tp['accuracy'])} of TRIVIA+'s: "
           f"a domain gap of {points_text(d_a)} percentage points, ClimateCheck minus TRIVIA+ (95% interval "
           f"{points_text(lo_a)} to {points_text(hi_a)}).",
           f"Three-class macro-F1, which counts the three labels equally, is {num(res.cc['macro_f1'])} against "
           f"{num(res.tp['macro_f1'])}, a gap of {_signed(d_f, '.3f')} ({_signed(lo_f, '.3f')} to "
           f"{_signed(hi_f, '.3f')})."]
    readings = {k: reading(res, k) for k in KEYS}
    if set(readings.values()) == {"no clear difference"}:
        out.append("Both intervals include zero, so on these statements the two domains cannot be told apart.")
    else:
        said = {"no clear difference": "includes zero", "ClimateCheck test higher": "excludes zero (ClimateCheck "
                "test higher)", "TRIVIA+ higher": "excludes zero (TRIVIA+ higher)", "undetermined": "is not computed"}
        out.append(f"The accuracy interval {said[readings['accuracy']]} and the macro-F1 interval "
                   f"{said[readings['macro_f1']]}.")
    # each score's own bands: a band whose accuracy gap excludes zero is not one whose macro-F1 gap does
    clear = {k: [BAND_WORDS[b] for b in MAIN.bands
                 if reading(main[f"band:{b}"], k) in ("ClimateCheck test higher", "TRIVIA+ higher")] for k in KEYS}

    def _in_bands(names: Sequence[str]) -> str:
        if not names:
            return "in no band"
        return "in the " + (names[0] if len(names) == 1 else ", ".join(names[:-1]) + " and " + names[-1]) + \
            (" band" if len(names) == 1 else " bands")

    short = {"accuracy": "accuracy", "macro_f1": "macro-F1"}
    out.append(f"By length band (under 1K, 1K–2.5K, 2.5K–5K), macro-F1 runs {_band_trend(main, MAIN, 'cc')} on "
               f"ClimateCheck test and {_band_trend(main, MAIN, 'tp')} on TRIVIA+, and "
               + ("no band's gap excludes zero." if not any(clear.values()) else
                  f"the {short[KEYS[0]]} gap excludes zero {_in_bands(clear[KEYS[0]])}, the {short[KEYS[1]]} gap "
                  f"{_in_bands(clear[KEYS[1]])}."))
    checks = {"adding the 5K–12K band": four["all"], "weighting ClimateCheck test to TRIVIA+'s mix instead":
              main["all_reverse"]}
    changed = [name for name, r in checks.items() if any(reading(r, k) != readings[k] for k in KEYS)]
    out.append("Neither check (" + " or ".join(checks) + ") changes that." if not changed else
               "The conclusion changes under " + " and ".join(changed) + " (see the checks).")
    return " ".join(out)


def _gap_row(label: str, n: str, res: Result, key: str) -> list[str]:
    fmt = pct if key == "accuracy" else num
    return [label, n, fmt(res.cc[key]), fmt(res.tp[key]), diff_text(key, *res.gap(key))]


def render(main: Mapping[str, Result], four: Mapping[str, Result], sides: Mapping[str, Side],
           all_statements: Mapping[str, list[dict[str, Any]]], run_ids: Sequence[str], *, resamples: int,
           seed: int) -> str:
    facts = _facts()
    cc, tp = sides[CC_SOURCE], sides[TP_SOURCE]
    res = main["all"]
    lines = [MARKER, "", "# Sonnet 5.5's domain gap on the least-exposed statements", "",
             answer(main, four), "",
             f"These are the parts of the final benchmark least exposed to contamination. ClimateCheck test's gold "
             f"labels were published on {facts['cc_test']}, after the training portion's ({facts['cc_train2026']}), "
             f"which is left out here. TRIVIA+ was published as one file holding all its splits (its paper is dated "
             f"{facts['triviaplus']}), so no part of it is less exposed than another and all of it is used. Whether "
             f"Sonnet 5.5 saw either depends on its training cutoff, which we do not know. This is one run of one "
             f"configuration ({CONFIG_WORDS}): the intervals show how much the result depends on which claims and "
             f"documents happened to be drawn, not how much it would move if the run were repeated.", ""]

    # --- what is compared ---------------------------------------------------------------
    lines += ["## What is compared", "",
              "Each **statement** is judged against its source (an abstract for ClimateCheck, a document for "
              "TRIVIA+) and carries a gold **label**: supported, contradicted, or not mentioned. **Length** is the "
              f"number of characters in the source (1K = 1,000). Only {_above(all_statements[CC_SOURCE]):,} of "
              f"ClimateCheck test's {len(all_statements[CC_SOURCE]):,} statements have sources of 5K or more, so "
              f"only the first three length bands are compared; everything above gets **weight 0** on both sides.",
              "",
              "Inside the compared bands, every TRIVIA+ statement is **weighted** by ClimateCheck test's share of its "
              "label-and-band group divided by TRIVIA+'s share, so that, weighted, TRIVIA+ has exactly ClimateCheck "
              "test's mix (last column).", ""]
    nb = len(MAIN.bands)
    rows = []
    for band in ARM_BAND_NAMES:
        for g, lab in enumerate(LABELS):
            n_cc = sum(1 for r in all_statements[CC_SOURCE] if r["strata"]["arm_band"] == band and r["gold_3class"] == lab)
            n_tp = sum(1 for r in all_statements[TP_SOURCE] if r["strata"]["arm_band"] == band and r["gold_3class"] == lab)
            if band in MAIN.bands and res.weights is not None:
                w = f"{res.weights[g * nb + MAIN.bands.index(band)]:.2f}"
            else:
                w = "0 (left out)"
            rows.append([BAND_WORDS[band], LABEL_WORDS[lab], f"{n_cc:,}", f"{n_tp:,}", w])
    lines += _table(["Length", "Label", "ClimateCheck test", "TRIVIA+", "Weight on TRIVIA+ (main comparison)"],
                    rows, "llrrr") + [""]
    n_cc_in, n_tp_in = len(cc.statements), len(tp.statements)
    lines += [f"Compared: {n_cc_in:,} of ClimateCheck test's {len(all_statements[CC_SOURCE]):,} statements and "
              f"{n_tp_in:,} of TRIVIA+'s {len(all_statements[TP_SOURCE]):,}. Weighting has a cost: Kish's "
              f"**effective sample size**, (Σw)² / Σw², says the weighted TRIVIA+ carries about as much information "
              f"as {res.ess:,.0f} equally weighted statements, against its {res.n_weighted:,}.", "",
              "- **Three-class accuracy**: the share of statements given the right label. It weighs each label by "
              "how common it is, which is why the label mixes are made equal before comparing it.",
              "- **Three-class macro-F1**: the average of the three labels' F1 (each combining how many of the "
              "label's statements were found and how many of the answers giving that label were right), each label "
              "counting equally; 0 to 1.",
              f"- **95% interval**: each side's claims (ClimateCheck) or documents (TRIVIA+) were redrawn at random "
              f"with replacement, {resamples:,} times, the weights recomputed in every redraw; the interval holds "
              f"the middle 95% of the gaps.", ""]

    # --- by band and overall --------------------------------------------------------------
    head = ["Length", "Statements (ClimateCheck / TRIVIA+)", "ClimateCheck test", "TRIVIA+, weighted",
            "ClimateCheck minus TRIVIA+ [95% interval]"]
    for key in KEYS:
        lines += [f"## {KEY_WORDS[key]}, by length band", ""]
        body = []
        for b, band in enumerate(MAIN.bands):
            n_c = sum(1 for r in cc.rows if r["strata"]["arm_band"] == band)
            n_t = sum(1 for r in tp.rows if r["strata"]["arm_band"] == band)
            body.append(_gap_row(BAND_WORDS[band], f"{n_c:,} / {n_t:,}", main[f"band:{band}"], key))
        body.append(_gap_row("**All three bands**", f"{len(cc.rows):,} / {len(tp.rows):,}", main["all"], key))
        body.append(_gap_row("All three bands, TRIVIA+ not weighted", f"{len(cc.rows):,} / {len(tp.rows):,}",
                             main["all_unweighted"], key))
        lines += _table(head, body, "lrrrr") + [""]
    lines += ["Inside one band, TRIVIA+ is weighted to ClimateCheck test's label mix in that band. The 2.5K–5K band "
              "rests on few ClimateCheck statements of the rarer labels (see the table above), so its macro-F1 moves "
              "a lot from redraw to redraw.", ""]
    skips = {k: r.skipped for k, r in main.items() if r.skipped}
    if skips:
        lines += ["Redraws that left a label-and-band group with statements on the side being matched to, but none on "
                  "the weighted side, were skipped: "
                  + "; ".join(f"{_key_words(k)} {n:,} of {resamples:,}" for k, n in skips.items()) + ".", ""]

    # --- checks ---------------------------------------------------------------------------
    lines += ["## Checks", ""]
    check_rows = []
    for name, r, side in (("First three bands, TRIVIA+ weighted (the main comparison)", main["all"], "TRIVIA+"),
                          ("First four bands (5K–12K added), TRIVIA+ weighted", four["all"], "TRIVIA+"),
                          ("First three bands, ClimateCheck test weighted to TRIVIA+'s mix", main["all_reverse"],
                           "ClimateCheck test")):
        check_rows.append([name, diff_text("accuracy", *r.gap("accuracy")), diff_text("macro_f1", *r.gap("macro_f1")),
                           f"{r.skipped:,}", f"{r.ess:,.0f} of {r.n_weighted:,} ({side})" if _ok(r.ess) else NOT_COMPUTED])
    lines += _table(["Comparison", "Three-class accuracy gap", "Three-class macro-F1 gap",
                     f"Redraws skipped (of {resamples:,})", "Effective sample size"], check_rows, "lrrrr") + [""]

    # --- how ------------------------------------------------------------------------------
    missing = {s.name: sum(s.missing.values()) for s in (cc, tp)}
    missing_text = ("none" if not any(missing.values()) else
                    "; ".join(f"{n} {k} ({dict(s.missing)})" for k, n, s in
                              ((cc.name, missing[cc.name], cc), (tp.name, missing[tp.name], tp)) if n)
                    + ", left out")
    lines += ["## How this was computed", "",
              f"- **Items**: the final benchmark's frozen item files; ClimateCheck test = scientific rows with "
              f"`strata.arm_source` `{CC_SOURCE}`, TRIVIA+ = general rows of the three-class version "
              f"(`{TP_SOURCE}`); length band from `strata.arm_band`; claim from `cluster_id`, TRIVIA+ document from "
              f"the committed text digests.",
              f"- **Predictions**: runs `{run_ids[0]}` (scientific half) and `{run_ids[1]}` (general half), "
              f"{CONFIG_WORDS} (`{CONFIG['model_key']}`, condition `{CONFIG['prompt_condition']}`, "
              f"`{CONFIG['sub_condition']}`). Missing answers in the compared bands: {missing_text}.",
              "- **Scores**: from each side's (weighted) three-by-three table of gold label against answer, through "
              "`src/score.py`'s own functions; checked against `src/score.py` on the statement lists before "
              "anything is written.",
              f"- **Intervals**: cluster bootstrap, {resamples:,} redraws, seed {seed}, ClimateCheck claims then "
              f"TRIVIA+ documents, the same redraws for every score and band; weights recomputed inside every "
              f"redraw; the 2.5th and 97.5th percentiles of the gaps.",
              "- **Rendered by** `python -m analysis.domain_gap_least_exposed`; makes no API call.", ""]
    return "\n".join(lines)


def _above(statements: Sequence[Mapping[str, Any]]) -> int:
    """Statements whose source is past the main cut (5K characters or more)."""
    return sum(1 for r in statements if r["strata"]["arm_band"] not in MAIN.bands)


def _key_words(key: str) -> str:
    if key.startswith("band:"):
        return f"the {BAND_WORDS[key[5:]]} band"
    return {"all": "all three bands", "all_reverse": "the reverse weighting",
            "all_unweighted": "unweighted"}.get(key, key)


# ---------------------------------------------------------------------------------------
# entry point
# ---------------------------------------------------------------------------------------
def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--scientific-predictions", type=Path, default=SCI_PREDICTIONS)
    parser.add_argument("--general-predictions", type=Path, default=GEN_PREDICTIONS)
    parser.add_argument("--manifest-dir", type=Path, default=Path("manifest"))
    parser.add_argument("--out", type=Path, default=final_md(DOC_STEM))
    parser.add_argument("--resamples", type=int, default=BOOTSTRAP_RESAMPLES)
    parser.add_argument("--seed", type=int, default=SEED)
    parser.add_argument("--dry-run", action="store_true", help="print the doc, write nothing")
    args = parser.parse_args(argv)
    configure_console()
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(name)s: %(message)s")
    try:
        statements, verdicts, pred_rows, run_ids = load(args.scientific_predictions, args.general_predictions,
                                                        args.manifest_dir)
        results, sides = {}, {}
        for banding in BANDINGS:
            cc = build_side("ClimateCheck test", statements[CC_SOURCE], banding, verdicts, pred_rows)
            tp = build_side("TRIVIA+", statements[TP_SOURCE], banding, verdicts, pred_rows)
            results[banding.key] = compute(cc, tp, banding, resamples=args.resamples, seed=args.seed)
            if banding is MAIN:
                sides = {CC_SOURCE: cc, TP_SOURCE: tp}
        for banding in BANDINGS:
            for key, r in results[banding.key].items():
                logger.info("%-5s %-16s acc %s | F1 %s | skipped %d", banding.key, key,
                            diff_text("accuracy", *r.gap("accuracy")), diff_text("macro_f1", *r.gap("macro_f1")),
                            r.skipped)
        text = render(results["three"], results["four"], sides, statements, run_ids, resamples=args.resamples,
                      seed=args.seed)
    except LeastExposedError as exc:
        logger.error("%s", exc)
        return 2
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
