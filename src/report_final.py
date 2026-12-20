"""The final matched benchmark's two table sets, from one run of a configuration.

The final matched benchmark (option 4) is run once per configuration, on its complete version (both arms,
every statement). One report command writes both versions' tables from those predictions:

* ``three_class_version/`` — tables computed on the three-class version's statements only (CAP and 124 long
  general statements left out), with every score named in words: three classes (the headline, as balanced
  accuracy) and two classes over every statement. There is no supported-vs-contradicted grading, because it
  left the silent statements out: every grading keeps every statement, and no table carries MCC.
* ``complete_version/`` — only what two labels can support: one grading, supported vs. unsupported over
  every statement, CAP included. CAP's gold cannot tell "contradicts the paper" from "not in the
  paper", so this set has no three-class score, no 3x3 matrix against gold and no abstention check against
  a gold "not mentioned".

Every score shown gets a 95% interval from the same post-stratified redraws: balanced accuracy, macro-F1 and
accuracy per group, each label's label rate, precision, recall and F1, the nine length groups, and T1's domain gap
in macro-F1 and accuracy beside balanced accuracy's. Balanced accuracy and macro-F1 keep their one-matrix
functions, so their intervals are the same as before the other intervals were added.

Both sets: every breakdown (arm, source part, length group) shows each label's precision, recall and F1
with its count beside the equal-weight scores; length groups are the benchmark's own nine
(``strata.arm_step``); the configuration's run-to-run SD from the mirrored pilot is shown once, as the
pilot's; the primary results named in advance are marked, everything else is exploratory. A top-level
``T9.md`` documents the runs, so ``analysis/index_runs.py`` indexes the directory as before.

``src.report.build_all_tables`` dispatches here exactly when a source is a final-benchmark item file;
every other report is written by the code it always was, byte for byte (pinned by test).

The big pilot (``bigpilot=True``) is the statement set the paper reports: its T1 says so and marks a plain
detector's domain gap primary, and its T2 is computed with one warning line at its top (``t2_warning``).
Reports for the full benchmark and the 600-pilot call nothing primary and point to the big pilot.

A pinned subset of the big pilot or the 600-pilot (``Subset``, ``src.report --subset PIN``; for example the MVKG
comparison's 142 research-paper statements): the same tables on the subset's statements only, every sentence
describing the subset, and a plain "does not apply" where a table needs an arm or a source it lacks.
"""

from __future__ import annotations

import json
import math
from collections import Counter
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Final, Mapping, Sequence

import numpy as np

from src import final_benchmark as FB
from src import post_stratified_bootstrap as SB
from src.parse import PARSE_FAILURE, UNSURE
from src.schema import GOLD_3CLASS, is_binary_only
from src.score import (BOOTSTRAP_RESAMPLES, SCOPE_TWO_CLASS, SEED, CellResult, Interval, _balanced_accuracy,
                       _cluster_groups, _confusion, _macro_f1, _metrics, label_scores, score_cell, select_scope,
                       select_two_class, two_class_gold)
from src.weighted_scores import confusion_of, draw, kish, scores, weights_to

__all__ = ["SET_DIRS", "VERSION_NAMES", "Subset", "build_final_tables"]

VERSION_NAMES: Final[dict[str, str]] = {"three_class": "three-class version", "complete": "complete version"}
SET_DIRS: Final[dict[str, str]] = {"three_class": "three_class_version", "complete": "complete_version"}
ARMS: Final[tuple[str, str]] = ("scientific", "general")
STEPS: Final[tuple[str, ...]] = ("<1K", "1K-2.5K", "2.5K-5K", "5K-12K", "12K-20K", "20K-40K", "40K-60K",
                                 "60K-80K", ">=80K")
PAPER_GROUPS: Final[tuple[tuple[str, str, int, float], ...]] = (
    ("short", "short (under 1,000 characters)", 0, 1_000),
    ("medium", "medium (1,000 to 5,000)", 1_000, 5_000),
    ("long", "long (over 5,000)", 5_000, math.inf),
)
#: A group or label with fewer statements than this is flagged, never averaged in silently.
FEW: Final[int] = 30

#: scope -> (its name in words, the labels' names for "0"/"1" or the three classes).
#: No supported-vs-contradicted grading (it left the silent statements out); the three-class version's
#: headline is three-class balanced accuracy, over every statement.
GRADINGS: Final[dict[str, tuple[str, dict[str, str]]]] = {
    "S3": ("three classes: supported / contradicted / not mentioned (the headline)",
           {"supported": "supported", "contradicted": "contradicted", "not_mentioned": "not mentioned"}),
    "S1": ("two classes, every statement: supported vs. unsupported (contradicted or not mentioned)",
           {"0": "supported", "1": "unsupported"}),
    SCOPE_TWO_CLASS: ("two classes, every statement: supported vs. unsupported",
                      {"0": "supported", "1": "unsupported"}),
}
#: The three-class version's gradings, the headline first.
THREE_SET_GRADINGS: Final[tuple[str, ...]] = ("S3", "S1")

#: Every interval of these tables is the post-stratified cluster bootstrap (``src.post_stratified_bootstrap``), the
#: clusters column counts the groups it redraws, and the design effect is what those groups add with the mix fixed.
_PRELIM: Final[str] = ("> One run of one configuration; intervals are 95% percentile intervals of a "
                       "post-stratified cluster bootstrap: 10,000 redraws of whole groups (a ClimateCheck claim, a TRIVIA+ "
                       "or CovidQA document, an MSumBench article, a CAP paper), each redraw reweighted so that every "
                       f"gold label × length band of each arm keeps its real count (seed {SEED}). *Clusters* counts "
                       "those groups.")
#: On the final-benchmark pilot every comparison is exploratory, and its tables say what the pilot is.
_PILOT_NOTE: Final[str] = ("> **The final-benchmark pilot**: 300 + 300 statements drawn from the final matched "
                           "benchmark, every one a verbatim row of it, with its length steps and matched labels equal in "
                           "both halves. A pilot run, not the benchmark's result.")
#: The paper reports the big pilot, so the primary results are made there; a pilot report points there (reports
#: already written keep their words and are never re-rendered).
_PILOT_MAIN: Final[str] = ("On the pilot this comparison is **exploratory**: the primary results named in advance are made "
                           "on the big pilot, the statement set the paper reports ("
                           "`python -m analysis.final_benchmark_main`).")
#: The big pilot's tables say what it is: the statement set the paper reports.
_BIGPILOT_NOTE: Final[str] = ("> **The big pilot**: statements drawn from the final matched benchmark, every one a "
                              "verbatim row of it, each half keeping its arm's mix of length steps and matched labels, the "
                              "final-benchmark pilot's 600 among them. **It is the statement set the paper reports.**")
#: On the full benchmark nothing is primary: the paper reports the big pilot.
_FULL_MAIN: Final[str] = ("The domain gap on {what} is **exploratory** here: the paper reports the big pilot, where the "
                          "plain detectors' domain gaps are the primary results ("
                          "`python -m analysis.final_benchmark_main`).")


@dataclass(frozen=True)
class Subset:
    """A pinned subset reported on its own (``src.report --subset PIN``; for example the MVKG comparison's 142
    research-paper statements of the big pilot). ``pin``: the pin file as the tables name it (item ids, no text); ``of_set``: the
    statement set it is drawn from, in words; ``ids``: its statements, in the pin's order. Its tables are computed on
    those statements only, and every sentence describes them, never the set they are drawn from: no note of
    that set, no "every statement of the big pilot", a plain "does not apply" where a table needs an arm or a source the
    subset lacks, and no run-to-run SD (it is measured on other statements)."""

    pin: str
    of_set: str
    ids: tuple[str, ...]


def _set_note(statement_set: str, subset: Subset | None) -> list[str]:
    """The note a T1 opens with: the statement set's (``_SET_NOTE``), or the pinned subset's."""
    if subset is None:
        return _SET_NOTE[statement_set]
    return [f"> **A pinned subset** of {subset.of_set}: the {len(subset.ids):,} statements named in `{subset.pin}` "
            "(item ids only) and no others. Every score in these tables is computed on them only.", ""]


def _no_gap_line(rows: Sequence[Mapping[str, Any]]) -> str:
    """A subset's T1 in place of the domain gap it cannot compute."""
    n = Counter(_arm(r) for r in rows)
    if n["scientific"] and n["general"]:
        return "Not computed: one of the two arms has no answered statement in this subset."
    return (f"Does not apply here: the domain gap is the scientific arm minus the general arm, and this subset holds "
            f"{n['scientific']:,} scientific and {n['general']:,} general statements.")


#: A subset's T1 in place of the mirrored pilot's run-to-run SD (``_sd_block``), whose numbers come from other statements.
_NO_SD: Final[list[str]] = ["**Run-to-run variation is not shown for a subset.** It is measured on the mirrored pilot's "
                            "statements, not on these, and every score here is computed on this subset only."]


# ---------------------------------------------------------------------------------------
# small helpers
# ---------------------------------------------------------------------------------------
def _f(value: float | None, places: int = 3) -> str:
    if value is None or (isinstance(value, float) and math.isnan(value)):
        return "—"
    return f"{value:.{places}f}"


def _pct(value: float | None) -> str:
    if value is None or (isinstance(value, float) and math.isnan(value)):
        return "—"
    return f"{100 * value:.1f}%"


def _table(headers: Sequence[str], rows: Sequence[Sequence[Any]]) -> str:
    lines = ["| " + " | ".join(headers) + " |", "|" + "|".join("---" for _ in headers) + "|"]
    lines += ["| " + " | ".join(str(c) for c in row) + " |" for row in rows]
    return "\n".join(lines)


def _part_name(part: str) -> str:
    return FB.SOURCE_PARTS[part][0]


def _arm(row: Mapping[str, Any]) -> str:
    return row["strata"]["arm"]


def _scored(rows: Sequence[Mapping[str, Any]]) -> list[Mapping[str, Any]]:
    return [r for r in rows if r.get("pred_3class") in GOLD_3CLASS]


def _by_arm(rows: Sequence[dict[str, Any]]) -> list[tuple[str, list[dict[str, Any]]]]:
    return [(arm, [r for r in rows if _arm(r) == arm]) for arm in ARMS if any(_arm(r) == arm for r in rows)]


def _by_part(rows: Sequence[dict[str, Any]]) -> list[tuple[str, list[dict[str, Any]]]]:
    out = []
    for part in FB.SOURCE_PARTS:
        sel = [r for r in rows if r["strata"]["arm_source"] == part]
        if sel:
            out.append((part, sel))
    return out


#: The scores each cell gets an interval for (from ``src.post_stratified_bootstrap``).
_CI_METRICS: Final[dict[str, Any]] = {"balanced_accuracy": _balanced_accuracy, "macro_f1": _macro_f1}


def _all_ci_metrics(k: int) -> dict[str, Any]:
    """Every score a table shows gets an interval: the two above, accuracy, and each label's precision,
    recall, F1 and label rate (``f"{kind}:{label index}"``), all on the same redraws."""
    out = {**_CI_METRICS, "accuracy": SB.accuracy}
    for i in range(k):
        for kind in SB.LABEL_METRICS:
            out[f"{kind}:{i}"] = SB.label_metric(kind, i)
    return out


#: (grading, resamples, the answered rows' ids and answers) -> (intervals, with a design effect?, groups); a cell's
#: intervals are computed once and shared by its score row and its label rows. Cleared by ``build_final_tables``.
_CELL_CACHE: dict[tuple, tuple[dict[str, tuple[Interval, float, float]], bool, int]] = {}


def _project(scored: Sequence[Mapping[str, Any]], scope: str) -> tuple[list[str], list[str], list[str]]:
    """(gold, answer, labels) of answered rows on one grading, as ``score.score_cell`` projects them."""
    if scope == SCOPE_TWO_CLASS:
        return select_two_class(scored)
    return select_scope([(r["gold_3class"], r["pred_3class"]) for r in scored], scope)


def _side(scored: Sequence[Mapping[str, Any]], scope: str) -> SB.Side | None:
    """The answered rows of one cell, ready for the post-stratified bootstrap; None when there are none."""
    gold, pred, labels = _project(scored, scope)
    if not gold:
        return None
    index = {label: i for i, label in enumerate(labels)}
    return SB.build_side([index[g] for g in gold], {"pred": [index[p] for p in pred]}, len(labels),
                         SB.attach_documents(scored))


def _cell(rows: Sequence[dict[str, Any]], scope: str, resamples: int, ci: bool = True, *,
          deff: bool = True) -> CellResult:
    """``score.score_cell``'s scores, with post-stratified cluster bootstrap intervals, groups being claims,
    TRIVIA+ / CovidQA documents, articles or papers (``n_clusters`` then counts them). An interval for every
    score (``_all_ci_metrics``); the design effect, which needs a second pass of single-statement redraws, only for
    balanced accuracy and only when ``deff`` (no table shows another)."""
    cell = score_cell(rows, scope=scope, with_ci=False, resamples=resamples)
    if not ci:
        return cell
    scored = _scored(rows)
    key = (scope, resamples, tuple((r["item_id"], r["pred_3class"]) for r in scored))
    hit = _CELL_CACHE.get(key)
    if hit is None or (deff and not hit[1]):
        side = _side(scored, scope)
        if side is None:
            return cell
        hit = (SB.interval(side, _all_ci_metrics(len(cell.labels)), resamples=resamples,
                           deff_for=("balanced_accuracy",) if deff else ()), deff, len(side.groups))
        _CELL_CACHE[key] = hit
    for name, (iv, d, n_eff) in hit[0].items():
        cell.ci[name], cell.design_effect[name], cell.effective_n[name] = iv, d, n_eff
    cell.n_clusters = hit[2]
    return cell


def _ci_text(point: float | None, iv: Interval | None, places: int = 3) -> str:
    """A score and its 95% interval, both from 0 to 1: ``0.749 [0.711, 0.787]``; the point alone when there is no
    interval (no redraw had the statements the score needs)."""
    if iv is None or not (math.isfinite(iv.lo) and math.isfinite(iv.hi)):
        return _f(point, places)
    return f"{_f(point, places)} [{_f(iv.lo, places)}, {_f(iv.hi, places)}]"


def _pct_ci_text(point: float | None, iv: Interval | None) -> str:
    """A share and its 95% interval as percentages: ``79.6% [77.9%, 81.2%]``."""
    if iv is None or not (math.isfinite(iv.lo) and math.isfinite(iv.hi)):
        return _pct(point)
    return f"{_pct(point)} [{_pct(iv.lo)}, {_pct(iv.hi)}]"


# ---------------------------------------------------------------------------------------
# the building blocks every table uses
# ---------------------------------------------------------------------------------------
def metric_rows(groups: Sequence[tuple[str, Sequence[dict[str, Any]]]], scope: str,
                resamples: int) -> tuple[list[str], list[list[str]]]:
    """One row per group: n, clusters, design effect, effective n, balanced accuracy, macro-F1 and accuracy each with
    its interval, the positive label's F1 / precision / recall (two-class gradings; their intervals are in the
    label rows), missing answers. No MCC."""
    names = GRADINGS[scope][1]
    two = scope != "S3"
    positive = names.get("1", "")
    headers = ["group", "n", "clusters", "design effect", "effective n", "balanced accuracy [95% CI]",
               "macro-F1 [95% CI]", "accuracy [95% CI]"] + (
        [f"F1 ({positive})", f"precision ({positive})", f"recall ({positive})"] if two else []) + ["missing", "note"]
    rows = []
    for label, group in groups:
        cell = _cell(group, scope, resamples)
        deff = cell.design_effect.get("balanced_accuracy")
        n_eff = cell.effective_n.get("balanced_accuracy")
        notes = []
        if cell.stratum_void:
            notes.append("VOID (over 5% missing)")
        if cell.n_scored < FEW:
            notes.append(f"few statements (n < {FEW})")
        rows.append([label, str(cell.n_scored), str(cell.n_clusters or "—"),
                     _f(deff, 2) if deff is not None and math.isfinite(deff) else "—",
                     _f(n_eff, 0) if n_eff is not None and math.isfinite(n_eff) else "—",
                     _ci_text(cell.balanced_accuracy, cell.ci.get("balanced_accuracy")),
                     _ci_text(cell.macro_f1, cell.ci.get("macro_f1")),
                     _pct_ci_text(cell.accuracy, cell.ci.get("accuracy"))]
                    + ([_f(cell.binary_f1), _f(cell.binary_precision), _f(cell.binary_recall)] if two else [])
                    + [f"{cell.n_parse_failures} ({_pct(cell.parse_failure_rate)})", "; ".join(notes)])
    return headers, rows


#: label_rows' header (pinned by test)
LABEL_ROWS_HEADERS: Final[list[str]] = ["group", "label", "statements", "said", "label rate [95% CI]",
                                        "precision [95% CI]", "recall [95% CI]", "F1 [95% CI]", "note"]


def label_rows(groups: Sequence[tuple[str, Sequence[dict[str, Any]]]], scope: str,
               resamples: int) -> tuple[list[str], list[list[str]]]:
    """One row per group and label: how many statements carry it, how often it was said, and its label rate (said /
    statements), precision, recall and F1, each with its interval. The points are ``score.label_scores``'s."""
    names = GRADINGS[scope][1]
    rows = []
    for label, group in groups:
        cell = _cell(group, scope, resamples, deff=False)
        for i, (key, value) in enumerate(label_scores(cell).items()):
            flag = "⚠️ few statements" if value["support"] < FEW else ""
            rate = value["predicted"] / value["support"] if value["support"] else float("nan")
            rows.append([label, names[key], str(value["support"]), str(value["predicted"]),
                         _ci_text(rate, cell.ci.get(f"label_rate:{i}"), 2),
                         _ci_text(value["precision"], cell.ci.get(f"precision:{i}")),
                         _ci_text(value["recall"], cell.ci.get(f"recall:{i}")),
                         _ci_text(value["f1"], cell.ci.get(f"f1:{i}")), flag])
    return list(LABEL_ROWS_HEADERS), rows


def domain_delta(rows: Sequence[dict[str, Any]], scope: str, resamples: int) -> Interval | None:
    """Balanced accuracy, scientific minus general, each arm redrawn by its own groups and keeping its own label x
    length counts (the two arms are different statements, so the bootstrap draws them independently,
    scientific first, as ``analysis.final_benchmark_stats.arm_delta`` does)."""
    sides = []
    for arm in ARMS:
        side = _side(_scored([r for r in rows if _arm(r) == arm]), scope)   # every grading keeps every statement
        if side is None:
            return None
        sides.append(side)
    g = SB.gap(sides[0], sides[1], _balanced_accuracy, resamples=resamples)
    return Interval(g["point"], g["lo"], g["hi"], g["se"])


#: the other headline scores whose domain gap T1 shows beside balanced accuracy's: name -> (words, metric)
_OTHER_GAPS: Final[dict[str, tuple[str, Any]]] = {"macro_f1": ("macro-F1", _macro_f1), "accuracy": ("accuracy", SB.accuracy)}


def other_gaps_line(rows: Sequence[dict[str, Any]], scope: str, resamples: int, what: str) -> str:
    """The domain gap in macro-F1 and in accuracy, scientific minus general, on the same redraws as the
    balanced-accuracy gap (``domain_delta``'s method). Supporting views of the primary gap, which stays balanced
    accuracy's."""
    sides = []
    for arm in ARMS:
        side = _side(_scored([r for r in rows if _arm(r) == arm]), scope)
        if side is None:
            return ""
        sides.append(side)
    parts = []
    for name, (words, fn) in _OTHER_GAPS.items():
        g = SB.gap(sides[0], sides[1], fn, resamples=resamples)
        if name == "accuracy":
            parts.append(f"{words} {100 * g['point']:+.1f} points [{100 * g['lo']:+.1f}, {100 * g['hi']:+.1f}]")
        else:
            parts.append(f"{words} {g['point']:+.3f} [{g['lo']:+.3f}, {g['hi']:+.3f}]")
    return (f"The same gap in the other two headline scores on {what}, scientific minus general, on the same kind of "
            f"redraws: {'; '.join(parts)}. They are shown beside the balanced-accuracy gap, not in its place.")


def _missing_kinds(rows: Sequence[Mapping[str, Any]]) -> str:
    kinds = Counter(r.get("failure_kind") or r.get("parse_status") or "missing" for r in rows
                    if r.get("pred_3class") not in GOLD_3CLASS)
    return ", ".join(f"{k} {v}" for k, v in sorted(kinds.items())) or "none"


# ---------------------------------------------------------------------------------------
# the context every set states
# ---------------------------------------------------------------------------------------
def _manifests(run_ids: Sequence[str | None], manifest_dir: Path) -> list[dict[str, Any]]:
    out = []
    for rid in run_ids:
        path = manifest_dir / f"{rid}.json" if rid else None
        if path is not None and path.is_file():
            out.append(json.loads(path.read_text(encoding="utf-8")))
    return out


def _is_plain(manifests: Sequence[Mapping[str, Any]]) -> bool:
    """The model's plain detector: the raw model on FB.PLAIN_CONDITION's prompt (the lenient + list prompt,
    AN). A run on the original prompt (A) is no longer the plain detector, so its domain gap is exploratory."""
    return bool(manifests) and all(m.get("prompt_condition") == FB.PLAIN_CONDITION
                                   and m.get("detector", "direct") == "direct"
                                   and not m.get("briefs") and not m.get("graphs") for m in manifests)


def _main_note(plain: bool, what: str, statement_set: str = "final") -> str:
    # The plain detectors' domain gaps are the primary results; everything else is exploratory; no correction.
    # They are measured on the big pilot; on the full benchmark every gap is exploratory.
    if statement_set != "bigpilot":
        return _FULL_MAIN.format(what=what)
    if plain:
        return (f"⭐ **Primary result, named in advance:** the domain gap on {what}, for this model's plain detector, "
                "on the big pilot (`python -m analysis.final_benchmark_main` lists every plain detector's). Every other "
                "comparison in these tables is exploratory. No correction for multiple comparisons is applied.")
    return (f"The domain gap on {what} is **exploratory** for this configuration: the primary results are the plain "
            "detectors' domain gaps on the big pilot (`python -m analysis.final_benchmark_main`).")


def _set_of(pilot: bool, bigpilot: bool) -> str:
    """The statement set a report is made on: ``pilot``, ``bigpilot`` or ``final``."""
    if pilot and bigpilot:
        raise ValueError("a report is made on ONE statement set: the final-benchmark pilot or the big pilot")
    return "pilot" if pilot else "bigpilot" if bigpilot else "final"


#: The opening note each statement set's T1 carries (none on the full benchmark).
_SET_NOTE: Final[dict[str, list[str]]] = {"pilot": [_PILOT_NOTE, ""], "bigpilot": [_BIGPILOT_NOTE, ""], "final": []}


def _sd_block(manifests: Sequence[Mapping[str, Any]], keys: tuple[str, ...], sd_config: str | None) -> list[str]:
    from analysis.mirror_pilot_sd import configuration_for, sd_lines

    if sd_config is None and not manifests:
        return ["**Run-to-run variation, from the mirrored pilot.** This run's manifest is not on disk, so its "
                "configuration cannot be looked up among the pilot's three-run series."]
    name = sd_config if sd_config is not None else configuration_for(manifests[0])
    return sd_lines(name, keys)


# ---------------------------------------------------------------------------------------
# T1
# ---------------------------------------------------------------------------------------
def _base_rates_three(rows: Sequence[dict[str, Any]]) -> str:
    out = []
    for label, group in [*((a, g) for a, g in _by_arm(rows)), *((_part_name(p), g) for p, g in _by_part(rows))]:
        c = Counter(r["gold_3class"] for r in group)
        n = len(group)
        out.append([label, str(n), *(f"{c[k]} ({_pct(c[k] / n)})" for k in GOLD_3CLASS)])
    return _table(["arm or source part", "statements", "supported", "contradicted", "not mentioned"], out)


def _base_rates_two(rows: Sequence[dict[str, Any]]) -> str:
    out = []
    for label, group in [*((a, g) for a, g in _by_arm(rows)), *((_part_name(p), g) for p, g in _by_part(rows))]:
        n = len(group)
        unsupported = sum(r["gold_binary"] == 1 for r in group)
        out.append([label, str(n), f"{n - unsupported} ({_pct((n - unsupported) / n)})",
                    f"{unsupported} ({_pct(unsupported / n)})"])
    return _table(["arm or source part", "statements", "supported", "unsupported"], out)


def t1_three(rows: Sequence[dict[str, Any]], resamples: int, manifests: Sequence[Mapping[str, Any]],
             sd_config: str | None, pilot: bool = False, bigpilot: bool = False,
             subset: Subset | None = None) -> str:
    plain = _is_plain(manifests)
    statement_set = _set_of(pilot, bigpilot)
    n_sci, n_gen = (sum(1 for r in rows if _arm(r) == arm) for arm in ARMS)
    what = (f"The **three-class version**: {n_sci:,} scientific and {n_gen:,} general statements" if subset is None
            else f"The **three-class version** of this subset: the {len(rows):,} of its {len(subset.ids):,} statements "
                 f"that are in the benchmark's three-class version, {n_sci:,} scientific and {n_gen:,} general")
    parts = ["# T1 — Main (three-class version)\n", _PRELIM, "", *_set_note(statement_set, subset),
             f"{what}, every one with a three-class gold label. Every statement is graded two ways from the same "
             "verdicts, and every grading keeps every statement:", ""]
    for scope in THREE_SET_GRADINGS:
        parts.append(f"- **{GRADINGS[scope][0]}**")
    parts += ["", "Balanced accuracy (the mean of each label's recall) is the headline score; macro-F1 averages each "
              "label's F1 with equal weight. Both are equal-weight scores, so a common label cannot carry them.", ""]
    for scope in THREE_SET_GRADINGS:
        parts += [f"## {GRADINGS[scope][0][0].upper() + GRADINGS[scope][0][1:]}", ""]
        headers, body = metric_rows(_by_arm(rows), scope, resamples)
        parts += [_table(headers, body), ""]
        headers, body = label_rows(_by_arm(rows), scope, resamples)
        parts += ["Each label, per arm:", "", _table(headers, body), ""]
    delta = domain_delta(rows, "S3", resamples)
    parts += ["## The domain gap on the headline", ""]
    if delta is not None:
        parts += [f"Balanced accuracy on three classes (supported / contradicted / not mentioned), **scientific minus "
                  f"general: {delta.point:+.3f} [{delta.lo:+.3f}, {delta.hi:+.3f}]**. The two arms are different "
                  "statements, so each is redrawn by its own groups and keeps its own label × length counts.", "",
                  other_gaps_line(rows, "S3", resamples, "three classes"), "",
                  _main_note(plain, "the headline", "subset") if subset is not None
                  else _PILOT_MAIN if pilot else _main_note(plain, "the headline", statement_set), ""]
    elif subset is not None:
        parts += [_no_gap_line(rows), ""]
    parts += ["## Base rates", "", _base_rates_three(rows), "",
              "## Split by source part (exploratory)", "",
              "Every source part on each grading, with its own interval. Parts of one arm are not a "
              "domain contrast: they differ in task, document and length.", ""]
    for scope in THREE_SET_GRADINGS:
        headers, body = metric_rows([(_part_name(p), g) for p, g in _by_part(rows)], scope, resamples)
        parts += [f"**{GRADINGS[scope][0]}**", "", _table(headers, body), ""]
    headers, body = label_rows([(_part_name(p), g) for p, g in _by_part(rows)], "S3", resamples)
    parts += ["Each label, per source part (three classes):", "", _table(headers, body), ""]
    parts += ["## Missing answers", "", "Excluded from every score above and counted here (a refusal, a time-limit "
              f"skip or an unreadable answer is never a label): {_missing_kinds(rows)}.", ""]
    parts += (_NO_SD if subset is not None else _sd_block(manifests, ("ba3", "macro3", "acc3"), sd_config)) + [""]
    return "\n".join(parts) + "\n"


def t1_complete(rows: Sequence[dict[str, Any]], resamples: int, manifests: Sequence[Mapping[str, Any]],
                sd_config: str | None, pilot: bool = False, bigpilot: bool = False,
                subset: Subset | None = None) -> str:
    plain = _is_plain(manifests)
    statement_set = _set_of(pilot, bigpilot)
    n_cap = sum(1 for r in rows if r["benchmark"] == "cap")
    # A subset's statements are "this subset", never every statement of the set it is drawn from
    whose = ("this subset" if subset is not None
             else "the " + {"pilot": "pilot", "bigpilot": "big pilot"}.get(statement_set, "benchmark"))
    parts = ["# T1 — Main (complete version)\n", _PRELIM, "", *_set_note(statement_set, subset),
             f"The **complete version**: every statement of {whose}, "
             f"{sum(1 for r in rows if _arm(r) == 'scientific'):,} scientific (CAP's {n_cap} answers included) and "
             f"{sum(1 for r in rows if _arm(r) == 'general'):,} general. It is graded ONE way: "
             f"**{GRADINGS[SCOPE_TWO_CLASS][0]}**. Contradicted and not mentioned both count as unsupported; a CAP "
             "answer counts as unsupported when CAP marks a factual mistake in it.", "",
             "⚠️ **This headline measures something different from the three-class version's.** That one tells "
             "the three labels apart (supported / contradicted / not mentioned); this one asks only supported vs. "
             "unsupported. CAP's labels cannot say whether a mistaken answer contradicts its paper or adds something "
             "the paper never mentions, so nothing finer can be scored here.", "",
             "## By arm", ""]
    headers, body = metric_rows(_by_arm(rows), SCOPE_TWO_CLASS, resamples)
    parts += [_table(headers, body), ""]
    headers, body = label_rows(_by_arm(rows), SCOPE_TWO_CLASS, resamples)
    parts += ["Each label, per arm:", "", _table(headers, body), ""]
    delta = domain_delta(rows, SCOPE_TWO_CLASS, resamples)
    parts += ["## The domain gap", ""]
    if delta is not None:
        parts += [f"Balanced accuracy, supported vs. unsupported over every statement, **scientific minus general: "
                  f"{delta.point:+.3f} [{delta.lo:+.3f}, {delta.hi:+.3f}]**, each arm redrawn by its own groups and "
                  "keeping its own label × length counts.",
                  "", other_gaps_line(rows, SCOPE_TWO_CLASS, resamples, "two classes"),
                  "", _main_note(plain, "the two-class score", "subset") if subset is not None
                  else _PILOT_MAIN if pilot else _main_note(plain, "the two-class score", statement_set), ""]
    elif subset is not None:
        parts += [_no_gap_line(rows), ""]
    parts += ["## Base rates", "", _base_rates_two(rows), "",
              "## By source part (exploratory)", ""]
    groups = [(_part_name(p), g) for p, g in _by_part(rows)]
    headers, body = metric_rows(groups, SCOPE_TWO_CLASS, resamples)
    parts += [_table(headers, body), ""]
    headers, body = label_rows(groups, SCOPE_TWO_CLASS, resamples)
    parts += ["Each label, per source part:", "", _table(headers, body), ""]
    parts += ["## Missing answers", "", f"Excluded from every score above and counted here: {_missing_kinds(rows)}.", ""]
    # the two-label version's own scores: balanced accuracy, macro-F1, accuracy and binary F1
    parts += (_NO_SD if subset is not None
              else _sd_block(manifests, ("two_class", "macro2", "acc2", "binary_f1"), sd_config)) + [""]
    return "\n".join(parts) + "\n"


# ---------------------------------------------------------------------------------------
# T2 — CovidQA against TRIVIA+ weighted to CovidQA's label x length mix
# ---------------------------------------------------------------------------------------
_T2_TITLE: Final[str] = "CovidQA vs. weighted TRIVIA+"
#: The two sides, by ``strata.arm_source``: CovidQA (scientific arm) and the whole general arm (TRIVIA+ without
#: CovidQA), in both versions; the version decides only the grading.
_T2_TARGET: Final[str] = "covidqa"
_T2_POOL: Final[str] = "triviaplus_general"
_T2_KEYS: Final[tuple[str, str]] = ("balanced_accuracy", "macro_f1")
_T2_KEY_WORDS: Final[dict[str, str]] = {"balanced_accuracy": "Balanced accuracy", "macro_f1": "Macro-F1"}
#: The versions in the order the bootstrap stores them, and each one's grading.
_T2_ORDER: Final[tuple[str, str]] = ("three_class", "complete")
_T2_SCOPE: Final[dict[str, str]] = {"three_class": "S3", "complete": SCOPE_TWO_CLASS}
_NC: Final[int] = len(GOLD_3CLASS)


@dataclass
class _T2Side:
    """One side's statements counted per cell (gold label x length step, gold-major: ``gold * 9 + step``) and
    answer, as ``analysis.domain_gap_least_exposed`` counts its sides."""

    name: str
    statements: list[dict[str, Any]]     # every statement of the side, answered or not
    rows: list[dict[str, Any]]           # the answered ones (an answer among the three labels)
    cell_of_row: np.ndarray              # each answered row's cell
    groups: list[np.ndarray]             # answered rows per cluster, first-appearance order
    counts: np.ndarray                   # per cluster: answered statements per (cell, answer)
    items: np.ndarray                    # per answered statement: the same, one row each (statement redraws)

    def cells(self, mult: np.ndarray | None = None, *, by_statement: bool = False) -> np.ndarray:
        base = self.items if by_statement else self.counts
        x = base.sum(axis=0) if mult is None else mult @ base
        return np.asarray(x, dtype=float).reshape(_NC * len(STEPS), _NC)


def _cell_index(row: Mapping[str, Any]) -> int:
    return GOLD_3CLASS.index(row["gold_3class"]) * len(STEPS) + STEPS.index(row["strata"]["arm_step"])


def _two_class(m3: np.ndarray) -> np.ndarray:
    """The complete version's 2x2 (gold supported / unsupported x said supported / unsupported) from a 3x3 over
    ``GOLD_3CLASS``: contradicted and not mentioned are unsupported, as ``gold_binary`` and ``select_two_class`` read
    them (checked against both on every side built)."""
    assert GOLD_3CLASS[0] == "supported"
    return np.array([[m3[0, 0], m3[0, 1:].sum()], [m3[1:, 0].sum(), m3[1:, 1:].sum()]])


def _t2_metrics(m: np.ndarray) -> dict[str, float]:
    """Balanced accuracy, macro-F1 and accuracy of a (weighted) confusion matrix, through ``src.score``'s functions."""
    total = float(m.sum())
    return {"balanced_accuracy": _balanced_accuracy(m), "macro_f1": _macro_f1(m),
            "accuracy": float(np.trace(m)) / total if total else float("nan")}


def _t2_side(name: str, statements: Sequence[Mapping[str, Any]]) -> _T2Side:
    for r in statements:
        two_class_gold(dict(r))      # gold_binary must follow gold_3class; a disagreeing row is corrupt
    statements = SB.attach_documents(statements)       # both sides are redrawn by document
    rows = [dict(r) for r in statements if r.get("pred_3class") in GOLD_3CLASS]
    cell = np.asarray([_cell_index(r) for r in rows], dtype=np.int64)
    pred = np.asarray([GOLD_3CLASS.index(r["pred_3class"]) for r in rows], dtype=np.int64)
    width = _NC * len(STEPS) * _NC
    flat = cell * _NC + pred
    groups = _cluster_groups([SB.group_key(r) for r in rows])     # CovidQA and TRIVIA+ by document
    counts = np.zeros((len(groups), width))
    for c, members in enumerate(groups):
        counts[c] = np.bincount(flat[members], minlength=width)
    items = np.zeros((len(rows), width))
    items[np.arange(len(rows)), flat] = 1.0
    side = _T2Side(name=name, statements=[dict(r) for r in statements], rows=rows, cell_of_row=cell, groups=groups,
                   counts=counts, items=items)
    if rows:     # unit weights: the cell route must give src.score's own numbers on the statement lists
        gold2, pred2, labels2 = select_two_class(rows)
        m3 = confusion_of(side.cells(), len(STEPS))
        for m, (g, p, labels) in ((m3, ([r["gold_3class"] for r in rows], [r["pred_3class"] for r in rows],
                                        list(GOLD_3CLASS))),
                                  (_two_class(m3), (gold2, pred2, labels2))):
            if not np.array_equal(m, _confusion(g, p, labels)):
                raise AssertionError(f"T2 {name}: the cell route's confusion matrix differs from src.score's")
            ref, mine = _metrics(g, p, labels), _t2_metrics(m)
            for key in (*_T2_KEYS, "accuracy"):
                if not (math.isclose(mine[key], ref[key], rel_tol=0, abs_tol=1e-12)
                        or (math.isnan(mine[key]) and math.isnan(ref[key]))):
                    raise AssertionError(f"T2 {name} {key}: cell route {mine[key]} != src.score {ref[key]}")
    return side


def _t2_analyses(cc: _T2Side, tp: _T2Side) -> dict[str, list[int]]:
    """Every comparison's cells (gold-major): all lengths, each length step, each of T7's three groups. T7's groups
    are taken as unions of whole steps, so a step that straddles one of their limits is refused."""
    nb = len(STEPS)
    group_of: dict[str, set[str]] = {}
    for r in (*cc.statements, *tp.statements):
        group_of.setdefault(r["strata"]["arm_step"], set()).add(_paper_group(r))
    split = sorted(s for s, g in group_of.items() if len(g) > 1)
    if split:
        raise ValueError(f"T2: length step(s) {split} straddle a limit of T7's three groups")
    out = {"all": [g * nb + s for g in range(_NC) for s in range(nb)]}
    out |= {f"step:{step}": [g * nb + s for g in range(_NC)] for s, step in enumerate(STEPS)}
    for key, *_ in PAPER_GROUPS:
        steps = [s for s, step in enumerate(STEPS) if group_of.get(step) == {key}]
        if steps:
            out[f"group:{key}"] = [g * nb + s for g in range(_NC) for s in steps]
    return out


def _t2_pair(x_cc: np.ndarray, x_tp: np.ndarray, n_bands: int
             ) -> tuple[np.ndarray, np.ndarray, np.ndarray] | None:
    """(CovidQA's 3x3, TRIVIA+'s 3x3 weighted to CovidQA's cell shares, the weights), or ``None`` when a CovidQA cell
    has no TRIVIA+ statement or either side has none: ``analysis.domain_gap_least_exposed``'s rule (``weights_to``)."""
    w = weights_to(x_cc, x_tp)
    if w is None:
        return None
    return confusion_of(x_cc, n_bands), confusion_of(x_tp, n_bands, w), w


def _t2_draw_row(got: tuple[np.ndarray, np.ndarray, np.ndarray]) -> np.ndarray:
    """(version, side, score): both versions' balanced accuracy and macro-F1, CovidQA then weighted TRIVIA+."""
    out = np.empty((len(_T2_ORDER), 2, len(_T2_KEYS)))
    for v, version in enumerate(_T2_ORDER):
        for s, m in enumerate(got[:2]):
            mv = m if version == "three_class" else _two_class(m)
            out[v, s] = _balanced_accuracy(mv), _macro_f1(mv)
    return out


@dataclass
class _T2Result:
    cc: _T2Side
    tp: _T2Side
    analyses: dict[str, list[int]]
    #: key -> (CovidQA cells, TRIVIA+ cells, (CovidQA 3x3, weighted TRIVIA+ 3x3, weights) or None); only lengths
    #: holding a CovidQA statement with an answer
    points: dict[str, tuple[np.ndarray, np.ndarray, tuple[np.ndarray, np.ndarray, np.ndarray] | None]]
    draws: dict[str, np.ndarray]         # key -> (redraw, version, side, score); NaN where the redraw was skipped
    item_draws: np.ndarray               # all lengths, single statements redrawn: (redraw, version, side) BA
    skipped: Counter
    resamples: int
    seed: int
    outside_three: list[dict[str, Any]]  # general statements the three-class version leaves out (all used here)
    target_outside_three: int


def _t2_compute(rows: Sequence[Mapping[str, Any]], three_ids: set[str], *, resamples: int,
                seed: int = SEED) -> _T2Result | str:
    """CovidQA against TRIVIA+ weighted to CovidQA's label x length mix, by ``analysis.domain_gap_least_exposed``'s
    method: weights per cell from the answered statements, recomputed in every cluster redraw (CovidQA's first, then
    TRIVIA+'s), a redraw that leaves a CovidQA cell with no TRIVIA+ statement skipped and counted. Both versions'
    gradings from the same redraws. The reason, as text, when there is nothing to compare."""
    target = [r for r in rows if r["strata"]["arm_source"] == _T2_TARGET]
    pool = [r for r in rows if r["strata"]["arm_source"] == _T2_POOL]
    if not target or not pool:
        return (f"This report holds {len(target):,} CovidQA and {len(pool):,} general-arm (TRIVIA+) statements; the "
                "comparison needs both.")
    cc, tp = _t2_side("CovidQA", target), _t2_side("TRIVIA+", pool)
    analyses = _t2_analyses(cc, tp)
    full_cc, full_tp = cc.cells(), tp.cells()
    points = {}
    for key, cells in analyses.items():
        x_c, x_t = full_cc[cells], full_tp[cells]
        if not x_c.sum():
            continue                     # no CovidQA statement with an answer here: no row
        got = _t2_pair(x_c, x_t, len(cells) // _NC)
        if got is not None:              # the weighted side must carry CovidQA's cell shares exactly
            n_c, n_t = x_c.sum(axis=1), x_t.sum(axis=1)
            if not np.allclose(n_t * got[2] / (n_t * got[2]).sum(), n_c / n_c.sum(), rtol=0, atol=1e-12):
                raise AssertionError(f"T2 {key}: the weighted TRIVIA+ does not carry CovidQA's cell shares")
        points[key] = (x_c, x_t, got)
    if "all" not in points:
        return "No CovidQA statement has an answer in this run."
    if points["all"][2] is None:
        x_c, x_t, _ = points["all"]
        lacking = [f"{GRADINGS['S3'][1][GOLD_3CLASS[c // len(STEPS)]]} `{STEPS[c % len(STEPS)]}`"
                   for c in range(len(x_c)) if x_c[c].sum() and not x_t[c].sum()]
        return ("CovidQA has answered statements in label-and-length group(s) where no TRIVIA+ statement has an "
                f"answer ({', '.join(lacking)}), so TRIVIA+ cannot be weighted to its mix.")
    keys = [k for k, (_, _, got) in points.items() if got is not None]
    draws = {k: np.full((resamples, len(_T2_ORDER), 2, len(_T2_KEYS)), np.nan) for k in keys}
    skipped: Counter = Counter()
    rng = np.random.default_rng(seed)
    for i in range(resamples):
        m_cc = draw(rng, len(cc.groups))          # CovidQA first, then TRIVIA+: arm_delta's order
        m_tp = draw(rng, len(tp.groups))
        x_cc, x_tp = cc.cells(m_cc), tp.cells(m_tp)
        for k in keys:
            got = _t2_pair(x_cc[analyses[k]], x_tp[analyses[k]], len(analyses[k]) // _NC)
            if got is None:
                skipped[k] += 1
                continue
            draws[k][i] = _t2_draw_row(got)
    item_draws = np.full((resamples, len(_T2_ORDER), 2), np.nan)
    rng = np.random.default_rng(seed)
    cells = analyses["all"]
    for i in range(resamples):                    # single statements redrawn: the design effect's denominator
        m_cc = draw(rng, len(cc.rows))
        m_tp = draw(rng, len(tp.rows))
        got = _t2_pair(cc.cells(m_cc, by_statement=True)[cells], tp.cells(m_tp, by_statement=True)[cells],
                       len(cells) // _NC)
        if got is not None:
            item_draws[i] = _t2_draw_row(got)[:, :, 0]
    return _T2Result(cc=cc, tp=tp, analyses=analyses, points=points, draws=draws, item_draws=item_draws,
                     skipped=skipped, resamples=resamples, seed=seed,
                     outside_three=[r for r in tp.statements if r["item_id"] not in three_ids],
                     target_outside_three=sum(1 for r in cc.statements if r["item_id"] not in three_ids))


def _t2_interval(values: np.ndarray) -> tuple[float, float]:
    v = values[np.isfinite(values)]
    if not v.size:
        return float("nan"), float("nan")
    lo, hi = np.percentile(v, [2.5, 97.5])
    return float(lo), float(hi)


def _t2_deff(cluster: np.ndarray, item: np.ndarray) -> float:
    """``score.bootstrap_metric``'s design effect: (standard error over cluster redraws / over statement redraws)^2."""
    c, i = cluster[np.isfinite(cluster)], item[np.isfinite(item)]
    if c.size < 2 or i.size < 2:
        return float("nan")
    se_c, se_i = float(c.std(ddof=1)), float(i.std(ddof=1))
    if se_i == 0.0:
        return 1.0 if se_c == 0.0 else float("inf")
    return (se_c / se_i) ** 2


def _ci(point: float, lo: float, hi: float, signed: bool = False) -> str:
    if not all(math.isfinite(x) for x in (point, lo, hi)):
        return "—" if not math.isfinite(point) else (f"{point:+.3f}" if signed else _f(point))
    return f"{point:+.3f} [{lo:+.3f}, {hi:+.3f}]" if signed else f"{_f(point)} [{_f(lo)}, {_f(hi)}]"


def _wn(x: float) -> str:
    """A weighted count of statements."""
    return f"{x:,.1f}"


def _t2_length_name(key: str) -> str:
    if key == "all":
        return "**all lengths**"
    kind, name = key.split(":", 1)
    return f"`{name}`" if kind == "step" else next(label for k, label, *_ in PAPER_GROUPS if k == name)


def t2_warning(res: _T2Result) -> str:
    """The one warning line at the top of the big pilot's T2, every number read from the run: the contradicted
    CovidQA statements with an answer it rests on, all CovidQA statements answered, their documents, and the redraws
    skipped because a CovidQA group had no TRIVIA+ statement in them."""
    contradicted = sum(1 for r in res.cc.rows if r["gold_3class"] == "contradicted")
    documents = len({SB.group_key(r) for r in res.cc.rows})
    skipped = res.skipped["all"]
    return (f"> ⚠️ **Read the interval, not the point estimate.** On the big pilot this comparison rests on "
            f"**{contradicted:,} contradicted CovidQA statement{'s' if contradicted != 1 else ''} with an answer** "
            f"({len(res.cc.rows):,} CovidQA statements answered in all, on {documents:,} documents), and "
            f"{skipped:,} of {res.resamples:,} bootstrap redraws ({100 * skipped / res.resamples:.1f}%) were skipped "
            "because they left a CovidQA group with no TRIVIA+ statement.")


def t2_covidqa(res: _T2Result | str, version: str, *, warning: bool = False) -> str:
    """T2 of either version: CovidQA against TRIVIA+ weighted to CovidQA's label x length mix. ``warning``
    (the big pilot): one line at the top saying how little the comparison rests on (``t2_warning``)."""
    if isinstance(res, str):
        return _stub("T2", _T2_TITLE, version, res)
    three = version == "three_class"
    v = _T2_ORDER.index(version)
    names = GRADINGS[_T2_SCOPE[version]][1]
    labels = list(GOLD_3CLASS) if three else ["0", "1"]
    as_version = (lambda m: m) if three else _two_class
    nb = len(STEPS)
    x_c, x_t, (m_cc3, m_tp3, w) = res.points["all"]
    n_c, n_t = x_c.sum(axis=1), x_t.sum(axis=1)
    used = n_c > 0                                   # CovidQA's groups: weight above 0 there, 0 everywhere else
    w_count = np.where(used, n_c / np.where(n_t > 0, n_t, 1.0), 0.0)
    if not np.allclose(w_count[used], w[used] * n_c.sum() / n_t.sum(), rtol=0, atol=1e-12):
        raise AssertionError("T2: the shown weights are not the ones used")
    # shown on CovidQA's scale (the weights above: weighted, TRIVIA+ counts as many statements as CovidQA);
    # weights_to's scale differs by one factor, which no score depends on
    on_scale = confusion_of(x_t, nb, w_count)
    if any(not math.isclose(a, b, rel_tol=0, abs_tol=1e-12) for a, b in zip(
            _t2_metrics(on_scale).values(), _t2_metrics(m_tp3).values())):
        raise AssertionError("T2: the weights' scale moved a score")
    m_tp3 = on_scale
    m_cc, m_tp = as_version(m_cc3), as_version(m_tp3)
    m_tp_raw = as_version(confusion_of(x_t * used[:, None], nb))
    n_tp_used = int(n_t[used].sum())
    ess = kish(x_t, w)
    nm_cc = sum(1 for r in res.cc.statements if r["gold_3class"] == "not_mentioned")

    parts = [f"# T2 — {_T2_TITLE} ({VERSION_NAMES[version]})\n", *([t2_warning(res), ""] if warning else []),
             _PRELIM, "",
             "CovidQA's statements are TRIVIA+'s own COVID-19 questions, whose answers are checked against a scientific "
             "article; the general arm is the rest of TRIVIA+. Side by side they compare a scientific and a general "
             "domain inside one benchmark and one kind of task. The two differ a lot in labels and lengths, so TRIVIA+ "
             "is weighted to CovidQA's mix first. This comparison is **exploratory**: it is not one of the main "
             "comparisons named in advance.", "",
             "**How TRIVIA+ is weighted.** Statements are grouped by gold label and length step (the source's length "
             "in characters, in T10's nine groups). A TRIVIA+ statement's weight is the number of CovidQA statements "
             "in its group divided by the number of TRIVIA+ statements in it, so, weighted, TRIVIA+ has exactly "
             "CovidQA's mix of labels and lengths and counts as many statements as CovidQA. A group CovidQA does not "
             "have gets weight 0. Both counts take only statements with an answer, and every bootstrap redraw counts "
             "its groups again, so the weights are recomputed in every redraw. **Kish's effective sample size**, "
             "(Σw)² / Σw², says how many equally weighted statements the weighted TRIVIA+ is worth: unequal weights "
             "carry less information than as many equal ones.", ""]
    if three and not nm_cc:
        parts += ["**No not-mentioned statements.** CovidQA has none, so TRIVIA+'s not-mentioned statements get weight "
                  "0 and the comparison covers supported and contradicted statements only. An answer of \"not "
                  "mentioned\" still counts, as a wrong answer. Balanced accuracy and macro-F1 average only over the "
                  "labels that occur in the gold labels (as `src/score.py` computes them in every table), so here over "
                  "supported and contradicted: a \"not mentioned\" answer lowers the recall of the statement's real "
                  "label, and \"not mentioned\" itself has no recall or F1 and enters neither average.", ""]
    elif three:
        parts += ["**Not-mentioned statements** are weighted like the others; balanced accuracy and macro-F1 average "
                  "over the labels that occur in the gold labels (as `src/score.py` computes them in every table).", ""]
    if three:
        outside_steps = sorted({r["strata"]["arm_step"] for r in res.outside_three}, key=STEPS.index)
        parts += [f"**All of TRIVIA+.** The weighted side is all {len(res.tp.statements):,} statements of the "
                  f"general arm, including the {len(res.outside_three):,} that the three-class version leaves out "
                  f"(in {', '.join(f'`{s}`' for s in outside_steps)}). The three-class version drops them only so "
                  "that, once CAP's answers are gone, each length band holds the same share of both arms; they carry "
                  "three-class gold labels, every run of the complete files includes them, and here the weights set "
                  "the length mix, so they are used. "
                  + ("Every CovidQA statement is in the three-class version." if not res.target_outside_three else
                     f"{res.target_outside_three:,} CovidQA statement(s) outside the three-class version are used "
                     "too."), ""]
    else:
        parts += [("**Graded on two classes**, supported vs. unsupported, from each statement's `gold_binary`. "
                   + ("CovidQA has no not-mentioned statements, so TRIVIA+'s get weight 0 and an unsupported "
                      "statement here is always a contradicted one. " if not nm_cc else "")
                   + "An answer of \"not mentioned\" counts as \"unsupported\": right on a contradicted statement, "
                   "wrong on a supported one. "
                   + ("Both classes occur on both sides, so balanced accuracy and macro-F1 average over both."
                      if (m_cc.sum(axis=1) > 0).all() else "Balanced accuracy and macro-F1 average over the classes "
                      "that occur in the gold labels (as `src/score.py` computes them in every table).")), "",
                  f"**All of TRIVIA+.** The weighted side is all {len(res.tp.statements):,} statements of the general "
                  "arm.", ""]

    # --- the weights ------------------------------------------------------------------
    parts += ["## How TRIVIA+ is weighted", "", "Statements with an answer, per label-and-length group.", ""]
    body = []
    for s, step in enumerate(STEPS):
        for g, label in enumerate(GOLD_3CLASS):
            c = g * nb + s
            if used[c]:
                body.append([f"`{step}`", GRADINGS["S3"][1][label], f"{int(n_c[c]):,}", f"{int(n_t[c]):,}",
                             f"{w_count[c]:.3f}"])
    other = (~used) & (n_t > 0)
    body.append([f"the other {int(other.sum())} groups", "—", "0", f"{int(n_t[other].sum()):,}", "0"])
    parts += [_table(["length step", "label", "CovidQA", "TRIVIA+", "weight on each TRIVIA+ statement"], body), "",
              f"Weighted, the {n_tp_used:,} TRIVIA+ statements in CovidQA's groups count as "
              f"{_wn(float(w_count @ n_t))} statements, CovidQA's {int(n_c.sum()):,}. Their effective sample size is "
              f"{ess:,.0f}; the largest weight is {w_count[used].max() / w_count[used].min():,.1f} times the "
              "smallest.", ""]

    # --- the two sides ----------------------------------------------------------------
    clusters_cc = len({SB.group_key(r) for r in res.cc.rows})
    clusters_tp = len({SB.group_key(r) for r, c in zip(res.tp.rows, res.tp.cell_of_row) if used[c]})
    missing_cc = [r for r in res.cc.statements if r.get("pred_3class") not in GOLD_3CLASS]
    missing_tp = [r for r in res.tp.statements if r.get("pred_3class") not in GOLD_3CLASS and used[_cell_index(r)]]
    all_draws = res.draws["all"]
    side_rows = []
    for s, (name, m, n, clusters, eff, missing) in enumerate((
            ("CovidQA", m_cc, int(n_c.sum()), clusters_cc, "—", missing_cc),
            ("TRIVIA+, weighted", m_tp, n_tp_used, clusters_tp, f"{ess:,.0f}", missing_tp))):
        ba = _balanced_accuracy(m)
        deff = _t2_deff(all_draws[:, v, s, 0], res.item_draws[:, v, s])
        side_rows.append([name, f"{n:,}", f"{clusters:,}", eff, _f(deff, 2) if math.isfinite(deff) else "—",
                          _ci(ba, *_t2_interval(all_draws[:, v, s, 0])), _f(_macro_f1(m)),
                          f"{len(missing)} ({_missing_kinds(missing)})" if missing else "0"])
    parts += ["## The two sides", "",
              f"Graded on {GRADINGS[_T2_SCOPE[version]][0].split(' (')[0]}. Statements and documents (the groups "
              "the bootstrap redraws) counted where the comparison uses them; missing answers are left out of every "
              "score and counted in the last column. The **design effect** is how much more balanced accuracy varies "
              "when whole documents are redrawn than when single statements are (the ratio of the two variances).", "",
              _table(["side", "statements", "documents", "effective size", "design effect",
                      "balanced accuracy [95% CI]", "macro-F1", "missing answers"], side_rows), ""]
    label_body = []
    for name, m, raw in (("CovidQA", m_cc, m_cc), ("TRIVIA+, weighted", m_tp, m_tp_raw)):
        sc = scores(m, labels)
        weighted = m is not raw
        for i, lab in enumerate(labels):
            if not m[i].sum():
                continue
            gold_n = f"{_wn(m[i].sum())} ({int(raw[i].sum()):,})" if weighted else f"{int(m[i].sum()):,}"
            said_n = f"{_wn(m[:, i].sum())} ({int(raw[:, i].sum()):,})" if weighted else f"{int(m[:, i].sum()):,}"
            label_body.append([name, names[lab], gold_n, said_n, _f(sc[f"{lab}:precision"]),
                               _f(sc[f"{lab}:recall"]), _f(sc[f"{lab}:f1"])])
    absent = [names[lab] for i, lab in enumerate(labels) if not m_cc[i].sum() and not m_tp[i].sum()]
    parts += ["Each label, from the (weighted) confusion matrix; TRIVIA+'s counts are weighted, its raw statements in "
              "brackets:", "",
              _table(["side", "label", "statements", "said", "precision", "recall", "F1"], label_body), ""]
    if absent:
        parts += [f"{', '.join(absent).capitalize()}: no gold statement on either side, so no recall or F1 (how often "
                  "it was said is in the confusion table below).", ""]

    # --- the gap ----------------------------------------------------------------------
    gap_body = []
    for j, key in enumerate(_T2_KEYS):
        a, b = _t2_metrics(m_cc)[key], _t2_metrics(m_tp)[key]
        gap_body.append([_T2_KEY_WORDS[key], _f(a), _f(b),
                         _ci(a - b, *_t2_interval(all_draws[:, v, 0, j] - all_draws[:, v, 1, j]), signed=True)])
    parts += ["## The gap", "", "CovidQA minus the weighted TRIVIA+, with the 95% interval of the redrawn gaps.", "",
              _table(["score", "CovidQA", "TRIVIA+, weighted", "CovidQA minus TRIVIA+ [95% CI]"], gap_body), ""]
    if res.skipped["all"]:
        parts += [f"{res.skipped['all']:,} of {res.resamples:,} redraws left a CovidQA group with no TRIVIA+ "
                  "statement and were skipped.", ""]

    # --- confusion and abstention -----------------------------------------------------
    parts += ["## Confusion and the abstention check", "",
              "Gold labels in rows, answers in columns; each cell is the share of its row, with the statements behind "
              "it in brackets (TRIVIA+: weighted shares, raw statements).", ""]
    said = 2 if three else 1                         # "not mentioned" / "unsupported"
    abst_body = []
    for name, m, raw in (("CovidQA", m_cc, m_cc), ("TRIVIA+, weighted", m_tp, m_tp_raw)):
        body = []
        for i, lab in enumerate(labels):
            total = m[i].sum()
            body.append([f"gold {names[lab]}",
                         *(f"{_pct(m[i, j] / total) if total else '—'} ({int(raw[i, j]):,})" for j in range(len(labels))),
                         f"{_wn(total)} ({int(raw[i].sum()):,})" if m is not raw else f"{int(total):,}"])
        parts += [f"**{name}**", "",
                  _table(["", *(f"said {names[lab]}" for lab in labels), "statements"], body), ""]
        n = m.sum()
        gold_share, said_share = m[said].sum() / n, m[:, said].sum() / n
        abst_body.append([name, names[labels[said]], _pct(gold_share), _pct(said_share),
                          _f(said_share / gold_share, 2) if gold_share else "—"])
    parts += [f"The abstention check: the share answered \"{names[labels[said]]}\" beside the share whose gold label "
              "is that." + (" No gold label here is not mentioned, so the ratio has nothing to divide by; the said share "
                            "is the share of wrong \"not mentioned\" answers." if three and not nm_cc else ""), "",
              _table(["side", "label", "gold share", "said share", "said / gold"], abst_body), ""]

    # --- by length --------------------------------------------------------------------
    order = ([f"step:{s}" for s in STEPS] + [f"group:{k}" for k, *_ in PAPER_GROUPS] + ["all"])
    shown = [k for k in order if k in res.points]
    absent_len = [_t2_length_name(k) for k in order if k in res.analyses and k not in res.points and k != "all"]
    absent_len += [label for k, label, *_ in PAPER_GROUPS if f"group:{k}" not in res.analyses]
    parts += ["## By length", "",
              "The same scores in each of T10's length groups and T7's three groups, TRIVIA+ weighted to CovidQA's "
              f"label mix inside each (its groups' own weights). A row under {FEW} CovidQA statements is flagged."
              + (f" No CovidQA statement with an answer is in {', '.join(absent_len)}, so those have no row."
                 if absent_len else ""), ""]
    for j, key in enumerate(_T2_KEYS):
        body = []
        for k in shown:
            xc, xt, got = res.points[k]
            n_cq = int(xc.sum())
            if got is None:
                body.append([_t2_length_name(k), f"{n_cq:,} / —", "—", "—", "—",
                             "not computed: a CovidQA group here has no TRIVIA+ statement", ""])
                continue
            mc, mt = as_version(got[0]), as_version(got[1])
            used_k = xc.sum(axis=1) > 0
            a, b = _t2_metrics(mc)[key], _t2_metrics(mt)[key]
            d = res.draws[k]
            note = []
            if n_cq < FEW:
                note.append(f"few statements (n < {FEW})")
            if res.skipped[k]:
                note.append(f"{res.skipped[k]:,} redraws skipped")
            body.append([_t2_length_name(k), f"{n_cq:,} / {int(xt[used_k].sum()):,}", f"{kish(xt, got[2]):,.0f}",
                         _f(a), _f(b), _ci(a - b, *_t2_interval(d[:, v, 0, j] - d[:, v, 1, j]), signed=True),
                         "; ".join(note)])
        parts += [f"**{_T2_KEY_WORDS[key]}**", "",
                  _table(["length", "statements (CovidQA / TRIVIA+)", "TRIVIA+ effective size", "CovidQA",
                          "TRIVIA+, weighted", "CovidQA minus TRIVIA+ [95% CI]", "note"], body), ""]

    # --- accuracy at a glance ---------------------------------------------------------
    acc_body = []
    for name, m3, n in (("CovidQA", m_cc3, int(n_c.sum())), ("TRIVIA+, weighted", m_tp3, n_tp_used)):
        total = m3.sum()
        rows3 = m3.sum(axis=1)
        if three:
            acc = float(np.trace(m3)) / total
            per = [m3[i, i] / rows3[i] if rows3[i] else None for i in range(_NC)]
            base = rows3.max() / total
        else:
            acc = float(m3[0, 0] + m3[1:, 1:].sum()) / total
            per = [m3[0, 0] / rows3[0] if rows3[0] else None,
                   *(m3[i, 1:].sum() / rows3[i] if rows3[i] else None for i in range(1, _NC))]
            base = max(rows3[0], rows3[1:].sum()) / total
        acc_body.append([name, f"{n:,}", _pct(acc), *(_pct(x) for x in per), _pct(base),
                         f"{100 * (acc - base):+.1f} pp"])
    parts += ["## Accuracy at a glance", "",
              "As in T11: accuracy, the accuracy on each gold label, what always answering the most common label would "
              "score (the trivial baseline) and the difference (lift). TRIVIA+'s figures are weighted; weighting gives "
              "it CovidQA's label mix, so the trivial baseline is the same on both sides.", "",
              _table(["side", "statements", "accuracy", "supported", "contradicted", "not mentioned",
                      "trivial baseline", "lift"], acc_body), ""]

    # --- how --------------------------------------------------------------------------
    skips = [f"{_t2_length_name(k).strip('*')} {res.skipped[k]:,}" for k in shown if res.skipped[k]]
    parts += ["## How this was computed", "",
              f"- **Sides**: CovidQA = the scientific arm's statements with `strata.arm_source` `{_T2_TARGET}`; "
              f"TRIVIA+ = the general arm's (`{_T2_POOL}`), all of them. Groups: `gold_3class` x `strata.arm_step`.",
              "- **Scores**: from each side's (weighted) confusion matrix through `src/score.py`'s own functions, "
              "checked against `src/score.py` on the statement lists before anything is written.",
              f"- **Intervals**: cluster bootstrap, {res.resamples:,} redraws, seed {res.seed}, CovidQA's documents "
              "drawn first, then TRIVIA+'s (a document with every sentence written from it), the same redraws for "
              "every score and length; the weights recomputed in every redraw; a redraw that leaves a CovidQA group "
              "with no TRIVIA+ statement, or a length with no CovidQA statement, is skipped and counted ("
              + ("; ".join(skips) if skips else "none here") + ").",
              "- **Design effect**: the same redraws again with single statements in place of documents (same seed); "
              "the variance of balanced accuracy over the document redraws divided by its variance over these.", ""]
    return "\n".join(parts) + "\n"


# ---------------------------------------------------------------------------------------
# T3 / T4 — ClimateCheck (three-class set only)
# ---------------------------------------------------------------------------------------
_CC_PARTS: Final[tuple[str, str]] = ("climatecheck_test", "climatecheck_train2026")
#: T3 and T4 of a pinned subset that holds no ClimateCheck statement (``build_final_tables(subset=)``)
_NO_CC: Final[str] = "Does not apply here: this subset holds no ClimateCheck statement."


def t3_three(rows: Sequence[dict[str, Any]]) -> str:
    parts = ["# T3 — ClimateCheck: claims by narrative group (three-class version)\n", _PRELIM, "",
             "Groups overlap: a claim carrying several narrative codes counts in each. A group with fewer than 15 "
             "claims is flagged as anecdote. Split by the two ClimateCheck parts, then both together.", ""]
    for label, sel in [*((_part_name(p), [r for r in rows if r["strata"]["arm_source"] == p]) for p in _CC_PARTS),
                       ("ClimateCheck, both parts", [r for r in rows if r["strata"]["arm_source"] in _CC_PARTS])]:
        groups: dict[str, list[dict[str, Any]]] = {}
        for r in sel:
            for g in r["strata"].get("narrative_groups", []):
                groups.setdefault(g, []).append(r)
        groups["{1,2,3} empirical"] = [r for r in sel if set(r["strata"]["narrative_groups"]) & {"1", "2", "3"}]
        groups["{4,5} normative/epistemic"] = [r for r in sel if set(r["strata"]["narrative_groups"]) & {"4", "5"}]
        body = []
        for name in sorted(groups, key=lambda g: (len(g) > 2, g)):
            grp = groups[name]
            if not grp:
                continue
            cell = _cell(grp, "S3", 0, ci=False)
            n_claims = len({r["cluster_id"] for r in grp})
            body.append([name, str(n_claims), str(len(grp)), _f(cell.balanced_accuracy), _f(cell.macro_f1),
                         _f(cell.weighted_f1), _pct(cell.parse_failure_rate), "anecdote (n<15 claims)" if n_claims < 15 else ""])
        parts += [f"## {label}", "", _table(["narrative group", "claims", "statements", "three-class balanced accuracy",
                                            "three-class macro-F1", "three-class F1, weighted by label share",
                                            "missing", "note"], body), ""]
    return "\n".join(parts) + "\n"


def t4_three(rows: Sequence[dict[str, Any]]) -> str:
    parts = ["# T4 — ClimateCheck: does the verdict follow the abstract? (three-class version)\n", _PRELIM, "",
             "A claim is checked against several abstracts whose gold labels differ. A detector that reads the "
             "abstract changes its verdict with it; one that judges the claim alone gives one verdict per claim.", ""]
    body = []
    for label, sel in [*((_part_name(p), [r for r in rows if r["strata"]["arm_source"] == p]) for p in _CC_PARTS),
                       ("ClimateCheck, both parts", [r for r in rows if r["strata"]["arm_source"] in _CC_PARTS])]:
        scored = _scored(sel)
        by_claim: dict[str, list[Mapping[str, Any]]] = {}
        for r in scored:
            by_claim.setdefault(r["cluster_id"], []).append(r)
        varying = {c: g for c, g in by_claim.items() if len(g) >= 2 and len({r["gold_3class"] for r in g}) >= 2}
        for name, groups in (("all claims", by_claim), ("claims with label-varying abstracts", varying)):
            eligible = {c: g for c, g in groups.items() if len(g) >= 2}
            invariant = (sum(1 for g in eligible.values() if len({r["pred_3class"] for r in g}) == 1) / len(eligible)
                         if eligible else float("nan"))
            agreement = (sum(sum(r["pred_3class"] == r["gold_3class"] for r in g) / len(g) for g in groups.values())
                         / len(groups) if groups else float("nan"))
            body.append([label, name, str(len(groups)), str(sum(len(g) for g in groups.values())), _f(invariant),
                         _f(agreement)])
    parts += [_table(["part", "claims", "n claims", "n statements", "verdict-invariance rate",
                      "per-claim pattern agreement"], body), ""]
    return "\n".join(parts) + "\n"


def _only_three_class(number: str, title: str) -> str:
    return (f"# {number} — {title} (complete version)\n\n{_PRELIM}\n\nThis table is in the **three-class version's** "
            "set only. ClimateCheck's statements and their labels are the same in both versions, and the table needs "
            "the three-class labels.\n")


# ---------------------------------------------------------------------------------------
# T5 — confusion
# ---------------------------------------------------------------------------------------
_REFERENCE: Final[str] = ("Published reference points for ClimateCheck's test split: 27-48% of gold \"Not Enough "
                          "Information\" pairs called Supports across the three systems with published matrices; one "
                          "system called 39% of gold Refutes pairs Supports.")


def _matrix_3x3(group: Sequence[Mapping[str, Any]]) -> str:
    m = Counter((r["gold_3class"], r["pred_3class"]) for r in _scored(group))
    body = []
    for g in GOLD_3CLASS:
        total = sum(m[(g, p)] for p in GOLD_3CLASS)
        body.append([f"gold {GRADINGS['S3'][1][g]}", *(f"{m[(g, p)]} ({_pct(m[(g, p)] / total) if total else '—'})"
                                                      for p in GOLD_3CLASS), str(total)])
    return _table(["", *(f"said {GRADINGS['S3'][1][p]}" for p in GOLD_3CLASS), "statements"], body)


def _abstention_three(group: Sequence[Mapping[str, Any]]) -> list[str]:
    scored = _scored(group)
    gold = Counter(r["gold_3class"] for r in scored)
    pred = Counter(r["pred_3class"] for r in scored)
    n = len(scored)
    rows = [[GRADINGS["S3"][1][k], _pct(gold[k] / n), _pct(pred[k] / n),
             _f(pred[k] / gold[k], 2) if gold[k] else "—"] for k in GOLD_3CLASS] if n else []
    return [_table(["label", "gold share", "said share", "said / gold"], rows)]


def t5_three(rows: Sequence[dict[str, Any]]) -> str:
    parts = ["# T5 — Confusion and the abstention check (three-class version)\n", _PRELIM, "",
             "Gold labels in rows, the detector's verdicts in columns, per arm and per source part. The abstention "
             "check sets the share of statements the detector called *not mentioned* beside the share whose gold says "
             "so: well above 1 means it calls *not mentioned* where the source does speak.", ""]
    for label, group in [*((f"{a} arm", g) for a, g in _by_arm(rows)), *((_part_name(p), g) for p, g in _by_part(rows))]:
        parts += [f"## {label}", "", _matrix_3x3(group), "", *_abstention_three(group), ""]
        if label.startswith("ClimateCheck"):
            m = Counter((r["gold_3class"], r["pred_3class"]) for r in _scored(group))
            n_nm = sum(m[("not_mentioned", p)] for p in GOLD_3CLASS)
            n_c = sum(m[("contradicted", p)] for p in GOLD_3CLASS)
            parts += [_table(["cell", "rate", "published reference"], [
                ["gold not mentioned, said supported", _pct(m[("not_mentioned", "supported")] / n_nm) if n_nm else "—", "27–48%"],
                ["gold contradicted, said supported", _pct(m[("contradicted", "supported")] / n_c) if n_c else "—",
                 "39% (one system)"]]), "", _REFERENCE, ""]
    return "\n".join(parts) + "\n"


def t5_complete(rows: Sequence[dict[str, Any]]) -> str:
    parts = ["# T5 — Confusion and the abstention check (complete version)\n", _PRELIM, "",
             "Two views per arm and per source part. **Two by two**: gold supported / unsupported against the "
             "detector's verdict read the same way. The abstention check sets the share the detector called "
             "unsupported beside the share whose gold is unsupported.", ""]
    # No two-by-three (gold supported / unsupported against said supported / contradicted / not mentioned) here:
    # the contradicted / not mentioned split belongs to the three-class version's T5.
    for label, group in [*((f"{a} arm", g) for a, g in _by_arm(rows)), *((_part_name(p), g) for p, g in _by_part(rows))]:
        scored = _scored(group)
        gold2 = {id(r): FB.gold_2class(r) for r in scored}
        m2 = Counter((gold2[id(r)], "supported" if r["pred_3class"] == "supported" else "unsupported") for r in scored)
        body2 = []
        for g in ("supported", "unsupported"):
            total = sum(m2[(g, p)] for p in ("supported", "unsupported"))
            body2.append([f"gold {g}", *(f"{m2[(g, p)]} ({_pct(m2[(g, p)] / total) if total else '—'})"
                                         for p in ("supported", "unsupported")), str(total)])
        n = len(scored)
        gold_u = sum(1 for r in scored if gold2[id(r)] == "unsupported")
        said_u = sum(1 for r in scored if r["pred_3class"] != "supported")
        parts += [f"## {label}", "", _table(["", "said supported", "said unsupported", "statements"], body2), "",
                  _table(["", "gold share", "said share", "said / gold"],
                         [["unsupported", _pct(gold_u / n) if n else "—", _pct(said_u / n) if n else "—",
                           _f(said_u / gold_u, 2) if gold_u else "—"]]), ""]
    return "\n".join(parts) + "\n"


# ---------------------------------------------------------------------------------------
# T7 — the TRIVIA+ paper's three length groups, both arms
# ---------------------------------------------------------------------------------------
def _paper_group(row: Mapping[str, Any]) -> str:
    n = row["evidence_chars"]
    return next(key for key, _, lo, hi in PAPER_GROUPS if lo <= n < hi)


_T7_GENERAL: Final[str] = ("- **General arm** (TRIVIA+ without CovidQA): the rows to set beside the TRIVIA+ paper, which "
                           "reports a fall of 0.09–0.23 F1 from short to long for every detector it tested.")


def _t7_subset_arms(rows: Sequence[dict[str, Any]]) -> list[str]:
    """A subset's T7 bullets: only the arms it holds, and the sources its scientific long group mixes."""
    arms = {arm for arm, _ in _by_arm(rows)}
    out = [_T7_GENERAL] if "general" in arms else []
    if "scientific" in arms:
        long_parts = [_part_name(p) for p, _ in _by_part([r for r in rows if _arm(r) == "scientific"
                                                         and _paper_group(r) == "long"])]
        text = "- **Scientific arm**: the same three groups" + (
            ", for a domain comparison without reference to that paper." if "general" in arms else ".")
        if len(long_parts) > 1:
            text += (f" ⚠️ Its long group here mixes sources ({', '.join(long_parts)}), so a fall with length there is "
                     "partly a difference between sources.")
        out.append(text)
    return out


def t7(rows: Sequence[dict[str, Any]], resamples: int, version: str, subset: Subset | None = None) -> str:
    scope = SCOPE_TWO_CLASS if version == "complete" else "S1"
    parts = [f"# T7 — Length in the TRIVIA+ paper's three groups ({VERSION_NAMES[version]})\n", _PRELIM, "",
             "The three groups are the TRIVIA+ paper's own split by document length: short (under 1,000 characters), "
             "medium (1,000 to 5,000) and long (over 5,000), graded on two classes as that paper does: supported vs. "
             "unsupported over every statement.", ""]
    if subset is not None:
        parts += [*_t7_subset_arms(rows), ""]
    else:
        parts += [_T7_GENERAL,
                  "- **Scientific arm**: the same three groups, for a domain comparison without reference to that paper. "
                  "⚠️ Its long group mixes sources (MSumBench, CovidQA, "
                  + ("CAP " if version == "complete" else "") + "and ClimateCheck's few long abstracts), "
                  "so a fall with length there is partly a difference between sources.", ""]
    if version == "complete" and subset is None:
        parts += ["This version holds the general arm's 124 long statements the three-class version leaves out, so "
                  "its long groups are larger.", ""]
    for arm, group in _by_arm(rows):
        groups = [(label, [r for r in group if _paper_group(r) == key]) for key, label, _, _ in PAPER_GROUPS]
        groups = [(label, g) for label, g in groups if g]
        headers, body = metric_rows(groups, scope, resamples)
        parts += [f"## {arm} arm", "", _table(headers, body), ""]
        headers, body = label_rows(groups, scope, resamples)
        parts += ["Each label:", "", _table(headers, body), ""]
    return "\n".join(parts) + "\n"


# ---------------------------------------------------------------------------------------
# T10 — the benchmark's nine length groups
# ---------------------------------------------------------------------------------------
def _step(row: Mapping[str, Any]) -> str:
    return row["strata"]["arm_step"]


def t10(rows: Sequence[dict[str, Any]], version: str, resamples: int = 0, subset: Subset | None = None) -> str:
    three = version == "three_class"
    # the benchmark's arms were built to the same band shares; a pinned subset was not drawn to any length mix
    built = (("The two arms were built to hold every band in the same share"
              + (" (here on the three-class version's statements)" if three else "") + ".") if subset is None
             else "This subset was not drawn to hold any mix of them: each group holds the subset's statements of that "
                  "length, however many there are.")
    parts = [f"# T10 — Length groups ({VERSION_NAMES[version]})\n", _PRELIM, "",
             "The benchmark's own length groups: six bands by document length, and inside `>=20K` steps of 20,000 "
             f"characters. {built} Every group is printed, the "
             f"small ones flagged: a group under {FEW} statements moves a percentage by several points per statement.",
             ""]
    if not three:
        # A CAP row's length is its paper's markdown length (hydrate refuses a difference).
        parts += ["A CAP answer's length is that of its paper's markdown text, the text the detector reads (picture "
                  "links removed, each run of whitespace counted as one character).", ""]
    scope = "S3" if three else SCOPE_TWO_CLASS
    names = GRADINGS[scope][1]
    for arm, group in _by_arm(rows):
        body = []
        for step in STEPS:
            members = [r for r in group if _step(r) == step]
            if not members:
                body.append([f"`{step}`", "0"] + ["—"] * (len(names) + 4) + ["empty"])
                continue
            cell = _cell(members, scope, resamples, deff=False)
            recalls = []
            for key in names:
                support = cell.support.get(key, 0)
                hits = cell.confusion.get(key, {}).get(key, 0)
                recalls.append(f"{hits}/{support} — {_pct(hits / support)}" if support else "—")
            note = []
            if len(members) < FEW:
                note.append("few statements")
            if cell.stratum_void:
                note.append("VOID")
            body.append([f"`{step}`", str(len(members)), *recalls,
                         _ci_text(cell.balanced_accuracy, cell.ci.get("balanced_accuracy")),
                         _ci_text(cell.macro_f1, cell.ci.get("macro_f1")),
                         _pct_ci_text(cell.accuracy, cell.ci.get("accuracy")),
                         f"{cell.n_parse_failures}", "; ".join(note)])
        parts += [f"## {arm} arm — each label's recall by length group", "",
                  _table(["length group", "statements", *(f"{names[k]} recalled" for k in names),
                          "balanced accuracy [95% CI]", "macro-F1 [95% CI]", "accuracy [95% CI]", "missing", "note"],
                         body), ""]
        groups = [(f"`{step}`", [r for r in group if _step(r) == step]) for step in STEPS]
        headers, body = label_rows([(g, m) for g, m in groups if m], scope, resamples)
        parts += ["Each label's label rate, precision, recall and F1 by length group:", "", _table(headers, body), ""]
        miss_body = []
        for step in STEPS:
            members = _scored([r for r in group if _step(r) == step])
            if three:
                for gold, directions in (("contradicted", ("supported", "not_mentioned")), ("not_mentioned", ("supported",))):
                    sel = [r for r in members if r["gold_3class"] == gold]
                    if sel:
                        miss_body.append([f"`{step}`", f"gold {names[gold]}", str(len(sel)),
                                          *(f"{sum(r['pred_3class'] == d for r in sel)} ({_pct(sum(r['pred_3class'] == d for r in sel) / len(sel))}) said {names[d]}"
                                            for d in directions)])
            else:
                sel = [r for r in members if r["gold_binary"] == 1]
                if sel:
                    miss_body.append([f"`{step}`", "gold unsupported", str(len(sel)),
                                      *(f"{sum(r['pred_3class'] == d for r in sel)} ({_pct(sum(r['pred_3class'] == d for r in sel) / len(sel))}) said {GRADINGS['S3'][1][d]}"
                                        for d in GOLD_3CLASS)])
        parts += ["Where the misses went, by length group:", "",
                  _table(["length group", "gold", "statements", "verdicts", "", ""][:3 + (3 if not three else 2)],
                         [row + [""] * (3 + (3 if not three else 2) - len(row)) for row in miss_body]), ""]
    return "\n".join(parts) + "\n"


# ---------------------------------------------------------------------------------------
# T11 — accuracy at a glance
# ---------------------------------------------------------------------------------------
def _accuracy(rows: Sequence[Mapping[str, Any]], scope: str) -> tuple[float, float, int] | None:
    scored = _scored(rows)
    if scope == SCOPE_TWO_CLASS:
        gold, pred, _ = select_two_class(scored)
    else:
        gold, pred, _ = select_scope([(r["gold_3class"], r["pred_3class"]) for r in scored], scope)
    if not gold:
        return None
    acc = sum(g == p for g, p in zip(gold, pred)) / len(gold)
    return acc, max(Counter(gold).values()) / len(gold), len(gold)


def _class_accuracy(rows: Sequence[Mapping[str, Any]], scope: str) -> list[float | None]:
    """Each gold label's accuracy under ``scope``, in ``GOLD_3CLASS`` order (T11's per-class columns): of the scored
    statements whose gold is that label, the share the detector got right; ``None`` where the label has none.

    Three classes: right = said that label. Two classes: a supported statement is right when said supported, a
    contradicted or not-mentioned one when said either of the two. The supported gold of a two-class grading is read by
    ``FB.gold_2class`` (``gold_binary``, CAP included); contradicted and not mentioned need a three-class gold, so a
    binary-only row (CAP) is in neither. Missing answers are left out, as in `_accuracy` (``_scored``)."""
    scored = _scored(rows)
    out: list[float | None] = []
    for label in GOLD_3CLASS:
        if scope == "S3":
            sel = [r for r in scored if r["gold_3class"] == label]
            right = sum(r["pred_3class"] == label for r in sel)
        elif label == "supported":
            sel = [r for r in scored if FB.gold_2class(r) == "supported"]
            right = sum(r["pred_3class"] == "supported" for r in sel)
        else:
            sel = [r for r in scored if r.get("gold_3class") == label]
            right = sum(r["pred_3class"] != "supported" for r in sel)
        out.append(right / len(sel) if sel else None)
    return out


#: T11's intro after its two original sentences, per version.
_T11_COLUMNS: Final[dict[str, str]] = {
    "three_class": ("The supported, contradicted and not mentioned columns are the accuracy on each gold label: of the "
                    "statements whose gold is that label, the share the detector got right under the row's grading. On "
                    "a three-class row their average (over the labels the row has) is three-class balanced accuracy; on "
                    "a two-class row, a statement whose gold is contradicted or not mentioned counts as right when the "
                    "detector said either of the two."),
    "complete": ("The supported, contradicted and not mentioned columns are the accuracy on each gold label: of the "
                 "statements whose gold is that label, the share the detector got right. A statement whose gold is "
                 "contradicted or not mentioned counts as right when the detector said either of the two."),
}
_T11_POOLED: Final[str] = "both arms pooled"
_T11_CAP_NOTE: Final[str] = ("In the scientific arm and pooled rows, the contradicted and not mentioned columns cover only "
                             "statements with a three-class gold label, so CAP's answers are left out of them.")
#: a pinned subset holding one arm has no pooled row (``src.report --subset``)
_T11_CAP_NOTE_ONE_ARM: Final[str] = ("In the scientific arm's row, the contradicted and not mentioned columns cover only "
                                     "statements with a three-class gold label, so CAP's answers are left out of them.")


def t11(rows: Sequence[dict[str, Any]], version: str, subset: Subset | None = None) -> str:
    scopes = ("S3", "S1") if version == "three_class" else (SCOPE_TWO_CLASS,)
    arms = _by_arm(rows)
    # a pinned subset holding one arm has no pooled row, so the sentence naming it is left out there
    one_arm_subset = subset is not None and len(arms) < 2
    parts = [f"# T11 — Accuracy at a glance ({VERSION_NAMES[version]})\n", _PRELIM, "",
             "How often the detector was right, beside what always answering the most common label would score "
             "(the trivial baseline) and the difference (lift). Accuracy weighs each label by how common it is, so it "
             "is never the headline; it is here to make the result easy to read. " + _T11_COLUMNS[version]
             + ("" if one_arm_subset else
                f" \"{_T11_POOLED[0].upper() + _T11_POOLED[1:]}\" takes the scientific and general arms together, each "
                "statement once."), ""]
    # Both arms together, each statement once, right after the general arm (only when both arms are there).
    pooled = [(_T11_POOLED, [r for _, group in arms for r in group])] if len(arms) > 1 else []
    body = []
    for scope in scopes:
        for label, group in [*((f"{a} arm", g) for a, g in arms), *pooled,
                             *((_part_name(p), g) for p, g in _by_part(rows))]:
            res = _accuracy(group, scope)
            if res is None:
                continue
            acc, base, n = res
            body.append([GRADINGS[scope][0], label, str(n), _pct(acc), *(_pct(v) for v in _class_accuracy(group, scope)),
                         _pct(base), f"{100 * (acc - base):+.1f} pp"])
    parts += [_table(["grading", "arm or source part", "statements", "accuracy", "supported", "contradicted",
                      "not mentioned", "trivial baseline", "lift"], body), ""]
    if version == "complete" and any(is_binary_only(r) for r in rows):
        parts += [_T11_CAP_NOTE_ONE_ARM if one_arm_subset else _T11_CAP_NOTE, ""]
    return "\n".join(parts) + "\n"


# ---------------------------------------------------------------------------------------
# the driver
# ---------------------------------------------------------------------------------------
def _stub(number: str, title: str, version: str, why: str) -> str:
    return f"# {number} — {title} ({VERSION_NAMES[version]})\n\n{_PRELIM}\n\n**Not computed.** {why}\n"


def build_final_tables(rows: Sequence[dict[str, Any]], tables_dir: Path, *, manifest_dir: Path,
                       run_ids: Sequence[str | None], resamples: int = BOOTSTRAP_RESAMPLES,
                       sd_config: str | None = None, pilot: bool = False, bigpilot: bool = False,
                       t9_notes: Sequence[str] = (), subset: Subset | None = None) -> dict[str, Path]:
    """Write both sets (and the top-level T9.md) from the joined rows of a final-benchmark run, of a run on the
    final-benchmark pilot (``pilot=True``: the same tables, named as a pilot's) or of a run on the big pilot
    (``bigpilot=True``: the same tables, named as the big pilot's, T2 computed with its warning line).
    ``t9_notes`` open every T9 (a run reused on the big pilot names the runs it was cut from).

    ``subset`` (``src.report --subset``): ``rows`` are a pinned subset of that statement set (``Subset``): the same
    tables, computed on the subset's statements only and describing them; a table needing an arm or a source the subset
    lacks (T1's domain gap, T2, T3 and T4 without ClimateCheck) says that it does not apply. None by default, so every
    other report is written byte for byte as before."""
    from src.report import table_t9   # the run-hygiene table, unchanged
    from src.artifacts import write_text_retry

    statement_set = _set_of(pilot, bigpilot)
    if any(r.get("pred_3class") == UNSURE for r in rows):
        raise ValueError("a declared `unsure` reached the final benchmark's tables; condition UN is not part of it")
    if subset is not None and sorted(r["item_id"] for r in rows) != sorted(subset.ids):
        raise ValueError(f"the rows given are not the {len(subset.ids):,} statements of the subset {subset.pin}")
    _CELL_CACHE.clear()                # one report's cells; never another run's
    rows = SB.attach_documents(rows)   # TRIVIA+ and CovidQA statements are redrawn by their document
    three_ids = FB.three_class_ids()
    versions = {"three_class": [r for r in rows if r["item_id"] in three_ids], "complete": list(rows)}
    manifests = _manifests(run_ids, manifest_dir)
    # T2 = CovidQA against TRIVIA+ weighted to CovidQA's label x length mix, computed once for both
    # versions' gradings; on the pilot a one-line stub with its CovidQA count; on the big pilot computed, with
    # one warning line on top. A subset lacking either side: does not apply.
    n_target = sum(1 for r in rows if r["strata"]["arm_source"] == _T2_TARGET)
    n_pool = sum(1 for r in rows if r["strata"]["arm_source"] == _T2_POOL)
    if subset is not None and not (n_target and n_pool):
        t2_res: _T2Result | str = (
            f"Does not apply here: this comparison sets CovidQA against the general arm (TRIVIA+ without CovidQA), and "
            f"this subset holds {n_target:,} CovidQA and {n_pool:,} general-arm statements; it needs both.")
    elif pilot and subset is None:
        t2_res = (
            f"The final-benchmark pilot holds only {n_target:,} "
            "CovidQA statements: too few for this comparison, which the full benchmark's report makes.")
    else:
        t2_res = _t2_compute(rows, three_ids, resamples=resamples)
    # No T6 (prompt sensitivity) in either set: it needs a second prompt condition's run on the same
    # statements, which the final benchmark never has. T7..T11 keep their numbers.
    # No T8 (reasoning effort) either: it needs a second effort level of one configuration on the same
    # statements, which the final grid never has, and thinking cannot be switched off on the Claude routes.
    big = statement_set == "bigpilot" and subset is None     # T2's warning line is about the big pilot itself
    no_cc = subset is not None and not any(r["strata"]["arm_source"] in _CC_PARTS for r in versions["three_class"])
    contents: dict[str, dict[str, str]] = {
        "three_class": {
            "T1": t1_three(versions["three_class"], resamples, manifests, sd_config, pilot, bigpilot, subset),
            "T2": t2_covidqa(t2_res, "three_class", warning=big),
            "T3": (_stub("T3", "ClimateCheck: claims by narrative group", "three_class", _NO_CC) if no_cc
                   else t3_three(versions["three_class"])),
            "T4": (_stub("T4", "ClimateCheck: does the verdict follow the abstract?", "three_class", _NO_CC) if no_cc
                   else t4_three(versions["three_class"])),
            "T5": t5_three(versions["three_class"]),
            "T7": t7(versions["three_class"], resamples, "three_class", subset),
            "T9": "Version: **three-class version**.\n\n" + table_t9(versions["three_class"], manifest_dir,
                                                                      run_ids=run_ids, notes=t9_notes),
            "T10": t10(versions["three_class"], "three_class", resamples, subset),
            "T11": t11(versions["three_class"], "three_class", subset),
        },
        "complete": {
            "T1": t1_complete(versions["complete"], resamples, manifests, sd_config, pilot, bigpilot, subset),
            "T2": t2_covidqa(t2_res, "complete", warning=big),
            "T3": (_stub("T3", "ClimateCheck: claims by narrative group", "complete", _NO_CC) if no_cc
                   else _only_three_class("T3", "ClimateCheck: claims by narrative group")),
            "T4": (_stub("T4", "ClimateCheck: does the verdict follow the abstract?", "complete", _NO_CC) if no_cc
                   else _only_three_class("T4", "ClimateCheck: does the verdict follow the abstract?")),
            "T5": t5_complete(versions["complete"]),
            "T7": t7(versions["complete"], resamples, "complete", subset),
            "T9": "Version: **complete version**.\n\n" + table_t9(versions["complete"], manifest_dir,
                                                                  run_ids=run_ids, notes=t9_notes),
            "T10": t10(versions["complete"], "complete", resamples, subset),
            "T11": t11(versions["complete"], "complete", subset),
        },
    }
    written: dict[str, Path] = {}
    for version, tables in contents.items():
        folder = tables_dir / SET_DIRS[version]
        folder.mkdir(parents=True, exist_ok=True)
        for name, text in tables.items():
            path = folder / f"{name}.md"
            write_text_retry(path, text)
            written[f"{SET_DIRS[version]}/{name}"] = path
    top = tables_dir / "T9.md"
    whose = {"pilot": "final-benchmark pilot", "bigpilot": "big pilot"}.get(statement_set, "final matched benchmark")
    write_text_retry(top, contents["complete"]["T9"].replace(
        "Version: **complete version**.",
        ("This subset's" if subset is not None else f"The {whose}'s") + " tables are in `three_class_version/` and "
        "`complete_version/`; this file documents the runs behind both.", 1))
    written["T9"] = top
    return written
