"""MVKG against raw Sonnet 5.5 on the 142 research-paper statements, in scores: every table of the paper's Section 5.9
context file (``MVKG Comparison.md``), the score tables in two variants, without and with 95% intervals.

The two runs, both Sonnet 5.5 (``claude-sonnet-5-5-cc``, Claude Code CLI, effort high), on the same 142 statements
(``results/subsets/mvkg_research_142.jsonl``, all in the big pilot's scientific half):

* **MVKG** (condition MGN): the judge reads each statement's document and that document's MVKG graph; run
  ``20261030T115752Z_condMGN_effort_high``, made on these statements.
* **raw Sonnet 5.5** (condition AN, no graph): the big pilot's reused plain run (``src.bigpilot_reuse.REUSED
  ["sonnet55:plain"]``), its scientific half cut to the 142 by item id, with its declared re-ask
  (``REUSED[...]["reasked"]``) replacing its two refusals.

The rows are exactly the rows ``python -m src.report --subset`` reported in ``results/mvkg_comparison_research142/``:
the pin read by ``src.report._read_pin``, each run joined by ``src.report._cut_join`` with that subset (the re-ask
passed to it, so ``src.reask`` applies it), documents attached, the three-class version being the pin's statements in
``final_benchmark.three_class_ids()``. Never a copy of the re-ask logic, never a row edited by hand.

* **Each run's points and intervals** are ``src.report_final._cell``'s, so they equal its committed T1 tables:
  ``check_t1`` regenerates T1's score and label rows from these rows and requires each one, verbatim, in the
  committed T1.md (every computation runs it first).
* **Each difference** (MVKG minus raw) is paired: one post-stratified side holding both runs' answers on the
  statements both answered (``analysis.final_benchmark_stats.paired_delta``'s construction), scored by
  ``post_stratified_bootstrap.paired`` (10,000 redraws, seed 20260731): one group draw and one set of weights per
  redraw, both runs scored on it.
* **Right on the same statements?** Graded as ``analysis.mvkg_vs_raw_counts.grade`` grades (the exact label on a
  three-label statement, CAP on supported vs. not supported); the exact two-sided McNemar test
  (``analysis.replicate_delta_ci.mcnemar_exact_two_sided``) on the statements only one run got right.
* **Re-asking alone**: raw Sonnet 5.5's three lenient + list runs on the mirrored pilot
  (``analysis.mirror_pilot_sd.MIRROR``), pair by pair: other statements, an earlier wording of the prompt.
* **Graph sizes**: the MGN run's manifest (``mvkg.articles``), checked against its prediction rows.

Reads committed predictions, manifests, item files, the pin and the T1 tables; makes no call and writes nothing.

    python -m analysis.mvkg_vs_raw_scores --tables
    python -m analysis.mvkg_vs_raw_scores --check-doc "<path to MVKG Comparison.md>"

``--check-doc`` recomputes every table, requires each one verbatim in the file and every table in the file to be one of
them, and requires every decimal and percentage written in the file to appear in them; exit 1 on any difference.
"""

from __future__ import annotations

import argparse
import functools
import json
import math
import re
import statistics
import sys
from collections import Counter
from dataclasses import dataclass
from itertools import combinations
from pathlib import Path, PurePosixPath
from typing import Any, Callable, Final, Mapping, Sequence

from analysis.mirror_pilot_sd import HALVES, MIRROR, MIRROR_ITEMS
from analysis.mvkg_vs_raw_counts import grade
from analysis.replicate_delta_ci import mcnemar_exact_two_sided
from src import final_benchmark as FB
from src import post_stratified_bootstrap as SB
from src import report_final as RF
from src.artifacts import configure_console, read_items, sha256_file
from src.bigpilot_reuse import PREDICTIONS, REUSED
from src.paths import FINAL_BENCHMARK_ITEMS, FINAL_BIGPILOT_ITEMS, final_md
from src.report import _cut_join, _read_pin
from src.schema import GOLD_3CLASS
from src.score import BOOTSTRAP_RESAMPLES, SCOPE_TWO_CLASS, SEED, CellResult, _balanced_accuracy, _macro_f1, label_scores

__all__ = ["Comparison", "Runs", "Table", "check_doc", "check_t1", "compute", "load_runs", "mcnemar", "overlap",
           "paired_side", "tables"]

PIN: Final[Path] = Path("results/subsets/mvkg_research_142.jsonl")
#: every pinned statement is in the big pilot's scientific half (``_cut_join`` refuses an item file holding none)
ITEMS: Final[Path] = FINAL_BIGPILOT_ITEMS["scientific"]
MANIFESTS: Final[Path] = Path("manifest")
MGN_RUN: Final[str] = "20261030T115752Z_condMGN_effort_high"
RAW_KEY: Final[str] = "sonnet55:plain"
#: the judge prompts the file names (12 hex): a manifest saying otherwise stops the computation
PROMPTS: Final[dict[str, str]] = {"mvkg": "78d4c97fd937", "raw": "b3e89c963db3"}
CONDITIONS: Final[dict[str, str]] = {"mvkg": "MGN", "raw": "AN"}
TABLES_DIR: Final[Path] = Path("results/mvkg_comparison_research142")
T1_DIRS: Final[dict[str, Path]] = {"mvkg": TABLES_DIR / "mvkg_sonnet55_effort_high_run1",
                                   "raw": TABLES_DIR / "raw_sonnet55_effort_high_cut"}
DOC: Final[Path] = final_md("MVKG Comparison")
MIRROR_NAME: Final[str] = "Raw Sonnet 5.5, lenient + list prompt"

RUNS: Final[tuple[str, str]] = ("mvkg", "raw")
RUN_NAMES: Final[dict[str, str]] = {"mvkg": "MVKG", "raw": "raw Sonnet 5.5"}
#: version -> its grading (``report_final``'s scope keys): three classes on the 112, two labels on all 142
VERSIONS: Final[dict[str, str]] = {"three_class": "S3", "complete": SCOPE_TWO_CLASS}
#: ``strata.arm_source`` -> (name in the tables, the version and grading its own labels allow)
SOURCES: Final[dict[str, tuple[str, str]]] = {"msumbench_medical": ("MSumBench", "three_class"),
                                              "covidqa": ("CovidQA", "three_class"),
                                              "cap_english": ("CAP", "complete")}
GRADING_WORDS: Final[dict[str, str]] = {"three_class": "three classes", "complete": "two labels"}
LABEL_WORDS: Final[dict[str, str]] = {"supported": "supported", "contradicted": "contradicted",
                                      "not_mentioned": "not mentioned", "0": "supported", "1": "unsupported"}
#: the headline scores' functions, as ``report_final`` and ``final_benchmark_stats`` use them
SCORE_FNS: Final[dict[str, Callable[[Any], Any]]] = {"balanced_accuracy": _balanced_accuracy, "macro_f1": _macro_f1,
                                                     "accuracy": SB.accuracy}
FEW: Final[int] = RF.FEW
MINUS: Final[str] = "−"
DASH: Final[str] = "—"


class ScoresError(RuntimeError):
    """The inputs do not line up with what the file states: nothing is computed past it."""


# ---------------------------------------------------------------------------------------
# the rows
# ---------------------------------------------------------------------------------------
@functools.lru_cache(maxsize=1)
def _three_ids() -> frozenset[str]:
    return frozenset(FB.three_class_ids())


def _manifest(run_id: str, manifest_dir: Path = MANIFESTS) -> dict[str, Any]:
    return json.loads((Path(manifest_dir) / f"{run_id}.json").read_text(encoding="utf-8"))


def _predictions(run_id: str) -> Path:
    return PREDICTIONS / f"predictions_{run_id}.jsonl"


def raw_scientific_run(manifest_dir: Path = MANIFESTS) -> str:
    """The reused plain run's scientific half (the half the 142 are in), read off each registered run's manifest."""
    want = FINAL_BENCHMARK_ITEMS["scientific"].name
    found = [rid for rid in REUSED[RAW_KEY]["run_ids"]
             if PurePosixPath(str(_manifest(rid, manifest_dir)["items_path"]).replace("\\", "/")).name == want]
    if len(found) != 1:
        raise ScoresError(f"REUSED[{RAW_KEY!r}] names {len(found)} run(s) made on {want}: expected exactly one")
    return found[0]


@dataclass(frozen=True)
class Runs:
    """Both runs' joined rows (the pin's statements, in the item file's order, documents attached)."""

    subset: RF.Subset
    rows: Mapping[str, list[dict[str, Any]]]
    raw_run: str
    reask_runs: tuple[str, ...]
    #: the raw run's refusals a re-ask answer replaced
    reasked: tuple[str, ...]


def load_runs(pin: Path = PIN, *, manifest_dir: Path = MANIFESTS) -> Runs:
    """The rows ``src.report --subset`` joins for each run (``_read_pin``, ``_cut_join`` with the subset; the raw run's
    declared re-ask passed to it), with every fact the file states about them checked."""
    pin = Path(pin)
    subset = RF.Subset(pin=pin.as_posix(), of_set=FB.STATEMENT_SETS.get(FB.statement_set_of(ITEMS), "?"),
                       ids=_read_pin(pin))
    raw_run = raw_scientific_run(manifest_dir)
    reask_runs = tuple(REUSED[RAW_KEY].get("reasked", ()))
    mvkg, _, _ = _cut_join([(ITEMS, _predictions(MGN_RUN))], manifest_dir, subset=subset)
    raw, _, _ = _cut_join([(ITEMS, _predictions(raw_run))], manifest_dir,
                          reask=[_predictions(r) for r in reask_runs], subset=subset)
    as_recorded, _, _ = _cut_join([(ITEMS, _predictions(raw_run))], manifest_dir, subset=subset)
    reasked = tuple(a["item_id"] for a, b in zip(as_recorded, raw)
                    if a.get("parse_status") == "refusal" and b.get("parse_status") == "tool_call")
    rows = {"mvkg": SB.attach_documents(mvkg), "raw": SB.attach_documents(raw)}
    ids = [r["item_id"] for r in rows["mvkg"]]
    if ids != [r["item_id"] for r in rows["raw"]] or sorted(ids) != sorted(subset.ids):
        raise ScoresError("the two runs' rows are not the pin's statements in one order")
    for run in RUNS:
        bad = [r["item_id"] for r in rows[run] if r.get("prompt_condition") != CONDITIONS[run]]
        if bad:
            raise ScoresError(f"{RUN_NAMES[run]}: {len(bad)} row(s) are not condition {CONDITIONS[run]} ({bad[:3]})")
    for run, run_ids in (("mvkg", (MGN_RUN,)), ("raw", (raw_run, *reask_runs))):
        for rid in run_ids:
            got = _manifest(rid, manifest_dir)["prompt_sha256"][:12]
            if got != PROMPTS[run]:
                raise ScoresError(f"{rid}: judge prompt {got}, not the {PROMPTS[run]} the file names")
    return Runs(subset=subset, rows=rows, raw_run=raw_run, reask_runs=reask_runs, reasked=reasked)


def version_rows(rows: Sequence[dict[str, Any]], version: str) -> list[dict[str, Any]]:
    """The complete version: every row; the three-class version: the rows ``three_class_ids`` holds (CAP out)."""
    return list(rows) if version == "complete" else [r for r in rows if r["item_id"] in _three_ids()]


def source_rows(rows: Sequence[dict[str, Any]], source: str) -> list[dict[str, Any]]:
    return [r for r in rows if r["strata"]["arm_source"] == source]


def _answered(row: Mapping[str, Any]) -> bool:
    return row.get("pred_3class") in GOLD_3CLASS


# ---------------------------------------------------------------------------------------
# the statistics
# ---------------------------------------------------------------------------------------
@dataclass(frozen=True)
class Paired:
    """One post-stratified side holding both runs' answers ("mvkg", "raw") on the statements both answered."""

    side: SB.Side
    labels: tuple[str, ...]
    n: int


def paired_side(mvkg_rows: Sequence[dict[str, Any]], raw_rows: Sequence[dict[str, Any]], scope: str) -> Paired:
    """``final_benchmark_stats.paired_delta``'s construction on joined rows: the statements both runs answered,
    each run projected on the grading as ``report_final._project`` projects it (the same gold for both, or stop)."""
    if [r["item_id"] for r in mvkg_rows] != [r["item_id"] for r in raw_rows]:
        raise ScoresError("a paired side needs both runs' rows on the same statements, in one order")
    both = [i for i, (m, r) in enumerate(zip(mvkg_rows, raw_rows)) if _answered(m) and _answered(r)]
    m_rows, r_rows = [mvkg_rows[i] for i in both], [raw_rows[i] for i in both]
    gold_m, pred_m, labels = RF._project(m_rows, scope)
    gold_r, pred_r, labels_r = RF._project(r_rows, scope)
    if gold_m != gold_r or list(labels) != list(labels_r):
        raise ScoresError("the two runs do not project onto the same gold labels")
    index = {label: i for i, label in enumerate(labels)}
    side = SB.build_side([index[g] for g in gold_m], {"raw": [index[p] for p in pred_r],
                                                      "mvkg": [index[p] for p in pred_m]},
                         len(labels), SB.attach_documents(m_rows))
    return Paired(side=side, labels=tuple(labels), n=len(both))


def difference(paired: Paired, metric: Callable[[Any], Any], *, resamples: int = BOOTSTRAP_RESAMPLES,
               seed: int = SEED) -> dict[str, Any]:
    """metric(MVKG) − metric(raw), paired (``post_stratified_bootstrap.paired``)."""
    return SB.paired(paired.side, metric, names=("raw", "mvkg"), resamples=resamples, seed=seed)


def metric_fn(key: str) -> Callable[[Any], Any]:
    """``balanced_accuracy`` / ``macro_f1`` / ``accuracy``, or ``<precision|recall|f1|label_rate>:<label index>``."""
    if key in SCORE_FNS:
        return SCORE_FNS[key]
    kind, i = key.split(":")
    return SB.label_metric(kind, int(i))


def overlap(mvkg_rows: Sequence[Mapping[str, Any]], raw_rows: Sequence[Mapping[str, Any]],
            how: str = "own") -> Counter:
    """(MVKG, raw) right/wrong/none pairs. ``own``: ``mvkg_vs_raw_counts.grade`` (the exact label where a statement has
    three, CAP on supported vs. not); ``three``: the exact label (three-label statements only); ``two``: supported vs.
    unsupported on ``gold_binary`` (every statement)."""
    out: Counter = Counter()
    for m, r in zip(mvkg_rows, raw_rows, strict=True):
        if m["item_id"] != r["item_id"]:
            raise ScoresError("overlap needs both runs' rows on the same statements, in one order")
        out[(_graded(m, how), _graded(r, how))] += 1
    return out


def _graded(row: Mapping[str, Any], how: str) -> str:
    if how == "own":
        return grade(row, row.get("gold_3class"), row["gold_binary"])[0]
    if not _answered(row):
        return "none"
    if how == "three":
        if row.get("gold_3class") not in GOLD_3CLASS:
            raise ScoresError(f"{row['item_id']}: no three-class gold label")
        return "right" if row["pred_3class"] == row["gold_3class"] else "wrong"
    if how == "two":
        return "right" if (row["pred_3class"] == "supported") == (row["gold_binary"] == 0) else "wrong"
    raise ValueError(f"unknown grading {how!r}")


def mcnemar(pairs: Counter) -> float:
    """Exact two-sided McNemar on the statements only one run got right."""
    return mcnemar_exact_two_sided(pairs[("right", "wrong")], pairs[("wrong", "right")])


# ---------------------------------------------------------------------------------------
# the computation
# ---------------------------------------------------------------------------------------
@dataclass
class Comparison:
    runs: Runs
    resamples: int
    #: (run, version, group) -> report_final's cell; group "all" or a source key
    cells: dict[tuple[str, str, str], CellResult]
    #: (version, group, metric key) -> post_stratified_bootstrap.paired's result
    diffs: dict[tuple[str, str, str], dict[str, Any]]
    #: (version, group) -> the paired side
    paired: dict[tuple[str, str], Paired]


def _groups(rows: Sequence[dict[str, Any]], version: str) -> list[tuple[str, list[dict[str, Any]]]]:
    """("all", the version's rows) and each source whose own labels this version grades."""
    vrows = version_rows(rows, version)
    return [("all", vrows)] + [(s, source_rows(vrows, s)) for s, (_, v) in SOURCES.items() if v == version]


def _metric_keys(group: str, k: int) -> list[str]:
    if group != "all":
        return ["accuracy", "macro_f1"]
    return [*SCORE_FNS, *(f"{kind}:{i}" for i in range(k) for kind in SB.LABEL_METRICS)]


def compute(resamples: int = BOOTSTRAP_RESAMPLES, *, manifest_dir: Path = MANIFESTS, t1: bool = True) -> Comparison:
    """Every score the file quotes. ``t1``: first require that ``report_final`` regenerates the committed T1 tables'
    score and label rows from these rows (only meaningful at the tables' 10,000 redraws)."""
    runs = load_runs(manifest_dir=manifest_dir)
    RF._CELL_CACHE.clear()      # one comparison's cells, as report_final clears them per report
    if t1:
        problems = check_t1(runs, resamples=resamples)
        if problems:
            raise ScoresError("the rows do not regenerate the committed T1 tables:\n  " + "\n  ".join(problems))
    cells, diffs, paired = {}, {}, {}
    for version, scope in VERSIONS.items():
        for group, _ in _groups(runs.rows["mvkg"], version):
            per_run = {run: dict(_groups(runs.rows[run], version))[group] for run in RUNS}
            for run in RUNS:
                cells[(run, version, group)] = RF._cell(per_run[run], scope, resamples, deff=False)
            pair = paired_side(per_run["mvkg"], per_run["raw"], scope)
            paired[(version, group)] = pair
            for key in _metric_keys(group, len(pair.labels)):
                diffs[(version, group, key)] = difference(pair, metric_fn(key), resamples=resamples)
            if pair.n == len(per_run["mvkg"]):
                # both runs answered every statement: each paired point is the two runs' own cells, differenced
                cm, cr = cells[("mvkg", version, group)], cells[("raw", version, group)]
                for key in ("balanced_accuracy", "macro_f1", "accuracy"):
                    got = diffs.get((version, group, key))
                    if got is not None and not math.isclose(got["point"], getattr(cm, key) - getattr(cr, key),
                                                            abs_tol=1e-12):
                        raise ScoresError(f"{version}/{group}/{key}: the paired point is not the runs' difference")
    return Comparison(runs=runs, resamples=resamples, cells=cells, diffs=diffs, paired=paired)


def check_t1(runs: Runs, *, resamples: int = BOOTSTRAP_RESAMPLES) -> list[str]:
    """Regenerate, with ``report_final``'s own table functions on these rows, T1's score rows and label rows (by arm and
    by source, both versions, both runs) and require each table verbatim in the committed T1.md. [] when all match."""
    problems = []
    for run in RUNS:
        for version, scope_set in (("three_class", RF.THREE_SET_GRADINGS), ("complete", (SCOPE_TWO_CLASS,))):
            rows = version_rows(runs.rows[run], version)
            path = T1_DIRS[run] / RF.SET_DIRS[version] / "T1.md"
            text = path.read_text(encoding="utf-8")
            blocks = []
            by_part = [(RF._part_name(p), g) for p, g in RF._by_part(rows)]
            for scope in scope_set:
                blocks += [RF.metric_rows(RF._by_arm(rows), scope, resamples),
                           RF.label_rows(RF._by_arm(rows), scope, resamples),
                           RF.metric_rows(by_part, scope, resamples)]
            blocks.append(RF.label_rows(by_part, scope_set[0], resamples))
            for headers, body in blocks:
                table = RF._table(headers, body)
                if table not in text:
                    problems.append(f"{path}: a regenerated table is not in it (first row: {body[0][:4] if body else []})")
    return problems


# ---------------------------------------------------------------------------------------
# formatting (as the paper writes scores and differences)
# ---------------------------------------------------------------------------------------
def _finite(x: Any) -> bool:
    return x is not None and isinstance(x, (int, float)) and math.isfinite(x)


def signed(x: float | None, places: int = 3) -> str:
    """A difference: an explicit sign (a true minus), and no sign on a value that rounds to zero."""
    if not _finite(x):
        return DASH
    text = f"{x:+.{places}f}"
    if float(text) == 0.0:
        return f"{0.0:.{places}f}"
    return text.replace("-", MINUS)


def signed_int(n: int) -> str:
    return "0" if n == 0 else f"{n:+d}".replace("-", MINUS)


def pp(x: float | None) -> str:
    """An accuracy difference in percentage points."""
    return DASH if not _finite(x) else f"{signed(100 * x, 1)} pp"


def _iv(lo: float, hi: float, fmt: Callable[[float], str]) -> str:
    return f"[{fmt(lo)}, {fmt(hi)}]" if _finite(lo) and _finite(hi) else ""


def share(n: int, total: int) -> str:
    return f"{n} ({100 * n / total:.1f}%)" if total else str(n)


@dataclass(frozen=True)
class Cell:
    """One table cell: the point both variants show, the 95% interval Variant B adds, and text after both."""

    point: str
    interval: str = ""
    after: str = ""

    def text(self, ci: bool) -> str:
        return " ".join(p for p in (self.point, self.interval if ci else "", self.after) if p)


@dataclass(frozen=True)
class Table:
    """A table of the file. ``variants``: printed twice, Variant A (points) and Variant B (with 95% intervals)."""

    key: str
    title: str
    headers: tuple[str, ...]
    rows: tuple[tuple[Any, ...], ...]
    variants: bool = False

    def render(self, ci: bool = False) -> str:
        headers = [h + (" [95% interval]" if ci and h.startswith("~") else "") for h in self.headers]
        headers = [h.lstrip("~") for h in headers]
        lines = ["| " + " | ".join(headers) + " |", "|" + "|".join("---" for _ in headers) + "|"]
        for row in self.rows:
            lines.append("| " + " | ".join(c.text(ci) if isinstance(c, Cell) else str(c) for c in row) + " |")
        return "\n".join(lines)

    def renders(self) -> dict[str, str]:
        """{"A": ..., "B": ...} for a two-variant table, {"": ...} otherwise."""
        return {"A": self.render(False), "B": self.render(True)} if self.variants else {"": self.render(False)}


def _run_value(cell: CellResult, key: str, places: int = 3) -> Cell:
    """One run's point and interval exactly as T1 prints them (``report_final._f`` / ``_pct``)."""
    iv = cell.ci.get(key)
    if key == "accuracy":
        right = sum(cell.confusion[g][g] for g in cell.labels)
        return Cell(RF._pct(cell.accuracy), _iv(iv.lo, iv.hi, RF._pct) if iv else "", f"({right}/{cell.n_scored})")
    point = {"balanced_accuracy": cell.balanced_accuracy, "macro_f1": cell.macro_f1}.get(key)
    if point is None:
        kind, i = key.split(":")
        scores = label_scores(cell)[cell.labels[int(i)]]
        point = (scores["predicted"] / scores["support"] if scores["support"] else float("nan")) \
            if kind == "label_rate" else scores[kind]
    return Cell(RF._f(point, places), _iv(iv.lo, iv.hi, lambda x: RF._f(x, places)) if iv else "")


def _diff_value(d: Mapping[str, Any], key: str, places: int = 3) -> Cell:
    if key == "accuracy":
        return Cell(pp(d["point"]), _iv(d["lo"], d["hi"], lambda x: signed(100 * x, 1)))
    return Cell(signed(d["point"], places), _iv(d["lo"], d["hi"], lambda x: signed(x, places)))


# ---------------------------------------------------------------------------------------
# the tables
# ---------------------------------------------------------------------------------------
def _count_words(rows: Sequence[Mapping[str, Any]]) -> str:
    n = Counter(r["strata"]["arm_source"] for r in rows)
    return ", ".join(f"{name} {n[s]}" for s, (name, _) in SOURCES.items() if n[s])


def _label_cell(cell: CellResult, i: int) -> tuple[str, int]:
    key = cell.labels[i]
    return LABEL_WORDS[key], label_scores(cell)[key]["support"]


def main_table(c: Comparison) -> Table:
    """Part 1: the headline scores and each label's F1, both versions, each run and the difference."""
    rows: list[tuple[Any, ...]] = []
    for version in VERSIONS:
        vrows = version_rows(c.runs.rows["mvkg"], version)
        name = ("Three-class version" if version == "three_class" else "Complete two-label version")
        rows.append((f"*{name}: {len(vrows)} statements ({_count_words(vrows)})*", "", "", ""))
        cm, cr = c.cells[("mvkg", version, "all")], c.cells[("raw", version, "all")]
        words = "three-class" if version == "three_class" else "two-label"
        for key, label in (("balanced_accuracy", f"{words} balanced accuracy"), ("macro_f1", f"{words} macro F1"),
                           ("accuracy", f"{words} accuracy")):
            rows.append((label, _run_value(cm, key), _run_value(cr, key), _diff_value(c.diffs[(version, "all", key)], key)))
        indices = range(len(cm.labels)) if version == "three_class" else [cm.labels.index("1")]
        for i in indices:
            label, support = _label_cell(cm, i)
            what = f"F1 of {label} ({support} statements)" if version == "three_class" \
                else f"binary F1: F1 of {label} ({support} statements)"
            key = f"f1:{i}"
            rows.append((what, _run_value(cm, key), _run_value(cr, key), _diff_value(c.diffs[(version, "all", key)], key)))
    return Table("main", "MVKG against raw Sonnet 5.5: the headline scores", ("score", "~MVKG", "~raw Sonnet 5.5",
                 "~difference (MVKG − raw)"), tuple(rows), variants=True)


def overlap_table(c: Comparison) -> Table:
    """Part 1: right on the same statements? Each statement on its own labels (``grade``)."""
    pairs = overlap(c.runs.rows["mvkg"], c.runs.rows["raw"])
    if pairs[("none", "none")] or any("none" in k for k in pairs):
        raise ScoresError("a statement without an answer: the overlap table has no row for it")
    m_right = pairs[("right", "right")] + pairs[("right", "wrong")]
    r_right = pairs[("right", "right")] + pairs[("wrong", "right")]
    total = sum(pairs.values())
    rows = (("MVKG right", pairs[("right", "right")], pairs[("right", "wrong")], m_right),
            ("MVKG wrong", pairs[("wrong", "right")], pairs[("wrong", "wrong")], total - m_right),
            ("total", r_right, total - r_right, total))
    return Table("overlap", "Right on the same statements? Each statement graded on its own labels",
                 ("", "raw Sonnet 5.5 right", "raw Sonnet 5.5 wrong", "total"), rows)


def graph_size_table(c: Comparison, *, manifest_dir: Path = MANIFESTS) -> Table:
    """Part 2: each document's MVKG export and trimmed graph against the document the judge reads (characters), from
    the MGN run's manifest, checked against its prediction rows and the item files."""
    articles = _manifest(MGN_RUN, manifest_dir)["mvkg"]["articles"]
    digests = FB.read_text_digests()
    rows = c.runs.rows["mvkg"]
    doc_of = {r["item_id"]: digests[r["item_id"]]["evidence_sha256"] for r in rows}
    per_doc: dict[str, dict[str, Any]] = {}
    for r in rows:
        d = per_doc.setdefault(doc_of[r["item_id"]], {"source": r["strata"]["arm_source"],
                                                      "chars": r["evidence_chars"], "n": 0})
        if (d["source"], d["chars"]) != (r["strata"]["arm_source"], r["evidence_chars"]):
            raise ScoresError(f"{r['item_id']}: its document's source or length differs from another statement's")
        d["n"] += 1
    by_article = {a["evidence_sha256"]: a for a in articles}
    if set(by_article) != set(per_doc) or len(articles) != len(per_doc):
        raise ScoresError("the MGN manifest's articles are not the pinned statements' documents, one each")
    graph_rows = {r["item_id"]: r for r in read_items(_predictions(MGN_RUN))}
    for sha, d in per_doc.items():
        a = by_article[sha]
        if a["n_statements"] != d["n"]:
            raise ScoresError(f"article {a['article_id']}: {a['n_statements']} statements in the manifest, {d['n']} here")
        for item_id in (i for i, s in doc_of.items() if s == sha):
            g = graph_rows[item_id]
            if (g["mvkg_article_id"], g["mvkg_graph_chars"]) != (a["article_id"], a["graph_chars"]):
                raise ScoresError(f"{item_id}: its prediction row names another graph than the manifest")

    def summary(values: Sequence[float], places: int = 0) -> str:
        fmt = (lambda x: f"{x:,.0f}") if places == 0 else (lambda x: f"{x:.{places}f}")
        return f"{fmt(statistics.median(values))} ({fmt(min(values))}–{fmt(max(values))})"

    out = []
    for source in [*SOURCES, None]:
        docs = [(sha, d) for sha, d in per_doc.items() if source is None or d["source"] == source]
        name = "all" if source is None else SOURCES[source][0]
        out.append((name, len(docs), sum(d["n"] for _, d in docs), summary([d["chars"] for _, d in docs]),
                    f"{statistics.median(by_article[sha]['export_chars'] for sha, _ in docs):,.0f}",
                    summary([by_article[sha]["graph_chars"] for sha, _ in docs]),
                    summary([by_article[sha]["graph_chars"] / d["chars"] for sha, d in docs], 2)))
    return Table("graph_sizes", "MVKG's graphs against the documents, in characters",
                 ("source", "documents", "statements", "document text: median (range)",
                  "MVKG's whole export: median", "graph after trimming: median (range)",
                  "graph ÷ document: median (range)"), tuple(out))


def statements_table(c: Comparison) -> Table:
    """Part 2: which statements of the big pilot's scientific half are compared, and their gold labels. Stops unless
    they are every CovidQA and CAP statement and the MSumBench statements on research articles (by the PubMed Central
    article type the research-paper package selects on), and no ClimateCheck statement."""
    from scripts.export_research_paper_subset import PMC_ARTICLE_TYPES, RESEARCH_ARTICLE

    digests = FB.read_text_digests()
    pinned = set(c.runs.subset.ids)

    def part(item: Mapping[str, Any]) -> str:
        source = item["strata"]["arm_source"]
        if source.startswith("climatecheck"):
            return "ClimateCheck (test split and 2026 training portion)"
        if source == "msumbench_medical":
            kind = PMC_ARTICLE_TYPES[item["strata"]["doc_id"]]
            return "MSumBench, research articles" if kind == RESEARCH_ARTICLE else f"MSumBench, {kind.replace('-', ' ')}s"
        return SOURCES[source][0]

    parts: dict[str, list[dict[str, Any]]] = {}
    for item in read_items(ITEMS):
        parts.setdefault(part(item), []).append(item)
    order = ["ClimateCheck (test split and 2026 training portion)", "MSumBench, research articles", "CovidQA", "CAP"]
    rows, n_all, docs_all, kept_all, kept_docs_all = [], 0, set(), 0, set()
    for name, members in sorted(parts.items(), key=lambda kv: (order.index(kv[0]) if kv[0] in order
                                                               else order.index("MSumBench, research articles") + 0.5,
                                                               kv[0])):
        kept = [m for m in members if m["item_id"] in pinned]
        whole = name in ("MSumBench, research articles", "CovidQA", "CAP")
        if len(kept) != (len(members) if whole else 0):
            raise ScoresError(f"{name}: {len(kept)} of its {len(members)} statements are compared, not "
                              f"{'all' if whole else 'none'} as the file says")
        docs = {digests[m["item_id"]]["evidence_sha256"] for m in members}
        kept_docs = {digests[m["item_id"]]["evidence_sha256"] for m in kept}
        if kept and all(m.get("gold_3class") in GOLD_3CLASS for m in kept):
            n = Counter(m["gold_3class"] for m in kept)
            labels = ", ".join(f"{n[g]} {LABEL_WORDS[g]}" for g in GOLD_3CLASS)
        elif kept:
            n = Counter(m["gold_binary"] for m in kept)
            labels = f"{n[0]} supported, {n[1]} unsupported (two labels)"
        else:
            labels = DASH
        rows.append((name, f"{len(members)} ({len(docs)})", f"{len(kept)} ({len(kept_docs)})", labels))
        n_all, kept_all = n_all + len(members), kept_all + len(kept)
        docs_all |= docs
        kept_docs_all |= kept_docs
    if kept_all != len(pinned):
        raise ScoresError(f"{kept_all} compared statements found in {ITEMS}, not the pin's {len(pinned)}")
    n = Counter(m["gold_binary"] for ms in parts.values() for m in ms if m["item_id"] in pinned)
    rows.append(("all", f"{n_all} ({len(docs_all)})", f"{kept_all} ({len(kept_docs_all)})",
                 f"{n[0]} supported, {n[1]} unsupported (two labels)"))
    return Table("statements", "The statements compared, from the big pilot's scientific half", (
        "part of the scientific half", "statements (documents)", "compared (documents)",
        "gold labels of the compared statements"), tuple(rows))


def label_table(c: Comparison) -> Table:
    """Part 2: each label's verdict count, precision, recall, F1 and label rate, both versions."""
    rows: list[tuple[Any, ...]] = []
    for version in VERSIONS:
        cm, cr = c.cells[("mvkg", version, "all")], c.cells[("raw", version, "all")]
        n = cm.n_scored
        rows.append((f"*{'Three-class version' if version == 'three_class' else 'Complete two-label version'}: "
                     f"{n} statements*", "", "", "", ""))
        for i, key in enumerate(cm.labels):
            label, support = _label_cell(cm, i)
            flag = f" ⚠️ fewer than {FEW} statements" if support < FEW else ""
            said = (label_scores(cm)[key]["predicted"], label_scores(cr)[key]["predicted"])
            rows.append((f"{label} ({support} statements){flag}", "times said", said[0], said[1],
                         signed_int(said[0] - said[1])))
            for kind, words, places in (("precision", "precision", 3), ("recall", "recall", 3), ("f1", "F1", 3),
                                        ("label_rate", "label rate (said ÷ gold)", 2)):
                k = f"{kind}:{i}"
                rows.append(("", words, _run_value(cm, k, places), _run_value(cr, k, places),
                             _diff_value(c.diffs[(version, "all", k)], k, places)))
    return Table("labels", "Each label's scores", ("gold label", "score", "~MVKG", "~raw Sonnet 5.5",
                 "~difference (MVKG − raw)"), tuple(rows), variants=True)


def confusion_tables(c: Comparison) -> list[Table]:
    """Part 2: each run's 3x3 matrix on the 112 and 2x2 matrix on the 142 (gold in rows, verdicts in columns), and every
    verdict given on all 142."""
    out = []
    for version in VERSIONS:
        cm, cr = c.cells[("mvkg", version, "all")], c.cells[("raw", version, "all")]
        labels = cm.labels
        rows = []
        for g in labels:
            rows.append((f"{LABEL_WORDS[g]} ({cm.support[g]})", *(cm.confusion[g][p] for p in labels),
                         *(cr.confusion[g][p] for p in labels)))
        rows.append((f"all verdicts ({cm.n_scored})", *(sum(cm.confusion[g][p] for g in labels) for p in labels),
                     *(sum(cr.confusion[g][p] for g in labels) for p in labels)))
        headers = ("gold label (statements)", *(f"MVKG: {LABEL_WORDS[p]}" for p in labels),
                   *(f"raw: {LABEL_WORDS[p]}" for p in labels))
        title = ("Confusion, three classes (the 112 three-label statements)" if version == "three_class"
                 else "Confusion, two labels (all 142 statements)")
        out.append(Table(f"confusion_{version}", title, headers, tuple(rows)))
    verdicts = {run: Counter(r["pred_3class"] for r in c.runs.rows[run]) for run in RUNS}
    cap = {run: Counter(r["pred_3class"] for r in source_rows(c.runs.rows[run], "cap_english")) for run in RUNS}
    rows = [(LABEL_WORDS[v], verdicts["mvkg"][v] - cap["mvkg"][v], cap["mvkg"][v], verdicts["mvkg"][v],
             verdicts["raw"][v] - cap["raw"][v], cap["raw"][v], verdicts["raw"][v]) for v in GOLD_3CLASS]
    out.append(Table("verdicts", "Every verdict given, by source", (
        "verdict", "MVKG: MSumBench and CovidQA", "MVKG: CAP", "MVKG: all", "raw: MSumBench and CovidQA", "raw: CAP",
        "raw: all"), tuple(rows)))
    return out


def source_table(c: Comparison) -> Table:
    """Part 2: each source on its own labels: right / wrong, accuracy and macro F1, each run and the difference."""
    rows: list[tuple[Any, ...]] = []
    digests = FB.read_text_digests()
    for source, (name, version) in SOURCES.items():
        cm, cr = c.cells[("mvkg", version, source)], c.cells[("raw", version, source)]
        n = cm.n_scored
        docs = len({digests[r["item_id"]]["evidence_sha256"] for r in source_rows(c.runs.rows["mvkg"], source)})
        groups = len(c.paired[(version, source)].side.groups)
        if docs != groups:
            raise ScoresError(f"{name}: {docs} documents but {groups} bootstrap groups")
        flag = f" ⚠️ fewer than {FEW} statements" if n < FEW else ""
        right = {run: sum(cell.confusion[g][g] for g in cell.labels) for run, cell in (("mvkg", cm), ("raw", cr))}
        gained = right["mvkg"] - right["raw"]
        rows.append((f"{name}: {n} statements, {docs} documents; {GRADING_WORDS[version]}{flag}", "right / wrong",
                     f"{right['mvkg']} / {n - right['mvkg']}", f"{right['raw']} / {n - right['raw']}",
                     f"{signed_int(gained)} right" if gained else "same"))
        for key, words in (("accuracy", "accuracy"), ("macro_f1", "macro F1")):
            vm, vr = _run_value(cm, key), _run_value(cr, key)
            if key == "accuracy":     # the right / wrong row carries the counts
                vm, vr = Cell(vm.point, vm.interval), Cell(vr.point, vr.interval)
            rows.append(("", words, vm, vr, _diff_value(c.diffs[(version, source, key)], key)))
    return Table("sources", "Each source on its own labels", ("source", "score", "~MVKG", "~raw Sonnet 5.5",
                 "~difference (MVKG − raw)"), tuple(rows), variants=True)


def _gold_words(row: Mapping[str, Any]) -> str:
    if row.get("gold_3class") in GOLD_3CLASS:
        return LABEL_WORDS[row["gold_3class"]]
    return ("supported" if row["gold_binary"] == 0 else "unsupported") + " (two labels)"


def one_sided_table(c: Comparison) -> Table:
    """Part 2: every statement exactly one run got right (``grade``): ids, labels and verdicts, no text."""
    rows = []
    for m, r in zip(c.runs.rows["mvkg"], c.runs.rows["raw"]):
        gm, gr = _graded(m, "own"), _graded(r, "own")
        if {gm, gr} == {"right", "wrong"}:
            rows.append((f"`{m['item_id']}`", SOURCES[m["strata"]["arm_source"]][0], _gold_words(m),
                         LABEL_WORDS[m["pred_3class"]], LABEL_WORDS[r["pred_3class"]],
                         "MVKG" if gm == "right" else "raw Sonnet 5.5"))
    return Table("one_sided", "The statements only one run got right", (
        "statement", "source", "gold label", "MVKG said", "raw Sonnet 5.5 said", "right"), tuple(rows))


def identical_table(c: Comparison) -> Table:
    """Part 2: how often the two runs gave the identical verdict, by how they were graded."""
    groups = {("right", "right"): "both right", ("right", "wrong"): "only MVKG right",
              ("wrong", "right"): "only raw right", ("wrong", "wrong"): "both wrong"}
    counts = {k: Counter() for k in groups}
    for m, r in zip(c.runs.rows["mvkg"], c.runs.rows["raw"]):
        key = (_graded(m, "own"), _graded(r, "own"))
        counts[key]["n"] += 1
        counts[key]["same"] += m["pred_3class"] == r["pred_3class"]
        counts[key]["same2"] += (m["pred_3class"] == "supported") == (r["pred_3class"] == "supported")
    total = Counter()
    for one in counts.values():
        total.update(one)
    rows = [(groups[k], v["n"], v["same"], v["n"] - v["same"], v["same2"]) for k, v in counts.items()]
    rows.append(("all", total["n"], share(total["same"], total["n"]), share(total["n"] - total["same"], total["n"]),
                 share(total["same2"], total["n"])))
    return Table("identical", "Identical verdicts", (
        "statements", "count", "same verdict", "different verdict", "same reading as supported vs. unsupported"),
        tuple(rows))


def mcnemar_table(c: Comparison) -> Table:
    """Part 2: statements only one run got right, per grading and source, with the exact two-sided McNemar p."""
    m_all, r_all = c.runs.rows["mvkg"], c.runs.rows["raw"]
    specs = [("all 142, each statement on its own labels", m_all, r_all, "own")]
    for source, (name, version) in SOURCES.items():
        specs.append((f"{name} ({len(source_rows(m_all, source))}), {GRADING_WORDS[version]}",
                      source_rows(m_all, source), source_rows(r_all, source), "own"))
    m3, r3 = version_rows(m_all, "three_class"), version_rows(r_all, "three_class")
    specs.append((f"the {len(m3)} three-label statements, three classes", m3, r3, "three"))
    specs.append((f"all {len(m_all)}, two labels", m_all, r_all, "two"))
    rows = []
    for words, m, r, how in specs:
        pairs = overlap(m, r, how)
        p = mcnemar(pairs)
        rows.append((words, sum(pairs.values()), pairs[("right", "right")], pairs[("right", "wrong")],
                     pairs[("wrong", "right")], pairs[("wrong", "wrong")], f"{p:.3f}" if p >= 0.001 else "< 0.001"))
    return Table("mcnemar", "Only one run right, and the exact McNemar test", (
        "statements and grading", "statements", "both right", "only MVKG right", "only raw right", "both wrong",
        "exact two-sided McNemar p"), tuple(rows))


@functools.lru_cache(maxsize=1)
def mirror_runs(manifest_dir: Path = MANIFESTS) -> tuple[tuple[dict[str, str | None], ...], dict[str, str], str]:
    """Raw Sonnet 5.5's three lenient + list runs on the mirrored pilot: (per run item_id -> verdict, item_id -> gold,
    the one judge prompt they share), each half checked as ``mirror_pilot_sd.results`` checks it."""
    cfg = next(c for c in MIRROR if c["name"] == MIRROR_NAME)
    items = {h: read_items(MIRROR_ITEMS[h]) for h in HALVES}
    shas = {h: sha256_file(MIRROR_ITEMS[h]) for h in HALVES}
    gold = {i["item_id"]: i["gold_3class"] for h in HALVES for i in items[h]}
    prompts, out = set(), []
    for run in cfg["runs"]:
        verdicts: dict[str, str | None] = {}
        for h, rid in zip(HALVES, run):
            man = _manifest(rid, manifest_dir)
            if man["items_sha256"] != shas[h] or (man["model_key"], man["prompt_condition"], man["sub_condition"]) != (
                    cfg["model_key"], cfg["cond"], cfg["sub"]):
                raise ScoresError(f"{rid} is not {MIRROR_NAME} on the mirrored pilot's {h} half")
            prompts.add(man["prompt_sha256"][:12])
            rows = read_items(_predictions(rid))
            if sorted(r["item_id"] for r in rows) != sorted(i["item_id"] for i in items[h]):
                raise ScoresError(f"{rid}: its statements are not the mirrored pilot's {h} half, once each")
            verdicts.update({r["item_id"]: r.get("pred_3class") for r in rows})
        out.append(verdicts)
    if len(prompts) != 1:
        raise ScoresError(f"the three mirrored-pilot runs used {len(prompts)} judge prompts")
    return tuple(out), gold, next(iter(prompts))


def reask_table(c: Comparison) -> Table:
    """Part 2: what re-asking alone moves: raw Sonnet 5.5's three mirrored-pilot runs, pair by pair (other statements,
    an earlier wording of the prompt), and MVKG against raw on the 142 for comparison."""
    runs, gold, prompt = mirror_runs()
    if prompt == PROMPTS["raw"]:
        raise ScoresError("the mirrored-pilot runs used raw Sonnet's own prompt: the file says an earlier wording")
    half_of = {i["item_id"]: h for h in HALVES for i in read_items(MIRROR_ITEMS[h])}
    sources = Counter(i["strata"]["arm_source"] for i in read_items(MIRROR_ITEMS["scientific"]))
    names = {"climatecheck": "ClimateCheck", "covidqa": "CovidQA"}
    if set(sources) != set(names):
        raise ScoresError(f"the mirrored pilot's scientific half holds {sorted(sources)}, not ClimateCheck and CovidQA")
    sci = ", ".join(f"{sources[s]} {name}" for s, name in names.items())
    rows = []
    for words, halves in ((f"scientific half ({sci})", ("scientific",)), ("both halves", HALVES)):
        for a, b in combinations(range(len(runs)), 2):
            ids = [i for i in gold if half_of[i] in halves and runs[a][i] in GOLD_3CLASS and runs[b][i] in GOLD_3CLASS]
            verdict = sum(runs[a][i] != runs[b][i] for i in ids)
            right = sum((runs[a][i] == gold[i]) != (runs[b][i] == gold[i]) for i in ids)
            rows.append((f"run {a + 1} against run {b + 1}, {words}", len(ids), share(verdict, len(ids)),
                         share(right, len(ids))))
    m, r = c.runs.rows["mvkg"], c.runs.rows["raw"]
    pairs = overlap(m, r)
    n = sum(pairs.values())
    rows.append((f"for comparison: MVKG against raw Sonnet 5.5, the {n} research-paper statements", n,
                 share(sum(x["pred_3class"] != y["pred_3class"] for x, y in zip(m, r)), n),
                 share(pairs[("right", "wrong")] + pairs[("wrong", "right")], n)))
    return Table("reask", "What re-asking alone moves (raw Sonnet 5.5, mirrored pilot)", (
        "runs compared", "statements", "verdict differs", "right / wrong differs"), tuple(rows))


def tables(c: Comparison, *, manifest_dir: Path = MANIFESTS) -> list[Table]:
    """Every table of the file, in the file's order."""
    return [main_table(c), overlap_table(c), graph_size_table(c, manifest_dir=manifest_dir), statements_table(c),
            label_table(c), *confusion_tables(c), source_table(c), one_sided_table(c), identical_table(c),
            mcnemar_table(c), reask_table(c)]


def rendered(all_tables: Sequence[Table]) -> dict[str, str]:
    """``<key>`` or ``<key>/<A|B>`` -> the table's markdown."""
    return {(f"{t.key}/{v}" if v else t.key): text for t in all_tables for v, text in t.renders().items()}


# ---------------------------------------------------------------------------------------
# --check-doc
# ---------------------------------------------------------------------------------------
#: names that hold a decimal but are not numbers: model names, section numbers, a heading's number (the version
#: strings, such as a CLI version, and names glued to a number, such as Qwen3.5, are never matched by NUMBER below)
NOT_NUMBERS: Final[tuple[re.Pattern[str], ...]] = (
    re.compile(r"\b(?:Sonnet|Opus|Haiku|Fable|Luna)\s+\d+(?:\.\d+)?"),
    re.compile(r"\b(?:Sections?|§)\s*\d+(?:\.\d+)*"),
    re.compile(r"^#+\s*\d+(?:\.\d+)*", re.M),
)
NUMBER: Final[re.Pattern[str]] = re.compile(r"(?<![\w.])[+\-−]?\d+\.\d+%?(?![.\d]*\d)|(?<![\w.])\d+%")


def table_blocks(text: str) -> list[str]:
    """Every markdown table in ``text``: runs of lines starting with ``|``."""
    blocks, cur = [], []
    for line in text.splitlines():
        if line.startswith("|"):
            cur.append(line.rstrip())
        elif cur:
            blocks.append("\n".join(cur))
            cur = []
    if cur:
        blocks.append("\n".join(cur))
    return blocks


def _strip_code(text: str) -> str:
    text = re.sub(r"```.*?```", " ", text, flags=re.S)
    return re.sub(r"`[^`\n]*`", " ", text)


def number_tokens(text: str) -> list[str]:
    """Every decimal and percentage written in ``text`` (code and names left out), the minus sign normalised."""
    text = _strip_code(text)
    for pattern in NOT_NUMBERS:
        text = pattern.sub(" ", text)
    return [t.replace("−", "-") for t in NUMBER.findall(text)]


def check_doc(path: Path, generated: Mapping[str, str]) -> list[str]:
    """The differences between a context file and the tables computed now; [] when there are none."""
    text = Path(path).read_text(encoding="utf-8")
    problems = []
    blocks = table_blocks(text)
    for key, table in generated.items():
        if table not in blocks:
            problems.append(f"table {key} is not in the file as computed now")
    known = set(generated.values())
    for block in blocks:
        if block not in known:
            problems.append(f"a table in the file is not one computed now (first line: {block.splitlines()[0][:100]})")
    in_tables = set(number_tokens("\n".join(generated.values())))
    magnitudes = {t.lstrip("+-") for t in in_tables}
    for token in dict.fromkeys(number_tokens(text)):
        if token in in_tables or (token[0] not in "+-" and token in magnitudes):
            continue
        problems.append(f"the file writes {token!r}, which no table computed now holds")
    return problems


# ---------------------------------------------------------------------------------------
# the command line
# ---------------------------------------------------------------------------------------
def _print_tables(c: Comparison, all_tables: Sequence[Table]) -> None:
    runs = c.runs
    print(f"MVKG: {MGN_RUN} (judge prompt {PROMPTS['mvkg']})")
    print(f"raw Sonnet 5.5: {runs.raw_run} cut to the {len(runs.subset.ids)} statements of {runs.subset.pin}"
          f" + re-ask {', '.join(runs.reask_runs)} (judge prompt {PROMPTS['raw']}); refusals replaced: "
          + ", ".join(runs.reasked))
    print(f"intervals: post-stratified cluster bootstrap, {c.resamples:,} redraws, seed {SEED}; "
          "differences paired (one side holding both runs)\n")
    for t in all_tables:
        for variant, text in t.renders().items():
            name = {"A": " — Variant A, without intervals", "B": " — Variant B, with 95% intervals"}.get(variant, "")
            print(f"### {t.key}: {t.title}{name}\n\n{text}\n")


def main(argv: Sequence[str] | None = None) -> int:
    configure_console()
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--tables", action="store_true", help="print every table, the score tables in both variants")
    mode.add_argument("--check-doc", type=Path, metavar="PATH",
                      help="compare a context file's tables and numbers with the tables computed now (exit 1 on any "
                           "difference)")
    args = parser.parse_args(argv)
    try:
        c = compute()
        all_tables = tables(c)
    except (ScoresError, ValueError, OSError, KeyError) as exc:
        print(f"⛔ {exc}", file=sys.stderr)
        return 2
    if args.tables:
        _print_tables(c, all_tables)
        return 0
    problems = check_doc(args.check_doc, rendered(all_tables))
    if problems:
        print(f"⛔ {args.check_doc}: {len(problems)} difference(s)")
        print("\n".join(f"  {p}" for p in problems))
        return 1
    print(f"✓ {args.check_doc}: every table as computed now ({len(rendered(all_tables))}), every decimal and "
          "percentage in them")
    return 0


if __name__ == "__main__":
    sys.exit(main())
