"""Section 5.3, "The Domain Gap": every table, figure and number of its context file
(``The Domain Gap.md``), on the evaluation subset (the big pilot, ``items/items_final_bigpilot_*``:
970 statements, 479 scientific and 491 general; its three-class version 909, 449 + 460).

The domain gap of a configuration is its score on the scientific half minus its score on the general half (negative:
worse on scientific text), each half redrawn by its own groups and kept at its own label × length counts
(``analysis.final_benchmark_stats.arm_delta``: the post-stratified cluster bootstrap, 10,000 redraws, seed
20260731; the report's T1 draws the same).

The gap is reported on two labels (supported vs. unsupported) on the three-class version (909 statements,
449 + 460): CAP has no three-class label, so only without it are the two halves matched on all three labels, and
detectors catch not-mentioned statements less often than contradicted ones (Chen et al. 2026, Table 11), so an
unmatched mix could move a two-label gap by itself. Five scores (``SCORES``): two-label balanced accuracy on the
three-class version (``ba2t``: reported and tested) and its accuracy (``acc2t``, "only if accuracy is reported");
three-class balanced accuracy (``ba3``, descriptive); and the complete version's two-label balanced accuracy and
accuracy (``ba2``, ``acc2``: the check, CAP included, the version reported earlier). The run-to-run SDs of the
two-label scores are the SD document's two-label rows for both versions. Four questions, in the section's order:

* **H2** (primary): does every plain detector score lower on scientific text? Each plain detector's gap
  (Claude Opus 5.5, Claude Sonnet 5.5, GPT-6 Luna), tested on two-label balanced accuracy on the three-class version
  under Section 4.4's rule with the predicted sign negative. The comparisons list's own "domain gap" items must give
  exactly these numbers.
* **Q1**: do stronger models have a smaller gap? (The Artificial Analysis Intelligence Index v4.3.2 ranks Opus 5.5
  above Sonnet 5.5 above GPT-6 Luna.) Stronger minus weaker gap, paired (``gap_change``): Opus 5.5 − Sonnet 5.5,
  Sonnet 5.5 − GPT-6 Luna. Exploratory: notable or not, never a verdict.
* **Q3**: does the plain detector's gap carry over to its constructions? Each of the 12 constructions' gap minus its
  plain detector's (the gap change), paired: KEEPS, CHANGES or UNCLEAR. Descriptive; never "narrowing the gap".
* **Q2**: did a construction that does better than its plain detector do so by narrowing the gap? Asked only of a
  construction that passes H5 (Section 5.1's SUPPORTED: construction minus plain, both halves together, Section 4.4's
  rule, on the complete version as Section 5.1 tests it: ``GATE_OF``), separately for two-label balanced accuracy and
  for accuracy; whether it narrows the gap is judged on the section's own score.

Section 4.4's rule and its SDs are Section 5.1's (``effect_of_constructions.apply_rule`` / ``run_to_run_sds``): the SD
of a gap is √(SD_sci² + SD_gen²) of the configuration's own rows of the SD document, the SD of a change of gaps the
same over the four rows involved. A gap or a change of gaps is notable when its 95% interval excludes zero and it is
larger than its SD (where an SD is missing the third condition cannot be checked and is left out, as in Section 5.1).

How (no second implementation of anything): the runs are the comparisons registry's (``final_benchmark_main.
BIGPILOT_RUNS``), loaded and checked by Section 5.2's ``overall_model_comparison.load_runs`` (the list's loader with
its condition checks, cuts and re-asks; Section 5.1's run checks); every run's per-half scores are checked against its
published T1.md (``check_t1``, and the three-class version's two-label rows: ``check_t1_two_label``) and must equal
``arm_delta``'s halves; every plain gap, every gap change and every
difference between plain gaps must equal the comparisons list's own item (``final_benchmark_main.evaluate``; the
Sonnet 5.5 − GPT-6 Luna difference is the list's GPT-6 Luna − Sonnet 5.5 turned round); the H5 gate is the list's
"configuration vs plain" comparisons with Section 5.1's rule, and when Section 5.1's file exists each construction it
marks SUPPORTED must be exactly the ones passing here.

A big-pilot run of an Anthropic model that is not registered, or does not load or pass its checks, stops the
computation and names it with where it was looked for; so does any other configuration without a run.
``--allow-missing`` computes a draft, every number involving it "not run yet"; a draft writes figures and JSON only to
paths named on the command line, never the paper's folder or ``results/comparisons/``. Registering a run that lands:
see ``analysis.overall_model_comparison``'s docstring (the same registry serves Sections 5.1-5.3).

Reads committed predictions, manifests, item files, T1/T9 tables and the SD document; makes no call. Writes only with
``--figure`` (both figures as PNG at 300 dpi and SVG, every plotted number as JSON).

    python -m analysis.domain_gap_section --runs           # the 15 runs and their checks; no bootstrap
    python -m analysis.domain_gap_section --tables
    python -m analysis.domain_gap_section --figure
    python -m analysis.domain_gap_section --check-doc "<path to The Domain Gap.md>"
    ... --allow-missing [--figures-dir DIR --json-out PATH]  # a draft while runs are still missing

``--check-doc`` recomputes every table, requires each one verbatim in the file and every table in the file to be one of
them, and every decimal and percentage written in the file to appear in them; exit 1 on any difference.
"""

from __future__ import annotations

import argparse
import json
import math
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable, Final, Mapping, Sequence

from analysis import effect_of_constructions as EC
from analysis.paper_dir import paper_path
from analysis import final_benchmark_main as FM
from analysis import final_benchmark_stats as FS
from analysis import forest_figure as FF
from analysis import overall_model_comparison as OM
from analysis import run_to_run_sd_appendix as RA
from analysis.mvkg_vs_raw_scores import Cell, Table, _iv, _run_value, check_doc, rendered
from src import final_benchmark as FB
from src import report_final as RF
from src.artifacts import configure_console
from src.paths import comparison_json, final_md
from src.score import BOOTSTRAP_RESAMPLES, SEED, CellResult

__all__ = ["AnthropicRunsMissing", "DomainGapError", "GapPair", "Result", "SCORES", "SectionScore",
           "check_against_section_5_1", "check_t1_two_label", "compute", "draw_figure", "h2_rule", "narrows", "notable",
           "q3_category", "tables"]

DOC: Final[Path] = final_md("The Domain Gap")
CONTEXT_COPY: Final[Path | None] = paper_path("Context", "The Domain Gap.md")
SECTION_5_1_DOC: Final[Path] = EC.DOC
FIGURES_DIR: Final[Path | None] = EC.PAPER_FIGURES
FIGURE_STEMS: Final[dict[str, str]] = {"main": "fig_domain_gap", "with_accuracy": "fig_domain_gap_with_accuracy"}
JSON_STEM: Final[str] = "domain_gap"
STATEMENT_SET: Final[str] = OM.STATEMENT_SET

#: the three models, strongest first (Artificial Analysis Intelligence Index v4.3.2)
MODELS: Final[tuple[str, ...]] = ("opus55", "sonnet55", "luna")
#: the models with constructions (Section 5.1's)
CONSTRUCTION_MODELS: Final[tuple[str, ...]] = EC.MODELS
CONSTRUCTIONS: Final[tuple[str, ...]] = EC.CONSTRUCTIONS
#: the figure's rows, in the section's order
ROWS: Final[tuple[str, ...]] = ("plain", *CONSTRUCTIONS)
@dataclass(frozen=True)
class SectionScore:
    """A score of this section: its version, grading (``final_benchmark_stats.GRADINGS``) and metric, the scope T1
    scores it with, its name in words, and its key in Section 5.1's SDs."""

    key: str
    version: str
    grading: str
    metric: str
    scope: str
    words: str
    sd_key: str

    @property
    def percent(self) -> bool:
        return self.metric == "accuracy"


#: the section's scores. ``ba2t`` / ``acc2t`` (two labels on the three-class version) are the reported ones;
#: ``ba3`` is descriptive; ``ba2`` / ``acc2`` (the complete version, Section 5.2's keys) are the check. The two-label
#: scores of both versions take the SD document's two-label rows.
SCORES: Final[dict[str, SectionScore]] = {s.key: s for s in (
    SectionScore("ba2t", "three_class", "two_class_all", "balanced_accuracy", "S1",
                 "two-label balanced accuracy, three-class version", "two_label_ba"),
    SectionScore("acc2t", "three_class", "two_class_all", "accuracy", "S1",
                 "two-label accuracy, three-class version", "accuracy"),
    SectionScore("ba3", "three_class", "headline", "balanced_accuracy", "S3", "three-class balanced accuracy",
                 "three_class_ba"),
    SectionScore("ba2", "complete", "two_class", "balanced_accuracy", OM.SCOPE["complete"],
                 "two-label balanced accuracy, complete version", "two_label_ba"),
    SectionScore("acc2", "complete", "two_class", "accuracy", OM.SCOPE["complete"],
                 "two-label accuracy, complete version", "accuracy"),
)}
SCORE_KEYS: Final[tuple[str, ...]] = tuple(SCORES)
TESTED: Final[str] = "ba2t"
#: the scores the paper reports: the tested one, then accuracy ("only if accuracy is reported")
REPORTED_SCORES: Final[tuple[str, str]] = ("ba2t", "acc2t")
#: the check: the complete version (CAP included), the version Section 5.3 reported earlier
CHECK_SCORES: Final[tuple[str, str]] = ("ba2", "acc2")
#: the H5 gate is Section 5.1's (complete version, both halves together): the gate score each section score takes
GATE_OF: Final[dict[str, str]] = {"ba2t": "ba2", "acc2t": "acc2", "ba3": "ba3", "ba2": "ba2", "acc2": "acc2"}
GATE_SCORES: Final[tuple[str, ...]] = ("ba2", "acc2", "ba3")
#: the SD tables: one column set per SD document row (the two-label rows serve both versions)
SD_SCORES: Final[tuple[str, ...]] = ("ba2t", "acc2t", "ba3")
SD_WORDS: Final[dict[str, str]] = {"ba2t": "two-label balanced accuracy (both versions)",
                                   "acc2t": "two-label accuracy (both versions)",
                                   "ba3": "three-class balanced accuracy"}
#: the comparisons list's id token of each score
LIST_TOKEN: Final[dict[str, str]] = {"ba2t": "three_class_two_label", "acc2t": "three_class_two_label:accuracy",
                                     "ba3": "three_class", "ba2": "complete", "acc2": "complete:accuracy"}
#: what the paper does with each score (table titles)
REPORT: Final[dict[str, str]] = {"ba2t": "reported", "acc2t": "only if accuracy is reported", "ba3": "descriptive",
                                 "ba2": "the check", "acc2": "the check"}
HALVES: Final[tuple[str, str]] = ("scientific", "general")
ROLE: Final[dict[str, str]] = {"ba2t": "tested (H2)", "acc2t": "only if accuracy is reported",
                               "ba3": "descriptive", "ba2": "check (complete version)",
                               "acc2": "check (complete version)"}
GATE_ROLE: Final[dict[str, str]] = {"ba2": "the gate for the reported score",
                                    "acc2": "the gate only if accuracy is reported", "ba3": "descriptive"}
#: the two versions, the reported one first
VERSIONS: Final[tuple[str, str]] = ("three_class", "complete")
SHORT: Final[dict[str, str]] = OM.SHORT

KEEPS: Final[str] = "KEEPS"
CHANGES: Final[str] = "CHANGES"
UNCLEAR: Final[str] = "UNCLEAR"
NOT_RUN: Final[str] = EC.NOT_RUN
DASH: Final[str] = "—"
NO_SD: Final[str] = "no SD"
NO_SD_NOTE: Final[str] = EC.NO_SD_TEXT
ONLY_ACC: Final[str] = "only if accuracy is reported"
DATA_NOTE: Final[str] = "data for writing the text, not a table for the paper"
#: the one sentence the paper uses when no construction passes H5
NONE_PASSES: Final[str] = ("No construction scored higher than its plain detector (Section 5.1), so none could narrow "
                           "the gap usefully.")
H2_FAILS: Final[dict[str, str]] = {"sign": "the gap is not negative", "interval": "its 95% interval includes zero",
                                   "SD": "it is not larger than its SD"}

assert set(MODELS) == set(OM.MODELS) and set(GATE_SCORES) == set(OM.RULE_SCORES)
assert set(GATE_OF) == set(SCORES) and set(GATE_OF.values()) == set(GATE_SCORES)
assert all(SCORES[s].sd_key in EC.SCORES for s in SCORE_KEYS)
for _k in GATE_SCORES:          # the complete version's and the three-class headline's keys are Section 5.2's own
    _o, _m = OM.SCORES[_k], SCORES[_k]
    assert (_o.version, _o.grading, _o.metric, _o.scope, _o.sd_key) == (_m.version, _m.grading, _m.metric, _m.scope,
                                                                         _m.sd_key), _k
for _k in REPORTED_SCORES:      # the reported scores take the complete version's SD rows
    assert SCORES[_k].sd_key == SCORES[GATE_OF[_k]].sd_key and SCORES[_k].metric == SCORES[GATE_OF[_k]].metric, _k
assert set(LIST_TOKEN) == set(SCORES) == set(REPORT) == set(ROLE)
assert set(ROWS) == set(OM.CONFIGS)
assert len(FB.ARMS) == 2 and set(FB.ARMS) == set(HALVES)


class DomainGapError(RuntimeError):
    """A check failed, or two records disagree: the section would not show what the runs say. Stop and ask."""


class AnthropicRunsMissing(DomainGapError):
    """A big-pilot run of an Anthropic model this section needs is missing or fails its checks: stop and say so."""


# ---------------------------------------------------------------------------------------
# the comparisons between models (Q1)
# ---------------------------------------------------------------------------------------
@dataclass(frozen=True)
class GapPair:
    """Stronger minus weaker plain gap: ``gap_change(a=weaker, b=stronger)`` gives b's gap − a's gap."""

    stronger: str
    weaker: str

    @property
    def key(self) -> str:
        return f"{self.stronger}-{self.weaker}"

    @property
    def a(self) -> str:
        return f"{self.weaker}:plain"

    @property
    def b(self) -> str:
        return f"{self.stronger}:plain"

    @property
    def label(self) -> str:
        return f"{SHORT[self.stronger]} − {SHORT[self.weaker]}"


Q1_PAIRS: Final[tuple[GapPair, GapPair]] = (GapPair("opus55", "sonnet55"), GapPair("sonnet55", "luna"))


def _list_suffix(score: str) -> str:
    """The three-class headline gap changes (the list's first ones) carry no suffix; every other score its id token."""
    return "" if score == "ba3" else f":{LIST_TOKEN[score]}"


def q1_list_id(pair: GapPair, score: str) -> tuple[str, int]:
    """(the comparisons list's id of the same two plain gaps, +1 when it subtracts as we do, −1 when the other way):
    the list writes every other model minus the reference model (``final_benchmark_main.REFERENCE_MODEL``)."""
    ref = FM.REFERENCE_MODEL
    other, sign = (pair.stronger, 1) if pair.weaker == ref else (pair.weaker, -1)
    if ref not in (pair.stronger, pair.weaker):
        raise DomainGapError(f"{pair.label}: the list compares plain gaps with {ref}'s only")
    return f"exploratory:{other}_vs_{ref}:plain:gap_change:{LIST_TOKEN[score]}", sign


def q3_list_id(model: str, config: str, score: str) -> str:
    return f"exploratory:{model}:{config}:gap_change{_list_suffix(score)}"


def h2_list_id(model: str, score: str) -> str | None:
    """The list's domain gap of a plain detector on ``score`` (None: the list has none, accuracy). The primary
    is the reported score's; the three-class headline's and the complete version's are exploratory there."""
    if score == TESTED:
        return f"primary:{model}:{LIST_TOKEN[score]}"
    return {"ba2": f"exploratory:{model}:complete:domain_gap",
            "ba3": f"exploratory:{model}:three_class:domain_gap"}.get(score)


# ---------------------------------------------------------------------------------------
# the section's rules: H2 (Section 4.4's, predicted sign negative), notable, the Q3 categories, Q2
# ---------------------------------------------------------------------------------------
def _finite(*xs: Any) -> bool:
    return EC._finite(*xs)


def h2_rule(d: Mapping[str, Any] | None, sd: float | None) -> EC.RuleResult:
    """Section 4.4's rule on a gap, the predicted sign negative: Section 5.1's ``apply_rule`` on the gap turned round
    (its "sign" condition then reads "the gap is negative")."""
    if d is None:
        return EC.apply_rule(None, None, None, sd)
    return EC.apply_rule(-d["delta"], -d["hi"], -d["lo"], sd)


def h2_text(rule: EC.RuleResult) -> str:
    if rule.supported is None:
        return NOT_RUN
    if rule.supported:
        return "supported" if rule.sd_checked else f"supported on the first two conditions ({NO_SD_NOTE})"
    return "not supported: " + "; ".join(H2_FAILS[f] for f in rule.fails) + (
        "" if rule.sd_checked else f" ({NO_SD_NOTE})")


@dataclass(frozen=True)
class Notable:
    #: None: no number (not run yet)
    value: bool | None
    excludes_zero: bool = False
    larger_than_sd: bool | None = None

    @property
    def sd_checked(self) -> bool:
        return self.larger_than_sd is not None


def notable(d: Mapping[str, Any] | None, sd: float | None) -> Notable:
    """Notable: the interval excludes zero and the absolute size is larger than the SD (an SD missing: that condition
    cannot be checked and is left out, as Section 5.1 leaves it out)."""
    if d is None or not _finite(d.get("delta"), d.get("lo"), d.get("hi")):
        return Notable(None)
    excludes = d["lo"] > 0 or d["hi"] < 0
    larger = None if sd is None else abs(d["delta"]) > sd
    return Notable(excludes and larger is not False, excludes, larger)


def notable_text(n: Notable) -> str:
    if n.value is None:
        return NOT_RUN
    note = "" if n.sd_checked else f" ({NO_SD_NOTE})"
    if n.value:
        return "notable" + note
    reasons = ([] if n.excludes_zero else ["its 95% interval includes zero"]) + (
        ["it is not larger than its SD"] if n.larger_than_sd is False else [])
    return "not notable: " + "; ".join(reasons) + note


def q3_category(d: Mapping[str, Any] | None, sd: float | None) -> str:
    """KEEPS: the interval covers zero and the size is no larger than the SD; CHANGES: notable; otherwise UNCLEAR."""
    n = notable(d, sd)
    if n.value is None:
        return NOT_RUN
    if n.value:
        return CHANGES
    if not n.excludes_zero and n.larger_than_sd is not True:
        return KEEPS
    return UNCLEAR


def direction(gap_a: float, gap_b: float) -> str:
    """How a gap moves from ``gap_a`` (plain) to ``gap_b`` (the construction), judged from the two gaps."""
    if gap_a * gap_b < 0:
        return "across zero"
    if abs(gap_b) < abs(gap_a):
        return "toward zero"
    if abs(gap_b) > abs(gap_a):
        return "away from zero"
    return "not at all"


def narrows(change: Mapping[str, Any], sd: float | None, scientific_change: float) -> tuple[bool | None, str]:
    """Q2, for a construction that passes H5: it narrows the gap when the gap moves toward zero or across it, the
    change is notable, and its scientific-half score is higher than the plain detector's. (verdict, the reason)."""
    if not _finite(change.get("gap_a"), change.get("gap_b"), scientific_change):
        return None, NOT_RUN
    moves = direction(change["gap_a"], change["gap_b"])
    n = notable(change, sd)
    higher = scientific_change > 0
    verdict = moves in ("toward zero", "across zero") and bool(n.value) and higher
    reason = (f"the gap moves {moves}; the change is {notable_text(n)}; the scientific half is "
              f"{'higher' if higher else 'not higher'} than the plain detector's")
    return verdict, reason


# ---------------------------------------------------------------------------------------
# formatting
# ---------------------------------------------------------------------------------------
def _fmt(score: str) -> Callable[[float], str]:
    if SCORES[score].percent:
        return lambda x: FF.fmt_signed(100 * x, 1)
    return lambda x: FF.fmt_signed(x, 3)


def gap_text(x: float | None, score: str) -> str:
    if not _finite(x):
        return DASH
    return f"{_fmt(score)(x)} pp" if SCORES[score].percent else _fmt(score)(x)  # type: ignore[arg-type]


def gap_cell(d: Mapping[str, Any] | None, score: str) -> Cell | str:
    if d is None or d.get("status", "computed") != "computed" or not _finite(d.get("delta")):
        return NOT_RUN
    return Cell(gap_text(d["delta"], score), _iv(d["lo"], d["hi"], _fmt(score)))


def sd_text(sd: float | None, score: str) -> str:
    if sd is None:
        return NO_SD
    return f"{100 * sd:.1f} pp" if SCORES[score].percent else f"{sd:.3f}"


def _text(c: Cell | str, ci: bool = True) -> str:
    return c.text(ci) if isinstance(c, Cell) else c


def config_label(config: str) -> str:
    return OM.config_name(config, capital=True)


def run_label(key: str) -> str:
    model, config = key.split(":", 1)
    return f"{SHORT[model]}, {OM.config_name(config)}"


# ---------------------------------------------------------------------------------------
# the computation
# ---------------------------------------------------------------------------------------
def needed_keys() -> tuple[str, ...]:
    return OM.needed_keys()


def require(loaded: OM.Loaded, *, allow_missing: bool) -> None:
    """Stop on any missing or failing run (an Anthropic model's first, named with where it was looked for), unless
    ``allow_missing``."""
    if allow_missing:
        return
    anthropic = loaded.anthropic_missing()
    if anthropic:
        raise AnthropicRunsMissing(
            f"{len(anthropic)} big-pilot run(s) of an Anthropic model that Section 5.3 needs are missing or fail their "
            "checks; nothing was computed:\n  " + "\n  ".join(f"{OM.row_label(k)} ({k}): {v}"
                                                             for k, v in anthropic.items())
            + f"\nLooked in: {OM.WHERE_LOOKED}.\n(--allow-missing computes a draft with these marked \"{NOT_RUN}\".)")
    if loaded.missing:
        raise DomainGapError("configuration(s) without a run that passes its checks (stop and ask):\n  "
                             + "\n  ".join(f"{OM.row_label(k)} ({k}): {v}" for k, v in loaded.missing.items()))


#: the T1 cells the section's scores read: (version, scope), each a grading T1 prints
CELLS: Final[tuple[tuple[str, str], ...]] = tuple(dict.fromkeys((s.version, s.scope) for s in SCORES.values()))


def cell_key(score: str, half: str) -> tuple[str, str, str]:
    s = SCORES[score]
    return s.version, s.scope, half


def half_cells(run: FS.Run, resamples: int) -> dict[tuple[str, str, str], CellResult]:
    """(version, scope, half) -> the run's scores on that half with their intervals, exactly as its T1 computes them
    (the three-class version both on three classes and on two labels)."""
    out = {}
    for version, scope in CELLS:
        rows = OM.joined_rows(run, version)
        for half in HALVES:
            out[version, scope, half] = RF._cell(OM.group_rows(rows, half), scope, resamples, deff=False)
    return out


def check_t1_two_label(info: OM.RunInfo, resamples: int = BOOTSTRAP_RESAMPLES) -> list[str]:
    """The three-class version's two-label rows (T1's "two classes, every statement" table), regenerated with
    ``report_final``'s own table function, verbatim in the run's committed three-class T1.md ([] when they are);
    ``overall_model_comparison.check_t1`` checks the complete version and the three-class headline."""
    if info.tables is None:
        return [f"{info.key}: no table folder"]
    path = info.tables / RF.SET_DIRS["three_class"] / "T1.md"
    if not path.exists():
        return [f"{path.as_posix()}: not found"]
    scope = SCORES[TESTED].scope
    headers, body = RF.metric_rows(RF._by_arm(OM.joined_rows(info.run, "three_class")), scope, resamples)
    if RF._table(headers, body) not in path.read_text(encoding="utf-8"):
        return [f"{path.as_posix()}: its per-half two-label rows (three-class version) differ from the ones computed "
                "now"]
    return []


def _cell_point(cell: CellResult, metric: str) -> float:
    return {"balanced_accuracy": cell.balanced_accuracy, "accuracy": cell.accuracy}[metric]


def check_halves(key: str, gap: Mapping[str, Any], cells: Mapping[tuple[str, str, str], CellResult], score: str
                 ) -> list[str]:
    """``arm_delta``'s two halves must be the run's T1 cells (the same point, the same statements answered)."""
    s = SCORES[score]
    problems = []
    for half in HALVES:
        cell = cells[cell_key(score, half)]
        if gap["n"][half] != cell.n_scored or not math.isclose(gap[half], _cell_point(cell, s.metric), abs_tol=1e-12):
            problems.append(f"{key}, {s.words}, {half}: the gap's half {gap[half]!r} on {gap['n'][half]} statements, "
                            f"T1's cell {_cell_point(cell, s.metric)!r} on {cell.n_scored}")
    return problems


def _same(mine: Mapping[str, Any], theirs: Mapping[str, Any], sign: int, label: str) -> list[str]:
    """The list's number against ours: identical when it subtracts as we do; turned round (the sign, the interval's
    ends and the two gaps swapped) when it subtracts the other way, to 1e-9."""
    if theirs.get("status") != "computed":
        return [f"{label}: the list has no number"] if _finite(mine.get("delta")) else []
    problems = []
    if sign > 0:
        for f in ("delta", "lo", "hi", "p_bootstrap", "n"):
            if f in mine and mine[f] != theirs[f]:
                problems.append(f"{label}: {f} {theirs[f]!r} in the list, {mine[f]!r} here")
        return problems
    pairs = {"delta": -theirs["delta"], "lo": -theirs["hi"], "hi": -theirs["lo"], "p_bootstrap": theirs["p_bootstrap"],
             "gap_a": theirs["gap_b"], "gap_b": theirs["gap_a"]}
    for f, want in pairs.items():
        if not math.isclose(mine[f], want, abs_tol=1e-9):
            problems.append(f"{label}: {f} {want!r} from the list (turned round), {mine[f]!r} here")
    if mine["n"] != theirs["n"]:
        problems.append(f"{label}: statements {theirs['n']} in the list, {mine['n']} here")
    return problems


def check_against_section_5_1(gate: Mapping[tuple[str, str, str], Mapping[str, Any]],
                              rules: Mapping[tuple[str, str, str], EC.RuleResult],
                              path: Path | None = SECTION_5_1_DOC) -> tuple[str, list[str]]:
    """(status, differences): when Section 5.1's file exists, each construction's H5 row (Section 5.1's own table text:
    model, construction, difference [interval]) must be there, marked SUPPORTED exactly when it passes here."""
    if path is None or not Path(path).exists():
        return "not written yet: nothing to compare", []
    lines = [line for line in Path(path).read_text(encoding="utf-8").splitlines() if line.startswith("|")]
    problems, compared = [], 0
    for (model, config, score), d in sorted(gate.items()):
        if d.get("status") != "computed":
            continue
        sc = EC.SCORES[SCORES[score].sd_key]
        prefix = f"| {EC.MODEL_NAME[model]} | {EC.PAPER_NAME[config]} | {EC.interval_text(sc, d)} |"
        rows = [line for line in lines if line.startswith(prefix)]
        compared += 1
        if not rows:
            problems.append(f"{EC.MODEL_NAME[model]} {EC.PAPER_NAME[config]}, {sc.words}: no H5 row starting "
                            f"{prefix!r} in {path}")
            continue
        theirs = any(f"| {EC.SUPPORTED} |" in line for line in rows)
        if theirs != bool(rules[model, config, score].supported):
            problems.append(f"{EC.MODEL_NAME[model]} {EC.PAPER_NAME[config]}, {sc.words}: "
                            f"{'SUPPORTED' if theirs else 'not SUPPORTED'} in {path}, "
                            f"{'passes' if rules[model, config, score].supported else 'fails'} here")
    return f"{compared} H5 rows compared", problems


@dataclass(frozen=True)
class Result:
    loaded: OM.Loaded
    resamples: int
    seed: int
    #: run key -> (version, scope, half) -> its T1 cell
    cells: Mapping[str, Mapping[tuple[str, str, str], CellResult]]
    #: (run key, score) -> arm_delta: the run's domain gap
    gaps: Mapping[tuple[str, str], Mapping[str, Any]]
    #: (pair key, score) -> gap_change(weaker plain, stronger plain)
    q1: Mapping[tuple[str, str], Mapping[str, Any]]
    #: (model, construction, score) -> gap_change(plain, construction)
    q3: Mapping[tuple[str, str, str], Mapping[str, Any]]
    #: (model, construction, score, half) -> paired_delta(plain, construction) on that half
    halves: Mapping[tuple[str, str, str, str], Mapping[str, Any]]
    #: (model, construction, gate score) -> the list's construction minus plain, both halves together (the H5 gate,
    #: Section 5.1's: ``GATE_SCORES``)
    gate: Mapping[tuple[str, str, str], Mapping[str, Any]]
    sds: Mapping[tuple[str, str], EC.SdSource]
    #: run key -> version -> half -> reason -> statements without a verdict
    unanswered: Mapping[str, Mapping[str, Mapping[str, Mapping[str, int]]]]
    checks: tuple[tuple[str, str], ...]

    @property
    def draft(self) -> bool:
        return bool(self.loaded.missing)

    # -- SDs ------------------------------------------------------------------------------
    def sd(self, key: str, score: str, group: str) -> float | None:
        src = self.sds.get(tuple(key.split(":", 1)))  # type: ignore[arg-type]
        return None if src is None else src.sd.get(SCORES[score].sd_key, {}).get(group)

    def _combined(self, keys: Sequence[str], score: str) -> float | None:
        values = [self.sd(k, score, h) for k in keys for h in HALVES]
        return None if any(v is None for v in values) else RA.combined_sd(*values)  # type: ignore[arg-type]

    def gap_sd(self, key: str, score: str) -> float | None:
        """√(SD_sci² + SD_gen²) of the configuration's own rows."""
        return self._combined((key,), score)

    def q1_sd(self, pair: GapPair, score: str) -> float | None:
        return self._combined((pair.a, pair.b), score)

    def q3_sd(self, model: str, config: str, score: str) -> float | None:
        return self._combined((f"{model}:plain", f"{model}:{config}"), score)

    def gate_sd(self, model: str, config: str, score: str) -> float | None:
        """Section 4.4's SD of construction minus plain: both configurations' pooled rows (of ``score``'s gate)."""
        return EC.sd_of_difference(self.sds, model, "plain", config, SCORES[GATE_OF[score]].sd_key)

    # -- the verdicts -------------------------------------------------------------------------
    def gap(self, key: str, score: str) -> Mapping[str, Any] | None:
        return self.gaps.get((key, score))

    def h2(self, model: str, score: str) -> EC.RuleResult:
        return h2_rule(self.gap(f"{model}:plain", score), self.gap_sd(f"{model}:plain", score))

    def q1_notable(self, pair: GapPair, score: str) -> Notable:
        return notable(self.q1.get((pair.key, score)), self.q1_sd(pair, score))

    def category(self, model: str, config: str, score: str) -> str:
        return q3_category(self.q3.get((model, config, score)), self.q3_sd(model, config, score))

    def gate_rule(self, model: str, config: str, score: str) -> EC.RuleResult:
        """Section 4.4's rule on the H5 gate of ``score`` (its ``GATE_OF``: Section 5.1's complete-version test for
        the two-label scores of either version)."""
        d = self.gate[model, config, GATE_OF[score]]
        return EC.apply_rule(d.get("delta"), d.get("lo"), d.get("hi"), self.gate_sd(model, config, score))

    def passes(self, model: str, config: str, score: str) -> bool | None:
        """H5 (Section 5.1's SUPPORTED, on ``score``'s gate): True, False, or None when a run is missing."""
        return self.gate_rule(model, config, score).supported

    def passing(self, score: str) -> list[tuple[str, str]]:
        return [(m, c) for m in CONSTRUCTION_MODELS for c in CONSTRUCTIONS if self.passes(m, c, score)]

    def narrows(self, model: str, config: str, score: str) -> tuple[bool | None, str]:
        sci = self.halves[model, config, score, "scientific"]
        return narrows(self.q3[model, config, score], self.q3_sd(model, config, score), sci["delta"])

    def moved_more(self, model: str, config: str, score: str) -> str:
        """Which half's score moved more from the plain detector to the construction (paired, each half)."""
        sci, gen = (self.halves[model, config, score, h]["delta"] for h in HALVES)
        if not _finite(sci, gen):
            return NOT_RUN
        half = "scientific" if abs(sci) > abs(gen) else "general" if abs(gen) > abs(sci) else "neither"
        return f"{half} ({gap_text(sci, score)} scientific, {gap_text(gen, score)} general)"


def _nan_change() -> dict[str, Any]:
    nan = float("nan")
    return {"status": NOT_RUN, "delta": nan, "lo": nan, "hi": nan, "p_bootstrap": nan, "gap_a": nan, "gap_b": nan,
            "n": {h: 0 for h in HALVES}}


def compute(registry: Mapping[str, Mapping[str, Any]] | None = None, *, resamples: int = BOOTSTRAP_RESAMPLES,
            seed: int = SEED, allow_missing: bool = False, t1: bool = True, run_checks: bool = True,
            sds: Mapping[tuple[str, str], EC.SdSource] | None = None, section_5_1: Path | None = SECTION_5_1_DOC,
            tables_root: Path = OM.TABLES_ROOT) -> Result:
    """Every number of the section, after every check (any run missing stops it unless ``allow_missing``). ``t1``:
    check each run against its T1.md (needs the tables' 10,000 redraws); ``run_checks``: Section 5.1's run checks;
    ``sds``: given (tests) instead of read from the SD document; ``section_5_1``: None skips that check."""
    loaded = OM.load_runs(registry, tables_root=tables_root, find_tables=t1, checks=run_checks)
    require(loaded, allow_missing=allow_missing)
    checks: list[tuple[str, str]] = [
        ("Each run loaded by the comparisons list's loader and checked (a row per statement; with Section 5.1's run "
         "checks: model, cache, claim context, first pass, effort, route)",
         f"{len(loaded.infos)} of {len(needed_keys())} configurations pass"
         + ("" if run_checks else " (Section 5.1's run checks not made)"))]
    if t1:
        if resamples != BOOTSTRAP_RESAMPLES:
            raise DomainGapError(f"the T1 check needs the tables' {BOOTSTRAP_RESAMPLES:,} redraws, not {resamples:,}")
        problems = [p for info in loaded.infos.values()
                    for p in (*OM.check_t1(info, resamples), *check_t1_two_label(info, resamples))]
        if problems:
            raise DomainGapError("per-half scores differ from the published T1.md:\n  " + "\n  ".join(problems))
        checks.append(("Each run's per-half scores against its published T1.md (the three-class version on two labels "
                       "and on three classes; the complete version)",
                       f"identical for {len(loaded.infos)} of {len(loaded.infos)} runs"))
    cells = {key: half_cells(info.run, resamples) for key, info in loaded.infos.items()}

    gaps: dict[tuple[str, str], dict[str, Any]] = {}
    problems = []
    for key, info in loaded.infos.items():
        for score in SCORE_KEYS:
            s = SCORES[score]
            gaps[key, score] = FS.arm_delta(info.run, version=s.version, grading=s.grading, metric=s.metric,
                                            resamples=resamples, seed=seed)
            problems += check_halves(key, gaps[key, score], cells[key], score)
    if problems:
        raise DomainGapError("a gap's halves differ from the run's T1 cells:\n  " + "\n  ".join(problems))
    checks.append(("Each gap's two halves against the run's T1 cells (the same scores, the same statements)",
                   f"identical for {len(gaps)} gaps"))

    def change(a: str, b: str, score: str) -> dict[str, Any]:
        ra, rb = loaded.run(a), loaded.run(b)
        if ra is None or rb is None:
            return _nan_change()
        s = SCORES[score]
        return {"status": "computed", **FS.gap_change(ra, rb, version=s.version, grading=s.grading, metric=s.metric,
                                                     resamples=resamples, seed=seed)}

    q1 = {(p.key, score): change(p.a, p.b, score) for p in Q1_PAIRS for score in SCORE_KEYS}
    q3: dict[tuple[str, str, str], dict[str, Any]] = {}
    halves: dict[tuple[str, str, str, str], dict[str, Any]] = {}
    for model in CONSTRUCTION_MODELS:
        plain = loaded.run(f"{model}:plain")
        for config in CONSTRUCTIONS:
            other = loaded.run(f"{model}:{config}")
            for score in SCORE_KEYS:
                s = SCORES[score]
                q3[model, config, score] = change(f"{model}:plain", f"{model}:{config}", score)
                for half in HALVES:
                    halves[model, config, score, half] = (
                        FS.paired_delta(plain, other, version=s.version, grading=s.grading, group=half,
                                        metric=s.metric, resamples=resamples, seed=seed)
                        if plain is not None and other is not None else _nan_change())
                d = q3[model, config, score]
                sci, gen = (halves[model, config, score, h]["delta"] for h in HALVES)
                if d["status"] == "computed" and not math.isclose(d["delta"], sci - gen, abs_tol=1e-12):
                    problems.append(f"{model}:{config}, {s.words}: gap change {d['delta']!r}, halves' changes "
                                    f"{sci!r} − {gen!r}")
    if problems:
        raise DomainGapError("a gap change is not its halves' changes:\n  " + "\n  ".join(problems))

    # the comparisons list: the H5 gate, and every gap, gap change and difference of plain gaps it holds
    gate_ids = {OM.gate_id(m, c, s): (m, c, s) for m in CONSTRUCTION_MODELS for c in CONSTRUCTIONS for s in GATE_SCORES}
    mine: dict[str, tuple[Mapping[str, Any], int, str]] = {}
    for model in MODELS:
        for score in SCORE_KEYS:
            cid = h2_list_id(model, score)
            d = gaps.get((f"{model}:plain", score))
            if cid is not None and d is not None:
                mine[cid] = (d, 1, f"{OM.MODEL_NAMES[model]} plain detector's gap, {SCORES[score].words}")
    for pair in Q1_PAIRS:
        for score in SCORE_KEYS:
            cid, sign = q1_list_id(pair, score)
            mine[cid] = (q1[pair.key, score], sign, f"{pair.label}, {SCORES[score].words}")
    for (model, config, score), d in q3.items():
        mine[q3_list_id(model, config, score)] = (d, 1, f"{run_label(f'{model}:{config}')}, gap change, "
                                                        f"{SCORES[score].words}")
    listed = {r["id"]: r for r in FM.evaluate(runs=dict(loaded.registry), resamples=resamples, seed=seed,
                                              only=[*gate_ids, *mine])}
    gate = {gate_ids[cid]: listed[cid] for cid in gate_ids}
    problems = [p for cid, (d, sign, label) in mine.items() for p in _same(d, listed[cid], sign, label)]
    if problems:
        raise DomainGapError("the comparisons list gives other numbers (stop and ask):\n  " + "\n  ".join(problems))
    n_listed = sum(1 for cid in mine if listed[cid]["status"] == "computed")
    checks.append(("The plain gaps, the differences of plain gaps and the gap changes against the comparisons list "
                   "(analysis/final_benchmark_main.py), turned round where it subtracts the other way",
                   f"identical for {n_listed} of {n_listed} computed comparisons"))

    sds = EC.run_to_run_sds() if sds is None else sds
    checks.append(("Run-to-run SDs against the SD document",
                   "every row recomputed and identical (analysis/effect_of_constructions.py run_to_run_sds)"))
    three_ids = {r["item_id"] for r in FS.version_items("three_class", STATEMENT_SET)}
    unanswered = {key: {"three_class": EC.failure_reasons(key, loaded.registry[key], info.run, only=three_ids),
                        "complete": EC.failure_reasons(key, loaded.registry[key], info.run)}
                  for key, info in loaded.infos.items()}
    result = Result(loaded, resamples, seed, cells, gaps, q1, q3, halves, gate, sds, unanswered, ())
    rules = {k: result.gate_rule(*k) for k in gate}
    status, problems = check_against_section_5_1(gate, rules, section_5_1)
    if problems:
        raise DomainGapError("Section 5.1's file marks other constructions SUPPORTED (stop and report):\n  "
                             + "\n  ".join(problems))
    checks.append(("The H5 gate (construction minus plain, Section 4.4's rule) against Section 5.1's file",
                   status + ("" if status.startswith("not") else ": every SUPPORTED row is a passing construction "
                             "and every passing construction is SUPPORTED there")))
    return Result(loaded, resamples, seed, cells, gaps, q1, q3, halves, gate, sds, result.unanswered, tuple(checks))


# ---------------------------------------------------------------------------------------
# the tables
# ---------------------------------------------------------------------------------------
def _value(r: Result, key: str, score: str, half: str) -> Cell | str:
    cells = r.cells.get(key)
    if cells is None:
        return NOT_RUN
    return _run_value(cells[cell_key(score, half)], SCORES[score].metric)


def table_x(r: Result, score: str = TESTED, *, key: str = "table_x", variants: bool = True,
            title: str = "Table X: the plain detectors' scores per half, their domain gaps and the differences between "
                         "them (two-label balanced accuracy, three-class version)") -> Table:
    rows: list[tuple[Any, ...]] = []
    for model in MODELS:
        k = f"{model}:plain"
        rows.append((SHORT[model], _value(r, k, score, "scientific"), _value(r, k, score, "general"),
                     gap_cell(r.gap(k, score), score)))
    for pair in Q1_PAIRS:
        rows.append((pair.label, "", "", gap_cell(r.q1[pair.key, score], score)))
    if not variants:
        rows = [tuple(_text(c) for c in row) for row in rows]
        return Table(key, title, ("Model", "Scientific [95% interval]", "General [95% interval]",
                                  "Domain gap [95% interval]"), tuple(rows))
    return Table(key, title, ("Model", "~Scientific", "~General", "~Domain gap"), tuple(rows), variants=True)


def table_x_c(r: Result) -> Table:
    rows = []
    for model in MODELS:
        k = f"{model}:plain"
        rows.append((SHORT[model], *(_text(c) for score in REPORTED_SCORES for c in (
            _value(r, k, score, "scientific"), _value(r, k, score, "general"), gap_cell(r.gap(k, score), score)))))
    for pair in Q1_PAIRS:
        rows.append((pair.label, *(x for score in REPORTED_SCORES
                                   for x in ("", "", _text(gap_cell(r.q1[pair.key, score], score))))))
    head = ("Scientific [95% interval]", "General [95% interval]", "Domain gap [95% interval]")
    return Table("table_x_c", f"Table X, Variant C ({ONLY_ACC}): Variant B plus the same columns in accuracy",
                 ("Model", *(f"{h}" for h in head), *(f"{h.split(' [')[0]}, accuracy [95% interval]" for h in head)),
                 tuple(rows))


def h2_table(r: Result) -> Table:
    rows = []
    for model in MODELS:
        for score in SCORE_KEYS:
            k = f"{model}:plain"
            d = r.gap(k, score)
            n = d["n"] if d else None
            rows.append((OM.MODEL_NAMES[model], SCORES[score].words, ROLE[score], _text(gap_cell(d, score)),
                         FS.p_text(d["p_bootstrap"], r.resamples) if d else DASH, sd_text(r.gap_sd(k, score), score),
                         h2_text(r.h2(model, score)),
                         f"{n['scientific']} / {n['general']}" if n else NOT_RUN))
    return Table("h2", f"H2, each plain detector's domain gap under Section 4.4's rule (predicted sign: negative); "
                       f"{DATA_NOTE}",
                 ("Model", "Score", "Role", "Domain gap [95% interval]", "p", "SD of the gap", "Section 4.4's rule",
                  "Statements answered (scientific / general)"), tuple(rows))


def closer_text(pair: GapPair, d: Mapping[str, Any], score: str) -> str:
    """In plain words: is the stronger model's gap closer to zero (from the two gaps), and is either gap positive?"""
    if d.get("status") != "computed" or not _finite(d.get("gap_a"), d.get("gap_b")):
        return NOT_RUN
    gs, gw = d["gap_b"], d["gap_a"]
    s, w = SHORT[pair.stronger], SHORT[pair.weaker]
    if abs(gs) < abs(gw):
        words = f"{s}'s gap ({gap_text(gs, score)}) is closer to zero than {w}'s ({gap_text(gw, score)})"
    elif abs(gs) > abs(gw):
        words = f"{s}'s gap ({gap_text(gs, score)}) is farther from zero than {w}'s ({gap_text(gw, score)})"
    else:
        words = f"both gaps are equally far from zero ({gap_text(gs, score)}, {gap_text(gw, score)})"
    positive = [name for name, g in ((s, gs), (w, gw)) if g > 0]
    if len(positive) == 2:
        words += "; both gaps are positive (better on scientific text), so closer to zero is the smaller advantage"
    elif positive:
        words += f"; {positive[0]} has a positive gap (better on scientific text)"
    return words


def q1_table(r: Result, score: str) -> Table:
    rows = []
    for pair in Q1_PAIRS:
        d = r.q1[pair.key, score]
        computed = d["status"] == "computed"
        rows.append((pair.label, gap_text(d["gap_b"], score) if computed else NOT_RUN,
                     gap_text(d["gap_a"], score) if computed else NOT_RUN, _text(gap_cell(d, score)),
                     FS.p_text(d["p_bootstrap"], r.resamples) if computed else DASH,
                     sd_text(r.q1_sd(pair, score), score), notable_text(r.q1_notable(pair, score)),
                     closer_text(pair, d, score)))
    return Table(f"q1/{score}", f"Q1, stronger minus weaker plain gap, {SCORES[score].words} ({REPORT[score]}); "
                                f"{DATA_NOTE}",
                 ("Comparison", "Stronger model's gap", "Weaker model's gap", "Difference [95% interval]", "p",
                  "SD of the difference", "Notable", "In plain words"), tuple(rows))


def q3_table(r: Result, score: str) -> Table:
    rows = []
    for model in CONSTRUCTION_MODELS:
        for config in CONSTRUCTIONS:
            d = r.q3[model, config, score]
            computed = d["status"] == "computed"
            category = r.category(model, config, score)
            sci, gen = (r.halves[model, config, score, h]["delta"] for h in HALVES)
            rows.append((SHORT[model], OM.config_name(config), gap_text(d["gap_a"], score) if computed else NOT_RUN,
                         gap_text(d["gap_b"], score) if computed else NOT_RUN, _text(gap_cell(d, score)),
                         FS.p_text(d["p_bootstrap"], r.resamples) if computed else DASH,
                         sd_text(r.q3_sd(model, config, score), score), category,
                         gap_text(sci, score) if computed else DASH, gap_text(gen, score) if computed else DASH,
                         r.moved_more(model, config, score) if category == CHANGES else DASH))
    return Table(f"q3/{score}", f"Q3, each construction's gap minus its plain detector's (gap change), "
                                f"{SCORES[score].words} ({REPORT[score]}); {DATA_NOTE}",
                 ("Model", "Construction", "Plain detector's gap", "Construction's gap", "Gap change [95% interval]",
                  "p", "SD of the change", "Category", "Scientific half's change", "General half's change",
                  "Half that moved more"), tuple(rows))


def q3_counts_table(r: Result) -> Table:
    rows = []
    for score in SCORE_KEYS:
        for model in CONSTRUCTION_MODELS:
            cats = [r.category(model, c, score) for c in CONSTRUCTIONS]
            rows.append((SCORES[score].words, SHORT[model],
                         *(str(cats.count(x)) for x in (KEEPS, CHANGES, UNCLEAR, NOT_RUN))))
    return Table("q3_counts", f"Q3, how many of each model's six constructions keep or change its plain detector's gap; "
                              f"{DATA_NOTE}",
                 ("Score", "Model", KEEPS, CHANGES, UNCLEAR, NOT_RUN), tuple(rows))


def _y_rows(r: Result, score: str, pairs: Sequence[tuple[str, str]]) -> list[tuple[str, str]]:
    """Each model with a passing construction: its plain detector, then its passing constructions in the figure's
    order: (model, configuration)."""
    out = []
    for model in CONSTRUCTION_MODELS:
        mine = [c for c in CONSTRUCTIONS if (model, c) in pairs]
        if mine:
            out += [(model, "plain"), *((model, c) for c in mine)]
    return out


def _y_cells(r: Result, model: str, config: str, score: str) -> tuple[Any, ...]:
    k = f"{model}:{config}"
    change = "" if config == "plain" else gap_cell(r.q3[model, config, score], score)
    return (_value(r, k, score, "scientific"), _value(r, k, score, "general"), gap_cell(r.gap(k, score), score),
            change)


def table_y(r: Result, score: str = TESTED, *, key: str = "table_y", variants: bool = True,
            title: str = "Table Y: the constructions that pass H5 (Section 5.1), with their plain detectors "
                         "(two-label balanced accuracy, three-class version)") -> Table | None:
    pairs = r.passing(score)
    if not pairs:
        return None
    rows = [(SHORT[m], config_label(c), *_y_cells(r, m, c, score)) for m, c in _y_rows(r, score, pairs)]
    if not variants:
        return Table(key, title, ("Model", "Configuration", "Scientific [95% interval]", "General [95% interval]",
                                  "Domain gap [95% interval]", "Change in gap [95% interval]"),
                     tuple(tuple(_text(c) for c in row) for row in rows))
    return Table(key, title, ("Model", "Configuration", "~Scientific", "~General", "~Domain gap", "~Change in gap"),
                 tuple(rows), variants=True)


def table_y_c(r: Result) -> Table | None:
    """Variant C: the constructions passing H5 on either gate (Section 5.1's two-label balanced accuracy or accuracy),
    with both reported scores' columns."""
    ba, acc = (set(r.passing(s)) for s in REPORTED_SCORES)
    if not ba | acc:
        return None
    rows = []
    for model, config in _y_rows(r, TESTED, sorted(ba | acc)):
        passes = DASH if config == "plain" else (
            "both" if (model, config) in ba and (model, config) in acc else
            "two-label balanced accuracy" if (model, config) in ba else "accuracy")
        rows.append((SHORT[model], config_label(config), passes,
                     *(_text(c) for score in REPORTED_SCORES for c in _y_cells(r, model, config, score))))
    head = ("Scientific", "General", "Domain gap", "Change in gap")
    return Table("table_y_c", f"Table Y, Variant C ({ONLY_ACC}): every construction passing H5 in two-label balanced "
                              "accuracy or in accuracy, with both scores' columns",
                 ("Model", "Configuration", "Passes H5 in", *(f"{h} [95% interval]" for h in head),
                  *(f"{h}, accuracy [95% interval]" for h in head)), tuple(rows))


def q2_table(r: Result, score: str) -> Table:
    rows = []
    for model, config in r.passing(score):
        verdict, reason = r.narrows(model, config, score)
        d = r.q3[model, config, score]
        rows.append((SHORT[model], OM.config_name(config), sd_text(r.q3_sd(model, config, score), score),
                     f"{gap_text(d['gap_a'], score)} → {gap_text(d['gap_b'], score)} "
                     f"({direction(d['gap_a'], d['gap_b'])})",
                     gap_text(r.halves[model, config, score, "scientific"]["delta"], score),
                     "yes" if verdict else NOT_RUN if verdict is None else "no", reason))
    if not rows:
        rows.append((DASH, f"no construction passes H5 (Section 5.1's test, on {SCORES[GATE_OF[score]].words})",
                     DASH, DASH, DASH, DASH, DASH))
    return Table(f"q2/{score}", f"Q2, does a construction that passes H5 narrow the gap? {SCORES[score].words} "
                                f"({REPORT[score]}); {DATA_NOTE}",
                 ("Model", "Construction", "SD of the change", "Gap, plain → construction",
                  "Scientific half's change", "Narrows the gap", "Why"), tuple(rows))


def bounding_table(r: Result) -> Table:
    """For the text: among the gaps not supported (H2) and the Q1 / Q3 results not notable, the largest value in
    absolute size and the interval end farthest from zero (Section 5.1's ``bounding``)."""
    rows = []
    for score in REPORTED_SCORES:
        groups = {
            "H2: plain detectors' gaps not supported": [
                (SHORT[m], d["delta"], d["lo"], d["hi"], "") for m in MODELS
                if (d := r.gap(f"{m}:plain", score)) is not None and r.h2(m, score).supported is False],
            "Q1: differences of plain gaps not notable": [
                (p.label, d["delta"], d["lo"], d["hi"], "") for p in Q1_PAIRS
                if (d := r.q1[p.key, score])["status"] == "computed" and r.q1_notable(p, score).value is False],
            "Q3: gap changes not notable": [
                (run_label(f"{m}:{c}"), d["delta"], d["lo"], d["hi"], "") for m in CONSTRUCTION_MODELS
                for c in CONSTRUCTIONS if (d := r.q3[m, c, score])["status"] == "computed"
                and notable(d, r.q3_sd(m, c, score)).value is False]}
        for what, cells in groups.items():
            b = EC.bounding(cells)
            if b is None:
                rows.append((what, SCORES[score].words, "0", DASH, DASH))
                continue
            far = b["farthest_end"]
            rows.append((what, SCORES[score].words, str(b["n"]),
                         f"{b['largest']['label']}: {gap_text(b['largest']['delta'], score)}",
                         f"{far['label']}, {far['end']} end: {gap_text(far['value'], score)}"))
    return Table("bounding", f"The numbers for a bounding sentence (the largest value in absolute size; the interval "
                             f"end farthest from zero); {DATA_NOTE}",
                 ("Among", "Score", "How many", "Largest in absolute size", "Interval end farthest from zero"),
                 tuple(rows))


def gaps_table(r: Result, score: str) -> Table:
    s = SCORES[score]
    totals = {h: sum(1 for row in FS.version_items(s.version, STATEMENT_SET) if row["strata"]["arm"] == h)
              for h in HALVES}
    rows = []
    for key in needed_keys():
        model, config = key.split(":", 1)
        d = r.gap(key, score)
        if d is None:
            rows.append((SHORT[model], config_label(config), NOT_RUN, NOT_RUN, NOT_RUN, DASH, DASH, NOT_RUN))
            continue
        rows.append((SHORT[model], config_label(config), _text(_value(r, key, score, "scientific")),
                     _text(_value(r, key, score, "general")), _text(gap_cell(d, score)),
                     FS.p_text(d["p_bootstrap"], r.resamples), sd_text(r.gap_sd(key, score), score),
                     " / ".join(f"{d['n'][h]} answered, {totals[h] - d['n'][h]} missing" for h in HALVES)))
    return Table(f"gaps/{score}", f"Every configuration's scores per half and its domain gap, {s.words} ({REPORT[score]})",
                 ("Model", "Configuration", "Scientific [95% interval]", "General [95% interval]",
                  "Domain gap [95% interval]", "p", "SD of the gap", "Statements (scientific / general)"),
                 tuple(rows))


def gate_table(r: Result, score: str) -> Table:
    rows = []
    for model in CONSTRUCTION_MODELS:
        for config in CONSTRUCTIONS:
            d = r.gate[model, config, score]
            rule = r.gate_rule(model, config, score)
            rows.append((SHORT[model], OM.config_name(config), _text(gap_cell(d, score)),
                         sd_text(r.gate_sd(model, config, score), score), EC.rule_text(rule),
                         NOT_RUN if rule.supported is None else "passes" if rule.supported else "fails"))
    return Table(f"gate/{score}", f"The H5 gate: construction minus its plain detector, both halves together, "
                                  f"{SCORES[score].words} ({GATE_ROLE[score]}); the full results are Section 5.1's",
                 ("Model", "Construction", "Difference [95% interval]", "SD of the difference", "Section 4.4's rule",
                  "H5"), tuple(rows))


def unanswered_table(r: Result) -> Table:
    """Per configuration, version and half (the reported three-class version first): answered, without a verdict by
    reason, and whether Section 4.4 makes the half void (more than 5% unanswered)."""
    totals = {v: {h: sum(1 for row in FS.version_items(v, STATEMENT_SET) if row["strata"]["arm"] == h)
                  for h in HALVES} for v in VERSIONS}
    rows = []
    for key in needed_keys():
        model, config = key.split(":", 1)
        by_version = r.unanswered.get(key)
        for version in VERSIONS:
            for half in HALVES:
                words = OM.VERSION_WORDS[version]
                if by_version is None:
                    rows.append((SHORT[model], config_label(config), words, half, NOT_RUN, DASH, DASH, DASH))
                    continue
                reasons = by_version[version][half]
                total = totals[version][half]
                n = sum(reasons.values())
                rows.append((SHORT[model], config_label(config), words, half, f"{total - n} of {total}", str(n),
                             ", ".join(f"{k} {v}" for k, v in reasons.items()) or DASH,
                             "VOID (Section 4.4: more than 5% unanswered)" if n / total > EC.VOID_SHARE else "no"))
    return Table("unanswered", "Statements without a verdict, per configuration, version and half",
                 ("Model", "Configuration", "Version", "Half", "Answered", "Without a verdict", "Reasons", "Void"),
                 tuple(rows))


def sd_sources_table(r: Result) -> Table:
    rows = []
    for key in needed_keys():
        model, config = key.split(":", 1)
        src = r.sds.get((model, config))
        if src is None:
            rows.append((SHORT[model], config_label(config), NO_SD, DASH, DASH, DASH))
            continue
        rows.append((SHORT[model], config_label(config), src.entry or NO_SD, src.pilot, src.prompt,
                     "; ".join(f"{a} + {b}" for a, b in src.runs) or DASH))
    return Table("sd_sources", "Where each run-to-run SD comes from (for traceability only)",
                 ("Model", "Configuration", "SD document entry", "Pilot", "Prompt version", "Runs (scientific + "
                  "general)"), tuple(rows))


def sd_values_table(r: Result) -> Table:
    rows = []
    for key in needed_keys():
        model, config = key.split(":", 1)
        rows.append((SHORT[model], config_label(config),
                     *(x for score in SD_SCORES for x in (
                         sd_text(r.sd(key, score, "scientific"), score), sd_text(r.sd(key, score, "general"), score),
                         sd_text(r.gap_sd(key, score), score)))))
    heads = [f"{SD_WORDS[s]}: {what}" for s in SD_SCORES for what in ("SD scientific", "SD general", "SD of the gap")]
    return Table("sd_values", "The run-to-run SDs used (three runs each), per half and of the gap; the two-label rows "
                              "serve both versions",
                 ("Model", "Configuration", *heads), tuple(rows))


def sources_table(r: Result) -> Table:
    rows = []
    for key in needed_keys():
        model, config = key.split(":", 1)
        info = r.loaded.infos.get(key)
        if info is None:
            rows.append((SHORT[model], config_label(config), NOT_RUN, DASH, DASH, r.loaded.missing.get(key, DASH)))
            continue
        files = OM.prediction_files(info.spec)
        rows.append((SHORT[model], config_label(config), ", ".join(info.spec["run_ids"])
                     + (f" (re-asked: {', '.join(info.spec['reask'])})" if info.spec.get("reask") else ""),
                     info.route, info.effort, "; ".join(p.as_posix() for p in files)))
    return Table("sources", "Sources: every run and predictions file, with its route and effort",
                 ("Model", "Configuration", "Run ids", "Route", "Effort (verdict calls)", "Predictions files"),
                 tuple(rows))


def statements_table() -> Table:
    """The statements each version holds, per half and gold label (CAP's answers have two labels only), read
    from the big pilot's item files."""
    rows = []
    for version in VERSIONS:
        items = FS.version_items(version, STATEMENT_SET)
        for half in HALVES:
            mine = [r for r in items if r["strata"]["arm"] == half]
            three = {g: sum(1 for r in mine if r.get("gold_3class") == g)
                     for g in ("supported", "contradicted", "not_mentioned")}
            binary_only = [r for r in mine if r.get("gold_3class") is None]
            rows.append((OM.VERSION_WORDS[version], half, str(len(mine)), *(str(three[g]) for g in three),
                         f"{sum(1 for r in binary_only if r['gold_binary'] == 0)} / "
                         f"{sum(1 for r in binary_only if r['gold_binary'] == 1)}"))
    return Table("statements", "The statements per version and half, by gold label (the reported version first); "
                               f"{DATA_NOTE}",
                 ("Version", "Half", "Statements", "Supported", "Contradicted", "Not mentioned",
                  "CAP answers, two labels only (supported / unsupported)"), tuple(rows))


def checks_table(r: Result) -> Table:
    return Table("checks", "The checks made before computing", ("Check", "Result"), r.checks)


def tables(r: Result) -> list[Table]:
    """Every table of the context file, in its order: Part 1 (two labels on the three-class version), then
    Part 2 (three-class balanced accuracy, descriptive; the complete version, the check; the supporting data)."""
    out: list[Table | None] = [
        statements_table(), table_x(r), table_x_c(r), h2_table(r), q1_table(r, "ba2t"), q1_table(r, "acc2t"), bounding_table(r),
        q3_table(r, "ba2t"), q3_table(r, "acc2t"), q3_counts_table(r),
        table_y(r), table_y_c(r), q2_table(r, "ba2t"), q2_table(r, "acc2t"),
        # Part 2
        table_x(r, "ba3", key="three_class_x", variants=False,
                title="Three-class balanced accuracy (descriptive): the plain detectors' gaps and their differences"),
        q1_table(r, "ba3"), q3_table(r, "ba3"),
        table_y(r, "ba3", key="three_class_y", variants=False,
                title="Three-class balanced accuracy (descriptive): the constructions passing H5 in three-class "
                      "balanced accuracy, with their plain detectors"),
        q2_table(r, "ba3"),
        table_x(r, "ba2", key="complete_x", variants=False,
                title="The check, the complete version (CAP included): the plain detectors' gaps and their "
                      "differences, two-label balanced accuracy"),
        table_x(r, "acc2", key="complete_x_accuracy", variants=False,
                title="The check, the complete version (CAP included): the same in two-label accuracy"),
        *(q1_table(r, s) for s in CHECK_SCORES), *(q3_table(r, s) for s in CHECK_SCORES),
        table_y(r, "ba2", key="complete_y", variants=False,
                title="The check, the complete version (CAP included): the constructions passing H5, with their plain "
                      "detectors, two-label balanced accuracy"),
        *(q2_table(r, s) for s in CHECK_SCORES),
        *(gaps_table(r, s) for s in SCORE_KEYS), *(gate_table(r, s) for s in GATE_SCORES),
        unanswered_table(r), sd_values_table(r), sd_sources_table(r), sources_table(r), checks_table(r)]
    return [t for t in out if t is not None]


# ---------------------------------------------------------------------------------------
# the figures
# ---------------------------------------------------------------------------------------
@dataclass(frozen=True)
class ModelStyle:
    color: str
    marker: str
    size: float
    #: the marker's place within its row, in rows (the same in every row)
    offset: float


#: the reference palette's categorical slots 1-3 in fixed order, each model its own shape too (never colour alone)
MODEL_STYLE: Final[dict[str, ModelStyle]] = {"opus55": ModelStyle("#2a78d6", "D", 4.6, -0.27),
                                             "sonnet55": ModelStyle("#eb6834", "o", 5.2, 0.0),
                                             "luna": ModelStyle("#1baf7a", "s", 4.6, 0.27)}
SHADE: Final[str] = "#f4f3f0"
ROW_IN: Final[float] = 0.36
FIGURE_SCORES: Final[dict[str, tuple[str, ...]]] = {"main": (TESTED,), "with_accuracy": REPORTED_SCORES}
#: the reported scores' names on the axis: the version is the caption's to say (the full name runs off 6.5 inches)
FIGURE_WORDS: Final[dict[str, str]] = {"ba2t": "two-label balanced accuracy", "acc2t": "accuracy"}


@dataclass(frozen=True)
class Dot:
    model: str
    config: str
    #: on the panel's scale (accuracy in percentage points); None = not run yet
    gap: float | None
    lo: float | None
    hi: float | None

    @property
    def filled(self) -> bool:
        return _finite(self.lo, self.hi) and (self.lo > 0 or self.hi < 0)  # type: ignore[operator]


def figure_dots(r: Result, score: str) -> list[Dot]:
    scale = 100.0 if SCORES[score].percent else 1.0
    out = []
    for config in ROWS:
        for model in (MODELS if config == "plain" else CONSTRUCTION_MODELS):
            d = r.gap(f"{model}:{config}", score)
            out.append(Dot(model, config, *((None, None, None) if d is None else
                                            (scale * d["delta"], scale * d["lo"], scale * d["hi"]))))
    return out


def plain_lines(dots: Sequence[Dot]) -> dict[str, float]:
    return {d.model: d.gap for d in dots if d.config == "plain" and d.gap is not None}


def _xlim(dots: Sequence[Dot]) -> tuple[float, float]:
    values = [0.0] + [x for d in dots if d.gap is not None for x in (d.lo, d.hi)]  # type: ignore[misc]
    lo, hi = min(values), max(values)
    span = max(hi - lo, 1e-9)
    return lo - 0.08 * span, hi + 0.08 * span


def _captions(fig: Any, axes_w: float) -> tuple[str, str]:
    left, right = "◀ worse on scientific text", "better on scientific text ▶"
    width = sum(FF._text_width_in(fig, t, FF.CAPTION_PT) for t in (left, right))
    if width > axes_w - 0.15:
        return "◀ worse on\nscientific text", "better on\nscientific text ▶"
    return left, right


def _draw_panel(fig: Any, ax: Any, dots: Sequence[Dot], score: str, axes_w: float, *, title: str) -> None:
    from matplotlib.ticker import FuncFormatter, MaxNLocator
    from matplotlib.transforms import blended_transform_factory

    percent = SCORES[score].percent
    ax.set_xlim(*_xlim(dots))
    ax.set_ylim(len(ROWS) - 0.5, -0.5)
    for y in range(len(ROWS)):
        if y % 2 == 1:
            ax.axhspan(y - 0.5, y + 0.5, color=SHADE, lw=0, zorder=0)
    ax.axhline(0.5, color=FF.MUTED, lw=0.6, zorder=1)                      # the plain row set apart
    ax.axvline(0, color=FF.MUTED, lw=0.9, zorder=2)
    for model, x in plain_lines(dots).items():
        ax.axvline(x, color=MODEL_STYLE[model].color, lw=0.8, ls=(0, (3, 2)), zorder=1.5)
    ax.set_yticks([])
    ax.xaxis.set_major_locator(MaxNLocator(nbins=6 if axes_w >= 3.0 else 4, steps=[1, 2, 2.5, 5, 10]))
    ax.xaxis.set_major_formatter(FuncFormatter(
        lambda v, _: "0" if abs(v) < 1e-12 else FF.fmt_signed(v, 0 if percent else 2)))
    ax.tick_params(axis="x", colors=FF.INK2, labelsize=FF.TICK_PT, length=0, pad=3)
    for lab in ax.get_xticklabels():
        lab.set_family(FF.FONT)
    ax.grid(axis="x", color=FF.GRID, lw=0.5, zorder=0.5)
    for side in ("top", "right", "left"):
        ax.spines[side].set_visible(False)
    ax.spines["bottom"].set_color(FF.GRID)
    trans = blended_transform_factory(ax.transAxes, ax.transData)
    for d in dots:
        st = MODEL_STYLE[d.model]
        y = ROWS.index(d.config) + st.offset
        if d.gap is None:
            ax.text(0.5, y, f"{SHORT[d.model]}: not run yet", fontsize=FF.MIN_PT, color=FF.MUTED, style="italic",
                    va="center", ha="center", family=FF.FONT, zorder=3, transform=trans,
                    bbox={"facecolor": "white", "edgecolor": "none", "pad": 0.6})
            continue
        ax.plot([d.lo, d.hi], [y, y], color=st.color, lw=1.3, solid_capstyle="butt", zorder=3)
        ax.plot([d.gap], [y], st.marker, ms=st.size, mfc=st.color if d.filled else "white", mec=st.color, mew=1.2,
                zorder=4)
    # one panel: the label names the score; two panels: each title does, and the label is short enough for its panel
    xlabel = (f"Scientific − general{' (pp)' if percent else ''}" if title else
              f"Domain gap, scientific − general ({FIGURE_WORDS.get(score, SCORES[score].words)}"
              f"{', pp' if percent else ''})")
    left, right = _captions(fig, axes_w)
    ax.set_xlabel(xlabel, fontsize=FF.AXIS_PT, color=FF.INK2,
                  labelpad=FF.CAPTION_PT * 1.4 * (left.count("\n") + 1) + 6, family=FF.FONT)
    if title:
        ax.set_title(title, loc="left", fontsize=FF.AXIS_PT, color=FF.INK, fontweight="bold", pad=6, family=FF.FONT)
    below = -(3 + FF.TICK_PT * 1.25 + 2)
    ax.annotate(left, (0.0, 0.0), xycoords="axes fraction", xytext=(0, below), textcoords="offset points",
                fontsize=FF.CAPTION_PT, color=FF.MUTED, ha="left", va="top", family=FF.FONT)
    ax.annotate(right, (1.0, 0.0), xycoords="axes fraction", xytext=(0, below), textcoords="offset points",
                fontsize=FF.CAPTION_PT, color=FF.MUTED, ha="right", va="top", family=FF.FONT)


def draw_figure(r: Result, scores: Sequence[str], *, width_in: float = FF.WIDTH_IN) -> Any:
    """The figure: one panel per score (the main figure two-label balanced accuracy alone; the optional one with
    accuracy beside it), the configurations as rows, one marker per model within a row."""
    import matplotlib.pyplot as plt
    from matplotlib.lines import Line2D

    fig = plt.figure(figsize=(width_in, 1.0), dpi=100, facecolor="white")
    labels = [config_label(c) for c in ROWS]
    pad, gap, right_in, panel_gap = 0.04, 0.12, 0.15, 0.45
    label_w = max(FF._text_width_in(fig, label, FF.LABEL_PT, bold=(i == 0)) for i, label in enumerate(labels))
    left_in = pad + label_w + gap
    axes_w = (width_in - left_in - right_in - panel_gap * (len(scores) - 1)) / len(scores)
    if axes_w < 1.6:
        raise ValueError(f"the labels leave {axes_w:.2f} in per panel at {width_in} in wide")
    titles = {"ba2t": "Two-label balanced accuracy", "acc2t": "Accuracy (percentage points)",
              "ba2": "Two-label balanced accuracy, complete version", "acc2": "Accuracy, complete version (pp)",
              "ba3": "Three-class balanced accuracy"}
    top_in = 0.12 + (0.22 if len(scores) > 1 else 0.0)
    # tick labels, the captions under them (one or two lines), the axis label, the two-row legend
    caption_lines = _captions(fig, axes_w)[0].count("\n") + 1
    bottom_in = 0.18 + 0.14 * caption_lines + 0.2 + 0.45
    plot_h = len(ROWS) * ROW_IN
    height = top_in + plot_h + bottom_in
    fig.set_size_inches(width_in, height)
    axes = []
    for i, score in enumerate(scores):
        x0 = left_in + i * (axes_w + panel_gap)
        ax = fig.add_axes((x0 / width_in, bottom_in / height, axes_w / width_in, plot_h / height))
        axes.append(ax)
        _draw_panel(fig, ax, figure_dots(r, score), score, axes_w,
                    title=titles[score] if len(scores) > 1 else "")
    for y, label in enumerate(labels):
        fig.text((left_in - gap) / width_in, 0, label, fontsize=FF.LABEL_PT, color=FF.INK, family=FF.FONT,
                 fontweight="bold" if y == 0 else "normal", va="center", ha="right",
                 transform=FF._blend(fig, axes[0], y=y))
    fig.add_artist(Line2D([pad / width_in, left_in / width_in], [0, 0], color=FF.MUTED, lw=0.6,
                          transform=FF._blend(fig, axes[0], y=0.5)))
    handles = [Line2D([], [], marker=MODEL_STYLE[m].marker, ls="", ms=MODEL_STYLE[m].size, mfc=MODEL_STYLE[m].color,
                      mec=MODEL_STYLE[m].color, label=OM.MODEL_NAMES[m]) for m in MODELS]
    handles += [Line2D([], [], marker="o", ls="", ms=5.2, mfc=FF.INK2, mec=FF.INK2, mew=1.2,
                       label="interval excludes zero"),
                Line2D([], [], marker="o", ls="", ms=5.2, mfc="white", mec=FF.INK2, mew=1.2,
                       label="interval includes zero"),
                Line2D([], [], color=FF.INK2, lw=0.8, ls=(0, (3, 2)), label="plain detector's gap (model's colour)")]
    fig.legend(handles=handles, loc="lower left", bbox_to_anchor=(pad / width_in, 0.02 / height), ncol=3,
               frameon=False, fontsize=FF.LEGEND_PT, labelcolor=FF.INK2, handletextpad=0.4, columnspacing=1.4,
               prop={"family": FF.FONT, "size": FF.LEGEND_PT})
    return fig


def figure_json(r: Result) -> dict[str, Any]:
    """Every plotted number: per figure and panel, each marker (its gap and interval, filled or hollow) and each
    model's dashed plain-gap line, on the panel's scale (accuracy in percentage points)."""
    def num(x: float | None) -> float | None:
        return None if x is None or not math.isfinite(x) else x

    out: dict[str, Any] = {"section": "5.3 The Domain Gap", "statement_set": STATEMENT_SET, "draft": r.draft,
                           "missing": dict(r.loaded.missing), "resamples": r.resamples, "seed": r.seed,
                           "gap": "scientific minus general",
                           "statements": "the three-class version (CAP left out), scored on two labels: supported vs. "
                                         "unsupported", "figures": {}}
    for name, scores in FIGURE_SCORES.items():
        panels = []
        for score in scores:
            dots = figure_dots(r, score)
            panels.append({"score": SCORES[score].words,
                           "unit": "percentage points" if SCORES[score].percent else "0-1",
                           "markers": [{"configuration": OM.config_name(d.config), "model": OM.MODEL_NAMES[d.model],
                                        "gap": num(d.gap), "lo": num(d.lo), "hi": num(d.hi),
                                        "filled": d.filled if d.gap is not None else None,
                                        "status": "computed" if d.gap is not None else NOT_RUN} for d in dots],
                           "plain_gap_lines": {OM.MODEL_NAMES[m]: x for m, x in plain_lines(dots).items()}})
        out["figures"][FIGURE_STEMS[name]] = panels
    return out


def overlaps(fig: Any) -> list[str]:
    """``forest_figure.overlaps`` after a full draw: matplotlib writes the tick labels' text only when it draws, so
    without one the check cannot see two tick labels running into each other."""
    fig.canvas.draw()
    return FF.overlaps(fig)


def draw_figures(r: Result, out_dir: Path) -> list[Path]:
    """Both figures as PNG (300 dpi) and SVG; refuses to write one whose texts overlap."""
    import matplotlib.pyplot as plt

    written = []
    for name, scores in FIGURE_SCORES.items():
        fig = draw_figure(r, scores)
        problems = overlaps(fig)
        if problems:
            plt.close(fig)
            raise DomainGapError(f"{FIGURE_STEMS[name]}: texts overlap: " + "; ".join(problems))
        written += FF.save(fig, out_dir, FIGURE_STEMS[name])
        plt.close(fig)
    return written


# ---------------------------------------------------------------------------------------
# the command line
# ---------------------------------------------------------------------------------------
def print_runs(loaded: OM.Loaded, registry: Mapping[str, Any]) -> None:
    """Step 1: every configuration's run, its route, effort and statements, or why it is not used; then any run on
    the big pilot that looks like a configuration but is not registered (never picked here)."""
    rows = {v: {h: [r for r in FS.version_items(v, STATEMENT_SET) if r["strata"]["arm"] == h] for h in HALVES}
            for v in VERSIONS}
    for key in needed_keys():
        info = loaded.infos.get(key)
        if info is None:
            print(f"⛔ {OM.row_label(key)} ({key}): {loaded.missing[key]}")
            continue
        counts = "; ".join(
            f"{OM.VERSION_WORDS[v]}: " + ", ".join(
                f"{h} {sum(1 for r in rows[v][h] if info.run.verdicts.get(r['item_id']))} of {len(rows[v][h])}"
                for h in HALVES) + " answered" for v in VERSIONS)
        print(f"✓ {OM.row_label(key)} ({key}): {', '.join(info.spec['run_ids'])}"
              + (f" + re-ask {', '.join(info.spec['reask'])}" if info.spec.get("reask") else "")
              + f"\n    route {info.route}; effort {info.effort}; {counts}"
              + (f"; tables {info.tables.as_posix()}" if info.tables else ""))
    found = EC.candidates(registry)
    if found:
        print("\nRuns on the big pilot that look like a configuration but are not registered (never picked here):")
        for key, rid, why in found:
            print(f"  {key}: {rid} ({why})")


def _print_tables(r: Result, all_tables: Sequence[Table]) -> None:
    if r.draft:
        print("⚠️ DRAFT (--allow-missing): every number involving these runs is \"not run yet\":")
        for key, why in r.loaded.missing.items():
            print(f"  ⛔ {OM.row_label(key)}: {why}")
        print()
    print(f"intervals: post-stratified cluster bootstrap, {r.resamples:,} redraws, seed {r.seed}; each half redrawn "
          "separately for a gap, two runs paired for a difference\n")
    if not r.passing(TESTED):
        print(f"No construction passes H5 (Section 5.1's test, on {SCORES[GATE_OF[TESTED]].words}): no Table Y. "
              "The paper writes: "
              f"\"{NONE_PASSES}\"\n")
    for t in all_tables:
        for variant, text in t.renders().items():
            name = {"A": " — Variant A, without intervals", "B": " — Variant B, with 95% intervals"}.get(variant, "")
            print(f"### {t.key}: {t.title}{name}\n\n{text}\n")


def main(argv: Sequence[str] | None = None) -> int:
    configure_console()
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--runs", action="store_true", help="Step 1: the 15 runs and their checks; no bootstrap")
    parser.add_argument("--tables", action="store_true", help="print every table, the paper's in their variants")
    parser.add_argument("--figure", action="store_true", help="write both figures (PNG + SVG) and the JSON")
    parser.add_argument("--check-doc", type=Path, metavar="PATH",
                        help="check a context file's tables and numbers against a fresh computation")
    parser.add_argument("--allow-missing", action="store_true",
                        help="compute a DRAFT with missing runs marked \"not run yet\"")
    parser.add_argument("--figures-dir", type=Path, default=None, help="default: drafts/figures in the PAPER_DIR folder")
    parser.add_argument("--json-out", type=Path, default=None,
                        help=f"default {comparison_json(JSON_STEM).as_posix()}")
    args = parser.parse_args(argv)
    if not (args.runs or args.tables or args.figure or args.check_doc):
        parser.error("say what to do: --runs, --tables, --figure or --check-doc")
    if args.figure and args.allow_missing and (args.figures_dir is None or args.json_out is None):
        parser.error("a draft (--allow-missing) writes figures only with --figures-dir and --json-out named: never "
                     "into the paper's folder or results/comparisons/")
    if args.runs:
        registry = FM.BIGPILOT_RUNS
        print_runs(OM.load_runs(registry), registry)
        if not (args.tables or args.figure or args.check_doc):
            return 0
    try:
        r = compute(allow_missing=args.allow_missing)
    except DomainGapError as exc:
        print(f"⛔ {exc}", file=sys.stderr)
        return 3 if isinstance(exc, AnthropicRunsMissing) else 2
    all_tables = tables(r)
    if args.tables:
        _print_tables(r, all_tables)
    if args.figure and args.figures_dir is None and FIGURES_DIR is None:
        print("⛔ --figure needs --figures-dir, or PAPER_DIR in .env (the paper's folder)", file=sys.stderr)
        return 2
    if args.figure:
        for path in draw_figures(r, args.figures_dir or FIGURES_DIR):
            print(f"wrote {path}")
        json_path = args.json_out or comparison_json(JSON_STEM)
        json_path.parent.mkdir(parents=True, exist_ok=True)
        json_path.write_text(json.dumps(figure_json(r), indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
        print(f"wrote {json_path}")
    if args.check_doc:
        problems = check_doc(args.check_doc, rendered(all_tables))
        for p in problems:
            print(f"✗ {p}")
        print("check-doc: " + ("every table and number matches" if not problems else f"{len(problems)} difference(s)"))
        return 1 if problems else 0
    return 0


if __name__ == "__main__":
    sys.exit(main())
