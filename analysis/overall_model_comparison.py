"""Section 5.2, Overall Performance and Model Comparison: every table, figure and number of its context file
(``Overall Performance and Model Comparison.md``), on the evaluation subset (the big pilot,
``items/items_final_bigpilot_*``: 970 statements, 479 scientific and 491 general; its three-class version 909).

Two things:

1. **Every configuration's own scores**: Claude Opus 5.5 (plain detector only), Claude Sonnet 5.5 and GPT-6 Luna (all
   seven configurations), one run each; the complete version (two-label balanced accuracy, macro F1, accuracy) and the
   three-class version (three-class balanced accuracy, macro F1, accuracy); scientific, general and both halves
   together. Each run's rows are scored by ``src.report_final._cell`` (the post-stratified cluster bootstrap,
   10,000 redraws, seed 20260731), so its per-half values are its T1.md's: ``check_t1`` regenerates T1's per-half score
   rows and requires each one, verbatim, in the run's committed T1.md (the table folder whose T9.md names the run's
   ids). Both halves together is the same function on both halves' rows.
2. **H1, "stronger models are better detectors"** (the Artificial Analysis Intelligence Index v4.3.2 ranks Opus 5.5
   above Sonnet 5.5 above GPT-6 Luna); every difference is stronger minus weaker, so a positive sign is the predicted
   one: plain Opus 5.5 − plain Sonnet 5.5, plain Sonnet 5.5 − plain GPT-6 Luna, and Sonnet 5.5 − GPT-6 Luna in each
   construction that passes the gate. Paired (``analysis.final_benchmark_stats.paired_delta``: one group draw per redraw,
   both runs scored on it), both halves together. Tested on one cell: two-label balanced accuracy, complete version;
   accuracy and the three-class version are descriptive. Every comparison of the comparisons list that compares the
   same two runs (``analysis.final_benchmark_main.MAIN_LIST``: GPT-6 Luna minus Sonnet 5.5, Opus 5.5 minus Sonnet 5.5)
   must give the same numbers, with the sign turned where the list subtracts the other way (``check_list``).
3. **Appendix E.1, 7.5: two-label scores on the three-class version's
   statements**: the 909 statements (449 scientific, 460 general) graded as the complete version is, supported against
   unsupported (``SCOPE_TWO_CLASS``: gold from ``gold_binary``, a contradicted or not-mentioned verdict counting as
   unsupported); balanced accuracy, macro F1 and accuracy with intervals (scientific, general, both halves together)
   and the statements answered, every run's own answers. The intervals are ``report_final._cell``'s, so the bootstrap's
   boxes are half x two-label gold x length band. ``check_two_label_statements`` requires the statements to be the
   three-class version's ids (``final_benchmark.three_class_ids``): the complete version without CAP and without the
   general statements of 12K-20K / >=20K that the three-class version trims (31 on the big pilot), each one's two-label gold its
   three-class gold pooled. The same functions
   on the complete version give Sections 7.1-7.3's Variant B tables (``two_label_tables(c, key="complete")``, pinned
   by test); per half the 909's balanced accuracy and accuracy are Section 5.3's two-label numbers.

The gate: a construction qualifies on a score when it scores higher than its own plain detector for both Sonnet 5.5 and
GPT-6 Luna (a positive point difference, construction minus plain, both halves together; it need not pass Section 4.4's
rule). Its differences are the comparisons list's own "configuration vs plain" comparisons, computed by
``evaluate(only=...)``: the numbers Section 5.1 reports (``analysis.effect_of_constructions`` checks its own against the
same list), and when Section 5.1's context file exists each of them must be written in it
(``check_against_section_5_1``). Sonnet 5.5 − GPT-6 Luna is computed for all seven configurations; only qualifying
constructions enter the H1 verdicts and the figure.

One implementation with Section 5.1 (``analysis.effect_of_constructions``): Section 4.4's rule (``apply_rule``: the
predicted sign, a 95% interval excluding zero, and where both configurations have a three-run SD a difference larger
than the SD of the difference), the bounding numbers, the sign check, the run-to-run SDs (``run_to_run_sds``: the SD
document's entries mapped by ``analysis.run_to_run_sd_appendix.PAPER_ROWS``, every row checked against the document)
and every run's checks (``check_run_entry``: its model, a row per statement, its own cache, the claim fix's claim
context, the critic's first pass, effort, route). The figures are ``analysis.forest_figure``'s, one style for both
sections. No correction for multiple comparisons; every H1 finding is exploratory.

A big-pilot run of an Anthropic model (plain Opus 5.5, Sonnet 5.5's seven configurations) that is not registered in
``BIGPILOT_RUNS``, or does not load or pass its checks, stops the computation and names it with where it was looked
for. ``--allow-missing`` computes a draft anyway, every number involving it "not run yet"; a draft writes figures
only to a folder named on the command line. A GPT-6 Luna configuration with no registered run is "not run yet". No
configuration is ever filled from another statement set.

Registering a run that lands (the only edit needed): its two run ids (scientific, general) in
``analysis.final_benchmark_main.BIGPILOT_RUNS`` under ``"sonnet55:<configuration>"`` (with its ``cache_dir``; the claim
fix: its three files, ``"cut": True`` and ``"mixed_routes": True`` if continued on the API; a summary-graph run:
``"predictions_dir": "results/summary_graph", "no_manifest": True`` and its ``record``), and its report run
(``src.report`` / the driver), whose T9.md names its ids under ``results/full_final_bigpilot_runs/``.

Reads committed predictions, manifests, item files, T1/T9 tables, caches and the SD document; makes no call. Writes only
with ``--figure`` (both figures as PNG at 300 dpi and SVG, and every plotted number as JSON).

    python -m analysis.overall_model_comparison --status        # which runs are there; no bootstrap
    python -m analysis.overall_model_comparison --tables
    python -m analysis.overall_model_comparison --figure
    python -m analysis.overall_model_comparison --check-doc "<path to Overall Performance and Model Comparison.md>"
    ... --allow-missing [--figures-dir DIR --json-out PATH]       # a draft while runs are still missing

``--check-doc`` recomputes every table, requires each one verbatim in the file and every table in the file to be one of
them, and requires every decimal and percentage written in the file to appear in them; exit 1 on any difference.
"""

from __future__ import annotations

import argparse
import json
import math
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Final, Mapping, Sequence

from analysis import effect_of_constructions as EC
from analysis.paper_dir import paper_path
from analysis import final_benchmark_main as FM
from analysis import final_benchmark_stats as FS
from analysis import forest_figure as FF
from analysis import run_to_run_sd_appendix as RA
from analysis.mvkg_vs_raw_scores import Cell, Table, _iv, _run_value, check_doc, number_tokens, rendered
from src import final_benchmark as FB
from src import report_final as RF
from src.artifacts import configure_console
from src.paths import comparison_json, final_md
from src.schema import GOLD_3CLASS
from src.score import BOOTSTRAP_RESAMPLES, SCOPE_TWO_CLASS, SEED, CellResult, two_class_gold

__all__ = ["AnthropicRunsMissing", "Loaded", "OverallError", "Pair", "Result", "SCORES", "bounding_numbers",
           "check_against_section_5_1", "check_t1", "compute", "draw_figures", "figure_panels", "interpreted",
           "load_runs", "qualifies", "sign_rows", "tables", "verdict_text"]

DOC: Final[Path] = final_md("Overall Performance and Model Comparison")
SECTION_5_1_DOC: Final[Path] = EC.DOC
FIGURES_DIR: Final[Path | None] = EC.PAPER_FIGURES
CONTEXT_COPY: Final[Path | None] = paper_path("Context", "Overall Performance and Model Comparison.md")
FIGURE_STEMS: Final[dict[str, str]] = {"main": "fig_overall_model_comparison",
                                        "with_accuracy": "fig_overall_model_comparison_with_accuracy"}
JSON_STEM: Final[str] = "overall_model_comparison"
TABLES_ROOT: Final[Path] = Path("results/full_final_bigpilot_runs")
MANIFESTS: Final[Path] = Path("manifest")
STATEMENT_SET: Final[str] = "bigpilot"

MODELS: Final[tuple[str, ...]] = ("opus55", "sonnet55", "luna")
MODEL_NAMES: Final[dict[str, str]] = {"opus55": "Claude Opus 5.5", "sonnet55": "Claude Sonnet 5.5",
                                      "luna": "GPT-6 Luna"}
SHORT: Final[dict[str, str]] = {"opus55": "Opus 5.5", "sonnet55": "Sonnet 5.5", "luna": "GPT-6 Luna"}
#: the models whose missing big-pilot run stops the computation (stop and say so)
ANTHROPIC: Final[frozenset[str]] = frozenset({"opus55", "sonnet55"})
#: the model keys (routes) a run of Opus 5.5 may come from (Section 5.1's module knows the other two models')
OPUS_KEYS: Final[frozenset[str]] = frozenset({"claude-opus-5-5-cc", "claude-opus-5-5-api"})
#: the paper's configuration names, in its order (the SD appendix's list: one copy)
CONFIG_NAMES: Final[dict[str, str]] = dict(RA.CONFIGURATIONS)
CONFIGS: Final[tuple[str, ...]] = tuple(CONFIG_NAMES)
#: the constructions, in the figure's order (Section 5.1's)
FIGURE_ORDER: Final[tuple[str, ...]] = EC.CONSTRUCTIONS
CONSTRUCTIONS: Final[tuple[str, ...]] = FIGURE_ORDER
#: the models the gate asks (a construction must beat its plain detector for both)
GATE_MODELS: Final[tuple[str, str]] = ("sonnet55", "luna")
MODEL_CONFIGS: Final[dict[str, tuple[str, ...]]] = {m: tuple(k for k, _ in FM.CONFIGURATIONS[m]) for m in MODELS}

assert CONFIGS[0] == "plain" and set(FIGURE_ORDER) == set(CONFIGS[1:])
assert set(MODEL_CONFIGS["sonnet55"]) == set(CONFIGS) == set(MODEL_CONFIGS["luna"])
assert MODEL_CONFIGS["opus55"] == ("plain",)
assert {r.model for r in RA.PAPER_ROWS} == set(MODEL_NAMES.values())
assert tuple(EC.MODELS) == GATE_MODELS


@dataclass(frozen=True)
class Score:
    """A score on one version: its grading key (``final_benchmark_stats.GRADINGS``), metric, name in words, and its key
    in Section 5.1's SDs (None: no SD is used for it)."""

    key: str
    version: str
    grading: str
    metric: str
    words: str
    sd_key: str | None = None

    @property
    def scope(self) -> str:
        return SCOPE_TWO_CLASS if self.version == "complete" else "S3"

    @property
    def percent(self) -> bool:
        return self.metric == "accuracy"


SCORES: Final[dict[str, Score]] = {s.key: s for s in (
    Score("ba2", "complete", "two_class", "balanced_accuracy", "two-label balanced accuracy", "two_label_ba"),
    Score("f1_2", "complete", "two_class", "macro_f1", "two-label macro F1"),
    Score("acc2", "complete", "two_class", "accuracy", "accuracy (complete version)", "accuracy"),
    Score("ba3", "three_class", "headline", "balanced_accuracy", "three-class balanced accuracy", "three_class_ba"),
    Score("f1_3", "three_class", "headline", "macro_f1", "three-class macro F1"),
    Score("acc3", "three_class", "headline", "accuracy", "accuracy (three-class version)"),
)}
for _s in SCORES.values():
    if _s.sd_key is not None:
        _theirs = EC.SCORES[_s.sd_key]
        assert (_theirs.version, _theirs.grading, _theirs.metric) == (_s.version, _s.grading, _s.metric), _s.key
#: H1 is tested on this cell alone (both halves together)
TESTED: Final[str] = "ba2"
#: the scores the gate and the rule are applied on: the tested cell, then two descriptive ones
RULE_SCORES: Final[tuple[str, ...]] = ("ba2", "acc2", "ba3")
#: the sign check: per version, its balanced accuracy first, then the scores compared with it
SIGN_CHECK: Final[dict[str, tuple[str, ...]]] = {"complete": ("ba2", "f1_2", "acc2"),
                                                 "three_class": ("ba3", "f1_3", "acc3")}
#: the appendix's three score tables: name -> (its words, the complete version's score, the three-class version's)
FAMILIES: Final[dict[str, tuple[str, str, str]]] = {"ba": ("balanced accuracy", "ba2", "ba3"),
                                                    "f1": ("macro F1", "f1_2", "f1_3"),
                                                    "acc": ("accuracy", "acc2", "acc3")}
VERSIONS: Final[tuple[str, str]] = ("complete", "three_class")
VERSION_WORDS: Final[dict[str, str]] = {"complete": "complete version", "three_class": "three-class version"}
GROUPS: Final[tuple[str, str, str]] = ("scientific", "general", "pooled")
GROUP_WORDS: Final[dict[str, str]] = {"scientific": "scientific", "general": "general", "pooled": "both halves"}
SCOPE: Final[dict[str, str]] = {"complete": SCOPE_TWO_CLASS, "three_class": "S3"}
#: Appendix E.1, 7.5: the key, in ``Result.cells`` / ``Result.baselines``, of the three-class version's statements
#: graded on two labels as the complete version is (``two_label_cells``); never one of ``VERSIONS``
TWO_LABEL_3: Final[str] = "three_class_two_label"
#: the length bands where the three-class version leaves general statements out, beside every CAP answer
THREE_CLASS_DROPPED_BANDS: Final[frozenset[str]] = frozenset({"12K-20K", ">=20K"})
CAP_SOURCE: Final[str] = "cap_english"
#: 7.5's score tables: key, the score in words, its metric
TWO_LABEL_FAMILIES: Final[tuple[tuple[str, str, str], ...]] = (
    ("ba", "two-label balanced accuracy", "balanced_accuracy"), ("f1", "two-label macro F1", "macro_f1"),
    ("acc", "two-label accuracy", "accuracy"))
NOT_COMPUTED: Final[str] = "NOT COMPUTED"
#: a route in the paper's words, by ``ModelSpec.provider_api``
ROUTE_WORDS: Final[dict[str, str]] = {"claude_cli": "Claude Code command-line tool", "anthropic": "Anthropic API",
                                      "openai": "OpenAI API"}
NOT_RUN: Final[str] = EC.NOT_RUN
DASH: Final[str] = "—"
NO_SD: Final[str] = EC.NO_SD_TEXT
NOT_INTERPRETED: Final[str] = ("not interpreted: the construction did not improve on its plain detector for both "
                               "models")
FAILS_WORDS: Final[dict[str, str]] = {"sign": "the difference is not positive",
                                      "interval": "its 95% interval includes zero",
                                      "SD": "it is not larger than the SD of the difference"}
WHERE_LOOKED: Final[str] = (
    "the big pilot's registry BIGPILOT_RUNS (analysis/final_benchmark_main.py), each registered run's predictions "
    "(results/predictions/, or its predictions_dir) and manifest (manifest/), and its tables (a T9.md naming its run ids "
    f"under {TABLES_ROOT.as_posix()}/*/*/)")


class OverallError(RuntimeError):
    """A check failed, or two records disagree: the section would not show what the runs say. Stop and ask."""


class AnthropicRunsMissing(OverallError):
    """A big-pilot run of an Anthropic model this section needs is missing or fails its checks (stop, say so)."""


# ---------------------------------------------------------------------------------------
# the comparisons
# ---------------------------------------------------------------------------------------
@dataclass(frozen=True)
class Pair:
    """Stronger minus weaker in one configuration (H1): ``paired_delta(a=weaker, b=stronger)`` gives b − a."""

    stronger: str
    weaker: str
    config: str

    @property
    def key(self) -> str:
        return f"{self.stronger}-{self.weaker}:{self.config}"

    @property
    def a(self) -> str:
        return f"{self.weaker}:{self.config}"

    @property
    def b(self) -> str:
        return f"{self.stronger}:{self.config}"

    @property
    def models(self) -> str:
        return f"{SHORT[self.stronger]} − {SHORT[self.weaker]}"

    @property
    def label(self) -> str:
        return f"{self.models}, {CONFIG_NAMES[self.config]}"


PLAIN_PAIRS: Final[tuple[Pair, Pair]] = (Pair("opus55", "sonnet55", "plain"), Pair("sonnet55", "luna", "plain"))
#: every model comparison computed: the two plain ones, then Sonnet 5.5 − GPT-6 Luna in every construction
MODEL_PAIRS: Final[tuple[Pair, ...]] = (*PLAIN_PAIRS, *(Pair("sonnet55", "luna", c) for c in CONSTRUCTIONS))
PAIR_OF: Final[dict[str, Pair]] = {p.key: p for p in MODEL_PAIRS}


def needed_keys() -> tuple[str, ...]:
    """Every registry key this section reads, ``<model>:<configuration>``."""
    return tuple(f"{m}:{c}" for m in MODELS for c in MODEL_CONFIGS[m])


def config_name(config: str, *, capital: bool = False) -> str:
    name = CONFIG_NAMES[config]
    return name[0].upper() + name[1:] if capital else name


def row_label(key: str) -> str:
    model, config = key.split(":", 1)
    return f"{MODEL_NAMES[model]}, {config_name(config)}"


def signed(x: float | None, places: int = 3) -> str:
    """A difference, as Section 5.1 writes it (``forest_figure.fmt_signed``)."""
    return EC.signed(x, places)


def pp(x: float | None) -> str:
    return DASH if not EC._finite(x) else f"{FF.fmt_signed(100 * x, 1)} pp"   # type: ignore[operator]


# ---------------------------------------------------------------------------------------
# loading and checking the runs
# ---------------------------------------------------------------------------------------
@dataclass(frozen=True)
class RunInfo:
    key: str
    run: FS.Run
    spec: Mapping[str, Any]
    tables: Path | None
    route: str
    effort: str
    #: what the run used besides its verdict calls (a graph's effort, a first pass, brief writers): Section 5.1's words
    other_calls: str = ""


@dataclass(frozen=True)
class Loaded:
    infos: Mapping[str, RunInfo]
    #: key -> why it is not used: "not run yet: ..." (not registered) or a load / check failure
    missing: Mapping[str, str]
    #: the registry entries of the runs that loaded and passed (``evaluate(runs=...)`` gets these alone)
    registry: Mapping[str, Mapping[str, Any]]

    def run(self, key: str) -> FS.Run | None:
        info = self.infos.get(key)
        return info.run if info is not None else None

    def anthropic_missing(self) -> dict[str, str]:
        return {k: v for k, v in self.missing.items() if k.split(":", 1)[0] in ANTHROPIC}

    def failing(self) -> dict[str, str]:
        """Registered runs that do not load or pass (any model): never a silent "not run yet"."""
        return {k: v for k, v in self.missing.items() if not v.startswith(NOT_RUN)}


def prediction_files(spec: Mapping[str, Any]) -> list[Path]:
    """The run's own predictions files, then its declared re-asks'."""
    folder = Path(spec.get("predictions_dir", "results/predictions"))
    return [folder / f"predictions_{rid}.jsonl" for rid in (*spec["run_ids"], *spec.get("reask", ()))]


def route_words(run: FS.Run) -> str:
    """The route(s) the run's answers came from, in the paper's words; two routes = "mixed", with counts."""
    from src.models import MODELS as MODEL_REGISTRY

    counts: dict[str, int] = {}
    for per_half in run.routes.values():
        for model_key, n in per_half.items():
            spec = MODEL_REGISTRY.get(model_key)
            name = ROUTE_WORDS.get(spec.provider_api, spec.provider_api) if spec is not None else str(model_key)
            counts[name] = counts.get(name, 0) + int(n)
    if not counts:
        return "route not recorded"
    if len(counts) == 1:
        return next(iter(counts))
    return "mixed: " + ", ".join(f"{name} {n:,}" for name, n in sorted(counts.items()))


def effort_of(spec: Mapping[str, Any]) -> str:
    """The verdict calls' effort level(s), read off the run's prediction rows (``sub_condition``)."""
    seen: set[str] = set()
    for path in prediction_files(spec)[: len(spec["run_ids"])]:
        for line in path.read_text(encoding="utf-8").splitlines():
            if line.strip():
                sub = json.loads(line).get("sub_condition")
                if sub:
                    seen.add(str(sub).removeprefix("effort_"))
    return " / ".join(sorted(seen)) or "not documented in the repository"


def check_run(run: FS.Run) -> list[str]:
    """[] when the run is scored on the big pilot with a row for every statement (a refusal row counts as present)."""
    problems = []
    if run.statement_set != STATEMENT_SET:
        problems.append(f"it is scored on the {run.statement_set} statement set, not the big pilot")
    cov = FS.coverage(run)
    if any(cov["unattempted"].values()) or cov["n_outside"]:
        problems.append(f"statements without a row {cov['unattempted']}, rows outside the big pilot {cov['n_outside']}")
    return problems


def deep_checks(key: str, spec: Mapping[str, Any], registry: Mapping[str, Any], run: FS.Run) -> tuple[list[str], str]:
    """(problems, other calls): Section 5.1's checks of a run (``effect_of_constructions.check_run_entry``: its model,
    every statement, its own cache, the claim context, the critic's first pass, effort, route); for Opus 5.5, which
    that module does not run, its model keys and ``_check_run`` (the cache check)."""
    model, config = key.split(":", 1)
    if model in EC.MODEL_KEYS:
        rc, _ = EC.check_run_entry(model, config, registry)
        return list(rc.problems), rc.other_calls
    rc = EC.RunCheck(key, model, config, True)
    problems = []
    keys = {k for counts in run.routes.values() for k in counts}
    if not keys <= OPUS_KEYS:
        problems.append(f"answers from {sorted(keys)}, not Claude Opus 5.5 ({sorted(OPUS_KEYS)})")
    problem = FS.require_complete(run)
    if problem:
        problems.append(problem)
    EC._check_run(rc, spec, run)
    return problems + list(rc.problems), rc.other_calls


def tables_dirs(run_ids: Sequence[str], root: Path = TABLES_ROOT) -> list[Path]:
    """The table folders whose T9.md names every one of ``run_ids``."""
    out = []
    for t9 in sorted(Path(root).glob("*/*/T9.md")):
        text = t9.read_text(encoding="utf-8")
        if all(rid in text for rid in run_ids):
            out.append(t9.parent)
    return out


def load_runs(registry: Mapping[str, Mapping[str, Any]] | None = None, *, tables_root: Path = TABLES_ROOT,
              find_tables: bool = True, checks: bool = True) -> Loaded:
    """Every run this section needs, loaded through the comparisons list's own loader (``final_benchmark_main._load``:
    its condition checks, cuts and re-asks) and checked; the others named with the reason. ``checks``: Section 5.1's
    run checks too (tests on made-up runs, which have no manifests or caches, leave them out)."""
    registry = FM.BIGPILOT_RUNS if registry is None else registry
    infos: dict[str, RunInfo] = {}
    missing: dict[str, str] = {}
    for key in needed_keys():
        spec = registry.get(key)
        if spec is None:
            missing[key] = f"{NOT_RUN}: no run registered in BIGPILOT_RUNS"
            continue
        try:
            run = FM._load(key, dict(registry), STATEMENT_SET)
            problems = check_run(run)
            other = ""
            if checks and not problems:
                more, other = deep_checks(key, spec, registry, run)
                problems += more
            effort = effort_of(spec)
        except (FS.FinalStatsError, OSError, ValueError, KeyError) as exc:
            missing[key] = f"registered, but it does not load: {exc}"
            continue
        tables = None
        if find_tables:
            found = tables_dirs((*spec["run_ids"], *spec.get("reask", ())), tables_root)
            if len(found) == 1:
                tables = found[0]
            else:
                problems.append(f"{len(found)} table folders under {Path(tables_root).as_posix()} name its runs in "
                                "their T9.md (one is needed: run its report)")
        if problems:
            missing[key] = "registered, but it fails its checks: " + "; ".join(problems)
            continue
        infos[key] = RunInfo(key, run, spec, tables, route_words(run), effort, other)
    return Loaded(infos, missing, {k: registry[k] for k in infos})


def require(loaded: Loaded, *, allow_missing: bool) -> None:
    """Stop on a missing or failing Anthropic run, and on any registered run that fails, unless ``allow_missing``."""
    if allow_missing:
        return
    anthropic = loaded.anthropic_missing()
    if anthropic:
        raise AnthropicRunsMissing(
            f"{len(anthropic)} big-pilot run(s) of an Anthropic model that Section 5.2 needs are missing or fail their "
            "checks; nothing was computed:\n  " + "\n  ".join(f"{row_label(k)} ({k}): {v}" for k, v in anthropic.items())
            + f"\nLooked in: {WHERE_LOOKED}.\n(--allow-missing computes a draft with these marked \"{NOT_RUN}\".)")
    failing = loaded.failing()
    if failing:
        raise OverallError("registered run(s) do not load or pass their checks:\n  "
                           + "\n  ".join(f"{row_label(k)} ({k}): {v}" for k, v in failing.items()))


# ---------------------------------------------------------------------------------------
# each run's own scores
# ---------------------------------------------------------------------------------------
def joined_rows(run: FS.Run, version: str) -> list[dict[str, Any]]:
    """The version's statements in the item files' order (the bootstrap reads row order), each with the run's verdict
    (None = missing: counted, never scored)."""
    return [{**r, "pred_3class": run.verdicts.get(r["item_id"])}
            for r in FS.version_items(version, run.statement_set)]


def group_rows(rows: Sequence[dict[str, Any]], group: str) -> list[dict[str, Any]]:
    return list(rows) if group == "pooled" else [r for r in rows if r["strata"]["arm"] == group]


def check_t1(info: RunInfo, resamples: int = BOOTSTRAP_RESAMPLES) -> list[str]:
    """Regenerate T1's per-half score rows (both versions) with ``report_final``'s own table function and require each
    table verbatim in the run's committed T1.md. [] when both match."""
    if info.tables is None:
        return [f"{info.key}: no table folder"]
    problems = []
    for version in VERSIONS:
        path = info.tables / RF.SET_DIRS[version] / "T1.md"
        if not path.exists():
            problems.append(f"{path.as_posix()}: not found")
            continue
        headers, body = RF.metric_rows(RF._by_arm(joined_rows(info.run, version)), SCOPE[version], resamples)
        if RF._table(headers, body) not in path.read_text(encoding="utf-8"):
            problems.append(f"{path.as_posix()}: its per-half score rows ({VERSION_WORDS[version]}) differ from "
                            "the ones computed now")
    return problems


def run_cells(run: FS.Run, resamples: int = BOOTSTRAP_RESAMPLES) -> dict[tuple[str, str], CellResult]:
    """(version, group) -> the run's scores with their intervals, as T1 computes them (both halves together too);
    and (``TWO_LABEL_3``, group) -> its two-label scores on the three-class version's statements (Appendix E.1, 7.5)."""
    out = {}
    for version in VERSIONS:
        rows = joined_rows(run, version)
        for group in GROUPS:
            out[version, group] = RF._cell(group_rows(rows, group), SCOPE[version], resamples, deff=False)
    for group, cell in two_label_cells(run, "three_class", resamples).items():
        out[TWO_LABEL_3, group] = cell
    return out


def two_label_cells(run: FS.Run, version: str, resamples: int = BOOTSTRAP_RESAMPLES) -> dict[str, CellResult]:
    """group -> the run's two-label scores on ``version``'s statements (supported against unsupported, graded as the
    complete version is: ``SCOPE_TWO_CLASS``), with ``report_final._cell``'s intervals: the post-stratified cluster
    bootstrap, its boxes on the two-label gold. On the complete version these are ``run_cells``' own cells."""
    rows = joined_rows(run, version)
    return {group: RF._cell(group_rows(rows, group), SCOPE_TWO_CLASS, resamples, deff=False) for group in GROUPS}


def two_label_baseline(version: str, group: str) -> tuple[int, int]:
    """(right, statements) on two labels for a detector that always answers "supported", from the gold labels."""
    rows = group_rows(FS.version_items(version, STATEMENT_SET), group)
    return sum(1 for r in rows if two_class_gold(dict(r)) == "0"), len(rows)


def check_two_label_statements() -> list[str]:
    """[] when 7.5's statements are what it says: the big pilot's statements whose ids are the three-class version's
    (``final_benchmark.three_class_ids``, the authority), in the complete version's order; the complete version's
    statements it leaves out are every CAP answer and otherwise only general statements of 12K-20K or >=20K (the
    three-class version trims those two bands of the general half, it does not empty them); and each kept statement's two-label gold
    (``gold_binary``, the complete version's) is its three-class gold pooled (supported -> supported, contradicted /
    not mentioned -> unsupported)."""
    complete = FS.version_items("complete", STATEMENT_SET)
    three = FS.version_items("three_class", STATEMENT_SET)
    keep = FB.three_class_ids()
    problems = []
    if [r["item_id"] for r in three] != [r["item_id"] for r in complete if r["item_id"] in keep]:
        problems.append("the three-class version's statements are not the big pilot's statements in its id list")
    dropped = [r for r in complete if r["item_id"] not in keep]
    kept_cap = [r["item_id"] for r in three if r["strata"]["arm_source"] == CAP_SOURCE]
    if kept_cap:
        problems.append(f"{len(kept_cap)} CAP answer(s) in the three-class version: {kept_cap[:3]}")
    other = [r["item_id"] for r in dropped if r["strata"]["arm_source"] != CAP_SOURCE
             and not (r["strata"]["arm"] == "general" and r["strata"]["arm_band"] in THREE_CLASS_DROPPED_BANDS)]
    if other:
        problems.append(f"{len(other)} statement(s) left out that are neither CAP answers nor general statements of "
                        f"12K-20K / >=20K: {other[:3]}")
    for r in three:
        pooled = "0" if r["gold_3class"] == "supported" else "1"
        if r["gold_3class"] not in GOLD_3CLASS or two_class_gold(dict(r)) != pooled:
            problems.append(f"{r['item_id']}: two-label gold {r.get('gold_binary')!r} is not its three-class gold "
                            f"{r['gold_3class']!r} pooled")
    return problems


def always_supported(version: str, group: str) -> tuple[int, int]:
    """(right, statements) for a detector that always answers "supported", from the gold labels."""
    rows = group_rows(FS.version_items(version, STATEMENT_SET), group)
    if version == "complete":
        right = sum(1 for r in rows if two_class_gold(dict(r)) == "0")
    else:
        right = sum(1 for r in rows if r["gold_3class"] == "supported")
    return right, len(rows)


# ---------------------------------------------------------------------------------------
# the model comparisons, the gate, the checks against the list and Section 5.1
# ---------------------------------------------------------------------------------------
def model_differences(loaded: Loaded, resamples: int = BOOTSTRAP_RESAMPLES,
                      seed: int = SEED) -> dict[tuple[str, str], dict[str, Any]]:
    """(pair key, score) -> ``paired_delta(weaker, stronger)``: stronger minus weaker, both halves together, on the
    statements both runs answered. A pair with a run missing is absent."""
    out = {}
    for pair in MODEL_PAIRS:
        a, b = loaded.run(pair.a), loaded.run(pair.b)
        if a is None or b is None:
            continue
        for s in SCORES.values():
            out[pair.key, s.key] = FS.paired_delta(a, b, version=s.version, grading=s.grading, group="pooled",
                                                   metric=s.metric, resamples=resamples, seed=seed)
    return out


def _score_of(comp: Mapping[str, Any]) -> str | None:
    for s in SCORES.values():
        if (comp.get("version"), comp.get("grading"), comp.get("metric", "balanced_accuracy")) == \
                (s.version, s.grading, s.metric):
            return s.key
    return None


def list_model_comparisons() -> dict[str, tuple[Pair, str, int]]:
    """The comparisons list's comparisons of the same two runs as one of our pairs, on one of our scores: id -> (pair,
    score, +1 when the list subtracts the weaker model as we do, -1 when it subtracts the stronger)."""
    out = {}
    for comp in FM.MAIN_LIST:
        if "a" not in comp or comp.get("kind") == "gap change":
            continue
        score = _score_of(comp)
        for pair in MODEL_PAIRS:
            if score is not None and {comp["a"], comp["b"]} == {pair.a, pair.b}:
                out[comp["id"]] = (pair, score, 1 if comp["b"] == pair.b else -1)
    return out


def _close(x: float, y: float, tol: float = 1e-9) -> bool:
    return (x != x and y != y) or abs(x - y) <= tol


def check_list(loaded: Loaded, diffs: Mapping[tuple[str, str], Mapping[str, Any]], *,
               resamples: int = BOOTSTRAP_RESAMPLES, seed: int = SEED) -> tuple[list[str], int]:
    """(differences, comparisons compared): each list comparison of our pairs, computed by the list's ``evaluate``,
    against ours (the sign and the interval's ends turned where it subtracts the other way)."""
    wanted = {cid: v for cid, v in list_model_comparisons().items() if (v[0].key, v[1]) in diffs}
    if not wanted:
        return [], 0
    got = {r["id"]: r for r in FM.evaluate(runs=dict(loaded.registry), resamples=resamples, seed=seed,
                                           only=list(wanted))}
    problems = []
    for cid, (pair, score, sign) in wanted.items():
        r, m = got[cid], diffs[pair.key, score]
        if r["status"] != "computed":
            problems.append(f"{cid}: the list did not compute it")
            continue
        lo, hi = (r["lo"], r["hi"]) if sign > 0 else (-r["hi"], -r["lo"])
        a_right, b_right = (r["only_a_right"], r["only_b_right"]) if sign > 0 else (r["only_b_right"],
                                                                                   r["only_a_right"])
        if not (_close(sign * r["delta"], m["delta"]) and _close(lo, m["lo"]) and _close(hi, m["hi"])
                and _close(r["p_bootstrap"], m["p_bootstrap"]) and r["n"] == m["n"]
                and (a_right, b_right) == (m["only_a_right"], m["only_b_right"])):
            problems.append(f"{cid}: the list gives {r['delta']:+.6f} [{r['lo']:+.6f}, {r['hi']:+.6f}], "
                            f"{pair.label} here {m['delta']:+.6f} [{m['lo']:+.6f}, {m['hi']:+.6f}]")
    return problems, len(wanted)


def gate_id(model: str, config: str, score: str) -> str:
    """The comparisons list's id of ``config`` minus plain for ``model`` on ``score`` (Section 5.1's comparison)."""
    s = SCORES[score]
    hits = [c["id"] for c in FM.MAIN_LIST if c.get("kind") == "configuration vs plain"
            and c.get("a") == f"{model}:plain" and c.get("b") == f"{model}:{config}" and _score_of(c) == s.key]
    if len(hits) != 1:
        raise OverallError(f"the comparisons list holds {len(hits)} comparisons of {MODEL_NAMES[model]} "
                           f"{config_name(config)} minus plain on {s.words} (one is needed): the list changed, ask")
    return hits[0]


def gate(loaded: Loaded, *, resamples: int = BOOTSTRAP_RESAMPLES,
         seed: int = SEED) -> dict[tuple[str, str, str], dict[str, Any]]:
    """(model, construction, score) -> the list's comparison of the construction with its plain detector, both halves
    together ("not run yet" when either run is missing)."""
    ids = {gate_id(m, c, s): (m, c, s) for m in GATE_MODELS for c in CONSTRUCTIONS for s in RULE_SCORES}
    results = FM.evaluate(runs=dict(loaded.registry), resamples=resamples, seed=seed, only=list(ids))
    return {ids[r["id"]]: r for r in results}


def qualifies(gate_results: Mapping[tuple[str, str, str], Mapping[str, Any]], config: str, score: str) -> bool | None:
    """True: higher than its plain detector for both models; False: not higher for one of them (computed); None: not
    decided, a run is missing and every computed difference is positive."""
    seen = [gate_results[m, config, score] for m in GATE_MODELS]
    computed = [r for r in seen if r["status"] == "computed"]
    if any(not (r["delta"] > 0) for r in computed):
        return False
    return True if len(computed) == len(seen) else None


def interpreted(gate_results: Mapping[tuple[str, str, str], Mapping[str, Any]], score: str) -> tuple[Pair, ...]:
    """The comparisons the rule is applied to on ``score``: the two plain ones, then Sonnet 5.5 − GPT-6 Luna in every
    construction that qualifies on it, in the figure's order."""
    return (*PLAIN_PAIRS, *(Pair("sonnet55", "luna", c) for c in FIGURE_ORDER if qualifies(gate_results, c, score)))


def _diff_number(x: float, score: str) -> str:
    return FF.fmt_signed(100 * x, 1) if SCORES[score].percent else signed(x)


def check_against_section_5_1(gate_results: Mapping[tuple[str, str, str], Mapping[str, Any]],
                              path: Path = SECTION_5_1_DOC) -> tuple[str, list[str]]:
    """(status, differences): every computed gate difference (point and both interval ends, as both sections write
    them) must be written in Section 5.1's context file, when it exists."""
    if not Path(path).exists():
        return "not written yet: nothing to compare", []
    tokens = set(number_tokens(Path(path).read_text(encoding="utf-8")))
    problems, compared = [], 0
    for (model, config, score), r in sorted(gate_results.items()):
        if r["status"] != "computed":
            continue
        compared += 1
        for what in ("delta", "lo", "hi"):
            token = _diff_number(r[what], score).replace("−", "-")
            if token not in tokens:
                problems.append(f"{MODEL_NAMES[model]} {config_name(config)} minus plain, {SCORES[score].words}: its "
                                f"{'difference' if what == 'delta' else 'interval end'} {token} is not in {path}")
    return f"{compared} differences compared", problems


# ---------------------------------------------------------------------------------------
# run-to-run SDs (Section 5.1's, from the SD document)
# ---------------------------------------------------------------------------------------
@dataclass(frozen=True)
class SDs:
    """(model, configuration) -> Section 5.1's SD source (``effect_of_constructions.run_to_run_sds``: the SD over three
    runs per score and group; None where the entry has no three-run SD)."""

    sources: Mapping[tuple[str, str], Any]

    def of(self, model: str, config: str, score: str, group: str = "pooled") -> float | None:
        sd_key = SCORES[score].sd_key
        src = self.sources.get((model, config))
        if sd_key is None or src is None:
            return None
        return src.sd.get(sd_key, {}).get(group)

    def of_difference(self, pair: Pair, score: str) -> float | None:
        a, b = self.of(pair.weaker, pair.config, score), self.of(pair.stronger, pair.config, score)
        return None if a is None or b is None else RA.combined_sd(a, b)


def load_sds(sd_doc: Path = RA.SD_DOC) -> SDs:
    return SDs(EC.run_to_run_sds(sd_doc))


# ---------------------------------------------------------------------------------------
# Section 4.4's rule (Section 5.1's), the bounding numbers, the sign check
# ---------------------------------------------------------------------------------------
def verdict_text(rule: Any, d: Mapping[str, Any] | None = None) -> str:
    """Section 4.4's verdict in words, from ``effect_of_constructions.apply_rule``'s result."""
    if rule.supported is None:
        return NOT_RUN
    if rule.supported:
        return "supported" if rule.sd_checked else f"supported on the first two conditions ({NO_SD})"
    reasons = [FAILS_WORDS[f] for f in rule.fails]
    if d is not None and "sign" in rule.fails and EC._finite(d.get("hi")) and d["hi"] < 0:
        reasons[0] += " and its interval lies below zero"
    return "not supported: " + "; ".join(reasons)


def bounding_numbers(pairs: Sequence[Pair], diffs: Mapping[tuple[str, str], Mapping[str, Any]],
                     verdicts: Mapping[tuple[str, str], Any], score: str = TESTED) -> dict[str, Any] | None:
    """Among ``pairs`` whose verdict on ``score`` is not "supported": the largest difference in absolute value and the
    interval end farthest from zero (``effect_of_constructions.bounding``). None when every one passes."""
    cells = [(p.label, d["delta"], d["lo"], d["hi"], verdicts[p.key, score].category) for p in pairs
             if (d := diffs.get((p.key, score))) is not None and verdicts[p.key, score].supported is False]
    return EC.bounding(cells)


def sign_rows(pairs: Sequence[Pair], diffs: Mapping[tuple[str, str], Mapping[str, Any]]
              ) -> tuple[dict[str, list[tuple[str, dict[str, float]]]], dict[str, int]]:
    """(per version: the comparisons whose macro F1 or accuracy difference points the other way from its balanced
    accuracy difference, with the three values; per version: the comparisons checked). A zero counts as its own sign
    (``effect_of_constructions.sign_disagreements``)."""
    found, checked = {}, {}
    for version, keys in SIGN_CHECK.items():
        rows = [(p.label, {k: diffs[p.key, k]["delta"] for k in keys}) for p in pairs
                if all((p.key, k) in diffs for k in keys)]
        checked[version] = len(rows)
        found[version] = EC.sign_disagreements(rows, keys[0])
    return found, checked


# ---------------------------------------------------------------------------------------
# the computation
# ---------------------------------------------------------------------------------------
@dataclass(frozen=True)
class Result:
    loaded: Loaded
    resamples: int
    seed: int
    cells: Mapping[str, Mapping[tuple[str, str], CellResult]]
    baselines: Mapping[tuple[str, str], tuple[int, int]]
    diffs: Mapping[tuple[str, str], Mapping[str, Any]]
    gate: Mapping[tuple[str, str, str], Mapping[str, Any]]
    sds: SDs
    verdicts: Mapping[tuple[str, str], Any]
    checks: tuple[tuple[str, str], ...]

    @property
    def draft(self) -> bool:
        return bool(self.loaded.anthropic_missing() or self.loaded.failing())

    def qualifies(self, config: str, score: str) -> bool | None:
        return qualifies(self.gate, config, score)

    def interpreted(self, score: str) -> tuple[Pair, ...]:
        return interpreted(self.gate, score)


def compute(registry: Mapping[str, Mapping[str, Any]] | None = None, *, resamples: int = BOOTSTRAP_RESAMPLES,
            seed: int = SEED, allow_missing: bool = False, t1: bool = True, run_checks: bool = True,
            sds: SDs | None = None, section_5_1: Path | None = SECTION_5_1_DOC,
            tables_root: Path = TABLES_ROOT) -> Result:
    """Every number of the section, after every check (an Anthropic run missing stops it unless ``allow_missing``).
    ``t1``: check each run's per-half scores against its T1.md (needs the tables' 10,000 redraws); ``run_checks``:
    Section 5.1's run checks; ``sds``: given (tests) instead of read from the SD document; ``section_5_1``: None skips
    that check. Tests on made-up runs turn the first two off and pass ``sds``."""
    loaded = load_runs(registry, tables_root=tables_root, find_tables=t1, checks=run_checks)
    require(loaded, allow_missing=allow_missing)
    checks: list[tuple[str, str]] = [
        ("Each run loaded by the comparisons list's loader and checked (a row per statement; with Section 5.1's run "
         "checks: model, cache, claim context, first pass, effort, route)",
         f"{len(loaded.infos)} of {len(needed_keys())} configurations pass"
         + ("" if run_checks else " (Section 5.1's run checks not made)"))]
    if t1:
        if resamples != BOOTSTRAP_RESAMPLES:
            raise OverallError(f"the T1 check needs the tables' {BOOTSTRAP_RESAMPLES:,} redraws, not {resamples:,}")
        problems = [p for info in loaded.infos.values() for p in check_t1(info, resamples)]
        if problems:
            raise OverallError("per-half scores differ from the published T1.md:\n  " + "\n  ".join(problems))
        checks.append(("Each run's per-half scores (both versions) against its published T1.md",
                       f"identical for {len(loaded.infos)} of {len(loaded.infos)} runs"))
    else:
        checks.append(("Each run's per-half scores against its published T1.md", "not checked"))
    problems = check_two_label_statements()
    if problems:
        raise OverallError("Appendix E.1's two-label tables on the three-class version's statements (7.5):\n  "
                           + "\n  ".join(problems))
    cells = {key: run_cells(info.run, resamples) for key, info in loaded.infos.items()}
    baselines = {(v, g): always_supported(v, g) for v in VERSIONS for g in GROUPS}
    baselines.update({(TWO_LABEL_3, g): two_label_baseline("three_class", g) for g in GROUPS})
    diffs = model_differences(loaded, resamples, seed)
    problems, n_list = check_list(loaded, diffs, resamples=resamples, seed=seed)
    if problems:
        raise OverallError("the comparisons list gives other numbers for the same runs:\n  " + "\n  ".join(problems))
    checks.append(("The model comparisons against the comparisons list (analysis/final_benchmark_main.py), the sign "
                   "turned where it subtracts the other way", f"identical for {n_list} of {n_list} comparisons"))
    gates = gate(loaded, resamples=resamples, seed=seed)
    if section_5_1 is not None:
        status, problems = check_against_section_5_1(gates, section_5_1)
        if problems:
            raise OverallError("Section 5.1's context file does not hold these gate differences:\n  "
                               + "\n  ".join(problems))
        checks.append(("The gate's differences (construction minus plain) against Section 5.1's context file",
                       status + ("" if status.startswith("not") else ", every one written there")))
    sds = load_sds() if sds is None else sds
    checks.append(("Run-to-run SDs against the SD document",
                   "every row recomputed and identical (analysis/effect_of_constructions.py run_to_run_sds)"))
    verdicts = {}
    for (pair_key, score), d in diffs.items():
        if score in RULE_SCORES:
            verdicts[pair_key, score] = EC.apply_rule(d["delta"], d["lo"], d["hi"],
                                                      sds.of_difference(PAIR_OF[pair_key], score))
    return Result(loaded, resamples, seed, cells, baselines, diffs, gates, sds, verdicts, tuple(checks))


# ---------------------------------------------------------------------------------------
# the tables
# ---------------------------------------------------------------------------------------
def _sd_text(sd: float | None, score: str) -> str:
    if sd is None:
        return NO_SD
    return f"{100 * sd:.1f} pp" if SCORES[score].percent else f"{sd:.3f}"


def _diff_cell(d: Mapping[str, Any], score: str) -> Cell:
    if SCORES[score].percent:
        return Cell(pp(d["delta"]), _iv(d["lo"], d["hi"], lambda x: FF.fmt_signed(100 * x, 1)))
    return Cell(signed(d["delta"]), _iv(d["lo"], d["hi"], signed))


def _diff_text(d: Mapping[str, Any] | None, score: str) -> str:
    return NOT_RUN if d is None or d.get("status", "computed") != "computed" else _diff_cell(d, score).text(True)


def _qualify_text(q: bool | None, config: str, c: Result, score: str) -> str:
    if q is None:
        absent = [SHORT[m] for m in GATE_MODELS if c.gate[m, config, score]["status"] != "computed"]
        return f"not decided: {' and '.join(absent)} {NOT_RUN}"
    return "yes" if q else "no"


def _value(c: Result, model: str, config: str, version: str, group: str, score: str) -> Cell | str:
    if config not in MODEL_CONFIGS[model]:
        return DASH
    cells = c.cells.get(f"{model}:{config}")
    if cells is None:
        return NOT_RUN
    return _run_value(cells[version, group], SCORES[score].metric)


def _baseline_text(c: Result, version: str, group: str) -> str:
    right, total = c.baselines[version, group]
    return f"{RF._pct(right / total)} ({right}/{total})"


def compared_table(c: Result) -> Table:
    """What was compared: each configuration's effort level, route, other calls and statements answered."""
    rows = []
    for key in needed_keys():
        model, config = key.split(":", 1)
        info = c.loaded.infos.get(key)
        if info is None:
            rows.append((MODEL_NAMES[model], config_name(config), NOT_RUN, NOT_RUN, "", NOT_RUN))
            continue
        cell = c.cells[key]["complete", "pooled"]
        rows.append((MODEL_NAMES[model], config_name(config), info.effort, info.route, info.other_calls or DASH,
                     f"{cell.n_scored} of {cell.n_scored + cell.n_parse_failures}"))
    return Table("compared", "What was compared: one run each on the evaluation subset",
                 ("model", "configuration", "effort level (verdict calls)", "route", "other calls",
                  "statements answered (complete version)"), tuple(rows))


def table_x(c: Result) -> Table:
    """Table X, Variants A and B: two-label balanced accuracy, complete version, both halves together."""
    rows = tuple((config_name(config, capital=True),
                  *(_value(c, m, config, "complete", "pooled", "ba2") for m in MODELS)) for config in CONFIGS)
    return Table("table_x", "Table X: two-label balanced accuracy, complete version, both halves together",
                 ("configuration", *(f"~{MODEL_NAMES[m]}" for m in MODELS)), rows, variants=True)


def table_x_c(c: Result) -> Table:
    """Table X, Variant C: with intervals, and accuracy (right / total) beside the always-"supported" baseline."""
    headers = ["configuration"]
    for m in MODELS:
        headers += [f"{MODEL_NAMES[m]}: two-label balanced accuracy [95% interval]",
                    f"{MODEL_NAMES[m]}: accuracy [95% interval]"]
    rows = []
    for config in CONFIGS:
        row: list[str] = [config_name(config, capital=True)]
        for m in MODELS:
            for score in ("ba2", "acc2"):
                v = _value(c, m, config, "complete", "pooled", score)
                row.append(v.text(True) if isinstance(v, Cell) else v)
        rows.append(tuple(row))
    base = _baseline_text(c, "complete", "pooled")
    rows.append(("Always “supported” (baseline)", *([DASH, base] * len(MODELS))))
    return Table("table_x_c", "Table X, Variant C: with intervals and accuracy, complete version, both halves together",
                 tuple(headers), tuple(rows))


def gate_summary_table(c: Result) -> Table:
    """Which constructions qualify for the model comparison, per score (data for writing the text)."""
    rows = []
    for config in FIGURE_ORDER:
        rows.append((config_name(config, capital=True),
                     *(_diff_text(c.gate[m, config, "ba2"], "ba2") for m in GATE_MODELS),
                     *(_qualify_text(c.qualifies(config, s), config, c, s) for s in RULE_SCORES)))
    return Table("gate_summary", "The gate: construction minus its plain detector, two-label balanced accuracy, both "
                 "halves together, and whether it qualifies (data for writing the text, not a table for the paper)",
                 ("construction", *(f"{SHORT[m]}: difference [95% interval]" for m in GATE_MODELS),
                  "qualifies: two-label balanced accuracy (H1)", "qualifies: accuracy (only if accuracy is reported)",
                  "qualifies: three-class balanced accuracy (descriptive)"), tuple(rows))


def numbers_table(c: Result, score: str, *, key: str, title: str, descriptive: bool) -> Table:
    """Per comparison the rule is applied to on ``score``: the difference, its interval, p, the SD of the difference,
    the statements compared and the ones only one side got right, the rule's verdict, the two runs' routes."""
    rows = []
    for pair in c.interpreted(score):
        d = c.diffs.get((pair.key, score))
        if d is None:
            rows.append((pair.label, NOT_RUN, "", "", "", "", "", "", ""))
            continue
        cell = _diff_cell(d, score)
        routes = f"{c.loaded.infos[pair.b].route} / {c.loaded.infos[pair.a].route}"
        rows.append((pair.label, cell.point, cell.interval, FS.p_text(d["p_bootstrap"], d["resamples"]),
                     _sd_text(c.sds.of_difference(pair, score), score), str(d["n"]),
                     f"{d['only_b_right']} / {d['only_a_right']}",
                     ("descriptive: " if descriptive else "") + verdict_text(c.verdicts[pair.key, score], d), routes))
    return Table(key, title, ("comparison (stronger − weaker)", "difference", "95% interval", "p (two-sided bootstrap)",
                              "SD of the difference", "statements compared",
                              "only one side right (stronger / weaker)", "Section 4.4's rule",
                              "routes (stronger / weaker)"), tuple(rows))


def bounding_table(c: Result) -> Table:
    b = bounding_numbers(c.interpreted(TESTED), c.diffs, c.verdicts)
    what = "among the H1 comparisons that do not pass on two-label balanced accuracy (complete version, both halves)"
    if b is None:
        rows: tuple[tuple[str, ...], ...] = (("none", "every H1 comparison computed passes (or none is computed)", ""),)
    else:
        rows = ((f"the largest difference in absolute value {what}", b["largest"]["label"], signed(b["largest"]["delta"])),
                (f"the 95% interval end farthest from zero {what} (its {b['farthest_end']['end']} end)",
                 b["farthest_end"]["label"], signed(b["farthest_end"]["value"])))
    return Table("bounding", "The two numbers for the bounding sentence (data for writing the text)",
                 ("what", "comparison", "value"), rows)


def sign_table(c: Result) -> Table:
    found, checked = sign_rows(c.interpreted(TESTED), c.diffs)
    rows = []
    for version, n in checked.items():
        keys = SIGN_CHECK[version]
        for label, values in found[version]:
            other = [SCORES[k].words for k in keys[1:] if (values[k] > 0) - (values[k] < 0)
                     != (values[keys[0]] > 0) - (values[keys[0]] < 0)]
            rows.append((VERSION_WORDS[version], label,
                         *(_diff_number(values[k], k) + (" pp" if SCORES[k].percent else "") for k in keys),
                         ", ".join(other)))
        if not found[version]:
            rows.append((VERSION_WORDS[version], f"none of the {n} H1 comparisons computed", "", "", "", ""))
    return Table("sign_check", "The sign check: macro F1 and accuracy against balanced accuracy, the H1 comparisons, "
                 "both halves together (data for writing the text)",
                 ("version", "comparison", "balanced accuracy difference", "macro F1 difference",
                  "accuracy difference", "points the other way"), tuple(rows))


def e1_tables(c: Result) -> list[Table]:
    """Appendix E.1: per score family, Variant A (both versions, points) and Variant B split by version."""
    out = []
    for fam, (words, s2, s3) in FAMILIES.items():
        score_of = {"complete": s2, "three_class": s3}
        rows_a = []
        for key in needed_keys():
            model, config = key.split(":", 1)
            cells = [_value(c, model, config, v, g, score_of[v]) for v in VERSIONS for g in GROUPS]
            rows_a.append((row_label(key), *(x.text(False) if isinstance(x, Cell) else x for x in cells)))
        if fam == "acc":
            rows_a.append(("Always “supported” (baseline)", *(_baseline_text(c, v, g) for v in VERSIONS for g in GROUPS)))
        out.append(Table(f"e1_{fam}", f"Appendix E.1: {words}, Variant A (without intervals)",
                         ("configuration", *(f"{VERSION_WORDS[v]}, {GROUP_WORDS[g]}" for v in VERSIONS for g in GROUPS)),
                         tuple(rows_a)))
        for version in VERSIONS:
            rows_b = []
            for key in needed_keys():
                model, config = key.split(":", 1)
                cells = [_value(c, model, config, version, g, score_of[version]) for g in GROUPS]
                rows_b.append((row_label(key), *(x.text(True) if isinstance(x, Cell) else x for x in cells)))
            if fam == "acc":
                rows_b.append(("Always “supported” (baseline)", *(_baseline_text(c, version, g) for g in GROUPS)))
            out.append(Table(f"e1_{fam}_{version}", f"Appendix E.1: {words}, {VERSION_WORDS[version]}, Variant B "
                             "(with 95% intervals)",
                             ("configuration", *(f"{GROUP_WORDS[g]} [95% interval]" for g in GROUPS)), tuple(rows_b)))
    return out


def coverage_table(c: Result) -> Table:
    rows = []
    for key in needed_keys():
        cells = c.cells.get(key)
        if cells is None:
            rows.append((row_label(key), *([NOT_RUN] * 6)))
            continue
        rows.append((row_label(key), *(f"{cells[v, g].n_scored} ({cells[v, g].n_parse_failures} missing)"
                                       for v in VERSIONS for g in GROUPS)))
    return Table("coverage", "Statements answered (and missing: refusals, time limits, unreadable answers)",
                 ("configuration", *(f"{VERSION_WORDS[v]}, {GROUP_WORDS[g]}" for v in VERSIONS for g in GROUPS)),
                 tuple(rows))


def _strict_value(cell: CellResult, metric: str) -> Cell | str:
    """A run's score with its interval (``_run_value``), or NOT COMPUTED with the reason when either is missing: never
    a point without its interval, never a filled-in number."""
    point = {"balanced_accuracy": cell.balanced_accuracy, "macro_f1": cell.macro_f1,
             "accuracy": cell.accuracy}[metric]
    iv = cell.ci.get(metric)
    if cell.n_scored == 0 or point is None or not math.isfinite(point):
        return f"{NOT_COMPUTED}: no answered statement to score"
    if iv is None or not (math.isfinite(iv.lo) and math.isfinite(iv.hi)):
        return f"{NOT_COMPUTED}: no 95% interval (no redraw held the statements the score needs)"
    return _run_value(cell, metric)


def two_label_tables(c: Result, key: str = TWO_LABEL_3) -> list[Table]:
    """Appendix E.1, 7.5: two-label balanced accuracy, macro F1 and accuracy on the three-class version's statements,
    Variant B's layout (Sections 7.1-7.3's row labels, order and columns), accuracy beside a detector that always
    answers "supported"; then the statements answered. ``key="complete"`` renders the complete version's cells the same
    way: Sections 7.1-7.3's Variant B tables (the check that the code is the same)."""
    out = []
    for fam, words, metric in TWO_LABEL_FAMILIES:
        rows = []
        for k in needed_keys():
            cells = c.cells.get(k)
            if cells is None:
                rows.append((row_label(k), *([f"{NOT_COMPUTED}: {c.loaded.missing.get(k, NOT_RUN)}"] * len(GROUPS))))
                continue
            values = [_strict_value(cells[key, g], metric) for g in GROUPS]
            rows.append((row_label(k), *(v.text(True) if isinstance(v, Cell) else v for v in values)))
        if metric == "accuracy":
            rows.append(("Always “supported” (baseline)", *(_baseline_text(c, key, g) for g in GROUPS)))
        out.append(Table(f"e1_2t_{fam}", f"Appendix E.1, 7.5: {words}, three-class version's statements, Variant B "
                         "(with 95% intervals)", ("configuration", *(f"{GROUP_WORDS[g]} [95% interval]" for g in GROUPS)),
                         tuple(rows)))
    rows = []
    for k in needed_keys():
        cells = c.cells.get(k)
        if cells is None:
            rows.append((row_label(k), *([f"{NOT_COMPUTED}: {c.loaded.missing.get(k, NOT_RUN)}"] * len(GROUPS))))
            continue
        rows.append((row_label(k), *(f"{cells[key, g].n_scored} ({cells[key, g].n_parse_failures} missing)"
                                     for g in GROUPS)))
    out.append(Table("e1_2t_answered", "Appendix E.1, 7.5: statements answered on the three-class version's statements "
                     "(and missing)", ("configuration", *(GROUP_WORDS[g] for g in GROUPS)), tuple(rows)))
    return out


def gate_table(c: Result) -> Table:
    rows = []
    for config in FIGURE_ORDER:
        for model in GATE_MODELS:
            infos = [c.loaded.infos.get(f"{model}:{config}"), c.loaded.infos.get(f"{model}:plain")]
            routes = " / ".join(i.route if i else NOT_RUN for i in infos)
            rows.append((config_name(config, capital=True), MODEL_NAMES[model],
                         *(_diff_text(c.gate[model, config, s], s) for s in RULE_SCORES), routes))
    return Table("gate", "The gate in full: construction minus its own plain detector, both halves together (for "
                 "traceability; Section 5.1 reports these effects)",
                 ("construction", "model", "two-label balanced accuracy [95% interval]", "accuracy [95% interval]",
                  "three-class balanced accuracy [95% interval]", "routes (construction / plain)"), tuple(rows))


def not_interpreted_table(c: Result) -> Table:
    rows = []
    for config in FIGURE_ORDER:
        q = c.qualifies(config, TESTED)
        if q:
            continue
        pair = Pair("sonnet55", "luna", config)
        d = c.diffs.get((pair.key, TESTED))
        p = FS.p_text(d["p_bootstrap"], d["resamples"]) if d else ""
        rows.append((pair.label, _qualify_text(q, config, c, TESTED), _diff_text(d, TESTED), p,
                     _diff_text(c.diffs.get((pair.key, "acc2")), "acc2"),
                     _diff_text(c.diffs.get((pair.key, "ba3")), "ba3"),
                     NOT_INTERPRETED if q is False else NOT_RUN))
    if not rows:
        rows.append(("none: every construction qualifies", "", "", "", "", "", ""))
    return Table("not_interpreted", "Sonnet 5.5 − GPT-6 Luna in the constructions that do not qualify (supporting data)",
                 ("comparison", "qualifies (two-label balanced accuracy)", "two-label balanced accuracy [95% interval]",
                  "p (two-sided bootstrap)", "accuracy [95% interval]", "three-class balanced accuracy [95% interval]",
                  "note"), tuple(rows))


def sds_table(c: Result) -> Table:
    rows = []
    for key in needed_keys():
        model, config = key.split(":", 1)
        rows.append((row_label(key), *(_sd_text(c.sds.of(model, config, s), s) for s in RULE_SCORES)))
    return Table("sds", "The SDs used: each configuration's SD over three runs, both halves together",
                 ("configuration", "two-label balanced accuracy", "accuracy (complete version)",
                  "three-class balanced accuracy"), tuple(rows))


def sd_sources_table(c: Result) -> Table:
    rows = []
    for key in needed_keys():
        model, config = key.split(":", 1)
        src = c.sds.sources.get((model, config))
        if src is None or src.entry is None:
            rows.append((row_label(key), "no three-run entry", "", "", ""))
            continue
        runs = "; ".join(f"run {i}: {s} + {g}" for i, (s, g) in enumerate(src.runs, 1))
        rows.append((row_label(key), src.pilot, src.entry, src.prompt, runs))
    return Table("sd_sources", "Where each SD comes from (traceability only, not for the paper's text)",
                 ("configuration", "SD document", "entry", "prompt version", "runs (scientific + general)"),
                 tuple(rows))


def sources_table(c: Result) -> Table:
    rows = []
    for key in needed_keys():
        info = c.loaded.infos.get(key)
        if info is None:
            rows.append((row_label(key), NOT_RUN, "", "", ""))
            continue
        files = prediction_files(info.spec)
        n_own = len(info.spec["run_ids"])
        cut = ", ".join(info.run.cut_from) or "no"
        rows.append((row_label(key), info.route, ", ".join(f.as_posix() for f in files[:n_own]),
                     ", ".join(f.as_posix() for f in files[n_own:]) or "none", cut))
    return Table("sources", "Sources: every run and predictions file", ("configuration", "route", "predictions files",
                 "re-asked refusals", "cut from the matched evaluation set"), tuple(rows))


def checks_table(c: Result) -> Table:
    return Table("checks", "The checks", ("check", "result"), c.checks)


def tables(c: Result) -> list[Table]:
    """Every table of the file, in its order: Part 1, then Part 2."""
    return [compared_table(c), table_x(c), table_x_c(c), gate_summary_table(c),
            numbers_table(c, TESTED, key="numbers_ba2", descriptive=False,
                          title="Numbers behind Figure X: two-label balanced accuracy, complete version, both halves "
                                "(data for writing the text, not a table for the paper)"),
            numbers_table(c, "acc2", key="numbers_acc2", descriptive=True,
                          title="Numbers behind Figure X: accuracy, complete version, both halves, descriptive "
                                "(data for writing the text, not a table for the paper)"),
            bounding_table(c), sign_table(c),
            *e1_tables(c), coverage_table(c), *two_label_tables(c), gate_table(c), not_interpreted_table(c),
            numbers_table(c, "ba3", key="numbers_ba3", descriptive=True,
                          title="The three-class comparisons: three-class balanced accuracy, both halves, descriptive "
                                "(data for writing the text, not a table for the paper)"),
            sds_table(c), sd_sources_table(c), sources_table(c), checks_table(c)]


# ---------------------------------------------------------------------------------------
# the figures (analysis.forest_figure, Section 5.1's style) and their JSON
# ---------------------------------------------------------------------------------------
#: the captions under each axis, tried in turn until they no longer overlap (the long form first)
CAPTIONS: Final[tuple[tuple[str, str], ...]] = (("weaker model better", "stronger model better"),
                                                ("weaker better", "stronger better"), ("weaker", "stronger"))
XLABEL: Final[dict[str, str]] = {"ba2": "Difference in two-label balanced accuracy, complete version, both halves",
                                 "acc2": "Difference in accuracy, complete version, percentage points"}
#: the two-panel figure's axis labels (each panel's title names its score)
XLABEL_SHORT: Final[dict[str, str]] = {"ba2": "Difference, both halves", "acc2": "Difference, percentage points"}
TITLES: Final[dict[str, str]] = {"ba2": "Two-label balanced accuracy", "acc2": "Accuracy (complete version)"}


def figure_pairs(c: Result, scores: Sequence[str]) -> tuple[Pair, ...]:
    """The figure's comparisons: the two plain ones, then every construction that qualifies on each of ``scores`` (a
    construction failing one panel's gate gets no row, in either panel: the panels share their rows)."""
    return (*PLAIN_PAIRS, *(Pair("sonnet55", "luna", k) for k in FIGURE_ORDER
                            if all(c.qualifies(k, s) for s in scores)))


def figure_panels(c: Result, scores: Sequence[str], *, captions: tuple[str, str] = CAPTIONS[0]) -> list[FF.Panel]:
    """One panel per score, the same rows in each: a group per model pair, a point per comparison (stronger minus
    weaker), its ± SD-of-the-difference band, and the right-hand value text."""
    pairs = figure_pairs(c, scores)
    panels = []
    for score in scores:
        scale = 100.0 if SCORES[score].percent else 1.0

        def point(p: Pair) -> FF.Point:
            label = "Plain detector" if p.config == "plain" else config_name(p.config, capital=True)
            d = c.diffs.get((p.key, score))
            if d is None:
                return FF.Point(label, None)
            sd = c.sds.of_difference(p, score)
            value = (f"{_diff_number(d['delta'], score)} [{_diff_number(d['lo'], score)}, "
                     f"{_diff_number(d['hi'], score)}]")
            return FF.Point(label, d["delta"] * scale, d["lo"] * scale, d["hi"] * scale,
                            band=None if sd is None else sd * scale, value=value)

        groups = (FF.Group(PLAIN_PAIRS[0].models, (point(PLAIN_PAIRS[0]),)),
                  FF.Group(PLAIN_PAIRS[1].models, tuple(point(p) for p in pairs[1:])))
        panels.append(FF.Panel(groups, (XLABEL_SHORT if len(scores) > 1 else XLABEL)[score], captions[0], captions[1],
                               title=TITLES[score] if len(scores) > 1 else "",
                               tick_decimals=0 if SCORES[score].percent else 2))
    return panels


#: the smallest gap between the two captions under one axis (inches), so they never read as one phrase
CAPTION_GAP_IN: Final[float] = 0.2


def caption_gaps(fig: Any) -> list[float]:
    """Per axis, the horizontal gap (inches) between its left ("◀ ...") and right ("... ▶") captions."""
    renderer = fig.canvas.get_renderer()
    out = []
    for ax in fig.axes:
        left = [t for t in ax.texts if t.get_text().startswith("◀")]
        right = [t for t in ax.texts if t.get_text().endswith("▶")]
        if left and right:
            gap = right[0].get_window_extent(renderer).x0 - left[0].get_window_extent(renderer).x1
            out.append(gap / fig.dpi)
    return out


def _draw_fitting(c: Result, scores: Sequence[str], *, values: bool) -> tuple[Any, bool]:
    """The figure with the longest captions that overlap nothing and stay ``CAPTION_GAP_IN`` apart; raises when none
    fits."""
    import matplotlib.pyplot as plt

    last: list[str] = []
    for captions in CAPTIONS:
        fig, shown = FF.draw(figure_panels(c, scores, captions=captions), values=values)
        last = FF.overlaps(fig) + [f"captions {g:.2f} in apart" for g in caption_gaps(fig) if g < CAPTION_GAP_IN]
        if not last:
            return fig, shown
        plt.close(fig)
    raise OverallError("the figure's texts overlap at every caption length: " + "; ".join(last))


def draw_figures(c: Result, out_dir: Path) -> list[Path]:
    """Both figures as PNG (300 dpi) and SVG in ``out_dir``; returns the paths written."""
    import matplotlib.pyplot as plt

    written = []
    for stem, scores, values in ((FIGURE_STEMS["main"], (TESTED,), True),
                                 (FIGURE_STEMS["with_accuracy"], (TESTED, "acc2"), False)):
        fig, _ = _draw_fitting(c, scores, values=values)
        written += FF.save(fig, out_dir, stem)
        plt.close(fig)
    return written


def _num(x: Any) -> Any:
    return None if isinstance(x, float) and not math.isfinite(x) else x


def figure_json(c: Result) -> dict[str, Any]:
    """Every plotted number, with what it is; the gate's decisions beside them."""
    def block(scores: Sequence[str]) -> list[dict[str, Any]]:
        out = []
        for p in figure_pairs(c, scores):
            entry: dict[str, Any] = {"comparison": p.models, "configuration": config_name(p.config)}
            for score in scores:
                d = c.diffs.get((p.key, score))
                entry[SCORES[score].words] = None if d is None else {
                    "difference": _num(d["delta"]), "lo": _num(d["lo"]), "hi": _num(d["hi"]),
                    "sd_of_difference": _num(c.sds.of_difference(p, score)),
                    "interval_excludes_zero": bool(d["lo"] > 0 or d["hi"] < 0),
                    "verdict": verdict_text(c.verdicts[p.key, score], d),
                    "unit": "percentage points" if SCORES[score].percent else "0-1"}
            out.append(entry)
        return out

    main, both = figure_pairs(c, (TESTED,)), figure_pairs(c, (TESTED, "acc2"))
    return {"what": "Section 5.2: model comparisons (stronger minus weaker), complete version, both halves together, "
                    "on the evaluation subset; 95% intervals of the post-stratified cluster bootstrap (paired)",
            "resamples": c.resamples, "seed": c.seed, "draft": c.draft,
            "not_run_yet_or_failing": dict(c.loaded.missing),
            "gate": {config_name(k): {SCORES[s].words: c.qualifies(k, s) for s in RULE_SCORES} for k in FIGURE_ORDER},
            "optional_figure_rows_differ_from_main": [p.label for p in main if p not in both],
            "figures": {FIGURE_STEMS["main"]: block((TESTED,)),
                        FIGURE_STEMS["with_accuracy"]: block((TESTED, "acc2"))}}


# ---------------------------------------------------------------------------------------
# the command line
# ---------------------------------------------------------------------------------------
def print_status(loaded: Loaded) -> None:
    for key in needed_keys():
        info = loaded.infos.get(key)
        if info is not None:
            where = info.tables.as_posix() if info.tables else DASH
            print(f"  ✓ {row_label(key):<52} {info.route}; effort {info.effort}; tables {where}")
        else:
            mark = "⛔" if key.split(":", 1)[0] in ANTHROPIC or not loaded.missing[key].startswith(NOT_RUN) else "·"
            print(f"  {mark} {row_label(key):<52} {loaded.missing[key]}")


def _print_tables(c: Result, all_tables: Sequence[Table]) -> None:
    if c.draft:
        print("⚠️ DRAFT (--allow-missing): every number involving these runs is \"not run yet\":")
        for key, why in c.loaded.missing.items():
            print(f"  ⛔ {row_label(key)}: {why}")
        print()
    print(f"intervals: post-stratified cluster bootstrap, {c.resamples:,} redraws, seed {c.seed}; every comparison "
          "paired, stronger minus weaker, both halves together\n")
    for t in all_tables:
        for variant, text in t.renders().items():
            name = {"A": " — Variant A, without intervals", "B": " — Variant B, with 95% intervals"}.get(variant, "")
            print(f"### {t.key}: {t.title}{name}\n\n{text}\n")


def main(argv: Sequence[str] | None = None) -> int:
    configure_console()
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--status", action="store_true",
                        help="which runs are registered and pass their checks; no bootstrap")
    parser.add_argument("--tables", action="store_true", help="print every table, the score tables in their variants")
    parser.add_argument("--figure", action="store_true", help="write both figures (PNG + SVG) and the JSON")
    parser.add_argument("--check-doc", type=Path, metavar="PATH",
                        help="compare a context file's tables and numbers with the ones computed now (exit 1 on any "
                             "difference)")
    parser.add_argument("--allow-missing", action="store_true",
                        help="compute a DRAFT although Anthropic runs are missing (marked \"not run yet\")")
    parser.add_argument("--figures-dir", type=Path, default=None, help="default: drafts/figures in the PAPER_DIR folder")
    parser.add_argument("--json-out", type=Path, default=None,
                        help=f"default {comparison_json(JSON_STEM).as_posix()}")
    args = parser.parse_args(argv)
    if not (args.status or args.tables or args.figure or args.check_doc):
        parser.error("give --status, --tables, --figure and/or --check-doc")
    if args.figure and args.allow_missing and (args.figures_dir is None or args.json_out is None):
        parser.error("a draft (--allow-missing) writes figures only with --figures-dir and --json-out named: never "
                     "into the paper's folder or results/comparisons/")
    if args.status:
        loaded = load_runs()
        print("Section 5.2's runs on the evaluation subset (registry: analysis/final_benchmark_main.py BIGPILOT_RUNS):")
        print_status(loaded)
        missing = loaded.anthropic_missing()
        print(f"\n{len(loaded.infos)} of {len(needed_keys())} runs ready" + (
            f"; ⛔ {len(missing)} Anthropic run(s) missing: --tables / --figure / --check-doc stop until they are "
            "registered (or --allow-missing for a draft)" if missing else ""))
        if not (args.tables or args.figure or args.check_doc):
            return 1 if missing or loaded.failing() else 0
    try:
        c = compute(allow_missing=args.allow_missing)
        all_tables = tables(c)
    except AnthropicRunsMissing as exc:
        print(f"⛔ {exc}", file=sys.stderr)
        return 3
    except (OverallError, EC.EffectError, RA.AppendixError, FS.FinalStatsError, ValueError, OSError, KeyError) as exc:
        print(f"⛔ {exc}", file=sys.stderr)
        return 2
    status = 0
    if args.tables:
        _print_tables(c, all_tables)
    if args.figure and args.figures_dir is None and FIGURES_DIR is None:
        print("⛔ --figure needs --figures-dir, or PAPER_DIR in .env (the paper's folder)", file=sys.stderr)
        return 2
    if args.figure:
        for path in draw_figures(c, args.figures_dir or FIGURES_DIR):
            print(f"wrote {path}")
        json_path = args.json_out or comparison_json(JSON_STEM)
        json_path.parent.mkdir(parents=True, exist_ok=True)
        json_path.write_text(json.dumps(figure_json(c), indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
        print(f"wrote {json_path}")
    if args.check_doc:
        problems = check_doc(args.check_doc, rendered(all_tables))
        if problems:
            print(f"⛔ {args.check_doc}: {len(problems)} difference(s)")
            print("\n".join(f"  {p}" for p in problems))
            status = 1
        else:
            print(f"✓ {args.check_doc}: every table as computed now ({len(rendered(all_tables))}), every decimal and "
                  "percentage in them")
    return status


if __name__ == "__main__":
    sys.exit(main())
