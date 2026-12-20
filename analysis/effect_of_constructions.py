"""Section 5.1, "Effect of the Constructions": every number of its context file
(``Effect of the Constructions.md``), its two figures and its JSON, from runs already on disk.

What it compares, on the evaluation subset (the big pilot, ``items/items_final_bigpilot_*``, 479 + 491 statements):

* **H5**: each of the six constructions minus the same model's plain detector, for Claude Sonnet 5.5 and GPT-6 Luna
  (12 comparisons), written construction minus plain (a positive sign is the predicted one). Tested on one cell:
  two-label balanced accuracy on the complete version, both halves together (``TESTED``). Accuracy on the complete
  version is computed beside it ("only if accuracy is reported"), three-class balanced accuracy on the three-class
  version for the record; neither gets an H5 verdict.
* **(b)**: + RefChecker + Statement Context minus + RefChecker; **(c)**: each of our four constructions minus each
  RefChecker variant. Exploratory, no expectation: intervals, no verdict.
* For the text only: the critic's own effect (its verdicts against the + Rationale run it reviewed: the same counts
  ``python -m analysis.critic_vs_first_pass --bigpilot`` reports, from the same functions), and how often a + Briefs
  run's writers opted out ("NO SCAFFOLDING NEEDED", ``analysis.brief_optout_counts``'s rule).

How (no second implementation of anything):

* **The runs** are the comparisons registry's (``analysis.final_benchmark_main.BIGPILOT_RUNS``), loaded by its own
  loader (``final_benchmark_main._load``: the condition each configuration needs, cut runs, declared re-asks of
  refusals, mixed routes only where registered). Every run is checked first (``inventory``): its model, its statement
  set, a row for every statement (``src.final_benchmark.check_run``, with the run's own cache where it is on this
  machine; a summary-graph run by its runner's own cache check), the claim fix's claim context, the critic's first
  pass, the effort and route. A configuration with no registered run is "not run yet" and stops the computation
  unless ``--allow-missing``.
* **Every interval** is ``analysis.final_benchmark_stats.paired_delta``'s (the post-stratified cluster bootstrap,
  10,000 redraws, seed 20260731), and every pooled one is checked against the comparisons list's own value
  (``final_benchmark_main.evaluate``): one number, two routes to it, required equal.
* **The run-to-run SDs** are the SD document's (``standard-deviation-3-runs-og-pilot.md``), mapped
  by ``analysis.run_to_run_sd_appendix.PAPER_ROWS`` and recomputed by it (two-label scores; three-class balanced
  accuracy from the same module's runs), each row checked against the document character for character. The SD of a
  difference is ``run_to_run_sd_appendix.combined_sd`` of the two configurations' pooled SDs.
* **Section 4.4's rule and the categories** (``apply_rule``): supported when the difference has the predicted sign,
  its interval excludes zero and it is larger than its SD; otherwise SLIGHTLY BETTER, NOT CONCLUSIVE (positive),
  CLEARLY WORSE (negative, interval excludes zero, larger than its SD) or NO CLEAR DIFFERENCE.

Reads committed predictions, manifests, item files, the summary-graph and brief records and the SD document; makes no
call. Writes only what is asked: the figures and the JSON with ``--figure``.

    python -m analysis.effect_of_constructions --runs                 # Step 1: the 14 runs and their checks only
    python -m analysis.effect_of_constructions --tables               # every table of the context file
    python -m analysis.effect_of_constructions --figure               # both figures (PNG 300 dpi + SVG) and the JSON
    python -m analysis.effect_of_constructions --check-doc "<path to Effect of the Constructions.md>"
    ... --allow-missing [--out-dir DIR --json-out PATH]               # a preview while runs are still missing

``--check-doc`` recomputes every table, requires each one verbatim in the file and every table in the file to be one of
them, and every decimal and percentage written in the file to appear in them; exit 1 on any difference. A figure or
JSON with a run missing is never written into the paper's folder or ``results/comparisons/``.
"""

from __future__ import annotations

import argparse
import json
import math
import sys
from collections import Counter
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any, Collection, Final, Mapping, Sequence

from analysis import final_benchmark_main as FM
from analysis import final_benchmark_stats as FS
from analysis import forest_figure as FF
from analysis import run_to_run_sd_appendix as RA
from analysis.paper_dir import paper_dir, paper_path
from src import final_benchmark as FB
from src.paths import comparison_json, final_md
from src.report import run_id_from_predictions
from src.score import BOOTSTRAP_RESAMPLES, SEED

__all__ = ["CONSTRUCTIONS", "MODELS", "SCORES", "TESTED", "RuleResult", "apply_rule", "bounding", "compute",
           "figure_panels", "positive_for_both", "sign_disagreements", "tables"]

STEM: Final[str] = "effect_of_constructions"
DOC: Final[Path] = final_md("Effect of the Constructions")
#: The paper's working folder (``PAPER_DIR`` in ``.env``; None when it is not set), its figures folder, and the copy
#: of this section's context file that must stay byte-identical to the repository's.
PAPER: Final[Path | None] = paper_dir()
PAPER_FIGURES: Final[Path | None] = paper_path("drafts", "figures")
CONTEXT_COPY: Final[Path | None] = paper_path("Context", "Effect of the Constructions.md")
FIGURE_MAIN: Final[str] = "fig_effect_of_constructions"
FIGURE_WITH_ACCURACY: Final[str] = "fig_effect_of_constructions_with_accuracy"
MANIFESTS: Final[Path] = Path("manifest")
TEXT_FROM: Final[Path] = Path("data/final_matched_benchmark/final_matched_benchmark.jsonl")

MODELS: Final[tuple[str, ...]] = ("sonnet55", "luna")
MODEL_NAME: Final[dict[str, str]] = {"sonnet55": "Sonnet 5.5", "luna": "GPT-6 Luna"}
MODEL_FULL: Final[dict[str, str]] = {"sonnet55": "Claude Sonnet 5.5", "luna": "GPT-6 Luna"}
#: the model keys (routes) a run of each model may come from
MODEL_KEYS: Final[dict[str, frozenset[str]]] = {
    "sonnet55": frozenset({"claude-sonnet-5-5-cc", "claude-sonnet-5-5-api"}), "luna": frozenset({"gpt-6-luna"})}
#: the paper's names (code key -> name), the SD appendix's list
PAPER_NAME: Final[dict[str, str]] = dict(RA.CONFIGURATIONS)
#: the six constructions, in the figure's order
CONSTRUCTIONS: Final[tuple[str, ...]] = ("rationale", "critic", "wrapper", "wrapper_claim_fix", "briefs",
                                         "summary_graph_doc")
CONFIGS: Final[tuple[str, ...]] = ("plain", *CONSTRUCTIONS)
#: the route names the paper uses, by the route ``src.final_benchmark.ROUTE_NAMES`` names
ROUTE_WORDS: Final[dict[str, str]] = {"Claude Code CLI": "Claude Code command-line tool",
                                      "Anthropic API": "Anthropic API", "OpenAI API": "OpenAI API"}
_SD_MODEL: Final[dict[str, str]] = {"Claude Sonnet 5.5": "sonnet55", "GPT-6 Luna": "luna", "Claude Opus 5.5": "opus55"}

assert set(CONSTRUCTIONS) == {k for k, _ in FM.CONFIGURATIONS["sonnet55"]} - {"plain"}
assert all({k for k, _ in FM.CONFIGURATIONS[m]} == set(CONFIGS) for m in MODELS)
assert set(FM.OURS) | set(FM.REFCHECKERS) == set(CONSTRUCTIONS)


@dataclass(frozen=True)
class Score:
    key: str
    version: str
    grading: str
    metric: str
    words: str
    sd_key: str
    unit: str          # "ba" (0-1, three decimals) or "pp" (percentage points)


SCORES: Final[dict[str, Score]] = {
    "two_label_ba": Score("two_label_ba", "complete", "two_class", "balanced_accuracy",
                          "two-label balanced accuracy", "BA_2", "ba"),
    "accuracy": Score("accuracy", "complete", "two_class", "accuracy", "accuracy", "ACC2", "pp"),
    "three_class_ba": Score("three_class_ba", "three_class", "headline", "balanced_accuracy",
                            "three-class balanced accuracy", "BA_3", "ba"),
}
#: the one cell H5 is tested on: two-label balanced accuracy, complete version, both halves
TESTED: Final[str] = "two_label_ba"
GROUPS: Final[tuple[str, ...]] = ("pooled", "scientific", "general")
HALVES: Final[tuple[str, ...]] = ("scientific", "general")
#: the sign check: per version, the score H5 is read on and the two read beside it
SIGN_CHECK: Final[dict[str, tuple[str, str, tuple[str, ...]]]] = {
    "complete": ("two_class", "balanced_accuracy", ("macro_f1", "accuracy")),
    "three_class": ("headline", "balanced_accuracy", ("macro_f1", "accuracy")),
}
SUPPORTED: Final[str] = "SUPPORTED"
SLIGHTLY: Final[str] = "SLIGHTLY BETTER, NOT CONCLUSIVE"
WORSE: Final[str] = "CLEARLY WORSE"
NO_CLEAR: Final[str] = "NO CLEAR DIFFERENCE"
NOT_RUN: Final[str] = "not run yet"
NO_SD_TEXT: Final[str] = "no SD: the third condition cannot be checked"
#: what stands where a check needs caches or logs from a run made on another machine, not here yet
PENDING: Final[str] = "[PENDING: caches/logs not on this machine]"
#: Section 4.4: a half with more than this share of statements unanswered is void
VOID_SHARE: Final[float] = 0.05
MINUS: Final[str] = "−"
DASH: Final[str] = "—"


class EffectError(RuntimeError):
    """A run, a check or a cross-check failed: stop and ask before writing anything."""


# ---------------------------------------------------------------------------------------
# Section 4.4's rule and the categories
# ---------------------------------------------------------------------------------------
@dataclass(frozen=True)
class RuleResult:
    category: str
    #: Section 4.4's verdict; None when the comparison has no number
    supported: bool | None
    #: the conditions that fail, of "sign", "interval", "SD"
    fails: tuple[str, ...] = ()
    #: False when either score has no three-run SD (the third condition is then not checked)
    sd_checked: bool = True
    #: for a positive difference whose interval covers zero: how far its lower end lies below zero
    below_zero: float | None = None
    #: |difference| / SD of the difference
    ratio: float | None = None


def _finite(*xs: Any) -> bool:
    return all(x is not None and isinstance(x, (int, float)) and math.isfinite(x) for x in xs)


def apply_rule(delta: float | None, lo: float | None, hi: float | None, sd_diff: float | None) -> RuleResult:
    """Section 4.4's rule on one difference (construction minus plain: positive = the predicted sign), and its
    category. ``sd_diff`` None = a score without a three-run SD (the third condition cannot be checked)."""
    if not _finite(delta, lo, hi):
        return RuleResult(NOT_RUN, None, sd_checked=sd_diff is not None)
    sign_ok = delta > 0
    interval_ok = lo > 0 or hi < 0
    sd_ok = None if sd_diff is None else abs(delta) > sd_diff
    fails = tuple(name for name, ok in (("sign", sign_ok), ("interval", interval_ok), ("SD", sd_ok)) if ok is False)
    supported = sign_ok and interval_ok and sd_ok is not False
    ratio = abs(delta) / sd_diff if sd_diff else None
    if supported:
        category = SUPPORTED
    elif delta > 0:
        category = SLIGHTLY
    elif delta < 0 and interval_ok and sd_ok is not False:
        category = WORSE
    else:
        category = NO_CLEAR
    below = -lo if category == SLIGHTLY and lo <= 0 else None
    return RuleResult(category, supported, fails, sd_diff is not None, below, ratio)


def keeps_from_counting(rule: RuleResult) -> str:
    """For SLIGHTLY BETTER, NOT CONCLUSIVE: which condition fails (the interval, the SD, or both)."""
    parts = [f for f in rule.fails if f in ("interval", "SD")]
    return " and ".join(parts) if parts else DASH


def positive_for_both(deltas: Mapping[str, Mapping[str, float | None]]) -> tuple[list[str], list[str], list[str]]:
    """(positive for both models, not, not run yet) from {construction: {model: difference}}, constructions in the
    figure's order."""
    yes, no, missing = [], [], []
    for c in CONSTRUCTIONS:
        values = [deltas.get(c, {}).get(m) for m in MODELS]
        if not all(_finite(v) for v in values):
            missing.append(c)
        elif all(v > 0 for v in values):          # type: ignore[operator]
            yes.append(c)
        else:
            no.append(c)
    return yes, no, missing


def bounding(cells: Sequence[tuple[str, float, float, float, str]]) -> dict[str, Any] | None:
    """Among ``(label, delta, lo, hi, category)`` cells: the largest difference in absolute value and the interval end
    farthest from zero (which end, which comparison). None when there are none."""
    cells = [c for c in cells if _finite(c[1], c[2], c[3])]
    if not cells:
        return None
    big = max(cells, key=lambda c: abs(c[1]))
    ends = [(c, "lower", c[2]) for c in cells] + [(c, "upper", c[3]) for c in cells]
    far = max(ends, key=lambda e: abs(e[2]))
    return {"n": len(cells), "largest": {"label": big[0], "delta": big[1]},
            "farthest_end": {"label": far[0][0], "end": far[1], "value": far[2]}}


def sign_disagreements(rows: Sequence[tuple[str, Mapping[str, float]]], reference: str
                       ) -> list[tuple[str, dict[str, float]]]:
    """The rows (label, {metric: difference}) where any metric's difference points the other way from the
    reference metric's (a zero counts as its own sign)."""
    def sign(x: float) -> int:
        return (x > 0) - (x < 0)

    out = []
    for label, values in rows:
        if not all(_finite(v) for v in values.values()):
            continue
        ref = sign(values[reference])
        if any(sign(v) != ref for k, v in values.items() if k != reference):
            out.append((label, dict(values)))
    return out


# ---------------------------------------------------------------------------------------
# the runs (Step 1)
# ---------------------------------------------------------------------------------------
@dataclass
class RunCheck:
    key: str
    model: str
    config: str
    registered: bool
    run_ids: tuple[str, ...] = ()
    reask: tuple[str, ...] = ()
    cut: bool = False
    files: tuple[str, ...] = ()
    items: tuple[str, ...] = ()
    conditions: tuple[str, ...] = ()
    judge_prompt: str | None = None
    effort: str | None = None
    other_calls: str = ""
    route: str = ""
    route_words: tuple[str, ...] = ()
    answered: dict[str, int] = field(default_factory=dict)
    missing: dict[str, int] = field(default_factory=dict)
    checks: list[tuple[str, str]] = field(default_factory=list)
    problems: list[str] = field(default_factory=list)
    brief_store: str | None = None
    brief_writers: dict[str, dict[str, int]] = field(default_factory=dict)
    notes: list[str] = field(default_factory=list)

    @property
    def name(self) -> str:
        return f"{MODEL_NAME[self.model]} {PAPER_NAME[self.config]}"


def _paths(spec: Mapping[str, Any]) -> list[Path]:
    folder = Path(spec.get("predictions_dir", "results/predictions"))
    return [folder / f"predictions_{rid}.jsonl" for rid in spec["run_ids"]]


def _manifest(rid: str, manifest_dir: Path = MANIFESTS) -> dict[str, Any] | None:
    path = manifest_dir / f"{rid}.json"
    return json.loads(path.read_text(encoding="utf-8")) if path.exists() else None


def _rows(path: Path) -> list[dict[str, Any]]:
    return [json.loads(line) for line in Path(path).read_text(encoding="utf-8").splitlines() if line.strip()]


_BRIEF_KIND_WORDS: Final[dict[str, str]] = {"evidence": "evidence briefs", "claim": "claim notes"}


def _writer_route(model_key: str) -> str:
    """The route a model key ran on, in the paper's words (a brief writer's ``model_key``)."""
    from src.models import MODELS as REGISTRY

    spec = REGISTRY.get(model_key)
    name = FB.ROUTE_NAMES.get(spec.provider_api, spec.provider_api) if spec else model_key
    return ROUTE_WORDS.get(name, name)


#: what ``src.run --skip-item`` writes into a row it records without a call
_SKIP_ITEM_MARK: Final[str] = "without a call (--skip-item)"
_LABELS: Final[frozenset[str]] = frozenset({"supported", "contradicted", "not_mentioned"})


def _first_pass_without_verdict(spec: Mapping[str, Any]) -> set[str]:
    """A critic run's statements whose first pass (named in its manifests) has no verdict."""
    out: set[str] = set()
    for path in _paths(spec):
        fp = ((_manifest(run_id_from_predictions(path)) or {}).get("first_pass") or {}).get("first_pass_run_id")
        fp_path = Path("results/predictions") / f"predictions_{fp}.jsonl"
        if fp and fp_path.exists():
            out |= {r["item_id"] for r in _rows(fp_path) if r.get("pred_3class") not in _LABELS}
    return out


def _route_words(run: FS.Run) -> tuple[str, ...]:
    from src.models import MODELS as REGISTRY

    out = []
    for key in sorted({k for counts in run.routes.values() for k in counts}):
        spec = REGISTRY.get(key)
        name = FB.ROUTE_NAMES.get(spec.provider_api, spec.provider_api) if spec else key
        out.append(ROUTE_WORDS.get(name, name))
    return tuple(dict.fromkeys(out))


def _check_run(rc: RunCheck, spec: Mapping[str, Any], run: FS.Run) -> None:
    """``src.final_benchmark.check_run`` where it can run here; what it could not check, said."""
    paths = _paths(spec)
    if spec.get("no_manifest"):
        record = spec.get("record")
        if not record or not Path(record).exists():
            rc.checks.append(("cache check", "not made: the summary-graph run's record is not on this machine"))
            return
        rec = json.loads(Path(record).read_text(encoding="utf-8"))
        cc = rec.get("cache_check", {})
        ok = (cc.get("entries") == cc.get("expected") and not cc.get("missing") and not cc.get("extra")
              and not cc.get("duplicate_keys"))
        rc.checks.append(("cache check (the runner's record)",
                          f"{cc.get('entries')} entries for {cc.get('expected')} expected, missing "
                          f"{cc.get('missing')}, extra {cc.get('extra')}" + ("" if ok else ": NOT one to one")))
        if not ok:
            rc.problems.append("its summary-graph cache check is not one to one")
        return
    cache = spec.get("cache_dir")
    fresh = [p for p in paths if FB.statement_set_of((_manifest(run_id_from_predictions(p)) or {})
                                                      .get("items_path")) == "bigpilot"]
    from src.paths import resolve_cache_dir

    cache_here = bool(cache) and resolve_cache_dir(str(cache)).is_dir()
    if fresh and not cache_here:
        # the runs whose caches are not here were made on another machine: the check waits for them
        rc.checks.append(("check_run", f"rows checked (one per statement, none outside); cache check: {PENDING} ("
                          + ("no one cache holds both parts" if not cache else f"{cache} is not on this machine")
                          + ")"))
        return
    try:
        problems, lines = FB.check_run(paths, cache if cache_here else None, MANIFESTS,
                                       cut_to="bigpilot" if spec.get("cut") else None)
    except FB.FinalBenchmarkError as exc:
        rc.problems.append(f"check_run refused it: {exc}")
        return
    rc.checks.append(("check_run", "; ".join(lines)))
    rc.problems += [f"check_run: {p}" for p in problems]


def check_run_entry(model: str, config: str, registry: Mapping[str, Any]) -> tuple[RunCheck, FS.Run | None]:
    """One configuration's run, loaded the comparisons list's way, and every check of Step 1."""
    key = f"{model}:{config}"
    rc = RunCheck(key, model, config, key in registry)
    if not rc.registered:
        return rc, None
    spec = registry[key]
    rc.run_ids, rc.reask, rc.cut = tuple(spec["run_ids"]), tuple(spec.get("reask", ())), bool(spec.get("cut"))
    paths = _paths(spec)
    rc.files = tuple(str(p) for p in paths)
    missing_files = [p for p in paths if not p.exists()]
    if missing_files:
        rc.problems.append(f"predictions file(s) not on disk: {[str(p) for p in missing_files]}")
        return rc, None
    try:
        run = FM._load(key, dict(registry), "bigpilot")
    except (FS.FinalStatsError, ValueError) as exc:      # src.reask.ReaskError is a ValueError
        rc.problems.append(f"the comparisons list's loader refused it: {exc}")
        return rc, None
    assert run is not None
    rc.route, rc.route_words = FS.route_text(run), _route_words(run)
    keys = {k for counts in run.routes.values() for k in counts}
    if not keys <= MODEL_KEYS[model]:
        rc.problems.append(f"answers from {sorted(keys)}, not {MODEL_FULL[model]} ({sorted(MODEL_KEYS[model])})")
    rc.checks.append(("model", ", ".join(sorted(keys))))
    if run.statement_set != "bigpilot":
        rc.problems.append(f"scored on the {FS.SET_TITLES[run.statement_set]}, not the big pilot")
    problem = FS.require_complete(run)
    if problem:
        rc.problems.append(problem)
    arm_of = {r["item_id"]: arm for arm in FB.ARMS for r in FB.set_items("bigpilot")[arm]}
    for half in HALVES:
        ids = [i for i, a in arm_of.items() if a == half]
        rc.answered[half] = sum(1 for i in ids if run.verdicts.get(i) is not None)
        rc.missing[half] = len(ids) - rc.answered[half]
    rows = [r for p in paths for r in _rows(p)]
    rc.conditions = tuple(sorted({str(r.get("prompt_condition")) for r in rows if r.get("prompt_condition")}))
    prompts = {r.get("judge_prompt") for r in rows if "judge_prompt" in r}
    rc.judge_prompt = next(iter(prompts)) if len(prompts) == 1 else (str(sorted(map(str, prompts))) if prompts else None)
    row_effort = {str(r.get("sub_condition")) for r in rows if r.get("sub_condition")}
    manifests = {rid: _manifest(rid) for rid in rc.run_ids}
    if spec.get("no_manifest"):
        record = spec.get("record")
        rec = json.loads(Path(record).read_text(encoding="utf-8")) if record and Path(record).exists() else {}
        judge = (rec.get("judges") or {}).get("judge_graph_doc") or {}
        rc.effort = judge.get("arm")
        gen = (rec.get("generation") or {}).get("arm")
        rc.other_calls = f"graph written at {gen}" if gen else "graph effort not documented in the repository"
        rc.items = tuple(sorted({str(h.get("items")) for h in (rec.get("halves") or {}).values()
                                 if isinstance(h, dict)})) or ("not documented in the repository",)
        if "judge_graph_doc" not in (rec.get("judges_reported") or []):
            rc.problems.append("its record does not report the graph + document judge")
        if judge.get("judge_prompt") != "lenient":
            rc.problems.append(f"its graph + document judge prompt is {judge.get('judge_prompt')!r}, not the lenient "
                               "one")
    else:
        if any(m is None for m in manifests.values()):
            rc.problems.append(f"no manifest for {[r for r, m in manifests.items() if m is None]}")
            return rc, run
        efforts = {m.get("sub_condition") for m in manifests.values()}
        rc.effort = next(iter(efforts)) if len(efforts) == 1 else None
        if len(efforts) != 1:
            rc.problems.append(f"its files ran at different efforts {sorted(map(str, efforts))}")
        rc.items = tuple(sorted({str(m.get("items_path")).replace("\\", "/") for m in manifests.values()}))
        if config in ("wrapper", "wrapper_claim_fix"):
            ctx = {bool(m.get("claim_context")) for m in manifests.values()}
            want = config == "wrapper_claim_fix"
            if ctx != {want}:
                rc.problems.append(f"claim context {sorted(ctx)} in its manifests, but {PAPER_NAME[config]} needs "
                                   f"{want}")
            rc.checks.append(("claim context (manifests)", str(want)))
            rc.other_calls = "extraction and checks at the same effort; RefChecker's own prompts"
        if config == "critic":
            first = registry.get(f"{model}:rationale")
            fp = {(m.get("first_pass") or {}).get("first_pass_run_id") for m in manifests.values()}
            if first is None:
                rc.problems.append("its + Rationale run is not registered, so its first pass cannot be checked")
            elif fp != set(first["run_ids"]):
                rc.problems.append(f"its first pass is {sorted(map(str, fp))}, not the registered + Rationale run "
                                   f"{list(first['run_ids'])}")
            else:
                rc.checks.append(("first pass", "the registered + Rationale run (both halves)"))
            rc.other_calls = "first pass: the + Rationale run"
        if config == "briefs":
            stores = {(m.get("briefs") or {}).get("store_path") for m in manifests.values()}
            rc.brief_store = next(iter(stores)).replace("\\", "/") if len(stores) == 1 and None not in stores else None
            for m in manifests.values():
                for kind, by in ((m.get("briefs") or {}).get("writers_by_kind") or {}).items():
                    for writer, n in by.items():
                        rc.brief_writers.setdefault(kind, {})
                        rc.brief_writers[kind][writer] = rc.brief_writers[kind].get(writer, 0) + n
            writers = {w for by in rc.brief_writers.values() for w in by}
            rc.other_calls = ("briefs written beforehand: " + "; ".join(
                f"{_BRIEF_KIND_WORDS.get(kind, kind)} " + ", ".join(f"{n:,} on the {_writer_route(w)}"
                                                                 for w, n in sorted(by.items()))
                for kind, by in sorted(rc.brief_writers.items(), key=lambda kv: kv[0] != "evidence"))
                if writers else "brief writers not documented in the repository")
            if len({_writer_route(w) for w in writers}) > 1:
                by_route = Counter()
                for by in rc.brief_writers.values():
                    for w, n in by.items():
                        by_route[_writer_route(w)] += n
                total = sum(by_route.values())
                rc.notes.append("its briefs mix routes at the brief stage: " + ", ".join(
                    f"{n:,} of {total:,} written on the {route}" for route, n in sorted(by_route.items()))
                    + "; those not on its verdict call's route were seeded from another store")
    if rc.effort and row_effort and row_effort != {rc.effort}:
        rc.problems.append(f"its rows say effort {sorted(row_effort)}, its record {rc.effort}")
    if len(rc.route_words) > 1:
        rc.notes.append("its answers come from more than one route: " + rc.route)
    _check_run(rc, spec, run)
    return rc, run


def candidates(registry: Mapping[str, Any], manifest_dir: Path = MANIFESTS) -> list[tuple[str, str, str]]:
    """Runs on the big pilot that look like one of the 14 configurations but are not registered: (configuration,
    run id, why it is a candidate). A probe, a rerun or the other route's run: never picked here."""
    registered = {rid for spec in registry.values() for rid in (*spec["run_ids"], *spec.get("reask", ()))}
    of_condition = {"AN": "plain", "ARN": "rationale", "ACN": "critic", "BRN": "briefs"}
    out = []
    for path in sorted(Path(manifest_dir).glob("*.json")):
        m = json.loads(path.read_text(encoding="utf-8"))
        if FB.statement_set_of(m.get("items_path")) != "bigpilot":
            continue
        model = next((k for k, keys in MODEL_KEYS.items() if m.get("model_key") in keys), None)
        cond = m.get("prompt_condition")
        config = (("wrapper_claim_fix" if m.get("claim_context") else "wrapper") if cond == "RC"
                  else of_condition.get(cond))
        if model and config and m.get("run_id") not in registered and path.stem not in registered:
            out.append((f"{model}:{config}", path.stem, f"{m.get('model_key')}, condition {cond}, "
                        f"{m.get('sub_condition')}, {m.get('n_items')} statement(s)"))
    for path in sorted(Path("results/summary_graph").glob("*final_bigpilot*_run.json")):
        rec = json.loads(path.read_text(encoding="utf-8"))
        model = next((k for k, keys in MODEL_KEYS.items() if str(rec.get("model", "")).split(" ")[0] in keys), None)
        for half in (rec.get("halves") or {}).values():
            rid = ((half or {}).get("run_ids") or {}).get("SGD") if isinstance(half, dict) else None
            if model and rid and rid not in registered:
                out.append((f"{model}:summary_graph_doc", rid, f"summary-graph record {path.name}"))
    return out


# ---------------------------------------------------------------------------------------
# the run-to-run SDs (the SD document's, recomputed and checked)
# ---------------------------------------------------------------------------------------
@dataclass(frozen=True)
class SdSource:
    model: str
    config: str
    entry: str | None
    pilot: str
    prompt: str
    runs: tuple[tuple[str, str], ...]
    #: score key -> group -> SD (None = no three-run SD)
    sd: Mapping[str, Mapping[str, float | None]]


def _doc_cells(text: str, part: int, entry: str, row_name: str) -> dict[str, list[str]]:
    """The SD document's cells (run 1, run 2, run 3, mean, SD) of one entry's score, by half
    (``run_to_run_sd_appendix.doc_rows`` for a score that module does not carry)."""
    lines = text.splitlines()
    start = next((i for i, line in enumerate(lines) if line.startswith(f"## Part {part} ")), None)
    if start is None:
        raise EffectError(f"the SD document has no Part {part}")
    out: dict[str, list[str]] = {}
    inside, current = False, ""
    for line in lines[start + 1:]:
        if line.startswith("## "):
            break
        if line.startswith("#### "):
            inside = line[5:].strip() == entry
            continue
        if inside and line.startswith("|"):
            cells = [c.strip() for c in line.strip().strip("|").split("|")]
            if len(cells) < 7 or (cells[0] and set(cells[0]) <= {"-"}):
                continue
            current = cells[0] or current
            if current == row_name:
                out[cells[1]] = cells[2:7]
    return out


def run_to_run_sds(sd_doc: Path = RA.SD_DOC) -> dict[tuple[str, str], SdSource]:
    """Each configuration's three-run SDs, for the three scores and three groups, from the SD document's entries
    (``run_to_run_sd_appendix.PAPER_ROWS``); every row recomputed and required equal to the document's."""
    appendix = RA.compute(sd_doc)            # the two-label scores, already checked against the document
    S = RA._load_sd_module()
    mres = S.mirror_results([row.entry for row, entry in appendix.entries.items()
                             if row.part == 2 and entry is not None])[0]
    fin = S.final_results()["res"]
    # the rendered SD document, compared row by row where it is present
    text = Path(sd_doc).read_text(encoding="utf-8") if Path(sd_doc).is_file() else None
    name3 = S.SCORE_NAME[SCORES["three_class_ba"].sd_key]
    out: dict[tuple[str, str], SdSource] = {}
    problems = []
    for row, entry in appendix.entries.items():
        model = _SD_MODEL[row.model]
        sd: dict[str, dict[str, float | None]] = {}
        runs: tuple[tuple[str, str], ...] = ()
        if entry is not None:
            runs = RA.run_ids(entry)
            for score in ("two_label_ba", "accuracy"):
                vals = appendix.values[row][SCORES[score].sd_key]
                sd[score] = {g: RA.sd(vals[g]) for g in GROUPS}
            res = (mres if row.part == 2 else fin)[row.entry][SCORES["three_class_ba"].sd_key]
            sd["three_class_ba"] = {g: RA.sd(res[g]) for g in GROUPS}
            found = _doc_cells(text, row.part, row.entry, name3) if text is not None else None
            for g in GROUPS if found is not None else ():
                want = [f"{x:.4f}" for x in res[g]] + [f"{sum(res[g]) / 3:.4f}", f"{RA.sd(res[g]):.4f}"]
                if found.get(RA.DOC_GROUP_NAME[g]) != want:
                    problems.append(f"{row.label}, three-class balanced accuracy, {g}: SD document "
                                    f"{found.get(RA.DOC_GROUP_NAME[g])}, recomputed {want}")
        else:
            sd = {s: {g: None for g in GROUPS} for s in SCORES}
        out[model, row.key] = SdSource(model, row.key, row.entry if entry is not None else None,
                                       f"{RA.PART_PILOT[row.part]} (Part {row.part})",
                                       RA.prompt_version(entry) if entry is not None else DASH, runs, sd)
    if problems:
        raise EffectError("the recomputed SDs differ from the SD document:\n  " + "\n  ".join(problems))
    return out


def sd_of_difference(sds: Mapping[tuple[str, str], SdSource], model: str, a: str, b: str, score: str,
                     group: str = "pooled") -> float | None:
    """Section 4.4's SD of a difference (both configurations' SDs for the same score and group), or None."""
    xa = sds.get((model, a))
    xb = sds.get((model, b))
    va = xa.sd[score][group] if xa else None
    vb = xb.sd[score][group] if xb else None
    return None if va is None or vb is None else RA.combined_sd(va, vb)


# ---------------------------------------------------------------------------------------
# statements without a verdict, the critic, the briefs
# ---------------------------------------------------------------------------------------
def failure_reasons(key: str, spec: Mapping[str, Any], run: FS.Run, *,
                    only: Collection[str] | None = None) -> dict[str, dict[str, int]]:
    """Per half, the reasons of the statements the run has no verdict for (``failure_kind``, else ``parse_status``;
    "no row" for a statement without one), after the declared re-ask (``src.reask``, as ``load_run`` applies it).
    ``only``: count these statements alone (e.g. the three-class version's ids); None: all of the big pilot."""
    from src.reask import load_reask

    arm_of = {r["item_id"]: arm for arm in FB.ARMS for r in FB.set_items("bigpilot")[arm]
              if only is None or r["item_id"] in only}
    rows: dict[str, dict[str, Any]] = {}
    for path in _paths(spec):
        for r in _rows(path):
            if r["item_id"] in arm_of:
                rows[r["item_id"]] = r
    if spec.get("reask"):
        folder = Path(spec.get("predictions_dir", "results/predictions"))
        for one in load_reask([folder / f"predictions_{rid}.jsonl" for rid in spec["reask"]],
                              statuses={i: r.get("parse_status") for i, r in rows.items()},
                              filled_run_ids=list(spec["run_ids"]), manifest_dir=MANIFESTS):
            rows.update(one.replaces)
    out: dict[str, Counter] = {half: Counter() for half in HALVES}
    no_first_pass = _first_pass_without_verdict(spec) if key.endswith(":critic") else set()
    for item_id, arm in arm_of.items():
        if run.verdicts.get(item_id) is not None:
            continue
        r = rows.get(item_id)
        reason = "no row" if r is None else str(r.get("failure_kind") or r.get("parse_status") or "unknown")
        if r is not None and _SKIP_ITEM_MARK in str(r.get("parse_detail") or r.get("client_error") or ""):
            # a --skip-item row is recorded as a time-limit skip; a critic's is the first pass's gap
            reason = ("no first-pass verdict, skipped without a call" if item_id in no_first_pass
                      else "skipped without a call")
        out[arm][reason] += 1
    n = sum(sum(c.values()) for c in out.values())
    if n != sum(1 for i in arm_of if run.verdicts.get(i) is None):
        raise EffectError(f"{key}: the reasons do not account for every statement without a verdict")
    return {half: dict(sorted(c.items())) for half, c in out.items()}


def critic_effect(first: FS.Run, critic: FS.Run, *, resamples: int, seed: int) -> dict[str, Any]:
    """The critic against the + Rationale run it reviewed, both halves together: verdicts changed (any of the three
    labels; supported vs. not), and fixed / broke on the complete version's two labels and on the three-class
    version's three classes (``final_benchmark_stats.agreement`` and ``paired_delta``'s *only one right*, as
    ``analysis.critic_vs_first_pass --bigpilot`` reports them)."""
    ag = FS.agreement(first, critic, version="complete")
    two = FS.paired_delta(first, critic, version="complete", grading="two_class", resamples=resamples, seed=seed)
    three = FS.paired_delta(first, critic, version="three_class", grading="headline", resamples=resamples, seed=seed)
    return {"n": ag["n"], "changed_label": ag["changed_label"], "changed_supported_vs_not": ag["changed_supported_vs_not"],
            "fixed_two_label": two["only_b_right"], "broke_two_label": two["only_a_right"], "n_three_class": three["n"],
            "fixed_three_class": three["only_b_right"], "broke_three_class": three["only_a_right"]}


def brief_optouts(rc: RunCheck, spec: Mapping[str, Any], text_from: Path = TEXT_FROM) -> dict[str, Any]:
    """Per half, the statements whose evidence brief and whose claim note was an opt-out (``analysis.brief_optout_
    counts``'s ``build``, the judge's rule), from the run's own store; every judge row checked against the count."""
    from analysis import brief_optout_counts as BO
    from src.briefs import BriefStore

    store = rc.brief_store
    if not store:
        return {"store": None, "present": False, "why": "its manifests name no single brief store"}
    if not Path(store).is_file():
        return {"store": store, "present": False, "why": "the store is not on this machine (it is kept "
                "privately)"}
    items = [r for arm in FB.ARMS for r in FB.set_items("bigpilot")[arm]]
    hydrated = FB.texts_from_file(text_from, items)
    rows = [r for p in _paths(spec) for r in _rows(p)]
    prompt_sha = BO.prompt_sha_from_predictions(rows)
    statements, _ = BO.build(hydrated, BriefStore(Path(store)).load(), prompt_sha=prompt_sha)
    checked = BO.check_predictions(rows, statements, prompt_sha=prompt_sha)
    if checked["n_mismatched"] or checked["n_not_in_items"] or checked["n_statements_without_row"]:
        raise EffectError(f"{rc.key}: its judge's rows do not match its brief store {store} ({checked})")
    out: dict[str, Any] = {"store": store, "present": True}
    for half in HALVES:
        mine = [s for s in statements if s.half == half]
        out[half] = {"n": len(mine),
                     "evidence_opt_out": sum(1 for s in mine if s.evidence.outcome == BO.OPT_OUT),
                     "claim_opt_out": sum(1 for s in mine if s.claim.outcome == BO.OPT_OUT),
                     "both_opt_out": sum(1 for s in mine if s.evidence.outcome == s.claim.outcome == BO.OPT_OUT),
                     "evidence_outcomes": dict(Counter(s.evidence.outcome for s in mine)),
                     "claim_outcomes": dict(Counter(s.claim.outcome for s in mine))}
    return out


# ---------------------------------------------------------------------------------------
# the computation
# ---------------------------------------------------------------------------------------
@dataclass
class Result:
    runs: dict[str, RunCheck]
    sds: dict[tuple[str, str], SdSource]
    #: (model, construction, score, group) -> paired_delta(plain, construction)
    h5: dict[tuple[str, str, str, str], dict[str, Any]]
    #: (model, construction, score) -> the rule on the pooled cell
    rules: dict[tuple[str, str, str], RuleResult]
    sd_diff: dict[tuple[str, str, str], float | None]
    #: (model, b, a, score) -> paired_delta(a, b): (b) and (c), pooled
    bc: dict[tuple[str, str, str, str], dict[str, Any]]
    #: (version, model, construction) -> metric -> difference (pooled)
    sign: dict[tuple[str, str, str], dict[str, float]]
    critic: dict[str, dict[str, Any] | None]
    briefs: dict[str, dict[str, Any] | None]
    unanswered: dict[str, dict[str, dict[str, int]]]
    candidates: list[tuple[str, str, str]]
    list_check: list[str]
    resamples: int
    complete: bool

    def missing(self) -> list[str]:
        return [k for k, rc in self.runs.items() if not rc.registered]


def _nan_result() -> dict[str, Any]:
    nan = float("nan")
    return {"n": 0, "delta": nan, "lo": nan, "hi": nan, "p_bootstrap": nan, "only_a_right": 0, "only_b_right": 0,
            "missing": {"a": 0, "b": 0}, "point_a": nan, "point_b": nan, "status": NOT_RUN}


def _bc_pairs() -> list[tuple[str, str]]:
    """(b, a) pairs of the exploratory questions: (b) the claim fix minus RefChecker, (c) ours minus each RefChecker."""
    return [("wrapper_claim_fix", "wrapper")] + [(o, r) for o in FM.OURS for r in FM.REFCHECKERS]


def _list_id(model: str, b: str, a: str, score: str) -> str:
    sc = SCORES[score]
    suffix = {"two_label_ba": ":complete", "accuracy": ":complete:accuracy", "three_class_ba": ""}[score]
    if a == "plain":
        return f"exploratory:{model}:{b}{suffix}"
    return f"exploratory:{model}:{b}_vs_{a}:{sc.version if score == 'three_class_ba' else 'complete'}" + (
        ":accuracy" if score == "accuracy" else "")


def compute(*, allow_missing: bool = False, resamples: int = BOOTSTRAP_RESAMPLES, seed: int = SEED,
            registry: Mapping[str, Any] | None = None, with_briefs: bool = True) -> Result:
    """Every number of the context file, after every check; raises EffectError on any failed check, and (unless
    ``allow_missing``) on any of the 14 configurations without a registered run."""
    registry = dict(FM.BIGPILOT_RUNS if registry is None else registry)
    runs: dict[str, RunCheck] = {}
    loaded: dict[str, FS.Run | None] = {}
    for model in MODELS:
        for config in CONFIGS:
            rc, run = check_run_entry(model, config, registry)
            runs[rc.key], loaded[rc.key] = rc, run
    problems = [f"{rc.name}: {p}" for rc in runs.values() for p in rc.problems]
    if problems:
        raise EffectError("a run does not pass its checks (stop and ask):\n  " + "\n  ".join(problems))
    missing = [rc.name for rc in runs.values() if not rc.registered]
    if missing and not allow_missing:
        raise EffectError(f"{len(missing)} of the {len(runs)} configurations have no registered run (stop and ask): "
                          + "; ".join(missing))
    sds = run_to_run_sds()

    h5: dict[tuple[str, str, str, str], dict[str, Any]] = {}
    rules: dict[tuple[str, str, str], RuleResult] = {}
    sd_diff: dict[tuple[str, str, str], float | None] = {}
    for model in MODELS:
        plain = loaded[f"{model}:plain"]
        for c in CONSTRUCTIONS:
            other = loaded[f"{model}:{c}"]
            for score, sc in SCORES.items():
                for group in GROUPS:
                    h5[model, c, score, group] = (
                        FS.paired_delta(plain, other, version=sc.version, grading=sc.grading, group=group,
                                        metric=sc.metric, resamples=resamples, seed=seed)
                        if plain is not None and other is not None else _nan_result())
                sd_diff[model, c, score] = sd_of_difference(sds, model, "plain", c, score)
                d = h5[model, c, score, "pooled"]
                rules[model, c, score] = apply_rule(d["delta"], d["lo"], d["hi"], sd_diff[model, c, score])

    bc: dict[tuple[str, str, str, str], dict[str, Any]] = {}
    for model in MODELS:
        for b, a in _bc_pairs():
            ra, rb = loaded[f"{model}:{a}"], loaded[f"{model}:{b}"]
            for score, sc in SCORES.items():
                bc[model, b, a, score] = (FS.paired_delta(ra, rb, version=sc.version, grading=sc.grading,
                                                          group="pooled", metric=sc.metric, resamples=resamples,
                                                          seed=seed)
                                          if ra is not None and rb is not None else _nan_result())

    sign: dict[tuple[str, str, str], dict[str, float]] = {}
    for version, (grading, ref, others) in SIGN_CHECK.items():
        for model in MODELS:
            plain = loaded[f"{model}:plain"]
            for c in CONSTRUCTIONS:
                other = loaded[f"{model}:{c}"]
                if plain is None or other is None:
                    continue
                values = {}
                for metric in (ref, *others):
                    key = next((s for s, sc in SCORES.items() if (sc.version, sc.metric) == (version, metric)), None)
                    d = (h5[model, c, key, "pooled"] if key is not None else
                         FS.paired_delta(plain, other, version=version, grading=grading, metric=metric,
                                         resamples=resamples, seed=seed))
                    values[metric] = d["delta"]
                sign[version, model, c] = values

    critic: dict[str, dict[str, Any] | None] = {}
    briefs: dict[str, dict[str, Any] | None] = {}
    for model in MODELS:
        first, crit = loaded[f"{model}:rationale"], loaded[f"{model}:critic"]
        critic[model] = (critic_effect(first, crit, resamples=resamples, seed=seed)
                         if first is not None and crit is not None else None)
        rc = runs[f"{model}:briefs"]
        briefs[model] = (brief_optouts(rc, registry[rc.key]) if rc.registered and with_briefs else None)

    unanswered = {key: failure_reasons(key, registry[key], run) for key, run in loaded.items() if run is not None}

    # the comparisons list must give exactly these numbers (pooled): one computation, two routes to it
    ids = {}
    for model in MODELS:
        for c in CONSTRUCTIONS:
            for score in SCORES:
                ids[_list_id(model, c, "plain", score)] = h5[model, c, score, "pooled"]
        for b, a in _bc_pairs():
            for score in SCORES:
                ids[_list_id(model, b, a, score)] = bc[model, b, a, score]
    listed = {r["id"]: r for r in FM.evaluate(runs=registry, resamples=resamples, seed=seed, only=ids)}
    list_check = []
    for cid, mine in ids.items():
        theirs = listed[cid]
        if theirs["status"] != "computed":
            if _finite(mine["delta"]):
                list_check.append(f"{cid}: the list has no number, this module has one")
            continue
        for f in ("delta", "lo", "hi", "p_bootstrap", "n", "only_a_right", "only_b_right"):
            if theirs[f] != mine[f]:
                list_check.append(f"{cid}: {f} {theirs[f]!r} in the list, {mine[f]!r} here")
    if list_check:
        raise EffectError("the comparisons list gives other numbers (stop and ask):\n  " + "\n  ".join(list_check))
    n_listed = sum(1 for r in listed.values() if r["status"] == "computed")
    return Result(runs, sds, h5, rules, sd_diff, bc, sign, critic, briefs, unanswered,
                  candidates(registry), [f"{n_listed} of {len(ids)} pooled comparisons computed by the comparisons "
                                         "list (analysis.final_benchmark_main): every one identical"],
                  resamples, not missing)


# ---------------------------------------------------------------------------------------
# formatting
# ---------------------------------------------------------------------------------------
def signed(x: float | None, places: int = 3) -> str:
    return DASH if not _finite(x) else FF.fmt_signed(x, places)  # type: ignore[arg-type]


def value_text(sc: Score, x: float | None) -> str:
    """A difference: balanced accuracy on its 0-1 scale (three decimals), accuracy in percentage points."""
    if not _finite(x):
        return DASH
    return signed(x) if sc.unit == "ba" else f"{signed(100 * x, 1)} pp"  # type: ignore[operator]


def interval_text(sc: Score, d: Mapping[str, Any]) -> str:
    if not _finite(d["delta"], d["lo"], d["hi"]):
        return NOT_RUN if d.get("status") == NOT_RUN else DASH
    if sc.unit == "ba":
        return f"{signed(d['delta'])} [{signed(d['lo'])}, {signed(d['hi'])}]"
    return f"{signed(100 * d['delta'], 1)} pp [{signed(100 * d['lo'], 1)}, {signed(100 * d['hi'], 1)}]"


def sd_text(sc: Score, x: float | None) -> str:
    if x is None:
        return "no SD"
    return f"{x:.3f}" if sc.unit == "ba" else f"{100 * x:.1f} pp"


def rule_text(rule: RuleResult) -> str:
    if rule.supported is None:
        return NOT_RUN
    text = "supported" if rule.supported else "not supported: " + ", ".join(rule.fails)
    return text + ("" if rule.sd_checked else f" ({NO_SD_TEXT})")


def _p(d: Mapping[str, Any], resamples: int) -> str:
    return FS.p_text(d.get("p_bootstrap"), resamples)


def _label(model: str, c: str) -> str:
    return f"{MODEL_NAME[model]} {PAPER_NAME[c]}"


# ---------------------------------------------------------------------------------------
# the tables
# ---------------------------------------------------------------------------------------
Table = RA.Table
_NOTE: Final[str] = "data for writing the text, not a table for the paper"
_ONLY_ACC: Final[str] = "only if accuracy is reported"


def runs_table(r: Result) -> Table:
    rows = []
    for rc in r.runs.values():
        if not rc.registered:
            rows.append((MODEL_NAME[rc.model], PAPER_NAME[rc.config], NOT_RUN, DASH, DASH, DASH, DASH))
            continue
        prompt = ", ".join(rc.conditions) + (f" (judge prompt: {rc.judge_prompt})" if rc.judge_prompt else "")
        rows.append((MODEL_NAME[rc.model], PAPER_NAME[rc.config], prompt, rc.effort or DASH,
                     rc.other_calls or DASH, "; ".join(rc.route_words) or DASH,
                     f"{rc.answered['scientific']} / {rc.answered['general']}"))
    return Table("configurations", f"What was compared: each configuration's run ({_NOTE})", (
        "Model", "Configuration", "Verdict prompt (condition)", "Verdict-call effort", "Other model calls", "Route",
        "Statements with a verdict (scientific / general)"), tuple(rows))


def differences_table(r: Result) -> Table:
    rows = []
    for model in MODELS:
        plain = r.runs[f"{model}:plain"]
        for c in CONSTRUCTIONS:
            rc = r.runs[f"{model}:{c}"]
            if not rc.registered or not plain.registered:
                rows.append((MODEL_NAME[model], PAPER_NAME[c], NOT_RUN, NOT_RUN, DASH))
                continue
            effort = ("same" if rc.effort == plain.effort else f"{plain.effort} (plain) → {rc.effort}")
            route = ("same" if rc.route_words == plain.route_words else
                     f"{'; '.join(plain.route_words)} (plain) → {'; '.join(rc.route_words)}")
            rows.append((MODEL_NAME[model], PAPER_NAME[c], effort, route, "; ".join(rc.notes) or DASH))
    return Table("differences", f"Where a construction differs from its plain detector besides the construction "
                 f"({_NOTE})", ("Model", "Construction", "Verdict-call effort", "Route", "Also"), tuple(rows))


def h5_table(r: Result, score: str, key: str, title: str) -> Table:
    sc = SCORES[score]
    rows = []
    for model in MODELS:
        for c in CONSTRUCTIONS:
            d = r.h5[model, c, score, "pooled"]
            rule = r.rules[model, c, score]
            halves = [interval_text(sc, r.h5[model, c, score, h]) for h in HALVES]
            if not _finite(d["delta"]):
                rows.append((MODEL_NAME[model], PAPER_NAME[c], NOT_RUN, DASH, sd_text(sc, r.sd_diff[model, c, score]),
                             DASH, DASH, DASH, NOT_RUN, NOT_RUN, DASH, DASH))
                continue
            rows.append((MODEL_NAME[model], PAPER_NAME[c], interval_text(sc, d), _p(d, r.resamples),
                         sd_text(sc, r.sd_diff[model, c, score]), str(d["n"]), str(d["only_b_right"]),
                         str(d["only_a_right"]), rule_text(rule), rule.category, *halves))
    return Table(key, title, ("Model", "Construction", "Difference [95% interval]", "p", "SD of the difference",
                              "Statements compared", "Fixed", "Broke", "Section 4.4's rule", "Category",
                              "Scientific half", "General half"), tuple(rows))


def slightly_table(r: Result, score: str, key: str, title: str) -> Table:
    sc = SCORES[score]
    rows = []
    for model in MODELS:
        for c in CONSTRUCTIONS:
            rule = r.rules[model, c, score]
            if rule.category != SLIGHTLY:
                continue
            d = r.h5[model, c, score, "pooled"]
            below = DASH if rule.below_zero is None else value_text(sc, rule.below_zero).lstrip("+")
            ratio = DASH if rule.ratio is None else f"{rule.ratio:.2f}"
            rows.append((MODEL_NAME[model], PAPER_NAME[c], value_text(sc, d["delta"]),
                         f"[{value_text(sc, d['lo'])}, {value_text(sc, d['hi'])}]",
                         sd_text(sc, r.sd_diff[model, c, score]), keeps_from_counting(rule), below, ratio))
    if not rows:
        rows.append(("none", DASH, DASH, DASH, DASH, DASH, DASH, DASH))
    return Table(key, title, ("Model", "Construction", "Difference", "95% interval", "SD of the difference",
                              "What keeps it from counting", "Lower end below zero by",
                              "Difference ÷ SD of the difference"), tuple(rows))


def bounding_table(r: Result) -> Table:
    rows = []
    for score in ("two_label_ba", "accuracy"):
        sc = SCORES[score]
        cells = [(_label(m, c), r.h5[m, c, score, "pooled"]["delta"], r.h5[m, c, score, "pooled"]["lo"],
                  r.h5[m, c, score, "pooled"]["hi"], r.rules[m, c, score].category)
                 for m in MODELS for c in CONSTRUCTIONS]
        word = sc.words + ("" if score == TESTED else f" ({_ONLY_ACC})")
        for among, keep in (("every comparison that does not pass the rule", lambda cat: cat != SUPPORTED),
                            ("those neither supported nor clearly worse",
                             lambda cat: cat not in (SUPPORTED, WORSE))):
            b = bounding([cell for cell in cells if keep(cell[4]) and cell[4] != NOT_RUN])
            if b is None:
                rows.append((word, among, "none", DASH, DASH))
                continue
            rows.append((word, f"{among} ({b['n']})", "the largest difference in absolute value",
                         value_text(sc, b["largest"]["delta"]), b["largest"]["label"]))
            rows.append((word, f"{among} ({b['n']})", f"the interval end farthest from zero "
                         f"({b['farthest_end']['end']} end)", value_text(sc, b["farthest_end"]["value"]),
                         b["farthest_end"]["label"]))
    return Table("bounding", f"The two numbers for the bounding sentence ({_NOTE})",
                 ("Score", "Among", "What the number is", "Value", "Comparison"), tuple(rows))


def positive_table(r: Result) -> Table:
    rows = []
    for score in ("two_label_ba", "accuracy"):
        sc = SCORES[score]
        yes, no, miss = positive_for_both({c: {m: r.h5[m, c, score, "pooled"]["delta"] for m in MODELS}
                                           for c in CONSTRUCTIONS})
        names = lambda cs: "; ".join(PAPER_NAME[c] for c in cs) or "none"     # noqa: E731
        rows.append((sc.words + ("" if score == TESTED else f" ({_ONLY_ACC})"), names(yes), names(no), names(miss)))
    return Table("positive_both", "Constructions positive for both models (point estimate above zero for Sonnet 5.5 "
                 "and for GPT-6 Luna, both halves together; Section 5.2 uses this list)",
                 ("Score", "Positive for both models", "Not positive for both", "Not run yet"), tuple(rows))


def sign_table(r: Result, version: str, key: str, title: str) -> Table:
    grading, ref, others = SIGN_CHECK[version]
    words = {"balanced_accuracy": "balanced accuracy", "macro_f1": "macro F1", "accuracy": "accuracy"}
    fmt = {"balanced_accuracy": lambda x: signed(x), "macro_f1": lambda x: signed(x),
           "accuracy": lambda x: f"{signed(100 * x, 1)} pp"}
    labelled = [((model, c), r.sign[version, model, c]) for model in MODELS for c in CONSTRUCTIONS
                if (version, model, c) in r.sign]
    bad = sign_disagreements([(f"{m}|{c}", v) for (m, c), v in labelled], ref)
    rows = []
    for label, values in bad:
        m, c = label.split("|")
        rows.append((MODEL_NAME[m], PAPER_NAME[c], *(fmt[k](values[k]) for k in (ref, *others))))
    if not rows:
        rows.append((f"none of the {len(labelled)} comparisons", DASH, DASH, DASH, DASH))
    prefix = "two-label " if version == "complete" else "three-class "
    return Table(key, title, ("Model", "Construction", *(prefix + words[k] for k in (ref, *others))), tuple(rows))


def bc_table(r: Result, scores: Sequence[str], key: str, title: str) -> Table:
    rows = []
    for model in MODELS:
        for b, a in _bc_pairs():
            for score in scores:
                sc = SCORES[score]
                d = r.bc[model, b, a, score]
                word = sc.words + (f" ({_ONLY_ACC})" if score == "accuracy" else "")
                if not _finite(d["delta"]):
                    rows.append((MODEL_NAME[model], PAPER_NAME[b], PAPER_NAME[a], word, NOT_RUN, DASH, DASH, DASH,
                                 DASH, DASH))
                    continue
                rows.append((MODEL_NAME[model], PAPER_NAME[b], PAPER_NAME[a], word, interval_text(sc, d),
                             _p(d, r.resamples), str(d["n"]), str(d["only_b_right"]), str(d["only_a_right"]),
                             f"{d['missing']['b']} / {d['missing']['a']}"))
    return Table(key, title, ("Model", "Minuend", "Minus", "Score", "Difference [95% interval]", "p",
                              "Statements compared", "Only the minuend right", "Only the other right",
                              "Missing (minuend / other)"), tuple(rows))


def critic_table(r: Result) -> Table:
    rows = []
    for model in MODELS:
        e = r.critic.get(model)
        if e is None:
            rows.append((MODEL_NAME[model], NOT_RUN, DASH, DASH, DASH, DASH, DASH, DASH))
            continue
        rows.append((MODEL_NAME[model], str(e["n"]), str(e["changed_label"]), str(e["changed_supported_vs_not"]),
                     str(e["fixed_two_label"]), str(e["broke_two_label"]), str(e["fixed_three_class"]),
                     str(e["broke_three_class"])))
    return Table("critic", f"The critic's own effect: + Rationale + Critic against the + Rationale run it reviewed, "
                 f"both halves together ({_NOTE})",
                 ("Model", "Statements both answered", "Verdicts changed (three labels)",
                  "Changed supported vs. unsupported", "Fixed (two labels)", "Broke (two labels)",
                  "Fixed (three classes, three-class version)", "Broke (three classes, three-class version)"),
                 tuple(rows))


def briefs_table(r: Result) -> Table:
    rows = []
    for model in MODELS:
        e = r.briefs.get(model)
        if e is None:
            rows.append((MODEL_NAME[model], DASH, NOT_RUN, DASH, DASH, DASH))
            continue
        if not e["present"]:
            rows.append((MODEL_NAME[model], DASH, f"not computed: {e['why']}", DASH, DASH, DASH))
            continue
        for half in HALVES:
            h = e[half]
            rows.append((MODEL_NAME[model], f"{half} half", str(h["n"]), _share(h["evidence_opt_out"], h["n"]),
                         _share(h["claim_opt_out"], h["n"]), _share(h["both_opt_out"], h["n"])))
    return Table("briefs", f"+ Briefs: statements whose brief was an opt-out (\"NO SCAFFOLDING NEEDED\"), per half "
                 f"({_NOTE})", ("Model", "Half", "Statements", "Evidence brief an opt-out",
                                "Claim note an opt-out", "Both"), tuple(rows))


def _share(n: int, total: int) -> str:
    return f"{n} ({100 * n / total:.1f}%)" if total else str(n)


def unanswered_table(r: Result) -> Table:
    rows = []
    sizes = {arm: len(FB.set_items("bigpilot")[arm]) for arm in FB.ARMS}
    for key, rc in r.runs.items():
        if not rc.registered:
            rows.append((MODEL_NAME[rc.model], PAPER_NAME[rc.config], DASH, DASH, NOT_RUN, DASH))
            continue
        for half in HALVES:
            reasons = r.unanswered[key][half]
            n = sum(reasons.values())
            void = "VOID (over 5%)" if n / sizes[half] > VOID_SHARE else "no"
            rows.append((MODEL_NAME[rc.model], PAPER_NAME[rc.config], f"{half} half", str(n),
                         "; ".join(f"{k} {v}" for k, v in reasons.items()) or DASH, void))
    return Table("unanswered", "Statements without a verdict, per configuration, half and reason",
                 ("Model", "Configuration", "Half", "Without a verdict", "Reasons", "More than 5% of the half?"),
                 tuple(rows))


def sd_sources_table(r: Result) -> Table:
    rows = []
    for model in MODELS:
        for c in CONFIGS:
            s = r.sds.get((model, c))
            if s is None or s.entry is None:
                rows.append((MODEL_NAME[model], PAPER_NAME[c], "no three-run SD", DASH, DASH, DASH))
                continue
            rows.append((MODEL_NAME[model], PAPER_NAME[c], f"“{s.entry}”", s.pilot, s.prompt,
                         "; ".join(f"{sci} + {gen}" for sci, gen in s.runs)))
    return Table("sd_sources", "Where each run-to-run SD comes from (traceability only)",
                 ("Model", "Configuration", "SD-document entry", "Pilot", "Verdict prompt",
                  "Runs (scientific + general)"), tuple(rows))


def sd_values_table(r: Result) -> Table:
    rows = []
    for model in MODELS:
        for c in CONFIGS:
            s = r.sds.get((model, c))
            cells = []
            for score in SCORES:
                x = None if s is None else s.sd[score]["pooled"]
                cells.append("no SD" if x is None else (f"{x:.4f}" if SCORES[score].unit == "ba"
                                                        else f"{100 * x:.2f} pp"))
            rows.append((MODEL_NAME[model], PAPER_NAME[c], *cells))
    return Table("sd_values", "Each configuration's run-to-run SD, both halves together (the SD document's Pooled row)",
                 ("Model", "Configuration", "Two-label balanced accuracy", "Accuracy",
                  "Three-class balanced accuracy"), tuple(rows))


def sources_table(r: Result) -> Table:
    rows = []
    for rc in r.runs.values():
        if not rc.registered:
            rows.append((MODEL_NAME[rc.model], PAPER_NAME[rc.config], NOT_RUN, DASH, DASH, DASH))
            continue
        ids = "; ".join(rc.run_ids) + (f" (re-ask: {'; '.join(rc.reask)})" if rc.reask else "")
        how = "cut from the full matched set" if rc.cut else "run on the evaluation subset"
        rows.append((MODEL_NAME[rc.model], PAPER_NAME[rc.config], ids, "; ".join(Path(f).as_posix() for f in rc.files),
                     how, rc.route))
    return Table("sources", "Sources: every run and predictions file, with its route",
                 ("Model", "Configuration", "Run ids", "Predictions files", "Run", "Route"), tuple(rows))


def checks_table(r: Result) -> Table:
    rows = []
    for rc in r.runs.values():
        if not rc.registered:
            rows.append((rc.name, "registered in final_benchmark_main.BIGPILOT_RUNS", "no: not run yet"))
            continue
        for name, result in rc.checks:
            rows.append((rc.name, name, result))
    rows += [("all runs", "the comparisons list", line) for line in r.list_check]
    rows += [("all runs", "run-to-run SDs", "every row recomputed and identical to the SD document (three scores)")]
    for config, rid, why in r.candidates:
        rows.append((config, "a run not registered that looks like this configuration", f"{rid}: {why}"))
    return Table("checks", "The checks", ("Run", "Check", "Result"), tuple(rows))


def tables(r: Result) -> list[Table]:
    """Every table of the context file, in its order (Part 1, then Part 2)."""
    ba, acc, three = SCORES["two_label_ba"], SCORES["accuracy"], SCORES["three_class_ba"]
    return [
        runs_table(r), differences_table(r),
        h5_table(r, "two_label_ba", "h5_ba", f"Numbers behind Figure X: {ba.words}, construction minus plain "
                 f"detector, complete version ({_NOTE})"),
        h5_table(r, "accuracy", "h5_acc", f"The same in accuracy, complete version ({_ONLY_ACC}; {_NOTE})"),
        slightly_table(r, "two_label_ba", "slightly_ba", f"Slightly better, not conclusive: {ba.words} ({_NOTE})"),
        slightly_table(r, "accuracy", "slightly_acc", f"Slightly better, not conclusive: accuracy ({_ONLY_ACC}; "
                       f"{_NOTE})"),
        bounding_table(r), positive_table(r),
        sign_table(r, "complete", "sign_check", "Sign check, complete version: comparisons where macro F1 or accuracy "
                   "points the other way from two-label balanced accuracy (both halves together)"),
        bc_table(r, ("two_label_ba", "accuracy"), "questions_bc", f"Questions (b) and (c), complete version, both "
                 f"halves together ({_NOTE})"),
        critic_table(r), briefs_table(r),
        h5_table(r, "three_class_ba", "h5_three_class", f"H5 on the three-class version: {three.words} "
                 "(descriptive)"),
        bc_table(r, ("three_class_ba",), "questions_bc_three_class", f"Questions (b) and (c) on the three-class "
                 f"version: {three.words} (descriptive)"),
        sign_table(r, "three_class", "sign_check_three_class", "Sign check, three-class version: comparisons where "
                   "three-class macro F1 or accuracy points the other way from three-class balanced accuracy"),
        unanswered_table(r), sd_values_table(r), sd_sources_table(r), sources_table(r), checks_table(r),
    ]


# ---------------------------------------------------------------------------------------
# the figures and the JSON
# ---------------------------------------------------------------------------------------
def figure_panels(r: Result, scores: Sequence[str]) -> list[FF.Panel]:
    """One panel per score: a bold header per construction, a row per model."""
    panels = []
    for score in scores:
        sc = SCORES[score]
        k = 1.0 if sc.unit == "ba" else 100.0
        groups = []
        for c in CONSTRUCTIONS:
            points = []
            for model in MODELS:
                d = r.h5[model, c, score, "pooled"]
                sd = r.sd_diff[model, c, score]
                ok = _finite(d["delta"], d["lo"], d["hi"])
                points.append(FF.Point(MODEL_NAME[model], d["delta"] * k if ok else None,
                                       d["lo"] * k if ok else None, d["hi"] * k if ok else None,
                                       sd * k if sd is not None else None,
                                       (f"{signed(d['delta'] * k, 3 if k == 1 else 1)} "
                                        f"[{signed(d['lo'] * k, 3 if k == 1 else 1)}, "
                                        f"{signed(d['hi'] * k, 3 if k == 1 else 1)}]") if ok else ""))
            groups.append(FF.Group(PAPER_NAME[c], tuple(points)))
        if len(scores) == 1:
            xlabel = ("Difference in two-label balanced accuracy, both halves together" if score == "two_label_ba"
                      else "Difference in accuracy (percentage points), both halves together")
        else:        # two panels side by side: each panel's title names its score
            xlabel = "Difference, both halves together" if score == "two_label_ba" else "Difference (percentage points)"
        panels.append(FF.Panel(tuple(groups), xlabel, "plain detector better", "construction better",
                               title=("Two-label balanced accuracy" if score == "two_label_ba" else "Accuracy")
                               if len(scores) > 1 else "", tick_decimals=2 if k == 1 else 0))
    return panels


def write_figures(r: Result, out_dir: Path) -> list[str]:
    """Both figures; returns the paths written and any overlap found (which stops the write)."""
    written = []
    for stem, scores, values in ((FIGURE_MAIN, ("two_label_ba",), True),
                                 (FIGURE_WITH_ACCURACY, ("two_label_ba", "accuracy"), False)):
        fig, shown = FF.draw(figure_panels(r, scores), values=values)
        problems = FF.overlaps(fig)
        if problems:
            raise EffectError(f"{stem}: " + "; ".join(problems))
        written += [str(p) for p in FF.save(fig, out_dir, stem)]
        if values and not shown:
            written.append(f"({stem}: the values column did not fit at 6.5 in and was left out)")
        FF.plt.close(fig)
    return written


def to_json(r: Result) -> dict[str, Any]:
    def clean(x: Any) -> Any:
        if isinstance(x, float):
            return x if math.isfinite(x) else None
        if isinstance(x, dict):
            return {str(k): clean(v) for k, v in x.items()}
        if isinstance(x, (list, tuple)):
            return [clean(v) for v in x]
        return x

    h5 = [{"model": m, "construction": c, "score": s, "group": g, **r.h5[m, c, s, g],
           **({"sd_of_difference": r.sd_diff[m, c, s], "rule": asdict(r.rules[m, c, s])} if g == "pooled" else {})}
          for (m, c, s, g) in r.h5]
    bc = [{"model": m, "minuend": b, "minus": a, "score": s, **r.bc[m, b, a, s]} for (m, b, a, s) in r.bc]
    return clean({
        "what": "Section 5.1, Effect of the Constructions: construction minus the same model's plain detector (H5), "
                "and the exploratory questions (b) and (c), on the evaluation subset (big pilot)",
        "tested_cell": "two-label balanced accuracy, complete version, both halves together",
        "complete": r.complete, "missing": r.missing(), "resamples": r.resamples, "seed": SEED,
        "runs": {k: asdict(v) for k, v in r.runs.items()}, "h5": h5, "questions_bc": bc,
        "sign_check": [{"version": v, "model": m, "construction": c, **vals} for (v, m, c), vals in r.sign.items()],
        "critic": r.critic, "briefs": r.briefs, "unanswered": r.unanswered,
        "sds": {f"{m}:{c}": asdict(s) for (m, c), s in r.sds.items()},
        "figures": {stem: [{"construction": c, "model": m, "score": s, "delta": r.h5[m, c, s, "pooled"]["delta"],
                            "lo": r.h5[m, c, s, "pooled"]["lo"], "hi": r.h5[m, c, s, "pooled"]["hi"],
                            "sd_of_difference": r.sd_diff[m, c, s]}
                           for s in scores for c in CONSTRUCTIONS for m in MODELS]
                    for stem, scores in ((FIGURE_MAIN, ("two_label_ba",)),
                                         (FIGURE_WITH_ACCURACY, ("two_label_ba", "accuracy")))},
    })


# ---------------------------------------------------------------------------------------
# the command line
# ---------------------------------------------------------------------------------------
def _print_runs(registry: Mapping[str, Any]) -> int:
    bad = 0
    for model in MODELS:
        for config in CONFIGS:
            rc, run = check_run_entry(model, config, registry)
            if not rc.registered:
                print(f"- {rc.name}: NOT RUN YET (not in final_benchmark_main.BIGPILOT_RUNS)")
                continue
            print(f"- {rc.name}: {', '.join(rc.run_ids)}" + (f" + re-ask {', '.join(rc.reask)}" if rc.reask else ""))
            print(f"    items {', '.join(rc.items)}; route {rc.route}; effort {rc.effort}; condition "
                  f"{', '.join(rc.conditions)}" + (f", judge prompt {rc.judge_prompt}" if rc.judge_prompt else ""))
            print(f"    answered {rc.answered.get('scientific')} / {rc.answered.get('general')}, missing "
                  f"{rc.missing.get('scientific')} / {rc.missing.get('general')}")
            for name, result in rc.checks:
                print(f"    ✓ {name}: {result}")
            for note in rc.notes:
                print(f"    ⚠ {note}")
            for p in rc.problems:
                print(f"    ⛔ {p}")
                bad += 1
    for config, rid, why in candidates(registry):
        print(f"⚠ not registered, looks like {config}: {rid} ({why})")
    return 1 if bad else 0


def main(argv: Sequence[str] | None = None) -> int:
    sys.stdout.reconfigure(encoding="utf-8")
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--runs", action="store_true", help="Step 1 only: the 14 runs and their checks (fast)")
    parser.add_argument("--tables", action="store_true", help="print every table of the context file")
    parser.add_argument("--figure", action="store_true", help="write both figures and the JSON")
    parser.add_argument("--check-doc", type=Path, metavar="PATH", help="compare a context file with the tables "
                        "computed now (exit 1 on any difference)")
    parser.add_argument("--out-dir", type=Path, default=PAPER_FIGURES,
                        help="the figures' folder (default: drafts/figures in the PAPER_DIR folder)")
    parser.add_argument("--json-out", type=Path, default=comparison_json(STEM), help="the JSON's path")
    parser.add_argument("--allow-missing", action="store_true",
                        help="compute what exists while runs are missing (a preview: never into the paper's folder)")
    parser.add_argument("--no-briefs", action="store_true", help="skip the opt-out count (it hydrates every text)")
    parser.add_argument("--resamples", type=int, default=BOOTSTRAP_RESAMPLES)
    args = parser.parse_args(argv)
    if args.runs:
        return _print_runs(FM.BIGPILOT_RUNS)
    if not (args.tables or args.figure or args.check_doc):
        parser.error("give --runs, --tables, --figure and/or --check-doc")
    try:
        r = compute(allow_missing=args.allow_missing, resamples=args.resamples, with_briefs=not args.no_briefs)
        all_tables = tables(r)
    except (EffectError, RA.AppendixError, FS.FinalStatsError, FB.FinalBenchmarkError, OSError, KeyError) as exc:
        print(f"⛔ {exc}", file=sys.stderr)
        return 2
    if r.missing():
        print(f"⚠ NOT RUN YET ({len(r.missing())} of 14): " + ", ".join(r.missing()) + "\n", file=sys.stderr)
    status = 0
    if args.tables:
        for t in all_tables:
            print(f"### {t.key}: {t.title}\n\n{t.render()}\n")
    if args.figure:
        if args.out_dir is None:
            print("⛔ --figure needs --out-dir, or PAPER_DIR in .env (the paper's folder)", file=sys.stderr)
            return 2
        if not r.complete and ((PAPER_FIGURES is not None and args.out_dir.resolve() == PAPER_FIGURES.resolve())
                               or args.json_out.resolve() == comparison_json(STEM).resolve()):
            print("⛔ runs are missing: a preview is never written into the paper's figures folder or "
                  "results/comparisons/; give --out-dir and --json-out", file=sys.stderr)
            return 2
        try:
            for line in write_figures(r, args.out_dir):
                print(f"wrote {line}")
        except EffectError as exc:
            print(f"⛔ {exc}", file=sys.stderr)
            return 2
        args.json_out.parent.mkdir(parents=True, exist_ok=True)
        args.json_out.write_text(json.dumps(to_json(r), indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
        print(f"wrote {args.json_out}")
    if args.check_doc:
        problems = RA.check_doc(args.check_doc, RA.rendered(all_tables))
        if args.check_doc.resolve() == DOC.resolve() and CONTEXT_COPY is not None and CONTEXT_COPY.exists() \
                and CONTEXT_COPY.read_bytes() != args.check_doc.read_bytes():
            problems.append(f"{CONTEXT_COPY} is not byte-identical to {args.check_doc}")
        if problems:
            print(f"⛔ {args.check_doc}: {len(problems)} difference(s)")
            print("\n".join(f"  {p}" for p in problems))
            status = 1
        else:
            print(f"✓ {args.check_doc}: every table as computed now ({len(all_tables)}), every decimal and "
                  "percentage in them")
    return status


if __name__ == "__main__":
    sys.exit(main())
