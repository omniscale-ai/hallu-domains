"""The final matched benchmark's statistics, for both versions.

One run of a configuration covers the complete version (both arms, every statement); its three-class version
is the subset ``src.final_benchmark.three_class_ids()`` names. Every number here is computed for both:

* three-class version: balanced accuracy on three classes (the headline) and on supported vs. unsupported
  over every statement; macro-F1 beside;
* complete version: balanced accuracy on supported vs. unsupported over every statement.

There is no supported-vs-contradicted grading that leaves the silent statements out, and the three-class version's
headline is three-class balanced accuracy. Every grading keeps every statement. The grading key stays
``"headline"`` so the main list (``analysis.final_benchmark_main``) still names it.

The statistics:

* **Intervals**: the post-stratified cluster bootstrap of ``src.post_stratified_bootstrap``,
  percentile, 10,000 resamples, seed 20260731. Whole groups drawn with replacement (a ClimateCheck claim, a TRIVIA+
  or CovidQA document, an MSumBench article, a CAP paper), each redraw reweighted so every arm x gold label x length
  band keeps its real count. It replaced the plain cluster bootstrap here and in ``src.report_final`` only.
* **Two runs on the same statements are paired** (a configuration against another, a model against another):
  each resample draws one set of groups, weights them once and scores both runs on it. Reported: the difference,
  its interval, a two-sided bootstrap p-value, and how many statements only one side got right. Each run's
  missing answers leave the comparison (counted), so both sides are scored on the statements both answered.
* **The domain gap compares different statements**: each arm is redrawn by its own groups.
* **The list** (``analysis.final_benchmark_main``): the plain detectors' domain gaps are the primary
  results, everything else is exploratory, and no correction for multiple comparisons is applied, so adding or
  removing a comparison changes no other comparison's numbers.
* **Run-to-run variation** comes from the mirrored pilot (``analysis.mirror_pilot_sd``), beside the
  interval, never inside it.
* **The change in a domain gap**: ``gap_change`` gives one run's domain gap minus another's
  (does a configuration narrow the plain detector's gap?), paired: in every redraw one draw of each half's groups,
  both runs scored on it. Accuracy joins balanced accuracy and macro-F1 as a score every gap and comparison can use.
* **The big pilot**: the statement set the paper reports. A run is scored on its
  statement set (``Run.statement_set``): the complete version's 3,965 statements (``final``) or the big pilot's 970
  (``bigpilot``), read off its files' manifests. A run made on the full benchmark is reused on the big pilot only
  when asked (``load_run(cut=True)``): its rows are cut to the big pilot's statements by item id, and every one of
  them must have a row (a refusal row counts as present). Two runs compared must share a statement set. Every run
  records the route(s) its answers came from (``Run.routes``), and every comparison names them.

Reads committed predictions, manifests and item files only; makes no API call.
"""

from __future__ import annotations

import functools
import json
from collections import Counter
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any, Callable, Final, Mapping, Sequence

import numpy as np

from src import final_benchmark as FB
from src import post_stratified_bootstrap as SB
from src.report import run_id_from_predictions
from src.schema import GOLD_3CLASS
from src.score import BOOTSTRAP_RESAMPLES, SEED, _balanced_accuracy, _macro_f1, select_scope, two_class_gold

__all__ = ["GRADINGS", "SET_TITLES", "VERSIONS", "Run", "agreement", "arm_delta", "coverage", "gap_change", "holm",
           "load_run", "p_text", "paired_delta", "render_arm_deltas", "render_paired", "route_text", "version_items"]

#: the statement sets a run here is scored on, as the renders title them.
SET_TITLES: Final[dict[str, str]] = {"final": "final matched benchmark", "bigpilot": "big pilot"}

#: version -> grading key -> (scope or "two_class", its name in words)
GRADINGS: Final[dict[str, dict[str, tuple[str, str]]]] = {
    "three_class": {
        "headline": ("S3", "three classes: supported / contradicted / not mentioned (the headline)"),
        "two_class_all": ("S1", "supported vs. unsupported, every statement"),
    },
    "complete": {"two_class": ("two_class", "supported vs. unsupported, every statement")},
}
VERSIONS: Final[dict[str, str]] = {"three_class": "three-class version", "complete": "complete version"}
GROUPS: Final[tuple[str, str, str]] = ("scientific", "general", "pooled")
METRICS: Final[dict[str, Callable[[np.ndarray], float]]] = {
    "balanced_accuracy": _balanced_accuracy, "macro_f1": _macro_f1, "accuracy": SB.accuracy,   # accuracy: for gaps and comparisons too
}


class FinalStatsError(RuntimeError):
    """The runs are not final-benchmark runs, or do not cover what a comparison needs."""


@dataclass(frozen=True)
class Run:
    """One run of a configuration on the final benchmark, or on the big pilot: both halves' verdicts, keyed by
    item id."""

    name: str
    run_ids: tuple[str, ...]
    verdicts: Mapping[str, str | None]      # None = missing (parse failure, refusal, time limit, absent)
    #: the statements it is scored on: "final" (the complete version) or "bigpilot" (the big pilot)
    statement_set: str = "final"
    #: per half, the model keys (routes) its answers came from and how many each: {"scientific":
    #: {"claude-sonnet-5-5-cc": 479}, ...}. Every comparison names them (``route_text``).
    routes: Mapping[str, Mapping[str, int]] = field(default_factory=dict)
    #: the run ids whose answers were cut to the big pilot from a run made on the full benchmark (reuse)
    cut_from: tuple[str, ...] = ()


#: What must agree between a run's two halves, read off the prediction rows (domain_delta's fields).
PROVENANCE_FIELDS: Final[tuple[str, ...]] = (
    "model", "provider", "prompt_condition", "sub_condition", "detector", "claim_format", "prompt_sha256",
)
#: the fields that name the route; ``allow_routes`` lets them differ (one model, two routes).
ROUTE_FIELDS: Final[frozenset[str]] = frozenset({"model", "provider"})


def load_run(predictions: Sequence[Path], *, name: str = "", manifest_dir: Path = Path("manifest"),
             allow_mixed: bool = False, statement_set: str | None = None, cut: bool = False,
             allow_routes: bool = False, reask: Sequence[Path] = ()) -> Run:
    """A run from its predictions file(s), usually one per arm. Every file's manifest must name a
    final-benchmark item file (the complete version's, or the big pilot's), no statement may appear twice,
    and the files must come from one configuration (model, provider, condition, arm, detector, claim format,
    prompt) unless ``allow_mixed``: two halves of different configurations would read as one run.

    The run's statement set is the big pilot's when a file was made on the big pilot, or when
    ``statement_set="bigpilot"`` / ``cut=True`` says so; else the complete version's. A file made on the complete
    version is taken into a big-pilot run only with ``cut=True`` (reuse, never by accident): its rows are cut to the
    big pilot's statements by item id, and then every big-pilot statement must have a row (a refusal row counts as
    present). ``allow_routes``: one model through two routes (the claim-fix wrapper's CLI answers continued on the
    API): the model key and provider may differ, nothing else, and the model itself must be one.

    ``reask``: predictions files of runs that asked again statements this run refused (same model,
    condition, effort and prompt: ``src.reask``); each answer replaces its refusal, and the re-ask's run id joins the
    run's ids. The report's cut applies the same rule (``src.report --reask``)."""
    from src.models import MODELS

    made_on: list[str] = []
    run_ids = []
    for path in predictions:
        rid = run_id_from_predictions(Path(path))
        manifest = manifest_dir / f"{rid}.json" if rid else None
        if manifest is None or not manifest.exists():
            raise FinalStatsError(f"{path}: no manifest, so it cannot be shown to be a final-benchmark run")
        items_path = json.loads(manifest.read_text(encoding="utf-8")).get("items_path")
        kind = FB.statement_set_of(items_path)
        if kind not in SET_TITLES:
            raise FinalStatsError(f"{path}: its run was made on {items_path}, not the final matched benchmark"
                                  + (" or the big pilot" if kind is None else f" or the big pilot ({kind})"))
        made_on.append(kind)
        run_ids.append(rid)
    target = "bigpilot" if (cut or statement_set == "bigpilot" or "bigpilot" in made_on) else "final"
    if statement_set is not None and statement_set != target:
        raise FinalStatsError(f"run {name or '+'.join(run_ids)} "
                              + ("holds files made on the big pilot" if "bigpilot" in made_on else
                                 "is cut to the big pilot")
                              + f": it cannot be scored on the {SET_TITLES[statement_set]}")
    if target == "bigpilot" and "final" in made_on and not cut:
        raise FinalStatsError(f"run {name or '+'.join(run_ids)} "
                              + ("mixes files made on the final matched benchmark with files made on the big pilot"
                                 if "bigpilot" in made_on else
                                 "was made on the final matched benchmark, not the big pilot")
                              + ": give --bigpilot (cut=True) to cut the full-benchmark file(s) to the big pilot's "
                              "statements (reuse)")
    arm_of = {r["item_id"]: arm for arm in FB.ARMS for r in FB.set_items(target)[arm]}
    verdicts: dict[str, str | None] = {}
    statuses: dict[str, str | None] = {}
    seen: dict[str, set[str]] = {f: set() for f in PROVENANCE_FIELDS}
    routes: dict[str, Counter] = {}
    cut_from: list[str] = []
    for path, kind, rid in zip(predictions, made_on, run_ids):
        for line in Path(path).read_text(encoding="utf-8").splitlines():
            if not line.strip():
                continue
            row = json.loads(line)
            if row["item_id"] not in arm_of:
                if kind == "final" and target == "bigpilot":
                    continue                     # cut: a full-benchmark statement the big pilot does not hold
                raise FinalStatsError(f"{path}: {row['item_id']} is not a statement of the "
                                      f"{SET_TITLES[target]}")
            if row["item_id"] in verdicts:
                raise FinalStatsError(f"{path}: {row['item_id']} appears twice in this run")
            pred = row.get("pred_3class")
            verdicts[row["item_id"]] = pred if pred in GOLD_3CLASS else None
            statuses[row["item_id"]] = row.get("parse_status")
            routes.setdefault(arm_of[row["item_id"]], Counter())[str(row.get("model"))] += 1
            for f in PROVENANCE_FIELDS:
                if row.get(f) is not None:
                    seen[f].add(str(row[f]))
        if kind == "final" and target == "bigpilot":
            cut_from.append(rid)
    if cut_from:
        missing = sorted(set(arm_of) - set(verdicts))
        if missing:
            raise FinalStatsError(f"run {name or '+'.join(run_ids)} is reused on the big pilot but has no row for "
                                  f"{len(missing)} of its {len(arm_of):,} statements (first: {missing[:3]}): a cut run "
                                  "must hold every big-pilot statement; stop and ask before using it")
    if reask:
        # a declared re-ask's answers replace the refusals it asked again (src.reask checks every rule)
        from src.reask import load_reask

        filled = list(run_ids)
        for one in load_reask([Path(p) for p in reask], statuses=statuses, filled_run_ids=filled,
                              manifest_dir=manifest_dir):
            for item_id, row in one.replaces.items():
                pred = row.get("pred_3class")
                verdicts[item_id] = pred if pred in GOLD_3CLASS else None
            run_ids.append(one.run_id)
    mixed = {f: sorted(values) for f, values in seen.items() if len(values) > 1}
    if allow_routes and set(mixed) <= ROUTE_FIELDS:
        models = {MODELS[k].model_id if k in MODELS else k for k in seen["model"]}
        if len(models) > 1:
            raise FinalStatsError(f"run {name or '+'.join(run_ids)} holds answers of {sorted(models)}: two routes of "
                                  "ONE model may be one run, two models may not")
        mixed = {}
    if mixed and not allow_mixed:
        raise FinalStatsError(f"the files of run {name or '+'.join(run_ids)} come from different configurations "
                              f"({mixed}); a run's two halves must be one configuration"
                              + (" (one model through two routes: allow_routes)" if set(mixed) <= ROUTE_FIELDS else ""))
    return Run(name=name or "+".join(run_ids), run_ids=tuple(run_ids), verdicts=verdicts, statement_set=target,
               routes={arm: dict(c) for arm, c in routes.items()}, cut_from=tuple(cut_from))


def route_text(run: Run) -> str:
    """The route(s) a run's answers came from, per half: ``"scientific claude-sonnet-5-5-cc (Claude Code
    CLI) 479; general ..."``; one route over both halves is said once."""
    keys = {k for counts in run.routes.values() for k in counts}
    if not keys:
        return "route not recorded"
    if len(keys) == 1:
        return FB.route_of(next(iter(keys)))
    return "; ".join(f"{arm} " + ", ".join(f"{FB.route_of(k)} {n:,}" for k, n in sorted(run.routes[arm].items()))
                     for arm in FB.ARMS if arm in run.routes)


def _same_set(a: Run, b: Run) -> str:
    """The statement set two compared runs share; two runs on different statement sets are never compared."""
    if a.statement_set != b.statement_set:
        raise FinalStatsError(f"run {a.name} is scored on the {SET_TITLES[a.statement_set]} and run {b.name} on the "
                              f"{SET_TITLES[b.statement_set]}: a comparison is made on one statement set (a full-"
                              "benchmark run is cut to the big pilot with --bigpilot)")
    return a.statement_set


def version_items(version: str, statement_set: str = "final") -> list[dict[str, Any]]:
    """The version's statements (item records, no text), scientific arm first, on the complete version's statements
    or the big pilot's. Read and hash-checked once per process; the records are shared, so treat them as
    read-only."""
    return list(_version_rows(version, statement_set))


@functools.lru_cache(maxsize=None)
def _version_rows(version: str, statement_set: str = "final") -> tuple[dict[str, Any], ...]:
    if version not in VERSIONS:
        raise FinalStatsError(f"unknown version {version!r}; expected one of {sorted(VERSIONS)}")
    if statement_set not in SET_TITLES:
        raise FinalStatsError(f"unknown statement set {statement_set!r}; expected one of {sorted(SET_TITLES)}")
    # every TRIVIA+ / CovidQA row carries its document (evidence_sha256), the group it is redrawn by
    rows = SB.attach_documents([r for arm in FB.ARMS for r in FB.set_items(statement_set)[arm]])
    if version == "complete":
        return tuple(rows)
    keep = FB.three_class_ids()
    return tuple(r for r in rows if r["item_id"] in keep)


def _in_group(row: Mapping[str, Any], group: str) -> bool:
    return group == "pooled" or row["strata"]["arm"] == group


def _project(rows: Sequence[Mapping[str, Any]], preds: Sequence[str], scope: str) -> tuple[list[str], list[str], list[str], list[int]]:
    """(gold, pred, labels, positions kept) for one grading. Every grading keeps every row."""
    if scope == "two_class":
        gold = [two_class_gold(dict(r)) for r in rows]
        pred = ["0" if p == "supported" else "1" for p in preds]
        return gold, pred, ["0", "1"], list(range(len(rows)))
    pairs = [(r["gold_3class"], p) for r, p in zip(rows, preds)]
    gold, pred, labels = select_scope(pairs, scope)
    return gold, pred, labels, list(range(len(rows)))


def _codes(values: Sequence[str], labels: Sequence[str]) -> np.ndarray:
    index = {label: i for i, label in enumerate(labels)}
    return np.asarray([index[v] for v in values], dtype=np.int64)


def _matrix(gold: np.ndarray, pred: np.ndarray, k: int) -> np.ndarray:
    return np.bincount(gold * k + pred, minlength=k * k).reshape(k, k)


def _groups(clusters: Sequence[str]) -> list[np.ndarray]:
    """Row positions of each cluster, clusters in first-appearance order (as ``score._cluster_groups``:
    the draws pick cluster positions, so the order decides which clusters a seed picks)."""
    order: dict[str, list[int]] = {}
    for i, cid in enumerate(clusters):
        order.setdefault(cid, []).append(i)
    return [np.asarray(v, dtype=np.int64) for v in order.values()]


def paired_delta(a: Run, b: Run, *, version: str, grading: str, group: str = "pooled",
                 metric: str = "balanced_accuracy", resamples: int = BOOTSTRAP_RESAMPLES, seed: int = SEED,
                 alpha: float = 0.05) -> dict[str, Any]:
    """``metric(b) - metric(a)`` on the statements both runs answered, one group draw and one set of weights per
    resample applied to both sides (the post-stratified cluster bootstrap)."""
    scope = GRADINGS[version][grading][0]
    rows = [r for r in version_items(version, _same_set(a, b)) if _in_group(r, group)]
    missing = {"a": sum(1 for r in rows if a.verdicts.get(r["item_id"]) is None),
               "b": sum(1 for r in rows if b.verdicts.get(r["item_id"]) is None)}
    both = [r for r in rows if a.verdicts.get(r["item_id"]) is not None and b.verdicts.get(r["item_id"]) is not None]
    out: dict[str, Any] = {"version": version, "grading": grading, "group": group, "metric": metric,
                           "missing": missing, "a": a.name, "b": b.name, "resamples": resamples, "seed": seed,
                           "statement_set": a.statement_set, "route_a": route_text(a), "route_b": route_text(b)}
    nan = float("nan")
    if not both:
        return {**out, "n": 0, "n_clusters": 0, "point_a": nan, "point_b": nan, "delta": nan, "lo": nan,
                "hi": nan, "p_bootstrap": nan, "only_a_right": 0, "only_b_right": 0}
    gold_a, pred_a, labels, kept = _project(both, [a.verdicts[r["item_id"]] for r in both], scope)
    gold_b, pred_b, _, kept_b = _project(both, [b.verdicts[r["item_id"]] for r in both], scope)
    if gold_a != gold_b or kept != kept_b:
        raise FinalStatsError("the two sides do not project onto the same statements")
    k = len(labels)
    g, pa, pb = _codes(gold_a, labels), _codes(pred_a, labels), _codes(pred_b, labels)
    fn = METRICS[metric]
    point_a, point_b = fn(_matrix(g, pa, k)), fn(_matrix(g, pb, k))
    side = SB.build_side(g, {"a": pa, "b": pb}, k, [both[i] for i in kept])
    res = SB.paired(side, fn, names=("a", "b"), resamples=resamples, seed=seed, alpha=alpha)
    right_a, right_b = g == pa, g == pb
    return {**out, "n": int(len(g)), "n_clusters": len(side.groups), "point_a": point_a, "point_b": point_b,
            "delta": point_b - point_a, "lo": res["lo"], "hi": res["hi"], "p_bootstrap": res["p"],
            "only_a_right": int(np.sum(right_a & ~right_b)), "only_b_right": int(np.sum(~right_a & right_b))}


def arm_delta(run: Run, *, version: str, grading: str, metric: str = "balanced_accuracy",
              resamples: int = BOOTSTRAP_RESAMPLES, seed: int = SEED, alpha: float = 0.05) -> dict[str, Any]:
    """The domain gap, scientific minus general, each arm redrawn by its own groups and keeping its own label x
    length counts. Draws scientific then general in every resample through ``src.post_stratified_bootstrap.gap``,
    as the report's T1 (``src.report_final.domain_delta``) does, so both give the same interval."""
    scope = GRADINGS[version][grading][0]
    fn = METRICS[metric]
    sides, points, n = {}, {}, {}
    for arm in FB.ARMS:
        rows = [r for r in version_items(version, run.statement_set) if r["strata"]["arm"] == arm
                and run.verdicts.get(r["item_id"]) is not None]
        gold, pred, labels, kept = _project(rows, [run.verdicts[r["item_id"]] for r in rows], scope)
        k = len(labels)
        g, p = _codes(gold, labels), _codes(pred, labels)
        points[arm] = fn(_matrix(g, p, k)) if len(g) else float("nan")
        n[arm] = int(len(g))
        sides[arm] = SB.build_side(g, {"pred": p}, k, [rows[i] for i in kept]) if len(g) else None
    out = {"version": version, "grading": grading, "metric": metric, "run": run.name,
           "scientific": points["scientific"], "general": points["general"],
           "delta": points["scientific"] - points["general"], "resamples": resamples, "seed": seed, "n": n,
           "statement_set": run.statement_set, "route": route_text(run)}
    if not all(sides.values()):
        nan = float("nan")
        return {**out, "lo": nan, "hi": nan, "p_bootstrap": nan}
    res = SB.gap(sides["scientific"], sides["general"], fn, resamples=resamples, seed=seed, alpha=alpha)
    return {**out, "lo": res["lo"], "hi": res["hi"], "p_bootstrap": res["p"]}


def gap_change(a: Run, b: Run, *, version: str, grading: str, metric: str = "balanced_accuracy",
               resamples: int = BOOTSTRAP_RESAMPLES, seed: int = SEED, alpha: float = 0.05) -> dict[str, Any]:
    """(b's domain gap) − (a's domain gap), each gap scientific minus general. Below zero, b lowers the
    scientific score relative to the general one: that narrows a positive gap of a's and widens a negative one (and a
    change larger than the gap flips its sign), so read it beside both gaps (``gap_a``, ``gap_b``). On the statements
    both runs answered in each half, paired (``post_stratified_bootstrap.paired_gap``): every redraw draws the
    scientific half's groups once and the general half's once, reweights each half to its own label × length
    counts, and scores both runs on them, so what the two runs share cancels."""
    scope = GRADINGS[version][grading][0]
    fn = METRICS[metric]
    sides, n, missing = {}, {}, {"a": 0, "b": 0}
    statement_set = _same_set(a, b)
    for arm in FB.ARMS:
        rows = [r for r in version_items(version, statement_set) if r["strata"]["arm"] == arm]
        missing["a"] += sum(1 for r in rows if a.verdicts.get(r["item_id"]) is None)
        missing["b"] += sum(1 for r in rows if b.verdicts.get(r["item_id"]) is None)
        both = [r for r in rows if a.verdicts.get(r["item_id"]) is not None
                and b.verdicts.get(r["item_id"]) is not None]
        n[arm] = len(both)
        if not both:
            continue
        gold_a, pred_a, labels, kept = _project(both, [a.verdicts[r["item_id"]] for r in both], scope)
        gold_b, pred_b, _, kept_b = _project(both, [b.verdicts[r["item_id"]] for r in both], scope)
        if gold_a != gold_b or kept != kept_b:
            raise FinalStatsError("the two runs do not project onto the same statements")
        sides[arm] = SB.build_side(_codes(gold_a, labels), {"a": _codes(pred_a, labels), "b": _codes(pred_b, labels)},
                                   len(labels), [both[i] for i in kept])
    out: dict[str, Any] = {"version": version, "grading": grading, "metric": metric, "a": a.name, "b": b.name,
                           "n": n, "missing": missing, "resamples": resamples, "seed": seed,
                           "statement_set": statement_set, "route_a": route_text(a), "route_b": route_text(b)}
    if len(sides) < 2:
        nan = float("nan")
        return {**out, "gap_a": nan, "gap_b": nan, "delta": nan, "lo": nan, "hi": nan, "p_bootstrap": nan}
    res = SB.paired_gap(sides["scientific"], sides["general"], fn, names=("a", "b"), resamples=resamples, seed=seed,
                        alpha=alpha)
    return {**out, "gap_a": res["gap_a"], "gap_b": res["gap_b"], "delta": res["point"], "lo": res["lo"],
            "hi": res["hi"], "p_bootstrap": res["p"]}


def coverage(run: Run) -> dict[str, Any]:
    """Statements of the run's statement set (the complete version, or the big pilot) with no prediction
    row, per arm, and rows for statements outside it. A run that leaves either out is partial: its numbers look
    finished and are not."""
    ids = {arm: [r["item_id"] for r in FB.set_items(run.statement_set)[arm]] for arm in FB.ARMS}
    known = {i for v in ids.values() for i in v}
    outside = sorted(i for i in run.verdicts if i not in known)
    return {"unattempted": {arm: sum(1 for i in v if i not in run.verdicts) for arm, v in ids.items()},
            "n_outside": len(outside), "outside": outside[:5]}


def agreement(a: Run, b: Run, *, version: str, group: str = "pooled") -> dict[str, Any]:
    """How many verdicts differ between two runs on the statements both answered: on the three labels, and
    on supported vs. not (the two-class answer)."""
    both = [r["item_id"] for r in version_items(version, _same_set(a, b)) if _in_group(r, group)
            and a.verdicts.get(r["item_id"]) is not None and b.verdicts.get(r["item_id"]) is not None]
    return {"version": version, "group": group, "n": len(both),
            "changed_label": sum(1 for i in both if a.verdicts[i] != b.verdicts[i]),
            "changed_supported_vs_not": sum(1 for i in both if (a.verdicts[i] == "supported")
                                            != (b.verdicts[i] == "supported"))}


def holm(pvalues: Mapping[str, float], alpha: float = 0.05) -> dict[str, dict[str, Any]]:
    """Holm's step-down correction: sorted from the smallest p, the i-th (from 0) must be below
    alpha / (m - i); the first that is not, and every larger one, fail. Adjusted p-values are the running
    maximum of (m - i) * p, capped at 1. Note: not applied to the final benchmark (no correction for
    multiple comparisons); kept so one can be reinstated."""
    items = sorted(((name, p) for name, p in pvalues.items() if p == p), key=lambda x: x[1])
    m = len(items)
    out: dict[str, dict[str, Any]] = {}
    running, failed = 0.0, False
    for i, (name, p) in enumerate(items):
        running = max(running, min(1.0, (m - i) * p))
        passes = (not failed) and p < alpha / (m - i)
        failed = failed or not passes
        out[name] = {"p": p, "p_holm": running, "passes": passes, "rank": i + 1, "threshold": alpha / (m - i)}
    for name, p in pvalues.items():
        if p != p:
            out[name] = {"p": p, "p_holm": float("nan"), "passes": False, "rank": None, "threshold": None}
    return out


def to_json(obj: Any) -> str:
    return json.dumps(obj, indent=2, default=lambda o: asdict(o) if hasattr(o, "__dataclass_fields__") else str(o))


# ---------------------------------------------------------------------------------------
# the final-benchmark branch of the analysis modules (domain_delta, replicate_delta_ci,
# critic_vs_first_pass): each hands a final-benchmark run here and keeps its own path otherwise
# ---------------------------------------------------------------------------------------
def is_final_run(predictions: Path, manifest_dir: Path = Path("manifest")) -> bool:
    """Was the run behind this predictions file made on a final-benchmark item file, the complete version's or
    the big pilot's (by its manifest)? The final-benchmark pilot's runs are not read here."""
    rid = run_id_from_predictions(Path(predictions))
    manifest = manifest_dir / f"{rid}.json" if rid else None
    if manifest is None or not manifest.exists():
        return False
    items_path = json.loads(manifest.read_text(encoding="utf-8")).get("items_path")
    return FB.statement_set_of(items_path) in SET_TITLES


def _num(x: Any, spec: str = ".3f") -> str:
    return "—" if x is None or x != x else format(x, spec)


def p_text(p: float | None, resamples: int = BOOTSTRAP_RESAMPLES) -> str:
    """A two-sided bootstrap p-value to four decimals. p = 2 × (share of redraws on the far side of 0), so
    with no redraw there p is 0, which only says it is below the smallest non-zero value, 2 / resamples: shown as
    ``< 0.0002`` at 10,000 redraws, never as ``0.0000``."""
    if p is None or p != p:
        return "—"
    if p == 0.0:
        return f"< {2 / resamples:.4f}"
    return f"{p:.4f}"


def _fmt_delta(d: Mapping[str, Any]) -> str:
    if d["delta"] != d["delta"]:
        return "—"
    return f"{d['delta']:+.3f} [{_num(d['lo'], '+.3f')}, {_num(d['hi'], '+.3f')}]"


def require_complete(run: Run, *, allow_partial: bool = False) -> str | None:
    """None when the run covers every statement of the complete version; otherwise the reason it is partial.
    With ``allow_partial`` a partial run passes (its missing statements leave every number, counted)."""
    cov = coverage(run)
    if cov["n_outside"]:
        return (f"run {run.name} has {cov['n_outside']} prediction row(s) for statements outside the "
                f"{SET_TITLES[run.statement_set]} (first: {cov['outside']})")
    short = {arm: n for arm, n in cov["unattempted"].items() if n}
    if short and not allow_partial:
        return (f"run {run.name} has no prediction row for {short} statement(s): a half is missing or unfinished. "
                "Give BOTH halves' predictions files (scientific and general), the newest of each; pass "
                "--allow-partial only to inspect a partial run on purpose")
    return None


def render_arm_deltas(run: Run, *, resamples: int = BOOTSTRAP_RESAMPLES, seed: int = SEED) -> tuple[str, list[dict[str, Any]]]:
    """The domain gap on every grading of both versions (on the big pilot, a primary result for a plain detector;
    on the full benchmark, exploratory)."""
    rows, out = [], []
    for version, gradings in GRADINGS.items():
        for grading, (_, words) in gradings.items():
            for metric in METRICS:          # balanced accuracy, macro-F1, accuracy
                d = arm_delta(run, version=version, grading=grading, metric=metric, resamples=resamples, seed=seed)
                out.append(d)
                rows.append(f"| {VERSIONS[version]} | {words} | {metric.replace('_', ' ')} | "
                            f"{d['n']['scientific']:,} / {d['n']['general']:,} | {_num(d['scientific'])} | "
                            f"{_num(d['general'])} | {_fmt_delta(d)} | {p_text(d['p_bootstrap'], resamples)} |")
    # the plain detectors' gaps on the big pilot are the primary results; on the full benchmark nothing is
    primary = ("The plain detectors' gaps on the big pilot are the primary results "
               "(`python -m analysis.final_benchmark_main`); everything else here is exploratory, with no correction "
               "for multiple comparisons." if run.statement_set == "bigpilot" else
               "Exploratory: the paper reports the big pilot, where the plain detectors' gaps are the primary results "
               "(`python -m analysis.final_benchmark_main`); no correction for multiple comparisons.")
    text = "\n".join([
        f"# The domain gap, {SET_TITLES[run.statement_set]} — run {run.name}", "",
        "Scientific minus general, each arm redrawn by its own groups and keeping its own label × length counts "
        f"(the arms are different statements; post-stratified cluster bootstrap, {resamples:,} resamples, seed {seed}). "
        f"{primary} Scores run from 0 to 1.", "",
        f"Route: {route_text(run)}."
        + (f" Reused: the answers of {', '.join(f'`{r}`' for r in run.cut_from)}, made on the full "
           "benchmark, cut to the big pilot's statements." if run.cut_from else ""),
        "",
        "| version | grading | score | statements (sci. / gen.) | scientific | general | difference [95% CI] | "
        "p (bootstrap) |", "|---|---|---|---|---|---|---|---|", *rows, ""])
    return text, out


def render_paired(a: Run, b: Run, *, resamples: int = BOOTSTRAP_RESAMPLES, seed: int = SEED,
                  names: tuple[str, str] = ("A", "B")) -> tuple[str, list[dict[str, Any]]]:
    """Two runs on the same statements, paired: every grading of both versions, per arm and pooled, and how
    many verdicts differ between them."""
    rows, out = [], []
    for version, gradings in GRADINGS.items():
        for grading, (_, words) in gradings.items():
            for group in GROUPS:
                for metric in METRICS:          # balanced accuracy, macro-F1, accuracy
                    d = paired_delta(a, b, version=version, grading=grading, group=group, metric=metric,
                                     resamples=resamples, seed=seed)
                    out.append(d)
                    rows.append(f"| {VERSIONS[version]} | {words} | {group} | {metric.replace('_', ' ')} | {d['n']:,} | "
                                f"{_num(d['point_a'])} | {_num(d['point_b'])} | {_fmt_delta(d)} | "
                                f"{p_text(d['p_bootstrap'], resamples)} | {d['only_a_right']} / {d['only_b_right']} | "
                                f"{d['missing']['a']} / {d['missing']['b']} |")
    agree_rows = []
    for version in GRADINGS:
        for group in GROUPS:
            ag = agreement(a, b, version=version, group=group)
            out.append({"agreement": ag})
            share = (lambda x: f"{x:,} ({100 * x / ag['n']:.1f}%)" if ag["n"] else "—")
            agree_rows.append(f"| {VERSIONS[version]} | {group} | {ag['n']:,} | {share(ag['changed_label'])} | "
                              f"{share(ag['changed_supported_vs_not'])} |")
    statement_set = _same_set(a, b)
    cut = [f"{label} reuses {', '.join(f'`{r}`' for r in run.cut_from)} (made on the full benchmark, cut to the big "
           "pilot's statements)" for label, run in zip(names, (a, b)) if run.cut_from]
    text = "\n".join([
        f"# Paired comparison, {SET_TITLES[statement_set]} — {names[1]} minus {names[0]}", "",
        f"{names[0]} = run {a.name}; {names[1]} = run {b.name}. Each resample draws ONE set of groups, reweights it "
        "once so every arm × label × length band keeps its real count, and scores both runs on it (post-stratified "
        f"cluster bootstrap, {resamples:,} resamples, seed {seed}); each run's missing answers leave the comparison, so "
        "both are scored on the statements both answered. *Only one right* counts the statements one run got right "
        f"and the other wrong ({names[0]} / {names[1]}). Scores run from 0 to 1. Exploratory: the primary "
        "results are the plain detectors' domain gaps"
        + (" on the big pilot." if statement_set == "bigpilot" else " on the big pilot, which the paper reports."),
        "", f"Routes: {names[0]} {route_text(a)}; {names[1]} {route_text(b)}."
        + (" " + "; ".join(cut) + "." if cut else ""), "",
        f"| version | grading | group | score | n | {names[0]} | {names[1]} | difference [95% CI] | p (bootstrap) | "
        f"only one right | missing ({names[0]} / {names[1]}) |", "|---|---|---|---|---|---|---|---|---|---|---|",
        *rows, "",
        "## Verdicts that differ between the two runs", "",
        "On the statements both answered: any of the three labels, and supported vs. not (the two-class answer).", "",
        "| version | group | both answered | different label | different supported vs. not |",
        "|---|---|---|---|---|", *agree_rows, ""])
    return text, out


def refuse_binary_only(records: Sequence[Mapping[str, Any]], where: str) -> None:
    """Stop a three-class analysis handed statements that carry only a two-class label (CAP's answers, in the
    final matched benchmark): graded on three classes they would silently count as wrong. Item records carry
    the binary-only marker; prediction rows carry ``gold_3class`` None."""
    from src.schema import is_binary_only

    n = sum(1 for r in records if is_binary_only(r) or ("gold_3class" in r and r["gold_3class"] is None))
    if n:
        raise ValueError(
            f"{where}: {n} statement(s) carry only a two-class label (CAP, final matched benchmark), and this "
            "module grades three classes. Use the final-benchmark branch: analysis.domain_delta, "
            "analysis.replicate_delta_ci or analysis.critic_vs_first_pass with both halves' predictions files, "
            "or analysis.final_benchmark_main.")
