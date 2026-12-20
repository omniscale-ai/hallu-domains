"""The comparisons named in advance, on the big pilot (the main list) and the full final benchmark.

The study asks one main question, the domain gap, so the primary results are the plain detectors' domain gaps.
Every other comparison is exploratory: reported with its interval and p-value, never called "significant". No
correction for multiple comparisons is applied.

    primary      the domain gap (scientific minus general) of each model's plain detector in two-label balanced
                 accuracy on the three-class version (supported vs. unsupported, every statement; CAP left out, so
                 the halves are matched on all three labels)
    exploratory  the same plain gaps on the three-class headline (three-class balanced accuracy) and on the complete
                 version's two-class score: the earlier primaries, kept as checks
    exploratory  each configuration against the same model's plain detector, both arms together, on the
                 three-class headline, paired on the statements both answered
    exploratory  each configuration's domain gap minus its plain detector's (does it narrow the gap?), on the
                 three-class headline, paired (``final_benchmark_stats.gap_change``)
    exploratory  every other model against Sonnet 5.5 (``REFERENCE_MODEL``), plain detectors, both versions, paired
    exploratory  (Section 5.1) each configuration against its plain detector on the complete version too, in
                 two-label balanced accuracy and in accuracy (H5 is tested on the former); and on all three scores,
                 (b) the claim-fix wrapper minus the plain wrapper, (c) each of our four constructions (``OURS``)
                 minus each RefChecker variant (``REFCHECKERS``)
    exploratory  (Section 5.3) each configuration's gap change on the complete version too (two-label balanced
                 accuracy and accuracy), and every other model's plain domain gap minus Sonnet 5.5's, on all three
                 scores (kind "gap change", ``"between": "models"``)

The list is built from ``CONFIGURATIONS`` and may change: add or remove a model or configuration there and the list
follows. With no correction, adding or removing a comparison changes no other comparison's numbers. The grid is
Sonnet 5.5 and GPT-6 Luna in seven configurations each and Opus 5.5 plain only, which gives 3 primary and 188
exploratory comparisons: the six earlier primaries (now checks), 16 plain-vs-configuration and model-vs-model
comparisons, 12 gap changes on the three-class headline, Section 5.1's 24 complete-version and 54 (b)/(c)
comparisons, Section 5.2's 18 (GPT-6 Luna minus Sonnet 5.5 in each construction), Section 5.3's 30 (24 complete-version gap changes, 6 differences between
plain domain gaps) and the reported score's 24 gap changes and 4 differences between plain gaps (balanced accuracy
and accuracy). The p-values are two-sided bootstrap p-values from the same redraws as the intervals
(``analysis.final_benchmark_stats``, the post-stratified cluster bootstrap). A comparison whose runs do not exist
yet is marked "not run yet" and has no number.

The paper reports the big pilot (``items/items_final_bigpilot_*``, 479 + 491 statements).
``MAIN_LIST`` is the big pilot's list: the plain detectors' domain gaps there are the primary results, everything else
exploratory. ``FULL_LIST`` is the same list on the full benchmark, kept working, with nothing primary: every domain gap
there is exploratory (ids ``exploratory:<model>:<score>:domain_gap``, the score ``three_class_two_label``,
``three_class`` or ``complete``; on the big pilot the first is ``primary:<model>:three_class_two_label``). Every
comparison names the route each side's answers came from.

``BIGPILOT_RUNS`` is the main registry, ``FINAL_RUNS`` the full benchmark's: fill in each configuration's run ids
(scientific half, general half) as its run lands. A run reused on the big pilot (``src.bigpilot_reuse``) is registered
with ``"cut": True``: its files were made on the full benchmark and are cut to the big pilot's statements, every one
required once. ``"mixed_routes": True`` lets one model's answers come through two routes (the claim-fix continuation on
the API). The summary-graph configurations come from the summary-graph runner, whose predictions sit in
``results/summary_graph/``; give their paths with ``predictions_dir``.

The configurations switched to the lenient + list prompt
(``src.final_benchmark.LENIENT_OF``) must be registered with it: ``<model>:plain`` is condition AN (no longer A)
and ``<model>:rationale`` is ARN (no longer AR). A run of any other condition registered there is refused,
read off its prediction rows (``REGISTERED_CONDITION``).

    python -m analysis.final_benchmark_main                 # the big pilot's list; prints, writes nothing
    python -m analysis.final_benchmark_main --full-benchmark   # the full benchmark's (nothing primary)
    python -m analysis.final_benchmark_main --json-out results/comparisons/final_benchmark_main.json
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any, Final, Iterable

from analysis.final_benchmark_stats import (GRADINGS, SET_TITLES, VERSIONS, FinalStatsError, Run, arm_delta,
                                            gap_change, load_run, p_text, paired_delta, route_text)
from src import final_benchmark as FB
from src.bigpilot_reuse import REUSED
from src.prompting import REFCHECKER_CONDITION
from src.artifacts import configure_console
from src.score import BOOTSTRAP_RESAMPLES, SEED

__all__ = ["BIGPILOT_RUNS", "CONFIGURATIONS", "FINAL_RUNS", "FULL_LIST", "LUNA_BIGPILOT_RUNS", "MAIN_LIST", "OURS",
           "REFCHECKERS", "SONNET55_API_BIGPILOT_RUNS", "evaluate"]

#: The grid's configurations, in its order: the plain detector first.
_SEVEN: Final[list[tuple[str, str]]] = [
    ("plain", "plain"), ("wrapper", "+ RefChecker wrapper"), ("wrapper_claim_fix", "+ RefChecker wrapper (claim fix)"),
    ("rationale", "+ rationale"), ("critic", "+ rationale + critic"),
    ("summary_graph_doc", "+ summary graph + document"), ("briefs", "+ briefs")]
#: model -> its configurations. Opus 5.5 runs the plain detector only. Edit here to add or remove a comparison:
#: every model needs "plain" first (its domain gap and its baseline).
CONFIGURATIONS: Final[dict[str, list[tuple[str, str]]]] = {
    "sonnet55": list(_SEVEN),
    "luna": list(_SEVEN),
    "opus55": [("plain", "plain")],
}
MODEL_NAMES: Final[dict[str, str]] = {"sonnet55": "Sonnet 5.5", "luna": "GPT-6 Luna", "opus55": "Opus 5.5"}
#: The model every other model's plain detector is compared with.
REFERENCE_MODEL: Final[str] = "sonnet55"

#: The full benchmark's registry: "<model>:<configuration>" -> {"run_ids": (scientific, general)} and, for a run made
#: outside src.run (the summary graph), "predictions_dir" and "no_manifest": True. It holds three runs, all on the
#: Claude Code CLI. The full benchmark's results are not reported: no new run is expected here, and its list
#: (``FULL_LIST``) calls nothing primary.
FINAL_RUNS: Final[dict[str, dict[str, Any]]] = {
    "sonnet55:plain": {"run_ids": ("20261014T040709Z_condAN_effort_high", "20261014T042818Z_condAN_effort_high")},
    "opus55:plain": {"run_ids": ("20261013T235118Z_condAN_effort_high", "20261014T040201Z_condAN_effort_high")},
    "sonnet55:wrapper": {"run_ids": ("20261015T013154Z_condRC_effort_high", "20261015T035201Z_condRC_effort_high")},
}
#: The big pilot's registry, the main one: the three runs reused from the full benchmark
#: (``src.bigpilot_reuse.REUSED``, cut to the big pilot's statements: ``"cut": True``). Every other
#: configuration is "not run yet" until registered (its newest predictions file per half). The claim-fix wrapper
#: is registered with its three files (the paused CLI run's two, cut, and the
#: continuation's general file), ``"cut": True`` and, if the continuation ran on the API, ``"mixed_routes": True``.
#: ``"reask"`` (from ``REUSED[key]["reasked"]``) names runs whose answers replace the run's refusals.
_REUSED_RUNS: Final[dict[str, dict[str, Any]]] = {
    key: {"run_ids": tuple(spec["run_ids"]), "cut": True,
          **({"reask": tuple(spec["reasked"])} if spec.get("reasked") else {})}
    for key, spec in REUSED.items()
}
#: GPT-6 Luna's seven big-pilot runs, run 1 each, on OpenAI's API (each half checked with
#: ``python -m src.final_benchmark --check-run`` against its own cache: 970 of 970 rows). ``cache_dir`` is
#: the run's own cache, for that check (``analysis.effect_of_constructions`` runs it); the summary graph's ``record``
#: is its runner's run record (the judges' effort, its cache check).
LUNA_BIGPILOT_RUNS: Final[dict[str, dict[str, Any]]] = {
    "luna:plain": {"run_ids": ("20261030T000738Z_condAN_effort_high", "20261030T000851Z_condAN_effort_high"),
                   "cache_dir": "cache_run1_final_bigpilot_luna_effort_high_lenient2"},
    "luna:wrapper": {"run_ids": ("20261030T001818Z_condRC_effort_high", "20261030T002011Z_condRC_effort_high"),
                     "cache_dir": "cache_run1_final_bigpilot_luna_refchecker_joint5_effort_high"},
    "luna:wrapper_claim_fix": {"run_ids": ("20261030T002237Z_condRC_effort_high", "20261030T002436Z_condRC_effort_high"),
                               "cache_dir": "cache_run1_final_bigpilot_luna_refchecker_joint5ctx_effort_high"},
    "luna:rationale": {"run_ids": ("20261030T002658Z_condARN_effort_xhigh", "20261030T003412Z_condARN_effort_xhigh"),
                       "cache_dir": "cache_run1_final_bigpilot_luna_effort_xhigh_rationale_lenient2"},
    "luna:critic": {"run_ids": ("20261030T004009Z_condACN_effort_xhigh", "20261030T004142Z_condACN_effort_xhigh"),
                    "cache_dir": "cache_run1_final_bigpilot_luna_effort_xhigh_critic_lenient2"},
    "luna:summary_graph_doc": {
        "run_ids": ("20261030T004320Z_condSGD_effort_high", "20261030T004734Z_condSGD_effort_high"),
        "predictions_dir": "results/summary_graph", "no_manifest": True,
        "record": "results/summary_graph/summarygraph_v2_final_bigpilot_gpt_6_luna_effort_medium_run1_run.json"},
    "luna:briefs": {"run_ids": ("20261030T010412Z_condBRN_effort_xhigh", "20261030T010534Z_condBRN_effort_xhigh"),
                    "cache_dir": "cache_run1_final_bigpilot_luna_effort_xhigh_briefs_lenient2"},
}
#: Sonnet 5.5's five remaining big-pilot runs, run 1 each, on the Anthropic API, made on another machine (every half
#: 970 of 970 rows, prompts byte-identical to GPT-6 Luna's and the paused CLI claim-fix run's). Their caches and logs
#: are the six caches/cache_run1_final_bigpilot_sonnet55api_* (gitignored) and logs/*sonnet55api*. ``cache_dir`` is each run's own
#: cache, for Section 5.1's run check. The claim fix is the paused CLI run's two files, cut, plus the API continuation's
#: general file (the 451 of results/subsets/claimfix_bigpilot_continuation_ids_general.jsonl); its ``cache_dir`` is the
#: continuation's, the only part with new calls (``src.final_benchmark.check_run`` checks only the rows of files made
#: on the big pilot against a cache, as the continuation driver's own check did).
#: Its briefs mix two routes at the brief stage: 981 of 1,565 seeded from briefs_final_pilot_sonnet55_run1 (the same
#: model through another route counts as the writer).
SONNET55_API_BIGPILOT_RUNS: Final[dict[str, dict[str, Any]]] = {
    "sonnet55:wrapper_claim_fix": {
        "run_ids": ("20261015T040127Z_condRC_effort_high", "20261015T044639Z_condRC_effort_high",
                    "20261109T211731Z_condRC_effort_high"),
        "cut": True, "mixed_routes": True,
        "cache_dir": "cache_run1_final_bigpilot_sonnet55api_refchecker_joint5ctx_effort_high_continuation"},
    "sonnet55:rationale": {
        "run_ids": ("20261109T212033Z_condARN_effort_xhigh", "20261109T212303Z_condARN_effort_xhigh"),
        "cache_dir": "cache_run1_final_bigpilot_sonnet55api_effort_xhigh_rationale_lenient2"},
    "sonnet55:critic": {
        "run_ids": ("20261109T213130Z_condACN_effort_xhigh", "20261109T213228Z_condACN_effort_xhigh"),
        "cache_dir": "cache_run1_final_bigpilot_sonnet55api_effort_xhigh_critic_lenient2"},
    "sonnet55:summary_graph_doc": {
        "run_ids": ("20261109T233213Z_condSGD_effort_high", "20261109T233449Z_condSGD_effort_high"),
        "predictions_dir": "results/summary_graph", "no_manifest": True,
        "record": ("results/summary_graph/"
                   "summarygraph_v2_final_bigpilot_claude_sonnet_5_5_api_effort_medium_run1_run.json")},
    "sonnet55:briefs": {
        "run_ids": ("20261109T234039Z_condBRN_effort_xhigh", "20261109T234129Z_condBRN_effort_xhigh"),
        "cache_dir": "cache_run1_final_bigpilot_sonnet55api_effort_xhigh_briefs_lenient2"},
}
BIGPILOT_RUNS: Final[dict[str, dict[str, Any]]] = {**_REUSED_RUNS, **LUNA_BIGPILOT_RUNS, **SONNET55_API_BIGPILOT_RUNS}

_VERSIONS: Final[tuple[tuple[str, str], ...]] = (("three_class", "headline"), ("complete", "two_class"))
#: Section 5.1: the complete version's two scores, (version, grading, metric, id suffix). The paper
#: reports the complete version's two-label balanced accuracy; its accuracy is prepared beside it.
_COMPLETE_SCORES: Final[tuple[tuple[str, str, str, str], ...]] = (
    ("complete", "two_class", "balanced_accuracy", ""), ("complete", "two_class", "accuracy", ":accuracy"))
_ALL_SCORES: Final[tuple[tuple[str, str, str, str], ...]] = (
    ("three_class", "headline", "balanced_accuracy", ""), *_COMPLETE_SCORES)
#: the score the comparisons between the halves are tested and reported on: two labels
#: (supported vs. unsupported) on the three-class version, where CAP is out and the halves are matched on all three
#: labels. (version, grading, metric, id token).
_TWO_LABEL_THREE_CLASS_SCORES: Final[tuple[tuple[str, str, str, str], ...]] = (
    ("three_class", "two_class_all", "balanced_accuracy", "three_class_two_label"),
    ("three_class", "two_class_all", "accuracy", "three_class_two_label:accuracy"))
#: the plain detectors' domain gaps: (version, grading, id token, primary on the big pilot). The first two were the
#: earlier primaries; the primary is now two-label balanced accuracy on the three-class version.
_DOMAIN_GAPS: Final[tuple[tuple[str, str, str, bool], ...]] = (
    ("three_class", "two_class_all", "three_class_two_label", True),
    ("three_class", "headline", "three_class", False),
    ("complete", "two_class", "complete", False))
#: Section 5.1's exploratory question (c): our four constructions, each against each RefChecker variant
OURS: Final[tuple[str, ...]] = ("rationale", "critic", "briefs", "summary_graph_doc")
REFCHECKERS: Final[tuple[str, ...]] = ("wrapper", "wrapper_claim_fix")


def _score_words(version: str, grading: str, metric: str) -> str:
    return f"{VERSIONS[version]}, {GRADINGS[version][grading][1]}" + (", accuracy" if metric == "accuracy" else "")


def _main_list(primary: bool = True) -> list[dict[str, Any]]:
    """The list. ``primary=False`` (the full benchmark's): the same comparisons, every domain gap exploratory."""
    out = []
    for model in CONFIGURATIONS:
        for version, grading, token, is_primary in _DOMAIN_GAPS:
            first = primary and is_primary
            out.append({"id": f"primary:{model}:{token}" if first else f"exploratory:{model}:{token}:domain_gap",
                        "tier": "primary" if first else "exploratory", "kind": "domain gap", "model": model,
                        "run": f"{model}:plain", "version": version, "grading": grading,
                        "label": f"domain gap, {MODEL_NAMES[model]} plain, {VERSIONS[version]}, "
                                 f"{GRADINGS[version][grading][1]}"})
    for model, configs in CONFIGURATIONS.items():
        for key, name in configs:
            if key == "plain":
                continue
            out.append({"id": f"exploratory:{model}:{key}", "tier": "exploratory", "kind": "configuration vs plain",
                        "model": model, "a": f"{model}:plain", "b": f"{model}:{key}", "version": "three_class",
                        "grading": "headline", "label": f"{MODEL_NAMES[model]} {name} minus plain, three-class headline"})
    # Section 5.1 (H5): the same on the complete version, in two-label balanced accuracy and in accuracy
    for model, configs in CONFIGURATIONS.items():
        for key, name in configs:
            if key == "plain":
                continue
            for version, grading, metric, suffix in _COMPLETE_SCORES:
                out.append({"id": f"exploratory:{model}:{key}:complete{suffix}", "tier": "exploratory",
                            "kind": "configuration vs plain", "model": model, "a": f"{model}:plain",
                            "b": f"{model}:{key}", "version": version, "grading": grading, "metric": metric,
                            "label": f"{MODEL_NAMES[model]} {name} minus plain, "
                                     f"{_score_words(version, grading, metric)}"})
    # Section 5.1, exploratory (b): RefChecker's checker shown the whole statement (the claim fix) minus RefChecker;
    # (c): each of our four constructions minus each RefChecker variant. Neither has an expectation.
    for model, configs in CONFIGURATIONS.items():
        names = dict(configs)
        pairs = [("wrapper_claim_fix", "wrapper", "statement context vs RefChecker")]
        pairs += [(ours, rc, "construction vs RefChecker") for ours in OURS for rc in REFCHECKERS]
        for b, a, kind in pairs:
            if a not in names or b not in names:
                continue
            for version, grading, metric, suffix in _ALL_SCORES:
                out.append({"id": f"exploratory:{model}:{b}_vs_{a}:{version}{suffix}", "tier": "exploratory",
                            "kind": kind, "model": model, "a": f"{model}:{a}", "b": f"{model}:{b}",
                            "version": version, "grading": grading, "metric": metric,
                            "label": f"{MODEL_NAMES[model]} {names[b]} minus {names[a]}, "
                                     f"{_score_words(version, grading, metric)}"})
    # Does a configuration narrow (or widen) its model's domain gap? Its gap minus the plain detector's.
    for model, configs in CONFIGURATIONS.items():
        for key, name in configs:
            if key == "plain":
                continue
            out.append({"id": f"exploratory:{model}:{key}:gap_change", "tier": "exploratory", "kind": "gap change",
                        "model": model, "a": f"{model}:plain", "b": f"{model}:{key}", "version": "three_class",
                        "grading": "headline",
                        "label": f"{MODEL_NAMES[model]} {name}: its domain gap minus plain's, three-class headline"})
    for model in CONFIGURATIONS:
        if model == REFERENCE_MODEL:
            continue
        for version, grading in _VERSIONS:
            out.append({"id": f"exploratory:{model}_vs_{REFERENCE_MODEL}:{version}", "tier": "exploratory",
                        "kind": "model vs model", "a": f"{REFERENCE_MODEL}:plain", "b": f"{model}:plain",
                        "version": version, "grading": grading,
                        "label": f"{MODEL_NAMES[model]} minus {MODEL_NAMES[REFERENCE_MODEL]}, plain, "
                                 f"{GRADINGS[version][grading][1]}"})
    # Section 5.2 (H1): every other model minus the reference model in each construction both run, on
    # the three-class headline and the complete version's two-label balanced accuracy and accuracy (the plain
    # detectors are the "model vs model" comparisons above). ``analysis.overall_model_comparison`` writes them
    # stronger minus weaker and checks each is exactly the negative of these.
    for model, configs in CONFIGURATIONS.items():
        if model == REFERENCE_MODEL:
            continue
        shared = dict(CONFIGURATIONS[REFERENCE_MODEL])
        for key, name in configs:
            if key == "plain" or key not in shared:
                continue
            for version, grading, metric, suffix in _ALL_SCORES:
                cid = f"exploratory:{model}_vs_{REFERENCE_MODEL}:{key}:{version}{suffix}"
                out.append({"id": cid, "tier": "exploratory", "kind": "model vs model, same configuration",
                            "a": f"{REFERENCE_MODEL}:{key}", "b": f"{model}:{key}", "version": version,
                            "grading": grading, "metric": metric,
                            "label": f"{MODEL_NAMES[model]} minus {MODEL_NAMES[REFERENCE_MODEL]}, {name}, "
                                     f"{_score_words(version, grading, metric)}"})
    # Section 5.3 (the domain gap): each configuration's gap change on the complete version too, in
    # two-label balanced accuracy and in accuracy (the first gap changes are the three-class headline's); and every
    # other model's plain domain gap minus the reference model's, on all three scores (kind "gap change",
    # ``"between": "models"``).
    # ``analysis.domain_gap_section`` writes those stronger minus weaker and checks each against these.
    for model, configs in CONFIGURATIONS.items():
        for key, name in configs:
            if key == "plain":
                continue
            for version, grading, metric, suffix in _COMPLETE_SCORES:
                out.append({"id": f"exploratory:{model}:{key}:gap_change:complete{suffix}", "tier": "exploratory",
                            "kind": "gap change", "model": model, "a": f"{model}:plain", "b": f"{model}:{key}",
                            "version": version, "grading": grading, "metric": metric,
                            "label": f"{MODEL_NAMES[model]} {name}: its domain gap minus plain's, "
                                     f"{_score_words(version, grading, metric)}"})
    for model in CONFIGURATIONS:
        if model == REFERENCE_MODEL:
            continue
        for version, grading, metric, suffix in _ALL_SCORES:
            out.append({"id": f"exploratory:{model}_vs_{REFERENCE_MODEL}:plain:gap_change:{version}{suffix}",
                        "tier": "exploratory", "kind": "gap change", "between": "models",
                        "a": f"{REFERENCE_MODEL}:plain", "b": f"{model}:plain", "version": version,
                        "grading": grading, "metric": metric,
                        "label": f"{MODEL_NAMES[model]} plain's domain gap minus {MODEL_NAMES[REFERENCE_MODEL]} "
                                 f"plain's, {_score_words(version, grading, metric)}"})
    # The same gap changes and differences between plain gaps on the score Section 5.3 reports,
    # two labels on the three-class version (balanced accuracy, and accuracy prepared beside it)
    for model, configs in CONFIGURATIONS.items():
        for key, name in configs:
            if key == "plain":
                continue
            for version, grading, metric, token in _TWO_LABEL_THREE_CLASS_SCORES:
                out.append({"id": f"exploratory:{model}:{key}:gap_change:{token}", "tier": "exploratory",
                            "kind": "gap change", "model": model, "a": f"{model}:plain", "b": f"{model}:{key}",
                            "version": version, "grading": grading, "metric": metric,
                            "label": f"{MODEL_NAMES[model]} {name}: its domain gap minus plain's, "
                                     f"{_score_words(version, grading, metric)}"})
    for model in CONFIGURATIONS:
        if model == REFERENCE_MODEL:
            continue
        for version, grading, metric, token in _TWO_LABEL_THREE_CLASS_SCORES:
            out.append({"id": f"exploratory:{model}_vs_{REFERENCE_MODEL}:plain:gap_change:{token}",
                        "tier": "exploratory", "kind": "gap change", "between": "models",
                        "a": f"{REFERENCE_MODEL}:plain", "b": f"{model}:plain", "version": version,
                        "grading": grading, "metric": metric,
                        "label": f"{MODEL_NAMES[model]} plain's domain gap minus {MODEL_NAMES[REFERENCE_MODEL]} "
                                 f"plain's, {_score_words(version, grading, metric)}"})
    return out


#: The big pilot's list, the main one (primary results there); the full benchmark's, nothing primary.
MAIN_LIST: Final[list[dict[str, Any]]] = _main_list()
FULL_LIST: Final[list[dict[str, Any]]] = _main_list(primary=False)
assert len({c["id"] for c in MAIN_LIST}) == len(MAIN_LIST), "two comparisons share an id"
assert len({c["id"] for c in FULL_LIST}) == len(FULL_LIST), "two comparisons share an id"
#: statement set -> (its list, its registry)
LISTS: Final[dict[str, tuple[list[dict[str, Any]], dict[str, dict[str, Any]]]]] = {
    "bigpilot": (MAIN_LIST, BIGPILOT_RUNS), "final": (FULL_LIST, FINAL_RUNS)}


def _load(key: str, runs: dict[str, Any], statement_set: str = "bigpilot") -> Run | None:
    spec = runs.get(key)
    if spec is None:
        return None
    folder = Path(spec.get("predictions_dir", "results/predictions"))
    paths = [folder / f"predictions_{rid}.jsonl" for rid in spec["run_ids"]]
    # Checked before either branch, so a run registered without a manifest is checked too
    expected = REGISTERED_CONDITION.get(key.split(":", 1)[-1])
    if expected is not None:
        _require_condition(key, paths, expected)
    if spec.get("no_manifest"):
        # No manifest to read the statement set off, so the list's own; a row outside it is refused
        wanted = {r["item_id"]: arm for arm in FB.ARMS for r in FB.set_items(statement_set)[arm]}
        verdicts: dict[str, Any] = {}
        routes: dict[str, dict[str, int]] = {}
        for path in paths:
            for line in path.read_text(encoding="utf-8").splitlines():
                if line.strip():
                    row = json.loads(line)
                    if row["item_id"] in verdicts:
                        raise FinalStatsError(f"{path}: {row['item_id']} twice")
                    if row["item_id"] not in wanted:
                        raise FinalStatsError(f"{key}: {path.name} holds {row['item_id']}, which is not a statement "
                                              f"of the {SET_TITLES[statement_set]}")
                    pred = row.get("pred_3class")
                    verdicts[row["item_id"]] = pred if pred in ("supported", "contradicted", "not_mentioned") else None
                    counts = routes.setdefault(wanted[row["item_id"]], {})
                    counts[str(row.get("model"))] = counts.get(str(row.get("model")), 0) + 1
                    # A summary-graph run on the final benchmark is judged by the lenient + list judges
                    if key.split(":", 1)[-1].startswith("summary_graph") and row.get("judge_prompt") != "lenient":
                        raise FinalStatsError(
                            f"{key}: {path.name} was judged with the {row.get('judge_prompt') or 'original'} "
                            f"judge prompt, but this configuration's judges are the lenient + list prompt's")
        return Run(name=key, run_ids=tuple(spec["run_ids"]), verdicts=verdicts, statement_set=statement_set,
                   routes=routes)
    return load_run(paths, name=key, statement_set=statement_set, cut=bool(spec.get("cut")),
                    allow_routes=bool(spec.get("mixed_routes")),
                    reask=[folder / f"predictions_{rid}.jsonl" for rid in spec.get("reask", ())])


#: configuration -> the condition a run registered under it must be. Every configuration runs the
#: lenient + list prompt (src.final_benchmark.LENIENT_OF), except the RefChecker wrapper, which keeps RefChecker's own
#: prompts (RC). The summary graph's runs are checked by their judge prompt instead (``_load``).
REGISTERED_CONDITION: Final[dict[str, str]] = {
    "plain": FB.PLAIN_CONDITION,
    "rationale": FB.LENIENT_OF["AR"],
    "critic": FB.LENIENT_OF["AC"],
    "briefs": FB.LENIENT_OF["BR"],
    "wrapper": REFCHECKER_CONDITION,
    "wrapper_claim_fix": REFCHECKER_CONDITION,
}


def _require_condition(key: str, paths: list[Path], expected: str) -> None:
    """A run registered under a switched configuration must be its lenient + list condition: an original-prompt
    run (A, AR) registered there would make every comparison it enters silently measure the old prompt."""
    conditions: set[str] = set()
    for path in paths:
        for line in path.read_text(encoding="utf-8").splitlines():
            if line.strip():
                condition = json.loads(line).get("prompt_condition")
                if condition is not None:
                    conditions.add(str(condition))
    if conditions != {expected}:
        what = ("RefChecker's own prompts, unchanged" if expected == REFCHECKER_CONDITION
                else "the lenient + list prompt")
        raise FinalStatsError(f"{key}: its rows are condition {sorted(conditions)}, but this configuration is "
                              f"condition {expected!r} ({what})")


def evaluate(*, runs: dict[str, Any] | None = None, resamples: int = BOOTSTRAP_RESAMPLES,
             seed: int = SEED, statement_set: str = "bigpilot", only: Iterable[str] | None = None
             ) -> list[dict[str, Any]]:
    """Every comparison of the list whose runs exist; the others marked "not run yet". No correction.
    ``statement_set`` picks the list and its registry: the big pilot's (the main one) or the full
    benchmark's (``"final"``, nothing primary). ``only``: these comparison ids alone (an unknown id is refused)."""
    comparisons, registry = LISTS[statement_set]
    if only is not None:
        wanted = set(only)
        unknown = wanted - {c["id"] for c in comparisons}
        if unknown:
            raise FinalStatsError(f"no comparison of the list has the id(s) {sorted(unknown)}")
        comparisons = [c for c in comparisons if c["id"] in wanted]
    runs = registry if runs is None else runs
    needed = None if only is None else {k for c in comparisons for k in (c.get("run"), c.get("a"), c.get("b")) if k}
    loaded = {key: _load(key, runs, statement_set) for key in {*runs} if needed is None or key in needed}
    results = []
    for comp in comparisons:
        res: dict[str, Any] = {**comp, "status": "not run yet"}
        if comp["kind"] == "domain gap":
            run = loaded.get(comp["run"])
            if run is not None:
                res.update(arm_delta(run, version=comp["version"], grading=comp["grading"],
                                     metric=comp.get("metric", "balanced_accuracy"), resamples=resamples,
                                     seed=seed), status="computed")
        elif comp["kind"] == "gap change":
            a, b = loaded.get(comp["a"]), loaded.get(comp["b"])
            if a is not None and b is not None:
                res.update(gap_change(a, b, version=comp["version"], grading=comp["grading"],
                                      metric=comp.get("metric", "balanced_accuracy"), resamples=resamples,
                                      seed=seed), status="computed")
        else:
            a, b = loaded.get(comp["a"]), loaded.get(comp["b"])
            if a is not None and b is not None:
                res.update(paired_delta(a, b, version=comp["version"], grading=comp["grading"], group="pooled",
                                        metric=comp.get("metric", "balanced_accuracy"), resamples=resamples,
                                        seed=seed), status="computed")
        results.append(res)
    return results


def render(results: list[dict[str, Any]], statement_set: str = "bigpilot") -> str:
    head = ("# The big pilot: primary and exploratory comparisons" if statement_set == "bigpilot" else
            "# The full final matched benchmark: exploratory comparisons")
    first = ("The primary results are the plain detectors' domain gaps on the big pilot, named in advance: the study's "
             "main question, on the statement set the paper reports. Every other comparison is exploratory: "
             "read its interval, and do not call it significant."
             if statement_set == "bigpilot" else
             "The paper reports the big pilot: on the full benchmark every comparison is exploratory, the plain "
             "detectors' domain gaps included (`python -m analysis.final_benchmark_main` gives the big pilot's list, "
             "the primary results with it). Read each interval, and do not call a difference significant.")
    lines = [head, "",
             first + " No correction for multiple comparisons is applied. Differences are in balanced accuracy (in "
             "accuracy, in percentage points, where the comparison says accuracy), B minus "
             "A (for a domain gap, scientific minus general; for a gap change, the configuration's domain gap minus the "
             "plain detector's: below zero, the configuration lowers the scientific score relative to the general one, "
             "which narrows a positive plain gap and widens a negative one), with 95% intervals of the post-stratified "
             "cluster bootstrap; a paired comparison redraws one set of groups for both sides. *Routes* names where each "
             "side's answers came from (A first, then B).", "",
             "| id | tier | comparison | difference [95% CI] | p (bootstrap) | n | only one side right | routes |",
             "|---|---|---|---|---|---|---|---|"]
    for r in results:
        if r["status"] != "computed":
            lines.append(f"| {r['id']} | {r['tier']} | {r['label']} | not run yet | — | — | — | — |")
            continue
        if r.get("metric") == "accuracy":
            diff = f"{100 * r['delta']:+.1f} pp [{100 * r['lo']:+.1f}, {100 * r['hi']:+.1f}]"
        else:
            diff = f"{r['delta']:+.3f} [{r['lo']:+.3f}, {r['hi']:+.3f}]"
        n = r.get("n", "two arms")
        if isinstance(n, dict):               # a domain gap or a gap change: each half's statements
            n = f"{n['scientific']:,} sci. / {n['general']:,} gen."
        elif isinstance(n, int):
            n = f"{n:,}"
        one = (f"A {r['only_a_right']} / B {r['only_b_right']}" if "only_a_right" in r else "—")
        label = r["label"]
        if r["kind"] == "gap change":      # both gaps beside the change, so its direction is read right
            def gap(x: float) -> str:
                return f"{100 * x:+.1f} pp" if r.get("metric") == "accuracy" else f"{x:+.3f}"
            if r.get("between") == "models":
                label += f" (gap {gap(r['gap_a'])} {r['a']} → {gap(r['gap_b'])} {r['b']})"
            else:
                label += f" (gap {gap(r['gap_a'])} plain → {gap(r['gap_b'])} with it)"
        routes = r["route"] if "route" in r else f"A {r['route_a']} / B {r['route_b']}"
        lines.append(f"| {r['id']} | {r['tier']} | {label} | {diff} | {p_text(r['p_bootstrap'], r['resamples'])} "
                     f"| {n} | {one} | {routes} |")
    return "\n".join(lines) + "\n"


def _main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--resamples", type=int, default=BOOTSTRAP_RESAMPLES)
    parser.add_argument("--seed", type=int, default=SEED)
    parser.add_argument("--full-benchmark", action="store_true",
                        help="the FULL benchmark's list (FINAL_RUNS), every comparison exploratory; the default "
                             "is the big pilot's (BIGPILOT_RUNS), whose plain domain gaps are the primary results")
    parser.add_argument("--json-out", type=Path, default=None, help="also write the results as JSON (only if asked)")
    parser.add_argument("--md-out", type=Path, default=None, help="also write the table as markdown (only if asked)")
    args = parser.parse_args(argv)
    configure_console()      # the table's dashes on a cp1252 console
    statement_set = "final" if args.full_benchmark else "bigpilot"
    results = evaluate(resamples=args.resamples, seed=args.seed, statement_set=statement_set)
    text = render(results, statement_set)
    print(text)
    if args.json_out:
        args.json_out.write_text(json.dumps(results, indent=2, default=str) + "\n", encoding="utf-8")
    if args.md_out:
        args.md_out.write_text(text, encoding="utf-8")
    n_done = sum(r["status"] == "computed" for r in results)
    print(f"{n_done} of {len(results)} computed" + ("" if n_done == len(results) else
          " — the others wait for their runs ("
          + ("BIGPILOT_RUNS" if statement_set == "bigpilot" else "FINAL_RUNS") + ")"))
    return 0


if __name__ == "__main__":
    raise SystemExit(_main())
