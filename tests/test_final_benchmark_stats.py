"""The final matched benchmark's statistics (``analysis/final_benchmark_stats.py``), its list of primary and
exploratory comparisons (``analysis/final_benchmark_main.py``), and the final-benchmark branch of the three
analysis modules (``domain_delta``, ``replicate_delta_ci``, ``critic_vs_first_pass``).

* Holm's step-down correction on known values, including a later p blocked by an earlier failure (kept, but not
  applied to the final benchmark);
* two identical runs differ by exactly 0, interval included; missing answers leave the comparison, counted;
* the domain gap gives the same point and interval as the report's T1 (``report_final.domain_delta``), both
  versions: one seed, one draw order, one number in both places;
* a run is refused when it has no manifest, was made on another item file, repeats a statement, mixes two
  configurations, or misses a half;
* the list follows its rules (built from CONFIGURATIONS, which may change), a comparison whose runs do not exist
  has no number, and nothing is corrected for multiple comparisons;
* each module's old one-file path is untouched (its own tests) and its new branch prints both versions,
  writes only where told, and refuses a final run mixed with another;
* ``replicate_agreement`` refuses CAP's two-class rows instead of grading them on three classes.
"""

from __future__ import annotations

import functools
import json
import random
from pathlib import Path

import pytest

from analysis import final_benchmark_main as FM
from analysis import final_benchmark_stats as FS
from src import report_final as RF
from src.final_benchmark import complete_items
from src.paths import FINAL_BENCHMARK_ITEMS
from src.score import SCOPE_TWO_CLASS

#: The whole full-benchmark runs these tests read are not in every copy of the repository: a copy may hold only a
#: run's rows for the evaluation subset, and then the run's manifest says so ("published_rows"). The tests that need
#: the whole runs skip unless every one of them is whole.
_FULL_RUN_IDS = ("20261013T235118Z_condAN_effort_high", "20261014T040201Z_condAN_effort_high",
                 "20261014T040709Z_condAN_effort_high", "20261014T042818Z_condAN_effort_high",
                 "20261015T013154Z_condRC_effort_high", "20261015T035201Z_condRC_effort_high",
                 "20261015T040127Z_condRC_effort_high", "20261015T044639Z_condRC_effort_high")


def _whole_run(run_id: str) -> bool:
    import json as _json

    root = Path(__file__).resolve().parents[1]
    manifest = root / "manifest" / f"{run_id}.json"
    return ((root / "results" / "predictions" / f"predictions_{run_id}.jsonl").is_file() and manifest.is_file()
            and "published_rows" not in _json.loads(manifest.read_text(encoding="utf-8")))


needs_full_runs = pytest.mark.skipif(not all(_whole_run(r) for r in _FULL_RUN_IDS),
                                     reason="the whole full-benchmark runs are not in this copy of the repository")

REPO = Path(__file__).resolve().parents[1]
#: statements in the complete version, both arms (read off the frozen files, not typed)
N_COMPLETE = sum(len(rows) for rows in complete_items().values())
LABELS = ("supported", "contradicted", "not_mentioned")
RID = {"plain_sci": "20991231T100000Z_condA_effort_high", "plain_gen": "20991231T100001Z_condA_effort_high",
       "other_sci": "20991231T110000Z_condA_effort_high", "other_gen": "20991231T110001Z_condA_effort_high"}


def _verdicts(seed: int, *, skip: int = 0) -> dict[str, str | None]:
    """A synthetic run over the complete version: mostly right, some wrong, ``skip`` answers missing."""
    rng = random.Random(seed)
    out: dict[str, str | None] = {}
    for arm in ("scientific", "general"):
        for item in complete_items()[arm]:
            gold = item["gold_3class"] or ("supported" if item["gold_binary"] == 0 else "contradicted")
            out[item["item_id"]] = gold if rng.random() < 0.7 else rng.choice(LABELS)
    for item_id in list(out)[:skip]:
        out[item_id] = None
    return out


def _write_run(folder: Path, verdicts: dict[str, str | None], rid_sci: str, rid_gen: str, *,
               items: dict[str, Path] | None = None, model: str = "claude-sonnet-5-5-cc",
               condition: str = "A") -> list[Path]:
    """Both halves' predictions files (``folder/pred``) and manifests (``folder/manifest``), in item order,
    as src.run writes them."""
    (folder / "pred").mkdir(parents=True, exist_ok=True)
    (folder / "manifest").mkdir(exist_ok=True)
    paths = []
    for arm, rid in (("scientific", rid_sci), ("general", rid_gen)):
        path = folder / "pred" / f"predictions_{rid}.jsonl"
        with open(path, "w", encoding="utf-8") as fh:
            for item in complete_items()[arm]:
                if item["item_id"] not in verdicts:
                    continue
                pred = verdicts[item["item_id"]]
                fh.write(json.dumps({"item_id": item["item_id"], "pred_3class": pred or "parse_failure",
                                     "parse_status": "tool_call" if pred else "client_error", "model": model,
                                     "prompt_condition": condition, "sub_condition": "effort_high",
                                     "detector": "direct"}) + "\n")
        (folder / "manifest" / f"{rid}.json").write_text(json.dumps({
            "run_id": rid, "items_path": str((items or FINAL_BENCHMARK_ITEMS)[arm]), "model_key": model,
            "prompt_condition": condition, "sub_condition": "effort_high", "detector": "direct"}), encoding="utf-8")
        paths.append(path)
    return paths


@pytest.fixture()
def manifests(tmp_path, monkeypatch):
    """Point the module's run readers at a temporary manifest folder."""
    folder = tmp_path / "manifest"
    folder.mkdir()
    monkeypatch.setattr(FS, "is_final_run", functools.partial(FS.is_final_run, manifest_dir=folder))
    monkeypatch.setattr(FS, "load_run", functools.partial(FS.load_run, manifest_dir=folder))
    return tmp_path


# ── Holm ──────────────────────────────────────────────────────────────────────────────

def test_holm_on_known_values():
    out = FS.holm({"a": 0.001, "b": 0.010, "c": 0.020, "d": 0.300})
    assert [out[k]["passes"] for k in "abcd"] == [True, True, True, False]
    assert [round(out[k]["p_holm"], 6) for k in "abcd"] == [0.004, 0.03, 0.04, 0.3]
    assert [round(out[k]["threshold"], 6) for k in "abcd"] == [0.0125, round(0.05 / 3, 6), 0.025, 0.05]


def test_holm_stops_at_the_first_failure():
    out = FS.holm({"a": 0.04, "b": 0.04, "c": 0.001})
    assert out["c"]["passes"] and not out["a"]["passes"] and not out["b"]["passes"]   # 0.04 < 0.05, still fails
    assert FS.holm({"x": float("nan"), "y": 0.01})["x"]["passes"] is False


# ── paired and domain-gap statistics ─────────────────────────────────────────────────

def test_identical_runs_differ_by_exactly_zero():
    run = FS.Run("a", ("a",), _verdicts(1))
    for version, grading in (("three_class", "headline"), ("complete", "two_class")):
        d = FS.paired_delta(run, FS.Run("b", ("b",), dict(run.verdicts)), version=version, grading=grading,
                            resamples=50)
        assert (d["delta"], d["lo"], d["hi"], d["only_a_right"], d["only_b_right"]) == (0.0, 0.0, 0.0, 0, 0)
        assert d["p_bootstrap"] == 1.0


def test_missing_answers_leave_the_comparison_and_are_counted():
    a = FS.Run("a", ("a",), _verdicts(1))
    b = FS.Run("b", ("b",), _verdicts(2, skip=25))
    d = FS.paired_delta(a, b, version="complete", grading="two_class", resamples=20)
    assert d["missing"] == {"a": 0, "b": 25} and d["n"] == N_COMPLETE - 25
    ag = FS.agreement(a, b, version="complete")
    assert ag["n"] == N_COMPLETE - 25 and 0 < ag["changed_supported_vs_not"] <= ag["changed_label"]


@pytest.mark.parametrize("version,grading,scope", [("three_class", "headline", "S3"),
                                                  ("three_class", "two_class_all", "S1"),
                                                  ("complete", "two_class", SCOPE_TWO_CLASS)])
def test_the_domain_gap_is_the_reports_t1_number(version, grading, scope):
    verdicts = _verdicts(3, skip=40)
    rows = [dict(item, pred_3class=verdicts[item["item_id"]] or "parse_failure")
            for item in FS.version_items(version)]
    report = RF.domain_delta(rows, scope, resamples=200)
    stats = FS.arm_delta(FS.Run("r", ("r",), verdicts), version=version, grading=grading, resamples=200)
    assert (stats["delta"], stats["lo"], stats["hi"]) == (report.point, report.lo, report.hi)


def test_the_gap_change_of_two_runs():
    """A run's gap change against itself is exactly 0; with nothing missing, its point is the difference of
    the two runs' own domain gaps; a statement missing in either run leaves both and is counted."""
    a, b = FS.Run("a", ("a",), _verdicts(1)), FS.Run("b", ("b",), _verdicts(2))
    same = FS.gap_change(a, FS.Run("a2", ("a2",), dict(a.verdicts)), version="three_class", grading="headline",
                         resamples=40)
    assert (same["delta"], same["lo"], same["hi"], same["p_bootstrap"]) == (0.0, 0.0, 0.0, 1.0)
    got = FS.gap_change(a, b, version="three_class", grading="headline", resamples=40)
    gap_a = FS.arm_delta(a, version="three_class", grading="headline", resamples=10)["delta"]
    gap_b = FS.arm_delta(b, version="three_class", grading="headline", resamples=10)["delta"]
    assert got["delta"] == pytest.approx(gap_b - gap_a) and got["gap_a"] == pytest.approx(gap_a)
    short = FS.gap_change(a, FS.Run("c", ("c",), _verdicts(2, skip=30)), version="complete", grading="two_class",
                          resamples=10)
    assert short["missing"] == {"a": 0, "b": 30} and sum(short["n"].values()) == N_COMPLETE - 30
    assert FS.METRICS["accuracy"] is FS.SB.accuracy                       # accuracy can be compared too


@needs_full_runs
def test_the_registered_runs_are_the_reported_ones_and_compute():
    """The three runs reported on the full benchmark are registered with their two halves, each loads as one
    configuration of the condition its key needs, and the full benchmark's list computes exactly the comparisons they
    allow. That list (``FULL_LIST``, ``statement_set="final"``) calls nothing primary,
    its domain gaps included; the main list is the big pilot's (tests/test_final_bigpilot.py)."""
    assert FM.FINAL_RUNS == {
        "sonnet55:plain": {"run_ids": ("20261014T040709Z_condAN_effort_high", "20261014T042818Z_condAN_effort_high")},
        "opus55:plain": {"run_ids": ("20261013T235118Z_condAN_effort_high", "20261014T040201Z_condAN_effort_high")},
        "sonnet55:wrapper": {"run_ids": ("20261015T013154Z_condRC_effort_high",
                                         "20261015T035201Z_condRC_effort_high")}}
    results = {r["id"]: r for r in FM.evaluate(resamples=20, statement_set="final")}
    computed = {k for k, r in results.items() if r["status"] == "computed"}
    assert computed == {"exploratory:sonnet55:three_class:domain_gap", "exploratory:sonnet55:complete:domain_gap",
                        "exploratory:opus55:three_class:domain_gap", "exploratory:opus55:complete:domain_gap",
                        "exploratory:sonnet55:wrapper", "exploratory:sonnet55:wrapper:gap_change",
                        "exploratory:sonnet55:wrapper:complete", "exploratory:sonnet55:wrapper:complete:accuracy",
                        "exploratory:opus55_vs_sonnet55:three_class", "exploratory:opus55_vs_sonnet55:complete",
                        # Section 5.3: the complete version's gap changes, the difference of the plain gaps
                        "exploratory:sonnet55:wrapper:gap_change:complete",
                        "exploratory:sonnet55:wrapper:gap_change:complete:accuracy",
                        *(f"exploratory:opus55_vs_sonnet55:plain:gap_change:{v}"
                          for v in ("three_class", "complete", "complete:accuracy")),
                        # the same on two labels on the three-class version
                        "exploratory:sonnet55:three_class_two_label:domain_gap",
                        "exploratory:opus55:three_class_two_label:domain_gap",
                        *(f"exploratory:sonnet55:wrapper:gap_change:three_class_two_label{a}" for a in ("", ":accuracy")),
                        *(f"exploratory:opus55_vs_sonnet55:plain:gap_change:three_class_two_label{a}"
                          for a in ("", ":accuracy"))}
    assert {results[k]["tier"] for k in computed} == {"exploratory"}
    assert {results[k]["statement_set"] for k in computed} == {"final"}
    assert round(results["exploratory:sonnet55:three_class:domain_gap"]["delta"], 4) == 0.0490   # the reported T1 gap


def test_the_headline_is_three_class_balanced_accuracy_and_no_grading_drops_a_statement():
    """The three-class version's headline is three-class balanced accuracy (it was once
    supported vs. contradicted with the silent statements left out), and every grading of both versions scores
    every statement both runs answered."""
    assert FS.GRADINGS["three_class"]["headline"][0] == "S3"
    assert {scope for gradings in FS.GRADINGS.values() for scope, _ in gradings.values()} == {
        "S3", "S1", SCOPE_TWO_CLASS}
    run = FS.Run("a", ("a",), _verdicts(1))
    for version, gradings in FS.GRADINGS.items():
        for grading in gradings:
            d = FS.paired_delta(run, run, version=version, grading=grading, resamples=5)
            assert d["n"] == len(FS.version_items(version)), (version, grading)


def test_an_empty_group_gives_no_number_rather_than_an_error():
    sci = {r["item_id"] for r in complete_items()["scientific"]}
    run = FS.Run("r", ("r",), {k: v for k, v in _verdicts(4).items() if k in sci})
    d = FS.paired_delta(run, run, version="complete", grading="two_class", group="general", resamples=10)
    assert d["n"] == 0 and d["delta"] != d["delta"] and FS._fmt_delta(d) == "—"
    gap = FS.arm_delta(run, version="complete", grading="two_class", resamples=10)
    assert gap["n"]["general"] == 0 and gap["delta"] != gap["delta"] and gap["lo"] != gap["lo"]


# ── reading runs ──────────────────────────────────────────────────────────────────────

def test_load_run_refusals(manifests):
    tmp = manifests
    good = _write_run(tmp, _verdicts(1), RID["plain_sci"], RID["plain_gen"])
    run = FS.load_run(good)
    assert len(run.verdicts) == N_COMPLETE and FS.require_complete(run) is None

    with pytest.raises(FS.FinalStatsError, match="appears twice"):
        FS.load_run([good[0], good[0]])
    other = _write_run(tmp, _verdicts(1), RID["other_sci"], RID["other_gen"],
                       items={"scientific": REPO / "items/items_mirror_pilot_scientific.jsonl",
                              "general": REPO / "items/items_mirror_pilot_general.jsonl"})
    with pytest.raises(FS.FinalStatsError, match="not the final matched benchmark"):
        FS.load_run(other)
    with pytest.raises(FS.FinalStatsError, match="no manifest"):
        FS.load_run([tmp / "pred" / "predictions_20991231T999999Z_condA_effort_high.jsonl"])


def test_two_halves_of_different_configurations_are_refused(manifests):
    tmp = manifests
    sci = _write_run(tmp, _verdicts(1), RID["plain_sci"], RID["plain_gen"])[0]
    gen = _write_run(tmp, _verdicts(1), RID["other_sci"], RID["other_gen"], model="mimo-v2-6-pro")[1]
    with pytest.raises(FS.FinalStatsError, match="different configurations"):
        FS.load_run([sci, gen])
    assert len(FS.load_run([sci, gen], allow_mixed=True).verdicts) == N_COMPLETE


def test_a_missing_half_is_refused_unless_asked(manifests):
    sci = _write_run(manifests, _verdicts(1), RID["plain_sci"], RID["plain_gen"])[0]
    run = FS.load_run([sci])
    assert f"'general': {len(complete_items()['general'])}" in FS.require_complete(run)
    assert FS.require_complete(run, allow_partial=True) is None


# ── the main list ─────────────────────────────────────────────────────────────────────

def test_the_list_follows_its_rules():
    """Built from CONFIGURATIONS, which may change (comparisons may be added or removed), so the rules
    are pinned, not a count. Primary = every model's plain domain gap (in two-label balanced accuracy on the
    three-class version; the earlier two, the three-class headline and the complete version, exploratory beside it);
    exploratory = each configuration against its own plain detector, and every other model against the reference
    model."""
    models = list(FM.CONFIGURATIONS)
    primary = {c["id"] for c in FM.MAIN_LIST if c["tier"] == "primary"}
    assert primary == {f"primary:{m}:three_class_two_label" for m in models}
    assert all(c["kind"] == "domain gap" and (c["version"], c["grading"]) == ("three_class", "two_class_all")
               for c in FM.MAIN_LIST if c["tier"] == "primary")
    gaps = {c["id"]: (c["tier"], c["version"], c["grading"]) for c in FM.MAIN_LIST if c["kind"] == "domain gap"}
    assert gaps == {**{f"primary:{m}:three_class_two_label": ("primary", "three_class", "two_class_all")
                       for m in models},
                    **{f"exploratory:{m}:three_class:domain_gap": ("exploratory", "three_class", "headline")
                       for m in models},
                    **{f"exploratory:{m}:complete:domain_gap": ("exploratory", "complete", "two_class")
                       for m in models}}
    configs = {c["id"] for c in FM.MAIN_LIST if c["kind"] == "configuration vs plain" and c["version"] == "three_class"}
    assert configs == {f"exploratory:{m}:{k}" for m, cs in FM.CONFIGURATIONS.items() for k, _ in cs if k != "plain"}
    # Section 5.1: the same on the complete version, in two-label balanced accuracy and in accuracy
    complete = {c["id"]: c.get("metric") for c in FM.MAIN_LIST
                if c["kind"] == "configuration vs plain" and c["version"] == "complete"}
    assert complete == {**{f"{c}:complete": "balanced_accuracy" for c in configs},
                        **{f"{c}:complete:accuracy": "accuracy" for c in configs}}
    # Section 5.1, (b) and (c): on three scores each, B = the claim fix or one of ours, A = a RefChecker variant
    for kind, pairs in (("statement context vs RefChecker", [("wrapper_claim_fix", "wrapper")]),
                        ("construction vs RefChecker", [(o, r) for o in FM.OURS for r in FM.REFCHECKERS])):
        got = {(c["a"], c["b"], c["version"], c["grading"], c["metric"]) for c in FM.MAIN_LIST if c["kind"] == kind}
        assert got == {(f"{m}:{a}", f"{m}:{b}", v, g, metric) for m, cs in FM.CONFIGURATIONS.items()
                       for b, a in pairs if {a, b} <= dict(cs).keys()
                       for v, g, metric in (("three_class", "headline", "balanced_accuracy"),
                                            ("complete", "two_class", "balanced_accuracy"),
                                            ("complete", "two_class", "accuracy"))}, kind
    # each configuration's gap change on the three-class headline; Section 5.3 the same on the complete
    # version (two-label balanced accuracy, accuracy), and every other model's plain gap minus the reference model's
    # and on two labels on the three-class version (the score Section 5.3 reports)
    changes = {c["id"]: (c["version"], c["grading"], c.get("metric", "balanced_accuracy")) for c in FM.MAIN_LIST
               if c["kind"] == "gap change" and "between" not in c}
    assert changes == {
        **{f"{c}:gap_change": ("three_class", "headline", "balanced_accuracy") for c in configs},
        **{f"{c}:gap_change:complete": ("complete", "two_class", "balanced_accuracy") for c in configs},
        **{f"{c}:gap_change:complete:accuracy": ("complete", "two_class", "accuracy") for c in configs},
        **{f"{c}:gap_change:three_class_two_label": ("three_class", "two_class_all", "balanced_accuracy")
           for c in configs},
        **{f"{c}:gap_change:three_class_two_label:accuracy": ("three_class", "two_class_all", "accuracy")
           for c in configs}}
    between = {(c["a"], c["b"], c["version"], c["grading"], c["metric"]) for c in FM.MAIN_LIST
               if c["kind"] == "gap change" and c.get("between") == "models"}
    assert between == {(f"{FM.REFERENCE_MODEL}:plain", f"{m}:plain", v, g, metric) for m in models
                       if m != FM.REFERENCE_MODEL
                       for v, g, metric in (("three_class", "headline", "balanced_accuracy"),
                                            ("complete", "two_class", "balanced_accuracy"),
                                            ("complete", "two_class", "accuracy"),
                                            ("three_class", "two_class_all", "balanced_accuracy"),
                                            ("three_class", "two_class_all", "accuracy"))}
    assert all(c["tier"] == "exploratory" and c["a"].endswith(":plain")
               for c in FM.MAIN_LIST if c["kind"] == "gap change")
    versus = {c["id"] for c in FM.MAIN_LIST if c["kind"] == "model vs model"}
    assert versus == {f"exploratory:{m}_vs_{FM.REFERENCE_MODEL}:{v}" for m in models if m != FM.REFERENCE_MODEL
                      for v in ("three_class", "complete")}
    assert {c["tier"] for c in FM.MAIN_LIST} == {"primary", "exploratory"}
    assert len({c["id"] for c in FM.MAIN_LIST}) == len(FM.MAIN_LIST)
    assert all(cs[0][0] == "plain" for cs in FM.CONFIGURATIONS.values())
    assert not any("S1" in c["label"] or "S2" in c["label"] or "S3" in c["label"] for c in FM.MAIN_LIST)


def test_the_grid_of_2026_10_16():
    """The grid this list was written for: GPT-6 Luna in MiMo's place, Opus 5.5 plain only. Update with the grid."""
    seven = ["plain", "wrapper", "wrapper_claim_fix", "rationale", "critic", "summary_graph_doc", "briefs"]
    assert {m: [k for k, _ in cs] for m, cs in FM.CONFIGURATIONS.items()} == {
        "sonnet55": seven, "luna": seven, "opus55": ["plain"]}
    assert FM.REFERENCE_MODEL == "sonnet55" and "mimo" not in FM.CONFIGURATIONS


def test_comparisons_not_run_yet_have_no_number_and_nothing_is_corrected():
    results = FM.evaluate(runs={}, resamples=10)
    assert len(results) == len(FM.MAIN_LIST) and all(r["status"] == "not run yet" for r in results)
    assert not any("holm" in r for r in results)                  # no correction for multiple comparisons
    text = FM.render(results)
    assert "not run yet" in text and "Holm" not in text and "No correction" in text


def test_a_registered_run_is_computed_and_the_rest_wait(tmp_path):
    """On the full benchmark's list (nothing primary there). A run registered without a manifest is read as a
    run on the list's own statement set, so these complete-version files are refused by the main list, the big
    pilot's (its own version of this test: tests/test_final_bigpilot.py)."""
    folder = tmp_path / "sg"
    folder.mkdir()
    runs = {}
    for key, seed, rids in (("sonnet55:plain", 1, ("20991231T120000Z_condSGD", "20991231T120001Z_condSGD")),
                            ("luna:plain", 2, ("20991231T130000Z_condSGD", "20991231T130001Z_condSGD"))):
        verdicts = _verdicts(seed)
        for arm, rid in zip(("scientific", "general"), rids):
            with open(folder / f"predictions_{rid}.jsonl", "w", encoding="utf-8") as fh:
                for item in complete_items()[arm]:
                    fh.write(json.dumps({"item_id": item["item_id"], "pred_3class": verdicts[item["item_id"]],
                                         "prompt_condition": "AN"}) + "\n")
        runs[key] = {"run_ids": rids, "predictions_dir": str(folder), "no_manifest": True}
    results = {r["id"]: r for r in FM.evaluate(runs=runs, resamples=30, statement_set="final")}
    computed = {k for k, r in results.items() if r["status"] == "computed"}
    assert computed == {"exploratory:sonnet55:three_class:domain_gap", "exploratory:sonnet55:complete:domain_gap",
                        "exploratory:luna:three_class:domain_gap", "exploratory:luna:complete:domain_gap",
                        "exploratory:luna_vs_sonnet55:three_class", "exploratory:luna_vs_sonnet55:complete",
                        *(f"exploratory:luna_vs_sonnet55:plain:gap_change:{v}"         # Section 5.3
                          for v in ("three_class", "complete", "complete:accuracy", "three_class_two_label",
                                    "three_class_two_label:accuracy")),
                        "exploratory:sonnet55:three_class_two_label:domain_gap",       # two labels on the three-class version
                        "exploratory:luna:three_class_two_label:domain_gap"}
    assert {results[k]["tier"] for k in computed} == {"exploratory"}
    direct =FS.arm_delta(FS.Run("x", ("x",), _verdicts(1)), version="complete", grading="two_class", resamples=30)
    got = results["exploratory:sonnet55:complete:domain_gap"]
    assert (got["delta"], got["lo"]) == (direct["delta"], direct["lo"])
    luna_minus_sonnet = FS.paired_delta(FS.Run("s", ("s",), _verdicts(1)), FS.Run("l", ("l",), _verdicts(2)),
                                        version="three_class", grading="headline", resamples=30)
    assert results["exploratory:luna_vs_sonnet55:three_class"]["delta"] == luna_minus_sonnet["delta"]
    with pytest.raises(FS.FinalStatsError, match="not a statement of the big pilot"):
        FM.evaluate(runs=runs, resamples=5)                      # the main list: the big pilot's


def test_only_the_lenient_list_prompt_can_be_registered_as_the_plain_detector(tmp_path):
    """Every configuration is its lenient + list condition (AN plain, ARN rationale, ACN critic, BRN
    briefs) and the RefChecker wrapper is RC. An original-prompt run registered under one would make every comparison
    it enters measure the old prompt with no error, so it is refused, with or without a manifest."""
    from src import final_benchmark as FB
    assert FB.PLAIN_CONDITION == "AN" and FB.LENIENT_OF == {"A": "AN", "AR": "ARN", "AC": "ACN", "BR": "BRN"}
    assert FM.REGISTERED_CONDITION == {"plain": "AN", "rationale": "ARN", "critic": "ACN", "briefs": "BRN",
                                       "wrapper": "RC", "wrapper_claim_fix": "RC"}
    original = _write_run(tmp_path / "a", _verdicts(1), RID["plain_sci"], RID["plain_gen"])
    runs = {"sonnet55:plain": {"run_ids": (RID["plain_sci"], RID["plain_gen"]),
                               "predictions_dir": str(original[0].parent)}}
    with pytest.raises(FS.FinalStatsError, match="condition 'AN' \\(the lenient \\+ list prompt\\)"):
        FM.evaluate(runs=runs, resamples=10)
    with pytest.raises(FS.FinalStatsError, match="condition 'ARN'"):
        FM.evaluate(runs={"sonnet55:rationale": runs["sonnet55:plain"]}, resamples=10)
    for key, expected in (("sonnet55:critic", "ACN"), ("luna:briefs", "BRN"), ("sonnet55:briefs", "BRN"),
                          ("luna:wrapper", "RC"), ("sonnet55:wrapper_claim_fix", "RC")):
        with pytest.raises(FS.FinalStatsError, match=f"condition '{expected}'"):
            FM.evaluate(runs={key: runs["sonnet55:plain"]}, resamples=10)
    with pytest.raises(FS.FinalStatsError, match="RefChecker's own prompts"):
        FM.evaluate(runs={"luna:wrapper": runs["sonnet55:plain"]}, resamples=10)
    # a run registered without a manifest is checked too
    with pytest.raises(FS.FinalStatsError, match="condition 'AN'"):
        FM.evaluate(runs={"sonnet55:plain": {**runs["sonnet55:plain"], "no_manifest": True}}, resamples=10)
    lenient = _write_run(tmp_path / "an", _verdicts(1), RID["plain_sci"], RID["plain_gen"], condition="AN")
    FM._require_condition("sonnet55:plain", lenient, "AN")        # passes: AN rows only
    mixed = [original[0], lenient[1]]
    with pytest.raises(FS.FinalStatsError, match=r"\['A', 'AN'\]"):
        FM._require_condition("sonnet55:plain", mixed, "AN")


# ── the modules' final-benchmark branch ───────────────────────────────────────────────

def test_domain_delta_branch(manifests, capsys):
    from analysis import domain_delta as DD
    sci, gen = _write_run(manifests, _verdicts(1), RID["plain_sci"], RID["plain_gen"])
    out = manifests / "gap.json"
    assert DD._main(["--scientific-predictions", str(sci), "--general-predictions", str(gen),
                     "--resamples", "20", "--json-out", str(out)]) == 0
    text = capsys.readouterr().out
    assert "The domain gap, final matched benchmark" in text and "complete version" in text
    assert "three-class version" in text and json.loads(out.read_text(encoding="utf-8"))
    assert DD._main(["--scientific-predictions", str(sci), "--resamples", "20"]) == 1      # one half only
    assert "REFUSED" in capsys.readouterr().out


def test_replicate_and_critic_branches(manifests, capsys):
    from analysis import critic_vs_first_pass as CVF
    from analysis import replicate_delta_ci as RDC
    a = _write_run(manifests, _verdicts(1), RID["plain_sci"], RID["plain_gen"])
    b = _write_run(manifests, _verdicts(2), RID["other_sci"], RID["other_gen"])
    assert RDC.main(["--original", *map(str, a), "--replicate", *map(str, b), "--resamples", "10"]) == 0
    text = capsys.readouterr().out
    assert "replicate minus original" in text and "Verdicts that differ" in text
    assert CVF.main(["--first-pass", *map(str, a), "--critic", *map(str, b), "--resamples", "10"]) == 0
    assert "critic minus first pass" in capsys.readouterr().out
    mirror = REPO / "results/predictions/predictions_20261018T155345Z_condA_effort_high.jsonl"
    assert RDC.main(["--original", str(a[0]), "--replicate", str(mirror), "--resamples", "10"]) == 1
    assert "REFUSED" in capsys.readouterr().out
    with pytest.raises(SystemExit):
        RDC.main(["--original", str(mirror), str(mirror), "--replicate", str(mirror)])


def test_replicate_agreement_refuses_two_class_rows():
    from analysis import replicate_agreement as RA
    with pytest.raises(ValueError, match="two-class label"):
        RA.compare(original=Path("unused"), replicate=Path("unused"), items_path=FINAL_BENCHMARK_ITEMS["scientific"],
                   with_ci=False)


def test_a_zero_bootstrap_p_is_shown_as_a_bound():
    """With no redraw on the far side of 0 the bootstrap p is 0, which only says it is below 2 / resamples."""
    assert FS.p_text(0.0) == "< 0.0002" and FS.p_text(0.0, 1000) == "< 0.0020"
    assert FS.p_text(0.0858) == "0.0858" and FS.p_text(float("nan")) == "—" and FS.p_text(None) == "—"
