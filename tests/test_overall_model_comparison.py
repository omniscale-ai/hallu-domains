"""analysis.overall_model_comparison (Section 5.2) on made-up data: the verdict's words over Section 5.1's rule, the
gate, which comparisons are interpreted, the bounding numbers, the sign check, the SD of a difference, the check
against Section 5.1's file, route names, the comparisons list's Section 5.2 block, the stop on a missing Anthropic run,
and one end-to-end computation over made-up runs of all fifteen configurations on the big pilot's statements (tables,
--check-doc, both figures, the JSON, Appendix E.1's two-label tables on the three-class version's statements)."""

from __future__ import annotations

import copy
import json
import math
import random
from pathlib import Path

import pytest

from analysis import effect_of_constructions as EC
from analysis import final_benchmark_main as FM
from analysis import final_benchmark_stats as FS
from analysis import overall_model_comparison as OM
from analysis.final_benchmark_stats import Run
from src import final_benchmark as FB
from src.schema import GOLD_3CLASS


# ---------------------------------------------------------------------------------------
# Section 4.4's rule (Section 5.1's apply_rule), in this section's words
# ---------------------------------------------------------------------------------------
def test_the_verdict_names_what_fails():
    d = {"delta": 0.02, "lo": 0.005, "hi": 0.035}
    assert OM.verdict_text(EC.apply_rule(0.020, 0.005, 0.035, 0.010), d) == "supported"
    assert OM.NO_SD in OM.verdict_text(EC.apply_rule(0.020, 0.005, 0.035, None), d)
    assert OM.verdict_text(EC.apply_rule(0.020, -0.005, 0.045, 0.010)) == \
        "not supported: its 95% interval includes zero"
    assert OM.verdict_text(EC.apply_rule(0.008, 0.002, 0.014, 0.010)) == \
        "not supported: it is not larger than the SD of the difference"
    below = {"delta": -0.02, "lo": -0.035, "hi": -0.005}
    assert OM.verdict_text(EC.apply_rule(-0.020, -0.035, -0.005, 0.010), below) == \
        "not supported: the difference is not positive and its interval lies below zero"
    assert OM.verdict_text(EC.apply_rule(float("nan"), 0.0, 0.1, 0.01)) == OM.NOT_RUN
    assert not EC.apply_rule(0.010, 0.002, 0.020, 0.010).supported           # equal to its SD does not pass


# ---------------------------------------------------------------------------------------
# the gate and the interpreted comparisons
# ---------------------------------------------------------------------------------------
def _gate(values: dict[tuple[str, str], float | None], score: str = "ba2") -> dict:
    """(model, construction) -> difference (None = not run yet); every other cell negative for both models."""
    out = {}
    for m in OM.GATE_MODELS:
        for c in OM.CONSTRUCTIONS:
            for s in OM.RULE_SCORES:
                v = values.get((m, c), -0.01) if s == score else -0.01
                out[m, c, s] = {"status": "not run yet"} if v is None else {"status": "computed", "delta": v}
    return out


def test_a_construction_qualifies_only_when_it_beats_its_plain_detector_for_both_models():
    g = _gate({("sonnet55", "rationale"): 0.004, ("luna", "rationale"): 0.002,
               ("sonnet55", "briefs"): 0.010, ("luna", "briefs"): 0.0,
               ("sonnet55", "critic"): None, ("luna", "critic"): 0.003,
               ("sonnet55", "wrapper"): None, ("luna", "wrapper"): -0.1})
    assert OM.qualifies(g, "rationale", "ba2") is True
    assert OM.qualifies(g, "briefs", "ba2") is False          # zero is not higher
    assert OM.qualifies(g, "critic", "ba2") is None           # Sonnet not run yet, GPT-6 Luna positive: not decided
    assert OM.qualifies(g, "wrapper", "ba2") is False         # GPT-6 Luna lower: decided, whatever Sonnet does
    assert OM.qualifies(g, "rationale", "acc2") is False      # each score has its own gate


def test_the_interpreted_comparisons_are_the_plain_ones_then_the_qualifying_constructions_in_the_figures_order():
    g = _gate({("sonnet55", "briefs"): 0.01, ("luna", "briefs"): 0.01,
               ("sonnet55", "rationale"): 0.01, ("luna", "rationale"): 0.01})
    got = OM.interpreted(g, "ba2")
    assert [p.key for p in got] == ["opus55-sonnet55:plain", "sonnet55-luna:plain", "sonnet55-luna:rationale",
                                    "sonnet55-luna:briefs"]
    assert [p.key for p in OM.interpreted(_gate({}), "ba2")] == [p.key for p in OM.PLAIN_PAIRS]
    assert OM.Pair("sonnet55", "luna", "critic").label == "Sonnet 5.5 − GPT-6 Luna, + Rationale + Critic"
    plain = OM.Pair("opus55", "sonnet55", "plain")
    assert (plain.a, plain.b) == ("sonnet55:plain", "opus55:plain")      # paired_delta(a, b) = b − a = stronger − weaker
    assert OM.FIGURE_ORDER == EC.CONSTRUCTIONS                           # one order with Section 5.1


# ---------------------------------------------------------------------------------------
# the bounding numbers and the sign check (Section 5.1's functions)
# ---------------------------------------------------------------------------------------
def _d(delta: float, lo: float = 0.0, hi: float = 0.0) -> dict:
    return {"delta": delta, "lo": lo, "hi": hi}


def test_the_bounding_numbers_come_from_the_comparisons_that_do_not_pass():
    pairs = [OM.Pair("opus55", "sonnet55", "plain"), OM.Pair("sonnet55", "luna", "plain"),
             OM.Pair("sonnet55", "luna", "rationale")]
    diffs = {(pairs[0].key, "ba2"): _d(0.008, -0.004, 0.020), (pairs[1].key, "ba2"): _d(-0.012, -0.031, 0.006),
             (pairs[2].key, "ba2"): _d(0.050, 0.030, 0.070)}
    verdicts = {k: EC.apply_rule(d["delta"], d["lo"], d["hi"], 0.004) for k, d in diffs.items()}
    b = OM.bounding_numbers(pairs, diffs, verdicts)
    assert b["n"] == 2 and b["largest"] == {"label": pairs[1].label, "delta": -0.012}
    assert b["farthest_end"] == {"label": pairs[1].label, "end": "lower", "value": -0.031}
    passing = {k: EC.apply_rule(0.05, 0.03, 0.07, 0.004) for k in diffs}
    assert OM.bounding_numbers(pairs, diffs, passing) is None


def test_the_sign_check_lists_scores_pointing_the_other_way():
    p = OM.Pair("sonnet55", "luna", "plain")
    diffs = {(p.key, "ba2"): _d(0.01), (p.key, "f1_2"): _d(-0.002), (p.key, "acc2"): _d(0.003),
             (p.key, "ba3"): _d(-0.03), (p.key, "f1_3"): _d(-0.01), (p.key, "acc3"): _d(0.0)}
    found, checked = OM.sign_rows([p], diffs)
    assert checked == {"complete": 1, "three_class": 1}
    assert [label for label, _ in found["complete"]] == [p.label]
    assert [label for label, _ in found["three_class"]] == [p.label]      # a zero counts as its own sign
    agree = {k: _d(0.01) for k in diffs}
    assert OM.sign_rows([p], agree)[0] == {"complete": [], "three_class": []}


# ---------------------------------------------------------------------------------------
# the SDs, Section 5.1's file, routes, the list's Section 5.2 block
# ---------------------------------------------------------------------------------------
def _source(model: str, config: str, value: float | None) -> EC.SdSource:
    sd = {s: {g: value for g in OM.GROUPS} for s in ("two_label_ba", "accuracy", "three_class_ba")}
    return EC.SdSource(model, config, "made-up entry", "mirrored pilot (Part 2)", "lenient + list",
                       (("s1", "g1"), ("s2", "g2"), ("s3", "g3")), sd)


def test_the_sd_of_a_difference_combines_both_configurations_sds():
    sds = OM.SDs({("sonnet55", "plain"): _source("sonnet55", "plain", 0.003),
                  ("luna", "plain"): _source("luna", "plain", 0.004),
                  ("opus55", "plain"): _source("opus55", "plain", None)})
    assert math.isclose(sds.of_difference(OM.Pair("sonnet55", "luna", "plain"), "ba2"), 0.005)
    assert sds.of_difference(OM.Pair("opus55", "sonnet55", "plain"), "ba2") is None   # one SD missing
    assert sds.of("sonnet55", "plain", "f1_2") is None                                 # no SD for macro F1
    assert sds.of("sonnet55", "rationale", "ba2") is None                              # no entry at all


def test_the_gate_is_checked_against_section_5_1s_file(tmp_path):
    g = {("sonnet55", "rationale", "ba2"): {"status": "computed", "delta": 0.0123, "lo": -0.004, "hi": 0.0291},
         ("luna", "rationale", "acc2"): {"status": "computed", "delta": -0.0151, "lo": -0.031, "hi": 0.0004},
         ("luna", "briefs", "ba2"): {"status": "not run yet"}}
    status, problems = OM.check_against_section_5_1(g, tmp_path / "absent.md")
    assert status.startswith("not written yet") and problems == []
    doc = tmp_path / "5.1.md"
    doc.write_text("| a | b |\n|---|---|\n| x | +0.012 [−0.004, +0.029] |\n| y | −1.5 pp [−3.1, +0.0] |\n",
                   encoding="utf-8")
    status, problems = OM.check_against_section_5_1(g, doc)
    assert status == "2 differences compared" and problems == []
    doc.write_text("| x | +0.012 [−0.004, +0.030] |\n| y | −1.5 pp [−3.1, +0.0] |\n", encoding="utf-8")
    _, problems = OM.check_against_section_5_1(g, doc)
    assert len(problems) == 1 and "+0.029" in problems[0]


def test_routes_are_named_in_the_papers_words():
    one = Run("x", ("x",), {}, statement_set="bigpilot",
              routes={"scientific": {"claude-sonnet-5-5-cc": 479}, "general": {"claude-sonnet-5-5-cc": 491}})
    assert OM.route_words(one) == "Claude Code command-line tool"
    mixed = Run("x", ("x",), {}, statement_set="bigpilot",
                routes={"scientific": {"claude-sonnet-5-5-cc": 479},
                        "general": {"claude-sonnet-5-5-cc": 40, "claude-sonnet-5-5-api": 451}})
    assert OM.route_words(mixed) == "mixed: Anthropic API 451, Claude Code command-line tool 519"
    assert OM.route_words(Run("x", ("x",), {}, routes={"general": {"gpt-6-luna": 491}})) == "OpenAI API"


def test_a_run_without_a_row_for_every_statement_fails_its_check():
    verdicts = {r["item_id"]: "supported" for arm in FB.ARMS for r in FB.set_items("bigpilot")[arm]}
    assert OM.check_run(Run("x", ("x",), verdicts, statement_set="bigpilot")) == []
    partial = Run("x", ("x",), dict(list(verdicts.items())[:900]), statement_set="bigpilot")
    assert OM.check_run(partial)[0].startswith("statements without a row")


def test_the_comparisons_list_holds_every_model_comparison_this_section_makes():
    """Section 5.2's block of the list: every other model minus the reference model in each construction both run,
    on three scores (the plain detectors' balanced accuracies are the older "model vs model" comparisons)."""
    scores = (("three_class", "headline", "balanced_accuracy"), ("complete", "two_class", "balanced_accuracy"),
              ("complete", "two_class", "accuracy"))
    got = {(c["a"], c["b"], c["version"], c["grading"], c["metric"]) for c in FM.MAIN_LIST
           if c["kind"] == "model vs model, same configuration"}
    ref = FM.REFERENCE_MODEL
    shared = {k for k, _ in FM.CONFIGURATIONS[ref]}
    assert got == {(f"{ref}:{k}", f"{m}:{k}", v, g, metric) for m, cs in FM.CONFIGURATIONS.items() if m != ref
                   for k, _ in cs if k in shared and k != "plain" for v, g, metric in scores}
    covered = {(pair.key, score) for pair, score, _ in OM.list_model_comparisons().values()}
    assert {(p.key, s) for p in OM.MODEL_PAIRS for s in OM.RULE_SCORES} - covered == \
        {(p.key, "acc2") for p in OM.PLAIN_PAIRS}             # plain accuracy: computed here only
    assert all(c["tier"] == "exploratory" for c in FM.MAIN_LIST if c["kind"] == "model vs model, same configuration")


# ---------------------------------------------------------------------------------------
# end to end, on made-up runs of every configuration
# ---------------------------------------------------------------------------------------
MODEL_KEYS = {"opus55": "claude-opus-5-5-cc", "sonnet55": "claude-sonnet-5-5-cc", "luna": "gpt-6-luna"}
#: how often each made-up run gives the gold label (otherwise a random one)
RIGHT = {"opus55:plain": 0.82, "sonnet55:plain": 0.78, "luna:plain": 0.74}


def _made_up_verdicts(seed: int, p_right: float) -> dict[str, str]:
    rng = random.Random(seed)
    out = {}
    for arm in FB.ARMS:
        for item in FB.set_items("bigpilot")[arm]:
            gold = item["gold_3class"] or ("supported" if item["gold_binary"] == 0 else "contradicted")
            out[item["item_id"]] = gold if rng.random() < p_right else rng.choice(GOLD_3CLASS)
    return out


def _write_registry(folder: Path, keys: tuple[str, ...]) -> dict:
    folder.mkdir(parents=True, exist_ok=True)
    registry = {}
    for n, key in enumerate(keys):
        model, config = key.split(":", 1)
        verdicts = _made_up_verdicts(n, RIGHT.get(key, 0.76))
        rids = (f"29991231T{n:02d}0000Z_made_up", f"29991231T{n:02d}0001Z_made_up")
        condition = FM.REGISTERED_CONDITION.get(config, "SGD")
        for arm, rid in zip(FB.ARMS, rids):
            rows = [{"item_id": item["item_id"], "pred_3class": verdicts[item["item_id"]],
                     "prompt_condition": condition, "sub_condition": "effort_high", "model": MODEL_KEYS[model],
                     "judge_prompt": "lenient"} for item in FB.set_items("bigpilot")[arm]]
            (folder / f"predictions_{rid}.jsonl").write_text("".join(json.dumps(r) + "\n" for r in rows),
                                                             encoding="utf-8")
        registry[key] = {"run_ids": rids, "predictions_dir": str(folder), "no_manifest": True}
    return registry


def _made_up_sds() -> OM.SDs:
    return OM.SDs({tuple(key.split(":", 1)): _source(*key.split(":", 1), 0.004) for key in OM.needed_keys()})


def _compute(registry: dict, **kw):
    return OM.compute(registry, resamples=20, t1=False, run_checks=False, sds=_made_up_sds(), section_5_1=None, **kw)


@pytest.fixture(scope="module")
def made_up(tmp_path_factory):
    registry = _write_registry(tmp_path_factory.mktemp("made_up_runs"), OM.needed_keys())
    return registry, _compute(registry)


def test_every_configuration_is_scored_and_the_model_comparisons_are_paired(made_up):
    registry, c = made_up
    assert set(c.loaded.infos) == set(OM.needed_keys()) and not c.loaded.missing and not c.draft
    assert {k for k, _ in c.diffs} == {p.key for p in OM.MODEL_PAIRS}
    for pair in OM.MODEL_PAIRS:                           # stronger minus weaker = b − a
        d = c.diffs[pair.key, "ba2"]
        assert math.isclose(d["delta"], d["point_b"] - d["point_a"]) and d["a"] == pair.a and d["b"] == pair.b
    cell = c.cells["sonnet55:plain"]["complete", "pooled"]
    assert cell.n_scored == 970 and c.baselines["complete", "pooled"][1] == 970
    assert c.baselines["three_class", "pooled"][1] == 909


def test_the_gate_is_the_comparisons_lists_own_numbers(made_up):
    registry, c = made_up
    ids = {OM.gate_id(m, k, s): (m, k, s) for m in OM.GATE_MODELS for k in OM.CONSTRUCTIONS for s in OM.RULE_SCORES}
    direct = {ids[r["id"]]: r for r in FM.evaluate(runs=registry, resamples=20, only=list(ids))}
    for key, r in direct.items():
        assert (c.gate[key]["delta"], c.gate[key]["lo"], c.gate[key]["hi"]) == (r["delta"], r["lo"], r["hi"])
    for s in OM.RULE_SCORES:
        assert [p.config for p in c.interpreted(s)][2:] == [k for k in OM.FIGURE_ORDER if c.qualifies(k, s)]


def test_sonnet_minus_luna_is_exactly_the_negative_of_the_lists_luna_minus_sonnet(made_up):
    registry, c = made_up
    wanted = OM.list_model_comparisons()
    assert wanted["exploratory:luna_vs_sonnet55:complete"][2] == -1
    assert wanted["exploratory:opus55_vs_sonnet55:complete"][2] == 1
    problems, n = OM.check_list(c.loaded, c.diffs, resamples=20)
    assert problems == [] and n == len(wanted)


def test_the_tables_render_and_check_doc_holds_them(made_up, tmp_path):
    _, c = made_up
    generated = OM.rendered(OM.tables(c))
    assert {"table_x/A", "table_x/B", "table_x_c", "numbers_ba2", "e1_ba", "e1_acc_three_class", "gate",
            "sd_sources", "checks"} <= set(generated)
    assert "| + RefChecker | — |" in generated["table_x/A"]       # Opus 5.5 runs the plain detector only
    assert "Always “supported” (baseline)" in generated["table_x_c"]
    doc = tmp_path / "doc.md"
    number = OM.number_tokens(generated["table_x/A"])[0]
    doc.write_text(f"# 5.2\n\nThe plain detector scores {number}.\n\n" + "\n\n".join(generated.values()) + "\n",
                   encoding="utf-8")
    assert OM.check_doc(doc, generated) == []
    doc.write_text(doc.read_text(encoding="utf-8") + "\nA typed number: 0.9876.\n", encoding="utf-8")
    assert OM.check_doc(doc, generated) == ["the file writes '0.9876', which no table computed now holds"]


# ---------------------------------------------------------------------------------------
# Appendix E.1, 7.5: two labels on the three-class version's statements
# ---------------------------------------------------------------------------------------
def test_the_7_5_code_on_the_complete_version_gives_its_variant_b_tables_verbatim(made_up, monkeypatch):
    """The same functions on all 970 statements give Sections 7.1-7.3's complete-version Variant B tables."""
    _, c = made_up
    e1 = {t.key: t.render() for t in OM.e1_tables(c)}
    new = OM.two_label_tables(c, key="complete")
    assert [t.key for t in new] == ["e1_2t_ba", "e1_2t_f1", "e1_2t_acc", "e1_2t_answered"]
    for (fam, _, _), t in zip(OM.TWO_LABEL_FAMILIES, new):
        assert t.render() == e1[f"e1_{fam}_complete"]
    assert all(OM.two_label_baseline("complete", g) == OM.always_supported("complete", g) for g in OM.GROUPS)
    monkeypatch.setattr(OM.RF, "_CELL_CACHE", {})            # computed afresh, not served from the cache
    again = OM.two_label_cells(c.loaded.infos["sonnet55:plain"].run, "complete", 20)
    for g in OM.GROUPS:
        a, b = again[g], c.cells["sonnet55:plain"]["complete", g]
        assert (a.balanced_accuracy, a.macro_f1, a.accuracy) == (b.balanced_accuracy, b.macro_f1, b.accuracy)
        assert all((a.ci[m].lo, a.ci[m].hi) == (b.ci[m].lo, b.ci[m].hi)
                   for m in ("balanced_accuracy", "macro_f1", "accuracy"))


def test_7_5_grades_the_three_class_versions_statements_supported_against_unsupported(made_up):
    _, c = made_up
    assert OM.check_two_label_statements() == []
    rows = FS.version_items("three_class", "bigpilot")
    assert len(rows) == 909 and {r["item_id"] for r in rows} <= FB.three_class_ids()
    run = c.loaded.infos["luna:plain"].run
    gold = ["0" if r["gold_3class"] == "supported" else "1" for r in rows]      # pooled: both unsupported labels
    pred = ["0" if run.verdicts[r["item_id"]] == "supported" else "1" for r in rows]
    recall = [sum(g == p == lab for g, p in zip(gold, pred)) / gold.count(lab) for lab in ("0", "1")]
    cell = c.cells["luna:plain"][OM.TWO_LABEL_3, "pooled"]
    assert cell.labels == ["0", "1"] and (cell.n_scored, cell.n_parse_failures) == (909, 0)
    assert math.isclose(cell.accuracy, sum(g == p for g, p in zip(gold, pred)) / 909)
    assert math.isclose(cell.balanced_accuracy, sum(recall) / 2)
    assert c.baselines[OM.TWO_LABEL_3, "pooled"] == OM.always_supported("three_class", "pooled")
    generated = OM.rendered(OM.tables(c))
    assert "| GPT-6 Luna, plain detector | 449 (0 missing) | 460 (0 missing) | 909 (0 missing) |" in \
        generated["e1_2t_answered"]
    assert "Always “supported” (baseline)" in generated["e1_2t_acc"]


def test_a_7_5_cell_without_its_interval_is_not_computed_never_a_bare_point(made_up):
    _, c = made_up
    cell = copy.copy(c.cells["luna:plain"][OM.TWO_LABEL_3, "general"])
    cell.ci = {}
    assert OM._strict_value(cell, "macro_f1").startswith("NOT COMPUTED: no 95% interval")
    assert not isinstance(OM._strict_value(c.cells["luna:plain"][OM.TWO_LABEL_3, "general"], "macro_f1"), str)


def test_both_figures_and_the_json_are_written(made_up, tmp_path):
    _, c = made_up
    written = OM.draw_figures(c, tmp_path / "fig")
    assert sorted(p.name for p in written) == sorted(f"{stem}.{ext}" for stem in OM.FIGURE_STEMS.values()
                                                     for ext in ("png", "svg"))
    assert all(p.stat().st_size > 1000 for p in written)
    data = json.loads(json.dumps(OM.figure_json(c)))
    rows = data["figures"][OM.FIGURE_STEMS["main"]]
    assert [r["configuration"] for r in rows][:2] == ["plain detector", "plain detector"]
    assert len(rows) == 2 + sum(bool(c.qualifies(k, "ba2")) for k in OM.FIGURE_ORDER)
    both = data["figures"][OM.FIGURE_STEMS["with_accuracy"]]
    assert len(both) == 2 + sum(bool(c.qualifies(k, "ba2") and c.qualifies(k, "acc2")) for k in OM.FIGURE_ORDER)


def test_a_figure_with_every_construction_fits_without_overlaps(made_up):
    """Every construction qualifying (forced): the longest labels, both figures drawn with nothing overlapping."""
    import matplotlib.pyplot as plt

    _, c = made_up
    forced = OM.Result(c.loaded, c.resamples, c.seed, c.cells, c.baselines, c.diffs,
                       {k: {**v, "status": "computed", "delta": 0.01} for k, v in c.gate.items()},
                       c.sds, c.verdicts, c.checks)
    for scores, values in (((OM.TESTED,), True), ((OM.TESTED, "acc2"), False)):
        fig, _ = OM._draw_fitting(forced, scores, values=values)
        assert OM.FF.overlaps(fig) == []
        assert all(g >= OM.CAPTION_GAP_IN for g in OM.caption_gaps(fig)) and len(OM.caption_gaps(fig)) == len(scores)
        plt.close(fig)


def test_a_missing_anthropic_run_stops_the_computation_and_a_draft_marks_it(made_up):
    registry, _ = made_up
    without = {k: v for k, v in registry.items() if k != "sonnet55:rationale"}
    with pytest.raises(OM.AnthropicRunsMissing, match=r"Claude Sonnet 5\.5, \+ Rationale"):
        _compute(without)
    draft = _compute(without, allow_missing=True)
    assert draft.draft and "| + Rationale | — | not run yet |" in OM.table_x(draft).render()
    assert OM.qualifies(draft.gate, "rationale", "ba2") in (None, False)


def test_a_missing_luna_run_is_not_run_yet_and_does_not_stop(made_up):
    registry, _ = made_up
    c = _compute({k: v for k, v in registry.items() if k != "luna:briefs"})
    assert not c.draft and c.loaded.missing["luna:briefs"].startswith(OM.NOT_RUN)
    assert "| + Briefs | — |" in OM.table_x(c).render() and "not run yet |" in OM.table_x(c).render()
    assert "| GPT-6 Luna, + Briefs | NOT COMPUTED: not run yet" in OM.two_label_tables(c)[0].render()


def test_a_registered_run_that_fails_its_checks_stops_whatever_the_model(made_up):
    registry, _ = made_up
    broken = {**registry, "luna:critic": {**registry["luna:critic"], "run_ids": ("absent_1", "absent_2")}}
    with pytest.raises(OM.OverallError, match="does not load"):
        _compute(broken)
