"""analysis.domain_gap_section (Section 5.3) on made-up data: H2's rule (Section 4.4's, the predicted sign negative),
NOTABLE and the Q3 categories, how a gap moves and when a construction narrows it, the Q1 words, the comparisons
list's ids and the turned-round check, the check against Section 5.1's file, the stop on a missing run, and one
end-to-end computation over made-up runs of all fifteen configurations on the big pilot's statements (the SDs of gaps
and changes, tables, --check-doc, both figures, the JSON)."""

from __future__ import annotations

import json
import math
import random
from pathlib import Path

import pytest

from analysis import domain_gap_section as DG
from analysis import effect_of_constructions as EC
from analysis import final_benchmark_main as FM
from analysis import overall_model_comparison as OM
from src import final_benchmark as FB
from src.schema import GOLD_3CLASS


def _d(delta: float, lo: float, hi: float, **kw) -> dict:
    return {"status": "computed", "delta": delta, "lo": lo, "hi": hi, **kw}


# ---------------------------------------------------------------------------------------
# H2: Section 4.4's rule with the predicted sign negative
# ---------------------------------------------------------------------------------------
def test_h2_is_supported_only_by_a_negative_gap_below_zero_and_larger_than_its_sd():
    assert DG.h2_text(DG.h2_rule(_d(-0.050, -0.080, -0.020), 0.010)) == "supported"
    assert DG.h2_text(DG.h2_rule(_d(0.030, 0.010, 0.050), 0.010)) == "not supported: the gap is not negative"
    assert DG.h2_text(DG.h2_rule(_d(-0.030, -0.070, 0.010), 0.010)) == \
        "not supported: its 95% interval includes zero"
    assert DG.h2_text(DG.h2_rule(_d(-0.008, -0.012, -0.004), 0.010)) == "not supported: it is not larger than its SD"
    assert DG.h2_text(DG.h2_rule(_d(-0.050, -0.080, -0.020), None)).startswith("supported on the first two")
    assert DG.h2_text(DG.h2_rule(None, 0.01)) == DG.NOT_RUN
    assert not DG.h2_rule(_d(-0.010, -0.020, -0.002), 0.010).supported          # equal to its SD does not pass


# ---------------------------------------------------------------------------------------
# NOTABLE, the Q3 categories, Q2's narrowing
# ---------------------------------------------------------------------------------------
def test_notable_needs_an_interval_off_zero_and_a_size_above_the_sd():
    assert DG.notable(_d(0.04, 0.01, 0.07), 0.02).value is True
    assert DG.notable(_d(-0.04, -0.07, -0.01), 0.02).value is True
    assert DG.notable(_d(0.04, -0.01, 0.09), 0.02).value is False
    assert DG.notable(_d(0.015, 0.005, 0.025), 0.02).value is False
    assert DG.notable(_d(0.04, 0.01, 0.07), None).value is True                  # no SD: that condition left out
    assert not DG.notable(_d(0.04, 0.01, 0.07), None).sd_checked
    assert DG.notable(None, 0.02).value is None
    assert DG.notable_text(DG.notable(_d(0.04, -0.01, 0.09), 0.01)) == \
        "not notable: its 95% interval includes zero"


def test_a_change_keeps_changes_or_is_unclear():
    assert DG.q3_category(_d(0.005, -0.02, 0.03), 0.010) == DG.KEEPS
    assert DG.q3_category(_d(0.050, 0.02, 0.08), 0.010) == DG.CHANGES
    assert DG.q3_category(_d(0.030, -0.01, 0.07), 0.010) == DG.UNCLEAR       # covers zero, larger than its SD
    assert DG.q3_category(_d(0.008, 0.001, 0.015), 0.010) == DG.UNCLEAR      # off zero, not larger than its SD
    assert DG.q3_category(_d(0.008, -0.01, 0.02), None) == DG.KEEPS          # no SD: judged on the interval
    assert DG.q3_category({"delta": float("nan"), "lo": 0, "hi": 0}, 0.01) == DG.NOT_RUN


def test_how_a_gap_moves_is_read_from_the_two_gaps():
    assert DG.direction(-0.060, -0.020) == "toward zero"
    assert DG.direction(-0.020, +0.030) == "across zero"
    assert DG.direction(-0.020, -0.060) == "away from zero"
    assert DG.direction(+0.020, +0.050) == "away from zero"           # a positive gap growing is not narrowing


def test_a_construction_narrows_the_gap_only_when_all_three_hold():
    toward = _d(0.040, 0.010, 0.070, gap_a=-0.060, gap_b=-0.020)
    assert DG.narrows(toward, 0.010, 0.030)[0] is True
    assert DG.narrows(toward, 0.010, -0.005)[0] is False                 # the scientific half is not higher
    assert DG.narrows(toward, 0.050, 0.030)[0] is False                  # not notable
    away = _d(-0.040, -0.070, -0.010, gap_a=-0.020, gap_b=-0.060)
    verdict, why = DG.narrows(away, 0.010, 0.030)
    assert verdict is False and "away from zero" in why
    assert DG.narrows(_d(0.04, 0.01, 0.07, gap_a=float("nan"), gap_b=0.0), 0.01, 0.03) == (None, DG.NOT_RUN)


def test_q1_says_in_words_which_gap_is_closer_to_zero_and_names_a_positive_gap():
    pair = DG.GapPair("opus55", "sonnet55")
    d = {"status": "computed", "gap_a": -0.050, "gap_b": -0.020}       # a = weaker (Sonnet), b = stronger (Opus)
    assert DG.closer_text(pair, d, "ba2") == "Opus 5.5's gap (−0.020) is closer to zero than Sonnet 5.5's (−0.050)"
    d = {"status": "computed", "gap_a": -0.010, "gap_b": 0.030}
    text = DG.closer_text(pair, d, "acc2")
    assert text.startswith("Opus 5.5's gap (+3.0 pp) is farther from zero") and "Opus 5.5 has a positive gap" in text
    both = DG.closer_text(pair, {"status": "computed", "gap_a": 0.048, "gap_b": 0.046}, "ba2")
    assert "closer to zero" in both and "both gaps are positive" in both


# ---------------------------------------------------------------------------------------
# the comparisons list: ids, and its numbers turned round where it subtracts the other way
# ---------------------------------------------------------------------------------------
def test_every_number_checked_against_the_list_has_an_item_there():
    ids = {c["id"] for c in FM.MAIN_LIST}
    assert DG.q1_list_id(DG.GapPair("opus55", "sonnet55"), "ba2") == \
        ("exploratory:opus55_vs_sonnet55:plain:gap_change:complete", 1)
    assert DG.q1_list_id(DG.GapPair("sonnet55", "luna"), "acc2") == \
        ("exploratory:luna_vs_sonnet55:plain:gap_change:complete:accuracy", -1)
    for pair in DG.Q1_PAIRS:
        for s in DG.SCORE_KEYS:
            assert DG.q1_list_id(pair, s)[0] in ids
    for m in DG.CONSTRUCTION_MODELS:
        for c in DG.CONSTRUCTIONS:
            for s in DG.SCORE_KEYS:
                assert DG.q3_list_id(m, c, s) in ids
    tiers = {c["id"]: c["tier"] for c in FM.MAIN_LIST}
    for m in DG.MODELS:
        assert {DG.h2_list_id(m, s) for s in ("ba2t", "ba2", "ba3")} <= ids
        assert DG.h2_list_id(m, "acc2") is None and DG.h2_list_id(m, "acc2t") is None
        # the primary is the plain gap in two-label balanced accuracy on the three-class version
        assert tiers[DG.h2_list_id(m, "ba2t")] == "primary" == tiers[f"primary:{m}:three_class_two_label"]
        assert tiers[DG.h2_list_id(m, "ba2")] == tiers[DG.h2_list_id(m, "ba3")] == "exploratory"
    assert DG.q1_list_id(DG.GapPair("opus55", "sonnet55"), "ba2t") == \
        ("exploratory:opus55_vs_sonnet55:plain:gap_change:three_class_two_label", 1)
    assert DG.q3_list_id("luna", "briefs", "acc2t") == "exploratory:luna:briefs:gap_change:three_class_two_label:accuracy"
    gaps = {c["id"]: c for c in FM.MAIN_LIST if c["kind"] == "gap change" and c.get("between") == "models"}
    assert gaps["exploratory:luna_vs_sonnet55:plain:gap_change:three_class"]["b"] == "luna:plain"
    listed = {c["id"]: c for c in FM.MAIN_LIST}
    for s in DG.SCORE_KEYS:                    # every list item names the same version, grading and metric as ours
        item = listed[DG.q3_list_id("sonnet55", "rationale", s)]
        sc = DG.SCORES[s]
        assert (item["version"], item["grading"], item.get("metric", "balanced_accuracy")) == \
            (sc.version, sc.grading, sc.metric), s


def test_a_list_number_subtracting_the_other_way_is_compared_turned_round():
    theirs = {"status": "computed", "delta": 0.02, "lo": -0.01, "hi": 0.05, "p_bootstrap": 0.3, "gap_a": -0.06,
              "gap_b": -0.04, "n": {"scientific": 479, "general": 491}}
    mine = {"status": "computed", "delta": -0.02, "lo": -0.05, "hi": 0.01, "p_bootstrap": 0.3, "gap_a": -0.04,
            "gap_b": -0.06, "n": {"scientific": 479, "general": 491}}
    assert DG._same(mine, theirs, -1, "x") == []
    assert DG._same({**mine, "lo": -0.049}, theirs, -1, "x")[0].startswith("x: lo")
    assert DG._same(theirs, dict(theirs), 1, "x") == []
    assert DG._same(mine, {"status": "not run yet"}, 1, "x") == ["x: the list has no number"]


# ---------------------------------------------------------------------------------------
# Section 5.1's file
# ---------------------------------------------------------------------------------------
def test_section_5_1s_supported_rows_must_be_the_passing_constructions(tmp_path):
    gate = {("sonnet55", "rationale", "ba2"): _d(0.031, 0.012, 0.050),
            ("luna", "briefs", "ba2"): _d(-0.010, -0.030, 0.008),
            ("luna", "critic", "ba2"): {"status": "not run yet"}}
    rules = {k: EC.apply_rule(d.get("delta"), d.get("lo"), d.get("hi"), 0.005) for k, d in gate.items()}
    status, problems = DG.check_against_section_5_1(gate, rules, tmp_path / "absent.md")
    assert status.startswith("not written yet") and problems == []
    doc = tmp_path / "5.1.md"
    doc.write_text("| Sonnet 5.5 | + Rationale | +0.031 [+0.012, +0.050] | 0.01 | 0.005 | ... | supported | SUPPORTED |\n"
                   "| GPT-6 Luna | + Briefs | −0.010 [−0.030, +0.008] | 0.3 | 0.005 | ... | not supported | "
                   "NO CLEAR DIFFERENCE |\n", encoding="utf-8")
    assert DG.check_against_section_5_1(gate, rules, doc) == ("2 H5 rows compared", [])
    doc.write_text(doc.read_text(encoding="utf-8").replace("| SUPPORTED |", "| SLIGHTLY BETTER, NOT CONCLUSIVE |"),
                   encoding="utf-8")
    _, problems = DG.check_against_section_5_1(gate, rules, doc)
    assert len(problems) == 1 and "not SUPPORTED" in problems[0]
    doc.write_text("nothing here\n", encoding="utf-8")
    assert len(DG.check_against_section_5_1(gate, rules, doc)[1]) == 2


# ---------------------------------------------------------------------------------------
# end to end, on made-up runs of every configuration
# ---------------------------------------------------------------------------------------
MODEL_KEYS = {"opus55": "claude-opus-5-5-cc", "sonnet55": "claude-sonnet-5-5-cc", "luna": "gpt-6-luna"}
#: (scientific, general): how often each made-up run gives the gold label (otherwise a random one)
RIGHT = {"opus55:plain": (0.78, 0.84), "sonnet55:plain": (0.70, 0.80), "luna:plain": (0.66, 0.78),
         "sonnet55:rationale": (0.96, 0.97), "luna:briefs": (0.95, 0.90)}
#: statements the made-up GPT-6 Luna + RefChecker leaves without a verdict, scientific half (6%: void)
FAILED = 30


def _made_up_rows(n: int, key: str) -> dict[str, list[dict]]:
    rng = random.Random(n)
    model, config = key.split(":", 1)
    out = {}
    for arm, p_right in zip(FB.ARMS, RIGHT.get(key, (0.72, 0.79))):
        rows = []
        for i, item in enumerate(FB.set_items("bigpilot")[arm]):
            gold = item["gold_3class"] or ("supported" if item["gold_binary"] == 0 else "contradicted")
            pred = gold if rng.random() < p_right else rng.choice(GOLD_3CLASS)
            row = {"item_id": item["item_id"], "pred_3class": pred,
                   "prompt_condition": FM.REGISTERED_CONDITION.get(config, "SGD"), "sub_condition": "effort_high",
                   "model": MODEL_KEYS[model], "judge_prompt": "lenient"}
            if key == "luna:wrapper" and arm == "scientific" and i < FAILED:
                row.update(pred_3class="parse_failure", parse_status="client_error")
            rows.append(row)
        out[arm] = rows
    return out


def _write_registry(folder: Path, keys: tuple[str, ...]) -> dict:
    folder.mkdir(parents=True, exist_ok=True)
    registry = {}
    for n, key in enumerate(keys):
        rids = (f"29991231T{n:02d}0000Z_made_up", f"29991231T{n:02d}0001Z_made_up")
        for (arm, rows), rid in zip(_made_up_rows(n, key).items(), rids):
            (folder / f"predictions_{rid}.jsonl").write_text("".join(json.dumps(r) + "\n" for r in rows),
                                                             encoding="utf-8")
        registry[key] = {"run_ids": rids, "predictions_dir": str(folder), "no_manifest": True}
    return registry


SD = 0.004


def _made_up_sds() -> dict:
    out = {}
    for key in DG.needed_keys():
        model, config = key.split(":", 1)
        sd = {s: {g: SD for g in ("pooled", "scientific", "general")}
              for s in ("two_label_ba", "accuracy", "three_class_ba")}
        out[model, config] = EC.SdSource(model, config, "made-up entry", "mirrored pilot (Part 2)", "lenient + list",
                                         (("s1", "g1"), ("s2", "g2"), ("s3", "g3")), sd)
    return out


def _compute(registry: dict, **kw):
    return DG.compute(registry, resamples=20, t1=False, run_checks=False, sds=_made_up_sds(), section_5_1=None, **kw)


@pytest.fixture(scope="module")
def made_up(tmp_path_factory):
    registry = _write_registry(tmp_path_factory.mktemp("made_up_runs"), DG.needed_keys())
    return registry, _compute(registry)


def test_every_configuration_gets_its_gap_and_every_change_is_paired(made_up):
    registry, r = made_up
    assert not r.draft and {k for k, _ in r.gaps} == set(DG.needed_keys())
    for (key, score), d in r.gaps.items():
        assert math.isclose(d["delta"], d["scientific"] - d["general"])
    for (m, c, s), d in r.q3.items():                   # construction's gap minus plain's = b − a
        assert d["a"] == f"{m}:plain" and d["b"] == f"{m}:{c}" and math.isclose(d["delta"], d["gap_b"] - d["gap_a"])
    for pair in DG.Q1_PAIRS:                            # stronger minus weaker
        d = r.q1[pair.key, "ba2t"]
        assert (d["a"], d["b"]) == (pair.a, pair.b) and math.isclose(d["delta"], d["gap_b"] - d["gap_a"])
    wanted = ["primary:sonnet55:three_class_two_label", "exploratory:sonnet55:complete:domain_gap"]
    listed = {x["id"]: x for x in FM.evaluate(runs=registry, resamples=20, only=wanted)}
    assert r.gaps["sonnet55:plain", "ba2t"]["delta"] == listed[wanted[0]]["delta"]
    assert r.gaps["sonnet55:plain", "ba2"]["delta"] == listed[wanted[1]]["delta"]
    assert any("identical for" in result and "computed comparisons" in result for _, result in r.checks)


def test_the_reported_score_is_two_labels_on_the_three_class_version(made_up):
    """ba2t / acc2t score supported vs. unsupported on the three-class version's statements only (CAP out);
    ba2 / acc2 the same on the complete version, CAP included."""
    _, r = made_up
    three = {h: sum(1 for x in FB.set_items("bigpilot")[h] if x["item_id"] in FB.three_class_ids()) for h in FB.ARMS}
    full = {h: len(FB.set_items("bigpilot")[h]) for h in FB.ARMS}
    assert three["scientific"] < full["scientific"]               # CAP sits in the scientific half only
    d3, dc = r.gaps["opus55:plain", "ba2t"], r.gaps["opus55:plain", "ba2"]
    assert d3["n"] == three and dc["n"] == full                   # the made-up plain Opus answers every statement
    assert d3["delta"] != dc["delta"]
    cell = r.cells["opus55:plain"][DG.cell_key("ba2t", "scientific")]
    assert cell.n_scored == three["scientific"] and math.isclose(cell.balanced_accuracy, d3["scientific"])
    assert DG.SCORES["ba2t"].sd_key == DG.SCORES["ba2"].sd_key == "two_label_ba"    # both versions use the two-label SD rows


def test_the_two_label_t1_check_finds_its_table_and_a_difference(made_up, tmp_path):
    from types import SimpleNamespace

    from src import report_final as RF

    _, r = made_up
    run = r.loaded.infos["sonnet55:plain"].run
    folder = tmp_path / "tables" / RF.SET_DIRS["three_class"]
    folder.mkdir(parents=True)
    headers, body = RF.metric_rows(RF._by_arm(OM.joined_rows(run, "three_class")), "S1", 20)
    (folder / "T1.md").write_text("# T1\n\n" + RF._table(headers, body) + "\n", encoding="utf-8")
    info = SimpleNamespace(key="sonnet55:plain", run=run, tables=tmp_path / "tables")
    assert DG.check_t1_two_label(info, 20) == []
    (folder / "T1.md").write_text("# T1\n\nsomething else\n", encoding="utf-8")
    assert "two-label rows" in DG.check_t1_two_label(info, 20)[0]
    assert DG.check_t1_two_label(SimpleNamespace(key="k", run=run, tables=None), 20) == ["k: no table folder"]


def test_the_sds_of_a_gap_and_of_a_change_combine_the_rows_involved(made_up):
    _, r = made_up
    assert math.isclose(r.gap_sd("luna:plain", "ba2"), math.sqrt(2) * SD)
    assert math.isclose(r.q1_sd(DG.Q1_PAIRS[0], "acc2"), 2 * SD)
    assert math.isclose(r.q3_sd("sonnet55", "briefs", "ba3"), 2 * SD)
    assert math.isclose(r.gate_sd("sonnet55", "briefs", "ba2"), math.sqrt(2) * SD)
    assert r.gap_sd("luna:plain", "ba2t") == r.gap_sd("luna:plain", "ba2")      # the same two-label rows
    without = DG.Result(r.loaded, r.resamples, r.seed, r.cells, r.gaps, r.q1, r.q3, r.halves, r.gate,
                        {k: v for k, v in r.sds.items() if k != ("luna", "plain")}, r.unanswered, r.checks)
    assert without.gap_sd("luna:plain", "ba2t") is None and without.q1_sd(DG.Q1_PAIRS[1], "ba2t") is None


def test_the_gate_and_table_y_hold_the_passing_constructions(made_up):
    _, r = made_up
    passing = r.passing("ba2t")
    assert ("sonnet55", "rationale") in passing and ("luna", "briefs") in passing
    # the gate is Section 5.1's, on the complete version, whichever version the gap is read on
    assert passing == r.passing("ba2") and r.passing("acc2t") == r.passing("acc2")
    assert r.gate_rule("luna", "briefs", "ba2t") == r.gate_rule("luna", "briefs", "ba2")
    assert {s for _, _, s in r.gate} == set(DG.GATE_SCORES)
    y = DG.table_y(r)
    labels = [(row[0], row[1]) for row in y.rows]
    assert ("Sonnet 5.5", "Plain detector") in labels and ("Sonnet 5.5", "+ Rationale") in labels
    assert y.rows[labels.index(("Sonnet 5.5", "Plain detector"))][-1] == ""           # no change on the plain row
    q2 = DG.q2_table(r, "ba2t")
    assert len(q2.rows) == len(passing) and all(row[5] in ("yes", "no") for row in q2.rows)


def test_statements_without_a_verdict_are_counted_and_a_half_over_5_percent_is_void(made_up):
    _, r = made_up
    sci = FB.set_items("bigpilot")["scientific"]
    in_three = sum(1 for x in sci[:FAILED] if x["item_id"] in FB.three_class_ids())
    assert r.unanswered["luna:wrapper"]["complete"]["scientific"] == {"client_error": FAILED}
    assert r.unanswered["luna:wrapper"]["three_class"]["scientific"] == ({"client_error": in_three} if in_three else {})
    assert r.gaps["luna:wrapper", "ba2"]["n"]["scientific"] == len(sci) - FAILED
    three_total = sum(1 for x in sci if x["item_id"] in FB.three_class_ids())
    assert r.gaps["luna:wrapper", "ba2t"]["n"]["scientific"] == three_total - in_three
    rows = {(row[0], row[1], row[2], row[3]): row for row in DG.unanswered_table(r).rows}
    assert rows["GPT-6 Luna", "+ RefChecker", "complete version", "scientific"][-1].startswith("VOID")
    assert rows["GPT-6 Luna", "+ RefChecker", "complete version", "general"][-1] == "no"
    void_three = in_three / three_total > EC.VOID_SHARE
    assert rows["GPT-6 Luna", "+ RefChecker", "three-class version", "scientific"][-1].startswith("VOID") == void_three


def test_the_tables_render_and_check_doc_holds_them(made_up, tmp_path):
    _, r = made_up
    generated = DG.rendered(DG.tables(r))
    assert {"table_x/A", "table_x/B", "table_x_c", "h2", "q1/ba2t", "q3/acc2t", "q3_counts", "table_y/A", "bounding",
            "three_class_x", "complete_x", "q1/ba2", "q3/acc2", "gaps/ba2t", "gaps/ba3", "gate/ba2", "unanswered",
            "sd_sources", "sources", "checks"} <= set(generated)
    assert "gate/ba2t" not in generated                  # the gate is Section 5.1's, on the complete version
    statements = {(row[0], row[1]): row for row in DG.statements_table().rows}
    for version, words in (("three_class", "three-class version"), ("complete", "complete version")):
        for half in FB.ARMS:
            n = sum(1 for x in FB.set_items("bigpilot")[half]
                    if version == "complete" or x["item_id"] in FB.three_class_ids())
            row = statements[words, half]
            assert int(row[2]) == n == sum(int(x) for x in row[3:6]) + sum(int(x) for x in row[6].split(" / "))
    assert statements["three-class version", "scientific"][6] == "0 / 0"          # no CAP answer in it
    assert "two-label balanced accuracy, three-class version" in DG.table_x(r).title
    assert "Opus 5.5 − Sonnet 5.5" in generated["table_x/A"] and "Sonnet 5.5 − GPT-6 Luna" in generated["table_x/A"]
    doc = tmp_path / "doc.md"
    doc.write_text("# 5.3\n\n" + "\n\n".join(generated.values()) + "\n", encoding="utf-8")
    assert DG.check_doc(doc, generated) == []
    doc.write_text(doc.read_text(encoding="utf-8") + "\nA typed number: 0.9876.\n", encoding="utf-8")
    assert DG.check_doc(doc, generated) == ["the file writes '0.9876', which no table computed now holds"]


def test_both_figures_and_the_json_are_written_without_overlaps(made_up, tmp_path):
    _, r = made_up
    written = DG.draw_figures(r, tmp_path / "fig")
    assert sorted(p.name for p in written) == sorted(f"{stem}.{ext}" for stem in DG.FIGURE_STEMS.values()
                                                     for ext in ("png", "svg"))
    data = json.loads(json.dumps(DG.figure_json(r)))
    main = data["figures"][DG.FIGURE_STEMS["main"]]
    assert len(main) == 1 and len(main[0]["markers"]) == 3 + 2 * len(DG.CONSTRUCTIONS)
    assert set(main[0]["plain_gap_lines"]) == {OM.MODEL_NAMES[m] for m in DG.MODELS}
    both = data["figures"][DG.FIGURE_STEMS["with_accuracy"]]
    assert [p["unit"] for p in both] == ["0-1", "percentage points"]
    acc = r.gaps["opus55:plain", "acc2t"]["delta"]
    assert math.isclose(both[1]["plain_gap_lines"]["Claude Opus 5.5"], 100 * acc)


def test_a_missing_anthropic_run_stops_the_computation_and_a_draft_marks_it(made_up, tmp_path):
    import matplotlib.pyplot as plt

    registry, _ = made_up
    without = {k: v for k, v in registry.items() if k != "sonnet55:critic"}
    with pytest.raises(DG.AnthropicRunsMissing, match=r"Claude Sonnet 5\.5, \+ Rationale \+ Critic"):
        _compute(without)
    draft = _compute(without, allow_missing=True)
    assert draft.draft and draft.category("sonnet55", "critic", "ba2t") == DG.NOT_RUN
    assert "| Sonnet 5.5 | + Rationale + Critic | not run yet |" in DG.q3_table(draft, "ba2t").render()
    fig = DG.draw_figure(draft, DG.REPORTED_SCORES)
    assert any("not run yet" in t.get_text() for ax in fig.axes for t in ax.texts) and DG.overlaps(fig) == []
    plt.close(fig)


def test_a_missing_luna_run_stops_too(made_up):
    registry, _ = made_up
    with pytest.raises(DG.DomainGapError, match="luna:briefs") as err:
        _compute({k: v for k, v in registry.items() if k != "luna:briefs"})
    assert not isinstance(err.value, DG.AnthropicRunsMissing)
