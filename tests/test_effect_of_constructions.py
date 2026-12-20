"""analysis/effect_of_constructions.py and analysis/forest_figure.py on made-up data: Section 4.4's rule and the four
categories, positive for both models, the bounding numbers, the sign check, the SD of a difference, the SD document's
three-class rows, the tables, the figures and --check-doc. No run is read, no bootstrap is drawn, and the gitignored
scratchpad module is never imported."""

from __future__ import annotations

import math

import pytest

from analysis import effect_of_constructions as E
from analysis import final_benchmark_main as FM
from analysis import forest_figure as FF
from analysis import run_to_run_sd_appendix as RA

NAN = float("nan")


# ---- Section 4.4's rule and the categories ----------------------------------------------------------------
@pytest.mark.parametrize("delta, lo, hi, sd, category, supported, fails", [
    (+0.030, +0.010, +0.050, 0.010, E.SUPPORTED, True, ()),
    (+0.030, +0.010, +0.050, None, E.SUPPORTED, True, ()),                       # no SD: two conditions only
    (+0.008, -0.004, +0.020, 0.005, E.SLIGHTLY, False, ("interval",)),           # interval covers zero
    (+0.004, +0.001, +0.007, 0.006, E.SLIGHTLY, False, ("SD",)),                 # within its SD
    (+0.003, -0.010, +0.016, 0.006, E.SLIGHTLY, False, ("interval", "SD")),      # both
    (-0.050, -0.080, -0.020, 0.010, E.WORSE, False, ("sign",)),
    (-0.050, -0.080, -0.020, None, E.WORSE, False, ("sign",)),
    (-0.004, -0.007, -0.001, 0.006, E.NO_CLEAR, False, ("sign", "SD")),          # negative, within its SD
    (-0.004, -0.020, +0.012, 0.002, E.NO_CLEAR, False, ("sign", "interval")),    # negative, interval covers zero
    (0.0, -0.010, +0.010, 0.005, E.NO_CLEAR, False, ("sign", "interval", "SD")),
])
def test_the_rule_and_the_categories(delta, lo, hi, sd, category, supported, fails):
    rule = E.apply_rule(delta, lo, hi, sd)
    assert (rule.category, rule.supported, rule.fails) == (category, supported, fails)
    assert rule.sd_checked is (sd is not None)


def test_the_sd_condition_is_strict():
    """"larger than its SD": a difference equal to its SD does not pass."""
    assert E.apply_rule(0.010, 0.002, 0.018, 0.010).category == E.SLIGHTLY
    assert E.apply_rule(-0.010, -0.018, -0.002, 0.010).category == E.NO_CLEAR


def test_a_comparison_without_a_number_is_not_run_yet():
    rule = E.apply_rule(NAN, NAN, NAN, 0.01)
    assert (rule.category, rule.supported) == (E.NOT_RUN, None)
    assert E.apply_rule(None, None, None, None).category == E.NOT_RUN


def test_slightly_better_records_how_far_it_falls_short():
    rule = E.apply_rule(0.008, -0.004, 0.020, 0.005)
    assert rule.below_zero == pytest.approx(0.004)
    assert rule.ratio == pytest.approx(1.6)
    assert E.keeps_from_counting(rule) == "interval"
    assert E.keeps_from_counting(E.apply_rule(0.003, -0.010, 0.016, 0.006)) == "interval and SD"
    assert E.keeps_from_counting(E.apply_rule(0.004, 0.001, 0.007, 0.006)) == "SD"
    assert E.apply_rule(0.004, 0.001, 0.007, 0.006).below_zero is None     # its interval excludes zero


def test_the_rule_text():
    assert E.rule_text(E.apply_rule(0.03, 0.01, 0.05, 0.01)) == "supported"
    assert E.rule_text(E.apply_rule(0.03, 0.01, 0.05, None)) == f"supported ({E.NO_SD_TEXT})"
    assert E.rule_text(E.apply_rule(-0.05, -0.08, -0.02, 0.01)) == "not supported: sign"
    assert E.rule_text(E.apply_rule(NAN, NAN, NAN, 0.01)) == E.NOT_RUN


# ---- positive for both, bounding, the sign check ------------------------------------------------------------
def test_positive_for_both_models():
    deltas = {"rationale": {"sonnet55": 0.01, "luna": 0.002}, "critic": {"sonnet55": 0.01, "luna": -0.002},
              "wrapper": {"sonnet55": -0.1, "luna": -0.1}, "briefs": {"sonnet55": 0.0, "luna": 0.01},
              "summary_graph_doc": {"sonnet55": NAN, "luna": 0.01}}
    yes, no, missing = E.positive_for_both(deltas)
    assert yes == ["rationale"]
    assert no == ["critic", "wrapper", "briefs"]                  # zero is not above zero
    assert missing == ["wrapper_claim_fix", "summary_graph_doc"]  # absent, or one model without a number


def test_bounding_gives_the_largest_difference_and_the_farthest_interval_end():
    cells = [("a", -0.004, -0.016, +0.009, E.NO_CLEAR), ("b", +0.006, -0.008, +0.031, E.SLIGHTLY),
             ("c", -0.011, -0.025, +0.003, E.NO_CLEAR), ("d", NAN, NAN, NAN, E.NOT_RUN)]
    b = E.bounding(cells)
    assert b["n"] == 3
    assert b["largest"] == {"label": "c", "delta": -0.011}
    assert b["farthest_end"] == {"label": "b", "end": "upper", "value": 0.031}
    assert E.bounding([]) is None


def test_the_sign_check_lists_only_the_comparisons_that_disagree():
    rows = [("same", {"balanced_accuracy": 0.01, "macro_f1": 0.02, "accuracy": 0.001}),
            ("f1", {"balanced_accuracy": 0.01, "macro_f1": -0.002, "accuracy": 0.003}),
            ("zero", {"balanced_accuracy": 0.01, "macro_f1": 0.01, "accuracy": 0.0}),
            ("missing", {"balanced_accuracy": NAN, "macro_f1": 0.01, "accuracy": 0.01})]
    got = E.sign_disagreements(rows, "balanced_accuracy")
    assert [label for label, _ in got] == ["f1", "zero"]


# ---- the run-to-run SDs ------------------------------------------------------------------------------------
def _source(sd: float | None) -> E.SdSource:
    return E.SdSource("luna", "x", "entry", "pilot", "prompt", (),
                      {s: {g: sd for g in E.GROUPS} for s in E.SCORES})


def test_the_sd_of_a_difference_combines_both_configurations_sds():
    sds = {("luna", "plain"): _source(0.003), ("luna", "rationale"): _source(0.004),
           ("luna", "critic"): _source(None)}
    assert E.sd_of_difference(sds, "luna", "plain", "rationale", "two_label_ba") == pytest.approx(0.005)
    assert E.sd_of_difference(sds, "luna", "plain", "critic", "two_label_ba") is None     # one has none
    assert E.sd_of_difference(sds, "luna", "plain", "briefs", "two_label_ba") is None     # not in the list


SD_DOC = """# SDs

## Part 2 — The mirrored pilot

#### Raw thing

| Score | Half | Run 1 | Run 2 | Run 3 | Mean | SD between runs |
|---|---|---:|---:|---:|---:|---:|
| Three-class balanced accuracy (supported / contradicted / not mentioned) | Scientific half | 0.7000 | 0.7100 | 0.7200 | 0.7100 | 0.0100 |
|  | General half | 0.8000 | 0.8000 | 0.8000 | 0.8000 | 0.0000 |
|  | Pooled | 0.7500 | 0.7600 | 0.7700 | 0.7600 | 0.0100 |
| Three-class macro-F1 (supported / contradicted / not mentioned) | Scientific half | 0.1 | 0.1 | 0.1 | 0.1 | 0.0 |

#### Other thing

| Score | Half | Run 1 | Run 2 | Run 3 | Mean | SD between runs |
|---|---|---:|---:|---:|---:|---:|
| Three-class balanced accuracy (supported / contradicted / not mentioned) | Pooled | 0.1 | 0.2 | 0.3 | 0.2 | 0.1 |

## Part 3 — The final-benchmark pilot

#### Raw thing

| Score | Half | Run 1 | Run 2 | Run 3 | Mean | SD between runs |
|---|---|---:|---:|---:|---:|---:|
| Three-class balanced accuracy (supported / contradicted / not mentioned) | Pooled | 0.9 | 0.9 | 0.9 | 0.9 | 0.0 |
"""
BA3 = "Three-class balanced accuracy (supported / contradicted / not mentioned)"


def test_the_sd_documents_three_class_rows_are_read_per_entry_and_part():
    cells = E._doc_cells(SD_DOC, 2, "Raw thing", BA3)
    assert cells == {"Scientific half": ["0.7000", "0.7100", "0.7200", "0.7100", "0.0100"],
                     "General half": ["0.8000", "0.8000", "0.8000", "0.8000", "0.0000"],
                     "Pooled": ["0.7500", "0.7600", "0.7700", "0.7600", "0.0100"]}
    assert E._doc_cells(SD_DOC, 3, "Raw thing", BA3) == {"Pooled": ["0.9", "0.9", "0.9", "0.9", "0.0"]}
    assert E._doc_cells(SD_DOC, 2, "Missing", BA3) == {}
    with pytest.raises(E.EffectError):
        E._doc_cells(SD_DOC, 4, "Raw thing", BA3)


# ---- the comparisons list ------------------------------------------------------------------------------------
def test_every_comparison_here_is_one_of_the_lists():
    """The pooled numbers are checked against the comparisons list's: each must name one of its ids, with the same
    two runs, version, grading and metric."""
    listed = {c["id"]: c for c in FM.MAIN_LIST}
    pairs = [(c, "plain") for c in E.CONSTRUCTIONS] + E._bc_pairs()
    for model in E.MODELS:
        for b, a in pairs:
            for score, sc in E.SCORES.items():
                comp = listed[E._list_id(model, b, a, score)]
                assert (comp["a"], comp["b"]) == (f"{model}:{a}", f"{model}:{b}")
                assert (comp["version"], comp["grading"]) == (sc.version, sc.grading)
                assert comp.get("metric", "balanced_accuracy") == sc.metric


def test_compute_stops_when_a_configuration_has_no_run():
    with pytest.raises(E.EffectError, match="14 configurations have no registered run"):
        E.compute(registry={})


# ---- the tables, on a made-up result ---------------------------------------------------------------------------
def _d(delta: float, lo: float, hi: float, n: int = 970, fixed: int = 10, broke: int = 5) -> dict:
    return {"delta": delta, "lo": lo, "hi": hi, "p_bootstrap": 0.04, "n": n, "only_b_right": fixed,
            "only_a_right": broke, "missing": {"a": 0, "b": 0}, "point_a": 0.8, "point_b": 0.8 + delta}


def _result() -> E.Result:
    """Luna: every construction run; Sonnet 5.5: only + RefChecker run, the rest "not run yet"."""
    runs = {}
    for model in E.MODELS:
        for c in E.CONFIGS:
            ok = model == "luna" or c in ("plain", "wrapper")
            rc = E.RunCheck(f"{model}:{c}", model, c, ok)
            if ok:
                rc.run_ids, rc.conditions, rc.effort = ("r1", "r2"), ("AN",), "effort_high"
                rc.route, rc.route_words = "x (OpenAI API)", ("OpenAI API",)
                rc.answered, rc.missing = {"scientific": 479, "general": 491}, {"scientific": 0, "general": 0}
                rc.files = ("results/predictions/predictions_r1.jsonl",)
            runs[rc.key] = rc
    runs["luna:rationale"].effort = "effort_xhigh"
    values = {"rationale": (+0.008, -0.004, +0.020), "critic": (+0.030, +0.010, +0.050),
              "wrapper": (-0.120, -0.145, -0.095), "wrapper_claim_fix": (-0.004, -0.016, +0.008),
              "briefs": (+0.004, +0.001, +0.007), "summary_graph_doc": (-0.011, -0.025, +0.003)}
    h5, rules, sd_diff, sign = {}, {}, {}, {}
    for model in E.MODELS:
        for c in E.CONSTRUCTIONS:
            run = runs[f"{model}:{c}"].registered
            for score in E.SCORES:
                for g in E.GROUPS:
                    h5[model, c, score, g] = _d(*values[c]) if run else E._nan_result()
                sd_diff[model, c, score] = 0.005
                d = h5[model, c, score, "pooled"]
                rules[model, c, score] = E.apply_rule(d["delta"], d["lo"], d["hi"], 0.005)
            if run:
                for version in E.SIGN_CHECK:
                    sign[version, model, c] = {"balanced_accuracy": values[c][0], "macro_f1": values[c][0],
                                               "accuracy": -values[c][0] if c == "critic" else values[c][0]}
    bc = {(m, b, a, s): (_d(0.1, 0.08, 0.12) if m == "luna" else E._nan_result())
          for m in E.MODELS for b, a in E._bc_pairs() for s in E.SCORES}
    sds = {(m, c): _source(0.003) for m in E.MODELS for c in E.CONFIGS}
    unanswered = {k: {"scientific": {}, "general": {"refusal": 30} if k == "luna:briefs" else {}}
                  for k, rc in runs.items() if rc.registered}
    return E.Result(runs, sds, h5, rules, sd_diff, bc, sign,
                    {"sonnet55": None, "luna": {"n": 970, "changed_label": 29, "changed_supported_vs_not": 18,
                                                "fixed_two_label": 7, "broke_two_label": 11, "n_three_class": 909,
                                                "fixed_three_class": 6, "broke_three_class": 17}},
                    {"sonnet55": None, "luna": {"present": True, "store": "s",
                                                "scientific": {"n": 479, "evidence_opt_out": 12, "claim_opt_out": 3,
                                                               "both_opt_out": 0},
                                                "general": {"n": 491, "evidence_opt_out": 326, "claim_opt_out": 1,
                                                            "both_opt_out": 1}}},
                    unanswered, [], ["checked"], 10000, False)


def _table(r: E.Result, key: str) -> RA.Table:
    return next(t for t in E.tables(r) if t.key == key)


def test_the_h5_table_names_category_rule_and_marks_what_is_not_run():
    t = _table(_result(), "h5_ba")
    rows = {(row[0], row[1]): row for row in t.rows}
    assert rows["GPT-6 Luna", "+ Rationale + Critic"][8:10] == ("supported", E.SUPPORTED)
    assert rows["GPT-6 Luna", "+ Rationale"][2] == "+0.008 [−0.004, +0.020]"
    assert rows["GPT-6 Luna", "+ Rationale"][9] == E.SLIGHTLY
    assert rows["GPT-6 Luna", "+ RefChecker"][9] == E.WORSE
    assert rows["Sonnet 5.5", "+ Briefs"][2] == E.NOT_RUN
    assert rows["Sonnet 5.5", "+ RefChecker"][6:8] == ("10", "5")          # fixed, broke
    acc = {(row[0], row[1]): row for row in _table(_result(), "h5_acc").rows}
    assert acc["GPT-6 Luna", "+ Rationale"][2] == "+0.8 pp [−0.4, +2.0]"
    assert acc["GPT-6 Luna", "+ Rationale"][4] == "0.5 pp"


def test_the_slightly_better_table_says_what_keeps_each_from_counting():
    t = _table(_result(), "slightly_ba")
    got = {row[1]: row for row in t.rows}
    assert set(got) == {"+ Rationale", "+ Briefs"}                       # Luna only: Sonnet's are not run
    assert got["+ Rationale"][5:8] == ("interval", "0.004", "1.60")
    assert got["+ Briefs"][5:8] == ("SD", E.DASH, "0.80")


def test_the_positive_bounding_and_sign_tables():
    r = _result()
    pos = _table(r, "positive_both").rows[0]
    assert pos[1] == "none" and "+ RefChecker" in pos[2] and "+ Rationale" in pos[3]
    bound = _table(r, "bounding").rows
    assert bound[0][2:] == ("the largest difference in absolute value", "−0.120", "Sonnet 5.5 + RefChecker")
    sign = _table(r, "sign_check").rows
    assert [(row[0], row[1]) for row in sign] == [("GPT-6 Luna", "+ Rationale + Critic")]


def test_the_unanswered_table_flags_a_void_half():
    rows = {(row[0], row[1], row[2]): row for row in _table(_result(), "unanswered").rows}
    assert rows["GPT-6 Luna", "+ Briefs", "general half"][3:] == ("30", "refusal 30", "VOID (over 5%)")
    assert rows["GPT-6 Luna", "+ Briefs", "scientific half"][5] == "no"
    assert rows["Sonnet 5.5", "+ Briefs", E.DASH][4] == E.NOT_RUN


def test_the_differences_table_names_effort_changes():
    rows = {(row[0], row[1]): row for row in _table(_result(), "differences").rows}
    assert rows["GPT-6 Luna", "+ Rationale"][2] == "effort_high (plain) → effort_xhigh"
    assert rows["GPT-6 Luna", "+ Briefs"][2:4] == ("same", "same")


def test_check_doc_passes_the_tables_and_catches_a_changed_number(tmp_path):
    rendered = RA.rendered(E.tables(_result()))
    doc = tmp_path / "doc.md"
    doc.write_text("# 5.1\n\nThe critic fixed 7.\n\n" + "\n\n".join(rendered.values()) + "\n", encoding="utf-8")
    assert RA.check_doc(doc, rendered) == []
    doc.write_text(doc.read_text(encoding="utf-8") + "\nA difference of +0.123.\n", encoding="utf-8")
    assert any("+0.123" in p for p in RA.check_doc(doc, rendered))


# ---- the figures ------------------------------------------------------------------------------------------------
def test_figure_panels_follow_the_figures_order_and_scale_accuracy_to_points():
    r = _result()
    ba, acc = E.figure_panels(r, ("two_label_ba", "accuracy"))
    assert [g.header for g in ba.groups] == [E.PAPER_NAME[c] for c in E.CONSTRUCTIONS]
    assert [p.label for p in ba.groups[0].points] == ["Sonnet 5.5", "GPT-6 Luna"]
    luna = acc.groups[0].points[1]
    assert (luna.diff, luna.band) == (pytest.approx(0.8), pytest.approx(0.5))
    assert ba.groups[0].points[0].diff is None                             # Sonnet 5.5 + Rationale: not run yet


def test_the_forest_figure_draws_without_overlap_and_saves_png_and_svg(tmp_path):
    fig, shown = FF.draw(E.figure_panels(_result(), ("two_label_ba",)), values=True)
    assert shown and FF.overlaps(fig) == []
    paths = FF.save(fig, tmp_path, "f")
    assert [p.name for p in paths] == ["f.png", "f.svg"] and all(p.stat().st_size > 0 for p in paths)
    two, shown2 = FF.draw(E.figure_panels(_result(), ("two_label_ba", "accuracy")), values=True)
    assert not shown2 and FF.overlaps(two) == []          # no values column on two panels
    FF.plt.close("all")


def test_panels_with_different_rows_are_refused():
    a = FF.Panel((FF.Group("h", (FF.Point("x", 0.1, 0.0, 0.2),)),), "x")
    b = FF.Panel((FF.Group("h", (FF.Point("y", 0.1, 0.0, 0.2),)),), "x")
    with pytest.raises(ValueError):
        FF.draw([a, b])


def test_points_and_signs():
    assert FF.excludes_zero(FF.Point("x", 0.02, 0.001, 0.04))
    assert not FF.excludes_zero(FF.Point("x", 0.02, -0.001, 0.04))
    assert not FF.Point("x", None).has_number and not FF.Point("x", 0.1, NAN, 0.2).has_number
    assert FF.fmt_signed(0.0123) == "+0.012" and FF.fmt_signed(-0.0344) == "−0.034"
    assert FF.fmt_signed(0.0) == "0.000"
    assert FF.fmt_signed(0.0003) == "+0.000" and FF.fmt_signed(-0.0003) == "−0.000"   # keeps its side of zero
    assert math.isclose(FF.limits(FF.Panel((FF.Group("h", (FF.Point("x", 0.1, 0.0, 0.2, band=0.05),)),), "x"))[1],
                        0.2 + 0.08 * 0.25)


# ---- statements without a verdict: a --skip-item row, and the brief writers' routes -------------------------
def test_a_critic_skip_reads_as_the_first_pass_gap_not_a_time_limit(tmp_path, monkeypatch):
    """A critic row written by --skip-item is recorded as a time-limit skip; when its first pass has no
    verdict there, the reason says so. Any other --skip-item row reads "skipped without a call"."""
    import json
    from types import SimpleNamespace

    from src import final_benchmark as FB

    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr(FB, "set_items", lambda name: {"scientific": [{"item_id": "s1"}],
                                                        "general": [{"item_id": "g1"}, {"item_id": "g2"}]})
    (tmp_path / "manifest").mkdir()
    preds = tmp_path / "results" / "predictions"
    preds.mkdir(parents=True)
    critic, first = "20990101T000000Z_condACN_effort_xhigh", "20990101T000000Z_condARN_effort_xhigh"
    (tmp_path / "manifest" / f"{critic}.json").write_text(json.dumps({"first_pass": {"first_pass_run_id": first}}),
                                                         encoding="utf-8")
    skip = {"parse_status": "client_error", "failure_kind": "time_limit", "pred_3class": "parse_failure",
            "parse_detail": "x: skipped on instruction, without a call (--skip-item): it ran far past the limit"}

    def write(rid, rows):
        (preds / f"predictions_{rid}.jsonl").write_text("".join(json.dumps(r) + "\n" for r in rows), encoding="utf-8")

    write(first, [{"item_id": "s1", "pred_3class": "supported"}, {"item_id": "g1", "pred_3class": "parse_failure"},
                  {"item_id": "g2", "pred_3class": "supported"}])
    write(critic, [{"item_id": "s1", "pred_3class": "supported", "parse_status": "tool_call"},
                   {"item_id": "g1", **skip}, {"item_id": "g2", **skip}])
    run = SimpleNamespace(verdicts={"s1": "supported", "g1": None, "g2": None})
    got = E.failure_reasons("sonnet55:critic", {"run_ids": (critic,)}, run)
    assert got == {"scientific": {}, "general": {"no first-pass verdict, skipped without a call": 1,
                                                 "skipped without a call": 1}}
    assert E.failure_reasons("sonnet55:rationale", {"run_ids": (critic,)}, run) == \
        {"scientific": {}, "general": {"skipped without a call": 2}}


def test_brief_writers_are_named_by_their_route():
    assert E._writer_route("claude-sonnet-5-5-cc") == "Claude Code command-line tool"
    assert E._writer_route("claude-sonnet-5-5-api") == "Anthropic API"
    assert E._writer_route("gpt-6-luna") == "OpenAI API"
    assert E._writer_route("no-such-model") == "no-such-model"
