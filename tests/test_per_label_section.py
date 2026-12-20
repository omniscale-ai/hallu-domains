"""analysis.per_label_section (Section 5.5) on made-up data: the pattern rules (the 0.02 threshold as written, a shared
direction, a single cell never a pattern), the heatmaps' order by Section 5.1's category blocks, the per-label F1, the
over-call shares and the precision of "not mentioned" read off a cell, the verdicts, the row labels and cell texts of the
figure, the checks against the published T1.md / T5.md, the stop on a missing Anthropic run, and one end-to-end
computation over made-up runs of all fifteen configurations on the big pilot's statements (tables, --check-doc, both
heatmaps, the JSON)."""

from __future__ import annotations

import dataclasses
import json
import math
import random
from pathlib import Path

import pytest

from analysis import effect_of_constructions as EC
from analysis import final_benchmark_main as FM
from analysis import overall_model_comparison as OM
from analysis import per_label_section as PL
from analysis.mvkg_vs_raw_scores import check_doc, rendered
from src import final_benchmark as FB
from src import report_final as RF
from src.schema import GOLD_3CLASS
from src.score import SCOPE_TWO_CLASS, label_scores, score_cell


# ---------------------------------------------------------------------------------------
# the pattern rules
# ---------------------------------------------------------------------------------------
def test_an_f1_change_under_0_02_as_written_is_no_clear_change():
    assert PL.clear_direction(0.02) == 1
    assert PL.clear_direction(-0.0201) == -1
    assert PL.clear_direction(0.0196) == 1            # written 0.020: at the threshold
    assert PL.clear_direction(0.0194) == 0            # written 0.019
    assert PL.clear_direction(-0.0149) == 0
    assert PL.clear_direction(None) is None and PL.clear_direction(float("nan")) is None


def test_counts_are_read_by_their_direction_alone():
    assert [PL.count_direction(x) for x in (3, -1, 0, 0.004, None)] == [1, -1, 0, 1, None]


def test_a_pattern_needs_two_cells_or_more_all_pointing_the_same_clear_way():
    assert PL.shared_direction([1]) is None                       # a single cell is never a pattern
    assert PL.shared_direction([1, 1]) == 1
    assert PL.shared_direction([-1, -1, -1, -1]) == -1
    assert PL.shared_direction([1, -1]) is None
    assert PL.shared_direction([0, 0]) is None                    # "no clear change" everywhere is not a pattern
    assert PL.shared_direction([1, 0]) is None
    assert PL.shared_direction([1, None]) is None                 # a cell not run yet


def test_a_verdict_holds_only_when_every_cell_points_the_wanted_way():
    assert PL.verdict_answer([1, 1, 1]) == PL.HOLDS
    assert PL.verdict_answer([1, -1]) == PL.PARTLY
    assert PL.verdict_answer([-1, 0]) == PL.NOT_HOLD
    assert PL.verdict_answer([1, None]) == PL.NOT_RUN
    assert PL.verdict_answer([1]) == PL.SINGLE


# ---------------------------------------------------------------------------------------
# the heatmaps' order
# ---------------------------------------------------------------------------------------
def test_rows_go_by_category_block_first_then_the_difference():
    entries = {"rationale": (EC.SLIGHTLY, 0.030), "critic": (EC.SUPPORTED, 0.020), "wrapper": (EC.WORSE, -0.12),
               "wrapper_claim_fix": (EC.WORSE, -0.10), "briefs": (EC.NO_CLEAR, -0.004),
               "summary_graph_doc": (EC.NOT_RUN, None)}
    order = PL.ranked(entries)
    assert order == ["critic", "rationale", "briefs", "wrapper_claim_fix", "wrapper", "summary_graph_doc"]
    blocks = PL.blocks_of(order, {c: cat for c, (cat, _) in entries.items()})
    assert [cat for cat, _ in blocks] == [EC.SUPPORTED, EC.SLIGHTLY, EC.NO_CLEAR, EC.WORSE, EC.NOT_RUN]
    assert blocks[3][1] == ["wrapper_claim_fix", "wrapper"]
    # by the difference alone the supported construction would sit below the slightly better one
    assert PL.order_by_difference_alone(entries)[:2] == ["rationale", "critic"]


def test_equal_differences_keep_section_5_1s_order():
    entries = {c: (EC.NO_CLEAR, -0.01) for c in PL.CONSTRUCTIONS}
    assert PL.ranked(entries) == list(PL.CONSTRUCTIONS)


# ---------------------------------------------------------------------------------------
# a cell's per-label numbers
# ---------------------------------------------------------------------------------------
def _rows(spec: dict[tuple[str, str], int]) -> list[dict]:
    """(gold, said) -> how many statements: rows ``score_cell`` accepts."""
    out = []
    for (gold, said), n in spec.items():
        for _ in range(n):
            i = len(out)
            out.append({"item_id": f"made:{i}", "cluster_id": f"c{i}", "gold_3class": gold,
                        "gold_binary": 0 if gold == "supported" else 1, "pred_3class": said})
    return out


MATRIX = {("supported", "supported"): 7, ("supported", "not_mentioned"): 3,
          ("contradicted", "contradicted"): 2, ("contradicted", "not_mentioned"): 2, ("contradicted", "supported"): 1,
          ("not_mentioned", "not_mentioned"): 1, ("not_mentioned", "supported"): 3}


def test_the_over_call_shares_and_not_mentioned_precision_come_off_the_matrix():
    cell = score_cell(_rows(MATRIX), scope="S3", with_ci=False)
    assert PL.over_call(cell, "supported") == (3, 10)
    assert PL.over_call(cell, "contradicted") == (2, 5)
    assert PL.said_not_mentioned(cell) == 6
    precision, right, said = PL.nm_precision(cell)
    assert (right, said) == (1, 6) and precision == pytest.approx(1 / 6)
    assert PL.share((3, 10)) == pytest.approx(0.3) and PL.share((0, 0)) is None
    assert PL.share_text((3, 10)) == "30.0% (3 of 10)"
    assert PL.precision_text((1 / 6, 1, 6)) == "0.167 (1 of 6)"


def test_a_run_that_never_says_not_mentioned_has_no_precision():
    cell = score_cell(_rows({("supported", "supported"): 4, ("not_mentioned", "supported"): 2}), scope="S3",
                      with_ci=False)
    precision, right, said = PL.nm_precision(cell)
    assert precision is None and (right, said) == (0, 0)
    assert PL.precision_text((precision, right, said)) == "— (never said)"


def test_the_per_label_f1_is_label_scores_on_the_two_label_grading():
    cell = score_cell(_rows(MATRIX), scope=SCOPE_TWO_CLASS, with_ci=False)
    ls = label_scores(cell)
    # supported: 7 right of 10, said supported 7 + 1 + 3 = 11 -> precision 7/11, recall 7/10
    assert PL.label_f1(cell, "0") == pytest.approx(2 * (7 / 11) * (7 / 10) / ((7 / 11) + (7 / 10)))
    assert PL.label_f1(cell, "1") == pytest.approx(ls["1"]["f1"])
    assert PL.label_values(None, "0") is None


# ---------------------------------------------------------------------------------------
# the figure's texts
# ---------------------------------------------------------------------------------------
def test_a_row_label_breaks_at_its_plus_signs_and_never_inside_a_name():
    width = lambda text: len(text) / 10          # noqa: E731  (inches per character, made up)
    assert PL.split_label("Luna + Briefs", width, 1.5) == "Luna + Briefs"
    assert PL.split_label("Luna + Summary Graph + Document", width, 1.8) == "Luna\n+ Summary Graph\n+ Document"
    assert PL.split_label("Luna + RefChecker + Statement Context", width, 1.8) == \
        "Luna + RefChecker\n+ Statement Context"
    assert PL.split_label("A very long name without a plus", width, 1.0) == "A very long name without a plus"


def test_a_cell_rounding_to_zero_carries_no_sign():
    assert PL.heat_text(0.004) == "0.00" and PL.heat_text(-0.004) == "0.00"
    assert PL.heat_text(0.031) == "+0.03" and PL.heat_text(-0.12) == "−0.12"


# ---------------------------------------------------------------------------------------
# end to end, on made-up runs of every configuration
# ---------------------------------------------------------------------------------------
MODEL_KEYS = {"opus55": "claude-opus-5-5-cc", "sonnet55": "claude-sonnet-5-5-cc", "luna": "gpt-6-luna"}
#: how often each made-up run gives the gold label; + Briefs (Sonnet) far better, so SUPPORTED
RIGHT = {"sonnet55:briefs": 0.97, "sonnet55:wrapper": 0.55, "sonnet55:wrapper_claim_fix": 0.55,
         "luna:wrapper": 0.55, "luna:wrapper_claim_fix": 0.55}
#: the RefChecker runs say "not mentioned" whenever they are wrong (the over-calling made up)
OVER_CALLERS = {"sonnet55:wrapper", "sonnet55:wrapper_claim_fix", "luna:wrapper", "luna:wrapper_claim_fix"}
#: (key, half) -> share of that half left without a verdict
UNANSWERED = {("opus55:plain", "scientific"): 0.08}


def _made_up_rows(key: str, seed: int) -> dict[str, list[dict]]:
    rng = random.Random(seed)
    p_right = RIGHT.get(key, 0.78)
    out = {}
    for arm in FB.ARMS:
        rows = []
        for item in FB.set_items("bigpilot")[arm]:
            gold = item["gold_3class"] or ("supported" if item["gold_binary"] == 0 else "contradicted")
            if rng.random() < p_right:
                pred = gold
            else:
                pred = "not_mentioned" if key in OVER_CALLERS else rng.choice(GOLD_3CLASS)
            row = {"item_id": item["item_id"], "pred_3class": pred, "parse_status": "tool_call"}
            if rng.random() < UNANSWERED.get((key, arm), 0.0):
                row.update(pred_3class="parse_failure", parse_status="client_error", failure_kind="refusal")
            rows.append(row)
        out[arm] = rows
    return out


def _write_registry(folder: Path, keys) -> dict:
    folder.mkdir(parents=True, exist_ok=True)
    registry = {}
    for n, key in enumerate(keys):
        model, config = key.split(":", 1)
        rids = (f"29991231T{n:02d}0000Z_made_up", f"29991231T{n:02d}0001Z_made_up")
        condition = FM.REGISTERED_CONDITION.get(config, "SGD")
        for arm, rid in zip(FB.ARMS, rids):
            rows = [{**r, "prompt_condition": condition, "sub_condition": "effort_high", "model": MODEL_KEYS[model],
                     "judge_prompt": "lenient"} for r in _made_up_rows(key, n)[arm]]
            (folder / f"predictions_{rid}.jsonl").write_text("".join(json.dumps(r) + "\n" for r in rows),
                                                             encoding="utf-8")
        registry[key] = {"run_ids": rids, "predictions_dir": str(folder), "no_manifest": True}
    return registry


def _source(model: str, config: str, value: float) -> EC.SdSource:
    sd = {s: {g: value for g in ("pooled", "scientific", "general")}
          for s in ("two_label_ba", "accuracy", "three_class_ba")}
    return EC.SdSource(model, config, "made-up entry", "mirrored pilot (Part 2)", "lenient + list",
                       (("s1", "g1"), ("s2", "g2"), ("s3", "g3")), sd)


SDS = {tuple(key.split(":", 1)): _source(*key.split(":", 1), 0.004) for key in OM.needed_keys()}


def _compute(registry: dict, **kw):
    return PL.compute(registry, run_checks=False, published=False, sds=SDS, section_5_1=None, resamples=20, **kw)


@pytest.fixture(scope="module")
def made_up(tmp_path_factory):
    registry = _write_registry(tmp_path_factory.mktemp("made_up_runs"), OM.needed_keys())
    return registry, _compute(registry)


def _joined(registry: dict, key: str, version: str, half: str) -> list[dict]:
    run = FM._load(key, dict(registry), "bigpilot")
    return [r for r in OM.joined_rows(run, version) if r["strata"]["arm"] == half]


def test_the_item_files_hold_the_agreed_counts():
    counts = PL.gold_counts()
    assert PL.count_problems(counts) == []
    assert {h: counts["three_class", h]["not_mentioned"] for h in PL.HALVES} == PL.TRUE_NOT_MENTIONED
    from collections import Counter

    moved = {**counts, ("three_class", "general"): counts["three_class", "general"] + Counter({"not_mentioned": 1})}
    problems = PL.count_problems(moved)
    assert len(problems) == 2 and any("not 19" in p for p in problems)


def test_every_configuration_is_scored_per_label_and_half(made_up):
    """Parts A and B on two labels on the three-class version (scope S1); the check on the complete version."""
    registry, r = made_up
    assert not r.draft and set(r.cells) == set(OM.needed_keys())
    assert (r.ab, PL.CELL_SETS[r.ab]) == ("two_label", ("three_class", "S1"))
    assert r.check is not None and r.check.ab == "complete" and r.check.check is None
    for result, version, scope in ((r, "three_class", "S1"), (r.check, "complete", SCOPE_TWO_CLASS)):
        for half in PL.HALVES:
            rows = _joined(registry, "luna:briefs", version, half)
            cell = score_cell(rows, scope=scope, with_ci=False)
            for label in PL.LABELS:
                assert result.f1("luna:briefs", label, half) == pytest.approx(label_scores(cell)[label]["f1"])
                assert result.f1_change("luna", "briefs", label, half) == pytest.approx(
                    result.f1("luna:briefs", label, half) - result.f1("luna:plain", label, half))
            assert result.label_gap("luna", half) == pytest.approx(
                result.f1("luna:plain", "0", half) - result.f1("luna:plain", "1", half))
    # the three-class version holds no CAP answer, so its scientific half scores fewer statements
    assert r.cell("luna:plain", r.ab, "scientific").n_scored < r.check.cell("luna:plain", "complete",
                                                                            "scientific").n_scored
    # Part C reads the three-class version's three classes in both
    assert r.said("luna:plain", "general") == r.check.said("luna:plain", "general")


def test_the_over_call_numbers_are_the_runs_own_counts(made_up):
    registry, r = made_up
    for half in PL.HALVES:
        rows = [x for x in _joined(registry, "sonnet55:wrapper", "three_class", half) if x["pred_3class"]]
        for gold in PL.OVER_CALL_GOLD:
            mine = [x for x in rows if x["gold_3class"] == gold]
            assert r.over_call("sonnet55:wrapper", gold, half) == (
                sum(1 for x in mine if x["pred_3class"] == "not_mentioned"), len(mine))
        said = sum(1 for x in rows if x["pred_3class"] == "not_mentioned")
        assert r.said("sonnet55:wrapper", half) == said
        assert r.said_change("sonnet55", "wrapper", half) == said - r.said("sonnet55:plain", half)
        assert r.said_ratio("sonnet55:wrapper", half) == pytest.approx(said / PL.TRUE_NOT_MENTIONED[half])


def test_the_order_follows_section_5_1s_categories(made_up):
    _, r = made_up
    assert r.category("sonnet55", "briefs") == EC.SUPPORTED and r.order("sonnet55")[0] == "briefs"
    for m in PL.CONSTRUCTION_MODELS:
        cats = [r.category(m, c) for c in r.order(m)]
        assert cats == sorted(cats, key=PL.CATEGORY_ORDER.index)
        assert r.category(m, "wrapper") == EC.WORSE and r.order(m)[-2:] in (
            ["wrapper", "wrapper_claim_fix"], ["wrapper_claim_fix", "wrapper"])


def test_the_made_up_over_calling_is_found_as_a_pattern(made_up):
    _, r = made_up
    found = PL.patterns_c(r)
    hits = [p for p in found if p.finding.startswith("+ RefChecker says") and p.rule == PL.RULE_BOTH]
    assert len(hits) == 1 and "more often" in hits[0].finding
    worse = next(v for v in PL.verdicts(r) if v.claim.startswith("Section 5.1's CLEARLY WORSE"))
    assert worse.answer == PL.HOLDS and PL.RULE_BLOCK in worse.rule and "both models" in worse.rule
    title = PL.verdicts(r)[-1]
    first = PL.verdicts(r)[0].answer
    assert title.numbers == (PL.TITLE_WITH if first == PL.HOLDS else PL.TITLE_WITHOUT)


def test_every_pattern_passes_a_named_rule_and_rests_on_more_than_one_cell(made_up):
    _, r = made_up
    rules = (PL.RULE_DOMAINS, PL.RULE_MODELS, PL.RULE_BOTH, PL.RULE_BLOCK)
    for p in [*PL.patterns_a(r), *PL.patterns_b(r), *PL.patterns_c(r), *PL.other_patterns(r)]:
        assert p.rule.startswith(rules), p
        assert p.numbers.count(";") >= 1, p


def test_a_void_half_is_marked(made_up):
    _, r = made_up
    assert r.void("opus55:plain", "complete", "scientific") and not r.void("opus55:plain", "complete", "general")
    assert r.void("opus55:plain", r.ab, "scientific") == r.void("opus55:plain", "three_class", "scientific")
    text = rendered(PL.tables(r))
    assert "(void)" in text["table_x"] and "VOID (over 5%)" in text["unanswered"]
    reasons = r.unanswered["opus55:plain"]["scientific"]
    assert set(reasons) == {"refusal"} and sum(reasons.values()) > 0.05 * 479


def test_the_tables_render_and_check_doc_holds_them(made_up, tmp_path):
    _, r = made_up
    all_tables = PL.tables(r)
    keys = [t.key for t in all_tables]
    assert len(keys) == len(set(keys)) and keys[:2] == ["runs", "table_x"]
    # the check, Parts A and B on the complete version, after the reported version's supporting data
    assert {"check_table_x", "check_question_a", "check_question_b", "check_patterns", "check_labels_all"} <= set(keys)
    assert all("complete version" in t.title for t in all_tables if t.key.startswith("check_"))
    assert "three-class version" in next(t for t in all_tables if t.key == "table_x").title
    assert not any(t.key.startswith("check_question_c") for t in all_tables)
    generated = rendered(all_tables)
    gap = PL.change3(r.label_gap("luna", "scientific"))
    doc = tmp_path / "doc.md"
    doc.write_text("# made up\n\nThe supported F1 is higher by " + gap + ".\n\n" + "\n\n".join(generated.values())
                   + "\n", encoding="utf-8")
    assert check_doc(doc, generated) == []
    doc.write_text(doc.read_text(encoding="utf-8") + "\nA number no table holds: 0.4321.\n", encoding="utf-8")
    assert any("0.4321" in p for p in check_doc(doc, generated))


def test_both_heatmaps_and_the_json_are_written_without_overlaps(made_up, tmp_path):
    _, r = made_up
    paths = PL.draw_figures(r, tmp_path / "fig", tmp_path / "out.json")     # stops on any overlap
    assert {Path(p).name for p in paths} == {"fig_per_label_sonnet.png", "fig_per_label_sonnet.svg",
                                             "fig_per_label_luna.png", "fig_per_label_luna.svg", "out.json"}
    data = json.loads((tmp_path / "out.json").read_text(encoding="utf-8"))
    rows = data["heatmaps"]["sonnet55"]["rows"]
    assert [row["construction"] for row in rows] == r.order("sonnet55")
    assert rows[0]["f1_change"]["scientific"]["supported"] == pytest.approx(
        r.f1_change("sonnet55", rows[0]["construction"], "0", "scientific"))
    f1_lim, said_lim = data["scales"]["f1_change"][1], data["scales"]["said_not_mentioned_change"][1]
    assert (f1_lim, said_lim) == PL.scales(r)
    assert all(abs(x) <= f1_lim for m in PL.CONSTRUCTION_MODELS for c in PL.CONSTRUCTIONS for lab in PL.LABELS
               for h in PL.HALVES if (x := r.f1_change(m, c, lab, h)) is not None)


def test_the_scales_round_up_and_hold_every_change(made_up):
    _, r = made_up
    f1_lim, said_lim = PL.scales(r)
    assert math.isclose(round(f1_lim * 10), f1_lim * 10) and said_lim % 10 == 0
    assert PL._ticks(0.4, 5) == [-0.4, -0.2, 0.0, 0.2, 0.4] and PL._ticks(180.0, 3) == [-180.0, 0.0, 180.0]


def test_the_published_t1_and_t5_must_match_the_runs_rows(made_up, tmp_path):
    _, r = made_up
    info = r.loaded.infos["luna:plain"]
    complete = tmp_path / "tables" / RF.SET_DIRS["complete"]
    three = tmp_path / "tables" / RF.SET_DIRS["three_class"]
    complete.mkdir(parents=True)
    three.mkdir(parents=True)
    headers, body = RF.label_rows(RF._by_arm(OM.joined_rows(info.run, "complete")), SCOPE_TWO_CLASS, 0)
    t1 = "# T1\n\n" + RF._table(headers, body) + "\n"
    (complete / "T1.md").write_text(t1, encoding="utf-8")
    # the three-class version's two-label per-label rows are checked too
    headers3, body3 = RF.label_rows(RF._by_arm(OM.joined_rows(info.run, "three_class")), "S1", 0)
    t1_three = "# T1\n\n" + RF._table(headers3, body3) + "\n"
    (three / "T1.md").write_text(t1_three, encoding="utf-8")
    (three / "T5.md").write_text(RF.t5_three(OM.joined_rows(info.run, "three_class")), encoding="utf-8")
    with_tables = dataclasses.replace(info, tables=tmp_path / "tables")
    assert PL.check_t1_labels(with_tables) == [] and PL.check_t5(with_tables) == []
    f1 = RF._f(label_scores(r.cell("luna:plain", "complete", "general"))["1"]["f1"])
    (complete / "T1.md").write_text(t1.replace(f"| {f1} |", "| 0.001 |"), encoding="utf-8")
    problems = PL.check_t1_labels(with_tables)
    assert len(problems) == 1 and RF.SET_DIRS["complete"] in problems[0]
    (complete / "T1.md").write_text(t1, encoding="utf-8")
    f1_three = RF._f(label_scores(r.cell("luna:plain", PL.AB, "general"))["1"]["f1"])
    (three / "T1.md").write_text(t1_three.replace(f"| {f1_three} |", "| 0.001 |"), encoding="utf-8")
    problems = PL.check_t1_labels(with_tables)
    assert len(problems) == 1 and RF.SET_DIRS["three_class"] in problems[0]
    t5 = (three / "T5.md").read_text(encoding="utf-8")
    (three / "T5.md").write_text(t5.replace("| gold supported |", "| gold supported (x) |", 1), encoding="utf-8")
    assert PL.check_t5(with_tables) != []


def test_a_missing_anthropic_run_stops_the_computation_and_a_draft_marks_it(made_up):
    registry, _ = made_up
    partial = {k: v for k, v in registry.items() if k != "sonnet55:rationale"}
    with pytest.raises(PL.AnthropicRunsMissing, match="Section 5.5"):
        _compute(partial)
    draft = _compute(partial, allow_missing=True)
    assert draft.draft and draft.category("sonnet55", "rationale") == EC.NOT_RUN
    assert draft.order("sonnet55")[-1] == "rationale"
    text = rendered(PL.tables(draft))
    assert PL.NOT_RUN in text["figure_sonnet55"] and PL.NOT_RUN in text["question_c_constructions"]
    worse = next(v for v in PL.verdicts(draft) if v.claim.startswith("Section 5.1's CLEARLY WORSE"))
    assert "so far" in worse.answer


def test_a_missing_luna_run_is_not_run_yet_and_does_not_stop(made_up):
    registry, _ = made_up
    r = _compute({k: v for k, v in registry.items() if k != "luna:briefs"})
    assert r.draft and "luna:briefs" in r.loaded.missing and r.category("luna", "briefs") == EC.NOT_RUN
