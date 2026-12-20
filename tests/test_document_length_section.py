"""analysis.document_length_section (Section 5.4) on made-up data: the three length groups (their limits, their bands,
their agreed sizes, T10's steps inside them, T7's other groups), the label spreading at the lines' ends, which Section
5.1 category gets which line, the check against Section 5.1's file, the T10 check, void groups, the stop on a missing
Anthropic run, and one end-to-end computation over made-up runs of all fifteen configurations on the big pilot's
statements (gaps, growths, tables, --check-doc, the figure in both versions, the JSON)."""

from __future__ import annotations

import dataclasses
import json
import math
import random
from pathlib import Path

import pytest

from analysis import document_length_section as DL
from analysis import effect_of_constructions as EC
from analysis import final_benchmark_main as FM
from analysis import final_benchmark_stats as FS
from analysis import overall_model_comparison as OM
from analysis.mvkg_vs_raw_scores import rendered
from src import final_benchmark as FB
from src import report_final as RF
from src.schema import GOLD_3CLASS
from src.score import SCOPE_TWO_CLASS, score_cell


# ---------------------------------------------------------------------------------------
# the length groups
# ---------------------------------------------------------------------------------------
def _row(chars: int, band: str) -> dict:
    return {"item_id": "made:up", "evidence_chars": chars, "strata": {"arm_band": band}}


def test_the_groups_split_at_2500_and_12000_characters():
    assert DL.length_group(_row(0, "<1K")) == "short"
    assert DL.length_group(_row(2_499, "1K-2.5K")) == "short"
    assert DL.length_group(_row(2_500, "2.5K-5K")) == "medium"
    assert DL.length_group(_row(11_999, "5K-12K")) == "medium"
    assert DL.length_group(_row(12_000, "12K-20K")) == "long"
    assert DL.length_group(_row(95_000, ">=20K")) == "long"
    assert [g.words for g in DL.LENGTH_GROUPS] == ["under 2.5K", "2.5K–12K", "12K and over"]


def test_a_length_whose_band_lies_in_another_group_stops():
    with pytest.raises(DL.LengthError, match="length band"):
        DL.length_group(_row(2_600, "1K-2.5K"))


def test_the_groups_hold_the_agreed_counts_on_the_item_files():
    """The reported version is the three-class version on two labels; the complete version is the check. Only
    the longest group differs (CAP's 30 answers and 31 long general statements are out of the three-class version)."""
    assert (DL.VERSION, DL.CHECK_VERSION, DL.SCOPE) == ("three_class", "complete", "S1")
    for version in DL.VERSIONS:
        sizes = DL.group_sizes(version=version)
        assert sizes == DL.EXPECTED_SIZES[version]
        assert DL.size_problems(sizes, version) == []
    sizes = DL.group_sizes()
    assert sizes[("scientific", "long")] == (89, 74, 15) and sizes[("general", "long")] == (91, 77, 14)
    assert DL.EXPECTED_SIZES["complete"][("scientific", "long")] == (119, 85, 34)
    for key in (("scientific", "short"), ("general", "medium")):
        assert DL.EXPECTED_SIZES["three_class"][key] == DL.EXPECTED_SIZES["complete"][key]
    moved = {**sizes, ("general", "long"): (90, 76, 14)}
    assert len(DL.size_problems(moved)) == 1


def test_every_t10_step_lies_inside_its_group():
    for version in DL.VERSIONS:
        for row in FS.version_items(version, DL.STATEMENT_SET):
            assert DL.STEP_GROUP[row["strata"]["arm_step"]] == DL.length_group(row)


def test_t7_uses_the_trivia_papers_groups_and_a_change_would_stop(monkeypatch):
    assert DL.check_t7_groups().startswith("not possible")
    monkeypatch.setattr(RF, "PAPER_GROUPS", tuple(("k", "w", g.lo, g.hi) for g in DL.LENGTH_GROUPS))
    with pytest.raises(DL.LengthError, match="T7"):
        DL.check_t7_groups()


# ---------------------------------------------------------------------------------------
# the figure's pieces
# ---------------------------------------------------------------------------------------
def test_labels_far_apart_stay_where_their_lines_end():
    assert DL.spread_labels([0.0, 0.5, -0.4], 0.1) == [0.0, 0.5, -0.4]


def test_labels_that_collide_are_spread_around_their_mean_in_order():
    got = DL.spread_labels([0.10, 0.101, 0.099, -0.2], 0.05)
    assert got[3] == -0.2
    ordered = sorted(range(3), key=lambda i: got[i])
    assert ordered == [2, 0, 1]                                   # the lines' order is kept
    gaps = [got[ordered[k + 1]] - got[ordered[k]] for k in range(2)]
    assert all(math.isclose(g, 0.05) for g in gaps)
    assert math.isclose(sum(got[:3]) / 3, 0.1)                    # centred on the ends' mean


def test_many_labels_are_all_at_least_one_label_apart():
    rng = random.Random(1)
    ys = [rng.uniform(-0.05, 0.05) for _ in range(15)]
    got = sorted(DL.spread_labels(ys, 0.02))
    assert all(b - a >= 0.02 - 1e-12 for a, b in zip(got, got[1:]))


def test_only_supported_and_slightly_better_constructions_get_a_line():
    assert DL.line_style(EC.SUPPORTED) == "solid"
    assert DL.line_style(EC.SLIGHTLY) == "dashed"
    for category in (EC.NO_CLEAR, EC.WORSE, EC.NOT_RUN):
        assert DL.line_style(category) is None


def test_ticks_keep_three_decimals_where_needed():
    assert DL._tick(0.025) == "0.025"
    assert DL._tick(0.05) == "0.05"
    assert DL._tick(-0.1) == "−0.10"
    assert DL._tick(0.0) == "0"


# ---------------------------------------------------------------------------------------
# Section 5.1's categories against its context file
# ---------------------------------------------------------------------------------------
def _h5_file(path: Path, d: dict, category: str) -> Path:
    sc = EC.SCORES["two_label_ba"]
    path.write_text("\n".join([
        "| Model | Construction | Difference [95% interval] | p | Category |", "|---|---|---|---|---|",
        f"| GPT-6 Luna | + Briefs | {EC.interval_text(sc, d)} | 0.01 | {category} |", ""]), encoding="utf-8")
    return path


def test_the_categories_must_be_the_ones_section_5_1s_file_writes(tmp_path):
    d = {"status": "computed", "delta": 0.02, "lo": 0.01, "hi": 0.03}
    gate = {("luna", "briefs"): d}
    rules = {("luna", "briefs"): EC.apply_rule(0.02, 0.01, 0.03, 0.004)}
    assert rules["luna", "briefs"].category == EC.SUPPORTED
    status, problems = DL.check_against_section_5_1(gate, rules, _h5_file(tmp_path / "a.md", d, EC.SUPPORTED))
    assert problems == [] and status.startswith("read from")
    _, problems = DL.check_against_section_5_1(gate, rules, _h5_file(tmp_path / "b.md", d, EC.SLIGHTLY))
    assert len(problems) == 1 and EC.SLIGHTLY in problems[0]
    status, problems = DL.check_against_section_5_1(gate, rules, tmp_path / "absent.md")
    assert problems == [] and "not written yet" in status


# ---------------------------------------------------------------------------------------
# end to end, on made-up runs of every configuration
# ---------------------------------------------------------------------------------------
MODEL_KEYS = {"opus55": "claude-opus-5-5-cc", "sonnet55": "claude-sonnet-5-5-cc", "luna": "gpt-6-luna"}
#: how often each made-up run gives the gold label (otherwise a random one); + Briefs is far better, so SUPPORTED
RIGHT = {"opus55:plain": 0.80, "sonnet55:plain": 0.75, "luna:plain": 0.72, "sonnet55:briefs": 0.97}
#: (key, half, group) -> share of that group's statements left without a verdict
UNANSWERED = {("opus55:plain", "scientific", "long"): 0.10}


def _made_up_rows(key: str, seed: int) -> dict[str, list[dict]]:
    rng = random.Random(seed)
    p_right = RIGHT.get(key, 0.74)
    out = {}
    for arm in FB.ARMS:
        rows = []
        for item in FB.set_items("bigpilot")[arm]:
            gold = item["gold_3class"] or ("supported" if item["gold_binary"] == 0 else "contradicted")
            pred = gold if rng.random() < p_right else rng.choice(GOLD_3CLASS)
            row = {"item_id": item["item_id"], "pred_3class": pred, "parse_status": "tool_call"}
            share = UNANSWERED.get((key, arm, DL.length_group(item)), 0.0)
            if rng.random() < share:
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
    return DL.compute(registry, run_checks=False, t10=False, sds=SDS, section_5_1=None, resamples=20, **kw)


@pytest.fixture(scope="module")
def made_up(tmp_path_factory):
    registry = _write_registry(tmp_path_factory.mktemp("made_up_runs"), OM.needed_keys())
    return registry, _compute(registry)


def _rows_of(registry: dict, key: str, version: str = DL.VERSION) -> list[dict]:
    run = FM._load(key, dict(registry), "bigpilot")
    return OM.joined_rows(run, version)


def test_every_configuration_is_scored_per_group_and_half(made_up):
    """Reported: two labels on the three-class version (scope S1); the check: the complete version (CAP included)."""
    registry, r = made_up
    assert not r.draft and set(r.cells) == set(OM.needed_keys())
    assert r.version == DL.VERSION and r.check is not None and r.check.version == DL.CHECK_VERSION
    assert r.check.check is None and set(r.check.cells) == set(r.cells)
    for result, version, scope in ((r, DL.VERSION, "S1"), (r.check, DL.CHECK_VERSION, SCOPE_TWO_CLASS)):
        rows = _rows_of(registry, "sonnet55:plain", version)
        for half in DL.HALVES:
            for g in DL.LENGTH_GROUPS:
                members = [x for x in rows if x["strata"]["arm"] == half and g.lo <= x["evidence_chars"] < g.hi]
                cell = score_cell(members, scope=scope, with_ci=False)
                assert len(members) == DL.EXPECTED_SIZES[version][half, g.key][0]
                assert result.value("sonnet55:plain", "macro_f1", half, g.key) == pytest.approx(cell.macro_f1)
                assert result.value("sonnet55:plain", "accuracy", half, g.key) == pytest.approx(cell.accuracy)
    # the two shorter groups hold the same statements in both versions, so the same numbers; the longest does not
    assert r.value("luna:plain", "macro_f1", "general", "short") == r.check.value("luna:plain", "macro_f1", "general",
                                                                                   "short")
    assert r.cell("luna:plain", "scientific", "long").n_scored < r.check.cell("luna:plain", "scientific", "long").n_scored


def test_the_gap_growth_and_change_are_the_differences_they_name(made_up):
    _, r = made_up
    key = "luna:plain"
    for s in DL.SCORES:
        for g in DL.GROUP_KEYS:
            assert r.gap(key, s, g) == pytest.approx(r.value(key, s, "scientific", g) - r.value(key, s, "general", g))
        assert r.growth(key, s) == pytest.approx(r.gap(key, s, "long") - r.gap(key, s, "short"))
        for h in DL.HALVES:
            assert r.change(key, s, h) == pytest.approx(r.value(key, s, h, "long") - r.value(key, s, h, "short"))


def test_a_supported_construction_gets_a_solid_line_and_the_others_none(made_up):
    _, r = made_up
    assert r.category("sonnet55", "briefs") == EC.SUPPORTED
    assert r.line("sonnet55", "briefs") == "solid"
    assert r.line_keys()[:3] == ["opus55:plain", "sonnet55:plain", "luna:plain"]
    for m in DL.CONSTRUCTION_MODELS:
        for c in DL.CONSTRUCTIONS:
            assert (r.line(m, c) is not None) == (r.category(m, c) in DL.LINE_STYLES)


def test_a_group_with_over_5_percent_unanswered_is_void_and_says_so(made_up):
    _, r = made_up
    assert r.void("opus55:plain", "scientific", "long")
    assert not r.void("opus55:plain", "general", "long")
    assert r.gap_void("opus55:plain", "long") and r.growth_void("opus55:plain")
    reasons = r.unanswered["opus55:plain"]["scientific", "long"]
    assert set(reasons) == {"refusal"} and sum(reasons.values()) > 0.05 * DL.EXPECTED_SIZES[DL.VERSION]["scientific", "long"][0]
    check = r.check.unanswered["opus55:plain"]["scientific", "long"]
    assert sum(check.values()) >= sum(reasons.values())                  # the complete version holds more statements
    text = rendered(DL.tables(r))
    assert "(void)" in text["table_x"] and "VOID (over 5%)" in text["unanswered"]


def test_the_tables_render_and_check_doc_holds_them(made_up, tmp_path):
    _, r = made_up
    all_tables = DL.tables(r)
    keys = [t.key for t in all_tables]
    assert len(keys) == len(set(keys)) and keys[:2] == ["sizes", "table_x"]
    # the check's tables, on the complete version, follow the reported version's supporting data
    check = [t for t in all_tables if t.key.startswith("check_")]
    assert {"check_sizes", "check_table_x", "check_figure_x", "check_q2_macro_f1", "check_unanswered"} <= {
        t.key for t in check}
    assert all("complete version" in t.title for t in check)
    assert "three-class version" in next(t for t in all_tables if t.key == "table_x").title
    assert "| 89 (74 / 15) | 91 (77 / 14) |" in rendered(all_tables)["sizes"]
    assert "| 119 (85 / 34) | 122 (87 / 35) |" in rendered(all_tables)["check_sizes"]
    # the unsupported statements' split, per group and half, adds up to the group's unsupported count
    mix = {row[0]: row[1:] for row in DL.unsupported_mix_table().rows}
    for g in DL.LENGTH_GROUPS:
        for h, cell in zip(DL.HALVES, mix[g.words]):
            assert sum(int(x) for x in cell.split(" / ")) == DL.EXPECTED_SIZES[DL.VERSION][h, g.key][2]
    generated = rendered(all_tables)
    growth = DL.diff_text(r.growth("luna:plain", "macro_f1"), "macro_f1")
    doc = tmp_path / "doc.md"
    doc.write_text("# made up\n\nThe gap grows by " + growth + ".\n\n" + "\n\n".join(generated.values()) + "\n",
                   encoding="utf-8")
    from analysis.mvkg_vs_raw_scores import check_doc

    assert check_doc(doc, generated) == []
    doc.write_text(doc.read_text(encoding="utf-8") + "\nA number no table holds: 0.4321.\n", encoding="utf-8")
    assert any("0.4321" in p for p in check_doc(doc, generated))


def test_the_figure_and_the_json_are_written_without_overlaps(made_up, tmp_path):
    _, r = made_up
    paths = DL.draw_figures(r, tmp_path / "fig", tmp_path / "out.json")
    names = {Path(p).name for p in paths}
    two = {"fig_length_gap_two_panel.png", "fig_length_gap_two_panel.svg"}
    assert names - two == {"fig_length_gap.png", "fig_length_gap.svg", "out.json"}
    assert (names >= two) == (len(r.construction_lines()) > DL.TWO_PANEL_ABOVE)
    data = json.loads((tmp_path / "out.json").read_text(encoding="utf-8"))
    assert [line["key"] for line in data["lines"]] == r.line_keys()
    line = next(x for x in data["lines"] if x["key"] == "sonnet55:briefs")
    assert line["style"] == "solid" and line["gap_macro_f1"]["short"] == pytest.approx(
        r.gap("sonnet55:briefs", "macro_f1", "short"))


def test_more_than_four_construction_lines_also_draws_the_two_panel_version(made_up, tmp_path):
    _, r = made_up
    rules = dict(r.rules)
    for i, c in enumerate(DL.CONSTRUCTIONS):
        for m in DL.CONSTRUCTION_MODELS:
            rules[m, c] = EC.RuleResult(EC.SUPPORTED if i % 2 else EC.SLIGHTLY, True)
    crowded = dataclasses.replace(r, rules=rules)
    assert len(crowded.construction_lines()) == 12
    paths = DL.draw_figures(crowded, tmp_path, tmp_path / "out.json")       # stops on any overlap
    assert {Path(p).name for p in paths} >= {"fig_length_gap_two_panel.png", "fig_length_gap_two_panel.svg"}


def test_the_published_t10_must_match_the_runs_rows(made_up, tmp_path):
    registry, r = made_up
    info = r.loaded.infos["luna:plain"]
    folder = tmp_path / "tables" / RF.SET_DIRS[DL.VERSION]
    folder.mkdir(parents=True)
    text = RF.t10(OM.joined_rows(info.run, DL.VERSION), DL.VERSION, 0)
    (folder / "T10.md").write_text(text, encoding="utf-8")
    with_tables = dataclasses.replace(info, tables=tmp_path / "tables")
    assert DL.check_t10(with_tables) == []
    assert "| 0 |" in text                                                # a step's missing count
    (folder / "T10.md").write_text(text.replace("| 0 |", "| 9 |", 1), encoding="utf-8")
    assert DL.check_t10(with_tables) != []


def test_a_missing_anthropic_run_stops_the_computation_and_a_draft_marks_it(made_up):
    registry, _ = made_up
    partial = {k: v for k, v in registry.items() if k != "sonnet55:rationale"}
    with pytest.raises(DL.AnthropicRunsMissing, match="Section 5.4"):
        _compute(partial)
    draft = _compute(partial, allow_missing=True)
    assert draft.draft and draft.category("sonnet55", "rationale") == EC.NOT_RUN
    assert draft.line("sonnet55", "rationale") is None
    assert DL.NOT_RUN in rendered(DL.tables(draft))["all_macro_f1"]


def test_a_missing_luna_run_is_not_run_yet_and_does_not_stop(made_up):
    registry, _ = made_up
    r = _compute({k: v for k, v in registry.items() if k != "luna:briefs"})
    assert r.draft and "luna:briefs" in r.loaded.missing and r.category("luna", "briefs") == EC.NOT_RUN


def test_a_skip_item_row_reads_as_section_5_1_reads_it(tmp_path, monkeypatch):
    """A --skip-item row is recorded as a time-limit skip; per statement this section must read it as Section
    5.1's count does ("no first-pass verdict, skipped without a call" on a critic whose first pass has no verdict there,
    else "skipped without a call"), or its unanswered table disagrees with Section 5.1's and the computation stops."""
    from types import SimpleNamespace

    monkeypatch.chdir(tmp_path)
    items = {"scientific": [{"item_id": "s1"}], "general": [{"item_id": "g1"}, {"item_id": "g2"}]}
    monkeypatch.setattr(FB, "set_items", lambda name: items)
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
    spec = {"run_ids": (critic,)}
    assert DL.reasons_by_statement("sonnet55:critic", spec, run) == {
        "g1": "no first-pass verdict, skipped without a call", "g2": "skipped without a call"}
    assert DL.reasons_by_statement("sonnet55:rationale", spec, run) == {
        "g1": "skipped without a call", "g2": "skipped without a call"}
    for key in ("sonnet55:critic", "sonnet55:rationale"):
        mine = {}
        for reason in DL.reasons_by_statement(key, spec, run).values():
            mine[reason] = mine.get(reason, 0) + 1
        assert EC.failure_reasons(key, spec, run)["general"] == mine
