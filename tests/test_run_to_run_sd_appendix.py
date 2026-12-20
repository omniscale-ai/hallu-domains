"""analysis/run_to_run_sd_appendix.py on made-up data: the SD, the gap SD, the mapping from the paper's configurations
to the SD document's entries, the tables, the check against the SD document and --check-doc. No run is read and the
SD module is never imported."""

from __future__ import annotations

import math

import pytest

from analysis import run_to_run_sd_appendix as R


# ---- the arithmetic ----------------------------------------------------------------------------
def test_sd_is_the_sample_sd_of_three_runs():
    assert R.sd([0.80, 0.82, 0.81]) == pytest.approx(0.01)
    assert R.sd([0.5, 0.5, 0.5]) == 0
    # dividing by runs - 1 = 2, not by 3
    assert R.sd([0.0, 0.0, 0.3]) == pytest.approx(math.sqrt((0.01 + 0.01 + 0.04) / 2))


@pytest.mark.parametrize("values", [[0.8, 0.9], [0.8, 0.9, 0.7, 0.6], []])
def test_sd_refuses_anything_but_three_runs(values):
    with pytest.raises(ValueError):
        R.sd(values)


def test_the_gap_sd_combines_the_two_halves():
    assert R.gap_sd(0.003, 0.004) == pytest.approx(0.005)
    assert R.gap_sd(0.0, 0.0042) == pytest.approx(0.0042)


def test_a_gap_change_sd_is_the_four_half_sds_combined_and_equals_the_two_gap_sds_combined():
    a, b = (0.003, 0.004), (0.012, 0.0)
    four = R.combined_sd(*a, *b)
    assert four == pytest.approx(0.013)
    assert four == pytest.approx(R.combined_sd(R.gap_sd(*a), R.gap_sd(*b)))


def test_combined_sd_needs_at_least_one_sd():
    with pytest.raises(ValueError):
        R.combined_sd()


def test_the_true_sd_range_of_three_runs():
    lo, hi = R.true_sd_range()
    # chi-square with 2 degrees of freedom: 2.5% and 97.5% quantiles 0.050636 and 7.377759
    assert lo == pytest.approx(math.sqrt(2 / 7.377759), rel=1e-5)
    assert hi == pytest.approx(math.sqrt(2 / 0.050636), rel=1e-4)
    with pytest.raises(ValueError):
        R.true_sd_range(4)


# ---- the mapping -------------------------------------------------------------------------------
def _entry(name: str, cond: str = "AN", **extra) -> dict:
    return {"name": name, "cond": cond, "runs": [(f"{name}/s{k}", f"{name}/g{k}") for k in (1, 2, 3)], **extra}


ROWS = (R.PaperRow("Model X", "plain", 2, "X plain"),
        R.PaperRow("Model X", "briefs", 3, "X briefs"),
        R.PaperRow("Model X", "critic", 2, "X critic"))


def test_resolve_maps_each_row_to_its_entry_and_leaves_a_missing_one_empty():
    got = R.resolve(ROWS, {2: [_entry("X plain"), _entry("X other")], 3: [_entry("X briefs", "BR")]})
    assert got[ROWS[0]]["name"] == "X plain"
    assert R.run_ids(got[ROWS[1]]) == (("X briefs/s1", "X briefs/g1"), ("X briefs/s2", "X briefs/g2"),
                                       ("X briefs/s3", "X briefs/g3"))
    assert got[ROWS[2]] is None          # no three-run SD: never filled from another entry


def test_resolve_never_reads_an_entry_from_the_other_part():
    assert R.resolve(ROWS[:1], {2: [], 3: [_entry("X plain")]})[ROWS[0]] is None


def test_resolve_stops_on_an_entry_name_found_twice_in_its_part():
    with pytest.raises(R.AppendixError, match="2 entries"):
        R.resolve(ROWS[:1], {2: [_entry("X plain"), _entry("X plain")], 3: []})


def test_resolve_stops_when_two_rows_map_to_one_entry():
    rows = (R.PaperRow("Model X", "plain", 2, "X plain"), R.PaperRow("Model Y", "plain", 2, "X plain"))
    with pytest.raises(R.AppendixError, match="both map"):
        R.resolve(rows, {2: [_entry("X plain")], 3: []})


def test_resolve_refuses_an_unknown_part_or_configuration_key():
    with pytest.raises(ValueError):
        R.resolve((R.PaperRow("Model X", "plain", 4, "X plain"),), {2: [], 3: []})
    with pytest.raises(ValueError):
        R.resolve((R.PaperRow("Model X", "magic", 2, "X plain"),), {2: [], 3: []})


def test_run_ids_needs_three_runs_of_two_halves():
    with pytest.raises(ValueError):
        R.run_ids({"name": "x", "runs": [("a", "b"), ("c", "d")]})


def test_the_paper_rows_are_the_fifteen_configurations_in_the_papers_order():
    constructions = ["plain detector", "+ RefChecker", "+ RefChecker + Statement Context", "+ Rationale",
                     "+ Rationale + Critic", "+ Briefs", "+ Summary Graph + Document"]
    want = ([("Claude Opus 5.5", "plain detector")] + [("Claude Sonnet 5.5", c) for c in constructions]
            + [("GPT-6 Luna", c) for c in constructions])
    assert [(r.model, r.configuration) for r in R.PAPER_ROWS] == want
    assert len({(r.part, r.entry) for r in R.PAPER_ROWS}) == 15


def test_the_decided_entries():
    m = {(r.model, r.key): (r.part, r.entry) for r in R.PAPER_ROWS}
    assert m["Claude Opus 5.5", "plain"] == (2, "Raw Opus 5.5")
    assert m["Claude Sonnet 5.5", "plain"] == (2, "Raw Sonnet 5.5, lenient + list prompt")
    assert m["Claude Sonnet 5.5", "wrapper_claim_fix"] == (2, "Sonnet 5.5 + RefChecker wrapper + claim fix")
    assert m["Claude Sonnet 5.5", "summary_graph_doc"] == (2, "Sonnet 5.5 + summary graph")   # never "graph only"
    assert m["Claude Sonnet 5.5", "briefs"] == (3, "Sonnet 5.5 + briefs")
    assert m["GPT-6 Luna", "plain"] == (3, "GPT-6 Luna")
    assert all(part == 3 and entry.startswith("GPT-6 Luna") for (model, _), (part, entry) in m.items()
               if model == "GPT-6 Luna")


def test_prompt_version_is_read_off_the_condition():
    assert R.prompt_version(_entry("a", "A")) == "earlier, stricter version"
    assert R.prompt_version(_entry("a", "ARN")) == "lenient + list"
    assert R.prompt_version(_entry("a", "RC")) == "RefChecker's own prompts"
    assert R.prompt_version({"name": "g", "summary_graph": "t", "runs": []}) == "earlier, stricter version"
    assert R.prompt_version({"name": "g", "summary_graph": "t", "judge_prompt": "lenient"}) == "lenient + list"
    with pytest.raises(ValueError):
        R.prompt_version(_entry("a", "ZZ"))


def test_entry_notes():
    assert R.entry_notes(_entry("a")) == "none"
    notes = R.entry_notes(_entry("a", "ACN", cut_runs=(1,), first_pass="b"))
    assert "run 1 is its run on the evaluation subset" in notes and "critic run k reviews rationale run k" in notes


# ---- the tables --------------------------------------------------------------------------------
VALUES = {R.PAPER_ROWS[0]: {
    "BA_2": {"pooled": (0.80, 0.81, 0.82), "scientific": (0.70, 0.73, 0.76), "general": (0.90, 0.94, 0.98)},
    "ACC2": {"pooled": (0.80, 0.81, 0.82), "scientific": (0.70, 0.73, 0.76), "general": (0.90, 0.94, 0.98)},
}}


def test_the_sd_table_gives_pooled_halves_and_gap_and_marks_a_configuration_without_runs():
    t = R.sd_table("ba", "BA_2", "title", VALUES)
    assert len(t.rows) == 15
    assert t.rows[0] == ("Claude Opus 5.5", "plain detector", "0.0100", "0.0300", "0.0400", "0.0500")
    assert t.rows[1][2:] == (R.NO_SD,) * 4
    acc = R.sd_table("acc", "ACC2", "title", VALUES)
    assert acc.rows[0][2:] == ("1.00 pp", "3.00 pp", "4.00 pp", "5.00 pp")


def test_the_runs_table_shows_the_three_runs_and_their_sd():
    t = R.runs_table("ba_runs", "BA_2", "title", VALUES)
    assert t.rows[0] == ("Claude Opus 5.5", "plain detector", "Pooled", "0.8000", "0.8100", "0.8200", "0.0100")
    acc = R.runs_table("acc_runs", "ACC2", "title", VALUES)
    assert acc.rows[1] == ("Claude Opus 5.5", "plain detector", "Scientific half", "70.00%", "73.00%", "76.00%",
                           "3.00 pp")


def test_the_gap_uses_the_unrounded_sds():
    values = {R.PAPER_ROWS[0]: {"BA_2": {g: (0.0, 0.0, 0.0) for g in R.GROUPS}}}
    values[R.PAPER_ROWS[0]]["BA_2"]["scientific"] = (0.0, 0.00014, 0.00028)   # SD 0.00014
    values[R.PAPER_ROWS[0]]["BA_2"]["general"] = (0.0, 0.00014, 0.00028)
    row = R.sd_table("ba", "BA_2", "title", values).rows[0]
    assert row[3:] == ("0.0001", "0.0001", "0.0002")   # sqrt(2) x 0.00014 = 0.000198, not sqrt(2) x 0.0001


# ---- the check against the SD document ---------------------------------------------------------
def _doc_table(entry: str, values: dict) -> list[str]:
    lines = [f"#### {entry}", "", "| Score | Half | Run 1 | Run 2 | Run 3 | Mean | SD between runs |",
             "|---|---|---:|---:|---:|---:|---:|"]
    for score in ("BA_3", "BA_2", "ACC2"):
        name = R.DOC_SCORE_NAME.get(score, "Three-class balanced accuracy (supported / contradicted / not mentioned)")
        for k, group in enumerate(("scientific", "general", "pooled")):
            v = values[score if score != "BA_3" else "BA_2"][group]
            cells = R.expected_row(score if score != "BA_3" else "BA_2", v)
            if score == "BA_3":
                cells = ["0.1111"] * 5          # another score's row must never be read
            lines.append(f"| {name if k == 0 else ''} | {R.DOC_GROUP_NAME[group]} | " + " | ".join(cells) + " |")
    return lines + [""]


def _sd_doc(part2: dict, part3_same_name: dict) -> str:
    entry = R.PAPER_ROWS[0].entry
    return "\n".join(["# SD", "", "## Part 1 — original", "", *_doc_table(entry, part3_same_name),
                      "## Part 2 — The mirrored pilot", "", *_doc_table(entry, part2),
                      "## Part 3 — The final-benchmark pilot", "", *_doc_table(entry, part3_same_name),
                      "## How it was calculated", ""])


def test_the_check_passes_when_every_row_equals_the_documents():
    other = {s: {g: (0.5, 0.6, 0.7) for g in R.GROUPS} for s in R.SCORES}
    problems, compared = R.check_against_sd_doc(_sd_doc(VALUES[R.PAPER_ROWS[0]], other), VALUES)
    assert problems == [] and compared == 6


def test_the_check_reports_a_row_that_differs():
    other = {s: {g: (0.5, 0.6, 0.7) for g in R.GROUPS} for s in R.SCORES}
    text = _sd_doc(VALUES[R.PAPER_ROWS[0]], other).replace("| 0.0400 |", "| 0.0401 |", 1)
    problems, _ = R.check_against_sd_doc(text, VALUES)
    assert len(problems) == 1 and "BA_2, general" in problems[0]


def test_the_check_reads_the_entry_only_in_its_own_part():
    other = {s: {g: (0.5, 0.6, 0.7) for g in R.GROUPS} for s in R.SCORES}
    problems, _ = R.check_against_sd_doc(_sd_doc(other, VALUES[R.PAPER_ROWS[0]]), VALUES)
    assert len(problems) == 6          # the right numbers sit in Parts 1 and 3, the entry's part is 2


def test_the_check_reports_an_entry_missing_from_the_document():
    problems, _ = R.check_against_sd_doc("# SD\n\n## Part 2 — mirrored\n\n## Part 3 — final\n", VALUES)
    assert len(problems) == 6 and all("SD document None" in p for p in problems)


# ---- --check-doc -------------------------------------------------------------------------------
GENERATED = {"t": "| a | b |\n|---|---|\n| 0.0100 | 1.00 pp |"}


def test_check_doc_passes_a_file_with_every_table_and_only_their_numbers(tmp_path):
    doc = tmp_path / "doc.md"
    doc.write_text("# Doc\n\nClaude Sonnet 5.5 and GPT-6 Luna; Section 4.4; Sections 5.1, 5.2 and 5.3; "
                   "Sections 5.1–5.3; Sections 5.4 and 5.5. The SD 0.0100.\n\n" + GENERATED["t"] + "\n\n## 2.1 x\n",
                   encoding="utf-8")
    assert R.check_doc(doc, GENERATED) == []


def test_check_doc_reports_a_decimal_no_table_holds(tmp_path):
    doc = tmp_path / "doc.md"
    doc.write_text("Prose 0.0099.\n\n" + GENERATED["t"] + "\n", encoding="utf-8")
    assert R.check_doc(doc, GENERATED) == ["the file writes '0.0099', which no table computed now holds"]


def test_check_doc_reports_a_missing_and_an_unknown_table(tmp_path):
    doc = tmp_path / "doc.md"
    doc.write_text("| a | b |\n|---|---|\n| 0.0100 | 1.01 pp |\n", encoding="utf-8")
    problems = R.check_doc(doc, GENERATED)
    assert "table t is not in the file as computed now" in problems
    assert any(p.startswith("a table in the file is not one computed now") for p in problems)
    assert "the file writes '1.01', which no table computed now holds" in problems


def test_compute_says_what_it_needs_when_the_sd_module_is_absent(monkeypatch):
    monkeypatch.setattr(R, "SD_MODULE", "analysis.no_such_module_for_this_test")
    with pytest.raises(R.AppendixError, match="needs analysis/no_such_module_for_this_test.py"):
        R.compute()
