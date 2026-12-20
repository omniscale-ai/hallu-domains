"""analysis.mvkg_vs_raw_counts: the grading rules, the pairing and the stops, on made-up rows (no data files)."""

import json
from collections import Counter
from pathlib import Path

import pytest

from analysis import mvkg_vs_raw_counts as M


def row(item: str, pred: str, *, status: str = "tool_call", cond: str = M.MGN, kind: str | None = None) -> dict:
    return {"item_id": item, "pred_3class": pred, "parse_status": status, "prompt_condition": cond,
            "failure_kind": kind}


def write_jsonl(path, rows) -> None:
    path.write_text("".join(json.dumps(r) + "\n" for r in rows), encoding="utf-8")


def test_a_three_label_statement_needs_the_exact_label():
    assert M.grade(row("a", "contradicted"), "contradicted", 1) == ("right", None)
    assert M.grade(row("a", "not_mentioned"), "contradicted", 1) == ("wrong", None)


def test_a_cap_statement_is_graded_on_supported_vs_not_supported():
    assert M.grade(row("c", "contradicted"), None, 1)[0] == "right"
    assert M.grade(row("c", "not_mentioned"), None, 1)[0] == "right"
    assert M.grade(row("c", "supported"), None, 1)[0] == "wrong"
    assert M.grade(row("c", "supported"), None, 0)[0] == "right"
    assert M.grade(row("c", "contradicted"), None, 0)[0] == "wrong"


def test_no_verdict_is_no_answer_never_wrong():
    grade, why = M.grade(row("r", "parse_failure", status="refusal", kind="refusal"), "supported", 0)
    assert grade == "none" and why == "refusal/refusal"
    assert M.grade(row("t", "parse_failure", status="client_error", kind="time_limit"), "supported", 0)[0] == "none"


def test_a_cap_statement_without_a_two_class_gold_stops():
    with pytest.raises(M.CountsError):
        M.grade(row("c", "supported"), None, None)


def test_the_pairs_and_the_report():
    pin = [{"item_id": i, "half": "research_paper", "source": s}
           for i, s in (("a", "cap"), ("b", "cap"), ("c", "covidqa"), ("d", "covidqa"))]
    gold = {"a": (None, 1), "b": ("supported", 0), "c": ("contradicted", 1), "d": ("supported", 0)}
    mgn = {"a": row("a", "contradicted"), "b": row("b", "supported"), "c": row("c", "supported"),
           "d": row("d", "supported")}
    raw = {"a": row("a", "supported", cond=M.RAW), "b": row("b", "supported", cond=M.RAW),
           "c": row("c", "contradicted", cond=M.RAW),
           "d": row("d", "parse_failure", status="refusal", kind="refusal", cond=M.RAW)}
    pairs, no_answers = M.tally(pin, mgn, raw, gold)
    assert pairs["all"] == Counter({("right", "wrong"): 1, ("right", "right"): 1, ("wrong", "right"): 1,
                                    ("right", "none"): 1})
    assert no_answers == [("d", "raw Sonnet 5.5", "refusal/refusal")]
    text = "\n".join(M.report(pin, pairs, no_answers))
    assert "  MVKG: 3 right, 1 wrong\n" in text + "\n"
    assert "  raw Sonnet 5.5: 2 right, 1 wrong, 1 no answer" in text
    assert "both right 1, both wrong 0, only MVKG right 1, only raw right 1" in text
    assert "with a no answer: MVKG right / raw none: 1" in text
    assert "CAP (2 statements)" in text and "CovidQA (2 statements)" in text
    assert "%" not in text and "|" not in text  # counts only: no percentages, no tables


def test_rows_for_stops_on_a_gap_a_duplicate_or_another_condition(tmp_path):
    good = tmp_path / "good.jsonl"
    write_jsonl(good, [row("a", "supported"), row("b", "supported"), row("x", "supported")])
    assert set(M.rows_for([good], {"a", "b"}, M.MGN)) == {"a", "b"}
    with pytest.raises(M.CountsError, match="no MGN row"):
        M.rows_for([good], {"a", "z"}, M.MGN)
    dup = tmp_path / "dup.jsonl"
    write_jsonl(dup, [row("a", "supported")])
    with pytest.raises(M.CountsError, match="two MGN rows"):
        M.rows_for([good, dup], {"a"}, M.MGN)
    other = tmp_path / "other.jsonl"
    write_jsonl(other, [row("a", "supported", cond="GF")])
    with pytest.raises(M.CountsError, match="not MGN"):
        M.rows_for([other], {"a"}, M.MGN)


def test_the_mgn_prompts_come_from_the_runs_manifests(tmp_path):
    (tmp_path / "20260101T000000Z_condMGN_effort_high.json").write_text(json.dumps({"prompt_sha256": "abc"}),
                                                                       encoding="utf-8")
    assert M.prompts_of([tmp_path / "predictions_20260101T000000Z_condMGN_effort_high.jsonl"],
                        manifests=tmp_path) == {"abc"}


def test_raw_sonnet_is_the_big_pilots_reused_plain_run():
    names = [p.name for p in M.raw_files()]
    assert names == [f"predictions_{run_id}.jsonl" for run_id in M.REUSED["sonnet55:plain"]["run_ids"]]
    assert all("condAN_effort_high" in n for n in names)


def test_raw_sonnets_declared_reask_fills_its_two_refusals_on_the_142(monkeypatch):
    """On the research-paper pin the registry's re-ask answers exactly the two CovidQA refusals."""
    from src.artifacts import read_items

    monkeypatch.chdir(Path(__file__).resolve().parents[1])
    assert [p.name for p in M.reask_files()] == [f"predictions_{r}.jsonl"
                                                 for r in M.REUSED["sonnet55:plain"]["reasked"]]
    ids = {r["item_id"] for r in read_items(M.DEFAULT_PIN)}
    raw = M.rows_for(M.raw_files(), ids, M.RAW)
    assert sum(r["parse_status"] == "refusal" for r in raw.values()) == 2
    replaced = M.apply_reask(raw, M.raw_files(), M.reask_files())
    assert sorted(replaced) == ["triviaplus:train:resp0281:sent00", "triviaplus:train:resp0844:sent00"]
    assert all(r["parse_status"] == "tool_call" for r in raw.values())
    assert M.apply_reask(raw, M.raw_files(), []) == []                           # no re-ask, no change
