"""analysis.brief_optout_counts on a made-up store: every outcome, shared documents and notes, the judge's rows."""

from __future__ import annotations

import csv
import io

import pytest

from analysis import brief_optout_counts as B
from src.briefs import (
    CLAIM_KIND, EVIDENCE_KIND, BriefRecord, BriefStore, claim_input, evidence_input, store_key,
)
from src.generate_briefs import _MIN_BRIEF_CHARS

PROMPTS = {EVIDENCE_KIND: "e" * 64, CLAIM_KIND: "c" * 64}
WRITTEN_TEXT = "WRITTEN-BRIEF-SECRET " + "x" * 60


def _item(item_id, half, source, band, evidence, candidate, query=None):
    return {"item_id": item_id, "benchmark": "made_up",
            "strata": {"arm": half, "arm_source": source, "arm_band": band},
            "evidence": evidence, "candidate": candidate, "query": query}


ITEMS = [
    # the general half: one source
    _item("g1", "general", "triviaplus_general", "1K-2.5K", "SECRET-DOC-GA", "SECRET-CLAIM-g1", "q1"),
    _item("g2", "general", "triviaplus_general", "1K-2.5K", "SECRET-DOC-GA", "SECRET-CLAIM-g2", "q2"),
    _item("g3", "general", "triviaplus_general", "<1K", "SECRET-DOC-GB", "SECRET-CLAIM-g3", "q3"),
    _item("g4", "general", "triviaplus_general", ">=20K", "SECRET-DOC-GC", "SECRET-CLAIM-g4", "q4"),
    _item("g5", "general", "triviaplus_general", "5K-12K", "SECRET-DOC-GD", "SECRET-CLAIM-g5", "q5"),
    # the scientific half: SA is in two sources, C1 is one claim read with two abstracts, SE has two statements
    _item("s1", "scientific", "climatecheck_test", "1K-2.5K", "SECRET-DOC-SA", "SECRET-CLAIM-C1"),
    _item("s2", "scientific", "climatecheck_train2026", "1K-2.5K", "SECRET-DOC-SA", "SECRET-CLAIM-C2"),
    _item("s3", "scientific", "climatecheck_test", "1K-2.5K", "SECRET-DOC-SB", "SECRET-CLAIM-C1"),
    _item("s4", "scientific", "cap_english", ">=20K", "SECRET-DOC-SC", "SECRET-CLAIM-s4", "qcap"),
    _item("s5", "scientific", "msumbench_medical", "5K-12K", "SECRET-DOC-SD", "SECRET-CLAIM-s5"),
    _item("s6", "scientific", "covidqa", "2.5K-5K", "SECRET-DOC-SE", "SECRET-CLAIM-s6", "q6"),
    _item("s7", "scientific", "covidqa", "2.5K-5K", "SECRET-DOC-SE", "SECRET-CLAIM-s7", "q7"),
]
BY_ID = {i["item_id"]: i for i in ITEMS}

#: (kind, item id whose text addresses it, the stored reply); a missing pair is NOT STORED
REPLIES = [
    (EVIDENCE_KIND, "g1", "NO SCAFFOLDING NEEDED"),
    (EVIDENCE_KIND, "g3", WRITTEN_TEXT),
    (EVIDENCE_KIND, "g4", "**NO SCAFFOLDING NEEDED**"),          # the phrase in markup: 25 characters, empty
    (EVIDENCE_KIND, "s1", "No scaffolding needed."),
    (EVIDENCE_KIND, "s3", WRITTEN_TEXT),
    (EVIDENCE_KIND, "s4", "NO SCAFFOLDING NEEDED"),
    (EVIDENCE_KIND, "s5", WRITTEN_TEXT),
    (EVIDENCE_KIND, "s6", WRITTEN_TEXT),
    (CLAIM_KIND, "g1", "no scaffolding needed"),
    (CLAIM_KIND, "g2", WRITTEN_TEXT),
    (CLAIM_KIND, "g3", ""),                                       # refused on every re-ask: blank
    (CLAIM_KIND, "g5", "NO SCAFFOLDING NEEDED, but read the pronoun as the treaty " + "y" * 20),
    (CLAIM_KIND, "s1", WRITTEN_TEXT),
    (CLAIM_KIND, "s2", WRITTEN_TEXT),
    (CLAIM_KIND, "s4", "NO SCAFFOLDING NEEDED"),
    (CLAIM_KIND, "s5", "NO SCAFFOLDING NEEDED."),
    (CLAIM_KIND, "s6", "N/A"),                                    # short, kept after its re-asks
    (CLAIM_KIND, "s7", WRITTEN_TEXT),
]


def _source(kind, item_id):
    return (evidence_input if kind == EVIDENCE_KIND else claim_input)(BY_ID[item_id])


def _record(kind, item_id, brief, prompt=None):
    return BriefRecord(kind=kind, source_sha256=store_key(_source(kind, item_id)),
                       prompt_sha256=prompt or PROMPTS[kind], brief=brief, source_chars=1, benchmark="made_up",
                       model_key="made-up-model", sub_condition="effort_high", run_id="run-x",
                       example_item_id=item_id)


@pytest.fixture()
def store(tmp_path):
    s = BriefStore(tmp_path / "briefs_made_up.jsonl").load()
    for kind, item_id, brief in REPLIES:
        s.append(_record(kind, item_id, brief))
    # a resume re-appending the same cached reply, a later different reply (it wins), a row under another prompt
    # hash and a row no statement reads: none may change a count
    s.append(_record(EVIDENCE_KIND, "g3", WRITTEN_TEXT))
    s.append(_record(EVIDENCE_KIND, "s6", "first reply, " + "z" * 40))
    s.append(_record(EVIDENCE_KIND, "s6", WRITTEN_TEXT))
    s.append(_record(EVIDENCE_KIND, "g5", "NO SCAFFOLDING NEEDED", prompt="f" * 64))
    orphan = dict(BY_ID["g5"], evidence="SECRET-DOC-NOT-IN-ITEMS")
    s.append(BriefRecord(kind=EVIDENCE_KIND, source_sha256=store_key(evidence_input(orphan)),
                         prompt_sha256=PROMPTS[EVIDENCE_KIND], brief=WRITTEN_TEXT, source_chars=1,
                         benchmark="made_up", model_key="made-up-model", sub_condition="effort_xhigh",
                         run_id="run-x", example_item_id="g5"))
    return BriefStore(s.path).load()


@pytest.fixture()
def built(store):
    return B.build(ITEMS, store, prompt_sha=PROMPTS)


def _rows(rows):
    return {(half, source): (t.n, t.by[B.OPT_OUT], t.by[B.WRITTEN], t.by[B.EMPTY], t.by[B.NOT_STORED])
            for half, source, t in rows}


def test_outcomes_follow_the_generator_and_is_no_scaffolding():
    def rec(text):
        return _record(EVIDENCE_KIND, "g1", text)
    assert B.MIN_BRIEF_CHARS == _MIN_BRIEF_CHARS == 40
    assert B.outcome_of(None) == B.NOT_STORED
    for text in ("NO SCAFFOLDING NEEDED", "No scaffolding needed.", "  no scaffolding needed..  "):
        assert B.outcome_of(rec(text)) == B.OPT_OUT
    assert B.outcome_of(rec("")) == B.EMPTY
    assert B.outcome_of(rec("x" * 39)) == B.EMPTY
    assert B.outcome_of(rec("x" * 40)) == B.WRITTEN
    assert B.outcome_of(rec("**NO SCAFFOLDING NEEDED**")) == B.EMPTY
    assert B.outcome_of(rec("NO SCAFFOLDING NEEDED!")) == B.EMPTY


def test_phrase_position():
    assert B.phrase_position("NO SCAFFOLDING NEEDED.") is None                  # an opt-out, not "with text"
    assert B.phrase_position(WRITTEN_TEXT) is None
    assert B.phrase_position("**NO SCAFFOLDING NEEDED**") == "the phrase alone, with markup or punctuation"
    assert B.phrase_position("No scaffolding\nneeded: the text is plain") == "opens with it"
    assert B.phrase_position("The text is plain. NO SCAFFOLDING NEEDED") == "ends with it"
    assert B.phrase_position("I think no scaffolding needed here, mostly") == "inside other text"


def test_evidence_briefs_per_document(built):
    _, units = built
    rows = _rows(B._unit_rows(units[EVIDENCE_KIND].values()))
    assert rows[("general", "triviaplus_general")] == (4, 1, 1, 1, 1)
    # SA (the opt-out) is in both ClimateCheck sources: once in each row, once in the half
    assert rows[("scientific", "climatecheck_test")] == (2, 1, 1, 0, 0)
    assert rows[("scientific", "climatecheck_train2026")] == (1, 1, 0, 0, 0)
    assert rows[("scientific", "cap_english")] == (1, 1, 0, 0, 0)
    assert rows[("scientific", "msumbench_medical")] == (1, 0, 1, 0, 0)
    assert rows[("scientific", "covidqa")] == (1, 0, 1, 0, 0)          # the later reply won: written
    assert rows[("scientific", "")] == (5, 2, 3, 0, 0)
    assert ("general", "") not in rows                                   # one source: no separate half row


def test_evidence_briefs_per_statement(built):
    statements, _ = built
    rows = _rows(B._statement_rows(statements, EVIDENCE_KIND))
    assert rows[("general", "triviaplus_general")] == (5, 2, 1, 1, 1)
    assert rows[("scientific", "climatecheck_test")] == (2, 1, 1, 0, 0)
    assert rows[("scientific", "covidqa")] == (2, 0, 2, 0, 0)
    assert rows[("scientific", "")] == (7, 3, 4, 0, 0)


def test_claim_notes_per_note_and_per_statement(built):
    statements, units = built
    notes = _rows(B._unit_rows(units[CLAIM_KIND].values()))
    assert notes[("general", "triviaplus_general")] == (5, 1, 2, 1, 1)
    assert notes[("scientific", "climatecheck_test")] == (1, 0, 1, 0, 0)  # C1, read with two abstracts
    assert notes[("scientific", "")] == (6, 2, 3, 1, 0)
    per_statement = _rows(B._statement_rows(statements, CLAIM_KIND))
    assert per_statement[("scientific", "climatecheck_test")] == (2, 0, 2, 0, 0)
    assert per_statement[("scientific", "")] == (7, 2, 4, 1, 0)


def test_both_aids_and_bands_in_the_report(built, store):
    statements, units = built
    text = B.render(statements, units, facts=B.store_facts(store.path, units, PROMPTS), prompt_sha=PROMPTS,
                    prompt_sha_from="test", item_paths=[store.path])
    assert ("| general | 5 | 1 / 5 (20.0%) | 1 / 5 (20.0%) | 0 / 5 (0.0%) | 3 / 5 (60.0%) |") in text
    assert ("| scientific | 7 | 1 / 7 (14.3%) | 2 / 7 (28.6%) | 1 / 7 (14.3%) | 3 / 7 (42.9%) |") in text
    assert "| scientific | 1K-2.5K | 2 | 1 / 2 (50.0%) | 3 | 2 / 3 (66.7%) |" in text
    assert "| general | 12K-20K | 0 | 0 / 0 (–) | 0 | 0 / 0 (–) |" in text
    assert "1 document(s) appear in two sources" in text
    assert "`NO SCAFFOLDING NEEDED` × 3" in text
    assert "Replies containing the phrase with other text** (not opt-outs; the judge is shown them): 2." in text
    assert "* **Empty replies:** 3." in text and "the judge was shown no block (an empty string)" in text
    assert "* **Not stored:** 2." in text
    assert "1 under another prompt hash and 1 read by no statement" in text
    assert "1 address(es) holding two different replies" in text


def test_no_text_reaches_either_output(built, store):
    statements, units = built
    outputs = B.render(statements, units, facts=B.store_facts(store.path, units, PROMPTS), prompt_sha=PROMPTS,
                       prompt_sha_from="test", item_paths=[store.path]) + B.csv_text(units)
    assert "SECRET" not in outputs and "pronoun" not in outputs and "N/A" not in outputs


def test_csv_has_one_row_per_brief(built):
    _, units = built
    rows = list(csv.DictReader(io.StringIO(B.csv_text(units))))
    assert len(rows) == len(units[EVIDENCE_KIND]) + len(units[CLAIM_KIND]) == 9 + 11
    assert tuple(rows[0]) == B.CSV_FIELDS
    shared = [r for r in rows if r["kind"] == EVIDENCE_KIND and r["example_item_id"] == "s1"]
    assert shared[0]["source"] == "climatecheck_test+climatecheck_train2026"
    assert shared[0]["n_statements"] == "2" and shared[0]["outcome"] == B.OPT_OUT
    c1 = [r for r in rows if r["kind"] == CLAIM_KIND and r["example_item_id"] == "s1"][0]
    assert c1["item_ids"] == "s1;s3" and c1["length_band"] == "1K-2.5K"
    empties = {(r["kind"], r["example_item_id"]): r["empty_reply"] for r in rows if r["outcome"] == B.EMPTY}
    assert empties == {(EVIDENCE_KIND, "g4"): "short", (CLAIM_KIND, "g3"): "blank", (CLAIM_KIND, "s6"): "short"}
    missing = {(r["kind"], r["example_item_id"]) for r in rows if r["outcome"] == B.NOT_STORED}
    assert missing == {(EVIDENCE_KIND, "g5"), (CLAIM_KIND, "g4")}
    assert all(r["reply_chars"] == "" for r in rows if r["outcome"] == B.NOT_STORED)
    assert {(r["kind"], r["example_item_id"]) for r in rows if r["phrase_with_other_text"] == "1"} == {
        (EVIDENCE_KIND, "g4"), (CLAIM_KIND, "g5")}


def _judge_rows(statements):
    rows = []
    for s in statements:
        row = {"item_id": s.item_id, "briefs_store": "results/briefs/briefs_made_up.jsonl"}
        empty = []
        for kind, unit in ((EVIDENCE_KIND, s.evidence), (CLAIM_KIND, s.claim)):
            row[f"briefs_{kind}_sha256"] = unit.address
            row[f"briefs_{kind}_prompt_sha256"] = PROMPTS[kind]
            row[f"briefs_{kind}_chars"] = unit.reply_chars or 0
            if unit.record is not None and unit.record.brief == "":
                empty.append(kind)
        if empty:
            row["briefs_empty"] = empty
        rows.append(row)
    return rows


def test_the_judge_rows_cross_check(built):
    statements, _ = built
    rows = _judge_rows(statements)
    assert B.prompt_sha_from_predictions(rows) == PROMPTS
    clean = B.check_predictions(rows, statements, prompt_sha=PROMPTS)
    assert (clean["n_checked"], clean["n_mismatched"], clean["n_statements_without_row"]) == (12, 0, 0)
    rows[0]["briefs_evidence_chars"] += 1
    rows[2]["briefs_empty"] = ["claim", "evidence"]
    tampered = B.check_predictions(rows[:-1] + [{"item_id": "not-here"}], statements, prompt_sha=PROMPTS)
    assert tampered["n_mismatched"] == 2 and tampered["n_not_in_items"] == 1
    assert tampered["n_statements_without_row"] == 1
    with pytest.raises(B.BriefCountError):
        B.prompt_sha_from_predictions(rows + [dict(rows[0], briefs_claim_prompt_sha256="d" * 64)])


def test_what_the_count_refuses(store):
    with pytest.raises(B.BriefCountError, match="source"):
        B.build([_item("x", "general", "somewhere_new", "<1K", "d", "c")], store, prompt_sha=PROMPTS)
    with pytest.raises(B.BriefCountError, match="band"):
        B.build([_item("x", "general", "triviaplus_general", "tiny", "d", "c")], store, prompt_sha=PROMPTS)
    with pytest.raises(B.BriefCountError, match="one length"):
        B.build([_item("x", "general", "triviaplus_general", "<1K", "d", "c1"),
                 _item("y", "general", "triviaplus_general", "1K-2.5K", "d", "c2")], store, prompt_sha=PROMPTS)
    with pytest.raises(B.BriefCountError, match="both halves"):
        B.build([_item("x", "general", "triviaplus_general", "<1K", "d1", "same"),
                 _item("y", "scientific", "covidqa", "<1K", "d2", "same")], store, prompt_sha=PROMPTS)
