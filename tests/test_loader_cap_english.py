"""The CAP English loader (``src/loaders/cap_english.py``).

Two layers. The synthetic tests pin the rules on hand-built inputs: the audit's removal groups
(moved here from the CAP audit, which imports them), the main-text cut, the two-class record and
its refusal of a three-class label, the release reader's label check and the paper id. The
``dataset``-marked tests pin the release and the extraction — every count the CAP audit reports —
and are skipped when the gitignored release and text files are not on disk.
"""

from __future__ import annotations

import json
import shutil
from collections import Counter
from pathlib import Path

import pytest

from src import hydrate as hyd
from src.loaders import cap_english as C
from src.schema import ItemSchemaError, validate_item

REPO = Path(__file__).resolve().parents[1]
RELEASE = REPO / C.DEFAULT_REPO / "data" / "release_folder"
TEXTS = REPO / C.DEFAULT_TEXT_DIR
needs_cap = pytest.mark.skipif(not (RELEASE.is_dir() and TEXTS.is_dir()),
                               reason="the CAP release or the audit's extraction is not on disk here")


# ── the removal rules ─────────────────────────────────────────────────────────────────

@pytest.mark.parametrize("text, expected", [
    ("", "empty"),
    ("... ( ) ...", "empty"),
    ("1 2 3 4 5 6 7 8 9 10 11 12 13 14 15 16 17", "empty"),       # a long letterless run of numbers
    ("42", "answer"),                                               # a short number is an answer
    ("I apologize, but I couldn't find the article you mentioned.", "declines"),
    ("What dataset did the authors use?", "no_statement"),
    ("https://example.org/paper.pdf", "no_statement"),
    ("The paper reports an F1 of 0.71 on the test set.", "answer"),
    ("I couldn't find the article. The model reaches 71 F1 on the test set.", "answer"),  # goes on to answer
])
def test_classify(text, expected):
    assert C.classify(text) == expected


def test_each_answer_lands_in_the_first_group_it_belongs_to():
    answers = [
        ("p1", "", False, True),                          # empty AND not fluent -> empty
        ("p1", "The method uses BERT.", True, False),     # repeat on p1 with opposite labels
        ("p1", "The method uses BERT.", False, False),
        ("p2", "The method uses BERT.", True, True),      # same text, another paper: not a repeat
        ("p3", "It has 12 layers.", True, False),         # repeat on p3 with the same label: kept here
        ("p3", "It has 12 layers.", True, False),
        ("p4", "It is trained on news.", False, True),    # not fluent
        ("p5", "Sorry, I cannot access the paper.", True, True),
    ]
    groups = C.section4_removals(answers)
    assert groups == {"empty": [0], "declines": [7], "no_statement": [], "conflicting_repeat": [1, 2],
                      "not_fluent": [3, 6]}


# ── the main-text cut ─────────────────────────────────────────────────────────────────

def _paper(heading: str, *, at: int = 30, lines: int = 40) -> str:
    body = [f"line {i} of the paper" for i in range(lines)]
    body.insert(at, heading)
    return "\n".join(body)


@pytest.mark.parametrize("heading", ["References", "REFERENCES", "7 References", "7. References", "Bibliography"])
def test_the_main_text_stops_at_the_references_heading(heading):
    main, found = C.split_main_text(_paper(heading))
    assert found and main == "\n".join(f"line {i} of the paper" for i in range(30))


def test_a_heading_in_the_first_tenth_is_not_the_reference_list():
    text = _paper("References", at=2)
    assert C.split_main_text(text) == (text, False)


def test_no_heading_means_the_whole_text():
    text = _paper("Related work")
    assert C.split_main_text(text) == (text, False)


def test_flat_collapses_whitespace_runs():
    assert C.flat("a  b\n\nc\t d ") == "a b c d"


def test_the_reference_list_index_is_the_main_text_cut():
    """One implementation: the line the answer-location check compares with is the cut itself."""
    text = _paper("References")
    lines = text.splitlines()
    assert C.reference_heading_index(lines) == 30
    assert C.split_main_text(text)[0] == "\n".join(lines[:30])
    assert C.reference_heading_index(_paper("References", at=2).splitlines()) is None
    assert C.reference_heading_index(_paper("Related work").splitlines()) is None


# ── the answer-location check ─────────────────────────────────────────────────────────

@pytest.mark.parametrize("ref, sections", [
    ("Section 3.1, 3.2", ("3.1", "3.2")), ("Section Abstract", ("Abstract",)),
    ("Section Limitations", ("Limitations",)), ("Section ?", ()), ("Section 10", ("10",)),
    ("Section 6.1.3", ("6.1.3",)),
])
def test_the_sections_a_location_names(ref, sections):
    assert C.location_sections(ref) == sections


def test_an_unrecognised_location_stops_the_load():
    with pytest.raises(C.CapDataError, match="unrecognised answer location"):
        C.location_sections("Section A.2")


@pytest.mark.parametrize("line, section, hit", [
    ("3.1", "3.1", True), ("3.1.", "3.1", True), ("3.1 Data Collection", "3.1", True),
    ("3.1. Data Collection", "3.1", True), ("  3.1   Evaluation  ", "3.1", True),
    ("3.10 Results", "3.1", False), ("3.1.2 Details", "3.1", False), ("3.1 is a value", "3.1", False),
    ("13 Conclusion", "3", False), ("3 Conclusion", "3", True), ("3. Basic Definitions", "3", True),
    ("3 0.82 0.75", "3", False), ("2. (a) Not all students", "2", False),
    ("Abstract", "Abstract", True), ("ABSTRACT", "Abstract", True), ("Abstract of the talk", "Abstract", False),
    ("7 Limitations", "Limitations", True), ("Limitations:", "Limitations", True),
    ("Limitations of this work include", "Limitations", False),
])
def test_the_heading_forms(line, section, hit):
    assert bool(C.place_section([line], section)) is hit


def test_every_heading_form_line_is_found_in_reading_order():
    lines = ["Title", "1", "Introduction", "text", "2 Method", "more", "References", "Smith 2020", "2. A list item"]
    assert C.place_section(lines, "2") == (4, 8)
    assert C.place_section(lines, "1") == (1,)


def _located(sections: tuple, hits: tuple, cut: int | None) -> C.AnswerLocation:
    return C.AnswerLocation(paper="p", recorded="r", kind="k", sections=sections, hits=hits,
                            reference_line=cut, n_lines=100)


def test_a_section_is_placed_at_its_first_heading_form_line():
    loc = _located(("2",), ((10, 70),), 50)
    assert loc.first == (10,) and loc.status == "main_text" and loc.later == 1


def test_a_section_whose_every_heading_form_line_is_after_the_reference_list():
    assert _located(("4",), ((60, 80),), 50).status == "after_references"
    assert _located(("4",), ((50,),), 50).status == "after_references"   # the cut line itself is not main text


def test_two_sections_lie_after_the_reference_list_if_either_does():
    assert _located(("3.1", "3.2"), ((10,), (60,)), 50).status == "after_references"
    assert _located(("3.1", "3.2"), ((10,), (20,)), 50).status == "main_text"


def test_a_section_without_a_heading_is_not_placed_and_never_guessed():
    assert _located(("2",), ((),), 50).status == "not_placed"
    assert _located(("3.1", "3.2"), ((10,), ()), 50).status == "not_placed"
    assert _located(("3.1", "3.2"), ((60,), ()), 50).status == "after_references"


def test_without_a_references_heading_the_main_text_is_the_whole_text():
    assert _located(("3",), ((90,),), None).status == "main_text"


def test_no_recorded_location_is_its_own_status():
    loc = _located((), (), 50)
    assert loc.status == "not_given" and loc.first == () and loc.later == 0


# ── the record ────────────────────────────────────────────────────────────────────────

def _answer(**kw) -> C.CapAnswer:
    base = dict(index="en-tst-7", split="test", paper="2024.emnlp-main.1", question="What is X?",
                answer="X is Y.", model_id=C.VICUNA, with_abstract=False, has_factual_mistakes="y",
                has_fluency_mistakes="n", main_text="the main text")
    base.update(kw)
    return C.CapAnswer(**base)


def test_the_record_has_two_labels_and_no_three_class_label():
    r = C.answer_record(_answer())
    assert r["item_id"] == "cap:en-tst-7" and r["cluster_id"] == "cap:2024.emnlp-main.1"
    assert r["gold_3class"] is None and r["gold_binary"] == 1
    assert r["evidence"] == "the main text" and r["evidence_chars"] == len("the main text")
    assert r["query"] == "What is X?" and r["candidate"] == "X is Y." and r["candidate_chars"] == 7
    assert C.answer_record(_answer(has_factual_mistakes="n"))["gold_binary"] == 0


def test_a_cap_record_is_not_a_runnable_item():
    with pytest.raises(ItemSchemaError):
        validate_item(C.answer_record(_answer()))


def test_a_three_class_label_on_a_cap_record_is_refused():
    r = C.answer_record(_answer())
    r["gold_3class"] = "contradicted"
    with pytest.raises(C.CapDataError, match="two classes only"):
        C.validate_answer_record(r)


def test_gold_binary_must_follow_the_factual_mistake_label():
    r = C.answer_record(_answer())
    r["gold_binary"] = 0
    with pytest.raises(C.CapDataError, match="does not follow"):
        C.validate_answer_record(r)


def test_the_committable_form_carries_no_text_but_keeps_the_counts():
    r = C.answer_record(_answer(), with_text=False)
    assert r["evidence"] is None and r["query"] is None and r["candidate"] is None
    assert r["evidence_chars"] == len("the main text") and r["candidate_chars"] == 7


def test_hydration_refuses_a_cap_record_without_the_binary_only_marker():
    """Hydration routes `cap:` (the four-benchmark arms run CAP items), but only a binary-only
    item: the loader's own record, which carries no marker, is refused before any source loads."""
    assert "cap" in hyd._LOADERS
    with pytest.raises(hyd.HydrationError, match="binary-only"):
        hyd.hydrate([C.answer_record(_answer(), with_text=False)], triviaplus_path="unused")


# ── the release reader ───────────────────────────────────────────────────────────────

def _release(tmp_path: Path, label: str = "y") -> Path:
    for split, (folder, data_name, label_name, prefix) in C.SPLITS.items():
        base = tmp_path / "data" / "release_folder" / folder
        base.mkdir(parents=True)
        row = {k: None for k in C.DATA_FIELDS}
        row.update(index=f"{prefix}0", url="https://aclanthology.org/2024.acl-long.1.pdf", doi="")
        (base / data_name).write_text(json.dumps(row) + "\n", encoding="utf-8")
        lab = {"index": f"{prefix}0", "has_fluency_mistakes": "n", "has_factual_mistakes": label}
        (base / label_name).write_text(json.dumps(lab) + "\n", encoding="utf-8")
    return tmp_path


def test_the_release_reader_maps_y_to_not_supported(tmp_path):
    rows = C.load_release(_release(tmp_path))
    assert len(rows) == 4 and all(r["not_supported"] is True for r in rows)


@pytest.mark.parametrize("bad", ["m", "yes", "", None])
def test_a_label_other_than_y_or_n_stops_the_load(tmp_path, bad):
    with pytest.raises(C.CapDataError, match="labels"):
        C.load_release(_release(tmp_path, bad))


@pytest.mark.parametrize("row, expected", [
    ({"index": "x", "url": "https://aclanthology.org/2024.emnlp-main.983.pdf", "doi": ""}, ("2024.emnlp-main.983", "url")),
    ({"index": "x", "url": "https://github.com/x/y", "doi": "10.18653/v1/P19-1412"}, ("P19-1412", "doi")),
])
def test_the_paper_id(row, expected):
    assert C.paper_id(row) == expected


def test_a_paper_without_an_anthology_id_stops_the_load():
    with pytest.raises(C.CapDataError, match="no ACL Anthology ID"):
        C.paper_id({"index": "x", "url": "https://example.org", "doi": None})


# ── the release and the extraction (dataset) ─────────────────────────────────────────

@pytest.fixture(scope="module")
def answers():
    return C.load_cap_answers(REPO / C.DEFAULT_REPO, TEXTS)


@needs_cap
@pytest.mark.dataset
def test_the_release_reproduces_the_audit(answers):
    """Every census count is asserted inside the loader; these are the headline ones."""
    assert len(answers) == 588 and len({a.paper for a in answers}) == 98
    assert sum(a.not_supported for a in answers) == 493
    groups = C.section4_removals([(a.paper, a.answer, a.not_supported, a.has_fluency_mistakes == "y")
                                  for a in answers])
    assert {k: len(v) for k, v in groups.items()} == {"empty": 17, "declines": 29, "no_statement": 44,
                                                      "conflicting_repeat": 2, "not_fluent": 98}
    gone = {i for v in groups.values() for i in v}
    left = [a for i, a in enumerate(answers) if i not in gone]
    assert (len(left), sum(not a.not_supported for a in left), len({a.paper for a in left})) == (398, 61, 96)


@needs_cap
@pytest.mark.dataset
def test_main_text_lengths_are_the_audits(answers):
    by_paper = {a.paper: a.main_chars for a in answers}
    assert by_paper["2024.emnlp-demo.19"] == 15_384          # the shortest (the audit's Table A1)
    assert by_paper["J10-4006"] == 159_236                   # the longest
    assert by_paper["J98-1004"] == 87_570                    # no references heading: the whole text
    assert by_paper["2023.acl-long.730"] == 40_103


@needs_cap
@pytest.mark.dataset
def test_ids_are_unique_and_follow_the_release(answers):
    records = [C.answer_record(a, with_text=False) for a in answers]
    ids = [r["item_id"] for r in records]
    assert len(set(ids)) == len(ids) == 588
    assert all(r["item_id"] == f"cap:{r['strata']['index']}" for r in records)


@needs_cap
@pytest.mark.dataset
def test_the_answer_locations_reproduce_the_audit_and_none_lies_after_the_reference_list(answers):
    """The audit's Table 2 is asserted inside; here the outcome of the check."""
    located = C.check_answer_locations(answers, REPO / C.DEFAULT_REPO, TEXTS)
    assert len(located) == 98
    assert Counter(loc.status for loc in located.values()) == {"main_text": 97, "not_given": 1}
    assert located["2021.acl-long.564"].status == "not_given"
    assert located["J98-1004"].reference_line is None and located["J98-1004"].status == "main_text"
    assert sum(1 for loc in located.values() if loc.later) == 15
    lim = located["2024.acl-long.864"]          # a Limitations section just before the references
    assert lim.sections == ("Limitations",) and lim.first == (1326,) and lim.reference_line == 1350


@needs_cap
@pytest.mark.dataset
def test_the_location_check_refuses_a_changed_extraction(answers, tmp_path):
    texts = tmp_path / "texts"
    shutil.copytree(TEXTS, texts)
    path = texts / "J10-4006.txt"
    path.write_text(path.read_text(encoding="utf-8") + "\nmore text\n", encoding="utf-8")
    with pytest.raises(C.CapDataError, match="not the audit's"):
        C.check_answer_locations(answers, REPO / C.DEFAULT_REPO, texts)


@needs_cap
@pytest.mark.dataset
def test_a_missing_text_file_stops_the_load(tmp_path):
    texts = tmp_path / "texts"
    shutil.copytree(TEXTS, texts)
    (texts / "J10-4006.txt").unlink()
    with pytest.raises(C.CapDataError, match="J10-4006"):
        C.load_cap_answers(REPO / C.DEFAULT_REPO, texts)


@needs_cap
@pytest.mark.dataset
def test_a_changed_extraction_stops_the_load(tmp_path):
    texts = tmp_path / "texts"
    shutil.copytree(TEXTS, texts)
    path = texts / "J10-4006.txt"
    path.write_text(path.read_text(encoding="utf-8") + "\nmore text\n", encoding="utf-8")
    with pytest.raises(C.CapDataError, match="not the audit's"):
        C.load_cap_answers(REPO / C.DEFAULT_REPO, texts)


@needs_cap
@pytest.mark.dataset
def test_a_changed_release_stops_the_load(tmp_path):
    repo = tmp_path / "repo"
    shutil.copytree(REPO / C.DEFAULT_REPO / "data" / "release_folder", repo / "data" / "release_folder",
                    ignore=shutil.ignore_patterns("[!e]*.jsonl"))
    path = repo / "data" / "release_folder" / "test" / "en_test_label.jsonl"
    path.write_text(path.read_text(encoding="utf-8").replace('"y"', '"n"', 1), encoding="utf-8")
    with pytest.raises(C.CapDataError, match="sha256"):
        C.load_cap_answers(repo, TEXTS)


# ── hydration reads the release alone ────────────────────────────────────────────────

needs_release = pytest.mark.skipif(not RELEASE.is_dir(), reason="the CAP release is not on disk here")


def test_hydration_reads_cap_from_the_release_records_never_the_extraction(monkeypatch):
    """A CAP statement's source is `load_release_records` (question, answer, labels, paper; no paper text); the
    loader that needs the pdftotext extraction is never called by hydration."""
    called = []
    monkeypatch.setattr(hyd, "load_release_records", lambda: called.append("release") or [])
    monkeypatch.setattr(hyd, "load_cap_english", lambda **_: pytest.fail("hydration read the extraction"))
    assert hyd._source_index("cap", triviaplus_path="unused") == {} and called == ["release"]


@needs_release
@pytest.mark.dataset
def test_the_release_records_need_no_extraction(tmp_path, monkeypatch):
    """Every release check and count holds with no extraction on disk (a missing text folder), and the records
    carry no paper text."""
    monkeypatch.setattr(C, "DEFAULT_TEXT_DIR", tmp_path / "absent")
    records = C.load_release_records(REPO / C.DEFAULT_REPO)
    assert len(records) == 588 and len({r["strata"]["paper"] for r in records}) == 98
    assert all(r["evidence"] is None and r["evidence_chars"] is None and r["query"] and r["candidate"] is not None
               for r in records)
    assert sum(r["gold_binary"] for r in records) == 493


@needs_cap
@pytest.mark.dataset
def test_the_release_records_equal_the_full_loaders_apart_from_the_text():
    full = {r["item_id"]: r for r in C.load_cap_english(repo=REPO / C.DEFAULT_REPO, text_dir=TEXTS)}
    bare = {r["item_id"]: r for r in C.load_release_records(REPO / C.DEFAULT_REPO)}
    assert full.keys() == bare.keys()
    for item_id, r in full.items():
        assert {k: v for k, v in r.items() if k not in ("evidence", "evidence_chars")} == \
            {k: v for k, v in bare[item_id].items() if k not in ("evidence", "evidence_chars")}, item_id
