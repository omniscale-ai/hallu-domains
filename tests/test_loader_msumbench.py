"""The MSumBench medical loader (``src/loaders/msumbench.py``).

Two layers. The synthetic tests pin the rules on hand-built rows: the label mapping (and that
an unknown error type stops the load), the audit's two removal rules, the gate, the item id
and the item record. The ``dataset``-marked tests pin the release — the counts the audit and
the task assert — and are skipped when the gitignored release is not on disk.
"""

from __future__ import annotations

import copy
import re
import shutil
from pathlib import Path

import pytest

from src import hydrate as hyd
from src.loaders import msumbench as M
from src.schema import strip_text, validate_item

REPO = Path(__file__).resolve().parents[1]
RELEASE = REPO / M.DEFAULT_FILE
needs_release = pytest.mark.skipif(not RELEASE.is_file(), reason="the MSumBench release is not cloned here")

SUMMARIZERS = ("openai/gpt-4o", "facebook/bart-large-cnn")


def _row(uid: str, doc: str, model: str, sentences: list[str], labels: list[int], errors: list[str],
         *, text: str = "the article text", dataset: str = "pubmed") -> dict:
    return {
        "uid": uid, "dataset": dataset, "domain": "medical_literature" if dataset == "pubmed" else "news",
        "doc_id": doc, "summary_model": model, "input_text": text,
        "summary_sentence": sentences, "fv_label": labels, "fv_error_type": errors,
        "fv_faithfulness": sum(labels) / len(labels),
    }


def _two_docs() -> list[dict]:
    return [
        _row("MSumBench_0001", "PMC1", SUMMARIZERS[0], ["A is B.", "C is D."], [1, 0],
             ["no error", "entity error"]),
        _row("MSumBench_0002", "PMC1", SUMMARIZERS[1], ["A is B.", "Text: Smith et al."], [0, 0],
             ["relation error", "no error"]),
        _row("MSumBench_0003", "PMC2", SUMMARIZERS[0], ["E is F."], [0], ["out-of-article error"],
             text="another article"),
        _row("MSumBench_0004", "PMC2", SUMMARIZERS[1], ["G is H."], [1], ["no error"], text="another article"),
        _row("MSumBench_9999", "N1", SUMMARIZERS[0], ["x."], [1], ["no error"], dataset="cnndm"),
    ]


# ── the label mapping ─────────────────────────────────────────────────────────────────

@pytest.mark.parametrize("label, error, expected", [
    (1, "no error", "supported"),
    (0, "out-of-article error", "not_mentioned"),
    (0, "entity error", "contradicted"),
    (0, "relation error", "contradicted"),
    (0, "sentence error", "contradicted"),
    (0, "no error", None),
])
def test_the_mapping(label, error, expected):
    assert M.gold_of(label, error) == expected


def test_the_file_stores_faithful_as_one_the_reverse_of_gold_binary():
    """1 = faithful in the file; gold_binary 1 = not supported. The item must flip it."""
    claim = M.claims_from_rows(_two_docs())[0]
    item = M.claim_item(claim)
    assert claim.fv_label == 1 and item["gold_3class"] == "supported" and item["gold_binary"] == 0


def test_an_unknown_error_type_stops_the_load():
    with pytest.raises(M.MSumBenchDataError, match="unknown fv_error_type 'hallucination'.*STOP"):
        M.gold_of(0, "hallucination")


def test_a_faithful_sentence_with_an_error_type_stops_the_load():
    with pytest.raises(M.MSumBenchDataError, match="labelled faithful carries"):
        M.gold_of(1, "entity error")


@pytest.mark.parametrize("bad", [2, -1, True, False, "1"])
def test_a_label_outside_zero_and_one_stops_the_load(bad):
    with pytest.raises(M.MSumBenchDataError, match="must be 0 or 1"):
        M.gold_of(bad, "no error")


# ── the audit's Section 4 rules ───────────────────────────────────────────────────────

@pytest.mark.parametrize("text, expected", [
    ("Text: Smith et al.", True),
    ("Text: Smith et al .", True),
    ("Text: van der Berg et al.", True),
    ("Smith et al.", False),                                      # no prompt residue
    ("Text: the trial enrolled 40 patients et al.", False),       # too long to be a bare citation
    ("Text: Smith et al. reported a result.", False),            # the citation is not the end
])
def test_citation_fragments(text, expected):
    assert M.is_citation_fragment(text) is expected


def test_repeats_with_opposite_labels_on_one_document_lose_every_copy():
    claims = [("PMC1", "a", "Same sentence.", 1), ("PMC1", "b", "Same sentence.", 0),
              ("PMC2", "a", "Same sentence.", 1),            # another document: not a repeat
              ("PMC3", "a", "Twice, agreeing.", 1), ("PMC3", "b", "Twice, agreeing.", 1),
              ("PMC1", "c", "Text: Smith et al.", 0)]
    groups = M.section4_removals(claims)
    assert groups == {"repeats": [0, 1], "fragments": [5]}


# ── the gate and the claims ───────────────────────────────────────────────────────────

def test_claims_follow_file_then_sentence_order_and_skip_other_sources():
    claims = M.claims_from_rows(_two_docs())
    assert [(c.uid, c.sentence_idx) for c in claims] == [
        ("MSumBench_0001", 0), ("MSumBench_0001", 1), ("MSumBench_0002", 0), ("MSumBench_0002", 1),
        ("MSumBench_0003", 0), ("MSumBench_0004", 0)]
    assert [c.gold_3class for c in claims] == ["supported", "contradicted", "contradicted", None,
                                               "not_mentioned", "supported"]


def test_the_item_id_is_document_summarizer_sentence():
    claims = M.claims_from_rows(_two_docs())
    assert claims[1].item_id == "msumbench:pubmed:PMC1:gpt-4o:s01"
    assert claims[2].item_id == "msumbench:pubmed:PMC1:bart-large-cnn:s00"
    assert claims[1].cluster_id == "msumbench:pubmed:PMC1"


def test_every_slug_is_distinct_and_id_safe():
    slugs = list(M.SUMMARIZER_SLUGS.values())
    assert len(set(slugs)) == len(slugs) == 8
    assert all(re.fullmatch(r"[a-z0-9-]+", s) for s in slugs)


def test_a_summarizer_without_a_slug_stops_the_load():
    rows = _two_docs()
    rows[0]["summary_model"] = rows[1]["summary_model"] = "someone/new-model"
    with pytest.raises(M.MSumBenchDataError, match="without an id slug"):
        M.claims_from_rows(rows)


def test_a_faithfulness_score_that_contradicts_the_labels_stops_the_load():
    rows = _two_docs()
    rows[0]["fv_faithfulness"] = 0.0
    with pytest.raises(M.MSumBenchDataError, match="label direction"):
        M.claims_from_rows(rows)


def test_copies_of_a_document_that_differ_stop_the_load():
    rows = _two_docs()
    rows[1]["input_text"] = "a different text"
    with pytest.raises(M.MSumBenchDataError, match="stored copies of the document text differ"):
        M.claims_from_rows(rows)


def test_sentences_and_labels_must_line_up():
    rows = _two_docs()
    rows[0]["fv_error_type"] = ["no error"]
    with pytest.raises(M.MSumBenchDataError, match="2 sentences, 2 labels, 1 error types"):
        M.claims_from_rows(rows)


def test_a_document_missing_a_summarizer_stops_the_load():
    rows = [r for r in _two_docs() if r["uid"] != "MSumBench_0004"]
    with pytest.raises(M.MSumBenchDataError, match="PMC2: summarizers"):
        M.claims_from_rows(rows)


# ── the item ──────────────────────────────────────────────────────────────────────────

def test_the_item_record():
    claim = M.claims_from_rows(_two_docs())[1]
    item = M.claim_item(claim)
    validate_item(item)
    assert item["benchmark"] == "msumbench" and item["task_type"] == "summary_faithfulness"
    assert item["query"] is None and item["evidence"] == "the article text" and item["candidate"] == "C is D."
    assert item["evidence_chars"] == len("the article text") and item["candidate_chars"] == len("C is D.")
    assert item["gold_label_source"] == "field=fv_label[1] value=0; field=fv_error_type[1] value='entity error'"
    assert item["strata"]["fv_error_type"] == "entity error" and item["strata"]["fv_label"] == 0
    assert item["strata"]["summarizer"] == "openai/gpt-4o" and item["strata"]["uid"] == "MSumBench_0001"


def test_a_claim_without_a_class_is_never_an_item():
    no_class = M.claims_from_rows(_two_docs())[3]
    with pytest.raises(M.MSumBenchDataError, match="has no class"):
        M.claim_item(no_class)


def test_the_committable_form_carries_no_text_but_keeps_the_counts():
    item = M.claim_item(M.claims_from_rows(_two_docs())[0], with_text=False)
    assert item["evidence"] is None and item["candidate"] is None
    assert item["evidence_chars"] == len("the article text")


# ── hydration routing ─────────────────────────────────────────────────────────────────

def test_hydration_routes_the_namespace_to_this_loader(monkeypatch):
    source = M.claim_item(M.claims_from_rows(_two_docs())[0])
    monkeypatch.setattr(hyd, "load_msumbench", lambda **_: [source])
    hydrated = hyd.hydrate([strip_text(source)])
    assert hydrated[0]["evidence"] == source["evidence"] and hydrated[0]["candidate"] == source["candidate"]


def test_a_namespace_and_benchmark_that_disagree_are_refused():
    item = strip_text(M.claim_item(M.claims_from_rows(_two_docs())[0]))
    wrong = copy.deepcopy(item)
    wrong["benchmark"] = "triviaplus"
    with pytest.raises(hyd.HydrationError, match="disagree"):
        hyd.hydrate([wrong])


# ── the release itself ────────────────────────────────────────────────────────────────

@pytest.fixture(scope="module")
def claims():
    return M.load_msumbench_claims()


@needs_release
@pytest.mark.dataset
def test_the_release_reproduces_the_audit_and_the_task(claims):
    from collections import Counter
    assert len(claims) == 1_071
    assert dict(Counter(c.gold_3class for c in claims)) == {
        "supported": 863, "contradicted": 101, "not_mentioned": 75, None: 32}
    assert len({c.doc_id for c in claims}) == 25 and len({c.uid for c in claims}) == 200


@needs_release
@pytest.mark.dataset
def test_section4_reproduces_table_8(claims):
    groups = M.section4_removals([(c.doc_id, c.summarizer, c.text, c.fv_label) for c in claims])
    rows = {k: [claims[i] for i in v] for k, v in groups.items()}
    assert len(rows["repeats"]) == 4 and sum(c.fv_label for c in rows["repeats"]) == 2
    assert len({c.doc_id for c in rows["repeats"]}) == 2
    assert len(rows["fragments"]) == 2 and not any(c.fv_label for c in rows["fragments"])
    assert {c.summarizer for c in rows["fragments"]} == {"facebook/bart-large-cnn"}


@needs_release
@pytest.mark.dataset
def test_the_items(claims):
    items = M.load_msumbench(with_text=True)
    assert len(items) == 1_039                              # 1,071 minus the 32 without a class
    ids = [i["item_id"] for i in items]
    assert ids == sorted(ids) and len(set(ids)) == len(ids)
    assert all(re.fullmatch(r"msumbench:pubmed:PMC\d+:[a-z0-9-]+:s\d{2}", i) for i in ids)
    assert all(i["evidence_chars"] == len(i["evidence"]) for i in items)
    assert len({i["cluster_id"] for i in items}) == 25
    assert min(i["evidence_chars"] for i in items) == 4_853 and max(i["evidence_chars"] for i in items) == 26_344


@needs_release
@pytest.mark.dataset
def test_a_changed_release_stops_the_load(tmp_path):
    copy_path = tmp_path / "msumbench_en_v2.jsonl"
    shutil.copyfile(RELEASE, copy_path)
    with open(copy_path, "a", encoding="utf-8") as fh:
        fh.write("\n")
    with pytest.raises(M.MSumBenchDataError, match="not the release at commit 6655fb5"):
        M.load_msumbench_claims(copy_path)


def test_a_missing_release_says_how_to_fetch_it(tmp_path):
    with pytest.raises(M.MSumBenchDataError, match="git clone https://github.com/DISL-Lab/MSumBench"):
        M.load_msumbench_claims(tmp_path / "absent.jsonl")
