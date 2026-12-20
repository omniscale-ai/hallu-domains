"""The document cache: which conditions' turns open with a shared document, the prefix each call is
handed, and how ``src.run`` groups the statements that share a document onto one worker, in turn.

The client side (the Claude CLI's cache mark, the text unchanged, the key unchanged) is pinned in
``tests/test_media_images.py``; a whole run under ``--workers`` in ``tests/test_run_workers.py``.
"""

from __future__ import annotations

import threading
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import pytest

from src.prompting import load_prompt_set
from src.run import document_groups, document_prefix, opens_with_document, submit_by_document

PROMPTS = Path(__file__).resolve().parents[1] / "src" / "prompts"


# ── which turns open with the document ────────────────────────────────────────────────

@pytest.mark.parametrize("condition", ["A", "AR", "AC", "BR", "UN", "AL", "AN"])
def test_the_final_grids_conditions_open_with_the_document(condition):
    """Every condition src.run judges in the final grid: only per-document text before the document."""
    assert opens_with_document(load_prompt_set(condition).user_template)


@pytest.mark.parametrize("name, expected", [
    ("condition_gd_user.txt", True), ("condition_gf_user.txt", True), ("condition_gs_user.txt", True),
    ("condition_gr_user.txt", False),          # the graph replaces the document: nothing to cache on
])
def test_the_graph_conditions(name, expected):
    assert opens_with_document((PROMPTS / name).read_text(encoding="utf-8")) is expected


def test_a_statement_before_the_document_rules_the_cache_out():
    assert not opens_with_document("CANDIDATE:\n{candidate}\n\nSOURCE:\n{evidence}\n")
    assert not opens_with_document("QUERY:\n{query}\n\nSOURCE:\n{evidence}\n")
    assert opens_with_document("SOURCE_BRIEF:\n{source_brief}\n\nSOURCE:\n{evidence}\n\nCANDIDATE:\n{candidate}\n")


# ── the prefix ────────────────────────────────────────────────────────────────────────

def test_the_prefix_runs_through_the_document_and_its_blank_line():
    prompts = load_prompt_set("A")
    for query in (None, "How fast does the sea rise?"):
        messages = prompts.render(evidence="Sea level rose 3.4 mm/yr.", candidate="It stopped.", query=query)
        prefix = document_prefix(messages, "Sea level rose 3.4 mm/yr.")
        assert prefix == "SOURCE:\nSea level rose 3.4 mm/yr.\n\n"
        assert messages[1]["content"].startswith(prefix)


def test_the_prefix_is_shared_by_every_statement_about_one_document():
    prompts = load_prompt_set("AC")
    first = prompts.render(evidence="Doc.", candidate="One.", query=None,
                           extra={"prior_verdict": "supported", "audit_record": "r"})
    second = prompts.render(evidence="Doc.", candidate="Two.", query="Q?",
                            extra={"prior_verdict": "contradicted", "audit_record": "s"})
    assert document_prefix(first, "Doc.") == document_prefix(second, "Doc.") == "SOURCE:\nDoc.\n\n"


def test_no_prefix_without_the_document_in_the_turn():
    messages = [{"role": "system", "content": "S"}, {"role": "user", "content": "CANDIDATE:\nx\n"}]
    assert document_prefix(messages, "Doc.") is None
    assert document_prefix(messages, None) is None
    # the document at the very end leaves nothing to split off
    assert document_prefix([{"role": "user", "content": "SOURCE:\nDoc."}], "Doc.") is None


# ── the grouping ──────────────────────────────────────────────────────────────────────

def test_groups_are_largest_first_and_keep_item_order():
    prepared = [{"cache_prefix": p} for p in ("a", "b", "a", None, "b", "a", None)]
    assert document_groups(prepared) == [[0, 2, 5], [1, 4], [3], [6]]


def test_a_group_runs_in_turn_on_one_worker_and_groups_overlap():
    prepared = [{"cache_prefix": p, "n": i} for i, p in enumerate("abab" "abab")]
    seen: list[tuple[int, str, float, float]] = []
    lock = threading.Lock()

    def fetch(prep):
        start = time.monotonic()
        time.sleep(0.03)
        with lock:
            seen.append((prep["n"], threading.current_thread().name, start, time.monotonic()))
        return prep["n"] * 10

    with ThreadPoolExecutor(max_workers=2) as executor:
        futures = submit_by_document(executor, prepared, fetch)
        assert [f.result(timeout=10) for f in futures] == [n * 10 for n in range(8)]
    for doc in "ab":
        calls = sorted(c for c in seen if prepared[c[0]]["cache_prefix"] == doc)
        assert len({c[1] for c in calls}) == 1
        by_time = sorted(calls, key=lambda c: c[2])
        assert [c[0] for c in by_time] == [c[0] for c in calls]          # item order
        assert all(a[3] <= b[2] for a, b in zip(by_time, by_time[1:]))   # never overlapping
    a_span = [c for c in seen if prepared[c[0]]["cache_prefix"] == "a"]
    b_span = [c for c in seen if prepared[c[0]]["cache_prefix"] == "b"]
    assert min(c[2] for c in b_span) < max(c[3] for c in a_span)         # the two documents overlap


def test_an_error_lands_on_its_own_item_and_the_group_goes_on():
    prepared = [{"cache_prefix": "a", "n": i} for i in range(3)]

    def fetch(prep):
        if prep["n"] == 1:
            raise ValueError("boom")
        return prep["n"]

    with ThreadPoolExecutor(max_workers=1) as executor:
        futures = submit_by_document(executor, prepared, fetch)
        assert futures[0].result(timeout=10) == 0 and futures[2].result(timeout=10) == 2
        with pytest.raises(ValueError, match="boom"):
            futures[1].result(timeout=10)


def test_a_cancelled_statement_is_never_fetched():
    """A stop cancels what was not sent; the group skips it without a call."""
    gate = threading.Event()
    prepared = [{"cache_prefix": "a", "n": 0}, {"cache_prefix": "a", "n": 1}, {"cache_prefix": "a", "n": 2}]
    fetched: list[int] = []

    def fetch(prep):
        if prep["n"] == 0:
            gate.wait(10)
        fetched.append(prep["n"])
        return prep["n"]

    with ThreadPoolExecutor(max_workers=1) as executor:
        futures = submit_by_document(executor, prepared, fetch)
        assert futures[2].cancel()
        gate.set()
        assert futures[0].result(timeout=10) == 0 and futures[1].result(timeout=10) == 1
    assert fetched == [0, 1] and futures[2].cancelled()
