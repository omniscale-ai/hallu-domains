"""Auto-chunking: the pipeline chunks a too-long document without being told.

**The gap this closes.** Without it, `src/generate_graphs.py` has no concept of chunking
at all. A document whose graph would exceed the model's output ceiling truncates, is
re-called twice, then raises, and the per-item handler records it as a failure and moves
on, so the item silently ends up with no graph. Five such documents in a row trip
the five-failures-in-a-row circuit breaker and stop the run. Nothing points at chunking
as the fix; you have to know.

**Turning it on cannot change any existing result.** It only affects documents that
would otherwise fail outright: everything under the threshold takes the byte-identical path
it would take without it, which the inertness tests here pin.
"""

from __future__ import annotations

import pytest

from src.generate_graphs import WorkUnit, plan_for
from src.graph.chunked import (
    OUTPUT_TOKENS_PER_SOURCE_CHAR_P90, projected_output_tokens, should_chunk,
)
from src.graph.prompts import DocumentInput
from src.graph.store import GraphStore

CEILING = 128_000


def _item(item_id: str, chars: int, benchmark: str = "triviaplus") -> dict:
    # paragraph-separated so the splitter has real boundaries to use
    para = ("word " * 60).strip()
    doc = "\n\n".join([para] * max(1, chars // len(para)))
    return {"item_id": item_id, "benchmark": benchmark, "evidence": doc[:chars]}


class TestTheThresholdIsDerivedFromMeasurement:
    """Not a magic number: the projection is compared against the model's own ceiling,
    so the threshold follows a model change instead of going stale."""

    def test_the_rate_is_the_measured_p90(self) -> None:
        assert OUTPUT_TOKENS_PER_SOURCE_CHAR_P90 == pytest.approx(24.95)

    def test_projection_is_linear_in_source_chars(self) -> None:
        assert projected_output_tokens(1_000) == int(1_000 * 24.95)
        assert projected_output_tokens(2_000) == 2 * projected_output_tokens(1_000)

    def test_it_trips_just_above_5100_chars_at_a_128k_ceiling(self) -> None:
        assert not should_chunk(5_000, CEILING)
        assert should_chunk(5_200, CEILING)

    def test_every_document_graphed_whole_so_far_stays_whole(self) -> None:
        """The longest single-call success on record is 4,310 chars; the threshold must
        sit above it or auto-chunking would degrade graphs that were working."""
        for chars in (206, 1_068, 3_305, 3_486, 4_310):
            assert not should_chunk(chars, CEILING)

    def test_the_documents_that_needed_chunking_are_caught(self) -> None:
        for chars in (20_750, 37_658, 93_392):
            assert should_chunk(chars, CEILING)

    def test_a_smaller_ceiling_lowers_the_threshold(self) -> None:
        assert should_chunk(3_000, 32_000)
        assert not should_chunk(3_000, CEILING)


class TestThePlanDecidesBeforeAnyCall:

    @staticmethod
    def _plan(tmp_path, items, ceiling):
        store = GraphStore(tmp_path / "graphs_t.jsonl").load()
        return plan_for(items, store, address={
            "prompt_sha256": "p", "model_key": "m", "sub_condition": "s",
            "tool_schema_sha": "t"}, output_ceiling=ceiling)

    def test_a_long_document_is_flagged_for_chunking(self, tmp_path) -> None:
        plan = self._plan(tmp_path, [_item("a", 30_000)], CEILING)
        assert [u.needs_chunking for u in plan.units] == [True]

    def test_a_short_document_is_not(self, tmp_path) -> None:
        plan = self._plan(tmp_path, [_item("a", 1_200)], CEILING)
        assert [u.needs_chunking for u in plan.units] == [False]

    def test_a_mixed_item_file_routes_per_document(self, tmp_path) -> None:
        """The case that would lose data silently: short items graphed, long ones
        recorded as failures."""
        plan = self._plan(tmp_path, [_item("short", 900), _item("long", 40_000)],
                          CEILING)
        by = {u.example_item_id: u.needs_chunking for u in plan.units}
        assert by == {"short": False, "long": True}

    def test_without_a_ceiling_NOTHING_is_flagged(self, tmp_path) -> None:
        """`--no-auto-chunk` passes output_ceiling=None, which must reproduce the exact
        behaviour without auto-chunking."""
        plan = self._plan(tmp_path, [_item("a", 90_000)], None)
        assert [u.needs_chunking for u in plan.units] == [False]


class TestInertness:
    """Nothing that worked without auto-chunking behaves differently."""

    def test_the_flag_defaults_to_False_on_WorkUnit(self) -> None:
        u = WorkUnit(DocumentInput(item_id="i", benchmark="b", document="d"), "i", 1)
        assert u.needs_chunking is False

    def test_generate_defaults_to_auto_chunk_ON(self) -> None:
        """Safe as a default precisely because it only affects documents that would
        otherwise fail: no run that succeeds without it changes."""
        import inspect

        from src.generate_graphs import generate

        assert inspect.signature(generate).parameters["auto_chunk"].default is True

    def test_plan_for_still_works_with_no_ceiling_argument(self, tmp_path) -> None:
        store = GraphStore(tmp_path / "graphs_t.jsonl").load()
        plan = plan_for([_item("a", 500)], store, address={
            "prompt_sha256": "p", "model_key": "m", "sub_condition": "s",
            "tool_schema_sha": "t"})
        assert plan.n_calls == 1 and plan.units[0].needs_chunking is False


class TestTheRecordSaysHowItWasBuilt:
    """A chunked graph sits at the document's address and is otherwise
    indistinguishable from one read whole, and the difference is load-bearing, because no
    link in a chunked graph spans a chunk boundary."""

    def test_provenance_defaults_to_whole(self) -> None:
        from src.graph.store import GraphRecord

        r = GraphRecord(source_sha256="s", prompt_sha256="p", model_key="m",
                        sub_condition="a", tool_schema_sha="t", graph={},
                        source_chars=1, benchmark="b", run_id="r", example_item_id="i")
        assert r.provenance == "whole" and r.n_chunks is None

    def test_it_round_trips_through_the_store(self, tmp_path) -> None:
        from src.graph.store import GraphRecord

        path = tmp_path / "graphs_t.jsonl"
        store = GraphStore(path).load()
        store.append(GraphRecord(
            source_sha256="s", prompt_sha256="p", model_key="m", sub_condition="a",
            tool_schema_sha="t", graph={"concepts": [], "links": []}, source_chars=1,
            benchmark="b", run_id="r", example_item_id="i",
            provenance="chunked", n_chunks=7))
        back = GraphStore(path).load().records()[0]
        assert back.provenance == "chunked" and back.n_chunks == 7

    def test_a_record_written_before_the_field_existed_reads_as_whole(
            self, tmp_path) -> None:
        """Backward compatibility: a record written before chunking existed was read whole, so that is the
        correct reading rather than a guess."""
        import json

        path = tmp_path / "graphs_t.jsonl"
        path.write_text(json.dumps({
            "source_sha256": "s", "prompt_sha256": "p", "model_key": "m",
            "sub_condition": "a", "tool_schema_sha": "t",
            "graph": {"concepts": [], "links": []}, "source_chars": 1,
            "benchmark": "b", "run_id": "r", "example_item_id": "i"}) + "\n",
            encoding="utf-8")
        back = GraphStore(path).load().records()[0]
        assert back.provenance == "whole" and back.n_chunks is None
