"""Chunked extraction: splitting, addressing, and the merge.

Chunking is a departure from the graph condition's design (the extractor sees a fragment,
not the document), and these tests pin the properties that keep the departure honest rather than silent:
no text is lost or duplicated, a chunk is addressed by its own hash so partial results
resume, the blindness guarantee survives, and the merge never invents a cross-chunk link.
"""

from __future__ import annotations

import pytest

from src.graph.chunked import (
    DEFAULT_CHUNK_CHARS, Chunk, chunk_document, chunk_inputs, chunk_item_id,
    merge_chunk_graphs,
)
from src.graph.prompts import DocumentInput


class TestSplitting:

    def test_a_short_document_is_one_chunk(self) -> None:
        chunks = chunk_document("short text", limit=100)
        assert len(chunks) == 1
        assert chunks[0] == Chunk(index=1, total=1, text="short text")

    def test_no_text_is_lost_or_duplicated(self) -> None:
        """The property everything else rests on."""
        doc = "\n\n".join(f"Paragraph {n}. " + "word " * 40 for n in range(12))
        chunks = chunk_document(doc, limit=500)
        rejoined = " ".join(c.text for c in chunks)
        assert "".join(rejoined.split()) == "".join(doc.split())

    def test_every_chunk_respects_the_limit(self) -> None:
        doc = "\n\n".join(f"Para {n}. " + "alpha " * 60 for n in range(10))
        for limit in (200, 500, 1500):
            assert all(c.chars <= limit for c in chunk_document(doc, limit=limit))

    def test_a_single_oversized_sentence_is_split_without_breaking_a_word(self) -> None:
        doc = "supercalifragilistic " * 200          # one run, no sentence breaks
        chunks = chunk_document(doc, limit=100)
        assert all(c.chars <= 100 for c in chunks)
        for c in chunks:
            for word in c.text.split():
                assert word == "supercalifragilistic"

    def test_indices_are_one_based_and_total_is_consistent(self) -> None:
        chunks = chunk_document("\n\n".join("x " * 100 for _ in range(6)), limit=250)
        assert [c.index for c in chunks] == list(range(1, len(chunks) + 1))
        assert {c.total for c in chunks} == {len(chunks)}

    def test_an_empty_document_yields_no_chunks(self) -> None:
        assert chunk_document("   \n\n  ") == []

    def test_a_non_positive_limit_is_refused(self) -> None:
        with pytest.raises(ValueError):
            chunk_document("text", limit=0)

    def test_the_default_is_sized_below_the_largest_measured_single_call(self) -> None:
        """3,500 is derived from measurement: a 4,310-char document cost 43,241
        output tokens, a third of the 128,000 ceiling."""
        assert DEFAULT_CHUNK_CHARS == 3_500


class TestAddressing:

    def test_a_chunk_id_composes_inside_item_id(self) -> None:
        """A suffix, like #extract, #ac: and #br:, so no
        pre-existing cache key moves."""
        assert chunk_item_id("cc:1", 2, 7) == "cc:1#chunk:2/7"

    def test_chunk_ids_are_distinct_and_never_the_whole_document_id(self) -> None:
        ids = {chunk_item_id("cc:1", n, 5) for n in range(1, 6)}
        assert len(ids) == 5
        assert "cc:1" not in ids

    def test_two_different_chunks_hash_differently(self) -> None:
        a, b = chunk_document("\n\n".join(["alpha " * 80, "beta " * 80]), limit=500)
        assert a.sha256 != b.sha256

    def test_the_same_chunk_hashes_identically_so_a_resume_is_free(self) -> None:
        doc = "\n\n".join("gamma " * 80 for _ in range(4))
        first = chunk_document(doc, limit=500)
        second = chunk_document(doc, limit=500)
        assert [c.sha256 for c in first] == [c.sha256 for c in second]


class TestBlindnessSurvivesChunking:
    """The extractor's blindness guarantee, unchanged: the extractor still cannot reach the candidate,
    the query or a verdict, because DocumentInput has no field for them."""

    def test_each_chunk_input_is_a_DocumentInput_carrying_only_the_chunk(self) -> None:
        source = DocumentInput(item_id="cc:1", benchmark="climatecheck",
                               document="\n\n".join("delta " * 80 for _ in range(4)))
        pairs = chunk_inputs(source, limit=500)
        assert len(pairs) > 1
        for chunk, ci in pairs:
            assert isinstance(ci, DocumentInput)
            assert ci.document == chunk.text
            assert ci.benchmark == "climatecheck"
            assert set(vars(ci)) == {"item_id", "benchmark", "document"}

    def test_no_chunk_carries_the_whole_document(self) -> None:
        doc = "\n\n".join("epsilon " * 80 for _ in range(6))
        source = DocumentInput(item_id="cc:1", benchmark="triviaplus", document=doc)
        for _c, ci in chunk_inputs(source, limit=500):
            assert ci.document != doc
            assert len(ci.document) < len(doc)


class TestTheMerge:

    A = {"concepts": [{"id": "c1", "name": "sea ice", "kind": "measure"},
                      {"id": "c2", "name": "warming", "kind": "process"}],
         "links": [{"id": "l1", "members": ["c1", "c2"], "label": "reduces",
                    "polarity": "asserted", "attribution": "finding",
                    "rationale": {"basis": "stated", "passage": "p"}}]}
    B = {"concepts": [{"id": "c1", "name": "Sea Ice", "kind": "measure"},
                      {"id": "c2", "name": "albedo", "kind": "measure"}],
         "links": [{"id": "l1", "members": ["c1", "c2"], "label": "affects",
                    "polarity": "asserted", "attribution": "finding",
                    "rationale": {"basis": "stated", "passage": "q"}}]}

    def test_ids_are_renumbered_so_chunks_cannot_collide(self) -> None:
        m = merge_chunk_graphs([self.A, self.B])
        ids = [c["id"] for c in m["concepts"]]
        assert ids == sorted(set(ids), key=lambda i: int(i[1:]))
        assert len(ids) == len(set(ids))
        assert [l["id"] for l in m["links"]] == ["l1", "l2"]

    def test_concepts_fold_only_on_an_exact_case_insensitive_name_match(self) -> None:
        """'sea ice' and 'Sea Ice' are one concept; nothing fuzzier folds, because a
        fuzzy merge asserts an identity the document never stated."""
        m = merge_chunk_graphs([self.A, self.B])
        names = [c["name"] for c in m["concepts"]]
        assert len(names) == 3                      # sea ice, warming, albedo
        assert sum(1 for n in names if n.casefold() == "sea ice") == 1

    def test_a_near_but_inexact_name_is_NOT_folded(self) -> None:
        b2 = {"concepts": [{"id": "c1", "name": "sea-ice extent", "kind": "measure"}],
              "links": []}
        m = merge_chunk_graphs([self.A, b2])
        assert len([c for c in m["concepts"]]) == 3

    def test_every_link_records_the_chunk_it_came_from(self) -> None:
        """So the boundary effect stays auditable rather than invisible."""
        m = merge_chunk_graphs([self.A, self.B])
        for link in m["links"]:
            assert any(a["name"] == "from chunk" for a in link["attributes"])
        assert [a["value"] for l in m["links"] for a in l["attributes"]
                if a["name"] == "from chunk"] == ["1", "2"]

    def test_no_link_is_invented_across_chunks(self) -> None:
        """The structural cost of chunking, pinned: the merge adds nothing."""
        m = merge_chunk_graphs([self.A, self.B])
        assert len(m["links"]) == len(self.A["links"]) + len(self.B["links"])

    def test_a_link_collapsing_to_a_self_link_is_dropped(self) -> None:
        a = {"concepts": [{"id": "c1", "name": "x"}, {"id": "c2", "name": "y"}],
             "links": []}
        b = {"concepts": [{"id": "c1", "name": "X"}, {"id": "c2", "name": "Y"}],
             "links": [{"id": "l1", "members": ["c1", "c1"], "label": "self",
                        "polarity": "asserted", "attribution": "finding",
                        "rationale": {"basis": "stated", "passage": "p"}}]}
        assert merge_chunk_graphs([a, b])["links"] == []

    def test_members_come_out_in_ascending_NUMERIC_order(self) -> None:
        """The rule validate.py enforces is int(m[1:]), not a string sort: c8 < c10."""
        big = {"concepts": [{"id": f"c{n}", "name": f"n{n}"} for n in range(1, 12)],
               "links": [{"id": "l1", "members": ["c11", "c8"], "label": "x",
                          "polarity": "asserted", "attribution": "finding",
                          "rationale": {"basis": "stated", "passage": "p"}}]}
        m = merge_chunk_graphs([big])
        a, b = m["links"][0]["members"]
        assert int(a[1:]) < int(b[1:])

    def test_merging_nothing_yields_an_empty_graph_not_an_error(self) -> None:
        assert merge_chunk_graphs([]) == {"concepts": [], "links": []}
