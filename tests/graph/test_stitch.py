"""The stitch pass: the index, the tool shape, and what `apply_stitch` refuses.

Chunked extraction cannot produce a link between concepts from different chunks, so a
chunked graph is missing every long-range relationship the document draws. The stitch pass
supplies them. These tests pin the three things that keep it honest:

1. the concept index is a pure projection — no model, nothing invented, and it carries
   epistemic status (`attributes` verbatim, `definition.source`) as well as identity;
2. the tool keeps the single top-level property the CLI route needs and reuses the extraction link schema
   rather than restating it;
3. `apply_stitch` refuses a link that does not actually cross a chunk boundary, names an
   unknown concept, or is a self-link — and reports the refusal rather than dropping it.
"""

from __future__ import annotations

import pytest

from src.graph.stitch import (
    CROSS_CHUNK_ATTR, STITCH_RESULT_KEY, STITCH_TOOL, apply_stitch, concept_index,
    render_index, stitch_schema_sha,
)


def _c(cid, name, chunk, **kw):
    row = {"id": cid, "name": name, "kind": kw.pop("kind", "entity"),
           "attributes": [{"name": "from chunk", "value": str(chunk)}]}
    row["attributes"] += kw.pop("attributes", [])
    row.update(kw)
    return row


def _l(lid, a, b, **kw):
    return {"id": lid, "members": [a, b], "label": kw.pop("label", "relates to"),
            "polarity": "asserted", "attribution": "finding",
            "rationale": {"basis": "stated", "passage": "p"}, **kw}


GRAPH = {
    "concepts": [
        _c("c1", "sea ice", 1, kind="measure",
           attributes=[{"name": "role", "value": "assumption"}]),
        _c("c2", "warming", 1, kind="process"),
        _c("c3", "albedo", 2, kind="measure",
           definition={"text": "reflectivity", "source": "supplementary"}),
        _c("c4", "Arctic", 3, kind="entity",
           definition={"text": "the polar north", "source": "explained"}),
    ],
    "links": [_l("l1", "c1", "c2")],
}


class TestTheIndexIsAPureProjection:

    def test_it_makes_no_call_and_invents_nothing(self) -> None:
        """Pure code over data already extracted — that is the whole mechanism."""
        idx = concept_index(GRAPH)
        assert [r["id"] for r in idx] == ["c1", "c2", "c3", "c4"]
        assert {r["name"] for r in idx} == {c["name"] for c in GRAPH["concepts"]}

    def test_the_chunk_is_lifted_out_of_attributes(self) -> None:
        idx = {r["id"]: r for r in concept_index(GRAPH)}
        assert idx["c1"]["chunk"] == "1" and idx["c4"]["chunk"] == "3"
        for row in idx.values():
            for a in row.get("attributes", []):
                assert a["name"] != "from chunk"

    def test_attributes_pass_through_VERBATIM_including_role(self) -> None:
        """No `is_assumption` boolean is derived: measured on real graphs, only 3 of 38
        `role` values say 'assumption' and the rest say the same thing in free text."""
        idx = {r["id"]: r for r in concept_index(GRAPH)}
        assert {"name": "role", "value": "assumption"} in idx["c1"]["attributes"]
        assert "is_assumption" not in idx["c1"]

    def test_definition_KEEPS_its_source(self) -> None:
        """`supplementary` means outside knowledge, which can never ground a link."""
        idx = {r["id"]: r for r in concept_index(GRAPH)}
        assert idx["c3"]["definition"]["source"] == "supplementary"
        assert idx["c4"]["definition"]["source"] == "explained"

    def test_a_concept_with_nothing_extra_carries_no_empty_fields(self) -> None:
        idx = {r["id"]: r for r in concept_index(GRAPH)}
        assert "attributes" not in idx["c2"] and "definition" not in idx["c2"]


class TestTheRenderedIndex:

    def test_it_groups_by_chunk_in_numeric_order(self) -> None:
        text = render_index(concept_index(GRAPH))
        assert text.index("CHUNK 1") < text.index("CHUNK 2") < text.index("CHUNK 3")

    def test_outside_knowledge_is_named_as_such(self) -> None:
        """The judge-side rule applies here too: a supplementary definition is the
        extractor's own knowledge and must never be a reason to draw a link."""
        text = render_index(concept_index(GRAPH))
        assert "OUTSIDE KNOWLEDGE, not the document" in text
        assert "the document's own" in text

    def test_role_attributes_are_visible(self) -> None:
        assert "role: assumption" in render_index(concept_index(GRAPH))


class TestTheToolShape:

    def test_exactly_ONE_top_level_property(self) -> None:
        """Nine top-level properties produced `$PARAMETER_NAME` on 24 of 32 looped calls,
        and two still looped 5/5. The wrapper is not dead weight."""
        props = STITCH_TOOL["function"]["parameters"]["properties"]
        assert list(props) == [STITCH_RESULT_KEY]

    def test_it_returns_LINKS_ONLY_never_concepts(self) -> None:
        """A concept introduced here is one no pass found in the document."""
        inner = STITCH_TOOL["function"]["parameters"]["properties"][STITCH_RESULT_KEY]
        assert list(inner["properties"]) == ["links"]

    def test_the_link_schema_is_the_EXTRACTION_one_not_a_copy(self) -> None:
        """Imported from GRAPH_PARAMETERS so a stitched link obeys exactly the rules an
        extracted one obeys; a second copy would be free to diverge."""
        from src.graph.schema import GRAPH_PARAMETERS

        mine = (STITCH_TOOL["function"]["parameters"]["properties"][STITCH_RESULT_KEY]
                ["properties"]["links"]["items"])
        theirs = GRAPH_PARAMETERS["properties"]["graph"]["properties"]["links"]["items"]
        assert mine == theirs

    def test_it_uses_the_same_envelope_as_GRAPH_TOOL(self) -> None:
        from src.graph.schema import GRAPH_TOOL

        assert set(STITCH_TOOL) == set(GRAPH_TOOL)
        assert set(STITCH_TOOL["function"]) == set(GRAPH_TOOL["function"])

    def test_the_schema_fingerprint_is_stable_and_short(self) -> None:
        assert stitch_schema_sha() == stitch_schema_sha()
        assert len(stitch_schema_sha()) == 12


class TestApplyStitchRefusals:
    """The three ways a stitch call quietly stops being a stitch."""

    def test_a_same_chunk_link_is_REFUSED(self) -> None:
        out, rejected = apply_stitch(GRAPH, [_l("x", "c1", "c2")])   # both chunk 1
        assert len(out["links"]) == 1                                 # unchanged
        assert len(rejected) == 1 and "must CROSS a boundary" in rejected[0]

    def test_an_unknown_concept_is_REFUSED(self) -> None:
        out, rejected = apply_stitch(GRAPH, [_l("x", "c1", "c999")])
        assert len(out["links"]) == 1
        assert "not both in the index" in rejected[0]

    def test_a_self_link_is_REFUSED(self) -> None:
        out, rejected = apply_stitch(GRAPH, [_l("x", "c1", "c1")])
        assert "self-link" in rejected[0]

    def test_refusals_are_RETURNED_not_silently_dropped(self) -> None:
        _out, rejected = apply_stitch(
            GRAPH, [_l("a", "c1", "c2"), _l("b", "c1", "c999"), _l("c", "c1", "c1")])
        assert len(rejected) == 3


class TestApplyStitchAccepts:

    def test_a_genuine_cross_chunk_link_is_added_and_TAGGED(self) -> None:
        out, rejected = apply_stitch(GRAPH, [_l("x", "c1", "c3")])   # chunk 1 -> 2
        assert rejected == []
        added = out["links"][-1]
        assert {"name": CROSS_CHUNK_ATTR, "value": "true"} in added["attributes"]

    def test_ids_are_renumbered_so_they_cannot_collide(self) -> None:
        out, _ = apply_stitch(GRAPH, [_l("l1", "c1", "c3"), _l("l1", "c2", "c4")])
        ids = [l["id"] for l in out["links"]]
        assert len(ids) == len(set(ids)) == 3

    def test_members_come_out_in_ascending_NUMERIC_order(self) -> None:
        """validate.py compares int(m[1:]), so c8 precedes c10 — not a string sort."""
        big = {"concepts": [_c(f"c{n}", f"n{n}", 1 if n < 9 else 2) for n in range(1, 12)],
               "links": []}
        out, rejected = apply_stitch(big, [_l("x", "c11", "c8")])
        assert rejected == []
        a, b = out["links"][0]["members"]
        assert int(a[1:]) < int(b[1:])

    def test_ONE_concept_may_take_MANY_cross_chunk_links(self) -> None:
        """A node can have several links to other chunks; it is not limited to one.
        Nothing in the code caps it."""
        out, rejected = apply_stitch(
            GRAPH, [_l("a", "c1", "c3"), _l("b", "c1", "c4"), _l("c", "c2", "c3")])
        assert rejected == []
        touching_c1 = [l for l in out["links"][1:] if "c1" in l["members"]]
        assert len(touching_c1) == 2

    def test_the_base_graph_is_not_mutated(self) -> None:
        before = len(GRAPH["links"])
        apply_stitch(GRAPH, [_l("x", "c1", "c3")])
        assert len(GRAPH["links"]) == before

    def test_no_concept_is_ever_added(self) -> None:
        out, _ = apply_stitch(GRAPH, [_l("x", "c1", "c3")])
        assert len(out["concepts"]) == len(GRAPH["concepts"])
