"""Condition ``GD`` — the concept-lean graph shown beside the document.

Three things are pinned here, and the third is the one that matters most:

1. **The projection is exactly what it claims.** Concepts keep four fields and lose two;
   links come through byte-identical.
2. **``GD`` and ``GR`` cannot be served each other's cached verdicts.** Three independent
   separations, each sufficient alone.
3. **``GR`` is untouched.** Its renderer, its prompt hash and its ``{evidence}``
   refusal all behave exactly as before, because the whole risk of adding a second graph
   arm is that it quietly redefines the first one.
"""

from __future__ import annotations

import json

import pytest

from src.graph.prompts import (
    GraphPromptError, load_graph_doc_judge_prompts, load_graph_judge_prompts)
from src.graph.schema import (
    GRAPH_CONDITION, GRAPH_DOC_CONDITION, GRAPH_FULL_DOC_CONDITION,
    GRAPH_SLIM_CONDITION, graph_schema_sha)
from src.graph.store import (
    CONCEPT_FIELD_ORDER, LEAN_CONCEPT_FIELD_ORDER, canonical_graph,
    canonical_graph_json, graph_fingerprint)

#: A graph exercising every concept field the schema allows, so the projection is tested
#: against a concept that actually has something to lose.
GRAPH = {
    "concepts": [
        {"id": "c1", "name": "sea ice extent", "aliases": ["ice extent"],
         "kind": "measure",
         "attributes": [{"name": "time period", "value": "1979-2020"},
                        {"name": "region", "value": "Arctic"}],
         "definition": {"text": "The area of ocean covered by ice.",
                        "source": "supplementary"}},
        {"id": "c2", "name": "warming", "kind": "process"},
    ],
    "links": [
        {"id": "l1", "members": ["c1", "c2"], "label": "reduces sea ice extent",
         "polarity": "asserted", "attribution": "finding",
         "rationale": {"basis": "stated", "passage": "Warming reduced extent."},
         "attributes": [{"name": "magnitude", "value": "-13% per decade"}]},
    ],
}


# ---------------------------------------------------------------------------------
# 1. the projection
# ---------------------------------------------------------------------------------

def test_the_lean_view_drops_exactly_attributes_and_definition():
    lean = canonical_graph(GRAPH, projection="lean")
    assert [c["id"] for c in lean["concepts"]] == ["c1", "c2"]
    rich = lean["concepts"][0]
    assert set(rich) == {"id", "name", "aliases", "kind"}
    assert "attributes" not in rich and "definition" not in rich
    assert rich["name"] == "sea ice extent" and rich["aliases"] == ["ice extent"]
    # a concept that never had them is unchanged rather than padded
    assert set(lean["concepts"][1]) == {"id", "name", "kind"}


def test_the_lean_view_leaves_every_link_byte_identical():
    """The links are the whole point of the arm — they must survive intact."""
    full = canonical_graph(GRAPH, projection="full")
    lean = canonical_graph(GRAPH, projection="lean")
    assert json.dumps(lean["links"]) == json.dumps(full["links"])
    link = lean["links"][0]
    assert link["rationale"] == {"basis": "stated", "passage": "Warming reduced extent."}
    assert link["attributes"] == [{"name": "magnitude", "value": "-13% per decade"}]


def test_the_lean_concept_whitelist_is_a_subset_of_the_full_order():
    assert set(LEAN_CONCEPT_FIELD_ORDER) < set(CONCEPT_FIELD_ORDER)
    assert LEAN_CONCEPT_FIELD_ORDER == ("id", "name", "aliases", "kind")


def test_an_unknown_concept_field_is_dropped_rather_than_appended():
    """The lean renderer is a whitelist; the full one appends unlisted keys.

    If a schema addition leaked through here, the arm would stop being lean and nothing
    would fail — the exact silent-wrong-result class this project guards against.
    """
    graph = json.loads(json.dumps(GRAPH))
    graph["concepts"][0]["some_future_content_field"] = "x" * 50
    lean = canonical_graph(graph, projection="lean")
    assert "some_future_content_field" not in lean["concepts"][0]
    full = canonical_graph(graph, projection="full")
    assert "some_future_content_field" in full["concepts"][0]


def test_the_lean_view_is_strictly_smaller():
    assert len(canonical_graph_json(GRAPH, projection="lean")) < \
        len(canonical_graph_json(GRAPH, projection="full"))


# ---------------------------------------------------------------------------------
# 2. the two arms cannot collide in the cache
# ---------------------------------------------------------------------------------

def test_the_two_conditions_are_distinct_codes():
    assert GRAPH_DOC_CONDITION == "GD" and GRAPH_CONDITION == "GR"


def test_the_lean_and_full_renderings_fingerprint_differently():
    """Separation 1 of 3: the ``#gr:`` component digests the rendered block."""
    assert graph_fingerprint(canonical_graph_json(GRAPH, projection="lean")) != \
        graph_fingerprint(canonical_graph_json(GRAPH, projection="full"))


def test_the_two_arms_have_different_prompt_hashes():
    """Separation 2 of 3."""
    assert load_graph_doc_judge_prompts().prompt_sha256 != \
        load_graph_judge_prompts().prompt_sha256


def test_both_arms_send_the_same_extraction_schema():
    """Separation is in the judge, never the extractor: one store serves both arms.

    If ``graph_schema_sha`` moved, every stored graph would be re-addressed and the whole
    point — that ``GD`` re-extracts nothing — would be lost.
    """
    assert graph_schema_sha() == "c9882f7f175a"


# ---------------------------------------------------------------------------------
# 3. the prompt guards, in both directions
# ---------------------------------------------------------------------------------

def test_the_gd_template_requires_evidence_and_gr_refuses_it(tmp_path):
    """Opposite assertions, both at load. Either one failing silently merges the arms."""
    gd = load_graph_doc_judge_prompts()
    assert "{evidence}" in gd.user_template and "{graph}" in gd.user_template
    gr = load_graph_judge_prompts()
    assert "{evidence}" not in gr.user_template

    # GD's loader refuses a template that lost the document — that is GR under a new name
    (tmp_path / "condition_gd_system.txt").write_text("sys", encoding="utf-8")
    (tmp_path / "condition_gd_user.txt").write_text(
        "SOURCE_GRAPH:\n{graph}\n\nQUERY:\n{query}\n\nCANDIDATE:\n{candidate}\n",
        encoding="utf-8")
    with pytest.raises(GraphPromptError, match="condition GR under another name"):
        load_graph_doc_judge_prompts(prompt_dir=tmp_path)

    # GR's loader still refuses a template that gained it
    (tmp_path / "condition_gr_system.txt").write_text("sys", encoding="utf-8")
    (tmp_path / "condition_gr_user.txt").write_text(
        "SOURCE:\n{evidence}\n\nSOURCE_GRAPH:\n{graph}\n\nQUERY:\n{query}\n\n"
        "CANDIDATE:\n{candidate}\n", encoding="utf-8")
    with pytest.raises(GraphPromptError, match="INSTEAD OF"):
        load_graph_judge_prompts(prompt_dir=tmp_path)


def test_the_gd_render_drops_the_query_block_when_there_is_no_query():
    """The QUERY-omission rule, unchanged: a ClimateCheck item emits no empty QUERY."""
    prompts = load_graph_doc_judge_prompts()
    user = prompts.render(graph="GGG", evidence="EEE", candidate="CCC",
                          query=None)[1]["content"]
    assert "QUERY" not in user
    assert "GGG" in user and "EEE" in user and "CCC" in user
    with_q = prompts.render(graph="GGG", evidence="EEE", candidate="CCC",
                            query="QQQ")[1]["content"]
    assert "QUERY" in with_q and "QQQ" in with_q


def test_the_gr_render_signature_still_has_no_evidence_parameter():
    """The property condition GR is defined by. Adding an optional ``evidence``
    argument to that class — instead of giving GD its own — would have deleted it."""
    import inspect
    params = inspect.signature(load_graph_judge_prompts().render).parameters
    assert "evidence" not in params
    assert "evidence" in inspect.signature(
        load_graph_doc_judge_prompts().render).parameters


# ---------------------------------------------------------------------------------
# 4. inertness — GR renders exactly as it always did
# ---------------------------------------------------------------------------------

def test_the_default_rendering_is_unchanged():
    """``lean`` defaults to False everywhere, so every pre-existing call is byte-identical."""
    assert canonical_graph_json(GRAPH) == canonical_graph_json(GRAPH, projection="full")
    full = canonical_graph(GRAPH)
    assert set(full["concepts"][0]) == {
        "id", "name", "aliases", "kind", "attributes", "definition"}


def test_the_conditions_are_registered_everywhere_a_run_is_validated():
    from src.manifest import _VALID_CONDITIONS
    from src.paths import DETECTOR_BY_CONDITION
    from src.run import (GRAPH_CONDITIONS, GRAPH_CONDITIONS_WITH_DOCUMENT,
                         GRAPH_PROJECTION_BY_CONDITION)
    for cond, folder in ((GRAPH_CONDITION, "llm_with_graph"),
                         (GRAPH_DOC_CONDITION, "llm_with_graph_doc"),
                         (GRAPH_SLIM_CONDITION, "llm_with_graph_slim"),
                         (GRAPH_FULL_DOC_CONDITION, "llm_with_graph_full_doc")):
        assert cond in _VALID_CONDITIONS
        assert DETECTOR_BY_CONDITION[cond] == folder
    assert GRAPH_CONDITIONS == {GRAPH_CONDITION, GRAPH_DOC_CONDITION,
                                GRAPH_SLIM_CONDITION, GRAPH_FULL_DOC_CONDITION}
    assert GRAPH_PROJECTION_BY_CONDITION == {
        GRAPH_CONDITION: "full", GRAPH_DOC_CONDITION: "lean",
        GRAPH_SLIM_CONDITION: "slim", GRAPH_FULL_DOC_CONDITION: "full"}
    # GR is defined by not being shown the document. It is the only graph condition
    # that is not, which is what makes GF-vs-GR isolate the document.
    assert GRAPH_CONDITION not in GRAPH_CONDITIONS_WITH_DOCUMENT
    assert GRAPH_CONDITIONS_WITH_DOCUMENT == {
        GRAPH_DOC_CONDITION, GRAPH_SLIM_CONDITION, GRAPH_FULL_DOC_CONDITION}


# ---------------------------------------------------------------------------------
# 5. condition GS - the slim projection
# ---------------------------------------------------------------------------------

def test_the_slim_view_keeps_only_assumption_attributes_on_concepts():
    graph = json.loads(json.dumps(GRAPH))
    graph["concepts"][0]["attributes"] = [
        {"name": "region", "value": "Arctic"},
        {"name": "role", "value": "assumption"},
    ]
    slim = canonical_graph(graph, projection="slim")
    assert slim["concepts"][0]["attributes"] == [{"name": "role",
                                                  "value": "assumption"}]
    assert "definition" not in slim["concepts"][0]


def test_a_concept_with_no_assumption_attribute_carries_no_attributes_key():
    """An empty list is dropped, not rendered: `"attributes": []` on every concept
    would cost more than the handful of real ones save."""
    slim = canonical_graph(GRAPH, projection="slim")
    assert "attributes" not in slim["concepts"][0]
    assert set(slim["concepts"][0]) == {"id", "name", "aliases", "kind"}


def test_the_slim_view_drops_link_rationale_and_link_attributes():
    slim = canonical_graph(GRAPH, projection="slim")
    link = slim["links"][0]
    assert set(link) == {"id", "members", "label", "polarity", "attribution"}
    assert "rationale" not in link and "attributes" not in link
    # ...while lean keeps them whole, which is the difference between the two arms
    assert "rationale" in canonical_graph(GRAPH, projection="lean")["links"][0]


def test_composition_and_position_are_not_assumptions():
    """A first matcher used the substring `posit`, which matches inside `composition`
    and `position`, and kept 15 attributes on the real set instead of 6."""
    from src.graph.store import is_assumption_attribute
    assert not is_assumption_attribute({"name": "composition", "value": "28 judges"})
    assert not is_assumption_attribute({"name": "role", "value": "position held"})
    assert is_assumption_attribute({"name": "role", "value": "assumption"})
    assert is_assumption_attribute({"name": "status", "value": "assumed constant"})


def test_an_unknown_link_field_is_dropped_by_the_slim_view():
    graph = json.loads(json.dumps(GRAPH))
    graph["links"][0]["some_future_field"] = "x" * 50
    assert "some_future_field" not in canonical_graph(graph, projection="slim")["links"][0]
    assert "some_future_field" in canonical_graph(graph, projection="lean")["links"][0]


def test_slim_is_strictly_smaller_than_lean_which_is_smaller_than_full():
    sizes = [len(canonical_graph_json(GRAPH, projection=p))
             for p in ("slim", "lean", "full")]
    assert sizes[0] < sizes[1] < sizes[2]


def test_all_three_projections_fingerprint_differently():
    """Separation 3 of 3, across three arms rather than two."""
    prints = {p: graph_fingerprint(canonical_graph_json(GRAPH, projection=p))
              for p in ("full", "lean", "slim")}
    assert len(set(prints.values())) == 3


def test_the_three_judge_prompt_sets_have_distinct_hashes():
    from src.graph.prompts import load_graph_slim_judge_prompts
    hashes = {load_graph_judge_prompts().prompt_sha256,
              load_graph_doc_judge_prompts().prompt_sha256,
              load_graph_slim_judge_prompts().prompt_sha256}
    assert len(hashes) == 3


def test_the_slim_template_also_requires_the_document(tmp_path):
    from src.graph.prompts import load_graph_slim_judge_prompts
    assert "{evidence}" in load_graph_slim_judge_prompts().user_template
    (tmp_path / "condition_gs_system.txt").write_text("sys", encoding="utf-8")
    (tmp_path / "condition_gs_user.txt").write_text(
        "SOURCE_GRAPH:\n{graph}\n\nQUERY:\n{query}\n\nCANDIDATE:\n{candidate}\n",
        encoding="utf-8")
    with pytest.raises(GraphPromptError, match="condition GR under"):
        load_graph_slim_judge_prompts(prompt_dir=tmp_path)


def test_an_unknown_projection_is_refused():
    with pytest.raises(ValueError, match="unknown graph projection"):
        canonical_graph(GRAPH, projection="tiny")


# ---------------------------------------------------------------------------------
# 6. condition GF - the full graph beside the document
# ---------------------------------------------------------------------------------

def test_gf_renders_the_same_graph_as_gr():
    """The point of the arm: identical rendering, so the document is the only variable.

    Consequently GF and GR share a `#gr:` fingerprint, and the cache separation rests
    on the condition code and the prompt hash alone — see the next test.
    """
    from src.run import GRAPH_PROJECTION_BY_CONDITION as P
    assert P[GRAPH_FULL_DOC_CONDITION] == P[GRAPH_CONDITION] == "full"


def test_gf_and_gr_are_still_separated_in_the_cache_key():
    """Two of the three separations, and two is enough — but check, do not assume.

    The `#gr:` fingerprint cannot separate them (same rendering), so if the condition
    code or the prompt hash ever coincided, a GF request would be served GR's verdict.
    """
    from src.graph.prompts import (
        load_graph_full_doc_judge_prompts, load_graph_judge_prompts)
    assert GRAPH_FULL_DOC_CONDITION != GRAPH_CONDITION
    assert (load_graph_full_doc_judge_prompts().prompt_sha256
            != load_graph_judge_prompts().prompt_sha256)


def test_gf_is_shown_the_document_and_gr_is_not():
    from src.run import GRAPH_CONDITIONS_WITH_DOCUMENT as WITH_DOC
    assert GRAPH_FULL_DOC_CONDITION in WITH_DOC
    assert GRAPH_CONDITION not in WITH_DOC


def test_all_four_judge_prompt_sets_have_distinct_hashes():
    from src.graph.prompts import (
        load_graph_doc_judge_prompts, load_graph_full_doc_judge_prompts,
        load_graph_judge_prompts, load_graph_slim_judge_prompts)
    hashes = {load_graph_judge_prompts().prompt_sha256,
              load_graph_doc_judge_prompts().prompt_sha256,
              load_graph_slim_judge_prompts().prompt_sha256,
              load_graph_full_doc_judge_prompts().prompt_sha256}
    assert len(hashes) == 4


def test_the_gf_prompt_is_gd_plus_exactly_two_declared_edits():
    """GF's system prompt is derived from GD's so the two arms cannot drift apart on
    anything except the graph fields they describe. If someone hand-edits one, this
    catches it."""
    from src.graph.prompts import PROMPT_DIR
    gd = (PROMPT_DIR / "condition_gd_system.txt").read_text(encoding="utf-8")
    gf = (PROMPT_DIR / "condition_gf_system.txt").read_text(encoding="utf-8")
    # everything before the graph-reading section is byte-identical
    head = "Reading the SOURCE_GRAPH:"
    assert gd.split(head)[0] == gf.split(head)[0]
    # GF describes the fields GD drops; GD says the concepts carry identity only
    assert "carry identity ONLY" in gd and "carry identity ONLY" not in gf
    assert "definition.source" in gf and "definition.source" not in gd
    assert "COMPLETE graph" in gf
    # both keep the shared guarantees
    for shared in ("Where the graph and the SOURCE appear to disagree, the SOURCE wins.",
                   "its incompleteness means nothing"):
        assert shared in gd and shared in gf


def test_gf_is_registered_everywhere_a_run_is_validated():
    from src.manifest import _VALID_CONDITIONS
    from src.paths import DETECTOR_BY_CONDITION
    assert GRAPH_FULL_DOC_CONDITION in _VALID_CONDITIONS
    assert DETECTOR_BY_CONDITION[GRAPH_FULL_DOC_CONDITION] == "llm_with_graph_full_doc"
