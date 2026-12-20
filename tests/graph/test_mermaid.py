"""The Mermaid renderer.

Four things this file exists to hold:

1. **The shape vocabulary.** All seven concept kinds distinct, none of them a diamond, and
   every link a diamond — that is the whole readability argument for the diagram.
2. **Nothing is dropped.** A graph stands in place of its document, so a renderer that
   quietly lost a field would be showing a different graph from the one the judge sees.
3. **The escaping.** Arbitrary prose goes inside Mermaid labels, and this is where it breaks
   if it breaks. There is no Mermaid parser in this repo, so these tests check that the
   dangerous characters are *neutralised*; they cannot check that the result renders.
4. **Read-only, and never wired into a run.**
"""

from __future__ import annotations

import copy
import json
import re
import subprocess
import sys
from pathlib import Path

import pytest

from src.graph.mermaid import (
    DEFAULT_WRAP, KIND_SHAPES, LINK_SHAPE, MERMAID_PREFIX, UNKNOWN_KIND_SHAPE,
    _main, escape, mermaid_filename, render_graph, wrap,
)

REPO = Path(__file__).resolve().parents[2]
PROBE_STORE = REPO / "results" / "graphs" / "graphs_gr_shape_probe.jsonl"


def visible(script: str) -> str:
    """The script with Mermaid's markup undone, so a test can look for the plain text."""
    out = script.replace("<br/>", " ")
    out = re.sub(r"</?[bi]>", "", out)
    for code, char in (("#quot;", '"'), ("#40;", "("), ("#41;", ")"), ("#91;", "["),
                       ("#93;", "]"), ("#123;", "{"), ("#125;", "}"), ("&lt;", "<"),
                       ("&gt;", ">"), ("#35;", "#"), ("&amp;", "&")):
        out = out.replace(code, char)
    return re.sub(r"\s+", " ", out)


@pytest.fixture
def maximal_graph() -> dict:
    """One concept and one link with every optional field populated."""
    return {
        "concepts": [
            {
                "id": "c1",
                "name": "coronavirus disease 2019",
                "aliases": ["COVID-19", "SARS-CoV-2 disease"],
                "kind": "condition",
                "attributes": [
                    {"name": "region", "value": "Hubei, mainland China"},
                    {"name": "time period", "value": "to Feb 8, 2020"},
                ],
                "definition": {
                    "text": "An infectious respiratory disease caused by a coronavirus.",
                    "source": "supplementary",
                },
            },
            {
                "id": "c2",
                "name": "case fatality ratio",
                "aliases": ["CFR"],
                "kind": "measure",
                "attributes": [{"name": "magnitude", "value": "1.38% (95% CrI 1.23-1.53)"}],
                "definition": {"text": "Deaths divided by confirmed cases.",
                               "source": "explained"},
            },
        ],
        "links": [
            {
                "id": "l1",
                "members": ["c1", "c2"],
                "label": "is quantified by",
                "polarity": "asserted",
                "attribution": "finding",
                "rationale": {
                    "basis": "inferred",
                    "passage": "We obtained age-stratified estimates of the case "
                               "fatality ratio.",
                    "inference": "The estimates are OF the disease, so the ratio "
                                 "quantifies it; no absolute count is given.",
                },
                "attributes": [{"name": "confidence", "value": "95% CrI 1.23-1.53"}],
            },
        ],
    }


# =================================================================================
# 1. the shape vocabulary
# =================================================================================

class TestTheShapes:

    def test_all_seven_kinds_are_present_and_distinct(self) -> None:
        from src.graph.validate import CONCEPT_KINDS

        assert set(KIND_SHAPES) == CONCEPT_KINDS
        assert len(set(KIND_SHAPES.values())) == 7, "two kinds share a shape"

    def test_no_concept_kind_uses_the_diamond(self) -> None:
        """The diamond is reserved for links; that is what makes them scannable."""
        assert LINK_SHAPE == ("{", "}")
        assert LINK_SHAPE not in KIND_SHAPES.values()
        assert UNKNOWN_KIND_SHAPE not in KIND_SHAPES.values()
        assert UNKNOWN_KIND_SHAPE != LINK_SHAPE

    @pytest.mark.parametrize("kind", sorted(KIND_SHAPES))
    def test_each_kind_renders_in_its_own_shape(self, kind: str) -> None:
        graph = {"concepts": [{"id": "c1", "name": "N", "kind": kind}], "links": []}
        open_, close = KIND_SHAPES[kind]
        script = render_graph(graph)
        assert f'c1{open_}"' in script
        assert f'"{close}' in script

    def test_a_link_renders_as_a_diamond_between_its_members(self, tiny_graph) -> None:
        script = render_graph(tiny_graph)
        assert 'l1{"' in script
        assert "c1 --- l1 --- c2" in script

    def test_an_unknown_kind_falls_back_and_is_reported(self) -> None:
        """The validator calls this an ERROR; the renderer draws it and says so."""
        graph = {"concepts": [{"id": "c1", "name": "N", "kind": "widget"}], "links": []}
        script = render_graph(graph)
        assert f'c1{UNKNOWN_KIND_SHAPE[0]}"' in script
        assert "not one of" in script


class TestStrokeWeights:
    """Strokes are about 5x the default width: thinner outlines and connectors were too fine to register."""

    def test_node_outlines_carry_the_heavy_weights(self, tiny_graph) -> None:
        from src.graph.mermaid import (
            STROKE_BASE, STROKE_FLAGGED, STROKE_MISSING, STROKE_START,
        )

        script = render_graph(tiny_graph)
        assert f"stroke-width:{STROKE_BASE}px" in script
        assert STROKE_BASE >= 10
        # the hierarchy survives the scaling: ordinary < flagged < entry point
        assert STROKE_BASE < STROKE_MISSING < STROKE_FLAGGED < STROKE_START

    def test_the_connecting_lines_are_thickened(self, tiny_graph) -> None:
        from src.graph.mermaid import EDGE_WIDTH

        script = render_graph(tiny_graph)
        assert f"linkStyle default stroke-width:{EDGE_WIDTH}px" in script

    def test_a_graph_with_no_links_emits_no_linkStyle(self) -> None:
        graph = {"concepts": [{"id": "c1", "name": "N", "kind": "entity"}], "links": []}
        assert "linkStyle" not in render_graph(graph)

    def test_inferred_edges_are_re_dashed_at_the_new_width(self, tiny_graph) -> None:
        """Mermaid's dotted pattern is a few px long, so at this stroke width it closes
        into a solid line. Without re-dashing, thickening silently deletes the
        stated-vs-inferred distinction — one of the three things the diagram encodes."""
        from src.graph.mermaid import EDGE_WIDTH, INFERRED_DASH

        tiny_graph["links"][0]["rationale"]["basis"] = "inferred"
        tiny_graph["links"][0]["rationale"]["inference"] = "combined two statements"
        script = render_graph(tiny_graph)
        assert (f"linkStyle 0,1 stroke-width:{EDGE_WIDTH}px,"
                f"stroke-dasharray:{INFERRED_DASH}") in script
        assert INFERRED_DASH > EDGE_WIDTH, "a dash shorter than the line is wide reads solid"

    def test_a_stated_only_graph_gets_no_indexed_linkStyle(self, tiny_graph) -> None:
        script = render_graph(tiny_graph)
        assert "stroke-dasharray" not in script.split("linkStyle default")[1]

    def test_edge_indices_count_EDGES_not_statements(self) -> None:
        """`A --- B --- C` is one line and two edges. `linkStyle` counts edges, so an
        off-by-one here styles the wrong lines — and still renders, so nothing complains.
        """
        concepts = [{"id": f"c{i}", "name": f"n{i}", "kind": "entity"}
                    for i in range(1, 5)]
        links = [
            {"id": "l1", "members": ["c1", "c2"], "label": "a", "polarity": "asserted",
             "attribution": "finding",
             "rationale": {"basis": "stated", "passage": "p"}},          # edges 0,1
            {"id": "l2", "members": ["c2", "c3"], "label": "b", "polarity": "asserted",
             "attribution": "finding",
             "rationale": {"basis": "inferred", "passage": "p",
                           "inference": "i"}},                            # edges 2,3
            {"id": "l3", "members": ["c3", "c4"], "label": "c", "polarity": "asserted",
             "attribution": "finding",
             "rationale": {"basis": "stated", "passage": "p"}},          # edges 4,5
            {"id": "l4", "members": ["c1", "c4"], "label": "d", "polarity": "asserted",
             "attribution": "finding",
             "rationale": {"basis": "inferred", "passage": "p",
                           "inference": "i"}},                            # edges 6,7
        ]
        script = render_graph({"concepts": concepts, "links": links})
        indexed = next(l for l in script.splitlines()
                       if l.strip().startswith("linkStyle ")
                       and not l.strip().startswith("linkStyle default"))
        assert indexed.split()[1] == "2,3,6,7"

    def test_the_indices_match_the_real_probe_graph(self, tiny_graph) -> None:
        """Nine links, three of them inferred (l6, l8, l9) -> edges 10,11,14,15,16,17."""
        if not PROBE_STORE.exists():
            pytest.skip("probe store is gitignored")
        from src.graph.store import GraphStore

        record = next(r for r in GraphStore(PROBE_STORE).load().records()
                      if "claim0742" in r.example_item_id)
        expected = [i for n, l in enumerate(record.graph["links"])
                    for i in (2 * n, 2 * n + 1)
                    if l["rationale"]["basis"] == "inferred"]
        script = render_graph(record.graph)
        indexed = next(l for l in script.splitlines()
                       if l.strip().startswith("linkStyle ")
                       and not l.strip().startswith("linkStyle default"))
        assert indexed.split()[1] == ",".join(str(i) for i in expected)


class TestTheDiagramCarriesNoLegend:
    """The diagram has no legend. Four subgraph boxes inside one picture read as
    several competing legends, and the standalone HTML card explains the same vocabulary
    better. The key now lives in exactly one place, so it cannot be inconsistent with
    itself."""

    def test_the_renderer_has_no_legend_switches_left(self) -> None:
        import inspect

        from src.graph import mermaid

        assert "legend" not in inspect.signature(mermaid.render_graph).parameters
        assert not hasattr(mermaid, "_legend")

# =================================================================================
# 2. nothing is dropped
# =================================================================================

class TestTheEntryPoint:
    """Where to start reading. Not a direction: see `START_BADGE`."""

    def test_the_first_stored_concept_is_badged_and_styled(self, tiny_graph) -> None:
        from src.graph.mermaid import START_BADGE

        script = render_graph(tiny_graph)
        assert "class c1 start" in script
        assert "classDef start" in script
        first_line = next(l for l in script.splitlines() if l.strip().startswith("c1["))
        assert START_BADGE in first_line

    def test_the_badge_follows_STORED_order_not_id_order(self) -> None:
        """It marks what the extractor emitted first, which is the claim being made."""
        from src.graph.mermaid import START_BADGE

        graph = {"concepts": [{"id": "c7", "name": "emitted first", "kind": "entity"},
                              {"id": "c1", "name": "emitted second", "kind": "entity"}],
                 "links": []}
        script = render_graph(graph)
        assert "class c7 start" in script
        line = next(l for l in script.splitlines() if l.strip().startswith("c7["))
        assert START_BADGE in line

    def test_the_start_class_is_applied_after_concept_so_it_wins(self,
                                                                 tiny_graph) -> None:
        script = render_graph(tiny_graph)
        assert script.index("class c1,c2 concept") < script.index("class c1 start")

    def test_a_graph_with_no_concepts_does_not_crash(self) -> None:
        script = render_graph({"concepts": [], "links": []})
        assert script.startswith("flowchart TD")
        # nothing to badge, so no `class … start` line is emitted at all
        assert not re.search(r"^\s*class \S+ start$", script, re.M)

    @pytest.mark.skipif(not PROBE_STORE.exists(), reason="probe store is gitignored")
    def test_on_the_real_probe_graphs_c1_is_the_first_concept(self) -> None:
        """The claim the legend makes, checked against the only data there is: on all
        three probe graphs the badged concept is `c1`. n=3, and nothing enforces it."""
        from src.graph.store import GraphStore

        for record in GraphStore(PROBE_STORE).load().records():
            assert record.graph["concepts"][0]["id"] == "c1"


class TestEveryFieldReachesTheDiagram:

    def test_every_value_in_a_maximal_graph_appears(self, maximal_graph) -> None:
        text = visible(render_graph(maximal_graph))
        for expected in (
            "c1", "coronavirus disease 2019", "COVID-19", "SARS-CoV-2 disease",
            "condition", "region", "Hubei, mainland China", "time period",
            "to Feb 8, 2020",
            "An infectious respiratory disease caused by a coronavirus.",
            "c2", "case fatality ratio", "CFR", "measure",
            "1.38% (95% CrI 1.23-1.53)", "Deaths divided by confirmed cases.",
            "l1", "is quantified by", "asserted", "finding", "inferred",
            "We obtained age-stratified estimates of the case fatality ratio.",
            "The estimates are OF the disease, so the ratio quantifies it; "
            "no absolute count is given.",
            "confidence", "95% CrI 1.23-1.53",
        ):
            assert expected in text, f"missing from the diagram: {expected!r}"

    def test_a_supplementary_definition_is_marked_as_outside_knowledge(
            self, maximal_graph) -> None:
        """The one place outside knowledge may enter a graph. It must not blend in."""
        text = visible(render_graph(maximal_graph))
        assert "OUTSIDE KNOWLEDGE (supplementary)" in text
        assert "defined by the document (explained)" in text

    def test_a_full_length_passage_survives_intact(self) -> None:
        """Wrapped, never truncated — the schema permits 300 chars and 400 for an
        inference, and a renderer that cut them would show a different graph."""
        passage = " ".join(f"word{i:03d}" for i in range(1, 38))[:300]
        graph = {
            "concepts": [{"id": "c1", "name": "A", "kind": "entity"},
                         {"id": "c2", "name": "B", "kind": "entity"}],
            "links": [{"id": "l1", "members": ["c1", "c2"], "label": "L",
                       "polarity": "asserted", "attribution": "finding",
                       "rationale": {"basis": "stated", "passage": passage}}],
        }
        assert passage in visible(render_graph(graph))

    def test_wrap_inserts_breaks_and_loses_nothing(self) -> None:
        raw = " ".join(["alpha"] * 40)
        out = wrap(raw, 20)
        assert "<br/>" in out
        assert out.replace("<br/>", " ") == raw

    def test_polarity_and_basis_are_visually_encoded(self) -> None:
        graph = {
            "concepts": [{"id": "c1", "name": "A", "kind": "entity"},
                         {"id": "c2", "name": "B", "kind": "entity"}],
            "links": [
                {"id": "l1", "members": ["c1", "c2"], "label": "no link found",
                 "polarity": "negated", "attribution": "finding",
                 "rationale": {"basis": "stated", "passage": "no association was found"}},
                {"id": "l2", "members": ["c1", "c2"], "label": "maybe",
                 "polarity": "ambiguous", "attribution": "speculation",
                 "rationale": {"basis": "inferred", "passage": "p", "inference": "i"}},
            ],
        }
        script = render_graph(graph)
        assert "class l1 negated" in script
        assert "class l2 ambiguous" in script
        assert "c1 --- l1 --- c2" in script            # stated -> solid
        assert "c1 -.- l2 -.- c2" in script            # inferred -> dotted


# =================================================================================
# 3. the escaping
# =================================================================================

class TestEscaping:
    """These prove the dangerous characters are neutralised. They cannot prove the
    result renders — there is no Mermaid parser in this repo."""

    @pytest.mark.parametrize("char,code", [
        ('"', "#quot;"), ("#", "#35;"), ("(", "#40;"), (")", "#41;"),
        ("[", "#91;"), ("]", "#93;"), ("{", "#123;"), ("}", "#125;"),
    ])
    def test_a_dangerous_character_becomes_an_entity(self, char: str, code: str) -> None:
        out = escape(f"a{char}b")
        assert char not in out.replace("#", "").replace(";", "") or char in "#;"
        assert code in out

    def test_html_angle_brackets_are_escaped(self) -> None:
        """Mermaid renders labels as HTML, so `p < 0.01` would swallow what follows."""
        out = escape("p < 0.01 and n > 30")
        assert "&lt;" in out and "&gt;" in out
        assert "<" not in out and ">" not in out

    def test_ampersand_is_escaped_first_so_entities_are_not_double_escaped(self) -> None:
        """Order is load-bearing: escaping `<` after `&` must not re-escape its `&`."""
        assert escape("a & b < c") == "a &amp; b &lt; c"

    def test_hash_is_escaped_before_entities_are_inserted(self) -> None:
        assert escape('#1 "x"') == "#35;1 #quot;x#quot;"

    def test_a_comment_opener_inside_text_is_neutralised(self) -> None:
        assert "%%" not in escape("100%% sure")

    def test_newlines_become_spaces_not_raw_breaks(self) -> None:
        out = escape("line one\nline two\r\nline three")
        assert "\n" not in out and "\r" not in out

    def test_a_label_full_of_syntax_still_produces_one_line_per_node(self) -> None:
        """The decisive shape test: no escaped character may terminate a node early."""
        nasty = 'He said "x" [see #3] {a} (b) 100% <tag> & more'
        graph = {"concepts": [{"id": "c1", "name": nasty, "kind": "measure"}],
                 "links": []}
        script = render_graph(graph)
        node_line = next(l for l in script.splitlines() if l.strip().startswith("c1["))
        assert node_line.strip().startswith('c1[("')
        assert node_line.rstrip().endswith('")]')
        assert nasty in visible(script)

    def test_the_probe_data_that_motivated_bracket_escaping(self) -> None:
        """`parts per million (ppm)` inside a cylinder — the real case from the probe."""
        graph = {"concepts": [{
            "id": "c1", "name": "concentration of CO2", "kind": "measure",
            "attributes": [{"name": "unit", "value": "parts per million (ppm)"}]}],
            "links": []}
        script = render_graph(graph)
        assert "#40;ppm#41;" in script
        assert "(ppm)" not in script.split("subgraph")[0]


# =================================================================================
# 4. read-only, deterministic, and never part of a run
# =================================================================================

class TestItNeverRepairsAndNeverMutates:

    def test_the_graph_is_not_mutated(self, tiny_graph) -> None:
        before = json.dumps(tiny_graph, sort_keys=True)
        render_graph(tiny_graph)
        assert json.dumps(tiny_graph, sort_keys=True) == before

    def test_non_ascending_members_are_rendered_as_stored_and_named(self,
                                                                    tiny_graph) -> None:
        """The defect the probe actually found, on 1 of 3 graphs. Reported, not sorted:
        reordering a stored graph would change its rendering and its cache fingerprint."""
        tiny_graph["links"][0]["members"] = ["c2", "c1"]
        script = render_graph(tiny_graph)
        assert "c2 --- l1 --- c1" in script
        assert "NOT in ascending numeric order" in script

    def test_a_dangling_member_gets_a_visible_placeholder(self, tiny_graph) -> None:
        """Mermaid would invent an empty node silently. An invented node is exactly the
        failure this project is organised against."""
        tiny_graph["links"][0]["members"] = ["c1", "c9"]
        script = render_graph(tiny_graph)
        assert "MISSING CONCEPT" in script
        assert "not in `concepts`" in script
        assert visible(script).count("c9") >= 1

    def test_a_self_link_is_drawn_and_named(self, tiny_graph) -> None:
        tiny_graph["links"][0]["members"] = ["c1", "c1"]
        script = render_graph(tiny_graph)
        assert "both members are" in script

    def test_duplicate_concept_ids_are_flagged_because_mermaid_merges_them(
            self, tiny_graph) -> None:
        tiny_graph["concepts"][1]["id"] = "c1"
        assert "will MERGE them" in render_graph(tiny_graph)

    def test_field_order_does_not_change_the_output(self, tiny_graph) -> None:
        scrambled = copy.deepcopy(tiny_graph)
        scrambled["concepts"] = [
            {k: c[k] for k in reversed(list(c))} for c in scrambled["concepts"]]
        assert render_graph(scrambled) == render_graph(tiny_graph)


class TestItIsNotPartOfAnyRun:

    @pytest.mark.parametrize("module", ["src/run.py", "src/generate_graphs.py",
                                        "src/report.py", "src/graph/validate.py"])
    def test_no_run_path_imports_it(self, module: str) -> None:
        """Opt-in by construction: nothing on a subscription run can reach this."""
        text = (REPO / module).read_text(encoding="utf-8")
        assert "graph.mermaid" not in text
        assert "import mermaid" not in text

    def test_it_makes_no_api_call(self) -> None:
        text = (REPO / "src" / "graph" / "mermaid.py").read_text(encoding="utf-8")
        for forbidden in ("client", "requests", "subprocess", "OpenRouter", "anthropic"):
            assert forbidden not in text, f"the renderer must not reach for {forbidden}"


class TestTheFileAndItsLicenceDiscipline:

    def test_the_filename_carries_the_gitignored_prefix(self) -> None:
        name = mermaid_filename("climatecheck:test:claim0742:abs0054213")
        assert name.startswith(MERMAID_PREFIX) and name.endswith(".mmd")
        assert ":" not in name

    def test_the_prefix_is_actually_gitignored(self) -> None:
        """A render reproduces the graph, which reproduces the document, so render files must stay out of git."""
        ignore = (REPO / ".gitignore").read_text(encoding="utf-8")
        assert f"**/{MERMAID_PREFIX}*.mmd" in ignore


class TestTheCLI:

    def _store(self, tmp_path: Path, graph: dict) -> Path:
        from src.graph.prompts import DocumentInput
        from src.graph.store import GraphRecord, GraphStore, source_sha256

        path = tmp_path / "graphs_t.jsonl"
        store = GraphStore(path).load()
        source = DocumentInput("cc:1", "climatecheck", "DOC")
        store.append(GraphRecord(
            source_sha256=source_sha256(source), prompt_sha256="p" * 64,
            model_key="m", sub_condition="a", tool_schema_sha="s" * 12, graph=graph,
            source_chars=3, benchmark="climatecheck", run_id="r",
            example_item_id="cc:1"))
        return path

    def test_it_writes_to_stdout_by_default(self, tmp_path: Path, tiny_graph,
                                            capsys) -> None:
        path = self._store(tmp_path, tiny_graph)
        assert _main(["--store", str(path), "--item-id", "cc:1"]) == 0
        assert "flowchart TD" in capsys.readouterr().out

    def test_it_writes_a_file_with_out(self, tmp_path: Path, tiny_graph) -> None:
        path = self._store(tmp_path, tiny_graph)
        out = tmp_path / "diagrams"
        assert _main(["--store", str(path), "--all", "--out", str(out)]) == 0
        written = list(out.glob(f"{MERMAID_PREFIX}*.mmd"))
        assert len(written) == 1
        assert "flowchart TD" in written[0].read_text(encoding="utf-8")

    def test_it_lists_the_store_when_no_item_is_named(self, tmp_path: Path, tiny_graph,
                                                      capsys) -> None:
        path = self._store(tmp_path, tiny_graph)
        assert _main(["--store", str(path)]) == 1
        assert "cc:1" in capsys.readouterr().out

    def test_an_unknown_item_id_is_refused(self, tmp_path: Path, tiny_graph,
                                           capsys) -> None:
        path = self._store(tmp_path, tiny_graph)
        assert _main(["--store", str(path), "--item-id", "nope"]) == 1
        assert "no graph for" in capsys.readouterr().out

    def test_a_misnamed_store_is_refused(self, tmp_path: Path, capsys) -> None:
        bad = tmp_path / "not_a_store.jsonl"
        bad.write_text("", encoding="utf-8")
        assert _main(["--store", str(bad), "--item-id", "x"]) == 1
        assert "gitignore" in capsys.readouterr().out

    def test_a_single_graph_file_can_be_rendered(self, tmp_path: Path, tiny_graph,
                                                 capsys) -> None:
        path = tmp_path / "g.json"
        path.write_text(json.dumps({"graph": tiny_graph}), encoding="utf-8")
        assert _main(["--graph", str(path)]) == 0
        assert "flowchart TD" in capsys.readouterr().out

    def test_all_needs_an_out_directory(self, tmp_path: Path, tiny_graph) -> None:
        path = self._store(tmp_path, tiny_graph)
        with pytest.raises(SystemExit):
            _main(["--store", str(path), "--all"])


@pytest.mark.skipif(not PROBE_STORE.exists(),
                    reason="the shape-probe store is gitignored; present only in a "
                           "working copy that ran the probe")
class TestAgainstTheRealProbeStore:

    def test_every_stored_graph_renders(self) -> None:
        from src.graph.store import GraphStore

        for record in GraphStore(PROBE_STORE).load().records():
            script = render_graph(record.graph, title=record.example_item_id)
            assert script.startswith("flowchart TD")
            assert script.count("flowchart") == 1
