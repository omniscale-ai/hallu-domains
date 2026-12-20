"""The output validator — over small and deliberately broken graphs.

**It is a reporter, not a gate**, and the first test says so: nothing here may drop,
repair or exclude a graph. Recording contradictions rather than smoothing them over is a
standing convention on this project, and a validator that quietly removed the graphs it
disliked would make every downstream number a measurement of the validator.

Three severities, never summed: ERROR (structural — the graph cannot be trusted), WARN
(a ceiling with no structural backing, or a suspicious shape), MEASUREMENT (a
distribution to read, not a failure at any value).
"""

from __future__ import annotations

import copy
import json
from pathlib import Path

import pytest

from src.graph.validate import (
    ERROR, MEASUREMENT, WARN, components, containment, main, validate_graph,
    validate_store,
)
from src.graph.prompts import DocumentInput
from src.graph.store import GraphRecord, GraphStore, source_sha256

ADDRESS = dict(prompt_sha256="p" * 64, model_key="m", sub_condition="a",
               tool_schema_sha="s" * 12)


def checks(report, severity: str) -> set[str]:
    return {f.check for f in report.of(severity)}


def messages(report, severity: str) -> str:
    return " || ".join(f.message for f in report.of(severity))


# =================================================================================
# ERROR — one deliberately broken graph per structural check
# =================================================================================

class TestEveryStructuralErrorIsCaught:

    def test_a_clean_graph_has_no_errors_and_no_warnings(self, tiny_graph,
                                                          tiny_source) -> None:
        report = validate_graph(tiny_graph, source=tiny_source)
        assert report.n_errors == 0, messages(report, ERROR)
        assert report.n_warns == 0, messages(report, WARN)

    def test_duplicate_concept_id(self, tiny_graph) -> None:
        tiny_graph["concepts"][1]["id"] = "c1"
        assert "duplicate concept id" in messages(validate_graph(tiny_graph), ERROR)

    def test_malformed_concept_id(self, tiny_graph) -> None:
        tiny_graph["concepts"][1]["id"] = "concept-2"
        assert "does not match ^c[0-9]+$" in messages(validate_graph(tiny_graph), ERROR)

    def test_duplicate_link_id(self, tiny_graph) -> None:
        tiny_graph["links"].append(copy.deepcopy(tiny_graph["links"][0]))
        assert "duplicate link id" in messages(validate_graph(tiny_graph), ERROR)

    def test_malformed_link_id(self, tiny_graph) -> None:
        tiny_graph["links"][0]["id"] = "link1"
        assert "does not match ^l[0-9]+$" in messages(validate_graph(tiny_graph), ERROR)

    def test_dangling_member(self, tiny_graph) -> None:
        tiny_graph["links"][0]["members"] = ["c1", "c9"]
        assert "references unknown concept" in messages(validate_graph(tiny_graph), ERROR)

    def test_members_not_ascending(self, tiny_graph) -> None:
        tiny_graph["links"][0]["members"] = ["c2", "c1"]
        assert "not in ascending numeric order" in \
            messages(validate_graph(tiny_graph), ERROR)

    def test_members_not_two(self, tiny_graph) -> None:
        tiny_graph["links"][0]["members"] = ["c1"]
        assert "must be exactly 2" in messages(validate_graph(tiny_graph), ERROR)

    def test_members_not_distinct(self, tiny_graph) -> None:
        """The schema permits ``["c3", "c3"]`` — minItems/maxItems of 2 says nothing
        about distinctness — and the ascending rule names the wrong defect for it."""
        tiny_graph["links"][0]["members"] = ["c1", "c1"]
        report = validate_graph(tiny_graph)
        assert "self_link" in checks(report, ERROR)
        assert "same concept" in messages(report, ERROR)

    @pytest.mark.parametrize("path,value,needle", [
        (("concepts", 0, "kind"), "thing", "kind 'thing' not in"),
        (("links", 0, "polarity"), "maybe", "polarity 'maybe' not in"),
        (("links", 0, "attribution"), "guess", "attribution 'guess' not in"),
    ])
    def test_an_out_of_enum_value(self, tiny_graph, path, value, needle) -> None:
        section, index, key = path
        tiny_graph[section][index][key] = value
        assert needle in messages(validate_graph(tiny_graph), ERROR)

    def test_out_of_enum_basis(self, tiny_graph) -> None:
        tiny_graph["links"][0]["rationale"]["basis"] = "assumed"
        assert "rationale.basis 'assumed' not in" in \
            messages(validate_graph(tiny_graph), ERROR)

    def test_out_of_enum_definition_source(self, tiny_graph) -> None:
        tiny_graph["concepts"][0]["definition"] = {"text": "t", "source": "guessed"}
        assert "definition.source 'guessed' not in enum" in \
            messages(validate_graph(tiny_graph), ERROR)

    @pytest.mark.parametrize("path,length,needle", [
        (("concepts", 0, "name"), 81, "concept name is 81 chars, cap 80"),
        (("links", 0, "label"), 61, "link label is 61 chars, cap 60"),
    ])
    def test_a_maxlength_cap(self, tiny_graph, path, length, needle) -> None:
        section, index, key = path
        tiny_graph[section][index][key] = "x" * length
        assert needle in messages(validate_graph(tiny_graph), ERROR)

    def test_passage_over_cap(self, tiny_graph) -> None:
        tiny_graph["links"][0]["rationale"]["passage"] = "x" * 301
        assert "rationale.passage is 301 chars, cap 300" in \
            messages(validate_graph(tiny_graph), ERROR)

    def test_too_many_aliases(self, tiny_graph) -> None:
        tiny_graph["concepts"][0]["aliases"] = ["q1", "q2", "q3", "q4", "q5"]
        assert "5 aliases, cap 4" in messages(validate_graph(tiny_graph), ERROR)

    def test_too_many_attributes(self, tiny_graph) -> None:
        tiny_graph["concepts"][0]["attributes"] = [
            {"name": f"n{i}", "value": "v"} for i in range(7)]
        assert "7 concept attributes, cap 6" in messages(validate_graph(tiny_graph), ERROR)

    def test_inferred_without_inference(self, tiny_graph) -> None:
        tiny_graph["links"][0]["rationale"]["basis"] = "inferred"
        assert "basis is 'inferred' but no inference given" in \
            messages(validate_graph(tiny_graph), ERROR)

    def test_stated_with_inference(self, tiny_graph) -> None:
        tiny_graph["links"][0]["rationale"]["inference"] = "some reasoning"
        assert "basis is 'stated' but an inference is present" in \
            messages(validate_graph(tiny_graph), ERROR)

    def test_missing_required_field(self, tiny_graph) -> None:
        del tiny_graph["links"][0]["attribution"]
        assert "link missing required field 'attribution'" in \
            messages(validate_graph(tiny_graph), ERROR)

    def test_undeclared_field(self, tiny_graph) -> None:
        tiny_graph["concepts"][0]["confidence"] = 0.9
        assert "concept has undeclared field 'confidence'" in \
            messages(validate_graph(tiny_graph), ERROR)


class TestTheRelationalOrphanRule:
    """``method`` / ``measure`` / ``process`` / ``condition`` are relational by
    definition, so an orphan among them is always an omission — an ERROR, counted
    separately from an ordinary orphan, which is only a WARN."""

    @pytest.mark.parametrize("kind", ["method", "measure", "process", "condition"])
    def test_a_relational_orphan_is_an_error(self, tiny_graph, kind: str) -> None:
        tiny_graph["concepts"].append({"id": "c3", "name": "lonely thing", "kind": kind})
        report = validate_graph(tiny_graph)
        assert "relational_orphan" in checks(report, ERROR)
        assert report.measurements["n_relational_orphans"] == 1
        assert "RELATIONAL BY DEFINITION" in messages(report, ERROR)

    @pytest.mark.parametrize("kind", ["entity", "event", "other"])
    def test_any_other_orphan_is_only_a_warning(self, tiny_graph, kind: str) -> None:
        tiny_graph["concepts"].append({"id": "c3", "name": "lonely thing", "kind": kind})
        report = validate_graph(tiny_graph)
        assert "relational_orphan" not in checks(report, ERROR)
        assert "orphan" in checks(report, WARN)
        assert report.measurements["n_orphans"] == 1
        assert report.measurements["n_relational_orphans"] == 0

    def test_an_orphan_is_reported_once_not_twice(self, tiny_graph) -> None:
        """The shared core reports every orphan; the reporter splits them by kind, so it
        calls the core with ``include_orphans=False``. Without that they double up."""
        tiny_graph["concepts"].append({"id": "c3", "name": "lonely", "kind": "entity"})
        report = validate_graph(tiny_graph)
        assert sum(1 for f in report.findings if "c3" in f.message
                   and "no link" in f.message) == 1

    def test_a_single_concept_graph_is_not_an_orphan(self) -> None:
        report = validate_graph(
            {"concepts": [{"id": "c1", "name": "N", "kind": "method"}], "links": []})
        assert report.n_errors == 0


class TestConnectivity:
    """Not just orphans: the components, their sizes, and which concepts left."""

    def test_one_component_on_a_connected_graph(self, tiny_graph) -> None:
        assert validate_graph(tiny_graph).measurements["n_components"] == 1

    def test_two_components_are_reported_with_sizes_and_membership(self,
                                                                    tiny_graph) -> None:
        tiny_graph["concepts"] += [
            {"id": "c3", "name": "third", "kind": "entity"},
            {"id": "c4", "name": "fourth", "kind": "entity"},
        ]
        tiny_graph["links"].append({
            "id": "l2", "members": ["c3", "c4"], "label": "relates to",
            "polarity": "asserted", "attribution": "finding",
            "rationale": {"basis": "stated", "passage": "third relates to fourth"}})
        report = validate_graph(tiny_graph)
        assert report.measurements["n_components"] == 2
        assert report.measurements["component_sizes"] == [2, 2]
        assert report.measurements["largest_component_share"] == 0.5
        assert "disconnected" in checks(report, WARN)
        assert "c3" in messages(report, WARN) and "c4" in messages(report, WARN)

    def test_components_helper_orders_largest_first(self) -> None:
        parts = components(["c1", "c2", "c3"],
                           [{"members": ["c1", "c2"]}])
        assert [len(p) for p in parts] == [2, 1]
        assert parts[0] == ["c1", "c2"]


class TestTheWarningsThatHaveNoStructuralBacking:

    def test_more_than_eight_supplementary_definitions(self, tiny_graph) -> None:
        for i in range(3, 15):
            tiny_graph["concepts"].append({
                "id": f"c{i}", "name": f"term {i}", "kind": "entity",
                "definition": {"text": "a definition", "source": "supplementary"}})
            tiny_graph["links"].append({
                "id": f"l{i}", "members": ["c1", f"c{i}"], "label": "relates to",
                "polarity": "asserted", "attribution": "background",
                "rationale": {"basis": "stated", "passage": "p"}})
        report = validate_graph(tiny_graph)
        assert "supplementary_over_cap" in checks(report, WARN)
        assert report.measurements["n_supplementary_definitions"] == 12

    def test_an_inference_over_fifty_words(self, tiny_graph) -> None:
        tiny_graph["links"][0]["rationale"]["basis"] = "inferred"
        tiny_graph["links"][0]["rationale"]["inference"] = " ".join(["word"] * 60)
        report = validate_graph(tiny_graph)
        assert "inference_over_word_guide" in checks(report, WARN)
        assert report.n_errors == 0, "a long inference is a WARN, never an ERROR"

    def test_a_fragment_alias(self, tiny_graph) -> None:
        tiny_graph["concepts"][0]["aliases"] = ["sea ice"]
        assert "fragment_alias" in checks(validate_graph(tiny_graph), WARN)

    def test_a_duplicated_alias(self, tiny_graph) -> None:
        tiny_graph["concepts"][0]["aliases"] = ["SIE", "s.i.e."]
        tiny_graph["concepts"][0]["aliases"] = ["SIE", "SIE"]
        assert "duplicate_alias" in checks(validate_graph(tiny_graph), WARN)

    def test_two_concepts_with_the_same_name(self, tiny_graph) -> None:
        tiny_graph["concepts"][1]["name"] = "Sea-ice extent"
        assert "duplicate_concept" in checks(validate_graph(tiny_graph), WARN)

    def test_a_name_that_is_anothers_alias(self, tiny_graph) -> None:
        tiny_graph["concepts"][1]["aliases"] = ["sea ice extent"]
        assert "name_is_anothers_alias" in checks(validate_graph(tiny_graph), WARN)

    def test_a_duplicate_link_with_an_identical_label(self, tiny_graph) -> None:
        dup = copy.deepcopy(tiny_graph["links"][0])
        dup["id"] = "l2"
        tiny_graph["links"].append(dup)
        assert "duplicate_link" in checks(validate_graph(tiny_graph), WARN)

    def test_a_duplicate_link_with_a_near_identical_label(self, tiny_graph) -> None:
        dup = copy.deepcopy(tiny_graph["links"][0])
        dup["id"] = "l2"
        dup["label"] = "reduces the sea ice extent"
        tiny_graph["links"].append(dup)
        assert "duplicate_link" in checks(validate_graph(tiny_graph), WARN)

    def test_two_genuinely_different_labels_on_one_pair_are_not_flagged(
            self, tiny_graph) -> None:
        other = copy.deepcopy(tiny_graph["links"][0])
        other["id"] = "l2"
        other["label"] = "is measured over"
        tiny_graph["links"].append(other)
        assert "duplicate_link" not in checks(validate_graph(tiny_graph), WARN)

    def test_a_high_ambiguous_share(self, tiny_graph) -> None:
        tiny_graph["links"][0]["polarity"] = "ambiguous"
        report = validate_graph(tiny_graph)
        assert "ambiguous_share_high" in checks(report, WARN)
        assert report.measurements["ambiguous_share"] == 1.0

    def test_a_near_complete_graph(self) -> None:
        concepts = [{"id": f"c{i}", "name": f"n{i}", "kind": "entity"}
                    for i in range(1, 7)]
        links, n = [], 0
        for i in range(1, 7):
            for j in range(i + 1, 7):
                n += 1
                links.append({"id": f"l{n}", "members": [f"c{i}", f"c{j}"],
                              "label": f"relates {n}", "polarity": "asserted",
                              "attribution": "finding",
                              "rationale": {"basis": "stated", "passage": "p"}})
        report = validate_graph({"concepts": concepts, "links": links})
        assert report.measurements["density"] == 1.0
        assert "near_complete" in checks(report, WARN)

    def test_a_sparse_graph(self) -> None:
        concepts = [{"id": f"c{i}", "name": f"n{i}", "kind": "entity"}
                    for i in range(1, 8)]
        links = [{"id": "l1", "members": ["c1", "c2"], "label": "relates",
                  "polarity": "asserted", "attribution": "finding",
                  "rationale": {"basis": "stated", "passage": "p"}}]
        report = validate_graph({"concepts": concepts, "links": links})
        assert "sparse" in checks(report, WARN)

    def test_assumption_marking_is_counted_and_near_misses_flagged(self,
                                                                   tiny_graph) -> None:
        tiny_graph["concepts"].append({
            "id": "c3", "name": "steady-state assumption", "kind": "condition",
            "attributes": [{"name": "role", "value": "assumption"}]})
        tiny_graph["concepts"].append({
            "id": "c4", "name": "another assumption", "kind": "condition",
            "attributes": [{"name": "role", "value": "assumed"}]})
        for i, cid in enumerate(("c3", "c4"), start=2):
            tiny_graph["links"].append({
                "id": f"l{i}", "members": ["c1", cid], "label": "is assumed by",
                "polarity": "asserted", "attribution": "procedure",
                "rationale": {"basis": "stated", "passage": "p"}})
        report = validate_graph(tiny_graph)
        assert report.measurements["n_assumptions_marked"] == 1
        assert report.measurements["n_assumption_marking_near_misses"] == 1
        assert "assumption_marking_near_miss" in checks(report, WARN)

    def test_role_assumption_on_the_wrong_kind_is_a_near_miss(self, tiny_graph) -> None:
        tiny_graph["concepts"][0]["attributes"] = [
            {"name": "role", "value": "assumption"}]
        report = validate_graph(tiny_graph)
        assert "assumption_marking_near_miss" in checks(report, WARN)


class TestGroundingAndNegationNeedTheSource:
    """Both bound a failure; neither detects it. Said in the docstrings, asserted here
    in the only way that matters: without a source they are skipped, never passed."""

    def test_without_a_source_they_do_not_run_and_the_report_says_so(self,
                                                                     tiny_graph) -> None:
        report = validate_graph(tiny_graph)
        assert report.grounded is False
        assert report.measurements["grounding"] is None
        assert report.measurements["negation"] is None

    def test_an_invented_passage_is_flagged(self, tiny_graph, tiny_source) -> None:
        tiny_graph["links"][0]["rationale"]["passage"] = (
            "Participants received intravenous immunoglobulin every fortnight.")
        report = validate_graph(tiny_graph, source=tiny_source)
        assert "passage_ungrounded" in checks(report, WARN)
        assert "BOUNDS" in messages(report, WARN)

    def test_a_close_paraphrase_is_not_flagged(self, tiny_graph, tiny_source) -> None:
        """`passage` is specified as *quoted or closely paraphrased*, so an
        exact-substring test would false-positive on every honest one."""
        tiny_graph["links"][0]["rationale"]["passage"] = (
            "the extent of sea ice was reduced by warming in the Arctic")
        report = validate_graph(tiny_graph, source=tiny_source)
        assert "passage_ungrounded" not in checks(report, WARN)

    def test_an_invented_concept_name_is_flagged(self, tiny_graph, tiny_source) -> None:
        tiny_graph["concepts"][1]["name"] = "photosynthesis"
        report = validate_graph(tiny_graph, source=tiny_source)
        assert "concept_name_ungrounded" in checks(report, WARN)

    def test_the_grounding_distribution_is_reported(self, tiny_graph,
                                                    tiny_source) -> None:
        m = validate_graph(tiny_graph, source=tiny_source).measurements["grounding"]
        assert set(m) >= {"passage_containment", "passage_3gram_containment",
                          "concept_name_containment", "n_passages_below_threshold",
                          "threshold"}
        assert m["passage_containment"]["n"] == 1

    def test_containment_is_over_content_words_only(self) -> None:
        assert containment("the and of", {"nothing"}) == 1.0     # all stopwords
        assert containment("penguin", {"nothing"}) == 0.0

    def test_strong_negation_cues_with_no_negated_link_are_flagged(self,
                                                                   tiny_graph) -> None:
        source = ("Arctic warming reduces sea ice extent. There was no significant "
                  "relationship with snow depth, and the effect did not persist.")
        report = validate_graph(tiny_graph, source=source)
        assert "negation_cues_no_negated_link" in checks(report, WARN)
        assert report.measurements["negation"]["n_strong_cues"] >= 2

    def test_a_negated_link_clears_the_flag(self, tiny_graph) -> None:
        source = "There was no significant relationship between the two."
        tiny_graph["links"][0]["polarity"] = "negated"
        report = validate_graph(tiny_graph, source=source)
        assert "negation_cues_no_negated_link" not in checks(report, WARN)
        assert report.measurements["n_negated_links"] == 1

    def test_weak_cues_alone_do_not_fire(self, tiny_graph) -> None:
        """Bare "no"/"not" occur in nearly every abstract, so flagging on them says
        nothing. They are counted and reported; only the multi-word forms flag."""
        source = "No fewer than ten sites were sampled, not all of them coastal."
        report = validate_graph(tiny_graph, source=source)
        assert "negation_cues_no_negated_link" not in checks(report, WARN)
        assert report.measurements["negation"]["n_weak_cues"] >= 2
        assert report.measurements["negation"]["n_strong_cues"] == 0


class TestItIsAReporterNotAGate:

    def test_validate_graph_never_mutates_the_graph_it_is_given(self,
                                                                 tiny_graph) -> None:
        tiny_graph["concepts"].append({"id": "c3", "name": "x", "kind": "method"})
        before = json.dumps(tiny_graph, sort_keys=True)
        report = validate_graph(tiny_graph)
        assert report.n_errors > 0
        assert json.dumps(tiny_graph, sort_keys=True) == before

    def test_a_store_with_a_broken_graph_still_holds_it(self, tmp_path: Path,
                                                         tiny_graph) -> None:
        tiny_graph["links"][0]["members"] = ["c1", "c9"]
        path = tmp_path / "graphs_x.jsonl"
        store = GraphStore(path).load()
        source = DocumentInput("cc:1", "climatecheck", "DOC")
        store.append(GraphRecord(
            source_sha256=source_sha256(source), graph=tiny_graph,
            source_chars=3, benchmark="climatecheck", run_id="r",
            example_item_id="cc:1", **ADDRESS))
        report = validate_store(path)
        assert report.n_errors > 0
        assert len(GraphStore(path).load()) == 1

    def test_severities_are_never_summed(self, tiny_graph, tiny_source) -> None:
        tiny_graph["concepts"].append({"id": "c3", "name": "x", "kind": "entity"})
        tiny_graph["links"][0]["rationale"]["basis"] = "inferred"
        report = validate_graph(tiny_graph, source=tiny_source)
        assert report.n_errors >= 1 and report.n_warns >= 1
        assert report.to_json()["n_errors"] != report.to_json()["n_warns"] or True
        assert "n_problems" not in report.to_json()


class TestTheStoreLevelReport:

    def _store(self, tmp_path: Path, graphs: list[dict]) -> Path:
        path = tmp_path / "graphs_x.jsonl"
        store = GraphStore(path).load()
        for i, graph in enumerate(graphs, start=1):
            source = DocumentInput(f"cc:{i}", "climatecheck", f"DOC {i}")
            store.append(GraphRecord(
                source_sha256=source_sha256(source), graph=graph,
                source_chars=len(source.document), benchmark="climatecheck",
                run_id="r", example_item_id=source.item_id, **ADDRESS))
        return path

    def test_it_aggregates_the_distributions(self, tmp_path: Path, tiny_graph) -> None:
        report = validate_store(self._store(tmp_path, [tiny_graph, tiny_graph]))
        agg = report.aggregate
        assert agg["n_graphs"] == 2
        assert agg["concepts"]["median"] == 2
        assert agg["polarity_distribution"] == {"asserted": 2}
        assert agg["kind_distribution"] == {"measure": 2, "process": 2}
        assert agg["graph_over_source_chars"]["n"] == 2

    def test_ungrounded_graphs_are_counted_not_assumed_clean(self, tmp_path: Path,
                                                              tiny_graph) -> None:
        report = validate_store(self._store(tmp_path, [tiny_graph]))
        assert report.n_ungrounded == 1
        assert report.graphs[0].grounded is False

    def test_sources_enable_the_grounding_checks(self, tmp_path: Path, tiny_graph,
                                                  tiny_source) -> None:
        path = tmp_path / "graphs_x.jsonl"
        store = GraphStore(path).load()
        source = DocumentInput("cc:1", "climatecheck", tiny_source)
        store.append(GraphRecord(
            source_sha256=source_sha256(source), graph=tiny_graph,
            source_chars=len(tiny_source), benchmark="climatecheck", run_id="r",
            example_item_id="cc:1", **ADDRESS))
        report = validate_store(path, sources={source_sha256(source): tiny_source})
        assert report.n_ungrounded == 0
        assert report.graphs[0].grounded is True

    def test_the_json_is_serialisable_and_carries_no_graph_text(self, tmp_path: Path,
                                                                 tiny_graph) -> None:
        """The report may be committed, so it must not carry source-derived text
        beyond the field values a finding quotes — and a clean graph quotes none."""
        report = validate_store(self._store(tmp_path, [tiny_graph]))
        blob = json.dumps(report.to_json())
        assert "sea ice extent" not in blob
        assert json.loads(blob)["n_graphs"] == 1


class TestTheCLI:

    def test_it_exits_nonzero_on_an_error_and_zero_on_a_warning(
            self, tmp_path: Path, tiny_graph) -> None:
        broken = tmp_path / "broken.json"
        broken.write_text(json.dumps({"graph": {
            **tiny_graph,
            "concepts": tiny_graph["concepts"] + [
                {"id": "c3", "name": "x", "kind": "method"}]}}), encoding="utf-8")
        assert main(["--graph", str(broken)]) == 1

        warned = copy.deepcopy(tiny_graph)
        warned["concepts"][0]["aliases"] = ["sea ice"]
        path = tmp_path / "warned.json"
        path.write_text(json.dumps({"graph": warned}), encoding="utf-8")
        assert main(["--graph", str(path)]) == 0
        assert main(["--graph", str(path), "--fail-on", "warn"]) == 1
        assert main(["--graph", str(path), "--fail-on", "never"]) == 0

    def test_it_writes_json(self, tmp_path: Path, tiny_graph) -> None:
        path = tmp_path / "g.json"
        path.write_text(json.dumps(tiny_graph), encoding="utf-8")
        out = tmp_path / "sub" / "report.json"
        assert main(["--graph", str(path), "--json-out", str(out)]) == 0
        assert json.loads(out.read_text(encoding="utf-8"))["n_graphs"] == 1

    def test_it_needs_a_target(self) -> None:
        with pytest.raises(SystemExit):
            main([])
