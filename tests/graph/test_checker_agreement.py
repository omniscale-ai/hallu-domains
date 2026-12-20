"""The documentation's example checker and the runtime validator must not be able to disagree.

They used to be two implementations of one rule set: the docs checker had its own
copy of every structural check, and the validator over model output was going to need the
same ones. Two copies of a rule set drift, and nothing notices, which on this project is
the exact shape of failure that produces a plausible wrong table.

**There is one implementation now.** ``src/graph/validate.py`` owns the structural core
and the documentation's checker imports it. These tests hold that arrangement in place: for
every deliberately broken graph, the core and the reporter agree: the core reports a
problem exactly when the reporter reports a finding for that same rule.

**The two are not identical by design, and the tests below say where.** The reporter
adds checks the docs checker has never had (connectivity, grounding, negation coverage,
the measurements) and it splits two of the shared rules by severity: an orphan is an ERROR
only for the four relational kinds and a WARN otherwise, and a fragment alias is a WARN.
Agreement is asserted over the shared inventory, which is what "cannot disagree" can mean
when one caller has three severities and the other has one.
"""

from __future__ import annotations

import copy

import pytest

from src.graph.validate import (
    ERROR, WARN, check_concept, check_link, check_structure, validate_graph,
)


def _core_problems(graph: dict) -> list[str]:
    """Exactly what the docs checker would report over this graph."""
    problems: list[str] = []
    for c in graph["concepts"]:
        check_concept(c, f"g {c.get('id', '?')}", problems)
    for l in graph["links"]:
        check_link(l, f"g {l.get('id', '?')}", problems)
    check_structure(graph["concepts"], graph["links"], "g", problems)
    return problems


def _reporter_findings(graph: dict) -> list:
    report = validate_graph(graph, key="g")
    return report.of(ERROR) + report.of(WARN)


#: One deliberately broken graph per shared rule, applied to the ``tiny_graph`` fixture.
BREAKAGES: dict[str, callable] = {
    "duplicate_concept_id": lambda g: g["concepts"][1].__setitem__("id", "c1"),
    "bad_concept_id": lambda g: g["concepts"][1].__setitem__("id", "x2"),
    "bad_link_id": lambda g: g["links"][0].__setitem__("id", "L1"),
    "dangling_member": lambda g: g["links"][0].__setitem__("members", ["c1", "c9"]),
    "unsorted_members": lambda g: g["links"][0].__setitem__("members", ["c2", "c1"]),
    "one_member": lambda g: g["links"][0].__setitem__("members", ["c1"]),
    "bad_kind": lambda g: g["concepts"][0].__setitem__("kind", "widget"),
    "bad_polarity": lambda g: g["links"][0].__setitem__("polarity", "perhaps"),
    "bad_attribution": lambda g: g["links"][0].__setitem__("attribution", "hunch"),
    "bad_basis": lambda g: g["links"][0]["rationale"].__setitem__("basis", "guessed"),
    "bad_definition_source": lambda g: g["concepts"][0].__setitem__(
        "definition", {"text": "t", "source": "hearsay"}),
    "long_name": lambda g: g["concepts"][0].__setitem__("name", "x" * 81),
    "long_label": lambda g: g["links"][0].__setitem__("label", "x" * 61),
    "long_passage": lambda g: g["links"][0]["rationale"].__setitem__(
        "passage", "x" * 301),
    "too_many_aliases": lambda g: g["concepts"][0].__setitem__(
        "aliases", [f"q{i}" for i in range(5)]),
    "too_many_attributes": lambda g: g["concepts"][0].__setitem__(
        "attributes", [{"name": f"n{i}", "value": "v"} for i in range(7)]),
    "inferred_without_inference": lambda g: g["links"][0]["rationale"].__setitem__(
        "basis", "inferred"),
    "stated_with_inference": lambda g: g["links"][0]["rationale"].__setitem__(
        "inference", "reasoning"),
    "missing_required": lambda g: g["links"][0].pop("attribution"),
    "undeclared_field": lambda g: g["concepts"][0].__setitem__("score", 1),
    "empty_passage": lambda g: g["links"][0]["rationale"].__setitem__("passage", ""),
    "fragment_alias": lambda g: g["concepts"][0].__setitem__("aliases", ["sea ice"]),
    "orphan_relational": lambda g: g["concepts"].append(
        {"id": "c3", "name": "lonely", "kind": "method"}),
    "orphan_entity": lambda g: g["concepts"].append(
        {"id": "c3", "name": "lonely", "kind": "entity"}),
}


class TestTheyAcceptAndRejectTheSameGraphs:

    def test_both_accept_the_clean_graph(self, tiny_graph) -> None:
        assert _core_problems(tiny_graph) == []
        assert _reporter_findings(tiny_graph) == []

    @pytest.mark.parametrize("name", sorted(BREAKAGES))
    def test_neither_accepts_what_the_other_rejects(self, tiny_graph, name) -> None:
        BREAKAGES[name](tiny_graph)
        core = _core_problems(tiny_graph)
        reporter = _reporter_findings(tiny_graph)
        assert core, f"{name}: the shared core accepted a graph it should reject"
        assert reporter, f"{name}: the reporter accepted a graph the core rejects"

    @pytest.mark.parametrize("name", sorted(
        set(BREAKAGES) - {"fragment_alias", "orphan_entity"}))
    def test_a_shared_rule_is_an_ERROR_for_the_reporter(self, tiny_graph, name) -> None:
        """Every shared rule but the two the reporter deliberately downgrades."""
        BREAKAGES[name](tiny_graph)
        assert validate_graph(tiny_graph, key="g").n_errors >= 1

    @pytest.mark.parametrize("name,severity", [("fragment_alias", WARN),
                                               ("orphan_entity", WARN),
                                               ("orphan_relational", ERROR)])
    def test_the_two_deliberate_severity_splits(self, tiny_graph, name,
                                                severity) -> None:
        """Where the two are not identical, and why.

        A fragment alias is hygiene, not a graph that cannot be trusted. An orphan is an
        omission for certain when the concept's kind is relational by definition and a
        judgement call otherwise. The docs checker has one severity and reports both as
        problems, which is right for a documentation example that a human will fix.
        """
        BREAKAGES[name](tiny_graph)
        report = validate_graph(tiny_graph, key="g")
        assert report.of(severity), f"{name} should be reported at {severity}"
        if severity is WARN:
            assert report.n_errors == 0

    def test_the_reported_message_is_the_same_string_in_both(self, tiny_graph) -> None:
        """Not merely "both complain": the same sentence, because it is one call."""
        tiny_graph["links"][0]["members"] = ["c1", "c9"]
        core = _core_problems(tiny_graph)
        reporter = [f.message for f in _reporter_findings(tiny_graph)]
        shared = [m for m in core if "references unknown concept" in m]
        assert shared and all(m in reporter for m in shared)
