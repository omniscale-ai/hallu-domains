"""The code and the design must not be able to drift.

The graph extraction schema and prompt are design decisions and are frozen. What the
pipeline sends is a transcription of them, and a transcription with nothing checking it
is a copy that will quietly diverge. These tests pin the fingerprints and the properties
of what the code sends.

A failure here is not a test to fix. Either the port drifted — repair the port — or
someone edited the frozen design, which is a spec change and needs sign-off, not a green
test.
"""

from __future__ import annotations

from pathlib import Path

import pytest

from src.graph.prompts import (
    DOCUMENT_SLOT, EXTRACT_SYSTEM_FILE, EXTRACT_USER_FILE, JUDGE_SYSTEM_FILE,
    JUDGE_USER_FILE, PROMPT_DIR, load_graph_extract_prompts, load_graph_judge_prompts,
)
from src.graph.schema import (
    GRAPH_CONDITION, GRAPH_PARAMETERS, GRAPH_RESULT_KEY, GRAPH_TOOL, GRAPH_TOOL_NAME,
    graph_schema_sha,
)
from src.graph import validate as V


# =================================================================================
# the schema
# =================================================================================

class TestTheSchemaIsTheDocumentedOne:

    def test_its_fingerprint_is_the_one_every_graph_run_recorded(self) -> None:
        """The schema's fingerprint, pinned here so a copy of the repository without the design documents still
        checks it."""
        assert graph_schema_sha() == "c9882f7f175a"

    def test_the_graph_schema_has_exactly_one_top_level_property(self) -> None:
        """Exactly one top-level property, kept on purpose.

        Nine flat properties made the CLI emit its own ``$PARAMETER_NAME`` placeholder on
        24 of 32 looped calls, and **two** top-level properties still looped 5 of 5. The
        ``graph`` wrapper holds nothing else and looks like dead weight; deleting it
        reproduces the shape that failed.
        """
        assert list(GRAPH_PARAMETERS["properties"]) == [GRAPH_RESULT_KEY]
        assert GRAPH_PARAMETERS["required"] == [GRAPH_RESULT_KEY]
        assert GRAPH_PARAMETERS["properties"][GRAPH_RESULT_KEY]["type"] == "object"

    def test_the_wrapper_is_a_wrapper_and_holds_both_arrays(self) -> None:
        inner = GRAPH_PARAMETERS["properties"][GRAPH_RESULT_KEY]
        assert sorted(inner["properties"]) == ["concepts", "links"]
        assert sorted(inner["required"]) == ["concepts", "links"]

    def test_concepts_and_links_carry_no_maxItems(self) -> None:
        """The ``maxItems`` caps (40 / 60) were removed, so graph size is measured, not capped.

        Re-imposing one means editing the schema and the documentation's example checker in
        the same edit; this asserts the current, deliberate state.
        """
        inner = GRAPH_PARAMETERS["properties"][GRAPH_RESULT_KEY]["properties"]
        assert "maxItems" not in inner["concepts"]
        assert "maxItems" not in inner["links"]

    def test_the_tool_wraps_the_schema_without_altering_it(self) -> None:
        assert GRAPH_TOOL["function"]["name"] == GRAPH_TOOL_NAME
        assert GRAPH_TOOL["function"]["parameters"] is GRAPH_PARAMETERS
        assert len(graph_schema_sha()) == 12

    def test_the_condition_letter_is_two_letters_and_new(self) -> None:
        from src.briefs import BRIEF_CONDITION
        from src.critic import CRITIC_CONDITION
        from src.prompting import REFCHECKER_CONDITION
        from src.rationale import RATIONALE_CONDITION

        assert GRAPH_CONDITION == "GR"
        assert GRAPH_CONDITION not in {
            "A", "B", BRIEF_CONDITION, CRITIC_CONDITION, RATIONALE_CONDITION,
            REFCHECKER_CONDITION}


class TestTheValidatorsVocabularyMatchesTheSchema:
    """``src/graph/validate.py`` restates the enums and caps deliberately — a stored
    graph may predate a schema change, and the question it answers needs a fixed
    statement of the rules. This asserts the duplication agrees today, so it can never
    drift silently."""

    @staticmethod
    def _inner() -> dict:
        return GRAPH_PARAMETERS["properties"][GRAPH_RESULT_KEY]["properties"]

    def test_concept_enums(self) -> None:
        c = self._inner()["concepts"]["items"]["properties"]
        assert set(c["kind"]["enum"]) == V.CONCEPT_KINDS
        assert set(c["definition"]["properties"]["source"]["enum"]) == \
            V.DEFINITION_SOURCES

    def test_link_enums(self) -> None:
        l = self._inner()["links"]["items"]["properties"]
        assert set(l["polarity"]["enum"]) == V.POLARITIES
        assert set(l["attribution"]["enum"]) == V.ATTRIBUTIONS
        assert set(l["rationale"]["properties"]["basis"]["enum"]) == V.BASES

    def test_caps(self) -> None:
        c = self._inner()["concepts"]["items"]["properties"]
        l = self._inner()["links"]["items"]["properties"]
        assert c["name"]["maxLength"] == V.MAX["concept_name"]
        assert c["aliases"]["maxItems"] == V.MAX["aliases_items"]
        assert c["aliases"]["items"]["maxLength"] == V.MAX["alias"]
        assert c["attributes"]["maxItems"] == V.MAX["concept_attributes"]
        assert c["attributes"]["items"]["properties"]["name"]["maxLength"] == \
            V.MAX["attr_name"]
        assert c["attributes"]["items"]["properties"]["value"]["maxLength"] == \
            V.MAX["attr_value"]
        assert c["definition"]["properties"]["text"]["maxLength"] == \
            V.MAX["definition_text"]
        assert l["label"]["maxLength"] == V.MAX["link_label"]
        assert l["attributes"]["maxItems"] == V.MAX["link_attributes"]
        assert l["rationale"]["properties"]["passage"]["maxLength"] == V.MAX["passage"]
        assert l["rationale"]["properties"]["inference"]["maxLength"] == \
            V.MAX["inference"]

    def test_the_relational_kinds_are_a_subset_of_the_kind_enum(self) -> None:
        assert V.RELATIONAL_KINDS < V.CONCEPT_KINDS


# =================================================================================
# the extraction prompt
# =================================================================================

class TestTheExtractionPromptIsTheDocumentedOne:

    def test_the_prompt_fingerprints_are_the_ones_every_graph_run_recorded(self) -> None:
        """Both prompt sets' fingerprints, pinned here so a copy of the repository without the design documents
        still checks them."""
        assert load_graph_extract_prompts().prompt_sha256 == (
            "63e6bc651fd02cec8a56a63a2ff9555987e0d24bc8dd2692224b65dc05580a59")
        assert load_graph_judge_prompts().prompt_sha256 == (
            "380a28ad890ad858557897c965d5a82df05cba7eda472b6331708a0dc19b3071")

    def test_the_split_point_is_the_first_heading(self) -> None:
        prompts = load_graph_extract_prompts()
        assert prompts.user_template.startswith("# What you are producing, and why")
        assert prompts.system.startswith(
            "You are building a structured representation of a single document.")

    def test_the_document_slot_survives_and_is_the_only_one(self) -> None:
        prompts = load_graph_extract_prompts()
        assert prompts.user_template.count(DOCUMENT_SLOT) == 1
        assert "{{GRAPH_TEMPLATE}}" not in prompts.user_template

    def test_every_enum_value_appears_in_the_prompt(self) -> None:
        """The template persuades where the schema enforces; if they disagree the model
        is being misled. The doc states this as a requirement of the template."""
        text = load_graph_extract_prompts().user_template
        for value in (V.CONCEPT_KINDS | V.POLARITIES | V.ATTRIBUTIONS | V.BASES
                      | V.DEFINITION_SOURCES):
            assert value in text, value


# =================================================================================
# the judge prompt — authored here, and derived mechanically from condition A
# =================================================================================

class TestTheJudgePromptIsConditionAPlusTheDeclaredEdits:
    """A design decision, recorded as a checked property.

    The graph design specifies the extraction side and says nothing about the judge's
    prompt, so it was authored — following what conditions AR, AC and BR all do: condition
    A's system prompt byte-for-byte, plus an appended guidance block. The one departure is
    forced by the design: the ``SOURCE`` line in the "You will receive" block has to say
    the source arrives as a graph.

    **All three verdict definitions survive byte-for-byte**, which is what makes a
    GR-vs-A difference attributable to the representation rather than to a reworded task.
    """

    OLD_RECEIVE = (
        "  SOURCE    — a document.\n"
        "  QUERY     — the question the candidate responded to. May be absent.\n"
        "  CANDIDATE — the statement you must judge.\n"
    )

    @staticmethod
    def _a_system() -> str:
        return (PROMPT_DIR / "condition_a_system.txt").read_text(encoding="utf-8")

    def test_the_system_prompt_is_a_plus_one_replaced_block_and_an_appendix(self) -> None:
        gr = load_graph_judge_prompts().system
        a = self._a_system()
        assert self.OLD_RECEIVE in a
        head, _, tail = a.partition(self.OLD_RECEIVE)
        assert gr.startswith(head), "condition A's opening was edited"
        assert tail in gr, "condition A's body after the receive block was edited"
        # everything after A's text is the appended guidance and nothing else
        appended = gr[gr.index(tail) + len(tail):]
        assert appended.lstrip().startswith("Reading the SOURCE_GRAPH:")

    def test_the_three_verdict_definitions_survive_byte_for_byte(self) -> None:
        gr = load_graph_judge_prompts().system
        a = self._a_system()
        start = a.index("Choose exactly one of three verdicts:")
        end = a.index("Guidance:")
        assert a[start:end] in gr

    def test_the_guidance_block_survives_byte_for_byte(self) -> None:
        gr = load_graph_judge_prompts().system
        a = self._a_system()
        assert a[a.index("Guidance:"):] in gr

    def test_the_user_template_is_a_with_source_replaced_by_the_graph(self) -> None:
        a_user = (PROMPT_DIR / "condition_a_user.txt").read_text(encoding="utf-8")
        gr_user = load_graph_judge_prompts().user_template
        assert a_user.replace("SOURCE:\n{evidence}\n",
                              "SOURCE_GRAPH:\n{graph}\n") == gr_user

    def test_the_judge_template_carries_no_evidence_placeholder(self) -> None:
        """The graph replaces the document. This is the property, not a preference."""
        assert "{evidence}" not in load_graph_judge_prompts().user_template

    def test_the_query_block_is_dropped_when_there_is_no_query(self) -> None:
        """The QUERY-omission rule, unchanged: omit the block rather than emit an empty one."""
        rendered = load_graph_judge_prompts().render(
            graph="G", candidate="C", query=None)[1]["content"]
        assert "QUERY" not in rendered
        assert rendered.rstrip("\n").endswith("C")

    def test_braces_in_the_graph_are_inert(self) -> None:
        """A graph is JSON and dense with ``{``/``}``. ``str.format`` never re-scans the
        values it substitutes, so a graph containing ``{candidate}`` cannot be
        substituted into — the same one-pass guarantee ``build_user_message`` relies on.
        """
        graph = '{"concepts": [{"id": "c1", "name": "{candidate} {evidence}"}]}'
        rendered = load_graph_judge_prompts().render(
            graph=graph, candidate="THE-CANDIDATE", query=None)[1]["content"]
        assert graph in rendered
        assert rendered.count("THE-CANDIDATE") == 1


class TestPromptFilesAreFilesAndAreHashed:

    @pytest.mark.parametrize("name", [EXTRACT_SYSTEM_FILE, EXTRACT_USER_FILE,
                                      JUDGE_SYSTEM_FILE, JUDGE_USER_FILE])
    def test_the_file_exists(self, name: str) -> None:
        assert (PROMPT_DIR / name).exists()

    def test_editing_either_file_changes_the_hash(self, tmp_path: Path) -> None:
        """``prompt_sha256`` covers both files, so a revision invalidates the cache."""
        base = load_graph_extract_prompts()
        for name in (EXTRACT_SYSTEM_FILE, EXTRACT_USER_FILE):
            for other in (EXTRACT_SYSTEM_FILE, EXTRACT_USER_FILE):
                (tmp_path / other).write_text(
                    (PROMPT_DIR / other).read_text(encoding="utf-8")
                    + ("\nedited\n" if other == name else ""), encoding="utf-8")
            assert load_graph_extract_prompts(
                prompt_dir=tmp_path).prompt_sha256 != base.prompt_sha256

    def test_the_two_sets_hash_differently(self) -> None:
        assert load_graph_extract_prompts().prompt_sha256 != \
            load_graph_judge_prompts().prompt_sha256
