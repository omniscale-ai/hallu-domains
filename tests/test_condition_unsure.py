"""Condition ``UN`` — the fourth verdict, and the inertness of everything else.

Two halves, and the second is the larger one on purpose. That is the pattern the matched
arms and condition BR established: a new arm is only worth having if
the arms it sits beside are provably unchanged, and "provably" means a test, not a
paragraph.

**The output contract says "There is no fourth option and no 'unsure'."** That rule is suspended for this
one condition only. This file is where the scope of the suspension is nailed down: `UN` gets a fourth value; A / AR / AC / BR / GR / RC keep
exactly three, `gold_3class` keeps exactly three everywhere and always, and every one of
those is asserted below rather than asserted in prose.
"""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from src import unsure as un
from src.client import TOOL_CHOICE, VERDICT_TOOL, tool_schema_sha
from src.parse import (
    PARSE_FAILURE, SCHEMA_FAILURE, SUBMIT_VERDICT, SUBMIT_VERDICT_UNSURE, TOOL_NAME,
    UNSURE, UNSURE_TOOL_NAME, VerdictSchema, parse_response, schema_for_tool,
)
from src.prompting import PROMPT_DIR, available_conditions, load_prompt_set
from src.schema import GOLD_3CLASS
from src.score import CellResult, score_cell, select_scope

# =====================================================================================
# 0. The pins — what must not move
# =====================================================================================

#: Condition A's `prompt_sha256`, pinned literally. Its system prompt carries the
#: sentence *"Unsure" is not available*, which is the exact line an implementer is
#: tempted to edit in place when adding a fourth verdict. Editing it would silently
#: re-address every condition-A verdict in the cache — thousands of them — and change
#: what the published baseline means.
CONDITION_A_PROMPT_SHA: str = (
    "23629de41e0eb34b05618abd2b73336b80728f7fc82f6094f87b9d3e073c0fee")

#: Every pre-existing condition's `prompt_sha256`, from the files on disk
#: before condition `UN` was added. This is condition BR's own pattern, applied here.
EXISTING_PROMPT_SHAS: dict[str, str] = {
    "A": CONDITION_A_PROMPT_SHA,
    "AR": "4136a18ada0d0a43d84cf6888d2b1834df7c0bc26412d2eb61aa18e48da72c6f",
    "AC": "ea6085aace1be2f8232fa5703757eae1a26af40ed05dd4a1e9fa3af9f1870c44",
    "BR": "b32abfdabd977f62f2e5447a8459a36e623c56bc0d3d6fb74f9a30e5187bfc3f",
}

#: RefChecker's composite (`RC`) and the graph condition's two — neither is a
#: `PromptSet`, so they are pinned through their own loaders.
REFCHECKER_TRIPLET_SHA: str = (
    "0235e662363a57137be2998d982e731fe28d679d2a3a6374d15e0764351c7fe1")
GRAPH_JUDGE_SHA: str = (
    "380a28ad890ad858557897c965d5a82df05cba7eda472b6331708a0dc19b3071")
GRAPH_EXTRACT_SHA: str = (
    "63e6bc651fd02cec8a56a63a2ff9555987e0d24bc8dd2692224b65dc05580a59")


def _row(pred: str, gold: str = "supported", cluster: str = "c1",
         item_id: str = "i1") -> dict:
    return {"item_id": item_id, "gold_3class": gold, "pred_3class": pred,
            "cluster_id": cluster, "benchmark": "climatecheck", "evidence_chars": 500}


def _openrouter_body(verdict: str, tool_name: str = UNSURE_TOOL_NAME) -> dict:
    """A minimal OpenRouter response carrying one forced tool call."""
    return {
        "provider": "nvidia",
        "choices": [{
            "finish_reason": "tool_calls",
            "message": {
                "content": "",
                "tool_calls": [{
                    "type": "function",
                    "function": {"name": tool_name,
                                 "arguments": json.dumps({"verdict": verdict})},
                }],
            },
        }],
    }


# =====================================================================================
# 1. The prompt
# =====================================================================================
class TestThePromptIsConditionAPlusUnsure:
    """The wording is frozen — reviewed and approved before it was written. These
    tests do not check that it is *good*; they check that it is condition A's task with
    exactly the edits the fourth verdict needs, so a difference between the two arms can
    never be attributed to having reworded the task (the discipline condition AR set)."""

    @pytest.fixture(scope="class")
    def texts(self) -> tuple[str, str]:
        a = (PROMPT_DIR / "condition_a_system.txt").read_text(encoding="utf-8")
        u = (PROMPT_DIR / un.UNSURE_SYSTEM_FILE).read_text(encoding="utf-8")
        return a, u

    def test_the_file_exists_and_is_lf_with_one_trailing_newline(self) -> None:
        raw = (PROMPT_DIR / un.UNSURE_SYSTEM_FILE).read_bytes()
        assert b"\r\n" not in raw, "CRLF would change prompt_sha256 on a checkout"
        assert raw.endswith(b"\n") and not raw.endswith(b"\n\n")

    def test_it_uses_the_same_characters_condition_a_uses(self, texts) -> None:
        """One non-ASCII character in each file, and it is the same one. A stray
        en-dash or a smart quote would not fail anything — it would just make the two
        prompts differ in a way no reader would spot."""
        a, u = texts
        assert {c for c in u if ord(c) > 127} == {c for c in a if ord(c) > 127}

    def test_the_three_verdict_definitions_survive_byte_for_byte(self, texts) -> None:
        """The whole comparison rests on this. If `supported` / `contradicted` /
        `not_mentioned` were reworded, a migration into `unsure` could be a response to
        the rewording rather than to the fourth option existing."""
        a, u = texts

        def _definition(text: str, label: str) -> str:
            start = text.index(f"  {label}")
            rest = text[start:]
            end = rest.index("\n\n")
            return rest[:end]

        for label in GOLD_3CLASS:
            assert _definition(u, label) == _definition(a, label), label

    def test_the_guidance_bullets_that_are_not_about_unsure_are_unchanged(
        self, texts
    ) -> None:
        a, u = texts
        shared = [
            "  - Judge only the CANDIDATE. Do not judge the SOURCE.",
            "  - Style, tone, length, brevity and hedging are not grounds for any "
            "verdict.",
            "  - If the SOURCE both supports part of the CANDIDATE and contradicts "
            "another\n    part, answer contradicted.",
        ]
        for bullet in shared:
            assert bullet in a, f"the pin is stale — not in condition A: {bullet!r}"
            assert bullet in u, bullet

    def test_exactly_three_edits_and_no_more(self, texts) -> None:
        """The claim made about this prompt, re-derived mechanically.

        Applying the three declared edits to condition A must reproduce the `UN` file
        byte for byte. A fourth edit — a reflow, a retitle, a "clarification" — fails
        here rather than being discovered later as an unexplained difference between two
        arms that were supposed to differ in one thing.
        """
        a, u = texts

        # edit 1 — the verdict count
        rebuilt = a.replace("Choose exactly one of three verdicts:",
                            "Choose exactly one of four verdicts:")
        assert rebuilt != a, "edit 1 matched nothing; condition A's wording moved"

        # edit 2 — a fourth definition, inserted after not_mentioned's block
        fourth = (
            "  unsure        — you cannot tell. Use this when you do not understand the\n"
            "                  SOURCE or the CANDIDATE well enough to judge how they\n"
            "                  relate, when the material is too technical or too tangled\n"
            "                  for you to work out, or when you can see the case for more\n"
            "                  than one of the three verdicts above and cannot settle it.\n"
        )
        assert "\nGuidance:\n" in rebuilt
        rebuilt = rebuilt.replace("\nGuidance:\n", "\n" + fourth + "\nGuidance:\n")

        # edit 3 — the commit-to-a-verdict bullet becomes the two distinction bullets
        old_bullet = (
            '  - You must commit to a verdict. "Unsure" is not available. If the evidence\n'
            "    is genuinely balanced, choose the more likely verdict.\n"
        )
        assert old_bullet in rebuilt, "condition A's final bullet moved; the pin is stale"
        new_bullets = (
            "  - not_mentioned and unsure are about different things, and this is the\n"
            "    distinction that matters most. not_mentioned is a finding ABOUT THE\n"
            "    SOURCE: you read it, you understood it, and it is silent on what the\n"
            "    CANDIDATE asserts. unsure is a statement ABOUT YOU: you could not reach a\n"
            "    finding at all. Do not answer not_mentioned to report difficulty, and do\n"
            "    not answer unsure merely because the SOURCE is silent.\n"
            "  - unsure is a legitimate answer and is not counted against you. Prefer it\n"
            "    to guessing. But do not reach for it to avoid ordinary judgement calls:\n"
            "    if you have understood both texts and one verdict is more likely than the\n"
            "    others, give that verdict.\n"
        )
        rebuilt = rebuilt.replace(old_bullet, new_bullets)

        assert rebuilt == u, (
            "condition UN's prompt is NOT condition A plus exactly the three declared "
            "edits. Either the frozen wording was changed, or condition A was."
        )

    def test_it_reuses_condition_as_user_template_by_FILE_not_by_copy(self) -> None:
        """Condition AR's discipline. The same file, so the user turn is identical by
        construction and the QUERY-omission rule is exercised unchanged. A duplicated
        file would drift silently."""
        from src.prompting import _CONDITIONS

        assert _CONDITIONS[un.UNSURE_CONDITION][1] == _CONDITIONS["A"][1]
        assert (load_prompt_set(un.UNSURE_CONDITION).user_template
                == load_prompt_set("A").user_template)

    def test_prompt_sha256_still_separates_the_two_conditions(self) -> None:
        """It covers both files, so a shared user template does not make them collide."""
        assert (load_prompt_set(un.UNSURE_CONDITION).prompt_sha256
                != load_prompt_set("A").prompt_sha256)

    def test_the_query_omission_rule_is_exercised_unchanged(self) -> None:
        """With no query the QUERY block is dropped entirely, not left empty.
        Sharing A's template means this is inherited rather than reimplemented — but
        inherited-and-untested is how a shared file stops being shared."""
        rendered = load_prompt_set(un.UNSURE_CONDITION).render(
            evidence="E", candidate="C", query=None)
        user = rendered[1]["content"]
        assert "QUERY" not in user and "{query}" not in user
        assert load_prompt_set("A").render(
            evidence="E", candidate="C", query=None)[1]["content"] == user


# =====================================================================================
# 2. The tool and the parser
# =====================================================================================
class TestTheFourValueTool:

    def test_the_enum_is_the_three_gold_labels_plus_unsure_in_that_order(self) -> None:
        enum = un.UNSURE_TOOL["function"]["parameters"]["properties"]["verdict"]["enum"]
        assert enum == [*GOLD_3CLASS, UNSURE]
        assert SUBMIT_VERDICT_UNSURE.values == (*GOLD_3CLASS, UNSURE)

    def test_it_has_its_own_name(self) -> None:
        """Load-bearing. `client.cache_key` appends `tool=<name>` only when the name
        is not the default, so `UN`'s entries are separated and every other condition's
        key is byte-for-byte what it always was."""
        assert un.UNSURE_TOOL["function"]["name"] == UNSURE_TOOL_NAME
        assert UNSURE_TOOL_NAME != TOOL_NAME

    def test_it_differs_from_section_7_3s_tool_ONLY_in_name_and_enum(self) -> None:
        """The same minimal-edit discipline the prompt follows: a difference between the
        arms must not be attributable to having reworded the tool."""
        a = VERDICT_TOOL["function"]
        u = un.UNSURE_TOOL["function"]
        assert u["description"] == a["description"]
        assert u["parameters"]["required"] == a["parameters"]["required"]
        assert u["parameters"]["additionalProperties"] is False
        assert set(u["parameters"]["properties"]) == set(a["parameters"]["properties"])

    def test_the_fingerprint_is_non_empty_and_differs_from_the_default(self) -> None:
        """`tool_schema_sha(None)` is `""` for the default tool, which is what keeps every
        pre-fingerprint entry addressable. This tool is not that tool."""
        assert un.unsure_schema_sha() == tool_schema_sha(un.UNSURE_TOOL)
        assert un.unsure_schema_sha() not in ("", tool_schema_sha(None))


class TestTheParser:

    def test_an_unsure_tool_call_is_a_SUCCESSFUL_parse(self) -> None:
        """The single most important assertion in this file. A declared `unsure` is a
        successful forced tool call — the tool bound and the value is inside the enum —
        so it must not be a schema failure. If it were, the 5% void rule would void
        the arm at any abstention rate above 5%, on evidence the error path invented."""
        parsed = parse_response(_openrouter_body(UNSURE), allow_content_regex=False,
                                schema=SUBMIT_VERDICT_UNSURE)
        assert parsed.ok
        assert parsed.verdict == UNSURE
        assert parsed.status == "tool_call"
        assert parsed.failure_kind is None
        assert parsed.status != PARSE_FAILURE

    def test_the_three_normal_verdicts_still_parse_under_the_four_value_schema(
        self,
    ) -> None:
        for label in GOLD_3CLASS:
            parsed = parse_response(_openrouter_body(label),
                                    allow_content_regex=False,
                                    schema=SUBMIT_VERDICT_UNSURE)
            assert parsed.ok and parsed.verdict == label, label

    def test_case_is_normalised_the_same_way(self) -> None:
        assert SUBMIT_VERDICT_UNSURE.canonical("UNSURE") == UNSURE
        assert SUBMIT_VERDICT_UNSURE.canonical("  Unsure ") == UNSURE

    def test_a_fifth_value_is_still_a_schema_failure(self) -> None:
        """Widening the enum by one must not widen it by any."""
        parsed = parse_response(_openrouter_body("maybe"), allow_content_regex=False,
                                schema=SUBMIT_VERDICT_UNSURE)
        assert not parsed.ok
        assert parsed.failure_kind == SCHEMA_FAILURE


# =====================================================================================
# 3. The scorer — the three buckets
# =====================================================================================
class TestTheThreeBuckets:

    def test_unsure_is_excluded_from_the_metrics_and_counted_on_its_own(self) -> None:
        rows = [_row("supported", "supported", item_id=f"i{i}") for i in range(8)]
        rows += [_row(UNSURE, "contradicted", item_id="u1"),
                 _row(UNSURE, "supported", item_id="u2")]
        cell = score_cell(rows, scope="S3", with_ci=False)
        assert cell.n == 10
        assert cell.n_scored == 8
        assert cell.n_unsure == 2
        assert cell.unsure_rate == pytest.approx(0.2)

    def test_unsure_is_NOT_a_parse_failure_and_does_not_void_the_stratum(self) -> None:
        """The failure this whole design exists to prevent. 20% abstention with zero
        parse failures must leave `parse_failure_rate` at 0.0 and `stratum_void` False —
        the 5% rule judges the parse-failure rate alone."""
        rows = [_row("supported", "supported", item_id=f"i{i}") for i in range(8)]
        rows += [_row(UNSURE, "contradicted", item_id="u1"),
                 _row(UNSURE, "supported", item_id="u2")]
        cell = score_cell(rows, scope="S3", with_ci=False)
        assert cell.n_parse_failures == 0
        assert cell.parse_failure_rate == 0.0
        assert cell.stratum_void is False

    def test_the_two_exclusions_stay_separate_when_both_are_present(self) -> None:
        rows = [_row("supported", "supported", item_id=f"i{i}") for i in range(6)]
        rows += [_row(UNSURE, "supported", item_id="u1"),
                 _row(UNSURE, "supported", item_id="u2"),
                 _row(PARSE_FAILURE, "supported", item_id="f1")]
        cell = score_cell(rows, scope="S3", with_ci=False)
        assert (cell.n_scored, cell.n_unsure, cell.n_parse_failures) == (6, 2, 1)
        assert cell.n == 9 == cell.n_scored + cell.n_unsure + cell.n_parse_failures

    def test_unsure_is_never_mapped_onto_not_mentioned(self) -> None:
        """The confusion matrix must not gain the abstentions in its `not_mentioned`
        column — telling the two apart is the whole point of the condition."""
        rows = [_row("supported", "supported", item_id=f"i{i}") for i in range(4)]
        rows += [_row(UNSURE, "supported", item_id=f"u{i}") for i in range(4)]
        cell = score_cell(rows, scope="S3", with_ci=False)
        assert set(cell.confusion) == set(GOLD_3CLASS)
        assert cell.confusion["supported"]["not_mentioned"] == 0
        assert sum(sum(v.values()) for v in cell.confusion.values()) == 4

    def test_it_is_counted_neither_correct_nor_wrong(self) -> None:
        """An arm that abstains on everything it would have got wrong must not score
        differently from one that abstains on everything it would have got right."""
        base = [_row("supported", "supported", item_id=f"i{i}") for i in range(6)]
        would_be_right = base + [_row(UNSURE, "supported", item_id="u1")]
        would_be_wrong = base + [_row(UNSURE, "contradicted", item_id="u1")]
        a = score_cell(would_be_right, scope="S3", with_ci=False)
        b = score_cell(would_be_wrong, scope="S3", with_ci=False)
        assert a.accuracy == b.accuracy == 1.0

    def test_the_GOLD_3CLASS_guard_is_still_in_force(self) -> None:
        """Condition UN filters `unsure` in front of this guard rather than relaxing it. The
        guard is what stops a stray label reaching a confusion matrix, for every
        condition — so anything that is not a gold label and not `unsure` still raises."""
        with pytest.raises(ValueError, match="outside"):
            score_cell([_row("maybe")], scope="S3", with_ci=False)

    def test_select_scope_REFUSES_an_unsure_prediction(self) -> None:
        """The trap this closes. S1 projects as `"1" if p != "supported"`, and
        `"unsure" != "supported"` is True — so without the guard an abstention would be
        silently scored as the confident assertion "not grounded", landing in exactly the
        same binary cell as `not_mentioned`. No error. (S2, the old headline, did the same
        until it was removed.)"""
        for scope in ("S1", "S3"):
            with pytest.raises(ValueError, match="unsure"):
                select_scope([("supported", UNSURE)], scope)

    def test_a_normal_cell_reports_zero_and_the_defaults_are_backward_compatible(
        self,
    ) -> None:
        cell = score_cell([_row("supported"), _row("contradicted", "contradicted")],
                          scope="S3", with_ci=False)
        assert cell.n_unsure == 0 and cell.unsure_rate == 0.0
        assert CellResult.__dataclass_fields__["n_unsure"].default == 0


# =====================================================================================
# 4. Registration — every place a condition has to be declared
# =====================================================================================
class TestRegistration:

    def test_it_is_a_prompting_condition(self) -> None:
        assert un.UNSURE_CONDITION in available_conditions()
        assert load_prompt_set(un.UNSURE_CONDITION).condition == un.UNSURE_CONDITION

    def test_the_manifest_whitelist_accepts_it(self) -> None:
        from src.manifest import _VALID_CONDITIONS

        assert un.UNSURE_CONDITION in _VALID_CONDITIONS

    def test_a_manifest_for_this_condition_passes_its_own_gate(self) -> None:
        from src.manifest import RunManifest

        manifest = RunManifest(
            run_id=f"20260908T000000Z_cond{un.UNSURE_CONDITION}_reasoning_max",
            started_utc="", prompt_condition=un.UNSURE_CONDITION,
            sub_condition="reasoning_max", items_path="items/items_pilot.jsonl",
            prompt_sha256="x" * 64, items_sha256="y" * 64,
        )
        manifest.assert_ready_to_run()
        assert manifest.n_unsure == 0
        assert manifest.pilot_unsure_by_benchmark == {}

    def test_it_has_its_own_detector_folder_and_slug(self) -> None:
        from src.paths import (
            DETECTOR_BY_CONDITION, auto_tables_name, condition_of, detector_folder,
        )

        run_id = f"20260908T000000Z_cond{un.UNSURE_CONDITION}_reasoning_max"
        assert condition_of(run_id) == un.UNSURE_CONDITION
        assert DETECTOR_BY_CONDITION[un.UNSURE_CONDITION] == "llm_with_unsure"
        assert detector_folder(run_id) == "llm_with_unsure"
        assert auto_tables_name("reasoning_max", "nemotron",
                                prompt_condition=un.UNSURE_CONDITION) == (
            "tables_unsure_reasoning_max_nemotron")

    def test_the_runner_accepts_it_as_a_condition(self) -> None:
        """argparse's `choices` is a closed set, so an unregistered condition fails at
        parse time — the right failure, and the first registration point. This asserts
        it is registered, and that the help text says what the suspension is."""
        import contextlib
        import io

        from src import run as run_mod

        buffer = io.StringIO()
        with contextlib.redirect_stdout(buffer), pytest.raises(SystemExit):
            run_mod._main(["--help"])
        help_text = buffer.getvalue()
        assert un.UNSURE_CONDITION in help_text
        assert "unsure" in help_text

    def test_the_duplicated_literals_in_analysis_agree_with_src(self) -> None:
        """Four analysis modules spell `"unsure"` out rather than importing it, to
        keep their deliberate independence from `src`. That is fine as long as the
        duplication cannot drift — which is what this asserts."""
        import analysis.graph_error_subset as ges
        import analysis.graph_generator_comparison as ggc
        import analysis.paired_refchecker_mcnemar as prm
        import analysis.sonnet_error_subset as ses

        assert prm._UNSURE == UNSURE
        assert ses._UNSURE == UNSURE
        assert ges._UNSURE == UNSURE
        assert tuple(ggc._GOLD_LABELS) == tuple(GOLD_3CLASS)


# =====================================================================================
# 5. Inertness — the larger half
# =====================================================================================
class TestNothingThatExistedMoved:
    """The no-abstention rule is suspended for condition `UN` and for nothing else.
    Every assertion here is that scope statement, in code."""

    def test_condition_a_s_prompt_hash_is_unchanged(self) -> None:
        """The pin. Condition A's system prompt contains *"Unsure" is not available*,
        the exact line an implementer is tempted to edit in place — which would
        re-address every condition-A verdict in the cache and change what the
        published baseline means."""
        assert load_prompt_set("A").prompt_sha256 == CONDITION_A_PROMPT_SHA

    def test_condition_a_still_forbids_a_fourth_verdict_in_its_own_words(self) -> None:
        a = (PROMPT_DIR / "condition_a_system.txt").read_text(encoding="utf-8")
        assert "Choose exactly one of three verdicts:" in a
        assert '"Unsure" is not available' in a
        assert "  unsure " not in a

    @pytest.mark.parametrize("condition", sorted(EXISTING_PROMPT_SHAS))
    def test_every_pre_existing_prompt_hash_is_unchanged(self, condition: str) -> None:
        assert load_prompt_set(condition).prompt_sha256 == (
            EXISTING_PROMPT_SHAS[condition]), condition

    def test_the_refchecker_and_graph_prompt_hashes_are_unchanged(self) -> None:
        from src.graph.prompts import (
            load_graph_extract_prompts, load_graph_judge_prompts,
        )
        from src.prompting import load_refchecker_prompts

        assert load_refchecker_prompts("triplet").prompt_sha256 == (
            REFCHECKER_TRIPLET_SHA)
        assert load_graph_judge_prompts().prompt_sha256 == GRAPH_JUDGE_SHA
        assert load_graph_extract_prompts().prompt_sha256 == GRAPH_EXTRACT_SHA

    def test_the_shared_section_7_3_tool_is_not_mutated(self) -> None:
        """The OpenRouter and Anthropic tool schemas are the same object, shared so
        they cannot drift. Adding `unsure` to it would have silently changed every
        Nemotron, Gemma and condition-A/BR/GR request in the project."""
        params = VERDICT_TOOL["function"]["parameters"]
        assert VERDICT_TOOL["function"]["name"] == TOOL_NAME
        assert params["properties"]["verdict"]["enum"] == list(GOLD_3CLASS)
        assert len(params["properties"]["verdict"]["enum"]) == 3
        assert UNSURE not in params["properties"]["verdict"]["enum"]
        assert TOOL_CHOICE["function"]["name"] == TOOL_NAME

    def test_the_anthropic_and_cli_routes_share_that_untouched_object(self) -> None:
        from src.client_anthropic import ANTHROPIC_VERDICT_TOOL
        from src.client_claude_cli import VERDICT_SCHEMA

        assert (ANTHROPIC_VERDICT_TOOL["input_schema"]["properties"]["verdict"]["enum"]
                == list(GOLD_3CLASS))
        assert VERDICT_SCHEMA["properties"]["verdict"]["enum"] == list(GOLD_3CLASS)

    def test_the_parser_default_is_untouched(self) -> None:
        """The one-line no-op assertion each new arm adds. Directly catches an
        implementation that widened `SUBMIT_VERDICT` instead of adding a singleton."""
        assert SUBMIT_VERDICT.values == tuple(GOLD_3CLASS)
        assert len(SUBMIT_VERDICT.values) == 3
        assert UNSURE not in SUBMIT_VERDICT.values

    def test_schema_for_tool_still_returns_the_shared_singleton_by_IDENTITY(
        self,
    ) -> None:
        """By identity, not by equality. `values=None` is the default, so every call
        site that predates condition UN gets the same object it always did."""
        assert schema_for_tool(TOOL_NAME) is SUBMIT_VERDICT
        assert schema_for_tool(TOOL_NAME, unwrap_key=None) is SUBMIT_VERDICT

    def test_schema_for_tool_defaults_to_three_values_for_any_tool_name(self) -> None:
        """Including the Claude Code CLI's rename — the route where a name-keyed enum
        lookup would have been silently wrong."""
        for name in (TOOL_NAME, "StructuredOutput", "submit_verdict_with_rationale"):
            assert schema_for_tool(name).values == tuple(GOLD_3CLASS), name

    def test_unsure_is_still_a_parse_failure_under_the_DEFAULT_schema(self) -> None:
        """The rule stays in force everywhere else. On condition A / AR / AC / BR / GR
        the string `unsure` is out of enum and must remain a schema failure."""
        parsed = parse_response(_openrouter_body(UNSURE, tool_name=TOOL_NAME),
                                allow_content_regex=False)
        assert not parsed.ok
        assert parsed.failure_kind == SCHEMA_FAILURE

    def test_the_gold_label_space_is_unchanged_anywhere(self) -> None:
        """Condition UN suspends the output contract for one condition. It changes nothing
        about gold, in this condition or any other, ever."""
        from src.schema import derive_gold_binary

        assert tuple(GOLD_3CLASS) == ("supported", "contradicted", "not_mentioned")
        assert UNSURE not in GOLD_3CLASS
        with pytest.raises((ValueError, KeyError)):
            derive_gold_binary(UNSURE)

    def test_the_other_arms_tool_shapes_are_unchanged(self) -> None:
        from src.critic import CRITIC_TOOL
        from src.rationale import RATIONALE_TOOL, RATIONALE_TOOL_FLAT

        assert tool_schema_sha(RATIONALE_TOOL) == "e8a19dfbdfbc"
        assert tool_schema_sha(RATIONALE_TOOL_FLAT) == "4403e461bc5f"
        assert tool_schema_sha(CRITIC_TOOL) == "3831bc502633"
        assert tool_schema_sha(None) == ""

    def test_no_pre_existing_condition_can_produce_an_unsure_row(self) -> None:
        """Every other condition's tool enum is exactly the three gold labels, so the
        value is unreachable there — which is what makes every `n_unsure == 0` branch in
        the scorer, the reporter and the analysis modules genuinely dead code for them."""
        from src.critic import CRITIC_TOOL
        from src.rationale import RATIONALE_TOOL, RATIONALE_TOOL_FLAT

        # Flat on the HTTP routes, nested inside one `result` wrapper on the Claude
        # Code CLI (a flat schema made the CLI loop, so the shape is per transport). Both are checked,
        # because "the enum is still three values" has to hold in whichever envelope the
        # tool happens to use.
        for tool in (VERDICT_TOOL, RATIONALE_TOOL_FLAT):
            props = tool["function"]["parameters"]["properties"]
            assert props["verdict"]["enum"] == list(GOLD_3CLASS), tool["function"]["name"]
        for tool in (RATIONALE_TOOL, CRITIC_TOOL):
            props = tool["function"]["parameters"]["properties"]
            assert list(props) == ["result"], tool["function"]["name"]
            inner = props["result"]["properties"]
            assert inner["verdict"]["enum"] == list(GOLD_3CLASS), (
                tool["function"]["name"])

    def test_the_cache_key_moves_for_nothing_that_predates_this(self) -> None:
        """Verified exhaustively over the live cache by recomputing every key
        (20,719 entries before and after, 97 mismatches both times, the identical pre-existing RefChecker set, 0
        moved). This is the cheap unit version of that: the default tool contributes
        nothing to the key, and `UN`'s contributes only its own name."""
        from src.client import OpenRouterClient

        client = OpenRouterClient(cache_dir=Path("cache"), api_key="k")
        common = dict(item_id="i1", sub_condition="reasoning_max",
                      prompt_sha256="a" * 64)
        baseline = client.cache_key(prompt_condition="A", **common)
        assert client.cache_key(prompt_condition="A", tool_name=TOOL_NAME,
                                **common) == baseline
        assert client.cache_key(prompt_condition=un.UNSURE_CONDITION, **common) != baseline
        keyed = client.cache_key(prompt_condition=un.UNSURE_CONDITION,
                                 tool_name=UNSURE_TOOL_NAME, **common)
        assert keyed != baseline
        assert f"tool={UNSURE_TOOL_NAME}" not in baseline

    def test_the_openrouter_route_still_does_not_key_on_the_tool_schema(self) -> None:
        """Adding `tool_schema_sha` to `_tool_key_parts` here would re-address
        every entry written under a custom tool and re-spend days of quota — and the
        change would look free. Condition UN does not do it."""
        from src.client import OpenRouterClient

        assert OpenRouterClient.KEYS_ON_TOOL_SCHEMA is False
        client = OpenRouterClient(cache_dir=Path("cache"), api_key="k")
        parts = client._tool_key_parts(un.UNSURE_TOOL, "forced")
        assert "tool_schema_sha" not in parts
        assert parts == {"tool_name": UNSURE_TOOL_NAME, "tool_choice": "forced"}


class TestTheReportIsByteIdenticalWithoutUnsure:

    def test_the_column_and_its_footnote_appear_together_or_not_at_all(self) -> None:
        from src.report import _MAIN_HEADERS, _main_headers, has_unsure

        rows = [_row("supported"), _row("contradicted", "contradicted")]
        assert has_unsure(rows) is False
        assert _main_headers(False) == _MAIN_HEADERS
        assert has_unsure(rows + [_row(UNSURE)]) is True
        assert _main_headers(True)[-2] == "unsure"
        assert len(_main_headers(True)) == len(_MAIN_HEADERS) + 1

    def test_a_metric_row_without_the_flag_has_the_historical_width(self) -> None:
        from src.report import _MAIN_HEADERS, _metric_row

        cell = score_cell([_row("supported")], scope="S3", with_ci=False)
        assert len(_metric_row("x", cell)) == len(_MAIN_HEADERS)

    def test_scored_rows_matches_the_expression_it_replaced(self) -> None:
        """`report.scored_rows` centralised six copies of
        `pred_3class not in (None, PARSE_FAILURE)`. On any file that predates condition UN the
        two must agree exactly, or the centralisation changed a published table."""
        from src.report import scored_rows

        rows = [_row("supported"), _row("contradicted", "contradicted"),
                _row(PARSE_FAILURE), {"item_id": "n", "pred_3class": None,
                                      "gold_3class": "supported", "cluster_id": "c",
                                      "benchmark": "climatecheck",
                                      "evidence_chars": 1}]
        old = [r for r in rows if r.get("pred_3class") not in (None, PARSE_FAILURE)]
        assert scored_rows(rows) == old


# =====================================================================================
# 6. The helpers
# =====================================================================================
class TestTheModuleHelpers:

    def test_partition_is_exhaustive_and_disjoint(self) -> None:
        rows = [_row("supported", item_id="a"), _row(UNSURE, item_id="b"),
                _row(PARSE_FAILURE, item_id="c"), _row("not_mentioned", item_id="d")]
        scored, unsure, failed = un.partition(rows)
        assert len(scored) == 2 and len(unsure) == 1 and len(failed) == 1
        ids = [r["item_id"] for group in (scored, unsure, failed) for r in group]
        assert sorted(ids) == ["a", "b", "c", "d"]

    def test_prediction_extras_are_only_two_fields(self) -> None:
        assert un.prediction_extras(UNSURE) == {"unsure_offered": True,
                                                "declared_unsure": True}
        assert un.prediction_extras("supported") == {"unsure_offered": True,
                                                     "declared_unsure": False}

    def test_the_unsure_rate_denominator_is_every_row_not_just_the_scored_ones(
        self,
    ) -> None:
        """An abstention rate is a property of what was asked. Dividing by the scored
        set would make it move whenever the parse-failure rate moved."""
        rows = [_row("supported", item_id="a"), _row(UNSURE, item_id="b"),
                _row(PARSE_FAILURE, item_id="c"), _row(UNSURE, item_id="d")]
        out = un.unsure_rate_by(rows, "benchmark")["climatecheck"]
        assert out == {"n": 4, "n_unsure": 2, "unsure_rate": 0.5}

    def test_is_unsure_accepts_a_row_or_a_bare_label(self) -> None:
        assert un.is_unsure(_row(UNSURE)) and un.is_unsure(UNSURE)
        assert not un.is_unsure(_row("supported"))
        assert not un.is_unsure(None) and not un.is_unsure(PARSE_FAILURE)
