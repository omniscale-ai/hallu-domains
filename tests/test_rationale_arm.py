"""Condition `AR` — the audit-record arm.

Two halves, and the first matters more than the second:

1. **Nothing existing moved.** Condition A's prompt still hashes to the value 44 committed
   manifests record, the shared verdict tool object is not mutated, and a default CLI request is
   byte-identical to what it was. Those are the tests that would fail if this arm had been
   built by editing shared code instead of adding to it.
2. The new arm does what it claims: schema shape, ordering, compliance measurement, and
   the rule that an audit record can never become a label.
"""

from __future__ import annotations

import fnmatch
import json
from pathlib import Path
from typing import Any

import pytest

from src.client import VERDICT_TOOL
from src.client_claude_cli import (
    STRUCTURED_OUTPUT_TOOL_NAME, VERDICT_SCHEMA, ClaudeCLIClient,
)
from src.models import get_model
from src.parse import SUBMIT_VERDICT, parse_response, schema_for_tool, tool_input_of
from src.critic import CRITIC_CONDITION
from src.prompting import available_conditions, load_prompt_set
from src.rationale import (
    AUDIT_FIELDS, RATIONALE_CONDITION, RATIONALE_RESULT_KEY, RATIONALE_TOOL,
    RATIONALE_TOOL_NAME,
    RATIONALES_PREFIX, audit_record_from_input, coherence_flags, markup_leaked,
    missing_parts, span_fidelity,
    expected_fields, prediction_extras, rationale_chars, rationale_schema_sha,
    rationale_sidecar_record, unwrap_key_for,
)

REPO = Path(__file__).resolve().parents[1]

#: The literal the whole additive claim rests on. Every committed manifest from
#: `20260802T172009Z` onward records this as `prompt_sha256`, and both 600-item Claude
#: pilots were run against it. If this moves, the raw pipeline moved.
CONDITION_A_SHA256 = "23629de41e0eb34b05618abd2b73336b80728f7fc82f6094f87b9d3e073c0fee"

_MESSAGES = [
    {"role": "system", "content": "S"},
    {"role": "user", "content": "SOURCE:\nx\n\nCANDIDATE:\ny\n"},
]


def _inner() -> dict:
    """The nested object every audit field lives inside — see RATIONALE_TOOL."""
    return RATIONALE_TOOL["function"]["parameters"]["properties"][RATIONALE_RESULT_KEY]


# =====================================================================================
# 1. nothing existing moved
# =====================================================================================

def test_condition_a_prompt_hashes_exactly_as_it_always_has() -> None:
    """The strongest single check that the raw pipeline is untouched.

    Adding condition AR meant editing `_CONDITIONS`, which is the dict `load_prompt_set`
    reads. A stray edit to the A entry — or to either prompt file — would move this and
    orphan every cached response for the arm.
    """
    assert load_prompt_set("A").prompt_sha256 == CONDITION_A_SHA256


def test_the_ar_system_prompt_contains_section_7_1_byte_for_byte() -> None:
    """Three clauses of condition A's prompt are load-bearing. AR appends; it never rewrites.

    That is what makes an A-vs-AR difference attributable to the audit record rather
    than to having reworded the task.
    """
    a = load_prompt_set("A")
    ar = load_prompt_set(RATIONALE_CONDITION)
    assert ar.system.startswith(a.system)
    assert len(ar.system) > len(a.system)


def test_ar_reuses_condition_as_user_template_rather_than_copying_it() -> None:
    """A duplicated user file could drift; the same file cannot."""
    assert load_prompt_set(RATIONALE_CONDITION).user_template == \
        load_prompt_set("A").user_template


def test_both_conditions_are_available_and_a_still_is() -> None:
    """Deliberately a closed set, which grows only when a condition is added on purpose.

    The assertion's point is that `A` never disappears and that a new condition arrives
    by decision rather than by accident, so widening it as conditions are added is the
    intended maintenance — loosening it to ``"A" in ...`` would give up the second half.
    It is still exact equality, so it still fires on a condition added silently.
    """
    from src.briefs import BRIEF_CONDITION
    from src.prompting import LENIENT_CONDITION, LENIENT_LIST_CONDITION
    from src.unsure import UNSURE_CONDITION

    assert set(available_conditions()) == {
        "A", RATIONALE_CONDITION, CRITIC_CONDITION, BRIEF_CONDITION,
        UNSURE_CONDITION, LENIENT_CONDITION, LENIENT_LIST_CONDITION, "ARN", "ACN", "BRN"}


def test_the_shared_section_7_3_tool_is_not_mutated() -> None:
    """The OpenRouter and Anthropic tool schemas are the same object,
    shared so they cannot drift. Adding a rationale field to it would have silently
    changed every Nemotron and Gemma request.
    """
    params = VERDICT_TOOL["function"]["parameters"]
    assert VERDICT_TOOL["function"]["name"] == "submit_verdict"
    assert sorted(params["properties"]) == ["verdict"]
    assert params["required"] == ["verdict"]
    assert params["additionalProperties"] is False
    assert params["properties"]["verdict"]["enum"] == [
        "supported", "contradicted", "not_mentioned",
    ]
    # And the CLI route's schema is still that same object, by identity.
    assert VERDICT_SCHEMA is params


def test_the_audit_schema_shares_the_verdict_property_by_reference() -> None:
    """The anti-drift guarantee is extended to the new schema, not weakened.

    A copied enum here would be a second place for the three labels to diverge.
    """
    assert (_inner()["properties"]["verdict"]
            is VERDICT_TOOL["function"]["parameters"]["properties"]["verdict"])


def test_a_default_cli_request_is_byte_identical_to_before(tmp_path, fake_run) -> None:
    """`tool=None` must reproduce the historical argv exactly — flags, order and schema.

    This is the pin that says condition A on the subscription route still sends
    precisely what it sent before this arm existed.
    """
    calls = fake_run(_stdout())
    _client(tmp_path).call(
        item_id="i", prompt_condition="A", sub_condition="effort_high",
        prompt_sha256="p", messages=_MESSAGES, output_config={"effort": "high"},
    )
    argv = calls[0]["argv"]
    sent = json.loads(argv[argv.index("--json-schema") + 1])
    assert sent == VERDICT_SCHEMA
    assert sent == json.loads(json.dumps(VERDICT_TOOL["function"]["parameters"]))
    assert argv[argv.index("--model") + 1] == "claude-sonnet-5"
    assert RATIONALE_TOOL_NAME not in " ".join(argv)


def test_a_default_call_still_hashes_to_the_same_cache_key(tmp_path) -> None:
    """`tool_name` joined the CLI key on the existing conditional-append discipline, so
    the default appends nothing and the existing CLI cache entries keep their addresses.
    """
    client = _client(tmp_path)
    base = dict(item_id="i", prompt_condition="A", sub_condition="effort_high",
                prompt_sha256="p", tool_choice="structured_output_schema")
    assert client.cache_key(**base) == client.cache_key(
        **base, tool_name=VERDICT_TOOL["function"]["name"])


def test_the_claims_and_rationales_prefixes_are_both_gitignored() -> None:
    """The only thing standing between a TRIVIA+ derivative and a licence breach.

    `--reasoning-dir` can place these sidecars beside a run's tables, which is a
    committable directory, so the filename has to carry the protection.
    """
    gitignore = (REPO / ".gitignore").read_text(encoding="utf-8")
    for pattern in ("**/reasoning_*.jsonl", "**/claims_*.jsonl",
                    "**/rationales_*.jsonl"):
        assert pattern in gitignore, pattern
    assert fnmatch.fnmatch(
        f"{RATIONALES_PREFIX}20260820T000000Z_condAR_effort_xhigh.jsonl",
        "rationales_*.jsonl",
    )


# =====================================================================================
# 2. the new arm
# =====================================================================================

def test_ar_hashes_differently_from_a_so_it_starts_from_an_empty_cache() -> None:
    """`prompt_sha256` is a cache-key component. 600 fresh calls, zero hits."""
    assert load_prompt_set(RATIONALE_CONDITION).prompt_sha256 != CONDITION_A_SHA256


def test_ar_and_a_cannot_serve_each_other_from_cache(tmp_path) -> None:
    client = _client(tmp_path)
    common = dict(item_id="i", sub_condition="effort_xhigh",
                  tool_choice="structured_output_schema")
    a_key = client.cache_key(prompt_condition="A", prompt_sha256="pa", **common)
    ar_key = client.cache_key(prompt_condition=RATIONALE_CONDITION,
                              prompt_sha256="par",
                              tool_name=RATIONALE_TOOL_NAME, **common)
    assert a_key != ar_key


def test_only_the_verdict_is_required() -> None:
    """Nothing about the audit record may turn a produced verdict into missing
    data, and a longer `required` list gives the CLI's retry loop more to fail on.
    """
    assert _inner()["required"] == ["verdict"]
    # The wrapper itself is required — without it the model may emit nothing at all.
    assert RATIONALE_TOOL["function"]["parameters"]["required"] == [RATIONALE_RESULT_KEY]


def test_the_verdict_is_the_last_property_and_every_audit_field_precedes_it() -> None:
    order = list(_inner()["properties"])
    assert order[-1] == "verdict"
    assert tuple(order[:-1]) == AUDIT_FIELDS


def test_the_audit_schema_still_forbids_extra_properties() -> None:
    assert RATIONALE_TOOL["function"]["parameters"]["additionalProperties"] is False


def test_an_ar_call_sends_the_audit_schema(tmp_path, fake_run) -> None:
    calls = fake_run(_stdout())
    _client(tmp_path).call(
        item_id="i", prompt_condition=RATIONALE_CONDITION,
        sub_condition="effort_xhigh", prompt_sha256="p", messages=_MESSAGES,
        output_config={"effort": "xhigh"}, tool=RATIONALE_TOOL,
    )
    argv = calls[0]["argv"]
    sent = json.loads(argv[argv.index("--json-schema") + 1])
    # Exactly one top-level property. This is the agent-loop fix, not formatting — see
    # `test_the_schema_has_exactly_one_top_level_property`.
    assert list(sent["properties"]) == [RATIONALE_RESULT_KEY]
    assert sent["required"] == [RATIONALE_RESULT_KEY]
    inner = sent["properties"][RATIONALE_RESULT_KEY]
    assert list(inner["properties"])[-1] == "verdict"
    assert inner["required"] == ["verdict"]
    assert inner["properties"]["verdict"]["enum"] == [
        "supported", "contradicted", "not_mentioned",
    ]
    assert argv[argv.index("--effort") + 1] == "xhigh"


def test_the_cache_entry_can_state_its_own_tool_name(tmp_path, fake_run) -> None:
    """A lesson from the RefChecker cache, applied in advance.

    There `tool_name` joined the key and was not persisted, so those entries cannot have
    their key recomputed from disk — which is exactly what
    `test_real_cached_responses_are_still_addressable` checks.
    """
    fake_run(_stdout())
    client = _client(tmp_path)
    client.call(
        item_id="i", prompt_condition=RATIONALE_CONDITION,
        sub_condition="effort_xhigh", prompt_sha256="p", messages=_MESSAGES,
        output_config={"effort": "xhigh"}, tool=RATIONALE_TOOL,
    )
    entries = list((tmp_path / "cache").rglob("*.json"))
    assert len(entries) == 1
    entry = json.loads(entries[0].read_text(encoding="utf-8"))
    assert entry["tool_name"] == RATIONALE_TOOL_NAME
    assert client.cache_key(
        item_id=entry["item_id"], prompt_condition=entry["prompt_condition"],
        sub_condition=entry["sub_condition"], prompt_sha256=entry["prompt_sha256"],
        system_prefix=entry.get("system_prefix") or "",
        tool_choice=entry["tool_choice"], send_tools=entry["send_tools"],
        tool_name=entry["tool_name"],
        # The tool's shape. Without it in the key, reshaping the
        # schema under an unchanged name re-serves the old shape's answers.
        tool_schema_sha=entry["tool_schema_sha"],
    ) == entry["cache_key"] == entries[0].stem
    assert entry["tool_schema_sha"] == rationale_schema_sha()


# =====================================================================================
# 3. an audit record is never a label
# =====================================================================================

def test_an_audit_record_naming_another_verdict_does_not_change_the_verdict() -> None:
    """The never-a-label rule, in the one place this arm could break it.

    The audit record legitimately says the words `not_mentioned` and `contradicted` while
    explaining why they were rejected. Only `verdict` decides.
    """
    body = _anthropic_body({
        "evidence_spans": ["the abstract reports a 2.1 C rise"],
        "searched_for": "no figure for sea level was found; not_mentioned was considered",
        "closest_other_verdict": "not_mentioned",
        "why_not_that_verdict": "it would be not_mentioned if the figure were absent",
        "verdict": "supported",
    })
    parsed = parse_response(
        body, allow_content_regex=False,
        schema=schema_for_tool(STRUCTURED_OUTPUT_TOOL_NAME),
    )
    assert parsed.ok and parsed.verdict == "supported"


def test_a_completely_missing_audit_record_still_yields_a_verdict() -> None:
    """The same rule: a formatting failure must never cost a produced verdict."""
    body = _anthropic_body({"verdict": "contradicted"})
    parsed = parse_response(
        body, allow_content_regex=False,
        schema=schema_for_tool(STRUCTURED_OUTPUT_TOOL_NAME),
    )
    assert parsed.ok and parsed.verdict == "contradicted"
    assert missing_parts(audit_record_from_input({"verdict": "contradicted"})) == \
        list(AUDIT_FIELDS)


def test_the_parser_default_is_untouched_by_any_of_this() -> None:
    assert SUBMIT_VERDICT.tool_name == "submit_verdict"
    assert SUBMIT_VERDICT.values == ("supported", "contradicted", "not_mentioned")


# =====================================================================================
# 4. tool_input_of — order and the CLI agent loop
# =====================================================================================

def test_tool_input_preserves_the_order_the_model_emitted() -> None:
    """`ParseResult.raw` sorts keys, which destroys exactly what we want to measure."""
    payload = {"candidate_claims": ["a"], "verdict": "supported"}
    got, n = tool_input_of(_anthropic_body(payload), STRUCTURED_OUTPUT_TOOL_NAME)
    assert list(got) == ["candidate_claims", "verdict"]
    assert n == 1


def test_tool_input_takes_the_last_resolving_block_like_the_parser_does() -> None:
    """A Claude Code turn can carry a malformed attempt then a correction.

    Measured live at `effort_xhigh` — the rung this arm runs on.
    """
    body = {
        "type": "message", "stop_reason": "tool_use", "content": [
            {"type": "thinking", "thinking": ""},
            {"type": "tool_use", "name": STRUCTURED_OUTPUT_TOOL_NAME,
             "input": {"$PARAMETER_NAME": {"verdict": "supported"}}},
            {"type": "tool_use", "name": STRUCTURED_OUTPUT_TOOL_NAME,
             "input": {"confidence": "high", "verdict": "supported"}},
        ],
    }
    got, n = tool_input_of(body, STRUCTURED_OUTPUT_TOOL_NAME)
    assert got == {"confidence": "high", "verdict": "supported"}
    assert n == 2, "the block count is the loop signal and must not be collapsed"


def test_tool_input_of_returns_nothing_when_there_is_no_tool_call() -> None:
    assert tool_input_of({"type": "message", "stop_reason": "end_turn", "content": []},
                         STRUCTURED_OUTPUT_TOOL_NAME) == (None, 0)


# =====================================================================================
# 5. compliance is a measurement
# =====================================================================================

def test_a_blank_or_empty_field_counts_as_missing_not_as_present() -> None:
    """"The model emitted the key and said nothing" is a miss, or the whole measurement
    is worthless."""
    record = {
        "evidence_spans": [],
        "candidate_claims": ["  "],
        "inference": ["a real step"],
        "searched_for": "",
        "why_this_verdict": "because the abstract states it",
        "closest_other_verdict": "not_mentioned",
        "why_not_that_verdict": None,
        "confidence": "high",
    }
    missing = missing_parts(record)
    assert missing == ["evidence_spans", "candidate_claims", "searched_for",
                       "why_not_that_verdict"]
    assert missing == [f for f in AUDIT_FIELDS if f in missing], "order must be stable"


def test_empty_evidence_spans_on_an_abstention_is_OBEDIENCE_not_a_miss() -> None:
    """Caught on the very first live probe call, and it matters.

    The prompt says: "If the verdict rests on the SOURCE being silent, leave this empty
    and use searched_for instead." Counting that as a miss would inflate the miss rate on
    exactly the abstention class the over-call check is about.
    """
    record = {"evidence_spans": [], "searched_for": "looked for 'Nevada'; not present"}
    assert "evidence_spans" not in missing_parts(record, "not_mentioned")
    # ...but it is expected when the verdict rests on something the SOURCE says.
    assert "evidence_spans" in missing_parts(record, "supported")


def test_searched_for_is_expected_only_on_an_abstention() -> None:
    """A clean `supported` verdict has nothing unfound, so demanding it invents misses."""
    record = {"searched_for": ""}
    assert "searched_for" not in missing_parts(record, "supported")
    assert "searched_for" in missing_parts(record, "not_mentioned")


def test_an_unparseable_verdict_expects_every_field() -> None:
    """With no verdict there is nothing to make a field conditional on, and silently
    excusing fields would be the more misleading default."""
    assert set(expected_fields(None)) == set(AUDIT_FIELDS)
    assert set(expected_fields("parse_failure")) == set(AUDIT_FIELDS)


def test_rationale_chars_counts_text_only() -> None:
    record = {"inference": ["abc", "de"], "why_this_verdict": "fg"}
    assert rationale_chars(record) == 7


@pytest.mark.parametrize("record,verdict,flag", [
    ({"closest_other_verdict": "supported"}, "supported", "runner_up_is_the_verdict"),
    ({"closest_other_verdict": "maybe"}, "supported", "runner_up_not_in_enum"),
    ({"searched_for": "  "}, "not_mentioned", "abstained_without_searching"),
    ({"evidence_spans": []}, "contradicted", "no_spans_but_not_abstaining"),
])
def test_each_coherence_flag_fires_on_its_own_defect(record, verdict, flag) -> None:
    assert coherence_flags(record, verdict)[flag] is True


def test_a_clean_record_trips_no_coherence_flag() -> None:
    record = {
        "evidence_spans": ["the abstract states a 2.1 C rise"],
        "searched_for": "no sea-level figure appears in the results section",
        "closest_other_verdict": "not_mentioned",
    }
    assert not any(coherence_flags(record, "supported").values())


def test_markup_leaking_into_a_field_is_detected() -> None:
    """Observed live, 1 of 40 items on the first smoke run.

    `</searched_for>` and `<parameter name="why_this_verdict">` ended up inside the
    `searched_for` value and `why_this_verdict` was swallowed. The record still parsed and
    still carried a valid verdict, so without this flag it would have looked like the
    model simply declining to fill a field.
    """
    leaked = {"searched_for": 'looked for X</searched_for>\n<parameter name="why_this_verdict">'}
    assert markup_leaked(leaked) is True
    assert coherence_flags(leaked, "not_mentioned")["markup_leaked_into_a_field"] is True


def test_a_less_than_sign_in_prose_is_NOT_markup() -> None:
    """The false positive an earlier draft of the marker list would have produced.

    Climate abstracts are full of "warming < 2 C", and flagging those as corrupt would
    have quietly discarded sound records.
    """
    fine = {"inference": ["the SOURCE reports warming < 2 C by 2100, and 5 < 7"],
            "why_this_verdict": "a > b and a < c"}
    assert markup_leaked(fine) is False


@pytest.mark.parametrize("span,verbatim", [
    ("a median rise of about 3.9 units", 1),          # exact
    ("a median  rise\nof about 3.9 units", 1),        # whitespace only — still a quote
    ("a median rise of roughly 3.9 units", 0),        # paraphrased — not a quote
])
def test_span_fidelity_normalises_whitespace_and_nothing_else(span, verbatim) -> None:
    """Measured at 88% (35/40) on the first smoke run against a prompt that says
    "quoted EXACTLY". A verifier locating spans by string search cannot find a paraphrase.
    """
    evidence = "In the strongest case the model gives a median rise of about 3.9 units."
    got = span_fidelity({"evidence_spans": [span]}, evidence)
    assert got == {"n_spans": 1, "n_spans_verbatim": verbatim, "span_check_ran": 1}


def test_span_fidelity_says_it_did_not_run_rather_than_reporting_zero() -> None:
    """A silent 0 would read as "the model invented every span"."""
    got = span_fidelity({"evidence_spans": ["x"]}, None)
    assert got["span_check_ran"] == 0 and got["n_spans"] == 1


def test_the_committed_prediction_row_carries_no_source_text() -> None:
    """The licence rule, enforced where it can actually be checked.

    An `evidence_spans` entry is a verbatim SOURCE quotation. It goes to the gitignored
    sidecar; the committed row gets counts, booleans and our own label values.
    """
    quote = "UNIQUE-VERBATIM-SOURCE-QUOTATION"
    record = {
        "evidence_spans": [quote],
        "candidate_claims": [quote],
        "inference": [quote],
        "searched_for": quote,
        "why_this_verdict": quote,
        "closest_other_verdict": "not_mentioned",
        "why_not_that_verdict": quote,
        "confidence": "high",
    }
    extras = prediction_extras(record, "supported",
                               emitted_key_order=list(record) + ["verdict"])
    assert quote not in json.dumps(extras)
    assert extras["n_evidence_spans"] == 1
    assert extras["rationale_chars"] == rationale_chars(record)
    assert extras["rationale_verdict_last"] is True
    assert extras["rationale_confidence"] == "high"


def test_verdict_last_is_none_when_the_order_was_not_observed() -> None:
    """A silent `False` would read as "the model put the verdict first", which is a
    different claim from "we could not tell"."""
    assert prediction_extras({}, "supported")["rationale_verdict_last"] is None


def test_the_sidecar_record_keeps_the_text_and_flags_the_gold_it_carries() -> None:
    record = {"evidence_spans": ["a quoted span"], "confidence": "low"}
    row = rationale_sidecar_record(
        item={"item_id": "climatecheck:test:claim0001:abs0000001",
              "benchmark": "climatecheck", "gold_3class": "supported"},
        record=record, verdict="not_mentioned", sub_condition="effort_xhigh",
        prompt_condition=RATIONALE_CONDITION, emitted_key_order=["evidence_spans"],
        n_tool_use_blocks=1, n_thinking_blocks=1,
    )
    assert row["rationale"] == record
    assert row["correct"] is False
    # Present for our analysis; a verifier run must project these out.
    assert row["gold_3class"] == "supported"


# =====================================================================================
# helpers — a self-contained fake CLI, so this file couples to no other test module
# =====================================================================================

def _spec():
    return get_model("claude-sonnet-5-cc")


def _client(tmp_path: Path, **kw: Any) -> ClaudeCLIClient:
    return ClaudeCLIClient(cache_dir=tmp_path / "cache", spec=_spec(),
                           min_interval_s=0.0, **kw)


def _anthropic_body(tool_input: dict[str, Any]) -> dict[str, Any]:
    return {
        "type": "message", "stop_reason": "tool_use",
        "content": [
            {"type": "thinking", "thinking": ""},
            {"type": "tool_use", "name": STRUCTURED_OUTPUT_TOOL_NAME,
             "input": tool_input},
        ],
    }


def _stdout(verdict: str = "supported") -> str:
    payload = {"confidence": "high", "verdict": verdict}
    lines = [
        json.dumps({"type": "assistant", "message": {"content": [
            {"type": "thinking", "thinking": ""},
            {"type": "tool_use", "id": "t1", "name": STRUCTURED_OUTPUT_TOOL_NAME,
             "input": payload},
        ]}}),
        json.dumps({"type": "result", "uuid": "u1", "is_error": False,
                    "structured_output": payload, "num_turns": 2,
                    "usage": {"input_tokens": 10, "output_tokens": 5},
                    "modelUsage": {"claude-sonnet-5": {
                        "inputTokens": 10, "cacheReadInputTokens": 0,
                        "cacheCreationInputTokens": 0, "outputTokens": 5}}}),
    ]
    return "\n".join(lines)


class _Done:
    def __init__(self, stdout: str) -> None:
        self.stdout, self.stderr, self.returncode = stdout, "", 0


@pytest.fixture()
def fake_run(monkeypatch):
    """Records every subprocess invocation and returns a canned CLI transcript."""
    calls: list[dict[str, Any]] = []

    def _install(stdout: str):
        def _run(argv, **kwargs):
            calls.append({"argv": argv, **kwargs})
            return _Done(stdout)
        monkeypatch.setattr("src.client_claude_cli.subprocess.run", _run)
        return calls

    return _install


@pytest.fixture(autouse=True)
def _fake_binary(monkeypatch):
    monkeypatch.setattr("src.client_claude_cli.shutil.which",
                        lambda name: r"C:\fake\claude.EXE")


# =============================================================================
# The agent-loop fix — the nesting, the cache-key fingerprint, and the parse path
#
# Everything below pins a behaviour that was measured, not
# reasoned about, and each one closes a way the fix could be silently undone.
# =============================================================================


def test_the_schema_has_exactly_one_top_level_property() -> None:
    """This is the agent-loop fix and it is load-bearing. Measured on the Claude Code CLI:

        flat, 9 top-level properties -> `$PARAMETER_NAME` placeholder on 24 of 32
          looped calls; 29/40 items looped; 3.1x the input tokens
        nested, 2 top-level (`verdict` + an audit object) -> still 5/5 looping
        nested, 1 top-level (this) -> placeholder 0/14, loop rate 21%,
          600-item input 7.28M -> ~4.01M

    Two was not enough. Anything that pulls `verdict` back to the top level reads
    like a tidy-up, passes every other test, and silently triples the input cost.
    """
    properties = RATIONALE_TOOL["function"]["parameters"]["properties"]
    assert list(properties) == [RATIONALE_RESULT_KEY]
    assert properties[RATIONALE_RESULT_KEY]["type"] == "object"
    # ...and all nine fields really are inside it, not split across both levels.
    assert set(_inner()["properties"]) == set(AUDIT_FIELDS) | {"verdict"}


def test_the_nested_schema_still_forbids_extra_properties_at_both_levels() -> None:
    """`additionalProperties: false` is what stops unvalidated model output reaching an
    artefact. Nesting added a second level, so there are now two places to lose it."""
    assert RATIONALE_TOOL["function"]["parameters"]["additionalProperties"] is False
    assert _inner()["additionalProperties"] is False


def test_unwrap_key_is_decided_STRUCTURALLY_not_by_identity() -> None:
    """A probe or a test builds its own copy of the tool. An `is RATIONALE_TOOL` check
    would return None for that copy — and None on a nested tool does not fail loudly, it
    reports "no verdict key" on a perfectly good answer.
    """
    copied = json.loads(json.dumps(RATIONALE_TOOL))
    assert copied is not RATIONALE_TOOL
    assert unwrap_key_for(copied) == RATIONALE_RESULT_KEY
    assert unwrap_key_for(RATIONALE_TOOL) == RATIONALE_RESULT_KEY
    # The default flat tool, and no tool at all, are both un-nested.
    assert unwrap_key_for(VERDICT_TOOL) is None
    assert unwrap_key_for(None) is None


def test_a_flat_tool_with_one_non_object_property_is_NOT_treated_as_nested() -> None:
    """The structural rule must not fire on a one-property tool whose property is a
    plain string — that is a flat tool with one field, not a wrapper."""
    flat_single = {"function": {"parameters": {"properties": {
        "verdict": {"type": "string", "enum": ["supported"]}}}}}
    assert unwrap_key_for(flat_single) is None


def test_the_parser_reads_the_verdict_THROUGH_the_wrapper() -> None:
    from src.parse import parse_response, schema_for_tool
    body = {"type": "message", "role": "assistant", "stop_reason": "tool_use",
            "content": [{"type": "tool_use", "name": "StructuredOutput",
                         "input": {RATIONALE_RESULT_KEY: {
                             "verdict": "contradicted", "confidence": "high"}}}]}
    parsed = parse_response(body, allow_content_regex=False,
                            schema=schema_for_tool("StructuredOutput",
                                                   unwrap_key=RATIONALE_RESULT_KEY))
    assert parsed.verdict == "contradicted"
    assert parsed.status == "tool_call"


def test_a_MISSING_wrapper_fails_loudly_and_names_the_wrapper() -> None:
    """Never a silent fallback to the flat read. If the wrapper is absent the request
    and the response disagree about their shape, and that must surface as a parse
    failure naming what was expected — not as a verdict pulled from the envelope."""
    from src.parse import parse_response, schema_for_tool
    body = {"type": "message", "role": "assistant", "stop_reason": "tool_use",
            "content": [{"type": "tool_use", "name": "StructuredOutput",
                         "input": {"verdict": "supported"}}]}
    parsed = parse_response(body, allow_content_regex=False,
                            schema=schema_for_tool("StructuredOutput",
                                                   unwrap_key=RATIONALE_RESULT_KEY))
    assert parsed.verdict is None
    assert RATIONALE_RESULT_KEY in parsed.detail


def test_the_audit_record_is_read_through_the_wrapper_too() -> None:
    from src.parse import tool_input_of
    inner = {"verdict": "supported", "confidence": "low", "searched_for": "x"}
    body = {"type": "message", "role": "assistant", "stop_reason": "tool_use",
            "content": [{"type": "tool_use", "name": "StructuredOutput",
                         "input": {RATIONALE_RESULT_KEY: inner}}]}
    payload, n_blocks = tool_input_of(body, "StructuredOutput",
                                      unwrap_key=RATIONALE_RESULT_KEY)
    assert payload == inner and n_blocks == 1
    assert audit_record_from_input(payload) == {"confidence": "low", "searched_for": "x"}


def test_the_schema_fingerprint_is_ABSENT_from_a_default_tool_key(tmp_path) -> None:
    """The additive-safety guarantee for this change. The key parts are NUL-joined, so
    appending unconditionally would move every key in the repo — ~4,000 cached responses
    across every Nemotron and Claude arm, days of quota — for arms that send no custom
    tool at all. An empty fingerprint must append nothing.
    """
    client = _client(tmp_path)
    common = dict(item_id="i", prompt_condition="A", sub_condition="effort_high",
                  prompt_sha256=CONDITION_A_SHA256)
    assert client.cache_key(**common) == client.cache_key(**common, tool_schema_sha="")


def test_a_schema_EDIT_moves_the_ar_key_and_only_the_ar_key(tmp_path) -> None:
    """The other half: a changed shape must invalidate itself, or a stale cached answer
    is served as fresh — same tool name, same prompt, same arm, a
    reshaped schema, and 41 cached entries that would have been re-served unchanged.
    """
    client = _client(tmp_path)
    common = dict(item_id="i", prompt_condition=RATIONALE_CONDITION,
                  sub_condition="effort_xhigh", prompt_sha256="p",
                  tool_name=RATIONALE_TOOL_NAME)
    now = client.cache_key(**common, tool_schema_sha=rationale_schema_sha())
    was = client.cache_key(**common, tool_schema_sha="")
    assert now != was, "a reshaped schema must not resolve to the old shape's answers"
    other = client.cache_key(**common, tool_schema_sha="deadbeefcafe")
    assert len({now, was, other}) == 3


def test_the_fingerprint_follows_CONTENT_not_dict_literal_order() -> None:
    """Reordering two properties is not a different request and must not cost a re-run.
    `sort_keys=True` is what makes that true; this pins it."""
    import hashlib
    params = RATIONALE_TOOL["function"]["parameters"]
    reordered = {"additionalProperties": params["additionalProperties"],
                 "required": params["required"], "properties": params["properties"],
                 "type": params["type"]}
    expected = hashlib.sha256(json.dumps(
        reordered, sort_keys=True, separators=(",", ":")).encode("utf-8")).hexdigest()[:12]
    assert rationale_schema_sha() == expected


# ---------------------------------------------------------------------------------
# the tool name the response carries, which is not the spec's constant
# ---------------------------------------------------------------------------------
class TestResponseToolNameOnHttpRoutes:
    """Conditions AR and AC were unrunnable on every OpenRouter model before this fix.

    `ModelSpec.verdict_tool_name` answers *"what does this transport call the tool"*.
    That is a constant only on a transport that renames — the Claude Code CLI delivers
    every `--json-schema` tool as `StructuredOutput` whatever the schema calls itself,
    which is why AR's 600 Sonnet items parsed cleanly and the defect hid.

    An HTTP route does not rename: a forced `tool_choice` returns under the name we
    asked for. So on OpenRouter, AR's response carries `submit_verdict_with_rationale`
    while the parser was told to look for `submit_verdict`, and every item recorded a
    parse failure — with a perfectly good, in-enum verdict sitting in the body.
    """

    def test_a_default_arm_is_unchanged_on_every_route(self) -> None:
        """The no-op guarantee: `tool is None` is every arm without an audit record."""
        from src.run import _response_tool_name

        for key in ("nemotron", "nemotron-super", "gemma-free", "claude-sonnet-5",
                    "claude-sonnet-5-cc", "claude-opus-5-cc", "claude-sonnet-5-5-cc",
                    "claude-opus-5-5-cc"):
            spec = get_model(key)
            assert _response_tool_name(spec, None) == spec.verdict_tool_name

    def test_an_http_route_matches_the_tool_actually_sent(self) -> None:
        from src.run import _response_tool_name

        spec = get_model("nemotron")
        assert spec.provider_api == "openrouter"
        assert _response_tool_name(spec, RATIONALE_TOOL) == RATIONALE_TOOL_NAME
        # ...and that is not what the spec says, which is the whole bug.
        assert _response_tool_name(spec, RATIONALE_TOOL) != spec.verdict_tool_name

    def test_the_cli_route_still_matches_the_name_the_cli_renames_to(self) -> None:
        """The CLI branch must not follow the sent tool — it renames everything."""
        from src.run import _response_tool_name

        spec = get_model("claude-sonnet-5-cc")
        assert spec.provider_api == "claude_cli"
        assert _response_tool_name(spec, RATIONALE_TOOL) == STRUCTURED_OUTPUT_TOOL_NAME
        assert _response_tool_name(spec, RATIONALE_TOOL) == spec.verdict_tool_name

    def test_the_critic_tool_is_resolved_the_same_way(self) -> None:
        from src.critic import CRITIC_TOOL, CRITIC_TOOL_NAME
        from src.run import _response_tool_name

        assert _response_tool_name(get_model("nemotron"), CRITIC_TOOL) == CRITIC_TOOL_NAME
        assert (_response_tool_name(get_model("claude-sonnet-5-cc"), CRITIC_TOOL)
                == STRUCTURED_OUTPUT_TOOL_NAME)

    def test_the_real_openrouter_body_now_parses(self) -> None:
        """The regression, built from the shape a live probe returned.

        A forced call to `submit_verdict_with_rationale`, nested under `result`, with
        `verdict` the only key the model chose to emit — Nemotron fills `required` and
        nothing else. The verdict is good; only our lookup was wrong.
        """
        from src.run import _response_tool_name

        body = {
            "choices": [{
                "finish_reason": "tool_calls",
                "message": {
                    "role": "assistant", "content": "",
                    "reasoning": "…the source is silent on Nevada…",
                    "tool_calls": [{
                        "function": {
                            "name": RATIONALE_TOOL_NAME,
                            "arguments": json.dumps(
                                {RATIONALE_RESULT_KEY: {"verdict": "not_mentioned"}}),
                        },
                    }],
                },
            }],
        }
        spec = get_model("nemotron")

        # Before the fix: the spec's constant finds nothing and the verdict is lost.
        stale = parse_response(body, allow_content_regex=False, schema=schema_for_tool(
            spec.verdict_tool_name, unwrap_key=unwrap_key_for(RATIONALE_TOOL)))
        assert stale.verdict is None
        assert "no tool call named 'submit_verdict'" in (stale.detail or "")

        # After: the verdict is read, in-enum, off the same body.
        good = parse_response(body, allow_content_regex=False, schema=schema_for_tool(
            _response_tool_name(spec, RATIONALE_TOOL),
            unwrap_key=unwrap_key_for(RATIONALE_TOOL)))
        assert good.verdict == "not_mentioned"
        assert good.ok and not good.is_parse_failure

    def test_an_empty_audit_record_is_still_a_verdict_never_missing_data(self) -> None:
        """`required` is `["verdict"]`, so a record the
        model declined to fill is a compliance measurement of zero — never a parse
        failure, never a truncation, and never a reason to drop the row.
        """
        from src.run import _response_tool_name

        body = {"choices": [{"finish_reason": "tool_calls", "message": {
            "role": "assistant", "content": "", "reasoning": "…",
            "tool_calls": [{"function": {
                "name": RATIONALE_TOOL_NAME,
                "arguments": json.dumps(
                    {RATIONALE_RESULT_KEY: {"verdict": "supported"}})}}]}}]}
        spec = get_model("nemotron")
        parsed = parse_response(body, allow_content_regex=False, schema=schema_for_tool(
            _response_tool_name(spec, RATIONALE_TOOL),
            unwrap_key=unwrap_key_for(RATIONALE_TOOL)))
        assert parsed.verdict == "supported"
        assert not parsed.is_truncation

        tool_input, _ = tool_input_of(
            body, _response_tool_name(spec, RATIONALE_TOOL),
            unwrap_key=unwrap_key_for(RATIONALE_TOOL))
        assert audit_record_from_input(tool_input) == {}
        assert set(missing_parts({}, "supported")) == set(expected_fields("supported"))


class TestNoReasoningSidecarFlag:
    """`--no-reasoning-sidecar` skips the file and nothing else.

    The distinction it must preserve: not writing the chain is not the same as not
    generating it. The arm still sends `exclude: false`, so `reasoning_tokens` and
    `reasoning_chars` are unchanged on every prediction row and the reasoning-disabled check is
    answered exactly as before.
    """

    def test_the_flag_exists_and_defaults_to_writing(self, capsys) -> None:
        import inspect
        from src.run import _main, run

        assert inspect.signature(run).parameters[
            "write_reasoning_sidecar"].default is True

        with pytest.raises(SystemExit):
            _main(["--help"])
        help_text = capsys.readouterr().out
        assert "--no-reasoning-sidecar" in help_text
        # The help must say it is the file only, or someone will read it as
        # `exclude: true` and silently change what the arm is.
        assert "request is unchanged" in help_text

    def test_it_does_not_touch_the_arm_the_baselines_ran(self) -> None:
        """The guarantee that makes the AR-vs-A comparison legitimate."""
        sub = get_model("nemotron").sub_conditions["reasoning_max"]
        assert sub.reasoning == {"effort": "max", "exclude": False}
        assert sub.max_tokens == 65536


class TestPerRouteSchemaShape:
    """The two routes want opposite envelopes, and each is right about its own.

    Neither shape can be made global. Flat costs the Claude CLI 3.1x the input to
    an agent loop; nested gets no audit record out of an HTTP route at all
    (0/8 fields on 37/37 live nested items).
    """

    def test_the_claude_cli_route_still_gets_the_nested_tool(self) -> None:
        """The agent-loop regression guard. Sonnet's 600 AR rows depend on this."""
        from src.rationale import rationale_tool_for

        for key in ("claude-sonnet-5-cc", "claude-opus-5-cc", "claude-sonnet-5-5-cc",
                    "claude-opus-5-5-cc"):
            assert rationale_tool_for(get_model(key)) is RATIONALE_TOOL

    def test_an_http_route_gets_the_flat_tool(self) -> None:
        from src.rationale import RATIONALE_TOOL_FLAT, rationale_tool_for

        for key in ("nemotron", "nemotron-super", "gemma-free"):
            assert rationale_tool_for(get_model(key)) is RATIONALE_TOOL_FLAT

    def test_the_nested_tool_is_unchanged(self) -> None:
        """The agent-loop pin: still exactly one top-level property, still `result`."""
        params = RATIONALE_TOOL["function"]["parameters"]
        assert list(params["properties"]) == [RATIONALE_RESULT_KEY]
        assert params["required"] == [RATIONALE_RESULT_KEY]
        assert params["properties"][RATIONALE_RESULT_KEY]["required"] == ["verdict"]

    def test_flat_demands_all_nine_fields(self) -> None:
        """The verdict-only `required` rule is deliberately set aside on the HTTP route, and only there.

        Flattening alone was tried first to keep the rule intact and was measured
        unreliable — 8/8 fields on two items, bare `{"verdict": ...}` on two others.
        The model fills what the schema demands, not what the prompt asks for.
        See RATIONALE_TOOL_FLAT for the measurements and
        for the missing-data risk this accepts.
        """
        from src.rationale import ALL_RESULT_FIELDS, RATIONALE_TOOL_FLAT

        params = RATIONALE_TOOL_FLAT["function"]["parameters"]
        assert params["required"] == list(ALL_RESULT_FIELDS)
        assert len(params["required"]) == 9
        assert "verdict" in params["required"]
        assert params["additionalProperties"] is False

    def test_the_demand_cannot_drift_from_what_the_schema_offers(self) -> None:
        """`required` is derived from the properties, never typed out a second time."""
        from src.rationale import RATIONALE_TOOL_FLAT

        params = RATIONALE_TOOL_FLAT["function"]["parameters"]
        assert set(params["required"]) == set(params["properties"])

    def test_the_claude_route_keeps_required_verdict_only(self) -> None:
        """The verdict-only `required` guarantee survives where it was measured — Sonnet's 600 AR rows
        and 600 AC rows must not be touched by a fix for a different transport.
        """
        inner = RATIONALE_TOOL["function"]["parameters"]["properties"][
            RATIONALE_RESULT_KEY]
        assert inner["required"] == ["verdict"]

    def test_both_shapes_ask_for_exactly_the_same_nine_fields(self) -> None:
        """Only the envelope may differ — never what is asked for."""
        from src.rationale import RATIONALE_TOOL_FLAT

        nested = RATIONALE_TOOL["function"]["parameters"]["properties"][
            RATIONALE_RESULT_KEY]["properties"]
        flat = RATIONALE_TOOL_FLAT["function"]["parameters"]["properties"]
        assert flat is nested, "shared by reference — two copies would drift"
        assert list(flat) == list(AUDIT_FIELDS) + ["verdict"]

    def test_both_shapes_share_the_tool_name(self) -> None:
        from src.rationale import RATIONALE_TOOL_FLAT

        assert (RATIONALE_TOOL_FLAT["function"]["name"]
                == RATIONALE_TOOL["function"]["name"] == RATIONALE_TOOL_NAME)

    def test_the_parser_follows_the_shape_automatically(self) -> None:
        """`unwrap_key_for` is structural, so no call site needs to know which is which."""
        from src.rationale import RATIONALE_TOOL_FLAT

        assert unwrap_key_for(RATIONALE_TOOL) == RATIONALE_RESULT_KEY
        assert unwrap_key_for(RATIONALE_TOOL_FLAT) is None

    def test_a_flat_body_parses_and_yields_the_whole_record(self) -> None:
        """The shape the live probe returned: nine keys, no wrapper."""
        from src.run import _response_tool_name
        from src.rationale import RATIONALE_TOOL_FLAT

        emitted = {f: (["x"] if f in {"evidence_spans", "candidate_claims",
                                      "inference"} else "x")
                   for f in AUDIT_FIELDS}
        emitted["closest_other_verdict"] = "contradicted"
        emitted["confidence"] = "high"
        emitted["verdict"] = "not_mentioned"
        body = {"choices": [{"finish_reason": "tool_calls", "message": {
            "role": "assistant", "content": "",
            "tool_calls": [{"function": {"name": RATIONALE_TOOL_NAME,
                                         "arguments": json.dumps(emitted)}}]}}]}
        spec = get_model("nemotron")
        name = _response_tool_name(spec, RATIONALE_TOOL_FLAT)
        uk = unwrap_key_for(RATIONALE_TOOL_FLAT)

        parsed = parse_response(body, allow_content_regex=False,
                                schema=schema_for_tool(name, unwrap_key=uk))
        assert parsed.verdict == "not_mentioned"

        tool_input, _ = tool_input_of(body, name, unwrap_key=uk)
        record = audit_record_from_input(tool_input)
        assert set(record) == set(AUDIT_FIELDS)
        assert missing_parts(record, "not_mentioned") == []
