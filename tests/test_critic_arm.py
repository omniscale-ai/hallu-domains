"""Condition `AC` — the second-pass critic arm.

Three halves, and the first two matter more than the third:

1. **The gold label cannot reach the critic.** This is the only thing the arm's
   validity rests on: a verifier handed the gold label is not checking anything. Two
   tests cover it from opposite directions — one proves the rendered prompt is unchanged
   when the withheld fields change, the other proves an *unrecognised* field stops the
   run instead of riding along.
2. **Nothing existing moved.** Conditions A, AR and RC still hash to what every
   committed manifest records, the shared verdict tool object is not mutated, and a default request
   still hashes to the same cache key.
3. The new arm does what it claims: schema shape, cache separation, a partial audit
   record handled without crashing, and the rule that the label is always the answer.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import pytest

from src.client import VERDICT_TOOL
from src.client_claude_cli import STRUCTURED_OUTPUT_TOOL_NAME, ClaudeCLIClient
from src.critic import (
    CRITIC_CONDITION, CRITIC_RESULT_KEY, CRITIC_SYSTEM_FILE, CRITIC_TOOL,
    CRITIC_TOOL_NAME, CRITIC_USER_FILE, CriticInputError, SIDECAR_NOT_SHOWN,
    SIDECAR_SHOWN, SIDECAR_WITHHELD, assert_sidecar_fields_classified, cache_item_id,
    critic_schema_sha, first_pass_blocks, first_pass_fingerprint, first_pass_view,
    load_first_pass, prediction_extras, render_audit_record, run_id_of_predictions,
    sidecar_for_predictions,
)
from src.models import get_model
from src.parse import SUBMIT_VERDICT, parse_response, schema_for_tool, tool_input_of
from src.prompting import (
    PromptError, available_conditions, build_user_message, load_prompt_set,
    load_refchecker_prompts,
)
from src.rationale import (
    AUDIT_FIELDS, RATIONALE_CONDITION, RATIONALE_TOOL, rationale_sidecar_record,
    unwrap_key_for,
)

REPO = Path(__file__).resolve().parents[1]

#: The literal the whole additive claim rests on. Every committed manifest from
#: `20260802T172009Z` onward records this as `prompt_sha256`, and both 600-item Claude
#: pilots were run against it.
CONDITION_A_SHA256 = "23629de41e0eb34b05618abd2b73336b80728f7fc82f6094f87b9d3e073c0fee"

#: Condition AR's, recorded in six committed manifests.
CONDITION_AR_SHA256 = "4136a18ada0d0a43d84cf6888d2b1834df7c0bc26412d2eb61aa18e48da72c6f"


def _record(**overrides: Any) -> dict[str, Any]:
    """A complete audit record, in the shape `src.rationale` writes."""
    record = {
        "evidence_spans": ["the SOURCE says X", "and also Y"],
        "candidate_claims": ["the CANDIDATE asserts X"],
        "inference": ["X follows from the first span"],
        "searched_for": "looked for Z in the results section; absent",
        "why_this_verdict": "every claim is accounted for by span 1",
        "closest_other_verdict": "not_mentioned",
        "why_not_that_verdict": "the SOURCE would have had to be silent about X",
        "confidence": "high",
    }
    record.update(overrides)
    return record


def _sidecar(**overrides: Any) -> dict[str, Any]:
    """One sidecar row, exactly as `rationale_sidecar_record` emits it."""
    row = rationale_sidecar_record(
        item={"item_id": "climatecheck:test:claim0001:abs0001",
              "benchmark": "climatecheck", "gold_3class": "supported"},
        record=_record(),
        verdict="supported",
        sub_condition="effort_xhigh",
        prompt_condition=RATIONALE_CONDITION,
        emitted_key_order=["verdict", *AUDIT_FIELDS],
        n_tool_use_blocks=1,
        n_thinking_blocks=1,
        evidence="the SOURCE says X and also Y",
    )
    row.update(overrides)
    return row


def _view(**overrides: Any):
    return first_pass_view(_sidecar(**overrides), first_pass_run_id="RUN")


# =====================================================================================
# 1. The gold label cannot reach the critic
# =====================================================================================

def test_the_gold_label_cannot_reach_the_prompt() -> None:
    """The test this arm exists or fails on.

    `rationale_sidecar_record`'s own docstring says `gold_3class` and `correct` "must be
    projected out before any second-pass verifier is shown this file. A verifier handed
    the gold label is not checking anything."

    Proved the strong way rather than by inspecting a denylist: two sidecar rows that
    differ only in the withheld fields must render **byte-identical** prompt blocks and
    the same cache fingerprint. Nothing derived from gold can survive that, whatever
    route it took through the projection.
    """
    right = _sidecar(gold_3class="supported", correct=True)
    wrong = _sidecar(gold_3class="contradicted", correct=False)
    assert right != wrong, "the fixtures must actually differ, or this proves nothing"

    blocks_right = first_pass_blocks(first_pass_view(right, first_pass_run_id="R"))
    blocks_wrong = first_pass_blocks(first_pass_view(wrong, first_pass_run_id="R"))
    assert blocks_right == blocks_wrong
    assert first_pass_fingerprint(blocks_right) == first_pass_fingerprint(blocks_wrong)

    # And belt-and-braces on the rendered text itself: neither gold value appears in a
    # position that could disclose it. (`supported` legitimately appears as the prior
    # verdict, which the critic is meant to see — hence comparing the two renders above
    # rather than grepping for a word that is also a legitimate value.)
    assert "contradicted" not in blocks_wrong["prior_verdict"]


def test_an_unclassified_sidecar_field_stops_the_run() -> None:
    """The guard a denylist cannot give.

    Barring `gold_3class` and `correct` by name protects against today's fields and
    nothing else. A `gold_binary` added to the sidecar tomorrow would sail through a
    denylist and into the prompt. So an unrecognised key is refused — before the manifest
    is written and before a single call — and the message names the key.
    """
    row = _sidecar()
    row["gold_binary"] = 1
    with pytest.raises(CriticInputError, match="gold_binary"):
        assert_sidecar_fields_classified(row)
    with pytest.raises(CriticInputError, match="never classified"):
        first_pass_view(row, first_pass_run_id="R")


def test_every_field_the_sidecar_writes_today_is_classified() -> None:
    """The live sidecar shape and this module's three sets must agree exactly.

    Failing in *this* direction means a field was classified that no longer exists —
    harmless, but it makes the classification a stale document rather than a live one.
    """
    written = set(_sidecar())
    classified = set(SIDECAR_SHOWN) | set(SIDECAR_WITHHELD) | set(SIDECAR_NOT_SHOWN)
    assert written == classified


def test_the_three_classification_sets_are_disjoint() -> None:
    """A field in two sets would make "is this shown?" depend on lookup order."""
    shown, withheld, hidden = (set(SIDECAR_SHOWN), set(SIDECAR_WITHHELD),
                               set(SIDECAR_NOT_SHOWN))
    assert shown & withheld == set()
    assert shown & hidden == set()
    assert withheld & hidden == set()
    assert withheld == {"gold_3class", "correct"}


def test_a_gold_derived_key_hidden_INSIDE_the_record_is_dropped_too() -> None:
    """The record is re-filtered to AUDIT_FIELDS, so the leak cannot move one level down.

    `assert_sidecar_fields_classified` checks the row's top level. A field smuggled into
    `rationale` would pass that check; this is the second, independent guard.
    """
    row = _sidecar(rationale=_record(gold_3class="contradicted", correct=False))
    view = first_pass_view(row, first_pass_run_id="R")
    assert set(view.audit_record) <= set(AUDIT_FIELDS)
    rendered = render_audit_record(view)
    assert "gold_3class" not in rendered
    assert "correct" not in rendered


def test_the_view_carries_only_what_the_critic_may_see() -> None:
    """`FirstPassView` is a construction, not a filtered copy — pin its whole surface."""
    view = _view()
    assert set(vars(view)) == {
        "item_id", "prior_verdict", "audit_record", "prior_confidence",
        "first_pass_run_id",
    }
    assert view.prior_verdict == "supported"
    assert view.prior_confidence == "high"


# =====================================================================================
# 2. Nothing existing moved
# =====================================================================================

def test_condition_a_prompt_hashes_exactly_as_it_always_has() -> None:
    """Adding AC meant editing `_CONDITIONS` and `build_user_message`, both of which A
    reads. A stray edit to either would orphan every cached A response."""
    assert load_prompt_set("A").prompt_sha256 == CONDITION_A_SHA256


def test_condition_ar_prompt_hashes_exactly_as_it_always_has() -> None:
    """AR runs resume off this hash. If it moves, their cache is orphaned and every
    finished item is re-called at full price."""
    assert load_prompt_set(RATIONALE_CONDITION).prompt_sha256 == CONDITION_AR_SHA256


def test_the_refchecker_stage_hashes_are_unmoved() -> None:
    """Condition RC's prompts live in the same module and hash through the same helper.

    Pinned as literals for the same reason A's is: a stage hash is a cache-key component,
    and four completed wrapper runs address ~1,300 cached responses through these.
    """
    prompts = load_refchecker_prompts("triplet")
    assert prompts.extract_sha256 == (
        "3a35434f1e484b61861e1f8be65d6a091f441d8c24708cbb0006c4a1c8e85ed5")
    assert prompts.check_joint_sha256 == (
        "2264e4096491aeb718c8df88c3eff193ce1ea1dcf6f8d6330f44db5c177a7586")
    assert prompts.check_joint_context_sha256 == (
        "3b188e229279e6da46dec498cd7f235ed9ed65f318d3e43d8fc7c67d9383cb86")


def test_the_extra_parameter_changes_nothing_when_omitted() -> None:
    """`build_user_message` has an optional parameter. Every older caller omits it, so the
    rendering has to be byte-identical — which is what keeps A / AR / RC addressable.

    Checked both branches: with a QUERY and without, the second being every ClimateCheck
    item and the one the block-omission rule is about.
    """
    template = load_prompt_set("A").user_template
    for query in ("Who discovered penicillin?", None):
        assert build_user_message(template, evidence="E", candidate="C", query=query) == \
            build_user_message(template, evidence="E", candidate="C", query=query,
                               extra=None)
        # An empty mapping is falsy and must take the same path as None.
        assert build_user_message(template, evidence="E", candidate="C", query=query) == \
            build_user_message(template, evidence="E", candidate="C", query=query,
                               extra={})


def test_the_shared_section_7_3_tool_is_not_mutated() -> None:
    """Three schemas share the verdict property by reference. Mutating it here
    would silently change every Nemotron, Gemma, Anthropic and AR request at once."""
    params = VERDICT_TOOL["function"]["parameters"]
    assert VERDICT_TOOL["function"]["name"] == "submit_verdict"
    assert sorted(params["properties"]) == ["verdict"]
    assert params["required"] == ["verdict"]
    assert params["additionalProperties"] is False
    assert params["properties"]["verdict"]["enum"] == [
        "supported", "contradicted", "not_mentioned",
    ]


def test_the_critic_schema_shares_the_verdict_property_by_reference() -> None:
    """The anti-drift guarantee is extended to a third schema, not weakened."""
    shared = VERDICT_TOOL["function"]["parameters"]["properties"]["verdict"]
    critic = CRITIC_TOOL["function"]["parameters"]["properties"][CRITIC_RESULT_KEY]
    assert critic["properties"]["verdict"] is shared
    # ...and it is the same object the AR schema shares, so all three move together.
    rationale = RATIONALE_TOOL["function"]["parameters"]["properties"]["result"]
    assert rationale["properties"]["verdict"] is critic["properties"]["verdict"]


def test_schema_for_tool_still_returns_the_shared_singleton_for_the_default() -> None:
    """`unwrap_key` defaults to None, so every older caller gets the same object."""
    assert schema_for_tool("submit_verdict") is SUBMIT_VERDICT


def test_the_ac_system_prompt_contains_section_7_1_byte_for_byte() -> None:
    """The critic must mark against the same three verdict definitions the first pass
    answered on. Appending guarantees that; rewriting would silently change the rubric."""
    assert load_prompt_set(CRITIC_CONDITION).system.startswith(load_prompt_set("A").system)


def test_the_ac_user_template_starts_from_condition_as_own() -> None:
    """SOURCE / QUERY / CANDIDATE must render byte-identically to what the first pass
    was shown, or the critic is reviewing a differently-presented item."""
    assert load_prompt_set(CRITIC_CONDITION).user_template.startswith(
        load_prompt_set("A").user_template)


def test_available_conditions_is_a_closed_set() -> None:
    """The set grows whenever a condition is added (BR, UN, AL, AN, ARN, ACN and BRN
    came after AC) — the intended
    maintenance of a closed set, spelled out in `test_rationale_arm`'s copy of this
    assertion. Still exact equality, so it still fires on a condition added silently."""
    from src.briefs import BRIEF_CONDITION
    from src.prompting import LENIENT_CONDITION, LENIENT_LIST_CONDITION
    from src.unsure import UNSURE_CONDITION

    assert set(available_conditions()) == {
        "A", RATIONALE_CONDITION, CRITIC_CONDITION, BRIEF_CONDITION,
        UNSURE_CONDITION, LENIENT_CONDITION, LENIENT_LIST_CONDITION, "ARN", "ACN", "BRN"}


# =====================================================================================
# 3. The new arm
# =====================================================================================

def test_the_critic_schema_has_exactly_one_top_level_property() -> None:
    """The measured fix for the CLI's agent loop, inherited deliberately. On the Claude Code
    CLI a flat multi-property schema made the model emit its own `$PARAMETER_NAME`
    placeholder on 29 of 40 items at 3.1x the input tokens, and two top-level properties
    still looped 5/5.

    Pulling `verdict` back to the top level reads like a tidy-up, passes every other
    test here, and silently triples the input cost of the run.
    """
    params = CRITIC_TOOL["function"]["parameters"]
    assert list(params["properties"]) == [CRITIC_RESULT_KEY]
    assert params["properties"][CRITIC_RESULT_KEY]["type"] == "object"
    assert params["required"] == [CRITIC_RESULT_KEY]
    assert params["additionalProperties"] is False


def test_required_is_the_verdict_alone() -> None:
    """Nothing about the critic's bookkeeping may turn a produced verdict into missing
    data, and a longer `required` list gives the CLI's retry loop more to fail on. So `prior_verdict_correct` is a measurement, not a guarantee."""
    inner = CRITIC_TOOL["function"]["parameters"]["properties"][CRITIC_RESULT_KEY]
    assert inner["required"] == ["verdict"]
    assert set(inner["properties"]) == {"prior_verdict_correct", "verdict"}
    assert inner["properties"]["prior_verdict_correct"]["type"] == "boolean"
    assert inner["additionalProperties"] is False


def test_the_verdict_is_read_by_the_ordinary_parser_with_no_special_case() -> None:
    """The whole reason the critic emits a final label rather than only a boolean: no
    code path anywhere has to reconstruct a verdict from `prior_verdict_correct`."""
    body = {
        "type": "message", "stop_reason": "tool_use",
        "content": [{"type": "tool_use", "name": STRUCTURED_OUTPUT_TOOL_NAME,
                     "input": {CRITIC_RESULT_KEY: {"prior_verdict_correct": False,
                                                   "verdict": "contradicted"}}}],
    }
    parsed = parse_response(body, allow_content_regex=False, schema=schema_for_tool(
        STRUCTURED_OUTPUT_TOOL_NAME, unwrap_key=unwrap_key_for(CRITIC_TOOL)))
    assert parsed.ok and parsed.verdict == "contradicted"


def test_unwrap_key_for_recognises_the_critic_tool_structurally() -> None:
    """Recognition is by shape, never by identity — a probe or a test builds its own
    copy, and returning None for a nested tool reports "no verdict" on a good answer."""
    assert unwrap_key_for(CRITIC_TOOL) == CRITIC_RESULT_KEY
    assert unwrap_key_for(json.loads(json.dumps(CRITIC_TOOL))) == CRITIC_RESULT_KEY
    assert unwrap_key_for(VERDICT_TOOL) is None
    assert unwrap_key_for(None) is None


def test_a_partial_audit_record_renders_without_crashing_or_inventing_content() -> None:
    """Partial records are an expected shape, not a defect: `required` was
    ["verdict"] alone on the AR schema, and `searched_for` is genuinely absent on 8 of
    the first 173 live rows — every one a supported/contradicted verdict where the AR
    prompt does not ask for it.

    Absence is stated, never dropped and never filled in: the critic must be able to tell
    "the first pass had nothing to say here" from "this arm does not collect that".
    """
    record = _record()
    del record["searched_for"]
    record["evidence_spans"] = []
    record["why_this_verdict"] = "   "
    view = first_pass_view(_sidecar(rationale=record), first_pass_run_id="R")
    rendered = render_audit_record(view)
    for name in AUDIT_FIELDS:
        assert f"{name}:" in rendered, name
    assert rendered.count("<not provided by the first pass>") == 3
    # Nothing was fabricated to fill the gap.
    assert "searched_for:\n  <not provided by the first pass>" in rendered


def test_an_empty_audit_record_still_renders_every_heading() -> None:
    """The degenerate case: a sidecar row whose record is missing entirely."""
    view = first_pass_view(_sidecar(rationale={}), first_pass_run_id="R")
    rendered = render_audit_record(view)
    assert rendered.count("<not provided by the first pass>") == len(AUDIT_FIELDS)
    assert view.prior_confidence is None


def test_the_record_renders_in_schema_order_not_emitted_order() -> None:
    """Emission order was measured to carry no meaning on this transport (verdict
    was emitted last on 0 of 40). Rendering in emitted order would show the critic an
    artefact of the first pass's generation as though it were information."""
    record = dict(reversed(list(_record().items())))
    rendered = render_audit_record(first_pass_view(
        _sidecar(rationale=record), first_pass_run_id="R"))
    positions = [rendered.index(f"{name}:") for name in AUDIT_FIELDS]
    assert positions == sorted(positions)


def test_a_parse_failure_prior_verdict_is_refused() -> None:
    """There is no prior verdict to review. Missing data is not a decision."""
    with pytest.raises(CriticInputError, match="not one of"):
        first_pass_view(_sidecar(pred_3class="parse_failure"), first_pass_run_id="R")


def test_the_two_first_pass_files_must_agree_about_the_verdict() -> None:
    """Both are written from one parse of one response, so a disagreement means the two
    files come from different runs — refused rather than resolved in favour of either."""
    with pytest.raises(CriticInputError, match="different runs"):
        first_pass_view(_sidecar(), first_pass_run_id="R",
                        prediction_verdict="contradicted")
    # Agreement is silent.
    first_pass_view(_sidecar(), first_pass_run_id="R", prediction_verdict="supported")


# --- the cache ------------------------------------------------------------------

def test_the_first_pass_joins_the_cache_key(tmp_path) -> None:
    """The six cache-key components are all identical whichever AR run is paired against, so
    without this a re-pairing would re-serve critic answers written about a different
    audit record — the cache permanence bug, looking exactly like the critic being stable.
    """
    one = first_pass_blocks(_view())
    two = first_pass_blocks(_view(rationale=_record(confidence="low")))
    assert first_pass_fingerprint(one) != first_pass_fingerprint(two)

    client = _client(tmp_path)
    base = dict(prompt_condition=CRITIC_CONDITION, sub_condition="effort_xhigh",
                prompt_sha256="p", tool_choice="structured_output_schema",
                tool_name=CRITIC_TOOL_NAME)
    key_one = client.cache_key(
        item_id=cache_item_id("i", first_pass_fingerprint(one)), **base)
    key_two = client.cache_key(
        item_id=cache_item_id("i", first_pass_fingerprint(two)), **base)
    assert key_one != key_two


def test_a_critic_response_can_never_be_served_to_an_a_or_ar_request(tmp_path) -> None:
    """Four independent separators — condition, prompt hash, tool name and tool schema.
    Any one alone would do; the test is that no pair of arms collides on all four."""
    client = _client(tmp_path)
    shared = dict(item_id="i", sub_condition="effort_xhigh",
                  tool_choice="structured_output_schema")
    keys = {
        "A": client.cache_key(prompt_condition="A", prompt_sha256=CONDITION_A_SHA256,
                              **shared),
        "AR": client.cache_key(prompt_condition=RATIONALE_CONDITION,
                               prompt_sha256=CONDITION_AR_SHA256,
                               tool_name="submit_verdict_with_rationale",
                               tool_schema_sha="aaaaaaaaaaaa", **shared),
        "AC": client.cache_key(
            prompt_condition=CRITIC_CONDITION,
            prompt_sha256=load_prompt_set(CRITIC_CONDITION).prompt_sha256,
            tool_name=CRITIC_TOOL_NAME, tool_schema_sha=critic_schema_sha(), **shared),
    }
    assert len(set(keys.values())) == 3


def test_the_default_cache_key_is_untouched(tmp_path) -> None:
    """~4,000 cached responses must keep their addresses. Nothing this arm added
    appends to the key unless it is actually in play."""
    client = _client(tmp_path)
    base = dict(item_id="i", prompt_condition="A", sub_condition="effort_high",
                prompt_sha256="p", tool_choice="structured_output_schema")
    assert client.cache_key(**base) == client.cache_key(
        **base, tool_name=VERDICT_TOOL["function"]["name"], tool_schema_sha="")


def test_the_cache_suffix_leaves_the_real_item_id_recoverable() -> None:
    """The committed prediction row keeps the true item id; only the address is suffixed.
    Recoverability matters because a cache entry has to be traceable to its item."""
    composed = cache_item_id("climatecheck:test:claim1:abs1", "deadbeef1234")
    assert composed.startswith("climatecheck:test:claim1:abs1#ac:")
    assert composed.split("#ac:")[0] == "climatecheck:test:claim1:abs1"


# --- joining the first pass off disk ---------------------------------------------

def _write(path: Path, rows: list[dict[str, Any]]) -> Path:
    path.write_text("".join(json.dumps(r) + "\n" for r in rows), encoding="utf-8")
    return path


def test_load_first_pass_joins_on_item_id(tmp_path) -> None:
    side = _sidecar()
    predictions = _write(tmp_path / "predictions_RUN1_condAR_effort_xhigh.jsonl",
                         [{"item_id": side["item_id"], "pred_3class": "supported"}])
    rationales = _write(tmp_path / "rationales_RUN1_condAR_effort_xhigh.jsonl", [side])
    views = load_first_pass(predictions, rationales)
    assert set(views) == {side["item_id"]}
    assert views[side["item_id"]].first_pass_run_id == "RUN1_condAR_effort_xhigh"


def test_an_item_in_one_file_and_not_the_other_fails_loudly(tmp_path) -> None:
    """A gap means a first-pass parse failure or two files from different runs. Both
    are reasons to stop: an item set that shrank unnoticed is how a table ends up citing
    a number nobody chose."""
    side = _sidecar()
    predictions = _write(
        tmp_path / "predictions_RUN1.jsonl",
        [{"item_id": side["item_id"], "pred_3class": "supported"},
         {"item_id": "orphan", "pred_3class": "parse_failure"}])
    rationales = _write(tmp_path / "rationales_RUN1.jsonl", [side])
    with pytest.raises(CriticInputError, match="do not describe the same items"):
        load_first_pass(predictions, rationales)


def test_a_named_skip_with_no_first_pass_verdict_is_exempt(tmp_path) -> None:
    """A first pass's own time-limit skip (no verdict, so no audit record) carries into the
    critic only when named via --skip-item; an unnamed gap still stops the run."""
    side = _sidecar()
    predictions = _write(
        tmp_path / "predictions_RUN1.jsonl",
        [{"item_id": side["item_id"], "pred_3class": "supported"},
         {"item_id": "hung", "pred_3class": "parse_failure", "failure_kind": "time_limit"}])
    rationales = _write(tmp_path / "rationales_RUN1.jsonl", [side])
    views = load_first_pass(predictions, rationales, skipped={"hung"})
    assert set(views) == {side["item_id"]}
    with pytest.raises(CriticInputError, match="do not describe the same items"):
        load_first_pass(predictions, rationales, skipped={"other"})


def test_a_named_skip_does_not_excuse_a_missing_audit_record(tmp_path) -> None:
    """A skipped id whose first pass did score must still have its audit record."""
    side = _sidecar()
    predictions = _write(
        tmp_path / "predictions_RUN1.jsonl",
        [{"item_id": side["item_id"], "pred_3class": "supported"},
         {"item_id": "scored", "pred_3class": "contradicted"}])
    rationales = _write(tmp_path / "rationales_RUN1.jsonl", [side])
    with pytest.raises(CriticInputError, match="do not describe the same items"):
        load_first_pass(predictions, rationales, skipped={"scored"})


def test_a_duplicate_item_id_is_refused(tmp_path) -> None:
    side = _sidecar()
    predictions = _write(tmp_path / "predictions_RUN1.jsonl",
                         [{"item_id": side["item_id"], "pred_3class": "supported"}])
    rationales = _write(tmp_path / "rationales_RUN1.jsonl", [side, side])
    with pytest.raises(CriticInputError, match="more than once"):
        load_first_pass(predictions, rationales)


def test_a_renamed_predictions_file_fails_loudly(tmp_path) -> None:
    """The same convention `report.py` resolves a manifest through, and the same loud
    failure: a renamed file must not silently pair against the wrong sidecar."""
    with pytest.raises(CriticInputError, match="predictions_<run_id>"):
        run_id_of_predictions(Path("results/preds.jsonl"))
    assert run_id_of_predictions(Path("x/predictions_ABC.jsonl")) == "ABC"


def test_an_ambiguous_sidecar_search_is_refused(tmp_path) -> None:
    """Picking one would be picking which first pass the critic reviewed."""
    (tmp_path / "a").mkdir()
    (tmp_path / "b").mkdir()
    for sub in ("a", "b"):
        (tmp_path / sub / "rationales_RUN1.jsonl").write_text("{}\n", encoding="utf-8")
    with pytest.raises(CriticInputError, match="found 2"):
        sidecar_for_predictions(Path("predictions_RUN1.jsonl"), search_root=tmp_path)
    with pytest.raises(CriticInputError, match="found 0"):
        sidecar_for_predictions(Path("predictions_NOPE.jsonl"), search_root=tmp_path)


# --- the committed prediction row -------------------------------------------------

def test_prediction_extras_carry_no_source_derived_text() -> None:
    """Every value is a label, a boolean, a count or a run id, which is why this arm
    needs no gitignored sidecar at all. TRIVIA+ is CC BY-NC-ND: sending it to a model
    is allowed, redistributing it is not."""
    extras = prediction_extras(
        _view(), "supported",
        tool_input={"prior_verdict_correct": True, "verdict": "supported"},
        emitted_key_order=["prior_verdict_correct", "verdict"], n_tool_use_blocks=1)
    allowed = {"supported", "contradicted", "not_mentioned", "high", "medium", "low",
               "RUN"}
    for key, value in extras.items():
        assert not isinstance(value, (list, dict)), key
        if isinstance(value, str):
            assert value in allowed, f"{key}={value!r} is free text"


def test_overturning_is_read_off_the_LABEL_not_the_boolean() -> None:
    """The label is always the answer. The boolean is a measurement beside it, and a
    run where the two disagree is a run whose booleans should not be believed — which is
    exactly what `critic_self_consistent` records rather than silently reconciling."""
    agreed = prediction_extras(_view(), "supported",
                               tool_input={"prior_verdict_correct": True})
    assert agreed["critic_overturned"] is False
    assert agreed["critic_self_consistent"] is True

    flipped = prediction_extras(_view(), "contradicted",
                                tool_input={"prior_verdict_correct": False})
    assert flipped["critic_overturned"] is True
    assert flipped["critic_self_consistent"] is True

    # Said "correct" and then emitted something else. The label still decides.
    incoherent = prediction_extras(_view(), "contradicted",
                                   tool_input={"prior_verdict_correct": True})
    assert incoherent["critic_overturned"] is True
    assert incoherent["critic_self_consistent"] is False


def test_a_missing_boolean_is_None_and_never_guessed() -> None:
    """`required` is ["verdict"] alone, so an absent boolean is an expected shape."""
    extras = prediction_extras(_view(), "supported", tool_input={"verdict": "supported"})
    assert extras["critic_said_prior_correct"] is None
    assert extras["critic_self_consistent"] is None
    # ...but the overturn measurement still works, because it comes from the label.
    assert extras["critic_overturned"] is False


def test_a_parse_failure_leaves_overturned_unknown_rather_than_false() -> None:
    """Missing data must never read as "the critic agreed"."""
    extras = prediction_extras(_view(), "parse_failure", tool_input={})
    assert extras["critic_overturned"] is None
    assert extras["critic_prior_verdict"] == "supported"


def test_the_first_pass_run_id_is_on_every_row() -> None:
    """Provenance: the prompt depends on another run's output, so the condition and the
    item set together do not identify the request. The first pass does."""
    assert prediction_extras(_view(), "supported")["critic_first_pass_run_id"] == "RUN"


# =====================================================================================
# 4. against the live AR data — skipped when it is not on disk
# =====================================================================================

_LIVE = REPO / ("results/full_og_pilot_runs/llm_with_rationale/"
                "tables_effort_xhigh_rationale_sonnet5_subscription/"
                "rationales_20260820T125439Z_condAR_effort_xhigh.jsonl")


@pytest.mark.skipif(not _LIVE.exists(), reason="the live AR sidecar is not on disk")
def test_every_live_sidecar_row_projects_cleanly() -> None:
    """The classification sets are checked against what the AR run really wrote, not
    only against a fixture this file builds. A fixture that drifted from the writer would
    make every test above vacuous."""
    rows = [json.loads(line) for line in _LIVE.read_text(encoding="utf-8").splitlines()
            if line.strip()]
    assert rows
    for row in rows:
        view = first_pass_view(row, first_pass_run_id="LIVE")
        blocks = first_pass_blocks(view)
        assert blocks["prior_verdict"] in ("supported", "contradicted", "not_mentioned")
        assert len(blocks["audit_record"]) > 200
        # The one thing that must never be there.
        assert "gold" not in blocks["audit_record"].lower()


# =====================================================================================
# helpers
# =====================================================================================

def _client(tmp_path: Path, **kw: Any) -> ClaudeCLIClient:
    return ClaudeCLIClient(cache_dir=tmp_path / "cache",
                           spec=get_model("claude-sonnet-5-cc"),
                           min_interval_s=0.0, **kw)


@pytest.fixture(autouse=True)
def _fake_binary(monkeypatch):
    monkeypatch.setattr("src.client_claude_cli.shutil.which",
                        lambda name: r"C:\fake\claude.EXE")


def test_the_prompt_files_exist_and_declare_their_placeholders() -> None:
    """A missing placeholder would otherwise be a KeyError on item 1, after the manifest
    is already on disk — the class of failure this repo keeps moving to startup."""
    prompts = REPO / "src" / "prompts"
    assert (prompts / CRITIC_SYSTEM_FILE).exists()
    assert (prompts / CRITIC_USER_FILE).exists()
    template = load_prompt_set(CRITIC_CONDITION).user_template
    for placeholder in ("{evidence}", "{query}", "{candidate}",
                        "{prior_verdict}", "{audit_record}"):
        assert placeholder in template, placeholder


def test_the_query_block_is_omitted_entirely_on_a_climatecheck_item() -> None:
    """The block-omission rule survives the two appended blocks: omitted, never emitted empty. Every
    ClimateCheck item takes this path, and every item of the live first pass so far is
    ClimateCheck."""
    rendered = build_user_message(
        load_prompt_set(CRITIC_CONDITION).user_template,
        evidence="E", candidate="C", query=None,
        extra=first_pass_blocks(_view()))
    assert "QUERY" not in rendered
    assert "SOURCE:\nE" in rendered
    assert "FIRST-PASS VERDICT:\nsupported" in rendered
    assert "FIRST-PASS AUDIT RECORD:" in rendered


def test_an_extra_value_may_not_override_section_7_1s_own_blocks() -> None:
    """Silently overriding the SOURCE with a value from a different run is the kind of
    substitution nothing downstream would ever reveal."""
    with pytest.raises(PromptError, match="override"):
        build_user_message("SOURCE:\n{evidence}\n\nQUERY:\n{query}\n\nX:\n{candidate}\n",
                           evidence="E", candidate="C", query=None,
                           extra={"evidence": "hijacked"})


def test_a_condition_whose_template_lacks_its_placeholder_fails_at_load(tmp_path) -> None:
    """Fails at load, before the manifest is written — not on item 1 of 173."""
    (tmp_path / "condition_ac_system.txt").write_text("s", encoding="utf-8")
    (tmp_path / "condition_ac_user.txt").write_text(
        "SOURCE:\n{evidence}\n\nQUERY:\n{query}\n\nCANDIDATE:\n{candidate}\n",
        encoding="utf-8")
    with pytest.raises(PromptError, match="prior_verdict"):
        load_prompt_set(CRITIC_CONDITION, prompt_dir=tmp_path)


# =====================================================================================
# 5. the analysis — arithmetic that ends up in a table, and the pairing guards
# =====================================================================================

def _pair(item_id: str, gold: str, first: str, crit: str, **extra: Any) -> dict[str, Any]:
    row = {"item_id": item_id, "benchmark": "climatecheck", "cluster_id": "c1",
           "gold_3class": gold, "first_pass": first, "critic": crit,
           "prior_confidence": "high", "said_prior_correct": first == crit,
           "self_consistent": True, "n_tool_use_blocks": 1}
    row.update(extra)
    return row


def test_the_2x2_separates_fixed_from_broke() -> None:
    """The whole point of reporting the 2x2 before the accuracy: a net of zero can be
    "changed nothing" or "fixed nine and broke nine", and those call for opposite
    responses."""
    from analysis.critic_vs_first_pass import two_by_two

    table = two_by_two([
        _pair("a", "supported", "supported", "supported"),           # agreed, right
        _pair("b", "supported", "contradicted", "contradicted"),     # agreed, wrong
        _pair("c", "supported", "contradicted", "supported"),        # fixed
        _pair("d", "supported", "supported", "not_mentioned"),       # broke
    ])
    assert (table["agreed_right"], table["agreed_wrong"]) == (1, 1)
    assert (table["fixed"], table["broke"], table["net"]) == (1, 1, 0)
    assert table["first_pass_correct"] == 2 and table["critic_correct"] == 2
    # A net of zero and a p of 1.0 must not be reported as "nothing happened".
    assert table["mcnemar_p"] == 1.0


def test_the_blind_reference_is_the_null_a_flat_overturner_would_hit() -> None:
    """The number that says whether the critic selected which verdicts to overturn.

    Four items, first pass right on 2 of 4 (q=0.5), two overturns. A blind overturner
    breaks q per overturn and fixes (1-q)/2 per overturn — because the two labels it did
    not choose are equally available and only one of them is right.
    """
    from analysis.critic_vs_first_pass import _blind_reference

    rows = [
        _pair("a", "supported", "supported", "supported"),
        _pair("b", "supported", "supported", "contradicted"),
        _pair("c", "supported", "contradicted", "supported"),
        _pair("d", "supported", "contradicted", "contradicted"),
    ]
    ref = _blind_reference(rows)
    assert ref["n_overturned"] == 2
    assert ref["first_pass_accuracy"] == 0.5
    assert ref["expected_broke"] == pytest.approx(1.0)
    assert ref["expected_fixed"] == pytest.approx(0.5)
    assert ref["expected_net"] == pytest.approx(-0.5)


def test_the_overturn_split_would_expose_a_flat_rate() -> None:
    """A critic that overturns at the same rate whatever the first pass said is applying
    a constant. The split is what makes that visible rather than inferred."""
    from analysis.critic_vs_first_pass import overturn_breakdown

    rows = [
        _pair("a", "supported", "supported", "contradicted", prior_confidence="low"),
        _pair("b", "supported", "supported", "supported", prior_confidence="high"),
        _pair("c", "supported", "contradicted", "supported", prior_confidence="low"),
    ]
    out = overturn_breakdown(rows)
    assert out["n_overturned"] == 2
    assert out["by_prior_confidence"]["low"]["rate"] == pytest.approx(1.0)
    assert out["by_prior_confidence"]["high"]["rate"] == pytest.approx(0.0)
    assert out["by_first_pass_was_right"]["False"]["rate"] == pytest.approx(1.0)
    assert out["transitions"] == {"supported->contradicted": 1,
                                  "contradicted->supported": 1}


def test_pairing_against_the_WRONG_first_pass_is_refused(tmp_path) -> None:
    """Several AR runs of the same arm genuinely exist — this endpoint is not
    deterministic. Comparing a critic run against a first pass it never saw would read
    as a clean result, so both the run id and the per-row prior verdict are checked."""
    from analysis.critic_vs_first_pass import _paired_rows

    items = tmp_path / "items.jsonl"
    items.write_text(json.dumps({
        "item_id": "i1", "benchmark": "climatecheck", "cluster_id": "c1",
        "gold_3class": "supported", "domain": "scientific",
        "task_type": "claim_verification", "candidate": None, "evidence": None,
        "query": None, "gold_binary": 0, "gold_label_source": "x", "strata": {},
        "evidence_chars": 1, "candidate_chars": 1, "sample_weight": 1.0,
    }) + "\n", encoding="utf-8")

    first = _write(tmp_path / "predictions_RUN_A.jsonl",
                   [{"item_id": "i1", "pred_3class": "supported"}])
    # The critic says it reviewed a different run.
    wrong_run = _write(tmp_path / "predictions_RUN_B.jsonl", [{
        "item_id": "i1", "pred_3class": "supported",
        "critic_first_pass_run_id": "SOMETHING_ELSE",
        "critic_prior_verdict": "supported"}])
    with pytest.raises(ValueError, match="SOMETHING_ELSE"):
        _paired_rows(items, first, wrong_run)

    # Same run id, but the prior verdict it records disagrees with the file.
    disagreeing = _write(tmp_path / "predictions_RUN_C.jsonl", [{
        "item_id": "i1", "pred_3class": "supported",
        "critic_first_pass_run_id": "RUN_A",
        "critic_prior_verdict": "contradicted"}])
    with pytest.raises(ValueError, match="different runs"):
        _paired_rows(items, first, disagreeing)
