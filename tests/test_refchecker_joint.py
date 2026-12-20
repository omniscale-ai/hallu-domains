"""Batched (``--joint``) checking.

Two things had to be true before `--joint` could stop being refused, and this file pins
both:

1. **A short label list is never padded.** Upstream fills the gap with ``'Neutral'``
   (``llm_checker.py:144-150``), which maps to ``not_mentioned`` — the class the pilot
   checks found this detector over-calling at 1.71x. Padding manufactures the study's own
   dependent variable out of a response that merely came back short.
2. **The batched prompt carries no question, for either benchmark.** Upstream's only
   batched prompt hard-codes a ``### Question:`` block that ClimateCheck cannot fill;
   ours is that prompt with upstream's own question-removing edit applied.

And one thing that must not have changed: a joint run must not serve, move or orphan a
single cached key from the sequential arm.
"""

from __future__ import annotations

import json
from typing import Any

import pytest

from src.models import MODELS, get_model
from src.parse import PARSE_FAILURE, SCHEMA_FAILURE
from src.prompting import load_refchecker_prompts
from src.refchecker import (
    JOINT_LABEL_TOOL_NAME, RefCheckerConfig, _joint_labels, joint_label_tool, score_item,
)

ITEM = {
    "item_id": "climatecheck:test:claim0142:abs0000871",
    "benchmark": "climatecheck", "cluster_id": "climatecheck:claim0142.0",
    "gold_3class": "contradicted", "candidate": "Sea level rise has stopped.",
    "evidence": "Global mean sea level rose 3.4 mm/yr over 1993-2020.", "query": None,
}
SIX_TRIPLETS = "\n".join(f'("s{n}", "p{n}", "o{n}")' for n in range(6))


def _extraction(text: str) -> dict:
    return {"choices": [{"finish_reason": "stop", "message": {"content": text}}],
            "provider": "Nvidia", "usage": {"completion_tokens": 40}}


def _labels_body(labels: list[str] | None, *, raw: Any = None) -> dict:
    message: dict = {"content": ""}
    if labels is not None or raw is not None:
        arguments = raw if raw is not None else json.dumps({"labels": labels})
        message["tool_calls"] = [{"type": "function", "function": {
            "name": JOINT_LABEL_TOOL_NAME, "arguments": arguments}}]
    return {"choices": [{"finish_reason": "tool_calls", "message": message}],
            "provider": "Nvidia", "usage": {"completion_tokens": 12}}


class JointStub:
    def __init__(self, extraction: str, batch_bodies: list[dict]) -> None:
        self._extraction = extraction
        self._batches = batch_bodies
        self.calls: list[dict[str, Any]] = []
        self.evictions: list[str] = []
        #: The transport identity `score_item` reads to answer *what does
        #: this route call the tool it returns* and *what request config does the arm
        #: carry*. Every real client sets this in `__init__`; a stub without it was
        #: only ever an incomplete mock. Nemotron here, so these tests keep
        #: exercising the OpenRouter shape they were written for.
        self.spec = MODELS["nemotron"]

    def call(self, **kwargs):
        self.calls.append(kwargs)
        item_id = kwargs["item_id"]
        if "#extract" in item_id:
            body = _extraction(self._extraction)
        else:
            index = int(item_id.split("#check:joint:")[1].split("@")[0])
            body = self._batches[min(index, len(self._batches) - 1)]

        class _R:
            pass

        r = _R()
        r.body, r.from_cache, r.item_id = body, False, item_id
        return r

    def evict(self, **kwargs):
        self.evictions.append(kwargs["item_id"])
        return True


def _run(extraction: str, batch_bodies: list[dict], size: int = 5):
    client = JointStub(extraction, batch_bodies)
    outcome = score_item(
        client, item=ITEM, sub=get_model("nemotron").sub("reasoning_max"),
        prompts=load_refchecker_prompts("triplet"),
        config=RefCheckerConfig(joint=True, joint_check_num=size),
    )
    return client, outcome


# --------------------------------------------------------------------------------------
# the padding hole, closed
# --------------------------------------------------------------------------------------
def test_a_short_label_list_is_never_padded_with_neutral():
    """3 labels for 5 claims: upstream pads 2 x Neutral. We resolve nothing."""
    assert _joint_labels(_labels_body(["Entailment"] * 3), 5) is None


def test_a_refused_batch_makes_the_item_a_refusal():
    """A refused batch is the item's outcome, not 5 unresolved claims."""
    from src.parse import REFUSAL

    refused = {"type": "message", "content": [], "stop_reason": "refusal", "usage": {}}
    client, outcome = _run(SIX_TRIPLETS, [refused, _labels_body(["Neutral"])], size=5)
    assert outcome.failure_kind == REFUSAL and outcome.pred_3class == PARSE_FAILURE
    assert len(client.calls) == 2           # extraction + the refused batch; no more


def test_a_long_label_list_is_never_truncated():
    assert _joint_labels(_labels_body(["Entailment"] * 7), 5) is None


def test_a_short_batch_fails_the_WHOLE_batch_not_just_the_missing_tail():
    """3 labels for 5 claims does not mean the first 3 claims got those labels.

    The alignment is unknown, so treating any of them as resolved is a guess. The item
    becomes missing data — never a verdict built from a guess.
    """
    _, outcome = _run(SIX_TRIPLETS, [_labels_body(["Entailment"] * 3),
                                     _labels_body(["Neutral"])], size=5)
    assert outcome.n_triplets == 6
    assert outcome.n_triplets_failed == 5, "all five of batch 1 are unresolved"
    assert outcome.triplet_labels[:5] == [None] * 5
    assert outcome.triplet_labels[5] == "Neutral"


def test_an_unresolved_batch_never_becomes_not_mentioned():
    """The reason `--joint` was once refused."""
    _, outcome = _run(SIX_TRIPLETS, [_labels_body(None), _labels_body(None)], size=5)
    assert outcome.pred_3class == PARSE_FAILURE
    assert outcome.failure_kind == SCHEMA_FAILURE
    assert outcome.pred_3class != "not_mentioned"


def test_an_out_of_enum_label_invalidates_the_batch():
    assert _joint_labels(_labels_body(["Entailment", "Maybe"]), 2) is None


def test_unparseable_tool_arguments_resolve_nothing():
    assert _joint_labels(_labels_body(None, raw="{not json"), 2) is None


# --------------------------------------------------------------------------------------
# batching arithmetic and the forced tool
# --------------------------------------------------------------------------------------
def test_six_claims_at_batch_five_take_two_calls_not_six():
    client, outcome = _run(SIX_TRIPLETS,
                           [_labels_body(["Entailment"] * 5),
                            _labels_body(["Contradiction"])], size=5)
    checks = [c for c in client.calls if "#check:joint:" in c["item_id"]]
    assert len(checks) == 2                      # ceil(6/5)
    assert outcome.n_calls == 3                  # 1 extraction + 2 batches
    assert outcome.n_triplets == 6
    assert outcome.pred_3class == "contradicted"  # strict_agg: Contradiction wins


def test_the_tool_states_the_exact_claim_count_in_its_schema():
    schema = joint_label_tool(3)["function"]["parameters"]["properties"]["labels"]
    assert schema["minItems"] == schema["maxItems"] == 3
    assert schema["items"]["enum"] == ["Entailment", "Neutral", "Contradiction"]


# --------------------------------------------------------------------------------------
# the question is gone, for both benchmarks
# --------------------------------------------------------------------------------------
@pytest.mark.parametrize("query", [None, "Who discovered penicillin?"])
def test_the_batched_prompt_never_mentions_a_question(query):
    """The question is removed for TRIVIA+ as well, so both benchmarks get the same prompt."""
    prompts = load_refchecker_prompts("triplet")
    text = prompts.render_check_joint(
        evidence="REF", claims=['("a", "b", "c")'])[0]["content"]
    assert "Question" not in text and "question" not in text
    assert "REF" in text and '("a", "b", "c")' in text


def test_the_batched_prompt_is_upstreams_apart_from_the_question_edit():
    """Guards the vendored file against silent drift, like the other six prompts."""
    prompts = load_refchecker_prompts("triplet")
    assert prompts.check_joint_sha256 == (
        "2264e4096491aeb718c8df88c3eff193ce1ea1dcf6f8d6330f44db5c177a7586")


# --------------------------------------------------------------------------------------
# the sequential arm must not move
# --------------------------------------------------------------------------------------
def test_the_sequential_stage_hash_is_untouched_by_adding_the_batched_prompt():
    """97 cached sequential check calls hang off this value."""
    assert load_refchecker_prompts("triplet").check_sha256 == (
        "78af0a46aac55abb3dbb2ca3fcc6b3ba848bc0942b4d103297a7502d23b395dd")


def test_a_joint_run_addresses_different_keys_from_a_sequential_one():
    client, _ = _run(SIX_TRIPLETS, [_labels_body(["Entailment"] * 5),
                                    _labels_body(["Entailment"])], size=5)
    checks = [c for c in client.calls if "#check" in c["item_id"]]
    prompts = load_refchecker_prompts("triplet")
    for call in checks:
        assert "#check:joint:" in call["item_id"]
        assert call["item_id"].endswith("@joint")      # the cache suffix
        assert call["prompt_sha256"] == prompts.check_joint_sha256
        assert call["prompt_sha256"] != prompts.check_sha256


# --------------------------------------------------------------------------------------
# batching must not change which claims were extracted
# --------------------------------------------------------------------------------------
def test_a_joint_run_reuses_the_sequential_runs_extraction_key():
    """Measured defect: `claim3657` extracted 5 claims sequentially and 4 under joint.

    Extraction is byte-identical in both modes, so keying it on `joint` re-called it —
    and this endpoint is not deterministic at temperature 0, so the set of claims changed.
    The two modes would then differ in what they judged, not just how.
    """
    seq = RefCheckerConfig(joint=False)
    jnt = RefCheckerConfig(joint=True)
    assert seq.extract_cache_suffix() == jnt.extract_cache_suffix() == ""
    # ...while the check keys still separate, so the two arms cannot collide.
    assert seq.cache_suffix() == "" and jnt.cache_suffix() == "@joint"


def test_claim_format_still_separates_extraction_because_it_changes_the_prompt():
    assert RefCheckerConfig(claim_format="subsentence").extract_cache_suffix() == (
        "@subsentence")


def test_the_extraction_call_of_a_joint_run_carries_no_joint_suffix():
    client, _ = _run(SIX_TRIPLETS, [_labels_body(["Entailment"] * 5),
                                    _labels_body(["Entailment"])], size=5)
    extracts = [c for c in client.calls if "#extract" in c["item_id"]]
    assert len(extracts) == 1
    assert extracts[0]["item_id"] == f"{ITEM['item_id']}#extract"
    assert "@joint" not in extracts[0]["item_id"]
