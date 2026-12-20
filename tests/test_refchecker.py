"""The RefChecker wrapper detector.

No dataset and no network: every test runs against constructed responses served by a
stub client, which is the point. The failure modes this integration exists to prevent are
all silent — a coerced ``Neutral``, an abstention absorbed into a label, a cache key that
quietly re-serves another configuration's answers — so each one is pinned behaviourally
rather than by inspection.
"""

from __future__ import annotations

import hashlib
import json
from pathlib import Path

import pytest

from src.client import OpenRouterClient
from src.models import MODELS, get_model
from src.parse import PARSE_FAILURE, REFCHECKER_LABEL, SUBMIT_VERDICT, parse_response
from src.prompting import PROMPT_DIR, load_refchecker_prompts
from src.refchecker import (
    ABSTAIN_KIND, EXTRACTION_PARSE_FAILURE, LABEL_TOOL, RefCheckerConfig,
    RefCheckerConfigError, score_item,
)
from src.refchecker_vendor import (
    VERDICT_OF_LABEL, major_agg, parse_claim_triplets, soft_agg, strict_agg,
    strip_extraction_preamble,
)


# --------------------------------------------------------------------------------------
# helpers
# --------------------------------------------------------------------------------------
def _extraction_body(text: str) -> dict:
    return {"choices": [{"finish_reason": "stop", "message": {"content": text}}],
            "provider": "Nvidia", "usage": {"completion_tokens": 40}}


def _label_body(label: str | None, *, content: str = "", finish: str = "tool_calls") -> dict:
    message: dict = {"content": content}
    if label is not None:
        message["tool_calls"] = [{"type": "function", "function": {
            "name": REFCHECKER_LABEL.tool_name,
            "arguments": json.dumps({"verdict": label})}}]
    return {"choices": [{"finish_reason": finish, "message": message}],
            "provider": "Nvidia", "usage": {"completion_tokens": 12}}


class StubClient:
    """Records every call and serves canned bodies. Never touches the network."""

    def __init__(self, bodies: list[dict], *, fail_after: int | None = None) -> None:
        #: Keyed by position in the tree (extract, check:0, check:1, ...), never by
        #: cumulative call count — a resumed run replays earlier stages, so an
        #: order-indexed stub would hand an extraction call a check body and the test
        #: would be measuring the stub.
        self._bodies = list(bodies)
        self.calls: list[dict] = []
        #: The transport identity `score_item` reads to answer *what does
        #: this route call the tool it returns* and *what request config does the arm
        #: carry*. Every real client sets this in `__init__`; a stub without it was
        #: only ever an incomplete mock. Nemotron here, so these tests keep
        #: exercising the OpenRouter shape they were written for.
        self.spec = MODELS["nemotron"]
        self.evictions: list[str] = []
        self._fail_after = fail_after
        self.served: set[str] = set()

    def call(self, **kwargs):
        if self._fail_after is not None and len(self.calls) >= self._fail_after:
            raise KeyboardInterrupt("simulated interruption mid-item")
        self.calls.append(kwargs)
        item_id = kwargs["item_id"]
        position = 0 if item_id.split("@")[0].endswith("#extract") else (
            int(item_id.split("#check:")[1].split("@")[0]) + 1)
        body = self._bodies[min(position, len(self._bodies) - 1)]
        from_cache = kwargs["item_id"] in self.served
        self.served.add(kwargs["item_id"])

        class _Result:
            pass

        result = _Result()
        result.body = body
        result.from_cache = from_cache
        result.item_id = kwargs["item_id"]
        return result

    def evict(self, **kwargs):
        self.evictions.append(kwargs["item_id"])
        return True


ITEM = {
    "item_id": "climatecheck:test:claim0142:abs0000871",
    "benchmark": "climatecheck", "cluster_id": "climatecheck:claim0142.0",
    "gold_3class": "contradicted", "candidate": "Sea level rise has stopped.",
    "evidence": "Global mean sea level rose 3.4 mm/yr over 1993-2020.", "query": None,
}
TWO_TRIPLETS = '("Sea level", "has", "stopped")\n("Sea level rise", "is", "over")'


def _run(bodies, item=None, config=None, **kwargs):
    client = StubClient(bodies, **kwargs)
    outcome = score_item(
        client, item=item or ITEM, sub=get_model("nemotron").sub("reasoning_max"),
        prompts=load_refchecker_prompts("triplet"),
        config=config or RefCheckerConfig(),
    )
    return client, outcome


# --------------------------------------------------------------------------------------
# the failure that would corrupt the study: a bad response becoming `not_mentioned`
# --------------------------------------------------------------------------------------
def test_unparseable_checker_response_is_a_parse_failure_not_not_mentioned():
    """RefChecker's own checker would return `Neutral` here. Ours must not.

    ``llm_checker.py:219-230`` matches "contradiction" then "entailment" as substrings
    and falls through to `Neutral` for anything else — so prose, an empty answer or a
    refusal all become an abstention. `not_mentioned` is the class the over-call check found this
    detector over-calling, so that path would inflate the exact quantity under
    investigation, silently.
    """
    client, outcome = _run([
        _extraction_body(TWO_TRIPLETS),
        _label_body(None, content="I am not sure about this one.", finish="stop"),
        _label_body(None, content="Hard to say.", finish="stop"),
    ])
    assert outcome.pred_3class == PARSE_FAILURE
    assert outcome.pred_3class != "not_mentioned"
    assert outcome.n_triplets_failed == 2


def test_a_neutral_label_still_reaches_not_mentioned_when_it_is_genuinely_returned():
    """The guard above must not have broken the legitimate path."""
    _, outcome = _run([_extraction_body(TWO_TRIPLETS),
                       _label_body("Entailment"), _label_body("Neutral")])
    assert outcome.pred_3class == "not_mentioned"
    assert outcome.n_triplets_failed == 0


def test_refcheckers_neutral_coercion_paths_are_not_vendored_at_all():
    """The stronger guarantee: the coercing code is absent, not corrected."""
    source = Path("src/refchecker_vendor.py").read_text(encoding="utf-8")
    assert "label_neutral" not in source
    assert "_parse_joint_checking_labels" not in source
    # ...and no function here turns a free-text response into a label.
    assert "llm_response" not in source


# --------------------------------------------------------------------------------------
# abstention: its own kind, never summed, never a label
# --------------------------------------------------------------------------------------
def test_abstain_gets_its_own_kind_and_is_never_not_mentioned():
    _, outcome = _run([_extraction_body("Abstain")])
    assert outcome.failure_kind == ABSTAIN_KIND
    assert outcome.pred_3class == PARSE_FAILURE
    assert outcome.n_triplets == 0


def test_an_empty_extraction_is_a_parse_failure_distinct_from_abstention():
    """Upstream cannot tell these apart — both are ``[]`` — and they mean opposite things.

    A non-zero abstain count should mean *extraction is failing*. That only
    works if "the model declined" and "the parse found nothing" are separate counters.
    """
    _, outcome = _run([_extraction_body("Here is some prose with no triplet syntax.")])
    assert outcome.failure_kind == EXTRACTION_PARSE_FAILURE
    assert outcome.failure_kind != ABSTAIN_KIND
    assert outcome.pred_3class == PARSE_FAILURE


# --------------------------------------------------------------------------------------
# a refused call ends the item as a refusal — never re-called, never a label
# --------------------------------------------------------------------------------------
_REFUSAL_BODY = {"type": "message", "role": "assistant", "content": [],
                 "stop_reason": "refusal", "usage": {}}


def test_a_refused_extraction_is_a_refusal_and_is_not_re_called():
    """An empty extraction is re-called up to twice. A refusal is the service's decision
    about the request, not a dropped answer, so it is recorded at once."""
    from src.parse import REFUSAL

    client, outcome = _run([_REFUSAL_BODY])
    assert outcome.failure_kind == REFUSAL and outcome.parse_status == REFUSAL
    assert outcome.pred_3class == PARSE_FAILURE
    assert len(client.calls) == 1 and client.evictions == []


def test_a_refused_check_call_is_a_refusal_not_an_unresolved_claim():
    from src.parse import REFUSAL

    client, outcome = _run([_extraction_body(TWO_TRIPLETS), _REFUSAL_BODY,
                            _label_body("Entailment")])
    assert outcome.failure_kind == REFUSAL and outcome.pred_3class == PARSE_FAILURE
    assert outcome.n_triplets == 2
    assert len(client.calls) == 2           # extraction + the refused check; no more


def test_the_triplet_prompts_never_offer_the_model_the_word_abstain():
    """Which is why abstention should be structurally impossible on this route."""
    for name in ("refchecker_extract_triplet.txt", "refchecker_extract_triplet_q.txt"):
        assert "Abstain" not in (PROMPT_DIR / name).read_text(encoding="utf-8")
    # ...whereas the sub-sentence extractor does offer it, which is where it comes from.
    assert "Abstain" in (
        PROMPT_DIR / "refchecker_extract_subsentence_q.txt").read_text(encoding="utf-8")


# --------------------------------------------------------------------------------------
# the failed-triplet policy: one short-circuit, and only one
# --------------------------------------------------------------------------------------
def test_a_resolved_contradiction_survives_an_unresolved_triplet():
    """`Contradiction` wins outright under strict_agg, so nothing unresolved can move it."""
    _, outcome = _run([_extraction_body(TWO_TRIPLETS), _label_body("Contradiction"),
                       _label_body(None, content="???", finish="stop")])
    assert outcome.pred_3class == "contradicted"
    assert outcome.recovered_by_contradiction is True
    assert outcome.n_triplets_failed == 1


def test_a_resolved_neutral_does_not_survive_an_unresolved_triplet():
    """No `Neutral` short-circuit — the unresolved triplet could be a Contradiction.

    Resolving it toward `not_mentioned` would manufacture more of the effect this study
    measures. The decision: `parse_failure` at every scope.
    """
    _, outcome = _run([_extraction_body(TWO_TRIPLETS), _label_body("Neutral"),
                       _label_body(None, content="???", finish="stop")])
    assert outcome.pred_3class == PARSE_FAILURE
    assert outcome.pred_3class != "not_mentioned"
    assert outcome.recovered_by_contradiction is False


# --------------------------------------------------------------------------------------
# construction-time refusals
# --------------------------------------------------------------------------------------
def test_joint_with_subsentence_is_refused_at_construction():
    with pytest.raises(RefCheckerConfigError, match="requires --claim-format triplet"):
        RefCheckerConfig(claim_format="subsentence", joint=True)


def test_joint_is_allowed_now_that_a_question_free_batched_prompt_exists():
    """This used to assert the opposite, and the reason it changed matters.

    `--joint` was refused because upstream's only batched prompt hard-codes a
    `### Question:` block, which ClimateCheck (query=None everywhere) cannot fill, and
    because upstream pads short label lists with 'Neutral'. Both are now addressed: a
    question-free batched prompt is vendored, and `_joint_labels` refuses to pad. The
    padding half is pinned by the tests in `test_refchecker_joint.py` — removing the
    refusal without those would have re-opened the exact hole it guarded.
    """
    config = RefCheckerConfig(joint=True)
    assert config.joint and config.joint_check_num == 5
    # ...and it is no longer refused over queryless (ClimateCheck) items either.
    config.assert_runnable_over([ITEM])


def test_a_nonsensical_batch_size_is_still_refused_at_construction():
    with pytest.raises(RefCheckerConfigError, match="at least 1"):
        RefCheckerConfig(joint=True, joint_check_num=0)


def test_subsentence_is_refused_over_queryless_items():
    """Upstream raises NotImplementedError there; we say so before spending a call."""
    with pytest.raises(RefCheckerConfigError, match="NotImplementedError"):
        RefCheckerConfig(claim_format="subsentence").assert_runnable_over([ITEM])


def test_subsentence_is_allowed_when_every_item_carries_a_query():
    RefCheckerConfig(claim_format="subsentence").assert_runnable_over(
        [{**ITEM, "query": "Did sea level rise stop?", "benchmark": "triviaplus"}]
    )


# --------------------------------------------------------------------------------------
# cache keys: composed in `item_id`, so no existing key can move
# --------------------------------------------------------------------------------------
def test_existing_cache_keys_hash_byte_for_byte_as_before():
    """The literal pin. ~4,000 cached responses depend on this digest not moving."""
    client = OpenRouterClient(cache_dir="cache")
    assert client.cache_key(
        item_id="climatecheck:test:claim0142:abs0000871", prompt_condition="A",
        sub_condition="direct", prompt_sha256="deadbeef",
    ) == hashlib.sha256("\x00".join([
        "nvidia/nemotron-3-ultra-550b-a55b:free", "nvidia", "A", "direct",
        "climatecheck:test:claim0142:abs0000871", "deadbeef",
    ]).encode("utf-8")).hexdigest()


def test_a_non_default_tool_joins_the_key_and_the_default_does_not():
    client = OpenRouterClient(cache_dir="cache")
    common = dict(item_id="x", prompt_condition="A", sub_condition="direct",
                  prompt_sha256="h")
    assert client.cache_key(**common) == client.cache_key(**common,
                                                          tool_name="submit_verdict")
    assert client.cache_key(**common) != client.cache_key(**common,
                                                          tool_name="submit_label")


def test_the_stage_and_triplet_index_ride_in_the_item_id():
    client, _ = _run([_extraction_body(TWO_TRIPLETS), _label_body("Entailment"),
                      _label_body("Entailment")])
    ids = [c["item_id"] for c in client.calls]
    assert ids == [f"{ITEM['item_id']}#extract", f"{ITEM['item_id']}#check:0",
                   f"{ITEM['item_id']}#check:1"]
    # `#` cannot occur in an item id; `:` occurs in every one of them.
    assert "#" not in ITEM["item_id"]


def test_the_default_claim_format_appends_nothing_to_the_item_id():
    """So adding sub-sentence support later cannot move a single triplet-run key."""
    assert RefCheckerConfig().cache_suffix() == ""
    assert RefCheckerConfig(claim_format="subsentence").cache_suffix() == "@subsentence"


def test_extraction_and_checking_hash_under_different_stage_prompts():
    prompts = load_refchecker_prompts("triplet")
    assert prompts.extract_sha256 != prompts.check_sha256
    assert prompts.prompt_sha256 not in (prompts.extract_sha256, prompts.check_sha256)


# --------------------------------------------------------------------------------------
# resumability: kill mid-item, resume, zero duplicate calls, one clean record
# --------------------------------------------------------------------------------------
def test_an_item_interrupted_mid_tree_is_abandoned_unwritten():
    """A half-recorded item is never written."""
    with pytest.raises(KeyboardInterrupt):
        _run([_extraction_body(TWO_TRIPLETS), _label_body("Entailment"),
              _label_body("Entailment")], fail_after=2)


def test_resuming_makes_no_duplicate_calls_and_writes_one_clean_record():
    """The resumed session replays cached calls for free and pays only for the rest.

    The stub reports ``from_cache`` for any ``item_id`` it has already served, which is
    exactly the property the real cache provides — so the assertion is that the resumed
    tree re-addresses the *same* keys rather than inventing new ones.
    """
    bodies = [_extraction_body(TWO_TRIPLETS), _label_body("Entailment"),
              _label_body("Contradiction")]
    client = StubClient(bodies)
    sub = get_model("nemotron").sub("reasoning_max")
    prompts, config = load_refchecker_prompts("triplet"), RefCheckerConfig()

    client._fail_after = 2                       # die on the second check call
    with pytest.raises(KeyboardInterrupt):
        score_item(client, item=ITEM, sub=sub, prompts=prompts, config=config)
    first_pass = [c["item_id"] for c in client.calls]

    client._fail_after = None                    # resume
    outcome = score_item(client, item=ITEM, sub=sub, prompts=prompts, config=config)

    second_pass = [c["item_id"] for c in client.calls][len(first_pass):]
    assert first_pass == [f"{ITEM['item_id']}#extract", f"{ITEM['item_id']}#check:0"]
    # Every key the first pass reached is re-addressed, and served from cache.
    assert second_pass[: len(first_pass)] == first_pass
    assert all(c.from_cache for c in outcome.calls[: len(first_pass)])
    assert outcome.calls[-1].from_cache is False
    assert outcome.pred_3class == "contradicted"        # one clean record
    assert outcome.n_triplets == 2 and outcome.n_triplets_failed == 0


# --------------------------------------------------------------------------------------
# the vendored surface
# --------------------------------------------------------------------------------------
@pytest.mark.parametrize("name,expected", [
    ("refchecker_extract_triplet.txt",
     "68e39a821b10828f148c1105c0b1809e9b13ea9d7343393f5d8e6c51dd71b0a5"),
    ("refchecker_extract_triplet_q.txt",
     "cdf78b10178b6b3d2afbed0501ce80b4d8cd9da790cebbc2dbcc385abcc16722"),
    ("refchecker_extract_subsentence_q.txt",
     "4f5ae19e1f9bc18995969bd5fde6947ff9a5c56266a5c5903f869591ab4aa7f2"),
    ("refchecker_check_triplet.txt",
     "61d22bec3b2617f8fb4d0be63c03a3806e22bbfa44cda0a0e1ca34436feb5760"),
    ("refchecker_check_triplet_q.txt",
     "5255f3561e69692895eb2e399b1e52f363412c5b825a2e5794a8f8fc1705d0f4"),
    ("refchecker_check_subsentence.txt",
     "9639b49b283a3823ea15f728d8487622a742dfc2407d79df548b2360ae665ab2"),
])
def test_vendored_prompts_match_the_shipped_wheel_byte_for_byte(name, expected):
    """Pinned against ``refchecker-0.2.17``; provenance in ``REFCHECKER_NOTICE.md``."""
    text = (PROMPT_DIR / name).read_text(encoding="utf-8")
    assert hashlib.sha256(text.encode("utf-8")).hexdigest() == expected


def test_the_vendored_parser_does_not_use_eval():
    """``extractor_base.py:150`` evaluates model output. That does not ship here."""
    import ast as _ast

    tree = _ast.parse(Path("src/refchecker_vendor.py").read_text(encoding="utf-8"))
    called = {n.func.id for n in _ast.walk(tree)
              if isinstance(n, _ast.Call) and isinstance(n.func, _ast.Name)}
    assert "eval" not in called          # the docstring names it; the code must not call it
    attrs = {f"{n.func.value.id}.{n.func.attr}" for n in _ast.walk(tree)
             if isinstance(n, _ast.Call) and isinstance(n.func, _ast.Attribute)
             and isinstance(n.func.value, _ast.Name)}
    assert "ast.literal_eval" in attrs


@pytest.mark.parametrize("text,expected", [
    ('("A", "b", "C")', [("A", "b", "C")]),
    ("('A', 'b', 'C')", [("A", "b", "C")]),
    ('("A", "b", "C")\n("A", "b", "C")', [("A", "b", "C")]),          # deduplicated
    ('("subject", "predicate", "object")', []),                        # template echo
    ('("a", "b", "c", "d")', []),                                      # wrong arity
    ('("", "b", "c")', []),                                            # empty element
    ("nothing here", []),
])
def test_triplet_parsing_matches_upstream_behaviour(text, expected):
    assert parse_claim_triplets(text) == expected


def test_the_preamble_strip_reproduces_upstream():
    """``extractor_base.py:82-87``: strip the whole response, then cut at the first ###.

    The guard matters — a response with no ``###`` must be left alone. Without it,
    ``str.index`` would raise and every clean extraction would die.
    """
    # No `###` at all: only the outer .strip() applies.
    assert strip_extraction_preamble(' KG:\n("A", "b", "C")') == 'KG:\n("A", "b", "C")'
    # With one: everything up to and including it goes.
    assert strip_extraction_preamble('### KG:\n("A", "b", "C")') == ' KG:\n("A", "b", "C")'
    # The triplets survive either way, which is all the caller actually needs.
    for raw in (' KG:\n("A", "b", "C")', '### KG:\n("A", "b", "C")'):
        assert parse_claim_triplets(strip_extraction_preamble(raw)) == [("A", "b", "C")]


@pytest.mark.parametrize("labels,strict,major", [
    (["Entailment", "Entailment"], "Entailment", "Entailment"),
    (["Entailment", "Neutral"], "Neutral", "Entailment"),
    (["Entailment", "Neutral", "Contradiction"], "Contradiction", "Entailment"),
    ([], "Abstain", "Abstain"),
])
def test_the_three_aggregators_disagree_where_they_should(labels, strict, major):
    """`strict` drifts toward Neutral as the claim count rises; `major` does not.

    That is why both are computed from the same labels at zero extra API cost — it
    separates "the detector abstained" from "our roll-up rule abstained".
    """
    assert strict_agg(labels) == strict
    assert major_agg(labels) == major
    assert pytest.approx(sum(soft_agg(labels).values())) == 1.0


def test_the_label_mapping_is_total_and_one_to_one():
    assert set(VERDICT_OF_LABEL) == {"Entailment", "Neutral", "Contradiction"}
    assert set(VERDICT_OF_LABEL.values()) == {"supported", "not_mentioned",
                                              "contradicted"}


# --------------------------------------------------------------------------------------
# the two tool schemas do not bleed into each other
# --------------------------------------------------------------------------------------
def test_the_label_tool_and_the_verdict_tool_are_mutually_unparseable():
    label_call = {"choices": [{"message": {"tool_calls": [{"function": {
        "name": "submit_label", "arguments": '{"verdict": "Entailment"}'}}]}}]}
    assert parse_response(label_call, schema=REFCHECKER_LABEL).verdict == "Entailment"
    assert parse_response(label_call, schema=SUBMIT_VERDICT).status == PARSE_FAILURE


def test_the_label_tool_enum_is_refcheckers_and_matches_its_prompt():
    enum = LABEL_TOOL["function"]["parameters"]["properties"]["verdict"]["enum"]
    assert enum == ["Entailment", "Neutral", "Contradiction"]
    prompt = (PROMPT_DIR / "refchecker_check_triplet.txt").read_text(encoding="utf-8")
    for value in enum:
        assert f"'{value}'" in prompt
