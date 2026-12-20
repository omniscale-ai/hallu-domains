"""The RefChecker wrapper detector.

One ``items.jsonl`` row becomes a small tree of calls: **one extraction call** over the
item's ``candidate``, then **one check call per extracted claim** against its
``evidence``, then an aggregation that collapses the per-claim labels into one
item-level verdict. The scored unit never moves — one row in, one prediction row out,
``cluster_id`` untouched, the cluster bootstrap unaffected.

**Every call goes through the client this module is handed.** It never constructs one:
``run._client_for`` already dispatches on ``ModelSpec.provider_api`` and
``src/client.py`` refuses a mismatched route by name. That keeps the disk cache,
provider pinning, quota pacing, the retry taxonomy, the derived
timeouts and the manifest — all of which routing through RefChecker's own
LiteLLM transport would bypass. It also keeps the wrapper model-agnostic: ``--model``
stays the whole selection mechanism, and no Anthropic-specific code exists here.

**Nothing in this module may produce ``not_mentioned`` from a failure.** That is the
class pilot gate 4 found this detector over-calling (1.79x on ClimateCheck at n=600), so
a failure landing there would inflate the exact quantity under investigation — the
same corruption path that is closed for truncation. Abstention, an unparseable extraction and an
unresolved triplet each get their own kind, and none of them is ever summed into another.
"""

from __future__ import annotations

import json
import logging
from dataclasses import dataclass, field
from typing import Any, Final

from src.client import OpenRouterClient
from src.models import ModelSpec, SubCondition
from src.parse import (
    PARSE_FAILURE, REFCHECKER_LABEL, REFUSAL, SCHEMA_FAILURE, VerdictSchema,
    content_text, count_thinking_blocks, extract_provider, extract_usage,
    finish_reason_of, is_refusal, parse_response, reasoning_text, tool_input_of, was_truncated,
)


def _refused(body: Any) -> bool:
    """The call was refused (``stop_reason: "refusal"`` — the safety classifiers
    declined it, or on the CLI route another model answered for the requested one). The
    item is a refusal: missing data, never a label, and an extraction refusal is never
    re-called as if it were an empty answer.

    Through :func:`src.parse.is_refusal`, the one rule the direct path
    applies too, so the wrapper and the plain detector cannot disagree about a refusal: it also
    reads the OpenAI route's normalized reply (a truthy ``message.refusal``, or
    ``finish_reason: "content_filter"`` with no tool call). Reading
    ``stop_reason`` alone would re-ask an OpenAI refusal of an extraction call
    twice as an empty answer and then record it as an extraction parse failure. An OpenRouter
    body carries ``refusal: null`` at most, so every body without a content_filter stop reads
    exactly as before."""
    return is_refusal(body)
from src.prompting import REFCHECKER_CONDITION, RefCheckerPromptSet
from src.refchecker_aids import ReadingAids
from src.refchecker_vendor import (
    ABSTAIN, LABEL_CONTRADICTION, LABELS, VERDICT_OF_LABEL,
    major_agg, parse_claim_triplets, says_abstain, soft_agg, strict_agg,
    strip_extraction_preamble,
)

logger = logging.getLogger(__name__)

__all__ = [
    "ABSTAIN_KIND",
    "EXTRACTION_PARSE_FAILURE",
    "LABEL_TOOL",
    "CallRecord",
    "ItemOutcome",
    "RefCheckerConfig",
    "score_item",
]

#: The extractor declined — the response literally said ``Abstain``.
#:
#: Its own kind, never merged into any other counter and **never** ``not_mentioned``.
#: Every item in this study asserts something, so the expected count is **0**; a non-zero
#: count is reported loudly because it means extraction is misbehaving, not that a claim
#: was empty. On the triplet route it should be structurally impossible — neither
#: extraction prompt offers the word — so a non-zero count there is stranger still.
ABSTAIN_KIND: Final[str] = "abstain"

#: Extraction returned prose but **no triplet parsed out of it**.
#:
#: Distinct from :data:`ABSTAIN_KIND` on purpose. Upstream cannot tell them apart —
#: both arrive at ``strict_agg`` as ``[]`` and come back ``"Abstain"`` — and they are
#: exactly the two states that must stay separated: "the model declined" versus "the parse
#: found nothing".
EXTRACTION_PARSE_FAILURE: Final[str] = "extraction_parse_failure"

#: An extraction response that stayed truncated after its retries. Missing data, never a label.
EXTRACTION_TRUNCATED: Final[str] = "extraction_truncated"

#: The check call's forced tool. Its enum is RefChecker's own label space so their
#: checking prompt — which closes by naming exactly these three words — is vendored
#: byte-verbatim rather than edited. Translation to ``gold_3class`` happens once, in
#: :data:`~src.refchecker_vendor.VERDICT_OF_LABEL`.
LABEL_TOOL: Final[dict[str, Any]] = {
    "type": "function",
    "function": {
        "name": REFCHECKER_LABEL.tool_name,
        "description": "Record how the claim stands with respect to the reference.",
        "parameters": {
            "type": "object",
            "properties": {
                "verdict": {
                    "type": "string",
                    "enum": list(LABELS),
                    "description": "Entailment, Neutral or Contradiction.",
                }
            },
            "required": ["verdict"],
            "additionalProperties": False,
        },
    },
}

#: The batched checker's forced tool. One label per claim, in claim order.
#:
#: ``minItems == maxItems == n`` states the contract in the schema, but the schema is
#: **not** what makes it true — this endpoint takes no `response_format` and the forced
#: tool call is the only structure we get. The length is therefore re-checked in
#: :func:`_joint_labels`, and a mismatch is missing data.
JOINT_LABEL_TOOL_NAME: Final[str] = "submit_labels"


def joint_label_tool(n_claims: int) -> dict[str, Any]:
    """The forced tool for a batch of ``n_claims`` claims."""
    return {
        "type": "function",
        "function": {
            "name": JOINT_LABEL_TOOL_NAME,
            "description": (
                "Record how each claim stands with respect to the reference, one label "
                "per claim, in the same order the claims were given."
            ),
            "parameters": {
                "type": "object",
                "properties": {
                    "labels": {
                        "type": "array",
                        "items": {"type": "string", "enum": list(LABELS)},
                        "minItems": n_claims,
                        "maxItems": n_claims,
                        "description": (
                            f"Exactly {n_claims} label(s), one per claim, in order."
                        ),
                    }
                },
                "required": ["labels"],
                "additionalProperties": False,
            },
        },
    }


def _label_schema(spec: ModelSpec) -> VerdictSchema:
    """The check stage's :class:`VerdictSchema`, with the tool name this route returns.

    "What we sent" and "what the response calls it" are different questions, and
    RefChecker has its own parse sites that must ask the second. Matching ``submit_label``
    — the name we send — fails on the Claude Code CLI, which renames the block to
    ``StructuredOutput``. A live one-item probe showed it::

        returned: {"verdict": "Contradiction"}      <- the correct answer
        parse_response(REFCHECKER_LABEL) -> parse_failure
          no tool_use block named 'submit_label'; got ['StructuredOutput']

    **Every** sequential check call would be a parse failure on a perfectly good,
    in-enum label, and the item would then be recorded as ``SCHEMA_FAILURE`` — well past
    the 5% void threshold, on evidence our own lookup invented.

    **Only the name is route-dependent. The enum is not, and must not be.** It stays
    RefChecker's own ``Entailment | Neutral | Contradiction`` so their checking prompt is
    vendored byte-verbatim, and translation to ``gold_3class`` still happens once, in
    :data:`~src.refchecker_vendor.VERDICT_OF_LABEL`. On every HTTP route the name is
    already ``submit_label``, so this returns the shared :data:`REFCHECKER_LABEL`
    singleton **by identity** and no existing parse behaves differently.
    """
    name = spec.response_tool_name(LABEL_TOOL)
    if name == REFCHECKER_LABEL.tool_name:
        return REFCHECKER_LABEL
    return VerdictSchema(name, tuple(LABELS))


def _joint_labels(
    body: Any, n_claims: int, *, tool_name: str = JOINT_LABEL_TOOL_NAME
) -> list[str] | None:
    """Labels for one batch, or ``None`` if the batch could not be resolved.

    **This is the function that exists to not be upstream's.** RefChecker pads a short
    label list with ``'Neutral'`` and truncates a long one
    (``llm_checker.py:144-150``)::

        labels_list[_i] = labels_list[_i] + ['Neutral'] * (claim_n - len(labels_list[_i]))

    ``Neutral`` maps to ``not_mentioned`` — the class pilot gate 4 already found this
    detector over-calling at 1.71x — so padding manufactures more of the study's own
    dependent variable, silently, from a response that simply came back short.

    **A length mismatch fails the whole batch, not just the missing tail.** If 3 labels
    arrive for 5 claims, nothing says the 3 belong to claims 1-3: the alignment is
    unknown, so treating any of them as resolved is a guess. Missing data, never a label.

    There is deliberately **no prose fallback**. On a thinking arm a reasoning trace names
    all three labels while deliberating, and reading a list out of that would be a
    confident wrong answer rather than a parse failure.
    """
    # Through `parse.tool_input_of`, which reads both body shapes —
    # OpenRouter's `choices[0].message.tool_calls` and Anthropic's `content` blocks —
    # and applies the last-block-wins rule for the CLI's agent loop.
    #
    # Reading the OpenRouter shape inline would leave every batch unresolved on the Claude
    # Code CLI route and turn every item into a SCHEMA_FAILURE, even when the CLI answered
    # a 5-claim batch perfectly —
    # {"labels": ["Entailment","Entailment","Contradiction","Entailment","Neutral"]}.
    #
    # It is also strict about the tool name, deliberately: taking `tool_calls[0]`
    # whatever it was named would let a harness that emitted some other tool first have
    # its arguments read as labels.
    arguments, _n_blocks = tool_input_of(body if isinstance(body, dict) else {},
                                        tool_name)
    if not isinstance(arguments, dict):
        return None
    labels = arguments.get("labels")
    if not isinstance(labels, list):
        return None
    if len(labels) != n_claims:
        logger.warning(
            "batched checker returned %d label(s) for %d claim(s) — the whole batch is "
            "unresolved. NOT padded with Neutral: that is upstream's behaviour and it "
            "would invent `not_mentioned` verdicts",
            len(labels), n_claims,
        )
        return None
    if any(label not in LABELS for label in labels):
        return None
    return list(labels)


#: Same budget the direct arm gives a truncated verdict call.
_MAX_TRUNCATION_RETRIES: Final[int] = 2

#: Re-calls for an extraction that returned **no claims at all**.
#:
#: **This is only sound because the endpoint is not deterministic at temperature 0.**
#: Measured: three byte-identical requests to one item
#: returned 1, 0 and 2 triplets, and reasoning length varied up to 8.8x on the same
#: prompt. Under genuinely greedy decoding a re-call would return the same empty response
#: and this loop would be pure cost. It is **not** a way to fish for a better answer:
#: it fires only when *nothing* was extracted, never to replace one claim set with
#: another.
#:
#: **2 re-calls, matching the truncation budget** rather than inventing a new number.
#: Empty extractions ran at ~2.3% of 44 healthy calls; if independent, two re-calls put
#: the residue near 1 in 10^5, and a genuinely-empty item should not cost five slow calls
#: on a 65,536-token arm before it is recorded as the missing data it is.
_MAX_EMPTY_EXTRACTION_RETRIES: Final[int] = 2


class RefCheckerConfigError(ValueError):
    """A claim-format / joint / benchmark combination that upstream cannot run."""


@dataclass(frozen=True)
class RefCheckerConfig:
    """How one RefChecker run is configured.

    Refusals live in ``__post_init__``, mirroring ``SubCondition.__post_init__``'s
    rejection of ``tool_choice='required'`` (``src/models.py``): a configuration
    that cannot work should fail as a sentence at construction, not as a stack trace two
    hundred items into a run.
    """

    claim_format: str = "triplet"
    joint: bool = False
    joint_check_num: int = 5
    #: The claim-context variant, opt-in and **off by default**. Each check call also receives the item's
    #: whole ``candidate`` — the **claim** the fact triplets were extracted from — and,
    #: on TRIVIA+, the item's ``query``. Its prompts also rename the unit being judged:
    #: the **fact triplet** is checked, the **claim** is context, and neither word is
    #: used for the other. Extraction is untouched, so both arms judge the identical
    #: triplets and the check-stage prompt is the one and only variable.
    claim_context: bool = False
    #: The reading-aids variant, opt-in and **off by default**. Each batched check call also
    #: carries two reading aids beside the document — condition BR's evidence brief and the
    #: summary graph — read from existing stores and never generated. Extraction is untouched,
    #: so the run checks the identical triplets the claim-fix run checked.
    reading_aids: bool = False

    def __post_init__(self) -> None:
        if self.claim_format not in ("triplet", "subsentence"):
            raise RefCheckerConfigError(
                f"claim_format must be 'triplet' or 'subsentence', got "
                f"{self.claim_format!r}"
            )
        if self.joint and self.claim_format == "subsentence":
            raise RefCheckerConfigError(
                "--joint requires --claim-format triplet. Joint checking formats every "
                "claim as ('{c[0]}', '{c[1]}', '{c[2]}') (llm_checker.py:105), so a "
                "sub-sentence claim — which is a plain string — would be indexed by "
                "CHARACTER and its first three letters checked as a fact. Upstream does "
                "this silently and returns a label, which is worse than an error."
            )
        if self.joint and self.joint_check_num < 1:
            raise RefCheckerConfigError(
                f"joint_check_num must be at least 1, got {self.joint_check_num}"
            )
        if self.claim_context and self.claim_format == "subsentence":
            raise RefCheckerConfigError(
                "--claim-context requires --claim-format triplet. The variant exists "
                "because a TRIPLET can lose its meaning outside the sentence it was "
                "extracted from; a sub-sentence claim IS that sentence, so its context "
                "is largely itself. Upstream also ships no sub-sentence _Q checker to "
                "build a matched question-bearing pair from — it prepends the question "
                "to the reference instead (llm_checker.py:193-194) — so there is nothing "
                "to derive a matched context prompt from."
            )
        if self.reading_aids and not (self.joint and self.claim_context):
            raise RefCheckerConfigError(
                "--check-aids requires --joint and --claim-context. Its check prompts are "
                "derived from the claim-fix BATCHED pair and exist for no other "
                "configuration, and the run it exists to be compared with is that one."
            )

    # -- benchmark-level refusals ---------------------------------------------------
    def assert_runnable_over(self, items: list[dict[str, Any]]) -> None:
        """Refuse a format the loaded items cannot support, **before the first call**.

        Both refusals come from upstream limitations that are question-shaped, and every
        ClimateCheck item carries ``query = None``:

        * sub-sentence extraction raises ``NotImplementedError`` without a question
          (``llm_extractor.py:59-62``);
        * joint checking uses ``JOINT_CHECKING_PROMPT_Q`` unconditionally
          (``llm_checker.py:87``).

        Checked once over the whole item set rather than per item, so a mixed-benchmark
        file fails at the gate instead of part-way through.
        """
        queryless = [i for i in items if not (i.get("query") or "").strip()]
        if not queryless:
            return
        benchmarks = sorted({i["benchmark"] for i in queryless})
        if self.claim_format == "subsentence":
            raise RefCheckerConfigError(
                f"--claim-format subsentence cannot run over {len(queryless)} item(s) "
                f"that carry no query (benchmarks: {benchmarks}). RefChecker's "
                f"sub-sentence extractor raises NotImplementedError when the question is "
                f"absent (llm_extractor.py:59-62) — there is no question-free variant of "
                f"that prompt. Use --claim-format triplet, which has one."
            )
        # `--joint` is not refused here, although upstream's only batched
        # prompt hard-codes a `### Question:` block and every ClimateCheck query is None:
        # a question-free batched prompt of our own removes that blocker, so batching
        # runs on both benchmarks, and neither sees a question at check time.

    def cache_suffix(self) -> str:
        """Appended to a **check** call's composed ``item_id`` — only when non-default.

        The same conditional discipline ``system_prefix`` and ``tool_choice`` use in
        ``client.cache_key``, and load-bearing for the same reason: the first run's
        configuration (triplet, sequential) must address without it, so that adding
        sub-sentence support later cannot move a single triplet-run key.
        """
        bits = []
        if self.claim_format != "triplet":
            bits.append(self.claim_format)
        if self.joint:
            bits.append("joint")
        # Appended last, so the plain `@joint` becomes `@joint-context` and every
        # key the existing joint runs wrote keeps its exact address. A context run and a
        # plain run can therefore never serve each other a cached check — which is the
        # whole basis of the paired comparison, since the two differ only in this prompt.
        if self.claim_context:
            bits.append("context")
        # Appended after `context`, so `@joint-context` keys keep their exact
        # address and only the aids run gets `@joint-context-aids`.
        if self.reading_aids:
            bits.append("aids")
        return ("@" + "-".join(bits)) if bits else ""

    def extract_cache_suffix(self) -> str:
        """The same, for an **extraction** call — and ``joint`` is deliberately absent.

        **Batching changes how claims are checked, not how they are extracted.** The
        extraction call is byte-identical in both modes, so keying it on ``joint`` made a
        joint run re-extract instead of reusing the sequential run's cached extraction —
        and because this endpoint is not deterministic at temperature 0,
        it came back with a *different set of claims*. Measured on
        ``climatecheck:claim3657``: 5 triplets sequentially, 4 under joint.

        That is not merely wasted calls. It would make the two modes differ in **which
        claims they judged**, so a joint-vs-sequential comparison would measure extraction
        noise and batching together and could not separate them.

        ``claim_format`` stays, because it genuinely does change the extraction prompt.

        **``claim_context`` is absent here for exactly the same reason as ``joint``,
        and it matters more.** The context variant exists to be compared row for
        row against the committed joint(5) runs; if extraction re-ran, this endpoint's
        non-determinism at temperature 0 would hand it a *different set of triplets* and
        the comparison would measure extraction noise and the prompt change together,
        with no way to separate them. Re-serving the cached extraction is what makes the
        two arms judge the identical claims.

        **``reading_aids`` is absent for the same reason again**: the aids run
        is compared row for row with the claim-fix run, and only the check prompt may
        differ between them.
        """
        return f"@{self.claim_format}" if self.claim_format != "triplet" else ""


@dataclass
class CallRecord:
    """One API call inside an item's tree, for accounting and the chain sidecar."""

    stage: str                      # "extract" | "check"
    index: int | None               # triplet index on a check call
    from_cache: bool
    finish_reason: str | None
    provider: str | None
    truncated: bool
    prompt_tokens: int | None
    completion_tokens: int | None
    reasoning_tokens: int | None
    reasoning: str = ""             # gitignored sidecar only, never a committed field
    #: Thinking-block count, 0 on every OpenRouter body. On the Claude Code CLI
    #: route this is the only thinking signal there is: `reasoning_chars` is 0 on every
    #: item by construction, so a hard-coded 0 in the prediction row would read as "the
    #: model did not think" — the confident null the thinking probe exists to prevent.
    thinking_blocks: int = 0


@dataclass
class ItemOutcome:
    """Everything one item's tree produced. ``run.py`` turns this into one row."""

    item_id: str
    pred_3class: str                       # a gold class, or PARSE_FAILURE
    parse_status: str
    parse_detail: str = ""
    failure_kind: str | None = None
    #: The sensitivity check. ``None`` when nothing resolved.
    pred_major: str | None = None
    #: Descriptive only — a distribution, never scored directly.
    soft: dict[str, float] = field(default_factory=dict)
    n_triplets: int = 0
    n_triplets_failed: int = 0
    label_counts: dict[str, int] = field(default_factory=dict)
    recovered_by_contradiction: bool = False
    #: Re-calls spent because extraction came back with no claims. Counted even when the
    #: retry failed, so the cost is visible whether or not it worked.
    n_extraction_retries: int = 0
    #: Re-calls spent on truncated responses, summed over the whole tree.
    #:
    #: Surfaced because ``run.py`` accumulates its own helper's count and this module
    #: has a second copy of that helper — without this field a truncation inside the wrapper
    #: would be logged and then reported as **0**. The first RefChecker run spent ~34 of its
    #: 78 minutes on two such calls.
    n_truncation_retries: int = 0
    #: An empty extraction that a re-call turned into claims. Its own flag, never
    #: summed into :data:`EXTRACTION_PARSE_FAILURE` — one counts rescues, the other counts
    #: items that stayed empty, and adding them answers neither question.
    rescued_by_extraction_retry: bool = False
    calls: list[CallRecord] = field(default_factory=list)
    #: Source-derived text. Sidecar only — a triplet from a TRIVIA+ sentence is a
    #: derivative of a CC BY-NC-ND work, exactly like a reasoning chain.
    triplets: list[tuple[str, str, str]] = field(default_factory=list)
    triplet_labels: list[str | None] = field(default_factory=list)

    @property
    def n_calls(self) -> int:
        return len(self.calls)

    @property
    def ok(self) -> bool:
        return self.pred_3class != PARSE_FAILURE


def _call_with_truncation_retry(
    client: OpenRouterClient, *, call_kwargs: dict[str, Any], evict_kwargs: dict[str, Any],
) -> tuple[Any, int]:
    """Call once, re-calling while the response is truncated. Returns ``(body, n)``.

    **The truncated entry is evicted before re-calling.** Without that the client
    serves the cached truncation straight back and the retry is a no-op that fixes
    nothing — a cached failure made permanent. Same rule the direct arm applies in
    ``run._call_with_truncation_retry``; duplicated rather than shared because the
    extraction call has no tool call to parse and so cannot use that function's
    parse-driven loop.
    """
    truncations = 0
    while True:
        result = client.call(**call_kwargs)
        if not was_truncated(result.body) or truncations >= _MAX_TRUNCATION_RETRIES:
            return result, truncations
        truncations += 1
        logger.warning(
            "%s truncated at max_tokens=%d (attempt %d/%d) — evicting and re-calling; "
            "this is missing data, not a verdict",
            call_kwargs["item_id"], call_kwargs["max_tokens"], truncations,
            _MAX_TRUNCATION_RETRIES,
        )
        client.evict(**evict_kwargs)


def _record(result: Any, stage: str, index: int | None) -> CallRecord:
    usage = extract_usage(result.body)
    return CallRecord(
        stage=stage, index=index, from_cache=result.from_cache,
        # `finish_reason_of` reads OpenRouter's `choices[0].finish_reason` or
        # Anthropic's top-level `stop_reason`, byte-identically to an inline read
        # for OpenAI-shaped bodies. An inline `choices[0]` read returns None on every
        # Claude Code CLI row, where the direct path correctly records "tool_use".
        finish_reason=finish_reason_of(result.body)
        if isinstance(result.body, dict) else None,
        provider=extract_provider(result.body), truncated=was_truncated(result.body),
        prompt_tokens=usage.get("prompt_tokens"),
        completion_tokens=usage.get("completion_tokens"),
        reasoning_tokens=usage.get("reasoning_tokens"),
        reasoning=reasoning_text(result.body),
        thinking_blocks=count_thinking_blocks(result.body)
        if isinstance(result.body, dict) else 0,
    )


def score_item(
    client: OpenRouterClient,
    *,
    item: dict[str, Any],
    sub: SubCondition,
    prompts: RefCheckerPromptSet,
    config: RefCheckerConfig,
    condition: str = REFCHECKER_CONDITION,
    aids: ReadingAids | None = None,
) -> ItemOutcome:
    """Run one item's whole call tree and aggregate it into one verdict.

    ``aids`` carries the item's reading aids under ``config.reading_aids`` and
    must be ``None`` otherwise; a mismatch either way is refused, so an aids run can
    never check a batch without its aids and a plain run can never be handed some.

    **Raises rather than returning a partial outcome** when the day's budget is spent
    or the user interrupts. The rule: a prediction row is written
    only when every call for the item has resolved, so an item interrupted mid-tree is
    abandoned **un-written** and re-attempted next session. Calls already made are
    cached, so the retry pays only for the remainder. ``ClientError`` is *not* caught
    here either — ``run.py`` catches it per item and records the whole item as one
    failure row.
    """
    item_id = item["item_id"]
    if config.reading_aids != (aids is not None):
        raise RefCheckerConfigError(
            f"{item_id}: reading_aids={config.reading_aids} but aids "
            f"{'were' if aids is not None else 'were not'} supplied")
    if aids is not None and aids.item_id != item_id:
        raise RefCheckerConfigError(
            f"{item_id} was handed {aids.item_id}'s reading aids")
    suffix = config.cache_suffix()
    calls: list[CallRecord] = []
    # The arm's route-specific request config. `run.py`'s direct path threads this in,
    # and `score_item` builds its own kwargs, so it must add it too — otherwise on the
    # Claude Code CLI route, where `--effort` is derived from `output_config`, every
    # RefChecker call would omit the flag and run at the CLI's own default effort.
    #
    # Three arms named effort_high / effort_xhigh / effort_max would then produce
    # three distinct cache keys, three separate runs and three sets of tables at one effort
    # level, with nothing raising a warning: `sub_condition` is in the key so the runs
    # look separate, and the cached-entry staleness guard compares `None != None`. An
    # effort ladder made entirely of re-ask noise, and no error anywhere.
    #
    # Empty on every OpenRouter arm, so those call sites are byte-identical.
    route_kwargs = sub.call_kwargs()
    # The tool name this transport returns the label under — not the one we send.
    label_schema = _label_schema(client.spec)
    joint_tool_name = client.spec.response_tool_name(joint_label_tool(1))

    # --- 1. extraction --------------------------------------------------------------
    # Not `suffix`: extraction is identical under joint and sequential, so keying it on
    # `joint` re-extracts and (this endpoint being non-deterministic) yields a different
    # claim set. See `RefCheckerConfig.extract_cache_suffix`.
    extract_id = f"{item_id}#extract{config.extract_cache_suffix()}"
    extract_kwargs = dict(
        item_id=extract_id, prompt_condition=condition, sub_condition=sub.name,
        prompt_sha256=prompts.extract_sha256, system_prefix=sub.system_prefix,
        # No tool. RefChecker's extractor returns prose containing ("s","p","o")
        # lines and pulls them out by regex; there is no verdict schema to force. The
        # thinking probe measured that an un-tooled call to this endpoint puts the answer in
        # `content` and the deliberation in `reasoning`, cleanly separated.
        send_tools=False,
    )
    extract_call_kwargs = {
        **extract_kwargs,
        "messages": prompts.render_extract(
            candidate=item["candidate"], query=item["query"]),
        "max_tokens": sub.max_tokens, "reasoning": sub.reasoning,
        "omit_reasoning": sub.reasoning is None, **route_kwargs,
    }
    raw, triplets, n_trunc, n_empty_retries, n_trunc_total = "", [], 0, 0, 0
    while True:
        result, n_trunc = _call_with_truncation_retry(
            client, call_kwargs=extract_call_kwargs, evict_kwargs=extract_kwargs,
        )
        n_trunc_total += n_trunc
        # Every attempt is a real billed call and is accounted as one, so `calls/item`
        # reports what the run actually spent rather than what it ideally would have.
        calls.append(_record(result, "extract", None))
        if _refused(result.body):
            # Not an empty extraction. Re-calling a refusal is fishing for a
            # different decision, and it is the item's outcome, not a missing claim set.
            return ItemOutcome(
                item_id, PARSE_FAILURE, REFUSAL,
                "the extraction call was refused — MISSING DATA, never a label",
                REFUSAL, calls=calls, n_extraction_retries=n_empty_retries,
                n_truncation_retries=n_trunc_total,
            )
        if was_truncated(result.body):
            break                       # truncation is its own kind; handled below
        raw = strip_extraction_preamble(content_text(result.body))
        triplets = parse_claim_triplets(raw)
        # An `Abstain` is not retried. It is a decision the extractor made, not a
        # dropped response, and re-calling until it says something else is fishing for a
        # different answer rather than recovering a lost one.
        if triplets or says_abstain(raw) or n_empty_retries >= _MAX_EMPTY_EXTRACTION_RETRIES:
            break
        n_empty_retries += 1
        logger.warning(
            "%s extracted no claims (%d chars of content) — evicting and re-calling "
            "(attempt %d/%d). This endpoint is not deterministic at temperature 0, so a "
            "re-call can genuinely differ",
            extract_id, len(raw), n_empty_retries, _MAX_EMPTY_EXTRACTION_RETRIES,
        )
        # Without this the client serves the cached empty response straight back and
        # the retry is a no-op — a cached failure made permanent, the same trap the
        # truncation retry above closes.
        client.evict(**extract_kwargs)

    # Rebound after every check call — the check loop adds to `n_trunc_total`, so this
    # must be re-read at each return site rather than frozen here.
    def _meta() -> dict[str, Any]:
        return dict(
            n_extraction_retries=n_empty_retries,
            rescued_by_extraction_retry=bool(triplets) and n_empty_retries > 0,
            n_truncation_retries=n_trunc_total,
        )

    extract_meta = _meta()

    if was_truncated(result.body):
        return ItemOutcome(
            item_id, PARSE_FAILURE, PARSE_FAILURE,
            f"extraction stopped at the max_tokens ceiling after "
            f"{n_trunc} retries — MISSING DATA, never a label",
            EXTRACTION_TRUNCATED, calls=calls, **extract_meta,
        )

    if not triplets:
        abstained = says_abstain(raw)
        return ItemOutcome(
            item_id, PARSE_FAILURE, PARSE_FAILURE,
            ("extractor returned 'Abstain'"
             if abstained else
             f"extraction returned prose but no triplet parsed out of it, after "
             f"{n_empty_retries} re-call(s)")
            + " — this is NOT not_mentioned (req. 2)",
            ABSTAIN_KIND if abstained else EXTRACTION_PARSE_FAILURE,
            calls=calls, **extract_meta,
        )

    def _triplet_text(triplet: tuple[str, str, str]) -> str:
        """The rendered fact triplet — not "the claim".

        Upstream's checking prompts call this string the claim, and the claim-context prompts
        deliberately do not: there the **claim** is the candidate text the triplet was
        extracted from, and it now travels in the same request. Local names follow the
        prompts so the two cannot be read past each other.
        """
        return f'("{triplet[0]}", "{triplet[1]}", "{triplet[2]}")'

    # --- 2a. batched checking --------------------------------------------------------
    if config.joint:
        labels: list[str | None] = []
        size = config.joint_check_num
        batches = [triplets[i:i + size] for i in range(0, len(triplets), size)]
        for batch_index, batch in enumerate(batches):
            check_id = f"{item_id}#check:joint:{batch_index}{suffix}"
            if aids is not None:
                # The aids join the key inside item_id (`#aids:<12 hex>`), as
                # BR's briefs (`#br:`) and GR's graphs (`#gr:`) do, so a changed brief or
                # graph can never be served a verdict written about the old one.
                check_id = aids.cache_item_id(check_id)
            check_kwargs = dict(
                item_id=check_id, prompt_condition=condition, sub_condition=sub.name,
                # Its own stage hash, so a joint run cannot serve — or orphan — a
                # sequential run's cached checks. The `@joint` suffix on `item_id`
                # separates them a second time. The claim-context variant has a third hash
                # of its own, for the same two reasons again, and the reading-aids one a fourth.
                prompt_sha256=(prompts.check_joint_context_aids_sha256 if aids is not None
                               else prompts.check_joint_context_sha256
                               if config.claim_context
                               else prompts.check_joint_sha256),
                system_prefix=sub.system_prefix, tool_choice=sub.tool_choice,
                # The tool object, not its name. `client.evict` derives the key
                # through the same `_tool_key_parts` the matching `call` used, so a route
                # that keys on the schema's shape (the CLI does) is addressed
                # correctly without this module knowing which route it is on. Passing a
                # bare name could not work there: a name does not determine a shape, so
                # every eviction would compute an address that had never been written and
                # delete nothing, silently — a cached failure made permanent.
                tool=joint_label_tool(len(batch)),
            )
            result, n_trunc_check = _call_with_truncation_retry(
                client,
                call_kwargs={
                    # No filter: every key in `check_kwargs` is accepted by BOTH `call`
                    # and `evict`, which is what stops the two disagreeing about a key.
                    **check_kwargs,
                    # No `query`: the batched prompt is question-free on both
                    # benchmarks by design. The claim-context variant restores it — but
                    # only where one exists, so ClimateCheck (query None on every row)
                    # still sees none and its prompt differs from the plain one by the context
                    # block alone. The two halves do not change by the same amount.
                    "messages": (
                        # The claim-fix prompt plus the two reading aids.
                        prompts.render_check_joint_context_aids(
                            evidence=item["evidence"],
                            triplets=[_triplet_text(t) for t in batch],
                            claim=item["candidate"], query=item["query"],
                            reference_brief=aids.reference_brief,
                            summary_graph=aids.summary_graph)
                        if aids is not None else
                        prompts.render_check_joint_context(
                            evidence=item["evidence"],
                            triplets=[_triplet_text(t) for t in batch],
                            claim=item["candidate"], query=item["query"])
                        if config.claim_context else
                        prompts.render_check_joint(
                            evidence=item["evidence"],
                            claims=[_triplet_text(t) for t in batch])),
                    "max_tokens": sub.max_tokens, "reasoning": sub.reasoning,
                    "omit_reasoning": sub.reasoning is None, **route_kwargs,
                },
                evict_kwargs=check_kwargs,
            )
            n_trunc_total += n_trunc_check
            calls.append(_record(result, "check_joint", batch_index))
            if _refused(result.body):
                return ItemOutcome(
                    item_id, PARSE_FAILURE, REFUSAL,
                    f"check batch {batch_index} was refused — MISSING DATA, never a "
                    f"label", REFUSAL, n_triplets=len(triplets), calls=calls,
                    triplets=triplets, **_meta(),
                )
            got = _joint_labels(result.body, len(batch),
                                tool_name=joint_tool_name)
            # An unresolved batch contributes one `None` per claim — never a label.
            labels.extend(got if got is not None else [None] * len(batch))
        return _aggregate(item_id, triplets, labels, calls, _meta())

    # --- 2b. one check call per triplet ----------------------------------------------
    labels = []
    for index, triplet in enumerate(triplets):
        check_id = f"{item_id}#check:{index}{suffix}"
        check_kwargs = dict(
            item_id=check_id, prompt_condition=condition, sub_condition=sub.name,
            prompt_sha256=(prompts.check_context_sha256 if config.claim_context
                           else prompts.check_sha256),
            system_prefix=sub.system_prefix,
            # The tool object — see the joint branch above for why a bare name
            # cannot address a cached response on every route.
            tool_choice=sub.tool_choice, tool=LABEL_TOOL,
        )
        triplet_text = _triplet_text(triplet)
        result, n_trunc_check = _call_with_truncation_retry(
            client,
            call_kwargs={
                **check_kwargs,
                # The claim-context variant attaches the item's whole `candidate` as the
                # claim the triplet came from. Sequential checking already sends the question
                # on TRIVIA+ (upstream's own `_Q` rule), so here the claim block is the only
                # difference from the plain arm.
                #
                # The two renderers name the same string differently on purpose:
                # upstream's prompt calls the triplet `claim=`, the claim-context one calls it
                # `triplet=` and keeps `claim=` for the candidate.
                "messages": (
                    prompts.render_check_context(
                        evidence=item["evidence"], triplet=triplet_text,
                        claim=item["candidate"], query=item["query"])
                    if config.claim_context else
                    prompts.render_check(
                        evidence=item["evidence"], claim=triplet_text,
                        query=item["query"])),
                "max_tokens": sub.max_tokens, "reasoning": sub.reasoning,
                "omit_reasoning": sub.reasoning is None, **route_kwargs,
            },
            evict_kwargs=check_kwargs,
        )
        n_trunc_total += n_trunc_check
        calls.append(_record(result, "check", index))
        if _refused(result.body):
            return ItemOutcome(
                item_id, PARSE_FAILURE, REFUSAL,
                f"the check call for triplet {index} was refused — MISSING DATA, never a "
                f"label", REFUSAL, n_triplets=len(triplets), calls=calls,
                triplets=triplets, **_meta(),
            )
        parsed = parse_response(
            result.body, allow_content_regex=bool(sub.allow_content_regex),
            # The tool name this route returns, enum unchanged. See _label_schema.
            schema=label_schema,
        )
        labels.append(parsed.verdict if parsed.ok else None)

    return _aggregate(item_id, triplets, labels, calls, _meta())


def _aggregate(
    item_id: str,
    triplets: list[tuple[str, str, str]],
    labels: list[str | None],
    calls: list[CallRecord],
    meta: dict[str, Any],
) -> ItemOutcome:
    """Collapse per-claim labels into one item verdict. Shared by both check modes.

    Batched and sequential checking differ only in **how** the labels were obtained; once
    a list of labels exists, one unresolved claim means the same thing either way. Sharing
    this is what stops the two modes drifting into different aggregation rules.
    """
    resolved = [label for label in labels if label is not None]
    n_failed = len(labels) - len(resolved)
    counts = {label: resolved.count(label) for label in LABELS if resolved.count(label)}
    common = dict(
        n_triplets=len(triplets), n_triplets_failed=n_failed, label_counts=counts,
        calls=calls, triplets=triplets, triplet_labels=labels, **meta,
    )

    if n_failed:
        # The one sound short-circuit. `Contradiction` wins outright under
        # `strict_agg`, so no unresolved triplet can overturn it and the verdict is
        # determined at every scope. A resolved `Neutral` gets no such rescue: an
        # unresolved triplet could still be a contradiction, so the answer is genuinely
        # unknown — and resolving it toward `not_mentioned` would manufacture more of the
        # effect this study is measuring.
        if LABEL_CONTRADICTION in resolved:
            return ItemOutcome(
                item_id, VERDICT_OF_LABEL[LABEL_CONTRADICTION], "tool_call",
                f"{n_failed}/{len(labels)} triplet(s) unresolved, but a resolved "
                f"Contradiction determines strict_agg outright",
                None, pred_major=VERDICT_OF_LABEL[major_agg(resolved)],
                soft=soft_agg(resolved), recovered_by_contradiction=True, **common,
            )
        return ItemOutcome(
            item_id, PARSE_FAILURE, PARSE_FAILURE,
            f"{n_failed}/{len(labels)} triplet(s) unresolved and no resolved "
            f"Contradiction — strict_agg's verdict is undetermined, so the item is "
            f"missing data rather than a label",
            SCHEMA_FAILURE, **common,
        )

    aggregated = strict_agg(resolved)
    if aggregated == ABSTAIN:  # unreachable: `resolved` is non-empty here
        return ItemOutcome(item_id, PARSE_FAILURE, PARSE_FAILURE,
                           "strict_agg returned Abstain over a non-empty label list",
                           ABSTAIN_KIND, **common)
    return ItemOutcome(
        item_id, VERDICT_OF_LABEL[aggregated], "tool_call",
        f"strict_agg over {len(resolved)} triplet(s)", None,
        pred_major=VERDICT_OF_LABEL[major_agg(resolved)], soft=soft_agg(resolved),
        **common,
    )
