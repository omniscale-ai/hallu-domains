"""Response parser.

Turns a raw OpenRouter response body into one of the three verdicts, or
``parse_failure``. Structure comes from the **forced tool call**, not from
``response_format`` — the free endpoint does not support JSON-schema output, and
sending it either fails the request (with ``require_parameters: true``) or is silently
dropped (without it), which would leave you believing you had schema-constrained output
when you did not.

Order of attempts:

0. A refusal — a truthy ``message.refusal`` first, before anything is read; after the tool
   calls, ``finish_reason: content_filter`` with no tool call — is ``failure_kind: refusal``,
   never a label (the OpenAI Responses route normalizes its refusals to these).
1. ``choices[0].message.tool_calls[*].function.arguments`` -> ``verdict``.
2. Regex fallback over ``choices[0].message.content``, for the case where the model
   answers in prose instead of calling the tool.
3. Otherwise ``parse_failure``.

Parse failures are excluded from metrics **but reported in every table**; above 5% on a
stratum that stratum's comparison is void.

This module also extracts the three things the pilot gates and the run manifest need
from a response: whether reasoning came back, which provider served it, and token usage.
"""

from __future__ import annotations

import json
import logging
import re
from dataclasses import dataclass, field
from collections.abc import Sequence
from typing import Any, Final

from src.schema import GOLD_3CLASS

logger = logging.getLogger(__name__)

__all__ = [
    "PARSE_FAILURE",
    "REFUSAL",
    "SCHEMA_FAILURE",
    "REFCHECKER_LABEL",
    "SUBMIT_VERDICT",
    "SUBMIT_VERDICT_UNSURE",
    "TOOL_NAME",
    "TRUNCATED",
    "UNSURE",
    "UNSURE_TOOL_NAME",
    "ParseResult",
    "VerdictSchema",
    "content_text",
    "count_thinking_blocks",
    "extract_provider",
    "extract_usage",
    "finish_reason_of",
    "has_tool_call",
    "is_refusal",
    "parse_response",
    "reasoning_text",
    "tool_input_of",
    "was_truncated",
]

#: The forced verdict tool.
TOOL_NAME: Final[str] = "submit_verdict"

PARSE_FAILURE: Final[str] = "parse_failure"

#: The fallback pattern over prose content.
_VERDICT_RE: Final[re.Pattern[str]] = re.compile(
    r"\b(supported|contradicted|not_mentioned)\b", re.IGNORECASE
)


@dataclass(frozen=True)
class VerdictSchema:
    """Which tool name and which enum a response is parsed against.

    Exists because the RefChecker wrapper forces a tool whose enum is
    RefChecker's own ``Entailment | Neutral | Contradiction`` rather than the three verdict
    labels — a deliberate choice, so their checking prompt can be vendored **byte-
    verbatim** while the output constraint stays ours. The prompt's closing line already
    names those three words, so prompt and schema agree instead of instructing two
    different vocabularies. Translation to ``gold_3class`` happens once, in
    :data:`src.refchecker_vendor.VERDICT_OF_LABEL`, not scattered through the parser.

    **The default is the standard verdict schema and every existing caller gets it.** ``values`` is
    ``GOLD_3CLASS`` and the canonical spelling is lower-case, so :meth:`canonical`
    reduces to the historical ``verdict.strip().lower()`` and every parse in the project
    behaves exactly as it did. That equivalence is pinned by the existing suite, which
    passes the default everywhere.
    """

    tool_name: str
    #: Canonical spellings, in the order the tool's ``enum`` lists them. Matching is
    #: case-insensitive; the canonical form is what gets returned.
    values: tuple[str, ...]
    #: When set, the verdict lives one level down, inside ``arguments[unwrap_key]``
    #: rather than at the top of the tool input.
    #:
    #: Used by the audit-record condition's nested schema and **``None`` for every other
    #: caller**, so the unwrap is skipped entirely and each one parses byte-for-byte as before.
    #:
    #: The nesting is not cosmetic and it is not a style choice — it is the fix for the
    #: Claude Code CLI's agent loop. Measured: a flat nine-property schema made the CLI
    #: emit its own template placeholder ``$PARAMETER_NAME`` as the single parameter
    #: name and stuff the whole object inside it, which the harness then rejected and
    #: re-asked — 29 of 40 items, at 3.1x the input tokens. Collapsing the same nine
    #: properties into one object property took the placeholder to 0 of 14 and the loop
    #: rate to 21%. Two top-level properties was not enough (still 5/5); it has to be
    #: exactly one, which is why this is a wrapper key and not a partial nesting.
    unwrap_key: str | None = None
    pattern: re.Pattern[str] = field(init=False, repr=False, compare=False)

    def __post_init__(self) -> None:
        object.__setattr__(self, "pattern", re.compile(
            r"\b(" + "|".join(re.escape(v) for v in self.values) + r")\b", re.IGNORECASE
        ))

    def canonical(self, raw: str) -> str | None:
        """The canonical spelling of ``raw``, or ``None`` if it is outside the enum."""
        folded = raw.strip().casefold()
        for value in self.values:
            if value.casefold() == folded:
                return value
        return None


#: The standard verdict tool. The default everywhere; do not pass it explicitly.
SUBMIT_VERDICT: Final[VerdictSchema] = VerdictSchema(TOOL_NAME, tuple(GOLD_3CLASS))

#: The RefChecker check call's tool. Its enum is RefChecker's label space, so the
#: vendored checking prompt needs no edit. Never used for an item-level verdict directly
#: — ``VERDICT_OF_LABEL`` maps it, and ``strict_agg`` decides the item.
REFCHECKER_LABEL: Final[VerdictSchema] = VerdictSchema(
    "submit_label", ("Entailment", "Neutral", "Contradiction")
)

#: Condition ``UN``'s fourth verdict — the escape hatch, not a label.
#:
#: **This is a third outcome and it is never summed with either of the other two.**
#: A returned ``unsure`` is a *successful* forced tool call — the tool bound, the enum
#: held, the model answered the question it was asked — so it carries
#: ``parse_status: "tool_call"`` and ``failure_kind: None``, exactly like a verdict. What
#: it does **not** do is enter a metric: ``score.score_cell`` filters it out with its own
#: counter and its own rate, ahead of the guard that refuses a ``pred_3class`` outside
#: ``GOLD_3CLASS``.
#:
#: **It must never be folded into ``parse_failure_rate``.** The protocol voids a stratum whose
#: parse-failure rate exceeds 5%, so an arm that abstained on 20% of items would be
#: voided on evidence the error path invented — the same reasoning that keeps
#: :data:`TRUNCATED` and :data:`SCHEMA_FAILURE` as two counters rather than one.
#:
#: **And it is never mapped onto ``not_mentioned``.** Telling the two apart is the
#: entire point of the condition: ``not_mentioned`` is a finding about the source,
#: ``unsure`` is a statement about the model. Collapsing them re-creates the three-value
#: arm the condition exists to look inside.
UNSURE: Final[str] = "unsure"

#: The tool condition ``UN`` forces. **Its own name**, deliberately, so the standard
#: ``submit_verdict`` is untouched and ``client.cache_key``'s existing
#: ``if tool_name != _DEFAULT_TOOL_NAME`` conditional appends ``tool=…`` for this
#: condition and nothing at all for every other one — no pre-existing key moves.
UNSURE_TOOL_NAME: Final[str] = "submit_verdict_unsure"

#: Condition ``UN``'s schema: the three standard labels plus :data:`UNSURE`, under its own tool name.
#:
#: The same extension point :data:`REFCHECKER_LABEL` uses, and for the same reason —
#: ``VerdictSchema`` exists precisely so a route with a different enum does not have to
#: widen the shared one. :data:`SUBMIT_VERDICT` and :func:`schema_for_tool`'s default are
#: untouched, so every existing caller parses byte-for-byte as it did, including by
#: identity on the shared singleton.
#:
#: ``unsure`` is last, after the three, because the order here is the order the tool's
#: ``enum`` lists them and the prompt introduces it fourth. Nothing downstream depends on
#: the position — :meth:`VerdictSchema.canonical` is a membership test — but the two
#: agreeing is what stops a reader inferring a precedence that does not exist.
SUBMIT_VERDICT_UNSURE: Final[VerdictSchema] = VerdictSchema(
    UNSURE_TOOL_NAME, (*GOLD_3CLASS, UNSURE)
)


def schema_for_tool(
    tool_name: str, *, unwrap_key: str | None = None,
    values: Sequence[str] | None = None,
) -> VerdictSchema:
    """The standard schema unless a route delivers the verdict under a different tool name.

    Only the Claude Code CLI route does: it has no forced ``tool_choice``, so
    structure comes from ``--json-schema``, which the CLI implements as a tool named
    ``StructuredOutput``. **The enum is unchanged** — same three labels, same canonical
    spellings — so only the name a block is matched on differs. Returns the shared
    :data:`SUBMIT_VERDICT` singleton for the standard name, so every existing caller is
    byte-identical and no cached parse behaves differently.

    ``unwrap_key`` defaults to ``None``, so every existing call site returns exactly
    what it always did — including the shared :data:`SUBMIT_VERDICT` singleton, by
    identity. It is set only by the audit-record condition's nested tool, whose verdict
    sits one level down.

    ``values`` likewise defaults to ``None``, meaning the three standard labels. It is
    passed **only** by condition ``UN``, whose tool carries a fourth enum value.

    **The enum could not be inferred from ``tool_name`` here, and inferring it would
    be a real bug rather than a shortcut.** On the Claude Code CLI route every tool comes
    back renamed ``StructuredOutput`` whatever it was sent as, so a name-keyed
    lookup would silently hand that route the three-value schema for a four-value tool
    and read every abstention as *outside the enum* — a `schema_failure` on a call that
    bound perfectly. The caller knows which enum it sent; it says so.
    """
    if tool_name == TOOL_NAME and unwrap_key is None and values is None:
        return SUBMIT_VERDICT
    return VerdictSchema(
        tool_name,
        tuple(GOLD_3CLASS) if values is None else tuple(values),
        unwrap_key=unwrap_key,
    )

_STATUS_TOOL_CALL: Final[str] = "tool_call"
_STATUS_TOOL_ARGS_REGEX: Final[str] = "tool_args_regex"
_STATUS_CONTENT_REGEX: Final[str] = "content_regex"

#: Generation stopped at the ``max_tokens`` ceiling before a tool call was emitted.
#:
#: **This is missing data and must never become a label.** A thinking model emits its
#: thought block *before* the tool call, in the same turn, and both share one
#: ``max_tokens`` budget — so a scratchpad that runs long produces no ``tool_calls``
#: entry at all. Forced ``tool_choice`` cannot rescue it: forcing a tool constrains
#: *what* may be emitted, not *whether* generation reaches the point of emitting it.
#: Mapping this to ``not_mentioned`` would corrupt precisely the class under
#: investigation, with no error and no failing test. It is retried; if it survives
#: retries it is a parse failure, counted separately from a schema failure.
TRUNCATED: Final[str] = "truncated_no_tool_call"

#: The model produced output but the forced schema did not bind — prose instead of a
#: tool call, a verdict outside the enum, malformed arguments. Genuinely the detector
#: misbehaving, unlike :data:`TRUNCATED`, which is the budget misbehaving.
SCHEMA_FAILURE: Final[str] = "schema_failure"

#: Anthropic's safety classifiers declined the request — ``stop_reason: "refusal"``,
#: arriving as a normal HTTP 200 with empty or partial content. **No OpenRouter
#: analogue exists.**
#:
#: Its own status and its own ``failure_kind``, never merged into truncation or
#: schema failure and never a label: a refusal says nothing about whether the candidate
#: is grounded. It is excluded from metrics like any parse failure, but every table and
#: manifest counts it separately — a 4% refusal rate says "these items trip a safety
#: classifier", which calls for neither a bigger budget nor a different tool schema.
#: Branch on ``stop_reason``, never on ``stop_details`` — the latter can be null even
#: on a refusal.
REFUSAL: Final[str] = "refusal"

#: ``finish_reason`` values that mean "stopped at the ceiling". Covers both routes:
#: OpenRouter's ``length`` and Anthropic's ``max_tokens`` stop reason.
_TRUNCATION_FINISH_REASONS: Final[frozenset[str]] = frozenset({"length", "max_tokens"})

#: The chat-completions ``finish_reason`` of a response the provider's safety system stopped. On the
#: OpenAI Responses route (`src/client_openai.py`) the client normalizes every refusal to it: a
#: ``refusal`` content part, a content-filter stop, a usage-policy block.
_CONTENT_FILTER: Final[str] = "content_filter"


def _refusal(detail: str) -> ParseResult:
    """A refusal — its own status and ``failure_kind``, exactly as the Anthropic path records one."""
    return ParseResult(
        None, REFUSAL,
        f"{detail}. Counted separately from parse failures; never a label, never truncation, "
        f"never a schema failure.",
        failure_kind=REFUSAL,
    )


def _is_anthropic_response(response: dict[str, Any]) -> bool:
    """Whether this body came from the Anthropic Messages API.

    Anthropic responses carry ``content`` as a **list of typed blocks** and a
    top-level ``stop_reason``; OpenAI-compatible bodies carry ``choices``. The check
    requires the Anthropic markers *and* the absence of ``choices``, so a degenerate
    body (empty dict, error object) still takes the historical path.
    """
    return (
        "choices" not in response
        and "stop_reason" in response
        and isinstance(response.get("content"), list)
    )


def _anthropic_blocks(response: dict[str, Any], block_type: str) -> list[dict[str, Any]]:
    return [
        b for b in response.get("content", [])
        if isinstance(b, dict) and b.get("type") == block_type
    ]


@dataclass(frozen=True)
class ParseResult:
    """The outcome of parsing one response."""

    verdict: str | None
    #: ``tool_call`` | ``tool_args_regex`` | ``content_regex`` | ``parse_failure``
    status: str
    detail: str = ""
    raw_arguments: str | None = None
    warnings: tuple[str, ...] = field(default=())
    #: Why it failed, when it failed: :data:`TRUNCATED` or :data:`SCHEMA_FAILURE`.
    #: ``None`` on success. Reported as two counters, never summed into one — a run
    #: that is 4% truncated needs a bigger budget, and a run that is 4% schema-failed
    #: needs a different detector. Collapsing them hides which.
    failure_kind: str | None = None

    @property
    def ok(self) -> bool:
        return self.verdict is not None

    @property
    def is_parse_failure(self) -> bool:
        return self.status == PARSE_FAILURE

    @property
    def is_truncation(self) -> bool:
        """Missing data, not a verdict. Retry it; never label it."""
        return self.failure_kind == TRUNCATED


def _fail(detail: str, raw: str | None = None,
          kind: str = SCHEMA_FAILURE) -> ParseResult:
    return ParseResult(None, PARSE_FAILURE, detail, raw, failure_kind=kind)


def _finish_reason(response: dict[str, Any]) -> str | None:
    if _is_anthropic_response(response):
        reason = response.get("stop_reason")
        return reason if isinstance(reason, str) else None
    choices = response.get("choices")
    if isinstance(choices, list) and choices and isinstance(choices[0], dict):
        reason = choices[0].get("finish_reason")
        return reason if isinstance(reason, str) else None
    return None


def finish_reason_of(response: dict[str, Any]) -> str | None:
    """Why generation stopped, on either route.

    OpenRouter's ``choices[0].finish_reason`` or Anthropic's top-level
    ``stop_reason`` (``end_turn`` | ``max_tokens`` | ``stop_sequence`` | ``tool_use``
    | ``pause_turn`` | ``refusal``). Byte-identical to the historical inline read for
    OpenAI-shaped bodies, which is what lets ``run.py`` use one accessor for both.
    """
    if not isinstance(response, dict):
        return None
    return _finish_reason(response)


def has_tool_call(response: dict[str, Any]) -> bool:
    """Whether the response carries any tool call, on either route."""
    if not isinstance(response, dict):
        return False
    if _is_anthropic_response(response):
        return bool(_anthropic_blocks(response, "tool_use"))
    message = _message(response) or {}
    return bool(message.get("tool_calls"))


def is_refusal(response: Any) -> bool:
    """Whether the response is a refusal, on every route — the rule :func:`parse_response` applies,
    for callers that read a body without parsing a verdict from it (RefChecker's extraction and
    check calls, brief and graph generation).

    ``stop_reason: "refusal"`` (the Anthropic API, and the Claude CLI's refusal bodies, including
    a request another model answered), or — on a
    chat-completions-shaped body (the OpenAI Responses route, normalized by `src/client_openai.py`)
    — a truthy ``message.refusal``, or ``finish_reason: content_filter`` with no tool call.
    """
    if not isinstance(response, dict):
        return False
    if response.get("stop_reason") == REFUSAL:
        return True
    if _is_anthropic_response(response):
        return False
    message = _message(response) or {}
    if message.get("refusal"):
        return True
    return _finish_reason(response) == _CONTENT_FILTER and not message.get("tool_calls")


def content_text(response: dict[str, Any]) -> str:
    """The response's prose content as one string, on either route.

    OpenRouter: ``choices[0].message.content``. Anthropic: the concatenated ``text``
    blocks — deliberately **not** the thinking blocks, which are accounted for by
    :func:`reasoning_text` instead, exactly as ``message.reasoning`` is kept out of
    ``content`` on the OpenRouter route.
    """
    if not isinstance(response, dict):
        return ""
    if _is_anthropic_response(response):
        return "".join(
            b.get("text", "") for b in _anthropic_blocks(response, "text")
            if isinstance(b.get("text"), str)
        )
    message = _message(response) or {}
    value = message.get("content")
    return value if isinstance(value, str) else ""


def count_thinking_blocks(response: dict[str, Any]) -> int:
    """How many ``thinking`` blocks an Anthropic response carries. 0 on other routes.

    **This is the thinking-presence signal on the Anthropic route.** ``usage`` has
    no reasoning-token field there (thinking is folded into ``output_tokens``), and
    with ``display: "omitted"`` the blocks arrive with empty text — so neither billed
    reasoning tokens nor ``reasoning_chars`` can answer "did it think?". Block
    presence can: a block exists exactly when thinking happened, whatever the display
    setting.
    """
    if not isinstance(response, dict) or not _is_anthropic_response(response):
        return 0
    return len(_anthropic_blocks(response, "thinking"))


def _unwrapped(payload: Any, unwrap_key: str | None) -> Any:
    """``payload[unwrap_key]`` when a wrapper is expected, else ``payload`` untouched.

    Returns ``None`` when a wrapper was expected and is missing, so a caller scanning
    several blocks keeps looking rather than accepting the envelope as the record.
    """
    if unwrap_key is None:
        return payload
    if not isinstance(payload, dict):
        return None
    inner = payload.get(unwrap_key)
    return inner if isinstance(inner, dict) else None


def tool_input_of(
    response: dict[str, Any], tool_name: str, *, unwrap_key: str | None = None
) -> tuple[dict[str, Any] | None, int]:
    """The tool call's decoded arguments **in the order the model emitted them**, plus
    how many ``tool_use`` blocks the turn carried.

    Used by the audit-record condition, and it reads only. Three reasons a dedicated
    accessor is needed rather than reusing :attr:`ParseResult.raw`:

    1. ``ParseResult.raw`` is serialised with ``sort_keys=True``, which **destroys the
       emitted key order** — and whether the model wrote the audit record before the
       verdict is exactly the thing to measure rather than assume.
    2. ``raw`` is a string; the caller wants the dict.
    3. The block count is the agent-loop signal — more than one ``tool_use`` block means
       the CLI's agent loop rejected an attempt and re-sent the whole prompt.

    **This never yields a verdict.** :func:`parse_response` remains the only path to a
    label, and the rule that no verdict may be read out of free text is untouched:
    the audit record is a schema field the parser deliberately ignores.

    Selection mirrors :func:`_parse_anthropic_response` exactly — the **last** block that
    carries a dict input wins, because a Claude Code turn can carry a malformed attempt
    followed by the model's own correction. Returns ``(None, n)`` when nothing
    usable is present.
    """
    if not isinstance(response, dict):
        return None, 0
    if _is_anthropic_response(response):
        blocks = _anthropic_blocks(response, "tool_use")
        named = [b for b in blocks if b.get("name") == tool_name]
        for candidate in reversed(named):
            payload = _unwrapped(candidate.get("input"), unwrap_key)
            if isinstance(payload, dict):
                return payload, len(blocks)
        return None, len(blocks)

    message = _message(response) or {}
    calls = message.get("tool_calls")
    if not isinstance(calls, list) or not calls:
        return None, 0
    named_calls = [c for c in calls
                   if ((c or {}).get("function") or {}).get("name") == tool_name]
    for call in reversed(named_calls):
        raw = ((call or {}).get("function") or {}).get("arguments")
        if isinstance(raw, dict):
            unwrapped = _unwrapped(raw, unwrap_key)
            if isinstance(unwrapped, dict):
                return unwrapped, len(calls)
            continue
        if isinstance(raw, str):
            try:
                decoded = json.loads(raw)
            except json.JSONDecodeError:
                continue
            unwrapped = _unwrapped(decoded, unwrap_key)
            if isinstance(unwrapped, dict):
                return unwrapped, len(calls)
    return None, len(calls)


def was_truncated(response: dict[str, Any]) -> bool:
    """True when generation stopped at the ceiling.

    Checked on its own, independent of whether a tool call came back — a response can
    be truncated *and* still carry a usable verdict if the tool call landed before the
    cut. That case is a warning, not a failure.
    """
    return (_finish_reason(response) or "") in _TRUNCATION_FINISH_REASONS


def _message(response: dict[str, Any]) -> dict[str, Any] | None:
    choices = response.get("choices")
    if not isinstance(choices, list) or not choices:
        return None
    first = choices[0]
    if not isinstance(first, dict):
        return None
    message = first.get("message")
    return message if isinstance(message, dict) else None


def _verdict_from_text(
    text: str, schema: VerdictSchema = SUBMIT_VERDICT
) -> tuple[str | None, str]:
    """Apply the regex fallback.

    A response naming more than one distinct verdict is treated as a failure rather
    than resolved by position. "This is not contradicted, it is supported" would
    otherwise be scored as ``contradicted`` on a first-match rule, which is exactly
    backwards — and a wrong verdict is worse than a counted parse failure.
    """
    found = {schema.canonical(m.group(1)) for m in schema.pattern.finditer(text)}
    found.discard(None)
    if len(found) == 1:
        return found.pop(), "single verdict token found"
    if not found:
        return None, "no verdict token in text"
    return None, f"ambiguous: {sorted(found)} all present"


def parse_response(
    response: dict[str, Any], *, allow_content_regex: bool = True,
    schema: VerdictSchema = SUBMIT_VERDICT,
) -> ParseResult:
    """Parse one raw OpenRouter response body into a verdict.

    Args:
        schema: which tool name and enum to parse against. Defaults to the standard
            ``submit_verdict``, so every existing caller is unaffected. The RefChecker
            wrapper passes :data:`REFCHECKER_LABEL` on its check calls.
        allow_content_regex: whether the prose fallback over ``message.content`` may
            run. ``True`` preserves the historical behaviour and is correct for a
            non-thinking arm.

            **Pass ``False`` on any arm where thinking is enabled.** The fallback
            assumes ``content`` holds an *answer*. On a thinking model it can hold a
            *deliberation* — Gemma 4 emits its thought block before the tool call in the
            same turn, and two independent bug reports describe channel markers being
            stripped so the trace lands in ``content``. A trace reasoning toward
            *supported* says "the abstract does not mention the figure" on its way
            there. :func:`_verdict_from_text` refuses text naming two distinct verdicts,
            which catches the argumentative case, but a trace that happens to name only
            one would be read as a confident verdict. That is not a parse failure — it
            is a **wrong label, concentrated in the class this study exists to measure**.
            Missing data is recoverable; a corrupted ``not_mentioned`` class is not.
    """
    if not isinstance(response, dict):
        return _fail(f"response is {type(response).__name__}, not a dict")

    if "error" in response and response["error"]:
        return _fail(f"response carries an error field: {response['error']!r}")

    if _is_anthropic_response(response):
        return _parse_anthropic_response(
            response, allow_content_regex=allow_content_regex, schema=schema
        )

    message = _message(response)
    if message is None:
        return _fail("no choices[0].message in response")

    # --- 0. a refusal, before anything is read ----------------------------------------
    # The OpenAI Responses route: `src/client_openai.py` normalizes a refusal into
    # `message.refusal` (its text) and `finish_reason: content_filter`. Checked first, before any
    # tool call is read — the Anthropic path's rule: a refused request says nothing about the
    # candidate, so no verdict is read out of whatever partial turn came with it.
    # OpenRouter bodies carry `refusal: null` at most (no cached body has a non-null one), so
    # none of them takes this branch.
    refused = message.get("refusal")
    if refused:
        return _refusal(f"message.refusal={str(refused)[:200]!r} — the provider declined this")

    truncated = was_truncated(response)
    warnings: list[str] = []

    # --- 1. the forced tool call ---------------------------------------------------
    tool_calls = message.get("tool_calls")
    if isinstance(tool_calls, list) and tool_calls:
        if len(tool_calls) > 1:
            warnings.append(f"{len(tool_calls)} tool calls returned; using the first "
                            f"named {schema.tool_name!r}")
        chosen = None
        for call in tool_calls:
            function = (call or {}).get("function") or {}
            if function.get("name") == schema.tool_name:
                chosen = function
                break
        if chosen is None:
            names = [(c or {}).get("function", {}).get("name") for c in tool_calls]
            return _fail(f"no tool call named {schema.tool_name!r}; got {names}")

        raw_arguments = chosen.get("arguments")
        # Providers differ: some send a JSON string, some a decoded object.
        if isinstance(raw_arguments, dict):
            arguments: Any = raw_arguments
            raw_text = json.dumps(raw_arguments, sort_keys=True)
        elif isinstance(raw_arguments, str):
            raw_text = raw_arguments
            try:
                arguments = json.loads(raw_arguments)
            except json.JSONDecodeError as exc:
                # Salvage a well-formed verdict out of malformed JSON rather than
                # discarding a call that plainly said what it meant.
                verdict, detail = _verdict_from_text(raw_arguments, schema)
                if verdict in schema.values:
                    return ParseResult(
                        verdict, _STATUS_TOOL_ARGS_REGEX,
                        f"arguments were not valid JSON ({exc.msg}); recovered by regex",
                        raw_text, tuple(warnings),
                    )
                return _fail(f"tool arguments are not valid JSON: {exc.msg}; {detail}",
                             raw_text)
        else:
            return _fail(f"tool arguments are {type(raw_arguments).__name__}",
                         str(raw_arguments))

        if not isinstance(arguments, dict):
            return _fail(f"tool arguments decoded to {type(arguments).__name__}",
                         raw_text)
        # The audit-record condition's nested schema puts every field inside one wrapper
        # property. Skipped entirely when `unwrap_key` is None, which is every other caller.
        #
        # This OpenAI-shaped branch must unwrap too, not only the Anthropic-shaped path
        # (which delegates to `_verdict_from_tool_input`). Reading `arguments` flat here
        # on an OpenRouter body reports `no 'verdict' key: ['result']`: the envelope,
        # not the answer, on a response that carried a perfectly good verdict.
        #
        # Same rule as the sibling path: a missing or non-dict wrapper is not
        # silently tolerated, because falling through to the flat read would name the
        # wrapper in the error and describe the envelope rather than the model.
        if schema.unwrap_key is not None:
            inner = arguments.get(schema.unwrap_key)
            if not isinstance(inner, dict):
                return _fail(
                    f"tool arguments have no {schema.unwrap_key!r} object to unwrap; "
                    f"got keys {sorted(arguments)}", raw_text)
            arguments = inner
        if "verdict" not in arguments:
            return _fail(f"tool arguments have no 'verdict' key: "
                         f"{sorted(arguments)}", raw_text)

        verdict = arguments["verdict"]
        if not isinstance(verdict, str):
            return _fail(f"verdict is {type(verdict).__name__}, not str", raw_text)
        normalised = schema.canonical(verdict)
        if normalised is None:
            return _fail(
                f"verdict {verdict!r} is outside the enum {schema.values}; the forced "
                f"tool_choice did not bind the schema",
                raw_text,
            )
        if normalised != verdict:
            warnings.append(f"verdict {verdict!r} normalised to {normalised!r}")
        extra = set(arguments) - {"verdict"}
        if extra:
            warnings.append(f"tool arguments carry extra keys: {sorted(extra)}")
        if truncated:
            # The tool call landed *before* the cut, so the verdict is real. Worth
            # surfacing — it means the budget is marginal — but not worth discarding.
            warnings.append(
                "finish_reason was truncation, but the tool call completed first; "
                "the verdict stands and the budget is marginal"
            )
        return ParseResult(normalised, _STATUS_TOOL_CALL, "forced tool call",
                           raw_text, tuple(warnings))

    # --- 1b. a content-filter stop with no tool call -----------------------------------
    # The provider's safety system cut the turn before any call was made: a
    # refusal, never prose to read a verdict out of and never a schema failure of the detector.
    # (With a tool call present, the call above is read as usual.)
    if _finish_reason(response) == _CONTENT_FILTER:
        return _refusal("finish_reason=content_filter with no tool call — the provider's safety "
                        "system stopped this turn")

    # --- 2. truncation, before anything is read out of the text ---------------------
    # Ordered first on purpose. A truncated response often still carries a partial
    # scratchpad in `content`, and letting step 3 read a verdict out of that is the
    # exact corruption path this ordering closes.
    if truncated:
        return _fail(
            f"generation stopped at the max_tokens ceiling with no tool call "
            f"(finish_reason={_finish_reason(response)!r}). The thought block and the "
            f"tool call share one budget, so the scratchpad consumed it. This is "
            f"MISSING DATA — retry it, raise the ceiling, and never map it to a label.",
            kind=TRUNCATED,
        )

    # --- 3. regex fallback over prose ----------------------------------------------
    content = message.get("content")
    if isinstance(content, str) and content.strip():
        if not allow_content_regex:
            return _fail(
                "no tool call; content is present but the prose fallback is disabled "
                "on a thinking arm, because `content` may hold a reasoning trace and a "
                "trace deliberating toward one verdict names the others out loud. "
                "Recording missing data beats recording a plausible wrong label.",
                content[:400],
            )
        verdict, detail = _verdict_from_text(content, schema)
        if verdict:
            warnings.append("model answered in prose; forced tool_choice did not bind")
            return ParseResult(verdict, _STATUS_CONTENT_REGEX, detail,
                               None, tuple(warnings))
        return _fail(f"no tool call, and content did not parse: {detail}", content[:400])

    reasoning = reasoning_text(response)
    if reasoning:
        return _fail(
            "no tool call and empty content, but reasoning tokens were returned — "
            "max_tokens was probably consumed by reasoning",
            kind=TRUNCATED,
        )
    return _fail("no tool call and no content")


def _verdict_from_tool_input(
    arguments: dict[str, Any], warnings: list[str],
    schema: VerdictSchema = SUBMIT_VERDICT,
) -> tuple[str | None, str]:
    """Validate a tool call's decoded argument dict. Returns ``(verdict, detail)``.

    Same rules as the OpenRouter path — enum membership, case normalisation with a
    warning, extra keys warned about — factored out because Anthropic's SDK hands the
    input over as an already-parsed dict (never string-match the serialised form).
    """
    # The audit-record condition's nested schema puts every field inside one wrapper
    # property. Skipped entirely when `unwrap_key` is None, which is every other caller.
    # A missing or non-dict wrapper is not silently tolerated: falling through to the
    # flat read would report "no 'verdict' key" naming the wrapper, which describes the
    # envelope rather than the model's answer. Say which shape was expected.
    if schema.unwrap_key is not None:
        inner = arguments.get(schema.unwrap_key)
        if not isinstance(inner, dict):
            return None, (
                f"tool arguments have no {schema.unwrap_key!r} object to unwrap; "
                f"got keys {sorted(arguments)}"
            )
        arguments = inner
    if "verdict" not in arguments:
        return None, f"tool arguments have no 'verdict' key: {sorted(arguments)}"
    verdict = arguments["verdict"]
    if not isinstance(verdict, str):
        return None, f"verdict is {type(verdict).__name__}, not str"
    normalised = schema.canonical(verdict)
    if normalised is None:
        return None, (
            f"verdict {verdict!r} is outside the enum {schema.values}; the forced "
            f"tool_choice did not bind the schema"
        )
    if normalised != verdict:
        warnings.append(f"verdict {verdict!r} normalised to {normalised!r}")
    extra = set(arguments) - {"verdict"}
    if extra:
        warnings.append(f"tool arguments carry extra keys: {sorted(extra)}")
    return normalised, "forced tool call"


def _parse_anthropic_response(
    response: dict[str, Any], *, allow_content_regex: bool,
    schema: VerdictSchema = SUBMIT_VERDICT,
) -> ParseResult:
    """Parse one Anthropic Messages response body into a verdict.

    Walks the ``content`` block list — check ``type`` before reading anything, per the
    API contract. Order of checks, and why the order is what it is:

    1. **``stop_reason == "refusal"`` first, before any block is read.** A refusal
       arrives as a normal 200 with empty or *partial* content; reading a verdict out
       of a partial turn the safety classifiers cut short would be a label sourced
       from a request that was declined. Branch on ``stop_reason``, never
       ``stop_details`` (which may be null).
    2. The forced ``tool_use`` block. ``block["input"]`` is an already-parsed dict.
    3. ``stop_reason == "max_tokens"`` with no tool call → the
       ``truncated_no_tool_call`` failure: thinking and the tool call share one budget here
       exactly as on OpenRouter, so an exhausted scratchpad means no ``tool_use``
       block at all — missing data, never a label.
    4. The prose fallback over the ``text`` blocks, subject to the same rule:
       disabled on every thinking arm, because a thinking model's text can deliberate
       toward one verdict while naming another out loud.
    """
    warnings: list[str] = []
    stop_reason = response.get("stop_reason")

    if stop_reason == REFUSAL:
        detail_bits = ["stop_reason=refusal — the safety classifiers declined this"]
        stop_details = response.get("stop_details")
        if isinstance(stop_details, dict):  # informational only; may be absent/null
            detail_bits.append(f"category={stop_details.get('category')!r}")
        return ParseResult(
            None, REFUSAL,
            "; ".join(detail_bits) + ". Counted separately from parse failures; "
            "never a label, never truncation, never a schema failure.",
            failure_kind=REFUSAL,
        )

    tool_blocks = _anthropic_blocks(response, "tool_use")
    if tool_blocks:
        named = [b for b in tool_blocks if b.get("name") == schema.tool_name]
        if not named:
            return _fail(
                f"no tool_use block named {schema.tool_name!r}; got "
                f"{[b.get('name') for b in tool_blocks]}"
            )
        # The last block that resolves wins, not the first. The Claude Code
        # CLI is an agent loop, so a single turn can carry several `tool_use` blocks:
        # a malformed attempt, the harness rejecting it, and the model's correction.
        # Measured live on `triviaplus:train:resp1857:sent00` at effort_xhigh, whose
        # turn was [thinking, tool_use, tool_use, thinking, tool_use] with inputs
        # `{"$PARAMETER_NAME": {"verdict": "supported"}}` twice and then a clean
        # `{"verdict": "supported"}`. Taking the first discarded a verdict the CLI had
        # already recovered and recorded a parse failure the detector never produced —
        # manufactured evidence against the 5% void rule, the same failure the run's
        # exhaustion handling and its consecutive-failure stop each guard against.
        #
        # A no-op wherever the model answers once: with one block, first and last
        # are the same block. Verified against the live cache — 3,918 of 3,919 entries
        # carry 0 or 1 tool call, and the sole exception is the item above, so this
        # cannot move any OpenRouter result. The OpenAI-shaped path above keeps
        # first-match semantics deliberately: it has never seen a second tool call, and
        # changing a path with no observed failure is how a fix becomes a regression.
        chosen: dict[str, Any] | None = None
        verdict: str | None = None
        detail = ""
        resolved_warnings: list[str] = []
        for candidate in reversed(named):
            candidate_input = candidate.get("input")
            if not isinstance(candidate_input, dict):
                continue
            trial: list[str] = []
            verdict, detail = _verdict_from_tool_input(candidate_input, trial, schema)
            if verdict is not None:
                chosen, resolved_warnings = candidate, trial
                break

        if chosen is None:
            # Nothing resolved. Report the first block's failure verbatim: the message
            # should describe the model's own attempt, not an artefact of scanning.
            arguments = named[0].get("input")
            raw_text = json.dumps(arguments, sort_keys=True, default=str)
            if not isinstance(arguments, dict):
                return _fail(
                    f"tool_use input is {type(arguments).__name__}, not a dict", raw_text
                )
            _, detail = _verdict_from_tool_input(arguments, warnings, schema)
            return _fail(detail, raw_text)

        if len(tool_blocks) > 1:
            warnings.append(
                f"{len(tool_blocks)} tool_use blocks returned; used the LAST that "
                f"resolved, named {schema.tool_name!r} (agent-loop retry)"
            )
        warnings.extend(resolved_warnings)
        arguments = chosen.get("input")
        raw_text = json.dumps(arguments, sort_keys=True, default=str)
        if was_truncated(response):
            warnings.append(
                "stop_reason was max_tokens, but the tool call completed first; "
                "the verdict stands and the budget is marginal"
            )
        return ParseResult(verdict, _STATUS_TOOL_CALL, detail, raw_text,
                           tuple(warnings))

    if was_truncated(response):
        return _fail(
            "generation stopped at the max_tokens ceiling with no tool_use block "
            "(stop_reason='max_tokens'). max_tokens caps thinking PLUS response text "
            "together on this API, so the scratchpad consumed it. This is MISSING "
            "DATA — retry it, raise the ceiling, and never map it to a label.",
            kind=TRUNCATED,
        )

    text = content_text(response)
    if text.strip():
        if not allow_content_regex:
            return _fail(
                "no tool_use block; text is present but the prose fallback is "
                "disabled on a thinking arm, because the text may carry deliberation "
                "naming a verdict on the way to a different one.",
                text[:400],
            )
        verdict, detail = _verdict_from_text(text, schema)
        if verdict:
            warnings.append("model answered in prose; forced tool_choice did not bind")
            return ParseResult(verdict, _STATUS_CONTENT_REGEX, detail,
                               None, tuple(warnings))
        return _fail(f"no tool_use block, and text did not parse: {detail}", text[:400])

    if count_thinking_blocks(response):
        return _fail(
            "thinking blocks but no tool_use block and no text — the forced tool "
            "call yielded nothing to parse (stop_reason="
            f"{stop_reason!r}). A failure record, never a label.",
        )
    return _fail(f"empty content with stop_reason={stop_reason!r}")


def reasoning_text(response: dict[str, Any]) -> str:
    """Return the response's reasoning as text, or ``""``.

    OpenRouter: ``choices[0].message.reasoning`` — the verbatim chain. Pilot gate 1:
    with ``{"reasoning": {"enabled": false}}`` this must come back absent or empty.

    Anthropic: the concatenated ``thinking`` blocks. **That text is a summary, not
    the raw chain** — the raw chain is never returned on `claude-sonnet-5` — so
    ``reasoning_chars`` on a Sonnet arm is not comparable to Nemotron's. With
    ``display: "omitted"`` the blocks carry empty text even when thinking happened;
    presence is measured by :func:`count_thinking_blocks`, not by this function.
    """
    if isinstance(response, dict) and _is_anthropic_response(response):
        return "".join(
            b.get("thinking", "") for b in _anthropic_blocks(response, "thinking")
            if isinstance(b.get("thinking"), str)
        ).strip()
    message = _message(response) or {}
    for key in ("reasoning", "reasoning_content"):
        value = message.get(key)
        if isinstance(value, str) and value.strip():
            return value
        if isinstance(value, list) and value:
            parts = [p.get("text", "") if isinstance(p, dict) else str(p) for p in value]
            joined = "".join(parts).strip()
            if joined:
                return joined
    details = message.get("reasoning_details")
    if isinstance(details, list) and details:
        parts = [d.get("text", "") if isinstance(d, dict) else str(d) for d in details]
        return "".join(parts).strip()
    return ""


def extract_provider(response: dict[str, Any]) -> str | None:
    """The provider that served the request.

    The run asserts this is constant across a run: an unpinned run can silently
    mix quantizations, and you would then be measuring quantization, not domain.
    Anthropic responses carry no ``provider`` field — there is no marketplace behind
    the first-party API — so the route itself is the answer.
    """
    if isinstance(response, dict) and _is_anthropic_response(response):
        return "Anthropic"
    value = response.get("provider")
    return value if isinstance(value, str) else None


def extract_usage(response: dict[str, Any]) -> dict[str, Any]:
    """Token usage, for T9 and for the reasoning-token accounting.

    **On the Anthropic route there is no reasoning-token field at all** — thinking
    is folded into ``output_tokens`` (`usage` carries ``input_tokens``,
    ``output_tokens`` and the two cache counters, nothing else). ``reasoning_tokens``
    is therefore ``None`` there, deliberately: reporting 0 would read as "it did not
    think", which is precisely the confident-null failure the thinking probe exists to prevent.
    Thinking presence on that route is :func:`count_thinking_blocks`; magnitude is
    ``output_tokens`` with thinking on versus off.
    """
    usage = response.get("usage")
    if not isinstance(usage, dict):
        return {}
    if isinstance(response, dict) and _is_anthropic_response(response):
        # `input_tokens` alone is not the prompt size when prompt caching is in
        # play: Anthropic reports cached prompt tokens under their own fields and
        # `input_tokens` carries only the uncached remainder. The true prompt size is
        # the sum of all three. Measured on the Claude subscription route:
        # a ClimateCheck call reported `input_tokens: 1` beside
        # `cache_read_input_tokens: 1828`, so reading the first field alone
        # under-reported the prompt by ~1,800x and made the manifest's `tokens_in`
        # meaningless (3 items summed to 3). Absent cache fields, this is unchanged.
        input_tokens = usage.get("input_tokens")
        if isinstance(input_tokens, int):
            for cached in ("cache_read_input_tokens", "cache_creation_input_tokens"):
                extra = usage.get(cached)
                if isinstance(extra, int):
                    input_tokens += extra
        output_tokens = usage.get("output_tokens")
        total = (
            input_tokens + output_tokens
            if isinstance(input_tokens, int) and isinstance(output_tokens, int)
            else None
        )
        return {
            "prompt_tokens": input_tokens,
            "completion_tokens": output_tokens,
            "total_tokens": total,
            "reasoning_tokens": None,
        }
    details = usage.get("completion_tokens_details")
    reasoning_tokens = (
        details.get("reasoning_tokens") if isinstance(details, dict) else None
    )
    return {
        "prompt_tokens": usage.get("prompt_tokens"),
        "completion_tokens": usage.get("completion_tokens"),
        "total_tokens": usage.get("total_tokens"),
        "reasoning_tokens": reasoning_tokens,
    }
