"""Condition `AR` — the verdict plus a structured audit record.

The detector's task is unchanged: read a SOURCE, read a CANDIDATE, return one of the
three verdicts. What changes is that it must also record **how it got there**, in named
fields, structured so a later verifier given only the audit record, the SOURCE and the
CANDIDATE can check the verdict without redoing the work.

Why this exists, and why it is not the thing the protocol rejected
------------------------------------------------------------------
The protocol says an effort sweep is *"more informative than bolting a `reasoning` string
field onto the tool schema"*. That was written about Nemotron, which **returns its verbatim
reasoning chain** — so a rationale field would have been a second, worse copy of
something we already had. On the `claude-sonnet-5-cc` route we have nothing: the Claude
Code CLI returns thinking *blocks* with empty text, so `reasoning_chars` is 0 on every
row. The alternative the protocol preferred does not exist here, and the audit record is
the only window onto why this detector is wrong.

**It can never be scored.** As the protocol's threats to validity put it: *"No rationales,
no span-level evidence in either benchmark. You can evaluate the verdict; you cannot evaluate
attribution or explanation."* There is no gold audit record to compare against. This is
an error-analysis instrument serving the error taxonomy, never a scored output.

**It is a report on reasoning, not the reasoning.** Adaptive thinking runs *before*
the tool call on this route and its text is never returned, so the audit record is
written after the model has already decided — wherever the field sits in the schema. We
can check whether it is consistent with the evidence it quotes and whether it is
internally coherent. We cannot check whether it is *causally* why the model answered that
way. Any writeup must say "the detector's stated reason", never "the detector's reason".

Three rules the design turns on
-------------------------------
1. **The verdict path is structurally isolated.** `src/parse.py` reads only
   ``arguments["verdict"]``; extra keys have always produced an inert warning. The
   content-regex fallback is already off on every thinking arm, so no verdict can
   ever be read out of audit-record text. A rationale is never a label source.
2. **`required` is ``["verdict"]`` and nothing else.** Two reasons, and both are
   measured rather than argued. First, nothing about the audit record may turn a produced
   verdict into missing data, because a lost verdict is counted against the 5% void
   rule and that is manufactured evidence. Second, the CLI's internal agent loop already
   re-sends the whole prompt when it rejects an attempt — one item at `effort_xhigh` cost
   98,400 prompt tokens against 32,386 at every other rung — and a longer `required` list
   gives that loop more to fail on. Compliance is therefore a **measurement**
   (:func:`missing_parts`), not an assumption.
3. **The three-value enum is shared by reference, never copied.**
   :data:`RATIONALE_TOOL`'s ``verdict`` property *is*
   ``VERDICT_TOOL["function"]["parameters"]["properties"]["verdict"]`` — the same object.
   The standard schema is not mutated, so every existing route is byte-identical, and the two
   schemas still cannot drift apart. Pinned by ``test_the_shared_verdict_schema_is_not_mutated``.
"""

from __future__ import annotations

import json
from typing import Any, Final

from src.client import VERDICT_TOOL
from src.schema import GOLD_3CLASS

__all__ = [
    "AUDIT_FIELDS",
    "RATIONALE_CONDITION",
    "RATIONALE_CONDITIONS",
    "RATIONALE_LENIENT_CONDITION",
    "RATIONALE_SYSTEM_FILE",
    "RATIONALE_RESULT_KEY",
    "RATIONALE_TOOL",
    "RATIONALE_TOOL_FLAT",
    "RATIONALE_TOOL_NAME",
    "RATIONALES_PREFIX",
    "rationale_tool_for",
    "audit_record_from_input",
    "rationale_schema_sha",
    "unwrap_key_for",
    "coherence_flags",
    "expected_fields",
    "markup_leaked",
    "missing_parts",
    "prediction_extras",
    "rationale_sidecar_record",
    "rationale_chars",
    "span_fidelity",
]

#: The prompt condition. **Not "C"** — A and B are wording variants of the same task
#: and this changes the *output contract* as well as the wording, so it gets its
#: own condition rather than overloading one of theirs. Exactly the reasoning used
#: for ``RC``. Run ids become ``<stamp>_condAR_<arm>``.
RATIONALE_CONDITION: Final[str] = "AR"

#: The same audit-record arm on the lenient + list prompt: AN's system prompt
#: in place of condition A's, followed by AR's audit-record block with five declared edits that
#: make it judge the central claim, as AN does (re-derived by tests/test_condition_rationale_lenient.py).
#: Same tool, same nested/flat schema per transport, same sidecar: only the system prompt differs. An
#: addition, not a replacement: AR's files are untouched. Run ids become ``<stamp>_condARN_<arm>``.
RATIONALE_LENIENT_CONDITION: Final[str] = "ARN"

#: Every condition that sends the audit-record tool and writes the rationale sidecar.
RATIONALE_CONDITIONS: Final[frozenset[str]] = frozenset({RATIONALE_CONDITION, RATIONALE_LENIENT_CONDITION})

#: Condition A's system prompt **byte-for-byte**, plus an appended audit-record block. It is
#: built that way deliberately: three of its clauses are load-bearing, and appending
#: rather than rewriting means a difference between arm A and arm AR can never be
#: attributed to having reworded the task. Pinned by
#: ``test_the_ar_prompt_starts_with_section_7_1_verbatim``.
#:
#: The **user** template is not duplicated — condition AR reuses
#: ``condition_a_user.txt``, so the user turn is identical by construction and
#: `build_user_message`'s QUERY-omission rule is exercised unchanged.
RATIONALE_SYSTEM_FILE: Final[str] = "condition_ar_system.txt"

#: The gitignored filename prefix for the audit-record sidecar, exactly like
#: ``reasoning_`` and ``claims_`` and for a sharper version of the same
#: reason: the audit record **requires exact quotation of the SOURCE**, so one written
#: over a TRIVIA+ item is a derivative of a CC BY-NC-ND work *by construction* rather
#: than by accident. The prefix travels with the file wherever ``--reasoning-dir`` puts
#: it, which matters because that flag can place it inside a committable tables
#: directory. Renaming this without updating `.gitignore` is a licence breach.
RATIONALES_PREFIX: Final[str] = "rationales_"

#: The tool the audit record arrives under.
#:
#: On the Claude Code CLI route nothing is *named* this: structure comes from
#: ``--json-schema``, which the CLI delivers through a tool it always calls
#: ``StructuredOutput``, and that is what ``ModelSpec.verdict_tool_name`` records
#: and what the parser matches on. This name identifies **which schema object we sent**,
#: and it is what joins the cache key so an AR response can never be served to an A
#: request. On an HTTP route it is also the real forced ``tool_choice`` name, so one
#: object serves all three transports.
RATIONALE_TOOL_NAME: Final[str] = "submit_verdict_with_rationale"

#: The audit record's fields, **in schema order**. ``verdict`` is deliberately absent —
#: it is the answer, not part of the account of how the answer was reached, and keeping
#: the two lists separate is what stops a compliance check from ever counting the verdict
#: as a rationale part.
AUDIT_FIELDS: Final[tuple[str, ...]] = (
    "evidence_spans",
    "candidate_claims",
    "inference",
    "searched_for",
    "why_this_verdict",
    "closest_other_verdict",
    "why_not_that_verdict",
    "confidence",
)

#: Fields that are arrays of strings rather than a single string.
_LIST_FIELDS: Final[frozenset[str]] = frozenset({
    "evidence_spans", "candidate_claims", "inference",
})

#: Taken by reference, not copied. See the module docstring, rule 3.
_VERDICT_PROPERTY: Final[dict[str, Any]] = (
    VERDICT_TOOL["function"]["parameters"]["properties"]["verdict"]
)

#: The standard verdict tool, extended with the audit record. A **new object**; `VERDICT_TOOL` is not
#: touched, so Nemotron, Gemma and every existing Claude arm send exactly what they
#: always sent.
#:
#: ``verdict`` is last in ``properties`` on purpose — the audit fields are written
#: before the answer is committed to.
#: **That guarantees nothing.** JSON Schema property order is not semantically
#: meaningful, and neither Anthropic nor the CLI documents that emission follows it. It
#: is free and plausibly helps, and the emitted order is recorded per item
#: (``emitted_key_order``) so the question is answered by measurement instead of by
#: assumption. On this route the point is largely moot anyway: adaptive thinking has
#: already finished before the first character is emitted.
#: The wrapper property every field lives inside. See :data:`RATIONALE_TOOL`.
RATIONALE_RESULT_KEY: Final[str] = "result"

#: The nine properties themselves — the eight audit fields plus ``verdict``. Held
#: separately so :data:`RATIONALE_TOOL` can nest them without a second copy of any
#: description; two copies would drift and the prompt would stop matching the schema.
_RESULT_PROPERTIES: Final[dict[str, Any]] = {
                "evidence_spans": {
                    "type": "array",
                    "items": {"type": "string"},
                    "minItems": 0,
                    "maxItems": 4,
                    "description": (
                        "The wording of the SOURCE the verdict rests on, quoted exactly. "
                        "Empty only when the verdict rests on the SOURCE being silent."
                    ),
                },
                "candidate_claims": {
                    "type": "array",
                    "items": {"type": "string"},
                    "minItems": 1,
                    "maxItems": 5,
                    "description": (
                        "What the CANDIDATE asserts, restated, one entry per separable "
                        "assertion."
                    ),
                },
                "inference": {
                    "type": "array",
                    "items": {"type": "string"},
                    "minItems": 1,
                    "maxItems": 5,
                    "description": (
                        "The steps from the quoted spans to the verdict, in order, one "
                        "step per entry."
                    ),
                },
                "searched_for": {
                    "type": "string",
                    "description": (
                        "What was looked for in the SOURCE and not found, and where it "
                        "would have been expected. Required whenever the verdict is "
                        "not_mentioned."
                    ),
                },
                "why_this_verdict": {
                    "type": "string",
                    "description": (
                        "Why the chosen verdict is right, stated against that verdict's "
                        "own definition, naming which candidate_claims and which "
                        "evidence_spans satisfy it."
                    ),
                },
                "closest_other_verdict": {
                    "type": "string",
                    "enum": ["supported", "contradicted", "not_mentioned"],
                    "description": (
                        "Of the two verdicts not chosen, the one that came closest to "
                        "being chosen."
                    ),
                },
                "why_not_that_verdict": {
                    "type": "string",
                    "description": (
                        "What the SOURCE would have had to say, or the CANDIDATE would "
                        "have had to assert, for closest_other_verdict to be right "
                        "instead."
                    ),
                },
                "confidence": {
                    "type": "string",
                    "enum": ["high", "medium", "low"],
                    "description": (
                        "How firm the verdict is. Does not license hedging in the "
                        "verdict itself."
                    ),
                },
                # Shared by reference with the standard tool — see rule 3.
                "verdict": _VERDICT_PROPERTY,
}

RATIONALE_TOOL: Final[dict[str, Any]] = {
    "type": "function",
    "function": {
        "name": RATIONALE_TOOL_NAME,
        "description": (
            "Record the verdict for the CANDIDATE statement, together with an audit "
            "record of how it was reached."
        ),
        "parameters": {
            "type": "object",
            # Exactly one top-level property, and that is the fix for the CLI's agent
            # loop rather than a matter of taste. Measured on the Claude Code CLI route:
            #
            #   flat, 9 top-level properties -> `$PARAMETER_NAME` placeholder on 24 of
            #     32 looped calls, 29/40 items looping, 3.1x the input tokens
            #   nested, 2 top-level (`verdict` + an audit object) -> still 5/5 looping
            #   nested, 1 top-level (this) -> placeholder 0/14, loop rate 21%,
            #     input 7.28M -> ~4.01M over 600 items, all nine fields still present
            #
            # The model wants to emit one object. Given nine parameters to fill it
            # reaches for the CLI's own template placeholder as the single parameter
            # name; given one, it simply fills it. Two was not enough — do not
            # "tidy" `verdict` back out to the top level, which reads like an
            # improvement and silently restores a 3x cost.
            "properties": {
                RATIONALE_RESULT_KEY: {
                    "type": "object",
                    "description": (
                        "The verdict for the CANDIDATE statement, together with the "
                        "audit record of how it was reached."
                    ),
                    "properties": _RESULT_PROPERTIES,
                    # `verdict` only. See the module docstring, rule 2.
                    "required": ["verdict"],
                    "additionalProperties": False,
                },
            },
            "required": [RATIONALE_RESULT_KEY],
            "additionalProperties": False,
        },
    },
}


#: The nine properties of :data:`RATIONALE_TOOL`'s ``result`` object, in schema order —
#: the eight audit fields and then ``verdict``. Used as the flat variant's ``required``
#: list, so the demand can never drift from what the schema actually offers.
ALL_RESULT_FIELDS: Final[tuple[str, ...]] = AUDIT_FIELDS + ("verdict",)

#: The same nine properties, **not nested, and all nine required** — the shape
#: an HTTP route has to send, for a reason exactly as measured as the CLI's nesting.
#:
#: **The two routes want opposite shapes, and each is right about its own.**
#:
#: * Claude Code CLI — nested. Flat made the CLI's internal agent loop reach for its own
#:   ``$PARAMETER_NAME`` template placeholder on 24 of 32 looped calls, 29/40 items
#:   looping, 3.1x the input tokens. One top-level property fixed it.
#: * OpenRouter / Nemotron — flat. Nested made the model emit
#:   ``{"result": {"verdict": "..."}}`` and **nothing else** on 37/37 live items, while
#:   composing the whole audit record in its reasoning chain first. It fills what the
#:   schema asks for and reads one required wrapper as one thing to fill.
#:
#: Measured with four schema variants x 2 ClimateCheck items, `reasoning_max`,
#: distinct tool names so no key could collide:
#:
#: ===============  =====================  =============
#: variant          fields                 record chars
#: ===============  =====================  =============
#: nested, req 1     **0/8 on 37 of 37**       0
#: nested, req 9       8/8 on 2 of 2         2,929
#: flat, req 1         8/8 on **2 of 4**     2,758
#: **flat, req 9**   **8/8 on 4 of 4**     **3,206**
#: ===============  =====================  =============
#:
#: **Flattening alone is not enough, and that is why `required` is widened here.**
#: It was tried first, specifically to keep rule 2 intact: it filled the record on
#: two items and returned bare `{"verdict": ...}` on two others. The model fills what
#: the schema demands — asked for one field it returns one, whatever the prompt says.
#:
#: **So rule 2 is deliberately set aside on this route, and only here.** The
#: nested tool the Claude routes send is untouched, `required` there is still
#: ``["verdict"]``, and Sonnet's 600 AR rows and 600 AC rows are unaffected. The cost is
#: real and must be stated: with nine fields demanded and ``verdict`` last in property
#: order, a generation cut short would lose the verdict — exactly the missing-data failure the
#: rule exists to prevent. It is accepted because the headroom is enormous and measured:
#: `finish_reason == "length"` on **0 of 45** live AR calls, records ~3,200 characters
#: against a 65,536-token budget. :func:`missing_parts` still measures compliance, so a
#: model that ignores the demand is still reported rather than assumed compliant.
#:
#: The verdict was identical across every variant on every item tried. The shape moved
#: the record, not the answer — small n, but the direction that matters.
RATIONALE_TOOL_FLAT: Final[dict[str, Any]] = {
    "type": "function",
    "function": {
        "name": RATIONALE_TOOL_NAME,
        "description": RATIONALE_TOOL["function"]["description"],
        "parameters": {
            "type": "object",
            # The same nine property definitions, by reference — never a second copy,
            # for rule 3's reason: two copies drift and the prompt stops matching the
            # schema. `verdict` is still last, and still the shared object.
            "properties": _RESULT_PROPERTIES,
            # All nine, and this is the one place rule 2 is deliberately set
            # aside — on this route only. The original plan was made for the raw
            # detector only, so changing this schema to fix the audit record is allowed.
            #
            # Flattening alone was tried first, precisely to avoid touching `required`,
            # and it is not reliable — measured live, same items, same arm:
            #
            #   flat + required ["verdict"]  ->  8/8 fields on 2 items, 0/8 on 2 others
            #   flat + required all nine     ->  8/8 on 4 of 4
            #
            # The model fills what the schema demands. Asked for one field it returns
            # one, whatever the prompt says; asked for nine it returns nine.
            "required": list(ALL_RESULT_FIELDS),
            "additionalProperties": False,
        },
    },
}


def rationale_tool_for(spec: Any) -> dict[str, Any]:
    """The audit-record tool shaped for the transport that will carry it.

    **There is no single right shape, and picking one would silently break the other
    route.** See :data:`RATIONALE_TOOL_FLAT` for both measurements. Nested on the Claude
    Code CLI, where flat costs 3.1x the input to an agent loop; flat on an HTTP route,
    where nested costs the entire audit record.

    Keyed on ``provider_api`` rather than on a new registry field, because the renaming
    behaviour that motivates the split is a property of the transport and is already
    identified that way in :func:`src.run._response_tool_name`.

    The direct API routes (``anthropic``, ``openai``) are HTTP routes and get the
    flat shape, deliberately: no agent loop sits on them (the looping is a CLI phenomenon), and
    with all nine fields required, Anthropic's structured output guarantees the whole audit
    record — nested with ``["verdict"]`` alone would let it come back as the verdict and
    nothing else.

    **Both variants carry the same tool name**, deliberately — it is the same logical
    tool and the same request in every respect the model can see except the envelope. So
    the cache key cannot tell them apart on the OpenRouter route, and deliberately still
    cannot: ``tool_name`` is in the key, the schema's fingerprint is not, because putting
    it there would re-address ~2,000 committed entries.

    **The switch is nevertheless caught.** ``OpenRouterClient.call`` persists the
    fingerprint and compares it on read (``_tool_schema_differs``), so flipping between
    these two shapes re-calls instead of silently re-serving. **But only for entries
    that carry a fingerprint.** Older entries carry none and are
    grandfathered — so a switch still means **evicting the affected entries by hand**,
    which is what was done when the flat shape was introduced (38 entries). On the CLI route the
    fingerprint is in the key, so the Sonnet AR and AC entries are unaffected either way.
    """
    if getattr(spec, "provider_api", None) == "claude_cli":
        return RATIONALE_TOOL
    return RATIONALE_TOOL_FLAT


def unwrap_key_for(tool: dict[str, Any] | None) -> str | None:
    """The wrapper property a tool nests its fields under, or ``None`` if it does not.

    One place decides this, so the parser, the audit-record reader and any future caller
    cannot disagree about where the verdict lives. ``None`` for ``None`` and for the standard
    flat tool, which is every caller but the audit-record condition.

    Recognition is **structural, not by identity**: a tool whose parameters carry
    exactly one property, of type ``object``, is nested, and that property is the
    wrapper. An ``is RATIONALE_TOOL`` check would silently return ``None`` for a copy
    made in a test or a probe — and returning ``None`` for a nested tool does not fail
    loudly, it reports "no verdict key" on a perfectly good answer.
    """
    if tool is None:
        return None
    properties = (tool.get("function", {}).get("parameters", {}).get("properties") or {})
    if len(properties) != 1:
        return None
    (name, definition), = properties.items()
    if isinstance(definition, dict) and definition.get("type") == "object":
        return name
    return None


def rationale_schema_sha() -> str:
    """A short fingerprint of :data:`RATIONALE_TOOL`'s parameter schema.

    **This is what keeps a schema edit from silently re-serving stale answers.** The cache
    key carries the tool's name but not its shape, so reshaping the schema under
    an unchanged name would hand back responses generated by the old shape — a cached
    failure made permanent. It happened when the nine properties moved inside
    :data:`RATIONALE_RESULT_KEY`: same name, same prompt, same arm, and 41 cached
    entries that would have been re-served as if nothing had changed.

    ``sort_keys=True`` so the digest tracks the schema's content, not the order a dict
    literal happens to be written in — reordering two properties is not a different
    request and must not cost a re-run. Truncated to 12 hex characters: it is a cache
    discriminator, not a security boundary, and a full digest only lengthens every key.
    **Delegates to :func:`src.client.tool_schema_sha`**, which is the one
    implementation both transports fingerprint a schema with — a digest that must agree
    byte-for-byte across several copies is a drift hazard, not a convenience. The value
    is pinned by test.
    """
    from src.client import tool_schema_sha

    return tool_schema_sha(RATIONALE_TOOL)


def audit_record_from_input(tool_input: dict[str, Any] | None) -> dict[str, Any]:
    """The audit-record fields out of one decoded tool input, in emitted order.

    ``verdict`` is dropped: it is scored through :mod:`src.parse` and already lives on
    the prediction row, and carrying a second copy here invites the two to disagree.
    Unknown keys are dropped too — ``additionalProperties: false`` should make them
    impossible, and silently keeping one would put unvalidated model output into an
    artefact.
    """
    if not isinstance(tool_input, dict):
        return {}
    return {k: v for k, v in tool_input.items() if k in AUDIT_FIELDS}


def expected_fields(verdict: str | None) -> tuple[str, ...]:
    """Which audit fields the prompt actually asks for, given the verdict reached.

    **Two fields are conditional, and treating them as unconditional produced a wrong
    number on the very first probe call.** The prompt says of ``evidence_spans``: *"If the
    verdict rests on the SOURCE being silent, leave this empty and use searched_for
    instead."* A `not_mentioned` verdict with no quoted span is therefore the model
    **obeying** the instruction, and counting it as a miss would inflate the miss rate on
    exactly the abstention class pilot gate 4 is about — the one place a bogus number would
    do most damage.

    Symmetrically, ``searched_for`` is what the prompt *requires* on `not_mentioned` and
    only invites elsewhere, so demanding it on a clean `supported` verdict would invent
    misses too.

    ``verdict=None`` (unparseable, or not supplied) expects everything: with no verdict
    there is nothing to make a field conditional on, and silently excusing fields would
    be the more misleading default.
    """
    if verdict == "not_mentioned":
        return tuple(f for f in AUDIT_FIELDS if f != "evidence_spans")
    if verdict in ("supported", "contradicted"):
        return tuple(f for f in AUDIT_FIELDS if f != "searched_for")
    return AUDIT_FIELDS


def missing_parts(record: dict[str, Any], verdict: str | None = None) -> list[str]:
    """Which *expected* audit fields are absent, empty, or present-but-vacuous.

    This is the compliance measurement that ``required: ["verdict"]`` buys. A field is
    counted as missing when it is absent, ``None``, an empty list, or a string that is
    blank once stripped — so "the model emitted the key but said nothing" is a miss, not
    a pass. Returned in :data:`AUDIT_FIELDS` order so tallies are stable across items.

    Which fields are expected depends on the verdict — see :func:`expected_fields`.
    """
    missing: list[str] = []
    for field in expected_fields(verdict):
        value = record.get(field)
        if value is None:
            missing.append(field)
        elif field in _LIST_FIELDS:
            if not [x for x in value if isinstance(x, str) and x.strip()]:
                missing.append(field)
        elif not (isinstance(value, str) and value.strip()):
            missing.append(field)
    return missing


def rationale_chars(record: dict[str, Any]) -> int:
    """Total characters across the whole audit record.

    Counts text only — no keys, no JSON punctuation — so the figure is comparable with
    the 1,200-2,500 character target the prompt states and with `reasoning_chars` on the
    Nemotron arms. It must never be written into ``reasoning_chars``:
    ``report._sampled_decoding_footnote`` keys its caveat wording on that field, and a
    non-zero value there would make all eleven tables claim the run measured Anthropic's
    summarized thinking when this route returns no thinking text at all.
    """
    total = 0
    for field in AUDIT_FIELDS:
        value = record.get(field)
        if isinstance(value, str):
            total += len(value)
        elif isinstance(value, list):
            total += sum(len(x) for x in value if isinstance(x, str))
    return total


#: Substrings that can only be tool-call machinery, never something a model would write
#: inside an audit record. Kept deliberately narrow: a false positive here would flag a
#: sound record as corrupt.
#: A bare ``"<"`` was in an earlier draft of this list and would have been a false
#: positive on any record writing "warming < 2 C" — climate abstracts are full of them.
#: Every marker here has to be tool-call machinery that cannot occur in prose.
_MARKUP_MARKERS: Final[tuple[str, ...]] = (
    "<parameter name=", "<invoke ", "<function_calls", "</function_calls",
    "$PARAMETER_NAME",
)


def _strings_in(record: dict[str, Any]) -> list[str]:
    out: list[str] = []
    for value in record.values():
        if isinstance(value, str):
            out.append(value)
        elif isinstance(value, list):
            out.extend(x for x in value if isinstance(x, str))
    return out


def markup_leaked(record: dict[str, Any]) -> bool:
    """Whether tool-call markup leaked into an audit field, merging or eating fields.

    **Observed live, 1 of 40 items on the first smoke run.** On
    ``climatecheck:test:claim0939:abs0269280`` the strings ``</searched_for>`` and
    ``<parameter name="why_this_verdict">`` ended up *inside* the ``searched_for`` value,
    and ``why_this_verdict`` was swallowed whole. The record still parsed and still
    carried a valid verdict, so nothing else in the pipeline would have noticed — it
    would simply have looked like the model declining to fill one field.

    This matters most for the downstream verifier: a record whose fields have silently
    merged is not a record a second pass can check, and it must be excluded rather than
    fed forward as though it were sound. It is a defect in the record, never in the
    verdict.

    Also catches a closing tag named after one of our own fields, which is the exact
    shape observed and which the generic markers above would otherwise miss.
    """
    texts = _strings_in(record)
    if any(marker in t for t in texts for marker in _MARKUP_MARKERS):
        return True
    return any(f"</{field}>" in t for t in texts for field in AUDIT_FIELDS)


def span_fidelity(record: dict[str, Any], evidence: str | None) -> dict[str, int]:
    """How many quoted ``evidence_spans`` really are verbatim in the SOURCE.

    **Measured at 88% (35 of 40) on the first smoke run**, against a prompt that says
    "quoted EXACTLY … Copy the words; do not paraphrase". The gap matters because the
    whole downstream-verifier design assumes a span can be *located* by string search: a
    paraphrased span cannot be, and a verifier would report it as unfindable — which
    looks like the detector inventing evidence when it was only tidying quotation marks.

    Whitespace is normalised before comparing, because a line break inside a quotation is
    a formatting difference rather than a misquotation. Nothing else is normalised: case,
    punctuation and wording must match, or the span is not a quotation.

    Returns counts only, so the result is committable on a prediction row.
    """
    spans = [s for s in (record.get("evidence_spans") or [])
             if isinstance(s, str) and s.strip()]
    if not evidence:
        return {"n_spans": len(spans), "n_spans_verbatim": 0, "span_check_ran": 0}
    haystack = " ".join(evidence.split())
    verbatim = sum(1 for s in spans if " ".join(s.split()) in haystack)
    return {"n_spans": len(spans), "n_spans_verbatim": verbatim, "span_check_ran": 1}


def coherence_flags(record: dict[str, Any], verdict: str | None) -> dict[str, bool]:
    """Internal contradictions in one audit record, checkable without a second call.

    These exist only because the record argues **both** sides — the case for the
    chosen label and the case against the runner-up. A one-sided rationale could not be
    checked against itself at all. Every flag is a defect in the *record*, never a
    judgement about the verdict, and none of them ever changes a label.

    * ``runner_up_is_the_verdict`` — the model named its own answer as the label it did
      not choose.
    * ``runner_up_not_in_enum`` — ``closest_other_verdict`` is outside the three
      verdict values.
    * ``abstained_without_searching`` — the verdict is ``not_mentioned`` and
      ``searched_for`` is empty. Pilot gate 4 is about over-calling this class, so an
      abstention with no stated search is the least useful record the model can produce.
    * ``no_spans_but_not_abstaining`` — a ``supported`` or ``contradicted`` verdict
      resting on no quoted SOURCE wording at all.
    """
    runner_up = record.get("closest_other_verdict")
    spans = [s for s in (record.get("evidence_spans") or [])
             if isinstance(s, str) and s.strip()]
    searched = record.get("searched_for")
    has_search = isinstance(searched, str) and bool(searched.strip())
    enum_values = tuple(_VERDICT_PROPERTY["enum"])
    return {
        "runner_up_is_the_verdict": bool(runner_up) and runner_up == verdict,
        "runner_up_not_in_enum": bool(runner_up) and runner_up not in enum_values,
        "abstained_without_searching": verdict == "not_mentioned" and not has_search,
        "no_spans_but_not_abstaining": (
            verdict in ("supported", "contradicted") and not spans
        ),
        # Not a model failure — the CLI's serialisation leaking into our data. Kept
        # beside the model's own contradictions because the consequence is the same: the
        # record cannot be checked, so it must not be fed to a verifier.
        "markup_leaked_into_a_field": markup_leaked(record),
    }


def prediction_extras(
    record: dict[str, Any], verdict: str | None,
    emitted_key_order: list[str] | None = None,
    evidence: str | None = None,
) -> dict[str, Any]:
    """The committed prediction row's audit fields — counts and enums only.

    **No source-derived text, ever.** An `evidence_spans` entry is a verbatim quotation
    of the SOURCE, so on a TRIVIA+ item it is a derivative of a CC BY-NC-ND work. The text
    lives in the gitignored sidecar; what is committed here is
    counts, booleans, and values drawn from our own three-label space.

    `report.join_predictions` builds a fresh dict from a fixed key list, so none of
    these reach any table — they are for `analysis/` and for the smoke report. Verified
    against the source rather than assumed.
    """
    missing = missing_parts(record, verdict)
    order = list(emitted_key_order or [])
    return {
        # A boolean, so it is committable — and it belongs on the committed row rather
        # than only in the gitignored sidecar, because the ordering claim is one a reader
        # may want to check and the sidecar can never be shown to them. True when the
        # model wrote the audit record before committing to a label; `None` when the
        # order could not be observed at all.
        "rationale_verdict_last": (order[-1] == "verdict") if order else None,
        "rationale_chars": rationale_chars(record),
        "rationale_missing_parts": missing,
        "rationale_n_parts_present": len(expected_fields(verdict)) - len(missing),
        "rationale_n_parts_expected": len(expected_fields(verdict)),
        "n_evidence_spans": len(record.get("evidence_spans") or []),
        "n_candidate_claims": len(record.get("candidate_claims") or []),
        "n_inference_steps": len(record.get("inference") or []),
        # Our own label space and our own three-value confidence enum — not source text.
        "rationale_closest_other_verdict": record.get("closest_other_verdict"),
        "rationale_confidence": record.get("confidence"),
        "rationale_coherence": coherence_flags(record, verdict),
        # Counts only - no span text, so this stays committable.
        "rationale_span_fidelity": span_fidelity(record, evidence),
    }


def _sidecar_correct(verdict: str | None, item: dict[str, Any]) -> bool:
    """The sidecar's ``correct``: the verdict against the gold label. A binary-only item (CAP, the
    final matched benchmark: ``gold_3class`` None) is graded on two classes, as ``run._correct_flag`` grades it:
    right when the verdict says ``supported`` exactly on a supported answer (``gold_binary`` 0). Compared with
    None it read as wrong on every CAP answer. A verdict outside the three labels is never right."""
    gold = item["gold_3class"]
    if gold is not None:
        return verdict == gold
    return verdict in GOLD_3CLASS and (verdict == "supported") == (item.get("gold_binary") == 0)


def rationale_sidecar_record(
    *,
    item: dict[str, Any],
    record: dict[str, Any],
    verdict: str | None,
    sub_condition: str,
    prompt_condition: str,
    emitted_key_order: list[str],
    n_tool_use_blocks: int,
    n_thinking_blocks: int,
    evidence: str | None = None,
) -> dict[str, Any]:
    """One line of the gitignored ``rationales_<run_id>.jsonl`` sidecar.

    **`gold_3class` and `correct` are here for our error analysis and must be projected
    out before any second-pass verifier is shown this file.** A verifier handed the gold
    label is not checking anything. The projection belongs to the verifier arm, when it is
    built; recording the constraint here is what stops it being forgotten.

    ``n_tool_use_blocks`` is the agent-loop signal that is reachable from the parsed body: more
    than one means the Claude Code agent loop rejected an attempt and re-sent the whole
    prompt. The CLI's own ``num_turns`` is deliberately **not** carried here — it lives
    in the untouched CLI envelope inside each cache entry (``cli_raw``), and surfacing it
    would mean changing the synthesised response body, which condition A uses too. It is
    recovered offline during analysis instead, keyed by the same cache key.
    """
    return {
        "item_id": item["item_id"],
        "benchmark": item["benchmark"],
        "prompt_condition": prompt_condition,
        "sub_condition": sub_condition,
        "gold_3class": item["gold_3class"],
        "pred_3class": verdict,
        "correct": _sidecar_correct(verdict, item),
        "rationale": record,
        "missing_parts": missing_parts(record, verdict),
        "rationale_chars": rationale_chars(record),
        "coherence": coherence_flags(record, verdict),
        "span_fidelity": span_fidelity(record, evidence),
        # Measured, not assumed — see RATIONALE_TOOL's note on ordering.
        "emitted_key_order": emitted_key_order,
        "n_tool_use_blocks": n_tool_use_blocks,
        "n_thinking_blocks": n_thinking_blocks,
    }


def _main(argv: list[str] | None = None) -> int:
    import argparse

    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--schema", action="store_true",
                        help="print the tool schema exactly as it is sent")
    args = parser.parse_args(argv)

    params = RATIONALE_TOOL["function"]["parameters"]
    if args.schema:
        print(json.dumps(RATIONALE_TOOL, indent=2))
        return 0
    print(f"condition        : {RATIONALE_CONDITION}")
    print(f"system prompt    : src/prompts/{RATIONALE_SYSTEM_FILE}")
    print(f"tool name        : {RATIONALE_TOOL_NAME}")
    print(f"audit fields     : {len(AUDIT_FIELDS)}  {', '.join(AUDIT_FIELDS)}")
    print(f"required         : {params['required']}   <- verdict only, by design")
    print(f"property order   : {list(params['properties'])}")
    print(f"verdict enum     : {_VERDICT_PROPERTY['enum']}")
    print(f"shared by ref    : "
          f"{params['properties']['verdict'] is _VERDICT_PROPERTY}")
    print(f"schema chars sent: "
          f"{len(json.dumps(params, separators=(',', ':')))}")
    print(f"sidecar prefix   : {RATIONALES_PREFIX}<run_id>.jsonl   (GITIGNORED)")
    return 0


if __name__ == "__main__":
    raise SystemExit(_main())
