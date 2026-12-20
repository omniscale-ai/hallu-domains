"""Condition `AC` — a second-pass critic over condition `AR`'s verdicts.

The detector is shown the SOURCE, the CANDIDATE, the QUERY when there is one, and the
**first pass's verdict together with its structured audit record** — the output of a
completed `AR` run. It decides whether that verdict was correct, and if it was
not, names which of the three verdict labels is correct instead. It emits **no rationale of
its own**: a decision and a label, nothing more.

Why this exists
---------------
Condition `AR` gave the detector a way to say *how* it reached a verdict on a route that
returns no reasoning text at all (the Claude Code CLI). This arm asks the obvious next
question: given that account, can a second pass tell a right verdict from a wrong one? The
concrete target is the same as `AR`'s — the pilot items both Claude models got wrong, whose errors survive a
model upgrade and are therefore properties of the items rather than of model capacity.

**This is not an independent second opinion, and no artefact may describe it as one.**
The critic reads the first pass's own argument before deciding, so its judgement is
anchored on that argument by construction. Two agreeing passes are one line of reasoning
seen twice, not two. Every table and every writeup has to say so.

The single correctness constraint: the gold label never crosses
---------------------------------------------------------------
:func:`src.rationale.rationale_sidecar_record` writes ``gold_3class`` and ``correct``
into every row of ``rationales_<run_id>.jsonl``, and its own docstring flags them:

    "gold_3class and correct are here for OUR error analysis and must be projected out
     before any second-pass verifier is shown this file. A verifier handed the gold label
     is not checking anything."

The projection is :func:`first_pass_view`, and it is built so the leak cannot happen by
omission:

1. It does not filter a denylist — it **constructs** a :class:`FirstPassView` from three
   named fields and nothing else, so a field it does not know about cannot reach the
   prompt even in principle.
2. :func:`assert_sidecar_fields_classified` refuses to run at all when the sidecar
   carries a key that is in neither the shown set, the withheld set, nor the
   deliberately-unused set. **A field added to the sidecar later stops the run**
   rather than riding along — which is the failure mode a denylist has and this does not.
3. ``rationale`` is re-filtered to :data:`~src.rationale.AUDIT_FIELDS` on the way in, so
   a gold-derived key added *inside* the record is dropped by the same rule.

Pinned by ``test_the_gold_label_cannot_reach_the_prompt`` (two sidecar rows differing
only in ``gold_3class`` and ``correct`` render byte-identical blocks) and
``test_an_unclassified_sidecar_field_stops_the_run``.

Three rules the design turns on
-------------------------------
1. **The critic always emits ``verdict`` as the final label**, equal to the prior
   verdict when it agrees. :mod:`src.parse` then reads ``arguments["verdict"]`` exactly
   as it does on every other arm, the prediction row is directly scorable against gold,
   and no code path anywhere has to reconstruct a label from a boolean. ``required`` is
   ``["verdict"]`` and nothing else — nothing may turn a produced verdict into missing
   data, and a longer ``required`` list gives the CLI's retry loop more to fail on — so
   ``prior_verdict_correct`` is a **measurement**, not an assumption.
2. **Exactly one top-level property**, for a measured reason and not for taste:
   a flat multi-property schema made the Claude Code CLI emit its own ``$PARAMETER_NAME``
   template placeholder on 29 of 40 items at 3.1x the input tokens, and **two** top-level
   properties was still 5/5. Do not "tidy" ``verdict`` back out to the top level.
3. **The three-value enum is shared by reference**, exactly as
   :data:`~src.rationale.RATIONALE_TOOL` shares it: this module's ``verdict`` property
   *is* ``VERDICT_TOOL["function"]["parameters"]["properties"]["verdict"]``, the same
   object. The verdict tool's schema is not mutated, so every existing route is byte-identical, and
   the three schemas cannot drift apart.

The cache key has to see the first pass, and its six base components do not
----------------------------------------------------------------------------
The prompt for one item now depends on **another run's output**, which the cache key has no
component for: model, provider, condition, sub-condition, item_id and prompt hash are all
identical whichever `AR` run is paired against. Re-pairing against a different first pass
— trivially possible, since this endpoint is non-deterministic and several `AR` runs
exist — would silently re-serve critic answers written about a *different* audit record, and
that would look exactly like the critic being stable.

:func:`first_pass_fingerprint` closes it, and it composes inside ``item_id`` — as the
RefChecker stages do (``#extract``, ``#check:<n>``) — so ``client.cache_key`` is not touched and no
pre-existing key moves. The fingerprint covers **the rendered blocks**, which is precisely
what changes the request.
"""

from __future__ import annotations

import hashlib
import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Final, Mapping

from src.client import VERDICT_TOOL
from src.rationale import AUDIT_FIELDS, RATIONALE_CONDITION, RATIONALE_LENIENT_CONDITION

__all__ = [
    "CRITIC_CONDITION",
    "CRITIC_CONDITIONS",
    "CRITIC_LENIENT_CONDITION",
    "CRITIC_RESULT_KEY",
    "CRITIC_SYSTEM_FILE",
    "CRITIC_TOOL",
    "CRITIC_TOOL_NAME",
    "CRITIC_USER_FILE",
    "CriticInputError",
    "FIRST_PASS_CONDITION_OF",
    "FirstPassView",
    "SIDECAR_NOT_SHOWN",
    "SIDECAR_SHOWN",
    "SIDECAR_WITHHELD",
    "assert_sidecar_fields_classified",
    "cache_item_id",
    "critic_schema_sha",
    "first_pass_blocks",
    "first_pass_conditions",
    "first_pass_fingerprint",
    "first_pass_view",
    "load_first_pass",
    "prediction_extras",
    "render_audit_record",
    "run_id_of_predictions",
    "sidecar_for_predictions",
]

#: The prompt condition. **Not "C"** — A and B are the protocol's wording variants of one
#: task, and this changes the task itself as well as the output contract. Same reasoning as
#: for ``RC`` and ``AR``. Run ids become ``<stamp>_condAC_<arm>``.
CRITIC_CONDITION: Final[str] = "AC"

#: The same critic on the lenient + list prompt: AN's system prompt in place of
#: condition A's, then AC's second-pass block with one declared edit (it checks the first pass judged the
#: CANDIDATE's central claim, not that every assertion was accounted for). Same tool, user turn and first-pass
#: handling; on the final benchmark it reviews an ARN first pass. An addition: AC's files are untouched.
CRITIC_LENIENT_CONDITION: Final[str] = "ACN"

#: Every condition that sends the critic tool and reviews a first pass.
CRITIC_CONDITIONS: Final[frozenset[str]] = frozenset({CRITIC_CONDITION, CRITIC_LENIENT_CONDITION})

#: The first pass each critic condition reviews: the original critic an original rationale run, the
#: lenient critic a lenient one. A critic on one prompt over a first pass on the other would change two things
#: at once, so ``src.run`` refuses the pair before any call (:func:`first_pass_conditions` reads what the first
#: pass ran).
FIRST_PASS_CONDITION_OF: Final[dict[str, str]] = {
    CRITIC_CONDITION: RATIONALE_CONDITION,
    CRITIC_LENIENT_CONDITION: RATIONALE_LENIENT_CONDITION,
}

#: Condition A's system prompt **byte-for-byte**, plus an appended SECOND PASS block. Built
#: mechanically from ``condition_a_system.txt`` rather than typed, so "the three
#: load-bearing verdict clauses are intact" is true by construction —
#: the critic has to apply the *same* three verdict definitions the first pass did, or it
#: would be marking against a different rubric.
CRITIC_SYSTEM_FILE: Final[str] = "condition_ac_system.txt"

#: Its own user template, unlike condition AR which reuses A's. It has to be: the
#: critic needs two blocks A's template does not have. It is condition A's file plus
#: those two blocks appended, generated the same mechanical way, so SOURCE / QUERY /
#: CANDIDATE render byte-identically to what the first pass was shown. The rule that
#: the QUERY block is omitted **entirely** rather than emitted empty is unchanged —
#: `build_user_message` strips it by block, and the appended blocks are separate blocks.
CRITIC_USER_FILE: Final[str] = "condition_ac_user.txt"

#: The tool the critic's decision arrives under.
#:
#: On the Claude Code CLI route nothing is *named* this: structure comes from
#: ``--json-schema``, delivered through a tool the CLI always calls ``StructuredOutput``.
#: This name identifies **which schema object we sent**, and it joins the cache
#: key (appended only when not the default) so a critic response can never be served to an `A`,
#: `AR` or `RC` request, and none of theirs to this one.
CRITIC_TOOL_NAME: Final[str] = "submit_critic_verdict"

#: The wrapper property both fields live inside. See :data:`CRITIC_TOOL`.
CRITIC_RESULT_KEY: Final[str] = "result"

#: Taken by reference, not copied — see the module docstring, rule 3.
_VERDICT_PROPERTY: Final[dict[str, Any]] = (
    VERDICT_TOOL["function"]["parameters"]["properties"]["verdict"]
)

_RESULT_PROPERTIES: Final[dict[str, Any]] = {
    "prior_verdict_correct": {
        "type": "boolean",
        "description": (
            "true if the first pass's verdict is the right one, false if it is not."
        ),
    },
    # Shared by reference with the verdict tool — see rule 3.
    "verdict": _VERDICT_PROPERTY,
}

CRITIC_TOOL: Final[dict[str, Any]] = {
    "type": "function",
    "function": {
        "name": CRITIC_TOOL_NAME,
        "description": (
            "Record whether the first pass's verdict for the CANDIDATE statement was "
            "correct, and the verdict that is correct."
        ),
        "parameters": {
            "type": "object",
            # Exactly one top-level property — a measured fix, not a style
            # choice. See the module docstring, rule 2. Pinned by
            # `test_the_critic_schema_has_exactly_one_top_level_property`.
            "properties": {
                CRITIC_RESULT_KEY: {
                    "type": "object",
                    "description": (
                        "Whether the first pass's verdict was correct, and the verdict "
                        "that is correct."
                    ),
                    "properties": _RESULT_PROPERTIES,
                    # `verdict` only. See the module docstring, rule 1.
                    "required": ["verdict"],
                    "additionalProperties": False,
                },
            },
            "required": [CRITIC_RESULT_KEY],
            "additionalProperties": False,
        },
    },
}


class CriticInputError(RuntimeError):
    """The first-pass input is missing, unpaired, or carries an unclassified field."""


# ---------------------------------------------------------------------------------
# The projection — the one thing this arm's validity rests on
# ---------------------------------------------------------------------------------

#: Sidecar fields whose value is rendered into the critic's prompt.
SIDECAR_SHOWN: Final[dict[str, str]] = {
    "pred_3class": "the first pass's verdict — the thing being reviewed",
    "rationale": "the audit record, filtered to AUDIT_FIELDS on the way in",
}

#: Sidecar fields that must never reach the critic, with the reason each is barred.
#: A verifier handed the gold label is not checking anything.
SIDECAR_WITHHELD: Final[dict[str, str]] = {
    "gold_3class": "the gold label; showing it makes the whole arm meaningless",
    "correct": "gold_3class == pred_3class — the same leak under a different name",
}

#: Sidecar fields that are neither shown nor secret: our own bookkeeping, of no use to
#: the critic. Listed explicitly so that "not shown" is a decision on the record rather
#: than an accident of which keys someone remembered.
SIDECAR_NOT_SHOWN: Final[dict[str, str]] = {
    "item_id": "used to join, never rendered",
    "benchmark": "ours; would tell the critic which corpus it is reading",
    "prompt_condition": "ours",
    "sub_condition": "ours",
    "coherence": "our own defect flags over the record (src.rationale.coherence_flags)",
    "missing_parts": "our own compliance measurement",
    "rationale_chars": "our own size measurement",
    "span_fidelity": "our own check that quoted spans are verbatim in the SOURCE",
    "emitted_key_order": "our own key-order measurement",
    "n_tool_use_blocks": "our own agent-loop signal",
    "n_thinking_blocks": "our own thinking-presence signal",
}


def assert_sidecar_fields_classified(row: Mapping[str, Any]) -> None:
    """Refuse a sidecar row carrying a field this module has never seen.

    **This is the guard a denylist would not give.** Barring ``gold_3class`` and
    ``correct`` by name protects against the fields that exist *today*; it does nothing
    about a field added to :func:`~src.rationale.rationale_sidecar_record` later. A
    ``gold_binary``, a ``gold_label_source`` or an ``is_in_the_199_set`` would sail
    straight through a denylist and, on a projection written as "everything except these
    two", straight into the prompt.

    So an unrecognised key **stops the run**, before the manifest is written and before a
    single call, with a message naming the key and the three places it can be classified.
    Deciding is cheap; discovering afterwards that a verifier was shown the answer is not.
    """
    known = set(SIDECAR_SHOWN) | set(SIDECAR_WITHHELD) | set(SIDECAR_NOT_SHOWN)
    unknown = sorted(set(row) - known)
    if unknown:
        raise CriticInputError(
            f"the rationale sidecar carries {len(unknown)} field(s) this module has "
            f"never classified: {unknown}. Refusing to build the critic's input rather "
            f"than risk showing it something derived from the gold label — a verifier "
            f"handed the gold label is not checking anything (see "
            f"src.rationale.rationale_sidecar_record's docstring). Classify each field "
            f"in src/critic.py as SIDECAR_SHOWN, SIDECAR_WITHHELD or SIDECAR_NOT_SHOWN, "
            f"then re-run."
        )


@dataclass(frozen=True)
class FirstPassView:
    """Everything about the first pass the critic is allowed to see, and nothing else.

    **A construction, not a filtered copy.** Four named attributes are built from
    three named sidecar fields; there is no ``**row`` anywhere and no dict passed
    through. A field the projection does not know about cannot reach the prompt even if
    :func:`assert_sidecar_fields_classified` were somehow bypassed — the two guards are
    independent on purpose.

    ``prior_confidence`` is read back out of ``audit_record`` purely so the *analysis*
    can split overturn rate by the first pass's stated confidence. It is already inside
    the record the critic is shown, so surfacing it here reveals nothing new.
    """

    item_id: str
    #: The first pass's verdict — one of the three verdict labels.
    prior_verdict: str
    #: The audit record, already filtered to :data:`~src.rationale.AUDIT_FIELDS`.
    audit_record: dict[str, Any]
    #: The first pass's own ``confidence`` value, or ``None``. Analysis only.
    prior_confidence: str | None
    #: Which `AR` run produced this. Provenance, recorded on every prediction row.
    first_pass_run_id: str


def first_pass_view(
    sidecar_row: Mapping[str, Any], *, first_pass_run_id: str,
    prediction_verdict: str | None = None,
) -> FirstPassView:
    """The projection: one sidecar row in, the critic's whole world out.

    ``prediction_verdict``, when given, is the verdict recorded for the same item in the
    **predictions** file. The two are written from the same parse of the same response
    and must agree; a disagreement means the two files describe different runs and is
    refused rather than silently resolved in favour of either.

    ``verdict`` inside the audit record is already dropped upstream by
    :func:`~src.rationale.audit_record_from_input`, and the re-filter here is belt and
    braces against a sidecar written by some future path that keeps it.
    """
    assert_sidecar_fields_classified(sidecar_row)

    item_id = sidecar_row.get("item_id")
    if not isinstance(item_id, str) or not item_id:
        raise CriticInputError(f"sidecar row has no usable item_id: {sidecar_row!r:.200}")

    prior = sidecar_row.get("pred_3class")
    if not isinstance(prior, str) or prior not in _VERDICT_PROPERTY["enum"]:
        raise CriticInputError(
            f"{item_id}: the first pass's verdict is {prior!r}, which is not one of "
            f"{list(_VERDICT_PROPERTY['enum'])}. There is no prior verdict to review — "
            f"a parse failure is missing data, not a decision. Narrow the paired "
            f"item set rather than asking the critic to review nothing."
        )
    if prediction_verdict is not None and prediction_verdict != prior:
        raise CriticInputError(
            f"{item_id}: the predictions file says the first pass answered "
            f"{prediction_verdict!r} and the audit-record sidecar says {prior!r}. These "
            f"are written from one parse of one response, so they cannot disagree unless "
            f"the two files come from different runs. Refusing to guess which is right."
        )

    raw_record = sidecar_row.get("rationale")
    record = raw_record if isinstance(raw_record, dict) else {}
    audit = {k: record[k] for k in AUDIT_FIELDS if k in record}
    confidence = audit.get("confidence")
    return FirstPassView(
        item_id=item_id,
        prior_verdict=prior,
        audit_record=audit,
        prior_confidence=confidence if isinstance(confidence, str) else None,
        first_pass_run_id=first_pass_run_id,
    )


# ---------------------------------------------------------------------------------
# Rendering
# ---------------------------------------------------------------------------------

#: What a field the first pass did not fill is rendered as.
#:
#: **Stated, not omitted.** ``required`` was ``["verdict"]`` on the `AR` schema,
#: so a partial record is an expected shape and not a defect: ``searched_for`` is
#: absent on 8 of the first 173 rows, every one of them a `supported` or `contradicted`
#: verdict where the prompt does not ask for it. Dropping the heading would leave the
#: critic unable to tell "the first pass had nothing to say here" from "this arm does not
#: collect that", and inventing a plausible value is out of the question.
_ABSENT: Final[str] = "<not provided by the first pass>"


def _render_field(name: str, value: Any) -> str:
    """One audit field as labelled text. Lists become a numbered block."""
    if isinstance(value, list):
        entries = [str(v) for v in value if isinstance(v, str) and v.strip()]
        if not entries:
            return f"{name}:\n  {_ABSENT}"
        body = "\n".join(f"  {i}. {entry}" for i, entry in enumerate(entries, 1))
        return f"{name}:\n{body}"
    if isinstance(value, str) and value.strip():
        return f"{name}:\n  {value.strip()}"
    return f"{name}:\n  {_ABSENT}"


def render_audit_record(view: FirstPassView) -> str:
    """The first pass's audit record as labelled text, in :data:`AUDIT_FIELDS` order.

    Fixed order rather than emitted order, so two items are rendered the same way and the
    critic is not shown an ordering artefact of the first pass's generation as though it
    were information. (``verdict`` was measured to be emitted last on 0 of 40 items —
    emission order carries no meaning on this transport.)
    """
    return "\n\n".join(
        _render_field(name, view.audit_record.get(name)) for name in AUDIT_FIELDS
    )


def first_pass_blocks(view: FirstPassView) -> dict[str, str]:
    """The two extra user-template values, and the only channel to the prompt.

    Everything the critic learns about the first pass passes through this dict. It is
    built from :class:`FirstPassView` alone, which is why
    ``test_the_gold_label_cannot_reach_the_prompt`` can prove the gold label never
    crosses by rendering two rows that differ only in the withheld fields.
    """
    return {
        "prior_verdict": view.prior_verdict,
        "audit_record": render_audit_record(view),
    }


def first_pass_fingerprint(blocks: Mapping[str, str]) -> str:
    """A 12-hex digest of exactly what the first pass contributes to the prompt.

    **This is what stops a re-pairing from serving stale answers.** See the module
    docstring: the cache key has no component for "another run's output", so without this a
    critic run paired against a *different* `AR` run would hand back answers written
    about a different audit record, which would look exactly like the critic being
    reassuringly stable.

    Digests the rendered blocks rather than the sidecar row, because the blocks are what
    the model actually sees: a change to a field the critic is not shown must not cost a
    re-run, and a change to one it is shown must.
    """
    material = json.dumps(dict(sorted(blocks.items())), sort_keys=True,
                          separators=(",", ":"), ensure_ascii=False)
    return hashlib.sha256(material.encode("utf-8")).hexdigest()[:12]


def cache_item_id(item_id: str, fingerprint: str) -> str:
    """The response cache key's ``item_id`` component for a critic call.

    Composes inside ``item_id`` exactly as the RefChecker wrapper's stages do
    (``#extract``, ``#check:<n>``), so ``client.cache_key`` is not modified and not one
    pre-existing key moves. The committed prediction row keeps the real ``item_id``;
    only the cache address carries the suffix.
    """
    return f"{item_id}#ac:{fingerprint}"


def critic_schema_sha() -> str:
    """A short fingerprint of :data:`CRITIC_TOOL`'s parameter schema.

    Mirrors :func:`src.rationale.rationale_schema_sha`. The client computes its own copy
    for the cache key; this exists so the CLI can print it and a test can pin it.
    **Delegates to :func:`src.client.tool_schema_sha`**, which is the one implementation
    both transports fingerprint a schema with: a digest that must agree byte-for-byte across
    several copies is a drift hazard, not a convenience. The value is pinned by test.
    """
    from src.client import tool_schema_sha

    return tool_schema_sha(CRITIC_TOOL)


# ---------------------------------------------------------------------------------
# Loading the first pass off disk
# ---------------------------------------------------------------------------------

def run_id_of_predictions(path: Path) -> str:
    """``predictions_<run_id>.jsonl`` -> ``<run_id>``.

    The same filename convention ``report.py`` resolves a manifest through, and it fails
    loudly for the same reason: a renamed predictions file must not silently pair against
    the wrong sidecar.
    """
    name = path.name
    if not (name.startswith("predictions_") and name.endswith(".jsonl")):
        raise CriticInputError(
            f"{path} is not named predictions_<run_id>.jsonl, so the run it describes "
            f"cannot be identified and its audit-record sidecar cannot be found. Pass "
            f"--first-pass-rationales explicitly, or restore the filename."
        )
    return name[len("predictions_"):-len(".jsonl")]


def sidecar_for_predictions(
    predictions_path: Path, *, search_root: Path = Path("results")
) -> Path:
    """The ``rationales_<run_id>.jsonl`` matching a predictions file.

    ``--reasoning-dir`` decides where the sidecar was written, so it is found by search
    rather than by convention — but the search must land on **exactly one** file. Zero or
    several is refused with the candidates named, because picking one would be picking
    which first pass the critic reviewed.
    """
    run_id = run_id_of_predictions(predictions_path)
    wanted = f"rationales_{run_id}.jsonl"
    found = sorted(search_root.rglob(wanted))
    if len(found) == 1:
        return found[0]
    raise CriticInputError(
        f"expected exactly one {wanted} under {search_root}/, found {len(found)}"
        + (f": {[str(p) for p in found]}" if found else "")
        + ". The audit records are the critic's input; pass --first-pass-rationales "
          "explicitly rather than letting the pairing be guessed."
    )


def _read_jsonl(path: Path) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    with path.open(encoding="utf-8") as handle:
        for number, line in enumerate(handle, 1):
            if line.strip():
                try:
                    rows.append(json.loads(line))
                except json.JSONDecodeError as exc:
                    raise CriticInputError(f"{path}:{number} is not JSON: {exc}") from exc
    if not rows:
        raise CriticInputError(f"{path} is empty")
    return rows


def first_pass_conditions(predictions_path: Path) -> set[str]:
    """The prompt conditions a first pass's predictions file records (each row's ``prompt_condition``).

    ``src.run`` compares them with :data:`FIRST_PASS_CONDITION_OF` before the first critic call. A row without
    the field adds nothing; every row ``src.run`` writes carries it."""
    return {str(r["prompt_condition"]) for r in _read_jsonl(predictions_path) if r.get("prompt_condition")}


def load_first_pass(
    predictions_path: Path, rationales_path: Path, *,
    skipped: frozenset[str] | set[str] = frozenset(),
) -> dict[str, FirstPassView]:
    """Join one `AR` run's verdicts and audit records into the critic's input.

    **Fails loudly on any item present in one file and not the other.** The two are
    written by the same loop over the same items, so a gap means either a first pass that
    failed to parse (no audit record was written) or two files from different runs — and
    both are reasons to stop, not to score a smaller set quietly. The 5% void rule counts
    items, and an item set that shrank without anyone noticing is exactly how a table
    ends up citing a number nobody chose.

    ``skipped`` (``--skip-item``) is the one exemption, and it is named, never
    inferred: an id in it whose first-pass row is a failure (no verdict, so no audit
    record) is left out of the views, and the critic records it as a skip without a call.
    A skipped id whose first pass did score still has to have its audit record.

    A duplicate ``item_id`` in either file is refused for the same reason: it would make
    "which audit record did the critic review?" unanswerable after the fact.
    """
    run_id = run_id_of_predictions(predictions_path)
    pred_rows = _read_jsonl(predictions_path)
    side_rows = _read_jsonl(rationales_path)

    def _index(rows: list[dict[str, Any]], path: Path) -> dict[str, dict[str, Any]]:
        out: dict[str, dict[str, Any]] = {}
        for row in rows:
            item_id = row.get("item_id")
            if not isinstance(item_id, str) or not item_id:
                raise CriticInputError(f"{path}: a row has no item_id")
            if item_id in out:
                raise CriticInputError(
                    f"{path}: item_id {item_id!r} appears more than once. Which audit "
                    f"record the critic reviewed would then be unanswerable."
                )
            out[item_id] = row
        return out

    predictions = _index(pred_rows, predictions_path)
    sidecars = _index(side_rows, rationales_path)

    only_pred = sorted(
        i for i in set(predictions) - set(sidecars)
        if not (i in skipped
                and predictions[i].get("pred_3class") not in _VERDICT_PROPERTY["enum"]))
    only_side = sorted(set(sidecars) - set(predictions))
    if only_pred or only_side:
        raise CriticInputError(
            f"the first pass's two files do not describe the same items: "
            f"{len(only_pred)} in {predictions_path.name} with no audit record "
            f"(first: {only_pred[:3]}), {len(only_side)} audit record(s) with no "
            f"prediction (first: {only_side[:3]}). An item with no audit record is "
            f"usually a first-pass parse failure — missing data, not a decision. "
            f"Narrow the paired item set deliberately rather than dropping items here."
        )

    return {
        item_id: first_pass_view(
            side, first_pass_run_id=run_id,
            prediction_verdict=predictions[item_id].get("pred_3class"),
        )
        for item_id, side in sidecars.items()
    }


# ---------------------------------------------------------------------------------
# The committed prediction row
# ---------------------------------------------------------------------------------

def prediction_extras(
    view: FirstPassView,
    verdict: str | None,
    *,
    tool_input: Mapping[str, Any] | None = None,
    emitted_key_order: list[str] | None = None,
    n_tool_use_blocks: int = 0,
) -> dict[str, Any]:
    """The critic's fields on the committed prediction row.

    **Every value here is a label, a boolean, a count or a run id** — nothing is
    derived from source text, so unlike condition AR's audit record this arm needs no
    gitignored sidecar at all and the whole of its output is committable. TRIVIA+ is
    CC BY-NC-ND: sending it to a provider for inference is allowed, redistributing it is not.

    ``critic_self_consistent`` is the one free coherence check this schema affords: the
    model said the prior verdict was correct **and then emitted a different label**, or
    said it was wrong and repeated it. Neither is a reason to change a label — the
    ``verdict`` field is the answer, always — but a run where it happens often is a run
    whose booleans should not be believed. ``None`` when the boolean was not emitted at
    all, which ``required: ["verdict"]`` deliberately permits.

    ``report.join_predictions`` carries five prediction keys and drops the rest, so
    none of these reach a table. They are for ``analysis/`` and for the run's own summary
    — the same place condition AR's extras live. Verified against the source, not assumed.
    """
    raw = (tool_input or {}).get("prior_verdict_correct")
    said_correct = raw if isinstance(raw, bool) else None
    scored = verdict in _VERDICT_PROPERTY["enum"]
    overturned = (verdict != view.prior_verdict) if scored else None
    order = list(emitted_key_order or [])
    return {
        "critic_first_pass_run_id": view.first_pass_run_id,
        "critic_prior_verdict": view.prior_verdict,
        # The first pass's own three-value enum, not source text.
        "critic_prior_confidence": view.prior_confidence,
        "critic_said_prior_correct": said_correct,
        "critic_overturned": overturned,
        "critic_self_consistent": (
            None if said_correct is None or overturned is None
            else said_correct == (not overturned)
        ),
        # Schema property order was measured not to control emission order on
        # this transport. Recorded, never claimed.
        "critic_verdict_last": (order[-1] == "verdict") if order else None,
        # The CLI agent-loop signal, reachable from the parsed body: more than one `tool_use`
        # block means the CLI's agent loop rejected an attempt and re-sent the prompt.
        "critic_n_tool_use_blocks": n_tool_use_blocks,
        "critic_audit_fields_shown": sum(
            1 for name in AUDIT_FIELDS if view.audit_record.get(name)
        ),
    }


def _main(argv: list[str] | None = None) -> int:
    import argparse

    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--schema", action="store_true",
                        help="print the tool schema exactly as it is sent")
    parser.add_argument("--render", type=Path, default=None, metavar="RATIONALES",
                        help="render the first row of a rationales sidecar as the "
                             "critic would be shown it, and print what was withheld")
    args = parser.parse_args(argv)

    params = CRITIC_TOOL["function"]["parameters"]
    if args.schema:
        print(json.dumps(CRITIC_TOOL, indent=2))
        return 0
    if args.render is not None:
        row = _read_jsonl(args.render)[0]
        view = first_pass_view(row, first_pass_run_id="<demo>")
        blocks = first_pass_blocks(view)
        fingerprint = first_pass_fingerprint(blocks)
        print(f"item_id     : {view.item_id}")
        print(f"withheld    : {sorted(SIDECAR_WITHHELD)}  <- never rendered")
        print(f"fingerprint : {fingerprint}")
        print(f"cache item  : {cache_item_id(view.item_id, fingerprint)}")
        print("\nFIRST-PASS VERDICT:\n" + blocks["prior_verdict"])
        print("\nFIRST-PASS AUDIT RECORD:\n" + blocks["audit_record"])
        return 0

    inner = params["properties"][CRITIC_RESULT_KEY]
    print(f"condition        : {CRITIC_CONDITION}")
    print(f"system prompt    : src/prompts/{CRITIC_SYSTEM_FILE}")
    print(f"user template    : src/prompts/{CRITIC_USER_FILE}")
    print(f"tool name        : {CRITIC_TOOL_NAME}")
    print(f"top-level props  : {list(params['properties'])}   <- exactly one, by design")
    print(f"result props     : {list(inner['properties'])}")
    print(f"required         : {inner['required']}   <- verdict only, by design")
    print(f"verdict enum     : {_VERDICT_PROPERTY['enum']}")
    print(f"shared by ref    : {inner['properties']['verdict'] is _VERDICT_PROPERTY}")
    print(f"schema sha       : {critic_schema_sha()}   <- joins the cache key")
    print(f"schema chars sent: {len(json.dumps(params, separators=(',', ':')))}")
    print(f"shown to critic  : {sorted(SIDECAR_SHOWN)}")
    print(f"WITHHELD         : {sorted(SIDECAR_WITHHELD)}   <- never rendered")
    print(f"not shown        : {sorted(SIDECAR_NOT_SHOWN)}")
    print("sidecar          : none — the critic's whole output is committable")
    return 0


if __name__ == "__main__":
    raise SystemExit(_main())
