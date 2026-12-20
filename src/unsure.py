"""Condition ``UN``: condition A's task with a fourth verdict, ``unsure``.

    python -m src.run --model nemotron --condition UN --sub reasoning_max \
        --items items/items_pilot.jsonl --pilot --daily-budget 950

**This condition deliberately suspends a rule the protocol states outright.** Under
the heading *No abstention*: **"There is no fourth option and no 'unsure'."** The suspension
was authorized explicitly, for this one condition only. The rule stays in force for
conditions **A / AR / AC / BR / GR / RC** (every one of which is pinned as untouched by
``tests/test_condition_unsure.py``), and it stays in force for **every gold label, always**:
``src.schema.GOLD_3CLASS`` is not widened here, ``derive_gold_binary`` is not touched, and
no ``gold_3class`` anywhere in this repo can take the value ``unsure``.

**What the condition is for.** The over-call check measures whether the detector over-calls
``not_mentioned`` against base rate, and it does, on every arm this project has run. But an
over-call *rate* cannot say **why**, and two mechanisms are indistinguishable inside it:

1. the detector read the source, understood it, and found it genuinely silent, which is
   the verdict ``not_mentioned`` is *for*; or
2. the detector could not work out how the two texts relate, and ``not_mentioned`` was the
   nearest thing to *"I don't know"* that a three-value enum offers. A **scapegoat**.

Nemotron 3 Ultra is a deliberately trained abstainer (by its own model card: a dynamically
calibrated abstention reward in post-training, the highest non-hallucination score and the
second-lowest accuracy in NVIDIA's chosen comparison table), so mechanism 2 is a live risk
rather than a hypothetical one, and under the three-value enum it is **structurally
invisible**. This condition adds the fourth option and measures what migrates into it.

**The three buckets, and they are never summed.** Every item lands in exactly one:

    a scored verdict   pred_3class in GOLD_3CLASS   parse_status "tool_call"   IN metrics
    a declared unsure  pred_3class == "unsure"      parse_status "tool_call"   OUT, own rate
    a parse failure    pred_3class == PARSE_FAILURE  its own failure_kind      OUT, own rate

The same discipline ``truncated_no_tool_call`` and ``schema_failure`` already have:
two counters that call for opposite fixes, never one number answering neither.

**``unsure`` is not a parse failure, and that is the most important thing here.** The pipeline
voids a stratum whose parse-failure rate exceeds 5%. A declared abstention is a *successful*
forced tool call (the tool bound, the enum held, the model answered what it was asked), so
folding it into ``parse_failure_rate`` would void the arm at any abstention rate above 5%,
on evidence the error path invented.

**``unsure`` is never mapped onto ``not_mentioned``.** The scoring decision is
**excluded**: dropped from the metric denominator, reported as its own rate, never counted
correct and never counted wrong. A collapsed ``unsure -> not_mentioned`` headline was
considered and **rejected**: collapsing re-creates exactly the three-value arm this
condition exists to look inside, so it would answer the opposite question while presenting
itself as a like-for-like accuracy.

**Consequence that must appear on every table from this arm:** balanced accuracy for
``UN`` is computed on a **smaller, self-selected** set than the baseline's 600. The items
that leave are the ones the model said it could not judge (plausibly the hard ones), so a
BA that rises may be measuring only their departure. ``analysis/unsure_migration.py``
recomputes the baseline **on that same remainder** beside the full 600 for exactly this
reason. **The migration analysis is the deliverable; the BA delta is not.**
"""

from __future__ import annotations

import argparse
import json
import logging
from typing import Any, Final

from src.client import tool_schema_sha
from src.parse import SUBMIT_VERDICT_UNSURE, UNSURE, UNSURE_TOOL_NAME
from src.schema import GOLD_3CLASS

logger = logging.getLogger(__name__)

__all__ = [
    "UNSURE",
    "UNSURE_CONDITION",
    "UNSURE_SYSTEM_FILE",
    "UNSURE_TOOL",
    "UNSURE_TOOL_NAME",
    "UNSURE_VALUES",
    "is_unsure",
    "partition",
    "prediction_extras",
    "unsure_rate_by",
    "unsure_schema_sha",
]

#: The ``--condition`` value. A **prompt** condition, like A / AR / AC / BR / GR: one call
#: per item, the same detector, the same task. Only the verdict space differs.
UNSURE_CONDITION: Final[str] = "UN"

#: Condition A's system prompt with exactly three edits, and the count is re-derived
#: mechanically by ``tests/test_condition_unsure.py`` rather than asserted:
#:
#:   1. ``one of three verdicts`` -> ``one of four verdicts``
#:   2. a fourth verdict definition appended after ``not_mentioned``
#:   3. the last guidance bullet (*"You must commit to a verdict. \"Unsure\" is not
#:      available."*) replaced by two that draw the distinction the condition tests
#:
#: **The wording is frozen.** It was reviewed and approved before it was written, and it
#: is not to be reworded, reflowed or retitled. Editing it changes ``prompt_sha256``, which
#: changes the cache key, which re-addresses every verdict written under it.
#:
#: **And it has never been iterated against anything.** The last time an effect was read
#: off one wording, two prose rewrites of the brief generator
#: moved output *by noise*, and only a structural cap moved it at all. Whatever this arm
#: measures is one wording's result, not the design's.
UNSURE_SYSTEM_FILE: Final[str] = "condition_un_system.txt"

#: The enum this condition sends, in the order the tool lists it.
#:
#: ``unsure`` is last, matching the order the prompt introduces it. Nothing downstream
#: depends on the position (:meth:`~src.parse.VerdictSchema.canonical` is a membership
#: test), but the two agreeing is what stops a reader inferring a precedence.
UNSURE_VALUES: Final[tuple[str, ...]] = SUBMIT_VERDICT_UNSURE.values

#: This condition's forced tool: :data:`src.client.VERDICT_TOOL` with a fourth enum value and its
#: own name.
#:
#: **Its own name is load-bearing, not cosmetic.** ``client.cache_key`` appends
#: ``tool=<name>`` only when the name is not the default, so this
#: condition's entries carry ``tool=submit_verdict_unsure`` and **every other condition's
#: key is byte-for-byte unchanged**. Reshaping ``client.VERDICT_TOOL`` in place
#: instead would have re-addressed ~4,000 cached Nemotron responses under an unchanged
#: name, silently serving stale answers, and the change would have looked free.
#:
#: **Do not add ``tool_schema_sha`` to ``OpenRouterClient._tool_key_parts`` to "finish
#: the job" here.** On this route the shape is validated at read time by
#: ``_tool_schema_differs`` (which covers this tool with no change at all), and hashing it
#: into the key orphans ~1,873 RefChecker entries plus condition AR's and re-spends days of
#: quota.
#:
#: The description strings are condition A's, extended by the minimum the fourth value
#: needs: the same minimal-edit discipline the prompt follows, so a difference between the
#: arms can never be attributed to having reworded the tool.
UNSURE_TOOL: Final[dict[str, Any]] = {
    "type": "function",
    "function": {
        "name": UNSURE_TOOL_NAME,
        "description": "Record the verdict for the CANDIDATE statement.",
        "parameters": {
            "type": "object",
            "properties": {
                "verdict": {
                    "type": "string",
                    "enum": list(UNSURE_VALUES),
                    "description": (
                        "How the CANDIDATE stands with respect to the SOURCE, or "
                        "'unsure' if you cannot tell."
                    ),
                }
            },
            "required": ["verdict"],
            "additionalProperties": False,
        },
    },
}


def unsure_schema_sha() -> str:
    """This tool's shape as a 12-hex fingerprint: the same digest the cache entry records.

    Reported, not hashed into the key on this route. See :data:`UNSURE_TOOL`
    for why those are different jobs.
    """
    return tool_schema_sha(UNSURE_TOOL)


def is_unsure(record: dict[str, Any] | str | None) -> bool:
    """Did this row declare ``unsure``?

    Accepts a prediction row or a bare ``pred_3class``. ``False`` for a parse failure, for
    ``None``, and for every row from every other condition, which is what makes it safe to
    call unconditionally.
    """
    if isinstance(record, dict):
        return record.get("pred_3class") == UNSURE
    return record == UNSURE


def partition(
    records: list[dict[str, Any]]
) -> tuple[list[dict[str, Any]], list[dict[str, Any]], list[dict[str, Any]]]:
    """Split rows into ``(scored, unsure, failed)``: the three buckets, once.

    The three lists are disjoint and together account for every row, which is asserted
    rather than assumed. Anything that needs two of the three should take them from here
    rather than re-deriving one of them from a negation: ``not scored`` is the mistake this
    function exists to make impossible, because it silently merges buckets 2 and 3.
    """
    scored = [r for r in records if r.get("pred_3class") in GOLD_3CLASS]
    unsure = [r for r in records if is_unsure(r)]
    failed = [r for r in records
              if r.get("pred_3class") not in GOLD_3CLASS and not is_unsure(r)]
    assert len(scored) + len(unsure) + len(failed) == len(records), (
        "the three buckets must partition the rows exactly"
    )
    return scored, unsure, failed


def unsure_rate_by(
    records: list[dict[str, Any]], key: str
) -> dict[str, dict[str, Any]]:
    """``{group: {n, n_unsure, unsure_rate}}`` over ``record[key]``.

    The denominator is **every** row in the group, including parse failures: an
    abstention rate is a property of what was asked, not of what happened to parse. The
    scored-only denominator is the one gate 4's over-call ratio uses, and mixing the two is
    how a ratio moves without any behaviour changing.
    """
    groups: dict[str, list[dict[str, Any]]] = {}
    for record in records:
        groups.setdefault(str(record.get(key, "?")), []).append(record)
    out: dict[str, dict[str, Any]] = {}
    for label in sorted(groups):
        group = groups[label]
        n_unsure = sum(1 for r in group if is_unsure(r))
        out[label] = {
            "n": len(group),
            "n_unsure": n_unsure,
            "unsure_rate": n_unsure / len(group) if group else 0.0,
        }
    return out


def prediction_extras(pred_3class: str | None) -> dict[str, Any]:
    """The two fields a condition ``UN`` prediction row carries beyond condition A's.

    Called **only** on this condition, so no other arm's rows gain a key (pinned by
    ``tests/test_condition_unsure.py``).

    ``unsure_offered`` looks redundant beside ``prompt_condition`` and is not. A row scored
    ``not_mentioned`` **here** was chosen with an escape hatch available; the same value on
    a condition-A row was chosen without one. Those are different facts about the model, and
    a table that pools the two would be pooling two different questions. Recording it on the
    row means the distinction survives being read out of a predictions file alone, with no
    manifest to hand.
    """
    return {
        "unsure_offered": True,
        "declared_unsure": pred_3class == UNSURE,
    }


def _main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--tool", action="store_true",
                        help="print the forced tool this condition sends, and its sha")
    parser.add_argument("--predictions", type=str, default=None,
                        help="a predictions file: print the three-bucket split and the "
                             "unsure rate per benchmark. Reads committed artefacts only.")
    args = parser.parse_args(argv)

    if args.tool or not args.predictions:
        print(json.dumps(UNSURE_TOOL, indent=2, sort_keys=True))
        print(f"\ntool_schema_sha : {unsure_schema_sha()}")
        print(f"enum            : {UNSURE_VALUES}")
        print(f"condition       : {UNSURE_CONDITION}")
        print(f"system prompt   : src/prompts/{UNSURE_SYSTEM_FILE}")

    if args.predictions:
        rows = [json.loads(line) for line in
                open(args.predictions, encoding="utf-8").read().splitlines() if line.strip()]
        scored, unsure, failed = partition(rows)
        print(f"\n{args.predictions}")
        print(f"  rows             : {len(rows)}")
        print(f"  scored verdicts  : {len(scored)}")
        print(f"  declared unsure  : {len(unsure)}  "
              f"({len(unsure) / len(rows):.1%})" if rows else "")
        print(f"  parse failures   : {len(failed)}")
        print("  three buckets, never summed")
        for label, stats in unsure_rate_by(rows, "benchmark").items():
            print(f"    {label:<16s} n={stats['n']:<5d} unsure={stats['n_unsure']:<4d} "
                  f"({stats['unsure_rate']:.1%})")
    return 0


if __name__ == "__main__":  # pragma: no cover
    raise SystemExit(_main())
