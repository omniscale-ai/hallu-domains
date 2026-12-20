"""Run manifests.

The manifest is **written before the first call** and committed. It is what makes a run
reproducible and what records the four pilot-gate answers, so it is a first-class
artifact rather than a log line.

No API call happens here; this module only builds, writes and validates the record.
"""

from __future__ import annotations

import argparse
import json
import logging
from dataclasses import asdict, dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Final

from src.artifacts import sha256_file, write_text_retry

logger = logging.getLogger(__name__)

__all__ = ["MANIFEST_DIR", "MODEL_ID", "RunManifest", "load_manifest", "new_run_id"]

MANIFEST_DIR: Final[Path] = Path("manifest")
MODEL_ID: Final[str] = "nvidia/nemotron-3-ultra-550b-a55b:free"
PROVIDER: Final[str] = "nvidia"
SEED: Final[int] = 20260731


#: Conditions a run may declare. A and B are the two original prompt conditions; `RC` is
#: the RefChecker wrapper, whose prompts are RefChecker's own rather than a rewording of
#: the detector prompt. Closed on purpose — see `assert_ready_to_run`.
#: ``AR`` is the audit-record condition. ``BR`` is the briefed condition. ``GR`` is
#: the graph condition, which also labels its generation runs (``detector="graphs"``)
#: the way ``BR`` labels its brief generations. Widened by one value each time; "A", "B"
#: and "RC" are untouched and every existing manifest still passes this gate unchanged.
#: `GF` is the full graph-plus-document condition — the arm that isolates the
#: document, by holding the graph at full and varying only whether the source is shown.
#: `GS` is the slim graph-plus-document condition: `GD` cut further, losing link
#: `rationale` and every concept attribute that does not mark an assumption.
#: `GD` is the graph-plus-document condition: `GR`'s store, concepts cut back to
#: their identity, links whole, and the source document restored alongside.
#: `UN` is the fourth-verdict condition. It joins the list rather than bypassing it
#: for the reason the list is closed at all: an unrecognised condition means a typo or an
#: unlogged experiment, and either should stop the run before it spends quota.
#: `AL` is the lenient-prompt variant of condition A: same task, tool and user turn,
#: a system prompt that reserves not_mentioned for sources giving no evidence either way.
#: `AN` is the third raw prompt: AL plus an explicit "Do not use the verdict
#: not_mentioned for:" list.
#: `ARN` is the audit-record arm (AR) on the lenient + list prompt (AN).
#: `ACN` / `BRN` are the critic (AC) and briefed judge (BR) on it.
#: `MGN` is the judge on it with each document's MVKG graph beside the document.
_VALID_CONDITIONS: Final[frozenset[str]] = frozenset(
    {"A", "AC", "ACN", "AL", "AN", "AR", "ARN", "B", "BR", "BRN", "GD", "GF", "GR", "GS", "MGN", "RC", "UN"})


@dataclass
class RunManifest:
    """One run's manifest, plus the pilot-gate answers."""

    run_id: str
    started_utc: str
    prompt_condition: str
    sub_condition: str
    items_path: str
    items_sha256: str
    prompt_sha256: str
    model: str = MODEL_ID
    provider: str = PROVIDER
    #: The free endpoints of both models report `unknown`. Gemma's CoreWeave route
    #: reports `bf16`, which is the one way a run can rule out unknown quantization as a
    #: threat to validity rather than restate it.
    quantization: str = "unknown"
    #: The `src/models.py` registry key — the short name `--model` takes. `model` above
    #: is the OpenRouter id; this is what identifies the *endpoint* choice, since two
    #: entries can share an id and differ in provider and quantization.
    model_key: str = "nemotron"
    #: Which mechanism was used to control thinking — see `models.ThinkingControl`.
    #: Not portable between models, which is why it is recorded rather than assumed.
    thinking_control: str = "reasoning_enabled"
    #: What the run *asked for*. Pilot gate 1 checks what it actually *got*.
    thinking_enabled_requested: bool = False
    #: Which transport served the run — "openrouter", "claude_cli", or one of the direct API
    #: routes "anthropic" / "openai". Everything route-specific in this manifest keys off it,
    #: including which sampling fields are meaningful and whether a daily cap existed at all.
    provider_api: str = "openrouter"
    #: The exact Anthropic payloads sent, verbatim, or None where the field was
    #: omitted from the request. Recorded because "unset" and "off" are different
    #: states on claude-sonnet-5 — an omitted `thinking` runs adaptive thinking, and
    #: an omitted `output_config` means the server default effort (`high`) applied.
    #: Always None on OpenRouter runs, whose control is `reasoning` (in the cache
    #: entries) instead.
    thinking_payload: dict[str, Any] | None = None
    output_config_payload: dict[str, Any] | None = None
    #: Prepended to the system message; `<|think|>` or empty. Kept out of
    #: `prompt_sha256` on purpose: the protocol's prompt text must stay byte-identical
    #: and comparable across every run, and this is a tokenizer control token rather
    #: than instruction wording. Recording it separately keeps both facts true.
    system_prefix: str = ""
    #: When this endpoint's `supported_parameters` were last read from the live API.
    #: Endpoint capabilities change daily; a stale snapshot is a silent failure.
    endpoint_verified_utc: str = ""
    #: Which account served a `claude_cli` run — `claude auth status --json` minus
    #: any token, i.e. email / plan / org / authMethod / apiProvider. ``None`` on every
    #: other route, which has no such concept.
    #:
    #: Recorded because on this route the subscription is the credential: a machine can
    #: hold a personal Max seat and a work Team seat, and the CLI silently picks one.
    #: A run whose plan or org is unknown cannot be attributed later, and if two runs
    #: were served by different orgs nothing else in the manifest would show it.
    #: Note: it contains the account email, so it identifies a person — that is the
    #: point of provenance here.
    #: No token, refresh token or key is ever copied in: `claude auth status` does not
    #: emit them, and the fields are allow-listed rather than passed through.
    cli_auth: dict[str, Any] | None = None
    #: Non-fatal auth findings surfaced at startup — an unrecognised plan, or a
    #: non-first-party `apiProvider`. Kept so a table can be traced back to the warning
    #: that was on screen when it was produced.
    cli_auth_warnings: list[str] = field(default_factory=list)
    #: Token usage on the `claude_cli` route. ``None`` elsewhere.
    #:
    #: Two buckets — ``fresh`` (what this run drew from the subscription's rolling
    #: limits) and ``total_including_cached`` (what the arm costs end to end). A cache
    #: hit is free, so quoting one figure for both questions is wrong in one direction
    #: or the other. Also carries ``side_models`` and the CLI's list-price equivalent,
    #: which is **not billed** on a subscription.
    #:
    #: Distinct from `tokens_in`/`tokens_out`, which are summed from prediction rows
    #: and therefore cover the scored model only. This covers the Haiku side-call too.
    cli_usage: dict[str, Any] | None = None
    #: Billed usage on the direct API routes (``provider_api`` ``anthropic`` / ``openai``):
    #: ``src.api_limits.UsageLedger.report`` merged over every worker client.
    #: ``None`` on every other route, so no existing manifest changes.
    #:
    #: Two buckets, as ``cli_usage`` has — ``fresh`` (what this process billed) and
    #: ``total_including_cached`` (cached replays priced at what they cost when made) — each
    #: with the token buckets the provider bills separately (input, cache read, cache write,
    #: output, reasoning where reported) and ``cost_usd`` at the model's list prices; plus the
    #: prices used, the spend cap (``--max-usd`` / ``--spent-usd`` and what was spent against it)
    #: and how often the shared rate gate closed. Never quote one bucket for the other.
    #: ``fresh.cost_usd`` is what a driver sums into the next process's ``--spent-usd``
    #: (``python -m src.api_limits --spent``).
    api_usage: dict[str, Any] | None = None
    seed: int = SEED
    #: ``None`` means the run sent no sampling parameter — the Anthropic route, where
    #: temperature/top_p 400 at non-default values and no seed parameter exists, so
    #: decoding is sampled and every interval excludes generation variance.
    #: ``0.0`` / ``1.0`` remain the protocol's greedy decoding on every OpenRouter run.
    temperature: float | None = 0.0
    top_p: float | None = 1.0
    #: True when this run deliberately sampled instead of decoding greedily.
    #: Copied from ``ModelSpec.sampling_by_design`` so the decision travels with the run:
    #: any table can be traced back to whether its numbers came from a sampled run, whose
    #: intervals are anti-conservative because the cluster bootstrap resamples items
    #: and never sees generation variance. Never inferred from the temperature value —
    #: inferring it would defeat the guard that exists to catch a silent edit.
    sampling_by_design: bool = False
    max_tokens: int = 512

    # --- the pilot gates: the four things the pilot must resolve. None = not yet answered. ---
    reasoning_disabled: bool | None = None
    max_tokens_sufficient: bool | None = None
    tool_choice_bound: bool | None = None
    over_calls_not_mentioned: bool | None = None
    pilot_confusion_3x3: dict[str, dict[str, int]] = field(default_factory=dict)
    #: Gate 4 on condition `UN` only: the four-way predicted distribution and the
    #: abstention rate, per benchmark. Empty on every other condition, so no existing
    #: manifest field changes and no existing run computes anything new.
    #:
    #: **Gate 4's over-call ratio is not comparable between `A` and `UN`.** Its
    #: numerator is the predicted `not_mentioned` rate over *scored* items, and on `UN`
    #: the scored set excludes the abstentions — so a fixed underlying tendency scores a
    #: different ratio purely from the denominator moving, exactly as is recorded for the
    #: trimmed scientific arm. The comparable statements are the raw predicted rates,
    #: which is why they are recorded here rather than only the ratio.
    pilot_unsure_by_benchmark: dict[str, dict[str, Any]] = field(default_factory=dict)

    seed_honoured: bool | None = None
    providers_observed: list[str] = field(default_factory=list)
    dataset_versions: dict[str, str] = field(default_factory=dict)

    n_items: int = 0
    n_calls: int = 0
    n_cached: int = 0
    n_parse_failures: int = 0
    #: The two failure classes are reported separately and never summed. A
    #: truncation means the ceiling was too low; a schema failure means the detector
    #: did not comply. `n_parse_failures` remains the total, for the 5% void rule.
    n_truncated: int = 0
    n_schema_failures: int = 0
    #: Anthropic-route only: `stop_reason: "refusal"` — the safety classifiers
    #: declined the request. A third failure kind, counted separately from truncation
    #: and schema failures and never summed into either; still inside
    #: `n_parse_failures` for the 5% void rule, because it is excluded from metrics.
    n_refusals: int = 0
    #: Statements skipped because their answer ran past the model's
    #: per-statement time limit (``failure_kind: "time_limit"``). Missing data, so inside
    #: `n_parse_failures` for the 5% void rule; counted on its own because the slowest
    #: statements lean hard, so skips flatter accuracy and must be reported beside it.
    n_time_limit_skips: int = 0
    #: Statements set aside during this run — they
    #: hit the time limit under a model's ``retry_time_limited`` policy, or were named by
    #: ``--defer-item`` — and asked once more after every other statement. Those answered
    #: then are in ``n_time_limit_recovered``; a second miss is in ``n_time_limit_skips``.
    n_time_limit_set_aside: int = 0
    n_time_limit_recovered: int = 0
    #: Condition `UN` only: items on which the model declared `unsure`.
    #:
    #: **A third bucket, never summed into either of the other two.** It is not inside
    #: `n_parse_failures` — unlike `n_refusals`, which is, because a refusal produced no
    #: usable answer. An `unsure` is a *successful* forced tool call whose value is inside
    #: the enum this condition sent, so folding it into the parse-failure rate would void
    #: the arm under the 5% rule on evidence the error path invented. It is excluded
    #: from the metric denominator and reported as its own rate.
    n_unsure: int = 0
    #: Re-calls spent because a response came back truncated. These cost daily quota.
    n_truncation_retries: int = 0
    n_retries: int = 0

    # -- RefChecker wrapper -----------------------------------------------------------
    #: ``"direct"`` (one call per item, every arm before the wrapper) or ``"refchecker"``.
    detector: str = "direct"
    claim_format: str | None = None
    joint: bool | None = None
    #: The opt-in claim-context check variant. ``None`` on every non-wrapper
    #: run and ``False`` on every wrapper run made before it existed, so a manifest that
    #: predates the flag can never be mistaken for one that ran with it off deliberately.
    #: The `prompt_sha256` beside it is the composite that describes what was sent, so
    #: the two are checkable against each other.
    claim_context: bool | None = None
    #: **`n_calls` stops meaning `n_items` under a wrapper.** Every arm before the wrapper
    #: made exactly one call per item, so the two were the same number and T9's `calls`
    #: column was read as "items scored". At ~3.5 calls per item that reading breaks, so
    #: the ratio is recorded rather than left to be inferred. 1.0 on every direct run.
    calls_per_item: float | None = None
    #: Two kinds, never summed into each other or into `n_truncated` /
    #: `n_schema_failures`, and never a label. `abstain` is the extractor declining;
    #: `extraction_parse_failure` is prose that yielded no triplet. Upstream cannot tell
    #: them apart — both are `[]` — and they are exactly the two states that must stay
    #: separated: "the model declined" versus "the parse found nothing".
    n_abstain: int = 0
    n_extraction_parse_failures: int = 0
    #: Items whose verdict survived an unresolved triplet because a resolved
    #: `Contradiction` determines `strict_agg` outright. Reported so the one short-circuit
    #: in the failed-triplet policy has a visible frequency rather than an assumed one.
    n_recovered_by_contradiction: int = 0
    #: Extractions that came back with no claims and were re-called.
    #: Two counters, never summed: `n_empty_extraction_retries` is calls spent — the
    #: cost, counted whether or not it worked — and `n_rescued_by_extraction_retry` is
    #: items the re-call turned into claims. One number cannot answer both "what did this
    #: cost?" and "did it help?", which is the same reason truncation and schema failures
    #: are kept apart.
    n_empty_extraction_retries: int = 0
    n_rescued_by_extraction_retry: int = 0
    #: The 5% void rule is written about items, and an item needs all of its calls to
    #: succeed — so a 1.5% per-call failure rate is roughly 5% per item. Both are kept.
    n_call_parse_failures: int = 0
    # -- the critic arm ---------------------------------------------------------------
    #: Which first pass condition `AC` reviewed. ``None`` on every other condition.
    #:
    #: Carries the `AR` run id, the two file paths, their sha256s and the item count.
    #: Without it a critic run's numbers cannot be attributed: the prompt for each item
    #: depends on **another run's output**, and this endpoint is non-deterministic, so
    #: "the same 173 items, condition AC" does not identify a request — the first pass
    #: does. This is the same provenance problem `cli_auth` solves for the seat, and it
    #: has the same answer: record it, because nothing else can reconstruct it later.
    first_pass: dict[str, Any] | None = None

    #: Condition `BR`'s brief store — path, sha256, both brief-prompt hashes,
    #: the generation run id and the coverage counts. ``None`` on every other condition,
    #: including the raw arms this one is compared against, so nothing pre-existing moves.
    #:
    #: The same provenance problem `first_pass` solves, for the same reason: a `BR`
    #: prompt depends on **an artifact produced by a separate generation run**, so "the
    #: same 600 items, condition BR" does not identify a request — the briefs do. Written
    #: by the generator as well, where it records what that run produced.
    briefs: dict[str, Any] | None = None

    #: Condition `GR`'s graph store — path, sha256, the extraction prompt
    #: hash, the tool schema fingerprint and the coverage counts. ``None`` on every other
    #: condition, so nothing pre-existing moves.
    #:
    #: Exactly the provenance problem `briefs` solves, plus one component the briefs do
    #: not have: a graph arrives through a tool schema, and a reshaped schema is a
    #: different extraction under the same prompt hash. The store keys on it (unlike the
    #: brief store, which cannot tell two generators apart) and so does this record.
    graphs: dict[str, Any] | None = None

    #: The RefChecker check stage's reading aids — both stores' paths and
    #: sha256s, the evidence-brief prompt hash, each store's generator, and how many items
    #: saw each aid present / omitted / not available. ``None`` on every run without
    #: ``--check-aids``, so nothing pre-existing moves. The same provenance problem
    #: ``briefs`` and ``graphs`` solve: the check prompt depends on artefacts produced by
    #: separate runs, so the condition and the item set alone do not identify a request.
    check_aids: dict[str, Any] | None = None

    #: Condition `MGN`'s MVKG graphs — the store's path and sha256, the trim's fingerprint and drop
    #: list, and per article its MVKG id, ``extraction_hash``, ``updated_at``, the frozen export's sha256 and
    #: ``extraction_tokens`` (MVKG's own figures: null until given, never estimated).
    #: ``None`` on every other condition, so nothing pre-existing moves.
    mvkg: dict[str, Any] | None = None

    tokens_in: int = 0
    tokens_out: int = 0
    reasoning_tokens: int = 0
    finished_utc: str | None = None
    notes: list[str] = field(default_factory=list)

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    def path(self, manifest_dir: Path = MANIFEST_DIR) -> Path:
        return manifest_dir / f"{self.run_id}.json"

    def write(self, manifest_dir: Path = MANIFEST_DIR, *, exclusive: bool = False) -> Path:
        """``exclusive=True`` claims the run id: it raises ``FileExistsError`` if a
        manifest by this id already exists. A run id is the start second plus condition
        and arm, so two runs of one configuration started in the same second mint the same
        id and would silently append to one predictions file (possible when two replicates
        run at once). `src.run` claims on its first write."""
        target = self.path(manifest_dir)
        if exclusive:
            target.parent.mkdir(parents=True, exist_ok=True)
            with open(target, "x", encoding="utf-8"):
                pass
        write_text_retry(
            target, json.dumps(self.to_dict(), indent=2, sort_keys=True) + "\n"
        )
        logger.info("wrote manifest %s", target)
        return target

    def assert_ready_to_run(self) -> None:
        """Refuse to start a run that cannot be reproduced or audited afterwards."""
        problems: list[str] = []
        if not self.items_sha256:
            problems.append("items_sha256 is empty — hash the item file first")
        if not self.prompt_sha256:
            problems.append("prompt_sha256 is empty — prompts must be hashable files")
        if self.temperature is None and self.top_p is None:
            # Three routes have no sampling parameters to fix, so the protocol's
            # determinism is not available at any setting:
            #   'anthropic'  — the API rejects temperature/top_p/top_k and has no seed
            #                  (one call per item; the limitation is stated).
            #   'claude_cli' — the Claude Code CLI exposes no flag for any of them, and
            #                  an agent loop sits on top of the model.
            #   'openai'     — the Responses API has no seed, and the reasoning models
            #                  refuse a custom temperature/top_p; the same caveat applies.
            # Recorded here so the manifest itself says the run was sampled, rather than
            # silently passing a greedy-shaped check.
            if self.provider_api not in {"anthropic", "claude_cli", "openai"}:
                problems.append(
                    "temperature/top_p are None (no sampling parameters sent) but "
                    "provider_api is not 'anthropic', 'claude_cli' or 'openai' — on "
                    "OpenRouter decoding is fixed at temperature=0, top_p=1"
                )
        elif self.temperature != 0.0 or self.top_p != 1.0:
            # The one deliberate exception: a run whose entry declares
            # `sampling_by_design`. The flag is not inferred from the temperature — it
            # has to be set on the ModelSpec, which is what makes this a decision rather
            # than a typo. The manifest keeps the flag, so nothing downstream can mistake
            # a sampled run for a reproducible one.
            if not self.sampling_by_design:
                problems.append(
                    f"decoding is not deterministic: temperature={self.temperature}, "
                    f"top_p={self.top_p}; both are fixed (0 and 1). If this is a deliberate "
                    f"experiment, the ModelSpec must set sampling_by_design=True."
                )
        if self.seed != SEED:
            problems.append(f"seed is {self.seed}, must be {SEED}")
        # A and B are the two original prompt conditions. `RC` is the RefChecker wrapper's
        # own — not a wording variant of the same task but a different procedure, with
        # its own vendored prompts, which is why it is a condition rather than an
        # overload of one of theirs. The list stays closed: an unrecognised condition
        # means a typo or an unlogged experiment, and either should stop the run before
        # it spends quota rather than after.
        if self.prompt_condition not in _VALID_CONDITIONS:
            problems.append(
                f"prompt_condition {self.prompt_condition!r} is not one of "
                f"{', '.join(sorted(_VALID_CONDITIONS))}"
            )
        if problems:
            raise ValueError("manifest is not ready to run:\n  - " + "\n  - ".join(problems))

    def assert_provider_constant(self) -> None:
        """Assert the served provider is constant across the run.

        An unpinned run can silently mix quantizations across the two benchmarks, and
        you would then be measuring quantization rather than domain.

        Comparison is case-insensitive: the request pins ``nvidia`` (the routing slug)
        while responses report ``Nvidia`` (the display name). Treating that as a
        mismatch would emit a warning on every single run, which is the surest way to
        make a real provider change invisible.
        """
        observed = {p.lower() for p in self.providers_observed}
        if len(observed) > 1:
            raise ValueError(
                f"provider was not constant across the run: "
                f"{sorted(set(self.providers_observed))}. Quantization may have changed "
                f"mid-run — this confounds the comparison."
            )
        if observed and self.provider.lower() not in observed:
            raise ValueError(
                f"pinned provider {self.provider!r} but responses came from "
                f"{sorted(set(self.providers_observed))}"
            )

    def sub_condition_name(self) -> str:
        """Pilot gate 1: a run whose reasoning could not be disabled is not 'direct'.

        "If reasoning cannot be disabled, the Direct sub-condition is not direct — it is
        implicitly chain-of-thought. Fall back to ``{"reasoning": {"effort": "low"}}``
        and rename the condition to low_effort in every table."
        """
        if self.sub_condition == "direct" and self.reasoning_disabled is False:
            return "low_effort"
        return self.sub_condition


def new_run_id(prompt_condition: str, sub_condition: str,
               *, now: datetime | None = None) -> str:
    stamp = (now or datetime.now(timezone.utc)).strftime("%Y%m%dT%H%M%SZ")
    return f"{stamp}_cond{prompt_condition}_{sub_condition}"


def load_manifest(path: Path | str) -> RunManifest:
    data = json.loads(Path(path).read_text(encoding="utf-8"))
    known = {f for f in RunManifest.__dataclass_fields__}
    unknown = set(data) - known
    if unknown:
        logger.warning("manifest %s carries unknown fields: %s", path, sorted(unknown))
    return RunManifest(**{k: v for k, v in data.items() if k in known})


def _main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--items", default="items/items_pilot.jsonl")
    parser.add_argument("--condition", default="A")
    parser.add_argument("--sub-condition", default="direct")
    parser.add_argument("--write", action="store_true")
    args = parser.parse_args(argv)

    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(name)s: %(message)s")

    from src.prompting import load_prompt_set

    items_path = Path(args.items)
    prompt_set = load_prompt_set(args.condition)
    manifest = RunManifest(
        run_id=new_run_id(args.condition, args.sub_condition),
        started_utc=datetime.now(timezone.utc).isoformat(),
        prompt_condition=args.condition,
        sub_condition=args.sub_condition,
        items_path=str(items_path),
        items_sha256=sha256_file(items_path) if items_path.exists() else "",
        prompt_sha256=prompt_set.prompt_sha256,
        n_items=sum(1 for _ in items_path.open(encoding="utf-8")) if items_path.exists() else 0,
    )
    manifest.assert_ready_to_run()
    print(json.dumps(manifest.to_dict(), indent=2, sort_keys=True))
    if args.write:
        print(f"\nwrote {manifest.write()}")
    return 0


if __name__ == "__main__":
    raise SystemExit(_main())
