"""Run the detector over an item file.

    python -m src.run --condition A --sub direct --limit 40 --pilot
    python -m src.run --condition A --sub direct

Order of operations, and each step is a gate:

1. verify the item file against its recorded hash — a run against a mutated item file
   is not reproducible;
2. check quota **before** starting, and abort on the 50/day tier;
3. write the run manifest **before the first call**;
4. call, parse, append to ``results/predictions_<run_id>.jsonl`` as we go, so a
   Ctrl-C loses nothing;
5. on ``--pilot``, answer the pilot's four questions and record them in the manifest.

Resumable by construction: the client's disk cache is keyed on
(model, provider, condition, sub-condition, item_id, prompt hash), so re-invoking after
an interruption or a daily reset re-reads instead of re-calling.
"""

from __future__ import annotations

import argparse
import dataclasses
import json
import logging
import random
import sys
import threading
import time
from collections import Counter, defaultdict
from concurrent.futures import Future, ThreadPoolExecutor
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Callable, Final

from src.api_limits import SpendCapReached, SpendGuard
from src.artifacts import (
    configure_console, read_items, sha256_file, sidecar_path, verify_sha256,
    write_text_retry,
)
from src.client import (
    ClientError, DailyQuotaExhausted, FatalAPIError, ItemTimeLimitExceeded, OpenRouterClient,
)
from src import final_benchmark as FB
from src import media
from src.hydrate import hydrate
from src.manifest import RunManifest, new_run_id
from src.models import (
    MODELS, ModelSpec, PaidEndpointRefused, SubCondition, assert_free,
    available_models, get_model,
)
from src.parse import (
    PARSE_FAILURE, REFUSAL, SCHEMA_FAILURE, TRUNCATED, UNSURE, content_text,
    count_thinking_blocks, extract_provider, extract_usage, finish_reason_of,
    has_tool_call, parse_response, reasoning_text, schema_for_tool, tool_input_of,
    was_truncated,
)
from src.rationale import (
    AUDIT_FIELDS, RATIONALE_CONDITION, RATIONALE_CONDITIONS, RATIONALE_LENIENT_CONDITION, RATIONALE_TOOL,
    RATIONALES_PREFIX, rationale_tool_for, unwrap_key_for,
    audit_record_from_input, prediction_extras, rationale_sidecar_record,
)
# The critic's helpers (below) are imported under explicit `critic_` names: `src.rationale` already exports a
# `prediction_extras`, and two functions of that name in one namespace is exactly how a
# critic row ends up carrying an audit record's fields or the reverse.
from src.unsure import (
    UNSURE_CONDITION, UNSURE_TOOL, UNSURE_VALUES,
    prediction_extras as unsure_prediction_extras,
    unsure_rate_by,
)
from src.critic import (
    CRITIC_CONDITION, CRITIC_CONDITIONS, CRITIC_LENIENT_CONDITION, CRITIC_TOOL, CRITIC_USER_FILE,
    CriticInputError, FIRST_PASS_CONDITION_OF, first_pass_conditions,
    cache_item_id, first_pass_blocks, first_pass_fingerprint, load_first_pass,
    run_id_of_predictions, sidecar_for_predictions,
    prediction_extras as critic_prediction_extras,
)
# Aliased for the same reason `src.critic`'s are: `src.briefs` also exposes a
# `cache_item_id` and a `prediction_extras`, and three functions of each name in one
# namespace is how a BR row ends up carrying a critic's fields or the reverse.
from src.briefs import (
    BRIEF_CONDITION, BRIEF_CONDITIONS, BRIEF_LENIENT_CONDITION, BriefError, BriefStore, CLAIM_KIND,
    EVIDENCE_KIND,
    brief_blocks, brief_fingerprint, brief_view, load_brief_prompts,
    score_cache_item_id as brief_cache_item_id,
    unpaired_items as items_without_briefs,
    prediction_extras as brief_prediction_extras,
    writers_by_kind as brief_writers_by_kind,
)
# Aliased for the same reason `src.critic`'s and `src.briefs`' are: this
# module also exposes a `prediction_extras`, and several functions of that name in one
# namespace is how a GR row ends up carrying a critic's fields or the reverse.
from src.graph.prompts import (
    GraphPromptError, load_graph_doc_judge_prompts, load_graph_extract_prompts,
    load_graph_extract_slim_prompts, load_graph_full_doc_judge_prompts,
    load_graph_judge_prompts, load_graph_slim_judge_prompts,
)
from src.graph.schema import (
    GRAPH_CONDITION, GRAPH_DOC_CONDITION, GRAPH_FULL_DOC_CONDITION,
    GRAPH_SLIM_CONDITION, graph_schema_sha, slim_graph_schema_sha)
from src.graph.store import (
    GraphStore, GraphStoreError, graph_view,
    prediction_extras as graph_prediction_extras,
    score_cache_item_id as graph_cache_item_id,
    unpaired_items as items_without_graphs,
)
from src.prompting import (
    CLAIM_FORMATS, LENIENT_CONDITION, LENIENT_LIST_CONDITION, REFCHECKER_CONDITION,
    load_prompt_set, load_refchecker_prompts,
)
# Aliased for the reason the briefs' and the graphs' are: `src.mvkg` also exposes a
# `prediction_extras` and a `score_cache_item_id`.
from src.mvkg import (
    MVKG_CONDITION, MvkgError, MvkgStore, cached_through as mvkg_cached_through, graphs_for as mvkg_graphs_for,
    judge_request as mvkg_judge_request, load_mvkg_judge_prompts, prediction_extras as mvkg_prediction_extras,
    provenance as mvkg_provenance,
)
from src.refchecker_aids import (
    UNAVAILABLE as AIDS_UNAVAILABLE, ReadingAids, ReadingAidsError, SummaryGraphStore,
    reading_aids_for,
)
from src.refchecker import (
    ABSTAIN_KIND, EXTRACTION_PARSE_FAILURE, RefCheckerConfig, RefCheckerConfigError,
    score_item,
)
from src.paths import (FINAL_BENCHMARK_TEXT_DIGESTS, FINAL_BENCHMARK_THREECLASS_SHA256, SHARED_CACHE_DIR,
                       is_final_benchmark_threeclass_items, resolve_cache_dir)
from src.quota import QuotaError, check_quota
from src.schema import GOLD_3CLASS, is_binary_only
from src.score import PARSE_FAILURE_VOID_THRESHOLD
from src.supersede import move_superseded_by

logger = logging.getLogger(__name__)

__all__ = ["GRAPH_CONDITIONS", "SUB_CONDITIONS", "run"]

#: The conditions that read a graph store. ``GR`` is shown the graph instead of the
#: document; ``GD``, ``GS`` and ``GF`` are shown a graph beside it. Locating,
#: addressing and refusing a store are identical for all of them — only the judge template
#: and the rendering differ — so every guard below tests membership here rather than
#: equality with one of them.
GRAPH_CONDITIONS: Final[frozenset[str]] = frozenset(
    {GRAPH_CONDITION, GRAPH_DOC_CONDITION, GRAPH_SLIM_CONDITION,
     GRAPH_FULL_DOC_CONDITION})

#: Which rendering each graph condition sends, and the one place that mapping
#: lives. ``GR`` sends every stored field; ``GD`` cuts the concepts; ``GS`` cuts the
#: concepts further and the links as well.
GRAPH_PROJECTION_BY_CONDITION: Final[dict[str, str]] = {
    GRAPH_CONDITION: "full",
    GRAPH_DOC_CONDITION: "lean",
    GRAPH_SLIM_CONDITION: "slim",
    # The same rendering as GR. The two differ only in the document, which
    # is what makes the pair able to isolate it.
    GRAPH_FULL_DOC_CONDITION: "full",
}

#: The graph conditions that also show the source document. ``GR`` is defined by
#: not being one of these.
GRAPH_CONDITIONS_WITH_DOCUMENT: Final[frozenset[str]] = frozenset(
    {GRAPH_DOC_CONDITION, GRAPH_SLIM_CONDITION, GRAPH_FULL_DOC_CONDITION})

SEED: Final[int] = 20260731
RESULTS_DIR: Final[Path] = Path("results")

#: Where `predictions_<run_id>.jsonl` is written, under ``--results-dir``.
#:
#: These are **committed** artefacts — unlike `results/reasoning/`, they carry no source
#: text, only ids, labels and token counts, so no licence question arises from grouping
#: them. Nothing in `report.py` depends on this: it takes `--predictions` as an
#: explicit path, which is why the move needed one constant and not a search.
PREDICTIONS_SUBDIR: Final[str] = "predictions"

#: How many times a **truncated** response is re-called before it becomes a parse
#: failure. Distinct from the client's retry policy, which handles transport errors: a
#: truncation is a successful HTTP exchange whose *content* is unusable.
#:
#: Two, not five. Decoding is deterministic (temperature 0, fixed seed), so an identical
#: request that overran the budget once will very likely overrun it again — retrying is
#: a hedge against provider-side nondeterminism, not a fix. The fix is a bigger ceiling,
#: which is why every truncation is logged with the budget that produced it.
_MAX_TRUNCATION_RETRIES: Final[int] = 2

#: Stop the run after this many consecutive items exhaust their retries.
#:
#: Per-item tolerance is right for one bad item and catastrophic for a systemic
#: condition. Five in an unbroken row is not five unlucky items: each already survived
#: its own full retry ladder, so the shared cause is a spent allowance, an expired
#: credential, or a dead network. Continuing writes a `parse_failure` the detector never
#: produced for every remaining item, and the 5% void rule then voids the arm on
#: evidence the error path manufactured.
#:
#: It is a backstop, not the primary mechanism: the client stops cleanly on a *recognised*
#: exhaustion message. This catches an unrecognised one — and the wording for some
#: subscription plans is undocumented and has never been observed live, so message-matching
#: must not be the only thing protecting a run.
#:
#: Any successful item resets the counter, so failures scattered through a healthy run
#: never trip it. Five mirrors `client.py`'s existing 4-consecutive-429 rule, one higher
#: because these failures are already post-retry.
MAX_CONSECUTIVE_CLIENT_ERRORS: Final[int] = 5

#: ``--workers``: how many model calls may be in flight at once. 1 (the default) is the
#: original sequential loop, unchanged. Above 1, the calls go to a
#: thread pool while prompts, prediction rows, sidecars and counters stay on the main
#: thread in item order, so the output files read exactly as a sequential run's would.
#:
#: Capped low on purpose. NVIDIA's free endpoint has ~32 worker slots shared with every
#: user of it (a busy reply once reported 298/32 while this project sent one call at a
#: time), so our extra calls buy speed only while the pool has room, and every "busy"
#: reply costs a retry. The RefChecker wrapper stays sequential and refuses the flag.
MAX_WORKERS: Final[int] = 4

#: The cap per transport (``ModelSpec.provider_api``). A route absent here refuses
#: ``--workers`` > 1. ``MAX_WORKERS`` above is the OpenRouter cap, unchanged.
#: The Claude subscription route: each call is its own ``claude -p`` process, so up to 5
#: run side by side. They share one rolling usage window — more workers spend it faster,
#: they do not enlarge it.
#: The direct API routes: the Anthropic API and OpenAI's Responses API, up to 50 workers.
#: Each worker holds its own client; all of them share one rate gate per provider
#: (a 429 seen by one pauses every worker) and one spend guard per run (``--max-usd``), both in
#: ``src/api_limits.py``. Calls already in flight finish and bill when the cap is reached, so a
#: run can end up to (workers x one call's cost) over it: the cap is a stop line, not a budget.
MAX_WORKERS_BY_ROUTE: Final[dict[str, int]] = {
    "openrouter": MAX_WORKERS,
    "claude_cli": 5,
    "anthropic": 50,
    "openai": 50,
}

#: The paid direct API routes: billed per token through an API key, never OpenRouter, never the
#: Claude Code CLI. A paid run on one of them never starts without ``--max-usd``.
DIRECT_API_ROUTES: Final[frozenset[str]] = frozenset({"anthropic", "openai"})


def needs_spend_cap(spec: ModelSpec) -> bool:
    """Whether a run of ``spec`` must carry ``--max-usd``: a billed model on a direct API route.

    One place answers it, so ``src.run``, ``src.generate_briefs`` and the probes cannot disagree
    about which runs may start without a cap (none that bill an API key)."""
    return spec.provider_api in DIRECT_API_ROUTES and spec.is_paid


def check_api_key(spec: ModelSpec) -> None:
    """The direct API routes' startup key check: raise :class:`~src.quota.QuotaError` unless the
    route's key is set, non-empty and not the placeholder. Sends no request.

    One function for every caller (``src.run``, ``src.generate_briefs``, the probes), so a missing
    key fails before the manifest is written, never as a 401 on item 1. Each loader raises
    ``QuotaError`` already; a ``ClientError`` from one is converted, so a caller's existing
    ``except QuotaError`` covers both routes. A no-op on every other route.
    """
    try:
        if spec.provider_api == "anthropic":
            from src.client_anthropic import load_anthropic_api_key

            load_anthropic_api_key()
        elif spec.provider_api == "openai":
            from src.client_openai import load_openai_api_key

            load_openai_api_key()
    except QuotaError:
        raise
    except ClientError as exc:
        raise QuotaError(str(exc)) from exc


def spend_cap_refusal(spec: ModelSpec, max_usd: float | None,
                      spent_usd: float | None, *, tool: str = "src.run") -> str | None:
    """Why ``--max-usd`` / ``--spent-usd`` cannot start this run, or ``None`` when they can.

    Checked before anything is read or called. A paid direct-API run with no cap is refused
    outright, and the flags on any other route are refused too: a command line that names a cap
    the route never applies would read as a capped run while nothing stopped it."""
    route = spec.provider_api
    if max_usd is None and not spent_usd:
        if needs_spend_cap(spec):
            return (f"{spec.key} is billed per token on the {route} API, and a paid direct-API run "
                    f"never starts without a spend cap. Pass --max-usd X (the most this run may "
                    f"spend, in US dollars) and, when earlier halves or legs of the same run already "
                    f"spent some, --spent-usd Y — `python -m src.api_limits --spent "
                    f"manifest/<run_id>.json ...` sums what their manifests recorded. {tool} stops "
                    f"cleanly when the cap is reached, and re-invoking with a higher cap resumes "
                    f"from the cache.")
        return None
    if route not in DIRECT_API_ROUTES:
        return (f"--max-usd / --spent-usd cap a run on the direct API routes "
                f"({', '.join(sorted(DIRECT_API_ROUTES))}); {spec.key} is served by "
                f"provider_api={route!r}, where nothing would apply them. Drop the flags.")
    if max_usd is None:
        return ("--spent-usd says what earlier halves or legs of this run already spent against "
                "its cap; it needs --max-usd beside it.")
    if not max_usd > 0:
        return f"--max-usd must be a positive dollar amount, got {max_usd}."
    if spent_usd is not None and spent_usd < 0:
        return f"--spent-usd must not be negative, got {spent_usd}."
    return None


#: The sub-conditions. `direct` disables reasoning; `reasoning_high` is the secondary
#: 300-item sweep. `low_effort` is the fallback if reasoning cannot be
#: disabled — and if it is used, the condition is renamed everywhere.
#:
#: `max_tokens` is a **single shared budget covering reasoning tokens and the tool
#: call**. If the scratchpad exhausts it, generation stops with no `tool_calls` entry
#: and the item becomes a `parse_failure` — and any stratum above 5% is void. The
#: reasoning ceiling is therefore 16,384 rather than the planned 4,096. Probed usage is ~1,000
#: tokens, so this is ~16x headroom.
#:
#: `reasoning_max` is the maximum-effort arm. OpenRouter's effort ladder is
#: `none < minimal < low < medium < high < xhigh < max`, so `high` was **not** the top
#: of it. For a model with no native effort levels — Nemotron 3 Ultra controls thinking
#: with `enable_thinking` + `reasoning_budget` — OpenRouter converts effort into a share
#: of `max_tokens`: `max`/`xhigh` ~95%, `high` ~80%, `medium` ~50%, `low` ~20%,
#: `minimal` ~10%. That is why `max_tokens` is raised alongside the effort: at 95% the
#: visible answer only gets what is left over, so the ceiling has to carry both.
#:
#: 65,536 is the model ceiling — the arm is deliberately given everything the
#: endpoint allows, so the scratchpad is never the binding constraint. That leaves
#: ~3,277 tokens for a tool call that has never needed more than 12. The cost is
#: wall-clock, not quota: the derived timeout scales to ~92 min per request, so a single
#: pathological call stalls a long time. That is an accepted trade — nothing has
#: ever hit `finish_reason: "length"`, so this is headroom, not a fix for a live problem.
#:
#: `exclude: False` is stated explicitly rather than left to the default. It is what
#: guarantees `message.reasoning` comes back, and the whole point of this arm is to keep
#: the chain for inspection — a silent default flip would empty the trace file and
#: nothing would fail.
#: Legacy view, kept deliberately. Sub-conditions now live on the model
#: (``src/models.py``), because reasoning interfaces are not portable: Nemotron exposes
#: an effort ladder, Gemma 4 exposes a boolean. This mapping is the Nemotron
#: registry entry rendered back into the flat shape the completed arms were run under,
#: so nothing that already reads ``SUB_CONDITIONS`` changes behaviour. New code should
#: call ``models.get_model(key).sub(name)``.
SUB_CONDITIONS: Final[dict[str, dict[str, Any]]] = {
    name: {"reasoning": sub.reasoning, "max_tokens": sub.max_tokens}
    for name, sub in MODELS["nemotron"].sub_conditions.items()
}

#: Default model, so ``python -m src.run --condition A --sub direct`` still means what
#: it has always meant and resumes off the existing cache.
DEFAULT_MODEL: Final[str] = "nemotron"


def _all_sub_condition_names() -> list[str]:
    """Every sub-condition across every model, for ``--sub``'s choices.

    Validated against the *selected* model afterwards, so ``--sub reasoning_max
    --model gemma-free`` fails with the registry's explanatory message rather than an
    argparse one-liner that does not say why the arm cannot exist.
    """
    names: set[str] = set()
    for spec in MODELS.values():
        names |= set(spec.sub_conditions)
    return sorted(names)


def stratified_subsample(
    items: list[dict[str, Any]], n: int, *, seed: int = SEED
) -> list[dict[str, Any]]:
    """Take ``n`` items, spread evenly over benchmark x gold class.

    The plan asks for "20 per benchmark, stratified" for the smoke test. Spreading over the
    gold classes as well is what makes the over-call check's 3x3 confusion matrix informative
    on 40 items rather than dominated by whichever class happens to be common.
    """
    buckets: dict[tuple[str, str], list[dict[str, Any]]] = defaultdict(list)
    for item in items:
        buckets[(item["benchmark"], item["gold_3class"])].append(item)

    rng = random.Random(seed)
    for bucket in buckets.values():
        bucket.sort(key=lambda i: i["item_id"])
        rng.shuffle(bucket)

    keys = sorted(buckets)
    picked: list[dict[str, Any]] = []
    depth = 0
    while len(picked) < n:
        added = 0
        for key in keys:
            if len(picked) >= n:
                break
            if depth < len(buckets[key]):
                picked.append(buckets[key][depth])
                added += 1
        if not added:
            break
        depth += 1
    picked.sort(key=lambda i: i["item_id"])
    return picked


def _load_item_ids(path: Path) -> set[str]:
    """Item ids from an existing predictions file — the ``--item-ids-from`` pairing flag.

    Pins a run to exactly the items another run scored, so a comparison is paired **by
    construction** rather than by asserting that a sampler still returns the same draw.
    ``stratified_subsample`` is deterministic and would reproduce the set today, but a
    pinned id list cannot drift if the sampler is ever touched.

    Reads ``item_id`` and nothing else. Older prediction files predate the registry
    and carry no ``model`` or ``failure_kind`` key, so validating the row shape here
    would reject exactly the historical runs this flag exists to pair against.
    """
    ids: set[str] = set()
    with path.open(encoding="utf-8") as handle:
        for line in handle:
            if line.strip():
                ids.add(json.loads(line)["item_id"])
    if not ids:
        raise ValueError(f"{path} carries no item_id values")
    return ids


def _account_label(cli_auth: dict[str, Any] | None) -> str:
    """``"email · plan · orgId"`` for stamping cache entries, or ``""`` if unknown.

    Empty is a meaningful value and must not be filled in with a guess: it means the
    startup gate did not run (``--skip-quota-check``), so which account served the call
    genuinely is not known.
    """
    if not cli_auth:
        return ""
    parts = [str(cli_auth.get(k)) for k in ("email", "subscriptionType", "orgId")
             if cli_auth.get(k)]
    return " · ".join(parts)


def _resume_command(argv: list[str]) -> str:
    """The exact command to re-invoke, rebuilt from this process's own argv.

    Printed verbatim rather than described, because "re-invoke the same command" is
    useless advice hours later when the window clears and the scrollback is gone. Args
    containing spaces are quoted so the line can be pasted straight back into a shell.
    """
    parts = ["python", "-m", "src.run", *argv[1:]] if argv[:1] else ["python", "-m",
                                                                    "src.run"]
    # argv[0] is the script path; when invoked as `-m src.run` it is run.py's path.
    if parts[3:4] and parts[3].endswith(".py"):
        parts = parts[:3] + parts[4:]
    return " ".join(f'"{p}"' if " " in p else p for p in parts)


#: Placeholder for the cap a human must choose: never chosen here, because spending more money
#: is the run owner's decision, not the pipeline's.
NEW_CAP_PLACEHOLDER: Final[str] = "NEW_CAP_USD"


def resume_after_spend_cap(argv: list[str], spent_total_usd: float) -> list[str]:
    """``argv`` for resuming a run that stopped at its spend cap: ``--spent-usd`` set to what the
    run has spent in total, ``--max-usd`` set to :data:`NEW_CAP_PLACEHOLDER`.

    Re-invoking the same command after a cap stop is wrong: the cap counts per process from
    ``--spent-usd``, so the same line would grant the run a whole new cap. The resumed process
    must start from what was already spent, and continuing at all needs a higher cap, which a
    human chooses."""
    out: list[str] = []
    skip_next = False
    for arg in argv:
        if skip_next:
            skip_next = False
            continue
        if arg in ("--max-usd", "--spent-usd"):
            skip_next = True
            continue
        if arg.startswith(("--max-usd=", "--spent-usd=")):
            continue
        out.append(arg)
    return out + ["--spent-usd", f"{spent_total_usd:.6f}", "--max-usd", NEW_CAP_PLACEHOLDER]


def api_usage_lines(api_usage: dict[str, Any] | None) -> list[str]:
    """The end-of-run summary of a direct-API run's ``api_usage``: fresh vs total, tokens and
    dollars, the cap. Two buckets, never one figure: fresh is what this process billed, the
    total adds cached replays at what they cost when made (the same rule as the CLI route's usage)."""
    if not api_usage:
        return []

    def bucket(row: dict[str, Any]) -> str:
        reasoning = row.get("reasoning_tokens")
        written = (row.get("cache_write_tokens") or 0) + (row.get("cache_write_1h_tokens") or 0)
        return (f"{row.get('calls', 0):,} call(s)  input={row.get('input_tokens', 0):,}  "
                f"cache read={row.get('cache_read_tokens', 0):,}  cache write={written:,}  "
                f"output={row.get('output_tokens', 0):,}"
                + (f" (reasoning {reasoning:,})" if isinstance(reasoning, int) else "")
                + f"  ${float(row.get('cost_usd') or 0.0):,.4f}")

    fresh = api_usage.get("fresh") or {}
    total = api_usage.get("total_including_cached") or {}
    lines = [f"API usage on the {api_usage.get('route')} API ({api_usage.get('model')}, "
             f"list prices):",
             f"    FRESH (billed by this process): {bucket(fresh)}"]
    if total.get("calls", 0) != fresh.get("calls", 0):
        lines.append(f"    arm total incl. {total.get('calls', 0) - fresh.get('calls', 0):,} "
                     f"cached replay(s): {bucket(total)}")
    if api_usage.get("unpriced_cached_replays"):
        lines.append(f"    ⚠️ {api_usage['unpriced_cached_replays']:,} cached replay(s) carried no "
                     f"recorded cost and are left out of the total")
    cap = api_usage.get("spend_cap") or {}
    if cap.get("cap_usd") is not None:
        lines.append(f"    spend cap: ${float(cap.get('spent_total_usd') or 0.0):,.4f} of "
                     f"${float(cap['cap_usd']):,.2f} spent (this process "
                     f"${float(cap.get('spent_this_process_usd') or 0.0):,.4f}, earlier halves or "
                     f"legs ${float(cap.get('already_spent_usd') or 0.0):,.4f})")
    gate = api_usage.get("rate_gate") or {}
    if gate.get("closures"):
        lines.append(f"    rate limit: the gate closed {gate['closures']} time(s); workers waited "
                     f"{gate.get('waited_s', 0)} s in all")
    return lines


def _response_tool_name(spec: ModelSpec, tool: dict[str, Any] | None) -> str:
    """The tool name the response carries the verdict under.

    **Not the same question as "what did we send", and conflating the two made
    conditions AR and AC unrunnable on every OpenRouter model.**
    ``ModelSpec.verdict_tool_name`` answers *"what does this transport call the
    tool"*, which is a constant only on a transport that **renames**. The Claude Code
    CLI does: structure comes from ``--json-schema``, which it always delivers as a
    tool named ``StructuredOutput`` whatever the schema calls itself, so the
    spec's constant is right there for every condition — which is exactly why AR's 600
    Sonnet items parsed cleanly and this never surfaced.

    An HTTP route does **not** rename. A forced ``tool_choice`` comes back under the
    name we asked for, so when a condition sends its own tool — AR's
    ``submit_verdict_with_rationale``, AC's ``submit_critic_verdict`` — the response
    carries *that* name and the spec's constant matches nothing.

    Observed on ``--model nemotron --condition AR``: the model returned a
    perfectly good forced call to ``submit_verdict_with_rationale``, and the parser,
    told to look for ``submit_verdict``, recorded a parse failure on **every** item —
    while ``run()``'s own gate explicitly permitted the combination.

    The sibling ``evict_kwargs`` in :func:`_call_with_truncation_retries` already
    derives the **cache** key from the sent tool the same way; only the parse side was
    reading the spec. The two now agree.

    ``tool is None`` on every arm that predates condition AR, and the CLI branch returns
    exactly what it always returned, so this is a no-op everywhere it is not new.
    """
    # The logic lives on `ModelSpec`, where transport facts live, because
    # RefChecker needed the same answer and importing it from here would be circular —
    # and a second copy is exactly how the two would come to disagree. This wrapper is
    # kept so the name and its tests do not move.
    return spec.response_tool_name(tool)


def _rationale_report(records: list[dict[str, Any]]) -> None:
    """What condition AR's audit records actually contained.

    This exists **because** ``required`` is ``["verdict"]`` alone. Enforcing the audit
    fields in the schema would have made compliance unmeasurable — every row would carry
    every key by construction — while risking a produced verdict on a formatting failure
    and giving the CLI's retry loop more to fail on. Leaving them optional
    turns "did it comply?" into a number, and this is where that number is printed.

    Counts only. No audit-record text is printed: an ``evidence_spans`` entry is a
    verbatim quotation of the source, and console output is not a licensed place for a
    TRIVIA+ derivative any more than a committed file is.
    """
    scored = [r for r in records if "rationale_chars" in r]
    if not scored:
        print("\naudit records    : NONE PARSED — every row is missing the audit fields. "
              "Check the schema was accepted before reading anything else.")
        return
    n = len(scored)
    print(f"\n{'=' * 74}")
    print(f"AUDIT RECORDS (condition {' / '.join(sorted(RATIONALE_CONDITIONS))}) — {n} row(s) with a record, "
          f"{len(records) - n} without")
    print("=" * 74)

    chars = sorted(r["rationale_chars"] for r in scored)
    print(f"  characters : min={chars[0]} median={chars[n // 2]} max={chars[-1]} "
          f"mean={sum(chars) / n:.0f}   (prompt asks for 1,200-2,500)")
    short = sum(1 for c in chars if c < 1200)
    print(f"               {short}/{n} ({short / n:.0%}) below the 1,200-char floor")

    print("  per-field misses (absent, empty, or present-but-blank):")
    for field in AUDIT_FIELDS:
        misses = sum(1 for r in scored if field in (r.get("rationale_missing_parts") or []))
        flag = "  <-- " if misses > n * 0.05 else ""
        print(f"      {field:<24} {misses:>4}/{n}  ({misses / n:>5.1%}){flag}")

    # Reported as their own lines and never summed into a single "quality" number:
    # each names a different defect and each calls for a different response.
    print("  internal contradictions (defects in the RECORD, never in the verdict):")
    for flag in ("runner_up_is_the_verdict", "runner_up_not_in_enum",
                 "abstained_without_searching", "no_spans_but_not_abstaining"):
        hits = sum(1 for r in scored if (r.get("rationale_coherence") or {}).get(flag))
        print(f"      {flag:<28} {hits:>4}/{n}")

    last = [r.get("rationale_verdict_last") for r in scored]
    observed = [x for x in last if x is not None]
    if observed:
        print(f"  verdict emitted LAST: {sum(observed)}/{len(observed)} "
              f"({sum(observed) / len(observed):.0%}) — measured, not assumed. Schema "
              f"order is not a guarantee, and on this route thinking finishes before "
              f"the first character is emitted, so this is not evidence the "
              f"model reasoned before deciding.")

    for label, key in (("confidence", "rationale_confidence"),
                       ("closest_other_verdict", "rationale_closest_other_verdict")):
        counts = Counter(r.get(key) for r in scored)
        print(f"  {label}: {dict(counts)}")


def _critic_report(records: list[dict[str, Any]]) -> None:
    """What condition AC's second pass actually did to the first pass's verdicts.

    **Overturn rate split by the first pass's stated confidence is the number this
    print-out exists for.** A critic that overturns at a flat rate whatever the first
    pass said, and whatever the first pass had got right, is not criticising — it is
    applying a constant. That is the specific failure this arm could have and no
    aggregate accuracy figure would reveal.

    **Gold is used here and only here.** This runs after every call is made and every
    prediction is written; nothing it computes is ever shown to the model. The critic's
    own prompt never contained a gold label — see ``src.critic``'s projection.

    Counts only, and every value printed is a label, a boolean or a count, so unlike the
    audit-record report there is nothing here that could not also be committed.
    """
    scored = [r for r in records if r.get("critic_prior_verdict")]
    if not scored:
        print("\ncritic decisions : NONE — no row carries a first-pass verdict. Check "
              "the pairing before reading anything else.")
        return
    n = len(scored)
    print(f"\n{'=' * 74}")
    print(f"CRITIC (condition {' / '.join(sorted(CRITIC_CONDITIONS))}) — {n} row(s) reviewed, "
          f"{len(records) - n} without a first-pass verdict")
    print("=" * 74)
    print("  ⛔ The critic READ the first pass's argument before deciding, so this is "
          "NOT\n     an independent second opinion. Two agreeing passes are one line of "
          "reasoning\n     seen twice.")

    overturned = [r for r in scored if r.get("critic_overturned")]
    print(f"  overturned : {len(overturned)}/{n} ({len(overturned) / n:.1%})")

    # Reported as its own line, never folded into the overturn rate: the boolean and
    # the label are two channels, and a run where they disagree is a run whose booleans
    # should not be believed. The label is always the answer.
    inconsistent = sum(1 for r in scored if r.get("critic_self_consistent") is False)
    unobserved = sum(1 for r in scored if r.get("critic_said_prior_correct") is None)
    print(f"  boolean disagrees with the label it emitted: {inconsistent}/{n}")
    print(f"  `prior_verdict_correct` not emitted at all : {unobserved}/{n}   "
          f"(required is ['verdict'] alone, so this is a measurement)")

    print("  overturn rate by the FIRST PASS's stated confidence:")
    for level in ("high", "medium", "low", None):
        bucket = [r for r in scored if r.get("critic_prior_confidence") == level]
        if bucket:
            flips = sum(1 for r in bucket if r.get("critic_overturned"))
            print(f"      {str(level):<8} {flips:>4}/{len(bucket):<4} "
                  f"({flips / len(bucket):>5.1%})")

    # A binary-only row (CAP, gold_3class None) has no three-class gold, so it is left out of
    # the three-class splits below, and the count says so. analysis.critic_vs_first_pass grades it on two.
    graded = [r for r in scored if r.get("gold_3class") is not None]
    if len(graded) != n:
        print(f"  ({n - len(graded)} row(s) carry only a two-class gold (CAP) and are left out of the "
              f"three-class splits below; analysis.critic_vs_first_pass grades both versions)")
    print("  overturn rate by whether the first pass was RIGHT (gold, ours, never sent):")
    for label, want in (("first pass right", True), ("first pass wrong", False)):
        bucket = [r for r in graded
                  if (r["critic_prior_verdict"] == r.get("gold_3class")) is want]
        if bucket:
            flips = sum(1 for r in bucket if r.get("critic_overturned"))
            print(f"      {label:<18} {flips:>4}/{len(bucket):<4} "
                  f"({flips / len(bucket):>5.1%})")

    # The 2x2 the whole arm exists to produce. Printed here as a first look; the paired
    # significance test lives in `analysis/critic_vs_first_pass.py`, because a CI on a
    # run-to-run delta is not something a run summary should be inventing.
    cells = Counter()
    for row in graded:
        gold = row.get("gold_3class")
        cells[(row["critic_prior_verdict"] == gold, row.get("pred_3class") == gold)] += 1
    print("  2x2 against the first pass (first-pass right? -> critic right?):")
    for (was, now), name in (((True, True), "agreed and right"),
                             ((False, False), "still wrong"),
                             ((False, True), "FIXED"),
                             ((True, False), "BROKE")):
        print(f"      {name:<18} {cells[(was, now)]:>4}")
    net = cells[(False, True)] - cells[(True, False)]
    print(f"      net change         {net:>+4} item(s) correct out of {len(graded)}")

    loops = Counter(r.get("critic_n_tool_use_blocks") for r in scored)
    print(f"  tool_use blocks per turn (loop signal): {dict(sorted(loops.items(), key=lambda kv: (kv[0] is None, kv[0])))}")


def _pilot_report(records: list[dict[str, Any]], manifest: RunManifest,
                  binary_gold: dict[str, int] | None = None) -> None:
    """Answer the pilot's four questions and record them in the manifest.

    ``binary_gold`` maps a binary-only item (CAP) to its ``gold_binary``. Such rows
    have no three-class gold, so gate 4 shows them on their own as gold supported / unsupported
    against the three verdicts, and says so, instead of dropping them from the 3x3 matrix
    without a word. Empty on every run without binary-only items, whose output is unchanged."""
    binary_gold = binary_gold or {}
    print("\n" + "=" * 74)
    print("THE FOUR THINGS THE PILOT MUST RESOLVE")
    print("=" * 74)

    n = len(records)
    # Calls that never produced a model response — upstream provider errors, not
    # detector behaviour. They must not be read as truncation or as a schema failure.
    api_errors = [r for r in records if r.get("upstream_error")]
    n_model = n - len(api_errors)

    # --- 1. can reasoning actually be disabled? ---------------------------------
    # Only meaningful when the run asked for it to be off. A `reasoning_high` run
    # returns reasoning by design; scoring that as "reasoning cannot be disabled" would
    # condemn the Direct condition on evidence from a different condition entirely.
    requested_off = manifest.sub_condition == "direct"
    # A thinking block with empty text (Anthropic's display:"omitted") is still
    # thinking — presence is the signal there, chars on OpenRouter. `.get` because
    # records written before the field existed do not carry it.
    # On the OpenAI route the reasoning is never returned at all, so chars are 0 by
    # construction; billed reasoning tokens are the signal there (and only there, so every
    # other route's gate reads exactly what it always read).
    by_tokens = manifest.provider_api == "openai"
    with_reasoning = [r for r in records
                     if r["reasoning_chars"] > 0 or r.get("thinking_blocks")
                     or (by_tokens and (r.get("reasoning_tokens") or 0) > 0)]
    total_reasoning_tokens = sum(r["reasoning_tokens"] or 0 for r in records)
    print("\n1. CAN REASONING BE DISABLED?")
    print(f"   this run requested reasoning OFF     : {requested_off} "
          f"(sub_condition={manifest.sub_condition!r})")
    print(f"   responses carrying reasoning/thinking: {len(with_reasoning)} / {n}")
    print(f"   reasoning tokens billed              : {total_reasoning_tokens}"
          + ("   (the Anthropic API reports no reasoning-token field — thinking is "
             "folded into output_tokens; presence is measured by thinking blocks)"
             if manifest.provider_api == "anthropic" else ""))
    if not requested_off:
        print("   -> NOT APPLICABLE. This run enabled reasoning deliberately, so its")
        print("      presence says nothing about whether it can be turned off. Gate 1")
        print("      is answered by a `--sub direct` run; this one leaves it untouched.")
    elif not with_reasoning:
        manifest.reasoning_disabled = True
        print("   -> YES. `{\"reasoning\": {\"enabled\": false}}` is honoured; the")
        print("      Direct sub-condition is genuinely direct.")
    else:
        manifest.reasoning_disabled = False
        print("   -> NO. The Direct sub-condition is implicitly chain-of-thought.")
        print("      Fall back to {\"reasoning\": {\"effort\": \"low\"}} and rename")
        print("      the condition to `low_effort` in EVERY table. Do not report a CoT")
        print("      run as a direct run.")

    # --- 2. is max_tokens enough? -----------------------------------------------
    # Truncation is `finish_reason == 'length'`. An empty response caused by an
    # upstream error is not truncation, and conflating the two reports a healthy budget
    # as exhausted.
    # Both routes' ceiling markers: OpenRouter's "length", Anthropic's "max_tokens" —
    # the same pair parse._TRUNCATION_FINISH_REASONS accepts.
    truncated = [r for r in records if r["finish_reason"] in ("length", "max_tokens")]
    no_call_empty = [r for r in records
                     if not r["has_tool_call"] and r["content_chars"] == 0
                     and not r.get("upstream_error")]
    # The dedicated counter: truncations that survived their retries and became
    # missing data. Distinct from `truncated` above, which counts the finish_reason on
    # whatever was finally stored — a response can be truncated *after* emitting a
    # usable tool call, and that is a marginal budget rather than a lost item.
    lost_to_truncation = [r for r in records if r.get("failure_kind") == TRUNCATED]
    manifest.max_tokens_sufficient = not truncated and not no_call_empty
    print(f"\n2. IS max_tokens={manifest.max_tokens} ENOUGH?")
    print(f"   ⚠️  HIGHEST-RISK GATE on a thinking model: the thought block is emitted")
    print(f"      BEFORE the tool call and shares this one budget, so an overrun")
    print(f"      returns no tool call at all. forced tool_choice cannot rescue it.")
    print(f"   items LOST to truncation (missing data, never a label): "
          f"{len(lost_to_truncation)} / {n}")
    if api_errors:
        print(f"   ({len(api_errors)} upstream API error(s) excluded — they produced no"
              f" model output at all)")
    budgets = [(r["completion_tokens"] or 0) + (r["reasoning_tokens"] or 0)
               for r in records if r["completion_tokens"]]
    if budgets:
        worst = max(budgets)
        print(f"   completion+reasoning (the SHARED budget):"
              f" min={min(budgets)} mean={sum(budgets)/len(budgets):.0f} max={worst}")
        print(f"   headroom at {manifest.max_tokens}"
              f"                 : {manifest.max_tokens / worst:.1f}x the worst item")
    print(f"   finish_reason == 'length'            : {len(truncated)} / {n_model}")
    print(f"   empty content AND no tool call       : {len(no_call_empty)} / {n_model}")
    completions = [r["completion_tokens"] for r in records if r["completion_tokens"]]
    if completions:
        print(f"   completion tokens: min={min(completions)} "
              f"mean={sum(completions)/len(completions):.1f} max={max(completions)}")
    print(f"   -> {'YES' if manifest.max_tokens_sufficient else 'NO — raise it'}")

    # --- 3. does forced tool_choice bind? ---------------------------------------
    # Scored over responses the model actually produced. An upstream error is an
    # infrastructure failure, not the schema failing to bind — but it is still counted
    # separately, because it lands in the parse-failure rate a stratum is voided on.
    bound = [r for r in records if r["has_tool_call"]]
    # Condition UN's enum has a fourth value, so a declared `unsure` is inside
    # the enum this run sent even though it is outside `GOLD_3CLASS`. Counting it as
    # outside would make gate 3 report a schema that did not bind on a run where it bound
    # on every item. `unsure_declared` is empty on every other condition, so `in_enum` is
    # exactly the list it has always been there.
    unsure_declared = [r for r in records if r["pred_3class"] == UNSURE]
    in_enum = [r for r in records
               if r["pred_3class"] in GOLD_3CLASS or r["pred_3class"] == UNSURE]
    failures = [r for r in records if r["pred_3class"] == PARSE_FAILURE]
    model_failures = [r for r in failures if not r.get("upstream_error")]
    manifest.tool_choice_bound = len(bound) == n_model and not model_failures
    print("\n3. DOES FORCED tool_choice BIND?")
    print(f"   responses with a tool_calls entry    : {len(bound)} / {n_model}"
          f"   (of those the model returned)")
    print(f"   verdict inside the enum              : {len(in_enum)} / {n_model}")
    if unsure_declared:
        print(f"   ...of which DECLARED unsure          : {len(unsure_declared)}   "
              f"(condition {UNSURE_CONDITION}'s fourth enum value — the tool "
              f"BOUND; neither a scored verdict nor a failure)")
    print(f"   parse failures, model-caused         : {len(model_failures)} / {n_model}")
    print(f"   parse failures, upstream API errors  : {len(api_errors)} / {n}")
    # Reported side by side and never added together. They call for opposite fixes:
    # a truncation says raise the ceiling, a schema failure says the detector did not
    # comply with a forced tool call. One number would answer neither question.
    print(f"   ...of which TRUNCATION (budget)      : "
          f"{sum(1 for r in records if r.get('failure_kind') == TRUNCATED)}")
    print(f"   ...of which SCHEMA (detector)        : "
          f"{sum(1 for r in records if r.get('failure_kind') == SCHEMA_FAILURE)}")
    n_refused = sum(1 for r in records if r.get("failure_kind") == REFUSAL)
    if n_refused:
        print(f"   ...of which REFUSAL (safety)         : {n_refused}   "
              + ("(the model refused; neither budget nor schema)"
                 if manifest.provider_api == "openai" else
                 "(Anthropic classifiers declined; neither budget nor schema)"))
    # A stratum is void when the rate *exceeds* 5% — strictly greater, matching
    # `score.PARSE_FAILURE_VOID_THRESHOLD`. Exactly 5.0% sits on the line and does not
    # void; it is still worth flagging, but it must not be labelled as voided.
    rate = len(failures) / n
    if rate > PARSE_FAILURE_VOID_THRESHOLD:
        note = f"EXCEEDS {PARSE_FAILURE_VOID_THRESHOLD:.0%} — VOIDS THIS STRATUM"
    elif rate == PARSE_FAILURE_VOID_THRESHOLD:
        note = f"exactly at the {PARSE_FAILURE_VOID_THRESHOLD:.0%} line — not voided, but investigate"
    else:
        note = ""
    print(f"   TOTAL parse-failure rate             : {len(failures)} / {n} "
          f"({rate:.1%})   {note}")
    print(f"   parse status: {dict(Counter(r['parse_status'] for r in records))}")
    if failures:
        print("   -> parse failures on the pilot will be materially worse at full scale.")
        for record in failures[:5]:
            print(f"      {record['item_id']}: {record['parse_detail'][:110]}")
    else:
        print("   -> YES, on every item.")

    # --- 4. does the model over-call not_mentioned? ------------------------------
    print("\n4. DOES THE MODEL OVER-CALL not_mentioned?")
    print("   (this detector is a deliberately trained abstainer — a high abstention")
    print("    rate on ClimateCheck's 46.7%-NEI test set would look like skill and")
    print("    would contaminate the domain-transfer contrast)")
    over_any = False
    confusion_out: dict[str, dict[str, int]] = {}
    # Empty on every condition but UN, so everything below is byte-for-byte
    # what it always printed there.
    unsure_out: dict[str, dict[str, Any]] = {}
    for benchmark in sorted({r["benchmark"] for r in records}):
        group = [r for r in records if r["benchmark"] == benchmark]
        binary_only = [r for r in group if r["item_id"] in binary_gold]
        if binary_only:
            # Two-class gold only: never in the 3x3 matrix, never read as a third label.
            scored_b = [r for r in binary_only if r["pred_3class"] in GOLD_3CLASS]
            print(f"\n   --- {benchmark} (n={len(binary_only)}, scored={len(scored_b)}) — "
                  f"BINARY-ONLY gold (supported / unsupported), not in any 3x3 matrix ---")
            pairs = Counter(("supported" if binary_gold[r["item_id"]] == 0 else "unsupported",
                             r["pred_3class"]) for r in scored_b)
            print("   gold \\ pred    " + "".join(f"{p:>16s}" for p in GOLD_3CLASS))
            for gold in ("supported", "unsupported"):
                print(f"   {gold:<15s}" + "".join(f"{pairs[(gold, p)]:>16d}" for p in GOLD_3CLASS))
            if scored_b:
                gold_u = sum(1 for r in binary_only if binary_gold[r["item_id"]] == 1) / len(binary_only)
                pred_u = sum(1 for r in scored_b if r["pred_3class"] != "supported") / len(scored_b)
                print(f"   gold unsupported share         : {gold_u:.1%}")
                print(f"   predicted unsupported share    : {pred_u:.1%}")
            group = [r for r in group if r["item_id"] not in binary_gold]
            if not group:
                continue
        scored = [r for r in group if r["pred_3class"] in GOLD_3CLASS]
        n_unsure_here = sum(1 for r in group if r["pred_3class"] == UNSURE)
        print(f"\n   --- {benchmark} (n={len(group)}, scored={len(scored)}) ---")
        matrix = Counter((r["gold_3class"], r["pred_3class"]) for r in scored)
        header = "   gold \\ pred    " + "".join(f"{p:>16s}" for p in GOLD_3CLASS)
        print(header)
        for gold in GOLD_3CLASS:
            cells = "".join(f"{matrix[(gold, p)]:>16d}" for p in GOLD_3CLASS)
            print(f"   {gold:<15s}{cells}")
            confusion_out.setdefault(benchmark, {})
            for p in GOLD_3CLASS:
                confusion_out[benchmark][f"{gold}->{p}"] = matrix[(gold, p)]

        # Condition UN: the four-way predicted distribution, printed before the ratio below,
        # because the ratio is the number that stops being comparable and the raw rates
        # are the ones that do not. Skipped entirely when no item declared `unsure`, so
        # every existing condition's gate 4 output is unchanged.
        #
        # Two denominators, said out loud, because mixing them is exactly how a ratio
        # moves with no behaviour changing (as it did on the trimmed arm):
        #   * the abstention rate is over every row — it is a property of what was
        #     asked, not of what happened to parse;
        #   * the over-call ratio below is over scored rows — the denominator the check has
        #     always used, and the one that shrinks here.
        if n_unsure_here:
            four_way = Counter(r["pred_3class"] for r in group
                               if r["pred_3class"] in GOLD_3CLASS
                               or r["pred_3class"] == UNSURE)
            n_four = sum(four_way.values())
            print(f"   FOUR-WAY predicted distribution (condition {UNSURE_CONDITION}, "
                  f"n={n_four} of {len(group)}):")
            for label in (*GOLD_3CLASS, UNSURE):
                share = f"{four_way[label] / n_four:6.1%}" if n_four else "     —"
                print(f"     {label:<16s} {four_way[label]:>5d}  {share}")
            print(f"   DECLARED unsure                : {n_unsure_here} / {len(group)} "
                  f"({n_unsure_here / len(group):.1%})   ⛔ excluded from every metric; "
                  f"never a label, never a parse failure")
            unsure_out[benchmark] = {
                "n": len(group),
                "n_unsure": n_unsure_here,
                "unsure_rate": n_unsure_here / len(group) if group else 0.0,
                "predicted_counts_4way": {k: int(four_way[k])
                                          for k in (*GOLD_3CLASS, UNSURE)},
            }
            print(f"   ⚠️  the ratio below is over the {len(scored)} SCORED items, so it "
                  f"is NOT comparable to condition A's — the denominator moved. Compare "
                  f"the raw predicted rates, and read the migration matrix.")

        gold_rate = Counter(r["gold_3class"] for r in group)
        pred_rate = Counter(r["pred_3class"] for r in scored)
        if scored:
            g = gold_rate["not_mentioned"] / len(group)
            p = pred_rate["not_mentioned"] / len(scored)
            print(f"   base rate not_mentioned (gold) : {g:.1%}")
            print(f"   predicted rate not_mentioned   : {p:.1%}")
            if g > 0:
                ratio = p / g
                print(f"   ratio                          : {ratio:.2f}x")
                if ratio > 1.25:
                    over_any = True
                    print("   -> OVER-CALLS on this benchmark.")
                elif ratio < 0.8:
                    print("   -> under-calls on this benchmark.")
                else:
                    print("   -> roughly calibrated on this benchmark.")
    manifest.over_calls_not_mentioned = over_any
    manifest.pilot_confusion_3x3 = confusion_out
    # `{}` on every condition but UN, so no existing manifest field changes.
    manifest.pilot_unsure_by_benchmark = unsure_out
    print(f"\n   VERDICT: {'over-calls on at least one benchmark' if over_any else 'no over-calling detected'}")
    if over_any:
        print("   Say this BEFORE the headline table, not in a footnote after it.")

    print("\n" + "=" * 74)
    print("GATE SUMMARY")
    print("=" * 74)
    for label, value in (
        ("1. reasoning disabled", manifest.reasoning_disabled),
        ("2. max_tokens sufficient", manifest.max_tokens_sufficient),
        ("3. tool_choice bound", manifest.tool_choice_bound),
        ("4. over-calls not_mentioned", manifest.over_calls_not_mentioned),
    ):
        print(f"   {label:32s} {value}")
    if manifest.sub_condition_name() != manifest.sub_condition:
        print(f"\n   ⚠️  sub-condition must be reported as "
              f"'{manifest.sub_condition_name()}', not '{manifest.sub_condition}'.")


def _client_for(spec: ModelSpec, *, cache_dir: Path,
                daily_budget: int | None,
                stop_at_utilization: float | None = 0.95,
                account_label: str = "",
                spend_guard: Any = None) -> OpenRouterClient:
    """Construct the transport the spec names. ``--model`` stays the whole mechanism.

    The Anthropic and OpenAI clients subclass the OpenRouter one, so the return type is
    honest: the cache, eviction, stats and derived timeouts are the same object either way.

    ``spend_guard`` (``src.api_limits.SpendGuard``) is the run's dollar cap on the direct API
    routes, the same object for the sequential client and every worker, so the cap counts what
    all of them spend. It is handed only to the two API clients, and only when given: ``None``
    leaves the client's own default (no cap), which only offline tests rely on. ``daily_budget``
    is dropped there too: neither API has a daily request cap.
    """
    if spec.provider_api in DIRECT_API_ROUTES:
        guard_kwargs: dict[str, Any] = ({"spend_guard": spend_guard}
                                        if spend_guard is not None else {})
        if spec.provider_api == "openai":
            from src.client_openai import OpenAIClient

            return OpenAIClient(cache_dir=cache_dir, daily_budget=None, spec=spec,
                                **guard_kwargs)
        from src.client_anthropic import AnthropicClient

        return AnthropicClient(cache_dir=cache_dir, daily_budget=None, spec=spec,
                               **guard_kwargs)
    if spec.provider_api == "claude_cli":
        from src.client_claude_cli import ClaudeCLIClient

        return ClaudeCLIClient(cache_dir=cache_dir, daily_budget=daily_budget,
                               spec=spec, stop_at_utilization=stop_at_utilization,
                               account_label=account_label)
    # A paid OpenRouter model carries no call budget. --daily-budget
    # guards the free models' 1,000-a-day cap, which a paid model is not under; its guard
    # is the dollar cap. Dropped here so the sequential client and every worker agree —
    # split across 20 workers it gave 47 calls each and would have stopped a full-arm run.
    if spec.is_paid:
        daily_budget = None
    return OpenRouterClient(cache_dir=cache_dir, daily_budget=daily_budget, spec=spec)


def _worker_clients(spec: ModelSpec, *, cache_dir: Path, daily_budget: int | None,
                    workers: int, min_interval_s: float,
                    stop_at_utilization: float | None = 0.95,
                    account_label: str = "",
                    spend_guard: Any = None) -> list[OpenRouterClient]:
    """One client per worker thread, for ``--workers N`` > 1, built by `_client_for` so
    each is exactly the transport a sequential run would use.

    No client state is shared between threads — each has its own pacing clock, retry
    counters, consecutive-429 counter, stats and (on the Claude route) usage buckets — so
    no client needed locking. They share only the cache directory, where every item is
    its own file.

    OpenRouter's account-level limits are divided rather than multiplied:
    - on a free model, each client paces at ``min_interval_s * workers``, so together
      they start at most one request per ``min_interval_s`` — the same <=20 req/min a
      sequential run keeps;
    - each client gets ``daily_budget // workers``, so together they cannot exceed the
      run's budget. (A run may therefore stop up to ``workers - 1`` calls early.)

    A paid OpenRouter model (mimo-v2-6-pro) keeps each worker's own spacing, undivided:
    20 req/min is OpenRouter's limit on ``:free`` models only, and dividing it would cap
    MiMo's 20 workers at ~19 req/min when its calls average ~28 s. And it carries no call
    budget at all — `_client_for` drops it, for the sequential client too.

    The Claude subscription route has neither a request-rate limit nor a daily request
    cap — its limit is one rolling usage window, which no split of pacing can protect.
    So there each worker keeps the client's own spacing between its calls, undivided,
    and gets no daily budget. Dividing the 1 s spacing by 5 would cap 5 workers at
    ~4x on a route whose calls average ~3.9 s.

    The direct API routes (anthropic, openai) likewise: no daily budget and undivided
    pacing. Their limits are per-minute and account-wide, which no split of one worker's
    spacing can model; a 429 instead closes the provider's shared rate gate, so every worker
    waits the time the API names (``src.api_limits.RateGate``). Every worker gets the same
    ``spend_guard``, so the run's dollar cap counts what all of them spend.
    """
    per_worker_budget = None if daily_budget is None else max(1, daily_budget // workers)
    if spec.provider_api == "claude_cli" or spec.provider_api in DIRECT_API_ROUTES:
        per_worker_budget = None
    divides_the_rate = spec.provider_api == "openrouter" and spec.is_free
    clients = []
    for _ in range(workers):
        worker = _client_for(spec, cache_dir=cache_dir, daily_budget=per_worker_budget,
                             stop_at_utilization=stop_at_utilization,
                             account_label=account_label, spend_guard=spend_guard)
        worker.min_interval_s = min_interval_s * workers if divides_the_rate \
            else min_interval_s
        clients.append(worker)
    return clients


def _merge_worker_stats(into: OpenRouterClient,
                        worker_clients: list[OpenRouterClient]) -> None:
    """Fold every worker's counters into the run's client, so the bookkeeping below the
    loop — manifest counters, T9, the provider-constancy check and, on the Claude route,
    ``cli_usage`` — reads one total.

    On the direct API routes the tokens and dollars live in each client's ledger
    (``api_usage_report``), folded by ``merge_api_usage_from``. Never under the CLI's names
    (``usage_report`` / ``merge_usage_from``): those land in the manifest's ``cli_usage``, whose
    fields mean subscription usage, not billed dollars."""
    for fld in dataclasses.fields(into.stats):
        total = getattr(into.stats, fld.name)
        for worker in worker_clients:
            value = getattr(worker.stats, fld.name)
            total = total | value if isinstance(total, set) else total + value
        setattr(into.stats, fld.name, total)
    if hasattr(into, "merge_usage_from"):
        into.merge_usage_from(worker_clients)
    if hasattr(into, "merge_api_usage_from"):
        into.merge_api_usage_from(worker_clients)


def _call_kwargs_for(sub: SubCondition) -> dict[str, Any]:
    """The route-specific request config an arm carries, as ``client.call`` kwargs.

    Empty for every OpenRouter arm — so the historical call sites are byte-identical —
    and the Anthropic payloads (`thinking`, `output_config`, `stream`) only when the
    arm defines them, in which case the dispatched client is the Anthropic one and
    accepts them.
    """
    # This lives on `SubCondition` so RefChecker's `score_item` can thread the same
    # config in: `refchecker.py` cannot import `run.py`, and when this lived here every
    # RefChecker call on the Claude Code CLI route silently omitted `--effort`.
    return sub.call_kwargs()


# ── the document cache ────────────────────────────────────────────────────────────
#: Placeholders that may stand before ``{evidence}`` in a user template for the document to be cached:
#: each is the same for every statement about one document (condition BR's evidence brief is written
#: from the document alone).
_PER_DOCUMENT_FIELDS: Final[frozenset[str]] = frozenset({"source_brief"})


def opens_with_document(user_template: str) -> bool:
    """Is everything before ``{evidence}`` in ``user_template`` the same for every statement about one
    document? Then the turn up to the document's end is a prefix those statements share, which a prompt
    cache can keep and serve back. False when the template has no ``{evidence}`` at all."""
    import re

    head, found, _ = user_template.partition("{evidence}")
    return bool(found) and set(re.findall(r"\{(\w+)\}", head)) <= _PER_DOCUMENT_FIELDS


def document_prefix(messages: list[dict[str, Any]] | None, evidence: str | None) -> str | None:
    """The user turn's start through its document and the blank line after it, or None."""
    turns = [m.get("content") for m in messages or [] if m.get("role") != "system"]
    if len(turns) != 1 or not isinstance(turns[0], str) or not evidence:
        return None
    text, start = turns[0], turns[0].find(evidence)
    if start < 0:
        return None
    cut = start + len(evidence)
    while cut < len(text) and text[cut] == "\n":
        cut += 1
    return text[:cut] if cut < len(text) else None


def document_groups(prepared: list[dict[str, Any]]) -> list[list[int]]:
    """Item positions grouped by the document their turn opens with (``cache_prefix``); an item
    without one is its own group. Largest group first, so the longest chain of calls does not start
    last; ties, and the members of a group, in item order."""
    groups: dict[Any, list[int]] = {}
    for i, prep in enumerate(prepared):
        key = prep.get("cache_prefix")
        groups.setdefault(("#", i) if key is None else key, []).append(i)
    return sorted(groups.values(), key=lambda g: (-len(g), g[0]))


def submit_by_document(executor: ThreadPoolExecutor, prepared: list[dict[str, Any]],
                       fetch: Callable[[dict[str, Any]], Any]) -> list[Future]:
    """One task per document group, its statements fetched one after another on one worker: the
    first call puts the document in the prompt cache and the others read it back. Different groups run
    side by side. Returns one future per item, in item order, settled with what ``fetch`` returned or
    raised, exactly as submitting each item would, so the run loop that waits on them is unchanged; a
    cancelled future (a stop) is skipped without a call."""
    futures: list[Future] = [Future() for _ in prepared]

    def run_group(members: list[int]) -> None:
        for i in members:
            slot = futures[i]
            if not slot.set_running_or_notify_cancel():
                continue
            try:
                slot.set_result(fetch(prepared[i]))
            except BaseException as exc:  # noqa: BLE001 — handed to the run loop as a plain future would
                slot.set_exception(exc)

    for members in document_groups(prepared):
        executor.submit(run_group, members)
    return futures


def _call_with_truncation_retry(
    client: OpenRouterClient,
    *,
    item_id: str,
    messages: list[dict[str, str]],
    condition: str,
    sub_condition: str,
    prompt_sha256: str,
    sub: SubCondition,
    tool: dict[str, Any] | None = None,
    verdict_values: tuple[str, ...] | None = None,
    cache_prefix: str | None = None,
) -> tuple[Any, Any, int]:
    """Call one item, re-calling while the response is truncated.

    ``cache_prefix`` is handed to the client unchanged: the turn's start through its document.

    Returns ``(CallResult, ParseResult, n_truncations)``.

    A truncation is missing data, never a label. A truncated
    response is a successful HTTP exchange whose content is unusable, so the client's
    transport-level retry never sees it. It has to be retried here, where the parse
    happens.

    **The truncated response is evicted from the cache before re-calling.** Without
    that, the client serves the cached truncation straight back and the "retry" is a
    no-op that burns nothing and fixes nothing — the failure freezes permanently, the
    same bug a cached upstream error would cause.

    A **refusal** is deliberately not retried here: it is not truncation, decoding is
    sampled on the route that produces it, and re-rolling a safety classifier until it
    yields would be sampling for a verdict the request was declined for.

    **A declared ``unsure`` is not retried either, and for a stronger reason.**
    It is not missing data at all: the tool bound, the value was inside the enum that
    condition sent, and the model answered the question it was asked. Re-calling until it
    committed would be sampling for a verdict it had explicitly declined to give — which
    is precisely the measurement the condition exists to make.
    """
    truncations = 0
    # Passed only when a non-default tool is in play, so every pre-existing call site
    # is byte-identical. Every client takes `tool` (on the direct API clients,
    # Anthropic sends it as the forced tool, or as `output_config.format` on a structured-
    # output model; OpenAI as the forced function), so conditions AR, AC and UN run on every
    # route.
    tool_kwargs: dict[str, Any] = {"tool": tool} if tool is not None else {}
    # The cache key carries the tool name only when it is not the default, so eviction
    # has to be told the same thing or a truncation retry would delete nothing.
    # The tool object, not its name. `client.evict` derives the key through
    # the same `_tool_key_parts` the matching `call` used, so the Claude Code CLI route —
    # whose key carries the schema's shape and its own `tool_choice` mechanism — is
    # addressed correctly. Passing a bare name there computed an address that had never
    # been written, so every eviction deleted nothing and reported success.
    evict_kwargs: dict[str, Any] = {"tool": tool} if tool is not None else {}
    while True:
        result = client.call(
            item_id=item_id,
            messages=messages,
            prompt_condition=condition,
            sub_condition=sub_condition,
            prompt_sha256=prompt_sha256,
            max_tokens=sub.max_tokens,
            reasoning=sub.reasoning,
            omit_reasoning=sub.reasoning is None,
            system_prefix=sub.system_prefix,
            extra_body=sub.extra_body or None,
            tool_choice=sub.tool_choice,
            cache_prefix=cache_prefix,
            **tool_kwargs,
            **_call_kwargs_for(sub),
        )
        parsed = parse_response(
            result.body, allow_content_regex=bool(sub.allow_content_regex),
            # `submit_verdict` on every HTTP route; `StructuredOutput` on the
            # Claude Code CLI route, which names its --json-schema tool that.
            # Same three-label enum either way.
            #
            # `unwrap_key` is None unless condition AR's nested tool is in play, so every
            # other arm parses byte-for-byte as before. When it is in play the verdict
            # sits one level down — see RATIONALE_TOOL for why the nesting exists and
            # why flattening it back would silently triple the input cost.
            # `verdict_values` is None on every arm but condition UN, and
            # `schema_for_tool` then returns exactly what it always did — the shared
            # `SUBMIT_VERDICT` singleton by identity on the standard route. On UN it carries
            # the fourth value, so an `unsure` parses as a successful tool call rather
            # than as "outside the enum".
            #
            # The enum is passed rather than inferred from the tool name, because the
            # Claude Code CLI route renames every tool to `StructuredOutput` — a
            # name-keyed lookup would hand that route the three-value schema for a
            # four-value tool and read every abstention as a schema failure.
            schema=schema_for_tool(
                _response_tool_name(client.spec, tool),
                unwrap_key=unwrap_key_for(tool),
                values=verdict_values,
            ),
        )
        if not parsed.is_truncation or truncations >= _MAX_TRUNCATION_RETRIES:
            return result, parsed, truncations
        truncations += 1
        logger.warning(
            "%s truncated at max_tokens=%d (attempt %d/%d) — evicting the cached "
            "response and re-calling; this is missing data, not a verdict",
            item_id, sub.max_tokens, truncations, _MAX_TRUNCATION_RETRIES,
        )
        client.evict(
            item_id=item_id, prompt_condition=condition, sub_condition=sub_condition,
            prompt_sha256=prompt_sha256, system_prefix=sub.system_prefix,
            tool_choice=sub.tool_choice, **evict_kwargs,
        )


def _refchecker_record(
    item: dict[str, Any], outcome: Any, condition: str, sub_condition: str,
    model_key: str,
) -> dict[str, Any]:
    """One prediction row from a completed call tree.

    **Counts only — no triplet text.** A triplet extracted from a TRIVIA+ sentence is
    a derivative of a CC BY-NC-ND work, so the text goes to the gitignored
    `claims_*.jsonl` sidecar and the committed row keeps `n_triplets`, the per-label
    tallies and `n_triplets_failed`.

    Token counts and `reasoning_chars` are summed **across the whole tree**, so they are
    per item rather than per call — which is why the manifest also records
    `calls_per_item` (see T9).
    """
    providers = sorted({c.provider for c in outcome.calls if c.provider})
    return {
        "item_id": item["item_id"], "benchmark": item["benchmark"],
        "cluster_id": item["cluster_id"], "gold_3class": item["gold_3class"],
        "pred_3class": outcome.pred_3class, "parse_status": outcome.parse_status,
        "parse_detail": outcome.parse_detail, "failure_kind": outcome.failure_kind,
        "truncated": any(c.truncated for c in outcome.calls),
        "prompt_condition": condition, "sub_condition": sub_condition,
        "model": model_key,
        # A tree that somehow spanned two providers violates provider constancy; recording both
        # keeps `assert_provider_constant` able to see it rather than hiding one.
        "provider": providers[0] if len(providers) == 1 else (",".join(providers) or None),
        "upstream_error": None, "client_error": None,
        "finish_reason": outcome.calls[-1].finish_reason if outcome.calls else None,
        "has_tool_call": outcome.ok, "content_chars": 0,
        "reasoning_chars": sum(len(c.reasoning) for c in outcome.calls),
        # Summed across the tree, not hard-coded 0. On the Claude Code CLI route
        # this is the only thinking signal that exists — `reasoning_chars` is 0 on every
        # item by construction — so a hard-coded 0 reads as "the model did not
        # think", which is the confident null the thinking probe exists to prevent. 0 on every
        # OpenRouter body, so no existing row changes.
        "thinking_blocks": sum(c.thinking_blocks for c in outcome.calls),
        "reasoning_tokens": sum(c.reasoning_tokens or 0 for c in outcome.calls) or None,
        "completion_tokens": sum(c.completion_tokens or 0 for c in outcome.calls) or None,
        "prompt_tokens": sum(c.prompt_tokens or 0 for c in outcome.calls) or None,
        "from_cache": all(c.from_cache for c in outcome.calls),
        "n_calls": outcome.n_calls, "n_triplets": outcome.n_triplets,
        "n_triplets_failed": outcome.n_triplets_failed,
        "triplet_label_counts": outcome.label_counts,
        "pred_major": outcome.pred_major, "soft": outcome.soft,
        "recovered_by_contradiction": outcome.recovered_by_contradiction,
        "n_extraction_retries": outcome.n_extraction_retries,
        "rescued_by_extraction_retry": outcome.rescued_by_extraction_retry,
        "n_truncation_retries": outcome.n_truncation_retries,
    }


def _refchecker_client_error_record(
    item: dict[str, Any], exc: Exception | None, condition: str, sub_condition: str,
    model_key: str,
) -> dict[str, Any]:
    """An item that exhausted its retries mid-tree: per item, never fatal."""
    return {
        "item_id": item["item_id"], "benchmark": item["benchmark"],
        "cluster_id": item["cluster_id"], "gold_3class": item["gold_3class"],
        "pred_3class": PARSE_FAILURE, "parse_status": "client_error",
        "parse_detail": str(exc)[:300],
        "failure_kind": ("time_limit" if isinstance(exc, ItemTimeLimitExceeded)
                         else "client_error"),
        "truncated": False, "prompt_condition": condition,
        "sub_condition": sub_condition, "model": model_key, "provider": None,
        "upstream_error": None, "client_error": str(exc)[:300], "finish_reason": None,
        "has_tool_call": False, "content_chars": 0, "reasoning_chars": 0,
        "thinking_blocks": 0, "reasoning_tokens": None, "completion_tokens": None,
        "prompt_tokens": None, "from_cache": False, "n_calls": 0, "n_triplets": 0,
        "n_triplets_failed": 0, "triplet_label_counts": {}, "pred_major": None,
        "soft": {}, "recovered_by_contradiction": False,
    }


def _write_claims(
    path: Path, item: dict[str, Any], outcome: Any, claim_format: str
) -> int:
    """Append one item's extracted claims to the gitignored sidecar. Returns 0 or 1."""
    if not outcome.triplets:
        return 0
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "a", encoding="utf-8") as handle:
        handle.write(json.dumps({
            "item_id": item["item_id"], "benchmark": item["benchmark"],
            "gold_3class": item["gold_3class"], "pred_3class": outcome.pred_3class,
            "claim_format": claim_format,
            "triplets": [list(t) for t in outcome.triplets],
            "labels": outcome.triplet_labels,
        }, ensure_ascii=False, sort_keys=True) + "\n")
    return 1


def _correct_flag(pred: str | None, gold: str | None, gold_binary: int | None = None) -> bool | None:
    """``True`` / ``False`` / ``None`` when the item was never scored.

    A binary-only item (CAP: ``gold`` None) is right when the verdict says
    ``supported`` exactly on a supported answer (``gold_binary`` 0): ``contradicted`` and
    ``not_mentioned`` both say "unsupported". Comparing the verdict with None would make every
    CAP row read as wrong.

    **A bare ``pred == gold`` counts every unscored item wrong**, because gold is
    never ``parse_failure`` and never ``unsure``. On a parse failure that has always been
    a small lie in a sidecar nobody aggregates; on condition ``UN`` it would be a large
    one, because a declared abstention is a deliberate answer and counting it as an error
    is exactly the collapse the condition exists to avoid. ``None`` says "not scored",
    which is the truth in both cases and is distinguishable from both ``True`` and
    ``False`` when the file is read back.
    """
    if pred is None or pred not in GOLD_3CLASS:
        return None
    if gold is None:
        if gold_binary not in (0, 1):
            return None
        return (pred == "supported") == (gold_binary == 0)
    return pred == gold


def _write_refchecker_chains(
    path: Path, item: dict[str, Any], outcome: Any, sub_condition: str
) -> int:
    """Append every reasoning chain in one item's tree. Returns how many were written.

    Each record carries ``stage`` and ``triplet_index``: without them the ~4 chains an
    item produces are indistinguishable, and an extraction chain reads nothing like a
    check chain.
    """
    chains = [c for c in outcome.calls if c.reasoning]
    if not chains:
        return 0
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "a", encoding="utf-8") as handle:
        for call in chains:
            handle.write(json.dumps({
                "item_id": item["item_id"], "benchmark": item["benchmark"],
                "gold_3class": item["gold_3class"],
                "pred_3class": outcome.pred_3class,
                # None when the item was never scored, rather than False.
                "correct": _correct_flag(outcome.pred_3class, item["gold_3class"],
                                         item.get("gold_binary")),
                "sub_condition": sub_condition, "stage": call.stage,
                "triplet_index": call.index, "reasoning": call.reasoning,
                "reasoning_tokens": call.reasoning_tokens,
                "completion_tokens": call.completion_tokens,
                "finish_reason": call.finish_reason,
            }, ensure_ascii=False, sort_keys=True) + "\n")
    return len(chains)


def run(
    *,
    items_path: Path,
    condition: str,
    sub_condition: str,
    limit: int | None,
    pilot: bool,
    cache_dir: Path,
    results_dir: Path,
    daily_budget: int | None,
    skip_quota_check: bool = False,
    reasoning_dir: Path | None = None,
    model: str = DEFAULT_MODEL,
    allow_paid: bool = False,
    detector: str = "direct",
    claim_format: str = "triplet",
    joint: bool = False,
    claim_context: bool = False,
    item_ids_from: Path | None = None,
    benchmark: str | None = None,
    stop_at_utilization: float | None = 0.95,
    first_pass_predictions: Path | None = None,
    first_pass_rationales: Path | None = None,
    briefs: Path | None = None,
    graphs: Path | None = None,
    # Which generator built the graphs, when that is not this run's own model
    # and arm. The store is addressed on the generator, so judging graphs that
    # were extracted at a different effort — or by a different model — needs the two
    # named separately. Both default to None, which means "the judge's own", so every
    # command written before this flag existed addresses exactly the store it always did.
    # Whether the graphs in the store were built under the slim extraction
    # schema. The store is addressed on five components and `--graphs-model` /
    # `--graphs-sub` could only vary two of them; the extraction prompt and the tool
    # schema were always the full ones. A slim store therefore read as entirely
    # missing — correctly, but with no way to say otherwise. This is that way.
    graphs_slim: bool = False,
    graphs_model: str | None = None,
    graphs_sub: str | None = None,
    # Condition MGN's store of trimmed MVKG graphs (`python -m src.mvkg build-store`), one per
    # document. None everywhere else, so every other command is unchanged.
    mvkg_graphs: Path | None = None,
    write_reasoning_sidecar: bool = True,
    workers: int = 1,
    # Written the moment every item's call has been sent (or served from cache), so
    # a driver can start the next half while this one waits on its slowest answers.
    # Never written if the run stops before that. None = no marker (every older call).
    all_sent_marker: Path | None = None,
    # Statements to record as time-limit skips without a call — for one known to
    # get stuck, so it is not tried again. Ids not in the item file
    # are ignored with a note, so one list can serve both halves of a mirror pass.
    skip_items: list[str] | None = None,
    # Statements to set aside without a call and ask once, after every
    # other statement. A miss then is final. Ids not in the
    # item file are ignored with a note; a statement also in `skip_items` is skipped.
    defer_items: list[str] | None = None,
    # RefChecker's check stage sees two reading aids beside the document: the
    # evidence brief from `briefs` and the summary graph from `summary_graphs`. Off by
    # default, so every existing command sends byte-identical requests.
    check_aids: bool = False,
    summary_graphs: Path | None = None,
    # Take the final matched benchmark's text from its self-contained file instead of
    # hydrate, checked against the committed text digests. None = hydrate, as always.
    text_from: Path | None = None,
    # Run a switched configuration's original prompt (A, AR, AC, BR) on the final benchmark or
    # its pilot, where its lenient + list version is the default and the original is otherwise refused.
    # Off everywhere else it changes nothing.
    original_prompt: bool = False,
    # The document cache off (`--no-document-cache`): every call goes out as one plain text turn
    # and is submitted in item order, as runs made before the document cache existed were, for a
    # replicate of such a run with the same settings. Same text and cache keys either way.
    # The cache is on by default, so every other run is unchanged.
    document_cache: bool = True,
    # The run's dollar cap on the paid direct API routes, required there: the
    # most this run may spend, and what earlier halves or legs of the same run already spent
    # against it. Refused on every other route. None / 0.0 everywhere else, which changes nothing.
    max_usd: float | None = None,
    spent_usd: float = 0.0,
) -> int:
    # Also here, not only in `_main`. A programmatic caller bypasses `_main`, and
    # this function's closing summary prints non-ASCII symbols, which raise UnicodeEncodeError
    # on a cp1252 Windows console: a run could land every call and write every artefact and
    # still exit 1 on the last line of output. Idempotent.
    configure_console()
    # On the final benchmark and its pilot every switched configuration runs its
    # lenient + list prompt (final_benchmark.LENIENT_OF): a full run on the wrong prompt is an expensive mistake
    # that raises no error, so the original condition is refused there unless --original-prompt asks for it.
    # RefChecker's own prompts (RC) are not switched and never refused here.
    if original_prompt and condition not in FB.LENIENT_OF:
        print(f"\nABORT: --original-prompt selects the ORIGINAL prompt of a switched configuration "
              f"({', '.join(sorted(FB.LENIENT_OF))}); --condition {condition} is not one of them"
              + (" (it IS a lenient + list prompt)." if condition in set(FB.LENIENT_OF.values()) else "."))
        return 1
    refusal = FB.original_prompt_refusal(condition, items_path)
    if refusal and not original_prompt:
        print(f"\nABORT: {refusal}")
        return 1
    original_note = (f"The ORIGINAL prompt (condition {condition}) on the final benchmark, chosen with "
                     f"--original-prompt; this configuration's default there is {FB.LENIENT_OF[condition]}"
                     if refusal and original_prompt else "")
    spec: ModelSpec = get_model(model)
    try:
        sub: SubCondition = spec.sub(sub_condition)
    except KeyError as exc:
        print(f"ABORT: {exc}")
        return 1
    # Before anything else, and before a single call: the run must cost nothing.
    try:
        assert_free(spec, allow_paid=allow_paid)
    except PaidEndpointRefused as exc:
        print(f"ABORT:\n{exc}")
        return 1
    # ...and a run that may cost money carries a cap: a paid direct-API run never starts
    # without --max-usd. Before anything is read, like the gate above.
    cap_refusal = spend_cap_refusal(spec, max_usd, spent_usd)
    if cap_refusal:
        print(f"ABORT: {cap_refusal}")
        return 1
    # Whether this item file may be run at all, before anything is read. The full
    # benchmark refuses the direct-API and Claude Code CLI models (the paper reports the big pilot), and an older pilot
    # (the original or the mirrored one) runs only when ALLOW_PILOTS names it. The drivers ask the same check
    # with the run number, which this function does not know (GPT-6 Luna's pilot run 1 is refused there).
    set_refusal = FB.run_refusal(spec.key, items_path)
    if set_refusal:
        print(f"ABORT: {set_refusal}")
        return 1
    older_pilot_note = FB.older_pilot_note(items_path)
    if older_pilot_note:
        print(f"note: {older_pilot_note}")
    spend_guard: SpendGuard | None = None
    if spec.provider_api in DIRECT_API_ROUTES and max_usd is not None:
        spend_guard = SpendGuard(max_usd, already_spent_usd=spent_usd or 0.0,
                                 label=f"{spec.key} {condition}/{sub_condition}")
    # The wrapper is a third axis alongside --model and --condition. Built
    # before anything is read so a configuration upstream cannot run fails as a sentence
    # rather than a stack trace part-way through a run.
    rc_config: RefCheckerConfig | None = None
    if detector == "refchecker":
        try:
            rc_config = RefCheckerConfig(claim_format=claim_format, joint=joint,
                                         claim_context=claim_context,
                                         reading_aids=check_aids)
        except RefCheckerConfigError as exc:
            print(f"ABORT: {exc}")
            return 1
        if condition != REFCHECKER_CONDITION:
            print(f"ABORT: --detector refchecker runs prompt condition "
                  f"{REFCHECKER_CONDITION!r}, not {condition!r}. Conditions A and B are "
                  f"wording variants of the same task; RefChecker is a different "
                  f"procedure with its own vendored prompts, so it gets its own "
                  f"condition rather than overloading one of theirs.")
            return 1

    # The reading aids, refused up front — before anything is read or called —
    # on every combination that would run something other than what the command says.
    if check_aids and detector != "refchecker":
        print("ABORT: --check-aids gives RefChecker's CHECK stage two reading aids beside "
              "the document; it has no meaning under --detector "
              f"{detector!r}. Add --detector refchecker --claim-format triplet --joint "
              "--claim-context.")
        return 1
    if summary_graphs is not None and not check_aids:
        print("ABORT: --summary-graphs is read only under --check-aids. Without it the "
              "store would never be opened while the command line said summary graphs. "
              "Add --check-aids, or drop --summary-graphs.")
        return 1
    if detector == "refchecker" and briefs is not None and not check_aids:
        print("ABORT: --briefs was given with --detector refchecker but without "
              "--check-aids, so the store would never be opened and every check would "
              "see the document alone. Add --check-aids (with --summary-graphs), or drop "
              "--briefs.")
        return 1
    if check_aids and (briefs is None or summary_graphs is None):
        missing_flags = " and ".join(flag for flag, value in (
            ("--briefs", briefs), ("--summary-graphs", summary_graphs)) if value is None)
        print(f"ABORT: --check-aids shows the checker the evidence brief AND the summary "
              f"graph, so it needs both stores; missing {missing_flags}. This option only "
              f"READS existing stores — it never generates a brief or a graph.")
        return 1

    # --workers. Refused up front, before anything is read or called, on every path the
    # concurrent loop was not built for.
    if workers < 1:
        print(f"ABORT: --workers must be at least 1, got {workers}.")
        return 1
    if skip_items and rc_config is not None:
        print("ABORT: --skip-item is built for the direct detector only.")
        return 1
    if defer_items and rc_config is not None:
        print("ABORT: --defer-item is built for the direct detector only.")
        return 1
    # --detector refchecker takes --workers: one item is several dependent
    # calls, so a worker takes a whole item (`_score_on_worker`) and only separate items
    # overlap. The same route caps apply.
    route_cap = MAX_WORKERS_BY_ROUTE.get(spec.provider_api)
    if route_cap is not None and spec.max_workers is not None:
        route_cap = spec.max_workers
    if workers > 1 and route_cap is None:
        print(f"ABORT: --workers > 1 is supported on "
              f"{', '.join(sorted(MAX_WORKERS_BY_ROUTE))} only; {spec.key} is served by "
              f"provider_api={spec.provider_api!r}, whose client was not built for "
              f"concurrent use.")
        return 1
    if route_cap is not None and workers > route_cap:
        if spec.max_workers is not None:
            reason = f"That is {spec.key}'s own cap (ModelSpec.max_workers)."
        elif spec.provider_api == "openrouter":
            reason = ("The free endpoint's ~32 worker slots are shared with every other "
                      "user of it, so more parallel calls mostly buy more 'busy' "
                      "retries.")
        elif spec.provider_api in DIRECT_API_ROUTES:
            reason = ("Every worker shares the account's per-minute rate limits on this "
                      "API, and the cap is the direct API routes' own (2026-10-15).")
        else:
            reason = "Every worker draws on the same subscription usage window."
        print(f"ABORT: --workers must be between 1 and {route_cap} for {spec.key}, got "
              f"{workers}. {reason}")
        return 1
    if spec.provider_api == "openrouter" and spec.is_paid and daily_budget is not None:
        print(f"note: --daily-budget {daily_budget} does not apply to {spec.key}, a paid "
              f"model: it guards the free models' 1,000-a-day cap. The dollar cap is the "
              f"guard here.")

    # Condition AR sends a different tool schema, so it is refused under a wrapper
    # rather than allowed to fail obscurely mid-run. So is ARN, AR on the lenient +
    # list prompt — the same arm in every respect but its system prompt. It runs on every route:
    # the direct API clients take the `tool` argument.
    rationale_tool: dict[str, Any] | None = None
    if condition in RATIONALE_CONDITIONS:
        if detector != "direct":
            print(f"ABORT: --condition {condition} is one call per item with "
                  f"an extended tool schema; it has no meaning under "
                  f"--detector {detector!r}, whose stages carry their own prompts and "
                  f"their own tools.")
            return 1
        # Shaped for the transport: nested on the Claude Code CLI (the fix for its
        # agent loop), flat on an HTTP route, where nesting made Nemotron emit the
        # verdict and nothing else on 37/37 items. The direct API routes are HTTP routes
        # and get the flat shape, all nine fields required — under Anthropic's structured
        # output that guarantees the whole audit record, which nested + `["verdict"]` would not.
        rationale_tool = rationale_tool_for(spec)

    # Condition AC sends its own tool schema and needs a completed `AR` run as
    # input, so it is refused under a wrapper for the same reason, plus a second: without
    # a first pass there is nothing to criticise. So is ACN, AC on the lenient +
    # list prompt, over an ARN first pass — the same arm in every respect but its system
    # prompt. Every route runs it (the direct API clients take `tool`).
    critic_tool: dict[str, Any] | None = None
    if condition in CRITIC_CONDITIONS:
        if detector != "direct":
            print(f"ABORT: --condition {condition} is one call per item with an "
                  f"extended tool schema; it has no meaning under --detector "
                  f"{detector!r}, whose stages carry their own prompts and their own "
                  f"tools.")
            return 1
        critic_tool = CRITIC_TOOL

    # Condition UN is one call per item with its own four-value tool: the
    # three verdicts plus `unsure`. It is refused under a wrapper for the same reason AR
    # and AC are — the wrapper's stages carry their own prompts and their own tools, so
    # "the item-level verdict may be `unsure`" has no meaning there. The refusal is before
    # the quota gate and before any call. Every client must send this tool, never the
    # three-value one: the model would answer `unsure`, the parser would read it as outside
    # the enum, and the whole arm would be one long `schema_failure`. The direct API clients
    # take `tool`, so the Anthropic route does not refuse it.
    unsure_tool: dict[str, Any] | None = None
    if condition == UNSURE_CONDITION:
        if detector != "direct":
            print(f"ABORT: --condition {UNSURE_CONDITION} is one call per item with a "
                  f"four-value verdict tool; it has no meaning under --detector "
                  f"{detector!r}, whose stages carry their own prompts and their own "
                  f"tools.")
            return 1
        unsure_tool = UNSURE_TOOL

    # Condition BR is one call per item with the standard verdict tool — the briefs change
    # the prompt, never the output contract — so unlike AR and AC it has no transport
    # requirement and runs on any route. It is refused under a wrapper for the same
    # reason they are, and refused without a store because there is nothing to brief
    # with. Both refusals are before the quota gate and before any call.
    brief_store: BriefStore | None = None
    brief_prompts: dict[str, Any] = {}
    brief_provenance: dict[str, Any] | None = None
    # BRN is BR's judge on the lenient + list prompt; the briefs, their store and their
    # generation are the same for both.
    if condition in BRIEF_CONDITIONS:
        if detector != "direct":
            print(f"ABORT: --condition {condition} is one call per item with two "
                  f"pre-generated briefs in the prompt; it has no meaning under "
                  f"--detector {detector!r}, whose stages carry their own prompts.")
            return 1
        if briefs is None:
            print(f"ABORT: --condition {condition} judges each item alongside two "
                  f"briefs generated in advance, and needs to be told where they are. "
                  f"Pass --briefs results/briefs/briefs_<items>_<model>_<arm>.jsonl.\n"
                  f"Generate them first:\n"
                  f"    python -m src.generate_briefs --items {items_path} "
                  f"--model {model} --sub {sub_condition}")
            return 1
        try:
            brief_prompts = {k: load_brief_prompts(k)
                             for k in (EVIDENCE_KIND, CLAIM_KIND)}
            brief_store = BriefStore(briefs).load()
        except BriefError as exc:
            print(f"ABORT: {exc}")
            return 1

    # Condition GR is one call per item with the standard verdict tool — the
    # graph changes what the judge is shown, never the output contract — so like BR it
    # has no transport requirement and runs on any route. Refused under a wrapper for the
    # same reason they are, and refused without a store because there is nothing to judge
    # against: the graph replaces the source document, so an item with no graph has no
    # evidence at all. Both refusals are before the quota gate and before any call.
    graph_store: GraphStore | None = None
    graph_prompts: Any = None
    #: The extraction prompt set, loaded here only for its hash. That hash is a
    #: component of the store's address, and it is not the judge's hash: the two prompts
    #: are different files with different jobs. Addressing the store with the judge's
    #: hash finds nothing and reports every item as ungraphed — which is at least loud.
    #: The dangerous direction is the reverse: a judge-side change that silently re-used
    #: an extraction address would serve graphs built under different instructions.
    graph_extract_prompts: Any = None
    graph_provenance: dict[str, Any] | None = None
    graph_address: dict[str, str] = {}
    #: Which rendering of the stored graph this condition sends —
    #: ``full`` (GR), ``lean`` (GD) or ``slim`` (GS). See
    #: :data:`GRAPH_PROJECTION_BY_CONDITION`.
    graph_projection: str = "full"
    #: Whether the judge is also shown the source document. False on ``GR``.
    graph_shows_document: bool = False
    #: The generator, resolved separately from the judge. Defaults to the
    #: judge's own model and arm, which is what every command without the generator flags means.
    graph_model_key: str = graphs_model if graphs_model is not None else model
    graph_sub_condition: str = graphs_sub if graphs_sub is not None else sub_condition
    _names_generator = (graphs_model is not None or graphs_sub is not None
                        or graphs_slim)
    if _names_generator and graphs is None:
        # Naming a generator with no store to read is always a mistake, and a silent
        # one: the flags would be accepted, nothing would be addressed with them, and
        # the run would judge whatever `--condition` alone implies.
        print("ABORT: --graphs-model/--graphs-sub name which generator built the "
              "graphs, and are meaningless without --graphs. Pass the store, or drop "
              "them.")
        return 1
    if graphs is not None and condition not in GRAPH_CONDITIONS:
        # Stricter than `--briefs`, which is silently ignored off condition BR. That
        # asymmetry is deliberate and costs nothing: `--graphs` is a newer flag, so no
        # existing command can be affected, and the failure it prevents is the expensive
        # kind — a run that names a graph store, never opens it, judges against the raw
        # document and writes a predictions file whose only tell is `condA` in its name.
        print(f"ABORT: --graphs was given with --condition {condition}, which does not "
              f"read a graph store. Only conditions "
              f"{', '.join(sorted(GRAPH_CONDITIONS))} do, and it would "
              f"otherwise judge against the SOURCE DOCUMENT while the command line said "
              f"graphs. Add --condition {GRAPH_CONDITION}, or drop --graphs.")
        return 1
    if condition in GRAPH_CONDITIONS:
        if detector != "direct":
            print(f"ABORT: --condition {condition} is one call per item with a "
                  f"graph in place of the source document; it has no meaning under "
                  f"--detector {detector!r}, whose stages carry their own prompts and "
                  f"are handed the source text directly.")
            return 1
        if graphs is None:
            print(f"ABORT: --condition {condition} shows the judge a GRAPH built "
                  f"from each document in a prior call, "
                  + ("INSTEAD OF the document itself"
                     if condition == GRAPH_CONDITION else
                     "ALONGSIDE the document, with every concept cut back to its "
                     "identity")
                  + f", and needs to be told where those graphs are. Pass "
                  f"--graphs results/graphs/graphs_<items>_<model>_<arm>.jsonl.\n"
                  f"Generate them first:\n"
                  f"    python -m src.generate_graphs --items {items_path} "
                  f"--model {model} --sub {sub_condition}")
            return 1
        # The generator is validated against the registry, not merely echoed
        # into the address. A typo'd model or an arm that model does not have would
        # otherwise fail later as "every item has no graph" — loud, but blaming the
        # store for a bad command line.
        try:
            gen_spec = get_model(graph_model_key)
            gen_spec.sub(graph_sub_condition)
        except KeyError as exc:
            print(f"ABORT: --graphs-model/--graphs-sub name the generator that BUILT "
                  f"the graphs, and it does not resolve: {exc}")
            return 1
        graph_model_key = gen_spec.key
        try:
            # All graph arms read one store — nothing is re-extracted — so the
            # extraction prompts, and therefore the store address, are identical.
            # Only the judge's template and the rendering differ.
            graph_prompts = (
                load_graph_judge_prompts() if condition == GRAPH_CONDITION else
                load_graph_doc_judge_prompts()
                if condition == GRAPH_DOC_CONDITION else
                load_graph_full_doc_judge_prompts()
                if condition == GRAPH_FULL_DOC_CONDITION else
                load_graph_slim_judge_prompts())
            graph_projection = GRAPH_PROJECTION_BY_CONDITION[condition]
            graph_shows_document = condition in GRAPH_CONDITIONS_WITH_DOCUMENT
            graph_extract_prompts = (load_graph_extract_slim_prompts() if graphs_slim
                                     else load_graph_extract_prompts())
            graph_store = GraphStore(graphs).load()
        except (GraphPromptError, GraphStoreError) as exc:
            print(f"ABORT: {exc}")
            return 1

    # Condition MGN is one call per statement with the standard verdict tool, the MVKG graph of the
    # statement's document beside the document, so like GF it runs on any route. Refused under a wrapper and
    # without a store, and the store is refused on any other condition: a run that names a store and never
    # opens it would read as a graph arm while judging the document alone (GR's rule). All before anything
    # is read or called.
    mvkg_store: MvkgStore | None = None
    mvkg_prompts: Any = None
    if mvkg_graphs is not None and condition != MVKG_CONDITION:
        print(f"ABORT: --mvkg-graphs was given with --condition {condition}, which does not read it. Only "
              f"condition {MVKG_CONDITION} does, and it would otherwise judge the SOURCE alone while the "
              f"command line said MVKG graphs. Add --condition {MVKG_CONDITION}, or drop --mvkg-graphs.")
        return 1
    if condition == MVKG_CONDITION:
        if detector != "direct":
            print(f"ABORT: --condition {condition} is one call per statement with the MVKG graph beside "
                  f"the document; it has no meaning under --detector {detector!r}, whose stages carry "
                  f"their own prompts.")
            return 1
        if mvkg_graphs is None:
            print(f"ABORT: --condition {condition} shows the judge each document's MVKG graph beside the "
                  f"document, and needs the store of trimmed graphs. Build it from the frozen "
                  f"exports and items/mvkg_article_map.jsonl, then pass it:\n"
                  f"    python -m src.mvkg build-store --out results/graphs/graphs_mvkg_<label>.jsonl\n"
                  f"    ... --mvkg-graphs results/graphs/graphs_mvkg_<label>.jsonl")
            return 1
        try:
            mvkg_prompts = load_mvkg_judge_prompts()
            mvkg_store = MvkgStore(mvkg_graphs).load()
        except MvkgError as exc:
            print(f"ABORT: {exc}")
            return 1

    settings = {"reasoning": sub.reasoning, "max_tokens": sub.max_tokens}

    print(f"model        : {spec.key}  ({spec.model_id})")
    print(f"provider     : {spec.provider_tag}  quantization={spec.quantization}")
    print(f"sub-condition: {sub.name}  {sub.describe()}")
    if not sub.allow_content_regex:
        print("               content-regex fallback DISABLED — a reasoning trace in "
              "`content` must never become a verdict")
    if spec.price_in_per_m or spec.price_out_per_m:
        print(f"⚠️  PAID endpoint: ${spec.price_in_per_m}/M in, "
              f"${spec.price_out_per_m}/M out — this run costs real money")
    if spend_guard is not None:
        print(f"spend cap    : ${spend_guard.cap_usd:,.2f} for this run"
              + (f", of which ${spend_guard.already_spent_usd:,.4f} was already spent by "
                 f"earlier halves or legs (--spent-usd)" if spend_guard.already_spent_usd else "")
              + f". The run stops cleanly once it is reached; calls already in flight then "
                f"still finish and bill. No daily request cap on the {spec.provider_api} API "
                f"(--daily-budget does not apply); a 429 pauses every worker until the time the "
                f"API names.")
        if spend_guard.already_spent_usd >= spend_guard.cap_usd:
            print("⚠️  --spent-usd already reaches --max-usd: only cached answers can be served, "
                  "and the first new call stops the run.")

    # --- gate 1: the item file must match its hash ---------------------------------
    sidecar = sidecar_path(items_path)
    if sidecar.exists():
        if not verify_sha256(items_path):
            print(f"ABORT: {items_path} does not match {sidecar}. A run against a "
                  f"mutated item file is not reproducible.")
            return 1
        print(f"item file hash verified against {sidecar.name}")
    else:
        print(f"WARNING: no hash sidecar at {sidecar}; cannot verify the item file")

    items = read_items(items_path)
    # The final matched benchmark. Its three-class version is never run on its own:
    # one run of the complete version yields both versions' tables. And the complete version is
    # never run against the shared cache: its item ids are the loaders' own, shared with every
    # pilot and older arm, so the shared cache would re-serve their answers with no error.
    # The final-benchmark pilot's files are verbatim rows of it and get every one of these
    # checks too (the digests, the fresh cache, --text-from).
    final_benchmark = FB.is_final_family_file(items_path)
    if is_final_benchmark_threeclass_items(items_path) or (
            items_path.is_file()
            and sha256_file(items_path) in set(FINAL_BENCHMARK_THREECLASS_SHA256.values())):
        print(f"\nABORT: {items_path} is the final matched benchmark's THREE-CLASS version, which is "
              f"never run on its own. Run the complete version (items/items_bandmatched_four_"
              f"<arm>.jsonl): both versions' tables come from that one run.")
        return 1
    if text_from is not None and not final_benchmark:
        print(f"\nABORT: --text-from reads the final matched benchmark's self-contained file; "
              f"{items_path} is not one of its item files (nor the final-benchmark pilot's or the big pilot's).")
        return 1
    if final_benchmark and resolve_cache_dir(cache_dir).resolve() == Path(SHARED_CACHE_DIR).resolve():
        what = ("the final-benchmark pilot" if FB.is_final_pilot_file(items_path)
                else "the big pilot" if FB.is_final_bigpilot_file(items_path)
                else "the final matched benchmark")
        print(f"\nABORT: {items_path} is {what}, and --cache-dir is the SHARED "
              f"cache/. Its item ids are shared with every pilot and older arm, so that cache would "
              f"re-serve their answers silently. Give every run a FRESH --cache-dir with runN "
              f"in its name, e.g. --cache-dir cache_run1_final_four_<model>_<arm>.")
        return 1
    if item_ids_from:
        try:
            wanted = _load_item_ids(item_ids_from)
        except (OSError, ValueError, KeyError, json.JSONDecodeError) as exc:
            print(f"ABORT: could not read item ids from {item_ids_from}: {exc}")
            return 1
        available = {i["item_id"] for i in items}
        missing = sorted(wanted - available)
        if missing:
            print(f"ABORT: {len(missing)} of {len(wanted)} pinned item id(s) are not in "
                  f"{items_path}. A paired run must score the SAME items or the pairing "
                  f"is a claim rather than a fact. First missing: {missing[:3]}")
            return 1
        # Item-file order, not predictions-file order: deterministic and independent of
        # whatever order the run being paired against happened to use.
        items = [i for i in items if i["item_id"] in wanted]
        print(f"pinned to {len(items)} item(s) from {item_ids_from.name}")
    # The matched arms are the one item set `--benchmark` and `--limit` can
    # silently ruin, so they are refused there and nowhere else. The guard keys on
    # `strata.arm`, which only `src/sample_matched_arms.py` writes, so the pilot, both
    # contamination files and the census behave exactly as they always have.
    arms_present = sorted({i["strata"]["arm"] for i in items if "arm" in i["strata"]})
    if arms_present:
        print(f"matched-arm item file: strata.arm = {', '.join(arms_present)}.")
    if arms_present and benchmark:
        print(f"\nABORT: --benchmark {benchmark} on a matched-arm item file.")
        print("The scientific arm deliberately holds BOTH benchmark values — 1,095")
        print("ClimateCheck pairs and 153 CovidQA sentences — so filtering on the")
        print("`benchmark` field runs part of an arm and the predictions file that")
        print("results is indistinguishable from a complete one. Run the arm whole, or")
        print("use the other arm's item file if you wanted the other arm.")
        return 1
    if arms_present and limit:
        print(f"\nABORT: --limit {limit} on a matched-arm item file.")
        print("`stratified_subsample` buckets on (benchmark, gold_3class) only. It is")
        print("blind to evidence length, length band, cluster and arm, so it destroys")
        print("the band-by-band long-tail match that is the entire reason these two")
        print("files exist. A cheaper run has to be a NEW, SMALLER item file drawn with")
        print("the band structure preserved — not a --limit on this one.")
        return 1

    if benchmark:
        # Applied before the subsample, so `--limit` spends its whole budget on the
        # requested benchmark instead of taking half of it and discarding the rest.
        before = len(items)
        items = [i for i in items if i["benchmark"] == benchmark]
        if not items:
            print(f"ABORT: no items with benchmark={benchmark!r} in {items_path} "
                  f"(of {before} item(s)).")
            return 1
        print(f"benchmark filter: {benchmark} — {len(items)} of {before} item(s)")
    if limit:
        items = stratified_subsample(items, limit)
    print(f"items to run: {len(items)}  "
          f"({dict(Counter(i['benchmark'] for i in items))})")
    print(f"gold spread : {dict(Counter(i['gold_3class'] for i in items))}")
    in_file = {i["item_id"] for i in items}
    skip_set = {i for i in (skip_items or []) if i in in_file}
    for ignored in sorted(set(skip_items or []) - skip_set):
        print(f"note: --skip-item {ignored} is not in this item file — ignored")
    if skip_set:
        print(f"skipping WITHOUT a call, as time-limit skips: {sorted(skip_set)}")
    # `--defer-item` statements are set aside on the first pass without
    # a call and asked once after every other statement. `_asked_again` collects every
    # statement set aside during this run — by that flag, or at the time limit under the
    # model's `retry_time_limited` — so none is ever asked a third time.
    defer_set = {i for i in (defer_items or []) if i in in_file} - skip_set
    for ignored in sorted(set(defer_items or []) - in_file):
        print(f"note: --defer-item {ignored} is not in this item file — ignored")
    if defer_set:
        print(f"setting aside WITHOUT a call, to ask after every other statement "
              f"(--defer-item): {sorted(defer_set)}")
    _asked_again: set[str] = set()

    # --- the critic's first pass, resolved and joined before any call -------------
    # After the item set is final, because the check that matters is "does every item I
    # am about to score have a first pass?" — and before the quota gate, so a missing or
    # unpaired input costs nothing and writes nothing.
    critic_views: dict[str, Any] = {}
    critic_provenance: dict[str, Any] | None = None
    if critic_tool is not None:
        # `--item-ids-from` does double duty here, deliberately: the file that pins
        # the item set is the first pass's predictions file, so pairing the run and
        # naming the first pass are one act rather than two flags that can disagree.
        # `--first-pass-predictions` overrides it for the case where they genuinely
        # differ; whichever wins is printed, never assumed.
        predictions_source = first_pass_predictions or item_ids_from
        if predictions_source is None:
            print(f"ABORT: --condition {condition} reviews another run's "
                  f"verdicts and needs to be told which. Pass --item-ids-from "
                  f"results/predictions/predictions_<run_id>_condAR_<arm>.jsonl (which "
                  f"also pins the item set, so the pairing is by construction), or "
                  f"--first-pass-predictions to name it separately.")
            return 1
        try:
            sidecar_source = (first_pass_rationales
                              or sidecar_for_predictions(predictions_source))
            first_pass_run_id = run_id_of_predictions(predictions_source)
            critic_views = load_first_pass(predictions_source, sidecar_source,
                                           skipped=skip_set)
            found_conditions = first_pass_conditions(predictions_source)
        except CriticInputError as exc:
            print(f"ABORT: {exc}")
            return 1
        # The original critic reviews an original rationale run, the lenient one a lenient run:
        # a critic on one prompt over a first pass on the other would vary two things at once. A first pass
        # whose rows carry no condition is accepted for AC only (every row src.run writes carries one).
        expected_first_pass = FIRST_PASS_CONDITION_OF[condition]
        if ((found_conditions or condition == CRITIC_LENIENT_CONDITION)
                and found_conditions != {expected_first_pass}):
            print(f"ABORT: --condition {condition} reviews a condition {expected_first_pass} first pass, "
                  f"but {predictions_source.name} records condition(s) "
                  f"{', '.join(sorted(found_conditions)) or 'none'}. Pair "
                  + " / ".join(f"{c} with {fp}" for c, fp in sorted(FIRST_PASS_CONDITION_OF.items()))
                  + ".")
            return 1
        # A --skip-item statement is recorded without a call, so it needs no first pass:
        # that is how a first pass's own skip carries into its critic run.
        unpaired = sorted(i["item_id"] for i in items
                          if i["item_id"] not in critic_views
                          and i["item_id"] not in skip_set)
        if unpaired:
            print(f"ABORT: {len(unpaired)} of {len(items)} item(s) have no first-pass "
                  f"record in {predictions_source.name}. A critic run must review a "
                  f"verdict that exists; scoring the rest quietly would make the paired "
                  f"comparison a claim rather than a fact. "
                  f"First missing: {unpaired[:3]}")
            return 1
        critic_provenance = {
            "condition": condition,
            "first_pass_run_id": first_pass_run_id,
            "predictions_path": str(predictions_source),
            "predictions_sha256": sha256_file(predictions_source),
            "rationales_path": str(sidecar_source),
            "rationales_sha256": sha256_file(sidecar_source),
            "n_first_pass_items": len(critic_views),
            "n_items_reviewed": len(items),
        }
        print(f"first pass   : {first_pass_run_id}")
        print(f"               verdicts   {predictions_source}")
        print(f"               audit recs {sidecar_source}")
        print(f"               {len(critic_views)} record(s) loaded, "
              f"{len(items)} reviewed")
        print(f"               ⛔ gold_3class and `correct` are projected out — the "
              f"critic never sees them")

    # --- gate 2: quota, before spending any ----------------------------------------
    # Route-aware: OpenRouter has a daily request cap and a key-status endpoint;
    # Anthropic and OpenAI have neither. There, the preflight is "does a usable key exist" —
    # checked for empty as well as unset, because an empty-string ANTHROPIC_API_KEY
    # still wins the SDK's precedence slot — and a reminder that limits are per-minute
    # (with TRIVIA+ prompts in the tens of thousands of tokens, input-tokens-per-minute
    # is the likely binder). The only whole-run stop those routes raise is the run's own
    # spend cap (`SpendCapReached`, a DailyQuotaExhausted subclass, so the handling below
    # stops cleanly and keeps every finished statement).
    # Provenance for the `claude_cli` route, filled by the gate below. Initialised here
    # so `--no-quota-check` leaves them empty rather than undefined; an unchecked run
    # then records "unknown account", which is the honest value.
    cli_auth: dict[str, Any] | None = None
    cli_auth_warnings: list[str] = []

    if not skip_quota_check:
        try:
            if spec.provider_api == "anthropic":
                from src.client_anthropic import load_anthropic_api_key

                load_anthropic_api_key()
                print("quota: Anthropic route — no daily request cap; rate limits "
                      "are per-minute (requests / input tokens / output tokens) by "
                      "account tier. A 429 waits and retries; it never ends the day.")
            elif spec.provider_api == "openai":
                check_api_key(spec)
                print("quota: OpenAI route — no daily request cap; rate limits are "
                      "per-minute (requests / tokens) by account tier. A 429 pauses every "
                      "worker and retries; it never ends the day.")
            elif spec.provider_api == "claude_cli":
                # There is no key and no quota endpoint on this route. The preflight
                # that matters is "does a usable, logged-in CLI exist" — resolving the
                # binary is what would otherwise fail on item 1 of 600, after the
                # manifest is already on disk.
                from src.client_claude_cli import (
                    assert_usable_subscription, claude_auth_status,
                    claude_cli_version, resolve_claude_binary,
                )

                binary = resolve_claude_binary()
                version = claude_cli_version(binary) or "unknown"
                # `--version` succeeds when the CLI is logged out, so resolving the
                # binary is not the preflight this route needs. `auth status` is: it
                # answers whether a model is reachable at all, and on whose money.
                # Raises before the manifest is written.
                auth_status = claude_auth_status(binary)
                cli_auth_warnings = assert_usable_subscription(auth_status)
                auth_warnings = cli_auth_warnings
                # Allow-listed, never passed through wholesale: `auth status` emits no
                # token today, and a field added upstream tomorrow must not land in a
                # committed manifest by default.
                if auth_status:
                    cli_auth = {
                        k: auth_status.get(k) for k in (
                            "email", "subscriptionType", "orgId", "orgName",
                            "authMethod", "apiProvider", "loggedIn",
                        ) if auth_status.get(k) is not None
                    }
                    cli_auth["cli_version"] = version
                print(f"quota: Claude Code CLI route — subscription auth, no API key "
                      f"and no daily request cap; limits are rolling usage windows. "
                      f"Binary: {binary} ({version}).")
                if auth_status:
                    plan = auth_status.get("subscriptionType") or "unknown"
                    print(f"       account: {auth_status.get('email') or 'unknown'} · "
                          f"plan {plan} · org "
                          f"{auth_status.get('orgName') or auth_status.get('orgId') or 'n/a'} "
                          f"· via {auth_status.get('apiProvider') or 'unknown'}")
                for warning in auth_warnings:
                    print(f"       ⚠️  {warning}")
                print("       ⛔ this route adds ~330 tokens of harness context "
                      "to every prompt and cannot send a forced tool call, max_tokens, "
                      "or return thinking text. Results are NOT comparable to the "
                      "Nemotron arms.")
            else:
                status = check_quota(planned_calls=len(items))
                print(f"quota: {'paid' if not status.is_free_tier else 'FREE'} tier, "
                      f"{status.daily_request_limit:,}/day cap")
        except QuotaError as exc:
            print(f"\nABORT — quota check failed:\n{exc}")
            return 1

    rc_prompts = None
    if rc_config is not None:
        rc_prompts = load_refchecker_prompts(claim_format)
        # A joint run sends the batched checker, not the sequential one, so the
        # manifest's composite must describe what was actually sent — and the claim-context
        # variant sends a third and fourth pair, so it gets its own composites
        # rather than borrowing one that would misdescribe the run.
        prompt_sha256 = {
            (False, False): lambda: rc_prompts.prompt_sha256,
            (True, False): lambda: rc_prompts.prompt_sha256_joint,
            (False, True): lambda: rc_prompts.prompt_sha256_context,
            (True, True): lambda: rc_prompts.prompt_sha256_joint_context,
        }[(bool(joint), bool(claim_context))]()
        check_sha256 = {
            (False, False): lambda: rc_prompts.check_sha256,
            (True, False): lambda: rc_prompts.check_joint_sha256,
            (False, True): lambda: rc_prompts.check_context_sha256,
            (True, True): lambda: rc_prompts.check_joint_context_sha256,
        }[(bool(joint), bool(claim_context))]()
        if check_aids:
            # The reading aids send a fifth batched pair; the manifest must describe it.
            prompt_sha256 = rc_prompts.prompt_sha256_joint_context_aids
            check_sha256 = rc_prompts.check_joint_context_aids_sha256
        prompt_set = None
        print(f"detector     : refchecker  claim_format={claim_format}  joint={joint}  "
              f"claim_context={claim_context}"
              + (f"  check_aids={check_aids}" if check_aids else ""))
        print(f"               extract sha256 {rc_prompts.extract_sha256[:12]} | "
              f"check sha256 {check_sha256[:12]}")
        if claim_context:
            print("               ⭐ each check call judges the FACT TRIPLET and "
                  "carries the full claim it came from as context")
            print("               ⛔ extraction is UNCHANGED and re-served from cache, "
                  "so both arms judge the identical triplets")
    elif graph_prompts is not None:
        # Condition GR's judge template has no `{evidence}` placeholder at
        # all — the graph replaces the document — and `load_prompt_set` asserts that
        # placeholder is present. Rather than relax that assertion to accommodate a new
        # path, GR carries its own prompt set whose own load-time assertion is the mirror
        # image: it refuses a template that could still render the source, which is what
        # makes "instead of" a checked property rather than a convention.
        # `src.briefs.BriefPromptSet` exists for the same reason and made the same call.
        prompt_set = None
        prompt_sha256 = graph_prompts.prompt_sha256
        if condition == GRAPH_DOC_CONDITION:
            print("condition GD : the judge is shown a CONCEPT-LEAN GRAPH ALONGSIDE "
                  "the SOURCE document")
            print("               concepts keep id/name/aliases/kind; LINKS ARE "
                  "WHOLE; the document carries the rest")
        elif condition == GRAPH_SLIM_CONDITION:
            print("condition GS : the judge is shown a SLIM GRAPH ALONGSIDE the "
                  "SOURCE document")
            print("               concepts keep identity + assumption markers; "
                  "links lose rationale and attributes")
        elif condition == GRAPH_FULL_DOC_CONDITION:
            print("condition GF : the judge is shown the FULL GRAPH ALONGSIDE the "
                  "SOURCE document")
            print("               same rendering as GR; the DOCUMENT is the only "
                  "difference between the two arms")
        else:
            print("condition GR : the judge is shown the GRAPH INSTEAD OF the SOURCE "
                  "document")
    elif mvkg_prompts is not None:
        # Its own prompt set for GD/GF's reason: the template carries {graph} beside {evidence}.
        prompt_set = None
        prompt_sha256 = mvkg_prompts.prompt_sha256
        print("condition MGN: the judge is shown each document's MVKG GRAPH ALONGSIDE the SOURCE "
              "document")
        print("               AN's lenient + list prompt with a SOURCE_GRAPH block; the graph is trimmed "
              "for the prompt only")
    else:
        prompt_set = load_prompt_set(condition)
        prompt_sha256 = prompt_set.prompt_sha256
    # The document cache: when everything before the document in this condition's user turn is
    # the same for every statement about one document, the turn's start through the document is a
    # shared prefix. Each call is given it (`cache_prefix`): the Claude CLI marks the document's end for
    # the prompt cache, and under --workers the statements sharing a document run one after another on
    # one worker, so the first call stores the document and the rest read it back. What is sent is
    # unchanged (the same text, the same cache keys). The RefChecker wrapper is untouched: its check
    # prompt puts the claim before the document.
    _judge_prompts = (graph_prompts if graph_prompts is not None
                      else mvkg_prompts if mvkg_prompts is not None else prompt_set)
    _opens_with_document = (rc_config is None and _judge_prompts is not None
                            and opens_with_document(_judge_prompts.user_template))
    caches_documents = document_cache and _opens_with_document
    if caches_documents:
        print("document cache: each document is marked for the prompt cache; statements sharing it go "
              "to one worker in turn")
    document_cache_note = ""
    if _opens_with_document and not document_cache:
        document_cache_note = ("document cache OFF (--no-document-cache): every call sent as one plain "
                               "text turn and submitted in item order, as before the document cache existed (same text, same "
                               "cache keys)")
        print("document cache: OFF (--no-document-cache) - every call is sent as one plain text turn, "
              "in item order, as before the document cache existed")
    final_note = ""
    if text_from is not None:
        # The text comes from the self-contained file, every row checked against its item
        # record and every text and picture against the committed digests; the pictures are read
        # from the `images/` folder beside the file.
        try:
            hydrated = FB.texts_from_file(text_from, items)
        except FB.FinalBenchmarkError as exc:
            print(f"ABORT: {exc}")
            return 1
        media.set_image_root(text_from.parent)
        final_note = (f"Texts from {text_from} (sha256 {sha256_file(text_from)}), checked against "
                      f"{FINAL_BENCHMARK_TEXT_DIGESTS} (sha256 {sha256_file(FINAL_BENCHMARK_TEXT_DIGESTS)})")
        print(f"texts from   : {text_from}, checked against {FINAL_BENCHMARK_TEXT_DIGESTS}")
    else:
        hydrated = hydrate(items)
        if final_benchmark:
            # Hydrate's texts must be the committed ones, statement by statement.
            try:
                FB.verify_texts(hydrated)
            except FB.FinalBenchmarkError as exc:
                print(f"ABORT: {exc}")
                return 1
            final_note = (f"Hydrated texts checked against {FINAL_BENCHMARK_TEXT_DIGESTS} "
                          f"(sha256 {sha256_file(FINAL_BENCHMARK_TEXT_DIGESTS)})")
            print(f"texts checked against {FINAL_BENCHMARK_TEXT_DIGESTS}: all {len(hydrated)} statements")
    if rc_config is not None:
        try:
            rc_config.assert_runnable_over(hydrated)
        except RefCheckerConfigError as exc:
            print(f"ABORT: {exc}")
            return 1
    print(f"hydrated {len(hydrated)} items (source text re-attached at call time)")

    # --- the briefs, joined and checked before the manifest and the first call -----
    # Here rather than beside the other BR guards because the store is addressed by the
    # source text, which only exists after hydration. Still before anything is written
    # and before anything is called, which is the property that matters: an incomplete
    # store costs nothing and leaves no artifact behind.
    if brief_store is not None:
        ev_sha = brief_prompts[EVIDENCE_KIND].prompt_sha256
        cl_sha = brief_prompts[CLAIM_KIND].prompt_sha256
        missing = items_without_briefs(hydrated, brief_store,
                                       evidence_prompt_sha256=ev_sha,
                                       claim_prompt_sha256=cl_sha)
        if missing:
            print(f"\nABORT: {len(missing)} of {len(hydrated)} item(s) are missing at "
                  f"least one brief in {briefs}.")
            print("A briefed arm scored on a half-briefed item set is not a briefed arm,")
            print("and the predictions file would be indistinguishable from a complete")
            print(f"one. First missing: {missing[:3]}")
            print(f"\nGenerate the rest (finished briefs are re-read, never re-called):")
            print(f"    python -m src.generate_briefs --items {items_path} "
                  f"--model {model} --sub {sub_condition} --out {briefs}")
            return 1
        brief_provenance = {
            "role": "scored",
            "condition": condition,
            "store_path": str(briefs),
            "store_sha256": sha256_file(briefs),
            "evidence_prompt_sha256": ev_sha,
            "claim_prompt_sha256": cl_sha,
            "n_briefs_in_store": len(brief_store),
            "counts_by_kind": brief_store.counts_by_kind(),
            "n_items_briefed": len(hydrated),
            # Who wrote the briefs judged with, per kind (a seeded store may hold the same model's
            # briefs through another route); T9 says so when a writer is not this run's model key
            "writers_by_kind": brief_writers_by_kind(hydrated, brief_store, evidence_prompt_sha256=ev_sha,
                                                     claim_prompt_sha256=cl_sha),
        }
        print(f"briefs       : {briefs}")
        print(f"               {len(brief_store)} brief(s) "
              f"{brief_store.counts_by_kind()}, all {len(hydrated)} item(s) covered")
        print(f"               evidence prompt {ev_sha[:12]} | "
              f"claim prompt {cl_sha[:12]}")
        print(f"               ⛔ the two were generated MUTUALLY BLIND — neither saw "
              f"the other's text")

    # --- the reading aids, resolved before the manifest and the first call ----------
    # After hydration because the brief store is addressed by the document's text. Every
    # item gets its aids here; one the stores do not cover is shown as "(not available)"
    # rather than generated, dropped or allowed to stop the run.
    aids_by_item: dict[str, ReadingAids] = {}
    aids_provenance: dict[str, Any] | None = None
    aids_store_sha256: dict[str, str] = {}
    if check_aids:
        try:
            aids_evidence_prompt_sha = load_brief_prompts(EVIDENCE_KIND).prompt_sha256
            aids_store_sha256 = {"briefs": sha256_file(briefs),
                                 "summary_graphs": sha256_file(summary_graphs)}
            aid_briefs = BriefStore(briefs).load()
            aid_graphs = SummaryGraphStore(summary_graphs).load()
            for item in hydrated:
                aids_by_item[item["item_id"]] = reading_aids_for(
                    item, brief_store=aid_briefs,
                    evidence_prompt_sha256=aids_evidence_prompt_sha,
                    graph_store=aid_graphs)
        except (BriefError, ReadingAidsError) as exc:
            print(f"ABORT: {exc}")
            return 1
        graph_generators = aid_graphs.generators()
        brief_generators = dict(Counter(
            a.brief_generator for a in aids_by_item.values() if a.brief_generator))
        if len(graph_generators) > 1 or len(brief_generators) > 1:
            # One store, one generator: a mixed store would pair items with aids built
            # under different configurations, and nothing downstream could tell.
            print(f"ABORT: a reading-aid store mixes generators — briefs "
                  f"{brief_generators}, graphs {graph_generators}. Point --briefs / "
                  f"--summary-graphs at single-generator stores.")
            return 1

        def _aid_counts(status_of: Callable[[ReadingAids], str]) -> dict[str, dict[str, int]]:
            out: dict[str, dict[str, int]] = {}
            for item in hydrated:
                per = out.setdefault(item["benchmark"], {})
                status = status_of(aids_by_item[item["item_id"]])
                per[status] = per.get(status, 0) + 1
            return out

        graph_unavailable = sorted(i for i, a in aids_by_item.items()
                                   if a.graph_status == AIDS_UNAVAILABLE)
        brief_unavailable = sorted(i for i, a in aids_by_item.items()
                                   if a.brief_status == AIDS_UNAVAILABLE)
        aids_provenance = {
            "briefs_store_path": str(briefs),
            "briefs_store_sha256": aids_store_sha256["briefs"],
            "briefs_kind": EVIDENCE_KIND,
            "briefs_evidence_prompt_sha256": aids_evidence_prompt_sha,
            "briefs_generators": brief_generators,
            "briefs_status_by_benchmark": _aid_counts(lambda a: a.brief_status),
            "briefs_not_available": brief_unavailable,
            "summary_graphs_store_path": str(summary_graphs),
            "summary_graphs_store_sha256": aids_store_sha256["summary_graphs"],
            "summary_graphs_generators": graph_generators,
            "summary_graphs_status_by_benchmark": _aid_counts(lambda a: a.graph_status),
            "summary_graphs_not_available": graph_unavailable,
            "check_prompt_sha256": rc_prompts.check_joint_context_aids_sha256,
        }
        print("check aids   : ⭐ every check call also sees the EVIDENCE BRIEF and "
              "the SUMMARY GRAPH")
        print(f"               briefs  {briefs}  (sha256 "
              f"{aids_store_sha256['briefs'][:12]}, evidence prompt "
              f"{aids_evidence_prompt_sha[:12]}, generator {brief_generators})")
        print(f"                       {aids_provenance['briefs_status_by_benchmark']}  "
              f"— 'omitted' is BR's opt-out: no brief block at all")
        print(f"               graphs  {summary_graphs}  (sha256 "
              f"{aids_store_sha256['summary_graphs'][:12]}, generator "
              f"{graph_generators})")
        print(f"                       "
              f"{aids_provenance['summary_graphs_status_by_benchmark']}"
              + (f"  not available: {graph_unavailable}" if graph_unavailable else ""))
        print("               ⛔ both stores are READ ONLY — no brief or graph is "
              "generated; a missing one is shown as '(not available)'")

    # --- the graphs, joined and checked before the manifest and the call -----------
    # Here rather than beside the other GR guards because the store is addressed by the
    # source text, which only exists after hydration. Still before anything is written
    # and before anything is called, which is the property that matters: an incomplete
    # store costs nothing and leaves no artifact behind.
    if graph_store is not None:
        # The extraction prompt's hash, never the judge's — the store holds what the
        # extractor produced. The judge's hash is `prompt_sha256`, which is what the
        # cache key and the manifest carry, and the two are recorded separately below.
        # The model and arm are the generator's, never the judge's. They
        # coincide only when --graphs-model/--graphs-sub are omitted, and the whole
        # point of those flags is that they need not: a graph extracted at
        # effort_xhigh is judged at effort_high so the judge's effort can be varied
        # over one fixed set of graphs. Addressing the store with the judge's arm
        # instead finds nothing and reports every item as ungraphed.
        graph_address = dict(
            prompt_sha256=graph_extract_prompts.prompt_sha256,
            model_key=graph_model_key, sub_condition=graph_sub_condition,
            tool_schema_sha=(slim_graph_schema_sha() if graphs_slim
                             else graph_schema_sha()))
        missing = items_without_graphs(hydrated, graph_store, **graph_address)
        if missing:
            print(f"\nABORT: {len(missing)} of {len(hydrated)} item(s) have no graph in "
                  f"{graphs}.")
            print("The graph REPLACES the source document, so an item without one has no")
            print("evidence at all — it is not a weaker GR item, it is a different task.")
            print("A graph arm scored on a half-graphed item set is not a graph arm, and")
            print("the predictions file would be indistinguishable from a complete one.")
            print(f"First missing: {missing[:3]}")
            print("\n⚠️ The store is keyed on the GENERATOR too — model, arm and tool")
            print("   schema — so a store built by a different configuration reads as")
            print("   missing rather than being served silently.")
            print("   This run wants:")
            print(f"     model {graph_model_key} · arm {graph_sub_condition} · "
                  f"prompt {graph_address['prompt_sha256'][:12]} · "
                  f"schema {graph_address['tool_schema_sha']}")
            print(f"   the store holds: {graph_store.generators() or '{}'}")
            if (graph_model_key, graph_sub_condition) != (spec.key, sub_condition):
                # Say plainly that the generator was named separately, so a
                # mismatch is not misread as the judge's own arm being wrong.
                print(f"   (the JUDGE is {spec.key}/{sub_condition}; the graphs were "
                      f"asked for with --graphs-model/--graphs-sub)")
            print("\nGenerate the rest (finished graphs are re-read, never re-called):")
            print(f"    python -m src.generate_graphs --items {items_path} "
                  f"--model {graph_model_key} --sub {graph_sub_condition} "
                  f"--out {graphs}")
            return 1
        graph_provenance = {
            "role": "scored",
            "condition": GRAPH_CONDITION,
            "store_path": str(graphs),
            "store_sha256": sha256_file(graphs),
            "graph_prompt_sha256": graph_address["prompt_sha256"],
            "judge_prompt_sha256": prompt_sha256,
            # Which generator, recorded explicitly rather than inferred from
            # the run's own model/arm - they can differ, and a manifest
            # carrying only the judge's would misattribute the graphs.
            "graph_model_key": graph_model_key,
            "graph_sub_condition": graph_sub_condition,
            "generator_is_the_judge": (graph_model_key, graph_sub_condition)
                                      == (spec.key, sub_condition),
            "tool_schema_sha": graph_address["tool_schema_sha"],
            "n_graphs_in_store": len(graph_store),
            "generators": graph_store.generators(),
            "n_items_graphed": len(hydrated),
        }
        print(f"graphs       : {graphs}")
        print(f"               {len(graph_store)} graph(s), generators "
              f"{graph_store.generators()}, all {len(hydrated)} item(s) covered")
        print(f"               extraction prompt "
              f"{graph_address['prompt_sha256'][:12]} | tool schema "
              f"{graph_address['tool_schema_sha']}")
        print(f"               generator {graph_model_key}/{graph_sub_condition}"
              + ("" if (graph_model_key, graph_sub_condition)
                       == (spec.key, sub_condition)
                 else f"  <- NOT this run's judge, which is "
                      f"{spec.key}/{sub_condition}."))
        print(f"               ⛔ each graph was built from its document ALONE — the "
              f"extractor never saw the claim, the query or a verdict")

    # --- the MVKG graphs, joined before the manifest and the first call --------------
    # After hydration because the store is addressed by the document's text digest. A statement whose
    # document has no graph stops the run here: this condition never judges without one.
    mvkg_by_item: dict[str, Any] = {}
    mvkg_record: dict[str, Any] | None = None
    if mvkg_store is not None:
        mvkg_by_item, missing = mvkg_graphs_for(hydrated, mvkg_store)
        if missing:
            print(f"\nABORT: {len(missing)} of {len(hydrated)} statement(s) have no MVKG graph in "
                  f"{mvkg_graphs}: their document is not mapped to an MVKG article (or not in the store). "
                  f"Condition {MVKG_CONDITION} never judges without a graph. First missing: {missing[:3]}")
            print("Map each document in items/mvkg_article_map.jsonl, freeze its export "
                  "(python -m src.mvkg fetch <article_id>), and rebuild the store "
                  "(python -m src.mvkg build-store --out ...).")
            return 1
        mvkg_record = mvkg_provenance(mvkg_store, mvkg_by_item, prompt_sha256=prompt_sha256)
        print(f"MVKG graphs  : {mvkg_graphs}  (trim {mvkg_record['trim_sha']}, "
              f"{len(mvkg_record['articles'])} article(s), all {len(hydrated)} statement(s) covered)")
        for art in mvkg_record["articles"]:
            print(f"               article {art['article_id']} ({art['document']}): extraction_hash "
                  f"{art['extraction_hash'][:12]}… · graph {art['graph_chars']:,} chars "
                  f"(#mg:{art['graph_fingerprint']}) · {art['n_statements']} statement(s)")
        print("               ⛔ MVKG reads no pictures: the graphs leave tables and figures out; CAP's "
              "pictures still reach the judge with the document")

    # --- gate 3: manifest before the first call ------------------------------------
    run_id = new_run_id(condition, sub_condition)
    manifest = RunManifest(
        run_id=run_id,
        started_utc=datetime.now(timezone.utc).isoformat(),
        prompt_condition=condition,
        sub_condition=sub_condition,
        items_path=str(items_path),
        items_sha256=sidecar.read_text(encoding="utf-8").split()[0] if sidecar.exists() else "",
        prompt_sha256=prompt_sha256,
        max_tokens=settings["max_tokens"],
        detector=detector,
        claim_format=claim_format if rc_config is not None else None,
        joint=joint if rc_config is not None else None,
        claim_context=claim_context if rc_config is not None else None,
        model=spec.model_id,
        provider=spec.provider_tag,
        quantization=spec.quantization,
        model_key=spec.key,
        top_p=spec.top_p,
        temperature=spec.temperature,
        # Carries the sampled-decoding authorization into the run record, so a sampled run can never
        # be read as a reproducible one after the fact.
        sampling_by_design=spec.sampling_by_design,
        # The prompt text is byte-identical across models — only this prefix differs,
        # and it is a tokenizer control token rather than instruction wording. Recorded
        # separately for exactly that reason: `prompt_sha256` stays comparable across
        # every run in the project, and the departure is still auditable.
        system_prefix=sub.system_prefix,
        thinking_control=sub.control,
        thinking_enabled_requested=sub.thinking_enabled,
        provider_api=spec.provider_api,
        # The exact payloads sent, so "unset" is never mistaken for "off": on
        # claude-sonnet-5 an omitted `thinking` field runs adaptive thinking, and an
        # omitted `output_config` means the server default effort (`high`) applied.
        thinking_payload=sub.thinking,
        output_config_payload=sub.output_config,
        endpoint_verified_utc=spec.verified_utc,
        # Which subscription/org served this run. None on every non-CLI route.
        cli_auth=cli_auth,
        cli_auth_warnings=cli_auth_warnings,
        # Which first pass this critic run reviewed — run id, both paths, both
        # digests. None on every other condition. Without it the run's numbers cannot be
        # attributed: the prompt depends on another run's output, so the condition and
        # the item set together do not identify the request.
        first_pass=critic_provenance,
        # Which briefs this run was judged with — store path, digest, both
        # brief-prompt hashes, the coverage counts. None on every other condition, so
        # nothing pre-existing moves. Without it a BR run's numbers cannot be
        # attributed: the prompt depends on a separate artifact, so the condition and
        # the item set together do not identify the request.
        briefs=brief_provenance,
        # Which graphs this run was judged against — store path, digest,
        # the extraction prompt hash, the tool schema fingerprint and the coverage
        # counts. None on every other condition, so nothing pre-existing moves. Without
        # it a GR run's numbers cannot be attributed: the prompt depends on a separate
        # artifact, so the condition and the item set together do not identify the
        # request.
        graphs=graph_provenance,
        # Which MVKG graphs this run was judged with: the store, the trim, and per article its
        # extraction_hash and extraction tokens (null until MVKG reports them). None elsewhere.
        mvkg=mvkg_record,
        # Which reading aids the check stage saw — both stores and their
        # digests, the generators, and the per-benchmark coverage. None on every run
        # without --check-aids, so nothing pre-existing moves.
        check_aids=aids_provenance,
        n_items=len(items),
        dataset_versions={
            "climatecheck": "93d0dc5007e9f86a3fc4cfe2d7998514a94f5c88",
            "triviaplus": "triviaplus_dataset.parquet",
        },
        # `--workers` is recorded only when it is not the default, so a sequential
        # run's manifest is byte-for-byte what it always was.
        notes=["pilot smoke test" if pilot else "full run"] + (
            [f"workers={workers}: up to {workers} calls in flight at once, one client "
             f"per worker, "
             + ("paced to the same <=20 req/min"
                if spec.provider_api == "openrouter" and spec.is_free else
                "each paced on its own and with no call budget (a paid endpoint, outside "
                "the free 20 req/min and 1,000/day limits)" if spec.provider_api == "openrouter" else
                "each paced on its own, sharing one rate gate (a 429 pauses every worker) and "
                "one spend cap" if spec.provider_api in DIRECT_API_ROUTES else
                "all drawing on one subscription usage window")
             + "; rows written in item order"]
            if workers > 1 else []) + (
            [f"spend cap (--max-usd): ${spend_guard.cap_usd:,.2f}, of which "
             f"${spend_guard.already_spent_usd:,.6f} spent by earlier halves or legs "
             f"(--spent-usd); a stop line, not a budget: calls in flight when it is "
             f"reached still finish and bill"] if spend_guard is not None else []) + (
            [f"skipped WITHOUT a call as time-limit skips (--skip-item): "
             f"{', '.join(sorted(skip_set))}"] if skip_set else []) + (
            [f"set aside WITHOUT a call and asked after every other statement "
             f"(--defer-item): {', '.join(sorted(defer_set))}"] if defer_set else []) + (
            [final_note] if final_note else []) + (
            [original_note] if original_note else []) + (
            [older_pilot_note] if older_pilot_note else []) + (
            [document_cache_note] if document_cache_note else []),
    )
    manifest.assert_ready_to_run()
    # Claim the run id. It is the start second plus condition and arm, so two runs of
    # one configuration started in the same second would mint the same id and silently
    # share one predictions file. On a clash, wait for the next second and mint again.
    for _claim in range(30):
        try:
            manifest_path = manifest.write(exclusive=True)
            break
        except FileExistsError:
            print(f"run id {run_id} is already taken by another run — minting the next one")
            time.sleep(1.05)
            run_id = new_run_id(condition, sub_condition)
            manifest.run_id = run_id
    else:
        print("ABORT: could not claim a free run id in 30 tries.")
        return 1
    print(f"manifest written BEFORE the first call: {manifest_path}")
    print(f"prompt_sha256: {prompt_sha256}")

    # The account label comes from the startup gate's `auth status`; empty when the
    # gate was skipped, which honestly records "unknown" rather than guessing.
    # `spend_guard` is None on every route but the direct API ones, where it is the run's
    # dollar cap — the same object for this client and every worker client below.
    client = _client_for(spec, cache_dir=cache_dir, daily_budget=daily_budget,
                         stop_at_utilization=stop_at_utilization,
                         account_label=_account_label(cli_auth),
                         spend_guard=spend_guard)
    # The per-statement time limit. Set here, not in `_client_for`, which graph and brief generation share:
    # their calls legitimately run past 10 minutes.
    client.item_time_limit_s = spec.item_time_limit_s
    if spec.item_time_limit_s is not None:
        print(f"per-statement time limit: {spec.item_time_limit_s:.0f} s — a statement "
              + ("still unanswered then is SET ASIDE and asked once more after all the "
                 "others; a second miss is missing data" if spec.retry_time_limited
                 else "still unanswered then is SKIPPED as missing data, not retried"))
    results_dir.mkdir(parents=True, exist_ok=True)
    # Predictions live in their own subdirectory rather than loose in `results/`, beside
    # the tables directories, the probe reports and the reasoning folder. The filename
    # carries the run id, which is how a run is addressed.
    #
    # Created here, not assumed: a run that reached this point and then failed on a
    # missing directory would have already written its manifest and spent its quota.
    predictions_dir = results_dir / PREDICTIONS_SUBDIR
    predictions_dir.mkdir(parents=True, exist_ok=True)
    predictions_path = predictions_dir / f"predictions_{run_id}.jsonl"

    records: list[dict[str, Any]] = []
    truncation_retries = 0
    # The reasoning chain is written to its own file, never into predictions_*.jsonl.
    # Two reasons: the traces are large, and they quote the source verbatim — a TRIVIA+
    # trace embeds article text, which is CC BY-NC-ND and must not be redistributed.
    # The predictions file keeps `reasoning_chars` so the trace is still accounted for
    # in every committed table.
    #
    # The filename prefix `reasoning_` is load-bearing, not cosmetic. `--reasoning-dir`
    # lets traces sit next to a run's tables, which is a *committable* directory — so the
    # protection cannot be the directory any more. `.gitignore` matches
    # `**/reasoning_*.jsonl`, which travels with the file wherever it is written. Renaming
    # this pattern silently removes the only thing standing between a TRIVIA+ trace and a
    # licence breach.
    reasoning_path = (
        reasoning_dir or results_dir / "reasoning"
    ) / f"reasoning_{run_id}.jsonl"
    n_traces = 0
    # `claims_` is a gitignored prefix, exactly like `reasoning_` and for the same
    # reason: a triplet extracted from a TRIVIA+ sentence is a derivative of a
    # CC BY-NC-ND work. The predictions file keeps counts only. The prefix travels with
    # the file wherever --reasoning-dir puts it, so protection does not depend on the
    # directory being uncommittable.
    claims_path = (
        reasoning_dir or results_dir / "reasoning"
    ) / f"claims_{run_id}.jsonl"
    n_claim_records = 0
    # `rationales_` is a gitignored prefix, exactly like `reasoning_` and
    # `claims_`, and for a sharper version of the same reason: condition AR requires the
    # model to quote the source exactly, so an audit record over a TRIVIA+ item is a
    # derivative of a CC BY-NC-ND work by construction. The prefix travels with the file
    # wherever --reasoning-dir puts it; the committed prediction row keeps counts,
    # booleans and our own label values only.
    rationales_path = (
        reasoning_dir or results_dir / "reasoning"
    ) / f"{RATIONALES_PREFIX}{run_id}.jsonl"
    n_rationales = 0
    rc_total_calls = 0
    #: Set when the loop stops before covering every item. The run then completes its
    #: bookkeeping normally and reports the stop at the very end.
    stopped_early: BaseException | None = None
    #: The consecutive-failure circuit breaker. Reset by any successful item, so isolated failures
    #: scattered through a run never trip it — only an unbroken run of them does.
    consecutive_client_errors = 0
    argv_for_resume = list(sys.argv)

    def _prepare(item: dict[str, Any]) -> dict[str, Any]:
        """Everything the direct path decides about one item before its call: the
        rendered messages, the cache address, and the views the row is annotated with.

        Pure — no call, no file write — so under ``--workers`` it can run for every item
        before any call starts, and the sequential loop runs it at exactly the point it
        always ran.
        """
        # `extra` is None on every condition but AC, so A / AR / RC render
        # byte-for-byte what they always did. `call_item_id` is likewise the plain
        # item id everywhere else.
        critic_view = critic_views.get(item["item_id"]) if critic_tool else None
        extra_blocks = first_pass_blocks(critic_view) if critic_view else None
        call_item_id = item["item_id"]
        # Condition BR's two blocks, and the same `extra` channel AC uses —
        # `brief_store` is None on every other condition, so this branch is not
        # entered and `extra_blocks` stays exactly what it was. BR and AC are
        # mutually exclusive conditions, so the two can never both fill it.
        view = None
        if brief_store is not None:
            view = brief_view(
                item, brief_store,
                evidence_prompt_sha256=brief_prompts[EVIDENCE_KIND].prompt_sha256,
                claim_prompt_sha256=brief_prompts[CLAIM_KIND].prompt_sha256)
            extra_blocks = brief_blocks(view)
            # The briefs join the cache key, composed inside `item_id` the way
            # RefChecker's stages are and the critic's first pass is,
            # so `client.cache_key` is untouched and no pre-existing key moves.
            # Without it, re-generating the briefs would silently re-serve verdicts
            # written about different briefs — a permanently cached stale answer, looking
            # exactly like the arm being reassuringly stable.
            call_item_id = brief_cache_item_id(
                item["item_id"], brief_fingerprint(extra_blocks))
        elif extra_blocks is not None:
            # The first pass joins the cache key, composed inside `item_id` the
            # way RefChecker's stages are, so `client.cache_key` is untouched
            # and no pre-existing key moves. Without it, re-pairing against a
            # different `AR` run would silently re-serve critic answers written about
            # a different audit record — a permanently cached stale answer, looking exactly
            # like the critic being reassuringly stable.
            call_item_id = cache_item_id(
                item["item_id"], first_pass_fingerprint(extra_blocks))
        # Condition GR renders through its own prompt set, whose
        # signature has no `evidence` parameter at all: the graph replaces the
        # document, and a render path that could still accept the source text would
        # make that a convention rather than a property. `graph_store` is None on
        # every other condition, so this branch is not entered and the render call
        # below is byte-for-byte the one it has always been.
        graph_v = None
        mvkg_graph = None
        if graph_store is not None:
            graph_v = graph_view(item, graph_store, **graph_address,
                                 projection=graph_projection)
            # The graph joins the cache key, composed inside `item_id` the way
            # RefChecker's stages are, the critic's first pass is and
            # the briefs are, so `client.cache_key` is untouched and no
            # pre-existing key moves. Without it, re-generating the graphs would
            # silently re-serve verdicts written about different graphs — a permanently
            # cached stale answer, looking exactly like the arm being reassuringly stable.
            # The fingerprint digests the rendered block, so the lean
            # and full views of one stored graph address differently by
            # construction — a GD verdict can never be served to a GR request or
            # the reverse, on top of the condition and the prompt hash differing.
            call_item_id = graph_cache_item_id(
                item["item_id"], graph_v.fingerprint)
            if graph_shows_document:
                messages = graph_prompts.render(
                    graph=graph_v.rendered,
                    evidence=item["evidence"],
                    candidate=item["candidate"],
                    query=item["query"],
                )
            else:
                messages = graph_prompts.render(
                    graph=graph_v.rendered,
                    candidate=item["candidate"],
                    query=item["query"],
                )
        elif mvkg_store is not None:
            # The graph of this statement's document only, beside that document. It joins the
            # cache key as `#mg:<hex>` (as `#gr:` / `#br:` / `#ac:` do), so `client.cache_key` is
            # untouched and a changed graph can never be served a verdict written about the old one.
            mvkg_graph = mvkg_by_item[item["item_id"]]
            messages, call_item_id = mvkg_judge_request(item, mvkg_graph, mvkg_prompts)
        elif critic_tool is not None and critic_view is None and item["item_id"] in skip_set:
            # A skipped critic statement with no first pass: nothing to render, and
            # `_fetch` records the skip before any call.
            messages = None
        else:
            messages = prompt_set.render(
                evidence=item["evidence"],
                candidate=item["candidate"],
                query=item["query"],
                extra=extra_blocks,
            )
        return {"messages": messages, "call_item_id": call_item_id,
                "item_id": item["item_id"],
                "critic_view": critic_view, "view": view, "graph_v": graph_v,
                "mvkg_graph": mvkg_graph,
                # The turn's start through its document, shared by every statement about it.
                # On MGN through the document's graph too, which follows it and is as shared.
                "cache_prefix": (document_prefix(messages, mvkg_cached_through(mvkg_graph)
                                                 if mvkg_graph is not None else item.get("evidence"))
                                 if caches_documents else None)}

    def _fetch(call_client: OpenRouterClient,
               prep: dict[str, Any]) -> tuple[Any, Any, int]:
        """The one part of an item that runs on a worker thread under ``--workers``."""
        # `--skip-item`: a statement known to get stuck is recorded as a time-limit
        # skip without a call — the same missing-data row the per-statement limit writes.
        if prep["item_id"] in skip_set:
            raise ItemTimeLimitExceeded(
                f"{prep['item_id']}: skipped on instruction, without a call (--skip-item): "
                f"it ran far past the time limit on earlier attempts.")
        # `--defer-item`: set aside on the first pass, without a call. Once the run
        # loop has set it aside (`_asked_again`), its second pass makes the real call.
        if prep["item_id"] in defer_set and prep["item_id"] not in _asked_again:
            raise ItemTimeLimitExceeded(
                f"{prep['item_id']}: set aside on instruction, without a call "
                f"(--defer-item): asked after every other statement.")
        return _call_with_truncation_retry(
            call_client,
            item_id=prep["call_item_id"],
            messages=prep["messages"],
            condition=condition,
            sub_condition=sub_condition,
            prompt_sha256=prompt_sha256,
            sub=sub,
            # At most one of these is ever non-None: AR, AC and UN are
            # mutually exclusive conditions, refused against each other by
            # `--condition`'s single choice. Ordered so a future overlap fails
            # loudly at the gate rather than silently here.
            tool=(rationale_tool if rationale_tool is not None
                  else critic_tool if critic_tool is not None
                  else unsure_tool),
            # None on every condition but UN, so `schema_for_tool`
            # returns the shared singleton by identity, exactly as before.
            verdict_values=(UNSURE_VALUES if unsure_tool is not None else None),
            cache_prefix=prep.get("cache_prefix"),
        )

    #: --workers > 1 only. Every item's call is submitted up front, in item order, to a
    #: pool of `workers` threads, each holding its own client (`_worker_clients`). The
    #: loop below still walks the items in order and waits on each item's future in turn,
    #: so rows, sidecars, progress marks and the consecutive-failure breaker all see
    #: exactly the order a sequential run produces. Queued calls keep every worker busy
    #: while the loop waits on a slow item.
    executor: ThreadPoolExecutor | None = None
    futures: list[Future] | None = None
    prepared: list[dict[str, Any]] | None = None
    worker_clients: list[OpenRouterClient] = []
    _marker_written: list[bool] = []

    def _mark_all_sent() -> None:
        """`--all-sent-marker`: every item's call has now been sent (or served from
        cache). Written once; a driver watching for it can start the next half while this
        run still waits on its slowest answers. "Sent" means sent once: a statement set
        aside at the time limit is asked again after this marker."""
        if all_sent_marker is None or _marker_written:
            return
        _marker_written.append(True)
        all_sent_marker.parent.mkdir(parents=True, exist_ok=True)
        all_sent_marker.write_text(
            f"{run_id} {datetime.now(timezone.utc):%Y-%m-%dT%H:%M:%SZ}\n", encoding="utf-8")
        print(f"\n(all {len(items)} items sent — wrote {all_sent_marker})", flush=True)

    if workers > 1:
        hydrated = list(hydrated)
        worker_clients = _worker_clients(
            spec, cache_dir=cache_dir, daily_budget=daily_budget, workers=workers,
            min_interval_s=client.min_interval_s,
            stop_at_utilization=stop_at_utilization,
            account_label=_account_label(cli_auth),
            spend_guard=spend_guard)
        for worker in worker_clients:
            worker.item_time_limit_s = spec.item_time_limit_s     # as above
        _thread_client = threading.local()
        _unassigned = list(worker_clients)
        _assign_lock = threading.Lock()
        #: The first whole-run stop any worker hit. Once set, calls still queued are not
        #: sent: they sit after the stopping item, so the loop below never writes them,
        #: and on a spent subscription window each would be one more failed CLI launch.
        _whole_run_stop: list[BaseException] = []

        def _assign_client() -> None:
            with _assign_lock:
                _thread_client.client = _unassigned.pop()

        _n_sent = [0]

        def _fetch_on_worker(prep: dict[str, Any]) -> tuple[Any, Any, int]:
            if _whole_run_stop:
                raise _whole_run_stop[0]
            with _assign_lock:
                _n_sent[0] += 1
                last_one = _n_sent[0] == len(prepared)
            if last_one:
                _mark_all_sent()
            try:
                return _fetch(_thread_client.client, prep)
            except (DailyQuotaExhausted, FatalAPIError) as exc:
                with _assign_lock:
                    if not _whole_run_stop:
                        _whole_run_stop.append(exc)
                raise

        def _score_on_worker(item: dict[str, Any]) -> Any:
            """The wrapper under --workers: a worker takes a whole item — its
            extraction, then every check call, in order, on that worker's own client — so
            the dependent calls inside one item stay sequential and only separate items
            overlap. Raises exactly what the inline `score_item` call would."""
            if _whole_run_stop:
                raise _whole_run_stop[0]
            with _assign_lock:
                _n_sent[0] += 1
                last_one = _n_sent[0] == len(hydrated)
            if last_one:
                _mark_all_sent()
            try:
                return score_item(
                    _thread_client.client, item=item, sub=sub, prompts=rc_prompts,
                    config=rc_config, condition=condition,
                    aids=aids_by_item[item["item_id"]] if check_aids else None)
            except (DailyQuotaExhausted, FatalAPIError) as exc:
                with _assign_lock:
                    if not _whole_run_stop:
                        _whole_run_stop.append(exc)
                raise

        if rc_config is None:
            prepared = [_prepare(item) for item in hydrated]
        executor = ThreadPoolExecutor(max_workers=workers, thread_name_prefix="call",
                                      initializer=_assign_client)
        # One future per item, indexed by item position (`futures[index - 1]`) on both
        # paths: the direct path's set-aside replaces an item's future in place.
        # On the direct path the statements sharing a document go to one worker, in turn
        # (`submit_by_document`); without a document prefix every item is its own group.
        futures = ([executor.submit(_score_on_worker, item) for item in hydrated]
                   if rc_config is not None else
                   submit_by_document(executor, prepared, _fetch_on_worker))
        print(f"\ncalling... ({workers} calls in flight at most, one client each; "
              f"each waits >={worker_clients[0].min_interval_s:g} s between its own "
              f"calls)")
    else:
        print(f"\ncalling... (pacing at <=20 req/min; ~{len(items) * 3.2 / 60:.1f} min)")
    # A work list rather than a plain enumerate, so a statement set
    # aside at the time limit (or by --defer-item) can be appended and asked once more
    # after every other statement. Nothing is appended otherwise, so a run without a
    # set-aside walks exactly the items, in exactly the order, it always did.
    work = list(enumerate(hydrated, start=1))
    first_pass = len(work)
    position = 0
    try:
        while position < len(work):
            index, item = work[position]
            position += 1
            if position == first_pass + 1:
                print(f"\nasking {len(work) - first_pass} set-aside statement(s) once more, "
                      f"after all the others: ", end="", flush=True)
            if rc_config is not None:
                outcome = None
                client_error: ClientError | None = None
                item_aids = aids_by_item[item["item_id"]] if check_aids else None
                if futures is None and index == len(items):
                    _mark_all_sent()
                try:
                    # Under --workers the whole item was submitted up front (see
                    # `_score_on_worker`); its future re-raises exactly what the inline
                    # call would have raised, so the handlers below serve both paths.
                    if futures is not None:
                        outcome = futures[index - 1].result()
                    else:
                        outcome = score_item(
                            client, item=item, sub=sub, prompts=rc_prompts,
                            config=rc_config, condition=condition, aids=item_aids,
                        )
                # DailyQuotaExhausted / FatalAPIError propagate from inside
                # the tree and are caught outside this loop, so an item interrupted
                # mid-tree is abandoned unwritten and re-attempted on the next invocation. Its
                # completed calls are cached, so the retry pays only for the remainder.
                # A half-recorded item is never written.
                except (DailyQuotaExhausted, FatalAPIError):
                    raise
                except ClientError as exc:
                    # Per item and non-fatal, exactly as on the direct arm.
                    logger.error("giving up on %s: %s", item["item_id"], exc)
                    client_error = exc
                if outcome is None:
                    record = _refchecker_client_error_record(
                        item, client_error, condition, sub_condition, spec.key)
                    # The consecutive-failure circuit breaker, on the wrapper path too. The two error
                    # paths must not diverge: the wrapper turns one item into several
                    # calls, so a systemic failure burns retries here faster, not slower.
                    consecutive_client_errors += 1
                    if consecutive_client_errors >= MAX_CONSECUTIVE_CLIENT_ERRORS:
                        raise DailyQuotaExhausted(
                            f"{consecutive_client_errors} consecutive items failed after "
                            f"exhausting their retries — a systemic condition, not that "
                            f"many unlucky items. Stopping rather than recording a "
                            f"parse_failure for every remaining item. Last error: "
                            f"{str(client_error)[:200]}"
                        ) from client_error
                else:
                    consecutive_client_errors = 0
                    rc_total_calls += outcome.n_calls
                    record = _refchecker_record(
                        item, outcome, condition, sub_condition, spec.key)
                if item_aids is not None:
                    # Reading aids: statuses, sizes and a digest — never brief or graph text.
                    record.update(item_aids.row_extras())
                records.append(record)
                with open(predictions_path, "a", encoding="utf-8") as handle:
                    handle.write(json.dumps(record, sort_keys=True) + "\n")
                if outcome is not None:
                    n_claim_records += _write_claims(claims_path, item, outcome,
                                                     claim_format)
                    n_traces += _write_refchecker_chains(
                        reasoning_path, item, outcome, sub_condition)
                print("E" if outcome is None else
                      ("c" if record["from_cache"] else
                       ("." if outcome.ok else "F")), end="", flush=True)
                if index % 40 == 0:
                    print(f"  {index}/{len(items)}")
                continue
            # The prompt, the cache address and the row's annotation views — built here
            # on the sequential path, exactly where they always were, or up front under
            # --workers (see `_prepare`).
            prep = prepared[index - 1] if prepared is not None else _prepare(item)
            critic_view, view, graph_v = prep["critic_view"], prep["view"], prep["graph_v"]
            mvkg_graph = prep["mvkg_graph"]
            try:
                # Under --workers the call was submitted up front; waiting on this item's
                # own future re-raises exactly what the sequential call would have raised,
                # so the handlers below are shared by both paths.
                if futures is not None:
                    result, parsed, n_trunc = futures[index - 1].result()
                else:
                    if index == len(items):
                        _mark_all_sent()
                    result, parsed, n_trunc = _fetch(client, prep)
                truncation_retries += n_trunc
            except (DailyQuotaExhausted, FatalAPIError):
                # Whole-run conditions: the day is spent, or the key is bad. Re-raise to
                # the outer handler, which stops cleanly and leaves the run resumable.
                raise
            except ClientError as exc:
                # A statement that gets no answer within the time limit is marked, the
                # run moves on to the other statements, and the statement is retried at
                # the end; if it still does not finish, it is marked as failed. A first
                # miss under the model's
                # `retry_time_limited`, or a `--defer-item`, is set aside: no row yet, the
                # run moves on, and the statement is queued once more behind every other
                # one. A second miss falls through to the ordinary row below and is final.
                # A `--skip-item` is never set aside — that instruction is "do not ask
                # again" — and nothing is set aside twice.
                if (isinstance(exc, ItemTimeLimitExceeded)
                        and item["item_id"] not in _asked_again
                        and item["item_id"] not in skip_set
                        and (spec.retry_time_limited or item["item_id"] in defer_set)):
                    instructed = item["item_id"] in defer_set
                    _asked_again.add(item["item_id"])
                    if futures is not None:
                        # Queued behind every call already submitted, so it is sent only
                        # after all the other statements have been.
                        futures[index - 1] = executor.submit(_fetch_on_worker, prep)
                    work.append((index, item))
                    if not instructed:
                        logger.warning("set aside %s: %s — asked once more after all the "
                                       "other statements", item["item_id"], exc)
                    print("T", end="", flush=True)
                    # An instruction is evidence of nothing. A real miss still counts
                    # toward the consecutive-failure breaker: an endpoint that answers nobody must stop the
                    # run, not set aside every statement one time limit at a time.
                    if not instructed:
                        consecutive_client_errors += 1
                        if consecutive_client_errors >= MAX_CONSECUTIVE_CLIENT_ERRORS:
                            raise DailyQuotaExhausted(
                                f"{consecutive_client_errors} consecutive statements failed "
                                f"or got no answer within the time limit — the endpoint is "
                                f"not answering, so the run stops rather than set aside "
                                f"every remaining statement. Re-invoke to resume. Last "
                                f"error: {str(exc)[:200]}"
                            ) from exc
                    continue
                # One item exhausted its retries — a timeout at the derived ceiling, or
                # five failed attempts. Record it as a parse_failure: letting the exception
                # propagate out of `run` would kill the loop, so item 1 of 300 could end the
                # run and leave the remaining 299 unattempted. Under `reasoning_max` the timeout
                # ceiling is ~46 min, which makes this far more likely than it was for
                # `direct`. Record the failure, keep going; a stratum above 5% is
                # already void, so a real problem still surfaces rather than hiding.
                logger.error("giving up on %s: %s", item["item_id"], exc)
                records.append({
                    "item_id": item["item_id"],
                    "benchmark": item["benchmark"],
                    "cluster_id": item["cluster_id"],
                    "gold_3class": item["gold_3class"],
                    "pred_3class": PARSE_FAILURE,
                    "parse_status": "client_error",
                    "parse_detail": str(exc)[:300],
                    # A statement skipped at the time limit is its own kind, so
                    # skips can be counted beside every result.
                    "failure_kind": ("time_limit" if isinstance(exc, ItemTimeLimitExceeded)
                                     else "client_error"),
                    "truncated": False,
                    "prompt_condition": condition,
                    "sub_condition": sub_condition,
                    "model": spec.key,
                    "provider": None,
                    "upstream_error": None,
                    "client_error": str(exc)[:300],
                    "finish_reason": None,
                    "has_tool_call": False,
                    "content_chars": 0,
                    "reasoning_chars": 0,
                    "thinking_blocks": 0,
                    "reasoning_tokens": None,
                    "completion_tokens": None,
                    "prompt_tokens": None,
                    "from_cache": False,
                })
                if item["item_id"] in _asked_again:      # a second miss
                    records[-1]["set_aside"] = ("defer_item" if item["item_id"] in defer_set
                                                else "time_limit")
                with open(predictions_path, "a", encoding="utf-8") as handle:
                    handle.write(json.dumps(records[-1], sort_keys=True) + "\n")
                print("E", end="", flush=True)
                # Circuit breaker. Per-item tolerance is right for one bad
                # item and catastrophic for a systemic condition: a spent allowance, a
                # revoked credential, a dead network. Without this, a 600-item run that
                # hits a wall at item 100 records 500 `parse_failure` rows the detector
                # never produced, and the 5% void rule then voids the arm on evidence
                # the error path manufactured.
                #
                # The client stops cleanly on a recognised exhaustion message. This is the
                # backstop for an unrecognised one — the wording is undocumented for some
                # subscription plans and has never been observed live, so it must not be the only
                # thing standing between a small window and a corrupted predictions file.
                consecutive_client_errors += 1
                if consecutive_client_errors >= MAX_CONSECUTIVE_CLIENT_ERRORS:
                    raise DailyQuotaExhausted(
                        f"{consecutive_client_errors} consecutive items failed after "
                        f"exhausting their retries — this is a systemic condition (a "
                        f"spent allowance, an expired credential, or a dead network), "
                        f"not {consecutive_client_errors} unlucky items. Stopping "
                        f"rather than recording a parse_failure for every remaining "
                        f"item. Last error: {str(exc)[:200]}"
                    ) from exc
                continue
            consecutive_client_errors = 0
            usage = extract_usage(result.body)

            record = {
                "item_id": item["item_id"],
                "benchmark": item["benchmark"],
                "cluster_id": item["cluster_id"],
                "gold_3class": item["gold_3class"],
                "pred_3class": parsed.verdict if parsed.ok else PARSE_FAILURE,
                "parse_status": parsed.status,
                "parse_detail": parsed.detail,
                # Truncation and schema failure are two counters, never one. A run
                # that is 4% truncated needs a bigger ceiling; a run that is 4%
                # schema-failed needs a different detector. Summing them hides which.
                # A refusal (Anthropic route only) is a third kind, also never summed.
                "failure_kind": parsed.failure_kind,
                "truncated": was_truncated(result.body),
                "prompt_condition": condition,
                "sub_condition": sub_condition,
                "model": spec.key,
                "provider": extract_provider(result.body),
                # OpenRouter can return HTTP 200 with an upstream error object. The
                # client now retries those, so one reaching here means every retry
                # failed — infrastructure, not the detector. Kept distinct so it does
                # not read as truncation or as the tool schema failing to bind.
                "upstream_error": str(result.body.get("error"))[:300]
                if isinstance(result.body, dict) and result.body.get("error") else None,
                # The shape-dispatching accessors reproduce the historical inline reads
                # byte-for-byte on OpenAI-shaped bodies, and read stop_reason / typed
                # blocks on Anthropic ones (see src/parse.py).
                "finish_reason": finish_reason_of(result.body),
                "has_tool_call": has_tool_call(result.body),
                "content_chars": len(content_text(result.body)),
                # On a Sonnet arm this measures a summary, not a verbatim chain —
                # not comparable across routes.
                "reasoning_chars": len(reasoning_text(result.body)),
                # The thinking-presence signal on the Anthropic route, where usage has
                # no reasoning-token field and summaries can be empty. Always 0 on
                # OpenRouter bodies.
                "thinking_blocks": count_thinking_blocks(result.body),
                "reasoning_tokens": usage.get("reasoning_tokens"),
                "completion_tokens": usage.get("completion_tokens"),
                "prompt_tokens": usage.get("prompt_tokens"),
                "from_cache": result.from_cache,
            }

            # --- condition AR: the audit record --------------------------------------
            # Read after the verdict is parsed and never as part of parsing it. The
            # verdict path is untouched: `parse_response` reads only `verdict`, and the
            # content-regex fallback is already disabled on every thinking arm,
            # so nothing here can become a label.
            if rationale_tool is not None:
                tool_input, n_tool_blocks = tool_input_of(
                    result.body, _response_tool_name(client.spec, rationale_tool),
                    unwrap_key=unwrap_key_for(rationale_tool))
                audit = audit_record_from_input(tool_input)
                record.update(prediction_extras(
                    audit, record["pred_3class"],
                    emitted_key_order=list(tool_input or {}),
                    # Checks the quoted spans against the source the model actually saw.
                    # `item` is hydrated, so the text is in hand here and nowhere later.
                    evidence=item.get("evidence"),
                ))
                if audit:
                    rationales_path.parent.mkdir(parents=True, exist_ok=True)
                    with open(rationales_path, "a", encoding="utf-8") as handle:
                        handle.write(json.dumps(rationale_sidecar_record(
                            item=item, record=audit,
                            verdict=record["pred_3class"],
                            sub_condition=sub_condition,
                            prompt_condition=condition,
                            # The order the model actually emitted, straight off the
                            # decoded input — `json.loads` preserves it. This is what
                            # turns "the schema puts verdict last" from an assumption
                            # into a measurement.
                            emitted_key_order=list(tool_input or {}),
                            n_tool_use_blocks=n_tool_blocks,
                            n_thinking_blocks=record["thinking_blocks"],
                        ), ensure_ascii=False, sort_keys=True) + "\n")
                    n_rationales += 1

            # --- condition AC: the critic's decision ----------------------------------
            # Read after the verdict is parsed and never as part of parsing it, exactly
            # as the audit record is. `verdict` is the answer on this arm too — the
            # boolean is a measurement beside it, never a second route to a label, so
            # `parse_response` needed no change at all.
            if critic_tool is not None and critic_view is not None:
                tool_input, n_tool_blocks = tool_input_of(
                    result.body, _response_tool_name(client.spec, critic_tool),
                    unwrap_key=unwrap_key_for(critic_tool))
                record.update(critic_prediction_extras(
                    critic_view, record["pred_3class"],
                    tool_input=tool_input,
                    emitted_key_order=list(tool_input or {}),
                    n_tool_use_blocks=n_tool_blocks,
                ))

            # --- condition UN: this row was judged with a fourth option available ---
            # Two fields, and only on this condition, so no other arm's rows gain a
            # key. `unsure_offered` looks redundant beside `prompt_condition` and is not:
            # a row scored `not_mentioned` here was chosen with an escape hatch
            # available, and the same value on a condition-A row was chosen without one.
            # Those are different facts, and the distinction has to survive being read
            # out of a predictions file with no manifest to hand.
            if unsure_tool is not None:
                record.update(unsure_prediction_extras(record["pred_3class"]))

            # --- condition BR: which briefs this row was judged with -------------------
            # Counts, hashes and a path — no brief text and no source text — so unlike
            # the audit record this arm needs no gitignored prediction sidecar and
            # the whole of its committed output is safe under either licence. The digests
            # are what make a row traceable back to the exact two briefs it saw.
            if view is not None:
                record.update(brief_prediction_extras(
                    view, store_path=briefs,
                    evidence_prompt_sha256=(
                        brief_prompts[EVIDENCE_KIND].prompt_sha256),
                    claim_prompt_sha256=brief_prompts[CLAIM_KIND].prompt_sha256,
                ))

            # --- graph conditions: which graph this row was judged against -------------
            # Counts, hashes and a path — no graph text and no source text — so like
            # condition BR this arm needs no gitignored prediction sidecar and the whole
            # of its committed output is safe under either licence. The digests are what
            # make a row traceable back to the exact graph it saw.
            if graph_v is not None:
                record.update(graph_prediction_extras(
                    graph_v, store_path=graphs,
                    prompt_sha256=graph_address["prompt_sha256"],
                    tool_schema_sha=graph_address["tool_schema_sha"],
                ))

            # --- condition MGN: which MVKG graph this row was judged with ---------------
            # Ids, a hash and a count — never graph text — so the committed row stays licence-safe.
            if mvkg_graph is not None:
                record.update(mvkg_prediction_extras(mvkg_graph, store_path=mvkg_graphs))

            # Answered on the second ask, after being set aside. Only
            # these rows gain the key, so every other row is byte-identical to before.
            if item["item_id"] in _asked_again:
                record["set_aside"] = ("defer_item" if item["item_id"] in defer_set
                                       else "time_limit")
            records.append(record)
            with open(predictions_path, "a", encoding="utf-8") as handle:
                handle.write(json.dumps(record, sort_keys=True) + "\n")

            # Persist the chain of thought whenever there is one, so the *reasons* for a
            # verdict stay auditable after the run. Written as we go, like predictions,
            # so a Ctrl-C loses nothing. `reasoning_details` is kept alongside the plain
            # text because providers put signatures and multi-part blocks there that the
            # flattened string drops.
            # `--no-reasoning-sidecar` skips only the file: the model still does the
            # thinking, and whether it did can still be checked from the thinking tokens
            # it used, so the chain itself need not be recorded.
            #
            # It deliberately does not touch the request. The arm still sends
            # ``{"effort": "max", "exclude": false}``, so the chain is still generated
            # and still returned; we simply stop persisting the text. Setting
            # ``exclude: true`` instead would change what the arm is, and this arm has
            # to stay byte-comparable with the condition-A `reasoning_max` baselines it
            # is measured against. Both thinking signals survive on every prediction
            # row either way — `reasoning_tokens` (billed, the main check) and
            # `reasoning_chars` (length of the returned chain), so the reasoning-off check is
            # answered exactly as before.
            chain = reasoning_text(result.body)
            if chain and write_reasoning_sidecar:
                message_obj = (result.body.get("choices") or [{}])[0].get("message") or {}
                reasoning_path.parent.mkdir(parents=True, exist_ok=True)
                with open(reasoning_path, "a", encoding="utf-8") as handle:
                    handle.write(json.dumps({
                        "item_id": item["item_id"],
                        "benchmark": item["benchmark"],
                        "gold_3class": item["gold_3class"],
                        "pred_3class": record["pred_3class"],
                        # None when the item was never scored — a declared
                        # `unsure` is not a wrong answer, and neither is a parse failure.
                        "correct": _correct_flag(record["pred_3class"],
                                                 item["gold_3class"],
                                                 item.get("gold_binary")),
                        "sub_condition": sub_condition,
                        "reasoning": chain,
                        "reasoning_details": message_obj.get("reasoning_details"),
                        "reasoning_tokens": record["reasoning_tokens"],
                        "completion_tokens": record["completion_tokens"],
                        "finish_reason": record["finish_reason"],
                    }, ensure_ascii=False, sort_keys=True) + "\n")
                n_traces += 1

            mark = "c" if result.from_cache else ("." if parsed.ok else "F")
            print(mark, end="", flush=True)
            if index % 40 == 0 and position <= first_pass:
                print(f"  {index}/{len(items)}")
    # A stop does not return here, before the bookkeeping below: a run that stopped
    # on a spent allowance would leave a manifest still holding its pre-run values:
    # no token totals, no usage record, no gate answers, n_calls unset. On a route
    # whose limits are expected to bite mid-run (a subscription's rolling window), that is
    # the common case, not the rare one. Record the reason and fall through; the exit
    # code is applied at the end.
    except (DailyQuotaExhausted, FatalAPIError) as exc:
        stopped_early = exc
        print(f"\n\nSTOPPED: {exc}")
        print(f"{len(records)} of {len(items)} item(s) completed and written to "
              f"{predictions_path}.")
    except KeyboardInterrupt:
        stopped_early = KeyboardInterrupt()
        print(f"\n\ninterrupted; {len(records)} predictions written to "
              f"{predictions_path}. Re-invoke to resume from cache.")
    finally:
        # --workers. On a stop, calls still queued are cancelled — none of them has
        # been sent. Calls already in flight cannot be cancelled; they are waited for so
        # their answers land in the cache, and a resume serves them for free. They are
        # not written as rows here: the row order stops where the run stopped.
        if executor is not None:
            for future in futures or []:
                future.cancel()
            in_flight = sum(1 for future in futures or [] if future.running())
            if in_flight:
                print(f"\nwaiting for {in_flight} in-flight call(s) to finish; their "
                      f"answers are cached for the resume")
            executor.shutdown(wait=True)
            _merge_worker_stats(client, worker_clients)
    print()

    # --- bookkeeping ----------------------------------------------------------------
    # A set-aside statement's row was written when it was finally
    # answered: last, out of item order. Put the file back in item order, so it is laid
    # out exactly as a run without a set-aside would be. Rows are joined on item_id, but
    # the cluster bootstrap meets clusters in row order, so the order moves the intervals.
    if _asked_again and records:
        _order = {it["item_id"]: n for n, it in enumerate(hydrated)}
        records.sort(key=lambda r: _order.get(r["item_id"], len(_order)))
        write_text_retry(predictions_path, "".join(
            json.dumps(r, sort_keys=True) + "\n" for r in records))
    manifest.n_calls = client.stats.calls
    manifest.n_cached = client.stats.cached
    manifest.n_retries = client.stats.retries
    manifest.n_parse_failures = sum(1 for r in records
                                    if r["pred_3class"] == PARSE_FAILURE)
    manifest.n_truncated = sum(1 for r in records
                               if r.get("failure_kind") == TRUNCATED)
    manifest.n_schema_failures = sum(1 for r in records
                                     if r.get("failure_kind") == SCHEMA_FAILURE)
    manifest.n_refusals = sum(1 for r in records
                              if r.get("failure_kind") == REFUSAL)
    manifest.n_time_limit_skips = sum(1 for r in records
                                      if r.get("failure_kind") == "time_limit")
    manifest.n_time_limit_set_aside = len(_asked_again)
    manifest.n_time_limit_recovered = sum(
        1 for r in records if r.get("set_aside") and r["pred_3class"] != PARSE_FAILURE)
    if _asked_again:
        manifest.notes.append(
            f"{len(_asked_again)} statement(s) set aside — at the time limit or by "
            f"--defer-item — and asked once more after all the others, "
            f"{manifest.n_time_limit_recovered} answered then; rows put back in item "
            f"order: {', '.join(sorted(_asked_again))}")
    # Condition UN's third bucket, and deliberately not inside `n_parse_failures` — unlike
    # `n_refusals`, which is, because a refusal produced no usable answer. An `unsure` is
    # a successful forced tool call whose value is inside the enum condition UN sent, so
    # counting it as a parse failure would void the arm under the 5% rule on evidence
    # the error path invented. 0 on every other condition.
    manifest.n_unsure = sum(1 for r in records if r["pred_3class"] == UNSURE)
    manifest.n_truncation_retries = truncation_retries
    # `calls_per_item` is 1.0 on every arm without the RefChecker wrapper, which is exactly why T9's
    # `calls` column has always doubled as "items scored". Recording it makes that
    # reading explicit instead of implicit, and makes it obviously wrong to carry over
    # to a wrapper run at ~3.5.
    manifest.calls_per_item = (
        round(rc_total_calls / len(records), 3) if rc_config is not None and records
        else (1.0 if rc_config is None else None)
    )
    if rc_config is not None:
        # Two kinds, never summed — into each other, into truncation, or into schema
        # failures. `abstain` is the extractor declining; `extraction_parse_failure` is
        # prose that yielded no triplet. Neither is ever `not_mentioned`.
        manifest.n_abstain = sum(1 for r in records
                                 if r.get("failure_kind") == ABSTAIN_KIND)
        manifest.n_extraction_parse_failures = sum(
            1 for r in records if r.get("failure_kind") == EXTRACTION_PARSE_FAILURE)
        manifest.n_recovered_by_contradiction = sum(
            1 for r in records if r.get("recovered_by_contradiction"))
        # Cost and benefit, never one number. Retries spent counts calls whether or not
        # they worked; rescued counts items the re-call turned into claims.
        manifest.n_empty_extraction_retries = sum(
            r.get("n_extraction_retries") or 0 for r in records)
        manifest.n_rescued_by_extraction_retry = sum(
            1 for r in records if r.get("rescued_by_extraction_retry"))
        # The wrapper has its own truncation-retry helper, so the loop below never sees
        # those, and without this `n_truncation_retries` reads 0 on a run that logged
        # some (they once cost ~43% of a run's wall clock). Add them here or the counter lies.
        manifest.n_truncation_retries += sum(
            r.get("n_truncation_retries") or 0 for r in records)
        # The 5% rule is about items; this is the per-call denominator's numerator,
        # kept alongside so the two rates can never be confused for one another.
        manifest.n_call_parse_failures = sum(
            r.get("n_triplets_failed", 0) or 0 for r in records)
    manifest.tokens_in = sum(r["prompt_tokens"] or 0 for r in records)
    manifest.tokens_out = sum(r["completion_tokens"] or 0 for r in records)
    manifest.reasoning_tokens = sum(r["reasoning_tokens"] or 0 for r in records)
    # The subscription route also accounts the Haiku side-call and separates
    # fresh consumption from cached replay. `usage_report` exists only on that client.
    if hasattr(client, "usage_report"):
        manifest.cli_usage = client.usage_report()
    # The direct API routes: billed tokens and dollars, fresh vs total, and the spend cap —
    # every worker's ledger already folded in by `_merge_worker_stats`. A driver sums the fresh
    # dollars of a run's manifests into the next process's --spent-usd (src.api_limits --spent).
    if hasattr(client, "api_usage_report"):
        manifest.api_usage = client.api_usage_report()
    manifest.providers_observed = sorted(client.stats.providers)
    manifest.finished_utc = datetime.now(timezone.utc).isoformat()

    print(f"\ncalls={manifest.n_calls} cached={manifest.n_cached} "
          f"retries={manifest.n_retries} timeouts={client.stats.timeouts} "
          f"parse_failures={manifest.n_parse_failures}")
    if spec.item_time_limit_s is not None:
        print(f"  time-limit skips: {manifest.n_time_limit_skips} (missing data, "
              f"inside parse_failures; report beside every result)")
    if manifest.n_time_limit_set_aside:
        print(f"  set aside and asked once more after all the others: "
              f"{manifest.n_time_limit_set_aside} — answered then: "
              f"{manifest.n_time_limit_recovered}.")
    print(f"  of the parse failures: truncated={manifest.n_truncated} "
          f"schema={manifest.n_schema_failures}   "
          f"(re-calls spent on truncation: {manifest.n_truncation_retries})")
    if manifest.n_refusals and spec.provider_api == "openai":
        # The OpenAI route's own wording: the refusal arrives as the reply's `refusal` part (or
        # a content_filter stop), and like every refusal it was cached and is never re-asked.
        print(f"  ⚠️  refusals: {manifest.n_refusals} — the model refused these items "
              f"(OpenAI route). Counted separately from truncation and schema failures; "
              f"never a label, never re-asked. Items are benign, so a non-trivial rate is "
              f"worth reporting.")
        manifest.notes.append(
            f"{manifest.n_refusals} refusal(s): a refusal reply (or a content_filter stop) "
            f"on the OpenAI route. Excluded from metrics, counted separately from every "
            f"other failure kind, never a label."
        )
    elif manifest.n_refusals:
        print(f"  ⚠️  refusals: {manifest.n_refusals} — the safety classifiers "
              f"declined these items (Anthropic route). Counted separately from "
              f"truncation and schema failures; never a label. Items are benign, so "
              f"a non-trivial rate is worth reporting.")
        manifest.notes.append(
            f"{manifest.n_refusals} refusal(s): stop_reason='refusal' on the "
            f"Anthropic route. Excluded from metrics, counted separately from every "
            f"other failure kind, never a label."
        )
    if manifest.n_unsure:
        # Said here, in the run's own output, because it is the caveat that governs
        # every table this arm produces and it must not first appear in a footnote.
        print(f"  ⭐ DECLARED unsure: {manifest.n_unsure} / {len(records)} "
              f"({manifest.n_unsure / len(records):.1%}) — condition "
              f"{UNSURE_CONDITION}'s third bucket. NOT a parse failure and NOT a "
              f"label: excluded from every metric, reported as its own rate, never "
              f"mapped onto not_mentioned.")
        print(f"     ⚠️  so this arm's balanced accuracy is computed on "
              f"{len(records) - manifest.n_unsure} SELF-SELECTED items, not "
              f"{len(records)}. It is NOT a like-for-like accuracy against condition A. "
              f"Run `python -m analysis.unsure_migration` — the migration is the "
              f"deliverable, the BA delta is not.")
        manifest.pilot_unsure_by_benchmark = unsure_rate_by(records, "benchmark")
        manifest.notes.append(
            f"{manifest.n_unsure} item(s) DECLARED `unsure` (condition "
            f"{UNSURE_CONDITION}). A successful forced tool call whose value is "
            f"inside the four-value enum this condition sends — never summed with the "
            f"parse failures, never mapped onto not_mentioned, excluded from every "
            f"metric denominator. Balanced accuracy here is on a SMALLER, "
            f"SELF-SELECTED set than condition A's and is not a like-for-like "
            f"comparison; see analysis/unsure_migration.py."
        )
    if manifest.n_truncated:
        manifest.notes.append(
            f"{manifest.n_truncated} item(s) lost to truncation at "
            f"max_tokens={sub.max_tokens} after {_MAX_TRUNCATION_RETRIES} retries "
            f"each. These are MISSING DATA, not labels. Raise the ceiling and re-run; "
            f"the endpoint allows up to {spec.max_completion_tokens}."
        )
        print(f"  ⚠️  raise --max-tokens: the endpoint ceiling is "
              f"{spec.max_completion_tokens:,}, this arm used {sub.max_tokens:,}")
    if client.stats.timeouts:
        manifest.notes.append(
            f"{client.stats.timeouts} request timeout(s); every attempt was billed "
            f"against the daily cap"
        )
    print(f"tokens in={manifest.tokens_in} out={manifest.tokens_out} "
          f"reasoning={manifest.reasoning_tokens}")
    if manifest.cli_usage:
        fresh = manifest.cli_usage["fresh"]
        total = manifest.cli_usage["total_including_cached"]
        # Two lines, never one: fresh is what the subscription actually gave up, total
        # is what the arm costs. A resumed run has a tiny fresh and a large total, and
        # collapsing them would hide whichever the reader needed.
        print(f"subscription usage (FRESH calls — what this run consumed):")
        print(f"    {fresh['calls']} call(s)  prompt={fresh['prompt_tokens']:,} "
              f"(of which {fresh['cache_read_tokens']:,} served from prompt cache)  "
              f"output={fresh['output_tokens']:,}")
        if fresh["side_model_tokens"]:
            # Should be unreachable: the CLI's side-model call is switched off in the child
            # environment. Surfaced as its own line rather than folded into the totals,
            # because a second model reading the source text is a licence fact before it is
            # a cost one.
            print(f"    ⛔ UNEXPECTED: {fresh['side_model_tokens']:,} token(s) went to "
                  f"{', '.join(manifest.cli_usage['side_models'])} — a SECOND model "
                  f"read the item text. A claude-haiku model means the side-call switch has "
                  f"stopped working; any other model is the CLI's fallback on a blocked "
                  f"request, and those items are recorded as refusals. Re-check "
                  f"the data licences before quoting usage or licensing.")
        if total["calls"] != fresh["calls"]:
            print(f"  arm total incl. {total['calls'] - fresh['calls']} cached replay(s): "
                  f"prompt={total['prompt_tokens']:,} output={total['output_tokens']:,} "
                  f"side={total['side_model_tokens']:,}")
        cost = manifest.cli_usage["list_price_equivalent_usd_not_billed"]
        print(f"    list-price equivalent ${cost:,.4f} — ⚠️ NOT BILLED, the "
              f"subscription is a flat fee; shown only to compare against the API route")
    for line in api_usage_lines(manifest.api_usage):
        print(line)
    print(f"providers observed: {manifest.providers_observed}")
    try:
        manifest.assert_provider_constant()
        print("provider constant across the run: OK")
    except ValueError as exc:
        print(f"WARNING: {exc}")
        manifest.notes.append(str(exc))

    if rc_config is not None:
        scored = len(records)
        print(f"\nrefchecker   : {rc_total_calls} calls over {scored} items "
              f"({manifest.calls_per_item}/item), {n_claim_records} claim record(s)")
        triplets = [r.get("n_triplets", 0) or 0 for r in records]
        if triplets:
            print(f"  triplets/item: min={min(triplets)} "
                  f"mean={sum(triplets) / len(triplets):.2f} max={max(triplets)}")
        # Reported loudly and separately, never absorbed. A non-zero abstain count
        # means extraction is failing, not that a claim was empty — and on the triplet
        # route it should be structurally impossible, since neither extraction prompt
        # offers the model the word.
        if manifest.n_abstain:
            print(f"  ⚠️  abstain: {manifest.n_abstain} — the extractor DECLINED. "
                  f"Expected 0: every item here asserts something. Never merged into "
                  f"not_mentioned, never summed into any other counter.")
            manifest.notes.append(
                f"{manifest.n_abstain} abstention(s) from the extractor. Expected 0; "
                f"treat as extraction failing, not as an empty claim.")
        if manifest.n_extraction_parse_failures:
            print(f"  ⚠️  extraction parse failures: "
                  f"{manifest.n_extraction_parse_failures} — prose came back but no "
                  f"triplet parsed out of it. Distinct from abstention.")
        if manifest.n_empty_extraction_retries:
            print(f"  {manifest.n_empty_extraction_retries} re-call(s) spent on empty "
                  f"extractions, rescuing {manifest.n_rescued_by_extraction_retry} "
                  f"item(s). These are EXTRA calls — they are included in calls/item, so "
                  f"that figure is what the run spent, not the ideal 1 + n_claims.")
        if manifest.n_recovered_by_contradiction:
            print(f"  {manifest.n_recovered_by_contradiction} item(s) kept despite an "
                  f"unresolved triplet: a resolved Contradiction determines strict_agg "
                  f"outright, so the verdict is not a guess.")
        # The 5% void rule is written about items, and an item needs every one of its
        # calls to succeed — so these two rates differ and must never be conflated.
        if rc_total_calls:
            print(f"  parse failures: {manifest.n_parse_failures}/{scored} items "
                  f"({manifest.n_parse_failures / max(scored, 1):.1%}) vs "
                  f"{manifest.n_call_parse_failures}/{rc_total_calls} calls "
                  f"({manifest.n_call_parse_failures / rc_total_calls:.1%}). "
                  f"The 5% void line applies to the ITEM rate.")
        if check_aids and manifest.check_aids is not None:
            # The reading-aid stores are read, never written; re-hashing them here is the
            # check that nothing — this run included — wrote to either while it ran.
            unchanged = {
                name: sha256_file(path) == aids_store_sha256[name]
                for name, path in (("briefs", briefs), ("summary_graphs", summary_graphs))
            }
            manifest.check_aids["stores_unchanged_at_end"] = unchanged
            print(f"  reading-aid stores byte-unchanged since the start: {unchanged}"
                  + ("" if all(unchanged.values()) else "  ⛔ A STORE CHANGED MID-RUN"))

    if pilot:
        _pilot_report(records, manifest,
                      binary_gold={i["item_id"]: i["gold_binary"] for i in items if is_binary_only(i)})

    manifest.write()
    print(f"\nmanifest updated: {manifest_path}")
    print(f"predictions      : {predictions_path}")
    # An earlier leg of this run (a stop, then this resume) goes to superseded_<date>/ by
    # itself: this file holds every statement it had. Only a leg, never a replicate or another
    # configuration: the rules are src/supersede.py's. Housekeeping, so it never fails the run.
    if records:
        try:
            moved_lines = move_superseded_by(predictions_path, manifest_path.parent)
        except Exception as exc:  # noqa: BLE001 — a failed move must not fail a finished run
            moved_lines = [f"  could not check for earlier legs ({exc}); move any by hand: "
                           f"python -m src.supersede --dry-run"]
        if moved_lines:
            print("earlier files of this configuration:")
            for line in moved_lines:
                print(line)
    if rationale_tool is not None:
        scored = len(records)
        print(f"audit records    : {rationales_path}  ({n_rationales}/{scored})")
        print("                   ⚠️  gitignored — an audit record quotes the SOURCE "
              "verbatim BY REQUIREMENT, and TRIVIA+ is CC BY-NC-ND")
        _rationale_report(records)
    if critic_tool is not None:
        print(f"first pass       : {(critic_provenance or {}).get('first_pass_run_id')}")
        print("                   ⭐ no sidecar — the critic emits a decision and a "
              "label, so its whole output is committable")
        _critic_report(records)
    if n_traces:
        print(f"reasoning chains : {reasoning_path}  ({n_traces} traces)")
        print("                   ⚠️  gitignored — traces quote source text verbatim, "
              "and TRIVIA+ is CC BY-NC-ND")
    elif not write_reasoning_sidecar:
        # Say this explicitly rather than letting the run print nothing. "No chain
        # on disk" and "the model did not think" look identical in an empty summary,
        # and they are opposite findings — the second would void the reasoning-off check. The
        # billed token count is the check that stays, so print it here.
        thought = sum(1 for r in records if (r.get("reasoning_tokens") or 0) > 0)
        print(f"reasoning chains : NOT PERSISTED — `--no-reasoning-sidecar`. The arm "
              f"still sent `exclude: false`, so the chain was generated and returned; "
              f"only the file was skipped.")
        print(f"                   thinking still verified per item: "
              f"{thought}/{len(records)} rows billed reasoning tokens "
              f"(the reasoning-off check is answered from `reasoning_tokens`, not from the file).")
    elif spec.provider_api == "claude_cli":
        # Not a defect on this route, and saying "check `exclude`" here would send
        # someone hunting a setting that does not exist. Claude Code returns thinking
        # blocks with empty text (Sonnet 5 defaults to display: "omitted" and the CLI
        # exposes no knob), so there is no chain to capture — reasoning_chars is 0 on
        # every item by construction. Block presence is still recorded, which is what
        # the reasoning-off check needs.
        print("reasoning chains : NONE — expected on this route. The Claude Code CLI "
              "returns thinking blocks with empty text, so reasoning_chars is 0 on "
              "every item. Thinking presence is still recorded per item.")
        print("                   ✅ Side effect: the CC BY-NC-ND concern about "
              "chains quoting source text does not arise here — no chain text exists.")
    elif spec.provider_api == "openai":
        # Not a defect either: the Responses API never returns the reasoning itself (a summary
        # only on request, and none is requested), so there is no chain to keep. Billed
        # `reasoning_tokens` on every row is the thinking signal here, and the reasoning-off check reads it.
        thought = sum(1 for r in records if (r.get("reasoning_tokens") or 0) > 0)
        print(f"reasoning chains : NONE — expected on the OpenAI route, which never returns the "
              f"reasoning. Thinking is verified per item from billed reasoning tokens: "
              f"{thought}/{len(records)} row(s) billed some.")
    elif sub_condition != "direct":
        print(f"reasoning chains : NONE CAPTURED — expected some under "
              f"{sub_condition!r}. Check that `exclude` is not set to true.")

    # The stop is reported last, after the manifest is complete, so the resume
    # instruction is the final thing on screen rather than scrolled away by the tables.
    if stopped_early is not None:
        done, total = len(records), len(items)
        print(f"\n{'=' * 74}")
        if isinstance(stopped_early, KeyboardInterrupt):
            print(f"INTERRUPTED at {done}/{total} items.")
        elif isinstance(stopped_early, SpendCapReached):
            # The run's own dollar cap, not a daily quota and not a spent subscription
            # window: those resume by waiting; this one resumes only with a higher cap.
            print(f"STOPPED AT THE SPEND CAP at {done}/{total} items (not a daily quota) — "
                  f"{stopped_early}")
        else:
            print(f"STOPPED EARLY at {done}/{total} items — {stopped_early}")
        print(f"{'=' * 74}")
        if isinstance(stopped_early, SpendCapReached) and spend_guard is not None:
            spent = spend_guard.spent_usd
            print(f"This process spent ${spend_guard.spent_here_usd:,.4f}; the run has spent "
                  f"${spent:,.4f} of its ${spend_guard.cap_usd:,.2f} cap in all. Nothing is "
                  f"lost: every finished statement is written and every answer is cached.")
            print(f"⛔ Do NOT re-invoke the same command: the cap counts from --spent-usd, so the "
                  f"same line would grant this run a whole new ${spend_guard.cap_usd:,.2f}. To "
                  f"continue, re-invoke with --spent-usd set to what the run has spent and a "
                  f"HIGHER --max-usd (replace {NEW_CAP_PLACEHOLDER}; it must exceed "
                  f"${spent:,.2f}):")
            print(f"\n  {_resume_command(resume_after_spend_cap(argv_for_resume, spent))}\n")
            return 1
        print("Nothing is lost. Completed items are cached, so re-invoking the SAME "
              "command\nresumes and re-calls only the missing items:")
        print(f"\n  {_resume_command(argv_for_resume)}\n")
        return 130 if isinstance(stopped_early, KeyboardInterrupt) else 1
    return 0


def _main(argv: list[str] | None = None) -> int:
    # First, before the parser is even built. `--help` prints during `parse_args`,
    # so a `configure_console()` placed after it never runs for the one command most
    # likely to be typed by someone who does not yet know how this works: help text
    # containing non-ASCII symbols raises UnicodeEncodeError on a cp1252 Windows console,
    # and `python -m src.run --help` would die with a traceback instead of printing help.
    configure_console()
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--items", default="items/items_pilot.jsonl")
    parser.add_argument(
        "--condition", default=None,
        choices=["A", RATIONALE_CONDITION, CRITIC_CONDITION, BRIEF_CONDITION,
                 GRAPH_CONDITION, GRAPH_DOC_CONDITION, GRAPH_SLIM_CONDITION,
                 GRAPH_FULL_DOC_CONDITION, UNSURE_CONDITION, LENIENT_CONDITION,
                 LENIENT_LIST_CONDITION, RATIONALE_LENIENT_CONDITION, CRITIC_LENIENT_CONDITION,
                 BRIEF_LENIENT_CONDITION, MVKG_CONDITION, "B", REFCHECKER_CONDITION],
        help="prompt condition. Defaults to 'A', or to 'RC' under "
             "--detector refchecker, whose vendored prompts are its own condition "
             "rather than a wording variant of A. ⭐ On the final matched benchmark and "
             f"its pilot it defaults to '{FB.PLAIN_CONDITION}', and the original "
             f"conditions {', '.join(sorted(FB.LENIENT_OF))} are REFUSED there unless "
             "--original-prompt is given: each runs its lenient + list version "
             f"({', '.join(f'{o} -> {n}' for o, n in sorted(FB.LENIENT_OF.items()))})"
             ". 'AR' is 'A' plus a structured AUDIT "
             "RECORD alongside the verdict — same task, extended output "
             "contract, one call per item. 'AC' is the second-pass CRITIC over an AR "
             "run: it is shown that run's verdict and audit record and decides "
             "whether the verdict was right, emitting a decision and a label and no "
             "rationale of its own. AC needs --item-ids-from (or "
             "--first-pass-predictions) naming the AR run it reviews. 'BR' is 'A' plus "
             "two BRIEFS generated in advance — one written from the evidence "
             "alone and one from the claim alone, mutually blind — and needs --briefs "
             "naming the store `python -m src.generate_briefs` wrote. 'GR' REPLACES "
             "the source document with a GRAPH of concepts and links built from it in "
             "a prior call — the judge never sees the document — and needs "
             "--graphs naming the store `python -m src.generate_graphs` wrote. "
             "'UN' is 'A' with a FOURTH verdict, `unsure`, in the forced tool "
             "— same task, same items, same arm, one extra way to answer. "
             "⛔ It suspends the rule 'There is no fourth option and no unsure' for "
             "this one condition, by explicit authorization; "
             "no gold label changes anywhere. An `unsure` is a THIRD OUTCOME — "
             "excluded from every metric, counted on its own, never summed with the "
             "parse failures and never mapped onto not_mentioned. "
             f"'{LENIENT_CONDITION}' is 'A' with a LENIENT system prompt: the "
             "detector judges the statement's central claim, and framing, emphasis and "
             "naturally following conclusions are not grounds for not_mentioned. Same "
             "three verdicts, same tool, same user turn; it runs beside 'A' and never "
             f"replaces it. '{LENIENT_LIST_CONDITION}' is '{LENIENT_CONDITION}' with an "
             "explicit 'Do not use the verdict not_mentioned for:' list of eight cases "
             "— the third raw-detector prompt; it too runs beside the others. "
             f"'{RATIONALE_LENIENT_CONDITION}' is 'AR' on that prompt: "
             f"'{LENIENT_LIST_CONDITION}''s system prompt plus AR's audit-record block, "
             "reworded to judge the central claim; same tool and sidecar as 'AR', "
             "beside it, never replacing it. "
             f"'{CRITIC_LENIENT_CONDITION}' is 'AC' on that prompt, reviewing an "
             f"'{RATIONALE_LENIENT_CONDITION}' first pass; '{BRIEF_LENIENT_CONDITION}' is the judge "
             "of 'BR' on it, with the same briefs.",
    )
    parser.add_argument(
        "--original-prompt", action="store_true",
        help="⭐ Run a switched configuration's ORIGINAL prompt "
             f"({', '.join(sorted(FB.LENIENT_OF))}) on the final matched benchmark or its "
             "pilot, where it is otherwise refused because the lenient + list version is "
             "the default there. Without --condition it selects 'A'. No effect on any "
             "other item file.",
    )
    parser.add_argument(
        "--detector", default="direct", choices=["direct", "refchecker"],
        help="'direct' is one call per item — every arm without the wrapper, unchanged. "
             "'refchecker' wraps the same model in claim extraction plus per-claim "
             "entailment checking (~3.5 calls/item).",
    )
    parser.add_argument(
        "--claim-format", default="triplet", choices=list(CLAIM_FORMATS),
        help="RefChecker claim granularity. 'subsentence' cannot run on ClimateCheck — "
             "upstream raises without a question — and is refused there at startup.",
    )
    joint_group = parser.add_mutually_exclusive_group()
    joint_group.add_argument("--joint", dest="joint", action="store_true",
                             help="bundle a unit's claims into one check call. Refused: "
                                  "upstream pads short label lists with 'Neutral'.")
    joint_group.add_argument("--no-joint", dest="joint", action="store_false")
    parser.set_defaults(joint=False)
    parser.add_argument(
        "--claim-context", action="store_true",
        help="OFF by default: give every check call the full CLAIM its fact "
             "triplets were extracted from, and (TRIVIA+ only) the question. Its "
             "prompts judge the fact triplet and use the claim only as context. "
             "Extraction is untouched and re-served from cache, so the check-stage "
             "prompt is the only variable. Omit it and every existing command sends "
             "byte-identical requests.",
    )
    parser.add_argument(
        "--item-ids-from", default=None,
        help="path to an existing predictions_*.jsonl. Scores EXACTLY those item ids "
             "and aborts if any is missing, so a paired comparison is paired by "
             "construction rather than by trusting a sampler to repeat a draw.",
    )
    parser.add_argument(
        "--first-pass-predictions", default=None,
        help="condition AC only: the AR run's predictions_*.jsonl, whose verdicts "
             "the critic reviews. Defaults to --item-ids-from, so the one flag both "
             "pins the item set and names the first pass and the two cannot disagree. "
             "Pass this only when they genuinely differ.",
    )
    parser.add_argument(
        "--first-pass-rationales", default=None,
        help="condition AC only: the AR run's rationales_<run_id>.jsonl, holding "
             "the audit records. Found automatically under results/ by run id, which "
             "must match exactly one file; pass this when --reasoning-dir put it "
             "somewhere the search cannot reach, or when several copies exist.",
    )
    parser.add_argument(
        "--briefs", default=None,
        help="condition BR: the briefs_*.jsonl store that "
             "`python -m src.generate_briefs` wrote. Every item must have BOTH briefs "
             "or the run aborts before its first call, so a BR table can never be "
             "half a briefed arm. ⛔ The briefs join the cache key (composed inside "
             "item_id as `#br:<hash>`), so re-generating them can never re-serve "
             "verdicts written about different ones. Also read by --check-aids, "
             "which takes the EVIDENCE briefs only.",
    )
    parser.add_argument(
        "--check-aids", action="store_true",
        help="OFF by default: RefChecker's CHECK stage also sees two reading aids "
             "beside the document — the evidence brief from --briefs and the summary "
             "graph from --summary-graphs. Needs --detector refchecker --joint "
             "--claim-context. Both stores are only READ: nothing is generated, and an "
             "item a store does not cover is shown as '(not available)'. Extraction is "
             "untouched and re-served from cache. Omit it and every existing command "
             "sends byte-identical requests.",
    )
    parser.add_argument(
        "--summary-graphs", default=None,
        help="--check-aids only: the graphs_*.jsonl store the v2 summary-graph "
             "run wrote, keyed on item_id. Read-only.",
    )
    parser.add_argument(
        "--graphs", default=None,
        help="condition GR only: the graphs_*.jsonl store that "
             "`python -m src.generate_graphs` wrote. Every item must have a graph or "
             "the run aborts before its first call — the graph REPLACES the source "
             "document, so an item without one has no evidence at all. ⛔ The graph "
             "joins the cache key (composed inside item_id as `#gr:<hash>`), so "
             "re-generating the graphs can never re-serve verdicts written about "
             "different ones. ⚠️ The store is keyed on the GENERATOR too "
             "(model, arm, tool schema), so a store built by another configuration "
             "reads as MISSING rather than being served silently.",
    )
    parser.add_argument(
        "--mvkg-graphs", default=None,
        help=f"condition {MVKG_CONDITION} only: the store of trimmed MVKG graphs "
             "(`python -m src.mvkg build-store`), one per document. Every statement's document "
             "must have one or the run aborts before its first call. ⛔ The graph joins the "
             "cache key (inside item_id as `#mg:<hash>`), so a changed graph is never served an "
             "old verdict.",
    )
    parser.add_argument(
        "--graphs-model", default=None, choices=available_models(),
        help="which model BUILT the graphs, when that is not --model. The store "
             "is addressed on the generator, so a store built by one model and "
             "judged by another must name both. Defaults to --model, so every command "
             "written before this flag addresses exactly the store it always did.",
    )
    parser.add_argument(
        "--graphs-slim", action="store_true",
        help="the graphs in --graphs were built under the SLIM extraction schema "
             "⛔ The store is addressed on the extraction PROMPT and TOOL "
             "SCHEMA as well as the model and arm, so without this a slim store "
             "reads as entirely missing.")
    parser.add_argument(
        "--graphs-sub", default=None, choices=_all_sub_condition_names(),
        help="at which ARM the graphs were built, when that is not --sub. This is "
             "what lets ONE set of graphs be judged at several judge efforts: generate "
             "once at --sub <arm>, then run with --sub <other> --graphs-sub <arm>. "
             "Defaults to --sub.",
    )
    parser.add_argument(
        "--benchmark", default=None, choices=("climatecheck", "triviaplus"),
        help="run one benchmark only. Applied BEFORE --limit. `stratified_subsample` "
             "returns items sorted by item_id, and 'climatecheck' sorts before "
             "'triviaplus', so a run that stops early covers only the first benchmark "
             "and yields no domain delta. This flag is how a budget-limited night "
             "finishes one benchmark completely instead of half of each.",
    )
    parser.add_argument(
        "--model", default=DEFAULT_MODEL, choices=available_models(),
        help="which detector to run. Defaults to the model the completed arms used, so "
             "existing commands resume off the existing cache unchanged. Sub-conditions "
             "are per-model — see `python -m src.models`.",
    )
    parser.add_argument("--sub", dest="sub_condition", default="direct",
                        choices=_all_sub_condition_names(),
                        help="arm of the sweep. Valid values depend on --model; an arm "
                             "the chosen model does not have fails with an explanation.")
    parser.add_argument("--limit", type=int, default=None)
    parser.add_argument("--pilot", action="store_true",
                        help="report the pilot's four gates after the run")
    parser.add_argument("--cache-dir", default="cache")
    parser.add_argument(
        "--text-from", default=None,
        help="take the final matched benchmark's text from its self-contained file "
             "(data/final_matched_benchmark/final_matched_benchmark.jsonl) instead of hydrating it from "
             "the original datasets; every text and picture is checked against the committed digests.")
    parser.add_argument("--results-dir", default=str(RESULTS_DIR))
    parser.add_argument(
        "--reasoning-dir", default=None,
        help="where to write the reasoning chains. Defaults to <results-dir>/reasoning. "
             "The file is always named reasoning_<run_id>.jsonl, which is what "
             "gitignore matches — traces quote source text verbatim and TRIVIA+ is "
             "CC BY-NC-ND.",
    )
    parser.add_argument(
        "--no-reasoning-sidecar", action="store_true",
        help="skip writing reasoning_<run_id>.jsonl. ⛔ Affects the FILE only — the "
             "request is unchanged, so the chain is still generated and still "
             "returned, and `reasoning_tokens` / `reasoning_chars` stay on every "
             "prediction row. Use it when the chain text is not wanted on disk; the "
             "reasoning-off check is answered from the billed token count either way. It does NOT "
             "set `exclude: true`, which would change what the arm is and break "
             "comparability with runs of the same arm that kept it.",
    )
    parser.add_argument("--daily-budget", type=int, default=950,
                        help="local pacing budget; the target is ~950 against the 1000 cap")
    parser.add_argument(
        "--workers", type=int, default=1, metavar="N",
        help=f"model calls in flight at once (default 1 = the sequential loop, "
             f"unchanged). Direct detector, and the RefChecker wrapper one whole item per "
             f"worker; up to {MAX_WORKERS} on OpenRouter, "
             f"{MAX_WORKERS_BY_ROUTE['claude_cli']} on the Claude subscription route and "
             f"{MAX_WORKERS_BY_ROUTE['anthropic']} on the direct Anthropic / OpenAI APIs, "
             f"except where a model sets its own cap ("
             + ", ".join(f"{k}: {s.max_workers}" for k, s in MODELS.items()
                         if s.max_workers is not None)
             + f"). Each "
             f"worker gets its own client; together they keep the same pacing and the "
             f"same --daily-budget, and rows are still written in item order. On "
             f"OpenRouter the free endpoint's ~32 slots are shared with every other user, "
             f"so expect more 'busy' retries as N grows; on the subscription, "
             f"every worker draws on the same usage window.",
    )
    parser.add_argument(
        "--skip-item", dest="skip_items", action="append", default=None, metavar="ITEM_ID",
        help="record this statement as a time-limit skip WITHOUT calling the model "
             "(repeatable). For a statement known to get stuck. Ids not in the item "
             "file are ignored, so one list can serve both halves of a mirror pass.")
    parser.add_argument(
        "--defer-item", dest="defer_items", action="append", default=None, metavar="ITEM_ID",
        help="set this statement aside WITHOUT a call and ask it once, after every other "
             "statement (repeatable); if it still gets no answer within the time limit it "
             "is recorded as a time-limit skip. For statements that got stuck in an "
             "earlier leg. Ids not in the item file are ignored; --skip-item wins.")
    parser.add_argument(
        "--no-document-cache", dest="document_cache", action="store_false",
        help="turn the document cache OFF: every call is sent as one plain text turn and "
             "submitted in item order, exactly as before the document cache existed (same text, same "
             "cache keys). For a replicate of a run made before it; recorded in the manifest's notes.")
    parser.add_argument(
        "--all-sent-marker", type=Path, default=None, metavar="PATH",
        help="write this file the moment every item's call has been sent (or served from "
             "cache), so a driver can start the next item file while this run waits on "
             "its slowest answers. Not written if the run stops before that.")
    parser.add_argument(
        "--stop-at-utilization", type=float, default=0.95, metavar="FRACTION",
        help="claude_cli route only. Stop the run cleanly when the CLI reports usage "
             "at or above this fraction of the subscription window (default 0.95). "
             "⚠️ BEST-EFFORT: the CLI omits `utilization` in normal operation and "
             "reports it only near a warning threshold "
             "(anthropics/claude-code#50518, closed as not planned), so this cannot "
             "pace a whole run — it is a soft landing, not a guarantee. Pass 0 to "
             "disable. Hitting the wall is handled either way: the run stops cleanly "
             "and resumes from cache.",
    )
    parser.add_argument("--skip-quota-check", action="store_true")
    parser.add_argument(
        "--allow-paid", action="store_true",
        help="permit a BILLED endpoint. Off by default: the standing instruction on "
             "this project is that runs cost nothing, so spending money has to be an "
             "explicit act rather than a consequence of picking a --model.",
    )
    parser.add_argument(
        "--max-usd", type=float, default=None, metavar="USD",
        help="the run's spend cap in US dollars, at list prices. REQUIRED on the paid direct "
             "API routes (an Anthropic or OpenAI API key; e.g. claude-sonnet-5-5-api, "
             "gpt-6-luna) and refused on every other route. The run stops cleanly when it is "
             "reached, keeping every finished statement; calls already in flight then still "
             "finish and bill, so a run can end up to one call per worker over it.",
    )
    parser.add_argument(
        "--spent-usd", type=float, default=0.0, metavar="USD",
        help="what earlier halves or legs of the SAME run already spent against --max-usd, so "
             "one cap covers the whole run. `python -m src.api_limits --spent "
             "manifest/<run_id>.json ...` sums it from their manifests. Default 0.",
    )
    args = parser.parse_args(argv)

    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(name)s: %(message)s")
    for noisy in ("httpx", "huggingface_hub", "urllib3", "filelock", "requests"):
        logging.getLogger(noisy).setLevel(logging.WARNING)

    # Resolved rather than defaulted in argparse, so omitting --condition still means
    # "A" for the direct detector — every existing command is unchanged — while the
    # wrapper gets its own condition without the user having to know its name.
    # On the final benchmark and its pilot the plain detector's default is its lenient + list
    # prompt (FB.PLAIN_CONDITION), unless --original-prompt asks for the original. Everywhere else "A".
    condition = args.condition or (
        REFCHECKER_CONDITION if args.detector == "refchecker"
        else FB.PLAIN_CONDITION if FB.is_final_family_file(args.items) and not args.original_prompt
        else "A"
    )
    return run(
        items_path=Path(args.items),
        condition=condition,
        detector=args.detector,
        claim_format=args.claim_format,
        joint=args.joint,
        claim_context=args.claim_context,
        item_ids_from=Path(args.item_ids_from) if args.item_ids_from else None,
        first_pass_predictions=(Path(args.first_pass_predictions)
                                if args.first_pass_predictions else None),
        first_pass_rationales=(Path(args.first_pass_rationales)
                               if args.first_pass_rationales else None),
        briefs=Path(args.briefs) if args.briefs else None,
        graphs=Path(args.graphs) if args.graphs else None,
        graphs_model=args.graphs_model,
        graphs_slim=args.graphs_slim,
        graphs_sub=args.graphs_sub,
        mvkg_graphs=Path(args.mvkg_graphs) if args.mvkg_graphs else None,
        benchmark=args.benchmark,
        model=args.model,
        sub_condition=args.sub_condition,
        limit=args.limit,
        pilot=args.pilot,
        cache_dir=Path(args.cache_dir),
        results_dir=Path(args.results_dir),
        reasoning_dir=Path(args.reasoning_dir) if args.reasoning_dir else None,
        write_reasoning_sidecar=not args.no_reasoning_sidecar,
        workers=args.workers,
        all_sent_marker=args.all_sent_marker,
        skip_items=args.skip_items,
        defer_items=args.defer_items,
        check_aids=args.check_aids,
        summary_graphs=Path(args.summary_graphs) if args.summary_graphs else None,
        text_from=Path(args.text_from) if args.text_from else None,
        original_prompt=args.original_prompt,
        document_cache=args.document_cache,
        daily_budget=args.daily_budget,
        # 0 (or negative) disables the soft landing; None reaches the client as off.
        stop_at_utilization=(args.stop_at_utilization
                             if args.stop_at_utilization and args.stop_at_utilization > 0
                             else None),
        skip_quota_check=args.skip_quota_check,
        allow_paid=args.allow_paid,
        max_usd=args.max_usd,
        spent_usd=args.spent_usd,
    )


if __name__ == "__main__":
    sys.exit(_main())
