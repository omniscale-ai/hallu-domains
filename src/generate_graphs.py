"""Generate condition GR's graph per item, ahead of any judgement call.

    python -m src.generate_graphs --items items/items_pilot.jsonl \\
        --model claude-sonnet-5-cc --sub effort_high [--limit N] [--dry-run]

**Every call goes through the existing client**, so the response cache, the retry taxonomy,
quota pacing, the derived timeouts, the clean stop on a spent subscription window and
its resume-by-re-invocation all apply unchanged. Nothing here hand-rolls a transport.

**The extractor is shown the document alone.** :mod:`src.graph.prompts` holds the
guarantee — the input projection, the template whitelist and the type-dispatching
renderer — and this module never sees a whole item at call time: it iterates over
:class:`~src.graph.prompts.DocumentInput` values, which carry the document and have no
field for the claim, the question or any verdict.

**Deduplication is the point of the work list.** A graph is a function of one document,
so identical documents share one graph and one call. On ``items_pilot.jsonl`` that is 566
distinct evidence texts over 600 items, the same count the brief generator measured for
its evidence side — the two are addressed on the same text.

**A graph is source-derived text** and the store is gitignored by the ``graphs_``
filename prefix (the same rule as for reasoning chains, triplets, audit records and briefs). This module writes graph JSON to the store
and **nowhere else**: the manifest, the console summary and the generation report carry
counts, character lengths and digests only.

**The store is keyed on the generator as well as on the document** — model, arm and
tool-schema fingerprint join the address (the brief store does not do this). So
pointing a re-configured run at an existing store re-calls rather than silently serving
the previous generator's graphs. See :mod:`src.graph.store`.
"""

from __future__ import annotations

import argparse
import json
import logging
import sys
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Final

from src.artifacts import configure_console, read_items, sha256_file, sidecar_path, \
    verify_sha256, write_text_retry
from src.client import (
    ClientError, DailyQuotaExhausted, FatalAPIError, OpenRouterClient,
)
from src.graph.chunked import (
    DEFAULT_CHUNK_CHARS, chunk_inputs, merge_chunk_graphs, projected_output_tokens,
    should_chunk,
)
from src.graph.prompts import (
    DocumentInput, GraphExtractPromptSet, GraphPromptError, document_input,
    load_graph_extract_prompts,
    load_graph_extract_slim_prompts,
)
from src.graph.schema import (
    GRAPH_CONDITION, GRAPH_RESULT_KEY, GRAPH_TOOL, SLIM_GRAPH_TOOL,
    graph_schema_sha, slim_graph_schema_sha,
)
from src.graph.store import (
    GraphRecord, GraphStore, GraphStoreError, extract_cache_item_id, source_sha256,
    store_filename,
)
from src.graph.validate import validate_graph
from src.hydrate import hydrate
from src.manifest import RunManifest, new_run_id
from src.models import (
    ModelSpec, PaidEndpointRefused, SubCondition, assert_free, available_models,
    get_model,
)
from src.parse import extract_usage, tool_input_of, was_truncated
from src.paths import RESULTS_DIR
from src.run import MAX_CONSECUTIVE_CLIENT_ERRORS, _account_label, _client_for, \
    _load_item_ids, _resume_command, _response_tool_name, stratified_subsample

logger = logging.getLogger(__name__)

__all__ = ["GraphPlan", "WorkUnit", "generate", "plan_for"]

#: Where a store goes unless ``--out`` says otherwise.
GRAPHS_SUBDIR: Final[str] = "graphs"

#: The same budget a truncated verdict, an empty extraction and an empty brief get.
#: The cached response is evicted before every re-call on both paths, or the
#: client hands the same failure straight back and the retry is a no-op that fixes
#: nothing (a bad cached response never re-fetched).
_MAX_TRUNCATION_RETRIES: Final[int] = 2
_MAX_EMPTY_RETRIES: Final[int] = 2


# ---------------------------------------------------------------------------------
# the plan
# ---------------------------------------------------------------------------------

class WorkUnit:
    """One graph to extract: the document, and the item id that addresses its call.

    ``example_item_id`` is the **lowest** item id sharing this document, so a rebuild
    picks the same cache address every time and a resume is free. Several items may map
    here; only one call is ever made.
    """

    __slots__ = ("source", "example_item_id", "n_items", "needs_chunking")

    def __init__(self, source: DocumentInput, example_item_id: str,
                 n_items: int, needs_chunking: bool = False) -> None:
        self.source = source
        self.example_item_id = example_item_id
        self.n_items = n_items
        #: Set when this document's projected output exceeds the model's ceiling,
        #: so a single call would truncate and yield nothing. Decided once, before any
        #: call, by `src.graph.chunked.should_chunk`.
        self.needs_chunking = needs_chunking

    @property
    def source_chars(self) -> int:
        return len(self.source.document)


class GraphPlan:
    """What a generation would do, computed before anything is called."""

    def __init__(self, units: list[WorkUnit], n_items: int, already: int,
                 n_distinct: int) -> None:
        self.units = units
        self.n_items = n_items
        self.already = already
        self.n_distinct = n_distinct

    @property
    def n_calls(self) -> int:
        return len(self.units)


def plan_for(items: list[dict[str, Any]], store: GraphStore, *,
             address: dict[str, str], output_ceiling: int | None = None) -> GraphPlan:
    """The de-duplicated work list: one unit per distinct document still without a graph.

    Iteration is over the **projection**, never over items, from here on. An item's
    candidate, query and gold label are not in scope for this call.
    """
    units: list[WorkUnit] = []
    seen: dict[str, WorkUnit] = {}
    already = 0
    for item in sorted(items, key=lambda i: str(i["item_id"])):
        source = document_input(item)
        key = source_sha256(source)
        if key in seen:
            seen[key].n_items += 1
            continue
        unit = WorkUnit(
            source, str(item["item_id"]), 1,
            needs_chunking=bool(output_ceiling
                                and should_chunk(len(source.document), output_ceiling)))
        if store.has(source, **address):
            already += 1
            unit.n_items = 0            # 0 = covered, nothing to call
        seen[key] = unit
    units = [u for u in seen.values() if u.n_items > 0]
    return GraphPlan(units, len(items), already, len(seen))


# ---------------------------------------------------------------------------------
# one call
# ---------------------------------------------------------------------------------

def _generate_one(client: OpenRouterClient, unit: WorkUnit, *,
                  prompts: GraphExtractPromptSet, sub: SubCondition, spec: ModelSpec,
                  tool: dict[str, Any] = GRAPH_TOOL,
                  ) -> tuple[dict[str, Any], dict[str, Any], int, int, bool, int]:
    """Make (or re-serve) one graph.

    Returns ``(graph, usage, n_trunc, n_empty, cached, n_tool_blocks)``.

    **Structure comes from the forced tool call**, exactly as the verdict does, and
    the tool is :data:`~src.graph.schema.GRAPH_TOOL`. On the ``claude-code-cli`` route
    the CLI renames every tool to ``StructuredOutput``, which is why the response
    is read through :func:`src.run._response_tool_name` rather than by the name we sent —
    reading by the sent name once made conditions AR and AC unrunnable on every
    OpenRouter model.
    """
    call_id = extract_cache_item_id(unit.example_item_id)
    messages = prompts.render(unit.source)
    shared = dict(
        item_id=call_id, prompt_condition=GRAPH_CONDITION, sub_condition=sub.name,
        prompt_sha256=prompts.prompt_sha256, system_prefix=sub.system_prefix,
        tool_choice=sub.tool_choice,
    )
    call_kwargs = {
        **shared, "messages": messages, "max_tokens": sub.max_tokens,
        "reasoning": sub.reasoning, "omit_reasoning": sub.reasoning is None,
        "extra_body": sub.extra_body or None,
        "tool": tool, **sub.call_kwargs(),
    }
    # The tool object, not its name. `client.evict` derives the key through the
    # same `_tool_key_parts` the matching `call` used, so the Claude Code CLI route —
    # whose key carries the schema's shape — is addressed correctly. A bare name there
    # computes an address that was never written, so every eviction deletes nothing and
    # reports success, and the retry silently re-reads the failure it was meant to clear.
    evict_kwargs = {**shared, "tool": tool}

    n_trunc = n_empty = 0
    while True:
        result = client.call(**call_kwargs)
        cached = result.from_cache
        usage = extract_usage(result.body)
        if was_truncated(result.body):
            if n_trunc >= _MAX_TRUNCATION_RETRIES:
                raise GraphStoreError(
                    f"{call_id}: truncated at max_tokens={sub.max_tokens} after "
                    f"{n_trunc} retries. ⛔ This is MISSING DATA and never an empty "
                    f"graph — an empty graph reads to the judge as a silent document "
                    f"and would score not_mentioned on every item."
                )
            n_trunc += 1
            logger.warning("%s truncated (attempt %d/%d) — evicting and re-calling",
                           call_id, n_trunc, _MAX_TRUNCATION_RETRIES)
            client.evict(**evict_kwargs)
            continue

        tool_input, n_blocks = tool_input_of(
            result.body, _response_tool_name(client.spec, tool),
            unwrap_key=GRAPH_RESULT_KEY)
        if isinstance(tool_input, dict) and (tool_input.get("concepts") or
                                             tool_input.get("links")):
            return tool_input, usage, n_trunc, n_empty, cached, n_blocks

        if n_empty >= _MAX_EMPTY_RETRIES:
            raise GraphStoreError(
                f"{call_id}: no usable graph after {n_empty} retries "
                f"(tool_use blocks: {n_blocks}). ⛔ Recorded as a FAILURE, never as an "
                f"empty graph."
            )
        n_empty += 1
        logger.warning(
            "%s returned no usable graph (attempt %d/%d) — evicting and re-calling. "
            "Neither endpoint is deterministic at temperature 0, so a re-call can "
            "genuinely differ", call_id, n_empty, _MAX_EMPTY_RETRIES)
        client.evict(**evict_kwargs)


def _generate_chunked(client: OpenRouterClient, unit: WorkUnit, *,
                      prompts: GraphExtractPromptSet, sub: SubCondition, spec: ModelSpec,
                      chunk_chars: int,
                      ) -> tuple[dict[str, Any], dict[str, Any], int, int, bool, int, int]:
    """Graph one over-long document as chunks, and return the merged result.

    Reuses :func:`_generate_one` per chunk, so the response cache, the truncation and
    empty-graph retries with their eviction, the forced tool call and the clean
    stop all behave exactly as they do on the whole-document path. Only the text differs.

    **A departure from the graph design** (whole document, one call), and the caller marks
    the record accordingly: the extractor sees a fragment, so no link in the merged graph can span a chunk boundary
    and concepts recur across chunks. :mod:`src.graph.chunked` has the full account.

    Unlike :mod:`src.generate_graphs_chunked`, this path stores only the merged graph,
    at the document's own address — because that is the address a ``GR`` run looks up. The
    per-chunk records that module writes are for resumability of a very long job; here the
    unit either completes or fails as one, exactly like any other item.
    """
    usage_total: dict[str, Any] = {"prompt_tokens": 0, "completion_tokens": 0}
    graphs: list[dict[str, Any]] = []
    n_trunc = n_empty = n_blocks_max = 0
    all_cached = True
    pairs = chunk_inputs(unit.source, limit=chunk_chars)
    logger.info("%s: %d chars -> %d chunk(s) (projected %d output tokens in one call, "
                "ceiling %d)", unit.example_item_id, len(unit.source.document),
                len(pairs), projected_output_tokens(len(unit.source.document)),
                spec.max_completion_tokens)
    for chunk, ci in pairs:
        sub_unit = WorkUnit(ci, ci.item_id, 1)
        graph, usage, t, e, cached, n_blocks = _generate_one(
            client, sub_unit, prompts=prompts, sub=sub, spec=spec, tool=tool)
        graphs.append(graph)
        n_trunc += t
        n_empty += e
        n_blocks_max = max(n_blocks_max, n_blocks)
        all_cached = all_cached and cached
        for k in ("prompt_tokens", "completion_tokens"):
            usage_total[k] += usage.get(k) or 0
    return (merge_chunk_graphs(graphs), usage_total, n_trunc, n_empty, all_cached,
            n_blocks_max, len(pairs))


# ---------------------------------------------------------------------------------
# the run
# ---------------------------------------------------------------------------------

def generate(
    *,
    items_path: Path,
    model: str = "claude-sonnet-5-cc",
    sub_condition: str = "effort_high",
    limit: int | None = None,
    benchmark: str | None = None,
    item_ids_from: Path | None = None,
    out: Path | None = None,
    cache_dir: Path = Path("cache"),
    results_dir: Path = RESULTS_DIR,
    daily_budget: int | None = 950,
    stop_at_utilization: float | None = 0.95,
    dry_run: bool = False,
    auto_chunk: bool = True,
    chunk_chars: int = DEFAULT_CHUNK_CHARS,
    allow_paid: bool = False,
    skip_quota_check: bool = False,
    # The slim extraction schema and its derived prompt. Both differ from
    # the full ones in `tool_schema_sha` and `prompt_sha256`, which are two of the
    # graph store's five key components — so slim graphs land at their own addresses
    # and can never be served to a full-schema request, or the reverse.
    slim: bool = False,
) -> int:
    configure_console()
    spec: ModelSpec = get_model(model)
    try:
        sub: SubCondition = spec.sub(sub_condition)
    except KeyError as exc:
        print(f"ABORT: {exc}")
        return 1
    try:
        assert_free(spec, allow_paid=allow_paid)
    except PaidEndpointRefused as exc:
        print(f"ABORT:\n{exc}")
        return 1
    # Whether this item file may be run at all (src.final_benchmark.run_refusal), before it is read
    from src import final_benchmark as FB

    set_refusal = FB.run_refusal(spec.key, items_path)
    if set_refusal:
        print(f"ABORT: {set_refusal}")
        return 1
    if spec.provider_api in ("anthropic", "openai"):
        # The paid direct API routes are not wired here: no --max-usd spend cap,
        # no key check (the preflight below is OpenRouter's), no api_usage. The graph conditions
        # (GR/GD/GS/GF) are not on the final grid; the summary graph has its own runner
        # (src.summary_graph). Refused, never run uncapped on an API key.
        print(f"ABORT: graph generation is not wired for the paid direct API routes "
              f"(provider_api={spec.provider_api!r}): it has no --max-usd spend cap and no "
              f"key check for them, and a paid run never starts uncapped. Use the Claude "
              f"subscription route (--model claude-sonnet-5-cc, costs nothing).")
        return 1

    tool = SLIM_GRAPH_TOOL if slim else GRAPH_TOOL
    schema_sha = slim_graph_schema_sha() if slim else graph_schema_sha()
    if slim:
        print("⭐ SLIM SCHEMA: concepts keep id/name/aliases/kind + the "
              "assumption marker;")
        print("   links keep id/members/label/polarity/attribution. No rationale, no "
              "definitions.")
    print(f"model        : {spec.key}  ({spec.model_id})")
    print(f"sub-condition: {sub.name}  {sub.describe()}")
    print(f"tool schema  : {schema_sha}   (⛔ in the store key AND, on the CLI route, in "
          f"the cache key — finish iterating before spending a run)")

    # --- the item file, verified before anything is read ----------------------------
    sidecar = sidecar_path(items_path)
    if sidecar.exists():
        if not verify_sha256(items_path):
            print(f"ABORT: {items_path} does not match {sidecar}.")
            return 1
        print(f"item file hash verified against {sidecar.name}")
    else:
        print(f"WARNING: no hash sidecar at {sidecar}; cannot verify the item file")

    items = read_items(items_path)
    if item_ids_from:
        wanted = _load_item_ids(item_ids_from)
        available = {i["item_id"] for i in items}
        missing = sorted(wanted - available)
        if missing:
            print(f"ABORT: {len(missing)} pinned item id(s) are not in {items_path}. "
                  f"First missing: {missing[:3]}")
            return 1
        items = [i for i in items if i["item_id"] in wanted]
        print(f"pinned to {len(items)} item(s) from {item_ids_from.name}")
    if benchmark:
        items = [i for i in items if i["benchmark"] == benchmark]
        if not items:
            print(f"ABORT: no items with benchmark={benchmark!r} in {items_path}")
            return 1
    if limit:
        items = stratified_subsample(items, limit)
    print(f"items        : {len(items)}  "
          f"({dict(Counter(i['benchmark'] for i in items))})")

    try:
        prompts = (load_graph_extract_slim_prompts() if slim
                   else load_graph_extract_prompts())
    except GraphPromptError as exc:
        print(f"ABORT: {exc}")
        return 1
    print(f"prompt       : sha256 {prompts.prompt_sha256}")

    store_path = out or (results_dir / GRAPHS_SUBDIR /
                         store_filename(items_path, spec.key, sub.name))
    try:
        store = GraphStore(store_path).load()
    except GraphStoreError as exc:
        print(f"ABORT: {exc}")
        return 1
    address = dict(prompt_sha256=prompts.prompt_sha256, model_key=spec.key,
                   sub_condition=sub.name, tool_schema_sha=schema_sha)
    print(f"store        : {store_path}  ({len(store)} graph(s) already, "
          f"generators {store.generators() or '{}'})")

    hydrated = hydrate(items)
    # On the final matched benchmark, the committed texts (and picture support) before any call
    from src.final_benchmark import FinalBenchmarkError, check_runner_texts
    from src.media import MediaError
    try:
        text_note = check_runner_texts(items_path, hydrated, spec)
    except (FinalBenchmarkError, MediaError) as exc:
        print(f"ABORT: {exc}")
        return 1
    if text_note:
        print(text_note)
    try:
        plan = plan_for(hydrated, store, address=address,
                        output_ceiling=(spec.max_completion_tokens if auto_chunk
                                        else None))
    except GraphPromptError as exc:
        print(f"ABORT: {exc}")
        return 1

    print()
    print("PLAN — a graph is a function of ONE document, so identical documents share "
          "one call")
    chars = sum(u.source_chars for u in plan.units)
    print(f"  {plan.n_distinct:5d} distinct document(s) over {len(hydrated)} items "
          f"| {plan.already:5d} already in the store "
          f"| {plan.n_calls:5d} to call ({chars:,} source chars)")
    # Say up front which documents will be chunked and why, so the departure
    # from the whole-document design is visible before any call rather than discovered
    # in a table later.
    long_units = [u for u in plan.units if u.needs_chunking]
    if long_units:
        n_chunks = sum(len(chunk_inputs(u.source, limit=chunk_chars))
                       for u in long_units)
        print(f"\n  AUTO-CHUNKING {len(long_units)} document(s) -> {n_chunks} call(s). "
              f"Each projects past this model's {spec.max_completion_tokens:,}-token "
              f"output ceiling, so a single call would TRUNCATE and yield nothing:")
        for u in long_units[:8]:
            print(f"    {u.example_item_id:46s} {u.source_chars:7,d} ch  "
                  f"~{projected_output_tokens(u.source_chars):,} out tok  -> "
                  f"{len(chunk_inputs(u.source, limit=chunk_chars))} chunk(s)")
        if len(long_units) > 8:
            print(f"    ... and {len(long_units) - 8} more")
        print("  ⛔ A chunked graph is a DEPARTURE from the design: the extractor sees a")
        print("     FRAGMENT, so NO LINK IN IT SPANS A CHUNK BOUNDARY and concepts recur.")
        print("     Its store record says so (provenance='chunked'). --no-auto-chunk")
        print("     disables this and lets such a document fail instead.\n")
    if len(hydrated):
        print(f"  TOTAL    : {plan.n_calls} call(s) against {len(hydrated)} "
              f"undeduplicated "
              f"({(1 - plan.n_calls / len(hydrated)) * 100:.1f}% saved by dedup + store)")

    if dry_run:
        print("\n--dry-run: nothing was called and nothing was written")
        return 0
    if not plan.units:
        print("\nnothing to generate — every document already has a graph in the store")
        return 0

    # --- the route preflight, before the manifest and before any call ---------------
    cli_auth: dict[str, Any] | None = None
    cli_auth_warnings: list[str] = []
    if not skip_quota_check:
        try:
            if spec.provider_api == "claude_cli":
                from src.client_claude_cli import (
                    assert_usable_subscription, claude_auth_status,
                    claude_cli_version, resolve_claude_binary,
                )

                binary = resolve_claude_binary()
                version = claude_cli_version(binary) or "unknown"
                auth_status = claude_auth_status(binary)
                cli_auth_warnings = assert_usable_subscription(auth_status)
                if auth_status:
                    cli_auth = {
                        k: auth_status.get(k) for k in (
                            "email", "subscriptionType", "orgId", "orgName",
                            "authMethod", "apiProvider", "loggedIn",
                        ) if auth_status.get(k) is not None
                    }
                    cli_auth["cli_version"] = version
                    print(f"quota: Claude Code CLI route. account "
                          f"{auth_status.get('email') or 'unknown'} · plan "
                          f"{auth_status.get('subscriptionType') or 'unknown'} · "
                          f"{binary} ({version})")
                for warning in cli_auth_warnings:
                    print(f"       ⚠️  {warning}")
            else:
                from src.quota import check_quota

                status = check_quota(planned_calls=plan.n_calls)
                print(f"quota: {status.daily_request_limit:,}/day cap")
        except Exception as exc:                      # noqa: BLE001 — reported, not raised
            print(f"\nABORT — preflight failed:\n{exc}")
            return 1

    # --- the manifest, before the first call ---------------------------------------
    run_id = new_run_id(GRAPH_CONDITION, sub.name)
    manifest = RunManifest(
        run_id=run_id,
        started_utc=datetime.now(timezone.utc).isoformat(),
        prompt_condition=GRAPH_CONDITION,
        sub_condition=sub.name,
        items_path=str(items_path),
        items_sha256=(sidecar.read_text(encoding="utf-8").split()[0]
                      if sidecar.exists() else ""),
        prompt_sha256=prompts.prompt_sha256,
        max_tokens=sub.max_tokens,
        # Not a scoring run. `detector` says so plainly, so a manifest sweep can tell
        # the generation apart from the GR run it feeds without reading the notes.
        detector="graphs",
        model=spec.model_id, provider=spec.provider_tag,
        quantization=spec.quantization, model_key=spec.key,
        top_p=spec.top_p, temperature=spec.temperature,
        sampling_by_design=spec.sampling_by_design,
        system_prefix=sub.system_prefix, thinking_control=sub.control,
        thinking_enabled_requested=sub.thinking_enabled,
        provider_api=spec.provider_api,
        thinking_payload=sub.thinking, output_config_payload=sub.output_config,
        endpoint_verified_utc=spec.verified_utc,
        cli_auth=cli_auth, cli_auth_warnings=cli_auth_warnings,
        n_items=len(items),
        graphs={
            "role": "generation",
            "store_path": str(store_path),
            "graph_prompt_sha256": prompts.prompt_sha256,
            "tool_schema_sha": schema_sha,
            "n_planned_calls": plan.n_calls,
            "n_distinct_documents": plan.n_distinct,
            "n_already_in_store": plan.already,
        },
        dataset_versions={
            "climatecheck": "93d0dc5007e9f86a3fc4cfe2d7998514a94f5c88",
            "triviaplus": "triviaplus_dataset.parquet",
        },
        notes=[f"graph generation for condition {GRAPH_CONDITION}"],
    )
    manifest.assert_ready_to_run()
    print(f"manifest written BEFORE the first call: {manifest.write()}")

    client = _client_for(spec, cache_dir=cache_dir, daily_budget=daily_budget,
                         stop_at_utilization=stop_at_utilization,
                         account_label=_account_label(cli_auth))

    n_written = n_trunc = n_empty = n_failed = n_looped = 0
    n_error_graphs = n_warn_graphs = 0
    gen_in = gen_out = 0
    consecutive_client_errors = 0
    failures: list[str] = []
    stopped_early: BaseException | None = None
    argv_for_resume = list(sys.argv)
    print(f"\ncalling {plan.n_calls} graph(s)...")
    try:
        for index, unit in enumerate(plan.units, start=1):
            try:
                if unit.needs_chunking:
                    # Automatic. A document whose projected output exceeds this
                    # model's ceiling cannot be graphed in one call: it truncates, and a
                    # truncated extraction raises rather than storing a clipped graph, so
                    # the whole-document path yields nothing for it. Without this routing
                    # such a document is recorded as a per-item failure and five in a row
                    # trip the circuit breaker.
                    # The result departs from the whole-document design and is marked as
                    # such on the record (`provenance="chunked"`): no link in it spans a chunk
                    # boundary. See src/graph/chunked.py.
                    graph, usage, t, e, cached, n_blocks, n_ch = _generate_chunked(
                        client, unit, prompts=prompts, sub=sub, spec=spec,
                        chunk_chars=chunk_chars)
                else:
                    graph, usage, t, e, cached, n_blocks = _generate_one(
                        client, unit, prompts=prompts, sub=sub, spec=spec, tool=tool)
                    n_ch = None
            except (DailyQuotaExhausted, FatalAPIError):
                raise
            except (ClientError, GraphStoreError, GraphPromptError) as exc:
                logger.error("giving up on %s: %s", unit.example_item_id, exc)
                failures.append(f"{unit.example_item_id}: {str(exc)[:200]}")
                n_failed += 1
                print("E", end="", flush=True)
                # The circuit breaker. Five in an unbroken row, each already
                # post-retry, is systemic — not that many unlucky documents.
                consecutive_client_errors += 1
                if consecutive_client_errors >= MAX_CONSECUTIVE_CLIENT_ERRORS:
                    raise DailyQuotaExhausted(
                        f"{consecutive_client_errors} consecutive graphs failed after "
                        f"exhausting their retries — a systemic condition, not that "
                        f"many unlucky documents. Stopping; the store keeps everything "
                        f"finished and re-invoking resumes. Last error: "
                        f"{str(exc)[:200]}"
                    ) from exc
                continue
            consecutive_client_errors = 0
            n_trunc += t
            n_empty += e
            if n_blocks > 1:
                n_looped += 1
            record = GraphRecord(
                source_sha256=source_sha256(unit.source),
                prompt_sha256=prompts.prompt_sha256,
                model_key=spec.key, sub_condition=sub.name,
                tool_schema_sha=schema_sha, graph=graph,
                source_chars=unit.source_chars, benchmark=unit.source.benchmark,
                run_id=run_id, example_item_id=unit.example_item_id,
                prompt_tokens=usage.get("prompt_tokens"),
                completion_tokens=usage.get("completion_tokens"),
                provenance=("chunked" if unit.needs_chunking else "whole"),
                n_chunks=n_ch,
            )
            store.append(record)
            # Measured, never acted on. The validator is a reporter: a graph with
            # errors is stored exactly as it came back, because dropping it here would
            # make every downstream number a measurement of the validator.
            check = validate_graph(graph, key=unit.example_item_id,
                                   source=unit.source.document)
            if check.n_errors:
                n_error_graphs += 1
            if check.n_warns:
                n_warn_graphs += 1
            gen_in += usage.get("prompt_tokens") or 0
            gen_out += usage.get("completion_tokens") or 0
            n_written += 1
            print("c" if cached else ("." if not check.n_errors else "!"),
                  end="", flush=True)
            if index % 40 == 0:
                print(f"  {index}/{plan.n_calls}")
    except (DailyQuotaExhausted, FatalAPIError, KeyboardInterrupt) as exc:
        stopped_early = exc
    print()

    manifest.n_calls = client.stats.calls
    manifest.n_cached = client.stats.cached
    manifest.n_retries = client.stats.retries
    manifest.n_truncation_retries = n_trunc
    manifest.providers_observed = sorted(client.stats.providers)
    manifest.finished_utc = datetime.now(timezone.utc).isoformat()
    cli_usage = getattr(client, "usage_report", None)
    if callable(cli_usage):
        manifest.cli_usage = cli_usage()
    store_sha = sha256_file(store_path) if store_path.exists() else ""
    manifest.graphs = {
        **(manifest.graphs or {}),
        "store_sha256": store_sha,
        "n_written": n_written,
        "n_failed": n_failed,
        "n_empty_retries": n_empty,
        # The CLI agent-loop signal: more than one tool_use block means the CLI's agent loop
        # rejected an attempt and re-sent the whole prompt. It was measured at 37% on the
        # simple verdict schema at n=600; this schema is far larger, so that rate does
        # not carry over and this is the number that settles it.
        "n_looped_calls": n_looped,
        "n_graphs_with_errors": n_error_graphs,
        "n_graphs_with_warnings": n_warn_graphs,
        "generation_prompt_tokens": gen_in,
        "generation_completion_tokens": gen_out,
        "n_in_store_after": len(store),
        "generators_after": store.generators(),
        "complete": stopped_early is None and n_failed == 0,
    }
    manifest.write()

    report_path = store_path.with_name(
        store_path.stem.replace("graphs_", "graph_generation_", 1) + ".json")
    write_text_retry(report_path, json.dumps(_report(
        manifest, plan, store, store_path, store_sha, failures), indent=2,
        sort_keys=True) + "\n")

    print(f"\nwrote  {n_written} graph(s) to {store_path}")
    print(f"store  {len(store)} distinct graph(s), generators {store.generators()}")
    print(f"calls  {client.stats.calls} fresh, {client.stats.cached} cached, "
          f"{client.stats.retries} retries, {n_trunc} truncation retries, "
          f"{n_empty} empty retries, {n_failed} failed, {n_looped} looped")
    print(f"graphs {gen_in:,} prompt / {gen_out:,} completion tokens across "
          f"{n_written} graph(s) written")
    if n_error_graphs or n_warn_graphs:
        print(f"\n⚠️  {n_error_graphs} graph(s) carry a structural ERROR and "
              f"{n_warn_graphs} carry a WARNING. They were STORED anyway — the validator "
              f"is a reporter, not a gate. Read them with:")
        print(f"    python -m src.graph.validate --store {store_path} "
              f"--items {items_path}")
    print(f"report {report_path}   (counts and lengths only — committable)")
    print(f"store  sha256 {store_sha}")
    if manifest.cli_usage:
        for bucket in ("fresh", "total_including_cached"):
            row = manifest.cli_usage.get(bucket) or {}
            print(f"tokens {bucket:24s} calls={row.get('calls')} "
                  f"in={row.get('prompt_tokens'):,} out={row.get('output_tokens'):,} "
                  f"side_model={row.get('side_model_tokens')}")
    if failures:
        print(f"\n⚠️  {len(failures)} failure(s); first few:")
        for line in failures[:5]:
            print(f"    {line}")
    if stopped_early is not None:
        print(f"\n⛔ STOPPED EARLY: {stopped_early}")
        print("Every finished graph is in the store. Re-invoke to resume:\n")
        print(f"    {_resume_command(argv_for_resume)}\n")
        return 130 if isinstance(stopped_early, KeyboardInterrupt) else 1
    return 1 if n_failed else 0


def _report(manifest: RunManifest, plan: GraphPlan, store: GraphStore,
            store_path: Path, store_sha: str, failures: list[str]) -> dict[str, Any]:
    """The committable half of the output: counts and character lengths, never text."""
    return {
        "run_id": manifest.run_id,
        "generated_utc": manifest.finished_utc,
        "items_path": manifest.items_path,
        "items_sha256": manifest.items_sha256,
        "model_key": manifest.model_key,
        "sub_condition": manifest.sub_condition,
        "provider_api": manifest.provider_api,
        "n_items": plan.n_items,
        "n_distinct_documents": plan.n_distinct,
        "store_path": str(store_path),
        "store_sha256": store_sha,
        "graphs": manifest.graphs,
        "n_calls_fresh": manifest.n_calls,
        "n_calls_cached": manifest.n_cached,
        "cli_usage": manifest.cli_usage,
        "n_failures": len(failures),
        # Error strings only, and truncated. A client error can quote a request body,
        # which on this pipeline means source text.
        "failures": [f[:200] for f in failures[:20]],
    }


def _main(argv: list[str] | None = None) -> int:
    configure_console()
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--items", default="items/items_pilot.jsonl")
    parser.add_argument("--model", default="claude-sonnet-5-cc",
                        choices=available_models(),
                        help="⚠️ defaults to the subscription route, NOT to `nemotron` "
                             "as `src.run` does: this costs no money. Pass --model "
                             "explicitly for anything else.")
    parser.add_argument("--sub", dest="sub_condition", default="effort_high",
                        help="arm of the sweep; valid values depend on --model")
    parser.add_argument("--limit", type=int, default=None)
    parser.add_argument("--benchmark", default=None,
                        choices=("climatecheck", "triviaplus"))
    parser.add_argument(
        "--item-ids-from", default=None,
        help="pin the draw to exactly the item ids in this predictions-shaped file. "
             "⛔ `--limit` cannot reproduce a length-varied draw: stratified_subsample "
             "buckets on (benchmark, gold_3class) and is blind to document length.")
    parser.add_argument("--out", default=None,
                        help="store path. ⛔ Must be named graphs_*.jsonl — the PREFIX "
                             "is what .gitignore matches, and a graph is source-derived "
                             "text.")
    parser.add_argument(
        "--no-auto-chunk", dest="auto_chunk", action="store_false", default=True,
        help="By default a document whose projected output exceeds the model's "
             "ceiling is graphed CHUNK BY CHUNK automatically, because a single call "
             "would truncate and yield nothing. Pass this to disable that and let such "
             "a document fail instead. ⛔ A chunked graph is a DEPARTURE from the design — no "
             "link in it spans a chunk boundary — and its store record says so "
             "(provenance='chunked').")
    parser.add_argument("--chunk-chars", type=int, default=DEFAULT_CHUNK_CHARS,
                        help="size of each chunk when auto-chunking")
    parser.add_argument(
        "--slim", action="store_true",
        help="use the SLIM extraction schema and prompt: concepts keep "
             "id/name/aliases/kind plus the assumption marker, links keep "
             "id/members/label/polarity/attribution. No rationale, no definitions, "
             "no attributes beyond the assumption marker. ⛔ Its own tool_schema_sha "
             "and prompt_sha256, so slim graphs land in their own store addresses "
             "and the FULL arm stays runnable and untouched.")
    parser.add_argument("--dry-run", action="store_true",
                        help="report the plan and write nothing")
    parser.add_argument("--cache-dir", default="cache")
    parser.add_argument("--results-dir", default=str(RESULTS_DIR))
    parser.add_argument("--daily-budget", type=int, default=950)
    parser.add_argument("--stop-at-utilization", type=float, default=0.95)
    parser.add_argument("--skip-quota-check", action="store_true")
    parser.add_argument("--allow-paid", action="store_true")
    args = parser.parse_args(argv)

    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(name)s: %(message)s")
    for noisy in ("httpx", "huggingface_hub", "urllib3", "filelock", "requests"):
        logging.getLogger(noisy).setLevel(logging.WARNING)

    return generate(
        items_path=Path(args.items), model=args.model,
        sub_condition=args.sub_condition, limit=args.limit,
        benchmark=args.benchmark,
        item_ids_from=(Path(args.item_ids_from) if args.item_ids_from else None),
        out=Path(args.out) if args.out else None,
        cache_dir=Path(args.cache_dir), results_dir=Path(args.results_dir),
        daily_budget=args.daily_budget, slim=args.slim,
        stop_at_utilization=(args.stop_at_utilization
                             if args.stop_at_utilization > 0 else None),
        dry_run=args.dry_run, allow_paid=args.allow_paid,
        skip_quota_check=args.skip_quota_check,
        auto_chunk=args.auto_chunk, chunk_chars=args.chunk_chars,
    )


if __name__ == "__main__":
    raise SystemExit(_main())
