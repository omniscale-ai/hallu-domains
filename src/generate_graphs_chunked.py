"""Generate graphs for documents too long for one call, chunk by chunk.

Chunking makes a long document graphable at all, and a run that does not finish still
leaves a partial result.

**Read :mod:`src.graph.chunked`'s docstring before reading any table from this.** A
chunked graph departs from the graph design (the whole document in one call): the
extractor sees a fragment rather than the document, so no link can span a chunk boundary and the same concept recurs across chunks.
That cost is structural and no merge removes it.

**Every call goes through the same machinery as the whole-document path** — this module
reuses :func:`src.generate_graphs._generate_one` rather than reimplementing it, so the
response cache, the truncation and empty-graph retries with their eviction, the forced tool
call, the CLI's ``StructuredOutput`` rename and the clean stop on a spent usage window all
behave identically. The
only thing that differs is what text goes in.

**Partial results are the design, not a fallback.** Each chunk is appended to the store
the moment it returns, addressed on the chunk's own text hash, so a run killed or stopped
part-way keeps every finished chunk and re-invoking calls only for the rest.

**The chunk store never holds a record under the full document's hash.** That address
means "graphed whole, in one call"; filling it with a stitched object would make a chunked
run indistinguishable from an unchunked one everywhere downstream. ``--merge-out`` writes
the stitched view as a plain JSON report.

**``--merge-store`` is the one way a chunked graph can be judged, and it is deliberately
loud.** A ``GR`` run addresses the store by the document's hash, so a merged graph has to
sit at that address to be judged at all. The relaxation is bounded three ways: it is a
separate store file, its filename must contain ``mergedchunks`` (enforced at write), and
every prediction row carries ``graphs_store`` — so a run judged on stitched chunks names
itself in its own output and can never be mistaken for a whole-document run.
"""

from __future__ import annotations

import argparse
import json
import logging
import sys
from pathlib import Path
from typing import Any

from src.artifacts import configure_console, read_items, write_text_retry
from src.client import ClientError, DailyQuotaExhausted, FatalAPIError
from src.generate_graphs import WorkUnit, _generate_one
from src.graph.chunked import (
    DEFAULT_CHUNK_CHARS, chunk_inputs, merge_chunk_graphs,
)
from src.graph.prompts import GraphPromptError, document_input, load_graph_extract_prompts
from src.graph.schema import GRAPH_CONDITION, graph_schema_sha
from src.graph.store import GraphRecord, GraphStore, GraphStoreError, source_sha256
from src.graph.validate import validate_graph
from src.hydrate import hydrate
from src.manifest import RunManifest, new_run_id
from src.models import PaidEndpointRefused, assert_free, available_models, get_model
from src.run import (
    MAX_CONSECUTIVE_CLIENT_ERRORS, _account_label, _client_for, _load_item_ids,
)

logger = logging.getLogger(__name__)

__all__ = ["generate_chunked"]


def generate_chunked(
    *,
    items_path: Path,
    model: str,
    sub_condition: str,
    out: Path,
    item_ids_from: Path | None = None,
    chunk_chars: int = DEFAULT_CHUNK_CHARS,
    merge_out: Path | None = None,
    merge_store: Path | None = None,
    cache_dir: Path = Path("cache"),
    daily_budget: int | None = None,
    stop_at_utilization: float | None = 0.95,
    allow_paid: bool = False,
    dry_run: bool = False,
) -> int:
    configure_console()
    spec = get_model(model)
    try:
        sub = spec.sub(sub_condition)
    except KeyError as exc:
        print(f"ABORT: {exc}")
        return 1
    try:
        assert_free(spec, allow_paid=allow_paid)
    except PaidEndpointRefused as exc:
        print(f"ABORT: {exc}")
        return 1
    # Whether this item file may be run at all (src.final_benchmark.run_refusal), before it is read
    from src import final_benchmark as FB

    set_refusal = FB.run_refusal(spec.key, items_path)
    if set_refusal:
        print(f"ABORT: {set_refusal}")
        return 1

    items = read_items(items_path)
    if item_ids_from:
        wanted = _load_item_ids(item_ids_from)
        items = [i for i in items if i["item_id"] in wanted]
        missing = wanted - {i["item_id"] for i in items}
        if missing:
            print(f"ABORT: {len(missing)} pinned id(s) absent from {items_path}: "
                  f"{sorted(missing)[:3]}")
            return 1
    if not items:
        print("ABORT: no items selected")
        return 1

    try:
        prompts = load_graph_extract_prompts()
    except GraphPromptError as exc:
        print(f"ABORT: {exc}")
        return 1

    hydrated = hydrate(items)
    try:
        store = GraphStore(out).load()
    except GraphStoreError as exc:
        print(f"ABORT: {exc}")
        return 1

    print(f"model        : {spec.key}  ({spec.model_id})")
    print(f"sub-condition: {sub.name}")
    print(f"prompt       : sha256 {prompts.prompt_sha256}")
    print(f"tool schema  : {graph_schema_sha()}")
    print(f"chunk size   : {chunk_chars:,} chars")
    print(f"store        : {out}  ({len(store)} graph(s) already)")
    print("\n⛔ CHUNKED EXTRACTION IS A DEPARTURE FROM THE DESIGN. The extractor sees a")
    print("   FRAGMENT, not the document: no link can span a chunk boundary, and the")
    print("   same concept recurs across chunks. Say so wherever this is scored.\n")

    address = dict(prompt_sha256=prompts.prompt_sha256, model_key=spec.key,
                   sub_condition=sub.name, tool_schema_sha=graph_schema_sha())

    plan: list[tuple[dict[str, Any], Any, Any]] = []
    for item in hydrated:
        source = document_input(item)
        pairs = chunk_inputs(source, limit=chunk_chars)
        have = sum(1 for _, ci in pairs if store.get(ci, **address) is not None)
        print(f"  {source.item_id}  {len(source.document):,} ch -> {len(pairs)} chunk(s)"
              f"  ({have} already in the store, {len(pairs) - have} to call)")
        for chunk, ci in pairs:
            plan.append((item, chunk, ci))

    todo = [p for p in plan if store.get(p[2], **address) is None]
    print(f"\nTOTAL: {len(plan)} chunk(s), {len(plan) - len(todo)} cached, "
          f"{len(todo)} to call")
    if dry_run:
        print("--dry-run: nothing called, nothing written")
        return 0

    run_id = new_run_id(GRAPH_CONDITION, sub.name)
    cli_auth = None
    if spec.provider_api == "claude_cli":
        from src.client_claude_cli import claude_auth_status, resolve_claude_binary
        try:
            cli_auth = claude_auth_status(resolve_claude_binary())
        except Exception:                                   # noqa: BLE001
            cli_auth = None

    manifest = RunManifest(
        run_id=run_id, started_utc=__import__("datetime").datetime.now(
            __import__("datetime").timezone.utc).isoformat(),
        prompt_condition=GRAPH_CONDITION, sub_condition=sub.name,
        model=spec.model_id, model_key=spec.key, provider=spec.provider_tag,
        prompt_sha256=prompts.prompt_sha256, items_sha256="",
        items_path=str(items_path), n_items=len(hydrated), detector="graphs",
        cli_auth=cli_auth,
        notes=[f"CHUNKED graph generation, chunk_chars={chunk_chars}",
               "⛔ DEPARTURE from the graph condition's design: the extractor sees a fragment, not the document"],
    )
    print(f"manifest: {manifest.write()}")

    client = _client_for(spec, cache_dir=cache_dir, daily_budget=daily_budget,
                         stop_at_utilization=stop_at_utilization,
                         account_label=_account_label(cli_auth))

    n_written = n_failed = consecutive = 0
    stopped: BaseException | None = None
    print(f"\ncalling {len(todo)} chunk(s)...")
    try:
        for n, (item, chunk, ci) in enumerate(plan, start=1):
            if store.get(ci, **address) is not None:
                print(f"  [{n}/{len(plan)}] chunk {chunk.index}/{chunk.total} cached")
                continue
            unit = WorkUnit(source=ci, example_item_id=ci.item_id, n_items=1)
            try:
                graph, usage, _t, _e, cached, _b = _generate_one(
                    client, unit, prompts=prompts, sub=sub, spec=spec)
            except (DailyQuotaExhausted, FatalAPIError):
                # SubscriptionLimitExhausted subclasses DailyQuotaExhausted, which
                # subclasses ClientError, so a bare `except ClientError` below would
                # swallow a spent usage window and march on, recording one fabricated
                # failure per remaining chunk. This once burned 4 of 7 chunks that way.
                # These are whole-run conditions and must reach the
                # outer handler, which stops and keeps everything finished so far.
                raise
            except (GraphStoreError, ClientError) as exc:
                n_failed += 1
                consecutive += 1
                print(f"  [{n}/{len(plan)}] chunk {chunk.index}/{chunk.total} FAILED: "
                      f"{str(exc)[:160]}")
                if consecutive >= MAX_CONSECUTIVE_CLIENT_ERRORS:
                    # The consecutive-failure backstop: an exhaustion message we do not recognise would
                    # otherwise write a fabricated failure for every remaining chunk.
                    print(f"\n⚠️ STOPPING: {consecutive} consecutive chunk failures, "
                          f"each already past its retries. That is systemic, not bad "
                          f"luck. Finished chunks are KEPT; re-invoke to resume.")
                    break
                continue
            consecutive = 0
            rep = validate_graph(graph, key=ci.item_id, source=chunk.text)
            store.append(GraphRecord(
                source_sha256=source_sha256(ci), prompt_sha256=prompts.prompt_sha256,
                model_key=spec.key, sub_condition=sub.name,
                tool_schema_sha=graph_schema_sha(), graph=graph,
                source_chars=chunk.chars, benchmark=ci.benchmark, run_id=run_id,
                example_item_id=ci.item_id,
                prompt_tokens=usage.get("prompt_tokens"),
                completion_tokens=usage.get("completion_tokens")))
            n_written += 1
            print(f"  [{n}/{len(plan)}] chunk {chunk.index}/{chunk.total} "
                  f"{chunk.chars:,}ch -> {len(json.dumps(graph)):,}ch, "
                  f"{len(graph.get('concepts') or [])}c/{len(graph.get('links') or [])}l"
                  f"  err={len(rep.of('ERROR'))} warn={len(rep.of('WARN'))}"
                  f"{'  [cached]' if cached else ''}")
    except (DailyQuotaExhausted, FatalAPIError, KeyboardInterrupt) as exc:
        stopped = exc
        print(f"\n⚠️ STOPPED: {type(exc).__name__}: {str(exc)[:200]}")
        print("   Every finished chunk is KEPT. Re-invoke the same command to resume; "
              "finished chunks cost nothing.")

    print(f"\nwrote {n_written} chunk graph(s), {n_failed} failed, store now "
          f"{len(store)} record(s)")

    if merge_out:
        for item in hydrated:
            source = document_input(item)
            pairs = chunk_inputs(source, limit=chunk_chars)
            got = [store.get(ci, **address) for _, ci in pairs]
            have = [r.graph for r in got if r is not None]
            if not have:
                continue
            merged = merge_chunk_graphs(have)
            rep = validate_graph(merged, key=source.item_id, source=source.document)
            payload = {
                "item_id": source.item_id, "benchmark": source.benchmark,
                "source_chars": len(source.document),
                "chunk_chars": chunk_chars,
                "n_chunks_total": len(pairs), "n_chunks_present": len(have),
                "complete": len(have) == len(pairs),
                "prompt_sha256": prompts.prompt_sha256,
                "model_key": spec.key, "sub_condition": sub.name,
                "tool_schema_sha": graph_schema_sha(),
                "n_concepts": len(merged["concepts"]), "n_links": len(merged["links"]),
                "n_errors": len(rep.of("ERROR")), "n_warnings": len(rep.of("WARN")),
                "caveat": ("CHUNKED: the extractor saw a fragment, not the document. "
                           "No link can span a chunk boundary."),
                "graph": merged,
            }
            merge_out.parent.mkdir(parents=True, exist_ok=True)
            write_text_retry(merge_out, json.dumps(payload, indent=2,
                                                   ensure_ascii=False))
            state = "COMPLETE" if payload["complete"] else "PARTIAL"
            print(f"\nmerged view ({state}: {len(have)}/{len(pairs)} chunks) -> "
                  f"{merge_out}")
            if merge_store is not None:
                _write_merge_store(merge_store, source=source, merged=merged,
                                   prompts=prompts, spec=spec, sub=sub, run_id=run_id,
                                   complete=payload["complete"],
                                   n_present=len(have), n_total=len(pairs))
            print(f"  {payload['n_concepts']} concepts / {payload['n_links']} links, "
                  f"{len(json.dumps(merged)):,} chars from a "
                  f"{payload['source_chars']:,}-char document "
                  f"({len(json.dumps(merged)) / payload['source_chars']:.1f}x)")
            print(f"  ERROR {payload['n_errors']} / WARN {payload['n_warnings']} "
                  f"(never summed)")
    return 1 if (stopped or n_failed) else 0


def _write_merge_store(path: Path, *, source, merged, prompts, spec, sub, run_id,
                       complete: bool, n_present: int, n_total: int) -> None:
    """Put the stitched graph where a ``GR`` run can address it — loudly.

    This is the one place a chunked graph reaches the document's own address, which the
    chunk store deliberately never does. Three things stop it passing as a whole-document
    graph: it is a separate file, its name must carry ``mergedchunks``, and every
    prediction row records ``graphs_store``. A run judged on stitched chunks therefore
    names itself in its own output.
    """
    if "mergedchunks" not in path.name:
        raise GraphStoreError(
            f"a merged-chunk store must carry 'mergedchunks' in its filename, got "
            f"{path.name!r}. The name is the only marker travelling with the file that "
            f"says its graphs were stitched from fragments rather than read whole, and a "
            f"GR run addresses it exactly as it addresses a real one."
        )
    st = GraphStore(path).load()
    st.append(GraphRecord(
        source_sha256=source_sha256(source), prompt_sha256=prompts.prompt_sha256,
        model_key=spec.key, sub_condition=sub.name,
        tool_schema_sha=graph_schema_sha(), graph=merged,
        source_chars=len(source.document), benchmark=source.benchmark, run_id=run_id,
        example_item_id=source.item_id, prompt_tokens=None, completion_tokens=None))
    state = "COMPLETE" if complete else f"PARTIAL {n_present}/{n_total}"
    print(f"merged graph written to {path}  ({state})")
    print("  ⛔ STITCHED FROM CHUNKS. No link spans a chunk boundary and concepts recur.")
    print(f"  Judge it with:  --graphs {path} "
          f"--graphs-model {spec.key} --graphs-sub {sub.name}")


def _main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("--items", type=Path, default=Path("items/items_pilot.jsonl"))
    p.add_argument("--model", default="claude-opus-5-cc", choices=available_models())
    p.add_argument("--sub", dest="sub_condition", default="effort_xhigh")
    p.add_argument("--item-ids-from", type=Path, default=None)
    p.add_argument("--out", type=Path, required=True,
                   help="graph store; must be named graphs_*.jsonl")
    p.add_argument("--chunk-chars", type=int, default=DEFAULT_CHUNK_CHARS)
    p.add_argument("--merge-out", type=Path, default=None,
                   help="write the stitched whole-document view here as JSON. A REPORT, "
                        "never a store row.")
    p.add_argument("--merge-store", type=Path, default=None,
                   help="ALSO write the stitched graph into this store, so a GR run can "
                        "JUDGE it. Requires --merge-out. The filename MUST contain "
                        "'mergedchunks' — it is the only marker that travels with the "
                        "file to say the graph was stitched from fragments.")
    p.add_argument("--cache-dir", type=Path, default=Path("cache"))
    p.add_argument("--daily-budget", type=int, default=None)
    p.add_argument("--stop-at-utilization", type=float, default=0.95)
    p.add_argument("--allow-paid", action="store_true")
    p.add_argument("--dry-run", action="store_true")
    a = p.parse_args(argv)
    return generate_chunked(
        items_path=a.items, model=a.model, sub_condition=a.sub_condition, out=a.out,
        item_ids_from=a.item_ids_from, chunk_chars=a.chunk_chars,
        merge_out=a.merge_out, merge_store=a.merge_store,
        cache_dir=a.cache_dir, daily_budget=a.daily_budget,
        stop_at_utilization=(a.stop_at_utilization if a.stop_at_utilization
                             and a.stop_at_utilization > 0 else None),
        allow_paid=a.allow_paid, dry_run=a.dry_run)


if __name__ == "__main__":
    raise SystemExit(_main())
