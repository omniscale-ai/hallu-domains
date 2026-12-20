"""Run the stitch pass over a chunked graph and write the stitched result.

Read :mod:`src.graph.stitch` first. In short: chunked extraction cannot produce a link
between concepts from different chunks, so a chunked graph is missing every long-range
relationship the document draws. This pass supplies them, seeing the whole document plus a
code-built concept index.

One call per document, and it is cheap: the input is the document (~8,600 tokens for a
20,750-char one) plus the index, and the output is tens of links rather than hundreds of
concepts. What made single-call extraction impossible was the output ceiling, never the
input.

The result is written to a store whose filename must carry ``mergedchunks``, exactly as
:func:`src.generate_graphs_chunked._write_merge_store` requires, because a stitched graph
still sits at the document's own address and must name itself as stitched.
"""

from __future__ import annotations

import argparse
import json
import logging
from pathlib import Path
from typing import Any

from src.artifacts import configure_console, read_items, write_text_retry
from src.client import ClientError, DailyQuotaExhausted, FatalAPIError
from src.graph.prompts import document_input
from src.graph.schema import GRAPH_CONDITION, graph_schema_sha
from src.graph.stitch import (
    STITCH_RESULT_KEY, STITCH_TOOL, apply_stitch, concept_index, render_index,
    stitch_schema_sha,
)
from src.graph.store import GraphRecord, GraphStore, GraphStoreError, source_sha256
from src.graph.validate import validate_graph
from src.hydrate import hydrate
from src.models import PaidEndpointRefused, assert_free, available_models, get_model
from src.parse import extract_usage, tool_input_of, was_truncated
from src.run import _account_label, _client_for, _response_tool_name

logger = logging.getLogger(__name__)

PROMPT_DIR = Path("src/prompts")
SYSTEM_FILE = "graph_stitch_system.txt"
USER_FILE = "graph_stitch_user.txt"


def load_prompts() -> tuple[str, str, str]:
    """``(system, user_template, prompt_sha256)``."""
    import hashlib

    system = (PROMPT_DIR / SYSTEM_FILE).read_text(encoding="utf-8")
    user = (PROMPT_DIR / USER_FILE).read_text(encoding="utf-8")
    slots = set(__import__("re").findall(r"\{\{(\w+)\}\}", user))
    if slots != {"DOCUMENT", "INDEX"}:
        raise GraphStoreError(
            f"{USER_FILE} must use exactly {{{{DOCUMENT}}}} and {{{{INDEX}}}}, got {slots}")
    sha = hashlib.sha256((system + "\n---\n" + user).encode("utf-8")).hexdigest()
    return system, user, sha


def stitch_one(client, *, document: str, index_text: str, item_id: str, sub, spec,
               prompt_sha: str, system: str, user_template: str):
    """One stitch call. ``str.replace``, never ``str.format``: the prompt is dense
    with braces (it quotes JSON field names) and ``format`` would raise on the first."""
    user = user_template.replace("{{DOCUMENT}}", document).replace("{{INDEX}}", index_text)
    messages = [{"role": "system", "content": system},
                {"role": "user", "content": user}]
    shared = dict(item_id=f"{item_id}#graph:stitch", prompt_condition=GRAPH_CONDITION,
                  sub_condition=sub.name, prompt_sha256=prompt_sha,
                  system_prefix=sub.system_prefix, tool_choice=sub.tool_choice)
    result = client.call(**shared, messages=messages, max_tokens=sub.max_tokens,
                         reasoning=sub.reasoning, omit_reasoning=sub.reasoning is None,
                         extra_body=sub.extra_body or None, tool=STITCH_TOOL,
                         **sub.call_kwargs())
    if was_truncated(result.body):
        raise GraphStoreError(f"{item_id}: stitch call truncated at "
                              f"max_tokens={sub.max_tokens}")
    payload, n_blocks = tool_input_of(
        result.body, _response_tool_name(client.spec, STITCH_TOOL),
        unwrap_key=STITCH_RESULT_KEY)
    links = (payload or {}).get("links") or []
    return links, extract_usage(result.body), n_blocks, result.from_cache


def main(argv: list[str] | None = None) -> int:
    configure_console()
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("--items", type=Path, default=Path("items/items_pilot.jsonl"))
    p.add_argument("--item-ids-from", type=Path, required=True)
    p.add_argument("--merged", type=Path, required=True,
                   help="the merged view written by --merge-out")
    p.add_argument("--out", type=Path, required=True,
                   help="store for the stitched graph; name must carry 'mergedchunks'")
    p.add_argument("--report", type=Path, default=None)
    p.add_argument("--model", default="claude-opus-5-cc", choices=available_models())
    p.add_argument("--sub", dest="sub_condition", default="effort_xhigh")
    p.add_argument("--cache-dir", type=Path, default=Path("cache"))
    p.add_argument("--allow-paid", action="store_true")
    p.add_argument("--dry-run", action="store_true")
    a = p.parse_args(argv)

    if "mergedchunks" not in a.out.name:
        print(f"ABORT: the output store must carry 'mergedchunks' in its filename, got "
              f"{a.out.name!r} — a stitched graph sits at the document's own address and "
              f"must name itself as stitched rather than whole.")
        return 1

    spec = get_model(a.model)
    try:
        sub = spec.sub(a.sub_condition)
        assert_free(spec, allow_paid=a.allow_paid)
    except (KeyError, PaidEndpointRefused) as exc:
        print(f"ABORT: {exc}")
        return 1
    # Whether this item file may be run at all (src.final_benchmark.run_refusal), before it is read
    from src import final_benchmark as FB

    set_refusal = FB.run_refusal(spec.key, a.items)
    if set_refusal:
        print(f"ABORT: {set_refusal}")
        return 1

    system, user_template, prompt_sha = load_prompts()
    merged = json.loads(a.merged.read_text(encoding="utf-8"))
    graph = merged["graph"]
    idx = concept_index(graph)
    index_text = render_index(idx)

    from src.run import _load_item_ids
    wanted = _load_item_ids(a.item_ids_from)
    items = [i for i in read_items(a.items) if i["item_id"] in wanted]
    h = hydrate(items)[0]
    src = document_input(h)

    print(f"model        : {spec.key} / {sub.name}")
    print(f"stitch prompt: sha256 {prompt_sha}")
    print(f"tool schema  : {stitch_schema_sha()}")
    print(f"document     : {len(src.document):,} chars")
    print(f"index        : {len(idx)} concepts, {len(index_text):,} chars")
    print(f"base graph   : {len(graph['concepts'])} concepts, {len(graph['links'])} links "
          f"(all within-chunk)")
    if a.dry_run:
        print("\n--dry-run: nothing called. First 1,200 chars of the index:\n")
        print(index_text[:1200])
        return 0

    client = _client_for(spec, cache_dir=a.cache_dir, daily_budget=None,
                         stop_at_utilization=0.95, account_label="")
    print("\ncalling the stitch pass...")
    try:
        links, usage, n_blocks, cached = stitch_one(
            client, document=src.document, index_text=index_text, item_id=src.item_id,
            sub=sub, spec=spec, prompt_sha=prompt_sha, system=system,
            user_template=user_template)
    except (DailyQuotaExhausted, FatalAPIError, ClientError, GraphStoreError) as exc:
        print(f"STOPPED: {type(exc).__name__}: {str(exc)[:300]}")
        return 1

    stitched, rejected = apply_stitch(graph, links)
    print(f"\nreturned {len(links)} link(s); {len(links) - len(rejected)} accepted, "
          f"{len(rejected)} rejected"
          f"{'  [cached]' if cached else ''}  tool_use blocks {n_blocks}")
    for r in rejected[:8]:
        print(f"  rejected: {r}")

    rep = validate_graph(stitched, key=src.item_id, source=src.document)
    print(f"\nstitched graph: {len(stitched['concepts'])} concepts, "
          f"{len(stitched['links'])} links "
          f"(+{len(stitched['links']) - len(graph['links'])} cross-chunk)")
    print(f"  ERROR {len(rep.of('ERROR'))} / WARN {len(rep.of('WARN'))} (never summed)")

    store = GraphStore(a.out).load()
    store.append(GraphRecord(
        source_sha256=source_sha256(src), prompt_sha256=merged["prompt_sha256"],
        model_key=spec.key, sub_condition=sub.name,
        tool_schema_sha=graph_schema_sha(), graph=stitched,
        source_chars=len(src.document), benchmark=src.benchmark,
        run_id="stitch", example_item_id=src.item_id,
        # The record says how it was built. "chunked+stitched" is not "whole": the
        # concepts still came from fragments, and only the cross-chunk links saw the
        # document entire.
        provenance="chunked+stitched", n_chunks=merged.get("n_chunks_total")))
    print(f"\nwrote {a.out}  (provenance='chunked+stitched')")
    # The record is addressed by the stitch generator, so two stitch arms over the same
    # merged graph land at different addresses and cannot overwrite each other. The
    # extraction generator is a different thing and is reported here so it is not lost.
    print(f"  extraction generator : {merged.get('model_key')}/"
          f"{merged.get('sub_condition')}  ({merged.get('n_chunks_total')} chunks)")
    print(f"  stitch generator     : {spec.key}/{sub.name}")
    print(f"  judge it with: --graphs {a.out} --graphs-model {spec.key} "
          f"--graphs-sub {sub.name}")
    if a.report:
        a.report.parent.mkdir(parents=True, exist_ok=True)
        write_text_retry(a.report, json.dumps({
            "item_id": src.item_id, "stitch_prompt_sha256": prompt_sha,
            "stitch_tool_schema_sha": stitch_schema_sha(),
            "stitch_model_key": spec.key, "stitch_sub_condition": sub.name,
            "extraction_model_key": merged.get("model_key"),
            "extraction_sub_condition": merged.get("sub_condition"),
            "n_chunks": merged.get("n_chunks_total"),
            "n_concepts": len(stitched["concepts"]),
            "n_links_before": len(graph["links"]),
            "n_links_after": len(stitched["links"]),
            "n_returned": len(links), "n_rejected": len(rejected),
            "rejected": rejected, "usage": usage, "tool_use_blocks": n_blocks,
            "n_errors": len(rep.of("ERROR")), "n_warnings": len(rep.of("WARN")),
            "graph": stitched,
        }, indent=2, ensure_ascii=False))
        print(f"wrote {a.report}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
