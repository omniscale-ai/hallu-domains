"""Summary graph v2final on the 600-item OG pilot: one extraction call at effort_medium, two judge calls at effort_high.

Per item, one extraction call and two judge calls (graph + document, graph only), with the v2 prompt, schema,
judges and checks of the v2 probe (probe_summary_graph_v2.py), imported unchanged, and the probes' cache.
`version_kit("v2final")` is what every later summary-graph runner reuses.

    python -m src.summary_graph_runners.run_summary_graph_50 --pilot600 --versions v2final   # the 600-item OG pilot
    python -m src.summary_graph_runners.run_summary_graph_50 --pilot600 --report    # tables from stores + cache, no call

Exit 1 with the CLI's message on a spent usage window (the driver waits and resumes).
"""
from __future__ import annotations

import argparse
import json
import statistics
import sys
from pathlib import Path
from typing import Any

from src.summary_graph_runners import probe_summary_graph as P1
from src.summary_graph_runners import probe_summary_graph_v2 as P2
from src.client import ClientError, DailyQuotaExhausted
from src.hydrate import hydrate
from src.models import get_model
from src.parse import tool_input_of, was_truncated
from src.run import _account_label, _call_with_truncation_retry, _client_for, _response_tool_name

ROOT = P1.ROOT
CONFIGS = [("v2final", "effort_medium")]


def generate_tolerant(client, sub, tool, prompts, item) -> tuple[dict[str, Any], Any, str]:
    system, user, qb, psha = prompts
    messages = P1.render_extraction(system, user, qb, document=item["evidence"],
                                    claim=item["candidate"], query=item.get("query"))
    shared = dict(item_id=f"{item['item_id']}#sg2:extract", prompt_condition="SG2",
                  sub_condition=sub.name, prompt_sha256=psha,
                  system_prefix=sub.system_prefix, tool_choice=sub.tool_choice)
    kwargs = {**shared, "messages": messages, "max_tokens": sub.max_tokens,
              "reasoning": sub.reasoning, "omit_reasoning": sub.reasoning is None,
              "extra_body": sub.extra_body or None, "tool": tool, **sub.call_kwargs()}
    for attempt in range(P2.MAX_EMPTY_RETRIES + 1):
        result = client.call(**kwargs)
        payload, _ = tool_input_of(result.body, _response_tool_name(client.spec, tool))
        graph, shape = P2.unwrap_envelope(payload)
        if not was_truncated(result.body) and isinstance(graph, dict) and graph.get("summaries"):
            return graph, result, shape
        print(f"    no usable graph (attempt {attempt + 1}) -- evicting and re-calling")
        client.evict(**shared, tool=tool)
    raise ClientError(f"{item['item_id']}: no usable summary graph after "
                      f"{P2.MAX_EMPTY_RETRIES} retries -- a failure, never an empty graph")
ARM_FILES = ("items/items_arm_scientific.jsonl", "items/items_arm_general.jsonl")
MAX_CONSECUTIVE_FAILURES = 5
RESULT_KEY = "summary_graph"


#: The whole OG pilot (--pilot600): the store names carry it.
ITEM_SET = "summarypilot600"


def store_path(ver: str, sub: str) -> Path:
    return ROOT / f"results/graphs/graphs_{ITEM_SET}_{ver}_sonnet5_{sub}.jsonl"   # gitignored


def read_jsonl(path: Path) -> list[dict[str, Any]]:
    return [json.loads(l) for l in path.read_text(encoding="utf-8").splitlines() if l.strip()]


# ------------------------------------------------------------------------------- versions
def version_kit(ver: str, lenient: bool = False) -> dict[str, Any]:
    """``lenient`` builds the judges on the lenient + list prompt; the graph-building prompt is the same either way.
    The judges' prompt hash is in their cache keys, so the two never share answers."""
    # `schema` is what the checks read and what the tool sends.
    schema = json.loads({"v2final": P2.SCHEMA}[ver].read_text(encoding="utf-8"))
    tool = {"type": "function", "function": {
        "name": "submit_summary_graph_v2",
        "description": ("Record the parts of the supplied document that bear on the supplied "
                        "statement as a summary graph. Do not decide whether the statement is true."),
        "parameters": schema}}
    prompts, (sgd, sgo) = P2.extraction_prompts(), P2.judge_prompts(lenient=lenient)
    gen = lambda client, spec, sub, it: generate_tolerant(client, sub, tool, prompts, it)  # noqa: E731
    return {"schema": schema, "prompts": prompts, "sgd": sgd, "sgo": sgo, "gen": gen,
            "check": P2.check_graph, "judge_tag": "sg2", "cond": ("SGD2", "SGO2"),
            "judge_prompt": "lenient" if lenient else "original"}


# ------------------------------------------------------------------------------- the run
def run(items: list[dict[str, Any]], subs: list[str], versions: list[str] | None = None) -> int:
    from src.client_claude_cli import (assert_usable_subscription, claude_auth_status,
                                       resolve_claude_binary)
    spec = get_model(P1.MODEL)
    judge_sub = spec.sub("effort_high")
    auth = claude_auth_status(resolve_claude_binary())
    for w in assert_usable_subscription(auth):
        print(f"  ⚠️ {w}")
    cli_auth = {k: auth.get(k) for k in ("email", "subscriptionType", "orgName") if auth and auth.get(k)}
    print(f"account {cli_auth.get('email')} · plan {cli_auth.get('subscriptionType')}", flush=True)
    client = _client_for(spec, cache_dir=P1.CACHE, daily_budget=None,
                         account_label=_account_label(cli_auth))
    P1.use_system_prompt_file(client)
    hydrated = {h["item_id"]: h for h in hydrate(read_jsonl(ROOT / "items/items_pilot.jsonl"))
                if h["item_id"] in {r["item_id"] for r in items}}

    for ver, sub_name in [c for c in CONFIGS if c[1] in subs and (not versions or c[0] in versions)]:
        kit, sub = version_kit(ver), spec.sub(sub_name)
        records: list[dict[str, Any]] = []
        failures = 0
        print(f"\n=== {ver} · extraction {sub_name} · prompt {kit['prompts'][3][:12]} ===", flush=True)
        try:
            for n, row in enumerate(items, 1):
                it = hydrated[row["item_id"]]
                iid = it["item_id"]
                try:
                    graph, gres, envelope = kit["gen"](client, spec, sub, it)
                except ClientError as exc:
                    failures += 1
                    records.append({"item_id": iid, "benchmark": it["benchmark"], "gold": it["gold_3class"],
                                    "failed": str(exc)[:300]})
                    print(f"  [{n:2d}] {iid}  FAILED: {str(exc)[:120]}", flush=True)
                    if failures >= MAX_CONSECUTIVE_FAILURES:
                        print(f"⛔ {failures} consecutive failures -- stopping", flush=True)
                        return 1
                    continue
                failures = 0
                gjson = json.dumps(graph, indent=2, ensure_ascii=False)
                fp = P1.sha256(gjson)[:12]
                verdicts, judge_keys = {}, {}
                for name, pset, cond in (("SGD", kit["sgd"], kit["cond"][0]), ("SGO", kit["sgo"], kit["cond"][1])):
                    kw = dict(graph=gjson, candidate=it["candidate"], query=it.get("query"))
                    if name == "SGD":
                        kw["evidence"] = it["evidence"]
                    res, parsed, _ = _call_with_truncation_retry(
                        client, item_id=f"{iid}#{kit['judge_tag']}:{fp}", messages=pset.render(**kw),
                        condition=cond, sub_condition=judge_sub.name,
                        prompt_sha256=pset.prompt_sha256, sub=judge_sub)
                    verdicts[name] = parsed.verdict or f"FAILED:{parsed.failure_kind or parsed.status}"
                    judge_keys[name] = res.cache_key
                records.append({"item_id": iid, "benchmark": it["benchmark"], "gold": it["gold_3class"],
                                "evidence_chars": it["evidence_chars"], "verdicts": verdicts,
                                "graph_fp": fp, "graph_chars": len(gjson),
                                "check": kit["check"](graph, kit["schema"], it["evidence"]),
                                "graph": graph, "extract_key": gres.cache_key, "judge_keys": judge_keys,
                                "envelope": envelope,
                                "version": ver, "sub": sub_name, "judge_sub": judge_sub.name,
                                "extract_prompt_sha": kit["prompts"][3], "model": P1.MODEL})
                print(f"  [{n:2d}] {iid:42s} gold {it['gold_3class']:13s} SGD {verdicts['SGD']:13s} "
                      f"SGO {verdicts['SGO']}", flush=True)
        except DailyQuotaExhausted as exc:
            write_store(ver, sub_name, records)
            print(f"\n⛔ usage window spent during {ver} {sub_name}: {exc}", flush=True)
            return 1
        write_store(ver, sub_name, records)
    return 0


def write_store(ver: str, sub: str, records: list[dict[str, Any]]) -> None:
    path = store_path(ver, sub)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in records),
                    encoding="utf-8", newline="\n")


# ------------------------------------------------------------------------------- report
def report(items: list[dict[str, Any]]) -> None:
    ids = [r["item_id"] for r in items]
    gold = {r["item_id"]: r["gold_3class"] for r in items}
    bench = {r["item_id"]: r["benchmark"] for r in items}
    raw = {}
    for k, run in enumerate(P1.RAW_SONNET_RUNS, 1):
        preds = {r["item_id"]: r["pred_3class"] for r in
                 read_jsonl(ROOT / f"results/predictions/predictions_{run}.jsonl") if r["item_id"] in gold}
        raw[f"raw Sonnet run {k}"] = preds
    arm_chars = [r["evidence_chars"] for f in ARM_FILES for r in read_jsonl(ROOT / f)]
    n_b = {b: sum(1 for i in ids if bench[i] == b) for b in ("climatecheck", "triviaplus")}

    def acc(preds: dict[str, str]) -> str:
        per = {b: sum(preds.get(i) == gold[i] for i in ids if bench[i] == b) for b in ("climatecheck", "triviaplus")}
        return (f"{sum(per.values()):3d}/{len(ids)}  (cc {per['climatecheck']:3d}/{n_b['climatecheck']} · "
                f"tp {per['triviaplus']:3d}/{n_b['triviaplus']})")

    print(f"=== ACCURACY, 3-class, on {ITEM_SET} ({len(ids)} statements; the raw runs read the document alone) ===")
    for name, preds in raw.items():
        print(f"  {name:32s} {acc(preds)}")
    for ver, sub in CONFIGS:
        path = store_path(ver, sub)
        if not path.exists():
            continue
        recs = {r["item_id"]: r for r in read_jsonl(path)}
        done = [i for i in ids if i in recs and "verdicts" in recs[i]]
        for j in ("SGD", "SGO"):
            preds = {i: recs[i]["verdicts"][j] for i in done}
            label = f"{ver} {sub.replace('effort_', '')} {'graph+doc' if j == 'SGD' else 'graph only'}"
            fixed = sum(preds[i] == gold[i] and raw["raw Sonnet run 1"].get(i) != gold[i] for i in done)
            broke = sum(preds[i] != gold[i] and raw["raw Sonnet run 1"].get(i) == gold[i] for i in done)
            print(f"  {label:32s} {acc(preds)}  vs raw run 1: fixed {fixed} broke {broke}"
                  f"{'' if len(done) == len(ids) else f'  [only {len(done)} done]'}")

    print("\n=== COST, without rewrites (cache reads 0.1x, no 2x write; judge = graph + document) ===")
    for ver, sub in CONFIGS:
        path = store_path(ver, sub)
        if not path.exists():
            continue
        recs = [r for r in read_jsonl(path) if "verdicts" in r]
        ext = [(r, P1.entry_for(P1.CACHE, r["extract_key"])) for r in recs]
        single = [(r, e) for r, e in ext if (P1.price_entry(e)["turns"] or 0) <= 2]
        reads = sorted(P1.price_entry(e)["read"] for _, e in single if P1.price_entry(e)["read"] > 5000)
        prefix = int(statistics.median(reads)) if reads else 0
        gen = [(r["evidence_chars"], P2.warm_price(e, prefix)) for r, e in single]
        jud = [(r["evidence_chars"], P1.price_entry(P1.entry_for(P1.CACHE, r["judge_keys"]["SGD"]))["usd"]) for r in recs]
        out = statistics.mean(P1.price_entry(e)["out"] for _, e in single)

        def fit(pts):   # least squares cost = a + b * document chars
            xs, ys = [p[0] for p in pts], [p[1] for p in pts]
            mx, my = statistics.mean(xs), statistics.mean(ys)
            b = sum((x - mx) * (y - my) for x, y in pts) / sum((x - mx) ** 2 for x in xs)
            return my - b * mx, b
        (ga, gb), (ja, jb) = fit(gen), fit(jud)
        simple = (statistics.mean(y for _, y in gen) + statistics.mean(y for _, y in jud)) * 3730
        adjusted = sum(ga + gb * c + ja + jb * c for c in arm_chars)
        print(f"  {ver} {sub.replace('effort_', ''):7s} graphs {len(recs)} · rewritten {len(ext) - len(single)} · "
              f"mean output {out:,.0f} tok · gen ${statistics.mean(y for _, y in gen):.4f} · judge "
              f"${statistics.mean(y for _, y in jud):.4f} · FULL RUN ${simple:,.0f} "
              f"(length-adjusted to the arms ${adjusted:,.0f})")


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--report", action="store_true")
    ap.add_argument("--subs", nargs="+", default=["effort_medium"], choices=["effort_medium"],
                    help="extraction efforts to run")
    ap.add_argument("--versions", nargs="+", choices=sorted({c[0] for c in CONFIGS}),
                    help="versions to run (default: all)")
    ap.add_argument("--pilot600", action="store_true",
                    help="the whole 600-item OG pilot (required: the item set this runner runs)")
    args = ap.parse_args(argv)
    if not args.pilot600:
        raise SystemExit("--pilot600 is required: the whole 600-item OG pilot is the item set this runner runs")
    items = [{k: r[k] for k in ("item_id", "benchmark", "gold_3class", "cluster_id", "evidence_chars")}
             for r in read_jsonl(ROOT / "items/items_pilot.jsonl")]
    if args.report:
        report(items)
        return 0
    # The original pilot is an older pilot, run only when named explicitly (ALLOW_PILOTS=og)
    from src import final_benchmark as FB

    set_refusal = FB.run_refusal(P1.MODEL, ROOT / "items/items_pilot.jsonl")
    if set_refusal:
        raise SystemExit(f"⛔ {set_refusal}")
    return run(items, args.subs, args.versions)


if __name__ == "__main__":
    sys.exit(main())
