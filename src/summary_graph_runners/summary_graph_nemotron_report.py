"""Record + T1..T11 for a Nemotron summary-graph replicate on the mirrored pilot.

Also MiMo's and a Claude model's, run by run_summary_graph_claude_mirror.py
(`--model claude-sonnet-5-5-cc --gen-sub effort_medium`). Every Claude-only branch below keys on MODEL_TEXT or on the cache entry's
own shape, so the Nemotron and MiMo records re-derive byte for byte (`_write_once` checks).

Reads the gitignored graph stores (one per mirror half), the run state files and the run's
own cache, and writes:

    results/summary_graph/summarygraph_v2_mirror_pilot_<half>_<model>_<sub>_<tag>.jsonl
        one row per statement: ids, gold, both judges' verdicts, graph size and wrapping,
        every call's tokens (no document, statement or graph text)
    results/summary_graph/summarygraph_v2_mirror_pilot_<model>_<sub>_<tag>_run.json
        what was run: model, arms, prompt/schema hashes, dates, counts, the cache check
    results/summary_graph/predictions_<launch>_cond<SGD|SGO>_<sub>.jsonl
        one per half per judge, predictions-shaped. Not in results/predictions/: every
        file there must resolve to a src.run manifest (tests/test_report_t9.py).
    results/full_mirror_pilot_runs/llm_with_summary_graph/
        tables_summary_graph_{doc,only}_<sub>_mirror_pilot_ultra_<tag>/   T1..T11

The two halves are one report per judge (repeatable sources, grouped by arm), exactly as
src.report does for the raw mirror runs. `balanced=False`: src.report refuses --balanced on
an armed item file, because the mirror is not balanced by construction.

The cache check: a replicate is only a replicate if every scored call was made fresh into
this run's own cache. This asserts the cache holds exactly one extraction entry per graphed
statement and one entry per judge per graphed statement, and nothing else -- 1:1 with the
scored calls. It refuses to write anything if the run is incomplete.

    python -m src.summary_graph_runners.summary_graph_nemotron_report --tag run1            # refuses to overwrite

--judges SGD reports only the graph + document judge (Nemotron run 2: the graph-only judge was
dropped after its first leg). Verdicts a judge was never asked for are "not
asked", never a failure; the ones it did give stay in the record and in the cache check, but
get no predictions file and no tables. The default reports both, byte for byte as before.
"""
from __future__ import annotations

import argparse
import collections
import hashlib
import json
import sys
from datetime import datetime
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from src.summary_graph_runners import probe_summary_graph as P1  # noqa: E402
from src.parse import reasoning_text  # noqa: E402
from src.paths import resolve_cache_dir  # noqa: E402
from src.report import _table, build_all_tables  # noqa: E402

HALVES = ("scientific", "general")
RECORD_DIR = ROOT / "results" / "summary_graph"
TIER = ROOT / "results" / "full_mirror_pilot_runs" / "llm_with_summary_graph"
#: which benchmark's two halves the run covers. The mirrored pilot is the default and its names are the ones
#: every earlier record carries; the final matched benchmark and its pilots were added after it.
BENCHMARKS = {
    "mirror": {"stem": "mirror_pilot_{half}", "label": "mirror_pilot", "tier": TIER,
               "what": "mirrored pilot, both halves", "halves": "one per mirrored-pilot half"},
    "final": {"stem": "bandmatched_four_{half}", "label": "final_four",
              "tier": ROOT / "results" / "full_benchmarks_run" / "llm_with_summary_graph",
              "what": "final matched benchmark (option 4), both halves",
              "halves": "one per half of the final matched benchmark"},
    # the final-benchmark pilot, 300 + 300 verbatim rows of the final benchmark
    "final_pilot": {"stem": "final_pilot_{half}", "label": "final_pilot",
                    "tier": ROOT / "results" / "full_final_pilot_runs" / "llm_with_summary_graph",
                    "what": "final-benchmark pilot, both halves",
                    "halves": "one per half of the final-benchmark pilot"},
    # the big pilot, 479 + 491 verbatim rows of the final benchmark: the statement set the paper
    # reports. The CLI runner (run_summary_graph_claude_mirror.py) knows its files through
    # src.final_benchmark.is_final_family_file: the text digests, the pictures, the lenient + list judges.
    "final_bigpilot": {"stem": "final_bigpilot_{half}", "label": "final_bigpilot",
                       "tier": ROOT / "results" / "full_final_bigpilot_runs" / "llm_with_summary_graph",
                       "what": "big pilot, both halves", "halves": "one per half of the big pilot"},
}
JUDGES = {"SGD": ("judge_graph_doc", "doc", "the summary graph and the document"),
          "SGO": ("judge_graph_only", "only", "the summary graph only")}
CACHE_COND = {"SGD": "SGD2", "SGO": "SGO2"}
#: per-model wording and names. Nemotron's entries reproduce its run-1 record and tables byte for
#: byte (the record files refuse to change).
MODEL_TEXT = {
    "nemotron": {"name": "Nemotron 3 Ultra", "suffix": "ultra",
                 "endpoint": "free NVIDIA, tool_choice forced"},
    "mimo-v2-6-pro": {"name": "MiMo-V2.6-Pro", "suffix": "mimo_v26pro",
                      "endpoint": "paid DeepInfra fp8, tool_choice forced"},
    # the Claude subscription route. `via` and `runner` default to the
    # OpenRouter wording for the two entries above; `reasoning_reported` False because this
    # route has no separate thinking-token count (it is inside output_tokens).
    "claude-sonnet-5-5-cc": {"name": "Claude Sonnet 5.5", "suffix": "sonnet55_subscription",
                             "endpoint": "Claude Code CLI subscription, --json-schema",
                             "via": "via the Claude Code CLI (subscription)",
                             "runner": "src/summary_graph_runners/run_summary_graph_claude_mirror.py",
                             "reasoning_reported": False},
}
BANNED = ('"evidence"', '"candidate"', '"query"', '"summaries"', '"text"', '"reasoning"')


def _write_once(path: Path, text: str, force: bool) -> None:
    """Write a committed record file. If it already exists, a re-run must reproduce it
    exactly (the record is derived from the store and the cache, so it should); anything
    else is refused unless --force, so a record is never silently changed."""
    if path.exists() and not force:
        if path.read_text(encoding="utf-8") != text:
            raise SystemExit(f"⛔ {path.relative_to(ROOT)} exists and would CHANGE -- refusing "
                             f"(re-run with --force only if the change is intended)")
        return
    path.write_text(text, encoding="utf-8", newline="\n")


def _load(path: Path) -> list[dict[str, Any]]:
    return [json.loads(l) for l in path.read_text(encoding="utf-8").splitlines() if l.strip()]


def _usage(entry: dict[str, Any]) -> dict[str, Any]:
    body = entry.get("response") or {}
    u = body.get("usage") or {}
    if "cli_raw" in entry:
        # the Claude Code CLI route: an Anthropic-shaped body. Prompt tokens include cache
        # writes and reads; no separate thinking count exists here, so None, never a 0
        # that reads as "did not think". OpenRouter entries carry no cli_raw.
        return {"prompt_tokens": sum(u.get(k) or 0 for k in ("input_tokens", "cache_creation_input_tokens",
                                                             "cache_read_input_tokens")),
                "completion_tokens": u.get("output_tokens"), "reasoning_tokens": None,
                "reasoning_chars": 0, "finish_reason": body.get("stop_reason"),
                "provider": "claude-code-cli"}
    return {"prompt_tokens": u.get("prompt_tokens"), "completion_tokens": u.get("completion_tokens"),
            "reasoning_tokens": (u.get("completion_tokens_details") or {}).get("reasoning_tokens"),
            "reasoning_chars": len(reasoning_text(body) or ""),
            "finish_reason": ((body.get("choices") or [{}])[0]).get("finish_reason"),
            "provider": body.get("provider")}


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--tag", required=True)
    ap.add_argument("--model", default="nemotron")
    ap.add_argument("--gen-sub", default="reasoning_max")
    ap.add_argument("--force", action="store_true", help="overwrite existing tables")
    ap.add_argument("--record-only", action="store_true",
                    help="write the committed record + predictions files, but no T1..T11 tables")
    ap.add_argument("--benchmark", choices=sorted(BENCHMARKS), default="mirror",
                    help="the mirrored pilot (default) or the final matched benchmark")
    ap.add_argument("--judges", default="SGD,SGO",
                    help="the judges to REPORT (predictions files + tables), SGD and/or SGO")
    args = ap.parse_args(argv)
    bench = BENCHMARKS[args.benchmark]
    asked_for = {s.strip() for s in args.judges.split(",") if s.strip()}
    if not asked_for or asked_for - set(JUDGES):
        raise SystemExit(f"--judges takes SGD and/or SGO, got {args.judges!r}")
    reported = [j for j in JUDGES if j in asked_for]
    all_reported = len(reported) == len(JUDGES)
    model_slug = args.model.replace("-", "_")
    mt = MODEL_TEXT[args.model]
    runner = mt.get("runner", "src/summary_graph_runners/run_summary_graph_nemotron.py")
    reasoning_reported = mt.get("reasoning_reported", True)
    state_dir = ROOT / "caches" / "summary_graph_state"

    halves: dict[str, dict[str, Any]] = {}
    for half in HALVES:
        stem = bench["stem"].format(half=half)
        state = json.loads((state_dir / f"{args.tag}_{stem}_{model_slug}_{args.gen_sub}.json")
                           .read_text(encoding="utf-8"))
        cfg = state["config"]
        items_path = ROOT / cfg["items"]
        assert hashlib.sha256(items_path.read_bytes()).hexdigest() == cfg["items_sha256"], \
            f"{items_path} changed since the run"
        items = {r["item_id"]: r for r in _load(items_path)}
        store = _load(ROOT / f"results/graphs/graphs_summarygraph_{stem}_{cfg['version']}_"
                              f"{model_slug}_{args.gen_sub}_{args.tag}.jsonl")
        if [r["item_id"] for r in store] != list(items):
            raise SystemExit(f"⛔ {half}: the store covers {len(store)} of {len(items)} items "
                             f"(or in a different order) -- the run is not finished")
        transport = [r["item_id"] for r in store if r.get("failure_kind") == "transport"]
        if transport:
            raise SystemExit(f"⛔ {half}: {len(transport)} statement(s) still have a network/"
                             f"transport failure outstanding ({transport[:3]}) -- that is missing "
                             f"data, not a result. Re-invoke the driver to retry them first.")
        halves[half] = {"state": state, "cfg": cfg, "items_path": items_path, "items": items,
                        "store": store, "stem": stem}
    cfgs = [h["cfg"] for h in halves.values()]
    same = ("model", "model_id", "gen_sub", "judge_sub", "version", "extract_prompt_sha256",
            "judge_prompt_sha256", "schema_sha12", "cache_dir", "tag")
    assert all(c[k] == cfgs[0][k] for c in cfgs for k in same), "the halves ran different configs"
    cfg0 = cfgs[0]
    cache_dir = resolve_cache_dir(cfg0["cache_dir"], root=ROOT)   # caches/<name>, or the old place

    # ---- the cache check: 1:1 with the scored calls, nothing else in it
    expected: collections.Counter = collections.Counter()
    for h in halves.values():
        for rec in h["store"]:
            if "verdicts" in rec:
                expected[rec["extract_key"]] += 1
                for j in JUDGES:
                    # None: a verdict skipped at the time limit; absent: a judge not asked
                    if rec["judge_keys"].get(j) is not None:
                        expected[rec["judge_keys"][j]] += 1
            elif rec.get("failure_kind") == "refusal" and rec.get("refused_key"):
                # a refused graph call (Claude runner): its entry is kept so a resume
                # reads the refusal back instead of asking again; one scored call, counted
                expected[rec["refused_key"]] += 1
    n_calls = sum(expected.values())
    present = {p.stem for p in cache_dir.rglob("*.json")}
    missing = [k for k in expected if k not in present]
    extra = sorted(present - set(expected))
    dup = [k for k, n in expected.items() if n > 1]
    graphed = sum(1 for h in halves.values() for r in h["store"] if "verdicts" in r)
    # refused graph calls whose entries are kept (0 for every OpenRouter run)
    n_refused_calls = sum(1 for h in halves.values() for r in h["store"]
                          if r.get("failure_kind") == "refusal" and r.get("refused_key"))
    graphed_recs = [r for h in halves.values() for r in h["store"] if "verdicts" in r]
    # verdicts a judge was never asked for (the runner's --judges): not a skip, not a failure
    n_unasked = sum(1 for r in graphed_recs for j in JUDGES if j not in r["judge_keys"])
    n_verdict_entries = {j: sum(1 for r in graphed_recs if r["judge_keys"].get(j) is not None) for j in JUDGES}
    n_limit_skips = sum(1 for r in graphed_recs for j in JUDGES
                        if j in r["judge_keys"] and r["judge_keys"][j] is None)
    for j in reported:
        unjudged = [r["item_id"] for r in graphed_recs if j not in r["judge_keys"]]
        if unjudged:
            raise SystemExit(f"⛔ judge {j} was never asked on {len(unjudged)} graphed statement(s) "
                             f"(e.g. {unjudged[0]}) -- it cannot be reported; leave it out of --judges")
    cache_check = {"cache_dir": cfg0["cache_dir"], "entries": len(present),
                   "expected": len(expected), "graphed_statements": graphed,
                   "missing": len(missing), "extra": len(extra), "duplicate_keys": len(dup)}
    print("cache check:", cache_check)
    if missing or extra or dup or len(present) != n_calls:
        raise SystemExit(f"⛔ the run's cache is NOT 1:1 with the scored calls: {cache_check}; "
                         f"extra e.g. {extra[:3]}")

    # ---- the committed record, predictions and tables
    RECORD_DIR.mkdir(parents=True, exist_ok=True)
    preds_by_judge: dict[str, list[tuple[Path, Path]]] = {j: [] for j in JUDGES}
    run_json: dict[str, Any] = {
        "what": f"summary graph v2 (claim-conditioned), {mt['name']} generating AND judging, "
                f"{bench['what']}",
        "replicate": args.tag,
        "model": f"{cfg0['model']} ({cfg0['model_id']}) {mt.get('via', 'via OpenRouter')}",
        "generation": {"arm": cfg0["gen_sub"], "prompt_sha256": cfg0["extract_prompt_sha256"],
                       "tool_schema_sha": cfg0["schema_sha12"],
                       "prompt_doc": "src/prompts/summary_graph_v2_extract_*.txt",
                       "schema": "src/prompts/summary_graph_v2_schema.json"},
        "judges": {JUDGES[j][0]: {"arm": cfg0["judge_sub"], "prompt_sha256": cfg0["judge_prompt_sha256"][j],
                                  "judge_prompt": cfg0.get("judge_prompt", "original"),   # original or lenient judges
                                  "shown": JUDGES[j][2]} for j in JUDGES},
        "cache_check": cache_check, "halves": {},
        "code": (runner if args.benchmark == "mirror"
                 else f"{runner} via scripts/run_final_benchmark.sh with SUMMARY_GRAPH=1"),
    }
    if not all_reported:
        run_json["judges_reported"] = [JUDGES[j][0] for j in reported]
    t9_rows: list[list[str]] = []
    for half, h in halves.items():
        rows, providers = [], collections.Counter()
        launched = datetime.strptime(h["state"]["launched_utc"], "%Y-%m-%dT%H:%M:%SZ")
        for rec in h["store"]:
            it = h["items"][rec["item_id"]]
            row = {"item_id": it["item_id"], "benchmark": it["benchmark"],
                   "arm_source": (it.get("strata") or {}).get("arm_source"),
                   "gold_3class": it["gold_3class"], "cluster_id": it["cluster_id"],
                   "evidence_chars": it["evidence_chars"]}
            if "verdicts" not in rec:
                row["graph"] = {"status": "failed", "reason": rec.get("failed", "")[:200]}
                row["generation"] = None
                # a graph skipped at the time limit, or refused, is missing data
                # of its own kind
                status = (rec["failure_kind"] if rec.get("failure_kind") in ("time_limit", "refusal")
                          else "no_graph")
                for j in reported:
                    row[JUDGES[j][0]] = {"pred_3class": "parse_failure", "parse_status": status}
                rows.append(row)
                continue
            c = rec["check"]
            row["graph"] = {"status": "ok", "envelope": rec.get("envelope", "plain"),
                            "fingerprint": rec["graph_fp"], "graph_chars": rec["graph_chars"],
                            "n_summaries": c["n_summaries"], "n_links": c["n_links"],
                            "text_words": c["text_words"], "structural_problems": len(c["problems"])}
            paid = rec.get("judge_model") == "nemotron-baseten"
            row["judge_endpoint"] = ("paid BaseTen fp4, tool_choice auto" if paid
                                     else mt["endpoint"])
            ge = P1.entry_for(cache_dir, rec["extract_key"])
            row["generation"] = _usage(ge)
            providers[row["generation"]["provider"]] += 1
            for j, (field, _, _) in JUDGES.items():
                if j not in rec["judge_keys"]:     # this judge was not asked on this statement
                    continue
                if rec["judge_keys"][j] is None:   # this verdict was skipped at the time limit
                    row[field] = {"pred_3class": "parse_failure", "parse_status": "time_limit"}
                    continue
                je = P1.entry_for(cache_dir, rec["judge_keys"][j])
                assert je["prompt_condition"] == CACHE_COND[j] and je["prompt_sha256"] == cfg0["judge_prompt_sha256"][j]
                v = rec["verdicts"][j]
                failed = v.startswith("FAILED:")
                row[field] = {"pred_3class": "parse_failure" if failed else v,
                              "parse_status": v.split(":", 1)[1] if failed else "tool_call", **_usage(je)}
                providers[row[field]["provider"]] += 1
            assert ge["prompt_sha256"] == cfg0["extract_prompt_sha256"]
            assert ge.get("tool_schema_sha") == cfg0["schema_sha12"]
            rows.append(row)
        text = "".join(json.dumps(r, ensure_ascii=False) + "\n" for r in rows)
        for banned in BANNED:
            assert banned not in text, f"the record must carry no text field: {banned}"
        rec_path = RECORD_DIR / f"summarygraph_v2_{h['stem']}_{model_slug}_{args.gen_sub}_{args.tag}.jsonl"
        _write_once(rec_path, text, args.force)

        ok = [r for r in rows if r["graph"]["status"] == "ok"]
        stream = {}
        for name, key in (("generation", "generation"), *[(j, JUDGES[j][0]) for j in JUDGES]):
            used = [r[key] for r in ok if key in r and "prompt_tokens" in r[key]]   # not a time-limit skip
            if not used and name not in reported and name != "generation":
                continue                    # a judge never asked in this half
            stream[name] = {"calls": len(used), "in": sum(u["prompt_tokens"] or 0 for u in used),
                            "out": sum(u["completion_tokens"] or 0 for u in used),
                            # None where the route reports no thinking count (Claude CLI)
                            "reasoning": (sum(u["reasoning_tokens"] or 0 for u in used)
                                          if reasoning_reported else None),
                            # "max_tokens" is the Anthropic-shaped name of OpenAI's "length"
                            "length_stops": sum(1 for u in used if u["finish_reason"] in ("length", "max_tokens"))}
        run_ids = {}
        for j in reported:
            field = JUDGES[j][0]
            run_id = f"{launched:%Y%m%dT%H%M%SZ}_cond{j}_{cfg0['judge_sub']}"
            run_ids[j] = run_id
            out = RECORD_DIR / f"predictions_{run_id}.jsonl"
            _write_once(out, "".join(json.dumps({
                "item_id": r["item_id"], "benchmark": r["benchmark"], "gold_3class": r["gold_3class"],
                "pred_3class": r[field]["pred_3class"], "parse_status": r[field]["parse_status"],
                "prompt_condition": j, "sub_condition": cfg0["judge_sub"], "model": cfg0["model"],
                # which judge prompt, so the final registry can refuse an original-judge run
                "judge_prompt": cfg0.get("judge_prompt", "original"),
                "judge_endpoint": r.get("judge_endpoint"),
                "prompt_tokens": r[field].get("prompt_tokens"),
                "completion_tokens": r[field].get("completion_tokens"),
                "reasoning_tokens": r[field].get("reasoning_tokens"),
                "reasoning_chars": r[field].get("reasoning_chars", 0),
            }, ensure_ascii=False) + "\n" for r in rows), args.force)
            preds_by_judge[j].append((h["items_path"], out))
        run_json["halves"][half] = {
            "items": h["cfg"]["items"], "items_sha256": h["cfg"]["items_sha256"],
            "launched_utc": h["state"]["launched_utc"], "legs_utc": h["state"]["legs"],
            "run_ids": run_ids, "statements": len(rows), "graphed": len(ok),
            "failed_graphs": len(rows) - len(ok),
            "judge_parse_failures": {j: sum(1 for r in ok if r[JUDGES[j][0]]["pred_3class"] == "parse_failure")
                                     for j in reported},
            "envelopes": dict(collections.Counter(r["graph"]["envelope"] for r in ok)),
            "verdicts_by_endpoint": dict(collections.Counter(r["judge_endpoint"] for r in ok)),
            "providers_by_call": dict(providers), "tokens": stream,
            "record": str(rec_path.relative_to(ROOT)).replace("\\", "/"),
        }
        refused = sum(1 for r in rows if r["graph"]["status"] == "failed"
                      and (r.get(JUDGES["SGD"][0]) or {}).get("parse_status") == "refusal")
        if refused:      # only where it happened, so the Nemotron/MiMo records do not move
            run_json["halves"][half]["refused_graphs"] = refused
        if not all_reported:   # likewise: only on a run that reports fewer judges than it has
            run_json["halves"][half]["verdicts_by_judge"] = {
                field: sum(1 for r in ok if field in r) for field, _, _ in JUDGES.values()}
            run_json["halves"][half]["judges_by_leg"] = [
                {"leg_utc": e["leg_utc"], "judges": e.get("judges", list(JUDGES))}
                for e in h["state"].get("judge_by_leg", [])]
        for name, s in stream.items():
            t9_rows.append([half, name if name == "generation" else f"judge {name}",
                            cfg0["gen_sub"] if name == "generation" else cfg0["judge_sub"],
                            f"{s['calls']:,}", f"{s['in']:,}", f"{s['out']:,}",
                            f"{s['reasoning']:,}" if s["reasoning"] is not None else "n/a",
                            str(s["length_stops"])])
    run_path = RECORD_DIR / f"summarygraph_v2_{bench['label']}_{model_slug}_{args.gen_sub}_{args.tag}_run.json"
    _write_once(run_path, json.dumps(run_json, indent=2) + "\n", args.force)

    if args.record_only:
        print(f"record: {run_path.relative_to(ROOT)} (no tables: --record-only)")
        print(json.dumps({h: {k: v[k] for k in ("statements", "graphed", "failed_graphs",
                                                  "judge_parse_failures", "verdicts_by_endpoint")}
                          for h, v in run_json["halves"].items()}, indent=1))
        return 0
    no_manifests = ROOT / "caches" / "_no_manifest_dir"   # never created: none exists
    for j in reported:
        field, short, shown = JUDGES[j]
        tables_dir = bench["tier"] / (f"tables_summary_graph_{short}_{cfg0['judge_sub']}_{bench['label']}_"
                                      f"{mt['suffix']}_{args.tag}")
        build_all_tables(sources=preds_by_judge[j], tables_dir=tables_dir,
                         manifest_dir=no_manifests, balanced=False, force=args.force)
        # the final benchmark's report writes a T9 in each version's folder and one on top
        t9_files = [p for p in (tables_dir / "T9.md", tables_dir / "three_class_version" / "T9.md",
                                tables_dir / "complete_version" / "T9.md") if p.exists()]
        halves_line = "; ".join(f"{half} `{v['run_ids'][j]}`" for half, v in run_json["halves"].items())
        section = "\n".join([
            f"These tables merge **2 runs**, {bench['halves']}: {halves_line}. Neither "
            f"is a `src.run` run, so neither has a manifest: the summary graph ran from "
            f"`{runner}`, and the record is "
            f"committed in `results/summary_graph/` (`{run_path.name}` and one row file per half). "
            f"Each statement took one call to draw its summary graph and one to judge it from {shown}.",
            "",
            _table(("half", "stage", "arm", "calls", "tok in", "tok out", "reasoning tok", "length stops"),
                   [r for r in t9_rows if r[1] in ("generation", f"judge {j}")]),
            "",
            f"- Model `{cfg0['model_id']}` for both stages. Prompts: generation "
            f"`{cfg0['extract_prompt_sha256'][:12]}` · schema `{cfg0['schema_sha12']}` · this judge "
            f"`{cfg0['judge_prompt_sha256'][j][:12]}` -- "
            + ("the lenient + list prompt's judge." if cfg0.get("judge_prompt") == "lenient"
               else "identical to the Sonnet summary-graph run's."),
            "- Verdicts by endpoint: " + "; ".join(
                f"{half} " + ", ".join(f"{n} {e}" for e, n in v["verdicts_by_endpoint"].items())
                for half, v in run_json["halves"].items()) + ".",
            f"- Graphed: " + "; ".join(f"{half} {v['graphed']}/{v['statements']}"
                                         for half, v in run_json["halves"].items())
            + ". A statement without a graph is a parse failure below.",
            (f"- Cache `{cache_check['cache_dir']}`: {cache_check['entries']:,} entries = 3 x "
             f"{cache_check['graphed_statements']} graphed statements, none missing, none extra."
             if n_calls == 3 * graphed and not n_refused_calls else
             # a judge not asked on every statement (--judges): count each kind of entry
             f"- Cache `{cache_check['cache_dir']}`: {cache_check['entries']:,} entries, one per scored call: "
             f"{graphed} graphs, " + ", ".join(
                 f"{n_verdict_entries[k]} verdicts from {JUDGES[k][2]}"
                 + ("" if k in reported else " (that judge was asked on these statements only, so it is "
                                             "not reported)") for k in JUDGES if n_verdict_entries[k])
             + (f"; {n_refused_calls} refused graph call(s), kept so a resume never asks again"
                if n_refused_calls else "")
             + (f"; {n_limit_skips} verdict(s) skipped at the 10-minute limit have none" if n_limit_skips else "")
             + ". None missing, none extra."
             if n_unasked else
             f"- Cache `{cache_check['cache_dir']}`: {cache_check['entries']:,} entries, one per scored call "
             f"({cache_check['graphed_statements']} graphed statements"
             + (f"; {n_refused_calls} refused graph call(s), kept so a resume never asks again"
                if n_refused_calls else "")
             + (f"; {3 * graphed + n_refused_calls - n_calls} verdict(s) skipped at the 10-minute limit "
                f"have none" if 3 * graphed + n_refused_calls - n_calls else "")
             + "), none missing, none extra."),
            "",
        ])
        for t9 in t9_files:
            text = t9.read_text(encoding="utf-8")
            start = text.index("These tables were built from **2 runs**")
            end = text.index("## Parse failures by benchmark")
            text = text[:start] + section + "\n" + text[end:]
            t9.write_text(text, encoding="utf-8", newline="\n")
        print(f"{j}: -> {tables_dir.relative_to(ROOT)}")
    print(f"record: {run_path.relative_to(ROOT)}")
    print(json.dumps({h: {k: v[k] for k in ("statements", "graphed", "failed_graphs",
                                              "judge_parse_failures", "envelopes")}
                      for h, v in run_json["halves"].items()}, indent=1))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
