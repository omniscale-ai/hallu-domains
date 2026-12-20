"""``python -m src.summary_graph.report``: the record, the cache check and the tables of a summary-graph run.

The port of ``src/summary_graph_runners/summary_graph_nemotron_report.py``, for runs made by
:mod:`src.summary_graph.run`. It reads each half's run state (``results/summary_graph/state/``), its
gitignored graph store and the run's own cache, and writes:

    results/summary_graph/summarygraph_v2_<stem>_<model>_<gen sub>_<tag>.jsonl
        one row per statement: ids, gold, the judges' verdicts, graph size and wrapping, every call's
        tokens and (on the API routes) dollars; no document, statement or graph text
    results/summary_graph/summarygraph_v2_<benchmark label>_<model>_<gen sub>_<tag>_run.json
        what was run: model, route, arms, prompt/schema hashes, dates, counts, spend, the cache check
    results/summary_graph/predictions_<launch>_cond<SGD|SGO>_<judge sub>.jsonl
        one per half per judge, predictions-shaped. Not in results/predictions/: every file there must
        resolve to a src.run manifest (tests/test_report_t9.py).
    results/<tier>/llm_with_summary_graph/tables_summary_graph_{doc,only}_<judge sub>_<label>_<model>_<tag>/
        the tables; on the final benchmark and its pilots its two sets
        (``three_class_version/``, ``complete_version/``) and a top-level ``T9.md``, whose run section
        is replaced by this run's own account (no ``src.run`` manifest exists for it)

The two halves are one report per judge, exactly as ``src.report`` merges a run's two halves.

The cache check. A replicate is only a replicate if every scored call was made fresh into this run's own
cache: the cache must hold exactly one extraction entry per graphed statement, one entry per judge asked per
graphed statement, and the kept entry of every refused graph call, nothing else. Anything else, an
unfinished half, or a statement with a transport failure outstanding, and nothing is written.

``--judges SGD`` reports the graph + document judge only (the final grid's configuration): a judge
never asked is "not asked", never a failure; verdicts it did give stay in the record and in the cache check
but get no predictions file and no tables. Record files refuse to change once written (``--force``).

``--cut-to-pilot`` (with ``--benchmark final_bigpilot``): the same big-pilot run, checked and recorded as
always, but the tables written are the final-benchmark pilot's, its answers cut to the pilot's 600 statements by item id
(``src.report``'s cut, no call): GPT-6 Luna's pilot run 1 is its big-pilot run, never a fresh one. They go beside the
pilot's other runs, ``tables_summary_graph_<judge>_<judge sub>_final_pilot_<model>_<tag>_cut``.

    python -m src.summary_graph.report --benchmark final_pilot --tag run1 --model claude-sonnet-5-5-api \\
        --gen-sub effort_medium --judges SGD
    python -m src.summary_graph.report --benchmark final_bigpilot --tag run1 --model gpt-6-luna \\
        --gen-sub <gen sub> --judges SGD --cut-to-pilot
"""

from __future__ import annotations

import argparse
import collections
import hashlib
import json
import sys
from datetime import datetime
from pathlib import Path
from typing import Any, Final

from src.client import tool_schema_sha
from src.models import get_model
from src.parse import extract_provider, extract_usage, finish_reason_of, reasoning_text
from src.paths import FINAL_PILOT_ITEMS, resolve_cache_dir
from src.report import _table, build_all_tables
from src.score import BOOTSTRAP_RESAMPLES
from src.summary_graph import run as sg_run
from src.summary_graph.kit import (RECORDED_PROMPT_DOC, RECORDED_SCHEMA, ROOT, KitError, load_kit,
                                   uses_structured_output)

__all__ = ["BENCHMARKS", "MODEL_TEXT", "main"]

HALVES: Final[tuple[str, str]] = ("scientific", "general")
#: Where the committed record and the predictions files go.
RECORD_DIR: Path = ROOT / "results" / "summary_graph"
#: The bootstrap resamples behind every interval in the tables (``src.report``'s default).
RESAMPLES: int = BOOTSTRAP_RESAMPLES
#: Which benchmark's two halves the run covers, and where its tables go.
BENCHMARKS: dict[str, dict[str, Any]] = {
    "mirror": {"stem": "mirror_pilot_{half}", "label": "mirror_pilot",
               "tier": ROOT / "results" / "full_mirror_pilot_runs" / "llm_with_summary_graph",
               "what": "mirrored pilot, both halves", "halves": "one per mirrored-pilot half"},
    "final": {"stem": "bandmatched_four_{half}", "label": "final_four",
              "tier": ROOT / "results" / "full_benchmarks_run" / "llm_with_summary_graph",
              "what": "final matched benchmark (option 4), both halves",
              "halves": "one per half of the final matched benchmark"},
    "final_pilot": {"stem": "final_pilot_{half}", "label": "final_pilot",
                    "tier": ROOT / "results" / "full_final_pilot_runs" / "llm_with_summary_graph",
                    "what": "final-benchmark pilot, both halves",
                    "halves": "one per half of the final-benchmark pilot"},
    # the big pilot, 479 + 491 verbatim rows of the final benchmark: the statement set the paper
    # reports
    "final_bigpilot": {"stem": "final_bigpilot_{half}", "label": "final_bigpilot",
                       "tier": ROOT / "results" / "full_final_bigpilot_runs" / "llm_with_summary_graph",
                       "what": "big pilot, both halves", "halves": "one per half of the big pilot"},
}
JUDGES: Final[dict[str, tuple[str, str, str]]] = {
    "SGD": ("judge_graph_doc", "doc", "the summary graph and the document"),
    "SGO": ("judge_graph_only", "only", "the summary graph only")}
CACHE_COND: Final[dict[str, str]] = {"SGD": "SGD2", "SGO": "SGO2"}
#: Per-model wording and the name each model's tables carry. A model not listed here is described from the
#: registry (:func:`_model_text`).
MODEL_TEXT: dict[str, dict[str, str]] = {
    "claude-sonnet-5-5-api": {"name": "Claude Sonnet 5.5", "suffix": "sonnet55_api",
                              "endpoint": "Anthropic API, structured output (output_config.format)",
                              "via": "via the Anthropic API (API key)"},
    "claude-opus-5-5-api": {"name": "Claude Opus 5.5", "suffix": "opus55_api",
                            "endpoint": "Anthropic API, structured output (output_config.format)",
                            "via": "via the Anthropic API (API key)"},
    "claude-sonnet-5": {"name": "Claude Sonnet 5", "suffix": "sonnet5_api",
                        "endpoint": "Anthropic API, tool_choice forced", "via": "via the Anthropic API (API key)"},
    "gpt-6-luna": {"name": "GPT-6 Luna", "suffix": "gpt6_luna",
                   "endpoint": "OpenAI Responses API, structured output (text.format)",
                   "via": "via OpenAI's Responses API (API key)"},
    "nemotron": {"name": "Nemotron 3 Ultra", "suffix": "ultra", "endpoint": "free NVIDIA, tool_choice forced",
                 "via": "via OpenRouter"},
    "mimo-v2-6-pro": {"name": "MiMo-V2.6-Pro", "suffix": "mimo_v26pro",
                      "endpoint": "paid DeepInfra fp8, tool_choice forced", "via": "via OpenRouter"},
}
#: Field names the committed record must never carry: it holds no text.
BANNED: Final[tuple[str, ...]] = ('"evidence"', '"candidate"', '"query"', '"summaries"', '"text"', '"reasoning"')
RUNNER: Final[str] = "src/summary_graph/run.py"


def _format_field(cfg0: dict[str, Any], spec: Any) -> str:
    """Where the run's structured-output schema rode: OpenAI's ``text.format`` or the Anthropic
    API's ``output_config.format``."""
    return "text.format" if cfg0.get("route", spec.provider_api) == "openai" else "output_config.format"


def _model_text(model: str) -> dict[str, str]:
    """The wording for ``model``, from :data:`MODEL_TEXT` or derived from the registry."""
    if model in MODEL_TEXT:
        return MODEL_TEXT[model]
    spec = get_model(model)
    return {"name": spec.model_id, "suffix": model.replace("-", "_"),
            "endpoint": f"{spec.provider_display}, {spec.answer_channel}",
            "via": f"via the {spec.provider_api} route"}


def _show(path: Path) -> str:
    try:
        return path.resolve().relative_to(ROOT).as_posix()
    except ValueError:
        return str(path)


def _write_once(path: Path, text: str, force: bool) -> None:
    """Write a committed record file. If it already exists, a re-run must reproduce it exactly (the record
    is derived from the store and the cache, so it should); anything else is refused unless ``force``."""
    if path.exists() and not force:
        if path.read_text(encoding="utf-8") != text:
            raise SystemExit(f"⛔ {_show(path)} exists and would CHANGE -- refusing "
                             f"(re-run with --force only if the change is intended)")
        return
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(text, encoding="utf-8", newline="\n")


def _load(path: Path) -> list[dict[str, Any]]:
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]


def _require(ok: bool, message: str) -> None:
    if not ok:
        raise SystemExit(f"⛔ {message}")


def _entry(cache_dir: Path, key: str) -> dict[str, Any]:
    return json.loads((cache_dir / key[:2] / f"{key}.json").read_text(encoding="utf-8"))


def _usage(entry: dict[str, Any]) -> dict[str, Any]:
    """One cache entry's tokens and, where the client recorded it, its dollar cost when made.
    ``reasoning_tokens`` is None where the route reports no separate count (Anthropic)."""
    body = entry.get("response") or {}
    u = extract_usage(body)
    cost = entry.get("cost_usd")
    return {"prompt_tokens": u.get("prompt_tokens"), "completion_tokens": u.get("completion_tokens"),
            "reasoning_tokens": u.get("reasoning_tokens"),
            "reasoning_chars": len(reasoning_text(body) or ""),
            "finish_reason": finish_reason_of(body), "provider": extract_provider(body),
            "cost_usd": cost if isinstance(cost, (int, float)) and not isinstance(cost, bool) else None}


def _cache_root(state: dict[str, Any], cfg: dict[str, Any]) -> Path:
    """The run's own cache: where the runner recorded it, else the name resolved the usual way."""
    recorded = state.get("cache_path")
    if recorded:
        return ROOT / recorded
    return resolve_cache_dir(cfg["cache_dir"], root=ROOT)


def main(argv: list[str] | None = None) -> int:  # noqa: PLR0912, PLR0915 (one report, top to bottom)
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--benchmark", choices=sorted(BENCHMARKS), required=True,
                    help="whose two halves the run covers: the final matched benchmark, its pilot, or the mirror")
    ap.add_argument("--tag", required=True)
    ap.add_argument("--model", required=True)
    ap.add_argument("--gen-sub", required=True)
    ap.add_argument("--judges", default="SGD,SGO",
                    help="the judges to REPORT (predictions files + tables), SGD and/or SGO")
    ap.add_argument("--force", action="store_true", help="overwrite existing tables and record files")
    ap.add_argument("--record-only", action="store_true",
                    help="write the committed record + predictions files, but no tables")
    ap.add_argument("--cut-to-pilot", action="store_true",
                    help="with --benchmark final_bigpilot: write the final-benchmark pilot's tables from "
                         "this big-pilot run, cut to the pilot's 600 statements (GPT-6 Luna's pilot run 1), instead "
                         "of the big pilot's")
    args = ap.parse_args(argv)
    if args.cut_to_pilot and args.benchmark != "final_bigpilot":
        raise SystemExit("--cut-to-pilot cuts a big-pilot run (--benchmark final_bigpilot) to the final-benchmark "
                         "pilot's statements; it takes no other run")
    if args.cut_to_pilot and args.record_only:
        raise SystemExit("--cut-to-pilot writes tables, and --record-only writes none: give one of them")
    bench = BENCHMARKS[args.benchmark]
    asked_for = {s.strip() for s in args.judges.split(",") if s.strip()}
    if not asked_for or asked_for - set(JUDGES):
        raise SystemExit(f"--judges takes SGD and/or SGO, got {args.judges!r}")
    reported = [j for j in JUDGES if j in asked_for]
    all_reported = len(reported) == len(JUDGES)
    model_slug = args.model.replace("-", "_")
    mt = _model_text(args.model)
    spec = get_model(args.model)
    reasoning_reported = spec.provider_api != "anthropic"   # Anthropic folds thinking into output tokens

    halves: dict[str, dict[str, Any]] = {}
    for half in HALVES:
        stem = bench["stem"].format(half=half)
        state_file = sg_run.STATE_DIR / f"{args.tag}_{stem}_{model_slug}_{args.gen_sub}.json"
        _require(state_file.exists(), f"{half}: no run state at {_show(state_file)} -- was this half run by "
                                      f"src.summary_graph.run with --tag {args.tag} --model {args.model}?")
        state = json.loads(state_file.read_text(encoding="utf-8"))
        cfg = state["config"]
        items_path = ROOT / cfg["items"]
        _require(hashlib.sha256(items_path.read_bytes()).hexdigest() == cfg["items_sha256"],
                 f"{items_path} changed since the run")
        items = {r["item_id"]: r for r in _load(items_path)}
        store_file = sg_run.GRAPHS_DIR / (f"graphs_summarygraph_{stem}_{cfg['version']}_{model_slug}_"
                                          f"{args.gen_sub}_{args.tag}.jsonl")
        _require(store_file.exists(), f"{half}: no graph store at {_show(store_file)}")
        store = _load(store_file)
        if [r["item_id"] for r in store] != list(items):
            raise SystemExit(f"⛔ {half}: the store covers {len(store)} of {len(items)} items "
                             f"(or in a different order) -- the run is not finished")
        transport = [r["item_id"] for r in store if r.get("failure_kind") == "transport"]
        if transport:
            raise SystemExit(f"⛔ {half}: {len(transport)} statement(s) still have a network/transport failure "
                             f"outstanding ({transport[:3]}) -- that is missing data, not a result. Re-invoke "
                             f"the runner to retry them first.")
        halves[half] = {"state": state, "cfg": cfg, "items_path": items_path, "items": items,
                        "store": store, "stem": stem}
    cfgs = [h["cfg"] for h in halves.values()]
    same = ("model", "model_id", "gen_sub", "judge_sub", "version", "extract_prompt_sha256",
            "judge_prompt_sha256", "schema_sha12", "cache_dir", "tag", "route", "answer_channel")
    _require(all(c.get(k) == cfgs[0].get(k) for c in cfgs for k in same)
             and len({c.get("judge_prompt", "original") for c in cfgs}) == 1, "the halves ran different configs")
    cfg0 = cfgs[0]
    cache_dir = _cache_root(halves[HALVES[0]]["state"], cfg0)
    _require(_cache_root(halves[HALVES[1]]["state"], cfg0).resolve() == cache_dir.resolve(),
             "the halves used different caches")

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
                # a refused graph call: its entry is kept so a resume reads the refusal back
                # instead of asking again -- one scored call, counted
                expected[rec["refused_key"]] += 1
    n_calls = sum(expected.values())
    # (a name starting with '.' is no entry: macOS writes '._<name>' companions on exFAT disks and network shares)
    present = ({p.stem for p in cache_dir.rglob("*.json") if not p.name.startswith(".")}
               if cache_dir.is_dir() else set())
    missing = [k for k in expected if k not in present]
    extra = sorted(present - set(expected))
    dup = [k for k, n in expected.items() if n > 1]
    graphed = sum(1 for h in halves.values() for r in h["store"] if "verdicts" in r)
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
    structured = cfg0.get("answer_channel") == "structured_output" or uses_structured_output(spec)
    preds_by_judge: dict[str, list[tuple[Path, Path]]] = {j: [] for j in JUDGES}
    run_json: dict[str, Any] = {
        "what": f"summary graph v2 (claim-conditioned), {mt['name']} generating AND judging, {bench['what']}",
        "replicate": args.tag,
        "model": f"{cfg0['model']} ({cfg0['model_id']}) {mt['via']}",
        "route": cfg0.get("route", spec.provider_api),
        "answer_channel": cfg0.get("answer_channel", spec.answer_channel),
        "generation": {"arm": cfg0["gen_sub"], "prompt_sha256": cfg0["extract_prompt_sha256"],
                       "tool_schema_sha": cfg0["schema_sha12"],
                       "prompt_doc": RECORDED_PROMPT_DOC, "schema": RECORDED_SCHEMA},
        "judges": {JUDGES[j][0]: {"arm": cfg0["judge_sub"], "prompt_sha256": cfg0["judge_prompt_sha256"][j],
                                  "judge_prompt": cfg0.get("judge_prompt", "original"),   # lenient or original
                                  "shown": JUDGES[j][2]} for j in JUDGES},
        "cache_check": cache_check, "halves": {},
        "code": f"{RUNNER} via scripts/run_final_benchmark.sh with SUMMARY_GRAPH=1",
    }
    if structured:
        run_json["generation"]["sent_as"] = (f"{_format_field(cfg0, spec)}: the strict one-key wrapping of the "
                                             f"graph schema (structured output takes no tolerant envelope)")
    if not all_reported:
        run_json["judges_reported"] = [JUDGES[j][0] for j in reported]
    t9_rows: list[list[str]] = []
    costs_seen = False
    for half, h in halves.items():
        rows, providers = [], collections.Counter()
        launched = datetime.strptime(h["state"]["launched_utc"], "%Y-%m-%dT%H:%M:%SZ")
        for rec in h["store"]:
            it = h["items"][rec["item_id"]]
            row: dict[str, Any] = {"item_id": it["item_id"], "benchmark": it["benchmark"],
                                   "arm_source": (it.get("strata") or {}).get("arm_source"),
                                   "gold_3class": it["gold_3class"], "cluster_id": it["cluster_id"],
                                   "evidence_chars": it["evidence_chars"]}
            if "verdicts" not in rec:
                row["graph"] = {"status": "failed", "reason": rec.get("failed", "")[:200]}
                row["generation"] = None
                # a graph skipped at the time limit, or refused, is missing data of its own kind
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
            row["judge_endpoint"] = mt["endpoint"]
            ge = _entry(cache_dir, rec["extract_key"])
            _require(ge.get("prompt_sha256") == cfg0["extract_prompt_sha256"],
                     f"{rec['item_id']}: its graph was drawn under another extraction prompt")
            _require(ge.get("tool_schema_sha") == cfg0["schema_sha12"],
                     f"{rec['item_id']}: its graph was drawn under another schema "
                     f"({ge.get('tool_schema_sha')} != {cfg0['schema_sha12']})")
            row["generation"] = _usage(ge)
            providers[row["generation"]["provider"]] += 1
            for j, (fld, _, _) in JUDGES.items():
                if j not in rec["judge_keys"]:     # this judge was not asked on this statement
                    continue
                if rec["judge_keys"][j] is None:   # this verdict was skipped at the time limit
                    row[fld] = {"pred_3class": "parse_failure", "parse_status": "time_limit"}
                    continue
                je = _entry(cache_dir, rec["judge_keys"][j])
                _require(je.get("prompt_condition") == CACHE_COND[j]
                         and je.get("prompt_sha256") == cfg0["judge_prompt_sha256"][j],
                         f"{rec['item_id']}: its {j} verdict was made under another judge prompt")
                v = rec["verdicts"][j]
                failed = v.startswith("FAILED:")
                row[fld] = {"pred_3class": "parse_failure" if failed else v,
                            "parse_status": v.split(":", 1)[1] if failed else "tool_call", **_usage(je)}
                providers[row[fld]["provider"]] += 1
            rows.append(row)
        text = "".join(json.dumps(r, ensure_ascii=False) + "\n" for r in rows)
        for banned in BANNED:
            _require(banned not in text, f"the record must carry no text field: {banned}")
        rec_path = RECORD_DIR / f"summarygraph_v2_{h['stem']}_{model_slug}_{args.gen_sub}_{args.tag}.jsonl"
        _write_once(rec_path, text, args.force)

        ok = [r for r in rows if r["graph"]["status"] == "ok"]
        stream: dict[str, dict[str, Any]] = {}
        for name, key in (("generation", "generation"), *[(j, JUDGES[j][0]) for j in JUDGES]):
            used = [r[key] for r in ok if key in r and "prompt_tokens" in r[key]]   # not a time-limit skip
            if not used and name not in reported and name != "generation":
                continue                    # a judge never asked in this half
            dollars = [u["cost_usd"] for u in used if u.get("cost_usd") is not None]
            stream[name] = {"calls": len(used), "in": sum(u["prompt_tokens"] or 0 for u in used),
                            "out": sum(u["completion_tokens"] or 0 for u in used),
                            # None where the route reports no thinking count (Anthropic)
                            "reasoning": (sum(u["reasoning_tokens"] or 0 for u in used)
                                          if reasoning_reported else None),
                            # "max_tokens" is the Anthropic-shaped name of OpenAI's "length"
                            "length_stops": sum(1 for u in used if u["finish_reason"] in ("length", "max_tokens")),
                            # what these calls cost when made (cached replays included), where recorded
                            "usd": round(sum(dollars), 6) if dollars else None}
            costs_seen = costs_seen or bool(dollars)
        run_ids = {}
        for j in reported:
            fld = JUDGES[j][0]
            run_id = f"{launched:%Y%m%dT%H%M%SZ}_cond{j}_{cfg0['judge_sub']}"
            run_ids[j] = run_id
            out = RECORD_DIR / f"predictions_{run_id}.jsonl"
            _write_once(out, "".join(json.dumps({
                "item_id": r["item_id"], "benchmark": r["benchmark"], "gold_3class": r["gold_3class"],
                "pred_3class": r[fld]["pred_3class"], "parse_status": r[fld]["parse_status"],
                "prompt_condition": j, "sub_condition": cfg0["judge_sub"], "model": cfg0["model"],
                # which judge prompt, so the final registry can refuse an original-judge run
                "judge_prompt": cfg0.get("judge_prompt", "original"),
                "judge_endpoint": r.get("judge_endpoint"),
                "prompt_tokens": r[fld].get("prompt_tokens"),
                "completion_tokens": r[fld].get("completion_tokens"),
                "reasoning_tokens": r[fld].get("reasoning_tokens"),
                "reasoning_chars": r[fld].get("reasoning_chars", 0),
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
            "record": _show(rec_path),
        }
        refused = sum(1 for r in rows if r["graph"]["status"] == "failed"
                      and (r.get(JUDGES["SGD"][0]) or {}).get("parse_status") == "refusal")
        if refused:
            run_json["halves"][half]["refused_graphs"] = refused
        if h["state"].get("api_usage"):
            # this half's fresh dollars, leg by leg, as the runner recorded them (a cap's bookkeeping)
            run_json["halves"][half]["api_usage"] = {
                "fresh_cost_usd": h["state"]["api_usage"].get("fresh", {}).get("cost_usd"),
                "by_leg": [{k: e.get(k) for k in ("leg_utc", "fresh_cost_usd", "spent_before_usd", "cap_usd")}
                           for e in h["state"]["api_usage"].get("by_leg", [])]}
        if not all_reported:   # only on a run that reports fewer judges than it has
            run_json["halves"][half]["verdicts_by_judge"] = {
                fld: sum(1 for r in ok if fld in r) for fld, _, _ in JUDGES.values()}
            run_json["halves"][half]["judges_by_leg"] = [
                {"leg_utc": e["leg_utc"], "judges": e.get("judges", list(JUDGES))}
                for e in h["state"].get("judge_by_leg", [])]
        for name, s in stream.items():
            t9_rows.append([half, name if name == "generation" else f"judge {name}",
                            cfg0["gen_sub"] if name == "generation" else cfg0["judge_sub"],
                            f"{s['calls']:,}", f"{s['in']:,}", f"{s['out']:,}",
                            f"{s['reasoning']:,}" if s["reasoning"] is not None else "n/a",
                            str(s["length_stops"]), f"{s['usd']:.4f}" if s["usd"] is not None else "n/a"])
    run_path = RECORD_DIR / f"summarygraph_v2_{bench['label']}_{model_slug}_{args.gen_sub}_{args.tag}_run.json"
    _write_once(run_path, json.dumps(run_json, indent=2) + "\n", args.force)

    if args.record_only:
        print(f"record: {_show(run_path)} (no tables: --record-only)")
        print(json.dumps({h: {k: v[k] for k in ("statements", "graphed", "failed_graphs",
                                                  "judge_parse_failures", "verdicts_by_endpoint")}
                          for h, v in run_json["halves"].items()}, indent=1))
        return 0
    no_manifests = ROOT / "caches" / "_no_manifest_dir"   # never created: none exists
    headers = ("half", "stage", "arm", "calls", "tok in", "tok out", "reasoning tok", "length stops")
    if costs_seen:
        headers += ("cost $ (list prices)",)
    try:     # the CLI and OpenRouter runs' schema, named beside a structured-output run's (wording only)
        envelope_sha: str | None = tool_schema_sha(load_kit().tool)
    except KitError:
        envelope_sha = None
    for j in reported:
        fld, short, shown = JUDGES[j]
        if args.cut_to_pilot:
            # the pilot's tables from this big-pilot run, cut by item id (src.report's cut); the
            # predictions files have no src.run manifest, so the cut is told which item file each run was made on
            pilot = BENCHMARKS["final_pilot"]
            tables_dir = pilot["tier"] / (f"tables_summary_graph_{short}_{cfg0['judge_sub']}_{pilot['label']}_"
                                          f"{mt['suffix']}_{args.tag}_cut")
            build_all_tables(sources=[(ROOT / FINAL_PILOT_ITEMS[half], pred)
                                      for half, (_, pred) in zip(halves, preds_by_judge[j])],
                             tables_dir=tables_dir, manifest_dir=no_manifests, balanced=False, force=args.force,
                             resamples=RESAMPLES, cut=True,
                             cut_made_on={pred: items for items, pred in preds_by_judge[j]})
        else:
            tables_dir = bench["tier"] / (f"tables_summary_graph_{short}_{cfg0['judge_sub']}_{bench['label']}_"
                                          f"{mt['suffix']}_{args.tag}")
            build_all_tables(sources=preds_by_judge[j], tables_dir=tables_dir, manifest_dir=no_manifests,
                             balanced=False, force=args.force, resamples=RESAMPLES)
        # the final benchmark's report writes a T9 in each version's folder and one on top
        t9_files = [p for p in (tables_dir / "T9.md", tables_dir / "three_class_version" / "T9.md",
                                tables_dir / "complete_version" / "T9.md") if p.exists()]
        halves_line = "; ".join(f"{half} `{v['run_ids'][j]}`" for half, v in run_json["halves"].items())
        same_schema = cfg0["schema_sha12"] == envelope_sha
        fresh = [v.get("api_usage", {}).get("fresh_cost_usd") for v in run_json["halves"].values()]
        fresh_total = sum(x for x in fresh if isinstance(x, (int, float)))
        end_to_end = sum((s.get("usd") or 0.0) for v in run_json["halves"].values() for s in v["tokens"].values())
        lines = [
            f"These tables merge **2 runs**, {bench['halves']}: {halves_line}. Neither is a `src.run` run, so "
            f"neither has a manifest: the summary graph ran from `{RUNNER}`, and the record is committed in "
            f"`results/summary_graph/` (`{run_path.name}` and one row file per half). Each statement took one "
            f"call to draw its summary graph and one to judge it from {shown}.",
            "",
            _table(headers, [r if costs_seen else r[:-1] for r in t9_rows
                             if r[1] in ("generation", f"judge {j}")]),
            "",
            f"- Model `{cfg0['model_id']}` for both stages, {mt['via']}. Prompts: generation "
            f"`{cfg0['extract_prompt_sha256'][:12]}` · schema `{cfg0['schema_sha12']}` · this judge "
            f"`{cfg0['judge_prompt_sha256'][j][:12]}` -- "
            + ("the lenient + list prompt's judge." if cfg0.get("judge_prompt") == "lenient"
               else "the original prompt's judge, as in the earlier summary-graph runs."),
        ]
        if structured:
            lines.append(f"- The graph was asked for through structured output (`{_format_field(cfg0, spec)}`): "
                         "the graph schema in its strict one-key wrapping, since that channel takes no tolerant "
                         "envelope. Same fields and choices as the CLI runs' schema"
                         + ("." if same_schema else f" (`{envelope_sha}` there)."))
        lines += [
            "- Verdicts by endpoint: " + "; ".join(
                f"{half} " + ", ".join(f"{n} {e}" for e, n in v["verdicts_by_endpoint"].items())
                for half, v in run_json["halves"].items()) + ".",
            "- Graphed: " + "; ".join(f"{half} {v['graphed']}/{v['statements']}"
                                      for half, v in run_json["halves"].items())
            + ". A statement without a graph is a parse failure below.",
            (f"- Cache `{cache_check['cache_dir']}`: {cache_check['entries']:,} entries = 3 x "
             f"{cache_check['graphed_statements']} graphed statements, none missing, none extra."
             if n_calls == 3 * graphed and not n_refused_calls else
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
        ]
        if costs_seen or any(isinstance(x, (int, float)) for x in fresh):
            lines.append(f"- Cost at list prices: ${end_to_end:.2f} for every call this run used (each priced "
                         f"at what it cost when made); ${fresh_total:.2f} billed by this run's own legs.")
        section = "\n".join([*lines, ""])
        for t9 in t9_files:
            text = t9.read_text(encoding="utf-8")
            start = text.index("These tables were built from **2 runs**")
            end = text.index("## Parse failures by benchmark")
            text = text[:start] + section + "\n" + text[end:]
            t9.write_text(text, encoding="utf-8", newline="\n")
        print(f"{j}: -> {_show(tables_dir)}")
    print(f"record: {_show(run_path)}")
    print(json.dumps({h: {k: v[k] for k in ("statements", "graphed", "failed_graphs",
                                              "judge_parse_failures", "envelopes")}
                      for h, v in run_json["halves"].items()}, indent=1))
    return 0


if __name__ == "__main__":
    sys.exit(main())
