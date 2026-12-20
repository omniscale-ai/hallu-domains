"""Summary graph v2 on a Claude model (the subscription CLI route), over the mirrored pilot.

run_summary_graph_nemotron.py (the OpenRouter runner: Nemotron, MiMo) with the transport
swapped for the Claude Code CLI. Everything the model is shown comes unchanged from
run_summary_graph_50.version_kit("v2final"): the v2 extraction prompt (d556bd8bf703), the
same envelope schema (tool submit_summary_graph_v2, 530633beb3fd), the two judge prompt sets
(SGD = graph + document, SGO = graph only), the checks and the tolerant unwrapping, i.e. the
Sonnet 5 run's and the Nemotron/MiMo mirror runs'. The store, the state file and the record
layout are the OpenRouter runner's, so summary_graph_nemotron_report.py reports this run too
(--model claude-sonnet-5-5-cc --gen-sub effort_medium).

The OpenRouter runner is not edited by this one: its driver re-imports that file on every
leg, so an edit would reach a run in progress.

What differs from it, all transport:
  - the subscription gate (`claude auth status`; refuses a logged-out or API-key CLI), and
    the seat of every leg recorded in the state file (`seat_by_leg`);
  - the system prompt goes to the CLI as a file: Windows caps a command line at 32,767
    characters and the extraction system prompt plus the schema passes it (WinError 206).
    P1.use_system_prompt_file does this; here the file is written once, atomically, under a
    lock, because the workers start together and a half-written file could reach a call;
  - no daily budget (this route's limit is one rolling usage window) and no reasoning
    sidecar (this route returns no thinking text);
  - --workers up to 5 (MAX_WORKERS_BY_ROUTE['claude_cli']): one client, i.e. one
    `claude -p` per call, per worker, all drawing on one usage window;
  - an extraction that comes back refused (stop_reason "refusal": the safety
    classifiers declined, or another model answered for the requested one) is recorded as
    failure_kind "refusal": missing data, never a graph, never asked again. Its cached
    entry is kept, so a resumed leg reads the refusal back instead of re-rolling the
    classifier, and the record names it (`refused_key`) so the report's 1:1 cache check
    counts it. A refused verdict is FAILED:refusal (src.run's parse; never retried).
    Refusals do not count toward the five-failures-in-a-row stop: they are decisions;
  - every call is limited to the model's item_time_limit_s (600 s), on the clock: a graph
    still unanswered then is missing data (`time_limit`), a verdict FAILED:time_limit;
  - the document cache: statements sharing a document run one after another on one
    worker (N.submit_grouped), and the extraction and the graph + document judge hand the CLI
    their document prefix (N.summary_graph_prefix), which it marks for the prompt cache.

    python -m src.summary_graph_runners.run_summary_graph_claude_mirror --items items/items_mirror_pilot_scientific.jsonl \
        --tag run1 --cache-dir cache_run1_mirror_sonnet55_summary_graph_effort_medium \
        --model claude-sonnet-5-5-cc --gen-sub effort_medium --judge-sub effort_high --workers 5

One run id per item file, fixed at the first leg and kept across resumes (state file in
caches/summary_graph_state/), so a resume never mints a second record.

The final benchmark, its pilot and the big pilot (items/items_final_bigpilot_<half>.jsonl) are known
through src.final_benchmark.is_final_family_file: every text and picture checked against the committed digests
(check_runner_texts) and the lenient + list judges by default. Report a big-pilot run with
`python -m src.summary_graph_runners.summary_graph_nemotron_report --benchmark final_bigpilot ...`.

--text-from PATH reads the texts from the final benchmark's self-contained file
(data/final_matched_benchmark/final_matched_benchmark.jsonl) instead of hydrating the original
datasets, as src.run and src.summary_graph.run do: every text and picture is checked against the committed
digests, and the pictures are read from beside the file, so a copy that has only that file (no datasets, no
CAP/markdown) can run. Without it nothing changes: the texts are hydrated and checked as before. The
requests are the same either way (same texts, same pictures), so a run may switch between the two on a
resume without a drift refusal.

--judges SGD asks only the graph + document judge, as the OpenRouter runner's --judges does (the
final grid keeps only the graph with the document). The default asks both, so
every older command means what it did. Skipping SGO leaves the SGD request -- and its cache key --
byte-identical; statements already judged keep the verdicts they have. Each leg's judges go into
the state file (`judge_by_leg`), where the report reads them.

--probe-ids PATH runs only the listed statements (ids, or JSON rows with an item_id, one per
line) and writes nothing but the cache: those entries are this run's own and are served to
the full run, so a probe costs nothing extra. Exit 1 on a stop; the driver waits out a spent
usage window (scripts/is_window_stop.py reads this output) and re-invokes the same line.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import sys
import threading
import time
from collections import Counter
from concurrent.futures import Future, ThreadPoolExecutor
from pathlib import Path
from typing import Any

from src.summary_graph_runners import probe_summary_graph as P1
from src.summary_graph_runners import probe_summary_graph_v2 as P2
from src.summary_graph_runners import run_summary_graph_50 as R
from src.summary_graph_runners import run_summary_graph_nemotron as N
from src.client import (ClientError, DailyQuotaExhausted, FatalAPIError, ItemTimeLimitExceeded,
                        tool_schema_sha)
from src import final_benchmark as FB
from src import media
from src.hydrate import hydrate
from src.loaders.cap_markdown import IMAGE_LINK
from src.models import assert_free, get_model
from src.parse import REFUSAL, tool_input_of, was_truncated
from src.paths import resolve_cache_dir
from src.run import (MAX_WORKERS_BY_ROUTE, _account_label, _call_with_truncation_retry, _client_for,
                     _response_tool_name, _worker_clients)

ROOT = P1.ROOT
VERSION = N.VERSION                 # "v2final"
STATE_DIR = N.STATE_DIR             # shared with the OpenRouter runner: the report reads it there
GRAPHS_DIR = ROOT / "results" / "graphs"          # graphs_* files are gitignored by prefix
SYSPROMPT_DIR = ROOT / "caches" / "sysprompts"  # P1.use_system_prompt_file's folder
FLUSH_EVERY = N.FLUSH_EVERY
EXTRACT_SUFFIX = "#sg2:extract"
_SYSPROMPT_LOCK = threading.Lock()


def use_system_prompt_file(client: Any) -> None:
    """P1.use_system_prompt_file, safe for workers that start together.

    Same folder, same file name (the system text's sha) and same argv: `--system-prompt TEXT`
    becomes `--system-prompt-file PATH` (measured: identical replies and input tokens; the
    cache key is computed from the messages, never from the argv). P1's version writes the
    file unlocked and in place, so two workers starting at once could both write it while a
    third worker's `claude -p` reads it half-written. Here it is written once, atomically,
    under a lock, and re-written if it ever holds anything but the text it must hold."""
    original = client.build_argv

    def build_argv(*, system_text: str, **kwargs: Any) -> list[str]:
        argv = original(system_text=system_text, **kwargs)
        i = argv.index("--system-prompt")
        path = SYSPROMPT_DIR / f"sysprompt_{P1.sha256(system_text)[:16]}.txt"
        want = system_text.encode("utf-8")
        with _SYSPROMPT_LOCK:
            if not path.exists() or path.read_bytes() != want:
                SYSPROMPT_DIR.mkdir(parents=True, exist_ok=True)
                tmp = path.with_name(path.name + ".tmp")
                tmp.write_bytes(want)
                tmp.replace(path)
        argv[i:i + 2] = ["--system-prompt-file", str(path)]
        return argv

    client.build_argv = build_argv


def _usage(body: dict[str, Any]) -> dict[str, Any]:
    """One call's tokens, from the Anthropic-shaped body the CLI client stores. Prompt tokens
    include cache writes and reads. This route reports no separate thinking count (it is
    inside output_tokens), so reasoning_tokens is None -- never a 0 that reads as "did not
    think"."""
    u = body.get("usage") or {}
    prompt = sum(u.get(k) or 0 for k in ("input_tokens", "cache_creation_input_tokens",
                                         "cache_read_input_tokens"))
    return {"prompt_tokens": prompt if u else None, "completion_tokens": u.get("output_tokens"),
            "reasoning_tokens": None, "finish_reason": body.get("stop_reason"),
            "provider": "claude-code-cli"}


def _reject_reason(spec: Any, body: dict[str, Any], tool: dict[str, Any] | None) -> str:
    """Why an answer about to be discarded was unusable (N._reject_reason, read in the CLI's
    response shape: `stop_reason`, and the tool renamed `StructuredOutput`)."""
    stop = body.get("stop_reason")
    if was_truncated(body):
        return f"truncated (stop_reason={stop})"
    if tool is None:
        return f"judge answer discarded (stop_reason={stop})"
    payload, n_calls = tool_input_of(body, _response_tool_name(spec, tool))
    if payload is None:
        return f"no tool call with parseable arguments ({n_calls} tool call(s), stop_reason={stop})"
    graph, _ = P2.unwrap_envelope(payload)
    if graph is None:
        return f"envelope unusable: top-level keys {sorted(payload)[:6]}"
    return f"graph has no summaries: keys {sorted(graph)[:8]}"


class Refused(ClientError):
    """The extraction call came back refused. Carries the refused entry's cache key, so
    the record can name it and the report's cache check can count it."""

    def __init__(self, message: str, cache_key: str) -> None:
        super().__init__(message)
        self.cache_key = cache_key


class _Client:
    """One worker's client: the refusal guard plus a log of every answer the runner discards.

    `call` passes straight through, so requests and cache keys are byte-identical to an
    unwrapped client, except that an extraction answer with stop_reason "refusal" raises
    `Refused` instead of reaching the tolerant generator, which would evict it and ask again:
    re-rolling a safety classifier for an answer the request was declined for. A
    refused verdict passes through; the judge helper parses it as a refusal.

    `evict` (the generator on an unusable graph, the judge helper on a truncation, each
    just before asking again) first logs why and appends the whole rejected answer to a
    gitignored graphs_rejected_* file (a graph over a TRIVIA+ article is a derivative), as the
    OpenRouter runner's _RejectLog does."""

    def __init__(self, client: Any, sink: Path | None, lock: threading.Lock) -> None:
        self._client, self._sink, self._lock = client, sink, lock
        self._last: Any = None

    def __getattr__(self, name: str) -> Any:
        return getattr(self._client, name)

    def call(self, **kwargs: Any) -> Any:
        # The document cache: the extraction and the graph + document judge open with the document; the CLI marks
        # it for the prompt cache, so the next statement about the same document reads it back. Same
        # text sent, same cache key.
        if kwargs.get("cache_prefix") is None:
            kwargs["cache_prefix"] = N.summary_graph_prefix(kwargs.get("messages") or [])
        res = self._client.call(**kwargs)
        self._last = res
        body = res.body or {}
        if str(kwargs.get("item_id", "")).endswith(EXTRACT_SUFFIX) and body.get("stop_reason") == REFUSAL:
            raise Refused(f"refused: {str(body.get('refusal_detail') or '')[:220]}", res.cache_key)
        return res

    def evict(self, **kwargs: Any) -> Any:
        res, item_id = self._last, str(kwargs.get("item_id", ""))
        if res is not None:
            body, tool = res.body or {}, kwargs.get("tool")
            stage = "extract" if item_id.endswith(EXTRACT_SUFFIX) else "judge"
            reason = _reject_reason(self._client.spec, body, tool)
            print(f"    rejected {item_id.split('#')[0]} ({stage}): {reason}", flush=True)
            if self._sink is not None:
                with self._lock:
                    self._sink.parent.mkdir(parents=True, exist_ok=True)
                    with open(self._sink, "a", encoding="utf-8") as fh:
                        fh.write(json.dumps({
                            "item_id": item_id, "stage": stage, "reason": reason,
                            "at_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
                            "output_tokens": (body.get("usage") or {}).get("output_tokens"),
                            "response": body}, ensure_ascii=False) + "\n")
        return self._client.evict(**kwargs)


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--items", required=True)
    ap.add_argument("--tag", required=True, help="the replicate tag, e.g. run1 -- goes in every name")
    ap.add_argument("--cache-dir", required=True, help="a FRESH cache, named with the tag")
    ap.add_argument("--model", required=True, help="a Claude subscription model, e.g. claude-sonnet-5-5-cc")
    ap.add_argument("--gen-sub", required=True, help="the graph's arm, e.g. effort_medium")
    ap.add_argument("--judge-sub", required=True, help="both judges' arm, e.g. effort_high")
    ap.add_argument("--workers", type=int, default=1,
                    help="calls at once, one client each (up to 5 on this route)")
    ap.add_argument("--probe-ids", metavar="PATH",
                    help="probe: only these statements; writes nothing but the cache")
    # The reading-aids configuration reads a probe's graphs from a store, so a probe may write
    # its records (the OpenRouter runner's --probe-out)
    ap.add_argument("--probe-out", metavar="PATH",
                    help="probe only: also write the probe's records here (graphs included, so name "
                         "it graphs_*.jsonl: that prefix is gitignored)")
    # On the final benchmark and its pilots the judges are the lenient + list prompt's by default
    ap.add_argument("--original-prompt", action="store_true",
                    help="judge with the ORIGINAL prompt's judges on the final benchmark or its pilot, where the "
                         "lenient + list prompt's are the default")
    ap.add_argument("--lenient", action="store_true",
                    help="judge with the lenient + list prompt's judges on any other item file")
    ap.add_argument("--judges", default="SGD,SGO",
                    help="which judges to ask, comma-separated: SGD (graph + document), SGO (graph only)")
    # A copy without the original datasets runs from the self-contained file; unset, nothing changes
    ap.add_argument("--text-from", metavar="PATH",
                    help="the final matched benchmark's self-contained file, read instead of hydrating")
    args = ap.parse_args(argv)
    judges = [j.strip() for j in args.judges.split(",") if j.strip()]
    if not judges or any(j not in ("SGD", "SGO") for j in judges):
        raise SystemExit(f"--judges takes SGD and/or SGO, got {args.judges!r}")
    probe = bool(args.probe_ids)
    if args.probe_out and not probe:
        raise SystemExit("--probe-out is for a probe (--probe-ids) only")

    cache_dir = resolve_cache_dir(args.cache_dir, root=ROOT).resolve()   # caches/<name>
    if cache_dir.name == "cache" or cache_dir == (ROOT / "cache").resolve():
        raise SystemExit("⛔ refusing the shared cache/: a replicate needs its own --cache-dir")
    if args.tag not in cache_dir.name:
        raise SystemExit(f"⛔ --cache-dir must carry the tag {args.tag!r} in its name")

    spec = get_model(args.model)
    if spec.provider_api != "claude_cli":
        raise SystemExit(f"{args.model} is not a Claude subscription model; OpenRouter models "
                         f"run through src/summary_graph_runners/run_summary_graph_nemotron.py")
    assert_free(spec, allow_paid=False)        # the subscription route costs no money
    max_workers = spec.max_workers or MAX_WORKERS_BY_ROUTE["claude_cli"]
    if not 1 <= args.workers <= max_workers:
        raise SystemExit(f"--workers must be 1-{max_workers} for {args.model}")
    time_limit = spec.item_time_limit_s        # 600 s on every Claude entry
    gen_sub, judge_sub = spec.sub(args.gen_sub), spec.sub(args.judge_sub)
    items_path = ROOT / args.items
    FB.refuse_three_class_file(items_path)     # the three-class version is never run on its own
    set_refusal = FB.run_refusal(spec.key, items_path)    # may this item file be run at all?
    if set_refusal:
        raise SystemExit(f"⛔ {set_refusal}")
    text_from = None
    if args.text_from:
        text_from = Path(args.text_from)
        text_from = text_from if text_from.is_absolute() else ROOT / text_from
        if not FB.is_final_family_file(items_path):
            raise SystemExit(f"⛔ --text-from reads the final matched benchmark's self-contained file; {args.items} "
                             f"is not one of its item files (nor the final-benchmark pilot's or the big pilot's)")
        if not text_from.is_file():
            raise SystemExit(f"⛔ --text-from {args.text_from} is not a file")
    items_sha = hashlib.sha256(items_path.read_bytes()).hexdigest()
    rows = R.read_jsonl(items_path)
    if args.probe_ids:
        listed = [l.strip() for l in (ROOT / args.probe_ids).read_text(encoding="utf-8").splitlines() if l.strip()]
        wanted = {json.loads(l)["item_id"] if l.startswith("{") else l for l in listed}
        rows = [r for r in rows if r["item_id"] in wanted]
        if not rows:
            raise SystemExit(f"none of the {len(wanted)} ids in {args.probe_ids} is in {args.items}")
    stem = items_path.stem.removeprefix("items_")
    model_slug = args.model.replace("-", "_")

    if args.lenient and args.original_prompt:
        raise SystemExit("--lenient and --original-prompt contradict each other")
    lenient = args.lenient or (FB.is_final_family_file(items_path) and not args.original_prompt)
    kit = R.version_kit(VERSION, lenient=lenient)
    # the client's own fingerprint of the sent tool; the Sonnet 5 run's entries say 530633beb3fd
    tool_sha = tool_schema_sha({"type": "function", "function": {"parameters": kit["schema"]}})
    config = {"items": args.items, "items_sha256": items_sha, "model": args.model,
              "model_id": spec.model_id, "gen_sub": gen_sub.name, "judge_sub": judge_sub.name,
              "version": VERSION, "extract_prompt_sha256": kit["prompts"][3],
              "judge_prompt_sha256": {"SGD": kit["sgd"].prompt_sha256, "SGO": kit["sgo"].prompt_sha256},
              "schema_sha12": tool_sha, "cache_dir": cache_dir.name, "tag": args.tag}
    if lenient:       # only then, so an existing original-judge run's recorded settings still match on resume
        config["judge_prompt"] = "lenient"

    # the subscription gate, as src.run's: raises on a logged-out CLI or an API-key login
    # (which would bill per token) before anything is written or called
    from src.client_claude_cli import (assert_usable_subscription, claude_auth_status,
                                       resolve_claude_binary)
    auth = claude_auth_status(resolve_claude_binary())
    for warning in assert_usable_subscription(auth):
        print(f"  ⚠️ {warning}", flush=True)
    cli_auth = {k: auth.get(k) for k in ("email", "subscriptionType", "orgId", "orgName")
                if auth and auth.get(k) is not None}
    label = _account_label(cli_auth)
    print(f"account: {cli_auth.get('email')} · plan {cli_auth.get('subscriptionType')} · "
          f"org {cli_auth.get('orgName')}", flush=True)

    store_name = f"graphs_summarygraph_{stem}_{VERSION}_{model_slug}_{gen_sub.name}_{args.tag}.jsonl"
    state_path = STATE_DIR / f"{args.tag}_{stem}_{model_slug}_{gen_sub.name}.json"
    if not probe:
        now = time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())
        if state_path.exists():
            state = json.loads(state_path.read_text(encoding="utf-8"))
            drift = {k: (state["config"].get(k), v) for k, v in config.items() if state["config"].get(k) != v}
            if drift:
                raise SystemExit(f"⛔ this run's state disagrees with the invocation -- refusing: {drift}")
            state["legs"].append(now)
        else:
            state = {"launched_utc": now, "legs": [now], "config": config}
        # the seat of every leg: the cache keeps no account in its key, so this is
        # where a run that spans seats would show it (the driver refuses a change, exit 4)
        state.setdefault("seat_by_leg", []).append(
            {"leg_utc": now, "email": cli_auth.get("email"), "plan": cli_auth.get("subscriptionType")})
        # which judges this leg asks (--judges); the report reads them as it does the OpenRouter runner's
        state.setdefault("judge_by_leg", []).append({"leg_utc": now, "judges": judges})
        STATE_DIR.mkdir(parents=True, exist_ok=True)
        state_path.write_text(json.dumps(state, indent=2) + "\n", encoding="utf-8", newline="\n")
        launch_id = state["launched_utc"].replace("-", "").replace(":", "")
        store = GRAPHS_DIR / store_name
        rejects = GRAPHS_DIR / f"graphs_rejected_summarygraph_{stem}_{model_slug}_{gen_sub.name}_{args.tag}.jsonl"
        print(f"run {launch_id} (leg {len(state['legs'])}) · store {store.relative_to(ROOT)}")
    else:
        store = rejects = None
        if args.probe_out:
            store = ROOT / args.probe_out
            if not store.name.startswith("graphs_"):
                raise SystemExit("--probe-out must be named graphs_*.jsonl (gitignored by that prefix)")
            rejects = store.with_name(store.stem + "_rejected.jsonl")
        print(f"PROBE: {len(rows)} item(s); writes nothing but {cache_dir.name}/"
              + (f" and {args.probe_out}" if args.probe_out else ""))
    print(f"graphs AND verdicts: {args.model} ({spec.model_id}) via the Claude Code CLI", flush=True)
    print(f"extraction {gen_sub.name} · judges {judge_sub.name} · prompt {kit['prompts'][3][:12]} · "
          f"schema {tool_sha} · {len(rows)} items from {args.items} (sha {items_sha[:12]})", flush=True)
    print(f"judges asked: {' + '.join(judges)}"
          + ("" if len(judges) == 2 else " only (the other is NOT asked; verdicts already made are kept)"),
          flush=True)
    print(f"judges' prompt: {'LENIENT + LIST' if lenient else 'ORIGINAL'} · SGD "
          f"{kit['sgd'].prompt_sha256[:12]} · SGO {kit['sgo'].prompt_sha256[:12]}", flush=True)
    print(f"per-call time limit: {time_limit:.0f} s, on the clock -- a call still unanswered then "
          f"is SKIPPED as missing data" if time_limit else "per-call time limit: none", flush=True)

    def configured(client: Any) -> Any:
        client.item_time_limit_s = time_limit
        use_system_prompt_file(client)
        return client

    client = configured(_client_for(spec, cache_dir=cache_dir, daily_budget=None, account_label=label))
    ids = {r["item_id"] for r in rows}
    if text_from is None:
        hydrated = {h["item_id"]: h for h in hydrate(rows) if h["item_id"] in ids}
        # On the final matched benchmark, the committed texts (and picture support) before any call
        note = FB.check_runner_texts(items_path, hydrated.values(), spec)
    else:
        # As src.summary_graph.run does it: the texts from the self-contained file, every text and picture
        # checked against the committed digests, and the pictures read from beside the file for every call
        try:
            texted = FB.texts_from_file(text_from, rows)
        except FB.FinalBenchmarkError as exc:
            raise SystemExit(f"⛔ {exc}") from exc
        media.set_image_root(text_from.parent)
        if any(IMAGE_LINK.search(h.get("evidence") or "") for h in texted):
            media.require_support(spec)
        hydrated = {h["item_id"]: h for h in texted if h["item_id"] in ids}
        note = f"read {len(texted)} texts from {args.text_from}, checked against the committed text digests"
    if note:
        print(note, flush=True)

    # statements already judged in this run's store keep their verdicts; everything else
    # (a failed graph, a verdict skipped at the time limit) is asked again -- from the cache
    # where the cache has it, so a cached refusal comes back as a refusal, not a new call
    reuse: dict[str, dict[str, Any]] = {}
    if store is not None and store.exists():
        for row in R.read_jsonl(store):
            keys = [row.get("extract_key"), *(row.get("judge_keys") or {}).values()]
            if "verdicts" in row and all(k and (cache_dir / k[:2] / f"{k}.json").exists() for k in keys):
                reuse[row["item_id"]] = row
        print(f"{len(reuse)} statement(s) already judged in this run: kept as they are", flush=True)

    def handle(c: Any, it: dict[str, Any]) -> dict[str, Any]:
        row = reuse.get(it["item_id"])
        if row is not None:
            return {"failed": None, "cached": True, "record": row,
                    "gjson": json.dumps(row["graph"], indent=2, ensure_ascii=False)}
        return process(c, it)

    def process(c: Any, it: dict[str, Any]) -> dict[str, Any]:
        """One statement's three calls on client `c`: the graph, then both judges.

        DailyQuotaExhausted (a spent usage window) / FatalAPIError propagate and stop the leg.
        Any other ClientError comes back as a failed record of one kind, never summed:
          refusal    the graph call was refused: missing data, never re-asked;
          no_graph   three answers, none held a usable graph: a result about the model;
          time_limit the graph was not back within the limit: missing data;
          transport  a call gave up after the client's own retries: missing data, retried
                     on the next leg (the leg exits 1 so the half is never marked done)."""
        iid = it["item_id"]

        def failed(exc: ClientError, kind: str, where: str, **extra: Any) -> dict[str, Any]:
            return {"failed": f"{where}: {exc}", "kind": kind, "record": {
                "item_id": iid, "benchmark": it["benchmark"], "gold": it["gold_3class"],
                "failed": f"{where}: {exc}"[:300], "failure_kind": kind, **extra}}

        try:
            graph, gres, envelope = kit["gen"](c, spec, gen_sub, it)
        except (DailyQuotaExhausted, FatalAPIError):
            raise
        except Refused as exc:
            return failed(exc, "refusal", "generation", refused_key=exc.cache_key)
        except ClientError as exc:
            kind = ("time_limit" if isinstance(exc, ItemTimeLimitExceeded)
                    else "no_graph" if "no usable summary graph" in str(exc) else "transport")
            return failed(exc, kind, "generation")
        gjson = json.dumps(graph, indent=2, ensure_ascii=False)
        fp = P1.sha256(gjson)[:12]
        verdicts, judge_keys, judge_usage, cached = {}, {}, {}, [gres.from_cache]
        for name, pset, cond in (("SGD", kit["sgd"], kit["cond"][0]), ("SGO", kit["sgo"], kit["cond"][1])):
            if name not in judges:
                continue
            kw = dict(graph=gjson, candidate=it["candidate"], query=it.get("query"))
            if name == "SGD":
                kw["evidence"] = it["evidence"]
            try:
                res, parsed, _ = _call_with_truncation_retry(
                    c, item_id=f"{iid}#{kit['judge_tag']}:{fp}", messages=pset.render(**kw),
                    condition=cond, sub_condition=judge_sub.name,
                    prompt_sha256=pset.prompt_sha256, sub=judge_sub)
            except (DailyQuotaExhausted, FatalAPIError):
                raise
            except ItemTimeLimitExceeded as exc:
                # This verdict is missing data; the graph and the other judge stand. Its
                # key is None, so the next leg asks this judge again (and only it).
                print(f"    time limit: {iid} judge {name}: {exc}"[:220], flush=True)
                verdicts[name], judge_keys[name], judge_usage[name] = "FAILED:time_limit", None, {}
                continue
            except ClientError as exc:
                # the graph and any finished judge are cached, so the retry pays only for this
                return failed(exc, "transport", f"judge {name}")
            verdicts[name] = parsed.verdict or f"FAILED:{parsed.failure_kind or parsed.status}"
            judge_keys[name] = res.cache_key
            judge_usage[name] = _usage(res.body or {})
            cached.append(res.from_cache)
        return {"failed": None, "cached": all(cached), "gjson": gjson, "record": {
            "item_id": iid, "benchmark": it["benchmark"], "gold": it["gold_3class"],
            "evidence_chars": it["evidence_chars"], "verdicts": verdicts,
            "graph_fp": fp, "graph_chars": len(gjson),
            "check": kit["check"](graph, kit["schema"], it["evidence"]),
            "graph": graph, "extract_key": gres.cache_key, "judge_keys": judge_keys,
            "envelope": envelope, "generation_usage": _usage(gres.body or {}),
            "judge_usage": judge_usage, "version": VERSION, "sub": gen_sub.name,
            "judge_sub": judge_sub.name, "extract_prompt_sha": kit["prompts"][3],
            "model": args.model, "judge_model": spec.key,
            "judge_tool_choice": judge_sub.tool_choice}}

    # --workers > 1: src.run's pattern. One CLI client per worker thread, each
    # keeping its own spacing (this route has no request-rate limit to divide). Every
    # statement is submitted up front, in order; the loop below waits on each statement's
    # future in order, so the output, the store and the 5-failures stop see exactly the
    # sequence a sequential run produces. Requests are byte-identical either way.
    reject_lock = threading.Lock()
    clients = [client]
    sequential = _Client(client, rejects, reject_lock)
    executor: ThreadPoolExecutor | None = None
    futures: list[Future] | None = None
    stop_evt = threading.Event()
    first_stop: list[BaseException] = []
    if args.workers > 1:
        clients = [configured(w) for w in _worker_clients(
            spec, cache_dir=cache_dir, daily_budget=None, workers=args.workers,
            min_interval_s=client.min_interval_s, account_label=label)]
        local, unassigned, lock = threading.local(), list(clients), threading.Lock()

        def assign() -> None:
            with lock:
                local.client = _Client(unassigned.pop(), rejects, reject_lock)

        def task(it: dict[str, Any]) -> dict[str, Any] | None:
            if stop_evt.is_set():
                return None          # the leg is ending; this statement is left for the resume
            try:
                return handle(local.client, it)
            except (DailyQuotaExhausted, FatalAPIError) as exc:
                first_stop.append(exc)
                stop_evt.set()
                return {"stop": exc}

        executor = ThreadPoolExecutor(max_workers=args.workers, thread_name_prefix="sg",
                                      initializer=assign)
        # Statements sharing a document go to one worker in turn (the document cache)
        futures = N.submit_grouped(executor, rows, hydrated, task)
        print(f"{args.workers} workers, one client each (one `claude -p` per call), all drawing "
              f"on one usage window", flush=True)

    records: list[dict[str, Any]] = []
    failures = 0
    stop: str | None = None

    def flush() -> None:
        if store is not None:
            N._write_jsonl(store, records)

    try:
        for n, row in enumerate(rows, 1):
            it = hydrated[row["item_id"]]
            iid = it["item_id"]
            if futures is None:
                out = handle(sequential, it)
            else:
                out = futures[n - 1].result()
                if out is None:
                    raise first_stop[0]
                if "stop" in out:
                    raise out["stop"]
            if out["failed"] is not None:
                records.append(out["record"])
                print(f"  [{n:3d}] {iid}  FAILED ({out['kind']}): {out['failed'][:160]}", flush=True)
                if out["kind"] == "refusal":
                    failures = 0     # a decision the model made, not a fault: never part of the stop
                    continue
                failures += 1
                if failures >= R.MAX_CONSECUTIVE_FAILURES:
                    stop = f"{failures} consecutive generation failures"
                    break
                continue
            failures = 0
            rec = out["record"]
            records.append(rec)
            mark = "c" if out["cached"] else " "
            print(f"  [{n:3d}]{mark}{iid:44s} gold {(it['gold_3class'] or 'binary-only'):13s} "
                  f"SGD {rec['verdicts'].get('SGD', 'not asked'):13s} "
                  f"SGO {rec['verdicts'].get('SGO', 'not asked'):13s} graph {len(out['gjson']):6,} ch · {rec['envelope']}",
                  flush=True)
            if n % FLUSH_EVERY == 0:
                flush()
    except DailyQuotaExhausted as exc:
        # SubscriptionLimitExhausted: the CLI's own words ("hit your session limit · resets
        # ...") are in the message, which is what scripts/is_window_stop.py reads
        stop = f"usage window spent: {exc}"
    except FatalAPIError as exc:
        stop = f"FATAL API error (not retried): {exc}"
    finally:
        if executor is not None:
            stop_evt.set()           # queued statements return at once; in-flight calls finish
            executor.shutdown(wait=True, cancel_futures=True)
        flush()

    ok = [r for r in records if "verdicts" in r]
    kinds = Counter(r.get("failure_kind") for r in records if "verdicts" not in r)
    transport = [r for r in records if r.get("failure_kind") == "transport"]
    verdict_fails = Counter(v for r in ok for v in r["verdicts"].values() if v.startswith("FAILED:"))
    calls, cached_n, retries = (sum(getattr(c.stats, f) for c in clients)
                                for f in ("calls", "cached", "retries"))
    print(f"\n{len(records)}/{len(rows)} items attempted · {len(ok)} graphed · without a graph: "
          f"{dict(kinds) or 0} (refusal = missing data; time_limit = missing data; "
          f"transport = retried on resume) · failed verdicts {dict(verdict_fails) or 0} · "
          f"calls this leg {calls} · served from cache {cached_n} · retries {retries} · "
          f"workers {args.workers}")
    if transport and not stop:
        stop = (f"{len(transport)} statement(s) hit network/transport errors: "
                + ", ".join(r["item_id"] for r in transport[:5]))
    print("envelopes:", dict(Counter(r["envelope"] for r in ok)))
    for j in ("SGD", "SGO"):
        have = [r for r in ok if j in r["verdicts"]]
        print(f"  {j}: {dict(Counter(r['verdicts'][j] for r in have))}"
              + (f" · not asked on {len(ok) - len(have)}" if len(have) < len(ok) else ""))
    if stop or len(records) < len(rows):
        print(f"\n⛔ STOPPED EARLY at {len(records)}/{len(rows)} items: {stop}")
        print("Resume with the SAME line:\n  " + " ".join(
            ["python", "-m", "src.summary_graph_runners.run_summary_graph_claude_mirror",
             *(argv if argv is not None else sys.argv[1:])]))
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
