"""Summary graph v2 on Nemotron 3 Ultra (OpenRouter): generated and judged at reasoning_max.

The Sonnet summary-graph run (run_summary_graph_50.py --versions v2final) with only the
model and its arms changed. Everything the model is shown is reused unchanged from that
runner's `version_kit("v2final")`: the v2 extraction prompt, the same envelope schema (tool
`submit_summary_graph_v2`, as in the Sonnet run), the two
judge prompt sets (SGD = graph + document, SGO = graph only), the checks, and the tolerant
unwrapping. The Sonnet runner itself is not edited, so its record stays reproducible.

What differs from the Sonnet runner, all transport:
  - the OpenRouter client (no subscription gate, no --system-prompt-file workaround: there
    is no command line to overflow);
  - any item file (--items), so the mirrored pilot can be run half by half, like src.run;
  - a fresh --cache-dir is required and the shared cache/ is refused: every key component is
    identical across replicates, so against cache/ a "replicate" silently replays;
  - --daily-budget (OpenRouter's 1,000/day cap) and a reasoning sidecar (--reasoning-dir,
    `reasoning_` prefix, gitignored: a chain over a TRIVIA+ article is a derivative);
  - DailyQuotaExhausted and FatalAPIError both subclass ClientError. The Sonnet runner's
    per-item `except ClientError` around generation records a spent window as a failed
    graph; here both are re-raised first and stop the leg cleanly.

One run id per item file, fixed at the first leg and kept across resumes (state file in
caches/summary_graph_state/), so a resume never mints a second record. Store and
sidecar are rebuilt from the cache on every leg and rewritten as the leg goes.

    python -m src.summary_graph_runners.run_summary_graph_nemotron --items items/items_mirror_pilot_scientific.jsonl \
        --tag run1 --cache-dir cache_run1_summary_graph_nemotron_reasoning_max \
        --reasoning-dir results/full_mirror_pilot_runs/llm_with_summary_graph/<tables dir> [--limit 1]

--workers N (1-4) runs up to N calls at once, src.run's pattern: one client per worker,
pacing and daily budget divided across them, results taken in item order. Requests are
byte-identical to a sequential run's, so the cache is shared either way.

--limit N runs the first N items and writes nothing but the cache (a probe; the cache entries
are this run's own and are served to the full run). Exit 1 on a stop; re-invoke the same
line to resume; finished calls are served from the run's cache.

--judges SGD asks only the graph + document judge (on Nemotron the graph alone is not good
enough to answer from; used from Nemotron run 2's second leg on). The default asks both,
so every older command means what it did. Skipping SGO leaves the SGD request -- and its cache
key -- byte-identical; statements already judged keep the verdicts they have.
"""
from __future__ import annotations

import argparse
import dataclasses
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
from src.summary_graph_runners import run_summary_graph_50 as R
from src.client import (_MIN_INTERVAL_SECONDS, ClientError, DailyQuotaExhausted, FatalAPIError,
                        ItemTimeLimitExceeded, OpenRouterClient, tool_schema_sha)
from src.models import assert_free, assert_params_supported
from src import final_benchmark as FB
from src.hydrate import hydrate
from src.models import get_model
from src.paths import resolve_cache_dir
from src.summary_graph_runners import probe_summary_graph_v2 as P2
from src.parse import reasoning_text, tool_input_of, was_truncated
from src.run import MAX_WORKERS, _call_with_truncation_retry, _client_for, _worker_clients, submit_by_document

ROOT = P1.ROOT
VERSION = "v2final"
STATE_DIR = ROOT / "caches" / "summary_graph_state"
FLUSH_EVERY = 5


def _usage(body: dict[str, Any]) -> dict[str, Any]:
    u = body.get("usage") or {}
    details = u.get("completion_tokens_details") or {}
    choice = (body.get("choices") or [{}])[0]
    return {"prompt_tokens": u.get("prompt_tokens"), "completion_tokens": u.get("completion_tokens"),
            "reasoning_tokens": details.get("reasoning_tokens"),
            "finish_reason": choice.get("finish_reason"), "provider": body.get("provider")}


def _chain(stage: str, it: dict[str, Any], body: dict[str, Any], pred: str | None) -> dict[str, Any] | None:
    chain = reasoning_text(body)
    if not chain:
        return None
    message = (body.get("choices") or [{}])[0].get("message") or {}
    return {"item_id": it["item_id"], "benchmark": it["benchmark"], "gold_3class": it["gold_3class"],
            "stage": stage, "pred_3class": pred,
            "correct": None if pred is None else pred == it["gold_3class"],
            "reasoning": chain, "reasoning_details": message.get("reasoning_details"), **_usage(body)}


# ---------------------------------------------------------------- the paid verdict endpoint
#: Graphs on the free NVIDIA endpoint, verdicts through a paid API (verdict calls cost far
#: fewer tokens). Same model, Nemotron 3 Ultra at reasoning_max, but the paid endpoint is not
#: NVIDIA's: BaseTen serves a 4-bit (fp4) copy, and it is the only paid provider whose output
#: ceiling (182,520) takes reasoning_max's 65,536 (DeepInfra caps at 16,384, Venice at
#: 32,768), as read from /models/<id>/endpoints on 2026-09-29.
#: Defined here, not in src/models.py, so the registry and its tests are untouched.
PAID_JUDGE = "nemotron-baseten"
#: The adoption rule for `tool_choice: auto`: the tool must be used on
#: >=95% of calls, measured on ~30. Applied in-run: the run stops by itself if it fails.
GATE_CALLS, GATE_RATE = 30, 0.95
BASETEN_PARAMS = frozenset({"frequency_penalty", "include_reasoning", "max_tokens", "presence_penalty",
                            "reasoning", "reasoning_effort", "stop", "temperature", "tool_choice",
                            "tools", "top_k", "top_p"})


def paid_judge_spec():
    return dataclasses.replace(
        get_model("nemotron"), key=PAID_JUDGE, model_id="nvidia/nemotron-3-ultra-550b-a55b",
        provider_tag="baseten/fp4", provider_display="BaseTen", quantization="fp4",
        context_length=202_800, max_completion_tokens=182_520,
        # `seed` is listed only so the base client can build its body; _NoSeedClient removes
        # it and re-checks the body against BASETEN_PARAMS, which is what BaseTen declares.
        supported_parameters=BASETEN_PARAMS | {"seed"},
        price_in_per_m=0.60, price_out_per_m=2.40, verified_utc="2026-09-29",
        notes="Paid BaseTen fp4 endpoint of Nemotron 3 Ultra, verdict calls only (summary graph run1+).")


class _NoSeedClient(OpenRouterClient):
    """The OpenRouter client with `seed` left out of the request.

    BaseTen does not declare `seed`, and with require_parameters=true a request carrying it
    is refused outright. Leaving it out changes nothing that was ever honoured: the free
    NVIDIA endpoint ignores `seed` (measured). The cache entry records seed=None, so
    what was sent is recoverable from the artefact."""

    def __init__(self, **kwargs: Any) -> None:
        super().__init__(**kwargs)
        self.seed = None

    def build_request(self, *args: Any, **kwargs: Any) -> dict[str, Any]:
        body = super().build_request(*args, **kwargs)
        body.pop("seed", None)
        assert_params_supported(dataclasses.replace(self.spec, supported_parameters=BASETEN_PARAMS), body)
        return body


def _reject_reason(body: dict[str, Any], tool: dict[str, Any] | None) -> str:
    """Why an answer about to be discarded was unusable -- mirrors the acceptance test in
    run_summary_graph_50.generate_tolerant (and, for a judge, the truncation retry)."""
    finish = ((body.get("choices") or [{}])[0]).get("finish_reason")
    if was_truncated(body):
        return f"truncated (finish_reason={finish})"
    if tool is None:
        return f"judge answer discarded (finish_reason={finish})"
    payload, n_calls = tool_input_of(body, tool["function"]["name"])
    if payload is None:
        return f"no tool call with parseable arguments ({n_calls} tool call(s), finish_reason={finish})"
    graph, _ = P2.unwrap_envelope(payload)
    if graph is None:
        return f"envelope unusable: top-level keys {sorted(payload)[:6]}"
    return f"graph has no summaries: keys {sorted(graph)[:8]}"


#: The document cache. The summary-graph turns that open with the document, and how much of the text after the
#: document still belongs to the shared part: the extraction (`# The document` ... `</document>`, then
#: the statement) and the graph + document judge (`SOURCE:` ..., then the statement's graph). The
#: graph-only judge carries no document.
_DOCUMENT_SPANS: tuple[tuple[str, str, int], ...] = (
    ("# The document\n\n<document>\n", "\n</document>\n\n", len("\n</document>\n\n")),
    ("SOURCE:\n", "\n\nSOURCE_GRAPH:\n", 2),
)


def summary_graph_prefix(messages: list[dict[str, Any]]) -> str | None:
    """A summary-graph turn's start through its document, the same for every statement about that
    document, or None. The Claude runner hands it to the CLI, which marks it for the prompt
    cache; on OpenRouter the host caches a repeated start on its own."""
    turns = [m.get("content") for m in messages if m.get("role") != "system"]
    if len(turns) != 1 or not isinstance(turns[0], str):
        return None
    text = turns[0]
    for opener, closer, keep in _DOCUMENT_SPANS:
        end = text.find(closer)
        if text.startswith(opener) and end > len(opener):
            return text[:end + keep]
    return None


def submit_grouped(executor: ThreadPoolExecutor, rows: list[dict[str, Any]],
                   hydrated: dict[str, dict[str, Any]], task: Any) -> list[Future]:
    """The statements submitted one future each, in item order, but the ones sharing a document
    run one after another on one worker (`src.run.submit_by_document`): its first graph and verdict
    put the document in the prompt cache and the others read it back."""
    prepared = [{"cache_prefix": hydrated[r["item_id"]]["evidence"], "it": hydrated[r["item_id"]]}
                for r in rows]
    return submit_by_document(executor, prepared, lambda prep: task(prep["it"]))


class _RejectLog:
    """One worker's client, with every answer the runner discards recorded first.

    `call` and everything else pass straight through, so requests and cache keys are
    byte-identical to an unwrapped run. Only `evict` (which the generator calls on an
    unusable graph and the judge helper on a truncation, just before re-asking) is
    intercepted: it logs why the last answer was rejected and appends the full answer to
    a gitignored `graphs_rejected_*` file (a graph over a TRIVIA+ article is a derivative).
    Without it an evicted answer is gone, and a statement that loses its graph leaves no
    way to tell why."""

    def __init__(self, client: Any, sink: Path | None, lock: threading.Lock) -> None:
        self._client, self._sink, self._lock = client, sink, lock
        self._last: Any = None

    def __getattr__(self, name: str) -> Any:
        return getattr(self._client, name)

    def call(self, **kwargs: Any) -> Any:
        self._last = self._client.call(**kwargs)
        return self._last

    def evict(self, **kwargs: Any) -> Any:
        res, item_id = self._last, kwargs.get("item_id", "")
        if res is not None:
            tool = kwargs.get("tool")
            reason = _reject_reason(res.body, tool)
            stage = "extract" if item_id.endswith("#sg2:extract") else "judge"
            print(f"    rejected {item_id.split('#')[0]} ({stage}): {reason}", flush=True)
            if self._sink is not None:
                u = res.body.get("usage") or {}
                with self._lock:
                    self._sink.parent.mkdir(parents=True, exist_ok=True)
                    with open(self._sink, "a", encoding="utf-8") as fh:
                        fh.write(json.dumps({
                            "item_id": item_id, "stage": stage, "reason": reason,
                            "at_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
                            "completion_tokens": u.get("completion_tokens"),
                            "reasoning_tokens": (u.get("completion_tokens_details") or {}).get("reasoning_tokens"),
                            "response": res.body}, ensure_ascii=False) + "\n")
        return self._client.evict(**kwargs)


def judge_probe(item_id: str, store: Path, rows: list[dict[str, Any]], kit: dict[str, Any],
                judge_spec: Any, judge_sub: Any, cache_dir: Path, judge_label: str) -> int:
    """Judge one statement that already has a graph in the store, on the judge endpoint, and
    print what came back. Writes nothing but the cache (a paid judge's entries are keyed on
    its own model and provider, so they never collide with the free verdicts)."""
    rec = next((r for r in R.read_jsonl(store) if r["item_id"] == item_id and "graph" in r), None)
    if rec is None:
        raise SystemExit(f"{item_id} has no graph in {store.name}")
    it = next(h for h in hydrate([r for r in rows if r["item_id"] == item_id]))
    client = (_NoSeedClient(cache_dir=cache_dir, spec=judge_spec, daily_budget=None)
              if judge_spec.key == PAID_JUDGE else _client_for(judge_spec, cache_dir=cache_dir, daily_budget=None))
    gjson = json.dumps(rec["graph"], indent=2, ensure_ascii=False)
    fp = P1.sha256(gjson)[:12]
    print(f"JUDGE PROBE {item_id} (gold {it['gold_3class']}) on {judge_label}")
    total = 0.0
    for name, pset, cond in (("SGD", kit["sgd"], kit["cond"][0]), ("SGO", kit["sgo"], kit["cond"][1])):
        kw = dict(graph=gjson, candidate=it["candidate"], query=it.get("query"))
        if name == "SGD":
            kw["evidence"] = it["evidence"]
        res, parsed, _ = _call_with_truncation_retry(
            client, item_id=f"{item_id}#{kit['judge_tag']}:{fp}", messages=pset.render(**kw),
            condition=cond, sub_condition=judge_sub.name, prompt_sha256=pset.prompt_sha256, sub=judge_sub)
        u = _usage(res.body)
        cost = ((u["prompt_tokens"] or 0) * judge_spec.price_in_per_m
                + (u["completion_tokens"] or 0) * judge_spec.price_out_per_m) / 1e6
        total += cost
        print(f"  {name}: verdict {parsed.verdict or parsed.failure_kind} ({parsed.status}) · provider "
              f"{u['provider']} · finish {u['finish_reason']} · {u['prompt_tokens']} in / "
              f"{u['completion_tokens']} out ({u['reasoning_tokens']} reasoning) · ~${cost:.4f} · "
              f"from cache {res.from_cache} · free-run verdict was {rec.get('verdicts', {}).get(name)}")
    print(f"  total ~${total:.4f}")
    return 0


def _write_jsonl(path: Path, rows: list[dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in rows),
                   encoding="utf-8", newline="\n")
    tmp.replace(path)


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--items", required=True)
    ap.add_argument("--tag", required=True, help="the replicate tag, e.g. run1 -- goes in every name")
    ap.add_argument("--cache-dir", required=True)
    ap.add_argument("--reasoning-dir", help="where reasoning_<...>.jsonl goes (required unless --limit)")
    ap.add_argument("--daily-budget", type=int, default=950)
    ap.add_argument("--model", default="nemotron")
    ap.add_argument("--gen-sub", default="reasoning_max")
    ap.add_argument("--judge-sub", default="reasoning_max")
    ap.add_argument("--limit", type=int, help="probe: first N items, writes nothing but the cache")
    ap.add_argument("--workers", type=int, default=1,
                    help=f"calls in flight at once, 1-{MAX_WORKERS} (src.run's --workers)")
    ap.add_argument("--judge-model", choices=[PAID_JUDGE],
                    help=f"send the two VERDICT calls to {PAID_JUDGE} (paid BaseTen fp4 Nemotron 3 Ultra) "
                         f"instead of --model; graphs stay on --model. Needs --allow-paid")
    ap.add_argument("--judge-tool-choice", choices=["forced", "auto"], default="forced",
                    help="paid judge only: 'auto' offers the verdict tool without forcing it -- on BaseTen "
                         "the ONLY setting under which Nemotron thinks (measured 2026-09-29). Checked "
                         f"in-run: stops if under {GATE_RATE * 100:.0f}%% of the first {GATE_CALLS} verdicts use the tool")
    ap.add_argument("--allow-paid", action="store_true",
                    help="permit a billed endpoint (the run costs nothing unless this is given)")
    ap.add_argument("--judge-probe", metavar="ITEM_ID",
                    help="judge ONE already-graphed statement from the store on the judge endpoint "
                         "and print the result; writes nothing but the cache")
    # A probe over chosen statements.
    ap.add_argument("--probe-ids", metavar="PATH",
                    help="probe: only the item ids listed in PATH (JSONL with item_id, or one id per "
                         "line), in item-file order; writes nothing but the cache and --probe-out")
    ap.add_argument("--probe-out", metavar="PATH",
                    help="probe only: write the probe's records (graphs included, so keep it gitignored) here")
    # A statement still unanswered after this many seconds is skipped as missing data.
    # Default: the model's own ModelSpec.item_time_limit_s (MiMo 600 s), and none for Nemotron,
    # whose runs here keep the behaviour they were made with.
    ap.add_argument("--time-limit-s", type=float, default=None)
    ap.add_argument("--judges", default="SGD,SGO",
                    help="which judges to ask, comma-separated: SGD (graph + document), SGO (graph only)")
    # On the final benchmark and its pilots the judges are the lenient + list prompt's by default
    ap.add_argument("--original-prompt", action="store_true",
                    help="judge with the ORIGINAL prompt's judges on the final benchmark or its pilot, where the "
                         "lenient + list prompt's are the default")
    ap.add_argument("--lenient", action="store_true",
                    help="judge with the lenient + list prompt's judges on any other item file")
    args = ap.parse_args(argv)
    judges = [j.strip() for j in args.judges.split(",") if j.strip()]
    if not judges or any(j not in ("SGD", "SGO") for j in judges):
        raise SystemExit(f"--judges takes SGD and/or SGO, got {args.judges!r}")
    probe = args.limit is not None or bool(args.probe_ids)
    if args.probe_out and not probe:
        raise SystemExit("--probe-out is for a probe (--limit or --probe-ids) only")

    cache_dir = resolve_cache_dir(args.cache_dir, root=ROOT).resolve()   # caches/<name>
    if cache_dir.name == "cache" or cache_dir == (ROOT / "cache").resolve():
        raise SystemExit("⛔ refusing the shared cache/: a replicate needs its own --cache-dir")
    if args.tag not in cache_dir.name:
        raise SystemExit(f"⛔ --cache-dir must carry the tag {args.tag!r} in its name")
    if not probe and not args.reasoning_dir:
        raise SystemExit("--reasoning-dir is required for a real run (OpenRouter route)")

    spec = get_model(args.model)
    if spec.provider_api != "openrouter":
        raise SystemExit(f"{args.model} is not an OpenRouter model; this runner is the OpenRouter path")
    # a model may carry its own worker cap (ModelSpec.max_workers: MiMo 50), as in src.run
    max_workers = spec.max_workers or MAX_WORKERS
    if not 1 <= args.workers <= max_workers:
        raise SystemExit(f"--workers must be 1-{max_workers} for {args.model}")
    time_limit = (args.time_limit_s if args.time_limit_s is not None
                  else None if spec.key.startswith("nemotron") else spec.item_time_limit_s)
    gen_sub, judge_sub = spec.sub(args.gen_sub), spec.sub(args.judge_sub)
    judge_spec = paid_judge_spec() if args.judge_model == PAID_JUDGE else spec
    # refused before anything is read or called unless --allow-paid was given
    assert_free(judge_spec, allow_paid=args.allow_paid)
    if args.judge_tool_choice == "auto":
        if judge_spec is spec:
            raise SystemExit("--judge-tool-choice auto is for the paid judge only (--judge-model)")
        # On BaseTen a forced tool call switches Nemotron's thinking off (0 reasoning tokens
        # at every effort setting); offered-not-forced it thinks and calls the tool, so 'auto'
        # is the setting that makes the model think. tool_choice joins the
        # cache key when non-default, so these verdicts can never be served as forced ones.
        judge_sub = dataclasses.replace(judge_sub, tool_choice="auto")
    judge_label = (f"{judge_spec.key} ({judge_spec.model_id} @ {judge_spec.provider_tag}, "
                   f"${judge_spec.price_in_per_m:.2f}/${judge_spec.price_out_per_m:.2f} per M tok, "
                   f"tool_choice {judge_sub.tool_choice})")
    items_path = ROOT / args.items
    FB.refuse_three_class_file(items_path)     # the three-class version is never run on its own
    set_refusal = FB.run_refusal(spec.key, items_path)    # may this item file be run at all?
    if set_refusal:
        raise SystemExit(f"⛔ {set_refusal}")
    items_sha = hashlib.sha256(items_path.read_bytes()).hexdigest()
    rows = R.read_jsonl(items_path)
    if args.limit is not None and FB.is_final_family_file(items_path):
        raise SystemExit("⛔ --limit on the final matched benchmark (or its pilot) would break its length and label match; "
                         "probe chosen statements with --probe-ids instead")
    if args.limit is not None:
        rows = rows[: args.limit]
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
    # the client's own fingerprint of the sent tool -- the Sonnet run's record says 530633beb3fd
    tool_sha = tool_schema_sha({"type": "function", "function": {"parameters": kit["schema"]}})
    config = {"items": args.items, "items_sha256": items_sha, "model": args.model,
              "model_id": spec.model_id, "gen_sub": gen_sub.name, "judge_sub": judge_sub.name,
              "version": VERSION, "extract_prompt_sha256": kit["prompts"][3],
              "judge_prompt_sha256": {"SGD": kit["sgd"].prompt_sha256, "SGO": kit["sgo"].prompt_sha256},
              "schema_sha12": tool_sha, "cache_dir": cache_dir.name, "tag": args.tag}
    if lenient:       # only then, so an existing original-judge run's recorded settings still match on resume
        config["judge_prompt"] = "lenient"

    store_name = f"graphs_summarygraph_{stem}_{VERSION}_{model_slug}_{gen_sub.name}_{args.tag}.jsonl"
    if args.judge_probe:
        # its own cache: a test verdict in the run's cache would break the run's 1:1 cache check
        return judge_probe(args.judge_probe, ROOT / "results/graphs" / store_name, rows, kit, judge_spec,
                           judge_sub, resolve_cache_dir("cache_probe_summary_graph_baseten",
                                                        root=ROOT), judge_label)

    state_path = STATE_DIR / f"{args.tag}_{stem}_{model_slug}_{gen_sub.name}.json"
    if not probe:
        if state_path.exists():
            state = json.loads(state_path.read_text(encoding="utf-8"))
            drift = {k: (state["config"].get(k), v) for k, v in config.items() if state["config"].get(k) != v}
            if drift:
                raise SystemExit(f"⛔ this run's state disagrees with the invocation -- refusing: {drift}")
            state["legs"].append(time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()))
        else:
            launched = time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())
            state = {"launched_utc": launched, "legs": [launched], "config": config}
        if "judge_by_leg" not in state:   # every leg before 2026-09-29 judged on free NVIDIA
            state["judge_by_leg"] = [{"leg_utc": leg, "judge": "nemotron", "provider": "nvidia"}
                                     for leg in state["legs"][:-1]]
        state["judge_by_leg"].append({"leg_utc": state["legs"][-1], "judge": judge_spec.key,
                                      "provider": judge_spec.provider_tag,
                                      "tool_choice": judge_sub.tool_choice, "judges": judges})
        STATE_DIR.mkdir(parents=True, exist_ok=True)
        state_path.write_text(json.dumps(state, indent=2) + "\n", encoding="utf-8", newline="\n")
        launch_id = state["launched_utc"].replace("-", "").replace(":", "")
        store = ROOT / "results/graphs" / store_name
        sidecar = ROOT / args.reasoning_dir / f"reasoning_{launch_id}_summarygraph_{stem}_{gen_sub.name}_{args.tag}.jsonl"
        rejects = ROOT / f"results/graphs/graphs_rejected_summarygraph_{stem}_{model_slug}_{gen_sub.name}_{args.tag}.jsonl"
        print(f"run {launch_id} (leg {len(state['legs'])}) · store {store.relative_to(ROOT)}")
    else:
        store = sidecar = rejects = None
        if args.probe_out:
            store = ROOT / args.probe_out
            rejects = store.with_name(store.stem + "_rejected.jsonl")
        print(f"PROBE: {len(rows)} item(s); writes nothing but {cache_dir.name}/"
              + (f" and {args.probe_out}" if args.probe_out else ""))
    print(f"graphs: {args.model} ({spec.model_id}) · verdicts: {judge_label}", flush=True)
    print(f"extraction {gen_sub.name} · judges {judge_sub.name} · "
          f"prompt {kit['prompts'][3][:12]} · schema {tool_sha} · {len(rows)} items from {args.items} "
          f"(sha {items_sha[:12]})", flush=True)
    print(f"judges asked: {' + '.join(judges)}"
          + ("" if len(judges) == 2 else " only (the other is NOT asked; verdicts already made are kept)"),
          flush=True)
    print(f"judges' prompt: {'LENIENT + LIST' if lenient else 'ORIGINAL'} · SGD "
          f"{kit['sgd'].prompt_sha256[:12]} · SGO {kit['sgo'].prompt_sha256[:12]}", flush=True)

    client = _client_for(spec, cache_dir=cache_dir, daily_budget=args.daily_budget)
    client.item_time_limit_s = time_limit
    print(f"per-call time limit: {f'{time_limit:.0f} s, on the clock -- a call still unanswered then is SKIPPED as missing data' if time_limit else 'none'}",
          flush=True)
    ids = {r["item_id"] for r in rows}
    hydrated = {h["item_id"]: h for h in hydrate(rows) if h["item_id"] in ids}
    # On the final matched benchmark, the committed texts (and picture support) before any call;
    # both the graph's model and the judge's must read pictures
    for model_spec in {spec.key: spec, judge_spec.key: judge_spec}.values():
        note = FB.check_runner_texts(items_path, hydrated.values(), model_spec)
    if note:
        print(note, flush=True)

    # statements already judged in this run's store keep their verdicts:
    # only statements without a verdict get the current judge endpoint
    reuse: dict[str, dict[str, Any]] = {}
    if store is not None and store.exists():
        for row in R.read_jsonl(store):
            keys = [row.get("extract_key"), *(row.get("judge_keys") or {}).values()]
            if "verdicts" in row and all(k and (cache_dir / k[:2] / f"{k}.json").exists() for k in keys):
                reuse[row["item_id"]] = row
        print(f"{len(reuse)} statement(s) already judged in this run: kept as they are", flush=True)

    def reused(row: dict[str, Any], it: dict[str, Any]) -> dict[str, Any]:
        chs = []
        for stage, key in (("extract", row["extract_key"]), *row["judge_keys"].items()):
            body = P1.entry_for(cache_dir, key).get("response") or {}
            c = _chain(stage, it, body, None if stage == "extract" else row["verdicts"][stage])
            if c:
                chs.append(c)
        return {"failed": None, "chains": chs, "cached": True, "record": row,
                "gjson": json.dumps(row["graph"], indent=2, ensure_ascii=False)}

    def handle(c, j, it: dict[str, Any]) -> dict[str, Any]:
        row = reuse.get(it["item_id"])
        return reused(row, it) if row is not None else process(c, j, it)

    def process(c, j, it: dict[str, Any]) -> dict[str, Any]:
        """One statement's three calls: the graph on client `c`, both judges on client `j`.

        DailyQuotaExhausted / FatalAPIError propagate. Any other ClientError comes back as a
        failed record of one of two kinds, never summed:
          no_graph   the model answered three times and no answer held a usable graph:
                     a result about the model, final, scored as a parse failure;
          transport  a call gave up after the client's own retries (DNS gone, timeouts,
                     5xx): missing data, not an answer. Nothing failed is cached, so a
                     re-invocation re-calls exactly these; the leg exits 1 so the driver
                     never marks the half done with one outstanding.
        A judge failure returns here like any other: uncaught, a judge call that gave up (a DNS
        outage, for example) would crash the leg."""
        iid = it["item_id"]

        def failed(exc: ClientError, kind: str, where: str) -> dict[str, Any]:
            return {"failed": f"{where}: {exc}", "kind": kind, "record": {
                "item_id": iid, "benchmark": it["benchmark"], "gold": it["gold_3class"],
                "failed": f"{where}: {exc}"[:300], "failure_kind": kind}}

        try:
            graph, gres, envelope = kit["gen"](c, spec, gen_sub, it)
        except (DailyQuotaExhausted, FatalAPIError):
            raise
        except ClientError as exc:
            # time_limit: final missing data for this leg, like no_graph, not transport
            kind = ("time_limit" if isinstance(exc, ItemTimeLimitExceeded)
                    else "no_graph" if "no usable summary graph" in str(exc) else "transport")
            return failed(exc, kind, "generation")
        gjson = json.dumps(graph, indent=2, ensure_ascii=False)
        fp = P1.sha256(gjson)[:12]
        chs = [x for x in [_chain("extract", it, gres.body, None)] if x]
        verdicts, judge_keys, judge_usage, cached = {}, {}, {}, [gres.from_cache]
        for name, pset, cond in (("SGD", kit["sgd"], kit["cond"][0]), ("SGO", kit["sgo"], kit["cond"][1])):
            if name not in judges:
                continue
            kw = dict(graph=gjson, candidate=it["candidate"], query=it.get("query"))
            if name == "SGD":
                kw["evidence"] = it["evidence"]
            try:
                res, parsed, _ = _call_with_truncation_retry(
                    j, item_id=f"{iid}#{kit['judge_tag']}:{fp}", messages=pset.render(**kw),
                    condition=cond, sub_condition=judge_sub.name,
                    prompt_sha256=pset.prompt_sha256, sub=judge_sub)
            except (DailyQuotaExhausted, FatalAPIError):
                raise
            except ItemTimeLimitExceeded as exc:
                # This verdict is missing data; the graph and the other judge stand. Its
                # key is None, so a re-invoked leg asks this judge again (and only it).
                print(f"    time limit: {iid} judge {name}: {exc}"[:220], flush=True)
                verdicts[name] = "FAILED:time_limit"
                judge_keys[name] = None
                judge_usage[name] = {}
                continue
            except ClientError as exc:
                # the graph and any finished judge are cached, so the retry pays only for this
                return failed(exc, "transport", f"judge {name}")
            verdicts[name] = parsed.verdict or f"FAILED:{parsed.failure_kind or parsed.status}"
            judge_keys[name] = res.cache_key
            judge_usage[name] = _usage(res.body)
            cached.append(res.from_cache)
            chs += [x for x in [_chain(name, it, res.body, parsed.verdict)] if x]
        return {"failed": None, "chains": chs, "cached": all(cached), "gjson": gjson, "record": {
            "item_id": iid, "benchmark": it["benchmark"], "gold": it["gold_3class"],
            "evidence_chars": it["evidence_chars"], "verdicts": verdicts,
            "graph_fp": fp, "graph_chars": len(gjson),
            "check": kit["check"](graph, kit["schema"], it["evidence"]),
            "graph": graph, "extract_key": gres.cache_key, "judge_keys": judge_keys,
            "envelope": envelope, "generation_usage": _usage(gres.body),
            "judge_usage": judge_usage, "version": VERSION, "sub": gen_sub.name,
            "judge_sub": judge_sub.name, "extract_prompt_sha": kit["prompts"][3],
            "model": args.model, "judge_model": judge_spec.key,
            "judge_tool_choice": judge_sub.tool_choice}}

    # --workers > 1: src.run's pattern. One OpenRouter client per worker thread
    # (`_worker_clients`: each paced at N x the sequential interval, each given budget // N,
    # so together they keep <=20 req/min and the same daily budget). Every statement is
    # submitted up front, in order; the loop below waits on each statement's future in
    # order, so output, the store, the sidecar and the 5-failures breaker see exactly the
    # sequence a sequential run produces. Requests are byte-identical either way.
    reject_lock = threading.Lock()
    paid = judge_spec is not spec

    def judge_client(workers: int) -> Any:
        return _NoSeedClient(cache_dir=cache_dir, spec=judge_spec, daily_budget=None,
                             min_interval_s=_MIN_INTERVAL_SECONDS * workers)

    clients = [client]
    judge_clients = [judge_client(1)] if paid else []
    logged = _RejectLog(client, rejects, reject_lock)
    logged_judge = _RejectLog(judge_clients[0], rejects, reject_lock) if paid else logged
    executor: ThreadPoolExecutor | None = None
    futures: list[Future] | None = None
    stop_evt = threading.Event()
    first_stop: list[BaseException] = []
    if args.workers > 1:
        clients = _worker_clients(spec, cache_dir=cache_dir, daily_budget=args.daily_budget,
                                  workers=args.workers, min_interval_s=client.min_interval_s)
        for worker in clients:      # before any thread starts, so no call runs without it
            worker.item_time_limit_s = time_limit
        judge_clients = [judge_client(args.workers) for _ in range(args.workers)] if paid else []
        local, unassigned, lock = threading.local(), list(clients), threading.Lock()
        unassigned_judges = list(judge_clients)

        def assign() -> None:
            with lock:
                local.client = _RejectLog(unassigned.pop(), rejects, reject_lock)
                local.judge = (_RejectLog(unassigned_judges.pop(), rejects, reject_lock)
                               if paid else local.client)

        def task(it: dict[str, Any]) -> dict[str, Any] | None:
            if stop_evt.is_set():
                return None          # the leg is ending; this statement is left for the resume
            try:
                return handle(local.client, local.judge, it)
            except (DailyQuotaExhausted, FatalAPIError) as exc:
                first_stop.append(exc)
                stop_evt.set()
                return {"stop": exc}

        executor = ThreadPoolExecutor(max_workers=args.workers, thread_name_prefix="sg",
                                      initializer=assign)
        # Statements sharing a document go to one worker in turn (the document cache)
        futures = submit_grouped(executor, rows, hydrated, task)
        print(f"{args.workers} workers, one client each, paced at <=20 req/min combined, "
              f"daily budget {args.daily_budget} split {args.daily_budget // args.workers} each", flush=True)

    records: list[dict[str, Any]] = []
    chains: list[dict[str, Any]] = []
    gate_done = False
    failures = 0
    stop: str | None = None

    def flush() -> None:
        if store is not None:
            _write_jsonl(store, records)
        if sidecar is not None:
            _write_jsonl(sidecar, chains)

    try:
        for n, row in enumerate(rows, 1):
            it = hydrated[row["item_id"]]
            iid = it["item_id"]
            if futures is None:
                out = handle(logged, logged_judge, it)
            else:
                out = futures[n - 1].result()
                if out is None:
                    raise first_stop[0]
                if "stop" in out:
                    raise out["stop"]
            if out["failed"] is not None:
                failures += 1
                records.append(out["record"])
                print(f"  [{n:3d}] {iid}  FAILED ({out['kind']}): {out['failed'][:160]}", flush=True)
                if failures >= R.MAX_CONSECUTIVE_FAILURES:
                    stop = f"{failures} consecutive generation failures"
                    break
                continue
            failures = 0
            rec = out["record"]
            records.append(rec)
            chains.extend(out["chains"])
            # the in-run tool-use check (the gate for 'auto'): over the paid verdicts so far
            if paid and judge_sub.tool_choice == "auto" and not gate_done:
                paid_rows = [r for r in records if r.get("judge_model") == PAID_JUDGE]
                seen = 2 * len(paid_rows)
                if seen >= GATE_CALLS:
                    gate_done = True
                    bad = sum(1 for r in paid_rows for v in r["verdicts"].values() if v.startswith("FAILED"))
                    rate = 1 - bad / seen
                    print(f"  ⭐ TOOL-USE CHECK: {seen - bad} of {seen} paid verdicts came back through the "
                          f"tool ({rate:.1%}; gate {GATE_RATE:.0%})", flush=True)
                    if rate < GATE_RATE:
                        stop = (f"tool-use check FAILED: {bad} of {seen} paid verdicts did not use the tool "
                                f"({rate:.1%} < {GATE_RATE:.0%}); nothing further is judged")
                        break
            mark = "c" if out["cached"] else " "
            print(f"  [{n:3d}]{mark}{iid:44s} gold {(it['gold_3class'] or 'binary-only'):13s} "
                  f"SGD {rec['verdicts'].get('SGD', 'not asked'):13s} "
                  f"SGO {rec['verdicts'].get('SGO', 'not asked'):13s} graph {len(out['gjson']):6,} ch · {rec['envelope']}",
                  flush=True)
            if n % FLUSH_EVERY == 0:
                flush()
    except DailyQuotaExhausted as exc:
        stop = f"daily allowance spent: {exc}"
    except FatalAPIError as exc:
        stop = f"FATAL API error (not retried): {exc}"
    finally:
        if executor is not None:
            stop_evt.set()           # queued statements return at once; in-flight calls finish
            executor.shutdown(wait=True, cancel_futures=True)
        flush()

    ok = [r for r in records if "verdicts" in r]
    transport = [r for r in records if r.get("failure_kind") == "transport"]
    timed_out = [r for r in records if r.get("failure_kind") == "time_limit"]
    judge_timed_out = sum(1 for r in ok for v in r["verdicts"].values() if v == "FAILED:time_limit")
    calls, cached_n, retries = (sum(getattr(c.stats, f) for c in clients + judge_clients)
                                for f in ("calls", "cached", "retries"))
    print(f"\n{len(records)}/{len(rows)} items attempted · {len(ok)} graphed · "
          f"{len(records) - len(ok) - len(transport) - len(timed_out)} with no usable graph · "
          f"time-limit skips: {len(timed_out)} graph(s), {judge_timed_out} verdict(s) · "
          f"{len(transport)} network/transport failures (missing data, retried on resume) · "
          f"API calls this leg {calls} · served from cache {cached_n} · retries {retries} · "
          f"workers {args.workers}")
    if paid:
        pj = [u for r in ok for u in r["judge_usage"].values()
              if str(u.get("provider") or "").lower().startswith("baseten")]
        cost = sum((u["prompt_tokens"] or 0) * judge_spec.price_in_per_m
                   + (u["completion_tokens"] or 0) * judge_spec.price_out_per_m for u in pj) / 1e6
        print(f"paid verdicts in this half so far: {len(pj)} call(s) on {judge_spec.provider_tag}, "
              f"~${cost:.2f} at list price · paid calls made this leg: "
              f"{sum(c.stats.calls for c in judge_clients)}")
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
        print("Resume with the SAME line:\n  " + " ".join(["python", "-m", "src.summary_graph_runners.run_summary_graph_nemotron",
                                                       *(argv if argv is not None else sys.argv[1:])]))
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
