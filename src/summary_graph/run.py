"""``python -m src.summary_graph.run``: one half of a summary-graph run, on the direct API routes.

The port of the original runners in ``src/summary_graph_runners/`` (``run_summary_graph_claude_mirror.py``
(the Claude CLI route) and ``run_summary_graph_nemotron.py`` (OpenRouter)) to the direct API routes, so the
"+ Summary graph + document" configuration also runs on:

* the **Anthropic API** (``provider_api="anthropic"``), both answer channels: structured output (Sonnet
  5.5 / Opus 5.5, where a forced ``tool_choice`` is a 400) and the forced tool (``claude-sonnet-5``);
* **OpenAI's Responses API** (``provider_api="openai"``, GPT-6 Luna), structured output (``text.format``,
  strict); under the forced function call it skipped reasoning on some calls;
* **OpenRouter** (Nemotron's free endpoint, MiMo), as the original OpenRouter runner did.

The Claude Code CLI route is refused: it keeps ``src/summary_graph_runners/run_summary_graph_claude_mirror.py`` (the
subscription gate, the system prompt passed as a file, the seat of every leg).

Per statement, exactly the original runners' calls (:mod:`src.summary_graph.kit` is byte-identical to its
``version_kit("v2final")``): one extraction call (``<id>#sg2:extract``, condition ``SG2``, the
``--gen-sub`` arm) that draws the graph, then the judges (``<id>#sg2:<graph fingerprint>``, ``SGD2`` =
graph + document, ``SGO2`` = graph only, the ``--judge-sub`` arm) through
``src.run._call_with_truncation_retry``. The extraction tool is the kit's :meth:`~Kit.tool_for` the route:
the strict one-key wrapping on structured output, the tolerant envelope everywhere else.

Kept from the original runners, unchanged:

* a fresh ``--cache-dir`` with the tag in its name; the shared ``cache/`` is refused (a replicate
  served from it would silently reproduce the earlier run);
* one run id per item file, fixed at the first leg and kept across resumes (the state file below), and
  the state refuses an invocation that disagrees with it;
* statements already judged in this run's store keep their verdicts; everything else is asked again,
  from the cache where the cache has it, so a cached refusal comes back as a refusal;
* the failure kinds, never summed: ``refusal`` (the graph call was refused: missing data, its entry
  kept and named ``refused_key``, never re-asked, never part of the five-in-a-row stop), ``no_graph``
  (three answers, none usable), ``time_limit``, ``transport`` (gave up after the client's own
  retries: missing data, retried on the next leg, which exits 1 so a driver never marks the half done);
  a verdict that was refused, cut at the time limit or unparseable is ``FAILED:<kind>``;
* five failed statements in a row stop the leg (the backstop for systemic failures);
* ``--workers N``: statements sharing a document run one after another on one worker, each call
  handed its document prefix as ``cache_prefix``; results are taken in item order;
* the final benchmark and its pilots: the three-class files are refused, every text
  (and picture) is checked against the committed digests before any call, ``--text-from`` reads the
  self-contained file instead of hydrating, and the judges are the lenient + list prompt's by default
  (``--original-prompt`` for the original ones); ``--judges SGD`` asks the graph + document judge
  only (the final grid's configuration).

New on the API routes:

* ``--allow-paid`` and ``--max-usd`` are required (a paid direct-API run never starts without a cap).
  One :class:`src.api_limits.SpendGuard` is shared by every worker client; ``--spent-usd`` is what
  earlier processes of the same run spent (both halves, every earlier leg). Reaching the cap is a clean
  stop (``SpendCapReached``): finished statements kept, nothing recorded as a failure, exit 1, and the
  printed resume line carries the updated ``--spent-usd``. In-flight requests finish and bill, so a run
  can end up to one call per worker over its cap.
* The run's state lives in ``results/summary_graph/state/<tag>_<stem>_<model>_<gen sub>.json`` (no text,
  no key, no account: safe to commit), and carries ``api_usage.fresh.cost_usd`` (this half's fresh
  dollars over every leg, updated as the leg goes) in the shape ``python -m src.api_limits --spent``
  reads from a run manifest, so a driver sums both halves' state files into the next ``--spent-usd``.
  ``--print-state-path`` prints the file's path for an invocation and exits.

Graph stores keep the gitignored ``graphs_`` prefix (a graph over a TRIVIA+ article is a derivative of a
CC BY-NC-ND work): ``results/graphs/graphs_summarygraph_<stem>_v2final_<model>_<gen sub>_<tag>.jsonl``, and
every answer the runner discards (an unusable graph, a truncated verdict) goes to
``graphs_rejected_summarygraph_...``. ``--reasoning-dir`` adds a ``reasoning_`` sidecar (gitignored).

    python -m src.summary_graph.run --items items/items_final_pilot_scientific.jsonl --tag run1 \\
        --cache-dir cache_run1_final_pilot_sonnet55api_summary_graph_lenient2 \\
        --model claude-sonnet-5-5-api --gen-sub effort_medium --judge-sub effort_high --judges SGD \\
        --workers 50 --allow-paid --max-usd 40 --spent-usd 0

Exit 0 when every statement was attempted and none is outstanding; 1 on any stop (re-invoke the printed
line to resume: finished calls are served from the run's cache).
"""

from __future__ import annotations

import argparse
import calendar
import hashlib
import json
import sys
import threading
import time
from collections import Counter
from concurrent.futures import Future, ThreadPoolExecutor
from pathlib import Path
from typing import Any, Callable, Final

from src import final_benchmark as FB
from src import media
from src.api_limits import SpendCapReached, SpendGuard
from src.client import (ClientError, DailyQuotaExhausted, FatalAPIError, ItemTimeLimitExceeded,
                        tool_schema_sha)
from src.hydrate import hydrate
from src.loaders.cap_markdown import IMAGE_LINK
from src.models import ModelSpec, PaidEndpointRefused, assert_free, get_model
from src.parse import (REFUSAL, extract_provider, extract_usage, finish_reason_of, reasoning_text,
                       tool_input_of, was_truncated)
from src.paths import SHARED_CACHE_DIR, resolve_cache_dir
from src.run import MAX_WORKERS_BY_ROUTE, _call_with_truncation_retry, _client_for, submit_by_document
from src.summary_graph.kit import (EXTRACT_SUFFIX, ROOT, VERSION, Kit, KitError, generate_graph, load_kit,
                                   sha256, structured_output_problems, summary_graph_prefix,
                                   unwrap_envelope, uses_structured_output)

__all__ = ["Refused", "main", "state_path", "store_path"]

#: Where each half's run state lives: committed-safe (ids, hashes, dates, dollars; no text, no key).
STATE_DIR: Path = ROOT / "results" / "summary_graph" / "state"
#: Where the graph stores go (``graphs_*`` is a gitignored prefix).
GRAPHS_DIR: Path = ROOT / "results" / "graphs"
#: The routes this runner speaks. ``claude_cli`` is refused (see the module docstring).
ROUTES: Final[tuple[str, ...]] = ("anthropic", "openai", "openrouter")
#: The two direct API routes: paid, a spend cap required, no daily request cap.
API_ROUTES: Final[frozenset[str]] = frozenset({"anthropic", "openai"})
#: The store, sidecar and spend are written every this many statements.
FLUSH_EVERY: Final[int] = 5
#: Five failed statements in a row stop the leg (a backstop for systemic failures; refusals never count).
MAX_CONSECUTIVE_FAILURES: Final[int] = 5
#: OpenRouter's free 1,000-a-day cap, with headroom (the original runner's default).
DEFAULT_DAILY_BUDGET: Final[int] = 950


class Refused(ClientError):
    """The extraction call came back refused. Carries the refused entry's cache key, so the record
    can name it and the report's cache check can count it."""

    def __init__(self, message: str, cache_key: str) -> None:
        super().__init__(message)
        self.cache_key = cache_key


# ---------------------------------------------------------------------------------------
# reading a response, on any route
# ---------------------------------------------------------------------------------------
def _is_refusal(body: Any, route: str) -> bool:
    """A refused answer: Anthropic's ``stop_reason: "refusal"`` (also what the Anthropic client sets when
    another model answered), or (on OpenAI's answers, normalized to the chat-completions shape) a
    ``message.refusal``, or ``content_filter`` with no tool call. On OpenRouter nothing is a refusal, exactly
    as in the original OpenRouter runner: an unusable answer there is evicted and asked again."""
    if not isinstance(body, dict):
        return False
    if "choices" not in body:
        return body.get("stop_reason") == REFUSAL
    if route != "openai":
        return False
    choice = (body.get("choices") or [{}])[0] or {}
    message = choice.get("message") or {}
    if message.get("refusal"):
        return True
    return choice.get("finish_reason") == "content_filter" and not message.get("tool_calls")


def _usage(body: dict[str, Any]) -> dict[str, Any]:
    """One call's tokens, in either response shape. ``prompt_tokens`` counts the whole prompt (cache
    reads and writes included); ``reasoning_tokens`` is None where the route reports no separate count
    (Anthropic: thinking is inside ``completion_tokens``), never a 0 that reads as "did not think"."""
    u = extract_usage(body)
    return {"prompt_tokens": u.get("prompt_tokens"), "completion_tokens": u.get("completion_tokens"),
            "reasoning_tokens": u.get("reasoning_tokens"), "finish_reason": finish_reason_of(body),
            "provider": extract_provider(body)}


def _reject_reason(spec: ModelSpec, body: dict[str, Any], tool: dict[str, Any] | None) -> str:
    """Why an answer about to be discarded was unusable (mirrors the acceptance test of
    :func:`~src.summary_graph.kit.generate_graph` and, for a judge, the truncation retry)."""
    finish = finish_reason_of(body)
    if was_truncated(body):
        return f"truncated (finish={finish})"
    if tool is None:
        return f"judge answer discarded (finish={finish})"
    payload, n_calls = tool_input_of(body, spec.response_tool_name(tool))
    if payload is None:
        return f"no tool call with parseable arguments ({n_calls} tool call(s), finish={finish})"
    graph, _ = unwrap_envelope(payload)
    if graph is None:
        return f"envelope unusable: top-level keys {sorted(payload)[:6]}"
    return f"graph has no summaries: keys {sorted(graph)[:8]}"


def _chain(stage: str, it: dict[str, Any], body: dict[str, Any], pred: str | None) -> dict[str, Any] | None:
    """One call's returned reasoning (OpenRouter's chain, Anthropic's thinking summary) for the
    ``reasoning_`` sidecar, or None when the response carries none."""
    chain = reasoning_text(body)
    if not chain:
        return None
    message: dict[str, Any] = {}
    if "choices" in body:
        message = ((body.get("choices") or [{}])[0] or {}).get("message") or {}
    return {"item_id": it["item_id"], "benchmark": it["benchmark"], "gold_3class": it["gold_3class"],
            "stage": stage, "pred_3class": pred,
            "correct": None if pred is None else pred == it["gold_3class"],
            "reasoning": chain, "reasoning_details": message.get("reasoning_details"), **_usage(body)}


class _Client:
    """One worker's client: the document cache, the refusal guard, and a log of every discarded answer.

    ``call`` passes straight through (requests and cache keys are byte-identical to the unwrapped
    client's) with two additions. The document cache: a call without a ``cache_prefix`` is given its turn's
    document prefix (:func:`~src.summary_graph.kit.summary_graph_prefix`), which the Anthropic client
    marks for the prompt cache and the OpenAI client keys its ``prompt_cache_key`` on (OpenRouter
    ignores it). The refusal guard: an extraction answer that came back refused raises :class:`Refused` instead of
    reaching the generator, which would evict it and ask again, re-rolling a safety classifier for an
    answer the request was declined for. A refused verdict passes through; the judge's parse records it.

    ``evict`` (the generator on an unusable graph, the judge helper on a truncation, each just before
    asking again) first logs why and appends the whole rejected answer to a gitignored
    ``graphs_rejected_*`` file.
    """

    def __init__(self, client: Any, sink: Path | None, lock: threading.Lock) -> None:
        self._client, self._sink, self._lock = client, sink, lock
        self._last: Any = None

    def __getattr__(self, name: str) -> Any:
        return getattr(self._client, name)

    def call(self, **kwargs: Any) -> Any:
        if kwargs.get("cache_prefix") is None:
            kwargs["cache_prefix"] = summary_graph_prefix(kwargs.get("messages") or [])
        res = self._client.call(**kwargs)
        self._last = res
        body = res.body if isinstance(res.body, dict) else {}
        if (str(kwargs.get("item_id", "")).endswith(EXTRACT_SUFFIX)
                and _is_refusal(body, self._client.spec.provider_api)):
            if "choices" in body:
                detail = (((body.get("choices") or [{}])[0] or {}).get("message") or {}).get("refusal")
            else:
                detail = body.get("stop_details") or body.get("refusal_detail")
            raise Refused(f"refused: {str(detail or '')[:220]}", res.cache_key)
        return res

    def evict(self, **kwargs: Any) -> Any:
        res, item_id = self._last, str(kwargs.get("item_id", ""))
        if res is not None:
            body, tool = res.body or {}, kwargs.get("tool")
            stage = "extract" if item_id.endswith(EXTRACT_SUFFIX) else "judge"
            reason = _reject_reason(self._client.spec, body, tool)
            print(f"    rejected {item_id.split('#')[0]} ({stage}): {reason}", flush=True)
            if self._sink is not None:
                usage = _usage(body)
                with self._lock:
                    self._sink.parent.mkdir(parents=True, exist_ok=True)
                    with open(self._sink, "a", encoding="utf-8") as fh:
                        fh.write(json.dumps({
                            "item_id": item_id, "stage": stage, "reason": reason,
                            "at_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
                            "completion_tokens": usage["completion_tokens"],
                            "reasoning_tokens": usage["reasoning_tokens"],
                            "response": body}, ensure_ascii=False) + "\n")
        return self._client.evict(**kwargs)


# ---------------------------------------------------------------------------------------
# paths, files
# ---------------------------------------------------------------------------------------
def _repo_path(path: str | Path) -> Path:
    """A command-line path: absolute as given, otherwise relative to the repository root."""
    path = Path(path)
    return path if path.is_absolute() else ROOT / path


def _show(path: Path) -> str:
    try:
        return path.resolve().relative_to(ROOT).as_posix()
    except ValueError:
        return str(path)


def _stem(items_path: Path) -> str:
    return items_path.stem.removeprefix("items_")


def state_path(tag: str, items_path: Path, model: str, gen_sub: str) -> Path:
    """The state file of one half: ``<tag>_<item stem>_<model>_<gen sub>.json`` (the original runner's name)."""
    return STATE_DIR / f"{tag}_{_stem(items_path)}_{model.replace('-', '_')}_{gen_sub}.json"


def store_path(tag: str, items_path: Path, model: str, gen_sub: str) -> Path:
    """The graph store of one half (gitignored by its ``graphs_`` prefix)."""
    return GRAPHS_DIR / (f"graphs_summarygraph_{_stem(items_path)}_{VERSION}_{model.replace('-', '_')}_"
                         f"{gen_sub}_{tag}.jsonl")


def read_jsonl(path: Path) -> list[dict[str, Any]]:
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]


def _write_jsonl(path: Path, rows: list[dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in rows),
                   encoding="utf-8", newline="\n")
    tmp.replace(path)


def _write_state(path: Path, state: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(state, indent=2) + "\n", encoding="utf-8", newline="\n")
    tmp.replace(path)


def _claim_launch() -> str:
    """This half's launch time (the run id its predictions files are named by), taking the next second
    when another run's state already holds this one (as ``src.run`` claims its run id). Without it, two
    halves first launched in one second would write their judges' predictions to one file name."""
    taken: set[str] = set()
    if STATE_DIR.is_dir():
        for path in STATE_DIR.glob("*.json"):
            try:
                taken.add(json.loads(path.read_text(encoding="utf-8"))["launched_utc"])
            except (OSError, ValueError, KeyError):
                continue
    moment = calendar.timegm(time.gmtime())
    while True:
        stamp = time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime(moment))
        compact = stamp.replace("-", "").replace(":", "")
        if stamp not in taken and not any(STATE_DIR.parent.glob(f"predictions_{compact}_cond*")):
            return stamp
        moment += 1


def _resume_line(argv: list[str], guard: SpendGuard | None) -> str:
    """The same command, with ``--spent-usd`` raised to everything spent so far (when a cap is in play),
    so a resumed leg counts this leg's dollars against the cap."""
    args = list(argv)
    if guard is not None:
        value = f"{guard.spent_usd:.6f}"
        for i, arg in enumerate(args):
            if arg == "--spent-usd" and i + 1 < len(args):
                args[i + 1] = value
                break
            if arg.startswith("--spent-usd="):
                args[i] = f"--spent-usd={value}"
                break
        else:
            args += ["--spent-usd", value]
    return " ".join(f'"{a}"' if " " in a else a for a in ["python", "-m", "src.summary_graph.run", *args])


# ---------------------------------------------------------------------------------------
# clients
# ---------------------------------------------------------------------------------------
def _make_client(spec: ModelSpec, *, cache_dir: Path, daily_budget: int | None,
                 guard: SpendGuard | None) -> Any:
    """One client for ``spec``'s route, built by ``src.run._client_for``, so it is exactly the transport a
    ``src.run`` worker uses. The run's one spend guard is handed to every client on the API routes."""
    if guard is None:
        return _client_for(spec, cache_dir=cache_dir, daily_budget=daily_budget)
    return _client_for(spec, cache_dir=cache_dir, daily_budget=daily_budget, spend_guard=guard)


def _build_clients(spec: ModelSpec, *, cache_dir: Path, daily_budget: int | None, workers: int,
                   guard: SpendGuard | None, time_limit: float | None) -> list[Any]:
    """One client per worker (``src.run._worker_clients``' division of labour): on a free OpenRouter
    model the pacing and the daily budget are divided across the workers, so together they keep the
    sequential run's <=20 req/min and budget; on the API routes (and paid OpenRouter) each worker keeps
    its own spacing, no daily budget applies, and they share the process-wide rate gate and the run's
    one spend guard. Every client gets the per-call time limit before any thread starts."""
    route = spec.provider_api
    per_worker = (None if daily_budget is None or route in API_ROUTES
                  else max(1, daily_budget // workers))
    divides_the_rate = route == "openrouter" and spec.is_free and workers > 1
    clients = []
    for _ in range(workers):
        client = _make_client(spec, cache_dir=cache_dir, daily_budget=per_worker, guard=guard)
        if divides_the_rate:
            client.min_interval_s = client.min_interval_s * workers
        client.item_time_limit_s = time_limit
        clients.append(client)
    return clients


def submit_grouped(executor: ThreadPoolExecutor, rows: list[dict[str, Any]],
                   hydrated: dict[str, dict[str, Any]], task: Callable[[dict[str, Any]], Any]) -> list[Future]:
    """One future per statement, in item order; the statements sharing a document run one after
    another on one worker (``src.run.submit_by_document``), so the first call puts the document in the
    prompt cache and the others read it back."""
    prepared = [{"cache_prefix": hydrated[r["item_id"]]["evidence"], "it": hydrated[r["item_id"]]}
                for r in rows]
    return submit_by_document(executor, prepared, lambda prep: task(prep["it"]))


# ---------------------------------------------------------------------------------------
# texts
# ---------------------------------------------------------------------------------------
def _load_texts(rows: list[dict[str, Any]], items_path: Path, text_from: Path | None,
                spec: ModelSpec) -> tuple[dict[str, dict[str, Any]], str | None]:
    """The statements with their texts: hydrated, or (``--text-from``) from the final benchmark's
    self-contained file. On the final benchmark and its pilot every text and picture is checked against
    the committed digests, and a document with pictures needs a model that reads them."""
    ids = {r["item_id"] for r in rows}
    if text_from is not None:
        texted = FB.texts_from_file(text_from, rows)        # every text and picture against the digests
        media.set_image_root(text_from.parent)              # the pictures beside the file
        if any(IMAGE_LINK.search(h.get("evidence") or "") for h in texted):
            media.require_support(spec)
        note = f"read {len(texted)} texts from {text_from}, checked against the committed text digests"
    else:
        texted = hydrate(rows)
        note = FB.check_runner_texts(items_path, texted, spec)
    return {h["item_id"]: h for h in texted if h["item_id"] in ids}, note


# ---------------------------------------------------------------------------------------
# the run
# ---------------------------------------------------------------------------------------
def _parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--items", required=True, help="one half's item file")
    ap.add_argument("--tag", required=True, help="the replicate tag, e.g. run1 -- goes in every name")
    ap.add_argument("--cache-dir", required=True, help="a FRESH cache, named with the tag")
    ap.add_argument("--model", required=True,
                    help="a registered model on the anthropic, openai or openrouter route")
    ap.add_argument("--gen-sub", required=True, help="the graph's arm, e.g. effort_medium")
    ap.add_argument("--judge-sub", required=True, help="the judges' arm, e.g. effort_high")
    ap.add_argument("--workers", type=int, default=1,
                    help="calls at once, one client each (the model's own cap: 50 on the API routes)")
    ap.add_argument("--judges", default="SGD,SGO",
                    help="which judges to ask, comma-separated: SGD (graph + document), SGO (graph only)")
    ap.add_argument("--probe-ids", metavar="PATH",
                    help="probe: only the item ids listed in PATH (JSONL with item_id, or one id per line); "
                         "writes nothing but the cache (and --probe-out)")
    ap.add_argument("--probe-out", metavar="PATH",
                    help="probe only: also write the probe's records here (graphs included, so name it "
                         "graphs_*.jsonl: that prefix is gitignored)")
    ap.add_argument("--text-from", metavar="PATH",
                    help="the final matched benchmark's self-contained file, read instead of hydrating")
    ap.add_argument("--original-prompt", action="store_true",
                    help="judge with the ORIGINAL prompt's judges on the final benchmark or its pilot, where "
                         "the lenient + list prompt's are the default")
    ap.add_argument("--lenient", action="store_true",
                    help="judge with the lenient + list prompt's judges on any other item file")
    ap.add_argument("--allow-paid", action="store_true",
                    help="permit a billed endpoint (nothing billed runs without it)")
    ap.add_argument("--max-usd", type=float, default=None,
                    help="the run's dollar cap -- REQUIRED on the anthropic and openai routes")
    ap.add_argument("--spent-usd", type=float, default=0.0,
                    help="dollars earlier processes of the SAME run already spent (both halves, every "
                         "earlier leg); counted against --max-usd")
    ap.add_argument("--daily-budget", type=int, default=DEFAULT_DAILY_BUDGET,
                    help="OpenRouter only: the free 1,000-a-day cap's share for this process")
    ap.add_argument("--reasoning-dir", metavar="DIR",
                    help="also write the returned reasoning to DIR/reasoning_<...>.jsonl (gitignored prefix)")
    ap.add_argument("--time-limit-s", type=float, default=None,
                    help="per-call limit in seconds (default: the model's item_time_limit_s; none for "
                         "Nemotron, as the original runner)")
    ap.add_argument("--print-state-path", action="store_true",
                    help="print this invocation's state file path and exit (for drivers)")
    return ap


def main(argv: list[str] | None = None) -> int:  # noqa: PLR0912, PLR0915 (one leg, top to bottom)
    argv = list(sys.argv[1:] if argv is None else argv)
    args = _parser().parse_args(argv)
    items_path = _repo_path(args.items)
    if args.print_state_path:
        print(state_path(args.tag, items_path, args.model, args.gen_sub))
        return 0
    judges = [j.strip() for j in args.judges.split(",") if j.strip()]
    if not judges or any(j not in ("SGD", "SGO") for j in judges):
        raise SystemExit(f"--judges takes SGD and/or SGO, got {args.judges!r}")
    probe = bool(args.probe_ids)
    if args.probe_out and not probe:
        raise SystemExit("--probe-out is for a probe (--probe-ids) only")

    cache_dir = resolve_cache_dir(args.cache_dir, root=ROOT).resolve()
    if cache_dir.name == SHARED_CACHE_DIR or cache_dir == (ROOT / SHARED_CACHE_DIR).resolve():
        raise SystemExit("refusing the shared cache/: a replicate needs its own --cache-dir")
    if args.tag not in cache_dir.name:
        raise SystemExit(f"⛔ --cache-dir must carry the tag {args.tag!r} in its name")

    spec = get_model(args.model)
    route = spec.provider_api
    if route == "claude_cli":
        raise SystemExit(f"⛔ {args.model} is a Claude subscription (CLI) model: that route keeps its own runner, "
                         f"src/summary_graph_runners/run_summary_graph_claude_mirror.py (the subscription gate, the system prompt "
                         f"as a file, the seat of every leg). This runner speaks {', '.join(ROUTES)}.")
    if route not in ROUTES:
        raise SystemExit(f"⛔ {args.model} is served by provider_api={route!r}; this runner speaks {ROUTES}")
    try:
        assert_free(spec, allow_paid=args.allow_paid)          # nothing billed without --allow-paid; before anything is read or called
    except PaidEndpointRefused as exc:
        raise SystemExit(f"⛔ {exc}") from exc
    set_refusal = FB.run_refusal(spec.key, items_path)        # may this item file be run at all, on this model?
    if set_refusal:
        raise SystemExit(f"⛔ {set_refusal}")
    api_route = route in API_ROUTES
    guard: SpendGuard | None = None
    if api_route:
        if args.max_usd is None:
            raise SystemExit(f"⛔ {args.model} is billed on the {route} API: a paid direct-API run never starts "
                             f"without a cap. Pass --max-usd (and --spent-usd for what earlier halves or legs of "
                             f"this run already spent).")
        try:
            guard = SpendGuard(args.max_usd, already_spent_usd=args.spent_usd,
                               label=f"summary graph {args.tag}, {args.model}")
        except ValueError as exc:
            raise SystemExit(f"⛔ {exc}") from exc
    elif args.max_usd is not None or args.spent_usd:
        raise SystemExit(f"⛔ --max-usd / --spent-usd are enforced on the anthropic and openai routes only; "
                         f"{args.model} goes through OpenRouter, whose spend the driver guards from the key's "
                         f"usage. Leave them out here rather than believe a cap that nothing checks.")
    max_workers = spec.max_workers or MAX_WORKERS_BY_ROUTE.get(route, 1)
    if not 1 <= args.workers <= max_workers:
        raise SystemExit(f"--workers must be 1-{max_workers} for {args.model}")
    time_limit = (args.time_limit_s if args.time_limit_s is not None
                  else None if spec.key.startswith("nemotron") else spec.item_time_limit_s)
    gen_sub, judge_sub = spec.sub(args.gen_sub), spec.sub(args.judge_sub)

    try:
        FB.refuse_three_class_file(items_path)     # the three-class version is never run on its own
    except FB.FinalBenchmarkError as exc:
        raise SystemExit(f"⛔ {exc}") from exc
    final = FB.is_final_family_file(items_path)
    text_from = _repo_path(args.text_from) if args.text_from else None
    if text_from is not None and not final:
        raise SystemExit(f"⛔ --text-from reads the final matched benchmark's self-contained file; {args.items} is "
                         f"not one of its item files (nor the final-benchmark pilot's or the big pilot's)")
    items_sha = hashlib.sha256(items_path.read_bytes()).hexdigest()
    rows = read_jsonl(items_path)
    if args.probe_ids:
        listed = [line.strip() for line in _repo_path(args.probe_ids).read_text(encoding="utf-8").splitlines()
                  if line.strip()]
        wanted = {json.loads(line)["item_id"] if line.startswith("{") else line for line in listed}
        rows = [r for r in rows if r["item_id"] in wanted]
        if not rows:
            raise SystemExit(f"none of the {len(wanted)} ids in {args.probe_ids} is in {args.items}")
    stem = _stem(items_path)
    model_slug = args.model.replace("-", "_")

    if args.lenient and args.original_prompt:
        raise SystemExit("--lenient and --original-prompt contradict each other")
    lenient = args.lenient or (final and not args.original_prompt)
    try:
        kit: Kit = load_kit(lenient)
    except KitError as exc:
        raise SystemExit(f"⛔ {exc}") from exc
    tool = kit.tool_for(spec)
    tool_sha = tool_schema_sha(tool)
    if uses_structured_output(spec):
        problems = structured_output_problems(tool["function"]["parameters"])
        if problems:     # load_kit already refuses this; kept beside the send for the reader
            raise SystemExit(f"⛔ the extraction schema cannot be sent as structured output: {problems[:5]}")
    config = {"items": args.items, "items_sha256": items_sha, "model": args.model,
              "model_id": spec.model_id, "gen_sub": gen_sub.name, "judge_sub": judge_sub.name,
              "version": VERSION, "extract_prompt_sha256": kit.prompts[3],
              "judge_prompt_sha256": {"SGD": kit.sgd.prompt_sha256, "SGO": kit.sgo.prompt_sha256},
              "schema_sha12": tool_sha, "cache_dir": cache_dir.name, "tag": args.tag,
              "route": route, "answer_channel": spec.answer_channel,
              "runner": "src/summary_graph/run.py"}
    if lenient:       # only then, as the original runners: an original-judge run's settings read the same
        config["judge_prompt"] = "lenient"

    s_path = state_path(args.tag, items_path, args.model, gen_sub.name)
    state: dict[str, Any] | None = None
    if not probe and s_path.exists():
        state = json.loads(s_path.read_text(encoding="utf-8"))
        drift = {k: (state["config"].get(k), v) for k, v in config.items() if state["config"].get(k) != v}
        if drift:
            raise SystemExit(f"⛔ this run's state disagrees with the invocation -- refusing: {drift}")

    # the clients, and the key, before anything is hydrated or written
    clients = _build_clients(spec, cache_dir=cache_dir,
                             daily_budget=None if api_route else args.daily_budget,
                             workers=args.workers, guard=guard, time_limit=time_limit)
    try:
        _ = clients[0].api_key
    except Exception as exc:  # noqa: BLE001 (a missing key, said plainly before any call)
        raise SystemExit(f"⛔ no usable API key for {args.model}: {exc}") from exc

    try:
        hydrated, text_note = _load_texts(rows, items_path, text_from, spec)
    except (FB.FinalBenchmarkError, media.MediaError) as exc:
        raise SystemExit(f"⛔ {exc}") from exc

    now = time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())
    sidecar: Path | None = None
    leg_entry = -1          # this leg's position in the state's api_usage.by_leg (API routes)
    if not probe:
        if state is None:
            now = _claim_launch()
            state = {"launched_utc": now, "legs": [now], "config": config}
        else:
            state["legs"].append(now)
        # which judges this leg asks, on which channel; the report reads them
        state.setdefault("judge_by_leg", []).append(
            {"leg_utc": now, "judges": judges, "route": route, "answer_channel": spec.answer_channel})
        # where the run's own cache is (relative to the repository when it is inside it): the report's
        # one-to-one check reads it
        state["cache_path"] = _show(cache_dir)
        if guard is not None:
            # this leg's spend entry, addressed by position (two legs can start within one second)
            spend = state.setdefault("api_usage", {"fresh": {"cost_usd": 0.0}, "by_leg": []})
            spend["by_leg"].append({"leg_utc": now, "fresh_cost_usd": 0.0,
                                    "spent_before_usd": round(guard.already_spent_usd, 6),
                                    "cap_usd": guard.cap_usd})
            leg_entry = len(spend["by_leg"]) - 1
        _write_state(s_path, state)
        launch_id = state["launched_utc"].replace("-", "").replace(":", "")
        store = store_path(args.tag, items_path, args.model, gen_sub.name)
        rejects = GRAPHS_DIR / f"graphs_rejected_summarygraph_{stem}_{model_slug}_{gen_sub.name}_{args.tag}.jsonl"
        if args.reasoning_dir:
            sidecar = (_repo_path(args.reasoning_dir)
                       / f"reasoning_{launch_id}_summarygraph_{stem}_{gen_sub.name}_{args.tag}.jsonl")
        print(f"run {launch_id} (leg {len(state['legs'])}) · store {_show(store)} · state {_show(s_path)}")
    else:
        store = rejects = None
        if args.probe_out:
            store = _repo_path(args.probe_out)
            if not store.name.startswith("graphs_"):
                raise SystemExit("--probe-out must be named graphs_*.jsonl (gitignored by that prefix)")
            rejects = store.with_name(store.stem + "_rejected.jsonl")
        print(f"PROBE: {len(rows)} item(s); writes nothing but {cache_dir.name}/"
              + (f" and {args.probe_out}" if args.probe_out else ""))
    channel = (f"structured output ({'text.format' if route == 'openai' else 'output_config.format'}; "
               f"the strict one-key schema)"
               if uses_structured_output(spec) else f"tool_choice {gen_sub.tool_choice}")
    print(f"graphs AND verdicts: {args.model} ({spec.model_id}) via the {route} route, {channel}", flush=True)
    print(f"extraction {gen_sub.name} · judges {judge_sub.name} · prompt {kit.prompts[3][:12]} · schema "
          f"{tool_sha} · {len(rows)} items from {args.items} (sha {items_sha[:12]})", flush=True)
    print(f"judges asked: {' + '.join(judges)}"
          + ("" if len(judges) == 2 else " only (the other is NOT asked; verdicts already made are kept)"),
          flush=True)
    print(f"judges' prompt: {'LENIENT + LIST' if lenient else 'ORIGINAL'} · SGD "
          f"{kit.sgd.prompt_sha256[:12]} · SGO {kit.sgo.prompt_sha256[:12]}", flush=True)
    print(f"per-call time limit: {time_limit:.0f} s, on the clock -- a call still unanswered then is SKIPPED "
          f"as missing data" if time_limit else "per-call time limit: none", flush=True)
    if guard is not None:
        print(f"spend cap: ${guard.cap_usd:.2f} for the whole run · already spent by earlier processes "
              f"${guard.already_spent_usd:.4f} · left ${guard.remaining_usd:.4f}", flush=True)
    if text_note:
        print(text_note, flush=True)

    # statements already judged in this run's store keep their verdicts; everything else (a failed graph,
    # a verdict skipped at the time limit) is asked again -- from the cache where the cache has it
    reuse: dict[str, dict[str, Any]] = {}
    if store is not None and store.exists():
        for row in read_jsonl(store):
            keys = [row.get("extract_key"), *(row.get("judge_keys") or {}).values()]
            if "verdicts" in row and all(k and (cache_dir / k[:2] / f"{k}.json").exists() for k in keys):
                reuse[row["item_id"]] = row
        print(f"{len(reuse)} statement(s) already judged in this run: kept as they are", flush=True)

    def reused(row: dict[str, Any], it: dict[str, Any]) -> dict[str, Any]:
        """A statement this run already judged, kept as it is. Its reasoning is re-read from the cache
        when a sidecar is written, so the sidecar (rewritten every leg) stays whole across legs."""
        chs = []
        if sidecar is not None:
            for stage, key in (("extract", row["extract_key"]), *row["judge_keys"].items()):
                if not key:
                    continue
                entry = json.loads((cache_dir / key[:2] / f"{key}.json").read_text(encoding="utf-8"))
                found = _chain(stage, it, entry.get("response") or {},
                               None if stage == "extract" else row["verdicts"][stage])
                if found:
                    chs.append(found)
        return {"failed": None, "cached": True, "record": row, "chains": chs,
                "gjson": json.dumps(row["graph"], indent=2, ensure_ascii=False)}

    def handle(c: Any, it: dict[str, Any]) -> dict[str, Any]:
        row = reuse.get(it["item_id"])
        return reused(row, it) if row is not None else process(c, it)

    def process(c: Any, it: dict[str, Any]) -> dict[str, Any]:
        """One statement's calls on client ``c``: the graph, then the judges asked.

        DailyQuotaExhausted (incl. SpendCapReached) / FatalAPIError propagate and stop the leg. Any other
        ClientError comes back as a failed record of one kind, never summed (see the module docstring)."""
        iid = it["item_id"]

        def failed(exc: ClientError, kind: str, where: str, **extra: Any) -> dict[str, Any]:
            return {"failed": f"{where}: {exc}", "kind": kind, "record": {
                "item_id": iid, "benchmark": it["benchmark"], "gold": it["gold_3class"],
                "failed": f"{where}: {exc}"[:300], "failure_kind": kind, **extra}}

        try:
            graph, gres, envelope = generate_graph(c, gen_sub, tool, kit.prompts, it)
        except (DailyQuotaExhausted, FatalAPIError):
            raise
        except Refused as exc:
            return failed(exc, "refusal", "generation", refused_key=exc.cache_key)
        except ClientError as exc:
            kind = ("time_limit" if isinstance(exc, ItemTimeLimitExceeded)
                    else "no_graph" if "no usable summary graph" in str(exc) else "transport")
            return failed(exc, kind, "generation")
        gjson = json.dumps(graph, indent=2, ensure_ascii=False)
        fp = sha256(gjson)[:12]
        chains = [x for x in [_chain("extract", it, gres.body or {}, None)] if x]
        verdicts: dict[str, str] = {}
        judge_keys: dict[str, str | None] = {}
        judge_usage: dict[str, dict[str, Any]] = {}
        cached = [gres.from_cache]
        for name, pset, cond in (("SGD", kit.sgd, kit.cond[0]), ("SGO", kit.sgo, kit.cond[1])):
            if name not in judges:
                continue
            kw: dict[str, Any] = dict(graph=gjson, candidate=it["candidate"], query=it.get("query"))
            if name == "SGD":
                kw["evidence"] = it["evidence"]
            try:
                res, parsed, _ = _call_with_truncation_retry(
                    c, item_id=f"{iid}#{kit.judge_tag}:{fp}", messages=pset.render(**kw),
                    condition=cond, sub_condition=judge_sub.name,
                    prompt_sha256=pset.prompt_sha256, sub=judge_sub)
            except (DailyQuotaExhausted, FatalAPIError):
                raise
            except ItemTimeLimitExceeded as exc:
                # time limit: this verdict is missing data; the graph and the other judge stand. Its key is None,
                # so the next leg asks this judge again (and only it).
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
            chains += [x for x in [_chain(name, it, res.body or {}, parsed.verdict)] if x]
        return {"failed": None, "chains": chains, "cached": all(cached), "gjson": gjson, "record": {
            "item_id": iid, "benchmark": it["benchmark"], "gold": it["gold_3class"],
            "evidence_chars": it["evidence_chars"], "verdicts": verdicts,
            "graph_fp": fp, "graph_chars": len(gjson),
            "check": kit.check(graph, it["evidence"]),
            "graph": graph, "extract_key": gres.cache_key, "judge_keys": judge_keys,
            "envelope": envelope, "generation_usage": _usage(gres.body or {}),
            "judge_usage": judge_usage, "version": VERSION, "sub": gen_sub.name,
            "judge_sub": judge_sub.name, "extract_prompt_sha": kit.prompts[3],
            "model": args.model, "judge_model": spec.key, "judge_tool_choice": judge_sub.tool_choice,
            "route": route, "answer_channel": spec.answer_channel}}

    # --workers > 1: src.run's pattern. One client per worker thread; every statement is submitted
    # up front (grouped by document), and the loop below waits on each statement's future in item
    # order, so the output, the store and the five-failures stop see exactly a sequential run's sequence.
    reject_lock = threading.Lock()
    sequential = _Client(clients[0], rejects, reject_lock)
    executor: ThreadPoolExecutor | None = None
    futures: list[Future] | None = None
    stop_evt = threading.Event()
    first_stop: list[BaseException] = []
    if args.workers > 1:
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

        executor = ThreadPoolExecutor(max_workers=args.workers, thread_name_prefix="sg", initializer=assign)
        futures = submit_grouped(executor, rows, hydrated, task)
        print(f"{args.workers} workers, one client each"
              + (", sharing one spend cap and the route's rate gate" if api_route else ""), flush=True)

    records: list[dict[str, Any]] = []
    chains: list[dict[str, Any]] = []
    failures = 0
    stop: str | None = None

    def record_spend(report: dict[str, Any] | None = None) -> None:
        """This half's fresh dollars into the state: per leg, and summed over legs in the shape
        ``src.api_limits.spent_in_manifests`` reads (``api_usage.fresh.cost_usd``)."""
        if guard is None or state is None:
            return
        usage = state["api_usage"]
        entry = usage["by_leg"][leg_entry]
        entry["fresh_cost_usd"] = round(guard.spent_here_usd, 6)
        if report is not None:
            entry["report"] = report
        usage["fresh"] = {"cost_usd": round(sum(e.get("fresh_cost_usd") or 0.0 for e in usage["by_leg"]), 6)}
        _write_state(s_path, state)

    def flush() -> None:
        if store is not None:
            _write_jsonl(store, records)
        if sidecar is not None:
            _write_jsonl(sidecar, chains)
        record_spend()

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
                if failures >= MAX_CONSECUTIVE_FAILURES:
                    stop = f"{failures} consecutive generation failures"
                    break
                continue
            failures = 0
            rec = out["record"]
            records.append(rec)
            chains.extend(out.get("chains") or [])
            mark = "c" if out["cached"] else " "
            print(f"  [{n:3d}]{mark}{iid:44s} gold {(it['gold_3class'] or 'binary-only'):13s} "
                  f"SGD {rec['verdicts'].get('SGD', 'not asked'):13s} "
                  f"SGO {rec['verdicts'].get('SGO', 'not asked'):13s} graph {len(out['gjson']):6,} ch · "
                  f"{rec['envelope']}", flush=True)
            if n % FLUSH_EVERY == 0:
                flush()
    except SpendCapReached as exc:
        stop = f"SPEND CAP reached (a clean stop): {exc}"
    except DailyQuotaExhausted as exc:
        stop = f"daily allowance spent: {exc}"
    except FatalAPIError as exc:
        stop = f"FATAL API error (not retried): {exc}"
    finally:
        if executor is not None:
            stop_evt.set()           # queued statements return at once; in-flight calls finish
            executor.shutdown(wait=True, cancel_futures=True)
        flush()

    lead = clients[0]
    if hasattr(lead, "merge_api_usage_from") and len(clients) > 1:
        lead.merge_api_usage_from(clients[1:])
    report = lead.api_usage_report() if hasattr(lead, "api_usage_report") else None
    record_spend(report)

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
    if guard is not None:
        print(f"spend: ${guard.spent_here_usd:.4f} this leg · ${guard.spent_usd:.4f} for the run so far "
              f"(cap ${guard.cap_usd:.2f})")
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
        print("Resume with the SAME line" + (" (--spent-usd now counts this leg)" if guard is not None else "")
              + ":\n  " + _resume_line(argv, guard))
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
