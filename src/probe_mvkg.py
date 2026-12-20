"""Probe condition MGN on a few named statements, through src.run's own pieces, in a fresh cache.

    python -m src.probe_mvkg --mvkg-graphs results/graphs/graphs_mvkg_test2.jsonl \\
        --cache-dir cache_probe_mvkg_sonnet55_run1 \\
        --item-id cap:en-val-71 --item-id cap:en-val-101 --item-id cap:en-tst-344
    python -m src.probe_mvkg ... --dry-run      # build and check every prompt; no call

Why a probe and not src.run: the two test papers MVKG extracted first are in the full benchmark only, where
src.run refuses the Claude Code CLI — rightly: the paper reports the big pilot. That refusal is not
worked around here. Probes (``src.probe_*``) are not guarded by that refusal, so this one keeps itself small: at
most :data:`MAX_STATEMENTS` statements, each named by id, its own fresh cache, and nothing written to
``results/predictions/`` or ``manifest/``.

Everything it sends is built by what src.run uses for condition MGN: the texts checked against the committed
digests (``final_benchmark.check_runner_texts``), the store join (``mvkg.graphs_for``), the request
(``mvkg.judge_request``: prompt + ``#mg:`` cache id), the document-cache prefix and grouping
(``run.document_prefix`` / ``run.submit_by_document``), the clients (``run._client_for`` / ``run._worker_clients``,
with the per-statement time limit), the call with its truncation retry (``run._call_with_truncation_retry``) and
the parse inside it. Before any call it checks that each prompt carries the document (and how many pictures go
with it), the graph, the question when there is one, and the statement.

Its report, ``results/probes/probe_mvkg_<UTC>.json``, holds ids, verdicts, counts and token usage — no text. Three
statements say nothing about accuracy; the report draws no conclusion from the verdicts.
"""

from __future__ import annotations

import argparse
import json
import logging
import sys
import threading
from concurrent.futures import CancelledError, ThreadPoolExecutor
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Final

from src import final_benchmark as FB
from src import media
from src import run as R
from src.artifacts import configure_console, read_items, sha256_file, sidecar_path, verify_sha256, write_text_retry
from src.client import ClientError, DailyQuotaExhausted, FatalAPIError, ItemTimeLimitExceeded
from src.hydrate import hydrate
from src.loaders import cap_markdown
from src.models import PaidEndpointRefused, assert_free, get_model
from src.mvkg import (MVKG_CONDITION, MVKG_SYSTEM_FILE, MVKG_USER_FILE, TRIM_SHA, MvkgError, MvkgStore,
                      cached_through, graphs_for, judge_request, load_mvkg_judge_prompts, provenance)
from src.paths import FINAL_BENCHMARK_ITEMS, SHARED_CACHE_DIR, resolve_cache_dir

logger = logging.getLogger(__name__)

#: A probe, not a run: never more statements than this.
MAX_STATEMENTS: Final[int] = 6
PROBES_DIR: Final[Path] = Path("results/probes")
#: The account fields the report keeps (no email: the plan and org say which seat).
_REPORT_AUTH_FIELDS: Final[tuple[str, ...]] = ("subscriptionType", "orgName", "authMethod", "apiProvider",
                                               "loggedIn")


class ProbeError(RuntimeError):
    """Stops the probe before any call."""


def _user_text(messages: list[dict[str, Any]]) -> str:
    users = [m["content"] for m in messages if m.get("role") == "user"]
    if len(users) != 1 or not isinstance(users[0], str):
        raise ProbeError("expected one user turn of plain text")
    return users[0]


def prompt_checks(item: dict[str, Any], graph_text: str, messages: list[dict[str, Any]], spec: Any) -> dict[str, Any]:
    """What one prompt carries, checked before any call. Raises unless it holds the document, the graph, the
    question (when the statement has one) and the statement, and every picture the document links is planned."""
    user = _user_text(messages)
    query = item.get("query")
    links = len(cap_markdown.IMAGE_LINK.findall(item["evidence"] or ""))
    plan = media.plan(messages)
    if plan is not None:
        media.require_support(spec)
    checks = {
        "document": bool(item["evidence"]) and item["evidence"] in user,
        "graph": graph_text in user,
        "question": (query in user and "QUERY:" in user) if query and query.strip() else ("QUERY:" not in user),
        "statement": bool(item["candidate"]) and item["candidate"] in user,
        "picture_links_in_document": links,
        "pictures_planned": plan.n_pictures if plan is not None else 0,
        "images_sent": plan.n_images if plan is not None else 0,
    }
    failed = [k for k in ("document", "graph", "question", "statement") if not checks[k]]
    if failed or checks["pictures_planned"] != links:
        raise ProbeError(f"{item['item_id']}: the prompt does not carry {failed or 'every picture'} "
                         f"(links {links}, planned {checks['pictures_planned']})")
    return checks


def check_cache_holds_only(cache_root: Path, call_item_ids: set[str]) -> int:
    """What makes ``--resume`` a read-back and not a way to grow one cache past :data:`MAX_STATEMENTS`: every
    entry already in the cache must be one of this invocation's requests (its ``#media:`` suffix aside). Returns how
    many entries there are; raises naming the first foreign one."""
    n = 0
    for path in sorted(cache_root.rglob("*.json")) if cache_root.is_dir() else []:
        if path.name.startswith("._"):
            continue
        n += 1
        try:
            item_id = json.loads(path.read_text(encoding="utf-8")).get("item_id") or ""
        except (OSError, ValueError):
            raise ProbeError(f"{path} is not a cache entry this probe can read") from None
        if item_id.split(media.MEDIA_TAG)[0] not in call_item_ids:
            raise ProbeError(f"{cache_root} holds an answer for another request ({item_id!r}): --resume only reads "
                             f"back this probe's own statements, so one probe cache never holds more than "
                             f"{MAX_STATEMENTS}. Use a fresh --cache-dir.")
    return n


def _usage(body: dict[str, Any]) -> dict[str, Any]:
    usage = body.get("usage") if isinstance(body, dict) else None
    usage = usage if isinstance(usage, dict) else {}
    keys = ("input_tokens", "cache_read_input_tokens", "cache_creation_input_tokens", "output_tokens")
    out = {k: usage.get(k) for k in keys if k in usage}
    ints = [usage.get(k) for k in keys[:3] if isinstance(usage.get(k), int)]
    out["prompt_tokens_total"] = sum(ints) if ints else None
    return out


def _cache_entry(client: Any, cache_key: str) -> dict[str, Any]:
    path = client._cache_path(cache_key)
    return json.loads(path.read_text(encoding="utf-8")) if path.is_file() else {}


def _served_models(entry: dict[str, Any]) -> list[str]:
    raw = entry.get("cli_raw")
    usage = raw.get("modelUsage") if isinstance(raw, dict) else None
    return sorted(usage) if isinstance(usage, dict) else []


def run_probe(*, item_ids: list[str], mvkg_graphs: Path, cache_dir: Path, items_path: Path,
              model: str = "claude-sonnet-5-5-cc", sub_condition: str = "effort_high", workers: int = 5,
              text_from: Path | None = None, out: Path | None = None, dry_run: bool = False,
              resume: bool = False, now: datetime | None = None) -> dict[str, Any]:
    now = now or datetime.now(timezone.utc)
    if not item_ids or len(item_ids) > MAX_STATEMENTS or len(set(item_ids)) != len(item_ids):
        raise ProbeError(f"name between 1 and {MAX_STATEMENTS} distinct statements with --item-id (a probe, "
                         f"not a run)")
    spec = get_model(model)
    sub = spec.sub(sub_condition)
    if spec.provider_api != "claude_cli":
        raise ProbeError(f"this probe drives the Claude Code CLI route only; {spec.key} is "
                         f"{spec.provider_api!r}")
    try:
        assert_free(spec, allow_paid=False)
    except PaidEndpointRefused as exc:
        raise ProbeError(str(exc)) from None
    cap = R.MAX_WORKERS_BY_ROUTE[spec.provider_api] if spec.max_workers is None else spec.max_workers
    if not 1 <= workers <= cap:
        raise ProbeError(f"--workers must be between 1 and {cap} for {spec.key}")
    cache_root = resolve_cache_dir(cache_dir)
    if cache_root.resolve() == Path(SHARED_CACHE_DIR).resolve():
        raise ProbeError("never the SHARED cache/: give the probe its own fresh --cache-dir")
    if cache_root.is_dir() and any(cache_root.iterdir()) and not resume and not dry_run:
        raise ProbeError(f"{cache_root} already holds entries: a probe gets a FRESH cache (pass --resume only to "
                         f"read back this probe's own answers)")

    # the statements, their texts checked against the committed digests
    if sidecar_path(items_path).exists() and not verify_sha256(items_path):
        raise ProbeError(f"{items_path} does not match its .sha256 sidecar")
    wanted = set(item_ids)
    items = [i for i in read_items(items_path) if i["item_id"] in wanted]
    missing = sorted(wanted - {i["item_id"] for i in items})
    if missing:
        raise ProbeError(f"not in {items_path}: {missing}")
    if text_from is not None:
        hydrated = FB.texts_from_file(text_from, items)
        media.set_image_root(text_from.parent)
    else:
        hydrated = hydrate(items)
    text_line = FB.check_runner_texts(items_path, hydrated, spec,
                                      image_root=text_from.parent if text_from is not None else None)

    # the graphs and the requests, exactly as src.run builds them
    store = MvkgStore(mvkg_graphs).load()
    by_item, unmapped = graphs_for(hydrated, store)
    if unmapped:
        raise ProbeError(f"no MVKG graph for {unmapped}: map their documents first (never judged without one)")
    prompts = load_mvkg_judge_prompts()
    caches_documents = R.opens_with_document(prompts.user_template)
    prepared: list[dict[str, Any]] = []
    for item in hydrated:
        graph = by_item[item["item_id"]]
        messages, call_item_id = judge_request(item, graph, prompts)
        prepared.append({
            "item": item, "graph": graph, "messages": messages, "call_item_id": call_item_id,
            "item_id": item["item_id"],
            "cache_prefix": (R.document_prefix(messages, cached_through(graph)) if caches_documents else None),
            "checks": prompt_checks(item, graph.graph, messages, spec)})
    if resume and not dry_run:
        check_cache_holds_only(cache_root, {p["call_item_id"] for p in prepared})

    report: dict[str, Any] = {
        "probe": f"probe_mvkg_{now.strftime('%Y%m%dT%H%M%SZ')}",
        "condition": MVKG_CONDITION, "model_key": spec.key, "model_id": spec.model_id,
        "sub_condition": sub.name, "prompt_sha256": prompts.prompt_sha256,
        "prompt_files": [MVKG_SYSTEM_FILE, MVKG_USER_FILE], "trim_sha": TRIM_SHA,
        "items_path": str(items_path), "items_sha256": sha256_file(items_path), "texts": text_line,
        "cache_dir": str(cache_root), "workers": workers, "document_cache": caches_documents,
        "mvkg": provenance(store, by_item, prompt_sha256=prompts.prompt_sha256),
        "dry_run": dry_run, "statements": [],
        "note": "a probe of the run path, not a result: three statements say nothing about accuracy",
    }
    if dry_run:
        for prep in prepared:
            report["statements"].append(_row(prep, None, None))
        return _finish(report, out)

    # the Claude Code CLI's own gate, as src.run makes it (raises before any call on a logged-out or API-key CLI)
    from src.client_claude_cli import (assert_usable_subscription, claude_auth_status, claude_cli_version,
                                       resolve_claude_binary)

    binary = resolve_claude_binary()
    version = claude_cli_version(binary) or "unknown"
    status = claude_auth_status(binary) or {}
    warnings = assert_usable_subscription(status)
    full_auth = {k: status.get(k) for k in ("email", *_REPORT_AUTH_FIELDS, "orgId") if status.get(k) is not None}
    report["cli_auth"] = {**{k: status.get(k) for k in _REPORT_AUTH_FIELDS if status.get(k) is not None},
                          "cli_version": version}
    report["cli_auth_warnings"] = warnings

    client = R._client_for(spec, cache_dir=cache_dir, daily_budget=None, account_label=R._account_label(full_auth))
    client.item_time_limit_s = spec.item_time_limit_s
    n_workers = min(workers, len(prepared))
    worker_clients = R._worker_clients(spec, cache_dir=cache_dir, daily_budget=None, workers=n_workers,
                                       min_interval_s=client.min_interval_s,
                                       account_label=R._account_label(full_auth))
    for worker in worker_clients:
        worker.item_time_limit_s = spec.item_time_limit_s
    local, pool, lock = threading.local(), list(worker_clients), threading.Lock()

    def _assign() -> None:
        with lock:
            local.client = pool.pop()

    def _fetch(prep: dict[str, Any]) -> tuple[Any, Any, int, Any]:
        result, parsed, truncations = R._call_with_truncation_retry(
            local.client, item_id=prep["call_item_id"], messages=prep["messages"], condition=MVKG_CONDITION,
            sub_condition=sub.name, prompt_sha256=prompts.prompt_sha256, sub=sub,
            cache_prefix=prep["cache_prefix"])
        return result, parsed, truncations, local.client

    stopped: str | None = None
    with ThreadPoolExecutor(max_workers=n_workers, thread_name_prefix="probe", initializer=_assign) as executor:
        futures = R.submit_by_document(executor, prepared, _fetch)
        for prep, future in zip(prepared, futures):
            try:
                result, parsed, truncations, used = future.result()
            except CancelledError:
                report["statements"].append(_row(prep, None, None, error="not sent: the probe stopped first"))
                continue
            except (DailyQuotaExhausted, FatalAPIError) as exc:
                stopped = f"{type(exc).__name__}: {str(exc)[:300]}"
                report["statements"].append(_row(prep, None, None, error=stopped))
                for other in futures:
                    other.cancel()
                continue
            except (ItemTimeLimitExceeded, ClientError) as exc:
                report["statements"].append(_row(prep, None, None, error=f"{type(exc).__name__}: {str(exc)[:300]}"))
                continue
            except Exception as exc:  # noqa: BLE001 — recorded as this statement's error; the report is still written
                report["statements"].append(_row(prep, None, None, error=f"{type(exc).__name__}: {str(exc)[:300]}"))
                continue
            try:
                report["statements"].append(_row(prep, result, parsed, truncations=truncations,
                                                 entry=_cache_entry(used, result.cache_key)))
            except Exception as exc:  # noqa: BLE001 — the call was made and cached; say so rather than lose it
                report["statements"].append(_row(prep, None, None, error=f"answered, but the row could not be "
                                                 f"built: {type(exc).__name__}: {str(exc)[:200]}"))
    R._merge_worker_stats(client, worker_clients)
    report["cli_usage"] = client.usage_report() if hasattr(client, "usage_report") else None
    report["stopped"] = stopped
    return _finish(report, out)


def _row(prep: dict[str, Any], result: Any, parsed: Any, *, truncations: int = 0, entry: dict | None = None,
         error: str | None = None) -> dict[str, Any]:
    item, graph = prep["item"], prep["graph"]
    row: dict[str, Any] = {
        "item_id": item["item_id"], "benchmark": item["benchmark"], "document": graph.document,
        "gold_2class": FB.gold_2class(item), "mvkg_article_id": graph.article_id,
        "mvkg_extraction_hash": graph.extraction_hash, "mvkg_graph_fingerprint": graph.fingerprint,
        "graph_chars": graph.graph_chars, "evidence_chars": len(item["evidence"] or ""),
        "candidate_chars": len(item["candidate"] or ""), "query_chars": len(item.get("query") or ""),
        "call_item_id": prep["call_item_id"], "prompt_checks": prep["checks"],
    }
    if error:
        row["error"] = error
    if result is not None:
        entry = entry or {}
        row.update({
            "cache_item_id": entry.get("item_id"), "from_cache": result.from_cache,
            "attempts": result.attempts, "elapsed_s": round(result.elapsed_s or 0.0, 1),
            "verdict": parsed.verdict if parsed.ok else None, "parse_status": parsed.status,
            "failure_kind": parsed.failure_kind, "truncation_retries": truncations,
            "tokens": _usage(result.body), "images_recorded_in_cache": (entry.get("media") or {}).get("images"),
            "models_that_wrote": _served_models(entry), "effort": entry.get("effort"),
        })
    return row


def _finish(report: dict[str, Any], out: Path | None) -> dict[str, Any]:
    """Write the report: the probe's own file under results/probes/, or ``out``. A dry run writes only to ``out``
    (its checks are printed; nothing about it needs committing)."""
    path = out if out is not None else (None if report["dry_run"] else PROBES_DIR / f"{report['probe']}.json")
    if path is not None:
        write_text_retry(Path(path), json.dumps(report, indent=1, ensure_ascii=False, sort_keys=True) + "\n")
    report["report_path"] = str(path) if path is not None else "(dry run: not written; pass --out to keep it)"
    return report


def _main(argv: list[str] | None = None) -> int:
    configure_console()
    parser = argparse.ArgumentParser(prog="python -m src.probe_mvkg", description=__doc__.split("\n\n")[0])
    parser.add_argument("--item-id", action="append", dest="item_ids", required=True)
    parser.add_argument("--mvkg-graphs", type=Path, required=True)
    parser.add_argument("--cache-dir", type=Path, required=True)
    parser.add_argument("--items", type=Path, default=FINAL_BENCHMARK_ITEMS["scientific"])
    parser.add_argument("--model", default="claude-sonnet-5-5-cc")
    parser.add_argument("--sub", dest="sub_condition", default="effort_high")
    parser.add_argument("--workers", type=int, default=5)
    parser.add_argument("--text-from", type=Path, default=None)
    parser.add_argument("--out", type=Path, default=None)
    parser.add_argument("--dry-run", action="store_true")
    parser.add_argument("--resume", action="store_true")
    args = parser.parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(name)s: %(message)s")
    try:
        report = run_probe(item_ids=args.item_ids, mvkg_graphs=args.mvkg_graphs, cache_dir=args.cache_dir,
                           items_path=args.items, model=args.model, sub_condition=args.sub_condition,
                           workers=args.workers, text_from=args.text_from, out=args.out, dry_run=args.dry_run,
                           resume=args.resume)
    # a per-statement error during the calls is that statement's row (run_probe catches it), so whatever reaches
    # here was raised before any model call: the checks, the store, the texts, or the CLI's own gate (ClientError)
    except (ProbeError, MvkgError, FB.FinalBenchmarkError, media.MediaError, ClientError, KeyError) as exc:
        print(f"STOP before any model call: {exc}")
        return 2
    print(f"probe {report['probe']}: {MVKG_CONDITION} · {report['model_key']}/{report['sub_condition']} · prompt "
          f"{report['prompt_sha256'][:12]} · trim {report['trim_sha']} · cache {report['cache_dir']}")
    print(f"texts: {report['texts']}")
    for row in report["statements"]:
        checks = row["prompt_checks"]
        line = (f"  {row['item_id']:<16} article {row['mvkg_article_id']} graph {row['graph_chars']:,} ch · "
                f"doc {row['evidence_chars']:,} ch + {checks['pictures_planned']} picture(s) · question "
                f"{'yes' if row['query_chars'] else 'none'}")
        if "verdict" in row:
            t = row["tokens"]
            line += (f" -> {row['verdict'] or row['parse_status']} ({row['parse_status']}) · prompt "
                     f"{t.get('prompt_tokens_total')} tok (cache read {t.get('cache_read_input_tokens')}, write "
                     f"{t.get('cache_creation_input_tokens')}) · output {t.get('output_tokens')} · "
                     f"{row['elapsed_s']} s · images in cache {row['images_recorded_in_cache']}")
        if row.get("error"):
            line += f" -> ERROR {row['error']}"
        print(line)
    if report.get("stopped"):
        print(f"STOPPED: {report['stopped']}")
    print(f"report: {report['report_path']}")
    return 1 if report.get("stopped") or any(r.get("error") for r in report["statements"]) else 0


if __name__ == "__main__":
    sys.exit(_main())
