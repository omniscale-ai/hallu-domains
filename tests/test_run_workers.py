"""``run --workers N``: concurrent model calls on the OpenRouter and Claude subscription
routes (direct detector, and the RefChecker wrapper one whole item per worker).

What must hold, and what each test pins:

* ``--workers 1`` is the sequential loop, and ``--workers N`` writes the same rows in the
  same order — calls may finish out of order, rows may not.
* Calls really are concurrent (more than one in flight at once).
* A per-item ``ClientError`` is still a per-item ``client_error`` row; a whole-run stop
  (``DailyQuotaExhausted``) still stops the run, cancels the calls not yet sent, and
  writes no row past the stop — and once any worker hits it, calls still queued are
  not sent.
* The manifest's counters are the sum over the worker clients, and on the Claude route
  so is its token usage (``cli_usage``).
* The RefChecker wrapper takes the flag too: a worker takes a whole item —
  its dependent extraction and check calls, in order — so only separate items overlap,
  with the same rows, sidecars and stop behaviour as above.
* The flag is refused above each route's cap (4 OpenRouter, 5 Claude subscription, 50 on
  the direct Anthropic / OpenAI APIs) — or above a model's own cap where it
  sets one (50: mimo-v2-6-pro and the direct-API entries). The direct API routes are covered
  end to end in tests/test_api_routes_run.py.

No network and no dataset: the transport is stubbed at ``run._client_for`` and
``run._worker_clients``, and hydration attaches text without touching HuggingFace.
"""

from __future__ import annotations

import hashlib
import json
import threading
import time
from pathlib import Path
from typing import Any

import pytest

from src import run as run_module
from src.artifacts import write_items, write_sha256
from src.client import ClientError, ClientStats, DailyQuotaExhausted
from src.models import MODELS
from src.parse import PARSE_FAILURE

VERDICTS = ("supported", "contradicted", "not_mentioned")


def _item(n: int) -> dict[str, Any]:
    gold = VERDICTS[n % 3]
    return {
        "item_id": f"climatecheck:test:claim{n:04d}:abs{n:07d}",
        "benchmark": "climatecheck", "domain": "scientific",
        "task_type": "claim_verification", "cluster_id": f"climatecheck:claim{n:04d}.0",
        "evidence": None, "query": None, "candidate": None,
        "gold_3class": gold, "gold_binary": 0 if gold == "supported" else 1,
        "gold_label_source": "test", "strata": {}, "evidence_chars": 50,
        "candidate_chars": 27, "sample_weight": 1.0,
    }


def _verdict_for(item_id: str) -> str:
    """Deterministic per item, so two runs can be compared row for row."""
    return VERDICTS[int(hashlib.sha256(item_id.encode()).hexdigest(), 16) % 3]


def _body(item_id: str) -> dict[str, Any]:
    return {
        "choices": [{"finish_reason": "tool_calls", "message": {
            "content": "", "reasoning": f"thinking about {item_id}",
            "tool_calls": [{"type": "function", "function": {
                "name": "submit_verdict",
                "arguments": json.dumps({"verdict": _verdict_for(item_id)})}}]}}],
        "provider": "Nvidia",
        "usage": {"prompt_tokens": 1000, "completion_tokens": 300,
                  "completion_tokens_details": {"reasoning_tokens": 280}},
    }


class Shared:
    """State shared by every stub client in one test: what was called, and how many
    calls were in flight at the same moment."""

    def __init__(self, *, delay_for=None, raise_for=None) -> None:
        self.lock = threading.Lock()
        self.called: list[str] = []
        self.in_flight = 0
        self.max_in_flight = 0
        self.delay_for = delay_for or (lambda item_id: 0.0)
        self.raise_for = raise_for or {}
        #: (item id, worker thread, cache_prefix, start, end) per call: the document grouping is read off it
        self.details: list[tuple[str, str, Any, float, float]] = []


class StubClient:
    def __init__(self, shared: Shared) -> None:
        self.shared = shared
        self.stats = ClientStats()
        self.spec = MODELS["nemotron"]
        self.min_interval_s = 3.2

    def call(self, **kwargs):
        item_id = kwargs["item_id"]
        with self.shared.lock:
            self.shared.called.append(item_id)
            self.shared.in_flight += 1
            self.shared.max_in_flight = max(self.shared.max_in_flight,
                                            self.shared.in_flight)
        start = time.monotonic()
        try:
            time.sleep(self.shared.delay_for(item_id))
            exc = self.shared.raise_for.get(item_id)
            if exc is not None:
                raise exc
            self.stats.calls += 1
            self.stats.providers.add("Nvidia")

            class _R:
                pass

            result = _R()
            result.body, result.from_cache, result.item_id = _body(item_id), False, item_id
            return result
        finally:
            with self.shared.lock:
                self.shared.in_flight -= 1
                self.shared.details.append((item_id, threading.current_thread().name,
                                            kwargs.get("cache_prefix"), start, time.monotonic()))

    def evict(self, **kwargs):
        return False

    def assert_provider_constant(self):
        return None


@pytest.fixture
def workspace(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    items_path = tmp_path / "items_test.jsonl"
    write_items(items_path, [_item(n) for n in range(1, 13)])
    write_sha256(items_path)
    monkeypatch.setattr(run_module, "check_quota", lambda **_: type(
        "Q", (), {"is_free_tier": False, "daily_request_limit": 1000})())
    # each statement its own document. Statements sharing one are sent one after another on
    # one worker (the document cache), so a shared document would make these twelve a single chain.
    monkeypatch.setattr(run_module, "hydrate", lambda items: [
        {**i, "evidence": f"Global mean sea level rose 3.4 mm/yr. (abstract {i['item_id'][-7:]})",
         "candidate": "Sea level rise has stopped."} for i in items
    ])
    # Note: `manifest.write()`'s default directory was bound at definition time; patch the
    # method so nothing lands in the repo's committed `manifest/`.
    from src import manifest as manifest_module

    original_write = manifest_module.RunManifest.write
    monkeypatch.setattr(
        manifest_module.RunManifest, "write",
        lambda self, manifest_dir=tmp_path / "manifest", **kw: original_write(
            self, manifest_dir, **kw),
    )
    return items_path, tmp_path


def _invoke(workspace, monkeypatch, shared: Shared, *, workers: int, out: str,
            sub_condition: str = "reasoning_max",
            **kwargs) -> tuple[int, list[StubClient]]:
    items_path, tmp_path = workspace
    main = StubClient(shared)
    worker_stubs: list[StubClient] = []

    def fake_workers(spec, *, cache_dir, daily_budget, workers, min_interval_s,
                     **_route_kwargs):
        worker_stubs.extend(StubClient(shared) for _ in range(workers))
        return worker_stubs

    monkeypatch.setattr(run_module, "_client_for", lambda *a, **k: main)
    monkeypatch.setattr(run_module, "_worker_clients", fake_workers)
    rc = run_module.run(
        items_path=items_path, condition="A", sub_condition=sub_condition,
        limit=None, pilot=False, cache_dir=tmp_path / "cache",
        results_dir=tmp_path / out, daily_budget=950, skip_quota_check=True,
        workers=workers, **kwargs,
    )
    return rc, [main, *worker_stubs]


def _rows(tmp_path: Path, out: str) -> list[dict]:
    files = list((tmp_path / out / "predictions").glob("predictions_*.jsonl"))
    assert len(files) == 1, files
    return [json.loads(line) for line in files[0].read_text(encoding="utf-8").splitlines()
            if line.strip()]


def _reasoning(tmp_path: Path, out: str) -> list[dict]:
    files = list((tmp_path / out / "reasoning").glob("reasoning_*.jsonl"))
    assert len(files) == 1, files
    return [json.loads(line) for line in files[0].read_text(encoding="utf-8").splitlines()]


def _manifests(tmp_path: Path) -> list[dict]:
    return [json.loads(p.read_text(encoding="utf-8"))
            for p in sorted((tmp_path / "manifest").glob("*.json"))]


# --------------------------------------------------------------------------------------
def test_workers_write_the_same_rows_in_the_same_order_as_sequential(
        workspace, monkeypatch):
    _, tmp_path = workspace
    # Later items finish first, so completion order is the reverse of item order.
    delay = lambda item_id: 0.01 * (13 - int(item_id.split("claim")[1][:4]))  # noqa: E731
    rc1, _ = _invoke(workspace, monkeypatch, Shared(delay_for=delay), workers=1, out="seq")
    rc3, _ = _invoke(workspace, monkeypatch, Shared(delay_for=delay), workers=3, out="par")
    assert rc1 == rc3 == 0
    seq, par = _rows(tmp_path, "seq"), _rows(tmp_path, "par")
    assert [r["item_id"] for r in par] == [_item(n)["item_id"] for n in range(1, 13)]
    assert par == seq
    assert _reasoning(tmp_path, "par") == _reasoning(tmp_path, "seq")


def test_calls_really_overlap(workspace, monkeypatch):
    shared = Shared(delay_for=lambda _: 0.05)
    rc, _ = _invoke(workspace, monkeypatch, shared, workers=3, out="par")
    assert rc == 0
    assert shared.max_in_flight >= 2
    assert shared.max_in_flight <= 3


def test_sequential_never_overlaps(workspace, monkeypatch):
    shared = Shared(delay_for=lambda _: 0.01)
    rc, clients = _invoke(workspace, monkeypatch, shared, workers=1, out="seq")
    assert rc == 0
    assert shared.max_in_flight == 1
    assert len(clients) == 1            # no worker clients were built at all


def test_a_per_item_client_error_is_still_a_per_item_row(workspace, monkeypatch):
    _, tmp_path = workspace
    bad = _item(3)["item_id"]
    shared = Shared(raise_for={bad: ClientError("timed out 2x")})
    rc, _ = _invoke(workspace, monkeypatch, shared, workers=3, out="par")
    assert rc == 0
    rows = _rows(tmp_path, "par")
    assert len(rows) == 12
    assert rows[2]["item_id"] == bad
    assert rows[2]["pred_3class"] == PARSE_FAILURE
    assert rows[2]["parse_status"] == "client_error"
    assert all(r["pred_3class"] != PARSE_FAILURE for i, r in enumerate(rows) if i != 2)


def test_a_whole_run_stop_stops_cancels_and_writes_nothing_past_it(
        workspace, monkeypatch):
    _, tmp_path = workspace
    stop_at = _item(4)["item_id"]
    shared = Shared(delay_for=lambda _: 0.05,
                    raise_for={stop_at: DailyQuotaExhausted("simulated: budget spent")})
    rc, _ = _invoke(workspace, monkeypatch, shared, workers=2, out="par")
    assert rc == 1
    rows = _rows(tmp_path, "par")
    assert [r["item_id"] for r in rows] == [_item(n)["item_id"] for n in (1, 2, 3)]
    # Calls still queued at the stop were cancelled, never sent.
    assert len(shared.called) < 12


def test_manifest_counters_are_the_sum_over_workers(workspace, monkeypatch):
    _, tmp_path = workspace
    rc, clients = _invoke(workspace, monkeypatch, Shared(), workers=3, out="par")
    assert rc == 0
    manifest = _manifests(tmp_path)[-1]
    assert manifest["n_calls"] == 12 == sum(c.stats.calls for c in clients[1:])
    assert manifest["providers_observed"] == ["Nvidia"]
    assert any(note.startswith("workers=3") for note in manifest["notes"])


def test_a_sequential_manifest_carries_no_workers_note(workspace, monkeypatch):
    _, tmp_path = workspace
    rc, _ = _invoke(workspace, monkeypatch, Shared(), workers=1, out="seq")
    assert rc == 0
    assert not any("workers" in note for note in _manifests(tmp_path)[-1]["notes"])


@pytest.mark.parametrize("workers", [0, run_module.MAX_WORKERS + 1])
def test_out_of_range_workers_are_refused(workspace, monkeypatch, workers):
    shared = Shared()
    rc, _ = _invoke(workspace, monkeypatch, shared, workers=workers, out="x")
    assert rc == 1
    assert shared.called == []


# --------------------------------------------------------------------------------------
# The RefChecker wrapper under --workers. One item is several dependent calls
# (extraction, then the checks), so a worker takes a whole item and only separate items
# overlap. `score_item` is stubbed: what is pinned is the loop around it.
def _rc_outcome(item_id: str):
    from src.refchecker import CallRecord, ItemOutcome

    def call(stage: str, index: int | None) -> CallRecord:
        return CallRecord(stage=stage, index=index, from_cache=False, finish_reason="stop",
                          provider="Nvidia", truncated=False, prompt_tokens=100,
                          completion_tokens=20, reasoning_tokens=None,
                          reasoning=f"{stage} chain for {item_id}")

    return ItemOutcome(item_id=item_id, pred_3class=_verdict_for(item_id),
                       parse_status="tool_call", n_triplets=1,
                       label_counts={"Entailment": 1},
                       calls=[call("extract", None), call("check", 0)],
                       triplets=[("s", "p", item_id)], triplet_labels=["Entailment"])


def _rc_invoke(workspace, monkeypatch, shared: Shared, *, workers: int, out: str,
               model: str = "nemotron", sub_condition: str = "reasoning_max"):
    """`_invoke` for --detector refchecker. Also returns which client scored each item."""
    items_path, tmp_path = workspace
    main = StubClient(shared)
    worker_stubs: list[StubClient] = []
    scored_by: dict[str, int] = {}

    def fake_workers(spec, *, cache_dir, daily_budget, workers, min_interval_s,
                     **_route_kwargs):
        worker_stubs.extend(StubClient(shared) for _ in range(workers))
        return worker_stubs

    def fake_score_item(client, *, item, sub, prompts, config, condition, aids=None):
        item_id = item["item_id"]
        with shared.lock:
            shared.called.append(item_id)
            scored_by[item_id] = id(client)
            shared.in_flight += 1
            shared.max_in_flight = max(shared.max_in_flight, shared.in_flight)
        try:
            time.sleep(shared.delay_for(item_id))
            exc = shared.raise_for.get(item_id)
            if exc is not None:
                raise exc
            client.stats.calls += 2
            client.stats.providers.add("Nvidia")
            return _rc_outcome(item_id)
        finally:
            with shared.lock:
                shared.in_flight -= 1

    monkeypatch.setattr(run_module, "_client_for", lambda *a, **k: main)
    monkeypatch.setattr(run_module, "_worker_clients", fake_workers)
    monkeypatch.setattr(run_module, "score_item", fake_score_item)
    rc = run_module.run(
        items_path=items_path, condition="RC", sub_condition=sub_condition,
        limit=None, pilot=False, cache_dir=tmp_path / "cache",
        results_dir=tmp_path / out, daily_budget=950, skip_quota_check=True,
        detector="refchecker", workers=workers, model=model,
    )
    return rc, [main, *worker_stubs], scored_by


def _sidecar(tmp_path: Path, out: str, prefix: str) -> list[dict]:
    files = list((tmp_path / out / "reasoning").glob(f"{prefix}_*.jsonl"))
    assert len(files) == 1, files
    return [json.loads(line) for line in files[0].read_text(encoding="utf-8").splitlines()]


def test_refchecker_workers_write_the_same_rows_and_sidecars_as_sequential(
        workspace, monkeypatch):
    _, tmp_path = workspace
    # Later items finish first, so completion order is the reverse of item order.
    delay = lambda item_id: 0.01 * (13 - int(item_id.split("claim")[1][:4]))  # noqa: E731
    rc1, _, _ = _rc_invoke(workspace, monkeypatch, Shared(delay_for=delay), workers=1,
                           out="seq")
    rc3, _, _ = _rc_invoke(workspace, monkeypatch, Shared(delay_for=delay), workers=3,
                           out="par")
    assert rc1 == rc3 == 0
    seq, par = _rows(tmp_path, "seq"), _rows(tmp_path, "par")
    assert [r["item_id"] for r in par] == [_item(n)["item_id"] for n in range(1, 13)]
    assert par == seq
    assert _sidecar(tmp_path, "par", "claims") == _sidecar(tmp_path, "seq", "claims")
    assert _sidecar(tmp_path, "par", "reasoning") == _sidecar(tmp_path, "seq", "reasoning")


def test_refchecker_items_overlap_each_whole_on_a_worker_client(workspace, monkeypatch):
    shared = Shared(delay_for=lambda _: 0.05)
    rc, clients, scored_by = _rc_invoke(workspace, monkeypatch, shared, workers=3,
                                        out="par")
    assert rc == 0
    assert 2 <= shared.max_in_flight <= 3
    assert len(scored_by) == 12
    assert set(scored_by.values()) <= {id(c) for c in clients[1:]}   # never the main client


def test_a_refchecker_client_error_is_still_a_per_item_row_under_workers(
        workspace, monkeypatch):
    _, tmp_path = workspace
    bad = _item(3)["item_id"]
    shared = Shared(raise_for={bad: ClientError("timed out 2x")})
    rc, _, _ = _rc_invoke(workspace, monkeypatch, shared, workers=3, out="par")
    assert rc == 0
    rows = _rows(tmp_path, "par")
    assert len(rows) == 12
    assert rows[2]["item_id"] == bad and rows[2]["parse_status"] == "client_error"
    assert all(r["pred_3class"] != PARSE_FAILURE for i, r in enumerate(rows) if i != 2)


def test_a_refchecker_whole_run_stop_writes_nothing_past_it(workspace, monkeypatch):
    _, tmp_path = workspace
    stop_at = _item(4)["item_id"]
    shared = Shared(delay_for=lambda _: 0.05,
                    raise_for={stop_at: DailyQuotaExhausted("simulated: window spent")})
    rc, _, _ = _rc_invoke(workspace, monkeypatch, shared, workers=2, out="par")
    assert rc == 1
    assert [r["item_id"] for r in _rows(tmp_path, "par")] == [
        _item(n)["item_id"] for n in (1, 2, 3)]
    assert len(shared.called) < 12        # items still queued at the stop were never sent


def test_refchecker_manifest_sums_the_workers_calls(workspace, monkeypatch):
    _, tmp_path = workspace
    rc, clients, _ = _rc_invoke(workspace, monkeypatch, Shared(), workers=3, out="par")
    assert rc == 0
    manifest = _manifests(tmp_path)[-1]
    assert manifest["n_calls"] == 24 == sum(c.stats.calls for c in clients[1:])
    assert manifest["calls_per_item"] == 2.0
    assert any(note.startswith("workers=3") for note in manifest["notes"])


def test_the_wrapper_takes_five_workers_on_the_claude_route(workspace, monkeypatch):
    _, tmp_path = workspace
    shared = Shared(delay_for=lambda _: 0.05)
    rc, clients, _ = _rc_invoke(workspace, monkeypatch, shared, workers=5, out="par",
                                model="claude-sonnet-5-cc", sub_condition="effort_high")
    assert rc == 0
    assert len(clients) == 1 + 5
    assert 2 <= shared.max_in_flight <= 5
    assert [r["item_id"] for r in _rows(tmp_path, "par")] == [
        _item(n)["item_id"] for n in range(1, 13)]


def test_the_wrapper_still_honours_the_route_cap(workspace, monkeypatch):
    shared = Shared()
    rc, _, _ = _rc_invoke(workspace, monkeypatch, shared, workers=6, out="x",
                          model="claude-sonnet-5-cc", sub_condition="effort_high")
    assert rc == 1
    assert shared.called == []


def test_the_billed_anthropic_route_takes_workers_with_a_spend_cap(workspace, monkeypatch,
                                                                   capsys):
    """The billed Anthropic route takes --workers (its direct API clients are built for
    concurrent use) — but never without --max-usd, which is
    refused before anything is read or called."""
    _, tmp_path = workspace
    assert run_module.MAX_WORKERS_BY_ROUTE["anthropic"] == 50
    shared = Shared()
    rc, _ = _invoke(workspace, monkeypatch, shared, workers=2, out="nocap",
                    sub_condition="effort_high", model="claude-sonnet-5", allow_paid=True)
    assert rc == 1
    assert shared.called == []
    assert "--max-usd" in capsys.readouterr().out
    shared = Shared(delay_for=lambda _: 0.02)
    rc, clients = _invoke(workspace, monkeypatch, shared, workers=2, out="capped",
                          sub_condition="effort_high", model="claude-sonnet-5",
                          allow_paid=True, max_usd=5.0)
    assert rc == 0
    assert len(clients) == 1 + 2
    assert [r["item_id"] for r in _rows(tmp_path, "capped")] == [
        _item(n)["item_id"] for n in range(1, 13)]


def test_the_claude_subscription_route_takes_up_to_five_workers(workspace, monkeypatch):
    _, tmp_path = workspace
    assert run_module.MAX_WORKERS_BY_ROUTE["claude_cli"] == 5
    shared = Shared(delay_for=lambda _: 0.05)
    rc, clients = _invoke(workspace, monkeypatch, shared, workers=5, out="par",
                          sub_condition="effort_high", model="claude-sonnet-5-cc")
    assert rc == 0
    assert len(clients) == 1 + 5
    assert 2 <= shared.max_in_flight <= 5
    rows = _rows(tmp_path, "par")
    assert [r["item_id"] for r in rows] == [_item(n)["item_id"] for n in range(1, 13)]
    notes = _manifests(tmp_path)[-1]["notes"]
    assert any(n.startswith("workers=5") and "subscription usage window" in n
               for n in notes)


def test_six_claude_workers_are_refused(workspace, monkeypatch):
    shared = Shared()
    rc, _ = _invoke(workspace, monkeypatch, shared, workers=6, out="x",
                    sub_condition="effort_high", model="claude-sonnet-5-cc")
    assert rc == 1
    assert shared.called == []


def test_mimo_takes_up_to_fifty_workers(workspace, monkeypatch):
    """MiMo's own cap (ModelSpec.max_workers) overrides the OpenRouter route's 4."""
    _, tmp_path = workspace
    assert MODELS["mimo-v2-6-pro"].max_workers == 50
    shared = Shared(delay_for=lambda _: 0.05)
    rc, clients = _invoke(workspace, monkeypatch, shared, workers=50, out="par",
                          sub_condition="thinking_on", model="mimo-v2-6-pro",
                          allow_paid=True)
    assert rc == 0
    assert len(clients) == 1 + 50
    assert shared.max_in_flight >= 5          # past the route's cap of 4
    rows = _rows(tmp_path, "par")
    assert [r["item_id"] for r in rows] == [_item(n)["item_id"] for n in range(1, 13)]


def test_fifty_one_mimo_workers_are_refused(workspace, monkeypatch):
    shared = Shared()
    rc, _ = _invoke(workspace, monkeypatch, shared, workers=51, out="x",
                    sub_condition="thinking_on", model="mimo-v2-6-pro", allow_paid=True)
    assert rc == 1
    assert shared.called == []


def test_only_mimo_and_the_direct_api_entries_set_their_own_worker_cap():
    """The override is per model: every other entry keeps its route's cap, so Nemotron's
    free endpoint is still held to 4 (see test_out_of_range_workers_are_refused). The direct
    API entries set 50, their route's own cap, explicitly."""
    assert {k for k, s in MODELS.items() if s.max_workers is not None} == {
        "mimo-v2-6-pro", "claude-sonnet-5-5-api", "claude-opus-5-5-api", "gpt-6-luna"}
    assert all(MODELS[k].max_workers == 50 for k in
               ("claude-sonnet-5-5-api", "claude-opus-5-5-api", "gpt-6-luna"))


def test_queued_calls_are_not_sent_once_a_worker_hits_a_whole_run_stop(
        workspace, monkeypatch):
    """Item 1 is slow, so the loop waits on it while item 2 has already hit a spent
    window. Without the shared stop, the idle workers would race through items 4..12 —
    on the subscription route, one failed CLI launch each."""
    _, tmp_path = workspace
    first, stop_at = _item(1)["item_id"], _item(2)["item_id"]
    # The stop is hit at once; item 3 is still running when it is, so no worker is free
    # to start item 4 before the stop is recorded.
    shared = Shared(delay_for=lambda i: {first: 0.5, stop_at: 0.0}.get(i, 0.1),
                    raise_for={stop_at: DailyQuotaExhausted("simulated: window spent")})
    rc, _ = _invoke(workspace, monkeypatch, shared, workers=3, out="par")
    assert rc == 1
    assert [r["item_id"] for r in _rows(tmp_path, "par")] == [first]
    # Only the three calls started before the stop was seen were ever sent.
    assert set(shared.called) <= {_item(n)["item_id"] for n in (1, 2, 3)}


# --------------------------------------------------------------------------------------
def test_worker_clients_split_the_budget_and_the_rate(tmp_path):
    clients = run_module._worker_clients(
        MODELS["nemotron"], cache_dir=tmp_path / "cache", daily_budget=950, workers=3,
        min_interval_s=3.2)
    assert len(clients) == 3
    assert len({id(c) for c in clients}) == 3
    assert all(c.daily_budget == 316 for c in clients)          # 3 x 316 <= 950
    assert all(c.min_interval_s == pytest.approx(9.6) for c in clients)
    assert all(c.cache_dir == tmp_path / "cache" for c in clients)


def test_paid_openrouter_workers_keep_their_own_pacing_and_no_budget(tmp_path):
    """20 req/min and 1,000/day are OpenRouter's limits on free models only, so a paid
    model's workers are neither slowed to share the first nor given a slice of the
    second. Split, --daily-budget 950 gave 20 workers 47 calls each and would have
    stopped any run over ~900 statements."""
    clients = run_module._worker_clients(
        MODELS["mimo-v2-6-pro"], cache_dir=tmp_path / "cache", daily_budget=950,
        workers=50, min_interval_s=3.2)
    assert len({id(c) for c in clients}) == 50
    assert all(c.min_interval_s == pytest.approx(3.2) for c in clients)
    assert all(c.daily_budget is None for c in clients)


def test_only_a_paid_model_drops_the_call_budget_and_sequentially_too(tmp_path):
    paid = run_module._client_for(MODELS["mimo-v2-6-pro"], cache_dir=tmp_path / "c",
                                  daily_budget=950)
    free = run_module._client_for(MODELS["nemotron"], cache_dir=tmp_path / "c",
                                  daily_budget=950)
    assert paid.daily_budget is None
    assert free.daily_budget == 950


def test_claude_worker_clients_are_cli_clients_with_the_run_settings(tmp_path):
    from src.client_claude_cli import ClaudeCLIClient

    clients = run_module._worker_clients(
        MODELS["claude-sonnet-5-cc"], cache_dir=tmp_path / "cache", daily_budget=950,
        workers=5, min_interval_s=1.0, stop_at_utilization=0.9,
        account_label="someone · max · org")
    assert len({id(c) for c in clients}) == 5
    assert all(isinstance(c, ClaudeCLIClient) for c in clients)
    assert all(c.daily_budget is None for c in clients)     # no daily cap on this route
    assert all(c.stop_at_utilization == 0.9 for c in clients)
    assert all(c.account_label == "someone · max · org" for c in clients)
    # Undivided: the subscription has no request-rate limit to share out (see the
    # docstring); only OpenRouter's pacing is split across workers.
    assert all(c.min_interval_s == pytest.approx(1.0) for c in clients)


def test_merge_sums_claude_usage_across_workers(tmp_path):
    """Under --workers the main client makes no calls, so without the merge the
    manifest's cli_usage would read zero for a run that spent real usage."""
    from src.client_claude_cli import ClaudeCLIClient

    spec = MODELS["claude-sonnet-5-cc"]
    into, a, b = (ClaudeCLIClient(cache_dir=tmp_path / "cache", spec=spec)
                  for _ in range(3))
    a.usage["fresh"].update(calls=2, prompt_tokens=100, output_tokens=10)
    a.usage["total"].update(calls=3, prompt_tokens=150, output_tokens=15)
    b.usage["fresh"].update(calls=1, prompt_tokens=40, output_tokens=4)
    b.usage["total"].update(calls=1, prompt_tokens=40, output_tokens=4)
    a.total_cost_usd, b.total_cost_usd = 0.25, 0.5
    a.last_utilization, b.last_utilization = 0.4, 0.7
    a.limit_resets_at, a.limit_type = 1_000.0, "five_hour"
    b.limit_resets_at, b.limit_type = 2_000.0, "seven_day"
    run_module._merge_worker_stats(into, [a, b])
    report = into.usage_report()
    assert report["fresh"]["calls"] == 3
    assert report["fresh"]["prompt_tokens"] == 140
    assert report["total_including_cached"]["calls"] == 4
    assert report["total_including_cached"]["output_tokens"] == 19
    assert report["list_price_equivalent_usd_not_billed"] == pytest.approx(0.75)
    assert report["last_reported_utilization"] == 0.7
    assert report["limit_resets_at_unix"] == 2_000.0
    assert report["limit_type"] == "seven_day"


def test_merge_sums_counters_and_unions_providers():
    into = StubClient(Shared())
    a, b = StubClient(Shared()), StubClient(Shared())
    a.stats.calls, a.stats.retries, a.stats.providers = 5, 1, {"Nvidia"}
    b.stats.calls, b.stats.upstream_errors, b.stats.providers = 7, 2, {"Nvidia"}
    run_module._merge_worker_stats(into, [a, b])
    assert into.stats.calls == 12
    assert into.stats.retries == 1
    assert into.stats.upstream_errors == 2
    assert into.stats.providers == {"Nvidia"}


# -- the per-statement time limit, in the run ----------------------------------------
def test_a_time_limited_statement_is_skipped_and_the_run_goes_on(workspace, monkeypatch):
    from src.client import ItemTimeLimitExceeded

    _, tmp_path = workspace
    slow = _item(3)["item_id"]
    shared = Shared(raise_for={slow: ItemTimeLimitExceeded("simulated: past the limit")})
    rc, clients = _invoke(workspace, monkeypatch, shared, workers=3, out="par",
                          sub_condition="thinking_on", model="mimo-v2-6-pro",
                          allow_paid=True)
    assert rc == 0
    rows = {r["item_id"]: r for r in _rows(tmp_path, "par")}
    assert len(rows) == 12
    assert rows[slow]["failure_kind"] == "time_limit"
    assert rows[slow]["pred_3class"] == "parse_failure"          # missing data, not a label
    assert sum(r["failure_kind"] == "time_limit" for r in rows.values()) == 1
    assert _manifests(tmp_path)[-1]["n_time_limit_skips"] == 1
    assert all(c.item_time_limit_s == 600.0 for c in clients)    # main client + every worker


# -- the all-sent marker: start the next half while this one waits on its tail --------
@pytest.mark.parametrize("workers", [1, 3])
def test_the_all_sent_marker_is_written_before_the_last_answer_returns(
        workspace, monkeypatch, workers):
    _, tmp_path = workspace
    marker = tmp_path / "logs" / "half.all_sent"
    last = _item(12)["item_id"]
    shared = Shared(delay_for=lambda i: 0.8 if i == last else 0.05)
    rc, _ = _invoke(workspace, monkeypatch, shared, workers=workers, out=f"w{workers}",
                    all_sent_marker=marker)
    assert rc == 0
    predictions = next((tmp_path / f"w{workers}" / "predictions").glob("*.jsonl"))
    # Written when the last call was sent; the last row lands only after it returns.
    assert predictions.stat().st_mtime - marker.stat().st_mtime > 0.4
    assert marker.read_text(encoding="utf-8").split()[0] == predictions.stem[len("predictions_"):]


def test_no_marker_when_the_run_stops_before_sending_everything(workspace, monkeypatch):
    _, tmp_path = workspace
    marker = tmp_path / "logs" / "half.all_sent"
    shared = Shared(raise_for={_item(2)["item_id"]: DailyQuotaExhausted("simulated")})
    rc, _ = _invoke(workspace, monkeypatch, shared, workers=1, out="seq",
                    all_sent_marker=marker)
    assert rc == 1
    assert not marker.exists()


# -- the run-id claim: two runs of one configuration in the same second ---------------
def test_a_run_id_already_taken_is_not_reused(workspace, monkeypatch):
    """A run id is the start second plus condition and arm, so two runs of one
    configuration started in the same second mint the same id. The second must take the
    next free one, never share the first's manifest or predictions file."""
    _, tmp_path = workspace
    first, second = ("20990101T000000Z_condA_reasoning_max",
                     "20990101T000001Z_condA_reasoning_max")
    ids = iter([first, second])
    monkeypatch.setattr(run_module, "new_run_id", lambda condition, sub: next(ids))
    monkeypatch.setattr(run_module.time, "sleep", lambda seconds: None)
    taken = tmp_path / "manifest" / f"{first}.json"
    taken.parent.mkdir(parents=True, exist_ok=True)
    taken.write_text('{"run_id": "another run"}', encoding="utf-8")
    rc, _ = _invoke(workspace, monkeypatch, Shared(), workers=1, out="seq")
    assert rc == 0
    assert taken.read_text(encoding="utf-8") == '{"run_id": "another run"}'   # untouched
    assert [p.name for p in (tmp_path / "seq" / "predictions").glob("*.jsonl")] == [
        f"predictions_{second}.jsonl"]
    assert json.loads((tmp_path / "manifest" / f"{second}.json").read_text(
        encoding="utf-8"))["run_id"] == second


def test_an_exclusive_manifest_write_refuses_an_existing_id(tmp_path):
    from src.manifest import RunManifest

    manifest = RunManifest(run_id="X_condA_direct", started_utc="2099-01-01T00:00:00Z",
                           prompt_condition="A", sub_condition="direct",
                           items_path="items/x.jsonl", items_sha256="0" * 64,
                           prompt_sha256="0" * 64)
    manifest.write(tmp_path, exclusive=True)
    with pytest.raises(FileExistsError):
        manifest.write(tmp_path, exclusive=True)
    manifest.write(tmp_path)                    # a plain rewrite, as at the end of a run


# -- --skip-item: a statement known to get stuck is skipped without a call ------------
@pytest.mark.parametrize("workers", [1, 3])
def test_a_skip_item_is_recorded_without_a_call(workspace, monkeypatch, workers):
    _, tmp_path = workspace
    stuck = _item(5)["item_id"]
    shared = Shared()
    rc, _ = _invoke(workspace, monkeypatch, shared, workers=workers, out=f"w{workers}",
                    skip_items=[stuck, "not:in:this:file"])
    assert rc == 0
    assert stuck not in shared.called                  # never sent to the model
    rows = {r["item_id"]: r for r in _rows(tmp_path, f"w{workers}")}
    assert len(rows) == 12
    assert rows[stuck]["failure_kind"] == "time_limit"
    assert rows[stuck]["pred_3class"] == "parse_failure"
    manifest = _manifests(tmp_path)[-1]
    assert manifest["n_time_limit_skips"] == 1
    assert any("--skip-item" in note and stuck in note for note in manifest["notes"])


# ── the document cache ───────────────────────────────────────────────────────────────

def test_statements_sharing_a_document_go_to_one_worker_in_turn(workspace, monkeypatch):
    """Twelve statements about four documents, three each, spread through the file: each document's
    statements are called one after another on one worker, in item order, and each call is handed the
    turn's start through its document. Different documents still overlap, and the rows are still
    written in item order."""
    docs = {n: f"Document {n % 4}: global mean sea level rose 3.4 mm/yr." for n in range(1, 13)}
    monkeypatch.setattr(run_module, "hydrate", lambda items: [
        {**i, "evidence": docs[int(i["item_id"][-7:])], "candidate": "Sea level rise has stopped."}
        for i in items])
    shared = Shared(delay_for=lambda item_id: 0.05)
    rc, _ = _invoke(workspace, monkeypatch, shared, workers=3, out="grouped")
    assert rc == 0 and len(shared.details) == 12
    by_doc: dict[int, list[tuple[float, float, int, str]]] = {}
    for item_id, thread, prefix, start, end in shared.details:
        n = int(item_id[-7:])
        assert prefix == f"SOURCE:\n{docs[n]}\n\n"
        by_doc.setdefault(n % 4, []).append((start, end, n, thread))
    for calls in by_doc.values():
        calls.sort()
        assert [c[2] for c in calls] == sorted(c[2] for c in calls)        # item order inside a document
        assert len({c[3] for c in calls}) == 1                              # one worker
        assert all(a[1] <= b[0] for a, b in zip(calls, calls[1:]))          # one after another
    assert shared.max_in_flight >= 2                                        # documents still overlap
    preds = next((workspace[1] / "grouped" / "predictions").glob("predictions_*.jsonl"))
    ids = [json.loads(line)["item_id"] for line in preds.read_text(encoding="utf-8").splitlines()]
    assert ids == sorted(ids) and len(ids) == 12


def test_no_document_cache_sends_every_statement_as_before_d117(workspace, monkeypatch):
    """`--no-document-cache`, for a replicate of a run made before the document cache existed: the same
    twelve statements about four documents, but no call is handed a document prefix, so the client sends each
    as one plain text turn (no cache mark, no stream-json) and every statement is its own group, in item
    order. The rows are the same, and the manifest says the cache was off."""
    docs = {n: f"Document {n % 4}: global mean sea level rose 3.4 mm/yr." for n in range(1, 13)}
    monkeypatch.setattr(run_module, "hydrate", lambda items: [
        {**i, "evidence": docs[int(i["item_id"][-7:])], "candidate": "Sea level rise has stopped."}
        for i in items])
    shared = Shared(delay_for=lambda item_id: 0.01)
    rc, _ = _invoke(workspace, monkeypatch, shared, workers=3, out="plain", document_cache=False)
    assert rc == 0 and len(shared.details) == 12
    assert all(prefix is None for _, _, prefix, _, _ in shared.details)
    preds = next((workspace[1] / "plain" / "predictions").glob("predictions_*.jsonl"))
    ids = [json.loads(line)["item_id"] for line in preds.read_text(encoding="utf-8").splitlines()]
    assert ids == sorted(ids) and len(ids) == 12
    notes = [note for m in _manifests(workspace[1]) for note in m["notes"]]
    assert any("--no-document-cache" in note for note in notes)


def test_the_no_document_cache_flag_reaches_run(monkeypatch):
    """The command-line flag is wired to `run(document_cache=False)`; without it the cache stays on."""
    seen: list[bool] = []
    monkeypatch.setattr(run_module, "run", lambda **kw: seen.append(kw["document_cache"]) or 0)
    base = ["--items", "items/items_mirror_pilot_scientific.jsonl", "--model", "claude-opus-5-5-cc",
            "--sub", "effort_high"]
    assert run_module._main(base + ["--no-document-cache"]) == 0
    assert run_module._main(base) == 0
    assert seen == [False, True]
