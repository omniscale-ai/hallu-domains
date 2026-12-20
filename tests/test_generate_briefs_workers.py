"""`src.generate_briefs --workers`: the brief calls on a thread pool, the store on the
main thread in plan order. No network: `_generate_one` is replaced by a fake."""
from __future__ import annotations

import threading
import time
from pathlib import Path

import pytest

import src.generate_briefs as gb
from src.briefs import CLAIM_KIND, EVIDENCE_KIND, ClaimInput, EvidenceInput
from src.client import ClientError, ClientStats, DailyQuotaExhausted


class _FakeClient:
    def __init__(self, name: str) -> None:
        self.name = name
        self.stats = ClientStats()
        self.min_interval_s = 0.0


def _units(n: int) -> list[gb.WorkUnit]:
    out = []
    for i in range(n):
        if i % 2:
            src = ClaimInput(item_id=f"x:{i:02d}", benchmark="climatecheck",
                             candidate=f"claim {i}", query=None)
            out.append(gb.WorkUnit(CLAIM_KIND, src, f"x:{i:02d}", 1))
        else:
            src = EvidenceInput(item_id=f"x:{i:02d}", benchmark="climatecheck",
                                evidence=f"document {i}")
            out.append(gb.WorkUnit(EVIDENCE_KIND, src, f"x:{i:02d}", 1))
    return out


class _Recorder:
    """A stand-in for `_generate_one`: later units answer first, so completion order is the
    reverse of plan order, and every call records its client and the calls in flight."""

    def __init__(self, n_units: int, delay: float = 0.02) -> None:
        self.n_units = n_units
        self.delay = delay
        self.calls: list[tuple[str, str]] = []
        self.lock = threading.Lock()
        self.in_flight = 0
        self.max_in_flight = 0

    def __call__(self, client, unit, *, prompts, sub):
        with self.lock:
            self.in_flight += 1
            self.max_in_flight = max(self.max_in_flight, self.in_flight)
        index = int(unit.example_item_id.split(":")[1])
        time.sleep(self.delay * (self.n_units - index))
        with self.lock:
            self.in_flight -= 1
            self.calls.append((unit.example_item_id, client.name))
        client.stats.calls += 1
        return (f"brief for {unit.kind} {unit.example_item_id}", {"prompt_tokens": 1}, 0, 0,
                False)


def _caller(units, n_workers, main=None):
    main = main or _FakeClient("main")
    workers = [_FakeClient(f"w{i}") for i in range(n_workers)]
    caller = gb._BriefCaller(units, client=main, worker_clients=workers,
                             prompts={EVIDENCE_KIND: None, CLAIM_KIND: None}, sub=None)
    return caller, main, workers


def test_each_brief_comes_back_under_its_own_unit_in_plan_order(monkeypatch) -> None:
    units = _units(12)
    rec = _Recorder(len(units))
    monkeypatch.setattr(gb, "_generate_one", rec)
    caller, _, _ = _caller(units, 5)
    try:
        texts = [caller.result(i)[0] for i in range(len(units))]
    finally:
        caller.close()
    assert texts == [f"brief for {u.kind} {u.example_item_id}" for u in units]
    assert sorted(c[0] for c in rec.calls) == [u.example_item_id for u in units]   # once each


def test_the_calls_run_side_by_side_each_worker_on_its_own_client(monkeypatch) -> None:
    units = _units(15)
    rec = _Recorder(len(units))
    monkeypatch.setattr(gb, "_generate_one", rec)
    caller, _, workers = _caller(units, 5)
    try:
        for i in range(len(units)):
            caller.result(i)
    finally:
        caller.close()
    used = {name for _, name in rec.calls}
    assert used <= {w.name for w in workers} and "main" not in used
    assert len(used) > 1
    assert 1 < rec.max_in_flight <= 5


def test_close_folds_every_workers_counters_into_the_client(monkeypatch) -> None:
    units = _units(9)
    monkeypatch.setattr(gb, "_generate_one", _Recorder(len(units), delay=0.001))
    caller, main, workers = _caller(units, 3)
    for i in range(len(units)):
        caller.result(i)
    caller.close()
    assert main.stats.calls == len(units)
    assert sum(w.stats.calls for w in workers) == len(units)


def test_a_whole_run_stop_sends_nothing_that_was_still_queued(monkeypatch) -> None:
    units = _units(8)
    sent: list[str] = []

    def stop_on_first(client, unit, *, prompts, sub):
        sent.append(unit.example_item_id)
        raise DailyQuotaExhausted("Subscription allowance spent: You've hit your session limit")

    monkeypatch.setattr(gb, "_generate_one", stop_on_first)
    caller, _, _ = _caller(units, 1)
    with pytest.raises(DailyQuotaExhausted):
        caller.result(0)
    for i in range(1, len(units)):          # every later unit raises the same stop, unsent
        with pytest.raises(DailyQuotaExhausted):
            caller.result(i)
    caller.close()
    assert sent == ["x:00"]


def test_a_per_unit_failure_is_that_units_alone(monkeypatch) -> None:
    units = _units(6)
    rec = _Recorder(len(units), delay=0.001)

    def fail_unit_two(client, unit, *, prompts, sub):
        if unit.example_item_id == "x:02":
            raise ClientError("gave up after 5 attempts")
        return rec(client, unit, prompts=prompts, sub=sub)

    monkeypatch.setattr(gb, "_generate_one", fail_unit_two)
    caller, _, _ = _caller(units, 3)
    try:
        for i in range(len(units)):
            if i == 2:
                with pytest.raises(ClientError):
                    caller.result(i)
            else:
                assert caller.result(i)[0].endswith(units[i].example_item_id)
    finally:
        caller.close()


def test_without_workers_the_main_client_is_called_in_plan_order_on_demand(monkeypatch) -> None:
    units = _units(5)
    rec = _Recorder(len(units), delay=0.0)
    monkeypatch.setattr(gb, "_generate_one", rec)
    caller, main, _ = _caller(units, 0)
    assert caller.executor is None and rec.calls == []          # nothing sent up front
    for i in range(len(units)):
        caller.result(i)
    caller.close()                                              # a no-op
    assert rec.calls == [(u.example_item_id, "main") for u in units]


@pytest.mark.parametrize("workers, needle", [(0, "at least 1"), (6, "between 1 and 5")])
def test_bad_worker_counts_are_refused_before_anything_is_read(workers, needle, capsys) -> None:
    rc = gb.generate(items_path=Path("does/not/exist.jsonl"), model="claude-sonnet-5-5-cc",
                     sub_condition="effort_high", workers=workers)
    assert rc == 1 and needle in capsys.readouterr().out


def test_a_route_without_concurrent_clients_refuses_workers(capsys, monkeypatch) -> None:
    """Every registered route takes --workers, the direct API routes included, so a
    route without a cap is simulated by removing the Anthropic route's."""
    monkeypatch.delitem(gb.MAX_WORKERS_BY_ROUTE, "anthropic")
    rc = gb.generate(items_path=Path("does/not/exist.jsonl"), model="claude-sonnet-5",
                     sub_condition="effort_high", workers=2, allow_paid=True, max_usd=1.0)
    assert rc == 1 and "supported on" in capsys.readouterr().out


def test_a_paid_direct_api_generation_needs_a_spend_cap(capsys) -> None:
    """Refused before anything is read — the item path does not even exist."""
    rc = gb.generate(items_path=Path("does/not/exist.jsonl"), model="claude-sonnet-5-5-api",
                     sub_condition="effort_high", workers=50, allow_paid=True)
    assert rc == 1 and "--max-usd" in capsys.readouterr().out
    rc = gb.generate(items_path=Path("does/not/exist.jsonl"), model="gpt-6-luna",
                     sub_condition="effort_high", workers=51, allow_paid=True, max_usd=1.0)
    assert rc == 1 and "between 1 and 50" in capsys.readouterr().out


def test_the_cli_passes_workers_through(capsys) -> None:
    rc = gb._main(["--items", "does/not/exist.jsonl", "--model", "claude-sonnet-5-5-cc",
                   "--sub", "effort_xhigh", "--workers", "6"])
    assert rc == 1 and "between 1 and 5" in capsys.readouterr().out


def test_the_resume_line_names_this_module() -> None:
    line = gb._brief_resume_command(["C:/repo/src/generate_briefs.py", "--items", "a b.jsonl",
                                     "--workers", "5"])
    assert line.startswith("python -m src.generate_briefs --items")
    assert '"a b.jsonl"' in line and "src.run" not in line
