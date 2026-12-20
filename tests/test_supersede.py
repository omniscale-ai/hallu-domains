"""src/supersede.py: a resume's leftover leg moves to superseded_<date>/ by itself, and nothing else
does (a replicate, another configuration, a duplicate, a run still writing). Plus `src.run`'s
end-of-run step, end to end on a stub client: a stopped run, then its resume."""

from __future__ import annotations

import json
import os
import time
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any

import pytest

#: The wrapper run's first leg is not in every copy of the repository; the test that reads it skips there.
needs_wrapper_legs = pytest.mark.skipif(
    not (Path(__file__).resolve().parents[1] / "manifest" / "20261014T173527Z_condRC_effort_high.json").is_file(),
    reason="the wrapper run's first leg is not in this copy of the repository")

from src import supersede as S
from src.parse import PARSE_FAILURE

T0 = datetime(2026, 10, 14, 17, 0, tzinfo=timezone.utc)


def _manifest(run_id: str, started: datetime, *, finished: bool = True, **identity: Any) -> dict:
    base = {"run_id": run_id, "started_utc": started.isoformat(),
            "finished_utc": (started + timedelta(minutes=5)).isoformat() if finished else None,
            "model_key": "claude-sonnet-5-5-cc", "prompt_condition": "RC",
            "sub_condition": "effort_high", "prompt_sha256": "abc", "items_path": "items/x.jsonl",
            "items_sha256": "def", "n_items": 6, "n_calls": 0, "n_cached": 0, "notes": [],
            "cli_auth": {"plan": "team"}, "pilot_confusion_3x3": {}}
    base.update(identity)
    return base


def _row(item: int, verdict: str = "supported", *, cached: bool = False) -> dict:
    return {"item_id": f"x:{item}", "pred_3class": verdict, "from_cache": cached}


def _write(tmp: Path, run_id: str, rows: list[dict], manifest: dict) -> Path:
    (tmp / "manifest").mkdir(exist_ok=True)
    (tmp / "manifest" / f"{run_id}.json").write_text(json.dumps(manifest), encoding="utf-8")
    preds = tmp / "predictions"
    preds.mkdir(exist_ok=True)
    path = preds / f"predictions_{run_id}.jsonl"
    path.write_text("".join(json.dumps(r) + "\n" for r in rows), encoding="utf-8")
    return path


def _old_and_new(tmp: Path, old_rows, new_rows, *, old_finished=True, **new_identity):
    old = _write(tmp, "A", old_rows, _manifest("A", T0, finished=old_finished))
    new = _write(tmp, "B", new_rows, _manifest("B", T0 + timedelta(hours=3), **new_identity))
    return old, new


# --- identity -----------------------------------------------------------------------------------

def test_identity_drops_what_a_run_fills_in_and_keeps_what_was_asked():
    m = _manifest("A", T0, check_aids={"briefs": "x", "stores_unchanged_at_end": {"briefs": True}})
    ident = S.identity(m)
    for gone in ("run_id", "started_utc", "finished_utc", "n_calls", "n_cached", "notes",
                 "cli_auth", "pilot_confusion_3x3"):
        assert gone not in ident
    assert ident["n_items"] == 6 and ident["prompt_sha256"] == "abc"
    assert ident["check_aids"] == {"briefs": "x"}


@needs_wrapper_legs
def test_two_legs_of_the_wrapper_run_share_an_identity_and_another_configuration_does_not():
    root = Path(__file__).resolve().parents[1] / "manifest"
    legs = [json.loads((root / f"{r}_condRC_effort_high.json").read_text(encoding="utf-8"))
            for r in ("20261014T173527Z", "20261015T013154Z", "20261015T040127Z")]
    assert S.identity(legs[0]) == S.identity(legs[1])          # + Wrapper, two legs (two seats too)
    assert S.identity(legs[1]) != S.identity(legs[2])          # + Wrapper (claim fix): another run


# --- rules 3 and 4 ------------------------------------------------------------------------------

def test_a_leg_the_resume_extended_moves():
    v = S.compare({f"x:{i}": _row(i) for i in range(3)},
                  {f"x:{i}": _row(i, cached=i < 3) for i in range(6)})
    assert v.moves and "3 more statement(s)" in v.reason


def test_a_failure_the_resume_answered_counts_as_added():
    old = {"x:0": _row(0), "x:1": _row(1, PARSE_FAILURE)}
    new = {"x:0": _row(0, cached=True), "x:1": _row(1)}
    v = S.compare(old, new)
    assert v.moves and "1 failure(s) now answered" in v.reason


def test_a_replicate_on_a_fresh_cache_never_moves():
    v = S.compare({f"x:{i}": _row(i) for i in range(3)},
                  {f"x:{i}": _row(i, cached=False) for i in range(6)})
    assert not v.moves and "replicate" in v.reason


def test_a_statement_missing_from_the_newer_file_keeps_the_older_one():
    v = S.compare({f"x:{i}": _row(i) for i in range(4)},
                  {f"x:{i}": _row(i, cached=True) for i in range(3)})
    assert not v.moves and "not in the newer file" in v.reason


def test_an_answer_that_reads_differently_keeps_the_older_one():
    v = S.compare({"x:0": _row(0, "supported")},
                  {"x:0": _row(0, "contradicted", cached=True), "x:1": _row(1)})
    assert not v.moves and "read differently" in v.reason


def test_an_exact_duplicate_is_not_a_replacement():
    v = S.compare({"x:0": _row(0)}, {"x:0": _row(0, cached=True)})
    assert not v.moves and "duplicate" in v.reason


# --- rules 1, 2 and 5, and the move -------------------------------------------------------------

def test_the_end_of_run_step_moves_a_leg_into_todays_superseded_folder(tmp_path):
    old, new = _old_and_new(tmp_path, [_row(i) for i in range(3)],
                            [_row(i, cached=i < 3) for i in range(6)])
    lines = S.move_superseded_by(new, tmp_path / "manifest")
    target = S.superseded_dir(tmp_path / "predictions") / old.name
    assert not old.exists() and target.exists() and new.exists()
    assert lines and lines[0].startswith("  moved predictions_A.jsonl")
    assert (tmp_path / "manifest" / "A.json").exists()          # the run id still resolves


def test_another_configuration_is_never_looked_at(tmp_path):
    old, new = _old_and_new(tmp_path, [_row(i) for i in range(3)],
                            [_row(i, cached=True) for i in range(6)], prompt_sha256="other")
    assert S.move_superseded_by(new, tmp_path / "manifest") == []
    assert old.exists()


def test_a_newer_run_never_moves_and_the_older_run_is_never_the_one_kept(tmp_path):
    old, new = _old_and_new(tmp_path, [_row(i) for i in range(3)],
                            [_row(i, cached=True) for i in range(6)])
    assert S.move_superseded_by(old, tmp_path / "manifest") == []   # rule 1: B started after A
    assert new.exists() and old.exists()


def test_a_killed_run_still_writing_stays_and_one_long_quiet_moves(tmp_path):
    old, new = _old_and_new(tmp_path, [_row(i) for i in range(3)],
                            [_row(i, cached=i < 3) for i in range(6)], old_finished=False)
    now = time.time()
    os.utime(old, (now - 60, now - 60))                          # written a minute ago
    lines = S.move_superseded_by(new, tmp_path / "manifest", now=now)
    assert old.exists() and "may still be writing" in lines[0]
    started_b = datetime.fromisoformat(_manifest("B", T0 + timedelta(hours=3))["started_utc"])
    quiet = started_b.timestamp() - 10                            # last written before B started ...
    os.utime(old, (quiet, quiet))
    lines = S.move_superseded_by(new, tmp_path / "manifest", now=quiet + S.QUIET_S + 1)  # ... long ago
    assert not old.exists() and lines[0].startswith("  moved")


def test_a_move_never_overwrites(tmp_path):
    old, new = _old_and_new(tmp_path, [_row(i) for i in range(3)],
                            [_row(i, cached=i < 3) for i in range(6)])
    target = S.superseded_dir(tmp_path / "predictions") / old.name
    target.parent.mkdir()
    target.write_text("already here", encoding="utf-8")
    lines = S.move_superseded_by(new, tmp_path / "manifest")
    assert old.exists() and target.read_text(encoding="utf-8") == "already here"
    assert "NOT moved" in lines[0]


def test_the_sweep_lists_on_a_dry_run_and_moves_every_leg_of_a_chain(tmp_path):
    a = _write(tmp_path, "A", [_row(i) for i in range(2)], _manifest("A", T0))
    b = _write(tmp_path, "B", [_row(i, cached=i < 2) for i in range(4)],
               _manifest("B", T0 + timedelta(hours=1)))
    c = _write(tmp_path, "C", [_row(i, cached=i < 4) for i in range(6)],
               _manifest("C", T0 + timedelta(hours=2)))
    replicate = _write(tmp_path, "D", [_row(i) for i in range(6)],
                       _manifest("D", T0 + timedelta(hours=3)))
    found = S.sweep(tmp_path / "predictions", tmp_path / "manifest", dry_run=True)
    assert sorted(f[0].name for f in found) == [a.name, b.name]
    assert all(f[1] == c for f in found)                          # never the replicate D
    assert a.exists() and b.exists()
    S.sweep(tmp_path / "predictions", tmp_path / "manifest", dry_run=False)
    assert not a.exists() and not b.exists() and c.exists() and replicate.exists()


# --- end to end through src.run -----------------------------------------------------------------

from src import run as run_module                                      # noqa: E402
from src.artifacts import write_items, write_sha256                     # noqa: E402
from src.client import ClientStats, DailyQuotaExhausted                 # noqa: E402
from src.models import MODELS                                           # noqa: E402


class CachingStub:
    """Answers every statement 'supported'; a statement asked before is read back from `cache`.
    `stop_at` raises the daily-cap stop on that statement (the run stops there)."""

    def __init__(self, cache: dict[str, bool], stop_at: str | None = None) -> None:
        self.cache, self.stop_at = cache, stop_at
        self.stats = ClientStats()
        self.spec = MODELS["nemotron"]
        self.min_interval_s = 0.0

    def call(self, **kwargs):
        item_id = kwargs["item_id"]
        if item_id == self.stop_at and item_id not in self.cache:
            raise DailyQuotaExhausted("daily cap reached")
        from_cache = item_id in self.cache
        self.cache[item_id] = True
        self.stats.calls += 1
        self.stats.providers.add("Nvidia")

        class _R:
            pass

        result = _R()
        result.from_cache, result.item_id = from_cache, item_id
        result.body = {
            "choices": [{"finish_reason": "tool_calls", "message": {"content": "", "tool_calls": [
                {"type": "function", "function": {"name": "submit_verdict",
                                                  "arguments": json.dumps({"verdict": "supported"})}}]}}],
            "provider": "Nvidia", "usage": {"prompt_tokens": 10, "completion_tokens": 3}}
        return result

    def evict(self, **kwargs):
        return False

    def assert_provider_constant(self):
        return None


def _item(n: int) -> dict[str, Any]:
    return {"item_id": f"climatecheck:test:claim{n:04d}:abs{n:07d}", "benchmark": "climatecheck",
            "domain": "scientific", "task_type": "claim_verification",
            "cluster_id": f"climatecheck:claim{n:04d}.0", "evidence": None, "query": None,
            "candidate": None, "gold_3class": "supported", "gold_binary": 0,
            "gold_label_source": "test", "strata": {}, "evidence_chars": 50,
            "candidate_chars": 27, "sample_weight": 1.0}


@pytest.fixture
def run_twice(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    items_path = tmp_path / "items_test.jsonl"
    write_items(items_path, [_item(n) for n in range(1, 9)])
    write_sha256(items_path)
    monkeypatch.setattr(run_module, "hydrate", lambda items: [
        {**i, "evidence": f"abstract {i['item_id']}", "candidate": "a claim"} for i in items])
    from src import manifest as manifest_module

    original_write = manifest_module.RunManifest.write
    monkeypatch.setattr(manifest_module.RunManifest, "write",
                        lambda self, manifest_dir=tmp_path / "manifest", **kw:
                        original_write(self, manifest_dir, **kw))

    def invoke(stub: CachingStub) -> int:
        monkeypatch.setattr(run_module, "_client_for", lambda *a, **k: stub)
        return run_module.run(items_path=items_path, condition="A", sub_condition="reasoning_max",
                              limit=None, pilot=False, cache_dir=tmp_path / "cache",
                              results_dir=tmp_path / "results", daily_budget=950,
                              skip_quota_check=True, workers=1)

    return invoke, tmp_path / "results" / "predictions"


def test_a_resume_moves_the_stopped_leg_by_itself(run_twice, capsys):
    invoke, preds = run_twice
    cache: dict[str, bool] = {}
    assert invoke(CachingStub(cache, stop_at="climatecheck:test:claim0005:abs0000005")) == 1
    (leg,) = preds.glob("predictions_*.jsonl")
    assert len(leg.read_text(encoding="utf-8").splitlines()) == 4
    time.sleep(1.1)                                                    # a new run id
    assert invoke(CachingStub(cache)) == 0
    (kept,) = preds.glob("predictions_*.jsonl")
    assert kept != leg and len(kept.read_text(encoding="utf-8").splitlines()) == 8
    assert (S.superseded_dir(preds) / leg.name).exists()
    out = capsys.readouterr().out
    assert f"moved {leg.name} -> {S.superseded_dir(preds).name}/" in out
    # the drivers read the run's own file off this line (its last copy): it names the kept file
    named = [line for line in out.splitlines() if line.startswith("predictions      :")]
    assert named[-1].endswith(kept.name)


def test_a_replicate_on_a_fresh_cache_leaves_the_earlier_run_alone(run_twice, capsys):
    invoke, preds = run_twice
    assert invoke(CachingStub({})) == 0
    (first,) = preds.glob("predictions_*.jsonl")
    time.sleep(1.1)
    assert invoke(CachingStub({})) == 0                               # a fresh cache: a replicate
    assert first.exists() and len(list(preds.glob("predictions_*.jsonl"))) == 2
    assert not S.superseded_dir(preds).exists()
    assert "a separate run (a replicate), not a resume" in capsys.readouterr().out
