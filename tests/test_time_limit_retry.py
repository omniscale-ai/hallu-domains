"""A statement that gets no answer within the time limit is set aside — the run moves on
to the other statements, asks it once more after all of them, and only a second miss is
final. Plus ``--defer-item``, which sets a statement aside without a call. On the Nemotron
Ultra entries (12 minutes); the Claude models and MiMo keep the plain 10-minute limit and
no retry.

What each test pins:

* A first miss writes no row; the statement is asked again only after every other
  statement, and its row then says ``set_aside``. The predictions file ends in item order.
* A second miss is a final ``time_limit`` row — never a third ask.
* Without the policy (MiMo) a miss is final at once, exactly as before.
* ``--defer-item`` skips the call on the first pass and asks once at the end, on any model;
  ``--skip-item`` is never set aside.
* Real misses still trip the consecutive-failure breaker (a dead endpoint stops the run);
  instructed set-asides do not.
* The registry: the policy is on ``nemotron`` and ``nemotron-sampled`` only, at 720 s.

No network and no dataset: the run loop is driven through the stub clients of
``tests/test_run_workers.py``.
"""

from __future__ import annotations

import dataclasses

import pytest

from src.client import ItemTimeLimitExceeded, OpenRouterClient
from src.models import MODELS
from tests.test_run_workers import (  # noqa: F401 — `workspace` is a fixture
    VERDICTS, Shared, _invoke, _item, _manifests, _rows, workspace,
)

ITEM_IDS = [_item(n)["item_id"] for n in range(1, 13)]


class _RaiseOnce(dict):
    """A ``raise_for`` map whose entries fire on the first call only."""

    def get(self, key, default=None):  # noqa: ANN001, ANN201
        return self.pop(key, default)


def _miss(item_id: str) -> ItemTimeLimitExceeded:
    return ItemTimeLimitExceeded(f"{item_id}: skipped — no answer within 720 s (simulated)")


def _positions(called: list[str], item_id: str) -> list[int]:
    return [n for n, called_id in enumerate(called) if called_id == item_id]


# -- the registry -----------------------------------------------------------------------
def test_the_policy_is_on_the_nemotron_ultra_entries_only():
    assert {k for k, s in MODELS.items() if s.retry_time_limited} == {
        "nemotron", "nemotron-sampled"}
    assert MODELS["nemotron"].item_time_limit_s == 720.0
    assert MODELS["nemotron-sampled"].item_time_limit_s == 720.0
    assert MODELS["mimo-v2-6-pro"].retry_time_limited is False   # the plain limit, unchanged
    assert MODELS["mimo-v2-6-pro"].item_time_limit_s == 600.0


def test_the_policy_needs_a_limit():
    with pytest.raises(ValueError, match="retry_time_limited needs an item_time_limit_s"):
        dataclasses.replace(MODELS["nemotron"], item_time_limit_s=None)


def test_the_nemotron_client_is_capped_at_twelve_minutes(tmp_path):
    cli = OpenRouterClient(cache_dir=tmp_path / "c", api_key="k", min_interval_s=0.0,
                           spec=MODELS["nemotron"])
    assert cli.timeout_for(65_536) > 5_000              # unset: the derived ~92 min
    cli.item_time_limit_s = MODELS["nemotron"].item_time_limit_s
    assert cli.timeout_for(65_536) == 720.0


# -- a miss under the policy (Nemotron, the default model) ------------------------------
@pytest.mark.parametrize("workers", [1, 3])
def test_a_first_miss_is_set_aside_and_answered_after_all_the_others(
        workspace, monkeypatch, workers):
    _, tmp_path = workspace
    slow = ITEM_IDS[2]
    shared = Shared(raise_for=_RaiseOnce({slow: _miss(slow)}))
    rc, _ = _invoke(workspace, monkeypatch, shared, workers=workers, out=f"w{workers}")
    assert rc == 0
    first, second = _positions(shared.called, slow)              # asked exactly twice
    assert second >= len(shared.called) - workers                # ...the second time last
    rows = _rows(tmp_path, f"w{workers}")
    assert [r["item_id"] for r in rows] == ITEM_IDS             # file back in item order
    by_id = {r["item_id"]: r for r in rows}
    assert by_id[slow]["pred_3class"] in VERDICTS               # answered on the retry
    assert by_id[slow]["parse_status"] == "tool_call"
    assert by_id[slow]["set_aside"] == "time_limit"
    assert sum("set_aside" in r for r in rows) == 1             # no other row gains the key
    manifest = _manifests(tmp_path)[-1]
    assert manifest["n_time_limit_set_aside"] == 1
    assert manifest["n_time_limit_recovered"] == 1
    assert manifest["n_time_limit_skips"] == 0
    assert manifest["n_parse_failures"] == 0
    assert any("set aside" in note and slow in note for note in manifest["notes"])


@pytest.mark.parametrize("workers", [1, 3])
def test_a_second_miss_is_final_and_never_asked_a_third_time(
        workspace, monkeypatch, workers):
    _, tmp_path = workspace
    stuck = ITEM_IDS[4]
    shared = Shared(raise_for={stuck: _miss(stuck)})            # misses every time
    rc, _ = _invoke(workspace, monkeypatch, shared, workers=workers, out=f"w{workers}")
    assert rc == 0
    assert len(_positions(shared.called, stuck)) == 2
    rows = _rows(tmp_path, f"w{workers}")
    assert [r["item_id"] for r in rows] == ITEM_IDS
    row = {r["item_id"]: r for r in rows}[stuck]
    assert row["failure_kind"] == "time_limit"
    assert row["pred_3class"] == "parse_failure"                # missing data, not a label
    assert row["set_aside"] == "time_limit"
    manifest = _manifests(tmp_path)[-1]
    assert (manifest["n_time_limit_set_aside"], manifest["n_time_limit_recovered"],
            manifest["n_time_limit_skips"]) == (1, 0, 1)


def test_without_the_policy_a_miss_is_final_at_once(workspace, monkeypatch):
    """MiMo keeps the plain limit exactly: one try, skipped in place, no `set_aside` key."""
    _, tmp_path = workspace
    slow = ITEM_IDS[2]
    shared = Shared(raise_for={slow: _miss(slow)})
    rc, _ = _invoke(workspace, monkeypatch, shared, workers=3, out="par",
                    sub_condition="thinking_on", model="mimo-v2-6-pro", allow_paid=True)
    assert rc == 0
    assert len(_positions(shared.called, slow)) == 1
    rows = _rows(tmp_path, "par")
    assert [r["item_id"] for r in rows] == ITEM_IDS
    assert {r["item_id"]: r for r in rows}[slow]["failure_kind"] == "time_limit"
    assert not any("set_aside" in r for r in rows)
    manifest = _manifests(tmp_path)[-1]
    assert (manifest["n_time_limit_set_aside"], manifest["n_time_limit_skips"]) == (0, 1)


# -- --defer-item and --skip-item -------------------------------------------------------
@pytest.mark.parametrize("model", ["nemotron", "mimo-v2-6-pro"])
@pytest.mark.parametrize("workers", [1, 3])
def test_a_defer_item_is_asked_once_after_all_the_others(
        workspace, monkeypatch, workers, model):
    _, tmp_path = workspace
    stuck = ITEM_IDS[1]
    shared = Shared()
    extra = ({} if model == "nemotron" else
             {"model": model, "sub_condition": "thinking_on", "allow_paid": True})
    rc, _ = _invoke(workspace, monkeypatch, shared, workers=workers, out=f"w{workers}",
                    defer_items=[stuck, "not:in:this:file"], **extra)
    assert rc == 0
    asked = _positions(shared.called, stuck)
    assert len(asked) == 1                                       # one real ask...
    assert asked[0] >= len(shared.called) - workers              # ...after all the others
    rows = _rows(tmp_path, f"w{workers}")
    assert [r["item_id"] for r in rows] == ITEM_IDS
    row = {r["item_id"]: r for r in rows}[stuck]
    assert row["pred_3class"] in VERDICTS
    assert row["set_aside"] == "defer_item"
    manifest = _manifests(tmp_path)[-1]
    assert (manifest["n_time_limit_set_aside"], manifest["n_time_limit_recovered"]) == (1, 1)
    assert any("--defer-item" in note and stuck in note for note in manifest["notes"])


@pytest.mark.parametrize("workers", [1, 3])
def test_a_defer_item_that_misses_again_is_final(workspace, monkeypatch, workers):
    _, tmp_path = workspace
    stuck = ITEM_IDS[1]
    shared = Shared(raise_for={stuck: _miss(stuck)})
    rc, _ = _invoke(workspace, monkeypatch, shared, workers=workers, out=f"w{workers}",
                    defer_items=[stuck])
    assert rc == 0
    assert len(_positions(shared.called, stuck)) == 1           # never a second real ask
    row = {r["item_id"]: r for r in _rows(tmp_path, f"w{workers}")}[stuck]
    assert row["failure_kind"] == "time_limit"
    assert row["set_aside"] == "defer_item"


def test_a_skip_item_is_never_set_aside_even_under_the_policy(workspace, monkeypatch):
    _, tmp_path = workspace
    stuck = ITEM_IDS[5]
    shared = Shared()
    rc, _ = _invoke(workspace, monkeypatch, shared, workers=3, out="par",
                    skip_items=[stuck], defer_items=[stuck])     # --skip-item wins
    assert rc == 0
    assert stuck not in shared.called
    row = {r["item_id"]: r for r in _rows(tmp_path, "par")}[stuck]
    assert row["failure_kind"] == "time_limit"
    assert "set_aside" not in row
    assert _manifests(tmp_path)[-1]["n_time_limit_set_aside"] == 0


def test_defer_item_is_refused_on_the_wrapper(workspace, monkeypatch, capsys):
    from src import run as run_module

    items_path, tmp_path = workspace
    rc = run_module.run(
        items_path=items_path, condition="RC", detector="refchecker",
        sub_condition="reasoning_max", limit=None, pilot=False,
        cache_dir=tmp_path / "cache", results_dir=tmp_path / "rc", daily_budget=950,
        skip_quota_check=True, defer_items=[ITEM_IDS[0]])
    assert rc == 1
    assert "--defer-item is built for the direct detector only" in capsys.readouterr().out


# -- the consecutive-failure breaker ----------------------------------------------------
@pytest.mark.parametrize("workers", [1, 3])
def test_five_real_misses_in_a_row_still_stop_the_run(workspace, monkeypatch, workers):
    """An endpoint that answers nobody must stop the run, not set aside every statement
    one time limit at a time."""
    _, tmp_path = workspace
    dead = ITEM_IDS[2:7]
    shared = Shared(raise_for={i: _miss(i) for i in dead})
    rc, _ = _invoke(workspace, monkeypatch, shared, workers=workers, out=f"w{workers}")
    assert rc == 1
    assert [r["item_id"] for r in _rows(tmp_path, f"w{workers}")] == ITEM_IDS[:2]
    assert _manifests(tmp_path)[-1]["n_time_limit_set_aside"] == 5


def test_instructed_set_asides_do_not_count_toward_the_breaker(workspace, monkeypatch):
    _, tmp_path = workspace
    named = ITEM_IDS[2:8]                                        # six in a row
    shared = Shared()
    rc, _ = _invoke(workspace, monkeypatch, shared, workers=3, out="par",
                    defer_items=named)
    assert rc == 0
    rows = _rows(tmp_path, "par")
    assert [r["item_id"] for r in rows] == ITEM_IDS
    assert sum(r.get("set_aside") == "defer_item" for r in rows) == 6
    assert all(r["pred_3class"] in VERDICTS for r in rows)
