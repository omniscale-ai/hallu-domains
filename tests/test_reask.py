"""src.reask: a re-ask's answers replace only refusals of the run it fills, from the same configuration;
everything else stops. Made-up runs in tmp_path; the item-file paths are the repository's own (statement_set_of)."""

import json
from pathlib import Path

import pytest

from src import reask as RA

REPO = Path(__file__).resolve().parents[1]
BIG = "items/items_final_bigpilot_scientific.jsonl"
FULL = "items/items_bandmatched_four_scientific.jsonl"
CONFIG = {"model_key": "claude-sonnet-5-5-cc", "provider": "claude-code-cli", "detector": "direct",
          "prompt_condition": "AN", "sub_condition": "effort_high", "prompt_sha256": "b3e8" + "0" * 60}


def _run(tmp: Path, run_id: str, rows: list[dict], *, items: str = BIG, **config) -> Path:
    (tmp / "manifest").mkdir(exist_ok=True)
    (tmp / "manifest" / f"{run_id}.json").write_text(
        json.dumps({**CONFIG, **config, "run_id": run_id, "items_path": items, "cli_auth": {"plan": "team"}}),
        encoding="utf-8")
    path = tmp / f"predictions_{run_id}.jsonl"
    path.write_text("".join(json.dumps(r) + "\n" for r in rows), encoding="utf-8")
    return path


def _row(item: str, status: str = RA.ANSWERED, pred: str = "supported") -> dict:
    return {"item_id": item, "parse_status": status,
            "pred_3class": pred if status == RA.ANSWERED else "parse_failure"}


STATUSES = {"a": RA.REFUSAL, "b": RA.REFUSAL, "c": RA.ANSWERED}


@pytest.fixture
def filled(tmp_path, monkeypatch):
    monkeypatch.chdir(REPO)
    _run(tmp_path, "20261014T000000Z_condAN_effort_high", [], items=FULL, cli_auth={"plan": "max"})
    return tmp_path


def test_an_answer_replaces_a_refusal_and_a_refusal_again_stays(filled) -> None:
    path = _run(filled, "20261030T000000Z_condAN_effort_high", [_row("a"), _row("b", RA.REFUSAL)])
    [got] = RA.load_reask([path], statuses=STATUSES, filled_run_ids=["20261014T000000Z_condAN_effort_high"],
                          manifest_dir=filled / "manifest")
    assert got.run_id == "20261030T000000Z_condAN_effort_high"
    assert set(got.replaces) == {"a"} and got.replaces["a"]["pred_3class"] == "supported"
    assert got.not_answered == ("b",)
    note = RA.reask_note([got], "`20261014T000000Z_condAN_effort_high`")
    assert note.startswith("**Re-asked refusals.**") and "`a`" in note and "stay refusals (`b`)" in note


def test_no_reask_is_no_change(filled) -> None:
    assert RA.load_reask([], statuses=STATUSES, filled_run_ids=[], manifest_dir=filled / "manifest") == []


@pytest.mark.parametrize("rows, why", [
    ([_row("c")], "did not refuse"),                       # only a refused statement may be asked again
    ([_row("z")], "has no row"),                           # never one the run does not hold
    ([_row("a"), _row("a")], "re-asked twice"),
])
def test_only_refusals_of_the_run_may_be_asked_again(filled, rows, why) -> None:
    path = _run(filled, "20261030T000000Z_condAN_effort_high", rows)
    with pytest.raises(RA.ReaskError, match=why):
        RA.load_reask([path], statuses=STATUSES, filled_run_ids=["20261014T000000Z_condAN_effort_high"],
                      manifest_dir=filled / "manifest")


@pytest.mark.parametrize("field, value", [("prompt_sha256", "f" * 64), ("sub_condition", "effort_xhigh"),
                                          ("model_key", "claude-opus-5-5-cc"), ("prompt_condition", "A")])
def test_another_configuration_never_fills_a_refusal(filled, field, value) -> None:
    path = _run(filled, "20261030T000000Z_condAN_effort_high", [_row("a")], **{field: value})
    with pytest.raises(RA.ReaskError, match="not the configuration"):
        RA.load_reask([path], statuses=STATUSES, filled_run_ids=["20261014T000000Z_condAN_effort_high"],
                      manifest_dir=filled / "manifest")


def test_the_seat_may_differ_but_the_statement_set_must_be_the_benchmarks(filled) -> None:
    ok = _run(filled, "20261030T000000Z_condAN_effort_high", [_row("a")], cli_auth={"plan": "team"})
    assert RA.load_reask([ok], statuses=STATUSES, filled_run_ids=["20261014T000000Z_condAN_effort_high"],
                         manifest_dir=filled / "manifest")[0].replaces.keys() == {"a"}
    other = _run(filled, "20261030T000001Z_condAN_effort_high", [_row("b")], items="items/items_pilot.jsonl")
    with pytest.raises(RA.ReaskError, match="neither the final matched benchmark nor the big pilot"):
        RA.load_reask([other], statuses=STATUSES, filled_run_ids=["20261014T000000Z_condAN_effort_high"],
                      manifest_dir=filled / "manifest")


def test_a_reask_without_a_manifest_or_a_run_id_stops(filled) -> None:
    stray = filled / "answers.jsonl"
    stray.write_text(json.dumps(_row("a")) + "\n", encoding="utf-8")
    with pytest.raises(RA.ReaskError, match="predictions_<run id>"):
        RA.load_reask([stray], statuses=STATUSES, filled_run_ids=["20261014T000000Z_condAN_effort_high"],
                      manifest_dir=filled / "manifest")
    lost = filled / "predictions_20261030T000002Z_condAN_effort_high.jsonl"
    lost.write_text(json.dumps(_row("a")) + "\n", encoding="utf-8")
    with pytest.raises(RA.ReaskError, match="no manifest"):
        RA.load_reask([lost], statuses=STATUSES, filled_run_ids=["20261014T000000Z_condAN_effort_high"],
                      manifest_dir=filled / "manifest")
