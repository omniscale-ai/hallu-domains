"""The train-2026 exposure pilot: the loader, the draw, and the hydration route."""

from __future__ import annotations

from collections import Counter

import pandas as pd
import pytest

from src import hydrate as hyd
from src import sample_contamination_cc2026 as cc26
from src import sample_mirror_pilot as smp
from src.artifacts import read_items, sha256_file, verify_sha256, write_items
from src.loaders import climatecheck_train2025 as train2025
from src.loaders.climatecheck import ClimateCheckDataError
from src.loaders.climatecheck_train2026 import (
    TRAIN2026_ID_PREFIX,
    _check_2026_frame,
    load_climatecheck_train2026,
)
from src.paths import is_full_benchmark_items, is_mirror_pilot_items
from pathlib import Path  # noqa: E402

#: The train-2026 check's run is not in every copy of the repository; the tests that compare with it
#: skip there.
needs_cc2026_run = pytest.mark.skipif(
    not (Path(__file__).resolve().parents[1] / "manifest" / "20260930T214925Z_condA_effort_high.json").is_file(),
    reason="the train-2026 check's run is not in this copy of the repository")


@pytest.fixture(scope="module")
def built() -> dict:
    return cc26.build()


@pytest.fixture(scope="module")
def pool() -> list[dict]:
    return load_climatecheck_train2026(with_text=False, revision=cc26.HF_REVISION)


@pytest.fixture(scope="module")
def committed() -> list[dict]:
    return read_items(cc26.ITEMS_PATH)


# --- the loader --------------------------------------------------------------------
@pytest.mark.dataset
def test_the_loader_emits_the_2026_portion_and_nothing_else(pool) -> None:
    assert len(pool) == 1879
    assert len({r["cluster_id"] for r in pool}) == 523
    assert Counter(r["gold_3class"] for r in pool) == {
        "supported": 953, "contradicted": 210, "not_mentioned": 716}
    assert all(r["item_id"].startswith(TRAIN2026_ID_PREFIX) for r in pool)
    assert all(r["strata"]["data_version"] == "2026" and r["strata"]["exposure_probe"] for r in pool)
    assert not any(r["evidence"] or r["candidate"] for r in pool)
    assert max(Counter(r["cluster_id"] for r in pool).values()) == 5     # the train cap


@pytest.mark.dataset
def test_the_loader_stops_on_a_drifted_portion() -> None:
    path, _ = train2025._download_train_parquet(cc26.HF_REVISION)
    d26 = pd.read_parquet(path).query("data_version == '2026'")
    with pytest.raises(ClimateCheckDataError, match="pair count changed"):
        _check_2026_frame(d26.iloc[1:])
    relabelled = d26.copy()
    relabelled.iloc[0, relabelled.columns.get_loc("annotation")] = (
        "Refutes" if relabelled.iloc[0]["annotation"] != "Refutes" else "Supports")
    with pytest.raises(ClimateCheckDataError, match="label count changed"):
        _check_2026_frame(relabelled)


# --- the committed pilot -----------------------------------------------------------
@pytest.mark.dataset
def test_the_committed_file_reproduces_byte_for_byte(built, tmp_path) -> None:
    assert verify_sha256(cc26.ITEMS_PATH), f"{cc26.ITEMS_PATH} no longer matches its sidecar"
    assert write_items(tmp_path / cc26.ITEMS_PATH.name, built["items"]) == sha256_file(cc26.ITEMS_PATH)


def test_every_label_and_length_cell_matches_the_mirror_exactly(committed) -> None:
    mirror = [r for r in read_items(smp.MIRROR_ITEMS["scientific"])
              if r["strata"]["arm_source"] == "climatecheck"]
    assert len(mirror) == len(committed) == 264
    assert Counter(cc26.pool_key(r) for r in committed) == Counter(smp.cell_key(r) for r in mirror)


@pytest.mark.dataset
def test_every_row_is_a_verbatim_train2026_row(committed, pool) -> None:
    by_id = {r["item_id"]: r for r in pool}
    assert len({r["item_id"] for r in committed}) == 264
    assert all(by_id[r["item_id"]] == r for r in committed)


def test_the_committed_file_carries_no_source_text(committed) -> None:
    assert not any(r.get(k) for r in committed for k in ("evidence", "candidate", "query"))


@pytest.mark.dataset
def test_it_shares_no_claim_with_the_test_split_or_the_2025_portion(built) -> None:
    for side in ("test", "train2025"):
        d = built["report"]["disjointness"][side]
        assert (d["claim_texts"], d["pairs"], d["claim_ids"]) == (0, 0, 0), side


@pytest.mark.dataset
def test_the_draw_does_not_tilt_toward_claims_without_not_mentioned_abstracts(committed, pool) -> None:
    # why the whole-claim draw was rejected: it took 13% here against the pool's 57%, and
    # those are the statements raw Sonnet 5.5 gets right 75% of the time against 37%.
    (drawn, of), (in_pool, pool_of) = (cc26.tilt_check(committed, pool)["supported"],
                                       cc26.tilt_check(pool, pool)["supported"])
    assert abs(drawn / of - in_pool / pool_of) < 0.10


def test_it_is_neither_a_mirror_file_nor_a_full_benchmark() -> None:
    # tier placement reads these; a contamination probe is filed by an explicit --tables-dir
    assert not is_mirror_pilot_items(cc26.ITEMS_PATH)
    assert not is_full_benchmark_items(cc26.ITEMS_PATH)


def test_no_row_carries_strata_arm(committed) -> None:
    # not an arm row — so the run guards keyed on strata.arm stay off (never pass --limit)
    assert not any("arm" in r["strata"] for r in committed)


def test_it_stops_when_the_mirror_moves(monkeypatch) -> None:
    monkeypatch.setattr(cc26, "EXPECTED_REFERENCE_ROWS", 1)
    with pytest.raises(cc26.Cc2026PilotError, match="it was frozen with"):
        cc26.reference_rows()


def test_the_draw_refuses_a_cell_the_pool_cannot_fill() -> None:
    row = {"item_id": "climatecheck:train2026:claim0001:abs0000001", "gold_3class": "supported",
           "evidence_chars": 1500, "cluster_id": "climatecheck:claim0001.0"}
    with pytest.raises(cc26.Cc2026PilotError, match="cannot fill"):
        cc26.draw([row], {"climatecheck|supported|1K-2.5K": 2})


def test_it_refuses_to_overwrite(monkeypatch, tmp_path) -> None:
    target = tmp_path / "items_contamination_cc2026.jsonl"
    target.write_text("sentinel\n", encoding="utf-8")
    monkeypatch.setattr(cc26, "ITEMS_PATH", target)
    monkeypatch.setattr(cc26, "REPORT_JSON", tmp_path / "r.json")
    monkeypatch.setattr(cc26, "REPORT_MD", tmp_path / "r.md")
    assert cc26._main([]) == 1
    assert target.read_text(encoding="utf-8") == "sentinel\n"


# --- the comparison it exists for ----------------------------------------------------
@needs_cc2026_run
def test_the_contrast_scores_the_mirrors_climatecheck_rows_only() -> None:
    from analysis import paired_contamination_delta as pcd
    result = pcd.compare(contrast="sonnet55-cc2026", resamples=200)
    # the mirror's 36 CovidQA rows are filed under TRIVIA+ and must not reach the reference
    assert result["pilot_reference"]["n_items"] == 264
    assert [s["n_items"] for s in result["sets"]] == [264]


@needs_cc2026_run
def test_the_contrast_refuses_runs_that_differ_in_configuration() -> None:
    from pathlib import Path

    from analysis import paired_contamination_delta as pcd
    sonnet55 = Path("results/predictions/predictions_20260928T203019Z_condA_effort_high.jsonl")
    nemotron = Path("results/predictions/predictions_20260928T155240Z_condA_reasoning_max.jsonl")
    with pytest.raises(ValueError, match="differ in"):
        pcd._same_config(sonnet55, nemotron)


# --- hydration ---------------------------------------------------------------------
def test_hydrate_routes_train2026_ids_and_never_loads_the_test_split(monkeypatch) -> None:
    item = {"item_id": f"{TRAIN2026_ID_PREFIX}claim0007:abs0000042", "benchmark": "climatecheck",
            "evidence": None, "query": None, "candidate": None, "gold_3class": "supported",
            "evidence_chars": 3, "candidate_chars": 2}
    source = {**item, "evidence": "abc", "candidate": "xy"}

    def refuse(*_args, **_kwargs):
        raise AssertionError("a train2026-only file must not load any other source")

    monkeypatch.setattr(hyd, "_source_index", refuse)
    monkeypatch.setitem(hyd._TRAIN_LOADERS, TRAIN2026_ID_PREFIX, ("the 2026 exposure probe", lambda **_: [source]))
    monkeypatch.setitem(hyd._TRAIN_LOADERS, train2025.TRAIN2025_ID_PREFIX, ("the 2025 exposure probe", refuse))
    (out,) = hyd.hydrate([item])
    assert (out["evidence"], out["candidate"]) == ("abc", "xy")
