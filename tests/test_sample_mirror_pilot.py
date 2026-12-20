"""The mirrored pilot: reproducibility, verbatim rows, and the mirroring itself."""

from __future__ import annotations

import copy
from collections import Counter

import pytest

from src import sample_mirror_pilot as smp
from src.artifacts import read_items, sha256_file, verify_sha256, write_items
from src.paths import MATCHED_ARM_ITEMS, is_full_benchmark_items


@pytest.fixture(scope="module")
def built() -> dict:
    return smp.build()


def test_the_committed_files_reproduce_byte_for_byte(built, tmp_path) -> None:
    for arm, path in smp.MIRROR_ITEMS.items():
        assert verify_sha256(path), f"{path} no longer matches its sidecar"
        assert write_items(tmp_path / path.name, built["mirror"][arm]) == sha256_file(path)


def test_every_row_is_a_verbatim_row_of_its_arm(built) -> None:
    # the cache reuse depends on this: same item_id, nothing added or altered
    for arm in smp.ARMS:
        arm_rows = {r["item_id"]: r for r in read_items(MATCHED_ARM_ITEMS[arm])}
        rows = built["mirror"][arm]
        assert len(rows) == smp.PER_ARM == 300
        assert len({r["item_id"] for r in rows}) == 300
        assert all(arm_rows[r["item_id"]] == r for r in rows)


def test_the_committed_files_carry_no_source_text() -> None:
    for path in smp.MIRROR_ITEMS.values():
        for row in read_items(path):
            assert not any(row.get(k) for k in ("evidence", "candidate", "query")), row["item_id"]


@pytest.mark.parametrize("dim", ["gold_3class", "arm_band", "arm_source"])
def test_every_marginal_mirrors_its_arm_within_one_point(built, dim) -> None:
    for arm, a in built["report"]["arms"].items():
        for key, n in a["marginals"]["arm"][dim].items():
            m = a["marginals"]["mirror"][dim].get(key, 0)
            assert abs(m / a["mirror_rows"] - n / a["arm_rows"]) < 0.01, (arm, dim, key)


def test_each_cell_gets_exactly_its_allocated_quota(built) -> None:
    for arm in smp.ARMS:
        want = {k: v for k, v in smp.allocate(read_items(MATCHED_ARM_ITEMS[arm]), smp.PER_ARM).items() if v}
        assert dict(Counter(smp.cell_key(r) for r in built["mirror"][arm])) == want


def test_the_label_mix_is_its_own_best_rounding(built) -> None:
    # joint-cell rounding had left `contradicted` at 70/300 on the scientific arm (exact 68.9)
    for arm in smp.ARMS:
        rows = read_items(MATCHED_ARM_ITEMS[arm])
        want = smp.largest_remainder(smp.PER_ARM, dict(Counter(r["gold_3class"] for r in rows)),
                                     list(smp.GOLD_3CLASS))
        assert dict(Counter(r["gold_3class"] for r in built["mirror"][arm])) == \
            {g: n for g, n in want.items() if n}
    assert built["report"]["arms"]["scientific"]["marginals"]["mirror"]["gold_3class"] == \
        {"supported": 212, "contradicted": 69, "not_mentioned": 19}


@pytest.mark.parametrize("axis", [0, 2])          # 0 = source, 2 = length band
def test_the_label_rebalance_never_moves_a_band_or_source_total(axis) -> None:
    for arm in smp.ARMS:
        rows = read_items(MATCHED_ARM_ITEMS[arm])
        def marginal(quota: dict[str, int]) -> Counter:
            out: Counter = Counter()
            for cell, n in quota.items():
                out[cell.split("|")[axis]] += n
            return +out
        assert marginal(smp.allocate(rows, smp.PER_ARM)) == marginal(smp.allocate_joint(rows, smp.PER_ARM))


def test_covidqa_is_in_the_scientific_mirror_in_proportion(built) -> None:
    # the balanced pilot has none — this is one of the two reasons the mirror exists
    source = built["report"]["arms"]["scientific"]["marginals"]["mirror"]["arm_source"]
    assert source == {"climatecheck": 264, "covidqa": 36}


def test_every_drawn_cluster_is_complete(built) -> None:
    # whole claims / whole answers, never a partial cluster (the ClimateCheck 2.00-vs-6.22 fix)
    for arm in smp.ARMS:
        arm_sizes = Counter(r["cluster_id"] for r in read_items(MATCHED_ARM_ITEMS[arm]))
        for cluster, n in Counter(r["cluster_id"] for r in built["mirror"][arm]).items():
            assert n == arm_sizes[cluster], (arm, cluster)


@pytest.mark.parametrize("stat", ["mean_size", "effective_size"])
def test_cluster_structure_mirrors_the_arm_within_five_percent(built, stat) -> None:
    for arm, a in built["report"]["arms"].items():
        for source, cs in a["cluster_structure"].items():
            assert abs(cs["mirror"][stat] / cs["arm"][stat] - 1) < 0.05, (arm, source, stat)


@pytest.mark.parametrize("stat", ["median", "mean"])
def test_document_length_mirrors_the_arm_within_three_percent(built, stat) -> None:
    for arm, a in built["report"]["arms"].items():
        L = a["evidence_chars"]
        assert abs(L["mirror"][stat] / L["arm"][stat] - 1) < 0.03, (arm, stat)


def test_the_draw_is_deterministic(built) -> None:
    again = smp.build()
    assert again["mirror"] == built["mirror"]


def test_every_row_carries_strata_arm_so_the_runner_guards_engage(built) -> None:
    # run.py refuses --limit/--benchmark and report.py refuses --balanced on strata.arm
    for arm in smp.ARMS:
        assert {r["strata"]["arm"] for r in built["mirror"][arm]} == {arm}


def test_the_mirror_is_never_filed_as_a_full_benchmark() -> None:
    for path in smp.MIRROR_ITEMS.values():
        assert not is_full_benchmark_items(path)


def test_it_stops_when_an_arm_file_drifts(monkeypatch) -> None:
    monkeypatch.setitem(smp.EXPECTED_ARM_ROWS, "scientific", 1)
    with pytest.raises(smp.MirrorPilotError, match="it was frozen with"):
        smp.build()


def test_a_band_stamp_that_disagrees_with_the_length_is_refused() -> None:
    row = copy.deepcopy(read_items(MATCHED_ARM_ITEMS["general"])[0])
    row["strata"]["arm_band"] = ">=20K" if row["strata"]["arm_band"] != ">=20K" else "<1K"
    with pytest.raises(smp.MirrorPilotError, match="derives as"):
        smp.cell_key(row)


def test_it_refuses_to_overwrite(monkeypatch, tmp_path) -> None:
    target = tmp_path / "items_mirror_pilot_scientific.jsonl"
    target.write_text("sentinel\n", encoding="utf-8")
    monkeypatch.setattr(smp, "MIRROR_ITEMS", {"scientific": target, "general": tmp_path / "g.jsonl"})
    monkeypatch.setattr(smp, "REPORT_JSON", tmp_path / "r.json")
    monkeypatch.setattr(smp, "REPORT_MD", tmp_path / "r.md")
    assert smp._main([]) == 1
    assert target.read_text(encoding="utf-8") == "sentinel\n"
