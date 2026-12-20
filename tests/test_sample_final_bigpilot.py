"""The big final-benchmark pilot: reproducible, verbatim rows, the whole final pilot inside it,
halves in the benchmark's own proportion, and each half's label mix and document lengths inside every length band
close to its arm's."""

from __future__ import annotations

import statistics
from collections import Counter

import pytest

from src import final_benchmark as FB
from src import sample_final_bigpilot as B
from src.artifacts import read_items, verify_sha256, write_items
from src.sample_final_pilot import STEPS, fine_label, labels_of, matched_label, unit_of

BANDS = ("<1K", "1K-2.5K", "2.5K-5K", "5K-12K", "12K-20K", ">=20K")


@pytest.fixture(scope="module")
def built() -> dict:
    return B.build()


@pytest.fixture(scope="module")
def committed() -> dict[str, list[dict]]:
    return {arm: read_items(path) for arm, path in B.BIGPILOT_ITEMS.items()}


@pytest.fixture(scope="module")
def benchmark() -> dict[str, list[dict]]:
    return FB.complete_items()


# ── the files ─────────────────────────────────────────────────────────────────────────

def test_the_committed_files_reproduce_byte_for_byte(built, tmp_path) -> None:
    for arm, path in B.BIGPILOT_ITEMS.items():
        out = tmp_path / path.name
        write_items(out, built["big"][arm])
        assert out.read_bytes() == path.read_bytes(), arm


def test_the_sidecars_match_the_files() -> None:
    for path in B.BIGPILOT_ITEMS.values():
        assert verify_sha256(path)


def test_the_halves_are_in_the_benchmarks_own_proportion(committed) -> None:
    sizes = {arm: len(rows) for arm, rows in committed.items()}
    assert sizes == B.arm_sizes(B.TOTAL) == {"scientific": 479, "general": 491}


def test_the_whole_final_pilot_is_inside(committed) -> None:
    for arm, rows in FB.pilot_items().items():
        assert {r["item_id"] for r in rows} <= {r["item_id"] for r in committed[arm]}, arm


def test_every_row_is_a_verbatim_row_of_the_final_benchmark(committed, benchmark) -> None:
    for arm, rows in committed.items():
        by_id = {r["item_id"]: r for r in benchmark[arm]}
        ids = [r["item_id"] for r in rows]
        assert ids == sorted(set(ids))
        assert all(by_id[r["item_id"]] == r for r in rows), arm


def test_every_drawn_unit_is_complete(committed, benchmark) -> None:
    for arm, rows in committed.items():
        in_arm = Counter(unit_of(r) for r in benchmark[arm])
        assert all(n == in_arm[u] for u, n in Counter(unit_of(r) for r in rows).items()), arm


# ── the mix ───────────────────────────────────────────────────────────────────────────

def test_every_step_and_matched_label_holds_its_arms_share_within_half_a_point(committed, benchmark) -> None:
    for arm, rows in committed.items():
        for step in STEPS:
            for label in labels_of(step):
                share = lambda rs: sum(1 for r in rs if r["strata"]["arm_step"] == step  # noqa: E731
                                       and matched_label(r) == label) / len(rs)
                assert abs(share(rows) - share(benchmark[arm])) <= 0.005, (arm, step, label)


@pytest.mark.parametrize("dim", ["source", "label", "two_class", "band", "version"])
def test_every_marginal_mirrors_its_arm_within_half_a_point(built, dim) -> None:
    for a in built["report"]["arms"].values():
        n, size = a["arm_rows"], a["big_pilot_rows"]
        mine, arm = a["marginals"]["big_pilot"][dim], a["marginals"]["arm"][dim]
        for k, v in arm.items():
            assert abs(mine.get(k, 0) / size - v / n) <= 0.005, (dim, k)


def test_inside_every_band_the_label_mix_is_within_three_points(committed, benchmark) -> None:
    for arm, rows in committed.items():
        for band in BANDS:
            mine = [fine_label(r) for r in rows if r["strata"]["arm_band"] == band]
            ref = [fine_label(r) for r in benchmark[arm] if r["strata"]["arm_band"] == band]
            for label, n in Counter(ref).items():
                assert abs(Counter(mine)[label] / len(mine) - n / len(ref)) <= 0.03, (arm, band, label)


@pytest.mark.parametrize("stat, bound", [(statistics.fmean, 0.05), (statistics.median, 0.08)])
def test_inside_every_band_the_document_length_is_close_to_the_arms(committed, benchmark, stat, bound) -> None:
    for arm, rows in committed.items():
        for band in BANDS:
            mine = [r["evidence_chars"] for r in rows if r["strata"]["arm_band"] == band]
            ref = [r["evidence_chars"] for r in benchmark[arm] if r["strata"]["arm_band"] == band]
            assert abs(stat(mine) / stat(ref) - 1) <= bound, (arm, band)


# ── the pieces ────────────────────────────────────────────────────────────────────────

def test_the_apportionment_keeps_every_floor_and_capacity() -> None:
    pools = {"a": 50, "b": 30, "c": 20}
    got = B._apportion(10, pools, {"c": 4}, ["a", "b", "c"], capacity={"b": 1})
    assert sum(got.values()) == 10 and got["c"] >= 4 and got["b"] <= 1


def test_a_cell_only_whole_units_too_big_can_fill_is_found() -> None:
    pool = ([{"item_id": f"cap:p1:{i}", "cluster_id": "p1", "strata": {"arm_source": "cap_english"}} for i in range(7)]
            + [{"item_id": "cap:p2:0", "cluster_id": "p2", "strata": {"arm_source": "cap_english"}}])
    cell_of = {r["item_id"]: ("x" if r["cluster_id"] == "p1" else "y") for r in pool}
    assert B.unreachable(pool, cell_of, {"x": 1, "y": 1}) == {"x": 0}


def test_the_swapped_median_is_the_median_of_the_swapped_list() -> None:
    A = [1, 3, 5, 7, 9, 11]
    for out in A:
        for inn in (0, 4, 8, 12):
            rest = sorted([x for i, x in enumerate(A) if i != A.index(out)] + [inn])
            assert B._median_swapped(A, out, inn) == statistics.median(rest)


def test_it_refuses_to_overwrite(capsys) -> None:
    assert all(p.exists() for p in B.BIGPILOT_ITEMS.values())
    assert B._main([]) == 1
    assert "refusing to overwrite" in capsys.readouterr().err
