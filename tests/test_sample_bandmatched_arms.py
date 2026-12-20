"""The band-matched arms (``src/sample_bandmatched_arms.py``).

Two layers. The synthetic tests pin the rules: the length steps, apportionment beyond the pool,
the non-monotone feasibility largest remainder creates, cell merging, the split between the
arms, the draw's prefix property (which the lost-to-length accounting rests on), the stamps and
the report's guard against internal references. The ``dataset``-marked tests pin the build:
the committed arms and report are exactly what a fresh build produces, and every promise the
construction makes holds on them.
"""

from __future__ import annotations

import random
import re
from collections import Counter
from fractions import Fraction
from pathlib import Path

import pytest

from src import sample_bandmatched_arms as B
from src.artifacts import read_items, verify_sha256, write_items
from src.loaders.msumbench import DEFAULT_FILE as MSUMBENCH_FILE
from src.paths import BANDMATCHED_ARM_ITEMS, FULL_BENCHMARKS_RUN, is_full_benchmark_items, tier_for
from src.sample_matched_arms import ARM_GENERAL, ARM_SCIENTIFIC, _draw_round_robin, largest_remainder
from src.schema import GOLD_3CLASS, validate_item

REPO = Path(__file__).resolve().parents[1]
needs_data = pytest.mark.skipif(not (REPO / MSUMBENCH_FILE).is_file(),
                                reason="the MSumBench release is not cloned here")


def _item(item_id: str, n_chars: int, gold: str, *, cluster: str | None = None, benchmark: str = "triviaplus",
          src: str = "drop") -> dict:
    return {
        "item_id": item_id, "benchmark": benchmark, "domain": "general", "task_type": "rag_qa_faithfulness",
        "cluster_id": cluster or f"c:{item_id}", "evidence": "e" * n_chars, "query": None, "candidate": "c",
        "gold_3class": gold, "gold_binary": 0 if gold == "supported" else 1, "gold_label_source": "test",
        "strata": {"src": src}, "evidence_chars": n_chars, "candidate_chars": 1, "sample_weight": 1.0,
    }


# ── the length steps ──────────────────────────────────────────────────────────────────

def test_only_the_longest_band_is_cut_into_steps():
    """20K steps for >=20K only; 5K-12K and 12K-20K are matched whole."""
    assert {b: [s[0] for s in steps] for b, steps in B.LENGTH_STEPS.items()} == {
        ">=20K": ["20K-40K", "40K-60K", "60K-80K", "80K-100K", ">=100K"],
    }


def test_a_step_set_with_a_gap_is_refused(monkeypatch):
    broken = {">=20K": (("20K-40K", 20_000, 40_000), ("40K-60K", 41_000, 60_000), (">=60K", 60_000, None))}
    monkeypatch.setattr(B, "LENGTH_STEPS", broken)
    with pytest.raises(B.BandMatchError, match="gap or overlap"):
        B._assert_steps_partition_bands()


def test_steps_for_a_band_that_does_not_exist_are_refused(monkeypatch):
    monkeypatch.setattr(B, "LENGTH_STEPS", {"20K-40K": ((">=20K", 20_000, None),)})
    with pytest.raises(B.BandMatchError, match="bands that do not exist"):
        B._assert_steps_partition_bands()


@pytest.mark.parametrize("lo, hi, name", [(5_000, 7_500, "5K-7.5K"), (40_000, None, ">=40K"),
                                          (60_000, 100_000, "60K-100K"), (12_000, 20_000, "12K-20K")])
def test_span_names(lo, hi, name):
    assert B.span_name(lo, hi) == name


# ── apportionment ─────────────────────────────────────────────────────────────────────

def _hamilton(total: int, weights: dict[str, int], order: list[str]) -> dict[str, int]:
    """Exact Hamilton with Fractions and largest_remainder's documented tie rules."""
    pool = sum(weights.values())
    exact = {k: Fraction(w * total, pool) for k, w in weights.items()}
    seats = {k: int(v) for k, v in exact.items()}
    left = total - sum(seats.values())
    for k in sorted(weights, key=lambda k: (-(exact[k] - seats[k]), -weights[k], order.index(k)))[:left]:
        seats[k] += 1
    return seats


def test_apportion_is_largest_remainder_within_the_pool_and_hamilton_beyond_it():
    rng = random.Random(20260731)
    order = ["a", "b", "c"]
    for _ in range(2_000):
        weights = {k: rng.randint(1, 60) for k in order}
        total = rng.randint(0, 4 * sum(weights.values()))
        got = B.apportion(total, weights, order)
        assert got == _hamilton(total, weights, order), (total, weights)
        assert sum(got.values()) == total
        if total <= sum(weights.values()):
            assert got == largest_remainder(total, weights, order)


def test_feasibility_is_not_a_threshold():
    """The case the docstring names: a smaller size can break a pool a larger one fits."""
    target = {"supported": 160, "contradicted": 48, "not_mentioned": 13}
    available = {"supported": 34, "contradicted": 6, "not_mentioned": 1}
    sizes = B.feasible_counts(target, available)
    assert 23 in sizes and 26 in sizes and 24 not in sizes and 25 not in sizes
    assert max(sizes) == 26


# ── cells and merges ──────────────────────────────────────────────────────────────────

def _labels(n_sup: int, n_con: int, n_nm: int, at: int, prefix: str) -> list[dict]:
    out = []
    for gold, n in (("supported", n_sup), ("contradicted", n_con), ("not_mentioned", n_nm)):
        out += [_item(f"{prefix}:{gold}:{at}:{k}", at, gold) for k in range(n)]
    return out


def test_an_empty_step_merges_with_its_shorter_neighbour():
    gen = _labels(10, 4, 2, 25_000, "g") + _labels(8, 3, 1, 45_000, "g") + _labels(5, 2, 1, 70_000, "g")
    sci = _labels(9, 3, 2, 25_000, "s") + _labels(7, 2, 1, 45_000, "s")       # nothing from 60K up
    cells, merges = B.plan_cells(">=20K", sci, gen)
    assert [c.name for c in cells] == ["20K-40K", ">=40K"]
    assert [m["step"] for m in merges] == [">=100K", ">=80K", ">=60K"]
    assert merges[0]["reason"] == "neither pool has an item there"
    assert merges[-1]["reason"] == "the scientific pool has no item there"


def test_a_missing_label_forces_a_merge_and_the_first_step_merges_upward():
    gen = (_labels(10, 4, 2, 25_000, "g") + _labels(8, 3, 1, 45_000, "g") + _labels(6, 2, 1, 65_000, "g")
           + _labels(4, 1, 1, 85_000, "g"))
    sci = (_labels(9, 3, 0, 25_000, "s") + _labels(7, 2, 1, 45_000, "s") + _labels(6, 2, 1, 65_000, "s")
           + _labels(3, 1, 1, 85_000, "s"))
    cells, merges = B.plan_cells(">=20K", sci, gen)
    assert [c.name for c in cells] == ["20K-60K", "60K-80K", ">=80K"]
    assert merges[-1] == {"band": ">=20K", "step": "20K-40K", "merged_with": "40K-60K", "into": "20K-60K",
                          "reason": "the scientific pool has no not-mentioned item there, which the general shares need"}


def test_a_stepped_band_that_cannot_be_matched_even_whole_stops_the_build():
    gen = _labels(10, 4, 2, 25_000, "g")
    sci = _labels(9, 0, 2, 25_000, "s")
    with pytest.raises(B.BandMatchError, match="cannot be matched even whole"):
        B.plan_cells(">=20K", sci, gen)


@pytest.mark.parametrize("band, at", [("<1K", 500), ("5K-12K", 8_000), ("12K-20K", 15_000)])
def test_a_band_without_steps_is_one_cell(band, at):
    cells, merges = B.plan_cells(band, _labels(3, 2, 1, at, "s"), _labels(5, 2, 1, at, "g"))
    assert [c.name for c in cells] == [band] and cells[0].steps == () and merges == []


def test_a_band_without_steps_that_cannot_be_matched_stops_the_build():
    """There is no neighbour to merge with: cells never cross a band edge."""
    with pytest.raises(B.BandMatchError, match="band 12K-20K cannot be matched: the scientific pool has no contradicted"):
        B.plan_cells("12K-20K", _labels(9, 0, 2, 13_000, "s"), _labels(10, 4, 2, 13_000, "g"))


# ── the split between the arms ───────────────────────────────────────────────────────

def test_the_split_minimises_the_comparisons_variance_factor():
    G = [243, 221]
    feas = [list(range(0, 163)), [n for n in range(0, 27) if n not in (24, 25)]]
    ch = B.choose_long_band(G, feas)
    best = ch["chosen"]
    assert best["objective"] == min(c["objective"] for c in ch["candidates"])
    assert (best["n_general"], best["n_scientific"]) == (282, 188)
    assert best["general"] == [243, 39] and best["scientific"] == [162, 26]
    # keeping the general arm whole would leave the scientific arm far smaller
    assert ch["max_total"]["n_general"] == 464 and ch["max_total"]["n_scientific"] < 60


def test_both_arms_follow_the_same_step_shares_within_rounding():
    rng = random.Random(7)
    for _ in range(200):
        T = rng.randint(1, 4)
        G = [rng.randint(5, 300) for _ in range(T)]
        feas = [list(range(0, rng.randint(1, 300) + 1)) for _ in range(T)]
        best = B.choose_long_band(G, feas)["chosen"]
        W = dict(zip(map(str, range(T)), best["weights"]))
        for counts in (best["general"], best["scientific"]):
            assert B._within_rounding(dict(zip(map(str, range(T)), counts)), W)
        assert all(g <= cap for g, cap in zip(best["general"], G))
        assert all(s in f for s, f in zip(best["scientific"], feas))


# ── the draw ──────────────────────────────────────────────────────────────────────────

def test_a_longer_draw_starts_with_the_shorter_one():
    """The lost-to-length accounting reads one ordering at two points; that is only sound if
    drawing n items is exactly the first n of drawing more."""
    pool = [_item(f"x:{k}", 6_000, "supported", cluster=f"c{k % 7}") for k in range(40)]
    used = Counter({"c1": 2, "c3": 1})
    long = _draw_round_robin(pool, 30, random.Random("s"), used=Counter(used))
    short = _draw_round_robin(pool, 12, random.Random("s"), used=Counter(used))
    assert [i["item_id"] for i in long[:12]] == [i["item_id"] for i in short]


def test_the_draw_spreads_over_clusters_before_repeating_one():
    pool = [_item(f"x:{k}", 6_000, "supported", cluster=f"c{k % 5}") for k in range(20)]
    drawn = _draw_round_robin(pool, 5, random.Random("t"), used=Counter())
    assert len({i["cluster_id"] for i in drawn}) == 5


# ── stamps, sources, the report guard ─────────────────────────────────────────────────

def test_a_stamp_adds_exactly_the_stamps():
    item = _item("triviaplus:train:resp0001:sent00", 6_000, "supported")
    cell = B.Cell(">=20K", 20_000, 40_000, ("20K-40K",))
    out = B.stamp(item, ARM_GENERAL, cell, (None, 0))
    assert {k: v for k, v in out["strata"].items() if k not in B._STAMPS} == item["strata"]
    assert out["strata"]["arm_step"] == "20K-40K" and out["strata"]["arm_source"] == "triviaplus_general"


def test_a_loader_field_named_like_a_stamp_is_refused():
    item = _item("triviaplus:train:resp0001:sent00", 6_000, "supported")
    item["strata"]["arm"] = "general"
    with pytest.raises(B.BandMatchError, match="already sets"):
        B.stamp(item, ARM_GENERAL, B.Cell(">=20K", 20_000, 40_000, ("20K-40K",)), (None, 0))


@pytest.mark.parametrize("item_id, benchmark, src, expected", [
    ("climatecheck:test:claim0001:abs0000001", "climatecheck", None, "climatecheck_test"),
    ("climatecheck:train2026:claim0001:abs0000001", "climatecheck", None, "climatecheck_train2026"),
    ("triviaplus:test:resp0001:sent00", "triviaplus", "covid", "covidqa"),
    ("triviaplus:test:resp0001:sent00", "triviaplus", "nq", "triviaplus_general"),
    ("msumbench:pubmed:PMC1:gpt-4o:s00", "msumbench", None, "msumbench_medical"),
])
def test_source_of(item_id, benchmark, src, expected):
    assert B.source_of(_item(item_id, 10, "supported", benchmark=benchmark, src=src)) == expected


def test_a_climatecheck_train2025_item_has_no_source_here():
    with pytest.raises(B.BandMatchError, match="neither the test split nor train 2026"):
        B.source_of(_item("climatecheck:train2025:claim0001:abs0000001", 10, "supported", benchmark="climatecheck"))


@pytest.mark.parametrize("leak", ["see D-97", "items/items_bandmatched_general.jsonl", "src.sample_bandmatched_arms",
                                  "run sample_bandmatched_arms.py", r"C:\Users\x"])
def test_the_report_guard_catches_internal_references(leak):
    assert re.search(B._FORBIDDEN_IN_REPORT, f"some text {leak} more")


def test_within_rounding():
    assert B._within_rounding({"a": 7, "b": 4, "c": 2}, {"a": 46, "b": 23, "c": 10})
    assert not B._within_rounding({"a": 9, "b": 2, "c": 2}, {"a": 46, "b": 23, "c": 10})


def test_serialize_is_what_write_items_writes(tmp_path):
    rows = [_item("x:1", 10, "supported"), _item("x:2", 20, "contradicted")]
    path = tmp_path / "x.jsonl"
    write_items(path, rows)
    assert path.read_bytes() == B.serialize(rows)


# ── the build ─────────────────────────────────────────────────────────────────────────

@pytest.fixture(scope="module")
def built():
    return B.build()


@needs_data
@pytest.mark.dataset
def test_the_committed_arms_are_a_fresh_build_byte_for_byte(built):
    for arm, path in B.ITEM_PATHS.items():
        assert verify_sha256(REPO / path)
        assert (REPO / path).read_bytes() == B.serialize(built["arms"][arm]), path


@needs_data
@pytest.mark.dataset
def test_the_arms_keep_every_promise(built):
    arms = built["arms"]
    sci, gen = arms[ARM_SCIENTIFIC], arms[ARM_GENERAL]
    ids = [r["item_id"] for r in sci + gen]
    assert len(ids) == len(set(ids))
    assert {r["strata"]["arm_source"] for r in gen} == {"triviaplus_general"}
    assert {r["strata"]["arm_source"] for r in sci} == set(B.SCIENTIFIC_SOURCES)
    assert not any(r["strata"].get("src") == "covid" or r["strata"].get("is_supplementary") for r in gen)
    for r in sci + gen:
        validate_item(r)
        assert r["evidence"] is None and r["query"] is None and r["candidate"] is None
        assert set(B._STAMPS) <= set(r["strata"]) and r["sample_weight"] == 1.0
    # the general arm keeps every item of every band without steps (all but >=20K)
    for band in [b for b in ("<1K", "1K-2.5K", "2.5K-5K", "5K-12K", "12K-20K") if b not in B.LENGTH_STEPS]:
        pool = [i for i in built["pools"]["triviaplus_general"].pool if B.arm_band(i["evidence_chars"]) == band]
        kept = {r["item_id"] for r in gen if r["strata"]["arm_band"] == band}
        assert kept == {i["item_id"] for i in pool}
    B.check_arms(arms, built["plans"])   # every label and step share within rounding


@needs_data
@pytest.mark.dataset
def test_the_label_shares_match_band_by_band_and_step_by_step(built):
    for row in B.label_gaps(built["arms"], built["plans"]):
        n_s, n_g = row["shares"][ARM_SCIENTIFIC]["n"], row["shares"][ARM_GENERAL]["n"]
        assert row["max_abs_gap"] < 100 * (1 / n_s + 1 / n_g), row


@needs_data
@pytest.mark.dataset
def test_the_longest_band_merges_as_recorded(built):
    plan = next(p for p in built["plans"] if p.band == ">=20K")
    assert [c.name for c in plan.cells] == ["20K-40K", ">=40K"]
    assert [(m["step"], m["merged_with"]) for m in plan.merges] == [
        (">=100K", "80K-100K"), (">=80K", "60K-80K"), (">=60K", "40K-60K")]


@needs_data
@pytest.mark.dataset
def test_the_drops_reproduce_their_reports(built):
    pools = built["pools"]
    drops = {name: {d["rule"]: sum(d["removed"].values()) for d in p.drops} for name, p in pools.items()}
    assert drops["msumbench_medical"] == {"section4": 6, "no_class": 31, "dedup_conflict": 0, "dedup_duplicate": 0}
    assert drops["covidqa"] == {"supplementary": 1, "dedup_conflict": 0, "dedup_duplicate": 3}
    assert drops["triviaplus_general"] == {"supplementary": 28, "dedup_conflict": 20, "dedup_duplicate": 71}
    assert drops["climatecheck_test"] == drops["climatecheck_train2026"] == {}
    assert {n: len(p.pool) for n, p in pools.items()} == {
        "climatecheck_test": 1_904, "climatecheck_train2026": 1_879, "covidqa": 150,
        "msumbench_medical": 1_034, "triviaplus_general": 3_285}


@needs_data
@pytest.mark.dataset
def test_every_row_is_a_verbatim_loader_row_plus_stamps(built):
    population = {i["item_id"]: i for p in built["pools"].values() for i in p.population}
    for arm, rows in built["arms"].items():
        for r in rows:
            source = population[r["item_id"]]
            plain = {**r, "strata": {k: v for k, v in r["strata"].items() if k not in B._STAMPS}}
            assert plain == {**source, "evidence": None, "query": None, "candidate": None}


@needs_data
@pytest.mark.dataset
def test_train_2026_rows_keep_their_exposure_stamp(built):
    rows = [r for r in built["arms"][ARM_SCIENTIFIC] if r["strata"]["arm_source"] == "climatecheck_train2026"]
    assert rows and all(r["strata"]["exposure_probe"] is True and r["strata"]["data_version"] == "2026" for r in rows)


@needs_data
@pytest.mark.dataset
def test_the_accounting_closes(built):
    for arm, acc in built["accounting"].items():
        for (band, source), v in acc.items():
            assert v["pool"] == v["lost_to_labels"] + v["lost_to_length"] + v["kept"]
            assert v["lost_to_labels"] >= 0 and v["lost_to_length"] >= 0
            if band not in B.LENGTH_STEPS:
                assert v["lost_to_length"] == 0   # only a stepped band is length-matched


def test_the_files_are_full_benchmarks():
    for path in BANDMATCHED_ARM_ITEMS.values():
        assert is_full_benchmark_items(path)
    assert tier_for(1_846, full_benchmark=True) == FULL_BENCHMARKS_RUN


def test_writing_over_the_arms_is_refused_before_anything_loads(monkeypatch, tmp_path, capsys):
    target = tmp_path / "exists.jsonl"
    target.write_text("{}\n", encoding="utf-8")
    monkeypatch.setattr(B, "OUTPUTS", (target,))
    monkeypatch.setattr(B, "build", lambda *_: pytest.fail("the guard must fire before the build"))
    assert B._main([]) == 1
    assert "refusing to overwrite" in capsys.readouterr().err


def test_the_committed_files_are_registered_and_hashed():
    for path in BANDMATCHED_ARM_ITEMS.values():
        if (REPO / path).exists():
            assert verify_sha256(REPO / path)
            assert all(r["strata"]["arm"] in (ARM_SCIENTIFIC, ARM_GENERAL) for r in read_items(REPO / path))
