"""The final matched benchmark's three-class version (``src/sample_final_threeclass.py``).

The committed files are what a fresh build writes, byte for byte; they are a strict subset of the
complete version (every line verbatim, in order); and option 4's three promises hold again on three
labels, except the one declared gap in ``12K-20K``. Needs only the committed item files.
"""

from __future__ import annotations

from collections import Counter

import pytest

from src import sample_final_threeclass as T
from src.artifacts import sha256_file, verify_sha256
from src.paths import (FINAL_BENCHMARK_ITEMS, FINAL_BENCHMARK_THREECLASS_ITEMS, FINAL_BENCHMARK_THREECLASS_SHA256)
from src.sample_bandmatched_arms import BandMatchError, _within_rounding, serialize
from src.sample_matched_arms import ARM_BAND_NAMES, ARM_GENERAL, ARM_SCIENTIFIC


@pytest.fixture(scope="module")
def built():
    return T.build()


def test_the_committed_files_are_a_fresh_build_byte_for_byte(built):
    for arm, path in FINAL_BENCHMARK_THREECLASS_ITEMS.items():
        assert path.read_bytes() == serialize(built["arms"][arm])
        assert verify_sha256(path) and sha256_file(path) == FINAL_BENCHMARK_THREECLASS_SHA256[arm]


def test_it_is_a_strict_subset_every_line_verbatim_in_order():
    for arm in (ARM_SCIENTIFIC, ARM_GENERAL):
        complete = FINAL_BENCHMARK_ITEMS[arm].read_text(encoding="utf-8").splitlines()
        subset = FINAL_BENCHMARK_THREECLASS_ITEMS[arm].read_text(encoding="utf-8").splitlines()
        it = iter(complete)
        assert all(any(line == c for c in it) for line in subset)   # a subsequence: verbatim and in order
        assert len(subset) < len(complete)


def test_the_sizes_and_what_left(built):
    sci, gen = built["arms"][ARM_SCIENTIFIC], built["arms"][ARM_GENERAL]
    assert (len(sci), len(gen)) == (1_832, 1_882)
    assert not any(r["benchmark"] == "cap" or r["gold_3class"] is None for r in sci + gen)
    complete_sci = built["complete"][ARM_SCIENTIFIC]
    assert len(complete_sci) - len(sci) == sum(r["benchmark"] == "cap" for r in complete_sci) == 124
    left = {r["item_id"] for r in built["complete"][ARM_GENERAL]} - {r["item_id"] for r in gen}
    assert len(left) == 127
    bands = Counter(r["strata"]["arm_band"] for r in built["complete"][ARM_GENERAL] if r["item_id"] in left)
    assert bands == {"12K-20K": 18, ">=20K": 109}


def test_the_three_promises_hold_except_the_declared_gap(built):
    sci, gen = built["arms"][ARM_SCIENTIFIC], built["arms"][ARM_GENERAL]
    s_band = Counter(r["strata"]["arm_band"] for r in sci)
    g_band = Counter(r["strata"]["arm_band"] for r in gen)
    assert _within_rounding({b: g_band[b] for b in ARM_BAND_NAMES}, {b: s_band[b] for b in ARM_BAND_NAMES})
    s_step = Counter(T.step_of(r) for r in sci if r["strata"]["arm_band"] == ">=20K")
    g_step = Counter(T.step_of(r) for r in gen if r["strata"]["arm_band"] == ">=20K")
    assert _within_rounding(dict(g_step), dict(s_step))
    for cell in T.CELLS:
        s = T.labels([r for r in sci if T.in_cell(r, *cell)])
        g = T.labels([r for r in gen if T.in_cell(r, *cell)])
        assert _within_rounding(g, s) == (cell != ("12K-20K", None))
    s12 = T.labels([r for r in sci if T.in_cell(r, "12K-20K", None)])
    g12 = T.labels([r for r in gen if T.in_cell(r, "12K-20K", None)])
    assert g12 == {"supported": 146, "contradicted": 26, "not_mentioned": 18}
    assert s12 == {"supported": 142, "contradicted": 17, "not_mentioned": 26}
    assert _within_rounding({"s": g12["supported"], "u": 44}, {"s": s12["supported"], "u": 43})


def test_the_four_shorter_bands_are_untouched(built):
    for arm in (ARM_SCIENTIFIC, ARM_GENERAL):
        for band in T.SHORT_BANDS:
            want = [r for r in built["complete"][arm] if r["strata"]["arm_band"] == band]
            assert [r for r in built["arms"][arm] if r["strata"]["arm_band"] == band] == want


def test_cell_targets_follows_the_scientific_mix_or_states_why_not():
    exact, ok = T.cell_targets(20, {"supported": 10, "contradicted": 5, "not_mentioned": 5},
                               {"supported": 30, "contradicted": 30, "not_mentioned": 30})
    assert ok and exact == {"supported": 10, "contradicted": 5, "not_mentioned": 5}
    short, ok = T.cell_targets(20, {"supported": 10, "contradicted": 5, "not_mentioned": 5},
                               {"supported": 30, "contradicted": 30, "not_mentioned": 2})
    assert not ok and short == {"supported": 10, "contradicted": 8, "not_mentioned": 2}
    with pytest.raises(BandMatchError):
        T.cell_targets(20, {"supported": 10, "contradicted": 5, "not_mentioned": 5},
                       {"supported": 3, "contradicted": 30, "not_mentioned": 30})


def test_the_draw_is_reproducible(built):
    again = T.build()
    assert [r["item_id"] for r in again["arms"][ARM_GENERAL]] == [r["item_id"] for r in built["arms"][ARM_GENERAL]]
