"""The band-matched arms with equal band shares (``src/sample_bandmatched_equal_bands.py``).

Two layers, as for the band-matched arms. The synthetic tests pin the rules: the generalised split reduces to the
current build's long-band rule, both arms follow the common band shares within rounding, a stepped
band's size must fit its steps and then its labels, the draw takes only items the arm holds in the
cell, a changed current file stops the build, and the CLI refuses to overwrite. The ``dataset``-marked
tests pin the build: the committed files and report are a fresh build byte for byte, every row is a
verbatim row of the current arm, every match holds, and the current version is untouched.
"""

from __future__ import annotations

import random
from collections import Counter
from pathlib import Path

import pytest

from src import sample_bandmatched_arms as B
from src import sample_bandmatched_equal_bands as E
from src.artifacts import read_items, sha256_bytes, verify_sha256
from src.loaders.msumbench import DEFAULT_FILE as MSUMBENCH_FILE
from src.paths import (
    BANDMATCHED_ARM_ITEMS,
    BANDMATCHED_EQUALBANDS_ARM_ITEMS,
    FULL_BENCHMARKS_RUN,
    is_full_benchmark_items,
    tier_for,
)
from src.sample_matched_arms import ARM_BAND_NAMES, ARM_GENERAL, ARM_SCIENTIFIC

REPO = Path(__file__).resolve().parents[1]
needs_data = pytest.mark.skipif(not (REPO / MSUMBENCH_FILE).is_file(),
                                reason="the MSumBench release is not cloned here")
LONG = {"20K-40K": {"supported": 175, "contradicted": 56, "not_mentioned": 12},
        ">=40K": {"supported": 160, "contradicted": 48, "not_mentioned": 13}}


def _random_feasible(rng: random.Random, cap_max: int) -> list[int]:
    """Sizes 0..cap with a few holes below cap (largest remainder makes such holes)."""
    cap = rng.randint(1, cap_max)
    holes = {rng.randint(1, cap) for _ in range(rng.randint(0, 4))} - {cap}
    return [n for n in range(cap + 1) if n not in holes]


# ── the split between the arms ───────────────────────────────────────────────────────

def test_the_split_reduces_to_the_long_band_rule_when_the_general_side_takes_any_size():
    """The current build's rule treats the general side as 'any size up to G'; given exactly that, the
    generalised rule must return what it returns, candidate by candidate."""
    rng = random.Random(20260731)
    keys = ("breakpoint", "weights", "n_general", "n_scientific", "general", "scientific", "objective")
    for _ in range(120):
        T = rng.randint(1, 5)
        G = [rng.randint(1, 150) for _ in range(T)]
        feas = [_random_feasible(rng, 150) for _ in range(T)]
        ours = E.choose_band_shares({ARM_SCIENTIFIC: feas, ARM_GENERAL: [list(range(g + 1)) for g in G]})
        theirs = B.choose_long_band(G, feas)
        assert [{k: c[k] for k in keys} for c in ours["candidates"]] == \
               [{k: c[k] for k in keys} for c in theirs["candidates"]]
        assert {k: ours["chosen"][k] for k in keys} == {k: theirs["chosen"][k] for k in keys}


def test_both_arms_follow_the_common_band_shares_within_rounding():
    rng = random.Random(7)
    for _ in range(120):
        T = rng.randint(2, 5)
        feas = {arm: [_random_feasible(rng, 150) for _ in range(T)] for arm in (ARM_SCIENTIFIC, ARM_GENERAL)}
        ch = E.choose_band_shares(feas)
        best = ch["chosen"]
        W = dict(zip(map(str, range(T)), best["weights"]))
        for arm, key in ((ARM_SCIENTIFIC, "scientific"), (ARM_GENERAL, "general")):
            assert B._within_rounding(dict(zip(map(str, range(T)), best[key])), W)
            assert all(c in set(f) for c, f in zip(best[key], feas[arm]))
        assert best["objective"] == min(c["objective"] for c in ch["candidates"])


def test_a_band_one_arm_cannot_fill_is_refused():
    with pytest.raises(B.BandMatchError, match="cannot fill"):
        E.choose_band_shares({ARM_SCIENTIFIC: [[0], [0, 1, 2]], ARM_GENERAL: [[0, 1], [0, 1, 2]]})


# ── what a band can hold ─────────────────────────────────────────────────────────────

def test_an_arm_holding_its_whole_target_can_take_any_size():
    """Why the current build could treat the general side as 'any size up to G': at its own shares a
    pool fits every smaller size. Here that holds only where the general arm kept its whole pool."""
    target = {"supported": 530, "contradicted": 331, "not_mentioned": 34}
    assert B.feasible_counts(target, target) == list(range(896))


def test_a_band_without_steps_takes_the_sizes_its_labels_allow():
    labels = {"12K-20K": {"supported": 160, "contradicted": 48, "not_mentioned": 13}}
    t = E.BandTarget("12K-20K", ("12K-20K",), {"12K-20K": (12_000, 20_000)}, labels, None)
    held = {"12K-20K": {"supported": 34, "contradicted": 6, "not_mentioned": 1}}
    sizes = E.band_feasible(t, held)
    assert 23 in sizes and 26 in sizes and 24 not in sizes and 25 not in sizes and max(sizes) == 26


def test_a_stepped_band_must_fit_its_steps_and_then_its_labels():
    """Checked against a direct restatement: split over the steps, then over the labels, compare."""
    t = E.BandTarget(">=20K", ("20K-40K", ">=40K"), {"20K-40K": (20_000, 40_000), ">=40K": (40_000, None)},
                     LONG, {"20K-40K": 39_366, ">=40K": 6_318})
    held = {"20K-40K": {"supported": 117, "contradicted": 37, "not_mentioned": 8},
            ">=40K": {"supported": 19, "contradicted": 6, "not_mentioned": 1}}
    sizes = set(E.band_feasible(t, held))
    for n in range(162 + 26 + 1):
        split = B.apportion(n, t.steps, t.cells)
        fits = all(B.apportion(split[c], LONG[c], B.LABELS)[label] <= held[c][label]
                   for c in t.cells for label in B.LABELS)
        assert (n in sizes) == fits, n
    assert max(sizes) == 188 and len(sizes) < 189   # the nesting removes sizes below the maximum


# ── the draw ──────────────────────────────────────────────────────────────────────────

def _row(item_id: str, gold: str, cluster: str, band: str = "<1K", cell: str = "<1K") -> dict:
    return {"item_id": item_id, "benchmark": "triviaplus", "cluster_id": cluster, "gold_3class": gold,
            "evidence": None, "query": None, "candidate": None, "evidence_chars": 500,
            "strata": {"arm": ARM_GENERAL, "arm_band": band, "arm_step": cell, "arm_source": "triviaplus_general"}}


def test_the_draw_takes_only_items_the_arm_holds_in_the_cell_and_spreads_over_clusters():
    rows = [_row(f"x:{k:03d}", B.LABELS[k % 3], f"c{k % 6}") for k in range(36)]
    rows += [_row(f"y:{k:03d}", "supported", f"d{k}", band="1K-2.5K", cell="1K-2.5K") for k in range(5)]
    t = E.BandTarget("<1K", ("<1K",), {"<1K": (0, 1_000)},
                     {"<1K": {"supported": 530, "contradicted": 331, "not_mentioned": 34}}, None)
    take = {"<1K": {"<1K": {"supported": 4, "contradicted": 2, "not_mentioned": 1}}}
    kept = E.draw_arm(ARM_GENERAL, rows, [t], take)
    assert Counter(r["gold_3class"] for r in kept) == {"supported": 4, "contradicted": 2, "not_mentioned": 1}
    assert all(r["item_id"].startswith("x:") for r in kept)
    per_label = {label: Counter(r["cluster_id"] for r in kept if r["gold_3class"] == label) for label in B.LABELS}
    assert per_label["supported"] == {"c0": 2, "c3": 2}   # its only two clusters: two each, never 3 + 1
    assert per_label["contradicted"] == {"c1": 1, "c4": 1}
    assert sum(per_label["not_mentioned"].values()) == 1
    assert kept == E.draw_arm(ARM_GENERAL, rows, [t], take) == sorted(kept, key=lambda r: r["item_id"])


# ── pins, registration and the CLI ────────────────────────────────────────────────────

def test_a_changed_current_file_stops_the_build(monkeypatch, tmp_path):
    fake = tmp_path / "items_bandmatched_scientific.jsonl"
    fake.write_bytes(b'{"item_id":"x"}\n')
    monkeypatch.setitem(E.CURRENT_PATHS, ARM_SCIENTIFIC, fake)
    with pytest.raises(B.BandMatchError, match="pinned"):
        E.read_current()


def test_the_pins_are_the_current_files_and_point_at_them():
    assert E.CURRENT_PATHS == {ARM_SCIENTIFIC: BANDMATCHED_ARM_ITEMS["scientific"],
                               ARM_GENERAL: BANDMATCHED_ARM_ITEMS["general"]}
    for arm, path in E.CURRENT_PATHS.items():
        assert sha256_bytes((REPO / path).read_bytes()) == E.CURRENT_SHA256[arm]


def test_the_files_are_registered_as_full_benchmarks():
    assert E.ITEM_PATHS == {ARM_SCIENTIFIC: BANDMATCHED_EQUALBANDS_ARM_ITEMS["scientific"],
                            ARM_GENERAL: BANDMATCHED_EQUALBANDS_ARM_ITEMS["general"]}
    for path in BANDMATCHED_EQUALBANDS_ARM_ITEMS.values():
        assert is_full_benchmark_items(path)
    assert tier_for(1_801, full_benchmark=True) == FULL_BENCHMARKS_RUN


def test_writing_over_the_files_is_refused_before_anything_loads(monkeypatch, tmp_path, capsys):
    target = tmp_path / "exists.jsonl"
    target.write_text("{}\n", encoding="utf-8")
    monkeypatch.setattr(E, "OUTPUTS", (target,))
    monkeypatch.setattr(E, "build_equal_bands", lambda *_: pytest.fail("the guard must fire before the build"))
    assert E._main([]) == 1
    assert "refusing to overwrite" in capsys.readouterr().err


def test_a_dry_run_writes_nothing(monkeypatch, tmp_path):
    outs = (tmp_path / "s.jsonl", tmp_path / "s.sha256", tmp_path / "report.md")
    monkeypatch.setattr(E, "OUTPUTS", outs)
    monkeypatch.setattr(E, "REPORT_PATH", outs[2])
    monkeypatch.setattr(E, "ITEM_PATHS", {ARM_SCIENTIFIC: outs[0], ARM_GENERAL: outs[0]})
    monkeypatch.setattr(E, "build_equal_bands", lambda *_: {"stub": True})
    monkeypatch.setattr(E, "render_report", lambda _: "report\n")
    monkeypatch.setattr(E, "print_summary", lambda _: None)
    assert E._main(["--dry-run"]) == 0
    assert not any(p.exists() for p in outs)


# ── the build ─────────────────────────────────────────────────────────────────────────

@pytest.fixture(scope="module")
def built():
    return E.build_equal_bands()


@needs_data
@pytest.mark.dataset
def test_the_committed_files_are_a_fresh_build_byte_for_byte(built):
    for arm, path in E.ITEM_PATHS.items():
        assert verify_sha256(REPO / path)
        assert (REPO / path).read_bytes() == B.serialize(built["arms"][arm]), path


@needs_data
@pytest.mark.dataset
def test_the_current_version_is_untouched(built):
    for arm, path in E.CURRENT_PATHS.items():
        assert sha256_bytes((REPO / path).read_bytes()) == E.CURRENT_SHA256[arm]
        assert verify_sha256(REPO / path)


@needs_data
@pytest.mark.dataset
def test_every_row_is_a_verbatim_row_of_the_current_arm(built):
    for arm, rows in built["arms"].items():
        lines = E.current_lines(REPO / E.CURRENT_PATHS[arm])
        kept = {r["item_id"] for r in rows}
        assert B.serialize(rows) == b"".join(line for item_id, line in lines.items() if item_id in kept)
        assert all(r["strata"]["arm"] == arm for r in rows)
    ids = [r["item_id"] for rows in built["arms"].values() for r in rows]
    assert len(ids) == len(set(ids))


@needs_data
@pytest.mark.dataset
def test_the_counts_are_as_recorded(built):
    """Measured on the first build; a change here means the current version, the targets
    or the rule moved."""
    by_band = {arm: [sum(1 for r in rows if r["strata"]["arm_band"] == b) for b in ARM_BAND_NAMES]
               for arm, rows in built["arms"].items()}
    assert by_band == {ARM_SCIENTIFIC: [150, 761, 257, 254, 191, 188], ARM_GENERAL: [163, 828, 280, 277, 208, 205]}
    assert ARM_BAND_NAMES[built["choice"]["chosen"]["breakpoint"]] == "12K-20K"
    cut = {arm: Counter(r["strata"]["arm_source"] for r in built["current"][arm]) for arm in built["arms"]}
    for arm, rows in built["arms"].items():
        cut[arm].subtract(Counter(r["strata"]["arm_source"] for r in rows))
    assert +cut[ARM_SCIENTIFIC] == {"climatecheck_test": 32, "climatecheck_train2026": 13}
    assert +cut[ARM_GENERAL] == {"triviaplus_general": 1_142}


@needs_data
@pytest.mark.dataset
def test_every_share_matches_within_rounding(built):
    """Restated here, not through the module's own check: band shares, label shares per cell, steps."""
    arms, targets, weights = built["arms"], built["targets"], built["chosen"]["weights"]
    sizes = {arm: {b: sum(1 for r in rows if r["strata"]["arm_band"] == b) for b in ARM_BAND_NAMES}
             for arm, rows in arms.items()}
    for arm in arms:
        assert B._within_rounding(sizes[arm], dict(zip(ARM_BAND_NAMES, weights)))
    n_s, n_g = len(arms[ARM_SCIENTIFIC]), len(arms[ARM_GENERAL])
    for b in ARM_BAND_NAMES:
        gap = abs(sizes[ARM_SCIENTIFIC][b] / n_s - sizes[ARM_GENERAL][b] / n_g)
        assert gap < 1 / n_s + 1 / n_g, b
    for t in targets:
        for arm, rows in arms.items():
            in_band = [r for r in rows if r["strata"]["arm_band"] == t.band]
            for c in t.cells:
                labels = B._labels(r for r in in_band if r["strata"]["arm_step"] == c)
                assert B._within_rounding(labels, t.labels[c]), (arm, t.band, c)
            if t.steps is not None:
                steps = {c: sum(1 for r in in_band if r["strata"]["arm_step"] == c) for c in t.cells}
                assert B._within_rounding(steps, t.steps), (arm, t.band)


@needs_data
@pytest.mark.dataset
def test_the_chosen_shares_are_the_best_candidate(built):
    choice = built["choice"]
    assert choice["chosen"]["objective"] == min(c["objective"] for c in choice["candidates"])
    assert len(choice["candidates"]) == len(ARM_BAND_NAMES)


def test_the_committed_files_are_hashed_and_armed():
    for path in BANDMATCHED_EQUALBANDS_ARM_ITEMS.values():
        if (REPO / path).exists():
            assert verify_sha256(REPO / path)
            assert all(r["strata"]["arm"] in (ARM_SCIENTIFIC, ARM_GENERAL) for r in read_items(REPO / path))
