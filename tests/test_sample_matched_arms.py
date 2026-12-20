"""The matched evaluation arms (the matched-arms design).

Same shape as ``tests/test_sample_contamination_draw2.py`` — most checks run offline
against the sampler's own output (``items/items_arm_scientific_raw.jsonl``,
``items/items_arm_general_raw.jsonl``) and the committed sampling report; the ones
needing the live datasets are marked ``dataset``.

These test the sampler, so they read its pre-dedup intermediate and assert the design's
original 1,248 / 2,550. They are not about the committed arm files: those
are the de-duplicated 1,245 / 2,485 written by ``src.dedup_arms``, and
``tests/test_dedup_arms.py`` is what checks them. Pointing these at the committed files
would compare a de-duplicated artifact against the duplicated counts the design fixes,
and every failure would look like a sampling bug.
Note: the intermediate is gitignored and regenerable, so it is often absent on a fresh
clone; these skip rather than fail. Rebuild it with ``python -m src.sample_matched_arms``.

The property these tests exist to protect is **the match itself**. Two arms that are
not actually matched on the evidence-silent share and on the long-band item counts still
produce a perfectly plausible domain delta — no error, no failing assertion, a wrong
study. So every number the design document fixes is re-typed here from the design, not
imported from ``src.sample_matched_arms``: a test that compares the module's constants
against the module's own output proves only that the module is self-consistent, which is
exactly what a silently drifted expectation would also prove.

Two of these caught real defects on the first run and both are now fixed, so they are
regression pins rather than coverage: ``per_source`` in the committed report read
``{"?": 1248}`` because ``_arm_stats`` ran before ``_stamp_arm``, and the apportionment's
documented pool-size tie-break was being decided by one ULP of float noise.
"""

from __future__ import annotations

import json
import random
import re
from collections import Counter
from pathlib import Path

import pytest

from src import artifacts, sample_matched_arms as arms
from src.schema import GOLD_3CLASS, strip_text, validate_item
from src.score import LENGTH_BANDS as SCORE_LENGTH_BANDS

REPO_ROOT = Path(__file__).resolve().parents[1]
ITEMS_SCIENTIFIC = REPO_ROOT / "items" / "items_arm_scientific_raw.jsonl"
ITEMS_GENERAL = REPO_ROOT / "items" / "items_arm_general_raw.jsonl"
REPORT_JSON = REPO_ROOT / "results" / "matched_arms_sampling_report.json"

_MISSING = (
    "the matched arms have not been built — run `python -m src.sample_matched_arms`"
)
needs_arms = pytest.mark.skipif(
    not (ITEMS_SCIENTIFIC.exists() and ITEMS_GENERAL.exists()), reason=_MISSING
)
needs_report = pytest.mark.skipif(not REPORT_JSON.exists(), reason=_MISSING)

# ---------------------------------------------------------------------------------
# Everything below is transcribed from the matched-arms design, not imported from
# the module under test. If the design and the module disagree, that disagreement is
# the finding and these tests are what surfaces it.
# ---------------------------------------------------------------------------------
BAND_NAMES = ("<1K", "1K-2.5K", "2.5K-5K", "5K-12K", "12K-20K", ">=20K")
SHORT = ("<1K", "1K-2.5K", "2.5K-5K")
LONG = ("5K-12K", "12K-20K", ">=20K")

#: design §"Scientific arm — exact draw", band -> (supported, contradicted, silent)
DESIGN_SCIENTIFIC_BAND_CLASS = {
    "<1K": (104, 36, 12),
    "1K-2.5K": (552, 210, 57),
    "2.5K-5K": (79, 18, 8),
    "5K-12K": (24, 4, 1),
    "12K-20K": (27, 3, 1),
    ">=20K": (95, 15, 2),
}
#: design §"General arm — exact draw"
DESIGN_GENERAL_BAND_CLASS = {
    "<1K": (557, 332, 34),
    "1K-2.5K": (455, 374, 18),
    "2.5K-5K": (495, 85, 28),
    "5K-12K": (22, 5, 2),
    "12K-20K": (22, 6, 3),
    ">=20K": (81, 25, 6),
}
DESIGN_SCIENTIFIC_TOTAL = 1_248
DESIGN_GENERAL_TOTAL = 2_550
DESIGN_SCIENTIFIC_PER_CLASS = {"supported": 881, "contradicted": 286, "not_mentioned": 81}
DESIGN_GENERAL_PER_CLASS = {"supported": 1_632, "contradicted": 827, "not_mentioned": 91}
DESIGN_SCIENTIFIC_CLUSTERS = 314
DESIGN_GENERAL_CLUSTERS = 2_397
#: The three matched long bands. This tuple is the experiment.
DESIGN_LONG_BAND_CAPS = {"5K-12K": 29, "12K-20K": 31, ">=20K": 112}
DESIGN_LONG_TAIL_N = 172
DESIGN_SCIENTIFIC_LONG_TAIL = {"supported": 146, "contradicted": 22, "not_mentioned": 4}
DESIGN_GENERAL_LONG_TAIL = {"supported": 125, "contradicted": 36, "not_mentioned": 11}
#: design §"1 — Trim ClimateCheck's silent class · Option A, keep 80"
DESIGN_CC_KEPT_PER_CLASS = {"supported": 749, "contradicted": 266, "not_mentioned": 80}
DESIGN_CC_CLUSTERS = 176
DESIGN_CC_CLUSTERS_WITH_SR = 166
DESIGN_CC_NEI_ONLY_CLUSTERS = 10
#: design §"3 — CovidQA moves to the scientific arm"
DESIGN_COVID_ITEMS = 153
DESIGN_COVID_RESPONSES = 138
DESIGN_COVID_PER_CLASS = {"supported": 132, "contradicted": 20, "not_mentioned": 1}
#: design §"Verified inputs" — the general pool's three short bands, kept whole.
DESIGN_GENERAL_POOL_SHORT_BANDS = {"<1K": 923, "1K-2.5K": 847, "2.5K-5K": 608}
DESIGN_TP_SENTENCES = 3_558
DESIGN_TP_SUPPLEMENTARY = 29


@pytest.fixture(scope="session")
def scientific():
    return artifacts.read_items(ITEMS_SCIENTIFIC)


@pytest.fixture(scope="session")
def general():
    return artifacts.read_items(ITEMS_GENERAL)


@pytest.fixture(scope="session")
def report():
    return json.loads(REPORT_JSON.read_text(encoding="utf-8"))


def _band_class(items) -> dict[str, tuple[int, int, int]]:
    """band -> (supported, contradicted, not_mentioned), re-derived from raw fields.

    Deliberately does not call ``arms._band_class_matrix`` — the committed matrix and
    the tested matrix must not come from the same code.
    """
    counts: dict[str, Counter] = {name: Counter() for name in BAND_NAMES}
    for item in items:
        counts[arms.arm_band(item["evidence_chars"])][item["gold_3class"]] += 1
    return {
        name: (counts[name]["supported"], counts[name]["contradicted"],
               counts[name]["not_mentioned"])
        for name in BAND_NAMES
    }


# ---------------------------------------------------------------------------------
# apportionment — the rule that decides how many silent items each band keeps
# ---------------------------------------------------------------------------------
class TestLargestRemainder:
    """Hamilton apportionment. Naive rounding here would silently delete whole classes
    from the long bands, which is the one part of the arm the design cannot spare."""

    def test_the_designs_eighty_over_889_nei_split(self) -> None:
        """12/57/8/1/1/1 is the entire reason Hamilton is used rather than rounding:
        three bands floor to zero and would vanish, taking the scientific arm's long-band
        silent items — all four of them — with them."""
        weights = {"<1K": 138, "1K-2.5K": 628, "2.5K-5K": 93,
                   "5K-12K": 16, "12K-20K": 7, ">=20K": 7}
        assert sum(weights.values()) == 889, "the NEI pool is not what the design says"
        assert arms.largest_remainder(80, weights, BAND_NAMES) == {
            "<1K": 12, "1K-2.5K": 57, "2.5K-5K": 8,
            "5K-12K": 1, "12K-20K": 1, ">=20K": 1,
        }

    @pytest.mark.parametrize(
        "cap,weights,expected",
        [
            (29, {"supported": 228, "contradicted": 57, "not_mentioned": 24},
             {"supported": 22, "contradicted": 5, "not_mentioned": 2}),
            (31, {"supported": 156, "contradicted": 43, "not_mentioned": 19},
             {"supported": 22, "contradicted": 6, "not_mentioned": 3}),
            (112, {"supported": 339, "contradicted": 105, "not_mentioned": 27},
             {"supported": 81, "contradicted": 25, "not_mentioned": 6}),
        ],
        ids=["5K-12K", "12K-20K", ">=20K"],
    )
    def test_each_general_long_band_keeps_its_own_class_mix(
        self, cap, weights, expected
    ) -> None:
        """Design Option (a): each long band's draw preserves that band's mix, not the
        arm's and not the scientific side's. Option (b) was rejected because it would
        have left both arms with 4 silent items in the long tail."""
        order = ("supported", "contradicted", "not_mentioned")
        assert arms.largest_remainder(cap, weights, order) == expected
        assert sum(expected.values()) == cap

    def test_zero_seats_hands_out_nothing(self) -> None:
        got = arms.largest_remainder(0, {"a": 10, "b": 3}, ("a", "b"))
        assert got == {"a": 0, "b": 0}

    def test_a_zero_weight_key_never_receives_a_seat(self) -> None:
        """A band with an empty pool must stay empty — receiving a seat there is how a
        draw ends up padded or borrowed across bins, which this project never does."""
        got = arms.largest_remainder(4, {"a": 5, "b": 0, "c": 3}, ("a", "b", "c"))
        assert got["b"] == 0
        assert sum(got.values()) == 4

    def test_asking_for_the_whole_pool_returns_every_key_its_whole_weight(self) -> None:
        weights = {"a": 3, "b": 2, "c": 0}
        assert arms.largest_remainder(5, weights, ("a", "b", "c")) == weights

    def test_it_never_apportions_more_seats_than_a_key_holds(self) -> None:
        """Over-apportioning a band is padding by another name."""
        rng = random.Random(20260731)
        for _ in range(500):
            weights = {k: rng.randrange(0, 40) for k in "abcde"}
            pool = sum(weights.values())
            if pool == 0:
                continue
            total = rng.randrange(0, pool + 1)
            got = arms.largest_remainder(total, weights, tuple("abcde"))
            for key, seats in got.items():
                assert seats <= weights[key], (weights, total, got)

    def test_it_always_sums_to_the_total(self) -> None:
        rng = random.Random(20260731)
        for _ in range(500):
            weights = {k: rng.randrange(0, 40) for k in "abcde"}
            pool = sum(weights.values())
            if pool == 0:
                continue
            total = rng.randrange(0, pool + 1)
            assert sum(arms.largest_remainder(
                total, weights, tuple("abcde")).values()) == total

    def test_a_dead_heat_is_broken_by_the_given_order_not_by_dict_insertion(self) -> None:
        """Two identical pools and one seat. Whoever wins must be decided by ``order``,
        because ``order`` is a fixed constant while dict insertion order is whatever the
        caller's comprehension happened to produce."""
        weights = {"x": 10, "y": 10}
        assert arms.largest_remainder(1, weights, ("x", "y")) == {"x": 1, "y": 0}
        assert arms.largest_remainder(1, weights, ("y", "x")) == {"x": 0, "y": 1}

    def test_a_tie_on_remainder_goes_to_the_larger_pool_first(self) -> None:
        """Before ``order`` gets a say, the bigger pool wins — so the tie-break degrades
        toward proportionality rather than toward alphabetical accident."""
        got = arms.largest_remainder(1, {"small": 2, "big": 6}, ("small", "big"))
        assert got == {"small": 0, "big": 1}

    def test_a_tie_the_float_remainder_could_not_see_still_goes_to_the_larger_pool(
        self,
    ) -> None:
        """The regression that made the apportionment use exact integer arithmetic.

        Every remainder here is mathematically 1/3, but computed as a float they differ
        by one ULP: ``1 * 2 / 6`` is 0.3333333333333333 while ``4 * 2 / 6 - 1`` is
        0.33333333333333326. Sorting on the float ordered them by that noise, handing
        the seat to ``a`` — before the documented pool-size rule was ever consulted —
        while the tie warning still fired and reported a resolution that had not
        happened. Latent on the current census, because the real NEI apportionment's one
        exact tie (the two 7-pair bands) sits above the cut and both win; a drift of a
        few pairs would have made it live and moved a silent item between length bands
        with no error anywhere.
        """
        got = arms.largest_remainder(2, {"a": 1, "b": 1, "c": 4}, ("a", "b", "c"))
        assert got == {"a": 0, "b": 0, "c": 2}

    def test_it_refuses_to_hand_out_more_seats_than_the_pool_holds(self) -> None:
        """Never pad, never duplicate — a shortfall is reported, not manufactured."""
        with pytest.raises(arms.MatchedArmsError, match="never pad"):
            arms.largest_remainder(10, {"a": 3, "b": 4}, ("a", "b"))

    def test_it_refuses_a_negative_total(self) -> None:
        with pytest.raises(ValueError, match="non-negative"):
            arms.largest_remainder(-1, {"a": 3}, ("a",))

    def test_it_refuses_an_order_that_does_not_cover_every_key(self) -> None:
        """A key absent from ``order`` has no deterministic tie-break, so the draw would
        silently depend on dict ordering."""
        with pytest.raises(ValueError, match="order is missing"):
            arms.largest_remainder(1, {"a": 3, "b": 3}, ("a",))


# ---------------------------------------------------------------------------------
# banding
# ---------------------------------------------------------------------------------
class TestArmBand:
    """The band edges are the independent variable of the long-tail match. An off-by-one
    at a boundary moves items between a matched band and an unmatched one silently."""

    @pytest.mark.parametrize(
        "chars,band",
        [
            (0, "<1K"), (999, "<1K"),
            (1_000, "1K-2.5K"), (2_499, "1K-2.5K"),
            (2_500, "2.5K-5K"), (4_999, "2.5K-5K"),
            (5_000, "5K-12K"), (11_999, "5K-12K"),
            (12_000, "12K-20K"), (19_999, "12K-20K"),
            (20_000, ">=20K"), (10_000_000, ">=20K"),
        ],
    )
    def test_boundaries_are_half_open_and_low_inclusive(self, chars, band) -> None:
        assert arms.arm_band(chars) == band

    def test_a_negative_length_raises_rather_than_banding(self) -> None:
        """``evidence_chars`` is a length; a negative one means the loader is broken and
        must not be quietly filed under ``<1K``."""
        with pytest.raises(ValueError, match="non-negative"):
            arms.arm_band(-1)

    def test_the_six_bands_are_the_three_short_plus_the_three_long(self) -> None:
        assert arms.ARM_BAND_NAMES == BAND_NAMES
        assert arms.SHORT_BANDS == SHORT
        assert arms.LONG_BANDS == LONG
        assert set(SHORT) | set(LONG) == set(BAND_NAMES)
        assert not set(SHORT) & set(LONG)

    def test_the_bands_are_contiguous_and_cover_zero_to_infinity(self) -> None:
        edges = [(lo, hi) for _, lo, hi in arms.ARM_BANDS]
        assert edges[0][0] == 0
        assert edges[-1][1] is None
        for (_, hi), (lo, _) in zip(edges, edges[1:]):
            assert hi == lo, "a gap or an overlap between adjacent arm bands"


class TestBandSchemeRefinesScoreBands:
    """Matched-arms tables must stay comparable with T10's length bands. If either
    scheme's cut points move independently the two become incomparable — and nothing
    downstream would notice, because both would still render."""

    def test_the_shipped_bands_pass_the_modules_own_import_time_assertion(self) -> None:
        arms._assert_bands_refine_score_bands()

    def test_every_arm_band_nests_inside_exactly_one_score_band(self) -> None:
        """Re-derived here rather than trusting the module's helper to test itself."""
        for name, lo, hi in arms.ARM_BANDS:
            top = float("inf") if hi is None else float(hi)
            enclosing = [
                s for s, s_lo, s_hi in SCORE_LENGTH_BANDS
                if s_lo <= lo and top <= (float("inf") if s_hi is None else float(s_hi))
            ]
            assert len(enclosing) == 1, (name, enclosing)

    def test_the_only_added_cut_point_is_the_split_of_5k_20k_at_12k(self) -> None:
        """The refinement is exactly one extra edge, and knowing which one is what makes
        a matched-arms band collapsible back onto a T10 band."""
        arm_edges = {lo for _, lo, _ in arms.ARM_BANDS} | {
            hi for _, _, hi in arms.ARM_BANDS if hi is not None}
        score_edges = {lo for _, lo, _ in SCORE_LENGTH_BANDS} | {
            hi for _, _, hi in SCORE_LENGTH_BANDS if hi is not None}
        assert score_edges <= arm_edges
        assert arm_edges - score_edges == {12_000}


# ---------------------------------------------------------------------------------
# the draw
# ---------------------------------------------------------------------------------
def _synthetic(n: int, cluster: str, chars: int, label: str = "supported") -> dict:
    return {
        "item_id": f"climatecheck:test:claim{n:04d}:abs{n:07d}",
        "benchmark": "climatecheck", "domain": "scientific",
        "task_type": "claim_verification", "cluster_id": cluster,
        "evidence": None, "query": None, "candidate": None,
        "gold_3class": label, "gold_binary": 0 if label == "supported" else 1,
        "gold_label_source": "field=annotation value='Supports'",
        "strata": {}, "evidence_chars": chars, "candidate_chars": 10,
        "sample_weight": 1.0,
    }


def _draw(pool, target, *, used=None, prefer=frozenset(), seed=0):
    return arms._draw_round_robin(
        pool, target, random.Random(seed),
        used=Counter() if used is None else used, prefer_clusters=prefer,
    )


class TestDrawRoundRobin:
    """A ClimateCheck claim carries up to 17 abstracts, so uniform row sampling would
    concentrate the draw on a handful of claims. The bootstrap resamples claims, so that would
    shrink the effective n far below the item count with no visible symptom."""

    def test_it_takes_one_item_per_cluster_before_any_cluster_gives_a_second(self) -> None:
        pool = [_synthetic(i, f"c{i // 2}", 100 + i) for i in range(8)]  # 4 clusters x 2
        drawn = _draw(pool, 4)
        assert len(drawn) == 4
        assert len({i["cluster_id"] for i in drawn}) == 4

    def test_a_second_round_only_starts_once_every_cluster_has_given_one(self) -> None:
        pool = [_synthetic(i, f"c{i // 2}", 100 + i) for i in range(8)]
        drawn = _draw(pool, 6)
        per_cluster = Counter(i["cluster_id"] for i in drawn)
        assert len(per_cluster) == 4
        assert sorted(per_cluster.values()) == [1, 1, 2, 2]

    def test_prefer_clusters_gets_the_preferred_clusters_in_first(self) -> None:
        """The design's novelty preference. On the ClimateCheck NEI draw this set is the
        10 NEI-only claims, which carry no Supports/Refutes pair and would otherwise be
        dropped from the arm entirely — taking 10 of its 176 bootstrap clusters."""
        pool = [_synthetic(i, f"c{i}", 100) for i in range(6)]
        drawn = _draw(pool, 2, prefer=frozenset({"c4", "c5"}))
        assert {i["cluster_id"] for i in drawn} == {"c4", "c5"}

    def test_the_preference_only_orders_within_a_round_and_never_changes_the_count(
        self,
    ) -> None:
        """It must not be able to take a second item from a preferred cluster before an
        unpreferred cluster has given its first — that would change what a band holds."""
        pool = [_synthetic(0, "fresh", 100), _synthetic(1, "fresh", 101),
                _synthetic(2, "other", 102)]
        drawn = _draw(pool, 2, prefer=frozenset({"fresh"}))
        assert len(drawn) == 2
        assert {i["cluster_id"] for i in drawn} == {"fresh", "other"}

    def test_a_shared_used_counter_deprioritises_a_cluster_across_two_calls(self) -> None:
        """``used`` is shared across bands so a claim that gave a pair in ``<1K`` is
        deprioritised in ``1K-2.5K``. Without sharing, cluster coverage is strictly
        worse for no saving."""
        used: Counter = Counter()
        first = _draw([_synthetic(0, "c0", 100), _synthetic(1, "c1", 100)],
                      1, used=used)
        taken = first[0]["cluster_id"]
        assert used[taken] == 1
        second = _draw([_synthetic(2, taken, 2_000), _synthetic(3, "fresh", 2_000)],
                       1, used=used)
        assert second[0]["cluster_id"] == "fresh"

    def test_it_mutates_the_used_counter_it_was_handed(self) -> None:
        used: Counter = Counter()
        pool = [_synthetic(i, f"c{i}", 100) for i in range(3)]
        drawn = _draw(pool, 3, used=used)
        assert used == Counter(i["cluster_id"] for i in drawn)
        assert sum(used.values()) == 3

    def test_the_draw_is_deterministic_under_a_fixed_seed(self) -> None:
        """Byte-reproducibility from the seed is the frozen-artifact guarantee."""
        pool = [_synthetic(i, f"c{i % 5}", 100 + i) for i in range(20)]
        a = _draw(pool, 8, seed=arms.SEED)
        b = _draw(pool, 8, seed=arms.SEED)
        assert [i["item_id"] for i in a] == [i["item_id"] for i in b]

    def test_the_draw_does_not_depend_on_the_order_the_loader_emitted_rows_in(
        self,
    ) -> None:
        """It sorts by ``item_id`` before shuffling, so a loader that reorders its output
        cannot silently change which items were drawn."""
        pool = [_synthetic(i, f"c{i % 5}", 100 + i) for i in range(20)]
        shuffled = list(pool)
        random.Random(7).shuffle(shuffled)
        a = _draw(pool, 8, seed=arms.SEED)
        b = _draw(shuffled, 8, seed=arms.SEED)
        assert [i["item_id"] for i in a] == [i["item_id"] for i in b]

    def test_a_shortfall_returns_the_whole_pool_and_never_pads_or_duplicates(
        self,
    ) -> None:
        """Never pad, never duplicate, never borrow across bins — a short band is
        reported short, and the caller logs it."""
        pool = [_synthetic(i, f"c{i}", 100) for i in range(3)]
        drawn = _draw(pool, 10)
        assert len(drawn) == 3
        ids = [i["item_id"] for i in drawn]
        assert len(set(ids)) == 3
        assert set(ids) == {i["item_id"] for i in pool}

    def test_an_empty_pool_returns_nothing_rather_than_raising(self) -> None:
        assert _draw([], 5) == []


class TestStampArm:
    """``strata.arm`` is written rather than re-derived at four call sites, because a
    derivable fact four call sites each re-derive is a fact four call sites can get
    wrong."""

    def test_it_rejects_an_arm_name_that_is_not_one_of_the_two(self) -> None:
        with pytest.raises(ValueError, match="unknown arm"):
            arms._stamp_arm([_synthetic(0, "c0", 100)], "sciencey")

    def test_it_adds_exactly_the_three_arm_keys_and_touches_nothing_else(self) -> None:
        item = _synthetic(0, "c0", 3_000)
        item["strata"] = {"data_version": "2025"}
        stamped = arms._stamp_arm([item], arms.ARM_SCIENTIFIC)[0]
        assert set(stamped["strata"]) - set(item["strata"]) == {
            "arm", "arm_band", "arm_source"}
        assert stamped["strata"]["arm"] == "scientific"
        assert stamped["strata"]["arm_band"] == "2.5K-5K"
        assert stamped["strata"]["arm_source"] == "climatecheck"
        for field in item:
            if field != "strata":
                assert stamped[field] == item[field]

    def test_it_does_not_mutate_the_item_it_was_given(self) -> None:
        """It runs after ``_assert_nothing_fabricated``, which demands byte-equality with
        the loaded row — mutating in place would make that check meaningless on a rerun."""
        item = _synthetic(0, "c0", 100)
        arms._stamp_arm([item], arms.ARM_GENERAL)
        assert item["strata"] == {}


# ---------------------------------------------------------------------------------
# the committed scientific arm (offline)
# ---------------------------------------------------------------------------------
@needs_arms
class TestCommittedScientificArm:
    def test_seed_is_20260731_not_42(self) -> None:
        assert arms.SEED == 20260731

    def test_option_a_keeps_eighty_of_the_889_silent_pairs(self) -> None:
        assert arms.NEI_KEEP == 80

    def test_it_is_1248_items_in_the_designs_class_mix(self, scientific) -> None:
        assert len(scientific) == DESIGN_SCIENTIFIC_TOTAL
        assert Counter(i["gold_3class"] for i in scientific) == \
            DESIGN_SCIENTIFIC_PER_CLASS

    def test_the_band_by_class_matrix_reproduces_the_design_exactly(
        self, scientific
    ) -> None:
        """Every cell, not just the totals: the long-band match is per band per side, and
        a compensating error in two cells would leave the totals right."""
        assert _band_class(scientific) == DESIGN_SCIENTIFIC_BAND_CLASS

    def test_it_carries_all_176_climatecheck_claim_clusters(self, scientific) -> None:
        """The design's preflight assertion 6. 10 claims are NEI-only and survive only if
        the 80-pair draw reaches them; losing them would quietly cost the arm 10 of its
        bootstrap units while every visible count stayed right."""
        cc = [i for i in scientific if i["benchmark"] == "climatecheck"]
        assert len({i["cluster_id"] for i in cc}) == DESIGN_CC_CLUSTERS

    def test_the_novelty_preference_reached_every_nei_only_claim(
        self, scientific
    ) -> None:
        cc = [i for i in scientific if i["benchmark"] == "climatecheck"]
        with_sr = {i["cluster_id"] for i in cc if i["gold_3class"] != "not_mentioned"}
        nei = {i["cluster_id"] for i in cc if i["gold_3class"] == "not_mentioned"}
        assert len(with_sr) == DESIGN_CC_CLUSTERS_WITH_SR
        assert len(nei - with_sr) == DESIGN_CC_NEI_ONLY_CLUSTERS

    def test_every_supports_and_every_refutes_pair_survived_the_trim(
        self, scientific
    ) -> None:
        """Option A's whole point: the 749:266 ratio is untouched, only NEI is cut. If a
        Supports pair were ever dropped the arm would no longer be the census-minus-NEI
        it is documented as."""
        cc = [i for i in scientific if i["benchmark"] == "climatecheck"]
        assert Counter(i["gold_3class"] for i in cc) == DESIGN_CC_KEPT_PER_CLASS

    def test_covidqa_was_taken_whole_and_not_sampled(self, scientific) -> None:
        covid = [i for i in scientific if i["benchmark"] == "triviaplus"]
        assert len(covid) == DESIGN_COVID_ITEMS
        assert len({i["cluster_id"] for i in covid}) == DESIGN_COVID_RESPONSES
        assert Counter(i["gold_3class"] for i in covid) == DESIGN_COVID_PER_CLASS
        assert {i["strata"]["src"] for i in covid} == {"covid"}

    def test_the_bootstrap_unit_count_is_314(self, scientific) -> None:
        """176 ClimateCheck claim texts + 138 CovidQA responses. The bootstrap resamples clusters,
        so this — not 1,248 — is the real n."""
        assert len({i["cluster_id"] for i in scientific}) == DESIGN_SCIENTIFIC_CLUSTERS

    def test_the_long_tail_is_172_items_in_the_designs_class_mix(
        self, scientific
    ) -> None:
        long = [i for i in scientific if arms.arm_band(i["evidence_chars"]) in LONG]
        assert len(long) == DESIGN_LONG_TAIL_N
        assert {c: sum(1 for i in long if i["gold_3class"] == c)
                for c in GOLD_3CLASS} == DESIGN_SCIENTIFIC_LONG_TAIL

    def test_no_supplementary_sentence_leaked_in(self, scientific) -> None:
        assert not [i for i in scientific if i["strata"].get("is_supplementary")]

    def test_no_duplicate_item_ids_and_no_duplicate_claim_abstract_pairs(
        self, scientific
    ) -> None:
        ids = [i["item_id"] for i in scientific]
        assert len(set(ids)) == len(ids) == DESIGN_SCIENTIFIC_TOTAL
        cc_pairs = [tuple(i["item_id"].split(":")[-2:])
                    for i in scientific if i["benchmark"] == "climatecheck"]
        assert len(set(cc_pairs)) == len(cc_pairs)

    def test_every_item_validates_against_the_5_1_schema(self, scientific) -> None:
        for item in scientific:
            validate_item(item)

    def test_it_carries_no_source_text(self, scientific) -> None:
        """TRIVIA+ is CC BY-NC-ND, so its CovidQA half may never be redistributed."""
        for item in scientific:
            assert item["evidence"] is None, item["item_id"]
            assert item["query"] is None, item["item_id"]
            assert item["candidate"] is None, item["item_id"]

    def test_no_source_text_leaks_into_the_raw_bytes(self) -> None:
        raw = ITEMS_SCIENTIFIC.read_text(encoding="utf-8")
        for field in ('"evidence":', '"query":', '"candidate":'):
            assert f'{field}null' in raw.replace(" ", "")

    def test_the_hash_sidecar_verifies(self) -> None:
        assert artifacts.verify_sha256(ITEMS_SCIENTIFIC)

    def test_sample_weight_is_one_everywhere(self, scientific) -> None:
        """``sample_weight = 1.0`` belongs to a census, and this arm keeps 9% of the
        silent class — the weights are left at 1.0 deliberately, and any table quoting
        plain accuracy from these arms has to say so."""
        assert {i["sample_weight"] for i in scientific} == {1.0}

    def test_gold_binary_is_derived_everywhere(self, scientific) -> None:
        for item in scientific:
            assert item["gold_binary"] == (
                0 if item["gold_3class"] == "supported" else 1), item["item_id"]

    def test_the_two_halves_carry_their_own_benchmark_domain_and_task(
        self, scientific
    ) -> None:
        """The arm deliberately mixes two benchmarks, which is why ``report.py``'s
        benchmark-grouped tables cannot produce an arm-level number."""
        assert Counter(i["benchmark"] for i in scientific) == {
            "climatecheck": 1_095, "triviaplus": 153}
        assert Counter(i["domain"] for i in scientific) == {
            "scientific": 1_095, "biomedical": 153}
        assert Counter(i["task_type"] for i in scientific) == {
            "claim_verification": 1_095, "rag_qa_faithfulness": 153}


# ---------------------------------------------------------------------------------
# the committed general arm (offline)
# ---------------------------------------------------------------------------------
@needs_arms
class TestCommittedGeneralArm:
    def test_it_is_2550_items_in_the_designs_class_mix(self, general) -> None:
        assert len(general) == DESIGN_GENERAL_TOTAL
        assert Counter(i["gold_3class"] for i in general) == DESIGN_GENERAL_PER_CLASS

    def test_the_band_by_class_matrix_reproduces_the_design_exactly(
        self, general
    ) -> None:
        assert _band_class(general) == DESIGN_GENERAL_BAND_CLASS

    def test_the_three_short_bands_were_kept_whole(self, general) -> None:
        """Deliberately unmatched. If a short band were ever silently
        capped the arms would be matched on a dimension nobody asked for, and the
        general arm would lose data for nothing."""
        totals = {b: sum(_band_class(general)[b]) for b in SHORT}
        assert totals == DESIGN_GENERAL_POOL_SHORT_BANDS

    def test_the_three_long_bands_are_capped_to_the_scientific_arms_counts(
        self, general
    ) -> None:
        totals = {b: sum(_band_class(general)[b]) for b in LONG}
        assert totals == DESIGN_LONG_BAND_CAPS

    def test_the_long_tail_is_172_items_in_the_designs_class_mix(self, general) -> None:
        long = [i for i in general if arms.arm_band(i["evidence_chars"]) in LONG]
        assert len(long) == DESIGN_LONG_TAIL_N
        assert {c: sum(1 for i in long if i["gold_3class"] == c)
                for c in GOLD_3CLASS} == DESIGN_GENERAL_LONG_TAIL

    def test_every_long_band_item_landed_on_a_distinct_response(self, general) -> None:
        """The design asserts every long-band draw is far smaller than its band's cluster
        count. If it stopped being true the long tail would quietly carry fewer bootstrap
        units than items, and its intervals would be narrower than they should be."""
        long = [i for i in general if arms.arm_band(i["evidence_chars"]) in LONG]
        assert len({i["cluster_id"] for i in long}) == len(long) == DESIGN_LONG_TAIL_N

    def test_the_bootstrap_unit_count_is_2397(self, general) -> None:
        assert len({i["cluster_id"] for i in general}) == DESIGN_GENERAL_CLUSTERS

    def test_not_one_covidqa_sentence_reached_the_general_arm(self, general) -> None:
        """The design's preflight assertion 3. CovidQA is the only biomedical slice in
        TRIVIA+; one leaking through makes the 'general' arm no longer general."""
        assert not [i for i in general if i["strata"]["src"] == "covid"]
        assert not [i for i in general if i["strata"]["src_raw"] == "covid"]

    def test_no_supplementary_sentence_leaked_in(self, general) -> None:
        """The design's preflight assertion 4."""
        assert not [i for i in general if i["strata"].get("is_supplementary")]

    def test_no_duplicate_item_ids_and_no_duplicate_response_sentence_pairs(
        self, general
    ) -> None:
        ids = [i["item_id"] for i in general]
        assert len(set(ids)) == len(ids) == DESIGN_GENERAL_TOTAL
        pairs = [tuple(i["item_id"].split(":")[-2:]) for i in general]
        assert len(set(pairs)) == len(pairs)

    def test_every_item_validates_against_the_5_1_schema(self, general) -> None:
        for item in general:
            validate_item(item)

    def test_it_carries_no_source_text(self, general) -> None:
        for item in general:
            assert item["evidence"] is None, item["item_id"]
            assert item["query"] is None, item["item_id"]
            assert item["candidate"] is None, item["item_id"]

    def test_no_source_text_leaks_into_the_raw_bytes(self) -> None:
        raw = ITEMS_GENERAL.read_text(encoding="utf-8")
        for field in ('"evidence":', '"query":', '"candidate":'):
            assert f'{field}null' in raw.replace(" ", "")

    def test_the_hash_sidecar_verifies(self) -> None:
        assert artifacts.verify_sha256(ITEMS_GENERAL)

    def test_sample_weight_is_one_everywhere(self, general) -> None:
        assert {i["sample_weight"] for i in general} == {1.0}

    def test_gold_binary_is_derived_everywhere(self, general) -> None:
        for item in general:
            assert item["gold_binary"] == (
                0 if item["gold_3class"] == "supported" else 1), item["item_id"]

    def test_every_item_is_one_general_domain_triviaplus_sentence(self, general) -> None:
        assert {i["benchmark"] for i in general} == {"triviaplus"}
        assert {i["domain"] for i in general} == {"general"}
        assert {i["task_type"] for i in general} == {"rag_qa_faithfulness"}

    def test_all_three_splits_are_pooled(self, general) -> None:
        """Pooling train+valid+test is required to reach the silent class at all, and is
        sound because this is inference-time prompting of a judge, not training."""
        assert {i["strata"]["split"] for i in general} == {"train", "valid", "test"}


# ---------------------------------------------------------------------------------
# the arm stamp — the thing four downstream call sites will read instead of re-deriving
# ---------------------------------------------------------------------------------
@needs_arms
class TestTheArmStamp:
    def test_every_item_in_both_files_carries_all_three_arm_keys(
        self, scientific, general
    ) -> None:
        """Uniform across the file so a groupby never hits a missing key — the convention
        ``sample_contamination_draw2`` established for its top-up stamp."""
        for items in (scientific, general):
            for item in items:
                assert {"arm", "arm_band", "arm_source"} <= set(item["strata"]), \
                    item["item_id"]

    def test_the_stamped_arm_matches_the_file_it_is_in(self, scientific, general) -> None:
        assert {i["strata"]["arm"] for i in scientific} == {"scientific"}
        assert {i["strata"]["arm"] for i in general} == {"general"}

    def test_the_stamped_arm_agrees_with_the_designs_derivation_rule(
        self, scientific, general
    ) -> None:
        """``scientific = (benchmark == "climatecheck") or (strata.src == "covid")``.
        The stamp exists so nothing has to re-derive this — but if the two ever disagreed,
        half the codebase would be reading one answer and half the other."""
        def derived(item) -> str:
            is_sci = (item["benchmark"] == "climatecheck"
                      or item["strata"].get("src") == "covid")
            return "scientific" if is_sci else "general"

        for item in list(scientific) + list(general):
            assert item["strata"]["arm"] == derived(item), item["item_id"]

    def test_the_stamped_band_agrees_with_arm_band_of_evidence_chars(
        self, scientific, general
    ) -> None:
        for item in list(scientific) + list(general):
            assert item["strata"]["arm_band"] == arms.arm_band(
                item["evidence_chars"]), item["item_id"]

    def test_arm_source_separates_the_scientific_arms_two_halves(
        self, scientific, general
    ) -> None:
        """Design limitation 2 — below 2.5K the scientific arm is entirely ClimateCheck
        and above 5K it is 87% CovidQA — is only checkable if the split is recorded."""
        assert Counter(i["strata"]["arm_source"] for i in scientific) == {
            "climatecheck": 1_095, "covidqa": 153}
        assert Counter(i["strata"]["arm_source"] for i in general) == {
            "triviaplus_general": 2_550}

    def test_arm_source_agrees_with_benchmark_and_src(
        self, scientific, general
    ) -> None:
        for item in list(scientific) + list(general):
            if item["benchmark"] == "climatecheck":
                expected = "climatecheck"
            elif item["strata"].get("src") == "covid":
                expected = "covidqa"
            else:
                expected = "triviaplus_general"
            assert item["strata"]["arm_source"] == expected, item["item_id"]


# ---------------------------------------------------------------------------------
# the two arms together — the match itself
# ---------------------------------------------------------------------------------
@needs_arms
class TestBothArmsTogether:
    def test_the_three_long_bands_hold_identical_counts_on_both_sides(
        self, scientific, general
    ) -> None:
        """This is the experiment. Everything else in these files exists to make this
        one row of numbers true."""
        sci, gen = _band_class(scientific), _band_class(general)
        for band in LONG:
            assert sum(sci[band]) == sum(gen[band]) == DESIGN_LONG_BAND_CAPS[band], band

    def test_the_long_tails_are_the_same_size_and_that_size_is_172(
        self, scientific, general
    ) -> None:
        sizes = [
            sum(1 for i in items if arms.arm_band(i["evidence_chars"]) in LONG)
            for items in (scientific, general)
        ]
        assert sizes == [DESIGN_LONG_TAIL_N, DESIGN_LONG_TAIL_N]

    def test_the_silent_share_gap_is_the_2_9_points_option_a_bought(
        self, scientific, general
    ) -> None:
        """Option A chose 80 over 46 knowingly: 6.5% against 3.6% instead of 4.3%, to
        halve the error bar on the class the detector is documented as over-calling."""
        sci_share = sum(1 for i in scientific
                        if i["gold_3class"] == "not_mentioned") / len(scientific)
        gen_share = sum(1 for i in general
                        if i["gold_3class"] == "not_mentioned") / len(general)
        assert sci_share == pytest.approx(0.065, abs=0.001)
        assert gen_share == pytest.approx(0.036, abs=0.001)
        assert abs(sci_share - gen_share) * 100 == pytest.approx(2.9, abs=0.1)

    def test_the_supported_contradicted_shares_are_NOT_matched(
        self, scientific, general
    ) -> None:
        """Pinned as a known, accepted gap so it cannot quietly be read as matched. It
        does not affect balanced accuracy; it does affect plain accuracy, its trivial
        baseline, precision and macro-F1."""
        sci = Counter(i["gold_3class"] for i in scientific)
        gen = Counter(i["gold_3class"] for i in general)
        assert sci["supported"] / len(scientific) == pytest.approx(0.706, abs=0.001)
        assert gen["supported"] / len(general) == pytest.approx(0.640, abs=0.001)
        assert abs(sci["contradicted"] / len(scientific)
                   - gen["contradicted"] / len(general)) > 0.05

    def test_no_item_appears_in_both_arms(self, scientific, general) -> None:
        assert not ({i["item_id"] for i in scientific}
                    & {i["item_id"] for i in general})

    def test_no_bootstrap_cluster_is_shared_between_the_arms(
        self, scientific, general
    ) -> None:
        """A shared cluster would make the two arms statistically dependent, and the bootstrap
        resamples clusters — a between-arm delta would then have an interval that is too
        narrow, silently."""
        assert not ({i["cluster_id"] for i in scientific}
                    & {i["cluster_id"] for i in general})

    def test_the_two_files_are_3798_items_in_total(self, scientific, general) -> None:
        assert len(scientific) + len(general) == 3_798

    def test_the_arms_are_written_as_two_files_and_no_combined_file(self) -> None:
        """``report.py`` groups every table by ``benchmark`` and ``join_predictions``
        raises on an item id absent from the item file, so a combined file could be run
        but neither arm could be reported out of it."""
        assert arms.SCIENTIFIC_ITEMS_PATH != arms.GENERAL_ITEMS_PATH
        # The sampler writes the pre-dedup intermediate. If these ever read
        # back the canonical names, the sampler is overwriting `src.dedup_arms`'s output
        # with the duplicated arms under the de-duplicated names: no error, and every
        # downstream count silently wrong.
        assert arms.SCIENTIFIC_ITEMS_PATH.name == "items_arm_scientific_raw.jsonl"
        assert arms.GENERAL_ITEMS_PATH.name == "items_arm_general_raw.jsonl"

    def test_neither_arm_was_merged_into_any_pre_existing_item_file(self) -> None:
        """The arms are new files; ``items.jsonl``, ``items_pilot.jsonl`` and every
        contamination file must be byte-untouched, along with every cache key derived
        from them."""
        for name in ("items.jsonl", "items_pilot.jsonl",
                     "items_contamination_cc2025.jsonl",
                     "items_contamination_cc2025_draw2.jsonl"):
            path = REPO_ROOT / "items" / name
            if not path.exists():
                continue
            for item in artifacts.read_items(path):
                assert "arm" not in item["strata"], (name, item["item_id"])


# ---------------------------------------------------------------------------------
# the committed sampling report
# ---------------------------------------------------------------------------------
@needs_report
@needs_arms
class TestSamplingReport:
    """Any number in a table must be traceable to code. The report is the only committed
    place these counts appear in prose, so it is the one most able to drift away from the
    files it describes."""

    def test_it_records_the_project_seed_and_option_a(self, report) -> None:
        assert report["seed"] == 20260731
        assert report["nei_keep"] == 80
        assert "design_doc" not in report

    def test_it_names_the_committed_item_files_not_a_scratch_path(
        self, report
    ) -> None:
        """A report that names files which are not on disk describes a build nobody can
        check. It happened once during development, which is why the paths are CLI
        arguments and why the overwrite guard covers the reports too."""
        assert Path(report["scientific_items_path"]).name == \
            ITEMS_SCIENTIFIC.name
        assert Path(report["general_items_path"]).name == ITEMS_GENERAL.name
        assert "Temp" not in report["scientific_items_path"]
        assert "Temp" not in report["general_items_path"]

    def test_the_recorded_hashes_are_the_hashes_of_the_committed_files(
        self, report
    ) -> None:
        assert report["scientific_items_sha256"] == \
            artifacts.sha256_file(ITEMS_SCIENTIFIC)
        assert report["general_items_sha256"] == artifacts.sha256_file(ITEMS_GENERAL)

    def test_the_reported_counts_are_the_files_counts(
        self, report, scientific, general
    ) -> None:
        assert report["scientific"]["n"] == len(scientific)
        assert report["general"]["n"] == len(general)
        assert report["n_total"] == len(scientific) + len(general)

    def test_the_reported_band_totals_are_the_files_band_totals(
        self, report, scientific, general
    ) -> None:
        for key, items in (("scientific", scientific), ("general", general)):
            derived = {b: sum(_band_class(items)[b]) for b in BAND_NAMES}
            assert report[key]["band_totals"] == derived, key

    def test_the_reported_cluster_counts_are_the_files_cluster_counts(
        self, report, scientific, general
    ) -> None:
        assert report["scientific"]["clusters"] == \
            len({i["cluster_id"] for i in scientific}) == DESIGN_SCIENTIFIC_CLUSTERS
        assert report["general"]["clusters"] == \
            len({i["cluster_id"] for i in general}) == DESIGN_GENERAL_CLUSTERS

    def test_the_long_band_caps_were_derived_from_the_scientific_arm(
        self, report, scientific
    ) -> None:
        """Hard-coding 29/31/112 would keep 'matching' after the data stopped supporting
        it, and the match would become a fiction with no error anywhere."""
        derived = {b: sum(_band_class(scientific)[b]) for b in LONG}
        assert report["scientific"]["long_band_caps"] == derived
        assert report["general"]["long_band_caps"] == derived == DESIGN_LONG_BAND_CAPS

    def test_the_nei_apportionment_is_the_designs_12_57_8_1_1_1(self, report) -> None:
        assert report["scientific"]["nei_kept_per_band"] == {
            "<1K": 12, "1K-2.5K": 57, "2.5K-5K": 8,
            "5K-12K": 1, "12K-20K": 1, ">=20K": 1,
        }
        assert report["scientific"]["nei_kept"] == 80
        assert report["scientific"]["nei_as_released"] == 889

    def test_the_report_carries_no_structurally_empty_shortfall_keys(self, report) -> None:
        """A shortfall is impossible by apportionment, so the report must not advertise
        one.

        ``largest_remainder`` refuses to hand a band more seats than it holds, and each
        band's apportionment weight is the pool the draw then runs over — so the draw
        always returns exactly its target. The sampler used to record `nei_shortfalls`
        and `shortfalls` keys that could only ever be `{}`, which reads as evidence the
        bands were checked and found full. They were removed; a real shortage raises out
        of `largest_remainder` instead.
        """
        assert "nei_shortfalls" not in report["scientific"]
        assert "shortfalls" not in report["general"]

    def test_all_ten_nei_only_claims_were_reached(self, report) -> None:
        assert report["scientific"]["climatecheck_clusters_nei_only"] == \
            DESIGN_CC_NEI_ONLY_CLUSTERS
        assert report["scientific"]["climatecheck_clusters_nei_only_reached"] == \
            DESIGN_CC_NEI_ONLY_CLUSTERS

    def test_the_climatecheck_accounting_closes(self, report) -> None:
        sci = report["scientific"]
        assert sci["climatecheck_pairs_as_released"] == 1_904
        assert sci["climatecheck_pairs_kept"] + sci["climatecheck_pairs_discarded"] == \
            sci["climatecheck_pairs_as_released"]
        assert sci["climatecheck_pairs_discarded"] == 809

    def test_the_triviaplus_accounting_closes(self, report) -> None:
        """Every one of the 3,558 sentences is either kept, capped out of a long band, or
        dropped as ``supplementary``. Nothing may go missing unexplained."""
        assert report["triviaplus_sentences_as_released"] == DESIGN_TP_SENTENCES
        assert report["triviaplus_supplementary_dropped"] == DESIGN_TP_SUPPLEMENTARY
        kept = report["general"]["n"] + report["scientific"]["covidqa_items"]
        accounted = (kept + report["general"]["discarded_long_band_cap"]
                     + report["triviaplus_supplementary_dropped"])
        assert accounted == DESIGN_TP_SENTENCES

    def test_the_silent_gap_narrowed_from_42_to_under_3_points(self, report) -> None:
        assert report["silent_gap_before_pts"] == pytest.approx(42.4, abs=0.2)
        assert report["silent_gap_after_pts"] == pytest.approx(2.9, abs=0.1)

    def test_the_cluster_sizes_say_the_two_arms_effective_ns_are_far_apart(
        self, report
    ) -> None:
        """1,248 items over 314 clusters against 2,550 over 2,397 — the scientific arm's
        intervals will be much wider than its item count suggests, and any table from
        these arms has to carry the effective n."""
        assert report["scientific"]["effective_cluster_size_kish"] > 5.0
        assert report["general"]["effective_cluster_size_kish"] < 1.5
        assert report["scientific"]["effective_n_at_rho_1_floor"] < 400
        assert report["general"]["effective_n_at_rho_1_floor"] > 2_000

    def test_the_cluster_statistic_is_not_named_as_the_design_effect(
        self, report
    ) -> None:
        """`score.py` publishes a different quantity under the word "design effect", and
        the two must never be reconciled by a reader.

        This module computes Kish's effective cluster size ``b_eff = sum(s^2)/sum(s)``,
        which is the design effect only at ``rho = 1``. ``score.py`` measures the real
        one from the bootstrap as ``(se_cluster / se_item) ** 2`` and ``report.py``'s T1
        footnote calls it *measured, not assumed*. It will be smaller, with a larger
        effective n. Naming them apart is the whole defence, so the old names must not
        come back.
        """
        for arm in ("scientific", "general"):
            assert "design_effect_kish" not in report[arm]
            assert "effective_n" not in report[arm]
            assert "effective_cluster_size_kish" in report[arm]
            assert "effective_n_at_rho_1_floor" in report[arm]

    def test_it_carries_no_source_text(self) -> None:
        """Counts and character lengths only, so it is committable under both licences."""
        raw = REPORT_JSON.read_text(encoding="utf-8")
        assert '"evidence"' not in raw
        assert '"candidate"' not in raw

    # -------------------------------------------------------------------------
    # A regression pin. `_arm_stats` once computed
    #     "per_source": dict(Counter(i["strata"].get("arm_source", "?") ...))
    # on the unstamped items, before `_stamp_arm` ran on them. `arm_source` did not
    # exist yet on any item, the `.get(..., "?")` default swallowed it, and the
    # committed report recorded
    #     scientific.per_source == {"?": 1248}
    #     general.per_source    == {"?": 2550}
    # instead of {"climatecheck": 1095, "covidqa": 153} and {"triviaplus_general": 2550}.
    #
    # That is a silent wrong number in a committed artifact: no crash, no assertion, a
    # plausible-looking JSON field that says every item came from an unknown source.
    # `scientific_band_source` is computed in `build_matched_arms` after stamping and was
    # correct, which is why the defect was invisible from the markdown report.
    # -------------------------------------------------------------------------
    def test_the_report_records_which_half_of_the_scientific_arm_each_item_came_from(
        self, report, scientific, general
    ) -> None:
        """``arm_source`` is what makes design limitation 2 — length and sub-benchmark are
        nearly the same variable inside the scientific arm — checkable from the report
        alone, without opening the item file."""
        assert report["scientific"]["per_source"] == \
            dict(Counter(i["strata"]["arm_source"] for i in scientific))
        assert report["general"]["per_source"] == \
            dict(Counter(i["strata"]["arm_source"] for i in general))


# ---------------------------------------------------------------------------------
# refuse-to-overwrite (offline — fires before any dataset access)
# ---------------------------------------------------------------------------------
class TestRefuseToOverwrite:
    """Item files are written once and hashed. Regenerating one orphans every cached
    response keyed on it, so the guard has to fire before anything loads."""

    def test_an_existing_item_file_is_refused(self, tmp_path: Path, capsys) -> None:
        target = tmp_path / "items_arm_scientific_raw.jsonl"
        target.write_text("{}\n", encoding="utf-8")
        rc = arms._main([
            "--scientific-path", str(target),
            "--general-path", str(tmp_path / "gen.jsonl"),
            "--report-path", str(tmp_path / "r.md"),
            "--report-json-path", str(tmp_path / "r.json"),
        ])
        assert rc == 1
        assert "REFUSING TO OVERWRITE" in capsys.readouterr().out
        assert target.read_text(encoding="utf-8") == "{}\n"

    @needs_arms
    def test_the_real_artifacts_are_refused_too(self, capsys) -> None:
        rc = arms._main([])
        assert rc == 1
        capsys.readouterr()

    @needs_report
    def test_an_existing_report_is_refused_even_when_the_item_paths_are_free(
        self, tmp_path: Path, capsys
    ) -> None:
        """The report records the item paths and hashes of the build that produced it, so
        a redirected rebuild that still wrote the default report would leave a committed
        report describing files that are not there."""
        rc = arms._main([
            "--scientific-path", str(tmp_path / "sci.jsonl"),
            "--general-path", str(tmp_path / "gen.jsonl"),
        ])
        assert rc == 1
        out = capsys.readouterr().out
        assert "REFUSING TO OVERWRITE" in out
        assert "matched_arms_sampling_report" in out


# ---------------------------------------------------------------------------------
# live data (dataset-backed)
# ---------------------------------------------------------------------------------
@pytest.mark.dataset
class TestAgainstLiveData:
    @pytest.fixture(scope="session")
    def rebuilt(self, tmp_path_factory):
        """One full rebuild from the seed, into a scratch directory.

        Session-scoped because it parses the parquet twice and loads the whole
        ClimateCheck test split; nothing here touches the committed files.
        """
        out = tmp_path_factory.mktemp("matched_arms")
        stats = arms.build_matched_arms(
            scientific_path=out / "sci.jsonl",
            general_path=out / "gen.jsonl",
            preview_dir=out / "preview",
            report_path=out / "report.md",
            report_json_path=out / "report.json",
        )
        return stats, out / "sci.jsonl", out / "gen.jsonl"

    @needs_arms
    def test_the_arms_rebuild_byte_identically_from_the_seed(self, rebuilt) -> None:
        """The frozen-artifact guarantee. If a rebuild differs by one item, every table
        already produced from these files describes a set that no longer exists."""
        _, sci_path, gen_path = rebuilt
        assert artifacts.sha256_file(sci_path) == \
            artifacts.sha256_file(ITEMS_SCIENTIFIC)
        assert artifacts.sha256_file(gen_path) == artifacts.sha256_file(ITEMS_GENERAL)

    @needs_report
    def test_a_rebuild_reproduces_the_committed_reports_counts(
        self, rebuilt, report
    ) -> None:
        stats, _, _ = rebuilt
        for arm in ("scientific", "general"):
            for key in ("n", "clusters", "per_class", "band_class", "band_totals",
                        "long_tail_n", "long_tail_per_class", "long_band_caps",
                        "effective_cluster_size_kish", "effective_n_at_rho_1_floor"):
                assert stats[arm][key] == report[arm][key], f"{arm}.{key}"
        assert stats["n_total"] == report["n_total"]
        assert stats["silent_gap_after_pts"] == report["silent_gap_after_pts"]

    @needs_arms
    def test_every_emitted_item_is_its_loader_row_plus_exactly_three_strata_keys(
        self, scientific, general, cc_items, tp_items
    ) -> None:
        """Nothing fabricated — the design's preflight assertion 7. The arm files add
        three strata keys and change nothing else, so a drifted ``gold_3class`` or
        ``cluster_id`` cannot ride along inside one."""
        by_id = {i["item_id"]: i for i in cc_items}
        by_id.update({i["item_id"]: i for i in tp_items})
        added = {"arm", "arm_band", "arm_source"}
        for item in list(scientific) + list(general):
            source = by_id.get(item["item_id"])
            assert source is not None, f"{item['item_id']} is not a loaded row"
            expected = strip_text(source)
            for field in expected:
                if field == "strata":
                    continue
                assert item[field] == expected[field], f"{item['item_id']}.{field}"
            assert set(item["strata"]) - set(source["strata"]) == added, item["item_id"]
            assert {k: v for k, v in item["strata"].items() if k not in added} == \
                source["strata"], item["item_id"]

    def test_every_triviaplus_response_lies_wholly_inside_one_length_band(
        self, tp_items
    ) -> None:
        """The general arm's shared ``used`` counter is never seeded with the whole-kept
        short bands. That is only harmless because a response's sentences all share one
        article and therefore one band — if that ever stopped holding, the long-band draws
        would stop deprioritising responses the short bands had already used."""
        bands: dict[str, set[str]] = {}
        for item in tp_items:
            bands.setdefault(item["cluster_id"], set()).add(
                arms.arm_band(item["evidence_chars"]))
        straddling = {c: b for c, b in bands.items() if len(b) > 1}
        assert not straddling, straddling

    def test_the_preflight_asserts_both_triviaplus_census_counts(self) -> None:
        """``load_triviaplus`` silently switches its own 3,558-sentence check off once
        ``drop_supplementary=True`` is passed, so the preflight has to make it from two
        loads or it is not made at all."""
        unfiltered, dropped = arms._preflight_triviaplus(
            arms.DEFAULT_PARQUET)
        assert len(unfiltered) == DESIGN_TP_SENTENCES
        assert len(dropped) == DESIGN_TP_SENTENCES - DESIGN_TP_SUPPLEMENTARY == 3_529
        assert not any(i["strata"]["is_supplementary"] for i in dropped)

    def test_dropping_supplementary_removes_one_whole_covidqa_response(
        self, tp_items
    ) -> None:
        """CovidQA goes 139 responses / 154 sentences -> 138 / 153, because
        ``triviaplus:test:resp2818``'s only sentence carries that label. Verified, not
        assumed — the design says so and this is what says so from the data."""
        covid = [i for i in tp_items if i["strata"]["src"] == "covid"]
        assert len(covid) == 154
        assert len({i["cluster_id"] for i in covid}) == 139
        supp = [i for i in covid if i["strata"]["is_supplementary"]]
        assert len(supp) == 1
        assert supp[0]["item_id"].startswith("triviaplus:test:resp2818:")

    def test_build_general_arm_refuses_caps_that_do_not_cover_every_long_band(
        self, tp_items
    ) -> None:
        """A partial cap dict would leave one long band uncapped and the arms unmatched on
        exactly the dimension they exist to match."""
        dropped = [i for i in tp_items if not i["strata"]["is_supplementary"]]
        with pytest.raises(ValueError, match="must cover every long band"):
            arms.build_general_arm(
                long_band_caps={"5K-12K": 29}, triviaplus_items=dropped)

    def test_build_general_arm_refuses_a_cap_on_a_short_band(self, tp_items) -> None:
        """The short bands are deliberately kept whole; naming one is a caller error, not
        a silent extra restriction."""
        dropped = [i for i in tp_items if not i["strata"]["is_supplementary"]]
        with pytest.raises(ValueError, match="non-long bands"):
            arms.build_general_arm(
                long_band_caps={"<1K": 10, "5K-12K": 29, "12K-20K": 31, ">=20K": 112},
                triviaplus_items=dropped)


# ---------------------------------------------------------------------------------
# the four pipeline guards in run.py and report.py
# ---------------------------------------------------------------------------------
class TestThePipelineGuardsAreScopedToTheArmsAlone:
    """`--benchmark`, `--limit` and `--balanced` each produce a plausible wrong table on
    a matched arm and no error at all. They are now refused — but only on these two
    files.

    The whole safety of the change rests on the guards keying on ``strata.arm``, which
    only ``src/sample_matched_arms.py`` writes. If they ever keyed on something the pilot
    or the contamination files also carry, every existing command on those files would
    start aborting. So the inertness is pinned as hard as the firing is.
    """

    _UNGUARDED = (
        REPO_ROOT / "items" / "items_pilot.jsonl",
        REPO_ROOT / "items" / "items_contamination_cc2025.jsonl",
        REPO_ROOT / "items" / "items_contamination_cc2025_draw2.jsonl",
    )

    @pytest.mark.parametrize("path", _UNGUARDED, ids=lambda p: p.stem)
    def test_no_pre_existing_item_file_carries_the_key_the_guards_read(
        self, path
    ) -> None:
        """The guard is inert on every item file that existed before the arms did."""
        if not path.exists():
            pytest.skip(f"{path.name} is not built here")
        items = artifacts.read_items(path)
        assert items, path.name
        assert not any("arm" in i.get("strata", {}) for i in items)

    @pytest.mark.parametrize("path", ["items_arm_scientific", "items_arm_general"])
    def test_both_arm_files_carry_it_on_every_item(self, path) -> None:
        """...and it is on every row, not most of them — a guard that reads one item
        would pass a file that had lost the stamp partway through."""
        target = REPO_ROOT / "items" / f"{path}.jsonl"
        if not target.exists():
            pytest.skip("the matched arms have not been built")
        items = artifacts.read_items(target)
        assert items
        assert all("arm" in i["strata"] for i in items)


@pytest.mark.skipif(
    not (REPO_ROOT / "items" / "items_arm_scientific_raw.jsonl").exists(),
    reason="the matched arms have not been built",
)
class TestRunRefusesTheTwoFlagsThatSilentlyRuinAnArm:
    """`src/run.py`. Both abort before any API call — they sit with the item selection,
    not after it."""

    ARM = "items/items_arm_scientific_raw.jsonl"

    def test_benchmark_is_refused_because_the_scientific_arm_spans_both_values(
        self, capsys
    ) -> None:
        """`--benchmark climatecheck` would run 1,095 of 1,248 and drop the whole
        CovidQA half, leaving a predictions file indistinguishable from a complete one."""
        from src import run as run_mod

        code = run_mod._main([
            "--items", self.ARM, "--sub", "reasoning_max",
            "--benchmark", "climatecheck", "--pilot",
        ])
        out = capsys.readouterr().out
        assert code == 1
        assert "--benchmark climatecheck on a matched-arm item file" in out
        assert "CovidQA" in out

    def test_limit_is_refused_because_the_subsample_is_blind_to_length_band(
        self, capsys
    ) -> None:
        """`stratified_subsample` buckets on (benchmark, gold_3class) only, so it
        destroys the band-by-band long-tail match the two files exist to provide."""
        from src import run as run_mod

        code = run_mod._main([
            "--items", self.ARM, "--sub", "reasoning_max", "--limit", "100", "--pilot",
        ])
        out = capsys.readouterr().out
        assert code == 1
        assert "--limit 100 on a matched-arm item file" in out

    def test_the_guards_abort_before_the_quota_gate_and_before_any_call(
        self, capsys
    ) -> None:
        """A guard that fired after the first call would have spent quota to say no."""
        from src import run as run_mod

        run_mod._main([
            "--items", self.ARM, "--sub", "reasoning_max", "--limit", "5", "--pilot",
        ])
        out = capsys.readouterr().out
        assert "ABORT" in out
        assert "items to run" not in out, "item selection completed before the guard"


@pytest.mark.skipif(
    not (REPO_ROOT / "items" / "items_arm_scientific_raw.jsonl").exists(),
    reason="the matched arms have not been built",
)
class TestReportRefusesBalancedOnAnArm:
    """`--balanced` stamps every table "balanced by construction, natural prevalence
    destroyed on purpose". True of the pilot; false of the arms, which keep each
    source's own class mix apart from the deliberate silent-class trim."""

    def test_it_aborts_and_says_which_arm(self, capsys, tmp_path) -> None:
        from src import report as report_mod

        code = report_mod._main([
            "--items", "items/items_arm_scientific_raw.jsonl",
            "--predictions",
            "results/predictions/predictions_20260802T172009Z_condA_direct.jsonl",
            "--balanced", "--tables-dir", str(tmp_path / "t"),
        ])
        out = capsys.readouterr().out
        assert code == 1
        assert "--balanced on a matched-arm item file" in out
        assert "scientific" in out

    def test_the_pilot_still_accepts_it(self, capsys, tmp_path) -> None:
        """The regression that matters: every existing --balanced command must still
        work, and its headline delta must still be the pinned one. The headline
        is S3, +0.010; domain_delta's
        `direct-pilot` pin carries the same number."""
        from src import report as report_mod

        preds = (REPO_ROOT / "results" / "predictions"
                 / "predictions_20260802T172009Z_condA_direct.jsonl")
        if not preds.exists():
            pytest.skip("the direct-arm pilot predictions are not committed here")
        out_dir = tmp_path / "pilot"
        # 200 resamples, not 10,000: the point estimate does not touch the bootstrap,
        # and the recorded 10,000-resample interval is pinned in test_domain_delta.py.
        # At the full count this one test took 30 s building all eleven tables.
        code = report_mod._main([
            "--items", "items/items_pilot.jsonl", "--predictions", str(preds),
            "--balanced", "--tables-dir", str(out_dir), "--resamples", "200",
        ])
        assert code == 0
        t1 = (out_dir / "T1.md").read_text(encoding="utf-8")
        assert "Headline delta (S3, balanced accuracy)" in t1
        # The point, anchored — a bare "+0.010" could also match an interval bound.
        assert "(climatecheck − triviaplus) = +0.010 [" in t1


@pytest.mark.skipif(
    not (REPO_ROOT / "items" / "items_arm_scientific_raw.jsonl").exists(),
    reason="the matched arms have not been built",
)
class TestT1DoesNotPrintAWithinArmDeltaAsTheDomainDelta:
    """The subtlest of the four, because it produces a *number* rather than a wrong run.

    `report.py` emits `Δ BA (climatecheck − triviaplus)` whenever a predictions set spans
    two `benchmark` values. The scientific arm spans both **by construction** — 1,095
    ClimateCheck pairs and 153 CovidQA sentences, both scientific — so that delta there
    is a ClimateCheck-versus-CovidQA contrast printed under the heading this project
    reads everywhere else as the domain result. It is now replaced by a block naming what
    the two groups actually are and pointing at `analysis.domain_delta`.
    """

    @staticmethod
    def _synthetic_predictions(items, path):
        """Gold-as-prediction rows. The delta's value is irrelevant here — what is being
        tested is which block T1 emits, which depends only on the item file's strata."""
        with open(path, "w", encoding="utf-8") as handle:
            for item in items:
                handle.write(json.dumps({
                    "item_id": item["item_id"], "benchmark": item["benchmark"],
                    "pred_3class": item["gold_3class"], "parse_status": "tool_call",
                }) + "\n")
        return path

    def test_the_scientific_arm_gets_the_explanation_instead_of_the_delta(
        self, tmp_path
    ) -> None:
        from src import report as report_mod

        items_path = REPO_ROOT / "items" / "items_arm_scientific_raw.jsonl"
        preds = self._synthetic_predictions(
            artifacts.read_items(items_path),
            tmp_path / "predictions_20990101T000000Z_condA_direct.jsonl")
        report_mod._main([
            "--items", str(items_path), "--predictions", str(preds),
            "--resamples", "50",
            "--tables-dir", str(tmp_path / "tables"),
        ])
        t1 = (tmp_path / "tables" / "T1.md").read_text(encoding="utf-8")

        assert "Headline delta — NOT EMITTED" in t1
        assert "scientific arm" in t1
        assert "analysis.domain_delta" in t1
        assert "Headline delta (S3, balanced accuracy)" not in t1
        # What must be absent is a delta value, not the phrase — the explanation
        # quotes the form deliberately, to name the thing it is declining to print. A
        # blanket string ban would forbid the explanation along with the error.
        assert not re.search(r"Δ BA \([^)]*\) = [+-]", t1),             "an actual delta value was emitted"

    def test_the_general_arm_has_one_benchmark_so_the_block_never_arose(
        self, tmp_path
    ) -> None:
        """Recorded because it is why the two arms' T1s differ structurally — which is
        itself easy to misread as one of them having failed."""
        from src import report as report_mod

        items_path = REPO_ROOT / "items" / "items_arm_general_raw.jsonl"
        preds = self._synthetic_predictions(
            artifacts.read_items(items_path),
            tmp_path / "predictions_20990101T000001Z_condA_direct.jsonl")
        report_mod._main([
            "--items", str(items_path), "--predictions", str(preds),
            "--resamples", "50",
            "--tables-dir", str(tmp_path / "tables"),
        ])
        t1 = (tmp_path / "tables" / "T1.md").read_text(encoding="utf-8")
        assert "Headline delta" not in t1
