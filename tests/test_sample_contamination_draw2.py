"""The draw-2 contamination set: sampler, artifact, containment, disjointness.

Same shape as ``tests/test_sample_contamination.py`` — most checks run offline against
the committed artifact (``items/items_contamination_cc2025_draw2.jsonl``); the ones
needing the live train split are marked ``dataset``.

The property these tests exist to protect is **pair-disjointness from draw 1 with
honest claim overlap**: draw 2 shares no (claim, abstract) pair with draw 1 and must
never be allowed to, while it shares 166 of its 206 claims and that is reported rather
than hidden.
"""

from __future__ import annotations

import random
from collections import Counter
from pathlib import Path

import pytest

from src import artifacts, sample_contamination_draw2 as draw2
from src.sample_contamination import _bin_of, _decile_edges, _pair_of
from src.schema import GOLD_3CLASS, validate_item

#: The train-2025 draws and the original pilot are not in every copy of the repository; the tests that read them
#: skip there.
needs_committed_draws = pytest.mark.skipif(
    not all((Path(__file__).resolve().parents[1] / "items" / name).is_file() for name in (
        "items_contamination_cc2025.jsonl", "items_contamination_cc2025_draw2.jsonl", "items_pilot.jsonl")),
    reason="the train-2025 draws or the original pilot are not in this copy of the repository")

REPO_ROOT = Path(__file__).resolve().parents[1]
ITEMS_DRAW2 = REPO_ROOT / "items" / "items_contamination_cc2025_draw2.jsonl"
ITEMS_DRAW1 = REPO_ROOT / "items" / "items_contamination_cc2025.jsonl"
ITEMS_PILOT = REPO_ROOT / "items" / "items_pilot.jsonl"

#: The achieved draw. `contradicted` reaches 100 only because of the neighbour-bin
#: top-up: pilot decile bins 1/5/6 hold 0/9/1 unused Refutes pairs (draw 1 took all
#: nine bin 1 ever had), leaving the class 20 short, so 20 pairs were taken from
#: neighbouring bins (an explicit opt-in). Nothing was padded or duplicated and no
#: draw-1 pair was reused — the top-up pairs are real, distinct, and stamped.
EXPECTED_PER_LABEL = {"supported": 100, "contradicted": 100, "not_mentioned": 100}
EXPECTED_TOTAL = 300
EXPECTED_DISTINCT_CLAIMS = 206
EXPECTED_CLAIMS_SHARED_WITH_DRAW1 = 166
EXPECTED_CLAIMS_NEW_VS_DRAW1 = 40
EXPECTED_TOPUP_N = 20
#: contradicted bin -> pairs the unused pool actually held, against a want of 10.
EXPECTED_SHORTFALL_BINS = {1: 0, 5: 9, 6: 1}
#: (intended_bin, source_bin) -> n. Nearest-first, sides alternated.
EXPECTED_TOPUP_ALLOCATION = {
    (1, 0): 5, (1, 2): 5, (5, 4): 1, (6, 4): 2, (6, 7): 4, (6, 8): 3,
}


@pytest.fixture(scope="session")
def committed():
    return artifacts.read_items(ITEMS_DRAW2)


@pytest.fixture(scope="session")
def draw1():
    return artifacts.read_items(ITEMS_DRAW1)


@pytest.fixture(scope="session")
def pilot_cc():
    return [i for i in artifacts.read_items(ITEMS_PILOT)
            if i["benchmark"] == "climatecheck"]


# ---------------------------------------------------------------------------------
# the committed artifact (offline)
# ---------------------------------------------------------------------------------
@needs_committed_draws
class TestCommittedArtifact:
    def test_seed_is_20260731_not_42(self) -> None:
        assert draw2.SEED == 20260731

    def test_total_and_per_label_counts(self, committed) -> None:
        assert len(committed) == EXPECTED_TOTAL
        assert Counter(i["gold_3class"] for i in committed) == EXPECTED_PER_LABEL

    def test_every_written_item_validates(self, committed) -> None:
        for item in committed:
            validate_item(item)

    def test_no_duplicate_item_ids_or_pairs(self, committed) -> None:
        ids = [i["item_id"] for i in committed]
        assert len(set(ids)) == len(ids) == EXPECTED_TOTAL
        pairs = [_pair_of(i) for i in committed]
        assert len(set(pairs)) == len(pairs)

    def test_carries_no_source_text(self, committed) -> None:
        for item in committed:
            assert item["evidence"] is None, item["item_id"]
            assert item["query"] is None, item["item_id"]
            assert item["candidate"] is None, item["item_id"]

    def test_hash_sidecar_matches(self) -> None:
        assert artifacts.verify_sha256(ITEMS_DRAW2)

    def test_gold_binary_is_derived_everywhere(self, committed) -> None:
        for item in committed:
            expected = 0 if item["gold_3class"] == "supported" else 1
            assert item["gold_binary"] == expected, item["item_id"]


# ---------------------------------------------------------------------------------
# disjointness from draw 1 — the property this set exists to have
# ---------------------------------------------------------------------------------
@needs_committed_draws
class TestDisjointFromDraw1:
    def test_zero_pair_overlap(self, committed, draw1) -> None:
        assert not ({i["item_id"] for i in committed}
                    & {i["item_id"] for i in draw1})
        assert not ({_pair_of(i) for i in committed}
                    & {_pair_of(i) for i in draw1})

    def test_check_disjoint_from_draw1_reports_the_recorded_overlap(
        self, committed, draw1
    ) -> None:
        result = draw2.check_disjoint_from_draw1(committed, draw1)
        assert result["pair_overlap"] == 0
        assert result["draw2_claims"] == EXPECTED_DISTINCT_CLAIMS
        assert result["claims_shared_with_draw1"] == EXPECTED_CLAIMS_SHARED_WITH_DRAW1
        assert result["claims_new_vs_draw1"] == EXPECTED_CLAIMS_NEW_VS_DRAW1

    def test_check_disjoint_from_draw1_raises_on_a_shared_pair(
        self, committed, draw1
    ) -> None:
        """The guard must raise, not filter — a shared pair means the draw is wrong."""
        with pytest.raises(Exception) as exc:
            draw2.check_disjoint_from_draw1(committed + [draw1[0]], draw1)
        assert "pair-disjoint" in str(exc.value)

    def test_claim_overlap_is_large_and_that_is_expected(self, committed, draw1) -> None:
        """Not a defect — the pool only had 40 untouched claims. Pinned so the
        published overlap caveat cannot silently drift."""
        shared = ({i["cluster_id"] for i in committed}
                  & {i["cluster_id"] for i in draw1})
        assert len(shared) == EXPECTED_CLAIMS_SHARED_WITH_DRAW1
        on_draw1_claim = sum(1 for i in committed if i["cluster_id"] in shared)
        assert on_draw1_claim == 240

    def test_reaches_every_untouched_claim_the_pool_had(self, committed, draw1) -> None:
        new = ({i["cluster_id"] for i in committed}
               - {i["cluster_id"] for i in draw1})
        assert len(new) == EXPECTED_CLAIMS_NEW_VS_DRAW1 == 40


# ---------------------------------------------------------------------------------
# containment — the train2025 exception must not leak
# ---------------------------------------------------------------------------------
@needs_committed_draws
class TestNamespaceAndContainment:
    def test_every_item_is_in_the_train2025_namespace(self, committed) -> None:
        for item in committed:
            assert item["item_id"].startswith("climatecheck:train2025:"), \
                item["item_id"]

    def test_exposure_probe_marker_and_data_version(self, committed) -> None:
        for item in committed:
            assert item["strata"]["exposure_probe"] is True, item["item_id"]
            assert item["strata"]["data_version"] == "2025", item["item_id"]

    def test_strata_is_a_superset_of_draw1s_keys(self, committed, draw1) -> None:
        """Client, parser, scorer and hydrate must work unchanged across both draws.
        Draw 2 adds only the three top-up keys, and adds them to every item so a
        groupby on the flag never hits a missing key."""
        d1_keys = {k for i in draw1 for k in i["strata"]}
        d2_keys = {k for i in committed for k in i["strata"]}
        assert d1_keys <= d2_keys
        assert d2_keys - d1_keys == {
            "topup_from_neighbour_bin", "topup_intended_bin", "topup_source_bin"}
        for item in committed:
            for key in d2_keys:
                assert key in item["strata"], (item["item_id"], key)

    def test_constant_fields(self, committed) -> None:
        for item in committed:
            assert item["benchmark"] == "climatecheck"
            assert item["domain"] == "scientific"
            assert item["task_type"] == "claim_verification"
            assert item["sample_weight"] == 1.0

    def test_not_merged_into_other_item_files(self, committed) -> None:
        for path in (ITEMS_PILOT, REPO_ROOT / "items" / "items.jsonl"):
            if not path.exists():
                continue
            others = artifacts.read_items(path)
            assert not any(":train2025:" in i["item_id"] for i in others), path

    def test_pair_and_cluster_disjoint_from_pilot_climatecheck(
        self, committed, pilot_cc
    ) -> None:
        assert not ({_pair_of(i) for i in committed}
                    & {_pair_of(i) for i in pilot_cc})
        assert not ({i["cluster_id"] for i in committed}
                    & {i["cluster_id"] for i in pilot_cc})


# ---------------------------------------------------------------------------------
# the length match
# ---------------------------------------------------------------------------------
@needs_committed_draws
class TestDecileMatch:
    def test_supported_and_not_mentioned_match_the_pilot_exactly(
        self, committed, pilot_cc
    ) -> None:
        for label in ("supported", "not_mentioned"):
            pilot_chars = [i["evidence_chars"] for i in pilot_cc
                           if i["gold_3class"] == label]
            edges = _decile_edges(pilot_chars)
            wanted = Counter(_bin_of(edges, v) for v in pilot_chars)
            achieved = Counter(_bin_of(edges, i["evidence_chars"]) for i in committed
                               if i["gold_3class"] == label)
            assert achieved == wanted, f"{label}: decile histograms diverge"

    def test_contradicted_is_short_in_exactly_the_recorded_bins_before_topup(
        self, committed, pilot_cc
    ) -> None:
        """By actual abstract length, bins 1/5/6 are still short — the top-up pairs
        sit at their true lengths, in their donor bins. That is the whole point of
        stamping them: the length skew is visible in the data, not papered over."""
        pilot_chars = [i["evidence_chars"] for i in pilot_cc
                       if i["gold_3class"] == "contradicted"]
        edges = _decile_edges(pilot_chars)
        wanted = Counter(_bin_of(edges, v) for v in pilot_chars)
        natural = Counter(
            _bin_of(edges, i["evidence_chars"]) for i in committed
            if i["gold_3class"] == "contradicted"
            and not i["strata"]["topup_from_neighbour_bin"])
        short = {b: natural.get(b, 0) for b in wanted if natural.get(b, 0) < wanted[b]}
        assert short == EXPECTED_SHORTFALL_BINS
        for b in wanted:
            if b not in EXPECTED_SHORTFALL_BINS:
                assert natural[b] == wanted[b], f"bin {b} drifted"

    def test_dropping_the_topup_recovers_an_exactly_matched_subset(
        self, committed, pilot_cc
    ) -> None:
        """The promise the stamp makes: filter the flag out and what remains is the
        280-item, exactly-length-matched draw."""
        clean = [i for i in committed
                 if not i["strata"]["topup_from_neighbour_bin"]]
        assert len(clean) == EXPECTED_TOTAL - EXPECTED_TOPUP_N == 280
        assert Counter(i["gold_3class"] for i in clean) == {
            "supported": 100, "contradicted": 80, "not_mentioned": 100}
        for label in ("supported", "not_mentioned"):
            pilot_chars = [i["evidence_chars"] for i in pilot_cc
                           if i["gold_3class"] == label]
            edges = _decile_edges(pilot_chars)
            assert Counter(_bin_of(edges, i["evidence_chars"]) for i in clean
                           if i["gold_3class"] == label) == \
                   Counter(_bin_of(edges, v) for v in pilot_chars)

    def test_matched_against_the_same_pilot_reference_as_draw1(self) -> None:
        """Keeping the reference identical is what makes the two draws comparable."""
        assert draw2.PILOT_PATH.name == "items_pilot.jsonl"
        from src import sample_contamination as d1
        assert draw2.PILOT_PATH == d1.PILOT_PATH

    def test_claim_reuse_matches_the_recorded_histogram(self, committed) -> None:
        """The top-up's second cost, measured and pinned: it adds no new claims, so
        all 20 extra pairs land on claims already in the draw. Max reuse goes 3 -> 4
        and the singleton count falls from 137 to 130. Still inside the pool's own
        cap of 5 abstracts per train claim, so nothing is duplicated."""
        per_claim = Counter(i["cluster_id"] for i in committed)
        assert len(per_claim) == EXPECTED_DISTINCT_CLAIMS
        assert dict(sorted(Counter(per_claim.values()).items())) == {
            1: 130, 2: 62, 3: 10, 4: 4}
        assert max(per_claim.values()) <= 4

        clean = Counter(i["cluster_id"] for i in committed
                        if not i["strata"]["topup_from_neighbour_bin"])
        assert dict(sorted(Counter(clean.values()).items())) == {1: 137, 2: 64, 3: 5}


# ---------------------------------------------------------------------------------
# the neighbour-bin top-up — 20 real, distinct, stamped pairs from neighbouring bins
# ---------------------------------------------------------------------------------
@needs_committed_draws
class TestTopup:
    def test_exactly_twenty_pairs_are_stamped(self, committed) -> None:
        stamped = [i for i in committed
                   if i["strata"]["topup_from_neighbour_bin"]]
        assert len(stamped) == EXPECTED_TOPUP_N
        assert {i["gold_3class"] for i in stamped} == {"contradicted"}

    def test_allocation_is_nearest_first_and_side_balanced(self, committed) -> None:
        alloc = Counter(
            (i["strata"]["topup_intended_bin"], i["strata"]["topup_source_bin"])
            for i in committed if i["strata"]["topup_from_neighbour_bin"])
        assert dict(alloc) == EXPECTED_TOPUP_ALLOCATION
        # bin 1's deficit is filled 5 from below and 5 from above, not 10 from one side
        assert alloc[(1, 0)] == alloc[(1, 2)]

    def test_no_donor_is_more_than_two_bins_away(self, committed) -> None:
        for item in committed:
            if not item["strata"]["topup_from_neighbour_bin"]:
                continue
            distance = abs(item["strata"]["topup_source_bin"]
                           - item["strata"]["topup_intended_bin"])
            assert 1 <= distance <= 2, item["item_id"]

    def test_unstamped_items_carry_null_bin_fields(self, committed) -> None:
        for item in committed:
            if item["strata"]["topup_from_neighbour_bin"]:
                continue
            assert item["strata"]["topup_intended_bin"] is None
            assert item["strata"]["topup_source_bin"] is None

    def test_topup_pairs_are_real_distinct_and_not_from_draw1(
        self, committed, draw1
    ) -> None:
        """Nothing padded, nothing duplicated, nothing reused from draw 1."""
        stamped = [i for i in committed
                   if i["strata"]["topup_from_neighbour_bin"]]
        ids = [i["item_id"] for i in stamped]
        assert len(set(ids)) == len(ids) == EXPECTED_TOPUP_N
        assert not set(ids) & {i["item_id"] for i in draw1}
        others = {i["item_id"] for i in committed} - set(ids)
        assert not set(ids) & others

    def test_the_stamp_lands_on_the_donor_bins_actual_lengths(
        self, committed, pilot_cc
    ) -> None:
        """A stamped pair's real length must fall in the bin it says it came from —
        otherwise the recorded provenance would be fiction."""
        pilot_chars = [i["evidence_chars"] for i in pilot_cc
                       if i["gold_3class"] == "contradicted"]
        edges = _decile_edges(pilot_chars)
        for item in committed:
            if not item["strata"]["topup_from_neighbour_bin"]:
                continue
            assert _bin_of(edges, item["evidence_chars"]) == \
                   item["strata"]["topup_source_bin"], item["item_id"]

    def test_topup_is_off_by_default(self) -> None:
        """It weakens the length match, so it must never happen by accident."""
        import inspect

        sig = inspect.signature(draw2.draw_decile_matched_preferring_novel)
        assert sig.parameters["topup"].default is False
        sig2 = inspect.signature(draw2.build_draw2_sample)
        assert sig2.parameters["topup"].default is False


# ---------------------------------------------------------------------------------
# the draw algorithm itself (offline, synthetic)
# ---------------------------------------------------------------------------------
def _synthetic(n: int, claim: str, chars: int, label: str = "supported") -> dict:
    return {
        "item_id": f"climatecheck:train2025:claim{n:04d}:abs{n:07d}",
        "benchmark": "climatecheck", "domain": "scientific",
        "task_type": "claim_verification", "cluster_id": claim,
        "evidence": None, "query": None, "candidate": None,
        "gold_3class": label, "gold_binary": 0 if label == "supported" else 1,
        "gold_label_source": "field=annotation value='Supports'",
        "strata": {}, "evidence_chars": chars, "candidate_chars": 10,
        "sample_weight": 1.0,
    }


class TestDrawAlgorithm:
    def test_rejects_an_unknown_novelty_priority(self) -> None:
        with pytest.raises(ValueError, match="novelty_priority"):
            draw2.draw_decile_matched_preferring_novel(
                [], [1, 2], random.Random(0), Counter(), novelty_priority="nope")

    def test_tiebreak_takes_one_pair_per_claim_before_any_second(self) -> None:
        """The round-robin clause: with 4 claims of 2 pairs each and 4 slots, every
        drawn pair must come from a different claim."""
        pool = [_synthetic(i, f"c{i // 2}", 100 + i) for i in range(8)]
        drawn, _ = draw_helper(pool, [100] * 4, Counter())
        assert len({i["cluster_id"] for i in drawn}) == len(drawn)

    def test_novelty_breaks_ties_within_a_round(self) -> None:
        """Two claims, one slot, identical lengths: the one draw 1 never used wins."""
        pool = [_synthetic(0, "seen", 100), _synthetic(1, "fresh", 100)]
        drawn, _ = draw_helper(pool, [100], Counter({"seen": 3}))
        assert drawn[0]["cluster_id"] == "fresh"

    def test_novelty_first_can_take_a_second_pair_before_a_first(self) -> None:
        """The rejected ordering, pinned so the measured trade-off stays reproducible."""
        pool = [_synthetic(0, "fresh", 100), _synthetic(1, "fresh", 101),
                _synthetic(2, "seen", 102)]
        drawn, _ = draw_helper(pool, [100, 101], Counter({"seen": 1}),
                               novelty_priority="first")
        assert {i["cluster_id"] for i in drawn} == {"fresh"}

    def test_shortfall_is_reported_never_padded_or_borrowed(self) -> None:
        """Two bins wanting one each, but the second bin's pool is empty."""
        pool = [_synthetic(0, "a", 10), _synthetic(1, "b", 10)]
        drawn, diag = draw_helper(pool, [10, 1000], Counter())
        assert len(drawn) == 1
        assert diag["shortfalls"], "an empty bin must be reported"
        assert all(i["evidence_chars"] == 10 for i in drawn), "borrowed across bins"

    def test_draw_is_deterministic_under_the_seed(self) -> None:
        pool = [_synthetic(i, f"c{i % 5}", 100 + i) for i in range(20)]
        a, _ = draw_helper(pool, list(range(100, 110)), Counter(), seed=draw2.SEED)
        b, _ = draw_helper(pool, list(range(100, 110)), Counter(), seed=draw2.SEED)
        assert [i["item_id"] for i in a] == [i["item_id"] for i in b]


def draw_helper(pool, pilot_chars, prior, novelty_priority="tiebreak", seed=0):
    return draw2.draw_decile_matched_preferring_novel(
        pool, pilot_chars, random.Random(seed), prior,
        novelty_priority=novelty_priority)


# ---------------------------------------------------------------------------------
# refuse-to-overwrite (offline — fires before any dataset access)
# ---------------------------------------------------------------------------------
class TestRefuseToOverwrite:
    def test_existing_file_is_refused(self, tmp_path: Path, capsys) -> None:
        target = tmp_path / "items_contamination_cc2025_draw2.jsonl"
        target.write_text("{}\n", encoding="utf-8")
        rc = draw2._main(["--items-path", str(target)])
        assert rc == 1
        assert "REFUSING TO OVERWRITE" in capsys.readouterr().out
        assert target.read_text(encoding="utf-8") == "{}\n"

    @needs_committed_draws
    def test_the_real_artifact_is_refused_too(self, capsys) -> None:
        rc = draw2._main(["--items-path", str(ITEMS_DRAW2)])
        assert rc == 1
        capsys.readouterr()


# ---------------------------------------------------------------------------------
# live train split (dataset-backed)
# ---------------------------------------------------------------------------------
@pytest.mark.dataset
class TestAgainstLiveData:
    def test_every_item_traces_to_a_loaded_train2025_row(self, committed) -> None:
        from src.loaders.climatecheck_train2025 import load_climatecheck_train2025

        by_id = {i["item_id"]: i
                 for i in load_climatecheck_train2025(with_text=False)}
        for item in committed:
            source = by_id.get(item["item_id"])
            assert source is not None, f"{item['item_id']} is not a loaded row"
            for field in ("gold_3class", "gold_binary", "cluster_id",
                          "evidence_chars", "candidate_chars", "gold_label_source"):
                assert item[field] == source[field], f"{item['item_id']}.{field}"

    def test_rebuilding_reproduces_the_committed_file(self) -> None:
        """Byte-reproducible from the seed — the frozen-artifact guarantee."""
        drawn, stats = draw2.build_draw2_sample(
            pilot_path=ITEMS_PILOT, draw1_path=ITEMS_DRAW1, topup=True)
        from src.schema import strip_text

        rebuilt = [strip_text(i) for i in drawn]
        committed = artifacts.read_items(ITEMS_DRAW2)
        assert [i["item_id"] for i in rebuilt] == [i["item_id"] for i in committed]
        assert stats["n_total"] == EXPECTED_TOTAL
        assert stats["novelty_priority"] == "tiebreak"
        assert stats["topup"]["n_total"] == EXPECTED_TOPUP_N

    def test_the_unused_pool_is_the_full_remainder(self) -> None:
        from src.loaders.climatecheck_train2025 import load_climatecheck_train2025

        pool = load_climatecheck_train2025(with_text=False)
        d1 = {i["item_id"] for i in artifacts.read_items(ITEMS_DRAW1)}
        assert len(pool) - len(d1) == 845
        assert len({i["cluster_id"] for i in pool}) == 259

    def test_hydration_routes_draw2_to_the_train2025_loader(self, committed) -> None:
        from src.hydrate import hydrate

        hydrated = hydrate(committed[:3])
        for item in hydrated:
            assert item["evidence"], item["item_id"]
            assert item["candidate"], item["item_id"]
            assert item["query"] is None
            assert len(item["evidence"]) == item["evidence_chars"]
            assert len(item["candidate"]) == item["candidate_chars"]
