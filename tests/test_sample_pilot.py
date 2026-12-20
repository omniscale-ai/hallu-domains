"""Balanced pilot sampler, hydration, and artifact integrity."""

from __future__ import annotations

import json
from collections import Counter
from pathlib import Path

import pytest

from src import artifacts, sample_pilot
from src.hydrate import HydrationError, hydrate
from src.schema import GOLD_3CLASS, validate_item

pytestmark = pytest.mark.dataset

REPO_ROOT = Path(__file__).resolve().parents[1]
ITEMS_PILOT = REPO_ROOT / "items" / "items_pilot.jsonl"


@pytest.fixture(scope="session")
def pilot_cc():
    items, stats = sample_pilot.sample_climatecheck()
    return items, stats


@pytest.fixture(scope="session")
def pilot_tp():
    items, stats = sample_pilot.sample_triviaplus()
    return items, stats


# ---------------------------------------------------------------------------------
# targets and balance
# ---------------------------------------------------------------------------------
class TestBalance:
    def test_seed_is_20260731_not_42(self) -> None:
        assert sample_pilot.SEED == 20260731

    def test_target_is_100_per_class(self) -> None:
        assert sample_pilot.TARGET_PER_CLASS == 100

    def test_climatecheck_is_300_items_100_per_class(self, pilot_cc) -> None:
        items, _ = pilot_cc
        assert len(items) == 300
        assert Counter(i["gold_3class"] for i in items) == {
            "supported": 100, "contradicted": 100, "not_mentioned": 100
        }

    def test_triviaplus_is_300_items_100_per_class(self, pilot_tp) -> None:
        items, _ = pilot_tp
        assert len(items) == 300
        assert Counter(i["gold_3class"] for i in items) == {
            "supported": 100, "contradicted": 100, "not_mentioned": 100
        }

    def test_no_shortfall_on_either_benchmark(self, pilot_cc, pilot_tp) -> None:
        for items, _ in (pilot_cc, pilot_tp):
            counts = Counter(i["gold_3class"] for i in items)
            for label in GOLD_3CLASS:
                assert counts[label] == 100, f"{label} fell short"

    def test_balanced_by_construction_destroys_prevalence(self, pilot_cc) -> None:
        """The natural ClimateCheck test rate is 60.7% positive; the pilot is 66.7%."""
        items, _ = pilot_cc
        rate = sum(i["gold_binary"] for i in items) / len(items)
        assert rate == pytest.approx(2 / 3)
        assert rate != pytest.approx(0.607, abs=0.01)


# ---------------------------------------------------------------------------------
# ClimateCheck: maximise distinct claims
# ---------------------------------------------------------------------------------
class TestClimateCheckClaimCoverage:
    def test_test_split_only(self, pilot_cc) -> None:
        items, _ = pilot_cc
        assert all(":test:" in i["item_id"] for i in items)
        assert all(i["strata"]["data_version"] == "2025" for i in items)

    def test_one_pair_per_claim_before_any_second(self, pilot_cc) -> None:
        """Within a label, no claim may contribute a 2nd pair while another has 0."""
        items, _ = pilot_cc
        for label in GOLD_3CLASS:
            sub = [i for i in items if i["gold_3class"] == label]
            per_claim = Counter(i["cluster_id"] for i in sub)
            # a claim contributes k+1 only when every drawn claim contributes >= k
            assert max(per_claim.values()) - min(per_claim.values()) <= 1

    def test_supported_and_nei_use_100_distinct_claims(self, pilot_cc) -> None:
        items, stats = pilot_cc
        assert stats["distinct_claims_per_label"]["supported"] == 100
        assert stats["distinct_claims_per_label"]["not_mentioned"] == 100

    def test_contradicted_exhausts_its_75_claims(self, pilot_cc) -> None:
        """Only 75 claims carry Refutes, so 25 must contribute a second pair."""
        items, stats = pilot_cc
        assert stats["pool_claims_per_label"]["contradicted"] == 75
        assert stats["distinct_claims_per_label"]["contradicted"] == 75
        sub = [i for i in items if i["gold_3class"] == "contradicted"]
        per_claim = Counter(i["cluster_id"] for i in sub)
        assert sum(1 for n in per_claim.values() if n == 2) == 25

    def test_overall_claim_coverage(self, pilot_cc) -> None:
        items, stats = pilot_cc
        assert stats["distinct_claims_total"] == 176
        assert stats["distinct_claims_overall"] == 161
        assert stats["distinct_claims_overall"] / 176 > 0.90

    def test_no_duplicate_claim_abstract_pairs(self, pilot_cc) -> None:
        items, _ = pilot_cc
        ids = [i["item_id"] for i in items]
        assert len(set(ids)) == len(ids) == 300

    def test_uniform_sampling_would_have_been_worse(self, pilot_cc) -> None:
        """The point of the round-robin: it beats naive row sampling on claim spread."""
        import random

        from src.loaders.climatecheck import load_climatecheck

        _, stats = pilot_cc
        population = load_climatecheck(with_text=False)
        rng = random.Random(sample_pilot.SEED)
        naive = []
        for label in GOLD_3CLASS:
            pool = sorted((i for i in population if i["gold_3class"] == label),
                          key=lambda i: i["item_id"])
            naive.extend(rng.sample(pool, 100))
        naive_claims = len({i["cluster_id"] for i in naive})
        assert stats["distinct_claims_overall"] > naive_claims


# ---------------------------------------------------------------------------------
# TRIVIA+ exclusions
# ---------------------------------------------------------------------------------
class TestTriviaPlusExclusions:
    def test_zero_covidqa_rows(self, pilot_tp) -> None:
        items, _ = pilot_tp
        assert not any(i["strata"]["src"] == "covid" for i in items)
        assert not any(i["domain"] == "biomedical" for i in items)
        assert all(i["domain"] == "general" for i in items)

    def test_supplementary_dropped(self, pilot_tp) -> None:
        items, _ = pilot_tp
        assert not any(i["strata"]["is_supplementary"] for i in items)
        assert not any(i["strata"]["sentence_label_raw"] == "supplementary" for i in items)

    def test_all_splits_pooled(self, pilot_tp) -> None:
        """Pooling is required: test alone has 29 not_mentioned against a target of 100."""
        items, stats = pilot_tp
        assert set(stats["split_spread"]) == {"train", "valid", "test"}
        nm_splits = {i["strata"]["split"] for i in items
                     if i["gold_3class"] == "not_mentioned"}
        assert len(nm_splits) > 1

    def test_not_mentioned_denominator_is_recorded(self, pilot_tp) -> None:
        _, stats = pilot_tp
        assert stats["not_mentioned_population"] == 150
        assert stats["per_label"]["not_mentioned"] / 150 == pytest.approx(2 / 3, abs=0.01)

    def test_sentence_level_not_response_level(self, pilot_tp) -> None:
        items, _ = pilot_tp
        assert all(":sent" in i["item_id"] for i in items)
        assert all("sentence_level_majority_vote" in i["gold_label_source"]
                   for i in items)

    def test_msmarco_is_normalised(self, pilot_tp) -> None:
        items, _ = pilot_tp
        srcs = {i["strata"]["src"] for i in items}
        assert "ms_marco" not in srcs
        raws = {i["strata"]["src_raw"] for i in items}
        assert raws & {"msmarco", "ms_marco"}


# ---------------------------------------------------------------------------------
# determinism and provenance
# ---------------------------------------------------------------------------------
class TestDeterminism:
    def test_same_seed_gives_the_same_climatecheck_draw(self, pilot_cc) -> None:
        items, _ = pilot_cc
        again, _ = sample_pilot.sample_climatecheck()
        assert [i["item_id"] for i in items] == [i["item_id"] for i in again]

    def test_same_seed_gives_the_same_triviaplus_draw(self, pilot_tp) -> None:
        items, _ = pilot_tp
        again, _ = sample_pilot.sample_triviaplus()
        assert [i["item_id"] for i in items] == [i["item_id"] for i in again]

    def test_different_seed_gives_a_different_draw(self, pilot_cc) -> None:
        items, _ = pilot_cc
        other, _ = sample_pilot.sample_climatecheck(seed=1)
        assert [i["item_id"] for i in items] != [i["item_id"] for i in other]
        assert len(other) == 300


class TestNothingFabricated:
    def test_every_item_traces_to_a_loaded_row(self, pilot_cc, pilot_tp) -> None:
        from src.loaders.climatecheck import load_climatecheck
        from src.loaders.triviaplus import load_triviaplus

        cc_items, _ = pilot_cc
        sample_pilot._assert_nothing_fabricated(cc_items, load_climatecheck())
        tp_items, _ = pilot_tp
        sample_pilot._assert_nothing_fabricated(tp_items, load_triviaplus())

    def test_a_tampered_item_is_caught(self, pilot_cc) -> None:
        from src.loaders.climatecheck import load_climatecheck

        items, _ = pilot_cc
        tampered = dict(items[0])
        tampered["candidate"] = "a claim nobody wrote"
        with pytest.raises(AssertionError, match="differs from its loaded row"):
            sample_pilot._assert_nothing_fabricated(
                [tampered], load_climatecheck()
            )

    def test_an_invented_item_id_is_caught(self, pilot_cc) -> None:
        from src.loaders.climatecheck import load_climatecheck

        items, _ = pilot_cc
        invented = dict(items[0])
        invented["item_id"] = "climatecheck:test:claim9999:abs9999999"
        with pytest.raises(AssertionError, match="was not produced by any loader"):
            sample_pilot._assert_nothing_fabricated([invented], load_climatecheck())


# ---------------------------------------------------------------------------------
# the written artifact
# ---------------------------------------------------------------------------------
class TestWrittenItemFile:
    def test_file_exists_with_600_items(self) -> None:
        items = artifacts.read_items(ITEMS_PILOT)
        assert len(items) == 600
        assert Counter(i["benchmark"] for i in items) == {
            "climatecheck": 300, "triviaplus": 300
        }

    def test_carries_no_source_text_for_either_benchmark(self) -> None:
        """Item ids, labels, strata and char counts only: source text for neither benchmark."""
        for item in artifacts.read_items(ITEMS_PILOT):
            assert item["evidence"] is None, item["item_id"]
            assert item["query"] is None, item["item_id"]
            assert item["candidate"] is None, item["item_id"]

    def test_char_counts_survive(self) -> None:
        for item in artifacts.read_items(ITEMS_PILOT):
            assert item["evidence_chars"] > 0
            assert item["candidate_chars"] > 0

    def test_every_written_item_validates(self) -> None:
        for item in artifacts.read_items(ITEMS_PILOT):
            validate_item(item)

    def test_sha256_sidecar_matches(self) -> None:
        assert artifacts.verify_sha256(ITEMS_PILOT)

    def test_sidecar_is_named_items_pilot_sha256(self) -> None:
        """The sidecar is named items_pilot.sha256, not items_pilot.jsonl.sha256."""
        assert artifacts.sidecar_path(ITEMS_PILOT).name == "items_pilot.sha256"
        assert artifacts.sidecar_path(ITEMS_PILOT).exists()

    def test_serialisation_is_byte_stable(self, tmp_path: Path) -> None:
        items = artifacts.read_items(ITEMS_PILOT)
        a = artifacts.write_items(tmp_path / "a.jsonl", items)
        b = artifacts.write_items(tmp_path / "b.jsonl", items)
        assert a == b == artifacts.sha256_file(ITEMS_PILOT)

    def test_no_benchmark_text_leaks_into_the_raw_bytes(self) -> None:
        """Belt and braces: scan the file for any long free-text value."""
        raw = ITEMS_PILOT.read_text(encoding="utf-8")
        for line in raw.splitlines():
            record = json.loads(line)
            for key, value in record.items():
                if isinstance(value, str) and key not in ("gold_label_source",):
                    assert len(value) < 120, f"{key} looks like source text"


# ---------------------------------------------------------------------------------
# hydration
# ---------------------------------------------------------------------------------
class TestHydration:
    def test_round_trip_restores_text_for_both_benchmarks(self) -> None:
        items = artifacts.read_items(ITEMS_PILOT)
        filled = hydrate(items)
        assert len(filled) == 600
        for item in filled:
            assert item["evidence"] and len(item["evidence"]) == item["evidence_chars"]
            assert item["candidate"] and len(item["candidate"]) == item["candidate_chars"]

    def test_climatecheck_query_stays_null_after_hydration(self) -> None:
        filled = hydrate(artifacts.read_items(ITEMS_PILOT))
        cc = [i for i in filled if i["benchmark"] == "climatecheck"]
        assert all(i["query"] is None for i in cc)

    def test_triviaplus_query_is_restored(self) -> None:
        filled = hydrate(artifacts.read_items(ITEMS_PILOT))
        tp = [i for i in filled if i["benchmark"] == "triviaplus"]
        assert all(i["query"] for i in tp)

    def test_labels_are_unchanged_by_hydration(self) -> None:
        items = artifacts.read_items(ITEMS_PILOT)
        filled = hydrate(items)
        for before, after in zip(items, filled, strict=True):
            assert before["gold_3class"] == after["gold_3class"]
            assert before["gold_binary"] == after["gold_binary"]
            assert before["item_id"] == after["item_id"]

    def test_unknown_item_id_raises(self) -> None:
        items = artifacts.read_items(ITEMS_PILOT)[:1]
        items[0] = dict(items[0], item_id="climatecheck:test:claim9999:abs9999999")
        with pytest.raises(HydrationError, match="not present in the current"):
            hydrate(items)

    def test_stale_char_count_raises(self) -> None:
        items = artifacts.read_items(ITEMS_PILOT)[:1]
        items[0] = dict(items[0], evidence_chars=999999)
        with pytest.raises(HydrationError, match="character-count mismatch"):
            hydrate(items)

    def test_drifted_gold_label_raises(self) -> None:
        items = artifacts.read_items(ITEMS_PILOT)[:1]
        flipped = "contradicted" if items[0]["gold_3class"] != "contradicted" else "supported"
        items[0] = dict(items[0], gold_3class=flipped)
        with pytest.raises(HydrationError, match="dataset changed under a frozen"):
            hydrate(items)

    def test_only_present_benchmarks_are_loaded(self) -> None:
        cc_only = [i for i in artifacts.read_items(ITEMS_PILOT)
                   if i["benchmark"] == "climatecheck"]
        filled = hydrate(cc_only, triviaplus_path=Path("nonexistent.parquet"))
        assert len(filled) == 300


# ---------------------------------------------------------------------------------
# artifact helpers
# ---------------------------------------------------------------------------------
class TestArtifacts:
    def test_write_is_atomic_no_tmp_left_behind(self, tmp_path: Path) -> None:
        target = tmp_path / "x.jsonl"
        artifacts.write_items(target, [{"a": 1}])
        assert target.exists()
        assert not list(tmp_path.glob("*.tmp"))

    def test_verify_detects_tampering(self, tmp_path: Path) -> None:
        target = tmp_path / "x.jsonl"
        artifacts.write_items(target, [{"a": 1}])
        artifacts.write_sha256(target)
        assert artifacts.verify_sha256(target)
        target.write_text('{"a":2}\n', encoding="utf-8")
        assert not artifacts.verify_sha256(target)

    def test_missing_sidecar_raises(self, tmp_path: Path) -> None:
        target = tmp_path / "x.jsonl"
        artifacts.write_items(target, [{"a": 1}])
        with pytest.raises(FileNotFoundError):
            artifacts.verify_sha256(target)

    def test_write_retries_then_succeeds(self, tmp_path: Path, monkeypatch) -> None:
        import builtins

        real_open = builtins.open
        calls = {"n": 0}

        def flaky(*args, **kwargs):  # noqa: ANN002, ANN003, ANN202
            if str(args[0]).endswith(".tmp") and calls["n"] < 2:
                calls["n"] += 1
                raise PermissionError("antivirus has the file")
            return real_open(*args, **kwargs)

        monkeypatch.setattr(builtins, "open", flaky)
        monkeypatch.setattr("time.sleep", lambda _s: None)
        artifacts.write_text_retry(tmp_path / "y.txt", "hello")
        assert calls["n"] == 2
        assert (tmp_path / "y.txt").read_text(encoding="utf-8") == "hello"
