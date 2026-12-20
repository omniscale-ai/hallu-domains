"""The train-2025 contamination-probe set (draw 1): loader, sampler, artifact, and containment.

Most checks here run offline against the committed artifact
(``items/items_contamination_cc2025.jsonl``); the ones that need the live train
split are marked ``dataset``, like every other dataset-backed test.
"""

from __future__ import annotations

import json
from collections import Counter
from pathlib import Path

import pytest

from src import artifacts, sample_contamination
from src.sample_contamination import _bin_of, _decile_edges, _pair_of
from src.schema import GOLD_3CLASS, validate_item

#: The train-2025 draws and the original pilot are not in every copy of the repository; the tests that read them
#: skip there.
needs_committed_draws = pytest.mark.skipif(
    not all((Path(__file__).resolve().parents[1] / "items" / name).is_file() for name in (
        "items_contamination_cc2025.jsonl", "items_contamination_cc2025_draw2.jsonl", "items_pilot.jsonl")),
    reason="the train-2025 draws or the original pilot are not in this copy of the repository")

REPO_ROOT = Path(__file__).resolve().parents[1]
ITEMS_CONTAMINATION = REPO_ROOT / "items" / "items_contamination_cc2025.jsonl"
ITEMS_PILOT = REPO_ROOT / "items" / "items_pilot.jsonl"

#: The achieved draw. `contradicted` is 99, not 100: pilot decile
#: bin 1 (969–1064 evidence chars) holds only 9 train-2025 Refutes pairs against the
#: pilot's 10, and the rules say never pad, never borrow from an adjacent bin. The
#: shortfall is reported, which is why these tests assert 299 and not 300.
EXPECTED_PER_LABEL = {"supported": 100, "contradicted": 99, "not_mentioned": 100}
EXPECTED_TOTAL = 299


@pytest.fixture(scope="session")
def committed():
    return artifacts.read_items(ITEMS_CONTAMINATION)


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
        assert sample_contamination.SEED == 20260731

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

    def test_no_text_leaks_into_the_raw_bytes(self) -> None:
        raw = ITEMS_CONTAMINATION.read_text(encoding="utf-8")
        for line in raw.splitlines():
            record = json.loads(line)
            for key, value in record.items():
                if isinstance(value, str) and key not in ("gold_label_source",):
                    assert len(value) < 120, f"{key} looks like source text"

    def test_char_counts_survive(self, committed) -> None:
        for item in committed:
            assert item["evidence_chars"] > 0
            assert item["candidate_chars"] > 0

    def test_sha256_sidecar_matches(self) -> None:
        assert artifacts.verify_sha256(ITEMS_CONTAMINATION)

    def test_sidecar_name(self) -> None:
        sidecar = artifacts.sidecar_path(ITEMS_CONTAMINATION)
        assert sidecar.name == "items_contamination_cc2025.sha256"
        assert sidecar.exists()


# ---------------------------------------------------------------------------------
# namespace and containment (offline)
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

    def test_constant_fields(self, committed) -> None:
        for item in committed:
            assert item["benchmark"] == "climatecheck"
            assert item["domain"] == "scientific"
            assert item["task_type"] == "claim_verification"
            assert item["sample_weight"] == 1.0

    def test_not_merged_into_other_item_files(self, committed) -> None:
        """The probe lives in its own file; nothing train2025 may leak elsewhere."""
        for path in (ITEMS_PILOT, REPO_ROOT / "items" / "items.jsonl"):
            if not path.exists():
                continue
            others = artifacts.read_items(path)
            assert not any(":train2025:" in i["item_id"] for i in others), path

    def test_pair_disjoint_from_pilot_climatecheck(self, committed, pilot_cc) -> None:
        """Offline shadow of the live cross-split check, against the frozen pilot."""
        probe_pairs = {_pair_of(i) for i in committed}
        pilot_pairs = {_pair_of(i) for i in pilot_cc}
        assert not probe_pairs & pilot_pairs

    def test_clusters_disjoint_from_pilot_climatecheck(self, committed, pilot_cc) -> None:
        """Bare claim_id spaces are disjoint across splits (verified live), so no
        train2025 cluster_id may collide with a pilot one."""
        assert not ({i["cluster_id"] for i in committed}
                    & {i["cluster_id"] for i in pilot_cc})


# ---------------------------------------------------------------------------------
# the length match (offline — both sides of it are committed artifacts)
# ---------------------------------------------------------------------------------
@needs_committed_draws
class TestDecileMatch:
    def test_per_class_histograms_match_the_pilot(self, committed, pilot_cc) -> None:
        """Per class, the drawn evidence_chars decile histogram equals the pilot's,
        except the one recorded shortfall (contradicted, bin 1: 9 vs 10)."""
        for label in GOLD_3CLASS:
            pilot_chars = [i["evidence_chars"] for i in pilot_cc
                           if i["gold_3class"] == label]
            edges = _decile_edges(pilot_chars)
            wanted = Counter(_bin_of(edges, v) for v in pilot_chars)
            achieved = Counter(
                _bin_of(edges, i["evidence_chars"]) for i in committed
                if i["gold_3class"] == label
            )
            if label == "contradicted":
                assert wanted[1] - achieved[1] == 1, \
                    "the recorded bin-1 shortfall changed"
                wanted[1] -= 1
            assert achieved == wanted, f"{label}: decile histograms diverge"

    def test_pilot_reference_is_what_the_sampler_expects(self) -> None:
        pilot = sample_contamination.load_pilot_reference(ITEMS_PILOT)
        assert len(pilot) == 300
        assert Counter(i["gold_3class"] for i in pilot) == {
            label: 100 for label in GOLD_3CLASS
        }

    def test_claim_diversity_within_classes(self, committed) -> None:
        """supported and not_mentioned reuse no claim; contradicted reuses exactly
        12 (the decile constraint's recorded diversity cost), never more than twice."""
        for label, n_distinct, reused in (
            ("supported", 100, 0), ("contradicted", 87, 12), ("not_mentioned", 100, 0),
        ):
            per_claim = Counter(i["cluster_id"] for i in committed
                                if i["gold_3class"] == label)
            assert len(per_claim) == n_distinct, label
            assert sum(1 for n in per_claim.values() if n > 1) == reused, label
            assert max(per_claim.values()) <= 2, label


# ---------------------------------------------------------------------------------
# refuse-to-overwrite (offline — the guard fires before any dataset access)
# ---------------------------------------------------------------------------------
class TestRefuseToOverwrite:
    def test_existing_file_is_refused(self, tmp_path: Path, capsys) -> None:
        target = tmp_path / "items_contamination_cc2025.jsonl"
        target.write_text("{}\n", encoding="utf-8")
        rc = sample_contamination._main(["--items-path", str(target)])
        assert rc == 1
        assert "REFUSING TO OVERWRITE" in capsys.readouterr().out
        assert target.read_text(encoding="utf-8") == "{}\n"

    @needs_committed_draws
    def test_the_real_artifact_is_refused_too(self, capsys) -> None:
        rc = sample_contamination._main(["--items-path", str(ITEMS_CONTAMINATION)])
        assert rc == 1
        capsys.readouterr()


# ---------------------------------------------------------------------------------
# live train split (dataset-backed)
# ---------------------------------------------------------------------------------
@pytest.fixture(scope="session")
def train_items():
    from src.loaders.climatecheck_train2025 import load_climatecheck_train2025

    return load_climatecheck_train2025(with_text=True)


@pytest.mark.dataset
class TestTrainLoader:
    def test_checkpoint_1144_pairs_259_claims(self, train_items) -> None:
        assert len(train_items) == 1144
        assert len({i["cluster_id"] for i in train_items}) == 259

    def test_2025_label_counts(self, train_items) -> None:
        assert Counter(i["gold_3class"] for i in train_items) == {
            "supported": 446, "contradicted": 241, "not_mentioned": 457,
        }

    def test_d02_on_train_five_collided_ids_two_carry_three_texts(
        self, train_items
    ) -> None:
        variants = Counter(
            c.rsplit(".", 1)[0] for c in {i["cluster_id"] for i in train_items}
        )
        collided = {k: v for k, v in variants.items() if v > 1}
        assert len(collided) == 5
        assert sorted(collided.values()) == [2, 2, 2, 3, 3]

    def test_train_caps_at_five_pairs_per_claim(self, train_items) -> None:
        per_claim = Counter(i["cluster_id"] for i in train_items)
        assert max(per_claim.values()) == 5

    def test_namespace_and_marker_on_every_loaded_item(self, train_items) -> None:
        for item in train_items:
            assert item["item_id"].startswith("climatecheck:train2025:")
            assert item["strata"]["exposure_probe"] is True


@pytest.mark.dataset
class TestCrossSplitIntegrity:
    def test_train2025_is_disjoint_from_test(self, train_items, cc_items) -> None:
        result = sample_contamination.check_disjoint_from_test(train_items, cc_items)
        assert result["claim_text_overlap"] == 0
        assert result["pair_overlap"] == 0
        assert result["bare_claim_id_overlap"] == 0

    def test_an_injected_overlap_is_caught(self, train_items, cc_items) -> None:
        tampered = dict(train_items[0], candidate=cc_items[0]["candidate"])
        with pytest.raises(sample_contamination.ContaminationSampleError,
                           match="cross-split overlap"):
            sample_contamination.check_disjoint_from_test(
                [tampered], cc_items
            )

    def test_unhydrated_items_are_rejected(self, train_items, cc_items) -> None:
        stripped = [dict(train_items[0], candidate=None)]
        with pytest.raises(sample_contamination.ContaminationSampleError,
                           match="lack claim text"):
            sample_contamination.check_disjoint_from_test(stripped, cc_items)


@pytest.mark.dataset
class TestProvenanceAndDeterminism:
    def test_committed_file_reproduces_from_the_seed(self, committed) -> None:
        """Same seed, same code, same data -> byte-identical stripped records."""
        from src.schema import strip_text

        drawn, _ = sample_contamination.build_contamination_sample()
        assert [i["item_id"] for i in drawn] == [i["item_id"] for i in committed]
        rebuilt = {i["item_id"]: strip_text(i) for i in drawn}
        for item in committed:
            assert rebuilt[item["item_id"]] == item

    def test_every_committed_item_traces_to_a_loaded_row(
        self, committed, train_items
    ) -> None:
        from src.schema import strip_text

        by_id = {i["item_id"]: strip_text(i) for i in train_items}
        for item in committed:
            assert by_id.get(item["item_id"]) == item, item["item_id"]


@pytest.mark.dataset
class TestHydration:
    def test_round_trip_restores_text(self, committed) -> None:
        from src.hydrate import hydrate

        filled = hydrate(committed)
        assert len(filled) == EXPECTED_TOTAL
        for item in filled:
            assert item["evidence"] and len(item["evidence"]) == item["evidence_chars"]
            assert item["candidate"] and \
                len(item["candidate"]) == item["candidate_chars"]
            assert item["query"] is None


# ---------------------------------------------------------------------------------
# the same probes under Sonnet 5.5 (offline: committed predictions only)
# ---------------------------------------------------------------------------------
@needs_committed_draws
class TestSonnet55Contrast:
    def test_it_scores_both_draws_against_the_pilots_climatecheck_half(self) -> None:
        from analysis import paired_contamination_delta as pcd

        # compare() runs _same_config on every set, so a run on another model, prompt or
        # arm than the pilot reference would raise here
        result = pcd.compare(contrast="sonnet55-cc2025", resamples=200)
        assert result["pilot_reference"]["n_items"] == 300
        assert [s["n_items"] for s in result["sets"]] == [EXPECTED_TOTAL, 300, 280]

    def test_it_holds_the_default_contrasts_items(self) -> None:
        from analysis import paired_contamination_delta as pcd

        nemotron, sonnet = pcd.CONTRASTS["nemotron-cc2025"], pcd.CONTRASTS["sonnet55-cc2025"]
        assert sonnet["reference_items"] == nemotron["reference_items"]
        assert ([(n, i, t) for n, i, _, t in sonnet["sets"]]
                == [(n, i, t) for n, i, _, t in nemotron["sets"]])
