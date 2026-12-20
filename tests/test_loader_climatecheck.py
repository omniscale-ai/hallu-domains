"""ClimateCheck loader tests.

Organised in two layers:

* ``TestTrap*`` — one class per known ClimateCheck loader trap.
* ``TestContract*`` — one per assertion of the item data contract.

The trap tests that describe a *failure* mode drive synthetic frames through the
checker, so they prove the assertion actually fires rather than merely that today's
data happens to pass.
"""

from __future__ import annotations

from collections import Counter

import pandas as pd
import pytest

from src.loaders import climatecheck as cc
from src.schema import ItemSchemaError, derive_gold_binary, strip_text, validate_item

pytestmark = pytest.mark.dataset


def _good_frame() -> pd.DataFrame:
    """A minimal frame shaped like the real one, for failure-mode tests."""
    return pd.DataFrame(
        {
            "claim": ["c one", "c one", "c two"],
            "abstract": ["a one", "a two", "a three"],
            "abstract_id": [1, 2, 3],
            "claim_id": [10, 10, 11],
            "annotation": ["Supports", "Refutes", "Not Enough Information"],
            "narrative": ["0_0", "0_0", "2_1;1_7"],
            "data_version": ["2025", "2025", "2025"],
        }
    )


# ---------------------------------------------------------------------------------
# Trap 1 — never load the train split
# ---------------------------------------------------------------------------------
class TestTrapNeverLoadTrain:
    def test_split_is_hardcoded_to_test(self) -> None:
        assert cc.SPLIT == "test"

    def test_resolved_file_is_the_test_parquet(self) -> None:
        assert "test" in cc._TEST_FILE
        assert "train" not in cc._TEST_FILE
        assert cc._TEST_FILE != cc._TRAIN_FILE

    def test_loader_never_requests_the_train_file(self, monkeypatch) -> None:
        """Spy on the download call: only the test parquet may ever be asked for."""
        import huggingface_hub

        requested: list[str] = []

        class _StopHere(RuntimeError):
            pass

        def _spy(repo_id, filename, **kwargs):  # noqa: ANN001, ANN202
            requested.append(filename)
            raise _StopHere

        monkeypatch.setattr(huggingface_hub, "hf_hub_download", _spy)
        with pytest.raises(_StopHere):
            cc.load_climatecheck()

        assert requested == [cc._TEST_FILE]
        assert not any("train" in f for f in requested)

    def test_row_count_is_asserted(self, cc_items) -> None:
        assert len(cc_items) == cc.EXPECTED_ROWS == 1904

    def test_wrong_row_count_raises(self) -> None:
        with pytest.raises(cc.ClimateCheckDataError, match="row count changed"):
            cc._check_row_count(_good_frame())


# ---------------------------------------------------------------------------------
# Trap 2 — `narrative` is multi-label; group is the digit before the underscore
# ---------------------------------------------------------------------------------
class TestTrapNarrativeMultiLabel:
    def test_group_is_digit_before_underscore(self) -> None:
        assert cc.parse_narrative("5_1") == (["5_1"], ["5"])
        assert cc.parse_narrative("0_0") == (["0_0"], ["0"])

    def test_semicolon_separated_multi_label_is_split(self) -> None:
        codes, groups = cc.parse_narrative("2_1;1_7")
        assert codes == ["1_7", "2_1"]
        assert groups == ["1", "2"]

    def test_claim_counted_in_every_group_it_carries(self) -> None:
        """Count in every group, report group sizes as overlapping."""
        _, groups = cc.parse_narrative("4_3;4_5;5_1")
        assert groups == ["4", "5"]          # 4 deduplicated, 5 also present
        _, groups = cc.parse_narrative("1_0;5_3")
        assert set(groups) == {"1", "5"}

    def test_malformed_code_raises(self) -> None:
        for bad in ["", "abc", "5", "5-1", "5_", "_1"]:
            with pytest.raises(cc.ClimateCheckDataError):
                cc.parse_narrative(bad)

    def test_group_outside_cards_scheme_raises(self) -> None:
        with pytest.raises(cc.ClimateCheckDataError, match="outside the CARDS"):
            cc.parse_narrative("9_1")

    def test_live_data_is_multi_label(self, cc_items) -> None:
        multi = [i for i in cc_items if i["strata"]["is_multi_narrative"]]
        assert len(multi) == 100, "100 of 1904 test rows carry more than one code"

    def test_strata_carries_lists_not_scalars(self, cc_items) -> None:
        """A scalar cannot represent a multi-label field."""
        item = cc_items[0]
        assert isinstance(item["strata"]["narrative_codes"], list)
        assert isinstance(item["strata"]["narrative_groups"], list)
        assert "narrative_group" not in item["strata"]
        assert "narrative_code" not in item["strata"]

    def test_all_groups_are_zero_to_five(self, cc_items) -> None:
        seen = {g for i in cc_items for g in i["strata"]["narrative_groups"]}
        assert seen == {"0", "1", "2", "3", "4", "5"}

    def test_overlapping_group_counts_match_recon(self, cc_items) -> None:
        """Per-claim coverage, counting each claim in every group it carries."""
        by_cluster = {}
        for item in cc_items:
            by_cluster[item["cluster_id"]] = item["strata"]["narrative_groups"]
        counts = Counter(g for groups in by_cluster.values() for g in groups)
        # Keyed on the 176 clusters (the claim-text analysis unit). Keyed on the 172 raw
        # claim_ids these read 124/15/16/6/6/11 — the four collided ids carry
        # '0_0','0_0','1_4','0_0', so splitting them adds +3 to group 0 and +1 to group 1.
        assert counts["0"] == 127
        assert counts["1"] == 16
        assert counts["2"] == 16
        assert counts["3"] == 6
        assert counts["4"] == 6
        assert counts["5"] == 11
        assert sum(counts.values()) == 182
        assert sum(counts.values()) > len(by_cluster), "groups must overlap"

    def test_only_groups_1_and_2_clear_the_anecdote_bar(self, cc_items) -> None:
        """Treat any group with fewer than 15 claims as anecdote."""
        by_cluster = {i["cluster_id"]: i["strata"]["narrative_groups"] for i in cc_items}
        counts = Counter(g for groups in by_cluster.values() for g in groups)
        denial = {g: n for g, n in counts.items() if g != "0"}
        assert {g for g, n in denial.items() if n >= 15} == {"1", "2"}


# ---------------------------------------------------------------------------------
# Trap 3 — assert exact `annotation` literals against live data, not the paper's prose
# ---------------------------------------------------------------------------------
class TestTrapAnnotationLiterals:
    def test_exact_literals_present_in_live_data(self, cc_items) -> None:
        sources = {i["gold_label_source"] for i in cc_items}
        assert sources == {
            "field=annotation value='Supports'",
            "field=annotation value='Refutes'",
            "field=annotation value='Not Enough Information'",
        }

    def test_mapping_keys_are_exactly_the_live_literals(self) -> None:
        assert set(cc.ANNOTATION_TO_GOLD3) == {
            "Supports", "Refutes", "Not Enough Information"
        }

    def test_papers_casing_is_not_accepted(self) -> None:
        """The paper writes these differently; matching its casing must not silently work."""
        for wrong in ["supports", "SUPPORTS", "Not enough information",
                      "NOT_ENOUGH_INFORMATION", "NEI"]:
            assert wrong not in cc.ANNOTATION_TO_GOLD3

    def test_changed_literal_raises(self) -> None:
        df = _good_frame()
        df.loc[0, "annotation"] = "supports"       # lower-cased, as in the paper
        with pytest.raises(cc.ClimateCheckDataError, match="literals changed"):
            cc._check_frame(df)


# ---------------------------------------------------------------------------------
# Trap 4 — up to 17 abstracts per claim; aggregation must handle skew
# ---------------------------------------------------------------------------------
class TestTrapSkewedGroupSize:
    def test_max_pairs_per_cluster_is_seventeen(self, cc_items) -> None:
        sizes = Counter(i["cluster_id"] for i in cc_items)
        assert max(sizes.values()) == cc.EXPECTED_MAX_PAIRS_PER_CLUSTER == 17

    def test_group_size_is_highly_skewed(self, cc_items) -> None:
        sizes = Counter(i["cluster_id"] for i in cc_items)
        values = sorted(sizes.values())
        assert min(values) == 1
        assert max(values) == 17
        assert len(set(values)) > 5, "aggregation must handle a variable group size"

    def test_mean_pairs_per_claim(self, cc_items) -> None:
        sizes = Counter(i["cluster_id"] for i in cc_items)
        assert 10.5 < sum(sizes.values()) / len(sizes) < 11.0

    def test_changed_max_raises(self) -> None:
        with pytest.raises(cc.ClimateCheckDataError, match="distinct claim texts"):
            cc._check_claim_structure(_good_frame())   # 2 texts, not 176

    def test_claim_text_spanning_two_ids_raises(self) -> None:
        df = _good_frame()
        df.loc[1, "claim_id"] = 99            # same text "c one" now on two ids
        with pytest.raises(cc.ClimateCheckDataError):
            cc._check_claim_structure(df)


# ---------------------------------------------------------------------------------
# Data contracts
# ---------------------------------------------------------------------------------
class TestContractLabelCounts:
    def test_749_supports_266_refutes_889_nei(self, cc_items) -> None:
        counts = Counter(i["gold_3class"] for i in cc_items)
        assert counts["supported"] == 749
        assert counts["contradicted"] == 266
        assert counts["not_mentioned"] == 889

    def test_total_is_1904(self, cc_items) -> None:
        assert len(cc_items) == 1904
        assert sum(Counter(i["gold_3class"] for i in cc_items).values()) == 1904

    def test_changed_label_count_raises(self) -> None:
        with pytest.raises(cc.ClimateCheckDataError, match="label count changed"):
            cc._check_label_counts(_good_frame())


class TestContractClusterCount:
    def test_176_clusters(self, cc_items) -> None:
        """176 distinct claim texts, which is the documented figure."""
        assert len({i["cluster_id"] for i in cc_items}) == 176

    def test_172_distinct_claim_ids(self, cc_items) -> None:
        """claim_id collides — four ids carry two claim texts each."""
        ids = {i["cluster_id"].split(".")[0] for i in cc_items}
        assert len(ids) == 172

    def test_exactly_four_collided_ids(self, cc_items) -> None:
        variants: dict[str, set[str]] = {}
        for item in cc_items:
            base, variant = item["cluster_id"].rsplit(".", 1)
            variants.setdefault(base, set()).add(variant)
        collided = {k: v for k, v in variants.items() if len(v) > 1}
        assert len(collided) == 4
        assert all(v == {"0", "1"} for v in collided.values())

    def test_cluster_id_never_spans_two_claim_texts(self, cc_items) -> None:
        texts: dict[str, set[str]] = {}
        for item in cc_items:
            texts.setdefault(item["cluster_id"], set()).add(item["candidate"])
        assert all(len(v) == 1 for v in texts.values())

    def test_claim_text_maps_to_exactly_one_cluster(self, cc_items) -> None:
        clusters: dict[str, set[str]] = {}
        for item in cc_items:
            clusters.setdefault(item["candidate"], set()).add(item["cluster_id"])
        assert all(len(v) == 1 for v in clusters.values())


class TestContractGoldBinary:
    def test_supported_is_zero_everything_else_is_one(self) -> None:
        assert derive_gold_binary("supported") == 0
        assert derive_gold_binary("contradicted") == 1
        assert derive_gold_binary("not_mentioned") == 1

    def test_derivation_holds_on_every_item(self, cc_items) -> None:
        for item in cc_items:
            expected = 0 if item["gold_3class"] == "supported" else 1
            assert item["gold_binary"] == expected, item["item_id"]

    def test_one_means_unsupported(self, cc_items) -> None:
        """1 = unsupported, 0 = grounded. No exceptions anywhere in the codebase."""
        n_pos = sum(i["gold_binary"] for i in cc_items)
        assert n_pos == 266 + 889 == 1155
        assert n_pos / len(cc_items) == pytest.approx(0.607, abs=0.001)

    def test_unknown_label_raises(self) -> None:
        with pytest.raises(ItemSchemaError):
            derive_gold_binary("Supports")
        with pytest.raises(ItemSchemaError):
            derive_gold_binary("nei")

    def test_gold_binary_cannot_be_overridden(self) -> None:
        item = {
            "item_id": "x", "benchmark": "climatecheck", "domain": "scientific",
            "task_type": "claim_verification", "cluster_id": "c", "evidence": None,
            "query": None, "candidate": None, "gold_3class": "supported",
            "gold_binary": 1,                      # wrong on purpose
            "gold_label_source": "s", "strata": {}, "evidence_chars": 0,
            "candidate_chars": 0, "sample_weight": 1.0,
        }
        with pytest.raises(ItemSchemaError, match="must be derived"):
            validate_item(item)


class TestContractItemSchema:
    def test_every_item_validates(self, cc_items) -> None:
        for item in cc_items:
            validate_item(item)

    def test_item_id_is_unique(self, cc_items) -> None:
        ids = [i["item_id"] for i in cc_items]
        assert len(set(ids)) == len(ids) == 1904

    def test_item_id_format(self, cc_items) -> None:
        for item in cc_items[:50]:
            parts = item["item_id"].split(":")
            assert parts[0] == "climatecheck"
            assert parts[1] == "test"
            assert parts[2].startswith("claim")
            assert parts[3].startswith("abs")

    def test_fixed_fields(self, cc_items) -> None:
        for item in cc_items:
            assert item["benchmark"] == "climatecheck"
            assert item["domain"] == "scientific"
            assert item["task_type"] == "claim_verification"
            assert item["sample_weight"] == 1.0

    def test_query_is_null_for_every_item(self, cc_items) -> None:
        """There is no question; the claim is the unit being judged."""
        assert all(i["query"] is None for i in cc_items)

    def test_char_counts_match_the_text(self, cc_items) -> None:
        for item in cc_items[:200]:
            assert item["evidence_chars"] == len(item["evidence"])
            assert item["candidate_chars"] == len(item["candidate"])
            assert item["evidence_chars"] > 0
            assert item["candidate_chars"] > 0

    def test_no_duplicate_claim_abstract_pairs(self) -> None:
        df = _good_frame()
        df.loc[1, "abstract_id"] = 1          # duplicate of row 0
        with pytest.raises(cc.ClimateCheckDataError, match="duplicate"):
            cc._check_no_duplicate_pairs(df)

    def test_live_data_has_no_duplicate_pairs(self, cc_items) -> None:
        pairs = [i["item_id"] for i in cc_items]
        assert len(set(pairs)) == len(pairs)

    def test_column_set_change_raises(self) -> None:
        df = _good_frame().drop(columns=["narrative"])
        with pytest.raises(cc.ClimateCheckDataError, match="column set changed"):
            cc._check_columns(df)

    def test_null_values_raise(self) -> None:
        df = _good_frame()
        df.loc[0, "claim"] = ""
        with pytest.raises(cc.ClimateCheckDataError, match="blank"):
            cc._check_no_missing_values(df)


class TestContractNoTextWhenStripped:
    def test_strip_text_removes_all_three_text_fields(self, cc_items) -> None:
        stripped = strip_text(cc_items[0])
        assert stripped["evidence"] is None
        assert stripped["candidate"] is None
        assert stripped["query"] is None

    def test_char_counts_survive_stripping(self, cc_items) -> None:
        item = cc_items[0]
        stripped = strip_text(item)
        assert stripped["evidence_chars"] == item["evidence_chars"] > 0
        assert stripped["candidate_chars"] == item["candidate_chars"] > 0

    def test_stripped_item_still_validates(self, cc_items) -> None:
        validate_item(strip_text(cc_items[0]))

    def test_loader_can_emit_stripped_directly(self) -> None:
        items = cc.load_climatecheck(with_text=False)
        assert len(items) == 1904
        assert all(i["evidence"] is None and i["candidate"] is None for i in items)
        assert all(i["evidence_chars"] > 0 for i in items)


class TestContractDataVersion:
    def test_data_version_is_constant_on_test(self, cc_items) -> None:
        """The 2026 edition extended train only; test is uniformly 2025."""
        assert {i["strata"]["data_version"] for i in cc_items} == {"2025"}
