"""TRIVIA+ loader tests.

``TestTrap*`` — one class per known TRIVIA+ loader trap.
``TestContract*`` — the item data contract's assertions, plus the restated integrity
check at the sentence unit.
"""

from __future__ import annotations

from collections import Counter

import pandas as pd
import pytest

from src.loaders import triviaplus as tp
from src.schema import validate_item

pytestmark = pytest.mark.dataset


# ---------------------------------------------------------------------------------
# Trap 1 — never read the four noisy label columns
# ---------------------------------------------------------------------------------
class TestTrapNoisyLabelColumns:
    def test_four_noisy_columns_are_named(self) -> None:
        assert len(tp._FORBIDDEN_COLUMNS) == 4
        assert set(tp._FORBIDDEN_COLUMNS) == {
            "response_level_label_binary_15pct_noise_dissenting_label",
            "response_level_label_binary_15pct_noise_dissenting_workers",
            "response_level_label_binary_15pct_noise_random_flipping",
            "response_level_label_binary_ws_llm_aaj",
        }

    def test_read_allowlist_excludes_every_noisy_column(self) -> None:
        assert not set(tp._READ_COLUMNS) & set(tp._FORBIDDEN_COLUMNS)

    def test_noisy_columns_exist_on_disk_but_are_not_read(self) -> None:
        """They are present in the file — nothing in the schema stops you."""
        import pyarrow.parquet as pq

        on_disk = set(pq.ParquetFile(tp.DEFAULT_PARQUET).schema_arrow.names)
        assert set(tp._FORBIDDEN_COLUMNS) <= on_disk, "noisy columns are in the file"

        df = tp._read_parquet(tp.DEFAULT_PARQUET)
        assert not set(df.columns) & set(tp._FORBIDDEN_COLUMNS)

    def test_noisy_columns_are_populated_on_test_rows_too(self) -> None:
        """The reason the allowlist exists: they are not null-on-test."""
        import pyarrow.parquet as pq

        table = pq.read_table(
            tp.DEFAULT_PARQUET,
            columns=["split", "response_level_label_binary_ws_llm_aaj"],
        )
        df = table.to_pandas()
        test_rows = df[df["split"] == "test"]
        assert test_rows["response_level_label_binary_ws_llm_aaj"].notna().all()

    def test_unrecognised_noisy_column_raises(self, monkeypatch) -> None:
        import pyarrow.parquet as pq

        class _FakeSchema:
            names = list(tp._READ_COLUMNS) + ["something_15pct_noise_new"]

        class _FakeFile:
            schema_arrow = _FakeSchema()

        monkeypatch.setattr(pq, "ParquetFile", lambda _p: _FakeFile())
        with pytest.raises(tp.TriviaPlusDataError, match="unrecognised noisy-looking"):
            tp._read_parquet(tp.DEFAULT_PARQUET)


# ---------------------------------------------------------------------------------
# Trap 2 — msmarco / ms_marco are the same corpus
# ---------------------------------------------------------------------------------
class TestTrapSourceNormalisation:
    def test_both_spellings_normalise_together(self) -> None:
        assert tp.normalize_source("msmarco") == tp.normalize_source("ms_marco") == "msmarco"

    def test_normalisation_is_case_and_separator_insensitive(self) -> None:
        for variant in ["MS_MARCO", "ms-marco", " ms marco ", "MsMarco"]:
            assert tp.normalize_source(variant) == "msmarco"

    def test_raw_counts_are_split_across_two_spellings(self, tp_items) -> None:
        raw = Counter(i["strata"]["src_raw"] for i in tp_items)
        assert raw["msmarco"] > 0 and raw["ms_marco"] > 0

    def test_normalised_msmarco_is_the_sum(self, tp_items) -> None:
        raw = Counter(i["strata"]["src_raw"] for i in tp_items)
        norm = Counter(i["strata"]["src"] for i in tp_items)
        assert norm["msmarco"] == raw["msmarco"] + raw["ms_marco"]

    def test_response_level_counts_match_the_protocol(self) -> None:
        assert tp.EXPECTED_NORMALIZED_SOURCE_COUNTS["msmarco"] == 521 + 242 == 763

    def test_changed_source_values_raise(self) -> None:
        df = pd.DataFrame({"source": ["drop"] * 10})
        with pytest.raises(tp.TriviaPlusDataError, match="`source` values changed"):
            tp._check_sources(df)


# ---------------------------------------------------------------------------------
# Trap 3 — the 3-class label uses -1 for not-mentioned
# ---------------------------------------------------------------------------------
class TestTrapMinusOneEncoding:
    def test_minus_one_is_present_in_the_raw_column(self) -> None:
        assert tp.EXPECTED_RESPONSE_LABEL_COUNTS[-1] == 139

    def test_minus_one_maps_to_not_mentioned_not_a_negative_class(self, tp_items) -> None:
        """-1 must be remapped: sklearn / torch / HF ClassLabel all reject it."""
        assert all(i["gold_3class"] in ("supported", "contradicted", "not_mentioned")
                   for i in tp_items)
        assert all(i["gold_binary"] in (0, 1) for i in tp_items)
        assert not any(i["gold_binary"] == -1 for i in tp_items)

    def test_strictest_label_reproduces_the_minus_one_encoding(self) -> None:
        assert tp.strictest_label(["not-mentioned"]) == -1
        assert tp.strictest_label(["contradicts"]) == 1
        assert tp.strictest_label(["supports"]) == 0
        assert tp.strictest_label(["supplementary"]) == 0

    def test_missing_minus_one_raises(self) -> None:
        df = pd.DataFrame({
            "response_level_label": [0] * 10,
            "response_level_label_binary": [0] * 10,
        })
        with pytest.raises(tp.TriviaPlusDataError):
            tp._check_response_labels(df)


# ---------------------------------------------------------------------------------
# Trap 4 — hyphenated column names break df.query()
# ---------------------------------------------------------------------------------
class TestTrapHyphenatedColumns:
    def test_hyphens_exist_on_disk(self) -> None:
        import pyarrow.parquet as pq

        on_disk = pq.ParquetFile(tp.DEFAULT_PARQUET).schema_arrow.names
        hyphenated = [c for c in on_disk if "-" in c]
        assert hyphenated == [
            "response-level-labels-bin",
            "response-level-word-labels",
            "sentence-level-word-labels",
        ]

    def test_renamed_on_load(self) -> None:
        df = tp._read_parquet(tp.DEFAULT_PARQUET)
        assert not any("-" in c for c in df.columns)
        assert "response_level_word_labels" in df.columns

    def test_renamed_frame_is_queryable(self) -> None:
        df = tp._read_parquet(tp.DEFAULT_PARQUET)
        assert len(df.query("split == 'test'")) == 645

    def test_normalize_columns_is_idempotent(self) -> None:
        df = pd.DataFrame({"a-b": [1], "c": [2]})
        once = tp._normalize_columns(df)
        assert list(tp._normalize_columns(once).columns) == ["a_b", "c"]


# ---------------------------------------------------------------------------------
# Trap 5 — value-string casing: `contradicts`, not `contradicted`
# ---------------------------------------------------------------------------------
class TestTrapLabelCasing:
    def test_live_literals_are_lowercase_hyphenated(self) -> None:
        assert set(tp.SENTENCE_LABEL_TO_GOLD3) == {
            "supports", "contradicts", "not-mentioned", "supplementary"
        }

    def test_documented_spelling_contradicted_is_absent(self) -> None:
        """The documentation writes `contradicted`. The data does not."""
        assert "contradicted" not in tp.SENTENCE_LABEL_TO_GOLD3
        assert "contradicts" in tp.SENTENCE_LABEL_TO_GOLD3

    def test_papers_casing_returns_nothing(self, tp_items) -> None:
        raw = {i["strata"]["sentence_label_raw"] for i in tp_items}
        for wrong in ["Supported", "Not Mentioned", "contradicted", "Contradicted"]:
            assert wrong not in raw

    def test_contradicts_maps_to_normalised_contradicted(self) -> None:
        assert tp.SENTENCE_LABEL_TO_GOLD3["contradicts"] == "contradicted"

    def test_changed_literals_raise(self) -> None:
        df = pd.DataFrame({"sentence_level_majority_vote": [["contradicted"]]})
        with pytest.raises(tp.TriviaPlusDataError, match="sentence label literals changed"):
            tp._check_sentence_labels(df)


# ---------------------------------------------------------------------------------
# Trap 6 — sentence labels are near-vacuous; and the D7 build-blocking question
# ---------------------------------------------------------------------------------
class TestTrapSentenceStructure:
    def test_zero_list_length_mismatches(self) -> None:
        """This was called build-blocking. It is settled: the vote column is full."""
        df = tp._read_parquet(tp.DEFAULT_PARQUET)
        n_sent = df["answer_sentence_list"].map(len)
        n_vote = df["sentence_level_majority_vote"].map(len)
        assert int((n_sent != n_vote).sum()) == 0
        assert int(n_sent.sum()) == int(n_vote.sum()) == 3558

    def test_at_least_896_percent_are_single_sentence(self, tp_items) -> None:
        """The profile's arithmetic bound; live value is 92.18%."""
        by_response = Counter(i["cluster_id"] for i in tp_items)
        single = sum(1 for n in by_response.values() if n == 1)
        assert single / len(by_response) >= 0.896
        assert single == 2972

    def test_mismatched_lists_raise(self) -> None:
        df = pd.DataFrame({
            "answer_sentence_list": [["a", "b"]],
            "sentence_level_majority_vote": [["supports"]],
        })
        with pytest.raises(tp.TriviaPlusDataError, match="build-blocking"):
            tp._check_sentence_lists(df)

    def test_supplementary_exists_only_at_sentence_level(self, tp_items) -> None:
        supp = [i for i in tp_items if i["strata"]["is_supplementary"]]
        assert len(supp) == 29
        assert all(i["gold_3class"] == "supported" for i in supp), \
            "folds into faithful under the strictest-label rule"
        assert all(i["gold_binary"] == 0 for i in supp)

    def test_supplementary_can_be_dropped(self) -> None:
        items = tp.load_triviaplus(with_text=False, drop_supplementary=True)
        assert len(items) == 3558 - 29
        assert not any(i["strata"]["is_supplementary"] for i in items)


# ---------------------------------------------------------------------------------
# Trap 7 — context length is not a constraint; assert, expect zero
# ---------------------------------------------------------------------------------
class TestTrapContextLength:
    def test_excluded_context_guard_fires_zero_times(self, tp_items) -> None:
        assert max(i["evidence_chars"] for i in tp_items) == 95213
        assert not any(i["evidence_chars"] > tp._MAX_CONTEXT_CHARS for i in tp_items)

    def test_guard_would_fire_if_it_needed_to(self) -> None:
        df = pd.DataFrame({
            "article": ["x" * (tp._MAX_CONTEXT_CHARS + 1)],
            "response_id": [0],
        })
        with pytest.raises(tp.TriviaPlusDataError, match="Do not"):
            tp._check_context_length(df)

    def test_len_bands_match_the_protocol(self) -> None:
        assert tp._len_band(999) == "short_lt1k"
        assert tp._len_band(1000) == "medium_1k_5k"
        assert tp._len_band(4999) == "medium_1k_5k"
        assert tp._len_band(5000) == "long_gt5k"

    def test_every_item_has_a_band(self, tp_items) -> None:
        bands = Counter(i["strata"]["len_band"] for i in tp_items)
        assert set(bands) == {"short_lt1k", "medium_1k_5k", "long_gt5k"}


# ---------------------------------------------------------------------------------
# Trap 8 — CovidQA is spelled `covid`
# ---------------------------------------------------------------------------------
class TestTrapCovidQaSpelling:
    def test_source_string_is_covid_not_covidqa(self, tp_items) -> None:
        srcs = {i["strata"]["src"] for i in tp_items}
        assert "covid" in srcs
        assert "covidqa" not in srcs

    def test_covid_responses_number_139(self, tp_items) -> None:
        covid = [i for i in tp_items if i["strata"]["src"] == "covid"]
        assert len({i["cluster_id"] for i in covid}) == 139
        assert len(covid) == 154, "139 responses explode to 154 sentences"

    def test_covid_is_the_only_biomedical_domain(self, tp_items) -> None:
        for item in tp_items:
            expected = "biomedical" if item["strata"]["src"] == "covid" else "general"
            assert item["domain"] == expected

    def test_exclusion_removes_exactly_the_covid_slice(self) -> None:
        items = tp.load_triviaplus(with_text=False, exclude_covidqa=True)
        assert len(items) == 3558 - 154
        assert not any(i["strata"]["src"] == "covid" for i in items)
        assert not any(i["domain"] == "biomedical" for i in items)


# ---------------------------------------------------------------------------------
# Data contracts
# ---------------------------------------------------------------------------------
class TestContractCensus:
    def test_3224_responses_3558_sentences(self, tp_items) -> None:
        assert len(tp_items) == 3558
        assert len({i["cluster_id"] for i in tp_items}) == 3224

    def test_split_sizes(self, tp_items) -> None:
        by_response = {i["cluster_id"]: i["strata"]["split"] for i in tp_items}
        assert Counter(by_response.values()) == {"train": 2263, "test": 645, "valid": 316}

    def test_generators(self, tp_items) -> None:
        by_response = {i["cluster_id"]: i["strata"]["generator"] for i in tp_items}
        assert Counter(by_response.values()) == tp.EXPECTED_GENERATORS

    def test_sentence_label_counts(self, tp_items) -> None:
        counts = Counter(i["strata"]["sentence_label_raw"] for i in tp_items)
        assert dict(counts) == tp.EXPECTED_SENTENCE_LABEL_COUNTS

    def test_wrong_row_count_raises(self) -> None:
        with pytest.raises(tp.TriviaPlusDataError, match="row count changed"):
            tp._check_frame(pd.DataFrame({"a": [1]}))


class TestContractGoldBinaryDerivation:
    def test_supported_is_zero_everything_else_is_one(self, tp_items) -> None:
        for item in tp_items:
            expected = 0 if item["gold_3class"] == "supported" else 1
            assert item["gold_binary"] == expected, item["item_id"]

    def test_class_counts(self, tp_items) -> None:
        counts = Counter(i["gold_3class"] for i in tp_items)
        # supplementary folds into supported: 2362 + 29
        assert counts["supported"] == 2362 + 29 == 2391
        assert counts["contradicted"] == 1016
        assert counts["not_mentioned"] == 151


class TestContractStrictestAggregation:
    """The restated integrity check, at the sentence unit."""

    def test_binary_agreement_is_exact(self) -> None:
        df = tp._read_parquet(tp.DEFAULT_PARQUET)
        derived = df["sentence_level_majority_vote"].map(tp.strictest_label)
        derived_binary = derived.map(lambda v: 0 if v == 0 else 1)
        assert int((derived_binary != df["response_level_label_binary"]).sum()) == 0
        assert (derived_binary == df["response_level_label_binary"]).all()

    def test_exactly_ten_three_class_disagreements(self) -> None:
        df = tp._read_parquet(tp.DEFAULT_PARQUET)
        derived = df["sentence_level_majority_vote"].map(tp.strictest_label)
        bad = set(df.loc[derived != df["response_level_label"], "response_id"])
        assert bad == set(tp.KNOWN_3CLASS_DISAGREEMENTS)
        assert len(bad) == 10

    def test_disagreements_are_symmetric_and_binary_neutral(self) -> None:
        df = tp._read_parquet(tp.DEFAULT_PARQUET)
        derived = df["sentence_level_majority_vote"].map(tp.strictest_label)
        bad = df[derived != df["response_level_label"]]
        pattern = Counter(zip(derived[bad.index], bad["response_level_label"]))
        assert pattern == {(-1, 1): 5, (1, -1): 5}
        assert (bad["response_level_label_binary"] == 1).all()

    def test_binary_mismatch_raises_with_no_tolerance(self) -> None:
        df = pd.DataFrame({
            "sentence_level_majority_vote": [["supports"]],
            "response_level_label": [0],
            "response_level_label_binary": [1],       # wrong on purpose
            "response_id": [0],
        })
        with pytest.raises(tp.TriviaPlusDataError, match="expected 0 \\(exact\\)"):
            tp._check_strictest_aggregation(df)

    def test_changed_disagreement_set_raises(self) -> None:
        df = pd.DataFrame({
            "sentence_level_majority_vote": [["not-mentioned"]],
            "response_level_label": [1],
            "response_level_label_binary": [1],
            "response_id": [99999],                   # not a known disagreement
        })
        with pytest.raises(tp.TriviaPlusDataError, match="disagreements changed"):
            tp._check_strictest_aggregation(df)


class TestContractClusterId:
    def test_cluster_is_the_response_not_the_sentence(self, tp_items) -> None:
        """One response becomes one item per sentence, so a row is no longer its own cluster."""
        sizes = Counter(i["cluster_id"] for i in tp_items)
        assert max(sizes.values()) == 6
        assert sum(1 for n in sizes.values() if n > 1) == 252

    def test_sentences_of_one_response_share_a_cluster(self, tp_items) -> None:
        by_cluster: dict[str, set[str]] = {}
        for item in tp_items:
            by_cluster.setdefault(item["cluster_id"], set()).add(item["item_id"])
        multi = {k: v for k, v in by_cluster.items() if len(v) > 1}
        assert multi, "multi-sentence responses must exist"

    def test_cluster_members_share_evidence_and_query(self, tp_items) -> None:
        by_cluster: dict[str, list] = {}
        for item in tp_items:
            by_cluster.setdefault(item["cluster_id"], []).append(item)
        for members in list(by_cluster.values())[:400]:
            assert len({m["evidence"] for m in members}) == 1
            assert len({m["query"] for m in members}) == 1


class TestContractItemSchema:
    def test_every_item_validates(self, tp_items) -> None:
        for item in tp_items:
            validate_item(item)

    def test_item_id_unique(self, tp_items) -> None:
        ids = [i["item_id"] for i in tp_items]
        assert len(set(ids)) == len(ids) == 3558

    def test_fixed_fields(self, tp_items) -> None:
        for item in tp_items:
            assert item["benchmark"] == "triviaplus"
            assert item["task_type"] == "rag_qa_faithfulness"
            assert item["sample_weight"] == 1.0

    def test_query_is_present_unlike_climatecheck(self, tp_items) -> None:
        assert all(i["query"] for i in tp_items)

    def test_char_counts_match(self, tp_items) -> None:
        for item in tp_items[:300]:
            assert item["evidence_chars"] == len(item["evidence"])
            assert item["candidate_chars"] == len(item["candidate"])

    def test_strata_carries_protocol_5_3_fields(self, tp_items) -> None:
        for item in tp_items[:20]:
            assert {"src", "generator", "len_band"} <= set(item["strata"])


class TestContractNoTextWhenStripped:
    def test_stripped_load_carries_no_source_text(self) -> None:
        """TRIVIA+ is CC BY-NC-ND — this is the only committable form."""
        items = tp.load_triviaplus(with_text=False)
        assert len(items) == 3558
        assert all(i["evidence"] is None for i in items)
        assert all(i["query"] is None for i in items)
        assert all(i["candidate"] is None for i in items)
        assert all(i["evidence_chars"] > 0 for i in items)
        assert all(i["candidate_chars"] > 0 for i in items)


class TestContractPilotPool:
    """Feasibility of the balanced pilot's 100-per-class target."""

    def test_not_mentioned_pool_after_covid_exclusion(self) -> None:
        items = tp.load_triviaplus(
            with_text=False, exclude_covidqa=True, drop_supplementary=True
        )
        counts = Counter(i["gold_3class"] for i in items)
        assert counts["not_mentioned"] == 150
        assert counts["contradicted"] == 996
        assert counts["supported"] == 2230

    def test_100_not_mentioned_is_two_thirds_of_the_population(self) -> None:
        assert 100 / 150 == pytest.approx(0.667, abs=0.001)

    def test_pooling_all_splits_is_required(self) -> None:
        """Test alone offers 29 not-mentioned sentences against a target of 100."""
        test_only = tp.load_triviaplus(
            with_text=False, splits=("test",), exclude_covidqa=True,
            drop_supplementary=True,
        )
        counts = Counter(i["gold_3class"] for i in test_only)
        assert counts["not_mentioned"] == 29
        assert counts["not_mentioned"] < 100
