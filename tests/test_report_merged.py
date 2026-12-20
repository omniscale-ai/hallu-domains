"""One report per RUN, even when the run needed more than one item file.

The matched arms are two item files by construction — a combined file could be run
but neither arm could be reported out of it — yet they are one sweep and deserve one set
of tables. `report.py` therefore accepts several `(items, predictions)` sources and
merges them.

**The hazard the merge creates, and what these tests pin.** Every table used to group
by `benchmark`. On a merged arm report that is silently wrong: the scientific arm
contributes 153 CovidQA sentences whose `benchmark` is `triviaplus`, so a `triviaplus`
row would blend them into the general arm's 2,550 and the matched design would vanish
into an average — no error, a plausible table, the wrong number under the heading this
project reads as the domain result. So the grouping dimension switches to `arm` exactly
when the rows span more than one arm, and stays `benchmark` everywhere else.
"""
from __future__ import annotations

import json
from pathlib import Path

import pytest

from src.report import (
    GROUP_ARM,
    GROUP_BENCHMARK,
    ARM_ORDER,
    build_all_tables,
    grouped,
    grouping_dimension,
    table_t1,
)

REPO = Path(__file__).resolve().parents[1]


def _row(item_id: str, benchmark: str, gold: str, pred: str,
         arm: str | None = None, cluster: str | None = None) -> dict:
    strata: dict[str, str] = {}
    if arm is not None:
        strata["arm"] = arm
    return {
        "item_id": item_id, "benchmark": benchmark, "domain": "scientific",
        "gold_3class": gold, "pred_3class": pred, "parse_status": "tool_call",
        "cluster_id": cluster or item_id, "strata": strata,
        "evidence_chars": 1000, "candidate_chars": 100,
    }


# =====================================================================================
# 1. the dimension is chosen, never guessed
# =====================================================================================
class TestTheGroupingDimension:

    def test_no_arms_at_all_groups_by_benchmark(self) -> None:
        """The pilot, both contamination draws and the census carry no `strata.arm`."""
        rows = [_row("a", "climatecheck", "supported", "supported"),
                _row("b", "triviaplus", "supported", "supported")]
        assert grouping_dimension(rows) == GROUP_BENCHMARK

    def test_one_arm_groups_by_benchmark(self) -> None:
        """A single-arm report keeps its within-arm benchmark split and the single-arm delta guard."""
        rows = [_row("a", "climatecheck", "supported", "supported", arm="scientific"),
                _row("b", "triviaplus", "supported", "supported", arm="scientific")]
        assert grouping_dimension(rows) == GROUP_BENCHMARK

    def test_two_arms_group_by_arm(self) -> None:
        rows = [_row("a", "climatecheck", "supported", "supported", arm="scientific"),
                _row("b", "triviaplus", "supported", "supported", arm="general")]
        assert grouping_dimension(rows) == GROUP_ARM

    def test_arms_mixed_with_unarmed_rows_is_refused(self) -> None:
        """Falling back to `benchmark` here is the silent blend. Fail loudly instead."""
        rows = [_row("a", "climatecheck", "supported", "supported", arm="scientific"),
                _row("b", "triviaplus", "supported", "supported", arm="general"),
                _row("c", "triviaplus", "supported", "supported")]
        with pytest.raises(ValueError, match="carry no `strata.arm`"):
            grouping_dimension(rows)

    def test_covidqa_never_lands_in_the_general_group(self) -> None:
        """The whole point: a scientific CovidQA row is `triviaplus` by benchmark."""
        rows = [_row("cc", "climatecheck", "supported", "supported", arm="scientific"),
                _row("covid", "triviaplus", "supported", "supported", arm="scientific"),
                _row("gen", "triviaplus", "supported", "supported", arm="general")]
        dimension, groups = grouped(rows)
        assert dimension == GROUP_ARM
        assert [r["item_id"] for r in groups["scientific"]] == ["cc", "covid"]
        assert [r["item_id"] for r in groups["general"]] == ["gen"]


# =====================================================================================
# 2. the sign of the delta
# =====================================================================================
class TestArmOrderFixesTheSign:

    def test_scientific_comes_first(self) -> None:
        assert ARM_ORDER == ("scientific", "general")

    def test_the_delta_is_scientific_minus_general(self) -> None:
        """Alphabetically `general` sorts first, which would invert the sign under an
        identical heading. Pinned because the magnitude alone looks right either way."""
        rows = []
        for i in range(30):
            rows.append(_row(f"s{i}", "climatecheck", "supported",
                             "supported" if i % 2 else "contradicted", arm="scientific",
                             cluster=f"sc{i}"))
            rows.append(_row(f"g{i}", "triviaplus", "supported", "supported",
                             arm="general", cluster=f"gc{i}"))
        text = table_t1(rows, resamples=50, balanced=False)
        assert "Δ BA (scientific − general)" in text
        assert "Δ BA (general − scientific)" not in text

    def test_benchmark_groups_stay_alphabetical(self) -> None:
        rows = [_row("a", "triviaplus", "supported", "supported"),
                _row("b", "climatecheck", "supported", "supported")]
        _, groups = grouped(rows)
        assert list(groups) == ["climatecheck", "triviaplus"]


# =====================================================================================
# 3. what T1 says about itself
# =====================================================================================
class TestMergedT1:

    @staticmethod
    def _two_arm_rows() -> list[dict]:
        rows = []
        for i in range(20):
            rows.append(_row(f"s{i}", "climatecheck", "supported", "supported",
                             arm="scientific", cluster=f"sc{i}"))
            rows.append(_row(f"c{i}", "triviaplus", "contradicted", "contradicted",
                             arm="scientific", cluster=f"cc{i}"))
            rows.append(_row(f"g{i}", "triviaplus", "supported", "supported",
                             arm="general", cluster=f"gc{i}"))
        return rows

    def test_rows_are_labelled_arms(self) -> None:
        text = table_t1(self._two_arm_rows(), resamples=50, balanced=False)
        assert "Rows are arm x comparison scope" in text
        assert "| scientific / S3 |" in text
        assert "| general / S3 |" in text
        assert "/ S2 |" not in text, "S2 was removed"

    def test_it_says_why_it_is_not_grouping_by_benchmark(self) -> None:
        text = table_t1(self._two_arm_rows(), resamples=50, balanced=False)
        assert "not the two benchmarks" in text

    def test_the_within_arm_split_is_still_reported(self) -> None:
        """Grouping by arm hides the benchmark mix inside an arm, so T1 prints that split separately."""
        text = table_t1(self._two_arm_rows(), resamples=50, balanced=False)
        assert "Within-arm benchmark split" in text
        assert "| scientific | climatecheck |" in text
        assert "| scientific | triviaplus |" in text

    def test_a_single_arm_report_still_refuses_its_delta(self) -> None:
        """The single-arm delta guard is untouched by the merge machinery."""
        rows = [r for r in self._two_arm_rows() if r["strata"]["arm"] == "scientific"]
        text = table_t1(rows, resamples=50, balanced=False)
        assert "NOT EMITTED, and that is deliberate" in text
        # Note: the refusal block names the delta it declines to print, so asserting the
        # string is absent would pass for the wrong reason. Assert on the heading that
        # only an emitted delta carries.
        assert "## Headline delta (S3, balanced accuracy)" not in text
        assert "## Headline delta — THE DOMAIN DELTA" not in text


# =====================================================================================
# 4. build_all_tables merges, and refuses to double-count
# =====================================================================================
class TestBuildAllTablesSources:

    def test_a_repeated_item_id_across_sources_is_refused(self, tmp_path: Path) -> None:
        """Two sources sharing an item would weight it twice in every cell."""
        items = tmp_path / "items.jsonl"
        item = {
            "item_id": "x", "benchmark": "climatecheck", "domain": "scientific",
            "task_type": "claim_verification", "cluster_id": "c", "evidence": None,
            "query": None, "candidate": None, "gold_3class": "supported",
            "gold_binary": 0, "gold_label_source": "test", "strata": {},
            "evidence_chars": 10, "candidate_chars": 5, "sample_weight": 1.0,
        }
        items.write_text(json.dumps(item) + "\n", encoding="utf-8")
        preds = tmp_path / "predictions_20260101T000000Z_condA_direct.jsonl"
        preds.write_text(json.dumps({
            "item_id": "x", "pred_3class": "supported", "parse_status": "tool_call",
        }) + "\n", encoding="utf-8")

        with pytest.raises(ValueError, match="appears in two merged sources"):
            build_all_tables(sources=[(items, preds), (items, preds)],
                             tables_dir=tmp_path / "out", manifest_dir=tmp_path)

    def test_neither_form_of_source_is_optional(self, tmp_path: Path) -> None:
        with pytest.raises(TypeError, match="items_path"):
            build_all_tables(tables_dir=tmp_path / "out")


# =====================================================================================
# 5. against the merged report actually on disk
# =====================================================================================
# There are no on-disk merged-report tests: they would read a tables directory built
# from predictions this repository does not ship (it carries the pipeline and the
# constructed benchmarks, not results over them). The merge
# behaviour itself is covered by TestMergedT1 and TestTheGroupingDimension above,
# which build their fixtures in-process and need nothing on disk.
