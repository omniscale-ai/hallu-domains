"""The condition-GR recovery draw: the four filters, and the coverage rule.

Every item in this draw is one the raw Sonnet baseline got wrong, so the baseline
scores **0/10 on it by construction**. These tests pin the selection; nothing here says
anything about whether the graph arm recovers any of them.

The dataset-backed tests read the committed pilot item file and the committed baseline
predictions — no network, no API call — and are what stops the draw from drifting under
the two files it is derived from.
"""

from __future__ import annotations

import json
from collections import Counter
from pathlib import Path

import pytest

from analysis import graph_error_subset as mod
from src.score import LENGTH_BANDS, length_band

REPO = Path(__file__).resolve().parents[1]


def _item(item_id: str, benchmark: str, gold: str, chars: int,
          cluster: str | None = None) -> dict:
    return {
        "item_id": item_id, "benchmark": benchmark, "gold_3class": gold,
        "gold_binary": 0 if gold == "supported" else 1,
        "cluster_id": cluster or item_id, "evidence_chars": chars,
        "candidate_chars": 40,
    }


def _pred(item_id: str, gold: str, pred: str) -> dict:
    return {"item_id": item_id, "gold_3class": gold, "pred_3class": pred}


class TestTheBoundIsDerivedNotTyped:
    """The 5,000 comes off ``src.score.LENGTH_BANDS``, so re-banding the corpus moves
    it automatically rather than leaving a stale literal that still runs."""

    def test_the_ceiling_is_the_third_bands_upper_edge(self) -> None:
        assert mod.MAX_EVIDENCE_CHARS == LENGTH_BANDS[2][2]
        assert mod.SHORT_BANDS == tuple(name for name, _, _ in LENGTH_BANDS[:3])

    def test_every_char_count_under_the_ceiling_bands_into_SHORT_BANDS(self) -> None:
        for chars in (0, 1, 999, 1_000, 2_499, 2_500, 4_999):
            assert length_band(chars) in mod.SHORT_BANDS
        assert length_band(mod.MAX_EVIDENCE_CHARS) not in mod.SHORT_BANDS


class TestTheFilters:

    def test_only_items_the_baseline_got_WRONG_are_eligible(self) -> None:
        items = [_item("a", "climatecheck", "supported", 500),
                 _item("b", "climatecheck", "supported", 500)]
        baseline = [_pred("a", "supported", "supported"),      # right -> excluded
                    _pred("b", "supported", "not_mentioned")]  # wrong -> kept
        pool, wrong = mod.eligible(items, baseline)
        assert [i["item_id"] for i in pool] == ["b"]
        assert wrong == {"b": "not_mentioned"}

    def test_wrong_is_the_THREE_CLASS_comparison_not_the_binary_one(self) -> None:
        """A ``contradicted`` item predicted ``not_mentioned`` is wrong here. Both map
        to ``gold_binary`` 1, so a binary reading would call it correct and quietly
        change the item set."""
        items = [_item("a", "climatecheck", "contradicted", 500)]
        pool, _ = mod.eligible(items, [_pred("a", "contradicted", "not_mentioned")])
        assert [i["item_id"] for i in pool] == ["a"]

    def test_items_at_or_over_the_ceiling_are_excluded(self) -> None:
        items = [_item("short", "climatecheck", "supported", 4_999),
                 _item("edge", "climatecheck", "supported", mod.MAX_EVIDENCE_CHARS),
                 _item("long", "climatecheck", "supported", 30_000)]
        baseline = [_pred(i["item_id"], "supported", "not_mentioned") for i in items]
        pool, _ = mod.eligible(items, baseline)
        assert [i["item_id"] for i in pool] == ["short"]

    def test_a_prediction_for_an_item_outside_the_item_file_is_ignored(self) -> None:
        pool, _ = mod.eligible([], [_pred("ghost", "supported", "not_mentioned")])
        assert pool == []


class TestTheCoverageRule:
    """Five slots, three classes, three bands — 2/2/1 both ways wherever stock allows.
    That is the most spread five items can carry, and it is why this does not reuse
    ``refchecker_context_subset.apportion``, which would round most cells to zero."""

    @staticmethod
    def _full_pool() -> list[dict]:
        pool = []
        chars = {"<1K": 500, "1K-2.5K": 1_500, "2.5K-5K": 3_000}
        for benchmark in mod.BENCHMARKS:
            for gold in mod.CLASSES:
                for band, n in chars.items():
                    for k in range(4):
                        pool.append(_item(f"{benchmark}:{gold}:{band}:{k}", benchmark,
                                          gold, n, cluster=f"{benchmark}:{gold}:{band}"))
        return pool

    def test_it_covers_every_class_and_every_band_in_each_half(self) -> None:
        picked = mod.draw(self._full_pool(), 5)
        assert len(picked) == 10
        for benchmark in mod.BENCHMARKS:
            half = [i for i in picked if i["benchmark"] == benchmark]
            assert len(half) == 5
            assert set(Counter(i["gold_3class"] for i in half)) == set(mod.CLASSES)
            bands = Counter(length_band(i["evidence_chars"]) for i in half)
            assert set(bands) == set(mod.SHORT_BANDS)
            assert sorted(bands.values()) == [1, 2, 2]

    def test_it_is_deterministic_without_a_seed(self) -> None:
        pool = self._full_pool()
        assert mod.draw(pool, 5) == mod.draw(list(reversed(pool)), 5)

    def test_it_prefers_an_undrawn_cluster_WITHIN_a_cell(self) -> None:
        """A ClimateCheck claim carries up to 17 abstracts; without this a draw of ten
        could be a handful of claims.

        Cluster diversity is the within-cell tie-break and does not outrank class or
        band coverage — the next test pins that ordering, which is the one a reader is
        most likely to assume the other way round."""
        pool = [_item("cc:a", "climatecheck", "supported", 500, cluster="X"),
                _item("cc:b", "climatecheck", "supported", 500, cluster="X"),
                _item("cc:c", "climatecheck", "supported", 500, cluster="Y")]
        picked = mod.draw(pool, 2)
        assert {i["item_id"] for i in picked} == {"cc:a", "cc:c"}

    def test_class_coverage_OUTRANKS_cluster_diversity(self) -> None:
        """Deliberate: covering the three gold classes matters more at n=5 than
        avoiding a repeated cluster, and a reader could reasonably expect the reverse."""
        pool = [_item("cc:a", "climatecheck", "supported", 500, cluster="shared"),
                _item("cc:b", "climatecheck", "contradicted", 500, cluster="shared"),
                _item("cc:c", "climatecheck", "contradicted", 500, cluster="own")]
        picked = mod.draw(pool, 2)
        assert {i["gold_3class"] for i in picked} == {"supported", "contradicted"}
        assert len({i["cluster_id"] for i in picked}) == 1

    def test_a_short_pool_draws_what_exists_and_never_pads(self) -> None:
        """Never pad, never duplicate, never substitute — ``sample_pilot.py``'s rule."""
        pool = [_item("cc:1", "climatecheck", "supported", 500),
                _item("cc:2", "climatecheck", "supported", 500)]
        picked = mod.draw(pool, 5)
        assert len(picked) == 2
        assert len({i["item_id"] for i in picked}) == 2


@pytest.mark.dataset
class TestTheCommittedDrawItself:
    """The two pinning files on disk, checked against the two files they derive from."""

    ITEMS = REPO / "items" / "items_pilot.jsonl"
    BASELINE = (REPO / "results" / "predictions"
                / "predictions_20260815T180545Z_condA_effort_high.jsonl")
    TEN = REPO / "results" / "subsets" / "graph_recovery_sonnet_errors_10.jsonl"
    ONE = REPO / "results" / "subsets" / "graph_recovery_sonnet_errors_1.jsonl"

    @pytest.fixture(scope="class")
    def rows(self) -> list[dict]:
        if not self.TEN.exists():
            pytest.skip("the draw has not been written")
        return mod.read_jsonl(self.TEN)

    def test_the_committed_error_list_still_matches_the_baseline(self) -> None:
        """The 234-item file is a cross-check, not the source of truth. If it ever
        disagrees with the baseline, the draw must fail rather than differ quietly."""
        errors = REPO / "results" / "subsets" / "sonnet5_cc_effort_high_errors.jsonl"
        if not (errors.exists() and self.BASELINE.exists()):
            pytest.skip("baseline or error list absent")
        baseline = mod.read_jsonl(self.BASELINE)
        wrong = {r["item_id"] for r in baseline
                 if r["pred_3class"] != r["gold_3class"]}
        assert {r["item_id"] for r in mod.read_jsonl(errors)} == wrong
        assert len(wrong) == 234

    def test_it_holds_ten_items_five_per_benchmark_all_distinct(self, rows) -> None:
        assert len(rows) == 10
        assert len({r["item_id"] for r in rows}) == 10
        assert Counter(r["benchmark"] for r in rows) == {"climatecheck": 5,
                                                         "triviaplus": 5}
        assert len({r["cluster_id"] for r in rows}) == 10

    def test_every_row_is_short_and_was_wrong_in_the_baseline(self, rows) -> None:
        if not self.BASELINE.exists():
            pytest.skip("baseline absent")
        by_id = {r["item_id"]: r for r in mod.read_jsonl(self.BASELINE)}
        for row in rows:
            assert row["evidence_chars"] < mod.MAX_EVIDENCE_CHARS
            assert row["length_band"] in mod.SHORT_BANDS
            base = by_id[row["item_id"]]
            assert base["pred_3class"] != base["gold_3class"]
            assert row["baseline_pred_3class"] == base["pred_3class"]
            assert row["gold_3class"] == base["gold_3class"]

    def test_it_carries_no_source_text(self, rows) -> None:
        """Committable under either licence: ids, labels, counts and bands only."""
        allowed = {"item_id", "benchmark", "cluster_id", "gold_3class", "gold_binary",
                   "evidence_chars", "candidate_chars", "length_band",
                   "baseline_pred_3class", "baseline_run_id"}
        for row in rows:
            assert set(row) <= allowed, sorted(set(row) - allowed)
        # And no value is free text. Every string here is an id, a label or a band
        # name; a source snippet would be far longer than any of them.
        for row in rows:
            for key, value in row.items():
                if isinstance(value, str):
                    assert len(value) <= 64, f"{key} looks like free text: {value[:80]}"
                    assert " " not in value, f"{key} carries prose: {value[:80]}"

    def test_the_one_item_file_is_the_first_row_and_is_ClimateCheck(self, rows) -> None:
        """Checked, not assumed. The first graph is inspected by hand before the other
        nine are spent, and ClimateCheck is the MIT half."""
        if not self.ONE.exists():
            pytest.skip("the one-item file has not been written")
        one = mod.read_jsonl(self.ONE)
        assert len(one) == 1
        assert one[0] == rows[0]
        assert one[0]["benchmark"] == "climatecheck"

    def test_both_files_match_their_sha256_sidecars(self, rows) -> None:
        from src.artifacts import sha256_file, sidecar_path

        for path in (self.TEN, self.ONE):
            sidecar = sidecar_path(path)
            if not sidecar.exists():
                pytest.skip(f"{sidecar.name} absent")
            assert sha256_file(path) in sidecar.read_text(encoding="utf-8")

    def test_rerunning_the_draw_reproduces_the_committed_file(self, rows) -> None:
        """The whole point of a pinning file: it must be re-derivable."""
        if not (self.ITEMS.exists() and self.BASELINE.exists()):
            pytest.skip("inputs absent")
        pool, wrong = mod.eligible(mod.read_jsonl(self.ITEMS),
                                   mod.read_jsonl(self.BASELINE))
        assert [mod.row_of(i, wrong) for i in mod.draw(pool, 5)] == rows
