"""T10 — length bands.

The band is the standing check on the **primary confound** of the whole study, so the
two things most worth pinning are the ones that fail silently: an off-by-one on a band
edge produces plausible wrong numbers, and a suppressed empty band reads as coverage
that does not exist. Both are tested explicitly here.

Synthetic rows throughout, except one check against the frozen `items_pilot.jsonl` —
no network, no dataset load.
"""

from __future__ import annotations

import re
from collections import Counter
from pathlib import Path

import pytest

from src import report, score
from src.artifacts import read_items
from src.parse import PARSE_FAILURE
from src.report import table_t10
from src.score import LENGTH_BANDS, LENGTH_BAND_NAMES, LENGTH_BAND_TO_T7, length_band

REPO_ROOT = Path(__file__).resolve().parents[1]
ITEMS_PILOT = REPO_ROOT / "items" / "items_pilot.jsonl"


def _row(
    *,
    gold: str,
    pred: str | None,
    chars: int,
    benchmark: str = "triviaplus",
    cluster: str = "c0",
    src: str | None = None,
) -> dict:
    """One joined prediction row, as `join_predictions` emits it."""
    strata = {} if src is None else {"src": src}
    return {
        "item_id": f"{benchmark}:{cluster}:{chars}:{gold}:{pred}",
        "benchmark": benchmark,
        "cluster_id": f"{benchmark}:{cluster}",
        "gold_3class": gold,
        "pred_3class": pred,
        "evidence_chars": chars,
        "strata": strata,
    }


def _rows_in_band(chars: int, spec: dict[tuple[str, str | None], int], **kwargs) -> list[dict]:
    return [
        _row(gold=g, pred=p, chars=chars, cluster=f"c{i}{j}", **kwargs)
        for i, ((g, p), n) in enumerate(spec.items())
        for j in range(n)
    ]


# =================================================================================
# band assignment — every boundary value, explicitly
# =================================================================================
class TestBandAssignment:
    @pytest.mark.parametrize(
        "chars,expected",
        [
            (0, "<1K"), (1, "<1K"), (999, "<1K"),
            (1_000, "1K-2.5K"), (1_001, "1K-2.5K"), (2_499, "1K-2.5K"),
            (2_500, "2.5K-5K"), (2_501, "2.5K-5K"), (4_999, "2.5K-5K"),
            (5_000, "5K-20K"), (5_001, "5K-20K"), (19_999, "5K-20K"),
            (20_000, ">=20K"), (20_001, ">=20K"), (93_392, ">=20K"),
        ],
    )
    def test_every_boundary_value(self, chars: int, expected: str) -> None:
        """Half-open, low-inclusive. Off-by-one here is a silent wrong number."""
        assert length_band(chars) == expected

    def test_the_boundary_belongs_to_the_upper_band(self) -> None:
        for _, lo, hi in LENGTH_BANDS:
            assert length_band(lo) == next(
                n for n, l, h in LENGTH_BANDS if l == lo
            ), "lo is inclusive"
            if hi is not None:
                assert length_band(hi - 1) != length_band(hi), "hi is exclusive"

    def test_bands_are_contiguous_and_cover_everything(self) -> None:
        edges = [(lo, hi) for _, lo, hi in LENGTH_BANDS]
        assert edges[0][0] == 0 and edges[-1][1] is None
        for (_, hi), (lo_next, _) in zip(edges, edges[1:]):
            assert hi == lo_next, "no gap and no overlap between bands"

    def test_negative_length_is_an_error_not_a_band(self) -> None:
        with pytest.raises(ValueError, match="non-negative"):
            length_band(-1)

    def test_is_a_pure_function_of_evidence_chars(self) -> None:
        """No branching on benchmark, source or dataset — CovidQA needs no code change."""
        import inspect

        params = list(inspect.signature(length_band).parameters)
        assert params == ["evidence_chars"]

        lines, in_doc = [], False
        for line in inspect.getsource(length_band).splitlines():
            if line.strip().startswith('"""'):
                in_doc = not in_doc or not line.strip().endswith('"""')
                continue
            if not in_doc:
                lines.append(line)
        body = "\n".join(lines)
        assert "for name, lo, hi in LENGTH_BANDS" in body, "docstring stripping broke"
        for forbidden in ("benchmark", "covid", "triviaplus", "climatecheck", "strata"):
            assert forbidden not in body

    def test_boundaries_are_constants_not_quantiles(self) -> None:
        """A quantile band would move when the population moves; these must not."""
        assert [lo for _, lo, _ in LENGTH_BANDS] == [0, 1_000, 2_500, 5_000, 20_000]
        assert LENGTH_BAND_NAMES == ("<1K", "1K-2.5K", "2.5K-5K", "5K-20K", ">=20K")


# =================================================================================
# the nesting property — T7 must stay recoverable by collapsing
# =================================================================================
class TestT7Nesting:
    def test_collapse_map_is_exactly_t7s_three_bands(self) -> None:
        assert set(LENGTH_BAND_TO_T7) == set(LENGTH_BAND_NAMES)
        assert set(LENGTH_BAND_TO_T7.values()) == {
            "short_lt1k", "medium_1k_5k", "long_gt5k"
        }
        assert LENGTH_BAND_TO_T7["1K-2.5K"] == LENGTH_BAND_TO_T7["2.5K-5K"]
        assert LENGTH_BAND_TO_T7["5K-20K"] == LENGTH_BAND_TO_T7[">=20K"]

    @pytest.mark.parametrize(
        "chars,t7",
        [(0, "short_lt1k"), (999, "short_lt1k"),
         (1_000, "medium_1k_5k"), (4_999, "medium_1k_5k"),
         (5_000, "long_gt5k"), (10 ** 6, "long_gt5k")],
    )
    def test_collapse_agrees_with_t7s_own_cut_points(self, chars: int, t7: str) -> None:
        """T7 is <1K / 1K-5K / >5K. The collapse must reproduce it at every edge."""
        assert LENGTH_BAND_TO_T7[length_band(chars)] == t7

    @pytest.mark.skipif(not ITEMS_PILOT.exists(), reason="items_pilot.jsonl not built")
    def test_collapse_reproduces_len_band_on_the_frozen_item_file(self) -> None:
        """The load-time `strata.len_band`, item for item — 80/120/100 both ways."""
        items = [i for i in read_items(ITEMS_PILOT) if i["benchmark"] == "triviaplus"]
        collapsed = Counter(LENGTH_BAND_TO_T7[length_band(i["evidence_chars"])]
                            for i in items)
        loaded = Counter(i["strata"]["len_band"] for i in items)
        assert collapsed == loaded
        assert dict(loaded) == {"short_lt1k": 80, "medium_1k_5k": 120, "long_gt5k": 100}
        for item in items:
            assert (LENGTH_BAND_TO_T7[length_band(item["evidence_chars"])]
                    == item["strata"]["len_band"])

    @pytest.mark.skipif(not ITEMS_PILOT.exists(), reason="items_pilot.jsonl not built")
    def test_frozen_pilot_band_distribution(self) -> None:
        """Pinned so a regenerated item file cannot change the bands unnoticed."""
        items = read_items(ITEMS_PILOT)
        assert all(isinstance(i["evidence_chars"], int) for i in items)
        counts = Counter((i["benchmark"], length_band(i["evidence_chars"]))
                         for i in items)
        cc = [counts[("climatecheck", b)] for b in LENGTH_BAND_NAMES]
        tp = [counts[("triviaplus", b)] for b in LENGTH_BAND_NAMES]
        assert cc == [37, 227, 25, 8, 3]
        assert tp == [80, 69, 51, 49, 51]

    @pytest.mark.skipif(not ITEMS_PILOT.exists(), reason="items_pilot.jsonl not built")
    def test_the_two_benchmarks_barely_overlap(self) -> None:
        """The finding: banded cross-benchmark comparison is not supportable."""
        items = read_items(ITEMS_PILOT)
        counts = Counter((i["benchmark"], length_band(i["evidence_chars"]))
                         for i in items)
        assert counts[("climatecheck", "1K-2.5K")] / 300 > 0.75
        assert counts[("triviaplus", ">=20K")] == 51
        assert counts[("climatecheck", ">=20K")] == 3


# =================================================================================
# section 1 rendering — the thin/empty path is the important one
# =================================================================================
def _first_table_after(text: str, marker: str) -> list[list[str]]:
    """The body rows of the first markdown table following ``marker``, as split cells."""
    after = text.split(marker, 1)[1]
    block = next(b for b in after.split("\n\n") if b.startswith("|"))
    return [[c.strip() for c in line.strip().strip("|").split("|")]
            for line in block.splitlines()[2:]]


def _section1_rows(text: str, benchmark: str) -> list[list[str]]:
    """The five band rows of one Section-1 table, as split cells."""
    return _first_table_after(text, f"**{benchmark}**")


class TestSection1:
    def _rows(self) -> list[dict]:
        return (
            _rows_in_band(500, {("supported", "supported"): 2,
                                ("contradicted", "supported"): 1})
            + _rows_in_band(30_000, {("not_mentioned", "not_mentioned"): 1})
        )

    def test_all_five_bands_are_always_emitted_in_order(self) -> None:
        text = table_t10(self._rows(), balanced=False)
        rows = _section1_rows(text, "triviaplus")
        assert [r[0] for r in rows] == [f"`{b}`" for b in LENGTH_BAND_NAMES]

    def test_empty_bands_are_explicit_zero_rows_not_omissions(self) -> None:
        rows = _section1_rows(table_t10(self._rows(), balanced=False), "triviaplus")
        empty = [r for r in rows if r[0] in ("`1K-2.5K`", "`2.5K-5K`", "`5K-20K`")]
        assert len(empty) == 3
        for row in empty:
            assert row[1] == "0"
            # three class recalls, then macro-F1 — all undefined with no items
            assert row[2:6] == ["—", "—", "—", "—"]
            assert "empty" in row[-1]

    def test_fraction_is_always_printed_beside_the_percentage(self) -> None:
        """`0/1 — 0.0%` and `0/50 — 0.0%` are very different claims."""
        text = table_t10(self._rows(), balanced=False)
        cells = [c for row in _section1_rows(text, "triviaplus") for c in row[2:5]]
        populated = [c for c in cells if c != "—"]
        assert populated
        for cell in populated:
            assert re.fullmatch(r"\d+/\d+ — \d+\.\d%", cell), cell

    def test_class_column_is_native_three_class_recall(self) -> None:
        rows = _section1_rows(table_t10(self._rows(), balanced=False), "triviaplus")
        first = rows[0]
        assert first[1] == "3"
        assert first[2] == "2/2 — 100.0%"      # gold supported, both correct
        assert first[3] == "0/1 — 0.0%"        # gold contradicted, called supported
        assert first[4] == "—"                 # no gold not_mentioned in this band

    def test_absent_gold_class_is_a_dash_not_a_zero(self) -> None:
        rows = _section1_rows(table_t10(self._rows(), balanced=False), "triviaplus")
        assert rows[4][2] == "—" and rows[4][4] == "1/1 — 100.0%"

    def test_thin_flag_and_its_threshold(self) -> None:
        thin = _rows_in_band(500, {("supported", "supported"): 29})
        fat = _rows_in_band(500, {("supported", "supported"): 30})
        assert "thin" in _section1_rows(table_t10(thin, balanced=False),
                                        "triviaplus")[0][-1]
        assert "thin" not in _section1_rows(table_t10(fat, balanced=False),
                                            "triviaplus")[0][-1]
        assert f"fewer than {report._T10_THIN_CLAIMS} claims" in table_t10(
            thin, balanced=False)

    def test_averaging_the_class_percentages_gives_balanced_accuracy(self) -> None:
        """The claim the table makes underneath itself must actually be true."""
        rows = _rows_in_band(500, {
            ("supported", "supported"): 5, ("supported", "contradicted"): 1,
            ("contradicted", "contradicted"): 1, ("contradicted", "not_mentioned"): 3,
            ("not_mentioned", "not_mentioned"): 4, ("not_mentioned", "supported"): 2,
        })
        printed = _section1_rows(table_t10(rows, balanced=False), "triviaplus")[0]
        percentages = [float(c.split("—")[1].strip().rstrip("%")) / 100
                       for c in printed[2:5] if c != "—"]
        cell = score.score_cell(rows, scope="S3", with_ci=False)
        assert sum(percentages) / len(percentages) == pytest.approx(
            cell.balanced_accuracy, abs=0.001
        )

    def test_one_table_per_benchmark(self) -> None:
        rows = (_rows_in_band(500, {("supported", "supported"): 1},
                              benchmark="climatecheck")
                + _rows_in_band(500, {("supported", "supported"): 1}))
        text = table_t10(rows, balanced=False)
        assert "**climatecheck**" in text and "**triviaplus**" in text

    def test_banners_and_balanced_warning(self) -> None:
        rows = self._rows()
        assert report._BALANCED_WARNING in table_t10(rows, balanced=True)
        assert report._BALANCED_WARNING not in table_t10(rows, balanced=False)
        assert "**Preliminary.**" not in table_t10(rows, balanced=False)

    def test_no_bootstrap_is_run(self) -> None:
        """T10 needs no resampling; CIs and design effect live in T1."""
        def _explode(*args, **kwargs):  # noqa: ANN002, ANN003
            raise AssertionError("T10 must not bootstrap")

        original = score.bootstrap_metric
        score.bootstrap_metric = _explode
        try:
            text = table_t10(self._rows(), balanced=False)
        finally:
            score.bootstrap_metric = original
        assert "95% CI" not in text and "deff" not in text


# =================================================================================
# parse failures
# =================================================================================
class TestParseFailures:
    def test_no_column_when_every_band_is_clean(self) -> None:
        rows = _rows_in_band(500, {("supported", "supported"): 10})
        text = table_t10(rows, balanced=False)
        assert "parse-fail" not in text
        assert "Parse failures: 0 across all bands." in text

    def test_column_appears_when_any_band_has_a_failure(self) -> None:
        rows = (_rows_in_band(500, {("supported", "supported"): 99})
                + _rows_in_band(500, {("supported", PARSE_FAILURE): 1}))
        text = table_t10(rows, balanced=False)
        assert "parse-fail" in text
        assert "Parse failures: 0 across all bands." not in text
        assert _section1_rows(text, "triviaplus")[0][-2] == "1.0%"

    def test_failures_leave_the_numerator_and_denominator_alone(self) -> None:
        rows = (_rows_in_band(500, {("supported", "supported"): 8})
                + _rows_in_band(500, {("supported", PARSE_FAILURE): 2}))
        row = _section1_rows(table_t10(rows, balanced=False), "triviaplus")[0]
        assert row[1] == "10", "the claims column counts every item in the band"
        assert row[2] == "8/8 — 100.0%", "the excluded failures are out of both"

    def test_void_strictly_above_the_threshold_and_not_at_it(self) -> None:
        at = (_rows_in_band(500, {("supported", "supported"): 95})
              + _rows_in_band(500, {("supported", PARSE_FAILURE): 5}))
        over = (_rows_in_band(500, {("supported", "supported"): 94})
                + _rows_in_band(500, {("supported", PARSE_FAILURE): 6}))
        assert score.PARSE_FAILURE_VOID_THRESHOLD == 0.05
        assert "VOID" not in _section1_rows(table_t10(at, balanced=False),
                                            "triviaplus")[0][-1]
        assert "VOID" in _section1_rows(table_t10(over, balanced=False),
                                        "triviaplus")[0][-1]
        assert "VOID" in table_t10(over, balanced=False)

    def test_a_band_of_nothing_but_failures_renders_rather_than_crashing(self) -> None:
        rows = _rows_in_band(500, {("supported", PARSE_FAILURE): 3})
        row = _section1_rows(table_t10(rows, balanced=False), "triviaplus")[0]
        assert row[1] == "3" and row[2:5] == ["—", "—", "—"]


# =================================================================================
# CovidQA forward-compatibility — covered before the data exists
# =================================================================================
class TestCovidQA:
    def _mixed(self) -> list[dict]:
        return (
            _rows_in_band(25_000, {("contradicted", "supported"): 2}, src="covid")
            + _rows_in_band(1_100, {("supported", "supported"): 2}, src="drop")
        )

    def test_covidqa_gets_its_own_table_when_present(self) -> None:
        text = table_t10(self._mixed(), balanced=False)
        assert "**covidqa (subset of triviaplus)**" in text
        rows = _section1_rows(text, "covidqa (subset of triviaplus)")
        assert [r[1] for r in rows] == ["0", "0", "0", "0", "2"]
        assert rows[4][3] == "0/2 — 0.0%"

    def test_no_empty_scaffolding_when_covidqa_is_absent(self) -> None:
        rows = _rows_in_band(1_100, {("supported", "supported"): 2}, src="drop")
        assert "covidqa" not in table_t10(rows, balanced=False)

    def test_the_triviaplus_table_still_covers_the_whole_benchmark(self) -> None:
        """A benchmark table that quietly shed rows between pilot and census would
        be worse than an overlap that is stated."""
        rows = _section1_rows(table_t10(self._mixed(), balanced=False), "triviaplus")
        assert [r[1] for r in rows] == ["0", "2", "0", "0", "2"]

    def test_covidqa_bands_by_the_same_rule_as_everything_else(self) -> None:
        covid = _row(gold="supported", pred="supported", chars=25_132, src="covid")
        drop = _row(gold="supported", pred="supported", chars=25_132, src="drop")
        assert length_band(covid["evidence_chars"]) == length_band(drop["evidence_chars"])


# =================================================================================
# section 2 — where the misses went
# =================================================================================
def _section2_rows(text: str, heading: str) -> list[list[str]]:
    return _first_table_after(text, heading)


class TestSection2:
    def _rows(self) -> list[dict]:
        return (
            # ClimateCheck retreats to not_mentioned
            _rows_in_band(1_500, {("contradicted", "not_mentioned"): 3,
                                  ("contradicted", "contradicted"): 1},
                          benchmark="climatecheck")
            # TRIVIA+ affirms as supported
            + _rows_in_band(1_500, {("contradicted", "supported"): 4,
                                    ("contradicted", "contradicted"): 1})
            + _rows_in_band(1_500, {("not_mentioned", "supported"): 1,
                                    ("not_mentioned", "not_mentioned"): 1})
        )

    def test_contradicted_misses_split_by_direction(self) -> None:
        text = table_t10(self._rows(), balanced=False)
        rows = _section2_rows(text, "## Section 2 — where the misses went")
        cc = next(r for r in rows if r[0] == "climatecheck" and r[1] == "`1K-2.5K`")
        tp = next(r for r in rows if r[0] == "triviaplus" and r[1] == "`1K-2.5K`")
        assert cc[2:] == ["4", "3/4 — 75.0%", "0/4 — 0.0%", "3/4 — 75.0%"]
        assert tp[2:] == ["5", "4/5 — 80.0%", "4/5 — 80.0%", "0/5 — 0.0%"]

    def test_all_five_bands_per_benchmark_even_when_empty(self) -> None:
        rows = _section2_rows(table_t10(self._rows(), balanced=False),
                              "## Section 2 — where the misses went")
        assert len(rows) == 10
        for row in rows:
            if row[2] == "0":
                assert row[3:] == ["—", "—", "—"]

    def test_not_mentioned_to_supported_has_its_own_table(self) -> None:
        rows = _section2_rows(table_t10(self._rows(), balanced=False),
                              "gold `not_mentioned` affirmed as `supported`")
        tp = next(r for r in rows if r[0] == "triviaplus" and r[1] == "`1K-2.5K`")
        assert tp[2:] == ["2", "1/2 — 50.0%", "1/2 — 50.0%"]

    def test_parse_failures_are_excluded_from_the_denominator(self) -> None:
        rows = (_rows_in_band(500, {("contradicted", "supported"): 1})
                + _rows_in_band(500, {("contradicted", PARSE_FAILURE): 1}))
        row = _section2_rows(table_t10(rows, balanced=False),
                             "## Section 2 — where the misses went")[0]
        assert row[2] == "1", "the failed item is not counted"


# =================================================================================
# driver wiring
# =================================================================================
def test_build_all_tables_writes_t10(tmp_path: Path) -> None:
    items_path = tmp_path / "items.jsonl"
    predictions_path = tmp_path / "predictions.jsonl"
    import json

    item = {
        "item_id": "triviaplus:test:resp0001:sent00", "benchmark": "triviaplus",
        "domain": "general", "task_type": "rag_qa_faithfulness",
        "cluster_id": "triviaplus:resp0001", "evidence": None, "query": None,
        "candidate": None, "gold_3class": "supported", "gold_binary": 0,
        "gold_label_source": "field=sentence_level_majority_vote[0] value='supports'",
        "strata": {"src": "drop", "len_band": "medium_1k_5k"}, "evidence_chars": 1_500,
        "candidate_chars": 40, "sample_weight": 1.0,
    }
    items_path.write_text(json.dumps(item) + "\n", encoding="utf-8")
    predictions_path.write_text(json.dumps({
        "item_id": item["item_id"], "pred_3class": "supported",
        "parse_status": "tool_call",
    }) + "\n", encoding="utf-8")

    written = report.build_all_tables(
        items_path=items_path, predictions_path=predictions_path,
        tables_dir=tmp_path / "tables", manifest_dir=tmp_path / "manifest",
        resamples=50, balanced=True,
    )
    assert "T10" in written and written["T10"].exists()
    text = written["T10"].read_text(encoding="utf-8")
    assert text.startswith("# T10 — Length bands")
    assert all(f"`{band}`" in text for band in LENGTH_BAND_NAMES)


# =================================================================================
# the macro-F1 column, and the width invariant it exposed
# =================================================================================
def _section1_header(text: str, benchmark: str) -> list[str]:
    """The header cells of one Section-1 table."""
    after = text.split(f"**{benchmark}**", 1)[1]
    block = next(b for b in after.split("\n\n") if b.startswith("|"))
    return [c.strip() for c in block.splitlines()[0].strip().strip("|").split("|")]


class TestMacroF1Column:
    """The macro-F1 column, and the width invariant that let it be added silently.

    Adding a cell to `_t10_band_rows` without adding one to `headers` produces a
    markdown table whose body is one column wider than its header. Renderers each
    handle that differently and **none of them error** - the 54 tests already in this
    file passed unchanged while the column was being added, which is exactly the
    failure mode this class closes.
    """

    def _rows(self) -> list[dict]:
        # A band where recall and macro-F1 must disagree: `not_mentioned` has perfect
        # recall but poor precision, because two other-class items were swept into it.
        return _rows_in_band(500, {
            ("not_mentioned", "not_mentioned"): 4,
            ("supported", "not_mentioned"): 2,
            ("contradicted", "contradicted"): 2,
        })

    def test_the_header_names_the_column(self) -> None:
        header = _section1_header(table_t10(self._rows(), balanced=False), "triviaplus")
        assert "macro-F1" in header

    def test_every_body_row_is_exactly_as_wide_as_the_header(self) -> None:
        """The invariant. A body/header width mismatch renders without erroring."""
        for balanced in (True, False):
            for parse_fail in (True, False):
                rows = self._rows()
                if parse_fail:
                    rows = rows + _rows_in_band(500, {("supported", None): 1})
                text = table_t10(rows, balanced=balanced)
                header = _section1_header(text, "triviaplus")
                for row in _section1_rows(text, "triviaplus"):
                    assert len(row) == len(header), (
                        f"balanced={balanced} parse_fail={parse_fail}: "
                        f"row {row} has {len(row)} cells, header has {len(header)}"
                    )

    def test_the_column_sits_after_the_class_recalls(self) -> None:
        header = _section1_header(table_t10(self._rows(), balanced=False), "triviaplus")
        assert header.index("macro-F1") == header.index("not_mentioned \u2713") + 1

    def test_the_value_matches_the_scorer(self) -> None:
        """Traceable to code, never typed by hand - the cell must equal `score_cell`."""
        rows = self._rows()
        expected = score.score_cell(rows, scope="S3", with_ci=False).macro_f1
        text = table_t10(rows, balanced=False)
        header = _section1_header(text, "triviaplus")
        row = next(r for r in _section1_rows(text, "triviaplus") if r[0] == "`<1K`")
        assert row[header.index("macro-F1")] == f"{expected:.3f}"

    def test_macro_f1_is_not_the_mean_of_the_printed_recalls(self) -> None:
        """The justification for the column existing at all.

        The three recall columns average to balanced accuracy, which the table says is
        recoverable by eye. macro-F1 also charges the detector for over-applying a
        class, so on a band where `not_mentioned` has perfect recall but swept up two
        other-class items the two numbers must differ. Were they equal, the column
        would be redundant and should be removed rather than explained.
        """
        text = table_t10(self._rows(), balanced=False)
        header = _section1_header(text, "triviaplus")
        row = next(r for r in _section1_rows(text, "triviaplus") if r[0] == "`<1K`")
        recalls = [float(row[i].split("\u2014")[1].strip().rstrip("%")) / 100
                   for i in range(2, 5) if row[i] != "\u2014"]
        balanced_accuracy = sum(recalls) / len(recalls)
        macro_f1 = float(row[header.index("macro-F1")])
        assert macro_f1 != pytest.approx(balanced_accuracy, abs=1e-3)
        # The direction is the informative half: abstaining inflates recall, and only
        # macro-F1 charges for it. This is the over-calling failure mode, made visible per band.
        assert macro_f1 < balanced_accuracy

    def test_a_band_with_no_scored_items_renders_a_dash_not_nan(self) -> None:
        """`f"{float('nan'):.3f}"` is the string `nan`, which reads like a value."""
        rows = _rows_in_band(500, {("supported", None): 3})
        text = table_t10(rows, balanced=False)
        header = _section1_header(text, "triviaplus")
        row = next(r for r in _section1_rows(text, "triviaplus") if r[0] == "`<1K`")
        cell = row[header.index("macro-F1")]
        assert cell == "\u2014"
        assert "nan" not in cell.lower()

    def test_absent_classes_are_skipped_not_scored_as_zero(self) -> None:
        """A band holding one class, perfectly, must score 1.000 and not 0.333."""
        rows = _rows_in_band(500, {("supported", "supported"): 5})
        text = table_t10(rows, balanced=False)
        header = _section1_header(text, "triviaplus")
        row = next(r for r in _section1_rows(text, "triviaplus") if r[0] == "`<1K`")
        assert row[header.index("macro-F1")] == "1.000"

    def test_the_table_explains_why_the_column_is_not_redundant(self) -> None:
        """The prose under the table must not still claim BA needs no column while
        silently gaining a different one that genuinely does."""
        text = table_t10(self._rows(), balanced=False)
        assert "not* recoverable" in text or "not recoverable" in text
        assert "precision" in text
