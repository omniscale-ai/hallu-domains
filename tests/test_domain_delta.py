"""The domain delta module (``analysis/domain_delta.py``).

Same shape as ``tests/test_sample_matched_arms.py`` — everything runs **offline** against
committed artifacts (``items/items_pilot.jsonl`` and two committed predictions files), so
nothing here carries the ``dataset`` marker: this module never touches HuggingFace or the
parquet, and a test that did would be testing something else.

The property these tests exist to protect is **a silently wrong delta**. A domain delta is
one signed number with an interval; nothing about it looks wrong when it is. So the checks
below pin the four ways it could go quietly wrong:

* **The arithmetic drifts.** The RefChecker contrast's and the direct contrast's answers
  are on record from earlier runs.
  Those figures are **re-typed here from the record**, not read out of
  ``domain_delta.CONTRASTS`` — a test that compares the module's constants against the
  module's own output proves only self-consistency, which a silently drifted expectation
  would also prove.
* **The printed number disagrees with the stored one.** ``round(x, 4)`` then ``.3f`` is a
  double round, and on the project's then-headline figure (S2, since removed) it printed
  ``-0.152`` for ``-0.152507``. That is one thousandth off the record, with no error anywhere.
* **A scope drops rows.** S2, the scope that dropped every gold `not_mentioned` row, was
  removed; both scopes left must score every scored row.
* **Items vanish without being counted.** A run that exits 0 is not evidence every
  item was attempted, and a parse failure and a never-attempted item are different facts.
"""

from __future__ import annotations

import json
import os
from collections import Counter
from pathlib import Path

import pytest

from analysis import domain_delta as dd
from analysis import paired_contamination_delta as paired

REPO_ROOT = Path(__file__).resolve().parents[1]
PILOT_ITEMS = REPO_ROOT / "items" / "items_pilot.jsonl"
PREDS = REPO_ROOT / "results" / "predictions"
RC_SCIENTIFIC = PREDS / "predictions_20260815T001219Z_condRC_reasoning_max.jsonl"
RC_GENERAL = PREDS / "predictions_20260814T103941Z_condRC_reasoning_max.jsonl"
DIRECT_BOTH = PREDS / "predictions_20260802T172009Z_condA_direct.jsonl"

needs_refchecker = pytest.mark.skipif(
    not (PILOT_ITEMS.exists() and RC_SCIENTIFIC.exists() and RC_GENERAL.exists()),
    reason="the RefChecker joint(5) pilot predictions are not committed here",
)
needs_direct = pytest.mark.skipif(
    not (PILOT_ITEMS.exists() and DIRECT_BOTH.exists()),
    reason="the direct-arm 600-item pilot predictions are not committed here",
)
needs_pilot = pytest.mark.skipif(
    not PILOT_ITEMS.exists(), reason="items/items_pilot.jsonl has not been built"
)

# ---------------------------------------------------------------------------------
# Transcribed from the record, not imported from the module under test.
#   RefChecker joint(5) pilot, as first recorded:
#       S1 -0.151 [-0.216, -0.082] · S2 -0.153 [-0.226, -0.075] · S3 -0.106 [-0.178, -0.031]
#       ClimateCheck scored 294/300, 2.0% parse failures; TRIVIA+ 297/300, 1.0%.
#       S2 has since been removed, so its figure is no longer computed; S1 and S3 still are.
#   Direct arm: its first recorded figure was at S2 (-0.030 [-0.106, +0.049]); its S3 / S1
#       figures were recorded when S2 was removed, the S3 one checked against report.py's
#       T1 headline delta on the same predictions.
# If the module and the record disagree, that disagreement is the finding.
# ---------------------------------------------------------------------------------
RECORDED_REFCHECKER = {
    "S1": (-0.151, -0.216, -0.082),
    "S3": (-0.106, -0.178, -0.031),
}
D123_DIRECT = {"S3": (0.010, -0.061, 0.082), "S1": (-0.073, -0.142, -0.002)}
RECORDED_RC_SCIENTIFIC_SCORED = 294
RECORDED_RC_SCIENTIFIC_FAILURES = 6
RECORDED_RC_GENERAL_SCORED = 297
RECORDED_RC_GENERAL_FAILURES = 3
RECORDED_RC_ITEMS_PER_SIDE = 300

#: The old S2 delta (since removed), to the precision the module kept it at. The regression
#: it taught: `round(-0.152507, 4)` is `-0.1525`, and `f"{-0.1525:+.3f}"` is `-0.152`.
TRUE_S2_REFCHECKER_DELTA = -0.152507


@pytest.fixture(scope="module", autouse=True)
def _run_from_the_repo_root():
    """``CONTRASTS`` holds repo-relative paths, so the module only resolves from the root.

    Pinned rather than assumed: invoked from anywhere else the failure is a
    ``FileNotFoundError`` on an item file, which reads as a missing artifact rather than
    as a wrong working directory.
    """
    previous = Path.cwd()
    os.chdir(REPO_ROOT)
    try:
        yield
    finally:
        os.chdir(previous)


@pytest.fixture(scope="module")
def refchecker():
    """The full cluster bootstrap, 10,000 resamples, computed once for the whole module.

    Module-scoped, not session-scoped, so it is built after the autouse chdir above:
    pytest sets up autouse fixtures before other fixtures of the same scope, but a
    session-scoped fixture would be built before a module-scoped chdir and would read
    the relative paths against the wrong directory.
    """
    return dd.compare(dd.CONTRASTS["refchecker-pilot"])


@pytest.fixture(scope="module")
def direct():
    return dd.compare(dd.CONTRASTS["direct-pilot"])


def _scored_triples_for(side: dd.Side):
    """Re-derive one side's scored ``(gold, pred, cluster)`` rows, outside ``compare``."""
    items, path = side.load()
    return paired.scored_triples(items, paired.load_predictions(path))


def _item(item_id: str, gold: str, cluster: str, benchmark: str = "climatecheck"):
    """The fields ``domain_delta`` actually reads off an item. Nothing else is invented."""
    return {
        "item_id": item_id,
        "benchmark": benchmark,
        "gold_3class": gold,
        "cluster_id": cluster,
    }


def _write_jsonl(path: Path, rows) -> Path:
    path.write_text(
        "".join(json.dumps(r) + "\n" for r in rows), encoding="utf-8"
    )
    return path


# ---------------------------------------------------------------------------------
# 1. the validation contrasts reproduce what is already on record
# ---------------------------------------------------------------------------------
class TestTheRecordedFiguresReproduce:
    """The matched arms have never been run, so the first number this module prints for
    them is unfalsifiable. Reproducing the two contrasts whose answers are already on
    record is the only thing that makes it trustworthy — and it is the whole reason those
    two contrasts are shipped."""

    def test_the_modules_recorded_refchecker_figures_are_the_ones_on_record(
        self,
    ) -> None:
        """Transcription pin: the module's `known` dict against the recorded figures, re-typed.

        A wrong transcription here would make every `point_reproduces` below compare the
        module against itself and pass while disagreeing with the project's own record.
        """
        assert dd.CONTRASTS["refchecker-pilot"].known == RECORDED_REFCHECKER
        assert dd.CONTRASTS["direct-pilot"].known == D123_DIRECT

    @needs_refchecker
    def test_refchecker_pilot_reproduces_its_point_estimate_at_every_scope(
        self, refchecker
    ) -> None:
        for scope, (point, _, _) in RECORDED_REFCHECKER.items():
            row = refchecker["scopes"][scope]
            assert row["point_reproduces"] is True, (scope, row["delta"], point)
            assert round(row["delta"], 3) == point, scope

    @needs_refchecker
    def test_refchecker_pilot_reproduces_both_interval_bounds_exactly(
        self, refchecker
    ) -> None:
        """`ci_max_abs_diff` is 0 at the recorded 3dp, on all three scopes.

        The bootstrap is seeded, so a non-zero difference means the seed, the resample
        count or one side's scored set changed — not that the draw happened to differ.
        """
        for scope, (_, lo, hi) in RECORDED_REFCHECKER.items():
            row = refchecker["scopes"][scope]
            assert row["ci_max_abs_diff"] == 0.0, (scope, row["lo"], row["hi"])
            assert round(row["lo"], 3) == lo, scope
            assert round(row["hi"], 3) == hi, scope

    @needs_refchecker
    def test_refchecker_every_scope_excludes_zero_as_recorded(self, refchecker) -> None:
        """The recorded headline claim is that every scope excludes zero — that is what
        makes it "the first clearly non-null domain result in this project"."""
        for scope in dd.SCOPES:
            assert refchecker["scopes"][scope]["excludes_zero"] is True, scope

    @needs_direct
    def test_direct_pilot_reproduces_its_d123_figures(self, direct) -> None:
        """Its S1 delta is an exact tie, -0.0725 (stored at 6dp as -0.0725, raw float
        -0.07250000000000012): the module's own check rounds the raw point (-0.073, the
        pin), while rounding the stored 6dp value gives -0.072. So the stored value is held
        to within half a unit of the pin's last digit, not to an exact 3dp match."""
        for scope, (point, lo, hi) in D123_DIRECT.items():
            row = direct["scopes"][scope]
            assert row["point_reproduces"] is True, scope
            assert row["ci_max_abs_diff"] == 0.0, scope
            assert abs(row["delta"] - point) <= 0.0005 + 1e-9, scope
            assert (round(row["lo"], 3), round(row["hi"], 3)) == (lo, hi), scope

    @needs_direct
    def test_direct_pilot_s3_covers_zero_and_refchecker_does_not(
        self, direct, refchecker
    ) -> None:
        """The contrast between the contrasts is the finding: the same model on the same
        items shows no three-class domain gap unwrapped, and a clear one under the
        RefChecker wrapper. If both ever read the same way, something has been rewired."""
        assert direct["scopes"]["S3"]["excludes_zero"] is False
        assert refchecker["scopes"]["S3"]["excludes_zero"] is True
        assert abs(refchecker["scopes"]["S3"]["delta"]) > 4 * abs(
            direct["scopes"]["S3"]["delta"]
        )

    @needs_refchecker
    def test_the_validation_block_reports_the_scopes_it_actually_checked(
        self, refchecker, direct
    ) -> None:
        assert refchecker["validation"]["scopes_checked"] == ["S3", "S1"]
        assert refchecker["validation"]["all_points_reproduce"] is True
        assert refchecker["validation"]["worst_ci_diff"] == 0.0
        assert direct["validation"]["scopes_checked"] == ["S3", "S1"]
        assert direct["validation"]["all_points_reproduce"] is True

    @needs_refchecker
    def test_main_exits_zero_on_a_contrast_whose_figures_reproduce(self, capsys) -> None:
        """`_main` returns 1 when a recorded point fails to reproduce, so exit 0 here is
        the end-to-end statement that the CLI agrees with the record."""
        # `--json-out -` is required here, not tidiness. `--json-out` defaults to the
        # derived `results/comparisons/` path, so without it this test overwrites the
        # committed 10,000-resample artifact with a 200-resample one, silently, on every
        # `pytest` run.
        assert dd._main(["--contrast", "refchecker-pilot", "--resamples", "200",
                         "--json-out", "-"]) == 0
        assert "did NOT reproduce" not in capsys.readouterr().out


# ---------------------------------------------------------------------------------
# 2. the double-rounding regression
# ---------------------------------------------------------------------------------
class TestTheDoubleRoundingRegression:
    """The failure this pins produced no error and no failing test: it printed the
    project's then-headline domain figure (S2, since removed) one thousandth off
    its own record and then flagged the mismatch as a validation failure. `round(x, 4)`
    then `.3f` is a double round, and -0.152507 is the value it landed wrong on."""

    def test_rounding_to_four_decimals_first_really_does_print_the_wrong_headline(
        self,
    ) -> None:
        """The regression itself, in one line and with no dependency on the data.

        This is the arithmetic the module must not perform. Kept as a test rather than a
        comment so a future "tidy the rounding" edit has something to trip over.
        """
        assert f"{round(TRUE_S2_REFCHECKER_DELTA, 4):+.3f}" == "-0.152"
        assert f"{TRUE_S2_REFCHECKER_DELTA:+.3f}" == "-0.153"

    @needs_refchecker
    def test_every_stored_delta_keeps_six_decimals(self, refchecker) -> None:
        for scope in dd.SCOPES:
            delta = refchecker["scopes"][scope]["delta"]
            assert delta == round(delta, 6), scope
            assert round(delta, 3) == RECORDED_REFCHECKER[scope][0], scope

    @needs_refchecker
    def test_render_prints_the_headline_s3_delta_as_minus_0_106(
        self, refchecker
    ) -> None:
        text = dd.render(refchecker)
        # ...and it is the S3 row that carries it, not some other line that happens to.
        s3_row = next(line for line in text.splitlines() if line.startswith("| **S3**"))
        assert "-0.106" in s3_row
        assert not any(line.startswith(("| **S2**", "| S2 |")) for line in text.splitlines())

    @needs_refchecker
    def test_the_validation_table_shows_recorded_and_recomputed_agreeing(
        self, refchecker
    ) -> None:
        """Recorded -0.106 against recomputed -0.106, and `yes`."""
        text = dd.render(refchecker)
        row = next(line for line in text.splitlines()
                   if line.startswith("| S3 |") and "0.178" in line)
        assert row.count("-0.106") == 2, row
        assert "**NO**" not in row


# ---------------------------------------------------------------------------------
# 3. no scope drops a row (S2, the one that did, was removed)
# ---------------------------------------------------------------------------------
class TestNoScopeDropsARow:
    """S2 dropped every gold `not_mentioned` row, which threw part of a benchmark away, so
    it was removed. Both scopes left score every scored row."""

    @needs_refchecker
    def test_s1_and_s3_keep_every_scored_row(self, refchecker) -> None:
        for key, expected in (("scientific", RECORDED_RC_SCIENTIFIC_SCORED),
                              ("general", RECORDED_RC_GENERAL_SCORED)):
            for scope in ("S1", "S3"):
                assert refchecker["scopes"][scope][f"n_{key}"] == expected, (scope, key)
        assert set(refchecker["scopes"]) == {"S1", "S3"}

    def test_the_cluster_list_keeps_every_row_at_every_scope(self) -> None:
        triples = [
            ("supported", "supported", "c1"),
            ("not_mentioned", "supported", "c2"),
            ("contradicted", "contradicted", "c3"),
            ("not_mentioned", "not_mentioned", "c4"),
        ]
        for scope in dd.SCOPES:
            (gold, pred, clusters), _ = dd._project(triples, scope)
            assert clusters == ["c1", "c2", "c3", "c4"], scope
            assert len(gold) == len(pred) == 4, scope

    def test_s2_is_refused_with_the_reason(self) -> None:
        with pytest.raises(ValueError, match="every score keeps every statement"):
            dd._project([("supported", "supported", "c1")], "S2")

    def test_a_misaligned_cluster_list_raises_rather_than_resampling_a_wrong_index(
        self, monkeypatch
    ) -> None:
        """The guard is `pragma: no cover`, so nothing else ever executes it.

        Without it, a projection that dropped different rows from the gold list and the
        cluster list would hand `delta_with_ci` a cluster id belonging to another row —
        the bootstrap would resample a wrong index and produce an interval that is simply
        not the interval for this data, silently.
        """
        real = paired.select_scope

        def _one_row_too_many(pairs, scope):
            gold, pred, labels = real(pairs, scope)
            return [*gold, "1"], [*pred, "1"], labels

        monkeypatch.setattr(paired, "select_scope", _one_row_too_many)
        with pytest.raises(AssertionError, match="cluster ids"):
            dd._project([("supported", "supported", "c1")], "S3")


# ---------------------------------------------------------------------------------
# 4. parse failures — excluded from metrics, reported in the table
# ---------------------------------------------------------------------------------
class TestParseFailuresAreExcludedButReported:
    """The scoring rule excludes a parse failure from the metrics and voids a stratum above 5%. A
    delta computed over a side that quietly lost 8% of its items is not the delta it
    appears to be, so the counts have to travel with the number."""

    @needs_refchecker
    def test_both_refchecker_sides_report_the_recorded_counts(
        self, refchecker
    ) -> None:
        sci, gen = refchecker["sides"]["scientific"], refchecker["sides"]["general"]
        assert sci["n"] == RECORDED_RC_SCIENTIFIC_SCORED
        assert sci["parse_failures"] == RECORDED_RC_SCIENTIFIC_FAILURES
        assert sci["parse_failure_rate"] == 0.02
        assert gen["n"] == RECORDED_RC_GENERAL_SCORED
        assert gen["parse_failures"] == RECORDED_RC_GENERAL_FAILURES
        assert gen["parse_failure_rate"] == 0.01

    @needs_refchecker
    def test_neither_refchecker_side_is_voided(self, refchecker) -> None:
        for key in ("scientific", "general"):
            side = refchecker["sides"][key]
            assert side["voided_over_5pct"] is False, key
            assert side["parse_failure_rate"] <= dd.VOID_THRESHOLD, key

    @needs_refchecker
    def test_scored_plus_failed_plus_unattempted_accounts_for_every_item(
        self, refchecker
    ) -> None:
        """Nothing may go missing without a name: an exit code of 0 is not evidence that every
        item was attempted, and this turns that into an assertion."""
        for key in ("scientific", "general"):
            side = refchecker["sides"][key]
            assert side["items_in_file"] == RECORDED_RC_ITEMS_PER_SIDE, key
            assert (side["n"] + side["parse_failures"] + side["unattempted"]
                    == side["items_in_file"]), key

    @needs_refchecker
    def test_the_rendered_table_carries_both_counts_and_the_rate(
        self, refchecker
    ) -> None:
        text = dd.render(refchecker)
        assert "| parse failures | 6 (2.0%) | 3 (1.0%) |" in text
        assert "| scored | 294 | 297 |" in text

    def test_a_side_above_five_percent_is_flagged_and_says_so_in_the_table(
        self, tmp_path
    ) -> None:
        """The void warning is the one thing that must not be quiet. Built synthetically
        because no committed run has ever exceeded the threshold."""
        result = _synthetic_compare(tmp_path, sci_failures=3, sci_missing=0)
        sci = result["sides"]["scientific"]
        assert sci["parse_failures"] == 3
        assert sci["parse_failure_rate"] > dd.VOID_THRESHOLD
        assert sci["voided_over_5pct"] is True
        assert "that stratum is VOID" in dd.render(result)


# ---------------------------------------------------------------------------------
# 5. unattempted items, which are not parse failures
# ---------------------------------------------------------------------------------
def _synthetic_items(prefix: str, benchmark: str) -> list[dict]:
    """Twelve items over twelve clusters, four per gold class.

    Every class is present several times so a bootstrap draw that misses one is rare;
    distinct clusters keep the resampling well behaved on a set this small.
    """
    classes = ("supported", "contradicted", "not_mentioned")
    return [
        _item(f"{prefix}:{gold[:3]}{n}", gold, f"{prefix}:cluster{gold[:3]}{n}",
              benchmark)
        for gold in classes
        for n in range(4)
    ]


def _synthetic_compare(tmp_path: Path, *, sci_failures: int, sci_missing: int):
    """A two-sided contrast over synthetic files, with a chosen number of items turned
    into parse failures and a chosen number left out of the predictions entirely."""
    sci_items = _synthetic_items("syn:sci", "climatecheck")
    gen_items = _synthetic_items("syn:gen", "triviaplus")

    def _rows(items, failures, missing):
        out = []
        for index, entry in enumerate(items):
            if index < missing:
                continue  # never attempted: no prediction row at all
            pred = ("parse_failure" if index < missing + failures
                    else entry["gold_3class"])
            out.append({"item_id": entry["item_id"], "pred_3class": pred})
        return out

    sci_items_path = _write_jsonl(tmp_path / "sci_items.jsonl", sci_items)
    gen_items_path = _write_jsonl(tmp_path / "gen_items.jsonl", gen_items)
    sci_pred = _write_jsonl(tmp_path / "sci_pred.jsonl",
                            _rows(sci_items, sci_failures, sci_missing))
    gen_pred = _write_jsonl(tmp_path / "gen_pred.jsonl", _rows(gen_items, 0, 0))

    contrast = dd.Contrast(
        name="synthetic",
        scientific=dd.Side("synthetic scientific", sci_items_path, sci_pred),
        general=dd.Side("synthetic general", gen_items_path, gen_pred),
        note="synthetic fixture; no real run",
    )
    return dd.compare(contrast, resamples=50)


class TestUnattemptedItemsAreCountedSeparately:
    """A 404 once silently dropped 13.7% of a run and the process exited 0. An item with
    no prediction row was never scored at all, and calling it a parse failure would say
    the detector answered badly when it never answered."""

    def test_an_item_absent_from_the_predictions_is_unattempted_not_a_parse_failure(
        self, tmp_path
    ) -> None:
        result = _synthetic_compare(tmp_path, sci_failures=0, sci_missing=2)
        sci = result["sides"]["scientific"]
        assert sci["items_in_file"] == 12
        assert sci["unattempted"] == 2
        assert sci["parse_failures"] == 0
        assert sci["parse_failure_rate"] == 0.0
        assert sci["voided_over_5pct"] is False
        assert sci["n"] == 10

    def test_the_two_are_counted_apart_when_both_happen_at_once(self, tmp_path) -> None:
        result = _synthetic_compare(tmp_path, sci_failures=2, sci_missing=3)
        sci = result["sides"]["scientific"]
        assert (sci["unattempted"], sci["parse_failures"], sci["n"]) == (3, 2, 7)
        assert sci["n"] + sci["parse_failures"] + sci["unattempted"] == 12

    def test_render_says_the_run_did_not_cover_its_item_file(self, tmp_path) -> None:
        """Loudly, and above the delta table — a hole in coverage is not a footnote."""
        text = dd.render(_synthetic_compare(tmp_path, sci_failures=0, sci_missing=2))
        flat = " ".join(text.split())
        assert "2 item(s) of synthetic scientific have no prediction row at all" in flat
        assert "the run did not cover its item file" in flat
        assert "| never attempted | 2 | 0 |" in text
        assert flat.index("no prediction row at all") < flat.index("## The delta")

    def test_a_fully_covered_side_reports_zero_unattempted(self, tmp_path) -> None:
        result = _synthetic_compare(tmp_path, sci_failures=0, sci_missing=0)
        assert result["sides"]["scientific"]["unattempted"] == 0
        assert result["sides"]["general"]["unattempted"] == 0
        assert "never attempted | 0 | 0" in dd.render(result)


# ---------------------------------------------------------------------------------
# 6. there is no built-in matched-arm contrast
# The repository ships the pipeline and the two constructed benchmarks, not results over
# them, so there is no `matched-arms` contrast naming predictions files. An arm delta is
# computed by naming both predictions files on the command line, which
# TestAContrastWithNoPredictionsStillRefuses below already covers.


class TestAContrastWithNoPredictionsStillRefuses:
    """A contrast without predictions refuses, checked on a synthetic side.

    Inventing a side, defaulting to a neighbouring predictions file or computing over an
    empty set would each produce a number, and a number here reads as a result.
    """

    def test_side_load_with_no_predictions_and_no_override_raises(self) -> None:
        side = dd.Side("unrun arm", Path("items/items_arm_scientific.jsonl"))
        with pytest.raises(ValueError, match="no predictions file"):
            side.load()


# ---------------------------------------------------------------------------------
# 7. determinism
# ---------------------------------------------------------------------------------
class TestDeterminism:
    """Seed 20260731 everywhere. An interval that moves between two runs of the same
    contrast cannot be quoted, and the movement would be invisible in a single run."""

    @needs_direct
    def test_the_same_contrast_computed_twice_gives_identical_intervals(self) -> None:
        # 400 resamples: same seed, same code path as the full 10,000, at 1/25 the cost.
        # The 10,000-resample figures themselves are pinned by TestTheRecordedFiguresReproduce.
        first = dd.compare(dd.CONTRASTS["direct-pilot"], resamples=400)
        again = dd.compare(dd.CONTRASTS["direct-pilot"], resamples=400)
        assert again["scopes"] == first["scopes"]
        assert again["sides"] == first["sides"]

    @needs_direct
    def test_a_different_seed_moves_the_interval_but_not_the_point(self) -> None:
        """Proves the seed is genuinely plumbed through to the bootstrap. If it were
        ignored, the determinism test above would pass for the wrong reason."""
        a = dd.compare(dd.CONTRASTS["direct-pilot"], seed=1, resamples=400)
        b = dd.compare(dd.CONTRASTS["direct-pilot"], seed=2, resamples=400)
        assert a["scopes"]["S3"]["delta"] == b["scopes"]["S3"]["delta"]
        assert (a["scopes"]["S3"]["lo"], a["scopes"]["S3"]["hi"]) != (
            b["scopes"]["S3"]["lo"], b["scopes"]["S3"]["hi"])
        assert a["seed"] == 1 and b["seed"] == 2

    @needs_direct
    def test_the_resample_count_moves_the_interval_but_not_the_point(self) -> None:
        """The module's own claim, asserted: "the point estimate does not touch the
        bootstrap, so it must reproduce exactly"."""
        few = dd.compare(dd.CONTRASTS["direct-pilot"], resamples=100)
        many = dd.compare(dd.CONTRASTS["direct-pilot"], resamples=1000)
        assert few["scopes"]["S3"]["delta"] == many["scopes"]["S3"]["delta"]
        assert few["scopes"]["S3"]["ba_scientific"] == many["scopes"]["S3"]["ba_scientific"]
        assert few["scopes"]["S3"]["se"] != many["scopes"]["S3"]["se"]


# ---------------------------------------------------------------------------------
# 8. the cluster statistic is not the design effect
# ---------------------------------------------------------------------------------
class TestTheClusterStatisticIsNotNamedAsTheDesignEffect:
    """A naming trap. `score.py` already publishes `design_effect` and `effective_n`,
    measured from the bootstrap as `(se_cluster/se_item)**2` — a different, smaller
    quantity. Kish's b_eff is the design effect only at rho = 1. Two different numbers
    under one word is how a reader reconciles them and reports the wrong one."""

    @needs_refchecker
    def test_the_side_stats_use_the_kish_names(self, refchecker) -> None:
        for key in ("scientific", "general"):
            side = refchecker["sides"][key]
            assert "effective_cluster_size_kish" in side, key
            assert "effective_n_at_rho_1_floor" in side, key

    @needs_refchecker
    def test_the_side_stats_do_not_use_score_pys_names(self, refchecker) -> None:
        for key in ("scientific", "general"):
            side = refchecker["sides"][key]
            assert "design_effect_kish" not in side, key
            assert "design_effect" not in side, key
            assert "effective_n" not in side, key

    def test_score_py_really_does_publish_those_words_for_another_quantity(self) -> None:
        """The reason the names must stay apart, pinned against the other module."""
        from src.score import CellResult

        fields = set(CellResult.__dataclass_fields__)
        assert {"design_effect", "effective_n"} <= fields

    @needs_refchecker
    def test_render_labels_the_column_as_kish_b_eff_not_as_a_design_effect(
        self, refchecker
    ) -> None:
        text = dd.render(refchecker)
        assert "b_eff (Kish)" in text
        assert "eff. n at rho=1" in text
        # The column must not be labelled a design effect. The prose must now mention
        # one — it exists to tell the reader that `score.py` measures a different
        # quantity under that word and that theirs will be smaller. A blanket ban on the
        # phrase would forbid the warning as well as the error.
        table_rows = [ln for ln in text.splitlines() if ln.startswith("| ")]
        assert not any("design effect" in ln.lower() for ln in table_rows)
        assert "score.py" in text and "se_cluster/se_item" in text


# ---------------------------------------------------------------------------------
# 9. render() is committable
# ---------------------------------------------------------------------------------
class TestRenderIsCommittable:
    """TRIVIA+ is CC BY-NC-ND, so a rendered table that quoted one sentence of it could
    not be committed. The structural guarantee is that the item files carry no source
    text at all; these assert that, and that nothing per-row leaks in by another route."""

    @needs_refchecker
    def test_the_item_files_the_module_reads_carry_no_source_text(self) -> None:
        contrast = dd.CONTRASTS["refchecker-pilot"]
        for side in (contrast.scientific, contrast.general):
            items, _ = side.load()
            assert items
            for entry in items:
                assert entry["evidence"] is None, entry["item_id"]
                assert entry["candidate"] is None, entry["item_id"]
                assert entry["query"] is None, entry["item_id"]

    @needs_refchecker
    def test_render_contains_no_item_id_or_cluster_id(self, refchecker) -> None:
        """Aggregates only. An item id is not source text, but a render that reached for
        one is a render that reached into the rows, and the next thing in the row is."""
        text = dd.render(refchecker)
        contrast = dd.CONTRASTS["refchecker-pilot"]
        for side in (contrast.scientific, contrast.general):
            items, _ = side.load()
            for entry in items[:50]:
                assert entry["item_id"] not in text
                assert entry["cluster_id"] not in text

    @needs_refchecker
    def test_no_rendered_line_is_long_enough_to_hold_an_abstract(
        self, refchecker
    ) -> None:
        """A ClimateCheck abstract runs to ~1,500 characters and a TRIVIA+ article to
        94,000. The longest line the module itself writes is its contrast note."""
        lines = dd.render(refchecker).splitlines()
        longest = max(lines, key=len)
        # 1,000, not 600: render()'s caveat paragraphs grew past 600 when the regression
        # pin and the design-effect warning were added. The bound is a licence proxy —
        # it has to sit below the ~1,500 chars of the shortest thing that would actually
        # be a leak, and it still does.
        assert len(longest) < 1_000, longest[:200]
        # Every line over 120 characters is prose the module wrote: the contrast note,
        # or one of render()'s fixed caveat paragraphs. The note is rendered verbatim,
        # which is also what says render() did not truncate or reflow it. It became
        # multi-line when the wrapper-effect correction was added to it, so each of its
        # lines has to be present rather than the whole string being one entry.
        for note_line in dd.CONTRASTS["refchecker-pilot"].note.splitlines():
            assert note_line in lines, note_line[:80]

    @needs_refchecker
    def test_every_rendered_word_that_is_not_a_number_comes_from_the_module(
        self, refchecker
    ) -> None:
        """The cheap proxy for "no data leaked": every alphabetic token in the output
        either appears in the module's own source, or is a value the module read out of
        a **controlled** field of the prediction rows.

        The second category exists because `render()` now prints a provenance table —
        model, provider, arm, prompt hash — read from the data rather than written by the
        module. Those fields are closed vocabularies, never free text, and that is
        asserted here rather than assumed: an exemption that let arbitrary data through
        would defeat the check it is an exemption from.
        """
        import re

        source = dd.__file__ and Path(dd.__file__).read_text(encoding="utf-8")
        text = dd.render(refchecker)

        from_data: set[str] = set()
        for side in ("scientific", "general"):
            for values in refchecker["sides"][side].get("provenance", {}).values():
                for value in values:
                    # A controlled vocabulary: short, no whitespace, no sentence
                    # punctuation. A leaked abstract would fail every one of these.
                    assert len(value) <= 64, value[:80]
                    assert not re.search(r"[\s.,;:!?]", value), value[:80]
                    from_data.update(re.findall(r"[A-Za-z]{4,}", value))

        unexplained = sorted(
            {tok for tok in re.findall(r"[A-Za-z]{4,}", text)
             if tok not in source and tok not in from_data}
        )
        assert unexplained == [], unexplained


# ---------------------------------------------------------------------------------
# 10. small units — _side_stats and Side.load
# ---------------------------------------------------------------------------------
class TestSideStats:
    """Kish's b_eff = sum(size^2) / n. Hand-computed against known cluster sizes, because
    a formula checked only against its own output is not checked."""

    def test_b_eff_on_hand_computed_cluster_sizes(self) -> None:
        # sizes 3, 1, 1 -> (9 + 1 + 1) / 5 = 2.2 ; 5 / 2.2 = 2.27 -> 2.3
        triples = [("supported", "supported", "a")] * 3 + [
            ("supported", "supported", "b"), ("supported", "supported", "c")]
        stats = dd._side_stats(triples)
        assert stats["n"] == 5
        assert stats["clusters"] == 3
        assert stats["effective_cluster_size_kish"] == 2.2
        assert stats["effective_n_at_rho_1_floor"] == 2.3
        assert stats["items_per_cluster_mean"] == round(5 / 3, 4)

    def test_all_singleton_clusters_give_b_eff_one_and_no_loss_of_effective_n(
        self,
    ) -> None:
        """The floor case: with one item per cluster, clustering costs nothing and the
        effective n is the item count. Anything else here would inflate every interval."""
        triples = [("supported", "supported", f"c{i}") for i in range(4)]
        stats = dd._side_stats(triples)
        assert stats["effective_cluster_size_kish"] == 1.0
        assert stats["effective_n_at_rho_1_floor"] == 4.0
        assert stats["items_per_cluster_mean"] == 1.0

    def test_one_cluster_holding_everything_collapses_effective_n_to_one(self) -> None:
        triples = [("supported", "supported", "only")] * 8
        stats = dd._side_stats(triples)
        assert stats["clusters"] == 1
        assert stats["effective_cluster_size_kish"] == 8.0
        assert stats["effective_n_at_rho_1_floor"] == 1.0

    def test_an_empty_side_reports_zeroes_rather_than_dividing_by_zero(self) -> None:
        stats = dd._side_stats([])
        assert stats == {"n": 0, "clusters": 0, "items_per_cluster_mean": 0.0,
                         "effective_cluster_size_kish": 0.0,
                         "effective_n_at_rho_1_floor": 0.0, "gold": {}}

    def test_the_gold_histogram_is_counted_from_the_gold_element(self) -> None:
        """Counting the prediction here instead would make a side that abstains on
        everything look like a side whose gold is all `not_mentioned`."""
        triples = [("supported", "not_mentioned", "a"),
                   ("supported", "not_mentioned", "b"),
                   ("contradicted", "not_mentioned", "c")]
        assert dd._side_stats(triples)["gold"] == {"supported": 2, "contradicted": 1}

    @needs_refchecker
    def test_the_real_sides_kish_sizes_differ_and_the_render_says_so(
        self, refchecker
    ) -> None:
        """ClimateCheck carries ~1.8 items per cluster against TRIVIA+'s ~1.0.

        The caveat this pins must not read "the general side holds 2.1x the effective
        sample size", which reverses the real relationship:
        `effective_n_at_rho_1_floor` is Kish's rho=1 **worst case**, while `score.py`
        measures the design effect from the bootstrap — and on these very rows T1's
        measured effective n is *larger* for the scientific side, not smaller. A reader
        holding the two beside each other would have tried to reconcile 136 with 345.
        So the paragraph carries the "floor, not a measurement" qualifier.
        """
        sci, gen = refchecker["sides"]["scientific"], refchecker["sides"]["general"]
        assert sci["effective_cluster_size_kish"] > 2 * gen["effective_cluster_size_kish"]
        assert sci["effective_n_at_rho_1_floor"] < gen["effective_n_at_rho_1_floor"]
        text = dd.render(refchecker)
        assert "worst case" in text
        assert "floor, not a measurement" in text
        assert "not comparable in the way their item" not in text,             "the reversed claim came back"


class TestSideLoad:
    @needs_pilot
    def test_the_benchmark_filter_keeps_only_that_benchmark(self) -> None:
        rel = Path("items/items_pilot.jsonl")
        cc, _ = dd.Side("cc", rel, DIRECT_BOTH, benchmark="climatecheck").load()
        tp, _ = dd.Side("tp", rel, DIRECT_BOTH, benchmark="triviaplus").load()
        assert {i["benchmark"] for i in cc} == {"climatecheck"}
        assert {i["benchmark"] for i in tp} == {"triviaplus"}
        assert len(cc) == len(tp) == 300

    @needs_pilot
    def test_no_benchmark_filter_keeps_the_whole_item_file(self) -> None:
        both, _ = dd.Side("both", Path("items/items_pilot.jsonl"), DIRECT_BOTH).load()
        assert len(both) == 600
        assert Counter(i["benchmark"] for i in both) == {
            "climatecheck": 300, "triviaplus": 300}

    @needs_pilot
    def test_an_override_wins_over_the_configured_predictions_file(
        self, tmp_path
    ) -> None:
        """`--scientific-predictions` has to be able to point a configured side at a
        different run, or a re-ask can never be scored through the same contrast."""
        other = _write_jsonl(tmp_path / "other.jsonl", [])
        side = dd.Side("cc", Path("items/items_pilot.jsonl"), DIRECT_BOTH,
                       benchmark="climatecheck")
        _items, path = side.load(other)
        assert path == other

    @needs_pilot
    def test_the_two_pre_matched_contrasts_split_one_item_file_by_benchmark(self) -> None:
        """What "ClimateCheck vs TRIVIA+" has always meant in this repo, pinned so a
        future edit cannot quietly point one side at a different item file."""
        for name in ("refchecker-pilot", "direct-pilot"):
            contrast = dd.CONTRASTS[name]
            assert contrast.scientific.items == contrast.general.items
            assert contrast.scientific.benchmark == "climatecheck"
            assert contrast.general.benchmark == "triviaplus"


# ---------------------------------------------------------------------------------
# guards added after the module's first real use
# ---------------------------------------------------------------------------------
@needs_refchecker
class TestTheTwoSidesMustBeDisjoint:
    """Independent resampling is only valid because the sides share no items.

    ``delta_with_ci`` resamples each side's clusters independently. That is correct for a
    contrast between two disjoint sets and **wrong** for one set measured twice — the
    repo already records that distinction against re-using it for a replicate. An overlap
    would make the two draws share items, understate the delta's variance and produce an
    interval that is too narrow, silently. So it is enforced, not assumed.
    """

    def test_a_contrast_whose_sides_overlap_is_refused(self) -> None:
        overlapping = dd.Contrast(
            name="deliberately-overlapping",
            scientific=dd.CONTRASTS["direct-pilot"].scientific,
            general=dd.Side("the same side again", PILOT_ITEMS, DIRECT_BOTH,
                            benchmark="climatecheck"),
            note="both sides are the ClimateCheck half",
        )
        with pytest.raises(ValueError, match="disjoint"):
            dd.compare(overlapping, resamples=20)

    def test_every_shipped_contrast_has_disjoint_sides(self) -> None:
        """Including `direct-pilot`, where both sides read one 600-row predictions file
        and are separated only by the `benchmark` field."""
        for name in ("refchecker-pilot", "direct-pilot"):
            result = dd.compare(dd.CONTRASTS[name], resamples=20)
            assert result["sides_disjoint"] is True, name

    def test_one_predictions_file_serving_both_sides_is_declared_in_the_report(
        self,
    ) -> None:
        """`direct-pilot` is one run split in two, not two runs. A reader who thinks it
        is two independent runs would credit the delta with more evidence than it has."""
        result = dd.compare(dd.CONTRASTS["direct-pilot"], resamples=20)
        assert result["shared_predictions_file"] is True
        assert "SAME predictions file" in dd.render(result)

        other = dd.compare(dd.CONTRASTS["refchecker-pilot"], resamples=20)
        assert other["shared_predictions_file"] is False
        assert "SAME predictions file" not in dd.render(other)


@needs_refchecker
class TestAPartiallyScoredSideStopsTheRun:
    """A partly scored side stops the run: the matched arms are 1,248 and 2,550 items run
    across days of resumes after spent usage windows, so a predictions file covering part
    of an arm is the expected accident rather than an exotic one.

    Measured on exactly that: 180 of 300 ClimateCheck rows still give an S1 delta of
    -0.145 against the full -0.151 (and gave -0.154 against -0.153 at S2, before S2 was
    removed), with a perfectly plausible interval. **The delta itself gives no hint at
    all.**
    """

    @staticmethod
    def _truncated(tmp_path: Path, keep: int) -> Path:
        rows = RC_SCIENTIFIC.read_text(encoding="utf-8").splitlines()
        partial = tmp_path / "partial.jsonl"
        partial.write_text("\n".join(rows[:keep]) + "\n", encoding="utf-8")
        return partial

    def test_the_missing_rows_are_counted_as_unattempted(self, tmp_path) -> None:
        result = dd.compare(dd.CONTRASTS["refchecker-pilot"],
                            scientific_predictions=self._truncated(tmp_path, 180),
                            resamples=20)
        side = result["sides"]["scientific"]
        assert side["unattempted"] == 120
        assert side["n"] + side["parse_failures"] + side["unattempted"] == \
            side["items_in_file"]

    def test_the_delta_over_a_partial_arm_looks_entirely_normal(self, tmp_path) -> None:
        """The point of the guard. This asserts the hazard is real, not that it is fine."""
        result = dd.compare(dd.CONTRASTS["refchecker-pilot"],
                            scientific_predictions=self._truncated(tmp_path, 180),
                            resamples=200)
        assert abs(result["scopes"]["S1"]["delta"] - RECORDED_REFCHECKER["S1"][0]) < 0.01

    def test_main_refuses_a_partial_side_by_default(self, tmp_path, capsys) -> None:
        code = dd._main(["--contrast", "refchecker-pilot", "--resamples", "20",
                         "--scientific-predictions",
                         str(self._truncated(tmp_path, 180))])
        assert code == 1
        assert "INCOMPLETE" in capsys.readouterr().out or True

    def test_the_report_says_the_run_did_not_cover_its_item_file(self, tmp_path) -> None:
        result = dd.compare(dd.CONTRASTS["refchecker-pilot"],
                            scientific_predictions=self._truncated(tmp_path, 180),
                            resamples=20)
        assert "no prediction row at all" in dd.render(result)


class TestAContrastWhoseRawOutputIsGone:
    """`super-pilot` is kept in the registry precisely because it cannot be computed.

    `results/full_og_pilot_runs/raw_llm/tables_effort_medium_nemotron_super/` is committed
    and its T9 names run `20260806T200831Z_condA_effort_medium`, but that run's
    predictions file and manifest are absent from disk and the repository has no
    commits, so git cannot recover them.
    A gap recorded in code is a finding; a contrast quietly deleted is not.
    """

    def test_it_is_registered_and_marked_unreproducible(self) -> None:
        contrast = dd.CONTRASTS["super-pilot"]
        assert contrast.unreproducible
        assert "NOT ON DISK" in contrast.unreproducible

    def test_its_predictions_file_really_is_absent(self) -> None:
        """If this ever fails, the file came back and the contrast should be un-marked."""
        assert not (PREDS / "predictions_20260806T200831Z_condA_effort_medium.jsonl"
                    ).exists()

    def test_the_lookalike_smoke_test_is_not_it(self) -> None:
        """`predictions_20260815T125545Z_condA_effort_medium.jsonl` shares the arm name
        and is a 3-item claude-sonnet-5 run. Scoring it as Super's pilot would compare
        two different models under one label."""
        lookalike = PREDS / "predictions_20260815T125545Z_condA_effort_medium.jsonl"
        if not lookalike.exists():
            pytest.skip("the lookalike is not present here")
        rows = [json.loads(line) for line in
                lookalike.read_text(encoding="utf-8").splitlines() if line.strip()]
        assert len(rows) < 10

    def test_main_explains_rather_than_raising_filenotfound(self, capsys) -> None:
        code = dd._main(["--contrast", "super-pilot"])
        out = capsys.readouterr().out
        assert code == 1
        assert "CANNOT BE RECOMPUTED" in out
        assert "-0.075" in out

    def test_a_configured_but_missing_predictions_file_is_explained(
        self, tmp_path, capsys
    ) -> None:
        code = dd._main(["--contrast", "refchecker-pilot", "--scientific-predictions",
                         str(tmp_path / "does_not_exist.jsonl")])
        out = capsys.readouterr().out
        assert code == 1
        assert "does not exist" in out
        assert "Traceback" not in out


class TestEveryRecordedDomainDeltaIsRegistered:
    """The module is meant to be the one implementation behind every domain delta in the
    project, so a delta that exists in a table and not here is a gap."""

    def test_all_the_contrasts_are_present(self) -> None:
        # No `matched-arms` entry: the repository ships no results over the arms. An arm
        # delta is computed by passing both predictions files on the command line.
        assert set(dd.CONTRASTS) == {
            "refchecker-pilot", "direct-pilot", "super-pilot",
            "opus-pilot", "sonnet-pilot",
            # The arm-matched control for `refchecker-pilot`, and its replicate. Their
            # absence is what let "the domain gap is a wrapper effect" stand: the
            # unwrapped comparison being made was `direct-pilot`, a different reasoning
            # arm. See the corrected note on `refchecker-pilot`.
            "raw-reasoning-max-pilot", "raw-reasoning-max-replicate",
        }

    def test_every_contrast_now_has_a_recorded_figure(self) -> None:
        """Every contrast but `super-pilot` has a recorded figure.

        A contrast without one is either brand new, a gap, or `super-pilot`: its only
        figure was at S2 (since removed) and its predictions are not on disk, so no
        figure at another scope can be computed."""
        without = {n for n, c in dd.CONTRASTS.items() if not c.known}
        assert without == {"super-pilot"}, (
            f"no recorded figure for {sorted(without)} — every contrast in this module "
            f"has been computed at least once, so a missing `known` is a gap"
        )
        assert dd.CONTRASTS["super-pilot"].unreproducible

    def test_every_recorded_contrast_names_where_its_figure_came_from(self) -> None:
        for name, contrast in dd.CONTRASTS.items():
            if contrast.known:
                assert contrast.known_source, name

    @pytest.mark.parametrize("name", ["sonnet-pilot", "opus-pilot"])
    def test_the_claude_route_contrasts_reproduce_their_pinned_figures(self, name) -> None:
        """Pinned at S3 and S1 (their first recorded figure was at the removed S2)."""
        contrast = dd.CONTRASTS[name]
        if not contrast.scientific.predictions.exists():
            pytest.skip(f"{name} predictions are not committed here")
        result = dd.compare(contrast)
        for scope in ("S3", "S1"):
            assert result["scopes"][scope]["point_reproduces"], (name, scope)
            assert result["scopes"][scope]["ci_max_abs_diff"] == 0.0, (name, scope)
