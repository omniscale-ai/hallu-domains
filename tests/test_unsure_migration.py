"""`analysis/unsure_migration.py` — the arithmetic, on a set whose answer is planted.

Every figure here is checked against a fact built into the fixture, not against the
module's own output. The point of a planted set is that a plausible-but-wrong
implementation fails: several of the assertions below are deliberately the *unflattering*
answer, because a module built to look for a scapegoat effect is exactly the kind that
would find one where there is none.

Small `resamples` throughout. These test the arithmetic and the plumbing, never the
interval widths — the real run uses the bootstrap's 10,000.
"""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from analysis.unsure_migration import (
    compare, exact_binomial_two_sided, render,
)
from src.parse import UNSURE

#: The original pilot's two Nemotron runs (the run and its re-ask) are not in every copy of the repository; the tests
#: on them skip there.
_ROOT = Path(__file__).resolve().parents[1]
needs_original_pilot = pytest.mark.skipif(
    not all((_ROOT / p).is_file() for p in (
        "items/items_pilot.jsonl",
        "results/predictions/predictions_20260804T204759Z_condA_reasoning_max.jsonl",
        "results/predictions/predictions_20260815T131025Z_condA_reasoning_max.jsonl")),
    reason="the original pilot's Nemotron runs are not in this copy of the repository")


def _write(path: Path, rows: list[dict]) -> Path:
    path.write_text("\n".join(json.dumps(r, sort_keys=True) for r in rows) + "\n",
                    encoding="utf-8")
    return path


@pytest.fixture(scope="module")
def scenario(tmp_path_factory: pytest.TempPathFactory) -> tuple[Path, Path, Path, Path]:
    """30 items over 30 clusters, with the answer planted:

    * items 0-9   gold `not_mentioned`, 500 chars  — baseline right, `UN` says `unsure`
    * items 10-19 gold `supported`,   1,500 chars  — both runs right
    * items 20-29 gold `contradicted`, 3,000 chars — both runs right

    So:
    * the abstention rate is 10/30, and **every** abstention comes from an item the
      baseline called `not_mentioned` — a scapegoat share of 100% against a baseline
      `not_mentioned` rate of 10/30, i.e. an excess of +66.7 pp and a ratio of 3.0x;
    * the baseline was **100% correct on the flagged items**, which is the
      "abstaining on items it could in fact do" case. The module must report parity and
      must not flatter the fourth option;
    * the replicate flips 3 of the contradicted items, planting a **10% noise floor**.

    Module-scoped, like ``result`` below: built and scored once, not once per test.
    Tests must only read these files — write any variant to their own ``tmp_path``.
    """
    tmp_path = tmp_path_factory.mktemp("unsure_scenario")
    items: list[dict] = []
    base: list[dict] = []
    rep: list[dict] = []
    un_rows: list[dict] = []
    for i in range(30):
        if i < 10:
            gold, chars = "not_mentioned", 500
        elif i < 20:
            gold, chars = "supported", 1_500
        else:
            gold, chars = "contradicted", 3_000
        item_id = f"climatecheck:test:claim{i:04d}:abs{i:04d}"
        cluster = f"climatecheck:claim{i:04d}"
        items.append({
            "item_id": item_id, "benchmark": "climatecheck", "domain": "scientific",
            "task_type": "claim_verification", "cluster_id": cluster,
            "gold_3class": gold, "gold_binary": 0 if gold == "supported" else 1,
            "gold_label_source": "synthetic", "strata": {},
            "evidence_chars": chars, "candidate_chars": 50, "sample_weight": 1.0,
        })

        def _row(pred: str, condition: str) -> dict:
            return {"item_id": item_id, "benchmark": "climatecheck",
                    "cluster_id": cluster, "gold_3class": gold, "pred_3class": pred,
                    "parse_status": "tool_call", "failure_kind": None,
                    "prompt_condition": condition, "sub_condition": "reasoning_max"}

        base.append(_row(gold, "A"))
        rep.append(_row("not_mentioned" if 20 <= i < 23 else gold, "A"))
        un_rows.append(_row(UNSURE if i < 10 else gold, "UN"))

    return (
        _write(tmp_path / "items.jsonl", items),
        _write(tmp_path / "predictions_20260101T000000Z_condA_reasoning_max.jsonl", base),
        _write(tmp_path / "predictions_20260102T000000Z_condA_reasoning_max.jsonl", rep),
        _write(tmp_path / "predictions_20260103T000000Z_condUN_reasoning_max.jsonl",
               un_rows),
    )


@pytest.fixture(scope="module")
def result(scenario) -> dict:
    """Shared by every test in the module, so no test may mutate it."""
    items, base, rep, un_path = scenario
    return compare(items_path=items, baseline_path=base, replicate_path=rep,
                   unsure_path=un_path, resamples=200)


class TestTheThreeBuckets:

    def test_they_are_counted_separately_and_account_for_every_item(
        self, result
    ) -> None:
        acc = result["accounting"]
        assert acc["n_items"] == 30
        assert acc["un_declared_unsure"] == 10
        assert acc["un_scored"] == 20
        assert acc["un_parse_failures"] == 0
        assert (acc["un_scored"] + acc["un_declared_unsure"]
                + acc["un_parse_failures"] == acc["n_items"])


class TestTheNoiseFloor:
    """The number every migration figure has to be read against."""

    def test_it_is_the_planted_ten_percent(self, result) -> None:
        floor = result["noise_floor"]["pooled"]
        assert floor["n_both_scored"] == 30
        assert floor["n_flipped"] == 3
        assert floor["flip_rate"] == pytest.approx(0.1)
        assert floor["agreement"] == pytest.approx(0.9)

    def test_kappa_is_reported_beside_the_raw_rate(self, result) -> None:
        """Raw agreement flatters a skewed label distribution; κ is why it is there."""
        floor = result["noise_floor"]["pooled"]
        assert floor["cohens_kappa"] is not None
        assert 0.0 < floor["cohens_kappa"] < 1.0

    @needs_original_pilot
    def test_it_is_computed_from_the_two_committed_baselines_not_quoted(self) -> None:
        """The floor is re-derived from the two runs rather than carried over from an earlier
        record. This pins the two default paths so a stale
        constant cannot creep in."""
        from analysis.unsure_migration import BASELINE, REPLICATE

        assert BASELINE.name == (
            "predictions_20260804T204759Z_condA_reasoning_max.jsonl")
        assert REPLICATE.name == (
            "predictions_20260815T131025Z_condA_reasoning_max.jsonl")
        assert BASELINE.exists() and REPLICATE.exists()


class TestTheMigrationMatrix:

    def test_every_abstention_lands_in_the_right_row(self, result) -> None:
        pooled = result["migration"]["pooled"]
        assert pooled["n_paired"] == 30
        assert pooled["n_to_unsure"] == 10
        nm = pooled["rows"]["not_mentioned"]
        assert nm["n"] == 10
        assert nm["counts"][UNSURE] == 10
        assert nm["row_pct"][UNSURE] == pytest.approx(1.0)
        assert pooled["rows"]["supported"]["counts"][UNSURE] == 0
        assert pooled["rows"]["contradicted"]["counts"][UNSURE] == 0

    def test_the_columns_are_the_four_values_and_the_rows_the_three(
        self, result
    ) -> None:
        """Rows are the baseline's three verdicts — it had no fourth option. Columns
        are `UN`'s four. Squaring the matrix would imply the baseline could abstain."""
        pooled = result["migration"]["pooled"]
        assert set(pooled["rows"]) == {"supported", "contradicted", "not_mentioned"}
        for cell in pooled["rows"].values():
            assert set(cell["counts"]) == {
                "supported", "contradicted", "not_mentioned", UNSURE}

    def test_moved_counts_the_abstentions_as_movement(self, result) -> None:
        assert result["migration"]["pooled"]["n_moved"] == 10
        assert result["migration"]["pooled"]["moved_rate"] == pytest.approx(10 / 30)


class TestTheScapegoatTest:

    def test_the_excess_is_the_planted_value(self, result) -> None:
        block = result["scapegoat"]["pooled"]
        assert block["n_flagged_unsure"] == 10
        assert block["baseline_nm_among_flagged"] == pytest.approx(1.0)
        assert block["baseline_nm_rate_overall"] == pytest.approx(10 / 30)
        assert block["excess_pp"] == pytest.approx(200 / 3, abs=0.01)
        assert block["ratio"] == pytest.approx(3.0)

    def test_the_null_is_the_baselines_own_rate_not_one_third(self, result) -> None:
        """The null has to be measured, not assumed. On the pilot the two happen to
        coincide because it is balanced by construction; on the census they would not,
        and a hard-coded 1/3 would be wrong there without failing anywhere."""
        block = result["scapegoat"]["pooled"]
        assert block["baseline_nm_rate_overall"] == pytest.approx(
            10 / 30), "must be derived from the baseline's own verdicts"

    def test_it_says_where_the_flagged_items_came_from(self, result) -> None:
        assert result["scapegoat"]["pooled"]["flagged_by_baseline_verdict"] == {
            "supported": 0, "contradicted": 0, "not_mentioned": 10}

    def test_the_interval_is_a_cluster_bootstrap_and_the_binomial_is_secondary(
        self, result
    ) -> None:
        block = result["scapegoat"]["pooled"]
        assert "excess_ci_pp" in block
        assert "excludes_zero" in block
        assert "exact_binomial_p_ignoring_clusters" in block, (
            "the binomial must be present AND named for what it ignores")


class TestWasTheBaselineWrongThere:

    def test_it_reports_parity_rather_than_flattering_the_fourth_option(
        self, result
    ) -> None:
        """The planted case is a baseline that was 100% right on exactly the items the
        `UN` run abstained on. A module that found a scapegoat effect here would be
        wrong, and this is the assertion that catches it."""
        block = result["baseline_accuracy_split"]["pooled"]
        assert block["n_flagged"] == 10
        assert block["n_unflagged"] == 20
        assert block["baseline_accuracy_on_flagged"] == pytest.approx(1.0)
        assert block["baseline_accuracy_on_unflagged"] == pytest.approx(1.0)
        assert block["difference_ci_pp"]["point"] == pytest.approx(0.0)

    def test_chance_is_stated_beside_it(self, result) -> None:
        assert result["baseline_accuracy_split"]["pooled"]["chance_3class"] == (
            pytest.approx(1 / 3))


class TestTheAccuracySection:

    def test_the_remainder_excludes_the_abstentions(self, result) -> None:
        pooled = result["accuracy"]["pooled"]
        assert pooled["n_group"] == 30
        assert pooled["n_remainder"] == 20
        assert pooled["n_left_by_unsure"] == 10

    def test_unsure_never_enters_a_metric_denominator(self, result) -> None:
        """The load-bearing one. `n` on the `UN` side is the remainder at every
        scope, and `score_cell` sees no `unsure` row at all because the remainder has
        already removed them."""
        for scope in ("S1", "S3"):
            cell = result["accuracy"]["pooled"]["scopes"][scope][
                "unsure_run_on_remainder"]
            assert cell["n"] == 20, scope
            assert cell["n_unsure"] == 0, scope
            assert cell["n_parse_failures"] == 0, scope

    def test_all_three_figures_are_emitted(self, result) -> None:
        """Three, not two. Without `baseline_on_remainder` there is no way to tell an
        improvement from the hard items having left."""
        for scope in ("S1", "S3"):
            sc = result["accuracy"]["pooled"]["scopes"][scope]
            assert "unsure_run_on_remainder" in sc
            assert "baseline_on_remainder" in sc
            assert "baseline_on_full_set" in sc
            assert "selection_effect_pp" in sc

    def test_the_selection_effect_is_zero_on_a_perfect_baseline(self, result) -> None:
        """Planted: the baseline is 100% correct everywhere, so removing any subset
        cannot change its accuracy. A module that computed the selection effect from the
        wrong denominator would report a non-zero number here."""
        for scope in ("S1", "S3"):
            sc = result["accuracy"]["pooled"]["scopes"][scope]
            assert sc["baseline_on_full_set"]["balanced_accuracy"] == pytest.approx(1.0)
            assert sc["baseline_on_remainder"]["balanced_accuracy"] == pytest.approx(1.0)
            assert sc["selection_effect_pp"] == pytest.approx(0.0), scope

    def test_the_paired_delta_is_zero_when_both_runs_agree_on_the_remainder(
        self, result
    ) -> None:
        """On the remainder the two runs gave identical verdicts by construction, so the
        paired delta must be exactly 0 — and the 2x2 must be 0 fixed / 0 broke."""
        for scope in ("S1", "S3"):
            delta = result["accuracy"]["pooled"]["scopes"][scope]["paired_delta_pp"]
            assert delta["point"] == pytest.approx(0.0), scope
        mc = result["accuracy"]["pooled"]["scopes"]["S3"]["mcnemar_3class"]
        assert (mc["fixed"], mc["broke"], mc["net"]) == (0, 0, 0)
        assert mc["p_value"] == pytest.approx(1.0)


class TestTheBreakdown:

    def test_by_gold_class(self, result) -> None:
        by_class = result["unsure_breakdown"]["by_gold_class"]["pooled"]
        assert by_class["not_mentioned"] == {"n": 10, "n_unsure": 10,
                                             "unsure_rate": 1.0}
        assert by_class["supported"]["n_unsure"] == 0
        assert by_class["contradicted"]["n_unsure"] == 0

    def test_by_length_band(self, result) -> None:
        bands = result["unsure_breakdown"]["by_length_band"]["pooled"]
        assert bands["<1K"]["n_unsure"] == 10
        assert bands["1K-2.5K"]["n_unsure"] == 0
        assert bands["2.5K-5K"]["n_unsure"] == 0

    def test_the_crossed_cells_carry_n_beside_every_rate(self, result) -> None:
        """600 items over benchmark x class x band is thin by construction. A rate
        without its `n` beside it is unreadable, so every cell carries both."""
        crossed = result["unsure_breakdown"]["crossed"]["pooled"]
        for label, bands in crossed.items():
            for band, cell in bands.items():
                assert set(cell) == {"n", "n_unsure", "unsure_rate"}, (label, band)

    def test_the_denominator_is_items_the_run_answered(self, result) -> None:
        pooled = result["unsure_breakdown"]["by_benchmark"]["pooled"]
        assert pooled["n"] == 30
        assert pooled["unsure_rate"] == pytest.approx(10 / 30)


class TestItRefusesRatherThanScoringAPartialJoin:

    def test_a_short_unsure_file_is_refused(self, scenario, tmp_path: Path) -> None:
        items, base, rep, un_path = scenario
        partial = tmp_path / "predictions_partial.jsonl"
        lines = un_path.read_text(encoding="utf-8").splitlines()[:20]
        partial.write_text("\n".join(lines) + "\n", encoding="utf-8")
        with pytest.raises(ValueError, match="partial join"):
            compare(items_path=items, baseline_path=base, replicate_path=rep,
                    unsure_path=partial, resamples=50)

    def test_the_message_names_the_resume_trap(self, scenario, tmp_path: Path) -> None:
        """Every resume mints a new predictions file holding every item finished
        so far, so a short file is far more likely to be a superseded leg than a real
        shortfall. The message has to say so, or the reader debugs the wrong thing."""
        items, base, rep, un_path = scenario
        partial = tmp_path / "predictions_partial.jsonl"
        partial.write_text(
            un_path.read_text(encoding="utf-8").splitlines()[0] + "\n",
            encoding="utf-8")
        with pytest.raises(ValueError, match="NEWEST"):
            compare(items_path=items, baseline_path=base, replicate_path=rep,
                    unsure_path=partial, resamples=50)

    def test_an_unknown_item_id_is_refused(self, scenario, tmp_path: Path) -> None:
        items, base, rep, un_path = scenario
        rows = [json.loads(line) for line
                in un_path.read_text(encoding="utf-8").splitlines()]
        rows[0]["item_id"] = "climatecheck:test:claim9999:abs9999"
        bad = _write(tmp_path / "predictions_bad.jsonl", rows)
        with pytest.raises(ValueError, match="absent from"):
            compare(items_path=items, baseline_path=base, replicate_path=rep,
                    unsure_path=bad, resamples=50)


class TestTheRender:

    def test_it_names_the_floor_the_scapegoat_and_the_selection_effect(
        self, result
    ) -> None:
        text = render(result)
        assert "noise floor" in text
        assert "scapegoat" in text.lower()
        assert "selection effect" in text
        assert "not a like-for-like" in text

    def test_it_says_the_migration_is_the_deliverable_not_the_BA(self, result) -> None:
        """The migration is the deliverable, not the BA: the thing a reader is most likely to get wrong."""
        text = render(result)
        assert "The migration is the finding" in text

    def test_it_states_the_three_buckets_are_never_summed(self, result) -> None:
        text = render(result)
        assert "Never summed" in text
        assert "not a parse failure" in text


class TestTheExactBinomial:

    def test_a_fair_result_is_not_significant(self) -> None:
        assert exact_binomial_two_sided(5, 10, 0.5) == pytest.approx(1.0)

    def test_an_extreme_result_is(self) -> None:
        assert exact_binomial_two_sided(10, 10, 0.5) < 0.01
        assert exact_binomial_two_sided(10, 10, 1 / 3) < 0.001

    def test_it_returns_nan_rather_than_a_number_it_cannot_compute(self) -> None:
        import math

        assert math.isnan(exact_binomial_two_sided(0, 0, 0.5))
        assert math.isnan(exact_binomial_two_sided(1, 5, 0.0))
        assert math.isnan(exact_binomial_two_sided(1, 5, 1.0))
