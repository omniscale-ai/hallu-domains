"""T11 — plain accuracy, read directly off the sheet.

T11 exists because "how often was it right" deserves a direct answer, and every other
table answers a more careful question instead. That makes it the table most likely to be
quoted out of context, so the things pinned here are the ones that stop it misleading:

* the **trivial baseline** must be computed from the gold labels actually present, not
  assumed from the balanced pilot — on the census the classes are not balanced;
* the warning mark in the baseline cell must fire exactly when a majority-class guesser already clears 50%, because
  that is when a percentage flatters;
* parse failures must leave **both** the numerator and the denominator.

One check runs against the frozen `items_pilot.jsonl` and the committed direct-run
predictions, so the numbers in the table are tied to real data rather than to fixtures.
No network, no dataset load.
"""

from __future__ import annotations

import re
from pathlib import Path

import pytest

from src.parse import PARSE_FAILURE
from src.report import (
    _SCOPE_EXPLAINER,
    _majority_baseline,
    join_predictions,
    table_t1,
    table_t11,
)

REPO_ROOT = Path(__file__).resolve().parents[1]
ITEMS_PILOT = REPO_ROOT / "items" / "items_pilot.jsonl"
PREDS_DIRECT = (REPO_ROOT / "results" / "predictions"
                / "predictions_20260802T172009Z_condA_direct.jsonl")


def _row(*, gold: str, pred: str | None, benchmark: str = "climatecheck",
         cluster: str = "c0", domain: str = "scientific") -> dict:
    return {
        "item_id": f"{benchmark}:{cluster}:{gold}:{pred}",
        "benchmark": benchmark,
        "domain": domain,
        "cluster_id": f"{benchmark}:{cluster}",
        "gold_3class": gold,
        "pred_3class": pred,
        "evidence_chars": 1200,
        "strata": {},
    }


def _rows(spec: dict[tuple[str, str | None], int], **kw) -> list[dict]:
    return [
        _row(gold=g, pred=p, cluster=f"c{i}{j}", **kw)
        for i, ((g, p), n) in enumerate(spec.items())
        for j in range(n)
    ]


def _cell(table: str, row_label: str, column: int) -> str:
    """Pull one cell out of the rendered markdown, by row label and 0-based column.

    Returns the first match, which is always the main table — the lift table repeats the
    same row labels further down. Use ``column=-1`` for the baseline, so the lookup does
    not break when the number of benchmark columns changes.
    """
    for line in table.splitlines():
        if line.startswith("|") and row_label in line:
            parts = [c.strip() for c in line.strip("|").split("|")]
            return parts[column]
    raise AssertionError(f"no row matching {row_label!r}")


# =================================================================================
# the baseline itself
# =================================================================================


def test_baseline_is_the_majority_class_share() -> None:
    assert _majority_baseline(["a", "a", "a", "b"]) == 0.75


def test_baseline_of_a_balanced_binary_split_is_a_half() -> None:
    assert _majority_baseline(["a"] * 50 + ["b"] * 50) == 0.5


def test_baseline_of_nothing_is_none_not_zero() -> None:
    """0.0 would render as a real baseline of zero and read as "anything beats this"."""
    assert _majority_baseline([]) is None


# =================================================================================
# the numbers in the table
# =================================================================================


def test_accuracy_and_denominator_are_exact() -> None:
    """40 of 60 correct at S3, and the denominator is stated so it can be checked."""
    rows = _rows({
        ("supported", "supported"): 20,
        ("contradicted", "contradicted"): 20,
        ("not_mentioned", "supported"): 20,
    })
    table = table_t11(rows)
    assert "66.7%  (40/60)" in _cell(table, "3-class exact match", 1)


def test_no_row_drops_the_silent_gold_items() -> None:
    """Every row's denominator keeps the silent-gold items (50 of 50), and there is no row
    that drops them (the removed S2, "dropping the silent class")."""
    rows = _rows({
        ("supported", "supported"): 10,
        ("contradicted", "contradicted"): 10,
        ("not_mentioned", "not_mentioned"): 30,
    })
    table = table_t11(rows)
    assert "(50/50)" in _cell(table, "3-class exact match", 1)
    assert "(50/50)" in _cell(table, "grounded vs not", 1)
    assert 'dropping the "silent" class' not in table


def test_s1_collapses_contradicted_and_not_mentioned_together() -> None:
    """Predicting `not_mentioned` on a `contradicted` item is correct at S1."""
    rows = _rows({("contradicted", "not_mentioned"): 10})
    assert "100.0%  (10/10)" in _cell(table_t11(rows), "grounded vs not", 1)


def test_the_same_prediction_is_wrong_at_s3() -> None:
    rows = _rows({("contradicted", "not_mentioned"): 10})
    assert "0.0%  (0/10)" in _cell(table_t11(rows), "3-class exact match", 1)


def test_lift_is_accuracy_minus_baseline() -> None:
    rows = _rows({
        ("supported", "supported"): 30,
        ("contradicted", "supported"): 10,
    })
    # S3: 30/40 = 75.0%; baseline = 30/40 = 75.0% -> lift 0.0 pp
    table = table_t11(rows)
    lift_section = table.split("Lift over the trivial baseline")[1]
    assert "+0.0 pp" in lift_section


# =================================================================================
# the warning — the thing that stops the table misleading
# =================================================================================


def test_warning_fires_when_a_guesser_clears_half() -> None:
    """The pilot's S1 gold is 100 grounded / 200 not — 66.7% for reading nothing."""
    rows = _rows({
        ("supported", "supported"): 100,
        ("contradicted", "contradicted"): 100,
        ("not_mentioned", "not_mentioned"): 100,
    })
    table = table_t11(rows)
    assert "⚠️" in _cell(table, "grounded vs not", -1)
    assert "never reads anything" in table


def test_warning_does_not_fire_on_a_balanced_scope() -> None:
    """At S3 the pilot is 100/100/100, so a 33% baseline is not flattery and must not be
    flagged."""
    rows = _rows({
        ("supported", "supported"): 100,
        ("contradicted", "contradicted"): 100,
        ("not_mentioned", "not_mentioned"): 100,
    })
    table = table_t11(rows)
    assert "⚠️" not in _cell(table, "3-class exact match", -1)


def test_differing_baselines_are_shown_per_benchmark() -> None:
    """On the census the two benchmarks are not balanced alike; one number would lie."""
    rows = (
        _rows({("supported", "supported"): 50, ("contradicted", "contradicted"): 50},
              benchmark="climatecheck")
        + _rows({("supported", "supported"): 90, ("contradicted", "contradicted"): 10},
                benchmark="triviaplus", domain="general")
    )
    cell = _cell(table_t11(rows), "3-class exact match", -1)
    assert "/" in cell, f"expected both baselines, got {cell!r}"


# =================================================================================
# parse failures
# =================================================================================


def test_parse_failures_leave_both_numerator_and_denominator() -> None:
    rows = _rows({("supported", "supported"): 10, ("supported", PARSE_FAILURE): 5})
    assert "100.0%  (10/10)" in _cell(table_t11(rows), "3-class exact match", 1)


def test_parse_failure_rate_is_still_reported() -> None:
    """Excluded from the metric, but never hidden."""
    rows = _rows({("supported", "supported"): 10, ("supported", PARSE_FAILURE): 5})
    assert "Parse failures are excluded" in table_t11(rows)
    assert "5/15" in table_t11(rows)


# =================================================================================
# the scope explainer
# =================================================================================


@pytest.mark.parametrize("scope", ["S1", "S3"])
def test_explainer_defines_every_scope(scope: str) -> None:
    assert f"**{scope}**" in _SCOPE_EXPLAINER


def test_explainer_says_s2_is_gone_and_names_the_headline() -> None:
    """No S2 row, a line saying why, and S3's balanced accuracy as the headline."""
    assert "**S2**" not in _SCOPE_EXPLAINER
    assert "There is no S2" in _SCOPE_EXPLAINER
    assert "S3's balanced accuracy is the headline" in _SCOPE_EXPLAINER


def test_explainer_appears_in_the_scope_split_tables() -> None:
    rows = _rows({("supported", "supported"): 10, ("contradicted", "contradicted"): 10})
    assert "What S1 and S3 mean" in table_t1(rows, resamples=50, balanced=False)
    assert "What S1 and S3 mean" in table_t11(rows)


def test_t11_says_it_is_not_the_headline() -> None:
    """It is the most quotable table here; it must carry its own caveat."""
    table = table_t11(_rows({("supported", "supported"): 10}))
    assert "not the headline" in table.lower()
    assert "balanced accuracy" in table


# =================================================================================
# against the real committed run
# =================================================================================


@pytest.mark.skipif(not PREDS_DIRECT.exists(), reason="direct-run predictions absent")
def test_matches_the_frozen_direct_run() -> None:
    """The published 600-item numbers, recomputed here rather than trusted."""
    rows = join_predictions(ITEMS_PILOT, PREDS_DIRECT)
    table = table_t11(rows, balanced=True)
    assert "58.3%  (175/300)" in _cell(table, "3-class exact match", 1)
    assert "57.3%  (172/300)" in _cell(table, "3-class exact match", 2)
    assert "76.0%  (228/300)" in _cell(table, "grounded vs not", 1)
    assert "72.0%  (216/300)" in _cell(table, "grounded vs not", 2)
    assert 'dropping the "silent" class' not in table     # S2's row is removed
    assert re.search(r"66\.7%\s*⚠️", _cell(table, "grounded vs not", -1))


@pytest.mark.skipif(not PREDS_DIRECT.exists(), reason="direct-run predictions absent")
def test_binary_lift_is_small_and_visible() -> None:
    """The finding the warning mark exists for: S1's 76% is only ~9 pp of actual skill."""
    rows = join_predictions(ITEMS_PILOT, PREDS_DIRECT)
    lift = table_t11(rows).split("Lift over the trivial baseline")[1]
    assert "+9.3 pp" in lift and "+5.3 pp" in lift
