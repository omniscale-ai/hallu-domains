"""The complete version's two-class grading (``score.SCOPE_TWO_CLASS``), and the
per-label scores (``score.label_scores``).

* supported -> supported; contradicted and not mentioned -> unsupported; a CAP answer on its own
  label (``n`` -> supported, ``y`` -> unsupported), read from ``gold_binary``;
* on rows that have three classes it equals S1 exactly;
* ``select_scope`` still refuses a binary-only row: nothing maps a CAP label onto contradicted or
  not mentioned;
* the per-label parts are the ones macro-F1 averages.
"""

from __future__ import annotations

import math

import pytest

from src import score
from src.parse import PARSE_FAILURE, UNSURE


def _row(i: int, gold3: str | None, pred: str, *, binary: int | None = None, cluster: str | None = None) -> dict:
    if binary is None:
        binary = 0 if gold3 == "supported" else 1
    return {"item_id": f"x:{i}", "gold_3class": gold3, "gold_binary": binary, "pred_3class": pred,
            "cluster_id": cluster or f"c{i}"}


THREE = [_row(0, "supported", "supported"), _row(1, "supported", "not_mentioned"),
         _row(2, "contradicted", "contradicted"), _row(3, "contradicted", "supported"),
         _row(4, "not_mentioned", "not_mentioned"), _row(5, "not_mentioned", "contradicted")]
CAP = [_row(10, None, "supported", binary=0), _row(11, None, "contradicted", binary=1),
       _row(12, None, "not_mentioned", binary=1), _row(13, None, "supported", binary=1)]


def test_the_mapping():
    gold, pred, labels = score.select_two_class(THREE + CAP)
    assert labels == ["0", "1"]
    assert gold == ["0", "0", "1", "1", "1", "1", "0", "1", "1", "1"]
    assert pred == ["0", "1", "1", "0", "1", "1", "0", "1", "1", "0"]


def test_it_equals_s1_on_three_class_rows():
    pairs = [(r["gold_3class"], r["pred_3class"]) for r in THREE]
    assert score.select_two_class(THREE) == score.select_scope(pairs, "S1")
    a = score.score_cell(THREE, scope=score.SCOPE_TWO_CLASS, with_ci=False)
    b = score.score_cell(THREE, scope="S1", with_ci=False)
    for field in ("balanced_accuracy", "macro_f1", "binary_f1", "binary_precision", "binary_recall",
                  "accuracy", "confusion", "support", "n_scored", "n_clusters"):
        assert getattr(a, field) == getattr(b, field), field


def test_cap_rows_are_scored_on_their_own_label():
    cell = score.score_cell(CAP, scope=score.SCOPE_TWO_CLASS, with_ci=False)
    assert cell.n_scored == 4 and cell.support == {"0": 1, "1": 3}
    assert cell.confusion == {"0": {"0": 1, "1": 0}, "1": {"0": 1, "1": 2}}
    assert cell.balanced_accuracy == pytest.approx((1 / 1 + 2 / 3) / 2)


def test_select_scope_still_refuses_a_binary_only_row():
    with pytest.raises(ValueError, match="BINARY-ONLY"):
        score.score_cell(CAP, scope="S1", with_ci=False)


def test_unscored_rows_are_counted_not_graded():
    rows = THREE + [_row(20, None, PARSE_FAILURE, binary=1), _row(21, "supported", UNSURE)]
    cell = score.score_cell(rows, scope=score.SCOPE_TWO_CLASS, with_ci=False)
    assert cell.n == 8 and cell.n_scored == 6 and cell.n_parse_failures == 1 and cell.n_unsure == 1


def test_a_corrupt_row_is_refused():
    with pytest.raises(ValueError, match="does not follow"):
        score.select_two_class([_row(0, "supported", "supported", binary=1)])
    with pytest.raises(ValueError, match="not 0 or 1"):
        score.select_two_class([_row(0, None, "supported", binary=2)])
    with pytest.raises(ValueError, match="no place"):
        score.select_two_class([_row(0, "supported", UNSURE)])


def test_the_interval_resamples_clusters():
    rows = [_row(i, "supported" if i % 3 else "contradicted", "supported", cluster=f"k{i // 4}") for i in range(40)]
    cell = score.score_cell(rows, scope=score.SCOPE_TWO_CLASS, resamples=200)
    assert cell.n_clusters == 10 and "balanced_accuracy" in cell.ci


def test_label_scores_are_the_parts_macro_f1_averages():
    for scope, rows in (("S3", THREE), (score.SCOPE_TWO_CLASS, THREE + CAP)):
        cell = score.score_cell(rows, scope=scope, with_ci=False)
        parts = score.label_scores(cell)
        with_support = [v["f1"] for v in parts.values() if v["support"]]
        assert sum(with_support) / len(with_support) == pytest.approx(cell.macro_f1)
        assert sum(v["support"] for v in parts.values()) == cell.n_scored


def test_label_scores_mark_an_undefined_precision_or_recall():
    rows = [_row(0, "supported", "supported"), _row(1, "contradicted", "supported")]
    parts = score.label_scores(score.score_cell(rows, scope="S3", with_ci=False))
    assert math.isnan(parts["contradicted"]["precision"]) and parts["contradicted"]["f1"] == 0.0
    assert math.isnan(parts["not_mentioned"]["recall"]) and parts["not_mentioned"]["support"] == 0
