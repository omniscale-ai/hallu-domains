"""The final benchmark's post-stratified cluster bootstrap (``src/post_stratified_bootstrap.py``).

* every redraw gives every box (arm x gold label x length band) back its real count, so the label totals do too;
* a group (claim, document, article, paper) always comes in whole: the weighted matrix of a redraw equals the one
  built by listing each drawn group's statements that many times and weighting them per box;
* a box with fewer than MIN_GROUPS groups merges into the next band (the last one backward), and a box still empty
  in some redraw joins its neighbour for that redraw only;
* TRIVIA+ and CovidQA statements are grouped by document, and a row with no document stops;
* two identical runs differ by exactly 0, and the real Sonnet 5.5 run's numbers are pinned (regression).
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest

from src import post_stratified_bootstrap as SB
from src.weighted_scores import draw

#: The whole full-benchmark runs these tests read are not in every copy of the repository: a copy may hold only a
#: run's rows for the evaluation subset, and then the run's manifest says so ("published_rows"). The tests that need
#: the whole runs skip unless every one of them is whole.
_FULL_RUN_IDS = ("20261013T235118Z_condAN_effort_high", "20261014T040201Z_condAN_effort_high",
                 "20261014T040709Z_condAN_effort_high", "20261014T042818Z_condAN_effort_high",
                 "20261015T013154Z_condRC_effort_high", "20261015T035201Z_condRC_effort_high",
                 "20261015T040127Z_condRC_effort_high", "20261015T044639Z_condRC_effort_high")


def _whole_run(run_id: str) -> bool:
    import json as _json

    root = Path(__file__).resolve().parents[1]
    manifest = root / "manifest" / f"{run_id}.json"
    return ((root / "results" / "predictions" / f"predictions_{run_id}.jsonl").is_file() and manifest.is_file()
            and "published_rows" not in _json.loads(manifest.read_text(encoding="utf-8")))


needs_full_runs = pytest.mark.skipif(not all(_whole_run(r) for r in _FULL_RUN_IDS),
                                     reason="the whole full-benchmark runs are not in this copy of the repository")

#: Plain Sonnet 5.5's full-set run alone: some copies of the repository publish it whole and the other full-set runs
#: only in part, so the tests that read only this run need only this run whole.
needs_sonnet_full_run = pytest.mark.skipif(
    not all(_whole_run(r) for r in ("20261014T040709Z_condAN_effort_high", "20261014T042818Z_condAN_effort_high")),
    reason="plain Sonnet 5.5's whole full-set run is not in this copy of the repository")

REPO = Path(__file__).resolve().parents[1]
BANDS = ("<1K", "1K-2.5K", "2.5K-5K", "5K-12K", "12K-20K", ">=20K")


def _row(item_id: str, cluster: str, band: str, *, arm: str = "scientific", source: str = "climatecheck_test",
         document: str | None = None) -> dict:
    row = {"item_id": item_id, "cluster_id": cluster, "strata": {"arm": arm, "arm_band": band, "arm_source": source}}
    if document is not None:
        row["evidence_sha256"] = document
    return row


def _synthetic(seed: int = 3, n_groups: int = 60) -> tuple[list[dict], np.ndarray, np.ndarray]:
    """Groups of 1-4 statements, labels and bands mixed inside a group, about 70% answered right."""
    rng = np.random.default_rng(seed)
    rows, gold, pred = [], [], []
    for c in range(n_groups):
        for j in range(int(rng.integers(1, 5))):
            g = int(rng.integers(0, 3))
            rows.append(_row(f"s{c}-{j}", f"claim{c}", BANDS[int(rng.integers(0, 4))]))
            gold.append(g)
            pred.append(g if rng.random() < 0.7 else int(rng.integers(0, 3)))
    return rows, np.asarray(gold), np.asarray(pred)


def test_every_redraw_gives_every_box_its_real_count():
    rows, gold, pred = _synthetic()
    side = SB.build_side(gold, {"pred": pred}, 3, rows)
    rng = np.random.default_rng(7)
    mults = np.stack([draw(rng, len(side.groups)) for _ in range(200)]).astype(float)
    x = (mults @ side.counts["pred"]).reshape(len(mults), side.boxes.n, 3)
    w = SB._weights(side.boxes, x.sum(axis=2))
    full = np.isfinite(side.boxes.target / x.sum(axis=2)).all(axis=1)       # redraws with no empty box
    assert full.sum() > 150
    assert np.allclose((x.sum(axis=2) * w)[full], side.boxes.target)
    mats = side.matrices(mults, "pred")
    real_labels = np.bincount(gold, minlength=3)
    assert np.allclose(mats[full].sum(axis=2), real_labels)                    # label totals restored too


def test_a_group_comes_in_whole():
    """Built by hand: list every drawn group's statements as often as it was drawn, weight each by its box's real /
    redrawn count, add up gold x answer. The module's matrix must be exactly that."""
    rows, gold, pred = _synthetic(seed=11, n_groups=40)
    side = SB.build_side(gold, {"pred": pred}, 3, rows)
    rng = np.random.default_rng(5)
    for _ in range(20):
        mult = draw(rng, len(side.groups))
        listed = [i for g, members in enumerate(side.groups) for _ in range(mult[g]) for i in members]
        redrawn = np.bincount(side.boxes.of_row[listed], minlength=side.boxes.n).astype(float)
        weights = SB._collapse(side.boxes, redrawn) if (redrawn == 0).any() else side.boxes.target / redrawn
        want = np.zeros((3, 3))
        for i in listed:
            want[gold[i], pred[i]] += weights[side.boxes.of_row[i]]
        got = side.matrices(mult[None, :].astype(float), "pred")[0]
        assert np.allclose(got, want)


def test_drawing_every_group_once_gives_the_real_matrix():
    rows, gold, pred = _synthetic()
    side = SB.build_side(gold, {"pred": pred}, 3, rows)
    got = side.matrices(np.ones((1, len(side.groups))), "pred")[0]
    assert np.allclose(got, side.point["pred"])
    assert np.array_equal(side.point["pred"], np.bincount(gold * 3 + pred, minlength=9).reshape(3, 3))


def test_a_small_box_merges_into_the_next_band():
    """One label: 6, 5, 3 and 9 groups in four bands, at least 10 per box: (6 + 5) and (3 + 9). A trailing box short
    of 10 merges backward."""
    rows, keys = [], []
    for band, n in zip(BANDS, (6, 5, 3, 9)):
        for c in range(n):
            rows.append(_row(f"{band}-{c}", f"{band}-claim{c}", band))
            keys.append(f"{band}-claim{c}")
    boxes = SB.make_boxes(np.zeros(len(rows), dtype=np.int64), 1, rows, keys)
    assert boxes.target.tolist() == [11.0, 12.0]
    trailing = rows[:6 + 5 + 3]                 # 6, 5, 3: (6 + 5) then 3 alone, merged backward
    boxes = SB.make_boxes(np.zeros(len(trailing), dtype=np.int64), 1, trailing, keys[:len(trailing)])
    assert boxes.target.tolist() == [14.0]


def test_a_box_counts_groups_not_statements():
    """Twelve statements from two claims are still two groups: merged with the next band."""
    rows = [_row(f"a{j}", "claimA" if j < 6 else "claimB", "<1K") for j in range(12)]
    rows += [_row(f"b{j}", f"claimB{j}", "1K-2.5K") for j in range(10)]
    boxes = SB.make_boxes(np.zeros(len(rows), dtype=np.int64), 1, rows, [r["cluster_id"] for r in rows])
    assert boxes.target.tolist() == [22.0]


def test_an_empty_box_joins_its_neighbour_for_that_redraw():
    boxes = SB.Boxes(of_row=np.zeros(1, dtype=np.int64), label=np.zeros(3, dtype=np.int64),
                     target=np.array([10.0, 20.0, 30.0]), series=(np.array([0, 1, 2]),), onehot=np.ones((3, 1)))
    assert SB._collapse(boxes, np.array([0.0, 25.0, 30.0])).tolist() == pytest.approx([1.2, 1.2, 1.0])
    assert SB._collapse(boxes, np.array([5.0, 0.0, 0.0])).tolist() == pytest.approx([12.0, 12.0, 12.0])
    assert SB._collapse(boxes, np.zeros(3)).tolist() == [0.0, 0.0, 0.0]        # a label empty in this redraw
    full = np.array([[5.0, 25.0, 30.0]])
    assert SB._weights(boxes, full)[0].tolist() == pytest.approx([2.0, 0.8, 1.0])


def test_triviaplus_and_covidqa_are_grouped_by_document():
    assert SB.group_key(_row("t1", "triviaplus:resp1", "<1K", source="triviaplus_general", document="abc")) == \
        "document:abc"
    assert SB.group_key(_row("c1", "triviaplus:resp2", "<1K", source="covidqa", document="abc")) == "document:abc"
    assert SB.group_key(_row("x1", "climatecheck:claim0001.0", "<1K")) == "climatecheck:claim0001.0"
    with pytest.raises(SB.PostStratifiedBootstrapError, match="needs evidence_sha256"):
        SB.group_key(_row("t2", "triviaplus:resp3", "<1K", source="triviaplus_general"))
    with pytest.raises(SB.PostStratifiedBootstrapError, match="not in the text digests"):
        SB.attach_documents([_row("not-a-real-id", "x", "<1K", source="covidqa")])


def test_attach_documents_reads_the_committed_digests():
    from src import final_benchmark as FB

    digests = FB.read_text_digests()
    row = next(r for r in FB.complete_items()["general"] if r["strata"]["arm_source"] == "triviaplus_general")
    (attached,) = SB.attach_documents([row])
    assert attached["evidence_sha256"] == digests[row["item_id"]]["evidence_sha256"]
    assert "evidence_sha256" not in row                                          # the frozen record is not edited


def test_identical_runs_differ_by_exactly_zero():
    from src.score import _balanced_accuracy

    rows, gold, pred = _synthetic()
    side = SB.build_side(gold, {"a": pred, "b": pred.copy()}, 3, rows)
    res = SB.paired(side, _balanced_accuracy, names=("a", "b"), resamples=100)
    assert (res["point"], res["lo"], res["hi"], res["p"]) == (0.0, 0.0, 0.0, 1.0)


@needs_sonnet_full_run
def test_the_real_sonnet55_run_is_pinned():
    """Regression: plain Sonnet 5.5 on the final benchmark (run 1), the domain gaps under the post-stratified bootstrap."""
    from analysis import final_benchmark_stats as FS

    run = FS.load_run([REPO / "results/predictions/predictions_20261014T040709Z_condAN_effort_high.jsonl",
                       REPO / "results/predictions/predictions_20261014T042818Z_condAN_effort_high.jsonl"],
                      manifest_dir=REPO / "manifest")
    want = {("three_class", "headline"): (0.0490, -0.0070, 0.1042),
            ("complete", "two_class"): (0.0397, 0.0132, 0.0658)}
    for (version, grading), (delta, lo, hi) in want.items():
        d = FS.arm_delta(run, version=version, grading=grading)
        assert (round(d["delta"], 4), round(d["lo"], 4), round(d["hi"], 4)) == (delta, lo, hi), (version, grading)


# ── an interval for every score, and the change in a domain gap ───────────────────────

def _same(a: float, b: float) -> bool:
    return (np.isnan(a) and np.isnan(b)) or a == pytest.approx(b, abs=1e-12)


def test_stacked_scores_agree_with_the_one_matrix_formulas():
    """Accuracy and each label's precision / recall / F1 / label rate, scored on a stack in one go, equal
    src.score's one-matrix formulas (``_prf``) with ``label_scores``' conventions, matrix by matrix: precision NaN
    when the label was never said, recall and label rate NaN when it has no gold statement, F1 0 when both are 0."""
    from src.score import _prf

    rng = np.random.default_rng(1)
    mats = rng.integers(0, 6, size=(300, 3, 3)).astype(float)
    mats[:20, 2, :] = 0.0                      # label 2 has no gold statement
    mats[20:40, :, 1] = 0.0                    # label 1 was never said
    mats[40] = 0.0                             # nothing at all
    acc = SB.accuracy(mats)
    stacks = {(kind, i): SB.label_metric(kind, i)(mats) for kind in SB.LABEL_METRICS for i in range(3)}
    for r, m in enumerate(mats):
        total = m.sum()
        assert _same(acc[r], np.trace(m) / total if total else np.nan), r
        for i in range(3):
            p, rec, f1 = _prf(m, i)
            said, gold = m[:, i].sum(), m[i, :].sum()
            assert _same(stacks["precision", i][r], p if said else np.nan), (r, i)
            assert _same(stacks["recall", i][r], rec if gold else np.nan), (r, i)
            assert _same(stacks["f1", i][r], f1 if gold else np.nan), (r, i)
            assert _same(stacks["label_rate", i][r], said / gold if gold else np.nan), (r, i)
    one = mats[50]
    assert isinstance(SB.accuracy(one), float) and isinstance(SB.label_metric("f1", 0)(one), float)
    with pytest.raises(ValueError, match="label metric"):
        SB.label_metric("mcc", 0)


def test_the_added_scores_move_no_older_interval():
    """Adding scores to the same redraws keeps the design effect for balanced accuracy only: balanced accuracy's
    interval, design effect and effective n, and macro-F1's interval, are those printed before the scores were added,
    to the bit."""
    from src.score import _balanced_accuracy, _macro_f1

    rows, gold, pred = _synthetic()
    side = SB.build_side(gold, {"pred": pred}, 3, rows)
    old = SB.interval(side, {"balanced_accuracy": _balanced_accuracy, "macro_f1": _macro_f1}, resamples=400)
    metrics = {"balanced_accuracy": _balanced_accuracy, "macro_f1": _macro_f1, "accuracy": SB.accuracy,
               **{f"{kind}:{i}": SB.label_metric(kind, i) for kind in SB.LABEL_METRICS for i in range(3)}}
    new = SB.interval(side, metrics, resamples=400, deff_for=("balanced_accuracy",))
    assert new["balanced_accuracy"] == old["balanced_accuracy"]
    assert new["macro_f1"][0] == old["macro_f1"][0]
    assert np.isnan(new["macro_f1"][1]) and np.isnan(new["accuracy"][1])      # no design effect asked for
    assert set(new) == set(metrics)
    none = SB.interval(side, {"accuracy": SB.accuracy}, resamples=50, deff_for=())
    assert np.isnan(none["accuracy"][1]) and none["accuracy"][0].lo <= none["accuracy"][0].hi


def test_the_gap_change_draws_like_the_gap_and_cancels_what_two_runs_share():
    """``paired_gap``: B's gap minus A's on shared redraws. A run against itself changes by exactly 0. Against a
    perfect run (gap 0 in every redraw) it is minus A's own gap, redraw by redraw, with ``gap``'s draws: the same
    groups in the same order."""
    from src.score import _balanced_accuracy

    rows_s, gold_s, pred_s = _synthetic(seed=3)
    rows_g, gold_g, pred_g = _synthetic(seed=4)
    sci = SB.build_side(gold_s, {"a": pred_s, "b": pred_s.copy(), "perfect": gold_s.copy()}, 3, rows_s)
    gen = SB.build_side(gold_g, {"a": pred_g, "b": pred_g.copy(), "perfect": gold_g.copy()}, 3, rows_g)
    same = SB.paired_gap(sci, gen, _balanced_accuracy, names=("a", "b"), resamples=200)
    assert (same["point"], same["lo"], same["hi"], same["p"]) == (0.0, 0.0, 0.0, 1.0)
    vs_perfect = SB.paired_gap(sci, gen, _balanced_accuracy, names=("a", "perfect"), resamples=300)
    own = SB.gap(sci, gen, _balanced_accuracy, name="a", resamples=300)
    assert vs_perfect["gap_a"] == own["point"] and vs_perfect["gap_b"] == 0.0
    assert np.allclose(vs_perfect["values"], -own["values"], equal_nan=True)
    assert vs_perfect["point"] == -own["point"]
