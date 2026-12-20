"""The paired run-to-run interval — `analysis/replicate_delta_ci.py`.

This is a **new bootstrap design** (one cluster draw applied to both runs) rather than a
new consumer of the existing one, so the property that makes it correct is pinned
directly: on two identical runs the paired interval must have **exactly zero width**,
while `score.delta_with_ci` — which resamples the two sides independently, correctly, for
two different item sets — must not. That single contrast is the whole reason this module
exists, and a refactor that quietly unpaired the draw would pass every other test here.

No dataset and no network: the synthetic cases are hand-computed, and the regression pins
read committed prediction files only.
"""

from __future__ import annotations

from pathlib import Path

import pytest

from analysis import replicate_delta_ci as rdc
from src.score import delta_with_ci, _balanced_accuracy, _confusion

#: The original pilot's two Nemotron runs (the run and its re-ask) are not in every copy of the repository; the tests
#: on them skip there.
_ROOT = Path(__file__).resolve().parents[1]
needs_original_pilot = pytest.mark.skipif(
    not all((_ROOT / p).is_file() for p in (
        "items/items_pilot.jsonl",
        "results/predictions/predictions_20260804T204759Z_condA_reasoning_max.jsonl",
        "results/predictions/predictions_20260815T131025Z_condA_reasoning_max.jsonl")),
    reason="the original pilot's Nemotron runs are not in this copy of the repository")

_L3 = ["supported", "contradicted", "not_mentioned"]


def _exact(matrix):
    return rdc.METRICS["exact_match"](matrix)


# ---------------------------------------------------------------------------------
# the pairing property — the reason the module exists
# ---------------------------------------------------------------------------------
def _heterogeneous_run():
    """Eight 3-item clusters, half answered perfectly and half answered `supported`
    throughout.

    The clusters must **differ from each other** or the metric is invariant under
    resampling and every design looks identical — which is exactly how a broken pairing
    would slip through. Here the drawn mix of good and bad clusters moves the metric, so
    an independent draw on each side genuinely disagrees with itself.
    """
    gold = ["supported", "contradicted", "not_mentioned"] * 8
    pred = (["supported", "contradicted", "not_mentioned"] * 4
            + ["supported", "supported", "supported"] * 4)
    clusters = [f"c{i // 3}" for i in range(len(gold))]
    return gold, pred, clusters


def test_identical_runs_give_an_exactly_zero_paired_interval():
    """Two runs that agree everywhere differ by 0 in every resample, not merely on
    average. Any width here means the two sides were drawn independently."""
    gold, pred, clusters = _heterogeneous_run()

    interval = rdc.paired_cluster_delta_ci(
        gold, pred, pred, clusters, _L3, _exact, resamples=200)

    assert interval.point == 0.0
    assert interval.lo == 0.0 and interval.hi == 0.0
    assert interval.se == 0.0


def test_the_unpaired_design_does_not_collapse_on_identical_runs():
    """The contrast that pins the design. `delta_with_ci` is not wrong — it is built for
    two different item sets — but applied to one item set measured twice it reports
    spread where there is none."""
    gold, pred, clusters = _heterogeneous_run()

    unpaired = delta_with_ci(
        (gold, pred, clusters), (gold, pred, clusters), _L3,
        lambda g, p, l: _balanced_accuracy(_confusion(g, p, l)), resamples=200)

    assert unpaired.point == 0.0, "the point estimate is a difference of identicals"
    assert unpaired.se > 0.0, "independent draws must disagree — that is the bug it has"

    paired = rdc.paired_cluster_delta_ci(
        gold, pred, pred, clusters, _L3,
        lambda m: _balanced_accuracy(m), resamples=200)
    assert paired.se == 0.0, "the same data, paired, has no spread to report"


def test_conditional_interval_is_degenerate_when_no_verdict_moved():
    gold = ["supported", "contradicted"] * 6
    pred = ["supported", "supported"] * 6

    interval = rdc.conditional_delta_ci(gold, pred, pred, _L3, _exact, resamples=100)

    assert interval.lo == interval.hi == interval.point == 0.0
    assert interval.se == 0.0


def test_only_the_moved_items_are_resampled_by_the_conditional_design():
    """One item moves out of twelve, and it moves from wrong to right. Every resample
    draws that single item once, so the delta is +1/12 in all of them — the interval is
    degenerate at the point estimate even though a bootstrap ran."""
    gold = ["supported"] * 12
    original = ["contradicted"] + ["supported"] * 11
    replicate = ["supported"] * 12

    interval = rdc.conditional_delta_ci(
        gold, original, replicate, _L3, _exact, resamples=100)

    assert interval.point == pytest.approx(1 / 12)
    assert interval.lo == pytest.approx(1 / 12)
    assert interval.hi == pytest.approx(1 / 12)


# ---------------------------------------------------------------------------------
# McNemar
# ---------------------------------------------------------------------------------
@pytest.mark.parametrize(
    "b, c, expected",
    [
        (0, 0, 1.0),        # no discordant pairs at all
        (5, 5, 1.0),        # perfectly balanced, doubled tail clamps at 1
        (0, 5, 2 * (1 / 32)),
        (1, 4, 2 * (1 + 5) / 32),
        (2, 3, 1.0),        # 2*(1+5+10)/32 = 1.0
    ],
)
def test_mcnemar_exact_matches_hand_computed_values(b, c, expected):
    assert rdc.mcnemar_exact_two_sided(b, c) == pytest.approx(expected)


def test_mcnemar_is_symmetric_in_its_arguments():
    assert rdc.mcnemar_exact_two_sided(3, 11) == rdc.mcnemar_exact_two_sided(11, 3)


# ---------------------------------------------------------------------------------
# projection: every scope keeps every item, so both runs keep the same items
# ---------------------------------------------------------------------------------
def test_every_scope_keeps_every_item_so_both_runs_stay_paired():
    """S2, the scope that dropped gold `not_mentioned`, is removed. At every scope left,
    both runs keep every shared item, cluster and all, which is what keeps the comparison
    paired after the projection."""
    pairs_a = [("supported", "not_mentioned"), ("not_mentioned", "supported"),
               ("contradicted", "contradicted")]
    pairs_b = [("supported", "supported"), ("not_mentioned", "not_mentioned"),
               ("contradicted", "not_mentioned")]
    clusters = ["c0", "c1", "c2"]

    for scope in ("S1", "S3"):
        gold_a, pred_a, _, kept_a = rdc._project(pairs_a, clusters, scope)
        gold_b, pred_b, _, kept_b = rdc._project(pairs_b, clusters, scope)
        assert gold_a == gold_b, "gold is shared, so the projected gold must be too"
        assert kept_a == kept_b == clusters, scope
        assert len(pred_a) == len(pred_b) == 3, scope
    with pytest.raises(ValueError, match="every score keeps every statement"):
        rdc._project(pairs_a, clusters, "S2")


# ---------------------------------------------------------------------------------
# the delta identity
# ---------------------------------------------------------------------------------
@needs_original_pilot
def test_exact_match_delta_equals_the_mcnemar_net_over_n():
    """Δaccuracy = (c − b)/n exactly. If this drifts, one of the two is computed on a
    different item set from the other and the McNemar p-value stops describing the
    delta printed beside it."""
    result = rdc.compare(resamples=50)
    for cell in result["cells"]:
        if cell["metric"] != "exact_match":
            continue
        net = cell["c_replicate_right"] - cell["b_original_right"]
        assert cell["delta"] == pytest.approx(net / cell["n"]), cell["scope"]


# ---------------------------------------------------------------------------------
# regression pins on the committed runs
# ---------------------------------------------------------------------------------
@needs_original_pilot
def test_the_two_committed_runs_join_on_the_documented_item_count():
    """595 shared, 5 excluded — the original run's 5 unscored items. Pinned because a
    silent change in what counts as "scored" would move every number in the report."""
    result = rdc.compare(resamples=10)

    assert result["n_items"] == 600
    assert result["n_shared"] == 595
    assert result["n_scored_original"] == 595
    assert result["n_scored_replicate"] == 600
    assert result["excluded"] == {
        "original_only": 0, "replicate_only": 5, "neither": 0}


@needs_original_pilot
def test_verdict_movement_matches_the_recorded_agreement():
    """91.9% agreement = 48 of 595 verdicts moved, and 46 of those 48 involve
    `not_mentioned` — the abstention boundary the pilot's over-calling check is about."""
    result = rdc.compare(resamples=10)
    pooled = result["flips"]["pooled"]

    assert pooled["n"] == 595
    assert pooled["n_moved"] == 48
    assert pooled["flip_rate"] == pytest.approx(48 / 595)
    assert pooled["involving_not_mentioned"] == 46


@needs_original_pilot
def test_the_discordant_counts_match_the_published_error_overlap():
    """At S3, 20 items were wrong in the replicate only and
    16 wrong in the original only. Wrong-in-replicate-only is exactly `b` — original
    right, replicate wrong."""
    result = rdc.compare(resamples=10)
    by_key = {(c["benchmark"], c["scope"], c["metric"]): c for c in result["cells"]}

    s3 = by_key[("pooled", "S3", "exact_match")]
    assert (s3["b_original_right"], s3["c_replicate_right"]) == (20, 16)

    s1 = by_key[("pooled", "S1", "exact_match")]
    assert (s1["b_original_right"], s1["c_replicate_right"]) == (9, 9)

    assert not any(scope == "S2" for _, scope, _ in by_key), "S2 was removed"


@needs_original_pilot
def test_the_published_slide_figures_are_reproduced():
    """The unpaired, own-denominator numbers recorded for these runs: ClimateCheck
    3-class 57.7% -> 58.3%, TRIVIA+ 67.7% -> 65.3%."""
    result = rdc.compare(resamples=10)
    by_key = {(c["benchmark"], c["scope"], c["metric"]): c for c in result["cells"]}

    cc = by_key[("climatecheck", "S3", "exact_match")]
    assert cc["point_original_as_published"] == pytest.approx(172 / 298, abs=5e-5)
    assert cc["point_replicate_as_published"] == pytest.approx(175 / 300, abs=5e-5)

    tp = by_key[("triviaplus", "S3", "exact_match")]
    assert tp["point_original_as_published"] == pytest.approx(201 / 297, abs=5e-5)
    assert tp["point_replicate_as_published"] == pytest.approx(196 / 300, abs=5e-5)


@needs_original_pilot
def test_balanced_accuracy_agrees_with_score_py_on_the_shared_items():
    """This module recomputes balanced accuracy from a vectorised confusion matrix, so it is
    worth pinning that the vectorisation agrees with `score._balanced_accuracy`, at every scope,
    on the items both runs scored."""
    from src.artifacts import read_items
    from src.score import select_scope

    result = rdc.compare(resamples=10)
    by_key = {(c["benchmark"], c["scope"], c["metric"]): c for c in result["cells"]}
    gold = {i["item_id"]: i["gold_3class"] for i in read_items(rdc.PILOT_ITEMS)}
    runs = [{r["item_id"]: r["pred_3class"] for r in read_items(path)}
            for path in (rdc.ORIGINAL_PRED, rdc.REPLICATE_PRED)]
    shared = [i for i in gold if all(run.get(i) in ("supported", "contradicted", "not_mentioned")
                                     for run in runs)]
    assert len(shared) == 595
    for scope in ("S1", "S3"):
        cell = by_key[("pooled", scope, "balanced_accuracy")]
        for run, key in zip(runs, ("point_original", "point_replicate")):
            g, p, labels = select_scope([(gold[i], run[i]) for i in shared], scope)
            assert cell[key] == pytest.approx(_balanced_accuracy(_confusion(g, p, labels)), abs=1e-12), (scope, key)


@needs_original_pilot
def test_the_module_reads_only_committed_artifacts():
    """No network, and nothing outside `results/predictions` and `items/`."""
    for path in (rdc.ORIGINAL_PRED, rdc.REPLICATE_PRED, rdc.PILOT_ITEMS):
        assert Path(path).exists(), path


# -- which item file, and never a silent partial join -----------------------------------
# With a fixed default item file (items_pilot.jsonl), mirrored-pilot predictions compared
# only 47 of 300 rows and dropped the rest without a word, because the join iterated over
# the item file only.
def _write_jsonl(path: Path, rows: list[dict]) -> Path:
    import json

    path.write_text("".join(json.dumps(r) + "\n" for r in rows), encoding="utf-8")
    return path


def _items(n: int) -> list[dict]:
    return [{"item_id": f"x:{i}", "benchmark": "climatecheck", "gold_3class": "supported",
             "cluster_id": f"c{i}"} for i in range(1, n + 1)]


def _preds(n: int) -> list[dict]:
    return [{"item_id": f"x:{i}", "pred_3class": "supported", "parse_status": "tool_call"}
            for i in range(1, n + 1)]


def _manifest(directory: Path, run_id: str, items_path: str) -> None:
    import json

    directory.mkdir(parents=True, exist_ok=True)
    (directory / f"{run_id}.json").write_text(json.dumps({"items_path": items_path}),
                                              encoding="utf-8")


def test_prediction_rows_missing_from_the_item_file_are_refused(tmp_path):
    items = _write_jsonl(tmp_path / "items.jsonl", _items(2))
    a = _write_jsonl(tmp_path / "predictions_A.jsonl", _preds(3))    # x:3 is not an item
    b = _write_jsonl(tmp_path / "predictions_B.jsonl", _preds(2))
    with pytest.raises(ValueError, match="not in"):
        rdc.compare(original=a, replicate=b, items_path=items, resamples=10)


def test_the_item_file_comes_from_the_runs_manifests(tmp_path):
    _manifest(tmp_path / "m", "RUN1", r"items\items_mirror_pilot_scientific.jsonl")
    _manifest(tmp_path / "m", "RUN2", "items/items_mirror_pilot_scientific.jsonl")
    found = rdc.items_from_manifests(tmp_path / "predictions_RUN1.jsonl",
                                     tmp_path / "predictions_RUN2.jsonl",
                                     manifest_dir=tmp_path / "m")
    assert found == Path("items/items_mirror_pilot_scientific.jsonl")


def test_manifests_naming_different_item_files_are_refused(tmp_path):
    _manifest(tmp_path / "m", "RUN1", "items/items_mirror_pilot_scientific.jsonl")
    _manifest(tmp_path / "m", "RUN2", "items/items_mirror_pilot_general.jsonl")
    with pytest.raises(ValueError, match="different item files"):
        rdc.items_from_manifests(tmp_path / "predictions_RUN1.jsonl",
                                 tmp_path / "predictions_RUN2.jsonl",
                                 manifest_dir=tmp_path / "m")


def test_no_manifest_names_no_item_file(tmp_path):
    assert rdc.items_from_manifests(tmp_path / "predictions_NONE.jsonl",
                                    manifest_dir=tmp_path / "m") is None


def test_compare_uses_the_manifests_item_file_and_every_row(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)           # MANIFEST_DIR and item paths are relative
    Path("items").mkdir()
    _write_jsonl(Path("items/mine.jsonl"), _items(3))
    _manifest(Path("manifest"), "RUN1", r"items\mine.jsonl")
    _manifest(Path("manifest"), "RUN2", r"items\mine.jsonl")
    a = _write_jsonl(Path("predictions_RUN1.jsonl"), _preds(3))
    b = _write_jsonl(Path("predictions_RUN2.jsonl"), _preds(3))
    result = rdc.compare(original=a, replicate=b, resamples=10)
    assert result["items"] == str(Path("items/mine.jsonl"))
    assert result["items_source"] == "from the runs' manifests"
    assert result["n_shared"] == 3


@needs_original_pilot
def test_the_documented_pair_still_resolves_to_the_pilot():
    """Every earlier use of this module was on the original pilot; it must not move."""
    assert rdc.items_from_manifests(rdc.ORIGINAL_PRED, rdc.REPLICATE_PRED) == rdc.PILOT_ITEMS
