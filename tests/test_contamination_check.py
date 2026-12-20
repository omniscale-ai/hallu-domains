"""analysis.contamination_check: Section 5.8's check, ClimateCheck's 2026 training portion against its test split.

Made-up data for the machinery (the all-metrics differences equal ``post_stratified_bootstrap.gap``'s to the bit, the
standardised side carries the target's mix exactly, unmatched cells are refused, an empty box is joined and counted,
never dropped, the H6 rule, the T1 check, the count check), and the committed runs for two things: version 1 reproduces
GPT-6 Luna's T1 rows exactly, and the whole check runs end to end (few redraws)."""

from __future__ import annotations

import math
from collections import Counter

import numpy as np
import pytest

from analysis import contamination_check as CC
from src import post_stratified_bootstrap as SB
from src.score import _balanced_accuracy, _macro_f1
from src.weighted_scores import draw

LABELS = ("supported", "contradicted", "not_mentioned")


def _rows(part: str, spec: list[tuple[str, str, str]]) -> list[dict]:
    """Rows from (claim, gold label, arm band) triples, ClimateCheck-shaped."""
    return [{"item_id": f"{part}:{i}", "cluster_id": f"{part}:{claim}", "gold_3class": gold, "gold_binary":
             0 if gold == "supported" else 1, "strata": {"arm": "scientific", "arm_band": band, "arm_source": part}}
            for i, (claim, gold, band) in enumerate(spec)]


def _part(part: str, spec: list[tuple[str, str, str]], verdicts: list[str]) -> CC.Part:
    rows = _rows(part, spec)
    return CC.part_of(part, rows, {r["item_id"]: v for r, v in zip(rows, verdicts)})


def _random_part(part: str, n_claims: int, seed: int) -> CC.Part:
    rng = np.random.default_rng(seed)
    bands = ("<1K", "1K-2.5K", "2.5K-5K", "5K-12K")
    spec, verdicts = [], []
    for c in range(n_claims):
        for _ in range(int(rng.integers(1, 4))):
            gold = LABELS[int(rng.choice(3, p=[0.55, 0.35, 0.10]))]
            spec.append((f"c{c}", gold, bands[int(rng.integers(0, 4))]))
            verdicts.append(gold if rng.random() < 0.7 else LABELS[int(rng.integers(0, 3))])
    return _part(part, spec, verdicts)


def _ensure_all_cells(part: CC.Part) -> CC.Part:
    """Add one statement on a new claim to every three-band cell the part lacks, so standardisation is possible."""
    have = set(CC.cells_of(part, CC.THREE).tolist())
    nb = len(CC.THREE.bands)
    band_of = {0: "<1K", 1: "2.5K-5K", 2: "5K-12K"}
    extra = [(f"x{c}", LABELS[c // nb], band_of[c % nb]) for c in range(3 * nb) if c not in have]
    if not extra:
        return part
    spec = [(r["cluster_id"].split(":", 1)[1], r["gold_3class"], r["strata"]["arm_band"]) for r in part.rows]
    return _part(part.part, spec + extra, part.verdicts + [g for _, g, _ in extra])


# ---------------------------------------------------------------------------------------
# the machinery
# ---------------------------------------------------------------------------------------
def test_differences_equal_post_stratified_gap_to_the_bit() -> None:
    first = CC.side_of(_random_part(CC.TRAIN, 40, 1), CC.THREE_CLASS)
    second = CC.side_of(_random_part(CC.TEST, 25, 2), CC.THREE_CLASS)
    metrics = {"ba": _balanced_accuracy, "acc": SB.accuracy, "macro": _macro_f1, "f1:2": SB.label_metric("f1", 2)}
    got, touched = CC.differences(first, second, metrics, resamples=300, seed=7)
    for name, fn in metrics.items():
        ref = SB.gap(first, second, fn, resamples=300, seed=7)
        for key in ("point", "lo", "hi", "p"):
            assert got[name][key] == ref[key] or (math.isnan(got[name][key]) and math.isnan(ref[key])), (name, key)
    assert set(touched) >= {"first_box", "second_box", "first_label", "second_label", "either_box"}


def test_the_standardised_side_carries_the_target_mix_exactly() -> None:
    source = _ensure_all_cells(_random_part(CC.TRAIN, 60, 3))
    target = _ensure_all_cells(_random_part(CC.TEST, 30, 4))
    st = CC.standardise(source, target, CC.THREE_CLASS, CC.THREE)
    assert isinstance(st, CC.Standardised)
    cells = CC.cells_of(source, CC.THREE)
    weighted = np.bincount(cells, weights=st.weights, minlength=9)
    share_t = CC.cell_counts(target, CC.THREE) / len(target.rows)
    assert np.allclose(weighted / weighted.sum(), share_t, atol=1e-12)
    assert math.isclose(st.weights.sum(), len(source.rows))
    # the point estimate is the weighted confusion matrix: its rows hold the target's label mix
    m = st.side.point["pred"]
    assert np.allclose(m.sum(axis=1) / m.sum(), [share_t[i * 3:(i + 1) * 3].sum() for i in range(3)], atol=1e-12)
    # direct standardisation: accuracy = target-share-weighted mean of the source's cell recalls
    right = np.asarray([LABELS.index(v) for v in source.verdicts]) == cells // 3
    n_cell = np.bincount(cells, minlength=9)
    recall = np.bincount(cells, weights=right.astype(float), minlength=9) / n_cell
    assert math.isclose(SB.accuracy(m), float(share_t @ recall), abs_tol=1e-12)
    assert math.isclose(st.ess, len(source.rows) ** 2 / float((st.weights ** 2).sum()))
    assert st.ess <= len(source.rows)


def test_equal_mixes_give_unit_weights_and_the_unweighted_scores() -> None:
    part = _ensure_all_cells(_random_part(CC.TRAIN, 30, 5))
    st = CC.standardise(part, part, CC.THREE_CLASS, CC.THREE)
    assert isinstance(st, CC.Standardised)
    assert np.allclose(st.weights, 1.0)
    plain = CC.side_of(part, CC.THREE_CLASS)
    assert np.allclose(st.side.point["pred"], plain.point["pred"])


def test_unmatched_cells_are_refused_never_dropped() -> None:
    both = [("a", "supported", "<1K"), ("b", "contradicted", "<1K"), ("c", "not_mentioned", "<1K")]
    source = _part(CC.TRAIN, both, ["supported"] * 3)
    target = _part(CC.TEST, both + [("d", "supported", "5K-12K")], ["supported"] * 4)
    got = CC.standardise(source, target, CC.THREE_CLASS, CC.THREE)
    assert isinstance(got, str) and got.startswith("not computable") and "supported, 5K and over" in got
    reverse = CC.standardise(target, source, CC.THREE_CLASS, CC.THREE)
    assert isinstance(reverse, str) and "supported, 5K and over" in reverse


def test_an_empty_box_joins_its_neighbour_counted_and_no_redraw_dropped() -> None:
    base = _random_part(CC.TRAIN, 40, 6)
    spec = [(r["cluster_id"].split(":", 1)[1], r["gold_3class"], r["strata"]["arm_band"]) for r in base.rows]
    # one claim alone holds the supported 5K-and-over cell: any redraw leaving it out empties that box
    spec_lone = [s for s in spec if not (s[1] == "supported" and s[2] in ("5K-12K", "12K-20K", ">=20K"))]
    verdicts = [v for s, v in zip(spec, base.verdicts) if s in spec_lone]
    source = _ensure_all_cells(_part(CC.TRAIN, spec_lone + [("lone", "supported", "5K-12K")], verdicts + ["supported"]))
    target = _ensure_all_cells(_random_part(CC.TEST, 30, 7))
    st = CC.standardise(source, target, CC.THREE_CLASS, CC.THREE)
    assert isinstance(st, CC.Standardised)
    second = CC.side_of(target, CC.THREE_CLASS)
    res, touched = CC.differences(st.side, second, {"acc": SB.accuracy}, resamples=400, seed=11)
    assert res["acc"]["finite"] == 400                    # every redraw scored: nothing dropped
    lone = next(i for i, grp in enumerate(st.side.groups) if source.rows[grp[0]]["cluster_id"].endswith(":lone"))
    rng = np.random.default_rng(11)
    left_out = 0
    for _ in range(400):
        m1 = draw(rng, len(st.side.groups))
        draw(rng, len(second.groups))
        left_out += int(m1[lone] == 0)
    assert 0 < left_out <= touched["first_box"]           # that box empty in at least every redraw leaving it out


def test_the_empty_flags_read_boxes_labels_and_series() -> None:
    part = _ensure_all_cells(_random_part(CC.TRAIN, 20, 8))
    side = CC.side_of(part, CC.THREE_CLASS)
    none = np.zeros((1, len(side.groups)))
    flags = CC._empty(side, none)
    assert flags["box"][0] and flags["label"][0] and flags["series"][0]
    every = np.ones((1, len(side.groups)))
    flags = CC._empty(side, every)
    assert not flags["box"][0] and not flags["label"][0] and not flags["series"][0]


@pytest.mark.parametrize("diff, sd, supported, excludes", [
    ({"point": 0.10, "lo": 0.02, "hi": 0.20}, None, True, True),     # no run-to-run figure: two conditions
    ({"point": 0.10, "lo": -0.02, "hi": 0.20}, None, False, False),  # interval covers zero
    ({"point": -0.10, "lo": -0.20, "hi": -0.02}, None, False, True), # wrong sign, interval excludes zero
    ({"point": 0.10, "lo": 0.02, "hi": 0.20}, 0.15, False, True),    # not beyond the SD of the difference
    ({"point": 0.10, "lo": 0.02, "hi": 0.20}, 0.03, True, True),
])
def test_the_h6_rule(diff, sd, supported, excludes) -> None:
    got = CC.h6_rule(diff, sd)
    assert got["supported"] is supported
    assert got["excludes_zero"] is excludes
    assert got["beyond_sd"] is (None if sd is None else diff["point"] > sd)


def test_the_sd_of_a_difference_is_section_44s() -> None:
    assert math.isclose(CC.sd_of_difference(0.03, 0.04), 0.05)


def test_the_counts_stop_on_any_drift() -> None:
    def make(part: str, exp: dict) -> list[dict]:
        spec, c = [], 0
        for lab, n in exp["labels"].items():
            for _ in range(n):
                spec.append((f"k{c % exp['claims']}", lab, "<1K"))
                c += 1
        return _rows(part, spec)

    parts = {p: make(p, CC.EXPECTED[p]) for p in CC.PARTS}
    assert CC.check_counts(parts) == CC.EXPECTED
    with pytest.raises(CC.ContaminationCheckError):
        CC.check_counts({**parts, CC.TEST: parts[CC.TEST][:-1]})
    shared = [dict(r, cluster_id=parts[CC.TRAIN][0]["cluster_id"]) if i == 0 else r
              for i, r in enumerate(parts[CC.TEST])]
    with pytest.raises(CC.ContaminationCheckError):
        CC.check_counts({**parts, CC.TEST: shared})


def test_the_t1_check_reads_the_tables_rows_and_stops_on_a_difference() -> None:
    score = ["ClimateCheck, test split", "132", "43", "2.18", "60", "0.782 [0.693, 0.857]", "0.604 [0.512, 0.713]",
             "68.9% [57.7%, 79.5%]"]
    labels = [["ClimateCheck, test split", "supported", "64", "56", "0.88 [0.72, 1.03]", "0.857 [0.761, 0.953]",
               "0.750 [0.637, 0.857]", "0.800 [0.718, 0.875]"]]
    header = "| group | n | clusters | design effect | effective n | balanced accuracy [95% CI] | macro-F1 [95% CI] | " \
             "accuracy [95% CI] | missing | note |"
    text = "\n".join([
        "# T1", "## Split by source part (exploratory)", "", "Every source part.", "",
        "**three classes: supported / contradicted / not mentioned (the headline)**", "", header,
        "|---|---|---|---|---|---|---|---|---|---|", "| " + " | ".join(score + ["0 (0.0%)", ""]) + " |", "",
        "**two classes, every statement**", "", header, "|---|", "| ClimateCheck, test split | 1 | 2 |", "",
        "Each label, per source part (three classes):", "", "| group | label | statements | said | x | x | x | x | note |",
        "|---|", "| " + " | ".join(labels[0] + [""]) + " |", "", "## Missing answers"])
    assert CC.check_t1(text, CC.THREE_CLASS, {CC.TEST: (score, labels)}) == 2
    with pytest.raises(CC.ContaminationCheckError):
        CC.check_t1(text, CC.THREE_CLASS, {CC.TEST: (score[:-1] + ["69.0% [57.7%, 79.5%]"], labels)})


def test_the_doc_check_ignores_spacing_and_names_every_missing_row() -> None:
    text = "intro\n| A |  0.500 | −0.010 |\n|  | Accuracy | 50.0% |\n"
    assert CC.check_doc(text, ["| A | 0.500 | −0.010 |", "| | Accuracy | 50.0% |"]) == []
    assert CC.check_doc(text, ["| A | 0.501 | −0.010 |"]) == ["| A | 0.501 | −0.010 |"]


def test_the_doc_writes_a_zero_difference_unsigned_and_a_tiny_one_signed() -> None:
    assert CC._doc_signed(1e-17, 3) == "0.000"          # two equal scores computed by different routes
    assert CC._doc_signed(-0.0, 3) == "0.000"
    assert CC._doc_signed(0.0004, 3) == "+0.000"        # a real, tiny positive bound keeps its sign
    assert CC._doc_signed(-0.0213, 3) == "−0.021"
    assert CC._doc_diff("accuracy", {"point": 0.207, "lo": 0.054, "hi": 0.359, "p": 0.0078}, ci=True) == \
        "+20.7 [+5.4, +35.9], p = 0.008"


# ---------------------------------------------------------------------------------------
# the committed runs
# ---------------------------------------------------------------------------------------
def test_version_one_reproduces_gpt6_lunas_t1_rows() -> None:
    det = next(d for d in CC.DETECTORS if d.key == "luna")
    run = CC.load_detector(det)
    for g in CC.GRADINGS:
        statements = CC.statements(g.version)
        assert CC.check_counts(CC.statements("three_class")) == CC.EXPECTED
        expected = {}
        for p in CC.PARTS:
            part = CC.part_of(p, statements[p], run.verdicts)
            assert part.n_missing == 0
            side = CC.side_of(part, g)
            res, _ = CC.part_interval(side, CC.all_metrics(len(g.labels)))
            expected[p] = CC.expected_rows(part, g, res, side)
        text = (det.tables / CC.T1_SECTIONS[g.key][0]).read_text(encoding="utf-8")
        assert CC.check_t1(text, g, expected) == 2 + 2 * len(g.labels)


def test_the_whole_check_runs_end_to_end(capsys: pytest.CaptureFixture[str]) -> None:
    assert CC.main(["--resamples", "60"]) == 0
    out = capsys.readouterr().out
    for needle in ("## The statements", "Claude Sonnet 5.5", "Claude Opus 5.5", "GPT-6 Luna, run to run",
                   "Section 4.4's rule for H6", "T1 check skipped", "not computable"):
        assert needle in out, needle
    assert "T1 check, three-class version" not in out          # T1 is at 10,000 redraws: not checked at 60
    counts = Counter(line.split(" | ")[0] for line in out.splitlines() if line.startswith("| Claude ")
                     or line.startswith("| GPT-6 Luna |"))
    assert counts == Counter({"| Claude Sonnet 5.5": 3, "| Claude Opus 5.5": 3, "| GPT-6 Luna": 3})
