"""analysis.covidqa_t2_intervals: the intervals and p-values T2 does not print, from T2's own redraws.

Made-up rows only (no dataset, no run): the redraws must be T2's (``src.report_final._t2_compute``'s) exactly, the
extra scores must be ``src.score``'s, and the check against a committed T2.md must accept the report's own file and
refuse any other."""

from __future__ import annotations

import json
import math
import re

import numpy as np
import pytest

from analysis import covidqa_t2_intervals as M
from analysis.final_benchmark_stats import p_text
from src import report_final as RF
from src.score import _confusion, _metrics, _prf

_STEP_CHARS: dict[str, int] = {"5K-12K": 8_000, "20K-40K": 30_000, "40K-60K": 50_000}


def _row(item_id: str, part: str, gold: str, pred: str | None, step: str, doc: str) -> dict:
    """A joined row reduced to what T2 reads, with its own document (T2 redraws CovidQA and TRIVIA+ by document)."""
    band = step if _STEP_CHARS[step] < 20_000 else ">=20K"
    return {"item_id": item_id, "cluster_id": item_id, "evidence_sha256": doc,
            "gold_3class": gold, "gold_binary": int(gold != "supported"), "pred_3class": pred,
            "parse_status": "tool_call" if pred else "refusal", "evidence_chars": _STEP_CHARS[step],
            "strata": {"arm": "scientific" if part == "covidqa" else "general", "arm_source": part,
                       "arm_band": band, "arm_step": step}}


def _rows() -> list[dict]:
    """CovidQA and TRIVIA+ over two lengths and two labels, documents shared within each side, one CovidQA refusal,
    and a 40K-60K group holding a single TRIVIA+ document, so some redraws are skipped."""
    cq = [_row("c1", "covidqa", "supported", "supported", "20K-40K", "d1"),
          _row("c2", "covidqa", "supported", "contradicted", "20K-40K", "d1"),
          _row("c3", "covidqa", "contradicted", "supported", "20K-40K", "d2"),
          _row("c4", "covidqa", "contradicted", "contradicted", "20K-40K", "d3"),
          _row("c5", "covidqa", "supported", "supported", "40K-60K", "d4"),
          _row("c6", "covidqa", "supported", "not_mentioned", "40K-60K", "d4"),
          _row("c7", "covidqa", "supported", None, "20K-40K", "d5")]                   # a refusal: left out
    tp = [_row("t1", "triviaplus_general", "supported", "supported", "20K-40K", "e1"),
          _row("t2", "triviaplus_general", "supported", "supported", "20K-40K", "e1"),
          _row("t3", "triviaplus_general", "supported", "contradicted", "20K-40K", "e2"),
          _row("t4", "triviaplus_general", "contradicted", "contradicted", "20K-40K", "e3"),
          _row("t5", "triviaplus_general", "contradicted", "not_mentioned", "20K-40K", "e4"),
          _row("t6", "triviaplus_general", "contradicted", "supported", "20K-40K", "e5"),
          _row("t7", "triviaplus_general", "supported", "supported", "40K-60K", "e6"),
          _row("t8", "triviaplus_general", "not_mentioned", "supported", "5K-12K", "e7")]   # CovidQA has none: 0
    return cq + tp


@pytest.fixture(scope="module")
def res() -> RF._T2Result:
    out = RF._t2_compute(_rows(), set(), resamples=300)
    assert not isinstance(out, str)
    return out


def test_the_redraws_are_t2s_own(res):
    """Every redraw's balanced accuracy and macro-F1 equal T2's own (same seed, same draws, same skips), and a redraw
    T2 skipped is NaN in every score here too."""
    extra = M.extra_redraws(res)
    assert set(extra.draws) == set(res.draws) and res.skipped["all"] > 0       # the made-up data does skip
    for k in res.draws:
        for v, version in enumerate(RF._T2_ORDER):
            mine = extra.draws[k][version]
            assert np.array_equal(mine[:, :, :2], res.draws[k][:, v], equal_nan=True)
            skipped = np.isnan(res.draws[k][:, v, 0, 0])
            assert int(skipped.sum()) == res.skipped[k] and np.isnan(mine[skipped]).all()
            assert np.isfinite(mine[~skipped][:, :, :3]).all()


def test_a_redraw_loop_that_is_not_t2s_stops(res):
    """Another seed draws other documents: the check against T2's redraws must stop it."""
    other = RF._T2Result(**{**res.__dict__, "seed": res.seed + 1})
    with pytest.raises(M.CovidqaT2Error, match="not T2's own"):
        M.extra_redraws(other)


def test_scores_are_src_scores_on_listed_statements():
    """At unit weights, every score of ``score_vector`` is ``src.score``'s on the statements listed: balanced
    accuracy, macro-F1, accuracy and each label's precision / recall / F1, in both gradings; the label rate is said /
    gold and the share said / all."""
    pairs = ([("supported", "supported")] * 5 + [("supported", "contradicted")] * 2
             + [("supported", "not_mentioned")] + [("contradicted", "contradicted")] * 2
             + [("contradicted", "supported")] * 3 + [("contradicted", "not_mentioned")])
    gold, pred = [g for g, _ in pairs], [p for _, p in pairs]
    labels3 = list(RF.GOLD_3CLASS)
    m3 = _confusion(gold, pred, labels3).astype(float)
    gold2 = ["0" if g == "supported" else "1" for g in gold]
    pred2 = ["0" if p == "supported" else "1" for p in pred]
    for version, (g, p, labels, m) in (("three_class", (gold, pred, labels3, m3)),
                                       ("complete", (gold2, pred2, ["0", "1"], RF._two_class(m3)))):
        got = dict(zip(M.score_names(version), M.score_vector(m3, version)))
        want = _metrics(g, p, labels)
        for key in ("balanced_accuracy", "macro_f1", "accuracy"):
            assert got[key] == pytest.approx(want[key]), (version, key)
        for i, lab in enumerate(labels):
            if not m[i].sum():                       # not mentioned: no gold statement, no recall
                assert math.isnan(got[f"{lab}:recall"]) and math.isnan(got[f"{lab}:rate"])
                continue
            prec, rec, f1 = _prf(m, i)
            assert (got[f"{lab}:precision"], got[f"{lab}:recall"], got[f"{lab}:f1"]) == pytest.approx((prec, rec, f1))
            assert got[f"{lab}:rate"] == pytest.approx(m[:, i].sum() / m[i].sum())
            assert got[f"{lab}:share"] == pytest.approx(m[:, i].sum() / m.sum())
    nm = dict(zip(M.score_names("three_class"), M.score_vector(m3, "three_class")))["not_mentioned:share"]
    assert nm == pytest.approx(2 / len(pairs))
    # no score depends on the weights' scale
    assert np.allclose(M.score_vector(3.7 * m3, "three_class"), M.score_vector(m3, "three_class"), equal_nan=True)


def test_check_t2_accepts_the_reports_file_and_refuses_another(res, tmp_path):
    for version in RF._T2_ORDER:
        folder = tmp_path / RF.SET_DIRS[version]
        folder.mkdir()
        (folder / "T2.md").write_text(RF.t2_covidqa(res, version) + "\n> **A note.** The report's own.\n",
                                      encoding="utf-8")
    assert [p.parent.name for p in M.check_t2(res, tmp_path)] == ["three_class_version", "complete_version"]
    path = tmp_path / "complete_version" / "T2.md"
    text = path.read_text(encoding="utf-8")
    path.write_text(text + "A line that is not a note.\n", encoding="utf-8")
    with pytest.raises(M.CovidqaT2Error, match="differs"):
        M.check_t2(res, tmp_path)
    path.write_text(text.replace("Balanced accuracy", "Balanced  accuracy", 1), encoding="utf-8")
    with pytest.raises(M.CovidqaT2Error, match="differs"):
        M.check_t2(res, tmp_path)
    path.unlink()
    with pytest.raises(M.CovidqaT2Error, match="no T2"):
        M.check_t2(res, tmp_path)


def test_p_and_intervals_skip_the_skipped_redraws():
    """The p-value is the project's (twice the smaller share on either side of 0, ``p_text``'s floor over the redraws
    used) and the interval T2's own percentile interval, both over the redraws that were not skipped."""
    values = np.r_[np.full(7, np.nan), np.linspace(0.1, 1.0, 100)]
    assert M._p(values) == p_text(0.0, resamples=100) == "< 0.0200"
    mixed = np.r_[np.nan, np.linspace(-1.0, 3.0, 401)]
    assert M._p(mixed) == p_text(2 * np.mean(mixed[1:] <= 0), resamples=401)
    lo, hi = RF._t2_interval(mixed)
    assert M._with_ci(0.5, mixed, "unit", signed=True) == f"+0.500 [{lo:+.3f}, {hi:+.3f}]"
    assert M._with_ci(0.85, np.full(100, 0.85), "percent") == "85.0% [85.0, 85.0]"
    tails = np.r_[np.full(50, -0.0004), np.full(50, 0.127)]       # a lower end just below 0 still prints as -0.0
    assert M._with_ci(0.07, tails, "percent", signed=True) == "+7.0 pp [-0.0, +12.7]"
    assert M._p(np.full(3, np.nan)) == "—"


def test_load_rows_joins_each_half_onto_its_item_file(tmp_path):
    rows = _rows()
    halves = {"scientific": [r for r in rows if r["strata"]["arm"] == "scientific"],
              "general": [r for r in rows if r["strata"]["arm"] == "general"]}
    items, predictions = [], []
    for arm, part in halves.items():
        item_file, pred_file = tmp_path / f"items_{arm}.jsonl", tmp_path / f"predictions_{arm}.jsonl"
        item_file.write_text("".join(json.dumps({k: v for k, v in r.items() if k not in ("pred_3class",
                                                                                     "parse_status")}) + "\n"
                                     for r in part), encoding="utf-8")
        pred_file.write_text("".join(json.dumps({"item_id": r["item_id"], "pred_3class": r["pred_3class"],
                                                 "parse_status": r["parse_status"]}) + "\n" for r in reversed(part)),
                             encoding="utf-8")
        items.append(item_file)
        predictions.append(pred_file)
    joined = M.load_rows(predictions, items)
    # each half in its predictions file's row order, as src.report joins them, every row carrying its document
    assert [r["item_id"] for r in joined] == ([r["item_id"] for r in reversed(halves["scientific"])]
                                              + [r["item_id"] for r in reversed(halves["general"])])
    assert all(r["evidence_sha256"] for r in joined) and {r["pred_3class"] for r in joined} >= {"supported", None}
    with pytest.raises(M.CovidqaT2Error, match="1 predictions file"):
        M.load_rows(predictions[:1], items)
    with pytest.raises(M.CovidqaT2Error, match="appears in two"):
        M.load_rows([predictions[0], predictions[0]], [items[0], items[0]])


# ── the post-stratified check ────────────────────────────────────────────────────────────

def test_post_stratified_runs_on_t2s_redraws_and_gives_t2s_point(res):
    """Its own checks pass on made-up rows: the point is T2's, and the plain pair recomputed in its loop equals T2's
    redraws (same seed, same draws). No redraw is skipped for a missing cell: every redraw T2 scored is scored here,
    and so are some T2 skipped (only a redraw leaving the two sides no label in common has nothing to compare)."""
    plain = M.extra_redraws(res)
    ps = M.post_stratified_redraws(res, plain)
    assert set(ps.draws) == set(plain.draws)
    for version in M.LABELS:
        assert np.allclose(ps.points["all"][version], plain.points["all"][version], equal_nan=True)
    ps_ok = np.isfinite(ps.draws["all"]["three_class"][:, 0, 0])
    t2_ok = np.isfinite(plain.draws["all"]["three_class"][:, 0, 0])
    assert (ps_ok | ~t2_ok).all() and (ps_ok & ~t2_ok).any()
    assert set(ps.item_ba) == set(M.LABELS) and np.isfinite(ps.item_ba["three_class"]).mean() > 0.5


def test_a_label_one_side_lacks_is_left_out_of_both(res):
    """The added rule: a gold label missing on one side in a redraw leaves both sides' matrices, so the two are
    scored on the same labels (here: CovidQA's contradicted documents d2 and d3 not drawn, then TRIVIA+'s e3, e4, e5)."""
    ps = M._ps_key(res, "all")
    con = RF.GOLD_3CLASS.index("contradicted")
    m_c, m_t = M._ps_pair(ps, np.array([2, 0, 0, 2]), res.tp.cells(np.ones(len(res.tp.groups))))
    assert m_c[con].sum() == 0 and m_t[con].sum() == 0 and m_t[0].sum() > 0
    *_, left_out = M._ps_pair(ps, np.array([2, 0, 0, 2]), res.tp.cells(np.ones(len(res.tp.groups))), report=True)
    assert left_out.tolist() == [False, True, False]                 # contradicted: the one label the rule left out
    m_c, m_t = M._ps_pair(ps, np.ones(len(res.cc.groups)), res.tp.cells(np.array([1, 1, 0, 0, 0, 1, 1])))
    assert m_t[con].sum() == 0 and m_c[con].sum() == 0 and m_c[0].sum() > 0
    # without the rule (only to show what it prevents) the rest of TRIVIA+ keeps the label CovidQA lacks
    m_c, m_t = M._ps_pair(ps, np.array([2, 0, 0, 2]), res.tp.cells(np.ones(len(res.tp.groups))), label_rule=False)
    assert m_c[con].sum() == 0 and m_t[con].sum() > 0


def test_the_cli_refuses_the_label_switch_alone(capsys):
    with pytest.raises(SystemExit):
        M.main(["--predictions", "a", "--predictions", "b", "--tables-dir", "t", "--without-label-rule"])
    assert "--without-label-rule goes with --post-stratified" in capsys.readouterr().err


def test_post_stratified_holds_each_side_at_covidqas_real_counts(res):
    """In any redraw, both weighted sides carry CovidQA's real label counts: CovidQA through its own boxes, the rest
    of TRIVIA+ through CovidQA's real cell counts; also when a cell of the rest of TRIVIA+ comes out empty, whose
    target then joins its neighbour of the same label (the post-stratified bootstrap's rule)."""
    ps = M._ps_key(res, "all")
    real = res.points["all"][0].reshape(RF._NC, -1, RF._NC).sum(axis=(1, 2))      # CovidQA's real label counts
    rng = np.random.default_rng(7)
    for _ in range(25):
        m_cc = M.draw(rng, len(res.cc.groups))
        m_tp = M.draw(rng, len(res.tp.groups))
        got = M._ps_pair(ps, m_cc, res.tp.cells(m_tp))
        if got is None:
            continue
        m_c, m_t = got
        for m in (m_c, m_t):
            present = m.sum(axis=1) > 0
            assert np.allclose(m.sum(axis=1)[present], real[present])
    # the 40K-60K cell of the rest of TRIVIA+ (t7, document e6, the sixth of the seven documents) drawn empty: its
    # CovidQA target joins the 20K-40K supported cell, so the supported total is still CovidQA's
    m_tp = np.array([2, 1, 1, 1, 1, 0, 1])
    m_c, m_t = M._ps_pair(ps, np.ones(len(res.cc.groups)), res.tp.cells(m_tp))
    assert np.allclose(m_t.sum(axis=1)[:2], real[:2]) and np.allclose(m_c, res.points["all"][2][0])


def test_post_stratified_stops_when_its_redraws_are_not_t2s(res):
    other = RF._T2Result(**{**res.__dict__, "seed": res.seed + 1})
    plain = M.extra_redraws(res)
    with pytest.raises(M.CovidqaT2Error, match="did not redraw T2's own documents"):
        M.post_stratified_redraws(other, plain)


def test_render_post_stratified_flags_an_interval_that_moved_across_zero(res):
    plain = M.extra_redraws(res)
    j = M.score_names("complete").index("accuracy")

    def with_gap(gaps: np.ndarray) -> M.Extra:
        draws = {k: {v: a.copy() for v, a in d.items()} for k, d in plain.draws.items()}
        draws["all"]["complete"][:, 0, j] = draws["all"]["complete"][:, 1, j] + gaps
        return M.Extra(res=res, points=plain.points, draws=draws)

    straddles = with_gap(np.linspace(-0.05, 0.05, res.resamples))           # T2's interval holds zero
    ahead = with_gap(np.full(res.resamples, 0.05))                            # the post-stratified one does not
    text = M.render_post_stratified(straddles, ahead)
    assert "## Intervals that moved across zero" in text and "MOVED ACROSS ZERO" in text
    assert "- complete version: Accuracy" in text and text.count("| difference | point | T2 [95% CI] |") == 2
    assert text.count("Accuracy difference's interval ends, to a thousandth of a point: T2 [") == 2


def test_render_post_stratified_tables_and_design_effect(res):
    """The full tables post-stratified: its own header, a design effect per side and version, and no note counting
    skipped redraws it never skipped."""
    plain = M.extra_redraws(res)
    text = M.render(M.post_stratified_redraws(res, plain), method="post_stratified")
    assert text.startswith("# CovidQA against the weighted rest of TRIVIA+: post-stratified intervals")
    assert "left out of both sides' scores" in text and text.count("Design effect (balanced accuracy") == 2
    assert not re.search(r"-\d+ further redraw", text)
    # CovidQA's boxes (made-up rows: 4 supported on two documents, 2 contradicted on two; each under 10 documents, so
    # one box per label) and the rule's count per length
    assert "CovidQA's boxes over all lengths, shortest band first (statements in each): supported 4; contradicted 2." in text
    assert text.count("| redraws with a label left out, per label |") == 4
    assert re.search(r"\| (none|(supported|contradicted) [\d,]+(; contradicted [\d,]+)?) \|$", text, re.M)
    t2_text = M.render(plain)
    assert "a redraw that leaves a CovidQA group with no TRIVIA+ statement is skipped" in t2_text
    assert not re.search(r"-\d+ further redraw", t2_text)
    with pytest.raises(ValueError, match="unknown method"):
        M.render(plain, method="other")


def test_render_holds_both_versions_without_and_with_intervals(res):
    text = M.render(M.extra_redraws(res), run_ids=["r1", "r2"])
    for version in ("## Three-class version", "## Complete version"):
        assert version in text
    lines = text.splitlines()
    assert lines.count("| score | CovidQA | TRIVIA+, weighted | CovidQA minus TRIVIA+ |") == 2
    assert lines.count("| score | CovidQA [95% CI] | TRIVIA+, weighted [95% CI] | CovidQA minus TRIVIA+ [95% CI] | p |"
                       ) == 2
    assert "| not mentioned | share of the answers |" in text and "| unsupported | recall |" in text
    assert "6 answered on 4 documents" in text and "1 missing (refusal 1)" in text
    assert "2 of them contradicted on 2 documents (0 of these documents also hold supported statements" in text
    assert "leaving 1 document(s) with no answered statement; missing answers by length step: 20K-40K 1 of 5." in text
