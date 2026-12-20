"""analysis.mvkg_vs_raw_scores: the overlap, the paired difference, McNemar and the doc check on made-up rows; on the
committed runs, each run's points against its committed T1 tables, the overlap against analysis.mvkg_vs_raw_counts,
and the two variants' point values against each other."""

import re
from collections import Counter
from pathlib import Path

import pytest

from analysis import mvkg_vs_raw_counts as COUNTS
from analysis import mvkg_vs_raw_scores as M
from src.score import _balanced_accuracy, _confusion, _macro_f1, select_scope

ROOT = Path(__file__).resolve().parents[1]
RESAMPLES = 200


def row(i: int, gold: str | None, pred: str, cluster: str, *, gold_binary: int | None = None,
        band: str = "1K-2.5K", status: str = "tool_call") -> dict:
    binary = gold_binary if gold_binary is not None else (0 if gold == "supported" else 1)
    return {"item_id": f"x{i:02d}", "cluster_id": cluster, "gold_3class": gold, "gold_binary": binary,
            "pred_3class": pred, "parse_status": status,
            "strata": {"arm": "scientific", "arm_band": band, "arm_source": "msumbench_medical"}}


def made_up() -> tuple[list[dict], list[dict]]:
    """24 three-label statements in 8 articles; MVKG gets 2 more right than raw (both not mentioned) and 1 fewer."""
    gold = ["supported"] * 14 + ["contradicted"] * 6 + ["not_mentioned"] * 4
    raw_pred = ["supported"] * 13 + ["contradicted"] + ["contradicted"] * 3 + ["supported"] * 3 + \
        ["supported", "contradicted", "supported", "not_mentioned"]
    mvkg_pred = list(raw_pred)
    mvkg_pred[0] = "contradicted"                      # raw right, MVKG wrong
    mvkg_pred[20], mvkg_pred[21] = "not_mentioned", "not_mentioned"   # MVKG right, raw wrong
    clusters = [f"a{i % 8}" for i in range(len(gold))]
    raw = [row(i, g, p, c) for i, (g, p, c) in enumerate(zip(gold, raw_pred, clusters))]
    mvkg = [row(i, g, p, c) for i, (g, p, c) in enumerate(zip(gold, mvkg_pred, clusters))]
    return mvkg, raw


def ba(rows: list[dict]) -> float:
    gold, pred, labels = select_scope([(r["gold_3class"], r["pred_3class"]) for r in rows], "S3")
    return _balanced_accuracy(_confusion(gold, pred, labels))


# ---------------------------------------------------------------------------------------
# made-up rows
# ---------------------------------------------------------------------------------------
def test_the_overlap_grades_each_statement_on_its_own_labels():
    mvkg, raw = made_up()
    assert M.overlap(mvkg, raw) == Counter({("right", "right"): 16, ("wrong", "right"): 1, ("right", "wrong"): 2,
                                            ("wrong", "wrong"): 5})
    cap_m = [row(90, None, "contradicted", "p1", gold_binary=1), row(91, None, "supported", "p1", gold_binary=0)]
    cap_r = [row(90, None, "not_mentioned", "p1", gold_binary=1), row(91, None, "contradicted", "p1", gold_binary=0)]
    assert M.overlap(cap_m, cap_r) == Counter({("right", "right"): 1, ("right", "wrong"): 1})   # two labels on CAP
    refused = [row(90, None, "parse_failure", "p1", gold_binary=1, status="refusal")]
    assert M.overlap(cap_m[:1], refused) == Counter({("right", "none"): 1})                     # never wrong
    # the three-class and two-label gradings of the same verdicts
    nm = [row(1, "contradicted", "not_mentioned", "a")]
    co = [row(1, "contradicted", "contradicted", "a")]
    assert M.overlap(nm, co, "three") == Counter({("wrong", "right"): 1})
    assert M.overlap(nm, co, "two") == Counter({("right", "right"): 1})
    with pytest.raises(M.ScoresError):
        M.overlap(nm, [row(2, "contradicted", "contradicted", "a")])                            # other statements


def test_mcnemar_is_exact_and_two_sided_on_the_statements_only_one_run_got_right():
    assert M.mcnemar(Counter({("right", "wrong"): 3, ("wrong", "right"): 3, ("right", "right"): 116})) == 1.0
    assert M.mcnemar(Counter({("right", "wrong"): 5})) == pytest.approx(0.0625)
    assert M.mcnemar(Counter({("wrong", "right"): 5})) == pytest.approx(0.0625)
    assert M.mcnemar(Counter()) == 1.0


def test_the_paired_difference_is_mvkg_minus_raw_on_one_draw_for_both():
    mvkg, raw = made_up()
    pair = M.paired_side(mvkg, raw, "S3")
    assert pair.n == 24 and len(pair.side.groups) == 8
    d = M.difference(pair, _balanced_accuracy, resamples=RESAMPLES)
    assert d["point"] == pytest.approx(ba(mvkg) - ba(raw)) and d["point"] > 0
    assert d["lo"] <= d["point"] <= d["hi"]
    back = M.difference(M.paired_side(raw, mvkg, "S3"), _balanced_accuracy, resamples=RESAMPLES)
    assert back["point"] == pytest.approx(-d["point"])
    assert (back["lo"], back["hi"]) == pytest.approx((-d["hi"], -d["lo"]))   # the same redraws, negated
    same = M.difference(M.paired_side(raw, raw, "S3"), _macro_f1, resamples=RESAMPLES)
    assert (same["point"], same["lo"], same["hi"]) == (0.0, 0.0, 0.0)


def test_a_statement_one_run_left_unanswered_leaves_the_paired_comparison():
    mvkg, raw = made_up()
    raw[3] = {**raw[3], "pred_3class": "parse_failure", "parse_status": "refusal"}
    pair = M.paired_side(mvkg, raw, "S3")
    assert pair.n == 23
    with pytest.raises(M.ScoresError):
        M.paired_side(mvkg, raw[::-1], "S3")


def test_the_number_formats_follow_metrics_and_statistics():
    assert M.signed(0.1108) == "+0.111" and M.signed(-0.0142) == "−0.014" and M.signed(-0.0002) == "0.000"
    assert M.pp(0.00893) == "+0.9 pp" and M.pp(-0.00704) == "−0.7 pp" and M.pp(0.0) == "0.0 pp"
    assert M.signed_int(-1) == "−1" and M.signed_int(0) == "0" and M.share(7, 142) == "7 (4.9%)"
    assert M.Cell("84.8%", "[78.6%, 89.3%]", "(95/112)").text(False) == "84.8% (95/112)"
    assert M.Cell("84.8%", "[78.6%, 89.3%]", "(95/112)").text(True) == "84.8% [78.6%, 89.3%] (95/112)"


def test_the_doc_check_reads_numbers_not_names_sections_or_code():
    text = ("### 7.1 The statements\n\nSonnet 5.5 and Qwen3.5-397B, CLI 2.1.286, Section 3.3, `0.999` and\n```\n0.777\n```\n"
            "MVKG scores 0.504 [0.343, 0.756], falls by −0.014 and by -0.7 pp; 84.8% and 95% intervals.\n")
    assert M.number_tokens(text) == ["0.504", "0.343", "0.756", "-0.014", "-0.7", "84.8%", "95%"]


def test_the_doc_check_on_files(tmp_path):
    table = "| score | MVKG |\n|---|---|\n| balanced accuracy | 0.504 [0.343, 0.756] |\n| difference | −0.014 |"
    generated = {"main/B": table, "pct": "| a |\n|---|\n| 95% |"}
    doc = tmp_path / "doc.md"

    def check(text: str) -> list[str]:
        doc.write_text(text, encoding="utf-8")
        return M.check_doc(doc, generated)

    good = f"{table}\n\n| a |\n|---|\n| 95% |\n\nMVKG 0.504; it falls by 0.014 (−0.014) on Sonnet 5.5; 95% intervals.\n"
    assert check(good) == []
    assert any("'0.505'" in p for p in check(good + "\nA stale 0.505.\n"))
    assert any("'+0.014'" in p for p in check(good + "\nA wrong sign: +0.014.\n"))
    assert any("not in the file" in p for p in check(good.replace(table, "")))
    assert any("not one computed now" in p for p in check(good + "\n| x |\n|---|\n| 1 |\n"))


# ---------------------------------------------------------------------------------------
# the committed runs
# ---------------------------------------------------------------------------------------
@pytest.fixture(scope="module")
def comparison():
    with pytest.MonkeyPatch.context() as mp:
        mp.chdir(ROOT)
        c = M.compute(RESAMPLES, t1=False)       # points do not depend on the number of redraws
        return c, M.tables(c)


def _cells(table: str) -> list[list[str]]:
    return [[c.strip() for c in line.strip("|").split("|")] for line in table.splitlines()[2:]]


def _t1_line(path: Path, start: str) -> list[str]:
    line = next(x for x in path.read_text(encoding="utf-8").splitlines() if x.startswith(start))
    return [c.strip() for c in line.strip("|").split("|")]


def _point(text: str) -> str:
    return re.sub(r" \[[^\]]*\]| \(\d+/\d+\)", "", text)


@pytest.mark.parametrize("run", M.RUNS)
def test_each_runs_points_equal_its_committed_t1(comparison, run):
    """The main table's points, parsed back, against the committed T1 tables of results/mvkg_comparison_research142/."""
    _, tables = comparison
    main = {r[0]: r for r in _cells(next(t for t in tables if t.key == "main").render(False))}
    col = 1 if run == "mvkg" else 2
    three = ROOT / M.T1_DIRS[run] / "three_class_version" / "T1.md"
    complete = ROOT / M.T1_DIRS[run] / "complete_version" / "T1.md"
    head = _t1_line(three, "| scientific | 112 |")
    assert main["three-class balanced accuracy"][col] == _point(head[5])
    assert main["three-class macro F1"][col] == _point(head[6])
    assert _point(main["three-class accuracy"][col]) == _point(head[7])
    for label, n in (("supported", 96), ("contradicted", 13), ("not mentioned", 3)):
        t1 = _t1_line(three, f"| scientific | {label} |")
        assert main[f"F1 of {label} ({n} statements)"][col] == _point(t1[7])
    head = _t1_line(complete, "| scientific | 142 |")
    assert main["two-label balanced accuracy"][col] == _point(head[5])
    assert main["two-label macro F1"][col] == _point(head[6])
    assert _point(main["two-label accuracy"][col]) == _point(head[7])
    assert main["binary F1: F1 of unsupported (35 statements)"][col] == head[8]


def test_the_overlap_is_the_counts_scripts(comparison):
    """The rows src.report --subset joins give the same right/wrong pairs as analysis.mvkg_vs_raw_counts."""
    c, _ = comparison
    with pytest.MonkeyPatch.context() as mp:
        mp.chdir(ROOT)
        pin = COUNTS.read_items(COUNTS.DEFAULT_PIN)
        ids = {r["item_id"] for r in pin}
        mgn = COUNTS.rows_for([M._predictions(M.MGN_RUN)], ids, COUNTS.MGN)
        raw = COUNTS.rows_for(COUNTS.raw_files(), ids, COUNTS.RAW)
        COUNTS.apply_reask(raw, COUNTS.raw_files(), COUNTS.reask_files())
        pairs, no_answers = COUNTS.tally(pin, mgn, raw, COUNTS.gold_for(ids, M.FINAL_BIGPILOT_ITEMS.values()))
    assert no_answers == []
    assert M.overlap(c.runs.rows["mvkg"], c.runs.rows["raw"]) == pairs["all"]
    assert pairs["all"] == Counter({("right", "right"): 116, ("wrong", "wrong"): 20, ("right", "wrong"): 3,
                                    ("wrong", "right"): 3})
    assert sorted(c.runs.reasked) == ["triviaplus:train:resp0281:sent00", "triviaplus:train:resp0844:sent00"]


def test_variants_a_and_b_carry_the_same_point_values(comparison):
    _, tables = comparison
    two = [t for t in tables if t.variants]
    assert {t.key for t in two} == {"main", "labels", "sources"}
    for t in two:
        a, b = _cells(t.render(False)), _cells(t.render(True))
        assert len(a) == len(b)
        for row_a, row_b in zip(a, b):
            assert [re.sub(r" \[[^\]]*\]", "", x) for x in row_b] == row_a
        assert "[95% interval]" in t.render(True).splitlines()[0] and "[" not in t.render(False).splitlines()[0]
