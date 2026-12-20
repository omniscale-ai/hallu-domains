"""The band-matched arms with CAP added, as a projection
(``src/sample_bandmatched_arms_cap.py`` and the label-scheme hooks it uses in
``src/sample_bandmatched_arms.py``).

Two layers. The synthetic tests pin the rules: a cell holding CAP is matched on two labels and
one without CAP on three, the merge test each takes, the two-class draw, the refusal of a
two-class record anywhere it does not belong, and the CLI's guards. The ``dataset``-marked tests
pin the build: the committed report is what a fresh build renders, the current version is
untouched, and every promise of the CAP version holds.
"""

from __future__ import annotations

import hashlib
import re
from collections import Counter
from pathlib import Path

import pytest

from src import sample_bandmatched_arms as B
from src import sample_bandmatched_arms_cap as K
from src.loaders import cap_english as CAPL
from src.loaders.msumbench import DEFAULT_FILE as MSUMBENCH_FILE
from src.sample_matched_arms import ARM_GENERAL, ARM_SCIENTIFIC

REPO = Path(__file__).resolve().parents[1]
needs_data = pytest.mark.skipif(
    not ((REPO / MSUMBENCH_FILE).is_file() and (REPO / CAPL.DEFAULT_TEXT_DIR).is_dir()),
    reason="the MSumBench release or the CAP release and extraction are not on disk here")


def _item(item_id: str, n_chars: int, gold: str, *, cluster: str | None = None) -> dict:
    return {
        "item_id": item_id, "benchmark": "triviaplus", "domain": "general", "task_type": "rag_qa_faithfulness",
        "cluster_id": cluster or f"c:{item_id}", "evidence": "e" * n_chars, "query": None, "candidate": "c",
        "gold_3class": gold, "gold_binary": 0 if gold == "supported" else 1, "gold_label_source": "test",
        "strata": {"src": "nq"}, "evidence_chars": n_chars, "candidate_chars": 1, "sample_weight": 1.0,
    }


def _cap(index: str, n_chars: int, not_supported: bool, *, paper: str = "P1") -> dict:
    answer = CAPL.CapAnswer(index=index, split="test", paper=paper, question="Q?", answer="A.",
                            model_id=CAPL.VICUNA, with_abstract=False,
                            has_factual_mistakes="y" if not_supported else "n", has_fluency_mistakes="n",
                            main_text="e" * n_chars)
    return CAPL.answer_record(answer)


def _labels(n_sup: int, n_con: int, n_nm: int, at: int, prefix: str) -> list[dict]:
    out = []
    for gold, n in (("supported", n_sup), ("contradicted", n_con), ("not_mentioned", n_nm)):
        out += [_item(f"{prefix}:{gold}:{at}:{k}", at, gold) for k in range(n)]
    return out


def _caps(n_sup: int, n_ns: int, at: int, prefix: str = "en-tst") -> list[dict]:
    return ([_cap(f"{prefix}-{at}{k}", at, False, paper=f"P{at}{k % 3}") for k in range(n_sup)]
            + [_cap(f"{prefix}-{at}9{k}", at, True, paper=f"P{at}{k % 3}") for k in range(n_ns)])


# ── the schemes ───────────────────────────────────────────────────────────────────────

def test_the_two_labels_come_from_gold_binary():
    assert K.TWO_CLASS.of(_item("x", 10, "supported")) == "supported"
    assert K.TWO_CLASS.of(_item("x", 10, "contradicted")) == "not_supported"
    assert K.TWO_CLASS.of(_item("x", 10, "not_mentioned")) == "not_supported"
    assert K.TWO_CLASS.of(_cap("en-tst-1", 10, True)) == "not_supported"
    assert K.TWO_CLASS.of(_cap("en-tst-2", 10, False)) == "supported"


def test_a_cap_answer_can_never_be_counted_on_three_labels():
    with pytest.raises(B.BandMatchError, match="not one of the three-class labels"):
        B.THREE_CLASS.count([_cap("en-tst-1", 10, True)])


def test_a_cell_is_two_class_exactly_when_its_scientific_pool_holds_cap():
    assert K.cap_scheme_for([_item("x", 10, "supported"), _cap("en-tst-1", 10, True)]) is K.TWO_CLASS
    assert K.cap_scheme_for([_item("x", 10, "supported")]) is B.THREE_CLASS
    assert K.cap_scheme_for([]) is B.THREE_CLASS


def test_without_a_scheme_every_cell_is_three_class_as_before():
    gen = _labels(10, 4, 2, 25_000, "g") + _labels(8, 3, 1, 45_000, "g")
    sci = _labels(9, 3, 2, 25_000, "s") + _labels(7, 2, 1, 45_000, "s")
    plan = B.plan_band(">=20K", sci, gen)
    assert all(plan.scheme(c.name) is B.THREE_CLASS for c in plan.cells)
    assert set(plan.take[ARM_GENERAL][plan.cells[0].name]) == set(B.LABELS)


# ── merging and matching with CAP ─────────────────────────────────────────────────────

def test_a_step_with_cap_is_matchable_on_two_labels_where_three_would_force_a_merge():
    """The scientific pool from 40K has no contradicted and no not-mentioned item, only CAP's
    not-supported answers: on two labels that step stands (after the empty steps above it fold
    in), on three it must merge into 20K-40K."""
    gen = _labels(10, 4, 2, 25_000, "g") + _labels(8, 3, 1, 45_000, "g")
    sci = _labels(9, 3, 2, 25_000, "s") + _labels(7, 0, 0, 45_000, "s") + _caps(1, 4, 45_000)
    cells, _ = B.plan_cells(">=20K", sci, gen, scheme_for=K.cap_scheme_for)
    assert [c.name for c in cells] == ["20K-40K", ">=40K"]
    no_cap = [s for s in sci if s["benchmark"] != "cap"]
    cells3, merges3 = B.plan_cells(">=20K", no_cap, gen)
    assert [c.name for c in cells3] == [">=20K"]
    assert merges3[-1]["step"] == ">=40K" and "contradicted or not-mentioned" in merges3[-1]["reason"]


def test_a_step_with_cap_still_needs_every_two_class_label_the_general_step_has():
    gen = _labels(10, 4, 2, 25_000, "g") + _labels(8, 3, 1, 45_000, "g")
    sci = _labels(9, 3, 2, 25_000, "s") + _caps(0, 5, 45_000)          # no supported item at 45K
    cells, merges = B.plan_cells(">=20K", sci, gen, scheme_for=K.cap_scheme_for)
    reasons = {m["step"]: m["reason"] for m in merges}
    assert reasons[">=40K"] == "the scientific pool has no supported item there, which the general shares need"


def test_a_step_without_cap_keeps_the_three_label_test():
    gen = _labels(10, 4, 2, 25_000, "g") + _labels(8, 3, 1, 45_000, "g")
    sci = _caps(3, 6, 25_000) + _labels(7, 2, 0, 45_000, "s")          # 45K: no not-mentioned, no CAP
    _, merges = B.plan_cells(">=20K", sci, gen, scheme_for=K.cap_scheme_for)
    assert any(m["step"] == ">=40K" and "no not-mentioned item" in m["reason"] for m in merges)


def test_a_two_class_band_takes_the_general_pools_two_shares_and_keeps_every_general_item():
    gen = _labels(30, 10, 5, 13_000, "g")                                # 30 supported : 15 not
    sci = _labels(40, 2, 1, 13_000, "s") + _caps(1, 5, 13_000)
    plan = B.plan_band("12K-20K", sci, gen, scheme_for=K.cap_scheme_for)
    assert plan.scheme("12K-20K") is K.TWO_CLASS
    assert plan.take[ARM_GENERAL]["12K-20K"] == {"supported": 30, "not_supported": 15}
    # 8 not-supported items in all (2 + 1 + CAP's 5); 25 is the largest size whose split fits them
    assert plan.take[ARM_SCIENTIFIC]["12K-20K"] == {"supported": 17, "not_supported": 8}
    assert B._within_rounding(plan.take[ARM_SCIENTIFIC]["12K-20K"], plan.pool[ARM_GENERAL]["12K-20K"])


def test_the_two_class_draw_pools_contradicted_not_mentioned_and_cap():
    gen = _labels(30, 10, 5, 13_000, "g")
    sci = _labels(40, 2, 1, 13_000, "s") + _caps(1, 5, 13_000)
    plan = B.plan_band("12K-20K", sci, gen, scheme_for=K.cap_scheme_for)
    kept, acc = B.draw_arm(ARM_SCIENTIFIC, [plan], sci)
    ns = [i for i, _ in kept if K.TWO_CLASS.of(i) == "not_supported"]
    assert len(ns) == 8 and {i["benchmark"] for i in ns} == {"triviaplus", "cap"}   # every one of them
    assert sum(1 for i in ns if i["benchmark"] == "cap") == 5


def test_a_two_class_record_is_refused_where_no_validator_is_given():
    cell = B.Cell("12K-20K", 12_000, 20_000, ())
    with pytest.raises(B.BandMatchError, match="without a three-class label"):
        B.stamp(_cap("en-tst-1", 13_000, True), ARM_SCIENTIFIC, cell, (None, 0))
    row = B.stamp(_cap("en-tst-1", 13_000, True), ARM_SCIENTIFIC, cell, (None, 0),
                  validate_two_class=CAPL.validate_answer_record)
    assert row["strata"]["arm_source"] == "cap_english" and row["gold_3class"] is None


def test_the_cap_source_registry():
    assert B.source_of(_cap("en-tst-1", 10, True)) == "cap_english"
    assert K.CAP_ARM_SOURCES["cap_english"] == (ARM_SCIENTIFIC, "CAP English")
    assert list(K.CAP_ARM_SOURCES)[-1] == "triviaplus_general"
    assert re.fullmatch(K.CAP_ID_PATTERNS["cap_english"][1], "cap:en-train2-515")
    assert "cap_english" not in B.ARM_SOURCES        # the current build knows no CAP source


def test_cap_dedup_groups_are_numbered_after_the_builds_own():
    assert K._renumber("dup-0001", 94) == "dup-0095"
    assert K._renumber(None, 94) is None


# ── the CLI ───────────────────────────────────────────────────────────────────────────

def test_writing_over_the_report_is_refused_before_anything_loads(monkeypatch, tmp_path, capsys):
    target = tmp_path / "report.md"
    target.write_text("x", encoding="utf-8")
    monkeypatch.setattr(K, "REPORT_PATH", target)
    monkeypatch.setattr(K, "build_cap", lambda *_: pytest.fail("the guard must fire before the build"))
    assert K._main([]) == 1
    assert "refusing to overwrite" in capsys.readouterr().err
    assert target.read_text(encoding="utf-8") == "x"


def test_a_dry_run_writes_nothing(monkeypatch, tmp_path):
    target = tmp_path / "report.md"
    monkeypatch.setattr(K, "REPORT_PATH", target)
    monkeypatch.setattr(K, "build_cap", lambda *_: {"stub": True})
    monkeypatch.setattr(K, "render_cap_report", lambda built: "the report\n")
    monkeypatch.setattr(K, "print_summary", lambda built: None)
    assert K._main(["--dry-run"]) == 0 and not target.exists()
    assert K._main([]) == 0 and target.read_text(encoding="utf-8") == "the report\n"


# ── the build (dataset) ───────────────────────────────────────────────────────────────

@pytest.fixture(scope="module")
def built():
    return K.build_cap()


def _sha(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


@needs_data
@pytest.mark.dataset
def test_the_current_version_is_untouched(built):
    """The build rebuilds it from the same pools and requires the frozen bytes; it writes no item file."""
    for arm, path in B.ITEM_PATHS.items():
        assert (REPO / path).read_bytes() == B.serialize(built["base"]["arms"][arm])
    assert _sha(REPO / B.ITEM_PATHS[ARM_SCIENTIFIC]).startswith("b6e3bd94")
    assert _sha(REPO / B.ITEM_PATHS[ARM_GENERAL]).startswith("d3d8adea")


@needs_data
@pytest.mark.dataset
def test_cap_in_the_scientific_arm(built):
    arms = built["cap"]["arms"]
    cap = [r for r in arms[ARM_SCIENTIFIC] if r["strata"]["arm_source"] == "cap_english"]
    assert len(cap) == 179 and sum(r["gold_binary"] for r in cap) == 125
    assert Counter(r["strata"]["arm_band"] for r in cap) == {"12K-20K": 19, ">=20K": 160}
    assert all(r["gold_3class"] is None for r in cap)
    assert not any(r["benchmark"] == "cap" for r in arms[ARM_GENERAL])
    assert len(arms[ARM_SCIENTIFIC]) == 2_266 and len(arms[ARM_GENERAL]) == 3_124


@needs_data
@pytest.mark.dataset
def test_caps_removals_reproduce_the_audit_and_the_copy_rule(built):
    pool = built["cap"]["pools"]["cap_english"]
    drops = {d["rule"]: sum(d["removed"].values()) for d in pool.drops}
    assert drops == {"section4:empty": 17, "section4:declines": 29, "section4:no_statement": 44,
                     "section4:conflicting_repeat": 2, "section4:not_fluent": 98,
                     "dedup_conflict": 0, "dedup_duplicate": 20}
    assert len(pool.pool) == 378 and sum(r["gold_binary"] for r in pool.pool) == 324


@needs_data
@pytest.mark.dataset
def test_bands_without_cap_hold_the_frozen_items(built):
    with_cap = K.cap_bands(built["cap"]["plans"], built["cap"]["pools"])
    assert with_cap == {"12K-20K", ">=20K"}
    for arm, path in B.ITEM_PATHS.items():
        frozen = [r for r in B.read_items(REPO / path) if r["strata"]["arm_band"] not in with_cap]
        now = [r for r in built["cap"]["arms"][arm] if r["strata"]["arm_band"] not in with_cap]
        assert B.serialize(sorted(now, key=lambda r: r["item_id"])) == B.serialize(frozen)


@needs_data
@pytest.mark.dataset
def test_every_cell_is_matched_on_its_own_labels(built):
    res = built["cap"]
    B.check_arms(res["arms"], res["plans"], sources=K.CAP_ARM_SOURCES, id_patterns=K.CAP_ID_PATTERNS)
    K.check_cap(res, {arm: B.read_items(REPO / p) for arm, p in B.ITEM_PATHS.items()})
    schemes = {(p.band, c.name): p.scheme(c.name).name for p in res["plans"] for c in p.cells}
    assert schemes == {("<1K", "<1K"): "three-class", ("1K-2.5K", "1K-2.5K"): "three-class",
                       ("2.5K-5K", "2.5K-5K"): "three-class", ("5K-12K", "5K-12K"): "three-class",
                       ("12K-20K", "12K-20K"): "two-class", (">=20K", "20K-40K"): "two-class",
                       (">=20K", "40K-60K"): "two-class", (">=20K", "60K-80K"): "two-class",
                       (">=20K", ">=80K"): "two-class"}
    long_plan = next(p for p in res["plans"] if p.band == ">=20K")
    assert [(m["step"], m["merged_with"]) for m in long_plan.merges] == [(">=100K", "80K-100K")]


@needs_data
@pytest.mark.dataset
def test_the_label_shares_are_within_rounding_on_the_matched_labels(built):
    for row in K.cap_label_gaps(built["cap"]["arms"], built["cap"]["plans"]):
        n_s, n_g = row["shares"][ARM_SCIENTIFIC]["n"], row["shares"][ARM_GENERAL]["n"]
        assert row["max_abs_gap"] < 100 * (1 / n_s + 1 / n_g), row


@needs_data
@pytest.mark.dataset
def test_the_accounting_closes(built):
    for arm, acc in built["cap"]["accounting"].items():
        for (band, source), v in acc.items():
            assert v["pool"] == v["lost_to_labels"] + v["lost_to_length"] + v["kept"]
            if band not in B.LENGTH_STEPS:
                assert v["lost_to_length"] == 0
