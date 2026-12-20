"""``src.report --subset PIN``: a pinned subset of the big pilot reported on its own (for example the MVKG comparison's
142 research-paper statements, MGN against raw Sonnet 5.5).

* the pin is read in its order and checked against its sidecar; an empty pin, a row without an id, an id named twice
  and a pin that does not match its sidecar are refused;
* both runs go through the cut's own join: a run made on the big pilot (MGN) and a run made on the full benchmark (raw
  Sonnet 5.5) are cut to the pin's statements, in the item file's order, every one required once, and the declared
  re-ask fills raw Sonnet's two refusals through ``src.reask``; graded as ``analysis.mvkg_vs_raw_counts``
  grades them, the rows give that module's counts;
* the tables are computed on the subset only and describe it: no big-pilot note, "every statement of this subset", a
  plain "does not apply" for the domain gap, T2, T3 and T4, no run-to-run SD, T9 naming the subset and each run's
  kept rows; without ``--subset`` the sentences the subset replaces are still there;
* a subset that cannot hold (a statement in no item file given, a row missing, an item file holding none of it, a run
  made on another half, another statement set) stops; ``--subset`` needs ``--tables-dir``;
* the run index reads a subset report's statement count from its T9 and lists the MVKG comparison in its own section.

Reads the committed item files, predictions and manifests; every other run here is a synthetic file in tmp. No API
call.
"""

from __future__ import annotations

import json
import shutil
from collections import Counter
from pathlib import Path

import pytest

from analysis import index_runs as IR
from analysis import mvkg_vs_raw_counts as MC
from src import post_stratified_bootstrap as SB
from src import report as REP
from src import report_final as RF
from src.artifacts import read_items
from src.bigpilot_reuse import REUSED
from src.paths import FINAL_BENCHMARK_ITEMS, FINAL_BIGPILOT_ITEMS, MVKG_COMPARISON_REPORTS
from src.schema import GOLD_3CLASS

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
MANIFESTS = REPO / "manifest"
PRED = REPO / "results" / "predictions"
PIN = REPO / "results" / "subsets" / "mvkg_research_142.jsonl"
BIG = {arm: REPO / path for arm, path in FINAL_BIGPILOT_ITEMS.items()}
MGN_RUN = "20261030T115752Z_condMGN_effort_high"
RAW_RUNS = REUSED["sonnet55:plain"]["run_ids"]          # made on the full benchmark: scientific, general
REASK_RUN = REUSED["sonnet55:plain"]["reasked"][0]      # the declared re-ask of its refusals
#: raw Sonnet 5.5's two refusals among the 142 (both CovidQA), asked again and answered by the re-ask
REFUSED = ("triviaplus:train:resp0281:sent00", "triviaplus:train:resp0844:sent00")
#: the bootstrap resamples of the reports built here (never the report's 10,000)
RESAMPLES = 20


def _p(run_id: str) -> Path:
    return PRED / f"predictions_{run_id}.jsonl"


def _pin_ids() -> list[str]:
    return [json.loads(line)["item_id"] for line in PIN.read_text(encoding="utf-8").splitlines() if line.strip()]


def _subset(ids=None) -> RF.Subset:
    return RF.Subset(pin="results/subsets/mvkg_research_142.jsonl", of_set="the big pilot",
                     ids=tuple(_pin_ids() if ids is None else ids))


def _run_file(folder: Path, rid: str, rows: list[dict], items_path: str) -> Path:
    """``folder/predictions_<rid>.jsonl`` and its manifest in ``folder/manifest`` naming ``items_path``."""
    folder.mkdir(parents=True, exist_ok=True)
    path = folder / f"predictions_{rid}.jsonl"
    path.write_text("".join(json.dumps(r) + "\n" for r in rows), encoding="utf-8")
    (folder / "manifest").mkdir(exist_ok=True)
    (folder / "manifest" / f"{rid}.json").write_text(json.dumps({
        "run_id": rid, "items_path": items_path, "model_key": "claude-sonnet-5-5-cc", "prompt_condition": "MGN",
        "sub_condition": "effort_high", "detector": "direct"}), encoding="utf-8")
    return path


# ── the pin ──────────────────────────────────────────────────────────────────────────

def test_the_pin_is_read_in_its_order_and_checked_against_its_sidecar(tmp_path) -> None:
    assert REP._read_pin(PIN) == tuple(_pin_ids())
    assert len(REP._read_pin(PIN)) == 142
    pin = tmp_path / "pin.jsonl"
    pin.write_text('{"item_id": "b"}\n{"item_id": "a"}\n', encoding="utf-8")
    assert REP._read_pin(pin) == ("b", "a")                      # no sidecar: read as it is, in its order
    (tmp_path / "pin.sha256").write_text("0" * 64 + "  pin.jsonl\n", encoding="utf-8")
    with pytest.raises(ValueError, match="does not match its sha256 sidecar"):
        REP._read_pin(pin)


@pytest.mark.parametrize("body, match", [
    ("", "names no statement"),
    ('{"item_id": "a"}\n{"gold_3class": "supported"}\n', "a row without an item_id"),
    ('{"item_id": "a"}\n{"item_id": "a"}\n', "names 1 statement"),
])
def test_a_pin_that_cannot_name_its_statements_is_refused(tmp_path, body, match) -> None:
    pin = tmp_path / "pin.jsonl"
    pin.write_text(body, encoding="utf-8")
    with pytest.raises(ValueError, match=match):
        REP._read_pin(pin)


# ── the join: both runs, one path ────────────────────────────────────────────────────

@pytest.fixture(scope="module")
def joined() -> dict[str, tuple]:
    """Both runs through the cut's join with the pin as the statement set: (rows, T9 notes, run ids) each."""
    subset = _subset()
    return {"mgn": REP._cut_join([(BIG["scientific"], _p(MGN_RUN))], MANIFESTS, subset=subset),
            "raw": REP._cut_join([(BIG["scientific"], _p(RAW_RUNS[0]))], MANIFESTS, reask=[_p(REASK_RUN)],
                                 subset=subset)}


def test_both_runs_are_cut_to_the_pin_in_the_item_files_order(joined) -> None:
    wanted = set(_pin_ids())
    order = [r["item_id"] for r in read_items(BIG["scientific"]) if r["item_id"] in wanted]
    for name in ("mgn", "raw"):
        rows, _, _ = joined[name]
        assert [r["item_id"] for r in rows] == order, name       # the item file's order: the bootstrap reads it
        assert all(r["parse_status"] == "tool_call" and r["pred_3class"] in GOLD_3CLASS for r in rows), name
        assert Counter(r["strata"]["arm_source"] for r in rows) == Counter(
            {"msumbench_medical": 79, "covidqa": 33, "cap_english": 30}), name


def test_raw_sonnets_two_refusals_are_filled_by_the_declared_reask(joined) -> None:
    rows, notes, run_ids = joined["raw"]
    by_id = {r["item_id"]: r for r in rows}
    reasked = {r["item_id"]: r for r in read_items(_p(REASK_RUN))}
    assert set(reasked) == set(REFUSED)
    for item in REFUSED:
        assert (by_id[item]["pred_3class"], by_id[item]["parse_status"]) == (reasked[item]["pred_3class"], "tool_call")
    assert run_ids == [RAW_RUNS[0], REASK_RUN]
    note = next(n for n in notes if n.startswith("**Re-asked refusals.**"))
    assert f"run `{REASK_RUN}` asked again 2 statement(s) that `{RAW_RUNS[0]}` refused" in note
    assert all(f"`{item}`" in note for item in REFUSED)
    # without the re-ask, the run as first recorded: the same two statements are refusals
    first, _, _ = REP._cut_join([(BIG["scientific"], _p(RAW_RUNS[0]))], MANIFESTS, subset=_subset())
    assert sorted(r["item_id"] for r in first if r["parse_status"] == "refusal") == sorted(REFUSED)


@needs_sonnet_full_run
def test_t9_names_the_subset_and_each_runs_kept_rows(joined) -> None:
    raw_note, mgn_note = joined["raw"][1][0], joined["mgn"][1][0]
    for note in (raw_note, mgn_note):
        assert note.startswith("**A pinned subset of the big pilot.** These tables report the 142 statements of the "
                               "pinned subset `results/subsets/mvkg_research_142.jsonl` (item ids only)")
        assert "Every one of the 142 statements has exactly one row here" in note
        assert "each run's own totals" in note and "The answers behind these tables" not in note
        assert "1,956" not in note and "made on" not in note and "cut" not in note
    assert f"`{RAW_RUNS[0]}` (scientific half): 142 rows" in raw_note
    assert f"`{MGN_RUN}` (scientific half): 142 rows" in mgn_note
    assert not any(n.startswith("**Routes.**") for n in joined["raw"][1] + joined["mgn"][1])   # one route


def test_the_rows_grade_as_the_counts_module_grades_them(joined) -> None:
    """The tables' rows and ``analysis.mvkg_vs_raw_counts``'s pairing hold the same answers, re-ask included."""
    ids = set(_pin_ids())
    gold = MC.gold_for(ids, BIG.values())
    raw_ref = MC.rows_for([_p(r) for r in RAW_RUNS], ids, MC.RAW)
    MC.apply_reask(raw_ref, [_p(r) for r in RAW_RUNS], [_p(REASK_RUN)], MANIFESTS)
    mgn_ref = MC.rows_for([_p(MGN_RUN)], ids, MC.MGN)
    for name, ref in (("raw", raw_ref), ("mgn", mgn_ref)):
        rows = joined[name][0]
        assert {r["item_id"]: r["pred_3class"] for r in rows} == {i: ref[i]["pred_3class"] for i in ids}, name
        assert (Counter(MC.grade(r, *gold[r["item_id"]])[0] for r in rows)
                == Counter(MC.grade(ref[i], *gold[i])[0] for i in ids)), name


# ── the tables ───────────────────────────────────────────────────────────────────────

@pytest.fixture(scope="module")
def tables(tmp_path_factory) -> dict[str, Path]:
    out = {}
    for name, preds, reask in (("mgn", _p(MGN_RUN), []), ("raw", _p(RAW_RUNS[0]), [_p(REASK_RUN)])):
        folder = tmp_path_factory.mktemp(f"subset_{name}") / "tables"
        REP.build_all_tables(sources=[(BIG["scientific"], preds)], tables_dir=folder, manifest_dir=MANIFESTS,
                             resamples=RESAMPLES, reask=reask, subset=PIN)
        out[name] = folder
    return out


def _text(folder: Path, name: str) -> str:
    return (folder / name).read_text(encoding="utf-8")


def test_every_table_describes_the_subset_never_the_big_pilot(tables) -> None:
    for name, folder in tables.items():
        assert _text(folder, "T9.md").startswith(
            "This subset's tables are in `three_class_version/` and `complete_version/`"), name
        t1_three, t1_complete = (_text(folder, f"{v}/T1.md") for v in RF.SET_DIRS.values())
        for t1 in (t1_three, t1_complete):
            assert "> **A pinned subset** of the big pilot: the 142 statements named in `" in t1, name
            assert RF._BIGPILOT_NOTE not in t1 and "Primary result" not in t1, name
            assert ("Does not apply here: the domain gap is the scientific arm minus the general arm, and this subset "
                    "holds") in t1, name
            assert "**Run-to-run variation is not shown for a subset.**" in t1, name
            assert "Run-to-run variation, from the mirrored pilot" not in t1, name
            assert "scientific minus general" not in t1, name
        assert ("The **three-class version** of this subset: the 112 of its 142 statements that are in the benchmark's "
                "three-class version, 112 scientific and 0 general") in t1_three, name
        assert ("The **complete version**: every statement of this subset, 142 scientific (CAP's 30 answers included) "
                "and 0 general.") in t1_complete, name
        assert "every statement of the big pilot" not in t1_complete, name
        for version in RF.SET_DIRS.values():
            t2 = _text(folder, f"{version}/T2.md")
            assert ("**Not computed.** Does not apply here: this comparison sets CovidQA against the general arm "
                    "(TRIVIA+ without CovidQA), and this subset holds 33 CovidQA and 0 general-arm statements") in t2
            assert "Read the interval, not the point estimate" not in t2
            for table in ("T3", "T4"):
                assert "Does not apply here: this subset holds no ClimateCheck statement." in _text(
                    folder, f"{version}/{table}.md"), (name, version, table)
            t7 = _text(folder, f"{version}/T7.md")
            assert "**General arm**" not in t7 and "124 long statements" not in t7, (name, version)
            assert "- **Scientific arm**: the same three groups." in t7, (name, version)
            t10 = _text(folder, f"{version}/T10.md")
            assert "The two arms were built" not in t10 and "This subset was not drawn to hold any mix" in t10
            assert "Both arms pooled" not in _text(folder, f"{version}/T11.md"), (name, version)


@pytest.mark.parametrize("version, counts", [
    ("three_class_version", {"msumbench": 79, "triviaplus": 33}),
    ("complete_version", {"cap": 30, "msumbench": 79, "triviaplus": 33}),
])
def test_each_version_holds_the_subsets_statements_with_no_missing_answer(tables, version, counts) -> None:
    for name, folder in tables.items():
        t9 = _text(folder, f"{version}/T9.md")
        rows = [line for line in t9.split("## Parse failures by benchmark", 1)[1].splitlines()
                if line.startswith("| ") and not line.startswith("| benchmark")]
        assert {r.split(" | ")[0][2:]: int(r.split(" | ")[1]) for r in rows} == counts, (name, version)
        assert all(r.split(" | ")[2] == "0" for r in rows), (name, version)       # no parse failure, no refusal
        t1 = _text(folder, f"{version}/T1.md")
        assert f"| scientific | {sum(counts.values())} | " in t1, (name, version)
        assert "Excluded from every score above and counted here" in t1 and ": none." in t1, (name, version)


def test_without_a_subset_the_sentences_it_replaces_are_unchanged() -> None:
    """A report of the big pilot itself keeps every sentence the subset branches replace (the byte-for-byte check of
    the committed big-pilot tables is the strong one; this pins the guards)."""
    rows, _, _ = REP._cut_join([(BIG[a], _p(r)) for a, r in zip(("scientific", "general"), RAW_RUNS)], MANIFESTS)
    complete = SB.attach_documents(rows)
    t7 = RF.t7(complete, 10, "complete")
    assert "This version holds the general arm's 124 long statements" in t7
    assert "- **General arm** (TRIVIA+ without CovidQA)" in t7 and "and ClimateCheck's few long abstracts" in t7
    assert "The two arms were built to hold every band in the same share." in RF.t10(complete, "complete", 10)
    t11 = RF.t11(complete, "complete")
    assert '"Both arms pooled" takes the scientific and general arms together' in t11
    assert RF._T11_CAP_NOTE in t11 and RF._T11_CAP_NOTE_ONE_ARM not in t11


# ── what stops ───────────────────────────────────────────────────────────────────────

def test_a_subset_that_cannot_hold_stops(tmp_path) -> None:
    ids = _pin_ids()
    with pytest.raises(ValueError, match="are in no item file given"):
        REP._cut_join([(BIG["scientific"], _p(MGN_RUN))], MANIFESTS, subset=_subset([*ids, "nowhere:0"]))
    short = _run_file(tmp_path, "20261030T000001Z_condMGN_effort_high", read_items(_p(MGN_RUN))[1:],
                      "items\\items_final_bigpilot_scientific.jsonl")
    with pytest.raises(ValueError, match=r"--subset: 1 of the 142 statements .* have no row in the files given"):
        REP._cut_join([(BIG["scientific"], short)], tmp_path / "manifest", subset=_subset())
    with pytest.raises(ValueError, match="names no statement of"):
        REP._cut_join([(BIG["scientific"], _p(MGN_RUN)), (BIG["general"], _p(RAW_RUNS[1]))], MANIFESTS,
                      subset=_subset())
    with pytest.raises(ValueError, match="--subset: .* was made on the final benchmark's general half"):
        REP._cut_join([(BIG["scientific"], _p(RAW_RUNS[1]))], MANIFESTS, subset=_subset())
    with pytest.raises(ValueError, match="--subset reports a subset of the big pilot or of the final-benchmark pilot"):
        REP._cut_join([(REPO / FINAL_BENCHMARK_ITEMS["scientific"], _p(RAW_RUNS[0]))], MANIFESTS, subset=_subset())


def test_a_subset_report_stops_before_writing_and_a_reask_still_needs_a_cut_or_a_subset(tmp_path) -> None:
    with pytest.raises(ValueError, match="names no statement of"):
        REP.build_all_tables(sources=[(BIG["general"], _p(RAW_RUNS[1]))], tables_dir=tmp_path / "t",
                             manifest_dir=MANIFESTS, resamples=10, subset=PIN)
    assert not (tmp_path / "t").exists()
    with pytest.raises(ValueError, match="--reask goes with --cut or --subset"):
        REP.build_all_tables(sources=[(BIG["scientific"], _p(RAW_RUNS[0]))], tables_dir=tmp_path / "u",
                             manifest_dir=MANIFESTS, reask=[_p(REASK_RUN)])


def test_the_cli_needs_a_tables_dir_and_aborts_a_bad_subset_cleanly(tmp_path, capsys) -> None:
    with pytest.raises(SystemExit) as stop:
        REP._main(["--subset", str(PIN), "--items", str(BIG["scientific"]), "--predictions", str(_p(MGN_RUN))])
    assert stop.value.code == 2 and "--subset needs --tables-dir" in capsys.readouterr().err
    code = REP._main(["--subset", str(PIN), "--items", str(REPO / FINAL_BENCHMARK_ITEMS["scientific"]),
                      "--predictions", str(_p(RAW_RUNS[0])), "--tables-dir", str(tmp_path / "t"),
                      "--manifest-dir", str(MANIFESTS), "--resamples", "10"])
    assert code == 1
    assert "ABORT: --subset reports a subset of the big pilot or of the final-benchmark pilot" in capsys.readouterr().out
    assert not (tmp_path / "t").exists()


# ── the run index ────────────────────────────────────────────────────────────────────

def test_the_run_index_lists_the_mvkg_comparison_with_each_reports_statement_count(tables, tmp_path) -> None:
    root = tmp_path / IR.MVKG_COMPARISON
    for name, key in zip(MVKG_COMPARISON_REPORTS, ("mgn", "raw")):
        (root / name).mkdir(parents=True)
        shutil.copyfile(tables[key] / "T9.md", root / name / "T9.md")
    (root / "README.md").write_text("the comparison's README\n", encoding="utf-8")
    runs = IR.scan_mvkg_comparison(tmp_path)
    assert [r.name for r in runs] == sorted(MVKG_COMPARISON_REPORTS)
    assert [r.n_items for r in runs] == [142, 142]                 # from T9, never the whole runs' row counts
    assert [r.run_id for r in runs] == [MGN_RUN, f"{RAW_RUNS[0]} + {REASK_RUN}"]
    text = IR.render({}, [], runs)
    assert f"## `{IR.MVKG_COMPARISON}/` - MGN and raw Sonnet 5.5 on the same 142 research-paper statements" in text
    assert "**2 run directories**" in text
    assert IR.render({}, []) == IR.render({}, [], [])              # no section, and nothing else moves, without it
