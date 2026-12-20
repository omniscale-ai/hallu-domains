"""The big pilot's run, report and statistics wiring (the paper reports the big pilot,
``items/items_final_bigpilot_*``, 479 + 491 verbatim rows of the final matched benchmark).

* the big pilot's files are recognised by name and by content, and every run path names its statement set;
* ``src.run`` treats them as the final family: a fresh cache, no ``--limit``, the lenient + list prompt by default;
* ``--check-run`` holds a big-pilot run to its 970 statements, and a run reused from the full benchmark is cut to them
  by item id, every statement required once (a refusal row counts as present), with no cache to check;
* ``src.report --cut`` writes both versions' tables from a reused run: T9 names the runs the answers came from, T1
  names the big pilot and its primary result, T2 is computed with one warning line read from the run, the rows come
  in the big-pilot files' order, and a cut that cannot hold (another statement set, another half, a missing
  statement) stops;
* on the full benchmark and the final-benchmark pilot nothing is primary any more;
* the statistics score a run on its statement set, cut only when asked, name its routes, and never compare two
  statement sets; the comparisons list is the big pilot's, with the full benchmark's kept, nothing primary there;
* ``src.bigpilot_reuse`` names the reused runs once and checks every cut; brief seeding copies only briefs written
  with the run's own settings.

Reads the committed item files, predictions and manifests; every other run here is a synthetic file in tmp. No API
call, no Claude CLI call, no network.
"""

from __future__ import annotations

import functools
import json
import random
import re
import shutil
from collections import Counter
from pathlib import Path

import numpy as np
import pytest

from analysis import final_benchmark_main as FM
from analysis import final_benchmark_stats as FS
from src import bigpilot_reuse as BR
from src import briefs as BF
from src import final_benchmark as FB
from src import post_stratified_bootstrap as SB
from src import report as REP
from src import report_final as RF
from src import run as R
from src.artifacts import read_items, sha256_file
from src.bigpilot_reuse import CLAIMFIX, REUSED
from src.paths import (FINAL_BENCHMARK_ITEMS, FINAL_BENCHMARK_THREECLASS_ITEMS, FINAL_BIGPILOT_ITEMS,
                       FINAL_BIGPILOT_SHA256, FINAL_PILOT_ITEMS)
from src.schema import GOLD_3CLASS
from src.score import SEED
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

REPO = Path(__file__).resolve().parents[1]
MANIFESTS = REPO / "manifest"
PRED = REPO / "results" / "predictions"
ARMS = ("scientific", "general")
BIG = {arm: REPO / path for arm, path in FINAL_BIGPILOT_ITEMS.items()}
FULL = {arm: REPO / path for arm, path in FINAL_BENCHMARK_ITEMS.items()}
PILOT = {arm: REPO / path for arm, path in FINAL_PILOT_ITEMS.items()}
#: measured on this repository's data: each half, and its share of the three-class version
N_BIG = {"scientific": 479, "general": 491}
N_BIG_THREE = {"scientific": 449, "general": 460}
#: refusal rows each reused run holds among the big pilot's statements (present, never answered)
REFUSALS = {"sonnet55:plain": 2, "opus55:plain": 7, "sonnet55:wrapper": 2}
SONNET = REUSED["sonnet55:plain"]["run_ids"]
OPUS = REUSED["opus55:plain"]["run_ids"]
REASK = REUSED["sonnet55:plain"]["reasked"]          # its two big-pilot refusals, asked again and answered
#: the bootstrap resamples of the cut report built once for this module (never the report's 10,000)
REPORT_RESAMPLES = 40


@pytest.fixture(scope="module")
def big() -> dict[str, list[dict]]:
    return FB.bigpilot_items()


def _ids(rows) -> list[str]:
    return [r["item_id"] for r in rows]


def _rows(path: Path) -> list[dict]:
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]


def _preds(run_ids) -> list[Path]:
    return [PRED / f"predictions_{rid}.jsonl" for rid in run_ids]


def _as_recorded(path: Path | str) -> str:
    """An item file as a manifest written on Windows records it (``items\\<name>``)."""
    return "items\\" + Path(path).name


def _answers(ids, *, model: str = "claude-sonnet-5-5-cc", condition: str = "AN", pred: str = "supported",
             detector: str = "direct") -> list[dict]:
    return [{"item_id": i, "pred_3class": pred, "parse_status": "tool_call", "model": model,
             "prompt_condition": condition, "sub_condition": "effort_high", "detector": detector} for i in ids]


def _run_file(folder: Path, rid: str, rows: list[dict], items_path: str | None, *,
              model: str = "claude-sonnet-5-5-cc", condition: str = "AN") -> Path:
    """``folder/predictions_<rid>.jsonl`` and, unless ``items_path`` is None, its manifest in ``folder/manifest``
    naming that item file, as src.run writes them."""
    folder.mkdir(parents=True, exist_ok=True)
    path = folder / f"predictions_{rid}.jsonl"
    path.write_text("".join(json.dumps(r) + "\n" for r in rows), encoding="utf-8")
    if items_path is not None:
        (folder / "manifest").mkdir(exist_ok=True)
        (folder / "manifest" / f"{rid}.json").write_text(json.dumps({
            "run_id": rid, "items_path": items_path, "model_key": model, "prompt_condition": condition,
            "sub_condition": "effort_high", "detector": "direct"}), encoding="utf-8")
    return path


def _copy_manifest(rid: str, folder: Path) -> None:
    (folder / "manifest").mkdir(parents=True, exist_ok=True)
    shutil.copyfile(MANIFESTS / f"{rid}.json", folder / "manifest" / f"{rid}.json")


def _cache(root: Path, n: int) -> Path:
    for k in range(n):
        sub = root / f"{k % 256:02x}"
        sub.mkdir(parents=True, exist_ok=True)
        (sub / f"key{k}.json").write_text("{}", encoding="utf-8")
    return root


def _pin_ids() -> list[str]:
    return [json.loads(line)["item_id"] for line in (REPO / BR.CLAIMFIX_PIN).read_text(encoding="utf-8").splitlines()
            if line.strip()]


# ── the files and the statement sets ─────────────────────────────────────────────────

def test_the_big_pilot_files_are_recognised_by_name_and_by_content(tmp_path) -> None:
    for arm, path in BIG.items():
        assert sha256_file(path) == FINAL_BIGPILOT_SHA256[arm]
        assert FB.is_final_bigpilot_file(path) and FB.is_final_family_file(path)
        assert not FB.is_final_pilot_file(path) and not FB.is_final_benchmark_file(path)
        copy = tmp_path / f"renamed_{arm}.jsonl"
        shutil.copyfile(path, copy)
        assert FB.is_final_bigpilot_file(copy) and FB.is_final_family_file(copy)          # by its sha256
    for path in (*PILOT.values(), *FULL.values(), REPO / "items/items_mirror_pilot_general.jsonl",
                 REPO / FINAL_BENCHMARK_THREECLASS_ITEMS["general"]):
        assert not FB.is_final_bigpilot_file(path), path
    assert not FB.is_final_bigpilot_file(None) and not FB.is_final_bigpilot_file("")


@pytest.mark.parametrize("path, expected", [
    (FINAL_BIGPILOT_ITEMS["scientific"], "bigpilot"),
    ("items\\items_final_bigpilot_general.jsonl", "bigpilot"),        # a manifest's Windows form
    (FINAL_PILOT_ITEMS["general"], "pilot"),
    ("items\\items_bandmatched_four_scientific.jsonl", "final"),
    (FINAL_BENCHMARK_ITEMS["general"], "final"),
    (FINAL_BENCHMARK_THREECLASS_ITEMS["general"], None),               # never run: no statement set of its own
    ("items/items_mirror_pilot_general.jsonl", None),
    (None, None),
    ("", None),
])
def test_statement_set_of(path, expected) -> None:
    assert FB.statement_set_of(path) == expected


def test_each_statement_set_has_its_two_halves(big) -> None:
    assert FB.STATEMENT_SETS == {"final": "the final benchmark", "pilot": "the final-benchmark pilot",
                                 "bigpilot": "the big pilot"}
    assert FB.set_items("bigpilot") == big
    assert {arm: len(rows) for arm, rows in big.items()} == N_BIG
    assert {arm: len(rows) for arm, rows in FB.set_items("pilot").items()} == {"scientific": 300, "general": 300}
    assert {arm: len(rows) for arm, rows in FB.set_items("final").items()} == {"scientific": 1_956, "general": 2_009}
    three = FB.three_class_ids()
    assert {arm: sum(r["item_id"] in three for r in rows) for arm, rows in big.items()} == N_BIG_THREE
    for arm in ARMS:
        assert all(r["strata"]["arm"] == arm for r in big[arm])
        assert set(_ids(FB.pilot_items()[arm])) <= set(_ids(big[arm]))      # the final pilot's 600 inside
    with pytest.raises(FB.FinalBenchmarkError, match="unknown statement set"):
        FB.set_items("mirror")


@pytest.mark.parametrize("key, expected", [
    ("claude-sonnet-5-5-cc", "claude-sonnet-5-5-cc (Claude Code CLI)"),
    ("claude-sonnet-5-5-api", "claude-sonnet-5-5-api (Anthropic API)"),
    ("gpt-6-luna", "gpt-6-luna (OpenAI API)"),
    ("no-such-model", "no-such-model"),
    (None, "unknown route"),
])
def test_route_of_names_the_route_a_model_key_answers_through(key, expected) -> None:
    assert FB.route_of(key) == expected


def test_the_runner_text_check_names_the_big_pilot(monkeypatch, big) -> None:
    item = dict(next(r for r in big["scientific"] if r["benchmark"] == "climatecheck"), evidence="doc", query=None,
                candidate="claim")
    monkeypatch.setattr(FB, "read_text_digests", lambda path=None: {item["item_id"]: FB.digest_record(item)})
    spec = type("Spec", (), {"key": "probe-model", "accepts_images": False})()
    assert FB.check_runner_texts(BIG["scientific"], [item], spec) == (
        "big pilot: 1 hydrated statement(s) match the committed text digests")


# ── src.run on a big-pilot file (no call: every case stops before one) ────────────────

def _run(items_path: Path, **kw):
    args = dict(items_path=items_path, condition=FB.PLAIN_CONDITION, sub_condition="effort_high", limit=None,
                pilot=False, cache_dir=Path("caches/cache_never_used_by_a_test"), results_dir=Path("results"),
                daily_budget=None, skip_quota_check=True, model="claude-sonnet-5-5-cc")
    args.update(kw)
    return R.run(**args)


def test_run_refuses_the_shared_cache_on_the_big_pilot(capsys) -> None:
    assert _run(BIG["general"], cache_dir=Path("cache")) == 1
    out = capsys.readouterr().out
    assert "is the big pilot, and --cache-dir is the SHARED cache/" in out


def test_run_refuses_a_limit_on_the_big_pilot(capsys) -> None:
    assert _run(BIG["scientific"], limit=10) == 1
    out = capsys.readouterr().out
    assert "strata.arm = scientific" in out and "ABORT: --limit 10 on a matched-arm item file" in out


def test_run_refuses_an_original_prompt_on_the_big_pilot(capsys) -> None:
    assert _run(BIG["general"], condition="A") == 1
    assert "is an ORIGINAL prompt" in capsys.readouterr().out


def test_the_plain_detector_defaults_to_the_lenient_list_prompt_on_the_big_pilot(monkeypatch) -> None:
    seen: dict = {}
    monkeypatch.setattr(R, "run", lambda **kw: seen.update(kw) or 0)
    rest = ["--model", "claude-sonnet-5-5-cc", "--sub", "effort_high", "--cache-dir", "cache_run1_never_used"]
    assert R._main(["--items", str(FINAL_BIGPILOT_ITEMS["general"]), *rest]) == 0
    assert seen["condition"] == FB.PLAIN_CONDITION == "AN"
    assert R._main(["--items", str(FINAL_BIGPILOT_ITEMS["general"]), "--original-prompt", *rest]) == 0
    assert seen["condition"] == "A"
    assert R._main(["--items", "items/items_mirror_pilot_general.jsonl", *rest]) == 0
    assert seen["condition"] == "A"


# ── the check after a run ─────────────────────────────────────────────────────────────

def test_the_check_after_a_big_pilot_run(tmp_path, big) -> None:
    rids = {"scientific": "20991231T000000Z_condAN_effort_high", "general": "20991231T000001Z_condAN_effort_high"}
    preds = [_run_file(tmp_path, rids[arm], _answers(_ids(big[arm]), model="claude-sonnet-5-5-api"),
                       _as_recorded(FINAL_BIGPILOT_ITEMS[arm])) for arm in ARMS]
    manifests = tmp_path / "manifest"
    assert FB.run_benchmark(preds, manifests) == "bigpilot"
    problems, lines = FB.check_run(preds, _cache(tmp_path / "cache_run1_big", 970), manifests)
    assert problems == []
    assert lines[0] == "the big pilot: 970 of 970 statements have a prediction row; by status: {'tool_call': 970}"
    assert "970 entries; answered statements (a cached call each): 970" in lines[1]
    problems, _ = FB.check_run(preds, _cache(tmp_path / "cache_run1_shared", 975), manifests)
    assert any("not one to one" in p for p in problems)
    # held to the big pilot: three statements short, and one row outside it
    outside = next(i for i in _ids(FB.complete_items()["general"]) if i not in set(_ids(big["general"])))
    short = _run_file(tmp_path / "short", rids["general"], _answers([*_ids(big["general"])[3:], outside]),
                      _as_recorded(FINAL_BIGPILOT_ITEMS["general"]))
    _run_file(tmp_path / "short", rids["scientific"], _answers(_ids(big["scientific"])),
              _as_recorded(FINAL_BIGPILOT_ITEMS["scientific"]))
    problems, _ = FB.check_run([tmp_path / "short" / preds[0].name, short], _cache(tmp_path / "cache_run1_s", 968),
                               tmp_path / "short" / "manifest")
    assert any(p.startswith("3 statement(s) have no prediction row") for p in problems)
    assert any("1 prediction row(s) are for statements outside the big pilot" in p for p in problems)
    assert not any("stop and ask" in p for p in problems)          # only a cut run is told to stop and ask


@pytest.mark.parametrize("key", [
    pytest.param(k, marks=pytest.mark.skipif(not all(_whole_run(r) for r in REUSED[k]["run_ids"]),
                                             reason="this run is not whole in this copy of the repository"))
    for k in sorted(REUSED)])
def test_a_reused_run_cut_to_the_big_pilot_holds_it_and_needs_no_cache(key) -> None:
    problems, lines = FB.check_run(_preds(REUSED[key]["run_ids"]), None, MANIFESTS, cut_to="bigpilot")
    assert problems == []
    n = REFUSALS[key]
    assert lines[0] == ("the big pilot: 970 of 970 statements have a prediction row; by status: "
                        f"{{'refusal': {n}, 'tool_call': {970 - n}}}")
    assert lines[1].startswith("cut: 970 of the 3,965 rows of 2 file(s) made on the final matched benchmark "
                               "are big-pilot statements and are kept, the other 2,995 are left out (")
    assert all(f"predictions_{rid}.jsonl" in lines[1] for rid in REUSED[key]["run_ids"])
    assert lines[1].endswith("; 0 row(s) from file(s) made on the big pilot")
    assert lines[2:] == ["no file was made on the big pilot: no new call to check against a cache"]


def test_a_cut_missing_statements_is_told_to_stop_and_ask(tmp_path, big) -> None:
    sci, gen = _preds(SONNET)
    dropped = set(_ids(big["scientific"])[:3])
    short = _run_file(tmp_path, "20991231T010000Z_condAN_effort_high",
                      [r for r in _rows(sci) if r["item_id"] not in dropped],
                      _as_recorded(FINAL_BENCHMARK_ITEMS["scientific"]))
    _copy_manifest(SONNET[1], tmp_path)
    problems, lines = FB.check_run([short, gen], None, tmp_path / "manifest", cut_to="bigpilot")
    assert len(problems) == 1 and problems[0].startswith("3 statement(s) have no prediction row")
    assert "stop and ask" in problems[0] and lines[0].startswith("the big pilot: 967 of 970")


@needs_full_runs
def test_a_big_pilot_half_and_a_full_benchmark_half_are_one_run_only_through_a_cut(tmp_path, big) -> None:
    sci = _preds(SONNET)[0]
    _copy_manifest(SONNET[0], tmp_path)
    fresh = _run_file(tmp_path, "20991231T020000Z_condAN_effort_high", _answers(_ids(big["general"])),
                      _as_recorded(FINAL_BIGPILOT_ITEMS["general"]))
    manifests = tmp_path / "manifest"
    with pytest.raises(FB.FinalBenchmarkError, match="one statement set") as refused:
        FB.check_run([sci, fresh], tmp_path / "cache_run1_x", manifests)
    assert "the big pilot and the final benchmark" in str(refused.value)
    assert "--cut-to-bigpilot" in str(refused.value)
    # reused: the full-benchmark half is cut, the big-pilot half taken whole, and its cache checked one to one
    with pytest.raises(FB.FinalBenchmarkError, match="needs the run's --cache-dir"):
        FB.check_run([sci, fresh], None, manifests, cut_to="bigpilot")
    problems, lines = FB.check_run([sci, fresh], _cache(tmp_path / "cache_run1_gen", 491), manifests,
                                   cut_to="bigpilot")
    assert problems == [] and lines[0].startswith("the big pilot: 970 of 970")
    assert "cut: 479 of the 1,956 rows of 1 file(s)" in lines[1]
    assert lines[1].endswith("; 491 row(s) from file(s) made on the big pilot")
    assert "491 entries; answered statements (a cached call each): 491" in lines[2]
    problems, _ = FB.check_run([sci, fresh], _cache(tmp_path / "cache_run1_more", 500), manifests, cut_to="bigpilot")
    assert any("not one to one" in p for p in problems)


def test_a_cut_takes_only_runs_made_on_the_final_benchmark_or_the_big_pilot(tmp_path, big) -> None:
    sci = _preds(SONNET)[0]
    _copy_manifest(SONNET[0], tmp_path)
    manifests = tmp_path / "manifest"
    pilot_gen = _run_file(tmp_path, "20991231T030000Z_condAN_effort_high", _answers(_ids(FB.pilot_items()["general"])),
                          _as_recorded(FINAL_PILOT_ITEMS["general"]))
    with pytest.raises(FB.FinalBenchmarkError, match="its run was made on the final-benchmark pilot"):
        FB.check_run([sci, pilot_gen], None, manifests, cut_to="bigpilot")
    orphan = _run_file(tmp_path, "20991231T040000Z_condAN_effort_high", _answers(_ids(big["general"])), None)
    with pytest.raises(FB.FinalBenchmarkError, match="no manifest on disk"):
        FB.check_run([sci, orphan], None, manifests, cut_to="bigpilot")
    with pytest.raises(FB.FinalBenchmarkError, match="onto the big pilot or the final-benchmark pilot only"):
        FB.check_run([sci], None, manifests, cut_to="final")


@needs_full_runs
def test_a_big_pilot_run_cut_to_the_final_benchmark_pilot_holds_its_600(tmp_path, big) -> None:
    """GPT-6 Luna's pilot run 1 is its big-pilot run cut to the pilot's 600 statements
    (the pilot lies inside the big pilot), never a fresh run; a run made on the full benchmark cuts the same way."""
    luna = [_run_file(tmp_path, f"20991231T06000{k}Z_condAN_effort_high", _answers(_ids(big[arm]), model="gpt-6-luna"),
                      _as_recorded(FINAL_BIGPILOT_ITEMS[arm]), model="gpt-6-luna") for k, arm in enumerate(ARMS)]
    manifests = tmp_path / "manifest"
    problems, lines = FB.check_run(luna, None, manifests, cut_to="pilot")
    assert problems == [] and lines[0].startswith("the final-benchmark pilot: 600 of 600")
    assert lines[1].startswith("cut: 600 of the 970 rows of 2 file(s) made on the big pilot are "
                               "final-benchmark pilot statements and are kept, the other 370 are left out")
    assert lines[2] == "no file was made on the final-benchmark pilot: no new call to check against a cache"
    problems, _ = FB.check_run(luna[:1], None, manifests, cut_to="pilot")       # one half: 300 missing
    assert len(problems) == 1 and problems[0].startswith("300 statement(s) have no prediction row")
    assert "every statement of the final-benchmark pilot: stop and ask" in problems[0]
    for rid in SONNET:                                                          # a full-benchmark run, cut
        _copy_manifest(rid, tmp_path)
    problems, lines = FB.check_run(_preds(SONNET), None, manifests, cut_to="pilot")
    assert problems == [] and "600 of the 3,965 rows of 2 file(s) made on the final matched benchmark" in lines[1]
    # a run made on the pilot itself is taken whole and its cache checked; a run made elsewhere is refused
    pilot_gen = _run_file(tmp_path, "20991231T070000Z_condAN_effort_high", _answers(_ids(FB.pilot_items()["general"])),
                          _as_recorded(FINAL_PILOT_ITEMS["general"]))
    problems, lines = FB.check_run([luna[0], pilot_gen], _cache(tmp_path / "cache_run2_x", 300), manifests,
                                   cut_to="pilot")
    assert problems == [] and lines[1].endswith("; 300 row(s) from file(s) made on the final-benchmark pilot")
    orphan = _run_file(tmp_path, "20991231T080000Z_condAN_effort_high", _answers(_ids(big["general"])), None)
    with pytest.raises(FB.FinalBenchmarkError, match="a cut to the final-benchmark pilot takes runs made on the big "
                                                     "pilot or the final matched benchmark"):
        FB.check_run([luna[0], orphan], None, manifests, cut_to="pilot")
    # without a cut, a big-pilot half beside a pilot half names the pilot's cut
    with pytest.raises(FB.FinalBenchmarkError, match="--cut-to-pilot"):
        FB.check_run([luna[0], pilot_gen], tmp_path / "cache_run2_x", manifests)


@needs_full_runs
def test_the_claim_fix_continuation_and_its_paused_run_are_checked_as_one_run(tmp_path, big) -> None:
    """The paused claim-fix run's two files (cut: 479 + 40 big-pilot statements) and a continuation's general file
    made on the big pilot (the 451 the committed pin names, taken whole) hold every big-pilot statement once."""
    paused = _preds(CLAIMFIX["run_ids"])
    for rid in CLAIMFIX["run_ids"]:
        _copy_manifest(rid, tmp_path)
    manifests = tmp_path / "manifest"
    rows = _answers(_pin_ids(), model="claude-sonnet-5-5-api", condition="RC", detector="refchecker")
    cont = _run_file(tmp_path, "20991231T050000Z_condRC_effort_high", rows,
                     _as_recorded(FINAL_BIGPILOT_ITEMS["general"]))
    problems, lines = FB.check_run([*paused, cont], tmp_path / "cache_run1_cont", manifests, cut_to="bigpilot")
    assert problems == [] and lines[0].startswith("the big pilot: 970 of 970")
    assert "519 of the 2,135 rows of 2 file(s)" in lines[1]
    assert lines[1].endswith("; 451 row(s) from file(s) made on the big pilot")
    # without the continuation the cut lacks the 451, and the check says to stop and ask
    problems, _ = FB.check_run(paused, None, manifests, cut_to="bigpilot")
    assert len(problems) == 1 and problems[0].startswith("451 statement(s) have no prediction row")
    assert "stop and ask" in problems[0]


def test_the_check_run_cli_cuts_without_a_cache(monkeypatch, capsys) -> None:
    monkeypatch.chdir(REPO)
    sci, gen = (str(p) for p in _preds(SONNET))
    assert FB._main(["--check-run", sci, gen, "--cut-to-bigpilot"]) == 0
    out = capsys.readouterr().out
    assert "the big pilot: 970 of 970" in out and "cut: " in out and "no new call to check" in out
    assert FB._main(["--check-run", sci, "--cut-to-bigpilot"]) == 1               # one half: 491 missing
    out = capsys.readouterr().out
    assert "⛔ 491 statement(s) have no prediction row" in out and "stop and ask" in out
    with pytest.raises(SystemExit):
        FB._main(["--check-run", sci, gen])                  # not a cut: the run's own cache is needed
    with pytest.raises(SystemExit):
        FB._main(["--verify", "--cut-to-bigpilot"])         # the flag goes with --check-run only
    assert FB._main(["--check-run", sci, gen, "--cut-to-pilot"]) == 0             # onto the pilot's 600
    out = capsys.readouterr().out
    assert "the final-benchmark pilot: 600 of 600" in out and "cut: " in out
    with pytest.raises(SystemExit):
        FB._main(["--check-run", sci, gen, "--cut-to-pilot", "--cut-to-bigpilot"])   # one cut at a time
    with pytest.raises(SystemExit):
        FB._main(["--verify", "--cut-to-pilot"])


# ── the report of a run reused on the big pilot ──────────────────────────────────────

@pytest.fixture(scope="module")
def cut_report(tmp_path_factory) -> dict[str, Path]:
    tmp = tmp_path_factory.mktemp("bigpilot_cut")
    return REP.build_all_tables(sources=list(zip(BIG.values(), _preds(SONNET))), tables_dir=tmp / "tables",
                                manifest_dir=MANIFESTS, resamples=REPORT_RESAMPLES, cut=True)


def _read(written: dict[str, Path], key: str) -> str:
    return written[key].read_text(encoding="utf-8")


def test_the_cut_report_writes_both_versions_and_a_top_level_t9(cut_report) -> None:
    for folder in RF.SET_DIRS.values():
        for name in ("T1", "T2", "T3", "T4", "T5", "T7", "T9", "T10", "T11"):
            assert cut_report[f"{folder}/{name}"].is_file(), (folder, name)
    top = cut_report["T9"]
    assert top.name == "T9.md" and top.parent.name == "tables"
    assert top.read_text(encoding="utf-8").startswith(
        "The big pilot's tables are in `three_class_version/` and `complete_version/`")


@needs_full_runs
def test_every_t9_opens_with_the_cut_note_naming_both_runs(cut_report) -> None:
    for key in ("T9", "three_class_version/T9", "complete_version/T9"):
        text = _read(cut_report, key)
        body = text.split("# T9 — Run hygiene", 1)[1]
        paragraphs = [p.strip() for p in body.split("\n\n") if p.strip()]
        assert not paragraphs[0].startswith("> **Preliminary.**"), key
        note = paragraphs[0]
        assert note.startswith("**The answers behind these tables.** These tables report the big "
                               "pilot's 970 statements, with the answers of "), key
        assert f"`{SONNET[0]}` (scientific half): 479 rows" in note, key
        assert f"`{SONNET[1]}` (general half): 491 rows" in note, key
        assert "1,956" not in note and "2,009" not in note and "cut" not in note, key
        assert "each run's own totals" in note, key
        assert "Every one of the 970 statements has exactly one row here" in note, key
        assert body.index(note) < body.index("| run_id |"), key
        assert "**Routes.**" not in text, key                    # one model, one route


@pytest.mark.parametrize("version, statements, gap", [
    ("three_class", "449 scientific and 460 general statements", "-0.004"),
    ("complete", "every statement of the big pilot, 479 scientific (CAP's 30 answers included) and 491 general",
     "+0.048"),
])
def test_t1_names_the_big_pilot_and_its_primary_result(cut_report, version, statements, gap) -> None:
    text = _read(cut_report, f"{RF.SET_DIRS[version]}/T1")
    assert RF._BIGPILOT_NOTE in text and statements in text
    assert f"scientific minus general: {gap} [" in text
    assert "⭐ **Primary result, named in advance:**" in text
    assert "for this model's plain detector, on the big pilot" in text
    assert "The final-benchmark pilot" not in text and "the paper reports the big pilot, where" not in text


def _joined(sources: list[tuple[Path, Path]]) -> list[dict]:
    """The rows the report joins, rebuilt here: every big-pilot item with its answer, in the item files' order."""
    rows = []
    for items_path, predictions in sources:
        answer = {r["item_id"]: r for r in _rows(predictions)}
        rows += [dict(item, pred_3class=answer[item["item_id"]].get("pred_3class")) for item in read_items(items_path)]
    return rows


def _t2_numbers(rows: list[dict], resamples: int, seed: int = SEED) -> tuple[int, int, int, int]:
    """T2's warning, recomputed from the joined rows: (contradicted CovidQA statements with an answer, CovidQA
    statements answered, their documents, redraws skipped). A redraw is skipped when a CovidQA label x length group it
    holds has no TRIVIA+ statement in it; both sides are redrawn by document, CovidQA first, as T2 draws them."""
    rows = SB.attach_documents(rows)
    answered = lambda part: [r for r in rows if r["strata"]["arm_source"] == part  # noqa: E731
                             and r.get("pred_3class") in GOLD_3CLASS]
    cc, tp = answered("covidqa"), answered("triviaplus_general")

    def groups(side: list[dict]) -> list[Counter]:
        out: dict[str, Counter] = {}
        for r in side:
            out.setdefault(SB.group_key(r), Counter())[(r["gold_3class"], r["strata"]["arm_step"])] += 1
        return list(out.values())

    g_cc, g_tp = groups(cc), groups(tp)
    rng = np.random.default_rng(seed)
    skipped = 0
    for _ in range(resamples):
        m_cc, m_tp = draw(rng, len(g_cc)), draw(rng, len(g_tp))
        x_cc: Counter = Counter()
        x_tp: Counter = Counter()
        for mult, cells in zip(m_cc, g_cc):
            for cell, n in cells.items():
                x_cc[cell] += int(mult) * n
        for mult, cells in zip(m_tp, g_tp):
            for cell, n in cells.items():
                x_tp[cell] += int(mult) * n
        if any(n and not x_tp[cell] for cell, n in x_cc.items()) or not sum(x_cc.values()) or not sum(x_tp.values()):
            skipped += 1
    return (sum(r["gold_3class"] == "contradicted" for r in cc), len(cc), len({SB.group_key(r) for r in cc}),
            skipped)


def test_t2_is_computed_on_the_big_pilot_with_one_warning_line_read_from_the_run(cut_report) -> None:
    contradicted, answered, documents, skipped = _t2_numbers(_joined(list(zip(BIG.values(), _preds(SONNET)))),
                                                             REPORT_RESAMPLES)
    assert (contradicted, answered, documents) == (4, 31, 22)          # measured on this repository's data
    assert 0 < skipped < REPORT_RESAMPLES                              # (so the comparison below is not vacuous)
    warning = (f"> ⚠️ **Read the interval, not the point estimate.** On the big pilot this comparison rests on "
               f"**{contradicted} contradicted CovidQA statements with an answer** ({answered} CovidQA statements "
               f"answered in all, on {documents} documents), and {skipped} of {REPORT_RESAMPLES} bootstrap redraws "
               f"({100 * skipped / REPORT_RESAMPLES:.1f}%) were skipped because they left a CovidQA group with no "
               "TRIVIA+ statement.")
    for folder in RF.SET_DIRS.values():
        text = _read(cut_report, f"{folder}/T2")
        lines = [line for line in text.splitlines() if line.strip()]
        assert lines[0].startswith("# T2 — CovidQA vs. weighted TRIVIA+"), folder
        assert lines[1] == warning, folder
        assert text.count("Read the interval, not the point estimate") == 1, folder
        assert "## The two sides" in text and "**Not computed.**" not in text, folder


def test_cut_rows_come_in_the_big_pilot_files_order(tmp_path, big) -> None:
    sci, gen = _preds(SONNET)
    rid = "20991231T060000Z_condAN_effort_high"
    backwards = _run_file(tmp_path, rid, list(reversed(_rows(sci))), _as_recorded(FINAL_BENCHMARK_ITEMS["scientific"]))
    _copy_manifest(SONNET[1], tmp_path)
    rows, notes, run_ids = REP._cut_join([(BIG["scientific"], backwards), (BIG["general"], gen)], tmp_path / "manifest")
    assert _ids(rows) == _ids(big["scientific"]) + _ids(big["general"])
    assert run_ids == [rid, SONNET[1]] and len(notes) == 1
    answer = {r["item_id"]: r["pred_3class"] for r in _rows(sci) + _rows(gen)}
    items = {r["item_id"]: r for arm in ARMS for r in big[arm]}
    for row in rows:                                   # the frozen item, untouched, with the run's answer joined on
        assert {k: row[k] for k in items[row["item_id"]]} == items[row["item_id"]]
        assert row["pred_3class"] == answer[row["item_id"]]


@pytest.mark.parametrize("gen_model, two_routes", [("claude-sonnet-5-5-cc", False), ("claude-sonnet-5-5-api", True)])
def test_the_routes_note_appears_only_when_two_model_keys_answered(tmp_path, big, gen_model, two_routes) -> None:
    sci = _preds(SONNET)[0]
    _copy_manifest(SONNET[0], tmp_path)
    rid = "20991231T070000Z_condAN_effort_high"
    gen = _run_file(tmp_path, rid, _answers(_ids(big["general"]), model=gen_model),
                    _as_recorded(FINAL_BIGPILOT_ITEMS["general"]))
    rows, notes, _ = REP._cut_join([(BIG["scientific"], sci), (BIG["general"], gen)], tmp_path / "manifest")
    assert len(rows) == 970
    assert f"`{rid}` (general half): 491 rows." in notes[0] and "The rest came from" not in notes[0]
    routes = [n for n in notes if n.startswith("**Routes.**")]
    assert bool(routes) is two_routes
    if two_routes:
        assert "scientific: 479 answers from claude-sonnet-5-5-cc (Claude Code CLI)" in routes[0]
        assert "general: 491 answers from claude-sonnet-5-5-api (Anthropic API)" in routes[0]
        assert "not byte-comparable, so a comparison" in routes[0]


@needs_full_runs
def test_a_half_answered_through_two_routes_is_one_half_in_the_tables(tmp_path, big) -> None:
    """The claim-fix shape: the general half's 40 CLI answers (cut) and a continuation's 451 API answers (whole),
    both given for the big pilot's general file."""
    for rid in CLAIMFIX["run_ids"]:
        _copy_manifest(rid, tmp_path)
    sci, gen = _preds(CLAIMFIX["run_ids"])
    cont = _run_file(tmp_path, "20991231T080000Z_condRC_effort_high",
                     _answers(_pin_ids(), model="claude-sonnet-5-5-api", condition="RC"),
                     _as_recorded(FINAL_BIGPILOT_ITEMS["general"]))
    rows, notes, run_ids = REP._cut_join([(BIG["scientific"], sci), (BIG["general"], gen), (BIG["general"], cont)],
                                         tmp_path / "manifest")
    assert _ids(rows) == _ids(big["scientific"]) + _ids(big["general"]) and len(run_ids) == 3
    assert f"`{CLAIMFIX['run_ids'][1]}` (general half): 40 rows" in notes[0] and "179" not in notes[0]
    routes = next(n for n in notes if n.startswith("**Routes.**"))
    assert "scientific: 479 answers from claude-sonnet-5-5-cc (Claude Code CLI)" in routes
    assert "40 answers from claude-sonnet-5-5-cc (Claude Code CLI)" in routes.split("general: ", 1)[1]
    assert "451 answers from claude-sonnet-5-5-api (Anthropic API)" in routes.split("general: ", 1)[1]


def test_the_cut_refuses_what_it_cannot_cut(tmp_path, big) -> None:
    sci, gen = _preds(SONNET)
    with pytest.raises(ValueError, match="BIG PILOT's statements only, or to the final-benchmark "
                                         "pilot's"):
        REP._cut_join([(FULL["scientific"], sci)], MANIFESTS)
    with pytest.raises(ValueError, match="made on the final benchmark's scientific half, but is given for the big "
                                         "pilot's general half"):
        REP._cut_join([(BIG["general"], sci)], MANIFESTS)
    with pytest.raises(ValueError, match="made on the final benchmark's scientific half, but is given for the "
                                         "final-benchmark pilot's general half"):
        REP._cut_join([(PILOT["general"], sci)], MANIFESTS)
    with pytest.raises(ValueError, match="appears in two merged sources"):
        REP._cut_join([(BIG["scientific"], sci), (BIG["scientific"], sci)], MANIFESTS)
    orphan = _run_file(tmp_path, "20991231T090000Z_condAN_effort_high", _rows(gen), None)
    with pytest.raises(ValueError, match="has no manifest"):
        REP._cut_join([(BIG["general"], orphan)], tmp_path / "manifest")
    pilot_run = _run_file(tmp_path, "20991231T090001Z_condAN_effort_high", _answers(_ids(FB.pilot_items()["general"])),
                          _as_recorded(FINAL_PILOT_ITEMS["general"]))
    with pytest.raises(ValueError, match="neither the final matched benchmark's complete file nor the big pilot's"):
        REP._cut_join([(BIG["general"], pilot_run)], tmp_path / "manifest")
    outside = next(i for i in _ids(FB.complete_items()["general"]) if i not in set(_ids(big["general"])))
    stray = _run_file(tmp_path, "20991231T090002Z_condAN_effort_high", _answers([*_ids(big["general"]), outside]),
                      _as_recorded(FINAL_BIGPILOT_ITEMS["general"]))
    with pytest.raises(ValueError, match="absent from"):
        REP._cut_join([(BIG["general"], stray)], tmp_path / "manifest")


def test_a_cut_report_lacking_statements_stops_before_writing(tmp_path, big) -> None:
    sci, gen = _preds(SONNET)
    dropped = set(_ids(big["general"])[:2])
    short = _run_file(tmp_path, "20991231T100000Z_condAN_effort_high",
                      [r for r in _rows(gen) if r["item_id"] not in dropped],
                      _as_recorded(FINAL_BENCHMARK_ITEMS["general"]))
    _copy_manifest(SONNET[0], tmp_path)
    with pytest.raises(ValueError, match="stop and ask"):
        REP.build_all_tables(sources=[(BIG["scientific"], sci), (BIG["general"], short)], tables_dir=tmp_path / "t",
                             manifest_dir=tmp_path / "manifest", resamples=10, cut=True)
    assert not (tmp_path / "t").exists()


def test_the_big_pilot_is_never_merged_with_another_statement_set(tmp_path, big) -> None:
    mine = _run_file(tmp_path, "20991231T110000Z_condAN_effort_high", _answers(_ids(big["scientific"])),
                     _as_recorded(FINAL_BIGPILOT_ITEMS["scientific"]))
    pilot_gen = _run_file(tmp_path, "20991231T110001Z_condAN_effort_high", _answers(_ids(FB.pilot_items()["general"])),
                          _as_recorded(FINAL_PILOT_ITEMS["general"]))
    full_gen = _preds(SONNET)[1]
    kw = dict(tables_dir=tmp_path / "t", manifest_dir=tmp_path / "manifest", resamples=10)
    with pytest.raises(ValueError, match="cannot be merged"):
        REP.build_all_tables(sources=[(BIG["scientific"], mine), (PILOT["general"], pilot_gen)], **kw)
    with pytest.raises(ValueError, match="the big pilot cannot be merged with another statement set's item files"):
        REP.build_all_tables(sources=[(BIG["scientific"], mine), (FULL["general"], full_gen)], **kw)
    with pytest.raises(ValueError, match="one report cuts to ONE statement set"):  # through a cut: refused too
        REP.build_all_tables(sources=[(BIG["scientific"], _preds(SONNET)[0]), (PILOT["general"], pilot_gen)],
                             cut=True, **{**kw, "manifest_dir": MANIFESTS})
    assert not list((tmp_path / "t").glob("**/T*.md"))


def test_the_report_cli_aborts_a_bad_cut_cleanly(tmp_path, monkeypatch, capsys) -> None:
    monkeypatch.chdir(REPO)
    rc = REP._main(["--items", str(FINAL_BENCHMARK_ITEMS["scientific"]), "--predictions", str(_preds(SONNET)[0]),
                    "--tables-dir", str(tmp_path / "t"), "--cut", "--resamples", "10"])
    assert rc == 1
    assert ("ABORT: --cut cuts a run to the BIG PILOT's statements only, or to the final-benchmark pilot's"
            in capsys.readouterr().out)


def test_a_big_pilot_run_is_cut_to_the_final_benchmark_pilot_for_its_report(tmp_path, big) -> None:
    """GPT-6 Luna's pilot run 1 = its big-pilot run cut to the pilot's 600, by item id, no call; the
    rows in the pilot files' order, T9's note naming the big pilot as where the answers came from."""
    luna = {arm: _run_file(tmp_path, f"20991231T12000{k}Z_condAN_effort_high",
                           _answers(_ids(big[arm]), model="gpt-6-luna"), _as_recorded(FINAL_BIGPILOT_ITEMS[arm]),
                           model="gpt-6-luna") for k, arm in enumerate(ARMS)}
    rows, notes, run_ids = REP._cut_join([(PILOT[arm], luna[arm]) for arm in ARMS], tmp_path / "manifest")
    assert _ids(rows) == _ids(FB.pilot_items()["scientific"]) + _ids(FB.pilot_items()["general"])
    assert notes[0].startswith("**The answers behind these tables.** These tables report "
                               "the final-benchmark pilot's 600 statements, with the answers of ")
    assert "(scientific half): 300 rows" in notes[0] and "(general half): 300 rows" in notes[0]
    assert "479" not in notes[0] and "491" not in notes[0] and "big pilot" not in notes[0]
    assert len(notes) == 1 and len(run_ids) == 2                 # one route: no routes note
    with pytest.raises(ValueError, match="made on the big pilot's general half, but is given for the final-benchmark "
                                         "pilot's scientific half"):
        REP._cut_join([(PILOT["scientific"], luna["general"])], tmp_path / "manifest")
    first = _ids(FB.pilot_items()["general"])[0]                # a pilot statement the big-pilot run lacks
    short = _run_file(tmp_path, "20991231T120002Z_condAN_effort_high",
                      _answers([i for i in _ids(big["general"]) if i != first], model="gpt-6-luna"),
                      _as_recorded(FINAL_BIGPILOT_ITEMS["general"]), model="gpt-6-luna")
    with pytest.raises(ValueError, match="every statement of the final-benchmark pilot: stop and ask"):
        REP._cut_join([(PILOT["scientific"], luna["scientific"]), (PILOT["general"], short)], tmp_path / "manifest")


# ── what a report calls primary (the paper reports the big pilot) ──

def test_nothing_is_primary_on_the_full_benchmark_or_the_final_pilot() -> None:
    full = RF._main_note(True, "x")
    assert "exploratory" in full and "big pilot" in full and "Primary result" not in full
    assert full == RF._main_note(False, "x") == RF._main_note(True, "x", "final")
    assert "big pilot" in RF._PILOT_MAIN and "exploratory" in RF._PILOT_MAIN
    assert "full benchmark" not in RF._PILOT_MAIN
    plain = RF._main_note(True, "the headline", "bigpilot")
    assert plain.startswith("⭐ **Primary result, named in advance:** the domain gap on the headline, for this model's "
                            "plain detector, on the big pilot")
    assert "No correction for multiple comparisons is applied." in plain
    other = RF._main_note(False, "the headline", "bigpilot")
    assert "**exploratory** for this configuration" in other and "on the big pilot" in other
    assert "Primary result" not in other
    assert (RF._set_of(False, False), RF._set_of(True, False), RF._set_of(False, True)) == (
        "final", "pilot", "bigpilot")
    with pytest.raises(ValueError, match="ONE statement set"):
        RF._set_of(True, True)


# ── the statistics ────────────────────────────────────────────────────────────────────

@needs_full_runs
def test_a_run_is_scored_on_its_statement_set_and_cut_only_when_asked() -> None:
    full = FS.load_run(_preds(SONNET), manifest_dir=MANIFESTS)
    assert full.statement_set == "final" and len(full.verdicts) == 3_965 and full.cut_from == ()
    assert full.routes == {"scientific": {"claude-sonnet-5-5-cc": 1_956}, "general": {"claude-sonnet-5-5-cc": 2_009}}
    cut = FS.load_run(_preds(SONNET), manifest_dir=MANIFESTS, cut=True)
    assert cut.statement_set == "bigpilot" and len(cut.verdicts) == 970 and cut.cut_from == SONNET
    assert cut.routes == {"scientific": {"claude-sonnet-5-5-cc": 479}, "general": {"claude-sonnet-5-5-cc": 491}}
    assert sum(v is None for v in cut.verdicts.values()) == REFUSALS["sonnet55:plain"]
    assert FS.require_complete(cut) is None
    assert FS.route_text(cut) == "claude-sonnet-5-5-cc (Claude Code CLI)"
    with pytest.raises(FS.FinalStatsError, match="was made on the final matched benchmark, not the big pilot: "
                                                 "give --bigpilot"):          # never cut by accident
        FS.load_run(_preds(SONNET), manifest_dir=MANIFESTS, statement_set="bigpilot")
    with pytest.raises(FS.FinalStatsError, match="is cut to the big pilot: it cannot be scored on the final"):
        FS.load_run(_preds(SONNET), manifest_dir=MANIFESTS, statement_set="final", cut=True)


def test_load_run_refusals_on_the_big_pilot(tmp_path, big) -> None:
    manifests = tmp_path / "manifest"
    sci_full = _preds(SONNET)[0]
    _copy_manifest(SONNET[0], tmp_path)
    gen_big = _run_file(tmp_path, "20991231T140000Z_condAN_effort_high", _answers(_ids(big["general"])),
                        _as_recorded(FINAL_BIGPILOT_ITEMS["general"]))
    with pytest.raises(FS.FinalStatsError, match="cannot be scored on the final matched benchmark"):
        FS.load_run([gen_big], manifest_dir=manifests, statement_set="final")
    with pytest.raises(FS.FinalStatsError, match="mixes files made on the final matched benchmark with files made on "
                                                 "the big pilot: give --bigpilot"):
        FS.load_run([sci_full, gen_big], manifest_dir=manifests)
    mixed = FS.load_run([sci_full, gen_big], manifest_dir=manifests, cut=True)
    assert mixed.statement_set == "bigpilot" and len(mixed.verdicts) == 970 and mixed.cut_from == (SONNET[0],)
    pilot = _run_file(tmp_path, "20991231T140001Z_condAN_effort_high", _answers(_ids(FB.pilot_items()["general"])),
                      _as_recorded(FINAL_PILOT_ITEMS["general"]))
    with pytest.raises(FS.FinalStatsError, match=r"not the final matched benchmark or the big pilot \(pilot\)"):
        FS.load_run([pilot], manifest_dir=manifests)
    outside = next(i for i in _ids(FB.complete_items()["general"]) if i not in set(_ids(big["general"])))
    stray = _run_file(tmp_path, "20991231T140002Z_condAN_effort_high", _answers([outside]),
                      _as_recorded(FINAL_BIGPILOT_ITEMS["general"]))
    with pytest.raises(FS.FinalStatsError, match="is not a statement of the big pilot"):
        FS.load_run([stray], manifest_dir=manifests)
    assert FS.is_final_run(gen_big, manifests) and FS.is_final_run(sci_full, manifests)
    assert not FS.is_final_run(pilot, manifests)


def test_one_model_through_two_routes_is_one_run_only_when_allowed(tmp_path, big) -> None:
    def halves(folder: str, gen_model: str, gen_condition: str = "AN") -> list[Path]:
        return [_run_file(tmp_path / folder, f"20991231T15000{i}Z_condAN_effort_high",
                          _answers(_ids(big[arm]), model=model, condition=condition),
                          _as_recorded(FINAL_BIGPILOT_ITEMS[arm]))
                for i, (arm, model, condition) in enumerate((("scientific", "claude-sonnet-5-5-cc", "AN"),
                                                             ("general", gen_model, gen_condition)))]

    two_routes = halves("routes", "claude-sonnet-5-5-api")
    manifests = tmp_path / "routes" / "manifest"
    with pytest.raises(FS.FinalStatsError, match=r"different configurations.*\(one model through two routes: "
                                                 r"allow_routes\)"):
        FS.load_run(two_routes, manifest_dir=manifests)
    run = FS.load_run(two_routes, manifest_dir=manifests, allow_routes=True)
    assert run.routes == {"scientific": {"claude-sonnet-5-5-cc": 479}, "general": {"claude-sonnet-5-5-api": 491}}
    assert FS.route_text(run) == ("scientific claude-sonnet-5-5-cc (Claude Code CLI) 479; general "
                                  "claude-sonnet-5-5-api (Anthropic API) 491")
    two_models = halves("models", "claude-opus-5-5-cc")
    with pytest.raises(FS.FinalStatsError, match="two routes of ONE model may be one run, two models may not"):
        FS.load_run(two_models, manifest_dir=tmp_path / "models" / "manifest", allow_routes=True)
    another_prompt = halves("prompt", "claude-sonnet-5-5-api", gen_condition="A")
    with pytest.raises(FS.FinalStatsError, match="different configurations") as refused:
        FS.load_run(another_prompt, manifest_dir=tmp_path / "prompt" / "manifest", allow_routes=True)
    assert "allow_routes" not in str(refused.value)              # only the route may differ, never the prompt


def test_version_items_on_the_big_pilot(big) -> None:
    complete, three = FS.version_items("complete", "bigpilot"), FS.version_items("three_class", "bigpilot")
    assert _ids(complete) == _ids(big["scientific"]) + _ids(big["general"])
    assert len(three) == sum(N_BIG_THREE.values()) and set(_ids(three)) <= set(_ids(complete))
    assert all(r.get("evidence_sha256") for r in complete if r["strata"]["arm_source"] in SB.DOC_SOURCES)
    with pytest.raises(FS.FinalStatsError, match="unknown statement set"):
        FS.version_items("complete", "pilot")


def test_two_statement_sets_are_never_compared() -> None:
    a = FS.Run("a", ("a",), {}, statement_set="bigpilot")
    b = FS.Run("b", ("b",), {}, statement_set="final")
    with pytest.raises(FS.FinalStatsError, match="a comparison is made on one statement set"):
        FS.paired_delta(a, b, version="complete", grading="two_class", resamples=5)
    with pytest.raises(FS.FinalStatsError, match="one statement set"):
        FS.gap_change(a, b, version="three_class", grading="headline", resamples=5)
    with pytest.raises(FS.FinalStatsError, match="one statement set"):
        FS.agreement(b, a, version="three_class")


def test_the_domain_gaps_of_plain_sonnet_cut_to_the_big_pilot() -> None:
    cut = FS.load_run(_preds(SONNET), manifest_dir=MANIFESTS, cut=True)
    three = FS.arm_delta(cut, version="three_class", grading="headline", resamples=20)
    complete = FS.arm_delta(cut, version="complete", grading="two_class", resamples=20)
    assert round(three["delta"], 3) == -0.004 and round(complete["delta"], 3) == 0.048   # measured
    assert three["n"] == {"scientific": 447, "general": 460} and complete["n"] == {"scientific": 477, "general": 491}
    for d in (three, complete):
        assert d["statement_set"] == "bigpilot" and d["route"] == "claude-sonnet-5-5-cc (Claude Code CLI)"


REASKED = ("triviaplus:train:resp0281:sent00", "triviaplus:train:resp0844:sent00")


def test_plain_sonnets_reask_fills_its_two_refusals() -> None:
    """The run as reported, its two big-pilot CovidQA refusals answered by the re-ask (the
    test above keeps the run as first recorded)."""
    cut = FS.load_run(_preds(SONNET), manifest_dir=MANIFESTS, cut=True, reask=_preds(REASK))
    assert cut.run_ids == (*SONNET, *REASK) and cut.cut_from == SONNET
    assert all(v is not None for v in cut.verdicts.values())                     # no refusal left on the big pilot
    assert all(cut.verdicts[i] == "supported" for i in REASKED)
    three = FS.arm_delta(cut, version="three_class", grading="headline", resamples=20)
    complete = FS.arm_delta(cut, version="complete", grading="two_class", resamples=20)
    assert round(three["delta"], 3) == -0.003 and round(complete["delta"], 3) == 0.048   # measured, with the re-ask
    assert three["n"] == {"scientific": 449, "general": 460} and complete["n"] == {"scientific": 479, "general": 491}


def test_the_cut_report_applies_the_reask_and_says_so(tmp_path) -> None:
    written = REP.build_all_tables(sources=list(zip(BIG.values(), _preds(SONNET))), tables_dir=tmp_path / "t",
                                   manifest_dir=MANIFESTS, resamples=REPORT_RESAMPLES, cut=True, reask=_preds(REASK))
    t9 = _read(written, "T9")
    assert "**Re-asked refusals.**" in t9 and f"`{REASK[0]}`" in t9
    assert all(f"`{i}`" in t9 for i in REASKED) and "stay refusals" not in t9
    assert all(f"`{rid}`" in t9 for rid in (*SONNET, *REASK))                    # T9 names the re-ask run too
    for folder in RF.SET_DIRS.values():
        assert "(33 CovidQA statements answered in all" in _read(written, f"{folder}/T2"), folder
    with pytest.raises(ValueError, match="--reask goes with --cut"):
        REP.build_all_tables(sources=list(zip(BIG.values(), _preds(SONNET))), tables_dir=tmp_path / "u",
                             manifest_dir=MANIFESTS, reask=_preds(REASK))


def test_the_renders_name_the_statement_set_and_the_routes() -> None:
    cut = FS.load_run(_preds(SONNET), manifest_dir=MANIFESTS, cut=True)
    text, _ = FS.render_arm_deltas(cut, resamples=5)
    assert text.startswith(f"# The domain gap, big pilot — run {SONNET[0]}+{SONNET[1]}")
    assert "The plain detectors' gaps on the big pilot are the primary results" in text
    assert (f"Route: claude-sonnet-5-5-cc (Claude Code CLI). Reused: the answers of `{SONNET[0]}`, "
            f"`{SONNET[1]}`, made on the full benchmark, cut to the big pilot's statements.") in text
    full = FS.load_run(_preds(SONNET), manifest_dir=MANIFESTS)
    text, _ = FS.render_arm_deltas(full, resamples=5)
    assert text.startswith("# The domain gap, final matched benchmark — run")
    assert "Exploratory: the paper reports the big pilot" in text and "Reused" not in text
    opus = FS.load_run(_preds(OPUS), manifest_dir=MANIFESTS, cut=True)
    text, _ = FS.render_paired(cut, opus, resamples=5)
    assert text.startswith("# Paired comparison, big pilot — B minus A")
    assert "Routes: A claude-sonnet-5-5-cc (Claude Code CLI); B claude-opus-5-5-cc (Claude Code CLI)." in text
    assert (f"A reuses `{SONNET[0]}`, `{SONNET[1]}` (made on the full benchmark, cut to the big pilot's statements"
            ")") in text
    with pytest.raises(FS.FinalStatsError, match="one statement set"):
        FS.render_paired(cut, full, resamples=5)


def test_the_analysis_modules_score_a_reused_run_on_the_big_pilot(monkeypatch, capsys) -> None:
    from analysis import critic_vs_first_pass as CVF
    from analysis import domain_delta as DD
    from analysis import replicate_delta_ci as RDC

    monkeypatch.chdir(REPO)
    sci, gen = (str(p) for p in _preds(SONNET))
    o_sci, o_gen = (str(p) for p in _preds(OPUS))
    assert DD._main(["--scientific-predictions", sci, "--general-predictions", gen, "--bigpilot", "--resamples", "5",
                     "--json-out", "-"]) == 0
    out = capsys.readouterr().out
    assert f"# The domain gap, big pilot — run {SONNET[0]}+{SONNET[1]}" in out and "Reused: the answers" in out
    assert RDC.main(["--original", sci, gen, "--replicate", o_sci, o_gen, "--bigpilot", "--resamples", "5"]) == 0
    out = capsys.readouterr().out
    assert "# Paired comparison, big pilot — replicate minus original" in out
    assert ("Routes: original claude-sonnet-5-5-cc (Claude Code CLI); replicate claude-opus-5-5-cc (Claude Code "
            "CLI).") in out
    assert CVF.main(["--first-pass", sci, gen, "--critic", o_sci, o_gen, "--bigpilot", "--resamples", "5"]) == 0
    assert "# Paired comparison, big pilot — critic minus first pass" in capsys.readouterr().out


def _two_sets(tmp_path: Path, monkeypatch, big) -> list[Path]:
    """A synthetic run of plain Opus 5.5 made on the big pilot (both halves), with the analysis modules' run readers
    pointed at a manifest folder holding its manifests and copies of Opus 5.5's full-benchmark ones."""
    for rid in OPUS:
        _copy_manifest(rid, tmp_path)
    mine = [_run_file(tmp_path, f"20991231T18000{i}Z_condAN_effort_high",
                      _answers(_ids(big[arm]), model="claude-opus-5-5-cc"), _as_recorded(FINAL_BIGPILOT_ITEMS[arm]),
                      model="claude-opus-5-5-cc") for i, arm in enumerate(ARMS)]
    manifests = tmp_path / "manifest"
    monkeypatch.setattr(FS, "is_final_run", functools.partial(FS.is_final_run, manifest_dir=manifests))
    monkeypatch.setattr(FS, "load_run", functools.partial(FS.load_run, manifest_dir=manifests))
    return mine


def test_domain_delta_takes_a_half_from_each_statement_set_only_through_a_cut(tmp_path, monkeypatch, capsys,
                                                                             big) -> None:
    from analysis import domain_delta as DD

    mine = _two_sets(tmp_path, monkeypatch, big)
    argv = ["--scientific-predictions", str(_preds(OPUS)[0]), "--general-predictions", str(mine[1]),
            "--resamples", "5", "--json-out", "-"]
    assert DD._main(argv) == 1
    out = capsys.readouterr().out
    assert "REFUSED" in out and "--bigpilot" in out
    assert DD._main([*argv, "--bigpilot"]) == 0           # the full-benchmark half cut, the big-pilot half whole
    out = capsys.readouterr().out
    assert "# The domain gap, big pilot" in out and f"Reused: the answers of `{OPUS[0]}`, made on" in out


@pytest.mark.parametrize("module, flags", [("replicate_delta_ci", ("--original", "--replicate")),
                                           ("critic_vs_first_pass", ("--first-pass", "--critic"))])
@needs_full_runs
def test_the_comparison_clis_refuse_two_statement_sets(tmp_path, monkeypatch, capsys, big, module, flags) -> None:
    """A run made on the big pilot against a full-benchmark run given without --bigpilot is refused the way these
    modules refuse every pair they cannot compare (REFUSED, exit 1, nothing written), never with a traceback."""
    import importlib

    mod = importlib.import_module(f"analysis.{module}")
    mine = _two_sets(tmp_path, monkeypatch, big)
    assert mod.main([flags[0], *map(str, mine), flags[1], *map(str, _preds(OPUS)), "--resamples", "5"]) == 1
    out = capsys.readouterr().out
    assert "REFUSED" in out and "one statement set" in out


# ── the comparisons list ──────────────────────────────────────────────────────────────

def _sides(c: dict) -> list[str]:
    return [c["run"]] if c["kind"] == "domain gap" else [c["a"], c["b"]]


#: every comparison whose runs are registered (the reused CLI runs, GPT-6 Luna's seven and Sonnet 5.5's five on
#: the Anthropic API: all of them)
MAIN_COMPUTED = {c["id"] for c in FM.MAIN_LIST if all(k in FM.BIGPILOT_RUNS for k in _sides(c))}
#: the claim fix's route text: its paused CLI run (cut) for the scientific half and 40 general statements, then the
#: API continuation for the 451 general statements left
CLAIMFIX_ROUTES = ("scientific claude-sonnet-5-5-cc (Claude Code CLI) 479; general claude-sonnet-5-5-api (Anthropic API) "
                   "451, claude-sonnet-5-5-cc (Claude Code CLI) 40")
#: the reused runs' own comparisons
REUSED_COMPUTED = {"primary:sonnet55:three_class_two_label", "exploratory:sonnet55:three_class:domain_gap",
                   "exploratory:sonnet55:complete:domain_gap", "primary:opus55:three_class_two_label",
                   "exploratory:opus55:three_class:domain_gap", "exploratory:opus55:complete:domain_gap", "exploratory:sonnet55:wrapper", "exploratory:sonnet55:wrapper:gap_change",
                   "exploratory:opus55_vs_sonnet55:three_class", "exploratory:opus55_vs_sonnet55:complete"}


@pytest.fixture(scope="module")
def main_results() -> dict[str, dict]:
    with pytest.MonkeyPatch.context() as mp:
        mp.chdir(REPO)                       # the registry's files: results/predictions/ and manifest/
        return {r["id"]: r for r in FM.evaluate(resamples=20)}


def test_the_main_list_is_the_big_pilots_and_the_full_list_calls_nothing_primary() -> None:
    assert {c["tier"] for c in FM.MAIN_LIST} == {"primary", "exploratory"}
    assert {c["tier"] for c in FM.FULL_LIST} == {"exploratory"}
    assert len(FM.FULL_LIST) == len(FM.MAIN_LIST)
    rest = lambda c: {k: v for k, v in c.items() if k not in ("id", "tier")}      # noqa: E731
    for main, full in zip(FM.MAIN_LIST, FM.FULL_LIST):
        assert rest(main) == rest(full)                                           # the same comparisons otherwise
        if main["kind"] == "domain gap":                 # one primary per model, the others as in full
            token, primary = {(v, g): (t, p) for v, g, t, p in FM._DOMAIN_GAPS}[main["version"], main["grading"]]
            assert full["id"] == f"exploratory:{main['model']}:{token}:domain_gap"
            assert (main["id"], main["tier"]) == ((f"primary:{main['model']}:{token}", "primary") if primary else
                                                  (full["id"], "exploratory"))
        else:
            assert full["id"] == main["id"] and main["tier"] == full["tier"] == "exploratory"
    assert FM.LISTS == {"bigpilot": (FM.MAIN_LIST, FM.BIGPILOT_RUNS), "final": (FM.FULL_LIST, FM.FINAL_RUNS)}
    assert FM.BIGPILOT_RUNS == {**{k: {"run_ids": tuple(v["run_ids"]), "cut": True,
                                       **({"reask": tuple(v["reasked"])} if v.get("reasked") else {})}
                                   for k, v in REUSED.items()}, **FM.LUNA_BIGPILOT_RUNS,
                                **FM.SONNET55_API_BIGPILOT_RUNS}
    assert FM.BIGPILOT_RUNS["sonnet55:plain"]["reask"] == REASK                  # the declared re-ask
    # GPT-6 Luna's seven, run 1 each on the big pilot itself: never a cut, one entry per configuration
    assert set(FM.LUNA_BIGPILOT_RUNS) == {f"luna:{k}" for k, _ in FM.CONFIGURATIONS["luna"]}
    assert not any(v.get("cut") for v in FM.LUNA_BIGPILOT_RUNS.values())
    # Sonnet 5.5's five on the Anthropic API: every configuration the reuse does not cover, run 1 each;
    # only the claim fix is a cut: the paused CLI run's two files, then the API continuation's general file
    assert set(FM.SONNET55_API_BIGPILOT_RUNS) | {k for k in REUSED if k.startswith("sonnet55:")} == {
        f"sonnet55:{k}" for k, _ in FM.CONFIGURATIONS["sonnet55"]}
    assert not set(FM.SONNET55_API_BIGPILOT_RUNS) & set(REUSED)
    fix = FM.SONNET55_API_BIGPILOT_RUNS["sonnet55:wrapper_claim_fix"]
    assert fix["run_ids"][:2] == tuple(CLAIMFIX["run_ids"]) and len(fix["run_ids"]) == 3
    assert fix["cut"] is True and fix["mixed_routes"] is True
    assert not any(v.get("cut") or v.get("mixed_routes") for v in FM.SONNET55_API_BIGPILOT_RUNS.values() if v is not fix)


def test_the_big_pilots_list_computes_the_reused_runs(main_results) -> None:
    computed = {k for k, r in main_results.items() if r["status"] == "computed"}
    assert computed == MAIN_COMPUTED and REUSED_COMPUTED <= computed
    assert computed == {c["id"] for c in FM.MAIN_LIST}                  # every run is registered
    assert "primary:luna:three_class_two_label" in computed and "exploratory:sonnet55:rationale" in computed
    assert round(main_results["exploratory:sonnet55:three_class:domain_gap"]["delta"], 3) == -0.003    # its re-ask applied
    assert round(main_results["exploratory:sonnet55:complete:domain_gap"]["delta"], 3) == 0.048
    with pytest.MonkeyPatch.context() as mp:      # the registry computes what the stats module gives the cut run
        mp.chdir(REPO)
        direct = FS.arm_delta(FS.load_run(_preds(SONNET), manifest_dir=MANIFESTS, cut=True, reask=_preds(REASK)),
                              version="three_class", grading="headline", resamples=20)
    got = main_results["exploratory:sonnet55:three_class:domain_gap"]
    assert (got["delta"], got["lo"], got["hi"]) == (direct["delta"], direct["lo"], direct["hi"])
    for key in computed:
        r = main_results[key]
        assert r["statement_set"] == "bigpilot", key
        routes = [r["route"]] if r["kind"] == "domain gap" else [r["route_a"], r["route_b"]]
        for side, route in zip(_sides(r), routes):
            if side == "sonnet55:wrapper_claim_fix":
                assert route == CLAIMFIX_ROUTES, key
            else:
                assert route.endswith(" (OpenAI API)" if side.startswith("luna:") else
                                      " (Anthropic API)" if side in FM.SONNET55_API_BIGPILOT_RUNS else
                                      " (Claude Code CLI)"), key
    assert main_results["exploratory:opus55:complete:domain_gap"]["route"] == "claude-opus-5-5-cc (Claude Code CLI)"
    paired = main_results["exploratory:opus55_vs_sonnet55:three_class"]
    assert (paired["route_a"], paired["route_b"]) == ("claude-sonnet-5-5-cc (Claude Code CLI)",
                                                      "claude-opus-5-5-cc (Claude Code CLI)")


def test_the_rendered_list_has_a_routes_column(main_results) -> None:
    text = FM.render(list(main_results.values()))
    lines = text.splitlines()
    assert lines[0] == "# The big pilot: primary and exploratory comparisons"
    assert ("| id | tier | comparison | difference [95% CI] | p (bootstrap) | n | only one side right | routes |"
            in lines)
    row = lambda cid: next(line for line in lines if line.startswith(f"| {cid} |"))        # noqa: E731
    assert row("primary:sonnet55:three_class_two_label").endswith("| claude-sonnet-5-5-cc (Claude Code CLI) |")
    assert row("exploratory:opus55_vs_sonnet55:three_class").endswith(
        "| A claude-sonnet-5-5-cc (Claude Code CLI) / B claude-opus-5-5-cc (Claude Code CLI) |")
    assert row("primary:luna:three_class_two_label").endswith("| gpt-6-luna (OpenAI API) |")
    assert row("exploratory:sonnet55:rationale").endswith(
        "| A claude-sonnet-5-5-cc (Claude Code CLI) / B claude-sonnet-5-5-api (Anthropic API) |")
    assert not any("| not run yet |" in line for line in lines)                 # every run registered
    assert " pp [" in row("exploratory:luna:rationale:complete:accuracy")         # accuracy in percentage points
    assert FM.render([], "final").startswith("# The full final matched benchmark: exploratory comparisons")


def test_the_main_cli_prints_the_big_pilots_list(monkeypatch, capsys) -> None:
    monkeypatch.chdir(REPO)
    assert FM._main(["--resamples", "5"]) == 0
    out = capsys.readouterr().out
    assert out.startswith("# The big pilot: primary and exploratory comparisons")
    assert len(MAIN_COMPUTED) == len(FM.MAIN_LIST)                         # every run registered
    assert out.endswith(f"\n{len(FM.MAIN_LIST)} of {len(FM.MAIN_LIST)} computed\n")
    assert "the others wait for their runs" not in out


def _big_verdicts(big: dict[str, list[dict]], seed: int) -> dict[str, str]:
    rng = random.Random(seed)
    out = {}
    for arm in ARMS:
        for item in big[arm]:
            gold = item["gold_3class"] or ("supported" if item["gold_binary"] == 0 else "contradicted")
            out[item["item_id"]] = gold if rng.random() < 0.7 else rng.choice(GOLD_3CLASS)
    return out


def test_a_run_registered_without_a_manifest_is_scored_on_the_big_pilot(tmp_path, big) -> None:
    folder = tmp_path / "sg"
    folder.mkdir()
    runs, verdicts = {}, {}
    for key, seed, model, rids in (
            ("sonnet55:plain", 1, "claude-sonnet-5-5-cc", ("20991231T160000Z_condSGD", "20991231T160001Z_condSGD")),
            ("luna:plain", 2, "gpt-6-luna", ("20991231T170000Z_condSGD", "20991231T170001Z_condSGD"))):
        verdicts[key] = _big_verdicts(big, seed)
        for arm, rid in zip(ARMS, rids):
            (folder / f"predictions_{rid}.jsonl").write_text("".join(
                json.dumps({"item_id": item["item_id"], "pred_3class": verdicts[key][item["item_id"]],
                            "prompt_condition": "AN", "model": model}) + "\n" for item in big[arm]), encoding="utf-8")
        runs[key] = {"run_ids": rids, "predictions_dir": str(folder), "no_manifest": True}
    results = {r["id"]: r for r in FM.evaluate(runs=runs, resamples=20)}
    computed = {k for k, r in results.items() if r["status"] == "computed"}
    assert computed == {*(f"{t}:{m}:{s}" for m in ("sonnet55", "luna")                 # two labels on the three-class version
                          for t, s in (("primary", "three_class_two_label"), ("exploratory", "three_class:domain_gap"),
                                       ("exploratory", "complete:domain_gap"))),
                        "exploratory:luna_vs_sonnet55:three_class", "exploratory:luna_vs_sonnet55:complete",
                        *(f"exploratory:luna_vs_sonnet55:plain:gap_change:{v}"         # Section 5.3
                          for v in ("three_class", "complete", "complete:accuracy", "three_class_two_label",
                                    "three_class_two_label:accuracy"))}
    got = results["exploratory:luna:complete:domain_gap"]
    assert got["statement_set"] == "bigpilot" and got["route"] == "gpt-6-luna (OpenAI API)"
    direct = FS.arm_delta(FS.Run("x", ("x",), verdicts["luna:plain"], statement_set="bigpilot"), version="complete",
                          grading="two_class", resamples=20)
    assert (got["delta"], got["lo"], got["hi"]) == (direct["delta"], direct["lo"], direct["hi"])


# ── src.bigpilot_reuse ────────────────────────────────────────────────────────────────

def test_covers_says_what_reuse_already_holds() -> None:
    line = BR.covers("claude-sonnet-5-5-api", "plain")
    assert line.startswith(f"covered by reuse: plain Sonnet 5.5's full run on the Claude Code CLI "
                           f"(`{SONNET[0]}` + `{SONNET[1]}`), cut to the big pilot's 970 statements with no call; "
                           "`python -m src.bigpilot_reuse --report sonnet55:plain` writes its tables.")
    assert line.endswith("Running this step asks all 970 again on this route: leave it out of STEPS unless a fresh "
                         "run is wanted.")
    assert BR.covers("claude-opus-5-5-cc", "plain").startswith("covered by reuse: plain Opus 5.5's full run")
    assert BR.covers("claude-sonnet-5-5-cc", "wrapper").startswith(
        "covered by reuse: Sonnet 5.5 + Wrapper's full run")
    for step in ("wrapper_claimfix", "wrapper_claim_fix"):
        assert BR.covers("claude-sonnet-5-5-api", step) == (
            "partly covered by reuse: the paused CLI run of Sonnet 5.5 + Wrapper (claim fix) answered 519 of "
            "the big pilot's 970 statements (every scientific one and 40 general); this step asks only the other 451, "
            "on this route (scripts/run_final_bigpilot_continue_claimfix.sh), and reports both parts together with "
            "the route mix.")
    briefs = BR.covers("claude-sonnet-5-5-api", "briefs")          # a CLI-written store may seed it
    assert briefs.startswith("partly covered by reuse if seeded: ")
    assert "claude-sonnet-5-5-cc" in briefs and "mixes two routes at the brief stage" in briefs
    assert "Without SEED_STORE every brief is generated here." in briefs
    for model, step in (("claude-sonnet-5-5-cc", "briefs"), ("claude-sonnet-5-5-api", "rationale"),
                        ("gpt-6-luna", "plain"), ("claude-opus-5-5-api", "wrapper"), ("mimo-v2-6-pro", "plain"),
                        ("claude-sonnet-5-5-api", "no_such_step")):
        assert BR.covers(model, step) is None, (model, step)


def test_the_claim_fix_split(big) -> None:
    split = BR.claimfix_split()
    assert (split["answered_scientific"], split["answered_general"], len(split["to_ask"])) == (479, 40, 451)
    answered = set(_ids(_rows(_preds(CLAIMFIX["run_ids"])[1])))
    assert split["to_ask"] == [i for i in _ids(big["general"]) if i not in answered]      # the big pilot's order
    assert split["to_ask"] == _pin_ids()


def test_the_claim_fix_pin_is_written_once_and_then_must_match(tmp_path) -> None:
    assert BR.claimfix_pin(write=False) == (451, "matches")
    pin = tmp_path / "pin.jsonl"
    assert BR.claimfix_pin(pin, write=False) == (451, "absent") and not pin.exists()
    assert BR.claimfix_pin(pin) == (451, "written")
    assert pin.read_text(encoding="utf-8") == (REPO / BR.CLAIMFIX_PIN).read_text(encoding="utf-8")
    assert BR.claimfix_pin(pin) == (451, "matches")
    pin.write_text("".join(json.dumps({"item_id": i}) + "\n" for i in _pin_ids()[1:]), encoding="utf-8")
    with pytest.raises(SystemExit, match="stop and ask"):
        BR.claimfix_pin(pin)


def test_report_dry_run_checks_the_cut_and_writes_nothing(tmp_path, monkeypatch, capsys) -> None:
    monkeypatch.chdir(REPO)
    monkeypatch.setitem(REUSED["sonnet55:plain"], "tables", str(tmp_path / "tables"))
    assert BR.report("sonnet55:plain", dry_run=True) == 0
    out = capsys.readouterr().out
    assert "the big pilot: 970 of 970" in out and "cut: " in out
    assert (f"plain Sonnet 5.5: python -m src.report --cut --items items/items_final_bigpilot_scientific.jsonl "
            f"--predictions results/predictions/predictions_{SONNET[0]}.jsonl --items "
            f"items/items_final_bigpilot_general.jsonl --predictions results/predictions/predictions_{SONNET[1]}.jsonl "
            f"--reask results/predictions/predictions_{REASK[0]}.jsonl "                # the declared re-ask
            f"--tables-dir {tmp_path / 'tables'}") in out
    assert "(dry run: nothing written)" in out and not (tmp_path / "tables").exists()


def test_report_refuses_a_cut_missing_statements(tmp_path, monkeypatch, capsys, big) -> None:
    monkeypatch.chdir(REPO)
    folder = tmp_path / "predictions"
    folder.mkdir()
    sci, gen = _preds(SONNET)
    dropped = set(_ids(big["scientific"])[:3])
    (folder / sci.name).write_text("".join(json.dumps(r) + "\n" for r in _rows(sci) if r["item_id"] not in dropped),
                                   encoding="utf-8")
    shutil.copyfile(gen, folder / gen.name)
    monkeypatch.setattr(BR, "PREDICTIONS", folder)
    monkeypatch.setitem(REUSED["sonnet55:plain"], "tables", str(tmp_path / "tables"))
    assert BR.report("sonnet55:plain") == 1
    out = capsys.readouterr().out
    assert "stop and ask" in out and "NOT REPORTED" in out and not (tmp_path / "tables").exists()


def test_report_writes_the_cut_tables_once(tmp_path, monkeypatch, capsys) -> None:
    monkeypatch.chdir(REPO)
    real = REP.build_all_tables
    monkeypatch.setattr(REP, "build_all_tables", lambda **kw: real(**{**kw, "resamples": 10}))   # never 10,000 here
    monkeypatch.setitem(REUSED["opus55:plain"], "tables", str(tmp_path / "tables"))
    assert BR.report("opus55:plain") == 0
    t9 = (tmp_path / "tables" / "T9.md").read_text(encoding="utf-8")
    assert "**The answers behind these tables.**" in t9 and all(f"`{rid}`" in t9 for rid in OPUS)
    assert (tmp_path / "tables" / "three_class_version" / "T1.md").is_file()
    assert BR.report("opus55:plain") == 1                       # never over tables already written
    assert "⛔" in capsys.readouterr().out


def test_the_reuse_cli(monkeypatch, capsys) -> None:
    monkeypatch.chdir(REPO)
    assert BR._main(["--list"]) == 0
    out = capsys.readouterr().out
    for key, spec in REUSED.items():
        assert f"{key}: {spec['name']} = {' + '.join(spec['run_ids'])} cut to the big pilot -> {spec['tables']}" in out
    assert "(paused): 479 scientific + 40 general answered, 451 general to ask" in out
    assert BR._main(["--covers", "gpt-6-luna", "plain"]) == 0 and capsys.readouterr().out == ""
    assert BR._main(["--covers", "claude-sonnet-5-5-api", "plain"]) == 0
    assert capsys.readouterr().out.startswith("covered by reuse")
    assert BR._main(["--claimfix-pin", "--dry-run"]) == 0
    assert ("to ask: 451 general statements of the big pilot (pin "
            "results/subsets/claimfix_bigpilot_continuation_ids_general.jsonl: matches)") in capsys.readouterr().out


# ── brief seeding ─────────────────────────────────────────────────────────────────────

@pytest.fixture(scope="module")
def prompts() -> dict[str, str]:
    return {kind: BF.load_brief_prompts(kind).prompt_sha256 for kind in BF.BRIEF_KINDS}


def _evidence(i: int):
    return BF.EvidenceInput(item_id=f"x:{i}", benchmark="climatecheck", evidence=f"document {i}")


def _claim(i: int):
    return BF.ClaimInput(item_id=f"x:{i}", benchmark="climatecheck", candidate=f"claim {i}", query=None)


def _record(prompts, kind: str, source, *, model: str = "claude-sonnet-5-5-cc", sub: str | None = None,
            prompt: str | None = None, brief: str = "a brief"):
    return BF.BriefRecord(kind=kind, source_sha256=BF.store_key(source), prompt_sha256=prompt or prompts[kind],
                          brief=brief, source_chars=10, benchmark="climatecheck", model_key=model,
                          sub_condition=sub or ("effort_xhigh" if kind == BF.EVIDENCE_KIND else "effort_high"),
                          run_id="20991231T000000Z_condBR_effort_high", example_item_id=source.item_id)


def _store(path: Path, records):
    store = BF.BriefStore(path).load()
    for record in records:
        store.append(record)
    return store


def test_seed_mismatches_refuse_a_store_holding_any_brief_written_otherwise(tmp_path, prompts) -> None:
    E, C = BF.EVIDENCE_KIND, BF.CLAIM_KIND
    subs = {E: "effort_xhigh", C: "effort_high"}
    good = [_record(prompts, E, _evidence(0)), _record(prompts, E, _evidence(1)), _record(prompts, C, _claim(0))]
    check = lambda store, by_kind=subs: BF.seed_mismatches(store, model_key="claude-sonnet-5-5-cc",  # noqa: E731
                                                           sub_by_kind=by_kind, prompt_by_kind=prompts)
    assert check(_store(tmp_path / "briefs_good.jsonl", good)) == []
    bad = _store(tmp_path / "briefs_bad.jsonl", [
        *good, _record(prompts, E, _evidence(2), model="claude-opus-5-5-cc"),
        _record(prompts, C, _claim(1), sub="effort_xhigh"), _record(prompts, C, _claim(2), prompt="0" * 64)])
    problems = check(bad)
    assert problems == sorted(problems) and len(problems) == 3
    assert f"1 brief(s): {E} written by claude-opus-5-5-cc, not claude-sonnet-5-5-cc" in problems
    assert f"1 brief(s): {C} at effort_xhigh, not effort_high" in problems
    assert f"1 brief(s): {C} from prompt 000000000000, not {prompts[C][:12]}" in problems
    # a kind the check is not given is not its business: a one-kind stage checks its own
    assert check(bad, {E: "effort_xhigh"}) == [
        f"1 brief(s): {E} written by claude-opus-5-5-cc, not claude-sonnet-5-5-cc"]


def test_seed_from_copies_only_what_this_store_lacks_and_only_reads_the_seed(tmp_path, prompts) -> None:
    E, C = BF.EVIDENCE_KIND, BF.CLAIM_KIND
    seed_path = tmp_path / "briefs_seed.jsonl"
    seed = _store(seed_path, [_record(prompts, E, _evidence(0), brief="seed e0"),
                              _record(prompts, E, _evidence(1), brief="seed e1"),
                              _record(prompts, C, _claim(0), brief="seed c0")])
    seed_bytes = seed_path.read_bytes()
    run_path = tmp_path / "briefs_run.jsonl"
    _store(run_path, [_record(prompts, E, _evidence(1), brief="own e1")])     # already holds e1: kept
    run_bytes = run_path.read_bytes()
    sources = [(E, _evidence(i)) for i in range(3)] + [(C, _claim(i)) for i in range(3)]
    dry = BF.BriefStore(run_path).load()
    assert dry.seed_from(seed, sources, prompts, write=False) == {E: 1, C: 1}
    assert len(dry) == 3 and run_path.read_bytes() == run_bytes               # adopted in memory only
    assert dry.get(_evidence(0), E, prompts[E]).brief == "seed e0"
    run = BF.BriefStore(run_path).load()
    assert run.seed_from(seed, sources, prompts) == {E: 1, C: 1}
    reread = BF.BriefStore(run_path).load()
    assert len(reread) == 3 and len(run_path.read_text(encoding="utf-8").splitlines()) == 3
    assert reread.get(_evidence(1), E, prompts[E]).brief == "own e1"
    assert reread.get(_claim(0), C, prompts[C]).brief == "seed c0"
    assert reread.get(_evidence(2), E, prompts[E]) is None and reread.get(_claim(1), C, prompts[C]) is None
    assert reread.seed_from(seed, sources, prompts) == {}                     # nothing left to copy
    assert seed_path.read_bytes() == seed_bytes


def test_records_are_the_distinct_briefs_the_later_row_winning(tmp_path, prompts) -> None:
    path = tmp_path / "briefs_x.jsonl"
    _store(path, [_record(prompts, BF.EVIDENCE_KIND, _evidence(0), brief="first"),
                  _record(prompts, BF.EVIDENCE_KIND, _evidence(0), brief="second"),
                  _record(prompts, BF.CLAIM_KIND, _claim(0))])
    assert [r.brief for r in BF.BriefStore(path).load().records()] == ["second", "a brief"]
    with pytest.raises(BF.BriefError, match="never loaded"):
        BF.BriefStore(path).records()


def test_check_seed_cli_exit_codes(tmp_path, prompts, capsys) -> None:
    seed = tmp_path / "briefs_seed.jsonl"
    _store(seed, [_record(prompts, BF.EVIDENCE_KIND, _evidence(0)), _record(prompts, BF.CLAIM_KIND, _claim(0))])
    efforts = ["--evidence-sub", "effort_xhigh", "--claim-sub", "effort_high"]
    assert BF._main(["--check-seed", str(seed), "--model", "claude-sonnet-5-5-cc", *efforts]) == 0
    assert "every brief matches: written by claude-sonnet-5-5-cc" in capsys.readouterr().out
    assert BF._main(["--check-seed", str(seed), "--model", "claude-opus-5-5-cc", *efforts]) == 1
    out = capsys.readouterr().out
    assert "written by claude-sonnet-5-5-cc, not claude-opus-5-5-cc" in out and "it seeds nothing" in out
    assert BF._main(["--check-seed", str(tmp_path / "briefs_missing.jsonl"), "--model", "claude-sonnet-5-5-cc",
                     *efforts]) == 1
    assert "does not exist" in capsys.readouterr().out
    with pytest.raises(SystemExit):
        BF._main(["--check-seed", str(seed), "--model", "claude-sonnet-5-5-cc"])      # both efforts are needed


def _generate(folder: Path, monkeypatch, **kw) -> int:
    """src.generate_briefs on three synthetic statements (their texts from a stand-in for hydration), evidence briefs
    at effort_xhigh into ``folder/briefs_run.jsonl``. Every case here stops before a call."""
    import src.generate_briefs as GB

    folder.mkdir(parents=True, exist_ok=True)
    items = folder / "items_seed_test.jsonl"
    items.write_text("".join(json.dumps({"item_id": f"x:{i}", "benchmark": "climatecheck", "evidence": None,
                                         "query": None, "candidate": None}) + "\n" for i in range(3)), encoding="utf-8")
    monkeypatch.setattr(GB, "hydrate", lambda rows: [dict(r, evidence=f"document {r['item_id'][2:]}",
                                                          candidate=f"claim {r['item_id'][2:]}") for r in rows])
    args = dict(items_path=items, model="claude-sonnet-5-5-cc", sub_condition="effort_xhigh",
                kinds=(BF.EVIDENCE_KIND,), out=folder / "briefs_run.jsonl", cache_dir=folder / "cache",
                results_dir=folder / "results", skip_quota_check=True)
    args.update(kw)
    return GB.generate(**args)


def test_generate_refuses_a_seed_it_cannot_trust(tmp_path, monkeypatch, capsys, prompts) -> None:
    E = BF.EVIDENCE_KIND
    assert _generate(tmp_path, monkeypatch, seed_store=tmp_path / "briefs_missing.jsonl") == 1
    out = capsys.readouterr().out
    assert "ABORT: the seed store" in out and "does not exist" in out
    own = tmp_path / "briefs_run.jsonl"
    _store(own, [_record(prompts, E, _evidence(0))])
    assert _generate(tmp_path, monkeypatch, seed_store=own) == 1
    assert "is this run's own store" in capsys.readouterr().out
    other = tmp_path / "briefs_seed.jsonl"
    _store(other, [_record(prompts, E, _evidence(1)), _record(prompts, E, _evidence(2), model="claude-opus-5-5-cc")])
    assert _generate(tmp_path, monkeypatch, seed_store=other) == 1
    out = capsys.readouterr().out
    assert "holds briefs written with other settings than this run's" in out and "stop and ask" in out
    assert len(BF.BriefStore(own).load()) == 1                                  # nothing was seeded


def test_generate_seeds_in_memory_on_a_dry_run_and_into_its_store_otherwise(tmp_path, monkeypatch, capsys,
                                                                            prompts) -> None:
    E, C = BF.EVIDENCE_KIND, BF.CLAIM_KIND
    seed = tmp_path / "briefs_seed.jsonl"
    # two evidence briefs of this stage, and a claim note: another stage's kind, neither checked nor copied here
    _store(seed, [_record(prompts, E, _evidence(0)), _record(prompts, E, _evidence(1)), _record(prompts, C, _claim(0))])
    seed_bytes = seed.read_bytes()
    dry = tmp_path / "dry"
    assert _generate(dry, monkeypatch, seed_store=seed, dry_run=True) == 0
    out = capsys.readouterr().out
    assert f"seeded       : 2 brief(s) {{'{E}': 2}} from {seed}" in out and "(dry run: counted, not written)" in out
    assert re.search(rf"{E}\s*:\s+3 distinct text\(s\) over 3 items \|\s+2 already in the store \|\s+1 to call", out)
    assert not (dry / "briefs_run.jsonl").exists() and seed.read_bytes() == seed_bytes
    full_seed = tmp_path / "briefs_seed_all.jsonl"
    _store(full_seed, [_record(prompts, E, _evidence(i)) for i in range(3)])
    real = tmp_path / "real"
    assert _generate(real, monkeypatch, seed_store=full_seed) == 0              # everything seeded: no call
    out = capsys.readouterr().out
    assert f"seeded       : 3 brief(s) {{'{E}': 3}}" in out
    assert "nothing to generate — every brief is already in the store" in out
    stored = BF.BriefStore(real / "briefs_run.jsonl").load()
    assert len(stored) == 3 and all(stored.has(_evidence(i), E, prompts[E]) for i in range(3))


# ── a seed across routes ──────────────────────────────────────────────────────────────

@pytest.mark.parametrize("stored, run, same", [
    ("claude-sonnet-5-5-cc", "claude-sonnet-5-5-api", True),      # the case it exists for: CLI store, API run
    ("claude-sonnet-5-5-api", "claude-sonnet-5-5-cc", True),      # and the other way round
    ("claude-opus-5-5-cc", "claude-opus-5-5-api", True),
    ("claude-opus-5-5-cc", "claude-sonnet-5-5-api", False),       # another model
    ("claude-sonnet-5-cc", "claude-sonnet-5-5-api", False),       # another version: another model id
    ("claude-sonnet-5-5-cc", "gpt-6-luna", False),
    ("nemotron", "nemotron-sampled", False),                      # one model id, one route: the decoding differs
    ("claude-sonnet-5-5-cc", "claude-sonnet-5-5-cc", False),      # the same key is not "another route"
    ("no-such-model", "claude-sonnet-5-5-api", False),
    ("", "claude-sonnet-5-5-api", False),
])
def test_same_model_other_route_is_one_model_id_on_two_routes_with_one_decoding(stored, run, same) -> None:
    assert BF.same_model_other_route(stored, run) is same


def test_a_store_the_cli_wrote_seeds_the_api_run_and_says_who_wrote_what(tmp_path, prompts) -> None:
    E, C = BF.EVIDENCE_KIND, BF.CLAIM_KIND
    subs = {E: "effort_xhigh", C: "effort_high"}
    cli = [_record(prompts, E, _evidence(0)), _record(prompts, E, _evidence(1)), _record(prompts, C, _claim(0))]
    seed = _store(tmp_path / "briefs_cli.jsonl", cli)
    assert BF.seed_mismatches(seed, model_key="claude-sonnet-5-5-api", sub_by_kind=subs, prompt_by_kind=prompts) == []
    assert BF.seed_writers(seed, BF.BRIEF_KINDS) == Counter({"claude-sonnet-5-5-cc": 3})
    # one brief by another model still refuses the whole store, whatever the route of the others
    mixed = _store(tmp_path / "briefs_mixed.jsonl", [*cli, _record(prompts, C, _claim(1), model="claude-opus-5-5-cc")])
    assert BF.seed_mismatches(mixed, model_key="claude-sonnet-5-5-api", sub_by_kind=subs, prompt_by_kind=prompts) == [
        f"1 brief(s): {C} written by claude-opus-5-5-cc, not claude-sonnet-5-5-api"]
    # seed_from counts the copied briefs by their writer
    run = BF.BriefStore(tmp_path / "briefs_run.jsonl").load()
    by_writer: Counter = Counter()
    assert run.seed_from(seed, [(E, _evidence(i)) for i in range(3)] + [(C, _claim(0))], prompts,
                         by_writer=by_writer) == {E: 2, C: 1}
    assert by_writer == Counter({"claude-sonnet-5-5-cc": 3})
    assert all(r.model_key == "claude-sonnet-5-5-cc" for r in BF.BriefStore(run.path).load().records())  # as stored
    text = BF.describe_writers(by_writer, "claude-sonnet-5-5-api")
    assert text.startswith("claude-sonnet-5-5-cc (Claude Code CLI): 3 ⚠️ claude-sonnet-5-5-cc is the same model "
                           "through another route than this run's claude-sonnet-5-5-api (allowed)")
    assert BF.describe_writers(Counter({"claude-sonnet-5-5-cc": 3}), "claude-sonnet-5-5-cc") == (
        "claude-sonnet-5-5-cc (Claude Code CLI): 3")                  # one route: no warning


def test_check_seed_passes_a_cli_store_for_the_api_model_and_names_the_route(tmp_path, prompts, capsys) -> None:
    seed = tmp_path / "briefs_seed.jsonl"
    _store(seed, [_record(prompts, BF.EVIDENCE_KIND, _evidence(0)), _record(prompts, BF.CLAIM_KIND, _claim(0))])
    efforts = ["--evidence-sub", "effort_xhigh", "--claim-sub", "effort_high"]
    assert BF._main(["--check-seed", str(seed), "--model", "claude-sonnet-5-5-api", *efforts]) == 0
    out = capsys.readouterr().out
    assert ("every brief matches: written by the same model as claude-sonnet-5-5-api, through another route "
            "(allowed), evidence at effort_xhigh, claim notes at effort_high, prompts evidence ") in out
    assert "⚠️ writers: claude-sonnet-5-5-cc (Claude Code CLI): 2 ⚠️ " in out
    assert BF._main(["--check-seed", str(seed), "--model", "claude-sonnet-5-5-cc", *efforts]) == 0
    assert "⚠️" not in capsys.readouterr().out                       # its own route: said as before
    assert BF._main(["--check-seed", str(seed), "--model", "claude-opus-5-5-api", *efforts]) == 1


def test_generate_on_the_api_route_seeds_from_a_cli_store_and_names_the_writer(tmp_path, monkeypatch, capsys,
                                                                               prompts) -> None:
    """A dry run of the Anthropic API's generation, seeded from a store the CLI wrote: nothing is called (no key
    here), the seed is copied in memory, and the plan line names the writer and its route."""
    E = BF.EVIDENCE_KIND
    seed = tmp_path / "briefs_seed.jsonl"
    _store(seed, [_record(prompts, E, _evidence(0)), _record(prompts, E, _evidence(1))])
    assert _generate(tmp_path / "dry", monkeypatch, model="claude-sonnet-5-5-api", allow_paid=True, max_usd=1.0,
                     seed_store=seed, dry_run=True) == 0
    out = capsys.readouterr().out
    assert (f"seeded       : 2 brief(s) {{'{E}': 2}} from {seed}") in out
    assert ("at effort_xhigh, written by claude-sonnet-5-5-cc (Claude Code CLI): 2 ⚠️ claude-sonnet-5-5-cc is the same "
            "model through another route than this run's claude-sonnet-5-5-api") in out
    assert re.search(rf"{E}\s*:\s+3 distinct text\(s\) over 3 items \|\s+2 already in the store \|\s+1 to call", out)


def test_writers_by_kind_counts_each_brief_once_by_its_writer(tmp_path, prompts) -> None:
    E, C = BF.EVIDENCE_KIND, BF.CLAIM_KIND
    store = _store(tmp_path / "briefs_x.jsonl", [
        _record(prompts, E, _evidence(0)), _record(prompts, E, _evidence(1), model="claude-sonnet-5-5-api"),
        _record(prompts, C, _claim(0)), _record(prompts, C, _claim(1))])
    # three statements, two of them sharing document 0 and claim 0: each brief counted once
    items = [{"item_id": f"x:{i}", "benchmark": "climatecheck", "evidence": f"document {d}", "candidate": f"claim {d}",
              "query": None} for i, d in ((0, 0), (1, 0), (2, 1))]
    assert BF.writers_by_kind(items, store, evidence_prompt_sha256=prompts[E], claim_prompt_sha256=prompts[C]) == {
        E: {"claude-sonnet-5-5-api": 1, "claude-sonnet-5-5-cc": 1}, C: {"claude-sonnet-5-5-cc": 2}}


def test_t9_says_when_a_briefs_run_judged_with_briefs_from_another_route(tmp_path) -> None:
    from src.report import table_t9

    def t9(writers, judge_key="claude-sonnet-5-5-api"):
        rid = "20991231T000000Z_condBRN_effort_xhigh"
        # a real manifest's shape: "model" is the model ID, the same on both routes; "model_key" names the route
        manifest = {"run_id": rid, "model": "claude-sonnet-5-5", "model_key": judge_key,
                    "provider_api": "anthropic" if judge_key.endswith("-api") else "claude_cli", "n_items": 3,
                    "briefs": {"role": "scored", "writers_by_kind": writers}}
        (tmp_path / f"{rid}.json").write_text(json.dumps(manifest), encoding="utf-8")
        return table_t9([], tmp_path, run_id=rid)

    mixed = t9({"evidence": {"claude-sonnet-5-5-cc": 481, "claude-sonnet-5-5-api": 271},
                "claim": {"claude-sonnet-5-5-cc": 500, "claude-sonnet-5-5-api": 313}})
    assert "## Briefs: who wrote them" in mixed
    assert "The judge is claude-sonnet-5-5-api (Anthropic API)." in mixed
    assert "| evidence briefs | claude-sonnet-5-5-cc (Claude Code CLI) | 481 |" in mixed
    assert "| claim notes | claude-sonnet-5-5-api (Anthropic API) | 313 |" in mixed
    assert "this run mixes two routes at the brief stage" in mixed
    own = t9({"evidence": {"claude-sonnet-5-5-api": 752}, "claim": {"claude-sonnet-5-5-api": 813}})
    assert "who wrote them" not in own and own == t9(None)          # one route: no section, as before
    # a Claude Code run seeded with Claude Code briefs is one route too
    cli = {"evidence": {"claude-sonnet-5-5-cc": 755}, "claim": {"claude-sonnet-5-5-cc": 810}}
    assert "who wrote them" not in t9(cli, judge_key="claude-sonnet-5-5-cc")
    assert "The judge is claude-sonnet-5-5-api (Anthropic API)." in t9(cli)    # the same briefs judged on the API


# ── the summary-graph report and the run index ────────────────────────────────────────

def test_the_summary_graph_report_and_the_run_index_know_the_big_pilot() -> None:
    from analysis.index_runs import TIERS
    from src.summary_graph import report as SGR
    from src.summary_graph import run as SGRUN

    bench = SGR.BENCHMARKS["final_bigpilot"]
    assert (bench["stem"], bench["label"]) == ("final_bigpilot_{half}", "final_bigpilot")
    assert bench["tier"] == REPO / "results" / "full_final_bigpilot_runs" / "llm_with_summary_graph"
    for half, path in FINAL_BIGPILOT_ITEMS.items():
        assert SGRUN._stem(path) == bench["stem"].format(half=half)   # the report finds the runner's state files
    names = [name for name, _ in TIERS]
    assert names.index("full_final_pilot_runs") < names.index("full_final_bigpilot_runs") < names.index(
        "full_benchmarks_run")


def test_a_run_published_in_part_reports_its_whole_runs_row_count(tmp_path) -> None:
    """A copy of the repository may publish only a run's rows for one statement set. Its manifest then records the
    whole run's row count, and a cut reports that count, not the rows left in the file."""
    rid = "20261014T040709Z_condAN_effort_high"
    preds = tmp_path / f"predictions_{rid}.jsonl"
    preds.write_text("{}\n{}\n{}\n", encoding="utf-8")
    manifests = tmp_path / "manifest"
    manifests.mkdir()
    assert FB.rows_in_run(preds, 3, manifests) == 3                       # no manifest: the file's own rows
    (manifests / f"{rid}.json").write_text(json.dumps({"items_path": "x"}), encoding="utf-8")
    assert FB.rows_in_run(preds, 3, manifests) == 3                       # a manifest without the field
    (manifests / f"{rid}.json").write_text(json.dumps({FB.PUBLISHED_ROWS_FIELD: {"rows_in_run": 1956}}),
                                           encoding="utf-8")
    assert FB.rows_in_run(preds, 3, manifests) == 1956                    # published in part: the whole run's count
    (manifests / f"{rid}.json").write_text(json.dumps({FB.PUBLISHED_ROWS_FIELD: {"rows_in_run": 2}}), encoding="utf-8")
    assert FB.rows_in_run(preds, 3, manifests) == 3                       # never fewer than the file holds
