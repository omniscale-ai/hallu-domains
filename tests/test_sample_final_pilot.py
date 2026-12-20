"""The final-benchmark pilot: reproducibility, verbatim rows, the benchmark's matching kept exactly, the
mirroring itself, and the run path a pilot run takes (the final benchmark's: digests, fresh cache, both versions'
tables, its own results tier)."""

from __future__ import annotations

import json
import shutil
from collections import Counter
from pathlib import Path

import pytest

from src import final_benchmark as FB
from src import report as REP
from src import run as R
from src import sample_final_pilot as sfp
from src.artifacts import read_items, sha256_file, verify_sha256, write_items
from src.paths import (FINAL_BENCHMARK_ITEMS, FINAL_PILOT_ITEMS, FINAL_PILOT_SHA256, is_final_benchmark_items,
                       is_full_benchmark_items, is_mirror_pilot_items)

REPO = Path(__file__).resolve().parents[1]


@pytest.fixture(scope="module")
def built() -> dict:
    return sfp.build()


@pytest.fixture(scope="module")
def committed() -> dict[str, list[dict]]:
    return FB.pilot_items()


@pytest.fixture(scope="module")
def benchmark() -> dict[str, list[dict]]:
    return FB.complete_items()


# ── the files ─────────────────────────────────────────────────────────────────────────

def test_the_committed_files_reproduce_byte_for_byte(built, tmp_path) -> None:
    for arm, path in FINAL_PILOT_ITEMS.items():
        assert verify_sha256(path), f"{path} no longer matches its sidecar"
        assert sha256_file(path) == FINAL_PILOT_SHA256[arm], "the pinned sha256 in src/paths.py is stale"
        assert write_items(tmp_path / path.name, built["pilot"][arm]) == sha256_file(path)


def test_every_row_is_a_verbatim_row_of_the_final_benchmark(committed, benchmark) -> None:
    # the run path, the text digests and the cache all key on this: same item_id, nothing added or altered
    for arm in sfp.ARMS:
        rows = {r["item_id"]: r for r in benchmark[arm]}
        pilot = committed[arm]
        assert len(pilot) == sfp.PER_ARM == 300
        assert len({r["item_id"] for r in pilot}) == 300
        assert all(rows[r["item_id"]] == r and r["strata"]["arm"] == arm for r in pilot)
        assert [r["item_id"] for r in pilot] == sorted(r["item_id"] for r in pilot)


def test_the_committed_files_carry_no_source_text(committed) -> None:
    for rows in committed.values():
        assert not any(r.get(k) for r in rows for k in ("evidence", "candidate", "query"))


# ── the matching, exactly ─────────────────────────────────────────────────────────────

def test_every_step_and_matched_label_holds_the_same_count_in_both_halves(committed) -> None:
    """The benchmark's defining property, read off the files themselves, not the report."""
    def counts(rows):
        return Counter((r["strata"]["arm_step"], sfp.matched_label(r)) for r in rows)
    assert counts(committed["scientific"]) == counts(committed["general"])
    assert Counter(r["strata"]["arm_step"] for r in committed["scientific"]) == \
           Counter(r["strata"]["arm_step"] for r in committed["general"])


def test_the_two_label_steps_are_matched_on_two_labels_and_hold_cap() -> None:
    assert sfp.labels_of("12K-20K") == sfp.labels_of("40K-60K") == ("supported", "not_supported")
    assert sfp.labels_of("5K-12K") == ("supported", "contradicted", "not_mentioned")


# ── the mirroring ─────────────────────────────────────────────────────────────────────

@pytest.mark.parametrize("dim", ["source", "label", "two_class", "band", "version"])
def test_every_marginal_mirrors_its_arm_within_one_point(built, dim) -> None:
    for arm, a in built["report"]["arms"].items():
        for key, n in a["marginals"]["arm"][dim].items():
            m = a["marginals"]["pilot"][dim].get(key, 0)
            assert abs(m / a["pilot_rows"] - n / a["arm_rows"]) < 0.01, (arm, dim, key)


def test_each_cell_gets_exactly_its_allocated_quota(committed, benchmark) -> None:
    three = FB.three_class_ids()
    quota = sfp.allocate(benchmark, three)
    for arm in sfp.ARMS:
        assert dict(Counter(sfp.cell_key(r, three) for r in committed[arm])) == quota[arm]


def test_the_pilots_three_class_version_is_inside_the_benchmarks(committed) -> None:
    three = FB.three_class_ids()
    for arm in sfp.ARMS:
        inside = [r for r in committed[arm] if r["item_id"] in three]
        assert all(r["gold_3class"] is not None for r in inside)
    cap = [r for r in committed["scientific"] if r["benchmark"] == "cap"]
    assert cap and not any(r["item_id"] in three for r in cap)


def test_every_drawn_unit_is_complete(committed, benchmark) -> None:
    for arm in sfp.ARMS:
        in_arm = Counter(sfp.unit_of(r) for r in benchmark[arm])
        for unit, n in Counter(sfp.unit_of(r) for r in committed[arm]).items():
            assert n == in_arm[unit], unit


def test_msumbench_shares_its_documents_several_statements_at_a_time(committed) -> None:
    """Whole summaries inside the fewest articles: statements still share a document, as in the benchmark."""
    ms = [r for r in committed["scientific"] if r["strata"]["arm_source"] == sfp.SUMMARY_SOURCE]
    per_article = Counter(r["cluster_id"] for r in ms)
    assert len(per_article) <= 8 and len(ms) / len(per_article) >= 8


@pytest.mark.parametrize("source", ["climatecheck_test", "climatecheck_train2026", "covidqa", "triviaplus_general"])
def test_cluster_size_mirrors_the_arm_within_ten_percent(built, source) -> None:
    for a in built["report"]["arms"].values():
        cs = a["cluster_structure"].get(source)
        if cs:
            assert abs(cs["pilot"]["mean_size"] / cs["arm"]["mean_size"] - 1) < 0.10, source


@pytest.mark.parametrize("stat", ["median", "mean"])
def test_document_length_mirrors_the_arm_within_three_percent(built, stat) -> None:
    for a in built["report"]["arms"].values():
        L = a["evidence_chars"]
        assert abs(L["pilot"][stat] / L["arm"][stat] - 1) < 0.03


# ── the pieces ────────────────────────────────────────────────────────────────────────

def test_step_spans() -> None:
    assert sfp.step_span("<1K") == (0, 1_000)
    assert sfp.step_span("1K-2.5K") == (1_000, 2_500)
    assert sfp.step_span(">=80K") == (80_000, None)


def test_a_stamp_that_disagrees_with_the_length_is_refused(benchmark) -> None:
    row = json.loads(json.dumps(benchmark["general"][0]))
    row["evidence_chars"] = 99_000
    with pytest.raises(sfp.FinalPilotError):
        sfp.cell_key(row, set())


def test_the_rebalance_never_moves_a_group_total() -> None:
    pools = {"a|x": 10, "a|y": 30, "b|x": 25, "b|y": 5}
    quota = {"a|x": 4, "a|y": 6, "b|x": 4, "b|y": 2}
    got = sfp._rebalance(dict(quota), pools, pools, group=lambda k: k[0], dims=[lambda k: k[2]],
                         order=sorted(pools))
    for g in "ab":
        assert sum(v for k, v in got.items() if k[0] == g) == sum(v for k, v in quota.items() if k[0] == g)
    assert all(got[k] <= pools[k] for k in got)


def test_it_refuses_to_overwrite(capsys) -> None:
    assert all(p.exists() for p in FINAL_PILOT_ITEMS.values())
    assert sfp._main([]) == 1
    assert "refusing to overwrite" in capsys.readouterr().err


# ── the run path a pilot run takes ────────────────────────────────────────────────────

def test_the_pilot_files_are_recognised_by_name_and_by_content(tmp_path) -> None:
    for path in FINAL_PILOT_ITEMS.values():
        assert FB.is_final_pilot_file(path) and FB.is_final_family_file(path)
        assert not FB.is_final_benchmark_file(path) and not is_final_benchmark_items(path)
        copy = tmp_path / "renamed.jsonl"
        shutil.copyfile(path, copy)
        assert FB.is_final_pilot_file(copy) and FB.is_final_family_file(copy)
    for path in FINAL_BENCHMARK_ITEMS.values():
        assert FB.is_final_family_file(path) and not FB.is_final_pilot_file(path)


def test_the_pilot_is_never_filed_as_a_full_benchmark_or_the_mirror() -> None:
    for path in FINAL_PILOT_ITEMS.values():
        assert not is_full_benchmark_items(path) and not is_mirror_pilot_items(path)


def _run(items_path: Path, **kw):
    # the pilot's own default prompt: an original one is refused there
    args = dict(items_path=items_path, condition=FB.PLAIN_CONDITION, sub_condition="effort_high", limit=None,
                pilot=False,
                cache_dir=Path("caches/cache_never_used_by_a_test"), results_dir=Path("results"),
                daily_budget=None, skip_quota_check=True, model="claude-sonnet-5-5-cc")
    args.update(kw)
    return R.run(**args)


def test_run_refuses_the_shared_cache_on_the_pilot(capsys) -> None:
    assert _run(FINAL_PILOT_ITEMS["general"], cache_dir=Path("cache")) == 1
    out = capsys.readouterr().out
    assert "SHARED" in out and "final-benchmark pilot" in out


def test_run_refuses_a_limit_on_the_pilot(capsys) -> None:
    assert _run(FINAL_PILOT_ITEMS["scientific"], limit=10) == 1
    assert "--limit" in capsys.readouterr().out


def _predictions_and_manifests(tmp_path: Path, items: dict[str, Path], ids: dict[str, list[str]]):
    rids = {"scientific": "20991231T000000Z_condA_effort_high", "general": "20991231T000001Z_condA_effort_high"}
    manifest_dir = tmp_path / "manifest"
    manifest_dir.mkdir(parents=True, exist_ok=True)
    preds = []
    for arm, rid in rids.items():
        path = tmp_path / f"predictions_{rid}.jsonl"
        path.write_text("".join(json.dumps({"item_id": i, "pred_3class": "supported", "parse_status": "tool_call",
                                            "prompt_condition": "A", "detector": "direct"}) + "\n"
                                for i in ids[arm]), encoding="utf-8")
        (manifest_dir / f"{rid}.json").write_text(json.dumps({"run_id": rid, "items_path": str(items[arm])}),
                                                  encoding="utf-8")
        preds.append(path)
    return preds, manifest_dir


def _cache(root: Path, n: int) -> Path:
    for k in range(n):
        (root / f"{k % 256:02x}").mkdir(parents=True, exist_ok=True)
        (root / f"{k % 256:02x}" / f"key{k}.json").write_text("{}", encoding="utf-8")
    return root


def test_the_check_after_a_pilot_run_holds_it_to_the_pilots_statements(tmp_path, committed) -> None:
    ids = {arm: [r["item_id"] for r in committed[arm]] for arm in sfp.ARMS}
    preds, manifests = _predictions_and_manifests(tmp_path, FINAL_PILOT_ITEMS, ids)
    assert FB.run_benchmark(preds, manifests) == "pilot"
    problems, lines = FB.check_run(preds, _cache(tmp_path / "cache_run1_x", 600), manifests)
    assert problems == [] and "600 of 600" in lines[0] and "pilot" in lines[0]
    # the same predictions held to the full benchmark would be missing 3,365 statements
    mixed = {"scientific": FINAL_PILOT_ITEMS["scientific"], "general": FINAL_BENCHMARK_ITEMS["general"]}
    preds2, manifests2 = _predictions_and_manifests(tmp_path / "mixed", mixed, ids)
    with pytest.raises(FB.FinalBenchmarkError, match="one statement set"):
        FB.check_run(preds2, tmp_path / "cache_run1_x", manifests2)


def test_a_pilot_report_writes_both_versions_and_names_itself_a_pilot(tmp_path, committed) -> None:
    sources = []
    for arm, items in FINAL_PILOT_ITEMS.items():
        path = tmp_path / "pred" / f"predictions_2099123{1 if arm == 'general' else 0}T000000Z_condA_effort_high.jsonl"
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text("".join(json.dumps({"item_id": r["item_id"], "pred_3class": "supported",
                                            "parse_status": "tool_call"}) + "\n" for r in committed[arm]),
                        encoding="utf-8")
        sources.append((items, path))
    written = REP.build_all_tables(sources=sources, tables_dir=tmp_path / "tables", manifest_dir=tmp_path,
                                   resamples=10)
    assert "three_class_version/T1" in written and "complete_version/T1" in written
    # no T6 or T8 in either version folder of a pilot report either
    assert not any(key.endswith(("/T6", "/T8")) for key in written)
    assert not any((tmp_path / "tables" / d / f"{t}.md").exists()
                   for d in ("three_class_version", "complete_version") for t in ("T6", "T8"))
    assert "final-benchmark pilot" in written["T9"].read_text(encoding="utf-8")
    t1 = written["complete_version/T1"].read_text(encoding="utf-8")
    assert "The final-benchmark pilot" in t1 and "every statement of the pilot" in t1
    # on the pilot, T2 stays a one-line stub whose reason is the pilot's CovidQA count
    n_covidqa = sum(1 for r in committed["scientific"] if r["strata"]["arm_source"] == "covidqa")
    for d in ("three_class_version", "complete_version"):
        t2 = written[f"{d}/T2"].read_text(encoding="utf-8")
        stub = [line for line in t2.splitlines() if line.startswith("**Not computed.**")]
        assert len(stub) == 1 and f"The final-benchmark pilot holds only {n_covidqa:,} CovidQA statements" in stub[0]
        assert "## The two sides" not in t2
    mixed = [sources[0], (FINAL_BENCHMARK_ITEMS["general"], sources[1][1])]
    with pytest.raises(ValueError, match="cannot be merged"):
        REP.build_all_tables(sources=mixed, tables_dir=tmp_path / "t2", manifest_dir=tmp_path, resamples=10)


def test_the_driver_runs_the_pilot_under_its_own_names(tmp_path) -> None:
    import os
    import subprocess
    import sys
    bash = shutil.which("bash")
    if bash is None:
        pytest.skip("no bash on this machine")
    env = {**{k: v for k, v in os.environ.items() if k not in ("COND", "LABEL", "SUMMARY_GRAPH", "ORIGINAL_PROMPT")},
           "RUN": "1", "MODEL": "claude-sonnet-5-5-cc", "SUB": "effort_high",
           "MODEL_SLUG": "sonnet55", "DRY_RUN": "1", "PILOT": "1", "PY": sys.executable}
    out = subprocess.run([bash, "scripts/run_final_benchmark.sh"], cwd=REPO, env=env, capture_output=True,
                         text=True, timeout=120)
    assert out.returncode == 0, out.stderr
    # the plain detector's lenient + list prompt by default, under names of its own, never the names of the
    # original-prompt pilot run 1 (whose .done / .reported markers would make the driver skip it)
    assert "caches/cache_run1_final_pilot_sonnet55_effort_high_lenient2 " in out.stdout
    assert "results/full_final_pilot_runs/raw_llm/tables_effort_high_lenient2_final_pilot_sonnet55_run1" in out.stdout
    assert out.stdout.count("items/items_final_pilot_") == 2 and "bandmatched_four" not in out.stdout
    out = subprocess.run([bash, "scripts/run_final_benchmark.sh"], cwd=REPO, env={**env, "COND": "A"},
                         capture_output=True, text=True, timeout=120)
    assert out.returncode == 2 and "is an ORIGINAL prompt" in out.stdout          # only when asked for
    out = subprocess.run([bash, "scripts/run_final_benchmark.sh"], cwd=REPO,
                         env={**env, "COND": "A", "ORIGINAL_PROMPT": "1"}, capture_output=True, text=True, timeout=120)
    assert out.returncode == 0, out.stderr
    assert "caches/cache_run1_final_pilot_sonnet55_effort_high " in out.stdout
    assert "results/full_final_pilot_runs/raw_llm/tables_effort_high_final_pilot_sonnet55_run1" in out.stdout
