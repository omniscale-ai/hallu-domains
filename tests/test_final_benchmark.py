"""The final matched benchmark: its versions, its text digests, its self-contained
file, and what ``src.run`` refuses on it.

Without data: the version membership, the committed digest file's shape, the labels the file writes,
reading texts from a (synthetic) self-contained file, and run.py's refusals, which come before any
call or login check. With data (``dataset``): a fresh hydrate matches the committed digests, and the
self-contained file (when it is on disk; it is gitignored) matches a fresh build.
"""

from __future__ import annotations

import hashlib
import json
import shutil
from pathlib import Path

import pytest

from src import final_benchmark as FB
from src.loaders import cap_markdown as CAPM
from src import run as R
from src.artifacts import read_items, verify_sha256
from src.paths import (FINAL_BENCHMARK_FILE, FINAL_BENCHMARK_ITEMS, FINAL_BENCHMARK_TEXT_DIGESTS,
                       FINAL_BENCHMARK_THREECLASS_ITEMS, FINAL_BIGPILOT_ITEMS, MATCHED_ARM_ITEMS)

REPO = Path(__file__).resolve().parents[1]


@pytest.fixture(scope="module")
def complete():
    return FB.complete_items()


# ── the versions and the digests (committed files only) ───────────────────────────────

def test_the_complete_files_are_recognised_by_name_and_by_content(tmp_path):
    for path in FINAL_BENCHMARK_ITEMS.values():
        assert FB.is_final_benchmark_file(path)
        copy = tmp_path / "renamed.jsonl"
        shutil.copyfile(path, copy)
        assert FB.is_final_benchmark_file(copy)
    for path in (*FINAL_BENCHMARK_THREECLASS_ITEMS.values(), *MATCHED_ARM_ITEMS.values()):
        assert not FB.is_final_benchmark_file(path)


def test_the_three_class_version_is_inside_the_complete_one(complete):
    ids = FB.three_class_ids()
    every = {r["item_id"] for arm in FB.ARMS for r in complete[arm]}
    assert len(ids) == 3_714 and ids < every
    assert not any(r["benchmark"] == "cap" for arm in FB.ARMS for r in complete[arm] if r["item_id"] in ids)


def test_the_committed_digests_cover_every_statement_in_order(complete):
    assert verify_sha256(FINAL_BENCHMARK_TEXT_DIGESTS)
    records = read_items(FINAL_BENCHMARK_TEXT_DIGESTS)
    assert [r["item_id"] for r in records] == [r["item_id"] for arm in FB.ARMS for r in complete[arm]]
    for record, item in zip(records, (i for arm in FB.ARMS for i in complete[arm])):
        assert set(record) == {"item_id", "evidence_sha256", "query_sha256", "candidate_sha256", "images"}
        assert bool(record["images"]) == (item["benchmark"] == "cap"
                                          and item["strata"]["paper"] not in CAPM.PAPERS_WITHOUT_PICTURES)
        assert (record["query_sha256"] is None) == (item["benchmark"] in ("climatecheck", "msumbench"))
    assert sum(len(r["images"]) for r in records if r["item_id"].startswith("cap:")) > 0


def test_the_labels_the_file_writes(complete):
    sci = {r["strata"]["arm_source"]: r for r in complete["scientific"]}
    assert FB.gold_raw(sci["climatecheck_test"]) in ("Supports", "Refutes", "Not Enough Information")
    assert FB.gold_raw(sci["covidqa"]) in ("supports", "contradicts", "not-mentioned")
    assert FB.gold_raw(sci["msumbench_medical"]).startswith("fv_label=")
    cap = [r for r in complete["scientific"] if r["benchmark"] == "cap"]
    assert {FB.gold_raw(r) for r in cap} == {"has_factual_mistakes=y", "has_factual_mistakes=n"}
    assert {(r["gold_binary"], FB.gold_2class(r)) for r in cap} == {(0, "supported"), (1, "unsupported")}
    for r in complete["general"][:50]:
        assert FB.gold_2class(r) == ("supported" if r["gold_3class"] == "supported" else "unsupported")


# ── texts from the self-contained file (synthetic) ─────────────────────────────────────

def _sha(text: str | None) -> str | None:
    return None if text is None else hashlib.sha256(text.encode("utf-8")).hexdigest()


def _file(tmp_path: Path, items: list[dict], texts: dict[str, tuple[str, str | None, str]],
          mutate=None) -> Path:
    rows = []
    for item in items:
        evidence, query, candidate = texts[item["item_id"]]
        row = {"item_id": item["item_id"], "evidence": evidence, "query": query, "candidate": candidate,
               "length_chars": item["evidence_chars"], "format": FB.FILE_FORMAT,
               **{f: item[f] for f in FB._ITEM_FIELDS}}
        if mutate:
            mutate(row)
        rows.append(row)
    path = tmp_path / "final_matched_benchmark.jsonl"
    path.write_text("".join(json.dumps(r) + "\n" for r in rows), encoding="utf-8")
    return path


def test_texts_come_from_the_file_and_are_checked_against_the_digests(tmp_path, monkeypatch, complete):
    items = complete["general"][:2]
    texts = {i["item_id"]: ("doc " + i["item_id"], "q?", "c" * i["candidate_chars"]) for i in items}
    digests = {i: {"item_id": i, "evidence_sha256": _sha(t[0]), "query_sha256": _sha(t[1]),
                   "candidate_sha256": _sha(t[2]), "images": []} for i, t in texts.items()}
    monkeypatch.setattr(FB, "read_text_digests", lambda path=None: digests)
    filled = FB.texts_from_file(_file(tmp_path, items, texts), items)
    assert [f["evidence"] for f in filled] == [texts[i["item_id"]][0] for i in items]
    digests[items[0]["item_id"]]["evidence_sha256"] = "0" * 64
    with pytest.raises(FB.FinalBenchmarkError, match="differ from the committed text digests"):
        FB.texts_from_file(_file(tmp_path, items, texts), items)


def test_a_file_row_that_disagrees_with_its_item_record_is_refused(tmp_path, monkeypatch, complete):
    items = complete["general"][:1]
    texts = {items[0]["item_id"]: ("doc", "q?", "c" * items[0]["candidate_chars"])}
    monkeypatch.setattr(FB, "read_text_digests", lambda path=None: {})
    bad = _file(tmp_path, items, texts, mutate=lambda r: r.__setitem__("gold_3class", "contradicted"))
    with pytest.raises(FB.FinalBenchmarkError, match="disagree on"):
        FB.texts_from_file(bad, items)
    other = _file(tmp_path, items, texts, mutate=lambda r: r.__setitem__("format", "something/0"))
    with pytest.raises(FB.FinalBenchmarkError, match="format"):
        FB.texts_from_file(other, items)


# ── run.py refuses, before any call or login check ────────────────────────────────────

def _run(items_path: Path, **kw):
    # the final benchmark's own default prompt: an original one is refused there
    args = dict(items_path=items_path, condition=FB.PLAIN_CONDITION, sub_condition="effort_high", limit=None,
                pilot=False,
                cache_dir=Path("caches/cache_never_used_by_a_test"), results_dir=Path("results"),
                daily_budget=None, skip_quota_check=True, model="claude-sonnet-5-5-cc")
    args.update(kw)
    return R.run(**args)


def test_run_refuses_the_three_class_files(capsys):
    for path in FINAL_BENCHMARK_THREECLASS_ITEMS.values():
        assert _run(path) == 1
        assert "never run on its own" in capsys.readouterr().out


def test_run_refuses_the_shared_cache_on_the_final_benchmark(capsys):
    # the check is shown on the big pilot
    assert _run(FINAL_BIGPILOT_ITEMS["general"], cache_dir=Path("cache")) == 1
    assert "SHARED" in capsys.readouterr().out


def test_run_refuses_text_from_on_another_item_file(capsys):
    assert _run(MATCHED_ARM_ITEMS["general"], text_from=Path("x.jsonl")) == 1
    assert "--text-from" in capsys.readouterr().out


def test_the_correct_flag_on_a_binary_only_item():
    assert R._correct_flag("supported", None, 0) is True
    assert R._correct_flag("contradicted", None, 1) is True
    assert R._correct_flag("not_mentioned", None, 1) is True
    assert R._correct_flag("supported", None, 1) is False
    assert R._correct_flag("not_mentioned", None, 0) is False
    assert R._correct_flag("parse_failure", None, 1) is None
    assert R._correct_flag("supported", "supported") is True and R._correct_flag("supported", "contradicted") is False


# ── against the data ──────────────────────────────────────────────────────────────────

needs_data = pytest.mark.skipif(not (REPO / "CAP" / "markdown").is_dir() or
                                not (REPO / "data" / "msumbench" / "repo").is_dir(),
                                reason="the datasets or CAP's markdown are not on disk here")


@needs_data
@pytest.mark.dataset
def test_a_fresh_hydrate_matches_the_committed_digests(complete):
    from src.hydrate import hydrate

    assert sum(FB.verify_texts(hydrate(complete[arm])) for arm in FB.ARMS) == 3_965


@needs_data
@pytest.mark.dataset
@pytest.mark.skipif(not (REPO / FINAL_BENCHMARK_FILE).is_file(), reason="the self-contained file is not built here")
def test_the_self_contained_file_matches_a_fresh_build():
    rows = FB.build_rows()
    assert FB.verify_file(rows=rows) == hashlib.sha256((REPO / FINAL_BENCHMARK_FILE).read_bytes()).hexdigest()
    assert sum(FB.VERSION_THREE_CLASS in r["versions"] for r in rows) == 3_714
    cap = [r for r in rows if r["source_part"] == "cap_english"]
    assert len(cap) == 124 and all(r["gold_3class"] is None for r in cap)
    assert all(bool(r["images"]) == (r["strata"]["paper"] not in CAPM.PAPERS_WITHOUT_PICTURES) for r in cap)
    assert all(r["parent"]["paper_title"] for r in cap)


# ── runs made outside src.run, and the check after a run ──────────────────────

def test_runners_refuse_the_three_class_files_and_pass_every_other():
    for path in FINAL_BENCHMARK_THREECLASS_ITEMS.values():
        with pytest.raises(FB.FinalBenchmarkError, match="never run on its own"):
            FB.refuse_three_class_file(REPO / path)
    for path in (*FINAL_BENCHMARK_ITEMS.values(), REPO / "items/items_mirror_pilot_general.jsonl"):
        FB.refuse_three_class_file(REPO / path)


class _Spec:
    def __init__(self, accepts_images: bool) -> None:
        self.key, self.accepts_images = "probe-model", accepts_images


def test_runner_text_check(monkeypatch, complete):
    from src.media import MediaError
    item = dict(complete["scientific"][0], evidence="doc", query=None, candidate="claim")
    assert FB.check_runner_texts(REPO / "items/items_mirror_pilot_general.jsonl", [item], _Spec(False)) is None
    good = {item["item_id"]: FB.digest_record(item)}
    monkeypatch.setattr(FB, "read_text_digests", lambda path=None: good)
    final = FB.FINAL_BENCHMARK_ITEMS["scientific"]
    assert "1 hydrated statement(s) match" in FB.check_runner_texts(final, [item], _Spec(False))
    with pytest.raises(FB.FinalBenchmarkError):
        FB.check_runner_texts(final, [dict(item, evidence="another doc")], _Spec(True))
    pictured = dict(item, evidence="see ![t](images/" + "a" * 64 + ".jpg)")
    monkeypatch.setattr(FB, "verify_texts", lambda hydrated, **kw: len(list(hydrated)))
    with pytest.raises(MediaError, match="reading pictures"):
        FB.check_runner_texts(final, [pictured], _Spec(False))
    assert FB.check_runner_texts(final, [pictured], _Spec(True))


def test_the_runner_text_check_reads_the_pictures_from_the_folder_it_is_given(monkeypatch, tmp_path, complete):
    """With --text-from the pictures sit beside the self-contained file, and a copy of the repository has no
    CAP/markdown (gitignored): the check must read them from the folder it is given, not fall back."""
    cap = next(i for i in complete["scientific"] if i["benchmark"] == "cap")
    rel = "images/" + "b" * 64 + ".jpg"
    folder = tmp_path / "bundle"
    (folder / "images").mkdir(parents=True)
    (folder / rel).write_bytes(b"a picture")
    item = dict(cap, evidence=f"see ![t]({rel})", query=None, candidate="claim")
    monkeypatch.setattr(CAPM, "DEFAULT_MARKDOWN_DIR", tmp_path / "no_CAP_markdown")
    good = {item["item_id"]: FB.digest_record(item, image_root=folder)}
    monkeypatch.setattr(FB, "read_text_digests", lambda path=None: good)
    final = FB.FINAL_BENCHMARK_ITEMS["scientific"]
    assert "1 hydrated statement(s) match" in FB.check_runner_texts(final, [item], _Spec(True), image_root=folder)
    with pytest.raises(FB.FinalBenchmarkError, match="is not in"):
        FB.check_runner_texts(final, [item], _Spec(True))          # no folder named: CAP/markdown, absent here


def _predictions(tmp_path: Path, complete, *, drop: int = 0, twice: bool = False, status=None) -> list[Path]:
    paths = []
    for arm in ("scientific", "general"):
        rows = [{"item_id": i["item_id"], "pred_3class": "supported", "parse_status": "tool_call",
                 "prompt_condition": "A", "detector": "direct"} for i in complete[arm]]
        if arm == "general":
            rows = rows[drop:]
            if twice:
                rows.append(rows[0])
            if status:
                rows[0] = dict(rows[0], pred_3class="parse_failure", parse_status=status)
        path = tmp_path / f"predictions_{arm}.jsonl"
        path.write_text("".join(json.dumps(r) + "\n" for r in rows), encoding="utf-8")
        paths.append(path)
    return paths


def _cache(tmp_path: Path, n: int) -> Path:
    root = tmp_path / "cache_run1_check"
    for k in range(n):
        (root / f"{k:02x}"[:2]).mkdir(parents=True, exist_ok=True)
        (root / f"{k:02x}"[:2] / f"key{k}.json").write_text("{}", encoding="utf-8")
    return root


def test_the_check_after_a_run(tmp_path, complete):
    n = sum(len(v) for v in complete.values())
    problems, lines = FB.check_run(_predictions(tmp_path, complete), _cache(tmp_path, n))
    assert problems == [] and f"{n:,} of {n:,}" in lines[0]
    problems, _ = FB.check_run(_predictions(tmp_path, complete, drop=3), _cache(tmp_path, n))
    assert any("3 statement(s) have no prediction row" in p for p in problems)
    problems, _ = FB.check_run(_predictions(tmp_path, complete, twice=True), _cache(tmp_path, n))
    assert any("more than one prediction row" in p for p in problems)
    # a failed call is never cached, so one failure means one entry fewer — and an extra entry is refused
    assert FB.check_run(_predictions(tmp_path, complete, status="client_error"),
                        _cache(tmp_path / "f", n - 1))[0] == []
    problems, _ = FB.check_run(_predictions(tmp_path, complete), _cache(tmp_path / "x", n + 5))
    assert any("not one to one" in p for p in problems)


def test_the_rationale_sidecar_grades_cap_on_two_classes(complete):
    from src.rationale import _sidecar_correct
    cap = [i for i in complete["scientific"] if i["benchmark"] == "cap"]
    supported = next(i for i in cap if i["gold_binary"] == 0)
    unsupported = next(i for i in cap if i["gold_binary"] == 1)
    assert _sidecar_correct("supported", supported) and not _sidecar_correct("contradicted", supported)
    assert _sidecar_correct("not_mentioned", unsupported) and _sidecar_correct("contradicted", unsupported)
    assert not _sidecar_correct("parse_failure", unsupported)
    other = complete["general"][0]
    assert _sidecar_correct(other["gold_3class"], other)


def test_the_driver_names_every_configuration(tmp_path):
    """The final driver's names for every configuration, checked on the big pilot (the same naming rules as the
    full benchmark's, the big pilot's names)."""
    import subprocess
    bash = shutil.which("bash")
    if bash is None:
        pytest.skip("no bash on this machine")
    base = {k: v for k, v in __import__("os").environ.items()
            if k not in ("COND", "LABEL", "SUMMARY_GRAPH", "JUDGES", "PILOT", "ORIGINAL_PROMPT", "EXTRA")}
    base.update(RUN="2", MODEL="claude-sonnet-5-5-cc", SUB="effort_high", MODEL_SLUG="sonnet55", DRY_RUN="1",
                BIGPILOT="1",
                PY=str(Path(__import__("sys").executable)))

    def dry(**extra: str) -> "subprocess.CompletedProcess[str]":
        return subprocess.run([bash, "scripts/run_final_benchmark.sh"], cwd=REPO, env={**base, **extra},
                              capture_output=True, text=True, timeout=120)

    # by default the plain detector's prompt, the lenient + list prompt (AN), with it in every name
    out = dry()
    assert out.returncode == 0, out.stderr
    assert out.stdout.count("--condition AN ") == 2 and "--original-prompt" not in out.stdout
    assert "caches/cache_run2_final_bigpilot_sonnet55_effort_high_lenient2 " in out.stdout
    assert "results/full_final_bigpilot_runs/raw_llm/tables_effort_high_lenient2_final_bigpilot_sonnet55_run2" in out.stdout
    assert out.stdout.count("items/items_final_bigpilot_") == 2 and "--limit" not in out.stdout
    assert "prompt lenient + list, condAN" in out.stdout
    # an original prompt is refused unless asked for by name, and then it keeps the names it always had
    # (an earlier run's markers stay its own) and src.run is told so
    for cond in ("A", "AR", "AC", "BR"):
        out = dry(COND=cond)
        assert out.returncode == 2 and "is an ORIGINAL prompt" in out.stdout and "Not starting" in out.stdout, cond
    out = dry(COND="A", ORIGINAL_PROMPT="1")
    assert out.returncode == 0, out.stderr
    assert out.stdout.count("--condition A ") == 2 and out.stdout.count("--original-prompt") == 2
    assert "caches/cache_run2_final_bigpilot_sonnet55_effort_high " in out.stdout and "prompt ORIGINAL, condA" in out.stdout
    assert dry(ORIGINAL_PROMPT="1").stdout.count("--condition A ") == 2          # A is the default then
    for cond in ("AN", "RC"):                                                     # nothing original to select
        assert dry(COND=cond, ORIGINAL_PROMPT="1").returncode == 2, cond
    # the summary graph never takes a plain run's names; its judges are the lenient + list prompt's by default
    out = dry(SUMMARY_GRAPH="1")
    assert "tag final_bigpilot_sonnet55_summary_graph_lenient2_run2 " in out.stdout and "--original-prompt" not in out.stdout
    assert "prompt summary graph, lenient + list judges" in out.stdout
    out = dry(SUMMARY_GRAPH="1", ORIGINAL_PROMPT="1")
    assert "tag final_bigpilot_sonnet55_summary_graph_run2 " in out.stdout and out.stdout.count("--original-prompt") == 2
    # the final grid's summary graph asks the graph + document judge only (JUDGES=SGD): passed to
    # both halves' runner (and the report); unset, both judges are asked as before; a typo or a non-graph run stops
    assert "--judges" not in dry(SUMMARY_GRAPH="1").stdout
    out = dry(SUMMARY_GRAPH="1", JUDGES="SGD")
    assert out.returncode == 0, out.stderr
    assert out.stdout.count("--judges SGD") == 2 and "judges SGD only" in out.stdout
    assert "tag final_bigpilot_sonnet55_summary_graph_lenient2_run2 " in out.stdout
    for bad in ({"JUDGES": "SGD"}, {"SUMMARY_GRAPH": "1", "JUDGES": "SDG"}, {"SUMMARY_GRAPH": "1", "JUDGES": ","}):
        assert dry(**bad).returncode == 2, bad
    # each lenient configuration gets `_lenient2` appended even to the label passed, and is filed
    # beside its original's runs; the originals keep their names
    for cond, label, folder in (("ARN", "effort_xhigh_rationale", "llm_with_rationale"),
                                ("ACN", "effort_xhigh_critic", "llm_with_critic"),
                                ("BRN", "effort_xhigh_briefs", "llm_with_briefs")):
        out = dry(COND=cond, LABEL=label, SUB="effort_xhigh")
        assert out.returncode == 0, out.stderr
        assert out.stdout.count(f"--condition {cond} ") == 2
        assert (f"results/full_final_bigpilot_runs/{folder}/tables_{label}_lenient2_final_bigpilot_sonnet55_run2"
                in out.stdout), cond
    assert "tag final_bigpilot_sonnet55_effort_xhigh_rationale_lenient2_run2 " in dry(
        COND="ARN", LABEL="effort_xhigh_rationale_lenient2", SUB="effort_xhigh").stdout   # never appended twice
    assert "tag final_bigpilot_sonnet55_effort_xhigh_rationale_run2 " in dry(
        COND="AR", ORIGINAL_PROMPT="1", LABEL="effort_xhigh_rationale", SUB="effort_xhigh").stdout
    # the RefChecker wrapper keeps RefChecker's own prompts: never switched, never renamed, never refused
    out = dry(COND="RC", LABEL="effort_high_wrapper_claimfix",
              EXTRA="--pilot --detector refchecker --claim-format triplet --joint --claim-context")
    assert out.returncode == 0, out.stderr
    assert out.stdout.count("--condition RC ") == 2 and "_lenient2" not in out.stdout
    assert "results/full_final_bigpilot_runs/llm_with_wrapper/tables_effort_high_wrapper_claimfix_final_bigpilot" in out.stdout
    assert "prompt its own prompts, condRC" in out.stdout
    assert dry(MODEL="nemotron", MODEL_SLUG="ultra").returncode == 2
    assert dry(BIGPILOT="").returncode == 0                  # the full benchmark runs too
