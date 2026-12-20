"""Which item files a model may make calls on (src.final_benchmark.run_refusal). The full benchmark refuses the
direct-API and Claude Code CLI models (the paper reports the big pilot), and the older pilots (the original balanced pilot
and the mirrored pilot) run only when one is named explicitly (ALLOW_PILOTS). Every entry point that calls a model over
an item file asks before anything is read. Offline: no call is ever made."""

from __future__ import annotations

import shutil
import subprocess
from pathlib import Path

import pytest

from src import final_benchmark as FB
from src import generate_briefs as gb
from src import generate_graphs as gg
from src import generate_graphs_chunked as ggc
from src import generate_graphs_stitch as ggs
from src import run as R
from src.artifacts import sha256_file
from src.models import MODELS
from src.paths import (FINAL_BENCHMARK_ITEMS, FINAL_BIGPILOT_ITEMS, FINAL_PILOT_ITEMS, OLDER_PILOT_ITEMS,
                       OLDER_PILOT_SHA256)
from src.summary_graph import run as SG

REPO = Path(__file__).resolve().parents[1]
CLI_MODELS = sorted(k for k, s in MODELS.items() if s.provider_api == "claude_cli")
OG = OLDER_PILOT_ITEMS["og"][0]
MIRROR = OLDER_PILOT_ITEMS["mirror"]
OLDER = (OG, *MIRROR)


@pytest.fixture(autouse=True)
def _nothing_allowed(monkeypatch):
    """Whatever the caller's shell holds, a test sees only the ALLOW_PILOTS it sets itself."""
    monkeypatch.delenv(FB.ALLOW_PILOTS_ENV, raising=False)


# ── the full benchmark: every route runs on it ──────────────────────────────────────────────────────────────────────

def test_every_claude_code_cli_model_runs_on_the_full_benchmark_and_on_both_pilots():
    assert {"claude-sonnet-5-5-cc", "claude-opus-5-5-cc"} <= set(CLI_MODELS)
    for model in CLI_MODELS:
        for run in (1, "2", None):
            assert all(FB.refused_run(model, s, run) is None for s in ("final", "pilot", "bigpilot"))
            assert FB.run_refusal(model, FINAL_BENCHMARK_ITEMS["general"], run) is None


def test_the_openrouter_models_keep_every_statement_set():
    """MiMo is off the final benchmark by decision, not in code; Nemotron is refused by the final driver."""
    for model in ("mimo-v2-6-pro", "nemotron"):
        assert all(FB.refused_run(model, s, 1) is None for s in FB.STATEMENT_SETS)


# ── the older pilots ─────────────────────────────────────────────────────────────────────────────────────────────────

def test_the_older_pilots_hashes_are_their_committed_sidecars():
    present = {name: files for name, files in OLDER_PILOT_ITEMS.items() if all((REPO / f).is_file() for f in files)}
    if not present:
        pytest.skip("the older pilots' item files are not in this copy of the repository")
    for name, files in present.items():   # an older pilot left out of this copy is skipped, not failed
        assert {sha256_file(REPO / f) for f in files} == OLDER_PILOT_SHA256[name]
        for f in files:
            assert (REPO / f).with_suffix(".sha256").read_text(encoding="utf-8").split()[0] in OLDER_PILOT_SHA256[name]


@pytest.mark.parametrize("model", ["claude-sonnet-5-5-cc", "claude-sonnet-5-5-api", "gpt-6-luna", "mimo-v2-6-pro",
                                   "nemotron"])
def test_an_older_pilot_is_refused_for_every_model_unless_named_explicitly(model, monkeypatch):
    for path in OLDER:
        refusal = FB.run_refusal(model, path)
        assert "asked for by name" in refusal and f"{FB.ALLOW_PILOTS_ENV}={FB.older_pilot_of(path)}" in refusal
    monkeypatch.setenv(FB.ALLOW_PILOTS_ENV, "og")
    assert FB.run_refusal(model, OG) is None
    assert all(FB.run_refusal(model, p) for p in MIRROR)            # naming one pilot opens that one only
    monkeypatch.setenv(FB.ALLOW_PILOTS_ENV, " og, MIRROR ")
    assert all(FB.run_refusal(model, p) is None for p in OLDER)
    monkeypatch.setenv(FB.ALLOW_PILOTS_ENV, "mirrored")             # a name that is no pilot opens nothing
    assert "not an older pilot" in FB.run_refusal(model, OG)


def test_an_older_pilot_is_known_by_its_content_anywhere(tmp_path):
    copy = tmp_path / "renamed.jsonl"
    shutil.copy(REPO / MIRROR[1], copy)
    assert FB.older_pilot_of(copy) == "mirror" and FB.run_refusal("claude-sonnet-5-5-cc", copy)
    assert FB.older_pilot_of(Path(str(REPO / OG).replace("/", "\\"))) == "og"     # a path as a manifest records it
    assert FB.older_pilot_of(tmp_path / "missing.jsonl") is None and FB.older_pilot_of(None) is None


def test_the_final_pilot_the_big_pilot_and_every_other_file_are_never_older_pilots(tmp_path):
    other = tmp_path / "items.jsonl"
    other.write_text('{"item_id": "x"}\n', encoding="utf-8")
    for path in (*FINAL_PILOT_ITEMS.values(), *FINAL_BIGPILOT_ITEMS.values(), REPO / "items/items_arm_general.jsonl",
                 REPO / "items/items_contamination_cc2026.jsonl", other):
        assert FB.older_pilot_of(path) is None and FB.older_pilot_note(path) == ""
        assert FB.run_refusal("claude-sonnet-5-5-cc", path) is None


def test_the_note_a_named_older_pilot_records():
    note = FB.older_pilot_note(OG)
    assert note.startswith(f"{OG} is the original balanced pilot, an older pilot, run because ALLOW_PILOTS=og")


# ── every entry point asks before anything is read ──────────────────────────────────────────────────────────────────

class _Read(Exception):
    """Raised by a patched reader: the run got past every refusal to its first read."""


def _run(items_path: Path, tmp_path: Path, *, model: str = "claude-sonnet-5-5-cc", condition: str = "A") -> int:
    return R.run(items_path=Path(items_path), condition=condition, sub_condition="effort_high", limit=None,
                 pilot=False, cache_dir=tmp_path / "cache_run9_refusal", results_dir=tmp_path / "results",
                 daily_budget=None, skip_quota_check=True, model=model)


@pytest.fixture
def no_read(monkeypatch):
    def read(*_a, **_k):
        raise _Read
    monkeypatch.setattr(R, "read_items", read)


@pytest.mark.parametrize("path", OLDER, ids=["og", "mirror-scientific", "mirror-general"])
def test_src_run_refuses_an_older_pilot_before_reading_it_and_runs_it_when_named(path, tmp_path, no_read, capsys,
                                                                                  monkeypatch):
    assert _run(path, tmp_path) == 1
    out = capsys.readouterr().out
    assert "ABORT: " in out and "pilot are run now" in out and "only when it is asked for by name" in out
    monkeypatch.setenv(FB.ALLOW_PILOTS_ENV, FB.older_pilot_of(path))
    with pytest.raises(_Read):
        _run(path, tmp_path)
    assert f"note: {path} is " in capsys.readouterr().out


@pytest.mark.parametrize("model", CLI_MODELS)
def test_src_run_takes_a_cli_model_on_the_full_benchmark_to_reading_it(model, tmp_path, no_read):
    for path in FINAL_BENCHMARK_ITEMS.values():
        with pytest.raises(_Read):
            _run(path, tmp_path, model=model, condition=FB.PLAIN_CONDITION)


def test_brief_generation_refuses_an_older_pilot_but_not_the_full_benchmark(capsys):
    assert gb.generate(items_path=OG, model="claude-sonnet-5-5-cc", sub_condition="effort_high") == 1
    assert "the big pilot" in capsys.readouterr().out
    assert FB.run_refusal("claude-sonnet-5-5-cc", FINAL_BENCHMARK_ITEMS["general"]) is None


def test_graph_generation_refuses_an_older_pilot(tmp_path, capsys):
    assert gg.generate(items_path=OG, model="claude-sonnet-5-5-cc", sub_condition="effort_high") == 1
    assert "asked for by name" in capsys.readouterr().out
    assert ggc.generate_chunked(items_path=MIRROR[0], model="claude-sonnet-5-5-cc", sub_condition="effort_high",
                                out=tmp_path / "graphs_never.jsonl") == 1
    assert "asked for by name" in capsys.readouterr().out
    assert ggs.main(["--items", str(OG), "--item-ids-from", "never.jsonl", "--merged", "never.json",
                     "--out", str(tmp_path / "graphs_never_mergedchunks.jsonl"),
                     "--model", "claude-sonnet-5-5-cc", "--sub", "effort_high"]) == 1
    assert "asked for by name" in capsys.readouterr().out


def test_the_summary_graph_runner_refuses_an_older_pilot():
    with pytest.raises(SystemExit, match="asked for by name"):
        SG.main(["--items", str(OG), "--tag", "run9", "--cache-dir", "cache_run9_refusal_never_used",
                 "--model", "gpt-6-luna", "--gen-sub", "effort_medium", "--judge-sub", "effort_high",
                 "--allow-paid", "--max-usd", "1"])


# ── the full-benchmark scripts that run the Claude Code CLI only ────────────────────────────────────────────────────

BASH = shutil.which("bash")


@pytest.mark.parametrize("script", ["scripts/run_final_four_sonnet55_grid_run1.sh", "scripts/run_final_four_briefs.sh",
                                    "scripts/run_final_four_opus55_then_sonnet55_run1.sh"],
                         ids=["queue", "briefs", "opus-then-sonnet"])
def test_the_cli_only_full_benchmark_scripts_ask_the_refusal_and_are_let_through(script):
    """Each asks src/final_benchmark.refused_run before anything is read or written; for the Claude Code CLI models it
    now says nothing, so they run on the full benchmark like every other driver. Checked without executing them: the
    queue and the chain have no dry run, so running them here could start real work."""
    text = (REPO / script).read_text(encoding="utf-8")
    assert "from src.final_benchmark import refused_run" in text and "'final'" in text
    if BASH is not None:
        assert subprocess.run([BASH, "-n", script], cwd=REPO).returncode == 0
    assert all(FB.refused_run(model, "final", run) is None for model in CLI_MODELS for run in ("1", "9"))
