"""The drivers of the two direct API routes, without a single API call.

``scripts/run_final_benchmark.sh`` on ``claude-*-api`` / ``gpt-*`` (an Anthropic or OpenAI API key, billed per call,
capped in dollars), ``scripts/run_final_four_api_grid.sh`` (the seven configurations of the final grid for one model)
and ``scripts/run_final_four_api_briefs.sh`` (the briefs configuration's own driver).

Two kinds of test:

* **DRY_RUN** — the drivers print their names and commands and run nothing; this is how the repo's other driver
  tests work (``tests/test_final_benchmark.py``). They also pin the Claude subscription and MiMo output of the final
  driver, which the API work must leave byte for byte as it was.
* **The real flow, in a sandbox** — a temporary "repo root" holding copies of the drivers, a fake ``PY`` that runs the
  real interpreter for the one-liners and ``src.api_limits`` but plays back a plan for the run modules (``src.run``,
  ``src.generate_briefs``, ``src.summary_graph.run`` ...), and a fake ``claude``. Nothing leaves the machine: it checks
  what the drivers do with the spend (``--spent-usd`` handed from one half to the next, a spent cap as a clean stop),
  with a tag that belongs to another model, and with a leg that was killed before it wrote its manifest.

Each driver run costs seconds on Windows (a few hundred forks), so a test starts the driver as few times as it can:
state an earlier leg would have left is written by hand (``Box.seed_leg``) instead of produced by a first run.
"""

from __future__ import annotations

import json
import os
import re
import shutil
import subprocess
import sys
import time
from pathlib import Path
from typing import Any

import pytest

REPO = Path(__file__).resolve().parents[1]
BASH = shutil.which("bash")
pytestmark = pytest.mark.skipif(BASH is None, reason="no bash on this machine")

#: model -> (the MODEL_SLUG its names carry, the route the driver reports)
API_MODELS = {
    "claude-sonnet-5-5-api": ("sonnet55api", "anthropic"),
    "claude-opus-5-5-api": ("opus55api", "anthropic"),
    "gpt-6-luna": ("luna", "openai"),
}
SONNET, OPUS, LUNA = "claude-sonnet-5-5-api", "claude-opus-5-5-api", "gpt-6-luna"
#: every variable the drivers read: cleared from the caller's environment so a test sees only what it sets
KNOBS = ("COND", "LABEL", "SUMMARY_GRAPH", "JUDGES", "PILOT", "ORIGINAL_PROMPT", "EXTRA", "CAP_USD", "SKIP_ITEMS",
         "WORKERS", "GEN_SUB", "DETECTOR", "DRY_RUN", "RUN", "MODEL", "SUB", "MODEL_SLUG", "ITEM_IDS_FROM_scientific",
         "ITEM_IDS_FROM_general", "STEPS", "GEN_WORKERS", "SEAT_EXPECTED", "TEXT_FROM",
         "BIGPILOT", "SEED_STORE", "GATE_POLL_S", "GATE_MAX_POLLS", "STEP_POLL_S", "NO_0700_STOP", "OPEN_GATES",
         "FAKE_HELP_TEXT_FROM", "FAKE_PATH_STYLE")
PY = str(Path(sys.executable))


def _env(**extra: str) -> dict[str, str]:
    env = {k: v for k, v in os.environ.items() if k not in KNOBS}
    env["PY"] = PY
    env.update(extra)
    return env


def _bash(script: str | Path, env: dict[str, str], *, cwd: Path = REPO, timeout: int = 600,
          ) -> subprocess.CompletedProcess[str]:
    assert BASH is not None
    return subprocess.run([BASH, str(script)], cwd=cwd, env=env, capture_output=True, text=True, encoding="utf-8",
                          errors="replace", timeout=timeout)


def _dry(script: str = "scripts/run_final_benchmark.sh", **env: str) -> subprocess.CompletedProcess[str]:
    return _bash(script, _env(DRY_RUN="1", **env))


#: The API-route tests use run 9, a run number the real runs never use. A dry run reads this repository's own logs,
#: manifests and caches, so on the machine that makes the real runs (run 1, and runs 2 and 3 of the pilot) the
#: same names would show that run's spend and report state instead of a fresh run's.
#: The API-route helpers
#: run the big pilot by default (the set the paper reports). PILOT="1" asks for the final-benchmark pilot instead, and
#: BIGPILOT="" for the full benchmark, which only the refusal tests do.
def _set(extra: dict[str, str]) -> dict[str, str]:
    return {} if extra.get("PILOT") or "BIGPILOT" in extra else {"BIGPILOT": "1"}


def _api(model: str = SONNET, **extra: str) -> dict[str, str]:
    slug, _ = API_MODELS[model]
    return {"RUN": "9", "MODEL": model, "MODEL_SLUG": slug, "SUB": "effort_high", "CAP_USD": "25", **_set(extra),
            **extra}


def _command(out: str, half: str) -> str:
    """The command line printed for one half of a dry run."""
    return next(line.strip() for line in out.splitlines() if line.strip().startswith(f"{half}: "))


def _tag(model: str = SONNET, label: str = "effort_high_lenient2", bench: str = "final_bigpilot") -> str:
    return f"{bench}_{API_MODELS[model][0]}_{label}_run9"


def _cache_of(tag: str) -> str:
    """The cache directory name the final driver gives a tag: ``cache_run<N>_`` + the tag without its ``_run<N>``."""
    base, run = tag.rsplit("_run", 1)
    return f"cache_run{run}_{base}"


# ═══ DRY_RUN: the final driver on the API routes ═════════════════════════════════════════════════════════════════

@pytest.mark.parametrize("model", sorted(API_MODELS))
def test_each_api_model_dry_runs_with_the_cap_and_fifty_workers(model):
    slug, route = API_MODELS[model]
    # every API model runs on the big pilot (and on the full benchmark: see the tests below)
    bench, items, tier = "final_bigpilot", "items_final_bigpilot", "full_final_bigpilot_runs"
    out = _dry(**_api(model, CAP_USD="12.5"))
    assert out.returncode == 0, out.stderr + out.stdout
    head = out.stdout.splitlines()[0]
    assert head.startswith(f"tag {bench}_{slug}_effort_high_lenient2_run9 · ")
    assert f"route {route} · paid 1 · workers 50 · " in head and "cap $12.5 (spent so far $0.000000)" in head
    assert f"caches/cache_run9_{bench}_{slug}_effort_high_lenient2 " in head
    assert f"results/{tier}/raw_llm/tables_effort_high_lenient2_{bench}_{slug}_run9" in head
    for half in ("scientific", "general"):
        cmd = _command(out.stdout, half)
        assert f"-m src.run --model {model} --condition AN --sub effort_high " in cmd
        assert f"--items items/{items}_{half}.jsonl --workers 50 " in cmd
        assert cmd.endswith("--pilot --allow-paid --max-usd 12.5 --spent-usd 0.000000")
        assert "--daily-budget" not in cmd and "--reasoning-dir" not in cmd and "--original-prompt" not in cmd


def test_the_names_follow_the_slug_the_run_the_pilot_and_the_workers():
    out = _dry(**_api(LUNA, RUN="3", PILOT="1", WORKERS="3"))
    assert out.returncode == 0, out.stdout
    assert out.stdout.splitlines()[0].startswith("tag final_pilot_luna_effort_high_lenient2_run3 · ")
    assert "results/full_final_pilot_runs/raw_llm/tables_effort_high_lenient2_final_pilot_luna_run3" in out.stdout
    assert "caches/cache_run3_final_pilot_luna_effort_high_lenient2 " in out.stdout
    assert out.stdout.count("--items items/items_final_pilot_") == 2 and "bandmatched_four" not in out.stdout
    assert out.stdout.count("--workers 3 ") == 2 and "workers 3 ·" in out.stdout


@pytest.mark.parametrize("cap", ["", "abc", "0", "-5", "1e3", "5 6"])
def test_a_missing_or_bad_cap_is_refused_even_in_a_dry_run(cap):
    out = _dry(**_api(CAP_USD=cap))
    assert out.returncode == 2 and "Not starting" in out.stdout and "CAP_USD" in out.stdout
    assert "src.run" not in out.stdout


def test_a_cap_of_cents_or_with_a_bare_decimal_point_is_a_cap():
    for cap in (".75", "100."):
        out = _dry(**_api(CAP_USD=cap))
        assert out.returncode == 0, (cap, out.stdout)
        assert f"--max-usd {cap} " in out.stdout


def test_every_configuration_has_its_api_command_on_the_anthropic_route():
    base = _api(SONNET, SUB="effort_xhigh")
    # rationale / critic / briefs judge: the lenient conditions, filed beside their originals
    for cond, label, folder in (("ARN", "effort_xhigh_rationale", "llm_with_rationale"),
                                ("ACN", "effort_xhigh_critic", "llm_with_critic"),
                                ("BRN", "effort_xhigh_briefs", "llm_with_briefs")):
        out = _dry(**base, COND=cond, LABEL=label)
        assert out.returncode == 0, (cond, out.stdout)
        assert out.stdout.count(f"--condition {cond} ") == 2 and out.stdout.count("--allow-paid --max-usd 25 ") == 2
        assert (f"results/full_final_bigpilot_runs/{folder}/tables_{label}_lenient2_final_bigpilot_sonnet55api_run9"
                in out.stdout)
    # the wrapper keeps RefChecker's own prompts: never renamed, flags passed through EXTRA, the cap still attached
    out = _dry(**_api(SONNET), COND="RC", LABEL="refchecker_joint5ctx_effort_high",
               EXTRA="--pilot --detector refchecker --claim-format triplet --joint --claim-context")
    assert out.returncode == 0 and "_lenient2" not in out.stdout and "route anthropic" in out.stdout
    cmd = _command(out.stdout, "scientific")
    assert "--condition RC " in cmd and "--detector refchecker --claim-format triplet --joint --claim-context" in cmd
    assert cmd.endswith("--allow-paid --max-usd 25 --spent-usd 0.000000")


def test_the_openai_and_opus_routes_take_the_same_configurations():
    out = _dry(**_api(LUNA, SUB="effort_xhigh"), COND="BRN", LABEL="effort_xhigh_briefs",
               EXTRA="--pilot --briefs results/briefs/briefs_final_bigpilot_luna_run9.jsonl")
    assert out.returncode == 0 and "route openai" in out.stdout
    cmd = _command(out.stdout, "general")
    assert "--model gpt-6-luna --condition BRN --sub effort_xhigh " in cmd and "--briefs results/briefs/" in cmd
    assert cmd.endswith("--allow-paid --max-usd 25 --spent-usd 0.000000")
    out = _dry(**_api(OPUS, SUB="effort_xhigh"), COND="ACN", LABEL="effort_xhigh_critic",
               ITEM_IDS_FROM_scientific="a.jsonl", ITEM_IDS_FROM_general="b.jsonl", SKIP_ITEMS="x:1 y:2")
    cmd = _command(out.stdout, "scientific")
    assert "--model claude-opus-5-5-api --condition ACN " in cmd and "--item-ids-from a.jsonl --skip-item x:1 --skip-item y:2" in cmd


@pytest.mark.parametrize("model", [SONNET, LUNA])
def test_the_summary_graph_runs_the_package_runner_on_the_api_routes(model):
    slug, _ = API_MODELS[model]
    # shown on the big pilot
    bench, items = "final_bigpilot", "items_final_bigpilot"
    out = _dry(**_api(model), SUMMARY_GRAPH="1", JUDGES="SGD", GEN_SUB="effort_medium")
    assert out.returncode == 0, out.stdout
    assert f"tag {bench}_{slug}_summary_graph_lenient2_run9 " in out.stdout
    # never the CLI route's runner (`-m src.summary_graph_runners.…`)
    assert "judges SGD only" in out.stdout and "-m src.summary_graph_runners." not in out.stdout
    for half in ("scientific", "general"):
        cmd = _command(out.stdout, half)
        assert "-m src.summary_graph.run " in cmd and f"--items items/{items}_{half}.jsonl " in cmd
        assert f"--tag run9 --cache-dir cache_run9_{bench}_{slug}_summary_graph_lenient2 --model {model} " in cmd
        assert "--gen-sub effort_medium --judge-sub effort_high --workers 50 --judges SGD " in cmd
        assert cmd.endswith("--allow-paid --max-usd 25 --spent-usd 0.000000")
        assert "--original-prompt" not in cmd


def test_the_summary_graph_draws_at_effort_medium_by_default_and_the_original_judges_are_asked_for_by_name():
    out = _dry(**_api(SONNET), SUMMARY_GRAPH="1", ORIGINAL_PROMPT="1")
    assert "--gen-sub effort_medium " in out.stdout and out.stdout.count("--original-prompt") == 2
    assert "tag final_bigpilot_sonnet55api_summary_graph_run9 " in out.stdout


SELF_CONTAINED = "data/final_matched_benchmark/final_matched_benchmark.jsonl"


def test_text_from_is_passed_to_src_run_and_to_every_summary_graph_runner_that_reads_it():
    out = _dry(**_api(SONNET), TEXT_FROM=SELF_CONTAINED)
    assert out.returncode == 0, out.stdout
    for half in ("scientific", "general"):
        assert _command(out.stdout, half).endswith(f"--spent-usd 0.000000 --text-from {SELF_CONTAINED}")
    out = _dry(**_api(LUNA), SUMMARY_GRAPH="1", JUDGES="SGD", TEXT_FROM=SELF_CONTAINED)
    assert out.returncode == 0, out.stdout
    for half in ("scientific", "general"):
        assert _command(out.stdout, half).endswith(f"--spent-usd 0.000000 --text-from {SELF_CONTAINED}")
    # the Claude subscription's summary-graph runner reads it too (shown on the big pilot)
    out = _dry(RUN="1", SUB="effort_high", MODEL="claude-sonnet-5-5-cc", MODEL_SLUG="sonnet55", BIGPILOT="1",
               SUMMARY_GRAPH="1", TEXT_FROM=SELF_CONTAINED)
    assert out.returncode == 0, out.stdout
    for half in ("scientific", "general"):
        assert _command(out.stdout, half).endswith(f"--workers 5 --text-from {SELF_CONTAINED}")
    # MiMo's own summary-graph runner cannot read it: refused, not silently ignored
    out = _dry(RUN="1", SUB="thinking_on", MODEL="mimo-v2-6-pro", MODEL_SLUG="mimo", CAP_USD="2", SUMMARY_GRAPH="1",
               TEXT_FROM=SELF_CONTAINED)
    assert out.returncode == 2 and "cannot read the self-contained file" in out.stdout, out.stdout
    # ... while src.run on those routes takes it as it always could, and unset it adds nothing anywhere
    out = _dry(RUN="1", MODEL="claude-sonnet-5-5-cc", SUB="effort_high", MODEL_SLUG="sonnet55", TEXT_FROM=SELF_CONTAINED,
               BIGPILOT="1")
    assert out.returncode == 0 and out.stdout.count(f"--pilot --text-from {SELF_CONTAINED}") == 2
    assert "--text-from" not in _dry(**_api(SONNET)).stdout


def test_a_text_from_that_is_not_a_file_is_refused_before_anything_starts(box):
    out = box.run("run_final_benchmark.sh", **_api(CAP_USD="10", TEXT_FROM="nowhere/final_matched_benchmark.jsonl"))
    assert out.returncode == 2 and "TEXT_FROM=nowhere/final_matched_benchmark.jsonl is not a file" in out.stdout
    assert not box.calls() and not (box.root / "logs" / f"{_tag()}.model").exists()


def test_a_model_the_registry_does_not_know_on_that_route_is_refused():
    for model in ("gpt-9", "claude-nonsense-api"):
        out = _dry(**_api() | {"MODEL": model, "MODEL_SLUG": "x"})
        assert out.returncode == 2 and "is not registered on the" in out.stdout, (model, out.stdout)
    # the first-party forced-tool Sonnet 5 entry, nemotron and strangers stay out of the final benchmark
    for model in ("claude-sonnet-5", "nemotron", "foo-bar"):
        out = _dry(**_api() | {"MODEL": model, "MODEL_SLUG": "x"})
        assert out.returncode == 2 and "not starting" in out.stdout, model


class _Parsed(Exception):
    """Raised by the spy once the real parser has accepted an argv: nothing after parsing ever runs."""


def _real_parse(monkeypatch, module: str, entry: str, argv: list[str]):
    """The Namespace the real parser of ``python -m <module>`` makes of ``argv`` (an unknown flag is a SystemExit)."""
    import argparse
    import importlib

    mod = importlib.import_module(module)
    real = argparse.ArgumentParser.parse_args
    seen: dict[str, Any] = {}

    def spy(self, args=None, namespace=None):
        seen["ns"] = real(self, args, namespace)
        raise _Parsed

    with monkeypatch.context() as mp:
        mp.setattr(argparse.ArgumentParser, "parse_args", spy)
        if hasattr(mod, "configure_console"):
            mp.setattr(mod, "configure_console", lambda *a, **k: None)
        with pytest.raises(_Parsed):
            getattr(mod, entry)(argv)
    return seen["ns"]


#: module -> its entry point, for the three modules a driver starts with a cap
_ENTRY = {"src.run": "_main", "src.generate_briefs": "_main", "src.summary_graph.run": "main"}


def _module_commands(out: str) -> list[tuple[str, list[str]]]:
    """(module, argv) of every ``-m src.*`` command line a dry run prints."""
    import shlex

    found = []
    for line in out.splitlines():
        if " -m " not in line:
            continue
        words = shlex.split(line.split(": ", 1)[1] if ": " in line.split(" -m ")[0] else line)
        module = words[words.index("-m") + 1]
        if module in _ENTRY:
            found.append((module, words[words.index("-m") + 2:]))
    return found


def test_every_command_the_drivers_print_is_accepted_by_the_real_parsers(monkeypatch, tmp_path):
    """The silent break: a flag a driver passes that a module has renamed or never had. Offline and fast: the real
    argparse of ``src.run``, ``src.generate_briefs`` and ``src.summary_graph.run`` reads each argv; nothing runs."""
    ids = tmp_path / "first_pass.jsonl"
    ids.write_text("", encoding="utf-8")
    store = "results/briefs/briefs_final_bigpilot_sonnet55api_run9.jsonl"
    wrapper = "--pilot --detector refchecker --claim-format triplet --joint --claim-context"
    runs: list[tuple[str, dict[str, str]]] = [
        (SONNET, _api(SONNET)),                                                           # plain
        (SONNET, _api(SONNET, COND="RC", LABEL="refchecker_joint5ctx_effort_high", EXTRA=wrapper)),
        (SONNET, _api(SONNET, SUB="effort_xhigh", COND="ARN", LABEL="effort_xhigh_rationale")),
        (SONNET, _api(SONNET, SUB="effort_xhigh", COND="ACN", LABEL="effort_xhigh_critic", SKIP_ITEMS="a:1 b:2",
                      ITEM_IDS_FROM_scientific=ids.as_posix(), ITEM_IDS_FROM_general=ids.as_posix())),
        (SONNET, _api(SONNET, SUB="effort_xhigh", COND="BRN", LABEL="effort_xhigh_briefs",
                      EXTRA=f"--pilot --briefs {store}")),
        (SONNET, _api(SONNET, SUMMARY_GRAPH="1", JUDGES="SGD")),
        (SONNET, _api(SONNET, SUMMARY_GRAPH="1", ORIGINAL_PROMPT="1")),
        (SONNET, _api(SONNET, TEXT_FROM=SELF_CONTAINED)),
        (OPUS, _api(OPUS)),
        (LUNA, _api(LUNA, BIGPILOT="1")),
        (LUNA, _api(LUNA, SUMMARY_GRAPH="1", JUDGES="SGD", PILOT="1", TEXT_FROM=SELF_CONTAINED)),
    ]
    seen_modules: set[str] = set()
    for model, env in runs:
        out = _dry(**env)
        assert out.returncode == 0, (env, out.stdout)
        commands = _module_commands(out.stdout)
        assert len(commands) == 2, (env, out.stdout)
        for module, argv in commands:
            ns = _real_parse(monkeypatch, module, _ENTRY[module], argv)
            seen_modules.add(module)
            assert ns.max_usd == 25.0 and ns.spent_usd == 0.0 and ns.allow_paid is True, (module, argv)
            assert ns.workers == 50 and ns.model == model, (module, argv)
            if "TEXT_FROM" in env:
                assert str(ns.text_from) == SELF_CONTAINED, (module, argv)
    briefs = _dry("scripts/run_final_four_api_briefs.sh", **_briefs(MODEL=LUNA, MODEL_SLUG="luna", CAP_USD="30",
                                                                     BIGPILOT="1"))
    stages = _module_commands(briefs.stdout)
    assert len(stages) == 4 + 2                                          # four generation stages + the judge's halves
    for module, argv in stages:
        ns = _real_parse(monkeypatch, module, _ENTRY[module], argv)
        seen_modules.add(module)
        assert ns.max_usd in (30.0, 30.000000) and ns.allow_paid is True and ns.workers == 50, (module, argv)
    assert seen_modules == set(_ENTRY)                                   # all three parsers were exercised


# ═══ DRY_RUN: the Claude subscription and MiMo output of the final driver must not move ═══════════════════════════

def _py_in(text: str) -> str:
    return text.replace("{PY}", PY)


def test_the_claude_subscription_dry_run_is_exactly_what_it_was():
    """The Claude Code CLI's output is pinned on the big
    pilot, run 9 (a dry run reads this repository's logs, and the real big-pilot runs are run 1)."""
    out = _dry(RUN="9", BIGPILOT="1", MODEL="claude-sonnet-5-5-cc", SUB="effort_high", MODEL_SLUG="sonnet55")
    assert out.returncode == 0, out.stdout
    assert out.stdout == _py_in(
        "tag final_bigpilot_sonnet55_effort_high_lenient2_run9 · cache caches/cache_run9_final_bigpilot_sonnet55_effort_high_lenient2"
        " · tables results/full_final_bigpilot_runs/raw_llm/tables_effort_high_lenient2_final_bigpilot_sonnet55_run9"
        " · route claude · paid 0 · workers 5 · prompt lenient + list, condAN\n"
        "  scientific: {PY} -u -m src.run --model claude-sonnet-5-5-cc --condition AN --sub effort_high"
        " --items items/items_final_bigpilot_scientific.jsonl --workers 5"
        " --cache-dir cache_run9_final_bigpilot_sonnet55_effort_high_lenient2 --pilot\n"
        "  general: {PY} -u -m src.run --model claude-sonnet-5-5-cc --condition AN --sub effort_high"
        " --items items/items_final_bigpilot_general.jsonl --workers 5"
        " --cache-dir cache_run9_final_bigpilot_sonnet55_effort_high_lenient2 --pilot\n")


def test_the_claude_subscription_summary_graph_dry_run_is_exactly_what_it_was():
    """The Claude Code CLI's output is pinned on the big
    pilot, run 9 (a dry run reads this repository's logs, and the real big-pilot runs are run 1)."""
    out = _dry(RUN="9", BIGPILOT="1", MODEL="claude-sonnet-5-5-cc", SUB="effort_high", MODEL_SLUG="sonnet55",
               GEN_SUB="effort_medium", SUMMARY_GRAPH="1", JUDGES="SGD")
    assert out.returncode == 0, out.stdout
    assert out.stdout == _py_in(
        "tag final_bigpilot_sonnet55_summary_graph_lenient2_run9 · cache caches/cache_run9_final_bigpilot_sonnet55_summary_graph_lenient2"
        " · tables results/full_final_bigpilot_runs/llm_with_summary_graph/tables_summary_graph_lenient2_final_bigpilot_sonnet55_run9"
        " · route claude · paid 0 · workers 5 · prompt summary graph, lenient + list judges, judges SGD only\n"
        "  scientific: {PY} -u -m src.summary_graph_runners.run_summary_graph_claude_mirror"
        " --items items/items_final_bigpilot_scientific.jsonl --tag run9"
        " --cache-dir cache_run9_final_bigpilot_sonnet55_summary_graph_lenient2 --model claude-sonnet-5-5-cc"
        " --gen-sub effort_medium --judge-sub effort_high --workers 5 --judges SGD\n"
        "  general: {PY} -u -m src.summary_graph_runners.run_summary_graph_claude_mirror"
        " --items items/items_final_bigpilot_general.jsonl --tag run9"
        " --cache-dir cache_run9_final_bigpilot_sonnet55_summary_graph_lenient2 --model claude-sonnet-5-5-cc"
        " --gen-sub effort_medium --judge-sub effort_high --workers 5 --judges SGD\n")


def test_the_mimo_dry_run_is_exactly_what_it_was():
    out = _dry(RUN="1", MODEL="mimo-v2-6-pro", SUB="thinking_on", MODEL_SLUG="mimo_v26pro", CAP_USD="2.00")
    assert out.returncode == 0, out.stdout
    tables = "results/full_benchmarks_run/raw_llm/tables_thinking_on_lenient2_final_four_mimo_v26pro_run1"
    cache = "cache_run1_final_four_mimo_v26pro_thinking_on_lenient2"
    assert out.stdout == _py_in(
        f"tag final_four_mimo_v26pro_thinking_on_lenient2_run1 · cache caches/{cache} · tables {tables}"
        " · route openrouter · paid 1 · workers 50 · prompt lenient + list, condAN\n"
        "  scientific: {PY} -u -m src.run --model mimo-v2-6-pro --condition AN --sub thinking_on"
        f" --items items/items_bandmatched_four_scientific.jsonl --workers 50 --cache-dir {cache} --pilot"
        f" --reasoning-dir {tables} --allow-paid\n"
        "  general: {PY} -u -m src.run --model mimo-v2-6-pro --condition AN --sub thinking_on"
        f" --items items/items_bandmatched_four_general.jsonl --workers 50 --cache-dir {cache} --pilot"
        f" --reasoning-dir {tables} --allow-paid\n")
    # MiMo's cap stays the OpenRouter key's business: no cap flag reaches src.run, and a dry run needs none
    assert _dry(RUN="1", MODEL="mimo-v2-6-pro", SUB="thinking_on", MODEL_SLUG="mimo_v26pro").returncode == 0


def test_the_other_refusals_and_the_missing_cap_of_a_subscription_run_are_unchanged():
    base = {"RUN": "1", "SUB": "effort_high", "MODEL_SLUG": "sonnet55", "BIGPILOT": "1"}     # pinned on the big pilot
    assert _dry(**base, MODEL="nemotron").returncode == 2
    out = _dry(**base, MODEL="claude-sonnet-5-5-cc", COND="A")
    assert out.returncode == 2 and "is an ORIGINAL prompt" in out.stdout
    # the Claude subscription runs need no cap, and are not told one
    out = _dry(**base, MODEL="claude-sonnet-5-5-cc", CAP_USD="9")
    assert out.returncode == 0 and "--max-usd" not in out.stdout and "cap $" not in out.stdout


# ═══ The real flow, in a sandbox ══════════════════════════════════════════════════════════════════════════════════

#: What stands in for every run module in the sandbox. It records the call, plays back the next entry of
#: ``plan.json`` for that module (the last entry repeats), and leaves the files a real run leaves: a manifest that
#: names its fresh spend, cache entries that carry their cost, a predictions file, the lines the drivers grep for.
_STUB = r'''
import json, os, sys
from pathlib import Path

FAKE = Path(os.environ["FAKE_DIR"])
module, argv = sys.argv[1], sys.argv[2:]
# (a word, not the separator itself: Git Bash rewrites a variable whose value looks like a path, "/" included, on
# its way to a Windows program)
SEP = {"posix": "/", "windows": "\\"}.get(os.environ.get("FAKE_PATH_STYLE", ""))


def shown(path):   # a path as the real runner prints it (os.sep), or as another system's runner would print it
    return str(path).replace(os.sep, SEP) if SEP else str(path)


def arg(name, default=None):
    return argv[argv.index(name) + 1] if name in argv else default


def state_file():    # where the real runner keeps one half's state: <tag>_<item stem>_<model>_<gen sub>.json
    stem = Path(arg("--items")).stem.replace("items_", "")
    name = "%s_%s_%s_%s.json" % (arg("--tag"), stem, arg("--model").replace("-", "_"), arg("--gen-sub"))
    return (Path("results") / "summary_graph" / "state" / name).resolve()


if module == "src.summary_graph.run" and "--print-state-path" in argv:   # asked by the driver; not a leg
    print(state_file())
    sys.exit(0)

if "--help" in argv:    # a driver asks a module whether it has a flag: not a leg either
    print("usage: %s [--workers N]%s" % (module, " [--text-from PATH]" if os.environ.get("FAKE_HELP_TEXT_FROM") else ""))
    sys.exit(0)

plan_file = FAKE / "plan.json"
plan = json.loads(plan_file.read_text(encoding="utf-8")) if plan_file.exists() else {}
gen = int(plan.pop("__generation__", 0))     # a new plan restarts the counters, never the names of the files
counter = FAKE / ("count_" + module + ".txt")
n = int(counter.read_text()) if counter.exists() else 0
counter.write_text(str(n + 1))
steps = plan.get(module) or [{}]
step = steps[min(n, len(steps) - 1)]
with (FAKE / "calls.jsonl").open("a", encoding="utf-8") as f:
    f.write(json.dumps({"module": module, "argv": argv, "n": n, "cwd": os.getcwd()}) + "\n")

cost = float(step.get("cost", 0.0))
rc = int(step.get("rc", 0))
if step.get("seat"):    # the account the Claude CLI is logged in as changes while this call runs
    (FAKE / "seat.json").write_text(json.dumps({"email": step["seat"], "subscriptionType": "max"}), encoding="utf-8")


#: the start of a macOS AppleDouble file: what a Mac writes as '._<name>' beside a file on a disk without native
#: extended attributes (an exFAT drive, a network share). Not UTF-8, not JSON, and not a cache entry.
APPLEDOUBLE = b"\x00\x05\x16\x07\x00\x02\x00\x00Mac OS X        \x00\x02\xff\xfe\x80\x81"


def write_cache(count):
    root = Path("caches") / arg("--cache-dir")
    for i in range(count):
        d = root / format(i % 7, "02x")
        d.mkdir(parents=True, exist_ok=True)
        name = "k%s%02d%02d_%d.json" % (module.replace(".", "_"), gen, n, i)
        (d / name).write_text(json.dumps({"cost_usd": cost / max(count, 1), "response": {}}), encoding="utf-8")
        if step.get("appledouble"):
            (d / ("._" + name)).write_bytes(APPLEDOUBLE)


def cap_message():
    print("STOPPED EARLY: DailyQuotaExhausted: x: the run's spend cap is reached - $%s spent of $%s" % (
        arg("--spent-usd", "0"), arg("--max-usd", "?")))


if module in ("src.run", "src.generate_briefs"):
    run_id = "20261015T%02d%02d00Z_cond%s_%s" % (gen, n, arg("--condition", "briefs"), arg("--sub", "x"))
    Path("manifest").mkdir(exist_ok=True)
    manifest = {"run_id": run_id}
    if step.get("usage", True):
        manifest["api_usage"] = {"fresh": {"cost_usd": cost}}
    manifest_path = Path("manifest") / (run_id + ".json")   # printed as the real runner prints it: with os.sep
    manifest_path.write_text(json.dumps(manifest), encoding="utf-8")
    print("manifest written BEFORE the first call: " + shown(manifest_path))
    if module == "src.generate_briefs":
        count = int(step.get("briefs", 2))
        store = Path(arg("--out"))
        store.parent.mkdir(parents=True, exist_ok=True)
        with store.open("a", encoding="utf-8") as f:
            for i in range(count):
                f.write(json.dumps({"kind": arg("--kind"), "source_sha256": "%s-%d-%d-%d" % (arg("--kind"), gen, n, i),
                                    "prompt_sha256": "p"}) + "\n")
        write_cache(count)
        # "seeded" briefs of this stage's kind copied from --seed-store, as the real generator does: only an
        # address the store does not hold yet, and no call, so no cache entry. "uncached": briefs in the store that
        # no call of this run made and no seed gave (what a shared or cleared cache would leave).
        address = lambda r: (r["kind"], r["source_sha256"], r["prompt_sha256"])
        held = {address(json.loads(line)) for line in store.read_text(encoding="utf-8").splitlines() if line.strip()}
        seeded = []
        if arg("--seed-store") and step.get("seeded"):
            seed_rows = [json.loads(line) for line in Path(arg("--seed-store")).read_text(encoding="utf-8").splitlines()
                         if line.strip()]
            seeded = [r for r in seed_rows if r["kind"] == arg("--kind") and address(r) not in held][:int(step["seeded"])]
        with store.open("a", encoding="utf-8") as f:
            for row in seeded:
                f.write(json.dumps(row) + "\n")
            for i in range(int(step.get("uncached", 0))):
                f.write(json.dumps({"kind": arg("--kind"), "source_sha256": "uncached-%d-%d-%d" % (gen, n, i),
                                    "prompt_sha256": "p"}) + "\n")
    else:
        write_cache(int(step.get("entries", 2)))
    if step.get("cap"):
        cap_message()
        sys.exit(1)
    if step.get("account_cap"):   # the ACCOUNT's limit (src/client_anthropic.py's words), not the run's own cap
        print("STOPPED EARLY at 1/2 items — x: the organisation's monthly API spend cap is reached (raise it in the Console)")
        sys.exit(1)
    if step.get("fail"):
        print("failure(s); first few: x")
        sys.exit(1)
    if step.get("usage", True):
        print("manifest updated: " + shown(manifest_path))
        if module == "src.run":
            pred = Path("results") / "predictions" / ("predictions_" + run_id + ".jsonl")
            pred.parent.mkdir(parents=True, exist_ok=True)
            pred.write_text("".join(json.dumps(row) + "\n" for row in step.get("rows", [])), encoding="utf-8")
            print("predictions      : " + shown(pred))
            if step.get("supersede"):   # src/supersede.py's block, which src.run prints AFTER its own line
                print("earlier files of this configuration:")
                for older in step["supersede"]:
                    print(f"  moved {older} -> superseded_20261029/ (a leg the newer run replaced)")
    sys.exit(rc)
elif module == "src.summary_graph.run":
    write_cache(int(step.get("entries", 2)))
    # the half's state: fresh dollars over every leg; "state_extra" = billed but not cached (a discarded re-ask)
    path = state_file()
    state = json.loads(path.read_text(encoding="utf-8")) if path.exists() else {"api_usage": {"fresh": {"cost_usd": 0.0}}}
    state["api_usage"]["fresh"]["cost_usd"] += cost + float(step.get("state_extra", 0.0))
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(state), encoding="utf-8")
    if step.get("cap"):
        cap_message()
        sys.exit(1)
    sys.exit(rc)
elif module == "src.final_benchmark":
    print("  the cache holds: 3,965 entries; answered statements (a cached call each): 3,965")
    sys.exit(rc)
else:   # src.report, src.summary_graph.report
    print("tables written")
    sys.exit(rc)
'''

_FAKEPY = """#!/usr/bin/env bash
# the sandbox's python: the real interpreter for one-liners and src.api_limits, the stub for the run modules
# (src.bigpilot_reuse and src.briefs are real too: they make no call. The first reads the big pilot's item files from
# the sandbox and the paused claim-fix run's answers and pin from the repository; the second checks a seed store.)
a=("$@")
if [ "${a[0]:-}" = "-u" ]; then a=("${a[@]:1}"); fi
if [ "${a[0]:-}" = "-m" ]; then
  case "${a[1]}" in
    src.api_limits|src.bigpilot_reuse|src.briefs) exec "$FAKE_REAL_PY" "$@" ;;
    src.run|src.summary_graph.run|src.summary_graph.report|src.generate_briefs|src.final_benchmark|src.report)
      exec "$FAKE_REAL_PY" "$FAKE_DIR/stub.py" "${a[@]:1}" ;;
    *) echo "fakepy: unexpected module ${a[1]}" >&2; exit 97 ;;
  esac
fi
exec "$FAKE_REAL_PY" "$@"
"""

_FAKE_CLAUDE = """#!/usr/bin/env bash
# `claude auth status --json`, for the Claude subscription route's seat guard
cat "$FAKE_DIR/seat.json"
"""

_DRIVERS = ("run_final_benchmark.sh", "run_final_four_api_briefs.sh", "run_final_four_api_grid.sh", "is_window_stop.py",
            # the big pilot's own drivers (the claim-fix continuation, and the Claude Code CLI's briefs and queue)
            "run_final_bigpilot_continue_claimfix.sh", "run_final_bigpilot_briefs.sh",
            "run_final_bigpilot_sonnet55_grid_run1.sh",
            # the full benchmark's claim-fix continuation, for its spend on resume
            "run_final_four_api_continue_claimfix.sh")


class Box:
    """A temporary repo root: copies of the drivers, a fake interpreter and a fake ``claude``, a plan to play back."""

    def __init__(self, root: Path, *, drivers: dict[str, Path] | None = None) -> None:
        self.root = root
        self.fake = root / "fake"
        #: None: paths in the fake output and the seeded logs use this system's separator, as the real runner's do.
        #: "/" or "\\": they use that one, to play the other system (a Mac run read here, or a Windows log on a Mac)
        self.sep: str | None = None
        self._generation = 0
        self._seeded = 0
        (root / "scripts").mkdir(parents=True)
        self.fake.mkdir()
        for name in _DRIVERS:
            source = (drivers or {}).get(name, REPO / "scripts" / name)
            if source.is_file():
                shutil.copyfile(source, root / "scripts" / name)
        (self.fake / "stub.py").write_text(_STUB, encoding="utf-8")
        (root / "fakepy").write_text(_FAKEPY, encoding="utf-8", newline="\n")
        (root / "fakebin").mkdir()
        (root / "fakebin" / "claude").write_text(_FAKE_CLAUDE, encoding="utf-8", newline="\n")
        # the drivers run these two directly ("$PY" ..., claude ...). On macOS and Linux a file needs the execute
        # bit for that ("Permission denied" without it); Git Bash runs any file that starts with "#!", so the
        # missing bit never showed on Windows.
        for fake in (root / "fakepy", root / "fakebin" / "claude"):
            fake.chmod(0o755)
        self.seat("owner@example.org")

    def seat(self, email: str) -> None:
        (self.fake / "seat.json").write_text(json.dumps({"email": email, "subscriptionType": "max"}), encoding="utf-8")

    def plan(self, **modules: list[dict[str, Any]]) -> None:
        """``plan(**{"src.run": [{"cost": 1.5}, {"cap": True}]})``; a module not named gets one all-defaults entry."""
        self._generation += 1
        (self.fake / "plan.json").write_text(json.dumps({**modules, "__generation__": self._generation}),
                                             encoding="utf-8")
        for counter in self.fake.glob("count_*.txt"):
            counter.unlink()

    def env(self, **extra: str) -> dict[str, str]:
        env = _env(PY=(self.root / "fakepy").as_posix(), FAKE_DIR=str(self.fake), FAKE_REAL_PY=PY,
                   PYTHONPATH=str(REPO), PATH=f"{(self.root / 'fakebin').as_posix()}{os.pathsep}{os.environ['PATH']}")
        if self.sep:
            env["FAKE_PATH_STYLE"] = "posix" if self.sep == "/" else "windows"
        env.update(extra)
        return env

    def shown(self, path: Path) -> str:
        """A relative path as a leg log names it: with this system's separator, or with ``sep``."""
        return str(path).replace(os.sep, self.sep) if self.sep else str(path)

    def run(self, script: str, **env: str) -> subprocess.CompletedProcess[str]:
        return _bash(self.root / "scripts" / script, self.env(**env), cwd=self.root)

    def seed_leg(self, tag: str, half: str, *, model: str | None = SONNET, cost: float | None = None,
                 cached_usd: float = 0.0, entries: int = 2, done: bool = False) -> None:
        """Leave what an earlier leg of a run leaves, so a test need not run the driver to get it.

        Its leg log (naming its manifest), the manifest (``cost`` is its ``api_usage``; None = a leg killed before
        it wrote one), ``entries`` cache entries together costing ``cached_usd``, and the run's own markers
        (``started``, ``model``, and ``<half>.done`` when ``done``).
        """
        logs = self.root / "logs"
        logs.mkdir(exist_ok=True)
        (self.root / "manifest").mkdir(exist_ok=True)
        self._seeded += 1
        run_id = f"20261014T{self._seeded:02d}0000Z_condAN_effort_high"
        manifest: dict[str, Any] = {"run_id": run_id}
        if cost is not None:
            manifest["api_usage"] = {"fresh": {"cost_usd": cost}}
        (self.root / "manifest" / f"{run_id}.json").write_text(json.dumps(manifest), encoding="utf-8")
        # (paths with os.sep, as the real runner prints them: backslashes on Windows, slashes on macOS and Linux)
        leg = f"manifest written BEFORE the first call: {self.shown(Path('manifest') / (run_id + '.json'))}\n"
        if done:     # a finished leg also names its predictions file, which the report reads off the newest leg log
            (self.root / "results" / "predictions").mkdir(parents=True, exist_ok=True)
            (self.root / "results" / "predictions" / f"predictions_{run_id}.jsonl").write_text("", encoding="utf-8")
            leg += f"predictions      : {self.shown(Path('results') / 'predictions' / ('predictions_' + run_id + '.jsonl'))}\n"
        (logs / f"{tag}.{half}.leg_2026101{self._seeded}T000000Z.log").write_text(leg, encoding="utf-8")
        cache = self.root / "caches" / _cache_of(tag)
        for i in range(entries if cached_usd else 0):
            (cache / f"{i:02x}").mkdir(parents=True, exist_ok=True)
            (cache / f"{i:02x}" / f"seed{self._seeded}_{i}.json").write_text(
                json.dumps({"cost_usd": cached_usd / entries}), encoding="utf-8")
        (logs / f"{tag}.started").write_text("2026-10-14T04:07:09Z\n", encoding="utf-8")
        if model:
            (logs / f"{tag}.model").write_text(model + "\n", encoding="utf-8")
        if done:
            (logs / f"{tag}.{half}.done").write_text("2026-10-14T05:00:00Z\n", encoding="utf-8")

    def seed_generation(self, briefgen: str, *, cost: float, briefs: int = 8, stages_done: int = 4) -> None:
        """A briefs run whose first ``stages_done`` generation stages are finished: their briefs in the store and
        in the generation cache one to one, ``cost`` dollars billed, the markers a driver leaves."""
        logs = self.root / "logs"
        self.seed_leg(briefgen, "evidence_scientific", cost=cost, cached_usd=cost, entries=briefs)
        store = self.root / "results" / "briefs" / f"briefs_{briefgen.replace('_briefgen', '')}.jsonl"
        store.parent.mkdir(parents=True, exist_ok=True)
        store.write_text("".join(json.dumps({"kind": "claim", "source_sha256": f"s{i}", "prompt_sha256": "p"}) + "\n"
                                 for i in range(briefs)), encoding="utf-8")
        # (the generation cache is named cache_run<N>_<tag without _run<N>>: the one seed_leg just filled)
        for stage in ("evidence_scientific", "claim_scientific", "evidence_general", "claim_general")[:stages_done]:
            (logs / f"{briefgen}.{stage}.done").write_text("2026-10-14T05:00:00Z\n", encoding="utf-8")

    def bigpilot(self, *, paused_run: bool = True, data_file: bool = True) -> None:
        """What the big pilot's drivers read from the repository: its two frozen item files and their sha256
        (``src.final_benchmark`` reads them from the working directory, the sandbox, and checks the digests), the
        paused claim-fix run's two answer files (the continuation refuses to start without them; only the stubbed
        check and report would read them), and a stand-in for the self-contained file (the continuation's default
        TEXT_FROM on the API route, which it checks is a file; only ``src.run``, a stub here, would read it)."""
        (self.root / "items").mkdir(exist_ok=True)
        for half in ("scientific", "general"):
            for suffix in (".jsonl", ".sha256"):
                name = f"items_final_bigpilot_{half}{suffix}"
                shutil.copyfile(REPO / "items" / name, self.root / "items" / name)
        if paused_run:
            for path in (CLI_SCI, CLI_GEN):
                (self.root / path).parent.mkdir(parents=True, exist_ok=True)
                shutil.copyfile(REPO / path, self.root / path)
        if data_file:
            (self.root / SELF_CONTAINED).parent.mkdir(parents=True, exist_ok=True)
            (self.root / SELF_CONTAINED).write_text("", encoding="utf-8")

    def seed_store(self, name: str, rows: list[dict[str, Any]]) -> str:
        """A brief store another run wrote, named as the drivers' own examples name one: relative to the repository
        (here the sandbox)."""
        path = self.root / "results" / "briefs" / name
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text("".join(json.dumps(r) + "\n" for r in rows), encoding="utf-8")
        return f"results/briefs/{name}"

    def calls(self, module: str | None = None) -> list[dict[str, Any]]:
        path = self.fake / "calls.jsonl"
        rows = [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines()] if path.exists() else []
        return [r for r in rows if module is None or r["module"] == module]

    @staticmethod
    def flag(call: dict[str, Any], name: str) -> str | None:
        argv = call["argv"]
        return argv[argv.index(name) + 1] if name in argv else None

    def progress(self, tag: str) -> str:
        path = self.root / "logs" / f"{tag}.progress"
        return path.read_text(encoding="utf-8") if path.exists() else ""

    def log(self, name: str) -> Path:
        return self.root / "logs" / name


@pytest.fixture()
def box(tmp_path):
    return Box(tmp_path / "box")


# ── the final driver ───────────────────────────────────────────────────────────────────────────────────────────────

def test_the_spend_of_one_half_is_handed_to_the_next_and_the_run_is_reported(box):
    box.plan(**{"src.run": [{"cost": 1.5}, {"cost": 0.25}]})
    out = box.run("run_final_benchmark.sh", **_api(CAP_USD="10"))
    assert out.returncode == 0, out.stdout + out.stderr
    runs = box.calls("src.run")
    assert len(runs) == 2
    # one cap for the whole run: the general half starts with what the scientific half billed
    assert [box.flag(c, "--spent-usd") for c in runs] == ["0.000000", "1.500000"]
    assert {box.flag(c, "--max-usd") for c in runs} == {"10"}
    assert all("--allow-paid" in c["argv"] and box.flag(c, "--workers") == "50" for c in runs)
    tag = _tag()
    assert box.log(f"{tag}.model").read_text(encoding="utf-8").strip() == SONNET
    assert box.log(f"{tag}.reported").is_file() and box.log(f"{tag}.scientific.done").is_file()
    progress = box.progress(tag)
    assert "spend on this run: $1.750000 of the $10 cap" in progress and "REPORTED" in progress
    assert "seat" not in progress                      # no Claude seat on an API route
    assert len(box.calls("src.report")) == 1 and len(box.calls("src.final_benchmark")) == 1


@pytest.mark.parametrize("sep", ["/", "\\"], ids=["slashes", "backslashes"])
def test_the_logs_paths_are_read_whichever_system_wrote_them(box, sep):
    """The runner prints its manifest and predictions paths with its own system's separator: '/' on macOS and
    Linux, '\\' on Windows, and a copy of the repository can hold leg logs Windows wrote. Either way the spend is
    handed on and both halves' predictions reach the check and the report. On every system one of the two cases
    is the other system's, so a driver that read only its own would fail here."""
    box.sep = sep
    box.plan(**{"src.run": [{"cost": 1.5}, {"cost": 0.25}]})
    out = box.run("run_final_benchmark.sh", **_api(CAP_USD="10"))
    assert out.returncode == 0, out.stdout + out.stderr
    assert [box.flag(c, "--spent-usd") for c in box.calls("src.run")] == ["0.000000", "1.500000"]
    for call in box.calls("src.report") + box.calls("src.final_benchmark"):
        named = [call["argv"][i + 1] for i, a in enumerate(call["argv"]) if a == "--predictions"] or \
                [a for a in call["argv"] if "predictions_" in a]
        assert len(named) == 2 and all((box.root / p).is_file() for p in named), named
    assert "REPORTED" in box.progress(_tag())


def test_a_spent_cap_is_a_clean_stop_and_a_higher_cap_resumes_from_it(box):
    tag = _tag()
    box.plan(**{"src.run": [{"cost": 3.2, "cap": True}]})
    out = box.run("run_final_benchmark.sh", **_api(CAP_USD="3"))
    assert out.returncode == 3, out.stdout + out.stderr
    progress = box.progress(tag)
    assert "SPEND CAP reached" in progress and "$3.200000 of the $3 cap" in progress and "A clean stop" in progress
    assert "Re-invoke this same line with a higher CAP_USD" in progress
    assert not box.log(f"{tag}.scientific.done").exists() and not box.log(f"{tag}.reported").exists()
    assert len(box.calls("src.run")) == 1             # the general half never started
    assert not box.calls("src.report") and not box.calls("src.final_benchmark")   # nothing reported off half a run

    # re-invoked with a higher cap: the first leg's dollars (named in its leg log's manifest) count against it
    out = box.run("run_final_benchmark.sh", **_api(CAP_USD="10", DRY_RUN="1"))
    assert out.returncode == 0, out.stdout + out.stderr
    assert "cap $10 (spent so far $3.200000)" in out.stdout
    assert out.stdout.count("--max-usd 10 --spent-usd 3.200000") == 2


def test_a_cap_that_is_already_spent_starts_nothing(box):
    tag = _tag()
    box.seed_leg(tag, "scientific", cost=8.0, cached_usd=8.0, done=True)
    out = box.run("run_final_benchmark.sh", **_api(CAP_USD="6"))      # 8.0 spent of 6
    assert out.returncode == 3, out.stdout
    assert "SPEND CAP: $8.000000 of the $6 cap is already spent" in box.progress(tag)
    assert "The general half NOT started" in box.progress(tag) and "scientific : already DONE" in box.progress(tag)
    assert not box.calls()                                           # not one run module was started


def test_what_a_killed_leg_cached_still_counts_against_the_cap(box):
    """A leg killed before it wrote its manifest's api_usage billed its cached answers all the same."""
    box.seed_leg(_tag(), "scientific", cost=None, cached_usd=2.0)
    out = box.run("run_final_benchmark.sh", **_api(CAP_USD="10", DRY_RUN="1"))
    assert out.returncode == 0, out.stdout
    assert "cap $10 (spent so far $2.000000)" in out.stdout and out.stdout.count("--spent-usd 2.000000") == 2


def test_the_manifests_win_when_they_record_more_than_the_cache(box):
    """Retried and evicted calls are billed but leave no cache entry: the manifest's ledger counts them."""
    tag = _tag()
    box.seed_leg(tag, "scientific", cost=7.5, cached_usd=5.0)
    box.seed_leg(tag, "general", cost=0.25, cached_usd=0.25)           # two legs: their ledgers add up
    out = box.run("run_final_benchmark.sh", **_api(CAP_USD="50", DRY_RUN="1"))
    assert out.returncode == 0, out.stdout
    assert "cap $50 (spent so far $7.750000)" in out.stdout and out.stdout.count("--spent-usd 7.750000") == 2


def test_an_ordinary_stop_is_not_a_cap_stop(box):
    tag = _tag()
    box.plan(**{"src.run": [{"cost": 0.1, "fail": True}]})
    out = box.run("run_final_benchmark.sh", **_api(CAP_USD="10"))
    assert out.returncode == 1                                         # the run's own exit code, passed on
    progress = box.progress(tag)
    assert "STOPPED after" in progress and "Re-invoke this same line to resume" in progress
    assert "SPEND CAP" not in progress and not box.log(f"{tag}.scientific.done").exists()
    assert len(box.calls("src.run")) == 1


def test_a_tag_that_belongs_to_another_run_is_refused(box):
    tag = _tag()
    logs = box.root / "logs"
    logs.mkdir()
    # a run on the Claude subscription (or MiMo) once used this slug: its markers are there, no .model file
    for marker in ("started", "reported", "scientific.done"):
        (logs / f"{tag}.{marker}").write_text("2026-10-14T04:07:09Z\n", encoding="utf-8")
        out = box.run("run_final_benchmark.sh", **_api(CAP_USD="10", DRY_RUN="1"))     # refused in a dry run too
        assert out.returncode == 2 and f"logs/{tag}.{marker} exists but logs/{tag}.model does not" in out.stdout, marker
        assert "MODEL_SLUG of its own" in out.stdout
        (logs / f"{tag}.{marker}").unlink()
    # the same tag claimed by another model
    (logs / f"{tag}.model").write_text(OPUS + "\n", encoding="utf-8")
    out = box.run("run_final_benchmark.sh", **_api(CAP_USD="10"))
    assert out.returncode == 2 and f"belongs to '{OPUS}', not {SONNET}" in out.stdout
    assert not box.calls() and not (logs / f"{tag}.pid").exists() and not (logs / f"{tag}.started").exists()


def test_the_summary_graph_reports_through_the_package_and_counts_the_cache(box):
    tag = _tag(label="summary_graph_lenient2")
    # the scientific half bills $2.00 into its cache and $2.40 into its state (a discarded re-ask is billed, never cached)
    box.plan(**{"src.summary_graph.run": [{"cost": 2.0, "entries": 4, "state_extra": 0.4}, {"cost": 1.0}]})
    out = box.run("run_final_benchmark.sh", **_api(CAP_USD="20", SUMMARY_GRAPH="1", JUDGES="SGD", GEN_SUB="effort_medium"))
    assert out.returncode == 0, out.stdout + out.stderr
    runs = box.calls("src.summary_graph.run")
    assert len(runs) == 2 and not box.calls("src.run")                    # (the state-path questions are not legs)
    # no manifests here: the spend comes from each half's state file, which holds the discarded re-ask too
    assert [box.flag(c, "--spent-usd") for c in runs] == ["0.000000", "2.400000"]
    assert [box.flag(c, "--judges") for c in runs] == ["SGD", "SGD"]
    report = box.calls("src.summary_graph.report")
    assert len(report) == 1 and box.flag(report[0], "--model") == SONNET
    assert box.flag(report[0], "--benchmark") == "final_bigpilot" and box.flag(report[0], "--judges") == "SGD"
    assert not box.calls("src.report") and "REPORTED (summary graph" in box.progress(tag)
    assert "spend on this run: $3.400000 of the $20 cap" in box.progress(tag)


def test_the_critic_still_needs_its_first_pass_on_an_api_route(box):
    out = box.run("run_final_benchmark.sh", **_api(SUB="effort_xhigh", COND="ACN", LABEL="effort_xhigh_critic"))
    assert out.returncode == 1 and "needs ITEM_IDS_FROM_scientific (its first pass)" in out.stdout
    assert not box.calls("src.run")


def test_the_openai_route_runs_like_the_anthropic_one_and_never_looks_for_a_claude_seat(box):
    """No ``claude`` on the path at all: an API run must neither need it nor mention a seat."""
    box.plan(**{"src.run": [{"cost": 0.4}, {"cost": 0.1}]})
    shutil.rmtree(box.root / "fakebin")
    env = box.env(**_api(LUNA, CAP_USD="5", SUB="effort_xhigh", BIGPILOT="1"))     # on the big pilot
    env["PATH"] = os.pathsep.join(p for p in env["PATH"].split(os.pathsep) if "fakebin" not in p)
    out = _bash(box.root / "scripts" / "run_final_benchmark.sh", env, cwd=box.root)
    assert out.returncode == 0, out.stdout + out.stderr
    assert "seat" not in box.progress(_tag(LUNA, "effort_xhigh_lenient2", "final_bigpilot")).lower()
    runs = box.calls("src.run")
    assert [box.flag(c, "--model") for c in runs] == [LUNA, LUNA]
    assert [box.flag(c, "--spent-usd") for c in runs] == ["0.000000", "0.400000"]


# ── the Claude subscription route in the same sandbox: still no cap, still a seat ────────────────────────────────

def test_the_claude_subscription_flow_keeps_its_seat_guard_and_gets_no_cap(box):
    tag = "final_bigpilot_sonnet55_effort_high_lenient2_run1"
    env = {"RUN": "1", "MODEL": "claude-sonnet-5-5-cc", "SUB": "effort_high", "MODEL_SLUG": "sonnet55",
           "BIGPILOT": "1"}                                  # pinned on the big pilot
    box.plan(**{"src.run": [{"cost": 0.0}]})
    out = box.run("run_final_benchmark.sh", **env)
    assert out.returncode == 0, out.stdout + out.stderr
    runs = box.calls("src.run")
    assert len(runs) == 2 and all("--max-usd" not in c["argv"] and "--allow-paid" not in c["argv"] for c in runs)
    assert box.flag(runs[0], "--workers") == "5"
    progress = box.progress(tag)
    assert "seat at start: owner@example.org max" in progress
    assert not box.log(f"{tag}.model").exists() and "cap" not in progress


def test_the_claude_subscription_flow_still_stops_when_the_seat_changes(box):
    tag = "final_bigpilot_sonnet55_effort_high_lenient2_run1"
    env = {"RUN": "1", "MODEL": "claude-sonnet-5-5-cc", "SUB": "effort_high", "MODEL_SLUG": "sonnet55",
           "BIGPILOT": "1"}                                  # pinned on the big pilot
    box.plan(**{"src.run": [{"seat": "somebody-else@example.org"}]})     # the CLI changes account during the first half
    out = box.run("run_final_benchmark.sh", **env)
    assert out.returncode == 4, out.stdout + out.stderr
    progress = box.progress(tag)
    assert "general : the seat is now 'somebody-else@example.org max', not 'owner@example.org max'" in progress
    assert "NOT resuming" in progress and len(box.calls("src.run")) == 1


# ── the briefs driver ──────────────────────────────────────────────────────────────────────────────────────────────

def _briefs(**extra: str) -> dict[str, str]:
    return {"RUN": "9", "MODEL": SONNET, "MODEL_SLUG": "sonnet55api", "CAP_USD": "10", **_set(extra), **extra}


BRIEFGEN = "final_bigpilot_sonnet55api_briefgen_run9"
JUDGE = "final_bigpilot_sonnet55api_effort_xhigh_briefs_lenient2_run9"


def test_the_briefs_driver_generates_then_judges_under_one_cap(box):
    # evidence:sci $1.00, claim:sci $0.50, evidence:gen $1.50, claim:gen $0.25 -> $3.25; the judge gets the rest
    box.plan(**{"src.generate_briefs": [{"cost": 1.0}, {"cost": 0.5}, {"cost": 1.5}, {"cost": 0.25}],
                "src.run": [{"cost": 1.0}, {"cost": 0.5}]})
    # whatever the caller's shell has exported for the final driver must not reach the judge's run
    out = box.run("run_final_four_api_briefs.sh", **_briefs(SKIP_ITEMS="zz:9", ORIGINAL_PROMPT="1",
                                                            ITEM_IDS_FROM_scientific="/nonexistent/first_pass.jsonl"))
    assert out.returncode == 0, out.stdout + out.stderr
    gen = box.calls("src.generate_briefs")
    assert [(box.flag(c, "--kind"), box.flag(c, "--sub")) for c in gen] == [
        ("evidence", "effort_xhigh"), ("claim", "effort_high"), ("evidence", "effort_xhigh"), ("claim", "effort_high")]
    assert ["scientific", "scientific", "general", "general"] == [
        "scientific" if "bigpilot_scientific" in box.flag(c, "--items") else "general" for c in gen]
    assert [box.flag(c, "--spent-usd") for c in gen] == ["0.000000", "1.000000", "1.500000", "3.000000"]
    assert {box.flag(c, "--max-usd") for c in gen} == {"10"} and all("--allow-paid" in c["argv"] for c in gen)
    assert {box.flag(c, "--workers") for c in gen} == {"50"} and {box.flag(c, "--model") for c in gen} == {SONNET}
    store = "results/briefs/briefs_final_bigpilot_sonnet55api_run9.jsonl"
    assert {box.flag(c, "--out") for c in gen} == {store}
    assert {box.flag(c, "--cache-dir") for c in gen} == {"cache_run9_final_bigpilot_sonnet55api_briefgen"}
    # the judge: condition BRN over that store, with what the generation left of the one cap
    judge = box.calls("src.run")
    assert all("--skip-item" not in c["argv"] and "--item-ids-from" not in c["argv"] and "--original-prompt" not in c["argv"]
               for c in judge)
    assert [box.flag(c, "--condition") for c in judge] == ["BRN", "BRN"]
    assert {box.flag(c, "--briefs") for c in judge} == {store} and {box.flag(c, "--sub") for c in judge} == {"effort_xhigh"}
    assert {box.flag(c, "--max-usd") for c in judge} == {"6.750000"}
    assert [box.flag(c, "--spent-usd") for c in judge] == ["0.000000", "1.000000"]
    progress = box.progress(BRIEFGEN)
    assert "the generation billed $3.250000; the judge gets the rest of the $10 cap: $6.750000" in progress
    assert "RUN 9 DONE: judge cache one to one (3965 = 3965)" in progress
    assert box.log(f"{JUDGE}.reported").is_file() and box.log(f"{BRIEFGEN}.model").read_text(encoding="utf-8").strip() == SONNET
    assert box.log(f"{JUDGE}.model").read_text(encoding="utf-8").strip() == SONNET
    assert (box.root / "logs" / f"{JUDGE}.run_final_benchmark_snapshot.sh").is_file()      # the judge ran a snapshot


def test_a_spent_cap_in_the_generation_is_a_clean_stop_that_keeps_the_briefs(box):
    box.plan(**{"src.generate_briefs": [{"cost": 1.0}, {"cost": 2.5, "cap": True}]})
    out = box.run("run_final_four_api_briefs.sh", **_briefs(CAP_USD="3"))
    assert out.returncode == 3, out.stdout + out.stderr
    progress = box.progress(BRIEFGEN)
    assert "claim:scientific : SPEND CAP reached" in progress and "A clean stop: every finished brief is kept" in progress
    assert box.log(f"{BRIEFGEN}.evidence_scientific.done").is_file()
    assert not box.log(f"{BRIEFGEN}.claim_scientific.done").exists() and not box.calls("src.run")
    assert len(box.calls("src.generate_briefs")) == 2
    # raised to $10 and re-invoked (a dry run shows the arithmetic): the next stage starts from the $3.50 already
    # billed, and the judge's share of the cap is what the generation will leave
    out = box.run("run_final_four_api_briefs.sh", **_briefs(CAP_USD="10", DRY_RUN="1"))
    assert out.returncode == 0, out.stdout + out.stderr
    assert "cap $10 (generation spent so far $3.500000)" in out.stdout
    assert out.stdout.count("--max-usd 10 --spent-usd 3.500000") == 4 and "CAP_USD=6.500000" in out.stdout


def test_the_whole_cap_spent_on_generation_leaves_nothing_for_the_judge(box):
    box.seed_generation(BRIEFGEN, cost=4.0)             # all four stages finished, $4.00 billed, the store one to one
    out = box.run("run_final_four_api_briefs.sh", **_briefs(CAP_USD="4"))
    assert out.returncode == 3, out.stdout + out.stderr
    progress = box.progress(BRIEFGEN)
    assert "briefs written: 8" in progress and "nothing is left for the judge" in progress
    assert not box.calls("src.run") and not box.calls("src.generate_briefs")
    # with a little more cap the judge gets the little that is left
    out = box.run("run_final_four_api_briefs.sh", **_briefs(CAP_USD="4.5", DRY_RUN="1"))
    assert "CAP_USD=0.500000" in out.stdout and "cap $4.5 (generation spent so far $4.000000)" in out.stdout


def test_the_briefs_driver_refuses_a_store_that_something_filled_before(box):
    store = box.root / "results" / "briefs" / "briefs_final_bigpilot_sonnet55api_run9.jsonl"
    store.parent.mkdir(parents=True)
    store.write_text(json.dumps({"kind": "claim", "source_sha256": "s", "prompt_sha256": "p"}) + "\n", encoding="utf-8")
    out = box.run("run_final_four_api_briefs.sh", **_briefs())
    assert out.returncode == 2 and "already holds briefs and this run never started" in box.progress(BRIEFGEN)
    assert not box.calls()


def test_the_briefs_driver_refuses_a_tag_another_run_used_and_what_is_not_an_api_run(box):
    # a tag a Claude subscription briefs run used before (same slug): its markers, no .model file
    logs = box.root / "logs"
    logs.mkdir()
    (logs / f"{BRIEFGEN}.evidence_scientific.done").write_text("x", encoding="utf-8")
    out = box.run("run_final_four_api_briefs.sh", **_briefs(DRY_RUN="1"))
    assert out.returncode == 2 and "but logs/" in out.stdout and "MODEL_SLUG of its own" in out.stdout
    (logs / f"{BRIEFGEN}.evidence_scientific.done").unlink()
    (logs / f"{BRIEFGEN}.model").write_text(OPUS + "\n", encoding="utf-8")
    out = box.run("run_final_four_api_briefs.sh", **_briefs(DRY_RUN="1"))
    assert out.returncode == 2 and f"belongs to '{OPUS}', not {SONNET}" in out.stdout
    # not an API model, no cap, a cap that is not a number
    assert box.run("run_final_four_api_briefs.sh", **_briefs(MODEL="claude-sonnet-5-5-cc")).returncode == 2
    assert box.run("run_final_four_api_briefs.sh", **_briefs(CAP_USD="")).returncode == 2
    assert box.run("run_final_four_api_briefs.sh", **_briefs(CAP_USD="ten")).returncode == 2
    assert not box.calls()


def test_the_briefs_dry_run_shows_the_judge_with_the_cap_that_is_left():
    out = _dry("scripts/run_final_four_api_briefs.sh", **_briefs(MODEL=LUNA, MODEL_SLUG="luna", PILOT="1"))
    assert out.returncode == 0, out.stdout
    lines = out.stdout.splitlines()
    assert lines[0].startswith("tag final_pilot_luna_briefgen_run9 · store results/briefs/briefs_final_pilot_luna_run9.jsonl")
    assert "route openai · cap $10 (generation spent so far $0.000000)" in lines[0]
    stages = [line.strip() for line in lines if line.strip().split(":")[0] in ("evidence", "claim")]
    assert [s.split(":")[0] + ":" + s.split(":")[1].split()[0] for s in stages] == [
        "evidence:scientific", "claim:scientific", "evidence:general", "claim:general"]
    assert all("--allow-paid --max-usd 10 --spent-usd 0.000000" in s and "--workers 50" in s for s in stages)
    assert all("items/items_final_pilot_" in s for s in stages)
    judge = next(line for line in lines if line.strip().startswith("judge: "))
    assert "COND=BRN" in judge and "PILOT=1" in judge and "CAP_USD=10.000000" in judge
    assert "tag final_pilot_luna_effort_xhigh_briefs_lenient2_run9 " in out.stdout


def test_the_briefs_generation_takes_text_from_only_if_it_has_that_flag(box):
    # src.generate_briefs without --text-from: said so, the briefs come from the original datasets, the judge reads the file
    out = box.run("run_final_four_api_briefs.sh", **_briefs(DRY_RUN="1", TEXT_FROM=SELF_CONTAINED))
    assert out.returncode == 0, out.stdout + out.stderr
    assert "note: src.generate_briefs has no --text-from" in out.stdout
    stages = [line for line in out.stdout.splitlines() if "-m src.generate_briefs " in line]
    assert len(stages) == 4 and not any("--text-from" in line for line in stages)
    judge = out.stdout.split("the judge driver's own dry run:")[1]
    assert judge.count(f"--spent-usd 0.000000 --text-from {SELF_CONTAINED}") == 2
    # once it has the flag (the stub answers --help the way an updated module would), the generation gets it too
    out = box.run("run_final_four_api_briefs.sh", **_briefs(DRY_RUN="1", TEXT_FROM=SELF_CONTAINED, FAKE_HELP_TEXT_FROM="1"))
    assert "note:" not in out.stdout
    stages = [line for line in out.stdout.splitlines() if "-m src.generate_briefs " in line]
    assert len(stages) == 4 and all(line.endswith(f"--spent-usd 0.000000 --text-from {SELF_CONTAINED}") for line in stages)
    # and a file that is not there stops it before anything starts
    out = box.run("run_final_four_api_briefs.sh", **_briefs(TEXT_FROM="nowhere.jsonl"))
    assert out.returncode == 2 and "TEXT_FROM=nowhere.jsonl is not a file" in out.stdout and not box.calls()


def test_a_rehearsal_with_fewer_workers_limits_the_generation_and_the_judge_alike():
    out = _dry("scripts/run_final_four_api_briefs.sh", **_briefs(WORKERS="3"))
    assert out.returncode == 0, out.stdout
    assert out.stdout.count("--workers 3 ") == 6 and "--workers 50" not in out.stdout        # 4 stages + 2 judge halves
    out = _dry("scripts/run_final_four_api_briefs.sh", **_briefs(WORKERS="3", GEN_WORKERS="7"))
    assert out.stdout.count("--workers 7 ") == 4 and out.stdout.count("--workers 3 ") == 2


def test_the_interpreter_is_found_without_PY(box):
    """Unset, ``PY`` is the venv's interpreter in whichever layout exists here (Windows or POSIX), else ``python``,
    else ``python3`` (a Mac outside a venv may have only that).

    The big pilot's Claude Code CLI queue is dry-run in the sandbox: it is run 1 by name, and this repository's logs
    hold run-1 Anthropic API runs of all its configurations, which it rightly refuses to start (one route per
    configuration). The sandbox's stand-in interpreter sits where this repository's venv one is."""
    expected = (".venv/Scripts/python.exe" if (REPO / ".venv/Scripts/python.exe").exists()
                else ".venv/bin/python" if (REPO / ".venv/bin/python").exists() else None)
    box.bigpilot()
    if expected:
        stand_in = box.root / expected
        stand_in.parent.mkdir(parents=True)
        shutil.copyfile(box.root / "fakepy", stand_in)
        stand_in.chmod(0o755)
    for script, env, sandbox in (("scripts/run_final_benchmark.sh", _api(LUNA, BIGPILOT="1"), False),
                                 ("scripts/run_final_four_api_briefs.sh", {"RUN": "9", "MODEL": LUNA,
                                                                           "MODEL_SLUG": "luna", "CAP_USD": "5",
                                                                           "BIGPILOT": "1"}, False),
                                 # the big pilot's Claude Code CLI queue (its steps' drivers are handed the
                                 # same PY) and its briefs driver
                                 ("scripts/run_final_bigpilot_sonnet55_grid_run1.sh",
                                  {"SEED_STORE": "", "STEPS": "rationale"}, True),
                                 ("scripts/run_final_bigpilot_briefs.sh", {"RUN": "9"}, False)):
        base = box.env(DRY_RUN="1", **env) if sandbox else _env(DRY_RUN="1", **env)
        clean = {k: v for k, v in base.items() if k != "PY"}
        want = expected
        if want is None:              # no venv here: the first python on the path must be a usable one
            clean["PATH"] = str(Path(sys.executable).parent) + os.pathsep + clean["PATH"]
            want = "python" if shutil.which("python", path=clean["PATH"]) else "python3"
        out = (_bash(box.root / "scripts" / Path(script).name, clean, cwd=box.root) if sandbox
               else _bash(script, clean))
        assert out.returncode == 0, (script, out.stdout, out.stderr)
        assert f"{want} -u -m src." in out.stdout, script


# ── the grid ───────────────────────────────────────────────────────────────────────────────────────────────────────

def _grid(**extra: str) -> dict[str, str]:
    return {"RUN": "9", "MODEL": SONNET, "MODEL_SLUG": "sonnet55api", "CAP_USD": "25", **_set(extra), **extra}


_DRY_ONCE: dict[tuple[str, tuple[tuple[str, str], ...]], subprocess.CompletedProcess[str]] = {}


def _dry_once(script: str, **env: str) -> subprocess.CompletedProcess[str]:
    """``_dry``, run once per session for one script and one set of settings: the grid's dry run asks the final
    driver for every step and takes ~12 s here, and two tests read the same one (the big pilot's compares with it)."""
    key = (script, tuple(sorted(env.items())))
    if key not in _DRY_ONCE:
        _DRY_ONCE[key] = _dry(script, **env)
    return _DRY_ONCE[key]


def test_the_grid_lists_the_seven_configurations_in_order_with_the_names_of_the_driver():
    out = _dry_once("scripts/run_final_four_api_grid.sh", **_grid())
    assert out.returncode == 0, out.stdout
    lines = out.stdout.splitlines()
    assert lines[0].startswith("grid final_bigpilot_sonnet55api_apigrid_run9 · claude-sonnet-5-5-api (anthropic API) · cap $25 "
                               "per configuration run")
    assert lines[0].split("steps: ")[1].split() == ["plain", "wrapper", "wrapper_claimfix", "rationale", "critic",
                                                    "summary_graph", "briefs"]
    steps = [line for line in lines if line.startswith("== ")]
    assert [s.split()[1] for s in steps] == ["plain", "wrapper", "wrapper_claimfix", "rationale", "critic",
                                             "summary_graph", "briefs"]
    expected = {
        "plain": ("final_bigpilot_sonnet55api_effort_high_lenient2_run9", "--condition AN --sub effort_high "),
        "wrapper": ("final_bigpilot_sonnet55api_refchecker_joint5_effort_high_run9", "--condition RC --sub effort_high "),
        "wrapper_claimfix": ("final_bigpilot_sonnet55api_refchecker_joint5ctx_effort_high_run9", "--claim-context"),
        "rationale": ("final_bigpilot_sonnet55api_effort_xhigh_rationale_lenient2_run9",
                      "--condition ARN --sub effort_xhigh "),
        "critic": ("final_bigpilot_sonnet55api_effort_xhigh_critic_lenient2_run9", "--condition ACN --sub effort_xhigh "),
        "summary_graph": ("final_bigpilot_sonnet55api_summary_graph_lenient2_run9",
                          "--gen-sub effort_medium --judge-sub effort_high "),
        "briefs": (JUDGE, "--kind evidence --out results/briefs/briefs_final_bigpilot_sonnet55api_run9.jsonl"),
    }
    for line in steps:
        step, tag = line.split()[1], line.split()[3]
        assert tag == expected[step][0], line
        assert line.endswith("not reported yet")
        section = out.stdout.split(line + "\n")[1].split("\n== ")[0]
        assert expected[step][1] in section, (step, section[:400])
    assert out.stdout.count("--allow-paid --max-usd 25") >= 14                 # every half of every src-run step
    assert "--detector refchecker --claim-format triplet --joint --claim-context" in out.stdout
    assert "--judges SGD" in out.stdout and "--item-ids-from <the rationale run's newest scientific predictions>" in out.stdout


def test_the_grid_runs_the_steps_wanted_in_its_own_order_and_marks_a_reported_one(box):
    tag = _tag(SONNET)
    box.seed_leg(tag, "scientific")                                    # an API run's markers: started, model ...
    (box.root / "logs" / f"{tag}.reported").write_text("2026-10-14T05:00:00Z\n", encoding="utf-8")
    # what the caller's shell has exported for the final driver must not change a step (names, prompts, runner)
    out = box.run("run_final_four_api_grid.sh", **_grid(DRY_RUN="1", STEPS="rationale,plain wrapper_claim_fix",
                                                        SUMMARY_GRAPH="1", ORIGINAL_PROMPT="1", SKIP_ITEMS="zz:9",
                                                        COND="A", LABEL="stray", JUDGES="SGO"))
    assert out.returncode == 0, out.stdout + out.stderr
    steps = [line.split()[1] for line in out.stdout.splitlines() if line.startswith("== ")]
    assert steps == ["plain", "wrapper_claimfix", "rationale"]                 # the grid's order, the alias accepted
    assert f"== plain · {tag} · already reported (2026-10-14T05:00:00Z)" in out.stdout
    assert "--original-prompt" not in out.stdout and "--skip-item" not in out.stdout and "stray" not in out.stdout
    assert "summary_graph" not in out.stdout


def test_the_grid_on_the_pilot_names_the_pilot_everywhere(box):
    out = box.run("run_final_four_api_grid.sh", **_grid(MODEL=LUNA, MODEL_SLUG="luna", DRY_RUN="1", PILOT="1",
                                                        STEPS="plain,briefs"))
    assert out.returncode == 0, out.stdout + out.stderr
    assert out.stdout.splitlines()[0].startswith("grid final_pilot_luna_apigrid_run9 · gpt-6-luna (openai API)")
    assert "== plain · final_pilot_luna_effort_high_lenient2_run9 · not reported yet" in out.stdout
    assert "== briefs · final_pilot_luna_effort_xhigh_briefs_lenient2_run9 · not reported yet" in out.stdout
    assert "--out results/briefs/briefs_final_pilot_luna_run9.jsonl" in out.stdout
    assert "items/items_final_pilot_" in out.stdout and "bandmatched_four" not in out.stdout
    assert "PILOT=1" in out.stdout                                      # the briefs judge is told


@pytest.mark.parametrize("env, message", [
    ({"MODEL": "claude-sonnet-5-5-cc"}, "is not a direct API model"),
    ({"MODEL": "mimo-v2-6-pro"}, "is not a direct API model"),
    ({"MODEL": "gpt-9"}, "is not registered on the openai API route"),
    ({"CAP_USD": ""}, "set CAP_USD"),
    ({"CAP_USD": "free"}, "not a positive dollar amount"),
    ({"STEPS": "plain nonsense"}, "unknown step 'nonsense'"),
    ({"STEPS": " , "}, "STEPS names no step"),
])
def test_the_grid_refuses_what_it_must(env, message):
    out = _dry("scripts/run_final_four_api_grid.sh", **_grid(**env))
    assert out.returncode == 2 and message in out.stdout, out.stdout
    assert "== " not in out.stdout


@pytest.mark.parametrize("sep", [None, "/", "\\"], ids=["this-system", "slashes", "backslashes"])
def test_the_grid_runs_rationale_then_critic_over_its_first_pass(box, sep):
    # (sep: the paths the rationale run's legs print, as one system or the other prints them: both must be found)
    box.sep = sep
    sci = [{"item_id": "s:1", "pred_3class": "supported"}, {"item_id": "s:2", "pred_3class": "parse_failure"}]
    gen = [{"item_id": "g:1", "pred_3class": "not_mentioned"}, {"item_id": "g:2", "pred_3class": "time_limit"}]
    box.plan(**{"src.run": [{"cost": 1.0, "rows": sci}, {"cost": 1.0, "rows": gen}, {"cost": 0.5}, {"cost": 0.5}]})
    out = box.run("run_final_four_api_grid.sh", **_grid(STEPS="critic rationale"))
    assert out.returncode == 0, out.stdout + out.stderr
    runs = box.calls("src.run")
    assert [box.flag(c, "--condition") for c in runs] == ["ARN", "ARN", "ACN", "ACN"]          # rationale first
    critic = runs[2:]
    # the critic's first pass is the rationale run's predictions, per half; what that run left without a verdict is
    # recorded with no call
    assert "predictions_" in box.flag(critic[0], "--item-ids-from") and "predictions_" in box.flag(critic[1], "--item-ids-from")
    assert box.flag(critic[0], "--item-ids-from") != box.flag(critic[1], "--item-ids-from")
    assert all((box.root / box.flag(c, "--item-ids-from")).is_file() for c in critic)
    for c in critic:
        assert c["argv"].count("--skip-item") == 2
        assert {c["argv"][i + 1] for i, a in enumerate(c["argv"]) if a == "--skip-item"} == {"s:2", "g:2"}
        assert box.flag(c, "--model") == SONNET and box.flag(c, "--max-usd") == "25"
    # the second configuration's spend starts from zero: its cap is its own
    assert box.flag(critic[0], "--spent-usd") == "0.000000"
    assert "REPORTED" in box.progress("final_bigpilot_sonnet55api_effort_xhigh_critic_lenient2_run9")
    assert (box.root / "logs" /
            "final_bigpilot_sonnet55api_effort_xhigh_rationale_lenient2_run9.run_final_benchmark_snapshot.sh").is_file()
    assert "grid finished: every step wanted is reported" in out.stdout


def test_the_critic_waits_for_a_reported_rationale_run(box):
    out = box.run("run_final_four_api_grid.sh", **_grid(STEPS="critic"))
    assert out.returncode == 8, out.stdout + out.stderr
    assert "the rationale run (" in out.stdout and "is not reported yet; not started" in out.stdout
    assert not box.calls("src.run")


def test_the_grid_stops_at_the_first_step_that_stops_and_skips_a_reported_one(box):
    box.seed_leg(_tag(), "scientific")
    (box.root / "logs" / f"{_tag()}.reported").write_text("2026-10-14T05:00:00Z\n", encoding="utf-8")
    box.plan(**{"src.run": [{"cost": 0.1, "fail": True}]})
    out = box.run("run_final_four_api_grid.sh", **_grid(STEPS="plain rationale wrapper"))
    assert out.returncode == 1, out.stdout + out.stderr
    assert "plain: already reported" in out.stdout                              # skipped, not run
    assert "wrapper stopped, exit 1" in out.stdout and "The grid stops here" in out.stdout
    assert [box.flag(c, "--condition") for c in box.calls("src.run")] == ["RC"]      # wrapper ran first, nothing after


def test_the_grid_ends_on_a_spent_cap_and_says_how_to_go_on(box):
    box.plan(**{"src.run": [{"cost": 2.0, "cap": True}]})
    out = box.run("run_final_four_api_grid.sh", **_grid(STEPS="plain", CAP_USD="1"))
    assert out.returncode == 3, out.stdout + out.stderr
    assert "plain stopped on its spend cap (exit 3)" in out.stdout and "Raise CAP_USD and re-invoke" in out.stdout
    assert len(box.calls("src.run")) == 1


def test_the_grid_will_not_start_a_second_copy_of_itself(box):
    logs = box.root / "logs"
    logs.mkdir()
    pidfile = logs / "final_bigpilot_sonnet55api_apigrid_run9.pid"
    # a live process whose own `echo $$` is in the pid file, as a running grid leaves it
    live = subprocess.Popen([BASH, "-c", 'echo $$ > "$0"; sleep 120', pidfile.as_posix()])
    try:
        for _ in range(100):
            if pidfile.exists() and pidfile.read_text(encoding="utf-8").strip():
                break
            time.sleep(0.1)
        out = box.run("run_final_four_api_grid.sh", **_grid(STEPS="plain"))
        assert out.returncode == 5, out.stdout + out.stderr
        assert "this grid is already running" in out.stdout and not box.calls()
    finally:
        live.kill()


# ═══ The big pilot: BIGPILOT=1, the paused claim-fix run's continuation, seeded briefs ═══════════════════════════

#: the paused Claude Code CLI run of Sonnet 5.5 + Wrapper (claim fix) and the continuation's pin, as the
#: continuation driver names them; the big pilot's item files
CLI_SCI = "results/predictions/predictions_20261015T040127Z_condRC_effort_high.jsonl"
CLI_GEN = "results/predictions/predictions_20261015T044639Z_condRC_effort_high.jsonl"
PIN = "results/subsets/claimfix_bigpilot_continuation_ids_general.jsonl"
BIG_SCI, BIG_GEN = "items/items_final_bigpilot_scientific.jsonl", "items/items_final_bigpilot_general.jsonl"
CONTINUATION = "run_final_bigpilot_continue_claimfix.sh"
#: names the full benchmark's runs carry, and a big-pilot run must not
FULL_NAMES = ("bandmatched_four", "final_four", "full_benchmarks_run")
BIG_BRIEFGEN = "final_bigpilot_sonnet55api_briefgen_run9"
BIG_JUDGE = "final_bigpilot_sonnet55api_effort_xhigh_briefs_lenient2_run9"
#: what a briefs driver's judge line says on the big pilot, where the full benchmark's says only " bash <snapshot ...>"
JUDGE_TOLD = " BIGPILOT=1 bash <snapshot of scripts/run_final_benchmark.sh>"


#: what a briefs driver's judge line says on the final-benchmark pilot, where the big pilot's says JUDGE_TOLD
PILOT_TOLD = " PILOT=1 bash <snapshot of scripts/run_final_benchmark.sh>"


def _as_pilot(text: str) -> str:
    """A big-pilot dry run with the final-benchmark pilot's names in, its briefs judge told PILOT=1 instead: what a
    dry run is compared with."""
    return (text.replace("full_final_bigpilot_runs", "full_final_pilot_runs")
            .replace("items_final_bigpilot_", "items_final_pilot_").replace("final_bigpilot", "final_pilot")
            .replace(JUDGE_TOLD, PILOT_TOLD))


def _continuation(slug: str = "sonnet55api") -> tuple[str, str]:
    """(tag, cache) of the claim-fix continuation: slug ``sonnet55api`` on the API route, ``sonnet55`` on the CLI."""
    return (f"final_bigpilot_{slug}_refchecker_joint5ctx_effort_high_run1_continuation",
            f"cache_run1_final_bigpilot_{slug}_refchecker_joint5ctx_effort_high_continuation")


def _continuation_tables(route: str) -> str:
    """Where the continuation reports the CLI run's answers (cut) and its own (whole): route ``cli`` or ``api``."""
    return ("results/full_final_bigpilot_runs/llm_with_wrapper/"
            f"tables_refchecker_joint5ctx_effort_high_final_bigpilot_sonnet55_run1_cut_then_{route}")


def _pinned() -> int:
    """How many big-pilot general statements the paused claim-fix run left: the lines of the continuation's pin."""
    return sum(1 for line in (REPO / PIN).read_text(encoding="utf-8").splitlines() if line.strip())


def _seed_rows(model: str, *, evidence_sub: str = "effort_xhigh", claim_sub: str = "effort_high",
               prompt: str | None = None, n: int = 2, tag: str = "seed") -> list[dict[str, Any]]:
    """``n`` evidence briefs and ``n`` claim notes as a brief store holds them, written by ``model`` at those efforts
    with today's generation prompts (or ``prompt``). Made-up digests and text: nothing of any benchmark."""
    from src.briefs import load_brief_prompts

    rows: list[dict[str, Any]] = []
    for kind, sub in (("evidence", evidence_sub), ("claim", claim_sub)):
        sha = prompt or load_brief_prompts(kind).prompt_sha256
        rows += [{"kind": kind, "source_sha256": f"{tag}-{kind}-{i}", "prompt_sha256": sha, "brief": "a brief",
                  "model_key": model, "sub_condition": sub} for i in range(n)]
    return rows


def _stars(out: str) -> dict[str, str]:
    """step -> the "⭐" line a grid's dry run prints right below that step's "== " line."""
    lines = out.splitlines()
    stars: dict[str, str] = {}
    for i, line in enumerate(lines):
        if line.startswith("   ⭐ "):
            assert lines[i - 1].startswith("== "), (lines[i - 1], line)
            stars[lines[i - 1].split()[1]] = line[len("   ⭐ "):]
    return stars


def _section(out: str, step: str) -> str:
    """One step's part of a grid's dry run: from its "== " line to the next step's."""
    return out.split(f"\n== {step} · ", 1)[1].split("\n== ", 1)[0]


def test_the_continuation_pin_holds_exactly_the_big_pilot_statements_the_paused_run_left():
    """The continuation asks the pinned statements only, and reports them with the paused CLI run's answers cut to the
    big pilot: together, every big-pilot statement once. The CLI run answered every scientific one, so the pin is the
    general statements it left, in the big pilot's order. The driver and src.bigpilot_reuse name the same run."""
    from src.bigpilot_reuse import CLAIMFIX, CLAIMFIX_PIN

    assert [f"results/predictions/predictions_{r}.jsonl" for r in CLAIMFIX["run_ids"]] == [CLI_SCI, CLI_GEN]
    assert CLAIMFIX_PIN.as_posix() == PIN
    driver = (REPO / "scripts" / CONTINUATION).read_text(encoding="utf-8")
    assert f"CLI_SCI={CLI_SCI}\n" in driver and f"CLI_GEN={CLI_GEN}\n" in driver and f"PIN={PIN}\n" in driver

    def ids(path: str) -> list[str]:
        return [json.loads(line)["item_id"] for line in (REPO / path).read_text(encoding="utf-8").splitlines()
                if line.strip()]

    pinned, answered_gen = ids(PIN), set(ids(CLI_GEN))
    assert set(ids(BIG_SCI)) <= set(ids(CLI_SCI))
    assert pinned == [i for i in ids(BIG_GEN) if i not in answered_gen] and len(set(pinned)) == len(pinned) > 0


# ── the final driver ─────────────────────────────────────────────────────────────────────────────────────────────────

@pytest.mark.parametrize("model, summary_graph", [
    (SONNET, False), (OPUS, False), (LUNA, False), ("claude-sonnet-5-5-cc", False),
    (SONNET, True), ("claude-sonnet-5-5-cc", True),
], ids=["sonnet-api", "opus-api", "luna", "sonnet-cli", "sonnet-api-summary-graph", "sonnet-cli-summary-graph"])
def test_a_big_pilot_dry_run_is_the_final_pilots_with_the_big_pilots_names(model, summary_graph):
    """BIGPILOT=1 changes the item files, the names and the results folder and nothing else: with the final-benchmark
    pilot's names put in, its dry run is that pilot's byte for byte (the same flags, workers, cap, prompt and runner).
    The comparison is with the final-benchmark pilot; the full benchmark's dry run runs too."""
    api = model in API_MODELS
    env = ({k: v for k, v in _api(model).items() if k != "BIGPILOT"} if api else
           {"RUN": "9", "MODEL": model, "SUB": "effort_high", "MODEL_SLUG": "sonnet55"})
    if summary_graph:
        env.update(SUMMARY_GRAPH="1", JUDGES="SGD")
    big = _dry(**env, BIGPILOT="1")
    assert big.returncode == 0, big.stdout
    slug = env["MODEL_SLUG"]
    head = big.stdout.splitlines()[0]
    assert head.startswith(f"tag final_bigpilot_{slug}_") and f" · cache caches/cache_run9_final_bigpilot_{slug}_" in head
    assert " · tables results/full_final_bigpilot_runs/" in head
    for half in ("scientific", "general"):
        assert f"--items items/items_final_bigpilot_{half}.jsonl " in _command(big.stdout, half)
    assert not any(name in big.stdout for name in FULL_NAMES), big.stdout
    pilot = _dry(**env, PILOT="1")
    assert pilot.returncode == 0, pilot.stdout
    assert _as_pilot(big.stdout) == pilot.stdout
    assert _dry(**env).returncode == 0, _dry(**env).stdout          # and the full benchmark runs too


#: (script, extra variables) of the three drivers that take an API model, as their tests run them
_API_DRIVERS = (("scripts/run_final_benchmark.sh", {}),
                ("scripts/run_final_four_api_grid.sh", {}),
                ("scripts/run_final_four_api_briefs.sh", {"CAP_USD": "10"}))


@pytest.mark.parametrize("script, extra", _API_DRIVERS, ids=["final", "grid", "briefs"])
def test_gpt_6_luna_runs_everywhere_but_its_pilot_run_1(script, extra):
    """GPT-6 Luna runs on the full benchmark and on the big pilot; on the final-benchmark pilot its run 1 is refused
    (that run is its big-pilot run, cut to the pilot's 600), its runs 2 and 3 are not. A refusal comes in a dry run
    too, before any name, log or command."""
    luna = {**_api(LUNA, BIGPILOT=""), **extra}                         # BIGPILOT="": the full benchmark
    out = _dry(script, **{**luna, **({"STEPS": "plain"} if "grid" in script else {})})   # (fast)
    assert out.returncode == 0, out.stdout + out.stderr
    assert "items/items_bandmatched_four_scientific.jsonl" in out.stdout
    out = _dry(script, **{**luna, "RUN": "1", "PILOT": "1"})
    assert out.returncode == 2 and "run 1 on the final-benchmark pilot is its big-pilot run cut" in out.stdout
    assert "src.report --cut" in out.stdout
    for allowed in ({"BIGPILOT": "1"}, {"PILOT": "1"}):                 # RUN 9: a pilot run other than run 1
        out = _dry(script, **{**luna, **allowed})
        assert out.returncode == 0, (allowed, out.stdout + out.stderr)


@pytest.mark.parametrize("script, extra", _API_DRIVERS, ids=["final", "grid", "briefs"])
@pytest.mark.parametrize("model", [SONNET, OPUS])
def test_sonnet_and_opus_on_the_api_run_on_every_statement_set(script, extra, model):
    """Sonnet 5.5 and Opus 5.5 on the Anthropic API run on the full benchmark, the big pilot and the final-benchmark
    pilot, every run of it (run 1 there is a cut for GPT-6 Luna only)."""
    full = {**_api(model, BIGPILOT=""), **extra, **({"STEPS": "plain"} if "grid" in script else {})}   # (fast)
    out = _dry(script, **full)
    assert out.returncode == 0, out.stdout + out.stderr
    assert "items/items_bandmatched_four_scientific.jsonl" in out.stdout
    for allowed in ({"BIGPILOT": "1"}, {"PILOT": "1"}, {"PILOT": "1", "RUN": "1"}):
        out = _dry(script, **{**full, **allowed})
        assert out.returncode == 0, (allowed, out.stdout + out.stderr)


@pytest.mark.parametrize("model, slug", [("claude-sonnet-5-5-cc", "sonnet55"), ("claude-opus-5-5-cc", "opus55")])
def test_the_claude_code_cli_runs_on_the_full_benchmark_too(model, slug):
    """The Claude Code CLI route runs on the full benchmark, the big pilot and the final-benchmark pilot, run 1
    included."""
    cli = {"RUN": "9", "MODEL": model, "SUB": "effort_high", "MODEL_SLUG": slug}
    out = _dry(**cli)
    assert out.returncode == 0, out.stdout + out.stderr
    assert "items/items_bandmatched_four_scientific.jsonl" in out.stdout
    for allowed in ({"BIGPILOT": "1"}, {"PILOT": "1"}, {"PILOT": "1", "RUN": "1"}):
        out = _dry(**{**cli, **allowed})
        assert out.returncode == 0, (allowed, out.stdout + out.stderr)


def test_only_gpt_6_lunas_pilot_run_1_is_refused():
    from src.final_benchmark import PILOT_RUN1_IS_CUT_MODELS, FinalBenchmarkError, refused_run

    assert PILOT_RUN1_IS_CUT_MODELS == {"gpt-6-luna"}
    assert refused_run("gpt-6-luna", "bigpilot", "1") is None and refused_run("gpt-6-luna", "final", "2") is None
    assert refused_run("gpt-6-luna", "pilot", 2) is None and refused_run("gpt-6-luna", "pilot", " 3 ") is None
    assert "cut to the pilot's 600 statements" in refused_run("gpt-6-luna", "pilot", "01")
    for model in ("claude-sonnet-5-5-api", "claude-opus-5-5-api", "claude-sonnet-5-5-cc", "claude-opus-5-5-cc",
                  "claude-sonnet-5-cc", "claude-opus-5-cc", "mimo-v2-6-pro"):
        assert all(refused_run(model, s, run) is None
                   for s in ("final", "pilot", "bigpilot") for run in ("1", "2", "9")), model
    with pytest.raises(FinalBenchmarkError, match="unknown statement set"):
        refused_run("gpt-6-luna", "census", "1")


@pytest.mark.parametrize("script", ["scripts/run_final_benchmark.sh", "scripts/run_final_four_api_grid.sh",
                                    "scripts/run_final_four_api_briefs.sh"])
def test_the_pilot_and_the_big_pilot_together_are_refused(script):
    out = _dry(script, **_api(PILOT="1", BIGPILOT="1"))
    assert out.returncode == 2, out.stdout + out.stderr
    assert "PILOT=1 and BIGPILOT=1 name two statement sets" in out.stdout and "Not starting" in out.stdout
    assert " -m src." not in out.stdout and "== " not in out.stdout


@pytest.mark.parametrize("summary_graph", [False, True], ids=["plain", "summary-graph"])
def test_a_big_pilot_run_is_checked_and_reported_as_the_big_pilot(box, monkeypatch, summary_graph):
    """What a dry run cannot show: the check and the report at the end of a run name the big pilot (the summary
    graph's report takes it as its own statement set, a name its real parser knows)."""
    box.plan(**{"src.run": [{"cost": 1.0}, {"cost": 0.5}], "src.summary_graph.run": [{"cost": 1.0}, {"cost": 0.5}]})
    extra = {"SUMMARY_GRAPH": "1", "JUDGES": "SGD"} if summary_graph else {}
    out = box.run("run_final_benchmark.sh", **_api(CAP_USD="10", BIGPILOT="1", **extra))
    assert out.returncode == 0, out.stdout + out.stderr
    runner = "src.summary_graph.run" if summary_graph else "src.run"
    assert [box.flag(c, "--items") for c in box.calls(runner)] == [BIG_SCI, BIG_GEN]
    if summary_graph:
        [report] = box.calls("src.summary_graph.report")
        ns = _real_parse(monkeypatch, "src.summary_graph.report", "main", report["argv"])
        assert ns.benchmark == "final_bigpilot" and ns.judges == "SGD" and ns.model == SONNET
        assert not box.calls("src.report") and not box.calls("src.final_benchmark")
        tag = _tag(label="summary_graph_lenient2", bench="final_bigpilot")
    else:
        [check] = box.calls("src.final_benchmark")
        assert check["argv"][-2:] == ["--cache-dir", "cache_run9_final_bigpilot_sonnet55api_effort_high_lenient2"]
        assert "--cut-to-bigpilot" not in check["argv"]                    # a run made on the big pilot is whole
        [report] = box.calls("src.report")
        ns = _real_parse(monkeypatch, "src.report", "_main", report["argv"])
        assert ns.items == [BIG_SCI, BIG_GEN] and not ns.cut
        assert ns.tables_dir == ("results/full_final_bigpilot_runs/raw_llm/"
                                 "tables_effort_high_lenient2_final_bigpilot_sonnet55api_run9")
        tag = _tag(bench="final_bigpilot")
    assert box.log(f"{tag}.reported").is_file() and "REPORTED" in box.progress(tag)


# ── the grid ─────────────────────────────────────────────────────────────────────────────────────────────────────────

def test_the_big_pilot_grid_is_the_pilot_grid_with_the_big_pilots_names_and_no_reuse_line_after_run_1():
    """Sonnet 5.5 on the API has no full-benchmark grid, so its big-pilot grid is compared with
    its grid on the final-benchmark pilot, names swapped."""
    big = _dry_once("scripts/run_final_four_api_grid.sh", **_grid())
    pilot = _dry("scripts/run_final_four_api_grid.sh", **_grid(PILOT="1"))
    assert big.returncode == 0 and pilot.returncode == 0, big.stdout + big.stderr
    assert big.stdout.splitlines()[0].startswith("grid final_bigpilot_sonnet55api_apigrid_run9 · ")
    # what reuse covers is said on run 1 only; run 9's claim-fix step is an ordinary run of both halves
    assert "⭐" not in big.stdout and "continuation" not in big.stdout and "--item-ids-from results/" not in big.stdout
    assert not any(name in big.stdout for name in FULL_NAMES), big.stdout
    # the one line that differs from the pilot's grid: the briefs step's judge is told the statement set
    assert big.stdout.count(JUDGE_TOLD) == 1 and pilot.stdout.count(PILOT_TOLD) == 1
    assert next(line for line in big.stdout.splitlines() if JUDGE_TOLD in line).strip().startswith("judge: ")
    assert _as_pilot(big.stdout) == pilot.stdout


def test_run_1_of_the_big_pilot_grid_says_what_reuse_covers_and_continues_the_claim_fix_run(box):
    box.bigpilot()
    out = box.run("run_final_four_api_grid.sh", **_grid(RUN="1", BIGPILOT="1", DRY_RUN="1"))
    assert out.returncode == 0, out.stdout + out.stderr
    stars = _stars(out.stdout)
    assert sorted(stars) == ["briefs", "plain", "wrapper", "wrapper_claimfix"]
    assert stars["plain"].startswith("covered by reuse: plain Sonnet 5.5's full run on the Claude Code CLI (")
    assert stars["wrapper"].startswith("covered by reuse: Sonnet 5.5 + Wrapper's full run on the Claude Code CLI (")
    for step, key in (("plain", "sonnet55:plain"), ("wrapper", "sonnet55:wrapper")):
        assert f"`python -m src.bigpilot_reuse --report {key}` writes its tables" in stars[step]
        assert "leave it out of STEPS unless a fresh run is wanted" in stars[step]
    assert stars["wrapper_claimfix"].startswith(
        "partly covered by reuse: the paused CLI run of Sonnet 5.5 + Wrapper (claim fix) answered ")
    assert f"this step asks only the other {_pinned()}, on this route" in stars["wrapper_claimfix"]
    assert stars["briefs"].startswith("partly covered by reuse if seeded: with SEED_STORE set to ")
    # said, never acted on: a covered step is still the final driver's run of both halves of the big pilot
    plain = _section(out.stdout, "plain")
    assert plain.count(f"-m src.run --model {SONNET} --condition AN --sub effort_high --items items/items_final_bigpilot_") == 2
    # the claim-fix step is the continuation: its tag, and one command, over the general statements the CLI run left
    tag, cache = _continuation()
    assert f"\n== wrapper_claimfix · {tag} · not reported yet\n" in out.stdout
    claimfix = _section(out.stdout, "wrapper_claimfix")
    assert (f"\n    tag {tag} · cache caches/{cache} · tables {_continuation_tables('api')} · route anthropic · "
            "workers 50 · cap $25 (spent so far $0.000000)\n") in claimfix
    assert f"to ask: {_pinned()} general statements of the big pilot (pin {PIN}: matches)" in claimfix
    [run] = [line.strip() for line in claimfix.splitlines() if " -m src.run " in line]
    assert run.startswith("general: ") and f" --items {BIG_GEN} --item-ids-from {PIN} --workers 50 " in run
    assert f"--model {SONNET} --detector refchecker --claim-format triplet --joint --claim-context --condition RC " in run
    assert run.endswith(f"--text-from {SELF_CONTAINED} --allow-paid --max-usd 25 --spent-usd 0.000000")
    assert f"--check-run {CLI_SCI} {CLI_GEN} <this part's predictions> --cache-dir {cache} --cut-to-bigpilot" in claimfix
    assert "-m src.report --cut " in claimfix


def test_run_1_of_the_big_pilot_grid_says_what_reuse_covers_of_opus_and_nothing_of_luna(box):
    box.bigpilot()
    out = box.run("run_final_four_api_grid.sh", **_grid(MODEL=OPUS, MODEL_SLUG="opus55api", RUN="1", BIGPILOT="1",
                                                        DRY_RUN="1", STEPS="plain wrapper_claimfix"))
    assert out.returncode == 0, out.stdout + out.stderr
    stars = _stars(out.stdout)
    assert list(stars) == ["plain"]
    assert stars["plain"].startswith("covered by reuse: plain Opus 5.5's full run on the Claude Code CLI (")
    assert "`python -m src.bigpilot_reuse --report opus55:plain`" in stars["plain"]
    # the paused claim-fix run was Sonnet 5.5's: Opus's claim-fix step is an ordinary run of both halves
    assert "\n== wrapper_claimfix · final_bigpilot_opus55api_refchecker_joint5ctx_effort_high_run1 · " in out.stdout
    assert "continuation" not in out.stdout and "--item-ids-from" not in out.stdout
    out = box.run("run_final_four_api_grid.sh", **_grid(MODEL=LUNA, MODEL_SLUG="luna", RUN="1", BIGPILOT="1",
                                                        DRY_RUN="1", STEPS="plain wrapper_claimfix"))
    assert out.returncode == 0, out.stdout + out.stderr
    assert [line.split()[1] for line in out.stdout.splitlines() if line.startswith("== ")] == [
        "plain", "wrapper_claimfix"]
    assert "⭐" not in out.stdout and "continuation" not in out.stdout


def test_the_big_pilot_grid_runs_its_claim_fix_step_through_a_snapshot_of_the_continuation(box):
    box.bigpilot()
    box.plan(**{"src.run": [{"cost": 0.5}]})
    env = _grid(RUN="1", BIGPILOT="1", STEPS="wrapper_claimfix", CAP_USD="15")
    out = box.run("run_final_four_api_grid.sh", **env)
    assert out.returncode == 0, out.stdout + out.stderr
    tag, cache = _continuation()
    assert "wrapper_claimfix DONE and reported" in out.stdout and box.log(f"{tag}.reported").is_file()
    assert box.log(f"{tag}.run_final_bigpilot_continue_claimfix_snapshot.sh").is_file()
    [run] = box.calls("src.run")
    assert box.flag(run, "--item-ids-from") == PIN and box.flag(run, "--items") == BIG_GEN
    assert "--claim-context" in run["argv"] and box.flag(run, "--cache-dir") == cache
    assert box.flag(run, "--max-usd") == "15" and box.flag(run, "--model") == SONNET
    [check], [report] = box.calls("src.final_benchmark"), box.calls("src.report")
    assert check["argv"][-1] == "--cut-to-bigpilot" and report["argv"][0] == "--cut"
    # re-invoked: reported, so skipped, and nothing is asked again
    out = box.run("run_final_four_api_grid.sh", **env)
    assert out.returncode == 0 and "wrapper_claimfix: already reported" in out.stdout, out.stdout + out.stderr
    assert len(box.calls("src.run")) == 1


# ── the claim-fix continuation, on the API route ──────────────────────────────────────────────────────────────────────

@pytest.mark.parametrize("sep", ["/", "\\"], ids=["slashes", "backslashes"])
def test_the_continuation_asks_the_pinned_statements_then_checks_and_reports_the_three_files(box, monkeypatch, sep):
    """One src.run over the general statements the paused CLI run left; then the coverage check of the CLI run's two
    files (cut) and the new one (whole); then one report over the three. The new predictions file is found by its name
    in the leg log, whichever separator the runner printed it with."""
    assert (REPO / PIN).is_file(), "the pin is an input of the continuation: python -m src.bigpilot_reuse --claimfix-pin"
    box.sep = sep
    box.bigpilot()
    box.plan(**{"src.run": [{"cost": 1.25}]})
    out = box.run(CONTINUATION, MODEL=SONNET, CAP_USD="15")
    assert out.returncode == 0, out.stdout + out.stderr
    tag, cache = _continuation()
    [run] = box.calls("src.run")
    assert run["argv"] == ["--model", SONNET, "--detector", "refchecker", "--claim-format", "triplet", "--joint",
                           "--claim-context", "--condition", "RC", "--sub", "effort_high", "--items", BIG_GEN,
                           "--item-ids-from", PIN, "--workers", "50", "--cache-dir", cache, "--text-from", SELF_CONTAINED,
                           "--allow-paid", "--max-usd", "15", "--spent-usd", "0.000000"]
    [new] = [f"results/predictions/{p.name}" for p in (box.root / "results" / "predictions").iterdir()
             if f"results/predictions/{p.name}" not in (CLI_SCI, CLI_GEN)]
    [check] = box.calls("src.final_benchmark")
    assert check["argv"] == ["--check-run", CLI_SCI, CLI_GEN, new, "--cache-dir", cache, "--cut-to-bigpilot"]
    [report] = box.calls("src.report")
    assert report["argv"] == ["--cut", "--items", BIG_SCI, "--predictions", CLI_SCI, "--items", BIG_GEN,
                              "--predictions", CLI_GEN, "--items", BIG_GEN, "--predictions", new,
                              "--tables-dir", _continuation_tables("api")]
    # the stub takes any flag; the real modules' parsers take these
    ns = _real_parse(monkeypatch, "src.run", "_main", run["argv"])
    assert ns.item_ids_from == PIN and ns.claim_context and ns.detector == "refchecker" and ns.max_usd == 15.0
    ns = _real_parse(monkeypatch, "src.final_benchmark", "_main", check["argv"])
    assert ns.check_run == [CLI_SCI, CLI_GEN, new] and ns.cut_to_bigpilot and ns.cache_dir == cache
    ns = _real_parse(monkeypatch, "src.report", "_main", report["argv"])
    assert ns.cut and ns.items == [BIG_SCI, BIG_GEN, BIG_GEN] and ns.predictions == [CLI_SCI, CLI_GEN, new]
    assert box.log(f"{tag}.general.done").is_file() and box.log(f"{tag}.reported").is_file()
    progress = box.progress(tag)
    assert f"{SONNET} on the Anthropic API · cap $15 (spent so far $0.000000) · workers 50 · " in progress
    assert f"to ask: {_pinned()} general statements of the big pilot (pin {PIN}: matches)" in progress
    assert f"REPORTED: {_continuation_tables('api')}" in progress and "seat" not in progress


def test_the_continuation_reads_its_own_file_when_the_leg_log_names_an_earlier_leg_after_it(box):
    """Since src.run moves an earlier leg's predictions file aside at the end of a run (src/supersede.py), a resumed
    leg's log names that older file on the lines after the runner's own "predictions      :" line. The continuation
    must still check and report this leg's file (reading the last name in the log instead made a second leg stop
    with exit 5 on every re-run)."""
    box.bigpilot()
    older = "predictions_20261028T120000Z_condRC_effort_high.jsonl"
    box.plan(**{"src.run": [{"cost": 1.25, "supersede": [older]}]})
    out = box.run(CONTINUATION, MODEL=SONNET, CAP_USD="15")
    assert out.returncode == 0, out.stdout + out.stderr
    tag, _ = _continuation()
    [new] = [f"results/predictions/{p.name}" for p in (box.root / "results" / "predictions").iterdir()
             if f"results/predictions/{p.name}" not in (CLI_SCI, CLI_GEN)]
    assert older not in new
    [check] = box.calls("src.final_benchmark")
    assert check["argv"][:4] == ["--check-run", CLI_SCI, CLI_GEN, new]
    [report] = box.calls("src.report")
    assert report["argv"][-3:-2] == [new] and older not in " ".join(report["argv"])
    assert box.log(f"{tag}.reported").is_file()


def test_the_continuation_stops_cleanly_at_its_cap_and_resumes_from_what_its_cache_billed(box):
    box.bigpilot()
    box.plan(**{"src.run": [{"cost": 2.5, "cap": True}]})
    out = box.run(CONTINUATION, MODEL=SONNET, CAP_USD="2")
    assert out.returncode == 3, out.stdout + out.stderr
    tag, _ = _continuation()
    assert "STOPPED: the $2 cap was reached (a clean stop). Raise CAP_USD and re-run the same line." in box.progress(tag)
    assert not box.log(f"{tag}.general.done").exists() and not box.log(f"{tag}.reported").exists()
    assert not box.calls("src.final_benchmark") and not box.calls("src.report")
    # raised and re-invoked (a dry run shows it): what the first leg billed is in this part's cache and counts
    out = box.run(CONTINUATION, MODEL=SONNET, CAP_USD="20", DRY_RUN="1")
    assert out.returncode == 0, out.stdout + out.stderr
    assert "cap $20 (spent so far $2.500000)" in out.stdout
    assert _command(out.stdout, "general").endswith("--allow-paid --max-usd 20 --spent-usd 2.500000")


def test_the_continuation_refuses_before_any_call_what_it_cannot_continue(box):
    for env, message in (({"MODEL": "claude-sonnet-5-5-cc", "CAP_USD": "5"}, "CAP_USD is for the API route"),
                         ({"MODEL": OPUS, "CAP_USD": "5"}, f"not '{OPUS}'"),
                         ({"MODEL": SONNET}, "set CAP_USD"),
                         ({"MODEL": SONNET, "CAP_USD": "0"}, "CAP_USD must be a positive number"),
                         ({"MODEL": SONNET, "CAP_USD": "5"}, f"{BIG_SCI} is missing")):
        out = box.run(CONTINUATION, **env)
        assert out.returncode == 2 and out.stdout.startswith("NOT STARTING: ") and message in out.stdout, (env, out.stdout)
    box.bigpilot(paused_run=False, data_file=False)
    out = box.run(CONTINUATION, MODEL=SONNET, CAP_USD="5")
    assert out.returncode == 2 and f"{CLI_SCI} is missing" in out.stdout, out.stdout
    box.bigpilot(data_file=False)                    # the API route reads the self-contained file by default
    out = box.run(CONTINUATION, MODEL=SONNET, CAP_USD="5")
    assert out.returncode == 2 and f"the data file {SELF_CONTAINED} is missing" in out.stdout, out.stdout
    # continued and reported on the other route: never continued twice; on its own route: done
    box.bigpilot()
    (box.root / _continuation_tables("cli")).mkdir(parents=True)
    (box.root / _continuation_tables("cli") / "T1.md").write_text("x", encoding="utf-8")
    out = box.run(CONTINUATION, MODEL=SONNET, CAP_USD="5")
    assert out.returncode == 2, out.stdout
    assert f"{_continuation_tables('cli')} is already reported: this configuration was continued on the other route" in out.stdout
    out = box.run(CONTINUATION, MODEL="claude-sonnet-5-5-cc")
    assert out.returncode == 0 and f"already reported: {_continuation_tables('cli')}" in out.stdout, out.stdout
    assert not box.calls()


@pytest.mark.parametrize("sep", ["/", "\\"], ids=["slashes", "backslashes"])
def test_the_continuation_resumes_with_the_larger_of_its_manifests_and_its_cache(box, sep):
    """A resumed continuation passes on what it already spent as the final driver reads it
    (``src.api_limits --run-spent``): the larger of the fresh dollars in the manifests its logs name (a billed call
    that never reached the cache: a failure, an 8-minute cut) and the dollars its own cache holds (an attempt killed
    before it wrote its manifest). The cache alone would hand on too little. The logs name their
    manifests with either separator (a Windows log read on a Mac, and the other way round). The full benchmark's
    continuation reads its spend the same way, but is refused outright."""
    box.sep = sep
    box.bigpilot()

    def cache_entries(name: str, dollars: float, n: int = 2) -> None:
        for i in range(n):
            folder = box.root / "caches" / name / f"{i:02x}"
            folder.mkdir(parents=True, exist_ok=True)
            (folder / f"k{i}.json").write_text(json.dumps({"cost_usd": dollars / n}), encoding="utf-8")

    # the big pilot's continuation: each attempt's leg log names its manifest
    tag, cache = _continuation()
    box.seed_leg(tag, "general", model=None, cost=3.75)                # the manifests: $3.75; the cache: nothing
    out = box.run(CONTINUATION, MODEL=SONNET, CAP_USD="20", DRY_RUN="1")
    assert out.returncode == 0, out.stdout + out.stderr
    assert "cap $20 (spent so far $3.750000)" in out.stdout
    assert _command(out.stdout, "general").endswith("--allow-paid --max-usd 20 --spent-usd 3.750000")
    cache_entries(cache, 5.0)                                          # more in the cache than in the manifests
    out = box.run(CONTINUATION, MODEL=SONNET, CAP_USD="20", DRY_RUN="1")
    assert "cap $20 (spent so far $5.000000)" in out.stdout, out.stdout

    # the full benchmark's continuation reads its spend the same way (src.api_limits --run-spent over its one log of
    # every attempt); nothing refuses it on the full benchmark
    out = box.run("run_final_four_api_continue_claimfix.sh", CAP_USD="40", DRY_RUN="1")
    assert "not run on the full benchmark" not in out.stdout, out.stdout
    assert not box.calls("src.run")


# ── the API briefs driver: the big pilot's names, and a seed store ───────────────────────────────────────────────────

def test_the_api_briefs_driver_on_the_big_pilot_names_the_big_pilot_everywhere():
    big = _dry("scripts/run_final_four_api_briefs.sh", **_briefs())
    pilot = _dry("scripts/run_final_four_api_briefs.sh", **_briefs(PILOT="1"))      # (no full benchmark for the API models)
    assert big.returncode == 0 and pilot.returncode == 0, big.stdout + big.stderr
    assert big.stdout.splitlines()[0].startswith(
        f"tag {BIG_BRIEFGEN} · store results/briefs/briefs_final_bigpilot_sonnet55api_run9.jsonl · generation cache "
        "caches/cache_run9_final_bigpilot_sonnet55api_briefgen · judge cache "
        "caches/cache_run9_final_bigpilot_sonnet55api_effort_xhigh_briefs_lenient2 · ")
    stages = [line for line in big.stdout.splitlines() if " -m src.generate_briefs " in line]
    assert len(stages) == 4 and all("--items items/items_final_bigpilot_" in s and "--seed-store" not in s for s in stages)
    assert f"tag {BIG_JUDGE} · " in big.stdout and " · tables results/full_final_bigpilot_runs/llm_with_briefs/" in big.stdout
    assert not any(name in big.stdout for name in FULL_NAMES), big.stdout
    assert big.stdout.count(JUDGE_TOLD) == 1
    assert _as_pilot(big.stdout) == pilot.stdout
    # a seed store is the big pilot's alone
    out = _dry("scripts/run_final_four_api_briefs.sh", **_briefs(PILOT="1",
                                                                 SEED_STORE="results/briefs/briefs_other_run.jsonl"))
    assert out.returncode == 2 and "SEED_STORE seeds a run on the big pilot only (BIGPILOT=1)" in out.stdout
    assert "src.generate_briefs" not in out.stdout


@pytest.mark.parametrize("mismatch, problem", [
    ({"model": "claude-opus-5-5-cc"}, "claim written by claude-opus-5-5-cc, not claude-sonnet-5-5-api"),
    ({"claim_sub": "effort_xhigh"}, "claim at effort_xhigh, not effort_high"),
    ({"prompt": "0" * 64}, "claim from prompt 000000000000, not "),
], ids=["another-model", "another-effort", "another-prompt"])
def test_a_seed_store_with_one_brief_written_otherwise_is_refused_whole_before_anything_starts(box, mismatch, problem):
    """Four briefs that match and one claim note that does not (another model, another effort, another prompt): the
    store seeds nothing and the run does not start, in a dry run too, before a name is claimed or a brief asked. (The
    same model through the Claude Code CLI is not another model: the test after the next one.)"""
    odd = [r for r in _seed_rows(**{"model": SONNET, **mismatch}, n=1, tag="odd") if r["kind"] == "claim"]
    seed = box.seed_store("briefs_final_pilot_seed.jsonl", _seed_rows(SONNET) + odd)
    for dry in ("1", ""):
        out = box.run("run_final_four_api_briefs.sh", **_briefs(BIGPILOT="1", SEED_STORE=seed, DRY_RUN=dry))
        assert out.returncode == 2, out.stdout + out.stderr
        assert f"⛔ 1 brief(s): {problem}" in out.stdout
        assert "SEED_STORE does not match this run's settings. Not starting." in out.stdout
        assert "tag " not in out.stdout and "src.generate_briefs" not in out.stdout
    assert not box.calls()
    assert not any((box.root / "logs" / f"{BIG_BRIEFGEN}.{m}").exists() for m in ("model", "started", "pid"))


def test_a_matching_seed_store_is_handed_to_every_generation_stage_and_never_to_the_judge(box, monkeypatch):
    seed = box.seed_store("briefs_final_pilot_seed.jsonl", _seed_rows(SONNET))
    out = box.run("run_final_four_api_briefs.sh", **_briefs(BIGPILOT="1", SEED_STORE=seed, DRY_RUN="1"))
    assert out.returncode == 0, out.stdout + out.stderr
    stages = [(module, argv) for module, argv in _module_commands(out.stdout) if module == "src.generate_briefs"]
    assert len(stages) == 4
    for module, argv in stages:
        assert argv[-2:] == ["--seed-store", seed]
        assert _real_parse(monkeypatch, module, "_main", argv).seed_store == seed
    assert f"  seed: seed store {Path(seed)}: 4 distinct brief(s) {{'evidence': 2, 'claim': 2}}\n" in out.stdout
    assert (f"  seed: every brief matches: written by {SONNET}, evidence at effort_xhigh, claim notes at effort_high, "
            "prompts evidence ") in out.stdout
    judge = out.stdout.split("the judge driver's own dry run:")[1]
    assert "--seed-store" not in judge and judge.count("--briefs results/briefs/briefs_final_bigpilot_sonnet55api_run9.jsonl") == 2


def test_a_store_the_claude_code_cli_wrote_seeds_the_api_run_and_says_so(box):
    """The final-pilot stores were written by Sonnet 5.5 through the Claude Code CLI, and
    the same model through another route counts as this run's writer: the check passes, names the route, and every
    generation stage gets the store."""
    seed = box.seed_store("briefs_final_pilot_seed.jsonl", _seed_rows("claude-sonnet-5-5-cc"))
    out = box.run("run_final_four_api_briefs.sh", **_briefs(BIGPILOT="1", SEED_STORE=seed, DRY_RUN="1"))
    assert out.returncode == 0, out.stdout + out.stderr
    assert (f"  seed: every brief matches: written by the same model as {SONNET}, through another route (allowed"
            "), evidence at effort_xhigh, claim notes at effort_high, prompts evidence ") in out.stdout
    assert "  seed: ⚠️ writers: claude-sonnet-5-5-cc (Claude Code CLI): 4 ⚠️ " in out.stdout
    stages = [argv for module, argv in _module_commands(out.stdout) if module == "src.generate_briefs"]
    assert len(stages) == 4 and all(argv[-2:] == ["--seed-store", seed] for argv in stages)
    assert not box.calls()


def test_the_api_grid_hands_a_seed_store_to_its_briefs_step_on_the_big_pilot_only(box):
    seed = box.seed_store("briefs_final_pilot_seed.jsonl", _seed_rows("claude-sonnet-5-5-cc"))
    out = box.run("run_final_four_api_grid.sh", **_grid(PILOT="1", SEED_STORE=seed, DRY_RUN="1"))
    assert out.returncode == 2 and "SEED_STORE seeds a run on the big pilot only (BIGPILOT=1)" in out.stdout
    out = box.run("run_final_four_api_grid.sh", **_grid(BIGPILOT="1", STEPS="briefs", SEED_STORE=seed, DRY_RUN="1"))
    assert out.returncode == 0, out.stdout + out.stderr
    briefs = _section(out.stdout, "briefs")
    assert "seed: every brief matches: written by the same model as" in briefs
    assert briefs.count(f"--seed-store {seed}") == 4
    assert not box.calls()


@pytest.mark.parametrize("uncached", [0, 1], ids=["one-to-one", "a-brief-no-call-made"])
def test_seeded_briefs_count_beside_the_generation_cache_in_the_one_to_one_check(box, uncached):
    """Each stage generates 2 briefs (2 cache entries) and copies 1 of its kind from the seed (no call): the store holds
    the cache's entries plus the seeded briefs, and the judge runs. One brief more, that no call made and no seed gave,
    and the generation is not one to one: no judge."""
    seed = box.seed_store("briefs_final_pilot_seed.jsonl", _seed_rows(SONNET))           # 2 evidence + 2 claim notes
    stage = {"cost": 0.5, "seeded": 1}
    box.plan(**{"src.generate_briefs": [stage, {**stage, "uncached": uncached}, stage],
                "src.run": [{"cost": 1.0}, {"cost": 0.5}]})
    out = box.run("run_final_four_api_briefs.sh", **_briefs(BIGPILOT="1", SEED_STORE=seed))
    gen = box.calls("src.generate_briefs")
    assert [box.flag(c, "--items") for c in gen] == [BIG_SCI, BIG_SCI, BIG_GEN, BIG_GEN]
    assert {box.flag(c, "--seed-store") for c in gen} == {seed}
    progress = box.progress(BIG_BRIEFGEN)
    assert f"=== seed store {seed}: seed store " in progress
    [line] = [line for line in progress.splitlines() if "briefs in the store: " in line]
    assert f"briefs in the store: {12 + uncached} {{" in line
    assert (f", 4 of them seeded from {seed} · generation cache caches/cache_run9_final_bigpilot_sonnet55api_briefgen: "
            "8 entries ===") in line
    if uncached:
        assert out.returncode == 5, out.stdout + out.stderr
        assert "the generation cache holds 8 entries for 9 generated briefs: not one to one. Not judging." in progress
        assert not box.calls("src.run")
    else:
        assert out.returncode == 0, out.stdout + out.stderr
        judge = box.calls("src.run")
        assert [box.flag(c, "--items") for c in judge] == [BIG_SCI, BIG_GEN]
        assert {box.flag(c, "--briefs") for c in judge} == {"results/briefs/briefs_final_bigpilot_sonnet55api_run9.jsonl"}
        assert "--seed-store" not in str(judge) and box.log(f"{BIG_JUDGE}.reported").is_file()
        assert "RUN 9 DONE: judge cache one to one" in progress


def test_a_seed_store_at_any_path_is_counted_like_one_at_a_relative_path(box):
    """SEED_STORE names the store by any path: an absolute one (C:\\Users\\... on Windows), in a folder whose name holds
    a quote. The seed check and the generation take it as an argument and seed as they should; the count of seeded
    briefs after the generation must read it the same way, or a run that seeded correctly reads as not one to one
    once the paid generation is over, and every re-run stops there again."""
    seed = box.root / "results" / "briefs" / "the team's stores" / "briefs_final_pilot_seed.jsonl"
    seed.parent.mkdir(parents=True)
    seed.write_text("".join(json.dumps(r) + "\n" for r in _seed_rows(SONNET)), encoding="utf-8")
    box.plan(**{"src.generate_briefs": [{"cost": 0.5, "seeded": 1}], "src.run": [{"cost": 1.0}, {"cost": 0.5}]})
    out = box.run("run_final_four_api_briefs.sh", **_briefs(BIGPILOT="1", SEED_STORE=str(seed)))
    progress = box.progress(BIG_BRIEFGEN)
    assert {box.flag(c, "--seed-store") for c in box.calls("src.generate_briefs")} == {str(seed)}
    assert f", 4 of them seeded from {seed} · generation cache " in progress, progress + out.stderr
    assert out.returncode == 0 and "RUN 9 DONE: judge cache one to one" in progress, progress + out.stderr


# ═══ a Mac: what macOS does that Linux and Git Bash do not ═══════════════════════════════════════════════════════

#: macOS's grep puts the words of GREP_OPTIONS in front of its own arguments, as its man page says; GNU grep (Linux,
#: Git Bash) ignores the variable. This stand-in, first on the box's PATH, does what macOS's grep does and hands the
#: words on to the next grep on PATH.
_MAC_GREP = """#!/usr/bin/env bash
PATH=${PATH#*:} exec grep ${GREP_OPTIONS:-} "$@"
"""


def _with_mac_grep(box: Box) -> None:
    fake = box.root / "fakebin" / "grep"
    fake.write_text(_MAC_GREP, encoding="utf-8", newline="\n")
    fake.chmod(0o755)


@pytest.mark.parametrize("options", ["--color=always", "-n"])
@pytest.mark.parametrize("flow", ["final", "briefs", "grid", "continuation"])
def test_a_grep_that_reads_GREP_OPTIONS_cannot_break_a_run(box, flow, options):
    """A shell profile that exports GREP_OPTIONS (an old tip: --color=always) makes macOS's grep colour or number
    every line the drivers read back from their logs, so a run that had finished and paid could not find its own
    predictions: the report, the critic's first pass and the briefs judge's check all stopped. The drivers clear
    the variable before anything greps. (The big pilot's claim-fix continuation finds its new predictions file with
    `grep -o`: coloured or numbered, the name would not be a file.)"""
    _with_mac_grep(box)
    if flow == "continuation":
        box.bigpilot()
        box.plan(**{"src.run": [{"cost": 1.0}]})
        out = box.run(CONTINUATION, MODEL=SONNET, CAP_USD="10", GREP_OPTIONS=options)
        assert out.returncode == 0, out.stdout + out.stderr
        [check] = box.calls("src.final_benchmark")
        assert (box.root / check["argv"][3]).is_file() and check["argv"][3].startswith("results/predictions/predictions_")
        assert "REPORTED" in box.progress(_continuation()[0])
    elif flow == "final":
        box.plan(**{"src.run": [{"cost": 1.5}, {"cost": 0.25}]})
        out = box.run("run_final_benchmark.sh", **_api(CAP_USD="10", GREP_OPTIONS=options))
        assert out.returncode == 0, out.stdout + out.stderr
        assert [box.flag(c, "--spent-usd") for c in box.calls("src.run")] == ["0.000000", "1.500000"]
        assert "REPORTED" in box.progress(_tag())
    elif flow == "briefs":
        box.plan(**{"src.generate_briefs": [{"cost": 1.0}, {"cost": 0.5}, {"cost": 1.5}, {"cost": 0.25}],
                    "src.run": [{"cost": 1.0}, {"cost": 0.5}]})
        out = box.run("run_final_four_api_briefs.sh", **_briefs(GREP_OPTIONS=options))
        assert out.returncode == 0, out.stdout + out.stderr
        assert "RUN 9 DONE: judge cache one to one" in box.progress(BRIEFGEN)
    else:
        sci = [{"item_id": "s:1", "pred_3class": "supported"}]
        gen = [{"item_id": "g:1", "pred_3class": "not_mentioned"}]
        box.plan(**{"src.run": [{"cost": 1.0, "rows": sci}, {"cost": 1.0, "rows": gen}, {"cost": 0.5}, {"cost": 0.5}]})
        out = box.run("run_final_four_api_grid.sh", **_grid(STEPS="rationale critic", GREP_OPTIONS=options))
        assert out.returncode == 0, out.stdout + out.stderr
        critic = box.calls("src.run")[2:]
        assert len(critic) == 2 and all((box.root / box.flag(c, "--item-ids-from")).is_file() for c in critic)


#: every driver a Mac may run: the API routes' and the big pilot's claim-fix continuation, and the big pilot's
#: Claude Code CLI queue and its briefs driver (which a Mac may run with a Claude subscription of its own)
MAC_DRIVERS = ["run_final_benchmark.sh", "run_final_four_api_briefs.sh", "run_final_four_api_grid.sh",
               "run_final_four_api_continue_claimfix.sh", "run_final_bigpilot_continue_claimfix.sh",
               "run_final_bigpilot_sonnet55_grid_run1.sh", "run_final_bigpilot_briefs.sh"]


@pytest.mark.parametrize("driver", MAC_DRIVERS)
def test_every_api_driver_clears_GREP_OPTIONS_before_it_greps(driver):
    """The sandbox above runs four of these drivers (and tests/test_bigpilot_drivers.py the big pilot's CLI queue and
    briefs driver); this pins the line in every one, both claim-fix continuations included."""
    code = [line.strip() for line in (REPO / "scripts" / driver).read_text(encoding="utf-8").splitlines()
            if line.strip() and not line.strip().startswith("#")]
    first_grep = next(i for i, line in enumerate(code) if re.search(r"\bgrep\b", line))
    assert "unset GREP_OPTIONS" in code[:first_grep]


@pytest.mark.parametrize("driver", MAC_DRIVERS)
def test_every_driver_a_mac_may_run_refuses_a_bash_older_than_4_4_before_anything_else(driver):
    """A Mac's own bash is 3.2, which stops on an empty array under `set -u` ("unbound variable") somewhere mid-run.
    Each driver checks the version right after `set -u`, before any other line; the check itself is run here with the
    version swapped for 3.2, 4.3, 4.4 and 5.2 (BASH_VERSINFO is read-only, so its name is swapped in a copy)."""
    lines = (REPO / "scripts" / driver).read_text(encoding="utf-8").splitlines()
    code = [line for line in lines if line.strip() and not line.strip().startswith("#")]
    assert code[0] == "set -u" and code[1].startswith('if [ "${BASH_VERSINFO[0]}" -lt 4 ] || '), code[:3]
    end = code.index("fi", 1)
    assert code[end - 1].strip() == "exit 2" and "needs bash 4.4 or newer" in code[end - 2], code[1:end + 1]
    guard = "\n".join(code[1:end + 1]).replace("BASH_VERSINFO", "FAKE_VERSINFO")
    script = "".join(f'echo "== {v}"; ( FAKE_VERSINFO=({v}); {guard}\necho passed ); echo "exit $?"\n'
                     for v in ("3 2 57", "4 3 48", "4 4 0", "5 2 21"))
    assert BASH is not None
    out = subprocess.run([BASH, "-c", script], capture_output=True, text=True, timeout=60)
    blocks = dict(block.split("\n", 1) for block in out.stdout.split("== ")[1:])
    for old in ("3 2 57", "4 3 48"):
        assert "needs bash 4.4 or newer" in blocks[old] and blocks[old].endswith("Not starting.\nexit 2\n"), out.stdout
    for new in ("4 4 0", "5 2 21"):
        assert blocks[new] == "passed\nexit 0\n", out.stdout


def test_macos_appledouble_files_in_a_cache_are_not_answers(box):
    """On a disk without native extended attributes (an exFAT drive, a network share) macOS writes '._<name>' beside
    a file. Counted as cache entries, they stopped a fresh run ('already holds answers') and, after the paid
    generation, the briefs run ('not one to one'). check_run and src.api_check already skip them."""
    # one in each cache before the first launch, and one beside every entry the run writes
    for cache in ("cache_run9_final_bigpilot_sonnet55api_briefgen", _cache_of(JUDGE)):
        (box.root / "caches" / cache / "00").mkdir(parents=True)
        (box.root / "caches" / cache / "00" / "._kold.json").write_bytes(b"\x00\x05\x16\x07\xff\xfe")
    box.plan(**{"src.generate_briefs": [{"cost": 1.0, "appledouble": True}, {"cost": 0.5, "appledouble": True},
                                        {"cost": 1.5, "appledouble": True}, {"cost": 0.25, "appledouble": True}],
                "src.run": [{"cost": 1.0, "appledouble": True}, {"cost": 0.5, "appledouble": True}]})
    out = box.run("run_final_four_api_briefs.sh", **_briefs())
    assert out.returncode == 0, out.stdout + out.stderr
    progress = box.progress(BRIEFGEN)
    assert "generation cache caches/cache_run9_final_bigpilot_sonnet55api_briefgen: 8 entries" in progress
    assert "the generation billed $3.250000" in progress and "RUN 9 DONE: judge cache one to one" in progress
