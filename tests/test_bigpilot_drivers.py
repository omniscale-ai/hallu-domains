"""The big pilot's Claude Code CLI drivers, in the sandbox of ``tests/test_api_drivers.py``.

``scripts/run_final_bigpilot_sonnet55_grid_run1.sh`` (Sonnet 5.5's remaining configurations on the big pilot, one queue)
and ``scripts/run_final_bigpilot_briefs.sh`` (its briefs step, seeded from a final-pilot brief store). They run on
Windows and on a Mac with a Claude subscription of its own. Most tests are
dry runs; the real flows run in the sandbox, with a fake interpreter for the run modules and a fake ``claude`` for the
seat, so nothing is called. The API routes' big-pilot tests, and the claim-fix continuation's on the API, are in
``tests/test_api_drivers.py``.
"""

from __future__ import annotations

import re
import subprocess

import pytest

import shutil

from src import bigpilot_reuse
from tests.test_api_drivers import (  # noqa: F401 — `box` is a fixture
    BASH, BIG_GEN, BIG_SCI, FULL_NAMES, PIN, REPO, SELF_CONTAINED, SONNET, _continuation, _continuation_tables, _dry,
    _pinned, _py_in, _section, _seed_rows, _with_mac_grep, box,
)

pytestmark = pytest.mark.skipif(BASH is None, reason="no bash on this machine")

CLI = "claude-sonnet-5-5-cc"
CHAIN = "final_bigpilot_sonnet55_grid_run1"
QUEUE = "run_final_bigpilot_sonnet55_grid_run1.sh"
BRIEFS = "run_final_bigpilot_briefs.sh"
#: the queue's seed store when SEED_STORE is unset: the first final-pilot briefs replicate's store (committed; absent
#: from the test sandbox)
DEFAULT_SEED = "results/briefs/briefs_final_pilot_sonnet55_run1.jsonl"
JUDGE_TAG = "final_bigpilot_sonnet55_effort_xhigh_briefs_lenient2_run1"


def test_the_queue_dry_run_lists_its_steps_with_their_drivers_tags_gates_and_what_reuse_covers(box):
    box.bigpilot()
    (box.root / PIN).parent.mkdir(parents=True, exist_ok=True)
    shutil.copyfile(REPO / PIN, box.root / PIN)                       # the claim-fix line counts the committed pin
    logs = box.root / "logs"
    logs.mkdir()
    (logs / f"{CHAIN}.gate_rationale").write_text("probe clean\n", encoding="utf-8")
    (logs / "final_bigpilot_sonnet55_effort_xhigh_rationale_lenient2_run1.reported").write_text(
        "2026-10-28T05:00:00Z\n", encoding="utf-8")
    out = box.run(QUEUE, DRY_RUN="1", SEED_STORE="")
    assert out.returncode == 0, out.stdout + out.stderr
    lines = out.stdout.splitlines()
    assert lines[0] == (f"chain {CHAIN} · {CLI} on the Claude Code CLI · steps: rationale critic summary_graph briefs "
                        "· seed store: none (every brief generated)")
    # where the texts come from and whether the 07:00 stop is on (unset: the defaults)
    assert lines[1] == ("   texts: the original datasets, hydrated (TEXT_FROM unset) · 07:00 stop: on: no step starts at "
                        "or after 07:00 local time and one still running then is stopped (NO_0700_STOP=1 turns it off)")
    # the three configurations reuse covers with no call, said once on top, without the advice to leave a step out
    assert [line.split(": ", 1)[0] for line in lines[2:5]] == ["   ⭐ plain", "   ⭐ wrapper", "   ⭐ plain Opus 5.5"]
    assert all("covered by reuse" in line and "Running this step" not in line for line in lines[2:5])
    for line, key in zip(lines[2:5], ("sonnet55:plain", "sonnet55:wrapper", "opus55:plain")):
        assert f"`python -m src.bigpilot_reuse --report {key}` writes its tables" in line
    # the claim fix is not in the default steps; its unanswered statements go to one
    #   route: the API by default, or this queue when STEPS names it
    assert lines[5] == (f"   ⭐ + Wrapper (claim fix): not in these steps: its {_pinned()} unanswered big-pilot "
                        "statements are asked on ONE route, the Anthropic API (MODEL=claude-sonnet-5-5-api "
                        "CAP_USD=<cap> bash scripts/run_final_bigpilot_continue_claimfix.sh) or this queue (STEPS with "
                        "wrapper_claimfix)")
    # the steps in order, each with its own driver's tag (the briefs step: its judge's), and the gates of the four
    # whose prompts wait for a probe
    gate = f"logs/{CHAIN}.gate_"
    assert [line for line in lines if line.startswith("== ")] == [
        "== rationale · final_bigpilot_sonnet55_effort_xhigh_rationale_lenient2_run1 · already reported "
        "(2026-10-28T05:00:00Z) · gate there",
        f"== critic · final_bigpilot_sonnet55_effort_xhigh_critic_lenient2_run1 · not reported yet · waits for its gate "
        f"{gate}critic",
        f"== summary_graph · final_bigpilot_sonnet55_summary_graph_lenient2_run1 · not reported yet · waits for its "
        f"gate {gate}summary_graph",
        f"== briefs · {JUDGE_TAG} · not reported yet · waits for its gate {gate}briefs",
    ]
    # no step is covered in part any more, and nothing in the queue asks the wrapper (claim fix)
    stars = [line for i, line in enumerate(lines) if line.startswith("   ⭐ ") and lines[i - 1].startswith("== ")]
    assert stars == [] and "wrapper_claim_fix" not in out.stdout and "--claim-context" not in out.stdout
    # the final driver's runs of both halves of the big pilot
    for step, cond in (("rationale", "ARN"), ("critic", "ACN")):
        assert _section(out.stdout, step).count(
            f"-m src.run --model {CLI} --condition {cond} --sub effort_xhigh --items items/items_final_bigpilot_") == 2
    assert "--item-ids-from <the rationale run's newest scientific predictions>" in _section(out.stdout, "critic")
    graph = _section(out.stdout, "summary_graph")
    assert graph.count("-m src.summary_graph_runners.run_summary_graph_claude_mirror --items items/items_final_bigpilot_") == 2
    assert graph.count("--judges SGD") == 2
    # the briefs step, SEED_STORE= (set, empty): every brief generated, and its judge on the big pilot
    briefs = _section(out.stdout, "briefs")
    stages = [line for line in briefs.splitlines() if " -m src.generate_briefs " in line]
    assert len(stages) == 4 and not any("--seed-store" in line for line in stages) and "seed:" not in briefs
    assert "tag final_bigpilot_sonnet55_briefgen_run1 · store results/briefs/briefs_final_bigpilot_sonnet55_run1.jsonl" in briefs
    assert "EXTRA=--pilot --briefs results/briefs/briefs_final_bigpilot_sonnet55_run1.jsonl BIGPILOT=1 bash <snapshot" in briefs
    assert f"tag {JUDGE_TAG} · " in briefs
    assert not any(name in out.stdout for name in FULL_NAMES), out.stdout


def test_a_seed_store_that_is_not_there_holds_back_the_briefs_step_only(box):
    """The default seed store (the first final-pilot briefs replicate's) can be absent, as in a test sandbox or a copy
    pulled before it was committed. The queue still lists every step with its own driver's tag, the briefs step's
    from its driver's dry run without the seed, and says the briefs step waits; it does not refuse the whole queue."""
    box.bigpilot()
    assert not (box.root / DEFAULT_SEED).exists()
    out = box.run(QUEUE, DRY_RUN="1")                                 # SEED_STORE unset: the default store
    assert out.returncode == 0, out.stdout + out.stderr
    lines = out.stdout.splitlines()
    assert lines[0].endswith(f" · seed store: {DEFAULT_SEED}")
    steps = [line.split(" · ")[:2] for line in lines if line.startswith("== ")]
    assert steps == [["== rationale", "final_bigpilot_sonnet55_effort_xhigh_rationale_lenient2_run1"],
                     ["== critic", "final_bigpilot_sonnet55_effort_xhigh_critic_lenient2_run1"],
                     ["== summary_graph", "final_bigpilot_sonnet55_summary_graph_lenient2_run1"],
                     ["== briefs", JUDGE_TAG]]
    held = lines[lines.index(next(line for line in lines if line.startswith("== briefs · "))) + 1]
    assert held.startswith(f"   ⛔ the seed store {DEFAULT_SEED} cannot seed this run (") and "does not exist" in held
    assert "SEED_STORE= (generate every brief)" in held
    assert [line for line in lines if "⛔" in line] == [held]          # the other steps are not held back
    briefs = _section(out.stdout, "briefs")
    assert briefs.count(" -m src.generate_briefs ") == 4 and "--seed-store" not in briefs


def test_the_cli_briefs_driver_seeds_from_a_store_its_own_model_wrote_and_refuses_any_other(box):
    seed = box.seed_store("briefs_final_pilot_sonnet55_run1.jsonl", _seed_rows(CLI))
    assert seed == DEFAULT_SEED                                       # the store the queue passes unless told otherwise
    out = box.run(BRIEFS, RUN="1", SEED_STORE=seed, DRY_RUN="1")
    assert out.returncode == 0, out.stdout + out.stderr
    assert out.stdout.startswith("tag final_bigpilot_sonnet55_briefgen_run1 · store "
                                 "results/briefs/briefs_final_bigpilot_sonnet55_run1.jsonl · generation cache "
                                 "caches/cache_run1_final_bigpilot_sonnet55_briefgen · judge cache "
                                 "caches/cache_run1_final_bigpilot_sonnet55_effort_xhigh_briefs_lenient2\n")
    stages = [line.strip() for line in out.stdout.splitlines() if " -m src.generate_briefs " in line]
    assert [line.split(":")[0] + ":" + line.split(":")[1].split()[0] for line in stages] == [
        "evidence:scientific", "claim:scientific", "evidence:general", "claim:general"]
    assert [line.split("--items ")[1].split()[0] for line in stages] == [BIG_SCI, BIG_SCI, BIG_GEN, BIG_GEN]
    assert all(line.endswith(f"--workers 5 --seed-store {seed}") and f"--model {CLI} " in line for line in stages)
    assert "--allow-paid" not in out.stdout and "--max-usd" not in out.stdout
    assert (f"  seed: every brief matches: written by {CLI}, evidence at effort_xhigh, claim notes at effort_high, "
            "prompts evidence ") in out.stdout
    judge = out.stdout.split("the judge driver's own dry run:")[1]
    assert f"tag {JUDGE_TAG} · " in judge and " · route claude · paid 0 · workers 5 · prompt lenient + list, condBRN" in judge
    assert judge.count("--items items/items_final_bigpilot_") == 2 and "--seed-store" not in judge
    # a store the same model wrote through the Anthropic API seeds the CLI run too, and says so
    api = box.seed_store("briefs_final_bigpilot_sonnet55api_run9.jsonl", _seed_rows(SONNET))
    out = box.run(BRIEFS, RUN="1", SEED_STORE=api, DRY_RUN="1")
    assert out.returncode == 0, out.stdout + out.stderr
    assert (f"  seed: every brief matches: written by the same model as {CLI}, through another route (allowed"
            ")") in out.stdout
    assert f"  seed: ⚠️ writers: {SONNET} (Anthropic API): 4 ⚠️ " in out.stdout
    # a store another model wrote never seeds it: refused whole, before anything
    other = box.seed_store("briefs_final_bigpilot_opus55api_run9.jsonl", _seed_rows("claude-opus-5-5-api"))
    out = box.run(BRIEFS, RUN="1", SEED_STORE=other, DRY_RUN="1")
    assert out.returncode == 2, out.stdout + out.stderr
    assert f"⛔ 2 brief(s): claim written by claude-opus-5-5-api, not {CLI}" in out.stdout
    assert "SEED_STORE does not match this run's settings. Not starting." in out.stdout and "tag " not in out.stdout


# ═══ The CLI route on a Mac (its own subscription, the repository's data file only) ═══════════════════════════════════

#: the queue line for that route: the data file, the claim fix on the CLI, no 07:00 stop
CLI_LINE = {"NO_0700_STOP": "1", "TEXT_FROM": SELF_CONTAINED,
       "STEPS": "wrapper_claimfix,rationale,critic,summary_graph,briefs"}
RATIONALE = "final_bigpilot_sonnet55_effort_xhigh_rationale_lenient2_run1"
CRITIC = "final_bigpilot_sonnet55_effort_xhigh_critic_lenient2_run1"
GRAPH = "final_bigpilot_sonnet55_summary_graph_lenient2_run1"
BRIEFGEN = "final_bigpilot_sonnet55_briefgen_run1"


def _model_calls(out: str) -> list[str]:
    """Every command line of a dry run that calls a model: src.run, src.generate_briefs and the summary graph's CLI
    runner."""
    return [line.strip() for line in out.splitlines()
            if any(f" -m {m} " in line for m in ("src.run", "src.generate_briefs",
                                                 "src.summary_graph_runners.run_summary_graph_claude_mirror"))]


def test_the_cli_line_hands_the_data_file_to_every_step_and_runs_five_workers_in_each(box):
    """That machine has only the repository (no TRIVIA+ parquet, no CAP markdown), so every step reads the self-contained
    file; every call of every step goes out on 5 workers (the continuation's one src.run, both halves of the rationale,
    the critic, the summary graph and the briefs judge, the four brief stages); the 07:00 stop is off; and the claim
    fix runs here, on the CLI, because STEPS names it."""
    box.bigpilot()
    box.seed_store("briefs_final_pilot_sonnet55_run1.jsonl", _seed_rows(CLI))      # the queue's default seed store
    out = box.run(QUEUE, DRY_RUN="1", **CLI_LINE)
    assert out.returncode == 0, out.stdout + out.stderr
    lines = out.stdout.splitlines()
    assert lines[0] == (f"chain {CHAIN} · {CLI} on the Claude Code CLI · steps: wrapper_claimfix rationale critic "
                        f"summary_graph briefs · seed store: {DEFAULT_SEED}")
    assert lines[1] == f"   texts: {SELF_CONTAINED} · 07:00 stop: off (NO_0700_STOP=1)"
    assert "not in these steps" not in out.stdout                     # the claim fix is one of them now
    tag, cache = _continuation("sonnet55")
    assert [line.split(" · ")[:2] for line in lines if line.startswith("== ")] == [
        ["== wrapper_claimfix", tag], ["== rationale", RATIONALE], ["== critic", CRITIC], ["== summary_graph", GRAPH],
        ["== briefs", JUDGE_TAG]]
    calls = _model_calls(out.stdout)
    assert len(calls) == 1 + 2 + 2 + 2 + 4 + 2, calls
    for line in calls:
        assert re.search(r"--workers 5(\s|$)", line) and f"--text-from {SELF_CONTAINED}" in line, line
        assert f"--model {CLI} " in line, line
    assert "--max-usd" not in out.stdout and "--allow-paid" not in out.stdout   # the subscription bills no dollars
    claimfix = _section(out.stdout, "wrapper_claimfix")
    assert " · route claude · workers 5" in claimfix and f"cache caches/{cache} " in claimfix
    assert f"tables {_continuation_tables('cli')} " in claimfix
    assert claimfix.splitlines()[1].startswith("   ⭐ partly covered by reuse: the paused CLI run of ")
    assert f"--item-ids-from {PIN} " in claimfix and "--claim-context" in claimfix
    for step in ("rationale", "critic", "summary_graph"):
        assert " · route claude · paid 0 · workers 5 · " in _section(out.stdout, step)
    graph = _section(out.stdout, "summary_graph")
    assert graph.count(" -m src.summary_graph_runners.run_summary_graph_claude_mirror ") == 2 and graph.count("--judges SGD") == 2
    briefs = _section(out.stdout, "briefs")
    assert f"BIGPILOT=1 TEXT_FROM={SELF_CONTAINED} bash <snapshot of scripts/run_final_benchmark.sh>" in briefs
    assert briefs.count(" · route claude · paid 0 · workers 5 · prompt lenient + list, condBRN") == 1
    assert not any(name in out.stdout for name in FULL_NAMES), out.stdout


def test_the_summary_graph_on_the_cli_reads_the_data_file_and_nothing_else_moves():
    """The summary graph's CLI runner (src/summary_graph_runners/run_summary_graph_claude_mirror.py)
    takes --text-from, so the final driver hands it TEXT_FROM as it does src.run: the same two lines as without it
    (pinned in tests/test_api_drivers.py), each ending in --text-from. MiMo's runner cannot read the file: still
    refused, before anything starts."""
    env = dict(RUN="9", BIGPILOT="1", MODEL=CLI, SUB="effort_high", MODEL_SLUG="sonnet55", GEN_SUB="effort_medium",
               SUMMARY_GRAPH="1", JUDGES="SGD")
    without, with_file = _dry(**env), _dry(TEXT_FROM=SELF_CONTAINED, **env)
    assert without.returncode == 0 and with_file.returncode == 0, without.stdout + with_file.stdout
    runner = [line for line in with_file.stdout.splitlines() if " -m src.summary_graph_runners.run_summary_graph_claude_mirror " in line]
    before = [line for line in without.stdout.splitlines() if " -m src.summary_graph_runners.run_summary_graph_claude_mirror " in line]
    assert len(runner) == 2 and runner == [line + f" --text-from {SELF_CONTAINED}" for line in before]
    assert _py_in("  scientific: {PY} -u -m src.summary_graph_runners.run_summary_graph_claude_mirror"
                  " --items items/items_final_bigpilot_scientific.jsonl --tag run9") in with_file.stdout
    mimo = _dry(RUN="9", BIGPILOT="1", MODEL="mimo-v2-6-pro", SUB="thinking_on", MODEL_SLUG="mimo_v26pro",
                CAP_USD="2.00", SUMMARY_GRAPH="1", TEXT_FROM=SELF_CONTAINED)
    assert mimo.returncode == 2 and "MiMo's summary-graph runner" in mimo.stdout, mimo.stdout
    assert "cannot read the self-contained" in mimo.stdout and "tag " not in mimo.stdout


def test_the_queue_hands_the_data_file_to_its_summary_graph_step(box):
    """The queue does not refuse summary_graph with TEXT_FROM: the step's own dry run carries it."""
    box.bigpilot()
    out = box.run(QUEUE, DRY_RUN="1", TEXT_FROM=SELF_CONTAINED, STEPS="summary_graph,rationale")
    assert out.returncode == 0, out.stdout + out.stderr
    assert [line.split(" · ")[:2] for line in out.stdout.splitlines() if line.startswith("== ")] == [
        ["== rationale", RATIONALE], ["== summary_graph", GRAPH]]
    graph = _section(out.stdout, "summary_graph")
    lines = [line for line in graph.splitlines() if " -m src.summary_graph_runners.run_summary_graph_claude_mirror " in line]
    assert len(lines) == 2 and all(line.endswith(f"--judges SGD --text-from {SELF_CONTAINED}") for line in lines)
    assert not box.calls()


@pytest.mark.parametrize("steps, expected", [("critic,wrapper_claim_fix", "wrapper_claimfix critic"),
                                             ("briefs rationale", "rationale briefs"),
                                             ("critic", "critic")])
def test_the_queue_runs_the_steps_wanted_in_its_own_order(box, steps, expected):
    """A subset in any order, space- or comma-separated (the full benchmark's queue's spelling of the claim fix too):
    the steps run in the queue's order, the critic after the rationale it reviews."""
    box.bigpilot()
    out = box.run(QUEUE, DRY_RUN="1", SEED_STORE="", STEPS=steps)
    assert out.returncode == 0, out.stdout + out.stderr
    assert f" · steps: {expected} · " in out.stdout.splitlines()[0]
    assert [line.split()[1] for line in out.stdout.splitlines() if line.startswith("== ")] == expected.split()


@pytest.mark.parametrize("env, message", [({"STEPS": "plain"}, "unknown step 'plain'"),
                                          ({"STEPS": ", ,"}, "STEPS names no step"),
                                          ({"NO_0700_STOP": "yes"}, "NO_0700_STOP takes 1"),
                                          ({"OPEN_GATES": "0"}, "OPEN_GATES takes 1")])
def test_the_queue_refuses_what_it_cannot_run(box, env, message):
    out = box.run(QUEUE, DRY_RUN="1", **env)
    assert out.returncode == 2, out.stdout + out.stderr
    assert message in out.stdout and out.stdout.rstrip().endswith("Not starting.") and not box.calls()


def test_open_gates_opens_the_four_gates_in_one_command_while_every_prompt_is_the_probed_one(box):
    """The prompts the gates guard were sent by clean probes, so one command opens all four,
    after checking each is still the prompt sent then. A dry run checks and writes nothing; nothing is ever run."""
    out = box.run(QUEUE, OPEN_GATES="1", DRY_RUN="1")
    assert out.returncode == 0, out.stdout + out.stderr
    assert out.stdout.count("(dry run: nothing written)") == 4 and not list(box.root.glob("logs/*.gate_*"))
    out = box.run(QUEUE, OPEN_GATES="1")
    assert out.returncode == 0, out.stdout + out.stderr
    for step, spec in bigpilot_reuse.PROBED_PROMPTS.items():
        text = box.log(f"{CHAIN}.gate_{step}").read_text(encoding="utf-8")
        assert f" opened with OPEN_GATES=1: {step}: " in text and spec["probe"] in text, text
        assert all(f"{name} prompt {sha}" in text for name, sha in spec["prompts"].items()), text
    out = box.run(QUEUE, OPEN_GATES="1")
    assert out.returncode == 0 and out.stdout.count("its gate is already there") == 4, out.stdout
    assert not box.calls()
    box.bigpilot()                                                    # the queue's dry run sees them
    out = box.run(QUEUE, DRY_RUN="1", SEED_STORE="")
    assert out.stdout.count(" · gate there") == 4, out.stdout


def test_the_gated_prompts_are_the_ones_the_2026_10_14_probes_sent_and_a_moved_one_is_named(monkeypatch, capsys):
    same, lines = bigpilot_reuse.gate_prompts()
    assert same, lines
    assert [line.split(":")[0] for line in lines] == ["rationale", "critic", "summary_graph", "briefs"]
    now = dict(bigpilot_reuse.current_prompts(), ACN="0123456789ab")
    same, lines = bigpilot_reuse.gate_prompts(now)
    assert not same
    assert lines[1] == ("critic: ⛔ the ACN prompt is now 0123456789ab, not the bda899bf9487 the probe sent (probe "
                        "20261014T173703Z_condACN_effort_xhigh, 2026-10-14)")
    assert all("⛔" not in line for i, line in enumerate(lines) if i != 1)
    monkeypatch.setattr(bigpilot_reuse, "current_prompts", lambda: now)
    assert bigpilot_reuse._main(["--gate-prompts"]) == 1
    assert "critic: ⛔ " in capsys.readouterr().out


def test_a_moved_prompt_opens_no_gate(box):
    """The queue opens no gate at all when one prompt moved. The check is the real module's; here a stand-in module put
    first on the box's path reports a moved prompt, as the real one would."""
    stand_in = box.root / "standin" / "src"
    stand_in.mkdir(parents=True)
    (stand_in / "__init__.py").write_text("", encoding="utf-8")
    (stand_in / "bigpilot_reuse.py").write_text(
        "import sys\nprint('critic: the ACN prompt moved')\nsys.exit(1)\n", encoding="utf-8")
    out = box.run(QUEUE, OPEN_GATES="1", PYTHONPATH=str(box.root / "standin"))
    assert out.returncode == 2, out.stdout + out.stderr
    assert "critic: the ACN prompt moved" in out.stdout and "no gate opened" in out.stdout
    assert not list(box.root.glob("logs/*.gate_*"))


def test_the_queue_continues_the_claim_fix_on_the_cli_through_a_snapshot_of_the_continuation(box):
    """STEPS naming wrapper_claimfix: the continuation runs on the CLI (its 451 statements, no dollar cap, 5 workers,
    the data file), checks the three files and reports them once; re-invoked, the reported step is skipped."""
    box.bigpilot()
    box.plan(**{"src.run": [{"cost": 0.0}]})
    env = {"NO_0700_STOP": "1", "TEXT_FROM": SELF_CONTAINED, "STEPS": "wrapper_claimfix", "STEP_POLL_S": "1"}
    out = box.run(QUEUE, **env)
    assert out.returncode == 0, out.stdout + out.stderr
    tag, cache = _continuation("sonnet55")
    assert "no 07:00 stop (NO_0700_STOP=1)" in out.stdout and "wrapper_claimfix DONE and reported" in out.stdout
    assert box.log(f"{tag}.run_final_bigpilot_continue_claimfix_snapshot.sh").is_file()
    [run] = box.calls("src.run")
    assert box.flag(run, "--model") == CLI and box.flag(run, "--workers") == "5"
    assert box.flag(run, "--item-ids-from") == PIN and box.flag(run, "--cache-dir") == cache
    assert box.flag(run, "--text-from") == SELF_CONTAINED and "--max-usd" not in run["argv"]
    [check], [report] = box.calls("src.final_benchmark"), box.calls("src.report")
    assert check["argv"][-1] == "--cut-to-bigpilot" and report["argv"][0] == "--cut"
    assert _continuation_tables("cli") in report["argv"]
    assert f"{CLI} on the Claude Code CLI · seat owner@example.org max · workers 5" in box.progress(tag)
    out = box.run(QUEUE, **env)
    assert out.returncode == 0 and "wrapper_claimfix: already reported" in out.stdout, out.stdout + out.stderr
    assert len(box.calls("src.run")) == 1


@pytest.mark.parametrize("sep", ["/", "\\"], ids=["slashes", "backslashes"])
def test_the_queue_runs_rationale_then_critic_on_a_mac(box, sep):
    """Rationale then critic, the critic's first pass read off the rationale run's newest leg logs whichever separator
    they were printed with, every statement left without a verdict skipped with no call; and macOS's grep, which reads
    GREP_OPTIONS, cannot garble a log line read back (the queue and its drivers clear it)."""
    box.sep = sep
    box.bigpilot()
    _with_mac_grep(box)
    sci = [{"item_id": "s:1", "pred_3class": "supported"}, {"item_id": "s:2", "pred_3class": "refusal"}]
    gen = [{"item_id": "g:1", "pred_3class": "not_mentioned"}, {"item_id": "g:2", "pred_3class": "time_limit"}]
    box.plan(**{"src.run": [{"rows": sci}, {"rows": gen}, {}, {}]})
    gates = box.run(QUEUE, OPEN_GATES="1")
    assert gates.returncode == 0, gates.stdout + gates.stderr
    out = box.run(QUEUE, NO_0700_STOP="1", TEXT_FROM=SELF_CONTAINED, STEPS="critic rationale",
                  GREP_OPTIONS="--color=always", STEP_POLL_S="1")
    assert out.returncode == 0, out.stdout + out.stderr
    runs = box.calls("src.run")
    assert [box.flag(c, "--condition") for c in runs] == ["ARN", "ARN", "ACN", "ACN"]       # rationale first
    for c in runs:
        assert box.flag(c, "--workers") == "5" and box.flag(c, "--text-from") == SELF_CONTAINED
    for c in runs[2:]:
        first = box.flag(c, "--item-ids-from")
        assert first.startswith("results/predictions/predictions_") and (box.root / first).is_file(), first
        assert {c["argv"][i + 1] for i, a in enumerate(c["argv"]) if a == "--skip-item"} == {"s:2", "g:2"}
    assert "rationale DONE and reported" in out.stdout and "critic DONE and reported" in out.stdout
    assert "REPORTED" in box.progress(CRITIC)


def test_the_queue_keeps_the_07_00_stop_without_the_switch(box):
    """Unset, as by default: the chain says when it will stop; the switch is the only way to turn the stop off."""
    box.bigpilot()
    box.plan(**{"src.run": [{"cost": 0.0}]})
    out = box.run(QUEUE, TEXT_FROM=SELF_CONTAINED, STEPS="wrapper_claimfix", STEP_POLL_S="1")
    assert out.returncode == 0, out.stdout + out.stderr
    assert re.search(r"stops by \d{4}-\d\d-\d\d 07:00 German \(no runs after 07:00\)", out.stdout), out.stdout
    assert "NO_0700_STOP" not in out.stdout


def test_the_posix_stop_takes_the_whole_process_tree():
    """At 07:00 the queue stops a running step with all its processes: taskkill on Windows; elsewhere every process
    under the step (pgrep -P), deepest first, so no claude call keeps running orphaned."""
    if shutil.which("pgrep") is None:
        pytest.skip("no pgrep here (Git Bash): the Windows branch is taskkill")
    text = (REPO / "scripts" / QUEUE).read_text(encoding="utf-8")
    kill_tree = re.search(r"^kill_tree \(\) \{.*?^\}\n", text, flags=re.S | re.M).group(0)
    script = kill_tree + "\n".join([
        "bash -c 'sleep 60 & sleep 60 & wait' &",
        "parent=$!",
        "sleep 1",
        "children=$(pgrep -P \"$parent\" | tr '\\n' ' ')",
        "[ -n \"$children\" ] || echo \"no children found\"",
        "kill_tree \"$parent\"",
        "wait \"$parent\" 2>/dev/null",                  # reap it: a zombie still answers kill -0
        "sleep 1",
        "for p in $parent $children; do if kill -0 \"$p\" 2>/dev/null; then echo \"alive $p\"; fi; done",
        "echo done", ""])
    out = subprocess.run([BASH, "-c", script], capture_output=True, text=True, timeout=60)
    assert out.stdout.strip().endswith("done") and "alive" not in out.stdout, out.stdout + out.stderr
    assert "no children found" not in out.stdout, out.stdout


# ── one route per configuration ────────────────────────────────────────────────────────────────────────────────────

def test_the_queue_refuses_a_configuration_started_on_the_api(box):
    box.bigpilot()
    logs = box.root / "logs"
    logs.mkdir()
    (logs / "final_bigpilot_sonnet55api_effort_xhigh_rationale_lenient2_run1.started").write_text("x\n", encoding="utf-8")
    out = box.run(QUEUE, DRY_RUN="1", SEED_STORE="", STEPS="rationale,critic")
    assert out.returncode == 2, out.stdout + out.stderr
    assert ("⛔ rationale: this configuration was started on the Anthropic API "
            "(logs/final_bigpilot_sonnet55api_effort_xhigh_rationale_lenient2_run1.*)") in out.stdout
    assert "critic:" not in out.stdout and "== " not in out.stdout
    out = box.run(QUEUE, DRY_RUN="1", SEED_STORE="", STEPS="critic")         # another configuration: free to run here
    assert out.returncode == 0, out.stdout + out.stderr
    # the briefs: the API run's generation counts as started too
    (logs / "final_bigpilot_sonnet55api_briefgen_run1.started").write_text("x\n", encoding="utf-8")
    out = box.run(QUEUE, DRY_RUN="1", SEED_STORE="", STEPS="briefs")
    assert out.returncode == 2 and "⛔ briefs: this configuration was started on the Anthropic API" in out.stdout


def test_files_written_before_a_driver_decided_anything_do_not_count_as_started(box):
    """A grid or queue writes a step's snapshot and driver log before its driver has decided anything; a driver that
    then refuses (a seed store that does not match, a data file that is not there) has asked nothing, so those two files
    block nothing on the other route. Only a run's `.started` marker or a leg log does."""
    box.bigpilot()
    logs = box.root / "logs"
    logs.mkdir()
    api_rationale = "final_bigpilot_sonnet55api_effort_xhigh_rationale_lenient2_run1"
    (logs / f"{api_rationale}.driver.log").write_text("refused\n", encoding="utf-8")
    (logs / f"{api_rationale}.run_final_benchmark_snapshot.sh").write_text("x\n", encoding="utf-8")
    (logs / "final_bigpilot_sonnet55api_briefgen_run1.driver.log").write_text("refused\n", encoding="utf-8")
    out = box.run(QUEUE, DRY_RUN="1", SEED_STORE="", STEPS="rationale,briefs")
    assert out.returncode == 0, out.stdout + out.stderr
    api_tag, _ = _continuation("sonnet55api")
    (logs / f"{api_tag}.driver.log").write_text("NOT STARTING: the data file is missing\n", encoding="utf-8")
    (logs / f"{api_tag}.run_final_bigpilot_continue_claimfix_snapshot.sh").write_text("x\n", encoding="utf-8")
    out = box.run("run_final_bigpilot_continue_claimfix.sh", MODEL=CLI, DRY_RUN="1")
    assert out.returncode == 0, out.stdout + out.stderr
    # a leg log is a run that began: refused
    (logs / f"{api_rationale}.scientific.leg_20261030T000000Z.log").write_text("x\n", encoding="utf-8")
    out = box.run(QUEUE, DRY_RUN="1", SEED_STORE="", STEPS="rationale")
    assert out.returncode == 2 and "⛔ rationale: this configuration was started on the Anthropic API" in out.stdout


def _queue_in_background(box, **env):
    """The queue started as a person at a terminal starts it (a process of its own, Ctrl+C not ignored), its output in a file."""
    out = (box.root / "queue.out").open("w", encoding="utf-8")
    proc = subprocess.Popen([BASH, str(box.root / "scripts" / QUEUE)], cwd=box.root, env=box.env(**env),
                            stdout=out, stderr=subprocess.STDOUT)
    return proc, out


def _wait_for(path, seconds=90):
    import time
    for _ in range(seconds * 10):
        if path.exists() and path.read_text(encoding="utf-8").strip():
            return path.read_text(encoding="utf-8").strip()
        time.sleep(0.1)
    raise AssertionError(f"{path} never appeared")


def _bash_ok(command: str) -> bool:
    return subprocess.run([BASH, "-c", command], capture_output=True, text=True, timeout=30).returncode == 0


#: a stand-in for the final driver: its dry run names a step's tag; its real run starts a long child and waits on it.
#: The child is Python, as a real step's is (src.run, and the claude calls under it): on Windows a native program stays
#: in the step's process tree, which is what the queue's stop takes down there (an MSYS `sleep` would leave it)
_STANDIN_DRIVER = """set -u
if [ -n "${DRY_RUN:-}" ]; then
  echo "tag final_bigpilot_sonnet55_effort_xhigh_rationale_lenient2_run1 · cache caches/x · route claude · workers 5"
  exit 0
fi
cd "$(dirname "$0")/.." 2>/dev/null || cd .
"$FAKE_REAL_PY" -c "import time; time.sleep(120)" &
echo $! > logs/standin_child.pid
wait
"""


def test_ctrl_c_stops_the_running_configuration_and_its_calls(tmp_path):
    """The queue runs a step in the background (so the 07:00 clock can watch it), and a script's background command
    ignores Ctrl+C: without a trap, Ctrl+C would end the queue while the step's driver and its calls ran on. The queue
    traps it and stops the step with every process under it, then exits 130."""
    from tests.test_api_drivers import Box
    standin = tmp_path / "standin_final.sh"
    standin.write_text(_STANDIN_DRIVER, encoding="utf-8", newline="\n")
    box = Box(tmp_path / "box", drivers={"run_final_benchmark.sh": standin})
    (box.root / "logs").mkdir()
    (box.root / "logs" / f"{CHAIN}.gate_rationale").write_text("probe clean\n", encoding="utf-8")
    proc, out = _queue_in_background(box, NO_0700_STOP="1", STEPS="rationale", STEP_POLL_S="1")
    try:
        child = _wait_for(box.root / "logs" / "standin_child.pid")
        queue = _wait_for(box.root / "logs" / f"{CHAIN}.pid")
        assert _bash_ok(f"kill -0 {child}"), "the step's long child is not running"
        assert _bash_ok(f"kill -INT {queue}")                          # what Ctrl+C sends the queue
        assert proc.wait(timeout=60) == 130
    finally:
        if proc.poll() is None:
            proc.kill()
        out.close()
    import time
    for _ in range(50):
        if not _bash_ok(f"kill -0 {child}"):
            break
        time.sleep(0.2)
    assert not _bash_ok(f"kill -0 {child}"), "the step's child outlived Ctrl+C"
    text = (box.root / "queue.out").read_text(encoding="utf-8")
    assert "interrupted: stopping the running step and its calls" in text, text
    assert not (box.root / "logs" / f"{CHAIN}.pid").exists()


def test_a_configuration_started_on_the_api_while_the_queue_waits_is_refused_when_its_turn_comes(box):
    """The one-route check is made again right before each step starts: here the API run of the rationale began while
    the queue waited for that step's gate. The step is refused with no call and the line ends with exit code 2."""
    box.bigpilot()
    proc, out = _queue_in_background(box, NO_0700_STOP="1", TEXT_FROM=SELF_CONTAINED, STEPS="rationale",
                                     GATE_POLL_S="1", STEP_POLL_S="1")
    try:
        _wait_for(box.root / "logs" / f"{CHAIN}.pid")                 # past the check made when the line started
        (box.root / "logs" / "final_bigpilot_sonnet55api_effort_xhigh_rationale_lenient2_run1.started").write_text(
            "x\n", encoding="utf-8")
        (box.root / "logs" / f"{CHAIN}.gate_rationale").write_text("probe clean\n", encoding="utf-8")
        assert proc.wait(timeout=120) == 2
    finally:
        if proc.poll() is None:
            proc.kill()
        out.close()
    text = (box.root / "queue.out").read_text(encoding="utf-8")
    assert "⛔ rationale: this configuration was started on the Anthropic API" in text and "NOT started here" in text
    assert not box.calls("src.run"), text


def test_an_already_running_queue_names_the_pid_file_to_delete(box):
    box.bigpilot()
    logs = box.root / "logs"
    logs.mkdir()
    holder = subprocess.Popen([BASH, "-c", f"echo $$ > logs/{CHAIN}.pid; sleep 60"], cwd=box.root)
    try:
        _wait_for(logs / f"{CHAIN}.pid")
        out = box.run(QUEUE, NO_0700_STOP="1", TEXT_FROM=SELF_CONTAINED, STEPS="rationale")
    finally:
        holder.kill()
    assert out.returncode == 5, out.stdout + out.stderr
    assert "this chain is already running" in out.stdout
    assert f"delete logs/{CHAIN}.pid and run the same line again" in out.stdout


def test_the_api_continuation_ends_with_its_spend_and_never_reads_the_accounts_limit_as_its_cap(box):
    """Its progress file ends, as every API run's does, with `spend on this run: $… of the $… cap`. And the account's
    own limit (the organisation's monthly cap) is not this run's cap: a higher CAP_USD cannot lift it, so it is an
    ordinary stop, not exit 3 with "raise CAP_USD"."""
    box.bigpilot()
    box.plan(**{"src.run": [{"cost": 1.25}]})
    out = box.run("run_final_bigpilot_continue_claimfix.sh", MODEL=SONNET, CAP_USD="15")
    assert out.returncode == 0, out.stdout + out.stderr
    tag, _ = _continuation("sonnet55api")
    assert "spend on this run: $1.250000 of the $15 cap" in box.progress(tag), box.progress(tag)
    other = box.__class__(box.root.parent / "box2")
    other.bigpilot()
    other.plan(**{"src.run": [{"account_cap": True}]})
    out = other.run("run_final_bigpilot_continue_claimfix.sh", MODEL=SONNET, CAP_USD="15")
    assert out.returncode == 1, out.stdout + out.stderr
    assert "cap was reached" not in other.progress(tag) and "STOPPED: the continuation ended with exit 1" in other.progress(tag)


def test_the_final_driver_never_reads_the_accounts_limit_as_its_cap(box):
    box.plan(**{"src.run": [{"account_cap": True}]})
    out = box.run("run_final_benchmark.sh", RUN="9", MODEL=SONNET, SUB="effort_high", MODEL_SLUG="sonnet55api",
                  CAP_USD="10", BIGPILOT="1")
    assert out.returncode == 1, out.stdout + out.stderr
    progress = box.progress("final_bigpilot_sonnet55api_effort_high_lenient2_run9")
    assert "SPEND CAP reached" not in progress and "STOPPED after" in progress, progress


def test_the_api_grid_refuses_a_configuration_started_on_the_cli(box):
    box.bigpilot()
    logs = box.root / "logs"
    logs.mkdir()
    (logs / "final_bigpilot_sonnet55_effort_xhigh_critic_lenient2_run1.started").write_text("x\n", encoding="utf-8")
    env = {"RUN": "1", "MODEL": SONNET, "MODEL_SLUG": "sonnet55api", "CAP_USD": "20", "BIGPILOT": "1",
           "STEPS": "rationale critic", "DRY_RUN": "1"}
    out = box.run("run_final_four_api_grid.sh", **env)
    assert out.returncode == 2, out.stdout + out.stderr
    assert ("⛔ critic: this configuration was started on the Claude Code CLI "
            "(logs/final_bigpilot_sonnet55_effort_xhigh_critic_lenient2_run1.*)") in out.stdout
    assert "rationale:" not in out.stdout
    out = box.run("run_final_four_api_grid.sh", **{**env, "STEPS": "rationale"})
    assert out.returncode == 0, out.stdout + out.stderr
    # GPT-6 Luna has no CLI route: never refused for it
    out = box.run("run_final_four_api_grid.sh", **{**env, "MODEL": "gpt-6-luna", "MODEL_SLUG": "luna", "STEPS": "critic"})
    assert out.returncode == 0, out.stdout + out.stderr


@pytest.mark.parametrize("started, model", [("sonnet55api", CLI), ("sonnet55", SONNET)])
def test_the_continuation_refuses_a_route_the_other_one_started(box, started, model):
    box.bigpilot()
    logs = box.root / "logs"
    logs.mkdir()
    tag, _ = _continuation(started)
    (logs / f"{tag}.general.leg_20261030T000000Z.log").write_text("x\n", encoding="utf-8")
    env = {"MODEL": model, "DRY_RUN": "1"}
    if model == SONNET:
        env["CAP_USD"] = "10"
    out = box.run("run_final_bigpilot_continue_claimfix.sh", **env)
    assert out.returncode == 2, out.stdout + out.stderr
    assert f"this configuration was continued on the other route (logs/{tag}.general.leg_*.log)" in out.stdout


# ── the CLI briefs driver on a Mac ──────────────────────────────────────────────────────────────────────────────────

def test_the_cli_briefs_driver_runs_on_a_mac_from_the_data_file(box):
    """Every brief stage and the judge read the self-contained file, on 5 workers; macOS's '._' files in the caches are
    not counted as answers (they would break both one-to-one checks); GREP_OPTIONS cannot garble the judge's check."""
    box.bigpilot()
    _with_mac_grep(box)
    for cache in ("cache_run1_final_bigpilot_sonnet55_briefgen",
                  "cache_run1_final_bigpilot_sonnet55_effort_xhigh_briefs_lenient2"):
        (box.root / "caches" / cache / "00").mkdir(parents=True)
        (box.root / "caches" / cache / "00" / "._kold.json").write_bytes(b"\x00\x05\x16\x07\xff\xfe")
    box.plan(**{"src.generate_briefs": [{"appledouble": True}] * 4, "src.run": [{"appledouble": True}] * 2})
    out = box.run(BRIEFS, RUN="1", SEED_STORE="", TEXT_FROM=SELF_CONTAINED, GREP_OPTIONS="-n")
    assert out.returncode == 0, out.stdout + out.stderr
    gens, runs = box.calls("src.generate_briefs"), box.calls("src.run")
    assert len(gens) == 4 and len(runs) == 2
    for c in gens + runs:
        assert box.flag(c, "--text-from") == SELF_CONTAINED and box.flag(c, "--workers") == "5", c["argv"]
        assert box.flag(c, "--model") == CLI
    progress = box.progress(BRIEFGEN)
    assert "generation cache caches/cache_run1_final_bigpilot_sonnet55_briefgen: 8 entries" in progress, progress
    assert "RUN 1 DONE: judge cache one to one" in progress, progress


def test_a_cli_briefs_run_refuses_a_data_file_that_is_not_there(box):
    out = box.run(BRIEFS, RUN="1", SEED_STORE="", TEXT_FROM="data/nothing_here.jsonl")
    assert out.returncode == 2 and "TEXT_FROM=data/nothing_here.jsonl is not a file. Not starting." in out.stdout
    assert not box.calls()
