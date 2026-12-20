"""The big pilot's reused answers: which configurations need no new call on it, and how their tables are made.

The paper reports the big pilot (``items/items_final_bigpilot_*``, 479 + 491 statements, every one a
verbatim row of the final matched benchmark). Existing answers are reused and only the rest is asked:

* plain Sonnet 5.5, plain Opus 5.5 and Sonnet 5.5 + Wrapper are their full-benchmark Claude Code CLI runs cut to the big
  pilot's 970 statements by item id, with no call (``REUSED``);
* Sonnet 5.5 + Wrapper (claim fix) keeps the answers of its paused CLI run (all 1,956 scientific statements and 179
  general ones); a continuation asks only the big-pilot statements it left, on whichever route is used
  (``CLAIMFIX``, ``scripts/run_final_bigpilot_continue_claimfix.sh``);
* Sonnet 5.5's briefs run is seeded from a final-pilot brief store where every setting matches (``src.generate_briefs
  --seed-store``), on either route: the stores were written through the Claude Code CLI, and the same model through
  another route counts as the same writer; every other configuration runs fresh.

This module names those runs in one place: the comparisons registry (``analysis.final_benchmark_main``), the drivers'
dry runs (``--covers``) and the cut reports (``--report``) read them from here. A cut is checked, never assumed:
every big-pilot statement must have exactly one row in the run's files (a refusal row counts as present), and nothing
is written into ``results/predictions/`` (every file there resolves to its own manifest); the tables' T9 names the runs
the answers were cut from.

It also names the probes the big pilot's Claude Code CLI queue reuses (``PROBED_PROMPTS``): each gated step
of ``scripts/run_final_bigpilot_sonnet55_grid_run1.sh`` sends a prompt that a clean two-statement probe sent on
2026-10-14 for the full benchmark's queue, so its gate may be opened with no new probe (``OPEN_GATES=1``) while every
prompt is still that one (``--gate-prompts``).

    python -m src.bigpilot_reuse --list                                   # what reuse covers, per configuration
    python -m src.bigpilot_reuse --covers claude-sonnet-5-5-api plain     # a driver's dry-run line, or nothing
    python -m src.bigpilot_reuse --report sonnet55:plain --dry-run        # the check and the report command
    python -m src.bigpilot_reuse --report sonnet55:plain                  # check the cut, write its tables
    python -m src.bigpilot_reuse --claimfix-pin [--dry-run]               # the continuation's 451 ids, written once
    python -m src.bigpilot_reuse --gate-prompts                           # the gated prompts = the probed ones? (exit 1: no)

Makes no API call.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any, Final, Mapping

from src.paths import FINAL_BIGPILOT_ITEMS

__all__ = ["CLAIMFIX", "MODEL_OF", "PROBED_PROMPTS", "REUSED", "STEP_KEYS", "claimfix_split", "covers",
           "current_prompts", "gate_prompts", "report"]

ROOT: Final[Path] = Path(__file__).resolve().parents[1]
PREDICTIONS: Final[Path] = Path("results/predictions")

#: "<model>:<configuration>" (``analysis.final_benchmark_main``'s keys) -> the full-benchmark Claude Code CLI run whose
#: answers serve that configuration on the big pilot, cut by item id; read off each run's T9.md
#: (``results/full_benchmarks_run/.../tables_*_final_four_*_run1/T9.md``). ``tables``: where its cut report goes.
#: ``reasked``: runs (made on the big pilot) that asked again the statements this run refused; their answers
#: replace those refusals in the cut report and in the comparisons (``src.reask``). Plain Sonnet 5.5's two big-pilot
#: CovidQA refusals were asked again and answered. Opus 5.5's seven were asked again too
#: (``20261030T121930Z_condAN_effort_high``) and refused again, so it fills nothing and is not declared.
REUSED: Final[dict[str, dict[str, Any]]] = {
    "sonnet55:plain": {
        "name": "plain Sonnet 5.5", "model": "claude-sonnet-5-5-cc",
        "run_ids": ("20261014T040709Z_condAN_effort_high", "20261014T042818Z_condAN_effort_high"),
        "reasked": ("20261030T121924Z_condAN_effort_high",),
        "from_tables": "results/full_benchmarks_run/raw_llm/tables_effort_high_lenient2_final_four_sonnet55_run1",
        "tables": "results/full_final_bigpilot_runs/raw_llm/tables_effort_high_lenient2_final_bigpilot_sonnet55_run1_cut",
    },
    "opus55:plain": {
        "name": "plain Opus 5.5", "model": "claude-opus-5-5-cc",
        "run_ids": ("20261013T235118Z_condAN_effort_high", "20261014T040201Z_condAN_effort_high"),
        "from_tables": "results/full_benchmarks_run/raw_llm/tables_effort_high_lenient2_final_four_opus55_run1",
        "tables": "results/full_final_bigpilot_runs/raw_llm/tables_effort_high_lenient2_final_bigpilot_opus55_run1_cut",
    },
    "sonnet55:wrapper": {
        "name": "Sonnet 5.5 + Wrapper", "model": "claude-sonnet-5-5-cc",
        "run_ids": ("20261015T013154Z_condRC_effort_high", "20261015T035201Z_condRC_effort_high"),
        "from_tables": "results/full_benchmarks_run/llm_with_wrapper/tables_refchecker_joint5_effort_high_final_four_sonnet55_run1",
        "tables": ("results/full_final_bigpilot_runs/llm_with_wrapper/"
                   "tables_refchecker_joint5_effort_high_final_bigpilot_sonnet55_run1_cut"),
    },
}
#: The paused claim-fix run: Sonnet 5.5 + Wrapper (claim fix) on the Claude Code CLI, stopped by the queue's 07:00
#: stop with every scientific statement and 179 general ones answered. Its answers are kept; a continuation asks the
#: rest of the big pilot (``scripts/run_final_bigpilot_continue_claimfix.sh``, on the CLI or the Anthropic API).
CLAIMFIX: Final[dict[str, Any]] = {
    "key": "sonnet55:wrapper_claim_fix", "name": "Sonnet 5.5 + Wrapper (claim fix)", "model": "claude-sonnet-5-5-cc",
    "run_ids": ("20261015T040127Z_condRC_effort_high", "20261015T044639Z_condRC_effort_high"),
}
#: a model key -> its name in the comparisons registry
MODEL_OF: Final[dict[str, str]] = {"claude-sonnet-5-5-cc": "sonnet55", "claude-sonnet-5-5-api": "sonnet55",
                                   "claude-opus-5-5-cc": "opus55", "claude-opus-5-5-api": "opus55",
                                   "gpt-6-luna": "luna"}
#: a driver's step name (the API grid's and the CLI queue's spellings) -> the registry's configuration
STEP_KEYS: Final[dict[str, str]] = {"plain": "plain", "wrapper": "wrapper", "wrapper_claimfix": "wrapper_claim_fix",
                                    "wrapper_claim_fix": "wrapper_claim_fix", "rationale": "rationale",
                                    "critic": "critic", "summary_graph": "summary_graph_doc", "briefs": "briefs"}


def _predictions(run_id: str) -> Path:
    return PREDICTIONS / f"predictions_{run_id}.jsonl"


def _ids(path: Path) -> list[str]:
    return [json.loads(line)["item_id"] for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]


def claimfix_split() -> dict[str, Any]:
    """The big pilot's statements the paused claim-fix run answered, and the general ones it left (to ask), from its
    two files and the frozen big-pilot files. Stops if a scientific statement is missing: the CLI answered them all."""
    from src import final_benchmark as FB

    big = FB.bigpilot_items()
    sci_rows, gen_rows = (_ids(ROOT / _predictions(r)) for r in CLAIMFIX["run_ids"])
    sci_ids = [r["item_id"] for r in big["scientific"]]
    gen_ids = [r["item_id"] for r in big["general"]]
    missing_sci = sorted(set(sci_ids) - set(sci_rows))
    if missing_sci:
        raise SystemExit(f"⛔ the paused claim-fix run has no row for {len(missing_sci)} big-pilot scientific "
                         f"statement(s) (first: {missing_sci[:3]}): its scientific half was meant to be complete")
    answered_gen = set(gen_rows)
    return {"answered_scientific": len(sci_ids), "answered_general": sum(1 for i in gen_ids if i in answered_gen),
            "to_ask": [i for i in gen_ids if i not in answered_gen]}


#: the general statements the paused claim-fix run left on the big pilot: ids only (committable), written once
CLAIMFIX_PIN: Final[Path] = Path("results/subsets/claimfix_bigpilot_continuation_ids_general.jsonl")


def claimfix_pin(path: Path = CLAIMFIX_PIN, *, write: bool = True) -> tuple[int, str]:
    """``(statements to ask, state)``: the continuation's pin file against a fresh computation (``claimfix_split``).
    Written once when ``write``; afterwards it must match, so a changed input stops the run instead of shifting it.
    ``state`` is ``"written"``, ``"matches"`` or ``"absent"`` (``write=False``: a dry run writes nothing)."""
    todo = claimfix_split()["to_ask"]
    body = "".join(json.dumps({"item_id": i}) + "\n" for i in todo)
    full = ROOT / path
    if full.exists():
        if full.read_text(encoding="utf-8") != body:
            raise SystemExit(f"⛔ {path} no longer matches the paused claim-fix run's answers ({len(todo)} general "
                             "statements to ask now): stop and ask")
        return len(todo), "matches"
    if not write:
        return len(todo), "absent"
    full.parent.mkdir(parents=True, exist_ok=True)
    full.write_text(body, encoding="utf-8", newline="\n")
    return len(todo), "written"


def covers(model: str, step: str) -> str | None:
    """One line for a driver's dry run on the big pilot: what reuse already covers of ``step`` for ``model``, or None
    when it covers nothing. It never decides to skip anything: the line says what a run of the step would re-ask."""
    model_name, config = MODEL_OF.get(model), STEP_KEYS.get(step)
    if model_name is None or config is None:
        return None
    key = f"{model_name}:{config}"
    if key in REUSED:
        spec = REUSED[key]
        return (f"covered by reuse: {spec['name']}'s full run on the Claude Code CLI ("
                + " + ".join(f"`{r}`" for r in spec["run_ids"]) + "), cut to the big pilot's 970 statements with no "
                f"call; `python -m src.bigpilot_reuse --report {key}` writes its tables. Running this step asks all "
                "970 again on this route: leave it out of STEPS unless a fresh run is wanted.")
    if key == CLAIMFIX["key"]:
        split = claimfix_split()
        return (f"partly covered by reuse: the paused CLI run of {CLAIMFIX['name']} answered "
                f"{split['answered_scientific'] + split['answered_general']:,} of the big pilot's 970 statements "
                f"(every scientific one and {split['answered_general']} general); this step asks only the other "
                f"{len(split['to_ask']):,}, on this route (scripts/run_final_bigpilot_continue_claimfix.sh), and "
                "reports both parts together with the route mix.")
    if key == "sonnet55:briefs" and model.endswith("-api"):
        # a seed across routes is allowed
        return ("partly covered by reuse if seeded: with SEED_STORE set to a final-pilot brief store "
                "(results/briefs/briefs_final_pilot_sonnet55_run<1-3>.jsonl), the briefs it holds are copied in, not "
                "generated. They were written by the same model through the Claude Code CLI (claude-sonnet-5-5-cc), "
                "so the run then mixes two routes at the brief stage and its T9 says so. Without SEED_STORE every "
                "brief is generated here.")
    return None


#: The prompts the big pilot's CLI queue gates guard (scripts/run_final_bigpilot_sonnet55_grid_run1.sh: a
#: gated step waits for logs/<chain>.gate_<step>). Each step's prompts are those a clean two-statement probe (one CAP
#: answer with pictures + one ClimateCheck statement) sent through the Claude Code CLI on 2026-10-14 for the full
#: benchmark's queue, read off that queue's gate files (logs/final_four_sonnet55_grid_run1.gate_<step>):
#: step -> the probe, and {prompt name: the first 12 hex of the prompt_sha256 it sent}.
PROBED_PROMPTS: Final[dict[str, dict[str, Any]]] = {
    "rationale": {"probe": "20261014T173540Z_condARN_effort_xhigh", "prompts": {"ARN": "94d9bef68a09"}},
    "critic": {"probe": "20261014T173703Z_condACN_effort_xhigh", "prompts": {"ACN": "bda899bf9487"}},
    "summary_graph": {"probe": "cache_probe_run1_final_four_sonnet55_summary_graph_lenient2",
                      "prompts": {"graph": "d556bd8bf703", "SGD": "c87f225eae05"}},
    "briefs": {"probe": "20261014T174231Z_condBRN_effort_xhigh", "prompts": {"BRN": "43185ec7ed88"}},
}


def current_prompts() -> dict[str, str]:
    """The prompts the gated steps send now (first 12 hex of each prompt_sha256): the three judges' prompt files
    (conditions ARN, ACN, BRN) and the summary graph's lenient kit (its graph prompt and its graph + document judge)."""
    from src.prompting import load_prompt_set
    from src.summary_graph.kit import load_kit

    kit = load_kit(lenient=True)
    now = {condition: load_prompt_set(condition).prompt_sha256[:12] for condition in ("ARN", "ACN", "BRN")}
    now["graph"] = kit.prompts[3][:12]
    now["SGD"] = kit.sgd.prompt_sha256[:12]
    return now


def gate_prompts(now: Mapping[str, str] | None = None) -> tuple[bool, list[str]]:
    """``(every gated step still sends the prompts its 2026-10-14 probe sent, one line per step)``. A step whose
    prompt moved gets a warning line naming both hashes; its gate must not be opened without a new probe."""
    now = dict(current_prompts() if now is None else now)
    same, lines = True, []
    for step, spec in PROBED_PROMPTS.items():
        moved = [f"the {name} prompt is now {now.get(name, '?')}, not the {sha} the probe sent"
                 for name, sha in spec["prompts"].items() if now.get(name) != sha]
        if moved:
            same = False
            lines.append(f"{step}: ⛔ " + "; ".join(moved) + f" (probe {spec['probe']}, 2026-10-14)")
        else:
            lines.append(f"{step}: " + ", ".join(f"{name} prompt {sha}" for name, sha in spec["prompts"].items())
                         + f", as the probe {spec['probe']} sent "
                         + ("them" if len(spec["prompts"]) > 1 else "it") + " on 2026-10-14")
    return same, lines


def report(key: str, *, dry_run: bool = False, force: bool = False) -> int:
    """Check one reused run's cut and write its tables (both versions and T9) into its ``tables`` folder."""
    from src import final_benchmark as FB
    from src.report import build_all_tables

    spec = REUSED[key]
    preds = [_predictions(r) for r in spec["run_ids"]]
    reask = [_predictions(r) for r in spec.get("reasked", ())]      # the declared re-asks
    problems, lines = FB.check_run(preds, None, cut_to="bigpilot")
    print("\n".join(lines))
    for problem in problems:
        print(f"⛔ {problem}")
    if problems:
        print("NOT REPORTED: the cut does not hold every big-pilot statement once (stop and ask)")
        return 1
    command = ("python -m src.report --cut "
               + " ".join(f"--items {FINAL_BIGPILOT_ITEMS[h].as_posix()} --predictions {p.as_posix()}"
                          for h, p in zip(FB.ARMS, preds))
               + "".join(f" --reask {p.as_posix()}" for p in reask)
               + f" --tables-dir {spec['tables']}" + (" --force" if force else ""))
    print(f"{spec['name']}: {command}")
    if dry_run:
        print("(dry run: nothing written)")
        return 0
    try:
        written = build_all_tables(sources=list(zip(FINAL_BIGPILOT_ITEMS.values(), preds)),
                                   tables_dir=Path(spec["tables"]), manifest_dir=Path("manifest"), force=force,
                                   cut=True, reask=reask)
    except FileExistsError as exc:
        print(f"⛔ {exc}")
        return 1
    print(f"wrote {len(written)} tables into {spec['tables']}")
    return 0


def _main(argv: list[str] | None = None) -> int:
    for stream in (sys.stdout, sys.stderr):
        if hasattr(stream, "reconfigure"):
            stream.reconfigure(encoding="utf-8", errors="replace")
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--list", action="store_true", help="what reuse covers, per configuration")
    mode.add_argument("--covers", nargs=2, metavar=("MODEL", "STEP"),
                      help="the dry-run line for one model and step (prints nothing when reuse covers nothing)")
    mode.add_argument("--report", choices=sorted(REUSED), help="check one reused run's cut and write its tables")
    mode.add_argument("--claimfix-pin", action="store_true",
                      help=f"the claim-fix continuation's pin file ({CLAIMFIX_PIN.as_posix()}): written once, then "
                           "checked against a fresh computation (with --dry-run: checked, never written)")
    mode.add_argument("--gate-prompts", action="store_true",
                      help="does every gated step of the big pilot's CLI queue still send the prompts its 2026-10-14 "
                           "probe sent? One line per step; exit 1 when one does not")
    parser.add_argument("--dry-run", action="store_true", help="with --report: check and print, write nothing")
    parser.add_argument("--force", action="store_true", help="with --report: overwrite tables already written")
    args = parser.parse_args(argv)
    if args.gate_prompts:
        same, lines = gate_prompts()
        print("\n".join(lines))
        return 0 if same else 1
    if args.claimfix_pin:
        n, state = claimfix_pin(write=not args.dry_run)
        print(f"to ask: {n} general statements of the big pilot (pin {CLAIMFIX_PIN.as_posix()}: {state})")
        return 0
    if args.covers:
        line = covers(*args.covers)
        if line:
            print(line)
        return 0
    if args.report:
        return report(args.report, dry_run=args.dry_run, force=args.force)
    for key, spec in REUSED.items():
        print(f"{key}: {spec['name']} = " + " + ".join(spec["run_ids"]) + f" cut to the big pilot -> {spec['tables']}")
        if spec.get("reasked"):
            print("  refusals asked again: " + " + ".join(spec["reasked"]))
    split = claimfix_split()
    print(f"{CLAIMFIX['key']}: {CLAIMFIX['name']} = " + " + ".join(CLAIMFIX["run_ids"])
          + f" (paused): {split['answered_scientific']} scientific + {split['answered_general']} general answered, "
            f"{len(split['to_ask'])} general to ask (scripts/run_final_bigpilot_continue_claimfix.sh)")
    print("sonnet55:briefs: seeded from a final-pilot brief store on the Claude Code CLI route "
          "(scripts/run_final_bigpilot_briefs.sh SEED_STORE=...), or on the Anthropic API from the same store, "
          "written through the CLI (scripts/run_final_four_api_briefs.sh SEED_STORE=...); every other "
          "configuration runs fresh")
    return 0


if __name__ == "__main__":
    raise SystemExit(_main())
