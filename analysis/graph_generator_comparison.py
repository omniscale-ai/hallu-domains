"""Four graph generators over the same document, and the judge verdicts each produced.

The purpose: generate the same graph with four generator configurations, judge each one
with Sonnet at effort high and at effort xhigh, and compare the results, to narrow the
four generator configurations down to two.

**What this cannot do, and it is the first thing to read.** With one item, eight
verdicts cannot rank four generators on accuracy. Each cell of the verdict matrix is a
single draw from a route this project had not measured a flip rate on (the measured rate
was Nemotron's 8.1%; no Claude model had one), so a cell that differs from its neighbour may
be the generator, the judge's effort, or re-ask noise, and nothing here separates them.
**No bootstrap, no confidence interval, no McNemar** is computed, at any n this module
is given: a number with an interval around it reads as a result, and this is a probe.

**And the item set is biased by construction.** These items come from
`analysis/graph_error_subset.py`, which selects items the raw Sonnet baseline got wrong.
The baseline therefore scores **0/N on them by construction**: there is no regression to
observe and every "correct" cell is a recovery, never an improvement over a fair
comparison. `analysis/sonnet_error_subset.py` records the same trap for the Opus probe.

### What it can do, and what the decision should actually rest on

Two things are measured rather than sampled, and both are per-generator properties that
do not need n to be meaningful:

* **Graph quality**: concepts, links, connected components, the share of links that are
  `negated` (stated negatives are the whole point of the approach), the
  declared-`inferred` share, `supplementary` definitions, grounding, and every ERROR and
  WARN `src/graph/validate.py` raises. Severities are reported separately and **never
  summed**, exactly as the validator does it.
* **Cost**: generation wall clock, prompt and completion tokens, and whether the CLI's
  agent loop fired (it re-emits the answer). Including the **yield**: the share of the
  completion tokens that ended up as stored graph. A generator that spends 130,000 output tokens to store
  4,000 tokens of graph is spending 97% of them on deliberation.

Note: the cost figures are the CLI's own usage numbers. They are **not** a price under
the project's API cost method and must not be quoted as one.
"""

from __future__ import annotations

import argparse
import json
from collections import Counter
from pathlib import Path
from typing import Any

from src.artifacts import configure_console
from src.graph.store import GraphStore
from src.graph.validate import ERROR, WARN, validate_graph

DEFAULT_STORE = Path("results/graphs/graphs_errors1_multigen.jsonl")
DEFAULT_ITEMS = Path("items/items_pilot.jsonl")
MANIFEST_DIR = Path("manifest")
PREDICTIONS_DIR = Path("results/predictions")

#: Rough characters per token, used only to turn stored graph characters into a
#: comparable token figure for the yield line. An approximation, and labelled as one
#: wherever it is printed: the exact count would need `count_tokens`, which is
#: first-party only and does not cover this route.
CHARS_PER_TOKEN = 3.5


#: The three scoreable verdicts. Anything else (`parse_failure`, or condition
#: `UN`'s declared `unsure`) is not scored, and is never counted wrong. Spelled out to
#: match this module's independence from `src`; pinned against `src.schema.GOLD_3CLASS`
#: by `tests/test_condition_unsure.py`.
_GOLD_LABELS: tuple[str, ...] = ("supported", "contradicted", "not_mentioned")


def read_jsonl(path: Path) -> list[dict[str, Any]]:
    return [json.loads(line) for line in
            path.read_text(encoding="utf-8").splitlines() if line.strip()]


def generation_runs() -> dict[tuple[str, str], dict[str, Any]]:
    """Every graph-generation manifest, keyed by the generator it ran as.

    A generation manifest is identified by ``graphs.role == "generation"``, never by
    its run id: a judgement run under condition ``GR`` shares the id shape and carries
    ``role: "scored"`` instead.

    **Keyed on the run's own ``model_key``/``sub_condition``, never on
    ``graphs.generators_after``.** That field reports what the store holds after the run,
    not what the run produced, so on a shared store every generation run claims every
    generator already in it, and the newest would take credit for its predecessors'
    wall clock and tokens. Measured once: the 4.0-minute ``effort_high`` run
    claimed the 20.6-minute ``effort_xhigh`` graph, and the cost table silently reported
    both at 4.0 minutes. A generation run writes exactly one configuration, and its own
    two fields say which.
    """
    out: dict[tuple[str, str], dict[str, Any]] = {}
    if not MANIFEST_DIR.exists():
        return out
    for path in sorted(MANIFEST_DIR.glob("*_condGR_*.json")):
        try:
            m = json.loads(path.read_text(encoding="utf-8"))
        except json.JSONDecodeError:
            continue
        graphs = m.get("graphs") or {}
        if graphs.get("role") != "generation":
            continue
        model_key, arm = m.get("model_key"), m.get("sub_condition")
        if not (model_key and arm):
            continue
        key = (str(model_key), str(arm))
        prev = out.get(key)
        # Newest wins, so a re-generation supersedes rather than accumulating.
        if prev is None or m.get("started_utc", "") > prev.get("started_utc", ""):
            out[key] = m
    return out


def elapsed_seconds(manifest: dict[str, Any]) -> float | None:
    from datetime import datetime

    started, finished = manifest.get("started_utc"), manifest.get("finished_utc")
    if not (started and finished):
        return None
    return (datetime.fromisoformat(finished)
            - datetime.fromisoformat(started)).total_seconds()


def profile_generator(records: list[Any], sources: dict[str, str],
                      manifest: dict[str, Any] | None) -> dict[str, Any]:
    """Everything measurable about one generator's output, without needing n."""
    reports = [validate_graph(r.graph, key=r.example_item_id,
                              source=sources.get(r.source_sha256)) for r in records]
    graph_chars = sum(len(r.rendered()) for r in records)
    source_chars = sum(r.source_chars for r in records)
    polarity: Counter[str] = Counter()
    basis: Counter[str] = Counter()
    defsource: Counter[str] = Counter()
    for rep in reports:
        polarity.update(rep.measurements.get("polarity_distribution") or {})
        basis.update(rep.measurements.get("basis_distribution") or {})
        defsource.update(rep.measurements.get("definition_source_distribution") or {})
    n_links = sum(len(r.graph.get("links") or []) for r in records)
    n_concepts = sum(len(r.graph.get("concepts") or []) for r in records)

    completion = sum(r.completion_tokens or 0 for r in records)
    graph_tokens_approx = graph_chars / CHARS_PER_TOKEN
    out: dict[str, Any] = {
        "n_graphs": len(records),
        "n_concepts": n_concepts,
        "n_links": n_links,
        "links_per_concept": round(n_links / n_concepts, 3) if n_concepts else None,
        "n_components": sum(rep.measurements.get("n_components") or 0
                            for rep in reports),
        "graph_chars": graph_chars,
        "source_chars": source_chars,
        "graph_over_source": (round(graph_chars / source_chars, 2)
                              if source_chars else None),
        # ERROR and WARN are counted separately and never summed: the validator's
        # own rule. A structural ERROR and a prose-ceiling WARN are different facts.
        "n_errors": sum(len(rep.of(ERROR)) for rep in reports),
        "n_warnings": sum(len(rep.of(WARN)) for rep in reports),
        "checks": dict(sorted(Counter(
            f"{f.severity}:{f.check}" for rep in reports
            for f in rep.findings).items())),
        "polarity": dict(sorted(polarity.items())),
        "basis": dict(sorted(basis.items())),
        "definition_source": dict(sorted(defsource.items())),
        # A link the document denies is the single behaviour the
        # whole approach exists for, so its share is a headline, not a footnote.
        "negated_links": polarity.get("negated", 0),
        "negated_share": (round(polarity.get("negated", 0) / n_links, 4)
                          if n_links else None),
        "inferred_share": (round(basis.get("inferred", 0) / n_links, 4)
                           if n_links else None),
        "prompt_tokens": sum(r.prompt_tokens or 0 for r in records),
        "completion_tokens": completion,
        # How much of what it generated survived as graph. The rest is thinking and,
        # where the CLI's agent loop fired, re-emission.
        "graph_tokens_approx": round(graph_tokens_approx),
        "yield_share_approx": (round(graph_tokens_approx / completion, 4)
                               if completion else None),
    }
    if manifest is not None:
        out["run_id"] = manifest.get("run_id")
        out["elapsed_s"] = elapsed_seconds(manifest)
        graphs = manifest.get("graphs") or {}
        out["n_looped_calls"] = graphs.get("n_looped_calls")
        out["n_empty_retries"] = graphs.get("n_empty_retries")
        out["n_failed"] = graphs.get("n_failed")
        usage = (manifest.get("cli_usage") or {}).get("fresh") or {}
        out["side_model_tokens"] = usage.get("side_model_tokens")
    return out


def verdict_cells(predictions: list[Path]) -> list[dict[str, Any]]:
    """One row per (generator, judge arm, item), read off the committed runs.

    The generator is read from ``graphs.graph_model_key`` / ``graph_sub_condition``,
    never inferred from the run's own model and arm: the generator and the judge can
    differ, and inferring would silently mislabel exactly the comparison this module
    exists for.
    """
    cells: list[dict[str, Any]] = []
    #: Every supplied run must have been judged under one judge prompt. The judge
    #: wording was revised once (the supplementary-definition rule),
    #: which moved `prompt_sha256` and left eight verdicts on disk under the old
    #: hash. A matrix that blended runs from both wordings would attribute a
    #: difference to the generator that was actually the prompt.
    judge_hashes: dict[str, str] = {}
    for path in predictions:
        run_id = path.stem.replace("predictions_", "")
        manifest_path = MANIFEST_DIR / f"{run_id}.json"
        if not manifest_path.exists():
            raise SystemExit(
                f"ABORT: {path.name} names run {run_id}, but {manifest_path} is absent. "
                f"The generator is read off the manifest and cannot be guessed.")
        m = json.loads(manifest_path.read_text(encoding="utf-8"))
        graphs = m.get("graphs") or {}
        gen_model = graphs.get("graph_model_key")
        gen_arm = graphs.get("graph_sub_condition")
        judge_hashes[run_id] = str(m.get("prompt_sha256") or "")
        if gen_model is None or gen_arm is None:
            raise SystemExit(
                f"ABORT: {manifest_path.name} carries no graph_model_key/"
                f"graph_sub_condition. It predates the manifests that record the graph generator, so which generator it judged "
                f"cannot be established from it. Re-run it, or say so explicitly.")
        for row in read_jsonl(path):
            cells.append({
                "generator": f"{gen_model}/{gen_arm}",
                "judge_model": m.get("model") or "",
                "judge_arm": m.get("sub_condition") or "",
                "run_id": run_id,
                "item_id": row["item_id"],
                "gold_3class": row.get("gold_3class"),
                "pred_3class": row.get("pred_3class"),
                # None, not False, when the judge never scored the item:
                # a declared `unsure` and a parse failure are both "not scored", and
                # gold is never either of them, so a bare equality counts both wrong.
                "correct": (None if row.get("pred_3class") not in _GOLD_LABELS
                            else row.get("pred_3class") == row.get("gold_3class")),
                "parse_status": row.get("parse_status"),
                "graph_fingerprint": row.get("graph_fingerprint"),
                "graph_chars": row.get("graph_chars"),
                "judge_prompt_sha256": judge_hashes[run_id],
            })
    distinct = sorted(set(judge_hashes.values()))
    if len(distinct) > 1:
        by_hash = {h: sorted(r for r, v in judge_hashes.items() if v == h)
                   for h in distinct}
        nl = chr(10)
        raise SystemExit(
            "ABORT: the supplied runs were judged under DIFFERENT judge prompts, so "
            "their verdicts are not comparable cell to cell:" + nl
            + nl.join(f"  {h[:12]}...  {runs}" for h, runs in by_hash.items())
            + nl + "Supply runs from one wording only.")
    return cells


CAVEAT = (
    "CAVEAT, and it governs every number below:\n"
    "  1. Every item here is one the raw Sonnet baseline got WRONG, so the baseline\n"
    "     scores 0/N on this set BY CONSTRUCTION. There is no regression to observe;\n"
    "     a correct cell is a RECOVERY, not an improvement in a fair comparison.\n"
    "  2. At small n a verdict matrix CANNOT rank generators on accuracy. No verdict\n"
    "     flip rate has ever been measured on any Claude model, so a cell that differs\n"
    "     from its neighbour may be the generator, the judge's effort, or re-ask noise.\n"
    "  3. No bootstrap, interval or significance test is computed here, deliberately.\n"
    "  4. Decide on GRAPH QUALITY and COST, which are per-generator properties that do\n"
    "     not need n. The verdicts are a smoke test.\n")


def render(profiles: dict[str, dict[str, Any]], cells: list[dict[str, Any]]) -> str:
    lines: list[str] = ["# Graph generators compared", "", CAVEAT, ""]
    order = sorted(profiles)

    lines += ["## Cost", "",
              "| generator | wall clock | prompt tok | completion tok | graph tok (approx) "
              "| yield | looped |", "|---|---:|---:|---:|---:|---:|---:|"]
    for key in order:
        p = profiles[key]
        el = p.get("elapsed_s")
        clock = f"{el / 60:.1f} min" if el else "n/a"
        y = p.get("yield_share_approx")
        yield_txt = f"{y:.1%}" if y else "n/a"
        lines.append(
            f"| `{key}` | {clock} | {p['prompt_tokens']:,} | "
            f"{p['completion_tokens']:,} | ~{p['graph_tokens_approx']:,} | "
            f"{yield_txt} | {p.get('n_looped_calls', 'n/a')} |")
    lines += ["", "⚠️ The token figures are the CLI's own usage numbers, not a price "
                  "under the API cost method. 'graph tok' is characters/3.5, an "
                  "approximation.", ""]

    lines += ["## Graph shape and quality", "",
              "| generator | concepts | links | l/c | comps | graph/source | negated | "
              "inferred | ERROR | WARN |", "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|"]
    for key in order:
        p = profiles[key]
        lines.append(
            f"| `{key}` | {p['n_concepts']} | {p['n_links']} | "
            f"{p['links_per_concept']} | {p['n_components']} | "
            f"{p['graph_over_source']}x | "
            f"{p['negated_links']} ({p['negated_share']:.0%}) | "
            f"{p['inferred_share']:.0%} | {p['n_errors']} | {p['n_warnings']} |")
    lines += ["", "⛔ ERROR and WARN are separate facts and are never summed. ERROR is "
                  "structural; WARN is a prose ceiling or a suspicious shape. The "
                  "validator is a reporter, not a gate — nothing was dropped.", ""]

    if cells:
        judges = sorted({(c["judge_model"], c["judge_arm"]) for c in cells})
        lines += ["## Verdicts", "",
                  # The model as well as the arm: since two judge models can share
                  # an arm name, an arm-only header would print two identical columns
                  # and silently invite them to be read as one.
                  "| generator | " + " | ".join(
                      f"judge {m.replace('claude-', '').replace('-5-cc', '')} {a}"
                      for m, a in judges)
                  + " |", "|---|" + "---|" * len(judges)]
        for key in order:
            row = [f"| `{key}` "]
            for judge in judges:
                got = [c for c in cells
                       if c["generator"] == key
                       and (c["judge_model"], c["judge_arm"]) == judge]
                if not got:
                    row.append("| — ")
                    continue
                n_ok = sum(1 for c in got if c["correct"] is True)
                # The denominator is the cells that were scored. Leaving an
                # abstention in it renders a judge that declined to answer as one that
                # answered wrongly, and at `n_ok == 0` the ❌ mark below would call a
                # generator a total failure on the strength of it.
                n_scored = sum(1 for c in got if c["correct"] is not None)
                n_skipped = len(got) - n_scored
                detail = (f"{got[0]['pred_3class']}" if len(got) == 1
                          else f"{n_ok}/{n_scored}" if n_scored
                          else "—")
                if n_skipped:
                    detail += f" (+{n_skipped} unscored)"
                mark = ("" if not n_scored
                        else "✅" if n_ok == n_scored
                        else "❌" if n_ok == 0 else "")
                row.append(f"| {detail} {mark} ")
            lines.append("".join(row) + "|")
        golds = sorted({c["gold_3class"] for c in cells})
        lines += ["", f"gold: {', '.join(golds)} · "
                      f"items: {len({c['item_id'] for c in cells})} · "
                      f"cells: {len(cells)}", ""]
    else:
        lines += ["## Verdicts", "",
                  "No GR predictions were supplied, so no verdict matrix was built. "
                  "That is a reported gap, not a pass.", ""]

    lines += ["## Findings by check", ""]
    for key in order:
        checks = profiles[key]["checks"]
        lines.append(f"- `{key}`: " + (", ".join(f"{k} x{v}" for k, v in checks.items())
                                        or "no findings"))
    return "\n".join(lines) + "\n"


def main(argv: list[str] | None = None) -> int:
    configure_console()
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--store", type=Path, default=DEFAULT_STORE)
    parser.add_argument("--items", type=Path, default=DEFAULT_ITEMS,
                        help="hydrated for grounding; without it the grounding and "
                             "negation checks are SKIPPED, not passed")
    parser.add_argument("--predictions", type=Path, action="append", default=[],
                        help="a GR predictions file; repeatable")
    parser.add_argument("--md-out", type=Path, default=None)
    parser.add_argument("--json-out", type=Path, default=None)
    args = parser.parse_args(argv)

    store = GraphStore(args.store).load()
    if not len(store):
        print(f"ABORT: {args.store} holds no graphs.")
        return 1

    sources: dict[str, str] = {}
    if args.items and args.items.exists():
        from src.graph.store import source_sha256
        from src.graph.prompts import document_input
        from src.hydrate import hydrate

        wanted = {r.example_item_id for r in store.records()}
        items = [i for i in read_jsonl(args.items) if i["item_id"] in wanted]
        for item in hydrate(items):
            doc = document_input(item)
            sources[source_sha256(doc)] = doc.document
    else:
        print(f"⚠️ {args.items} absent — grounding and negation checks SKIPPED, "
              f"not passed")

    by_gen: dict[str, list[Any]] = {}
    for record in store.records():
        by_gen.setdefault(f"{record.model_key}/{record.sub_condition}",
                          []).append(record)
    runs = generation_runs()
    profiles = {
        key: profile_generator(records, sources,
                               runs.get(tuple(key.split("/", 1))))  # type: ignore[arg-type]
        for key, records in by_gen.items()
    }
    cells = verdict_cells(args.predictions)

    text = render(profiles, cells)
    print(text)
    if args.md_out:
        args.md_out.parent.mkdir(parents=True, exist_ok=True)
        args.md_out.write_text(text, encoding="utf-8")
        print(f"wrote {args.md_out}")
    if args.json_out:
        args.json_out.parent.mkdir(parents=True, exist_ok=True)
        args.json_out.write_text(json.dumps(
            {"store": str(args.store), "caveat": CAVEAT.splitlines(),
             "generators": profiles, "verdict_cells": cells},
            indent=2, sort_keys=True), encoding="utf-8")
        print(f"wrote {args.json_out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
