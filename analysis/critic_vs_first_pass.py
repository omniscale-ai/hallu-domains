"""What the second pass did to the first pass's verdicts: condition AC vs AR.

    python -m analysis.critic_vs_first_pass

Condition `AC` is shown one `AR` run's verdict and audit record for an item and decides
whether that verdict was right. This module answers the only question that makes the arm
worth its calls: **did reviewing help, and is the change bigger than noise?**

Important: the critic is not an independent second opinion, and no number here may be
read as one. It read the first pass's own argument before deciding, so its judgement is
anchored on that argument by construction: two agreeing passes are one line of reasoning
seen twice, not two. An independent second opinion is a *different* experiment (condition
`A` or `AR` re-run on the same items, shown nothing), and it has not been run. Every table
this module emits carries the caveat in its own text so a pasted table cannot lose it.

## The four numbers, and why the 2x2 comes before the accuracy

Aggregate accuracy moving by a point tells you almost nothing here, because a critic can
reach it two ways that call for opposite responses:

* **fixed** — first pass wrong, critic right. The arm working.
* **broke** — first pass right, critic wrong. The arm's cost, and the one an accuracy
  delta hides completely when it happens to cancel.

So the 2x2 (`agreed_right`, `agreed_wrong`, `fixed`, `broke`) is reported first and the
net change is derived from it, never the reverse.

## The two intervals: the same pair `analysis.replicate_delta_ci` reports, and why

`score.delta_with_ci` resamples the two sides' clusters **independently**, which is
correct for two different item sets and wrong for one item set judged twice. This is one
item set judged twice. Both interval designs are imported from
:mod:`analysis.replicate_delta_ci` rather than re-implemented, because a second copy of a
bootstrap is a second place for it to drift:

1. **`cluster_ci`** — one cluster draw per iteration applied to *both* passes (the bootstrap's unit
   is the `cluster_id`, unchanged). The interval to quote next to a delta.
2. **`conditional_ci`** — item set fixed, only the items whose verdict moved resampled.
   Answers "re-run the critic on *these* items; how far does it drift?"
3. **Exact McNemar** on the discordant counts, for exact-match metrics only. Balanced
   accuracy is not a mean of per-item correctness, so its `b`/`c`/`p` are `None` rather
   than a fabricated table.

`delta = critic - first_pass` throughout, so a positive number means the second pass
scored higher.

## The overturn breakdown: the number that says whether it is criticising at all

A critic that overturns at a flat rate whatever the first pass said, and whatever the
first pass had actually got right, is applying a constant rather than reviewing anything.
Two splits test that directly, and both are here: overturn rate by the first pass's own
stated `confidence`, and overturn rate by whether the first pass was in fact right.

Alongside them sits `blind_reference`: what the **same number of overturns**, placed at
random and resolved at random, would have scored. A critic that overturns 20 items and
nets what chance nets from 20 overturns has selected nothing. It is a null model, not a
significance test: no interval is attached to it and none should be.

Note: the gold label is used freely in this module and **only** in this module. It runs after
every call is made; the critic's own prompt never contained it (see `src.critic`'s
projection, and `test_the_gold_label_cannot_reach_the_prompt`).

Makes no API call; reads committed predictions and item files only.
"""

from __future__ import annotations

import argparse
import json
import logging
from collections import Counter
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, Final, Sequence

import numpy as np

from analysis.replicate_delta_ci import (
    METRICS, _DECOMPOSABLE, _codes, _matrix, _project, conditional_delta_ci,
    load_predictions, mcnemar_exact_two_sided, paired_cluster_delta_ci,
)
from src.artifacts import configure_console, read_items
from src.schema import GOLD_3CLASS
from src.score import BOOTSTRAP_RESAMPLES, SCOPES, SEED, Interval

logger = logging.getLogger(__name__)

__all__ = [
    "CriticCell",
    "compare",
    "overturn_breakdown",
    "render",
    "two_by_two",
]

PILOT_ITEMS: Final[Path] = Path("items/items_pilot.jsonl")

_LABELS: Final[tuple[str, ...]] = tuple(GOLD_3CLASS)

#: Benchmarks reported separately, plus the pool. ``pooled`` is last because the per-
#: benchmark split is the point of the study and the pool is the summary of it.
_BENCHMARKS: Final[tuple[str, ...]] = ("climatecheck", "triviaplus", "pooled")

#: No S2 (it dropped every statement whose gold is not_mentioned); S3 is the headline.
_SCOPE_NAME: Final[dict[str, str]] = {
    "S1": "S1 binary, all classes",
    "S3": "S3 native 3-class (headline)",
}


# ---------------------------------------------------------------------------------
# pairing
# ---------------------------------------------------------------------------------
def _verdict(record: dict[str, Any] | None) -> str | None:
    """The 3-class verdict, or ``None`` when the run did not score this item.

    A `parse_failure`, a `client_error` and a missing row are all "not scored" (missing data,
    never a label), so the item cannot enter a paired comparison.

    So is a declared `unsure` (condition UN's fourth verdict): correctly, since there is
    no verdict to pair, but for a different reason, and this function cannot say which.
    Neither `AR` nor `AC` can produce one (their tools carry the three values), so
    nothing here is reachable today; a future `UN`-vs-`UN` pairing must count the two separately, the way
    `analysis.replicate_delta_ci.compare` does with `declared_unsure`.

    Note: this is a deliberate duplicate of `replicate_delta_ci._verdict` rather than an
    import, noted so a fix to one is not assumed to have reached the other.
    """
    if record is None:
        return None
    pred = record.get("pred_3class")
    return pred if pred in _LABELS else None


def _paired_rows(
    items_path: Path, first_pass_path: Path, critic_path: Path
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    """The items **both** passes scored, plus what was excluded and why.

    Also verifies the critic really reviewed *this* first pass rather than another one.
    Every critic row records `critic_first_pass_run_id` and `critic_prior_verdict`; both
    are checked against the file being compared. Without that check a table could pair a
    critic run against the wrong `AR` run and read as a clean result, and this endpoint
    is non-deterministic, so several `AR` runs of the same arm genuinely exist.
    """
    items = {row["item_id"]: row for row in read_items(items_path)}
    first = load_predictions(first_pass_path)
    critic = load_predictions(critic_path)

    expected_run_id = first_pass_path.stem[len("predictions_"):]
    seen_run_ids = {row.get("critic_first_pass_run_id") for row in critic.values()}
    seen_run_ids.discard(None)
    if seen_run_ids and seen_run_ids != {expected_run_id}:
        raise ValueError(
            f"the critic rows say they reviewed {sorted(seen_run_ids)} but "
            f"{critic_path.name} is being compared against {expected_run_id!r}. Pairing "
            f"a critic run against the wrong first pass would read as a clean result."
        )

    rows: list[dict[str, Any]] = []
    excluded = Counter()
    mismatched: list[str] = []
    for item_id, critic_row in critic.items():
        if item_id not in items:
            raise ValueError(f"{critic_path}: {item_id!r} is not in {items_path}")
        stated = critic_row.get("critic_prior_verdict")
        actual = (first.get(item_id) or {}).get("pred_3class")
        if stated is not None and actual is not None and stated != actual:
            mismatched.append(item_id)
        before, after = _verdict(first.get(item_id)), _verdict(critic_row)
        if before is None and after is None:
            excluded["neither_scored"] += 1
        elif before is None:
            excluded["first_pass_only_unscored"] += 1
        elif after is None:
            excluded["critic_only_unscored"] += 1
        else:
            rows.append({
                "item_id": item_id,
                "benchmark": items[item_id]["benchmark"],
                "cluster_id": items[item_id]["cluster_id"],
                "gold_3class": items[item_id]["gold_3class"],
                "first_pass": before,
                "critic": after,
                "prior_confidence": critic_row.get("critic_prior_confidence"),
                "said_prior_correct": critic_row.get("critic_said_prior_correct"),
                "self_consistent": critic_row.get("critic_self_consistent"),
                "n_tool_use_blocks": critic_row.get("critic_n_tool_use_blocks"),
            })
    if mismatched:
        raise ValueError(
            f"{len(mismatched)} critic row(s) record a prior verdict that disagrees with "
            f"{first_pass_path.name} — the two files describe different runs. "
            f"First: {mismatched[:3]}"
        )
    rows.sort(key=lambda r: r["item_id"])
    return rows, {
        "n_first_pass_rows": len(first),
        "n_critic_rows": len(critic),
        "n_paired": len(rows),
        **{k: int(v) for k, v in excluded.items()},
    }


# ---------------------------------------------------------------------------------
# the 2x2, and the overturn breakdown
# ---------------------------------------------------------------------------------
def two_by_two(rows: Sequence[dict[str, Any]]) -> dict[str, Any]:
    """The four cells the whole arm exists to produce, on the native 3-class label.

    Reported before any accuracy figure, because ``fixed`` and ``broke`` can cancel
    into a delta of zero while describing two very different arms.
    """
    cells = Counter()
    for row in rows:
        was = row["first_pass"] == row["gold_3class"]
        now = row["critic"] == row["gold_3class"]
        cells[(was, now)] += 1
    fixed, broke = cells[(False, True)], cells[(True, False)]
    n = len(rows)
    return {
        "n": n,
        "agreed_right": cells[(True, True)],
        "agreed_wrong": cells[(False, False)],
        "fixed": fixed,
        "broke": broke,
        "net": fixed - broke,
        "first_pass_correct": cells[(True, True)] + cells[(True, False)],
        "critic_correct": cells[(True, True)] + cells[(False, True)],
        # Exact two-sided McNemar on the discordant cells: the paired test for a change
        # in a mean of per-item correctness.
        "mcnemar_p": mcnemar_exact_two_sided(broke, fixed),
    }


def _blind_reference(rows: Sequence[dict[str, Any]]) -> dict[str, Any]:
    """What the same number of overturns would net if placed and resolved at random.

    The null the overturn splits are read against. An overturn landing on a randomly
    chosen item breaks it with probability *q* (the first pass's accuracy) and, when it
    lands on a wrong item, picks the correct label with probability 1/2: the two labels
    the first pass did not choose are equally available.

    **A null model, not a significance test.** It has no interval and must never be
    given one; its job is to say whether the critic *selected* which verdicts to
    overturn, which no aggregate accuracy figure answers.
    """
    n = len(rows)
    if not n:
        return {"n_overturned": 0, "expected_fixed": float("nan"),
                "expected_broke": float("nan"), "expected_net": float("nan")}
    overturned = sum(1 for r in rows if r["critic"] != r["first_pass"])
    q = sum(1 for r in rows if r["first_pass"] == r["gold_3class"]) / n
    expected_fixed = overturned * (1 - q) * 0.5
    expected_broke = overturned * q
    return {
        "n_overturned": overturned,
        "first_pass_accuracy": q,
        "expected_fixed": expected_fixed,
        "expected_broke": expected_broke,
        "expected_net": expected_fixed - expected_broke,
    }


def overturn_breakdown(rows: Sequence[dict[str, Any]]) -> dict[str, Any]:
    """How often the critic overturned, split every way that could expose a flat rate."""
    n = len(rows)
    overturned = [r for r in rows if r["critic"] != r["first_pass"]]

    def _split(key, values) -> dict[str, dict[str, Any]]:
        out: dict[str, dict[str, Any]] = {}
        for value in values:
            bucket = [r for r in rows if key(r) == value]
            if bucket:
                flips = sum(1 for r in bucket if r["critic"] != r["first_pass"])
                out[str(value)] = {"n": len(bucket), "overturned": flips,
                                   "rate": flips / len(bucket)}
        return out

    return {
        "n": n,
        "n_overturned": len(overturned),
        "rate": len(overturned) / n if n else float("nan"),
        "by_prior_confidence": _split(
            lambda r: r["prior_confidence"], ("high", "medium", "low", None)),
        "by_first_pass_was_right": _split(
            lambda r: r["first_pass"] == r["gold_3class"], (True, False)),
        "by_prior_verdict": _split(lambda r: r["first_pass"], _LABELS),
        # Where the overturns went. Counts only.
        "transitions": dict(Counter(f"{r['first_pass']}->{r['critic']}"
                                    for r in overturned)),
        # Its own line, never folded into the overturn rate. The label is always the
        # answer; a run where the boolean disagrees with it often is a run whose booleans
        # should not be believed.
        "boolean_disagrees_with_label": sum(
            1 for r in rows if r["self_consistent"] is False),
        "boolean_not_emitted": sum(
            1 for r in rows if r["said_prior_correct"] is None),
        "blind_reference": _blind_reference(rows),
        # The Claude CLI's agent-loop signal (tool_use blocks per turn), carried through so a
        # cost regression is visible here too.
        "tool_use_blocks": dict(sorted(
            Counter(r["n_tool_use_blocks"] for r in rows).items(),
            key=lambda kv: (kv[0] is None, kv[0]))),
    }


# ---------------------------------------------------------------------------------
# one cell of the report
# ---------------------------------------------------------------------------------
@dataclass(frozen=True)
class CriticCell:
    """One (benchmark, scope, metric) comparison of the first pass against the critic."""

    benchmark: str
    scope: str
    metric: str
    n: int
    n_clusters: int
    point_first_pass: float
    point_critic: float
    delta: float
    cluster_ci: Interval
    conditional_ci: Interval
    b_first_pass_right: int | None
    c_critic_right: int | None
    mcnemar_p: float | None

    def to_dict(self) -> dict[str, Any]:
        out = asdict(self)
        out["cluster_ci"] = asdict(self.cluster_ci)
        out["conditional_ci"] = asdict(self.conditional_ci)
        return out


def _cell(
    *, benchmark: str, scope: str, metric_name: str,
    gold: Sequence[str], pred_a: Sequence[str], pred_b: Sequence[str],
    clusters: Sequence[str], labels: Sequence[str],
    resamples: int, seed: int, alpha: float,
) -> CriticCell:
    metric = METRICS[metric_name]
    n_labels = len(labels)
    gold_c, a_c, b_c = (_codes(gold, labels), _codes(pred_a, labels),
                        _codes(pred_b, labels))
    point_a = metric(_matrix(gold_c, a_c, n_labels))
    point_b = metric(_matrix(gold_c, b_c, n_labels))

    b_count = c_count = None
    p_value = None
    if metric_name in _DECOMPOSABLE:
        right_a = gold_c == a_c
        right_b = gold_c == b_c
        b_count = int(np.sum(right_a & ~right_b))
        c_count = int(np.sum(~right_a & right_b))
        p_value = mcnemar_exact_two_sided(b_count, c_count)

    return CriticCell(
        benchmark=benchmark, scope=scope, metric=metric_name,
        n=len(gold), n_clusters=len(set(clusters)),
        point_first_pass=point_a, point_critic=point_b, delta=point_b - point_a,
        cluster_ci=paired_cluster_delta_ci(
            gold, pred_a, pred_b, clusters, labels, metric,
            resamples=resamples, seed=seed, alpha=alpha),
        conditional_ci=conditional_delta_ci(
            gold, pred_a, pred_b, labels, metric,
            resamples=resamples, seed=seed, alpha=alpha),
        b_first_pass_right=b_count, c_critic_right=c_count, mcnemar_p=p_value,
    )


# ---------------------------------------------------------------------------------
# the public entry point
# ---------------------------------------------------------------------------------
def compare(
    *,
    first_pass: Path,
    critic: Path,
    items_path: Path = PILOT_ITEMS,
    resamples: int = BOOTSTRAP_RESAMPLES,
    seed: int = SEED,
    alpha: float = 0.05,
) -> dict[str, Any]:
    """Everything :func:`render` needs, as a JSON-serialisable dict. No printing."""
    rows, pairing = _paired_rows(items_path, first_pass, critic)
    if not rows:
        raise ValueError(
            f"no item was scored by BOTH {first_pass.name} and {critic.name}; there is "
            f"nothing to compare"
        )

    per_benchmark: dict[str, Any] = {}
    cells: list[CriticCell] = []
    for benchmark in _BENCHMARKS:
        subset = rows if benchmark == "pooled" else [
            r for r in rows if r["benchmark"] == benchmark]
        if not subset:
            logger.warning("no paired items for benchmark %s — skipped", benchmark)
            continue
        per_benchmark[benchmark] = {
            "two_by_two": two_by_two(subset),
            "overturn": overturn_breakdown(subset),
        }
        for scope in SCOPES:
            gold, pred_a, labels, clusters = _project(
                [(r["gold_3class"], r["first_pass"]) for r in subset],
                [r["cluster_id"] for r in subset], scope)
            _, pred_b, _, _ = _project(
                [(r["gold_3class"], r["critic"]) for r in subset],
                [r["cluster_id"] for r in subset], scope)
            for metric_name in METRICS:
                cells.append(_cell(
                    benchmark=benchmark, scope=scope, metric_name=metric_name,
                    gold=gold, pred_a=pred_a, pred_b=pred_b, clusters=clusters,
                    labels=labels, resamples=resamples, seed=seed, alpha=alpha))

    return {
        "first_pass_predictions": str(first_pass),
        "critic_predictions": str(critic),
        "items_path": str(items_path),
        "pairing": pairing,
        "benchmarks_present": sorted({r["benchmark"] for r in rows}),
        "resamples": resamples,
        "seed": seed,
        "alpha": alpha,
        "per_benchmark": per_benchmark,
        "cells": [c.to_dict() for c in cells],
    }


# ---------------------------------------------------------------------------------
# rendering
# ---------------------------------------------------------------------------------
def _pp(value: float) -> str:
    return f"{value * 100:+.1f}"


def _ci(interval: dict[str, float]) -> str:
    return f"[{_pp(interval['lo'])}, {_pp(interval['hi'])}]"


def render(result: dict[str, Any]) -> str:
    """A Markdown report: a pure function of :func:`compare`'s dict, no recomputation."""
    pairing = result["pairing"]
    out: list[str] = [
        "# The second pass against the first — condition AC vs AR",
        "",
        "> ⛔ **The critic is not an independent second opinion.** It was shown the first",
        "> pass's own verdict and audit record before deciding, so its judgement is",
        "> anchored on that argument by construction. Two agreeing passes here are one",
        "> line of reasoning seen twice, not two. The independent comparison — the same",
        "> items judged again with nothing shown — is a different experiment and has not",
        "> been run.",
        "",
        f"* first pass : `{Path(result['first_pass_predictions']).name}`",
        f"* critic     : `{Path(result['critic_predictions']).name}`",
        f"* items      : `{result['items_path']}`",
        f"* paired on **{pairing['n_paired']}** item(s) scored by both "
        f"({pairing['n_first_pass_rows']} first-pass rows, "
        f"{pairing['n_critic_rows']} critic rows)",
        f"* benchmarks present: {', '.join(result['benchmarks_present'])}",
        f"* {result['resamples']:,} resamples, seed {result['seed']}, "
        f"{(1 - result['alpha']):.0%} percentile intervals",
        "",
    ]
    dropped = {k: v for k, v in pairing.items()
               if k.endswith("unscored") or k == "neither_scored"}
    if any(dropped.values()):
        out += [f"* excluded (not scored by both): {dropped}", ""]
    if len(result["benchmarks_present"]) < 2:
        out += [
            "> ⚠️ **One benchmark only.** This comparison carries no domain contrast, so",
            "> nothing here may be read as a statement about scientific versus general",
            "> text. The first pass had not reached the second benchmark.",
            "",
        ]

    out += ["## Did reviewing help? The 2x2, before any accuracy figure", ""]
    for benchmark, block in result["per_benchmark"].items():
        table = block["two_by_two"]
        out += [
            f"### {benchmark}", "",
            "| | count |",
            "|---|---:|",
            f"| agreed and right | {table['agreed_right']} |",
            f"| agreed and wrong | {table['agreed_wrong']} |",
            f"| **fixed** (first pass wrong, critic right) | **{table['fixed']}** |",
            f"| **broke** (first pass right, critic wrong) | **{table['broke']}** |",
            f"| net change in items correct | **{table['net']:+d}** of {table['n']} |",
            f"| 3-class exact match | {table['first_pass_correct']}/{table['n']} "
            f"-> {table['critic_correct']}/{table['n']} |",
            f"| exact McNemar (paired) | p = {table['mcnemar_p']:.3f} |",
            "",
        ]

    out += ["## Was it criticising, or applying a constant?", ""]
    for benchmark, block in result["per_benchmark"].items():
        over = block["overturn"]
        blind = over["blind_reference"]
        out += [
            f"### {benchmark} — overturned {over['n_overturned']}/{over['n']} "
            f"({over['rate']:.1%})", "",
            "| split | n | overturned | rate |",
            "|---|---:|---:|---:|",
        ]
        for title, key in (("first pass said `high`", ("by_prior_confidence", "high")),
                           ("first pass said `medium`",
                            ("by_prior_confidence", "medium")),
                           ("first pass said `low`", ("by_prior_confidence", "low")),
                           ("first pass WAS right", ("by_first_pass_was_right", "True")),
                           ("first pass WAS wrong",
                            ("by_first_pass_was_right", "False"))):
            cell = over[key[0]].get(key[1])
            if cell:
                out.append(f"| {title} | {cell['n']} | {cell['overturned']} | "
                           f"{cell['rate']:.1%} |")
        out += [
            "",
            f"⭐ **Null model.** The same {blind['n_overturned']} overturns placed at "
            f"random, and resolved at random among the two labels not chosen, would be "
            f"expected to fix **{blind['expected_fixed']:.1f}** and break "
            f"**{blind['expected_broke']:.1f}** — net **{blind['expected_net']:+.1f}**. "
            f"Observed net: **{block['two_by_two']['net']:+d}**. "
            f"(A null model, not a test; it has no interval and must not be given one.)",
            "",
            f"* where the overturns went: {over['transitions']}",
            f"* boolean disagreed with the label it emitted: "
            f"{over['boolean_disagrees_with_label']}/{over['n']}",
            f"* `prior_verdict_correct` not emitted at all: "
            f"{over['boolean_not_emitted']}/{over['n']}",
            f"* `tool_use` blocks per turn (loop signal): {over['tool_use_blocks']}",
            "",
        ]

    out += ["## Balanced accuracy at all three scopes", ""]
    for benchmark in result["per_benchmark"]:
        out += [f"### {benchmark}", "",
                "| scope | metric | n | first pass | critic | Δ (pp) | "
                "Δ 95% CI, cluster | Δ 95% CI, fixed-item | McNemar |",
                "|---|---|---:|---:|---:|---:|---|---|---|"]
        for cell in result["cells"]:
            if cell["benchmark"] != benchmark:
                continue
            mcnemar = ("—" if cell["mcnemar_p"] is None else
                       f"b={cell['b_first_pass_right']} c={cell['c_critic_right']} "
                       f"p={cell['mcnemar_p']:.3f}")
            out.append(
                f"| {_SCOPE_NAME[cell['scope']]} | {cell['metric']} | {cell['n']} | "
                f"{cell['point_first_pass']:.3f} | {cell['point_critic']:.3f} | "
                f"{_pp(cell['delta'])} | {_ci(cell['cluster_ci'])} | "
                f"{_ci(cell['conditional_ci'])} | {mcnemar} |")
        out.append("")

    out += [
        "> ⚠️ **The cluster interval is the one to quote.** The fixed-item interval",
        "> answers \"re-run the critic on *these* items\" and does not generalise to a",
        "> fresh sample of claims.",
        "",
        "> ⚠️ **No verdict flip rate has ever been measured on a Claude model**",
        "> (`src.probe_stability` would give it), so both passes' own re-ask noise is",
        "> unmeasured and every interval here is anti-conservative by an unknown",
        "> amount.",
        "",
        "> ⚠️ **This arm varies the second pass and the first pass's arm together.** The",
        "> first pass is `AR`/`effort_xhigh`, which itself differs from the `effort_high`",
        "> Sonnet baseline in both rationale and effort. Nothing here isolates one",
        "> of the three.",
        "",
    ]
    return "\n".join(out) + "\n"


def _final_benchmark(args: argparse.Namespace, FS: Any) -> int:
    """The critic against its own first pass on the final matched benchmark, paired on the statements
    both answered, on both versions with every grading, per arm and pooled. *Only one right* is the 2x2's
    broke / fixed, and "verdicts that differ" is the overturn rate. Writes only to a path given explicitly."""
    from src.artifacts import write_text_retry

    if not all(FS.is_final_run(p) for p in (*args.first_pass, *args.critic)):
        print("\nREFUSED: a run on the final matched benchmark can only be compared with another run on it.")
        return 1
    try:
        # --bigpilot scores both passes on the big pilot, cutting a full-benchmark run's rows to it
        first = FS.load_run(args.first_pass, cut=args.bigpilot, allow_routes=args.allow_mixed_routes)
        critic = FS.load_run(args.critic, cut=args.bigpilot, allow_routes=args.allow_mixed_routes)
    except FS.FinalStatsError as exc:
        print(f"\nREFUSED: {exc}")
        return 1
    for run in (first, critic):
        problem = FS.require_complete(run, allow_partial=args.allow_partial)
        if problem:
            print(f"\nREFUSED: {problem}\nNothing was written.")
            return 1
    try:      # two runs on different statement sets are refused here, not by a traceback
        text, result = FS.render_paired(first, critic, resamples=args.resamples, seed=args.seed,
                                        names=("first pass", "critic"))
    except FS.FinalStatsError as exc:
        print(f"\nREFUSED: {exc}\nNothing was written.")
        return 1
    print(text)
    for target, payload in ((args.json_out, FS.to_json(result) + "\n"), (args.markdown_out, text)):
        if target is not None:
            write_text_retry(target, payload)
            print(f"wrote {target}")
    return 0


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    # A run on the final matched benchmark gives both halves' files (scientific, general).
    parser.add_argument("--first-pass", type=Path, nargs="+", required=True,
                        help="the AR run's predictions_*.jsonl (both halves on the final matched benchmark)")
    parser.add_argument("--critic", type=Path, nargs="+", required=True,
                        help="the AC run's predictions_*.jsonl (both halves on the final matched benchmark)")
    parser.add_argument("--allow-partial", action="store_true",
                        help="final matched benchmark only: compare runs missing statements, on purpose")
    parser.add_argument("--bigpilot", action="store_true",
                        help="compare on the BIG PILOT, cutting a full-benchmark run's rows to its statements "
                             "(every one must have a row); runs made on the big pilot are compared there without it")
    parser.add_argument("--allow-mixed-routes", action="store_true",
                        help="a run's answers may come through two routes of one model")
    parser.add_argument("--items", dest="items_path", type=Path, default=PILOT_ITEMS)
    parser.add_argument("--resamples", type=int, default=BOOTSTRAP_RESAMPLES)
    parser.add_argument("--seed", type=int, default=SEED)
    parser.add_argument("--alpha", type=float, default=0.05)
    parser.add_argument("--json-out", type=Path, default=None)
    parser.add_argument("--markdown-out", type=Path, default=None)
    args = parser.parse_args(argv)

    # The report is full of the repo's own emoji warning markers, and a Windows console
    # defaults to cp1252, which has none of them. Without this the module computes every
    # number correctly and then dies on `print`: a traceback on work that fully
    # succeeded, which is the exact incident `configure_console`'s docstring records.
    configure_console()

    from analysis import final_benchmark_stats as FS
    if any(FS.is_final_run(p) for p in (*args.first_pass, *args.critic)):
        return _final_benchmark(args, FS)
    if len(args.first_pass) != 1 or len(args.critic) != 1:
        parser.error("several predictions files per pass are for a run on the final matched benchmark (one per "
                     "half); every other run is one file")

    logging.basicConfig(level=logging.INFO,
                        format="%(levelname)s %(name)s: %(message)s")
    result = compare(
        first_pass=args.first_pass[0], critic=args.critic[0], items_path=args.items_path,
        resamples=args.resamples, seed=args.seed, alpha=args.alpha,
    )
    text = render(result)
    print(text)

    from src.artifacts import write_text_retry

    for path, payload in ((args.json_out,
                           json.dumps(result, indent=2, sort_keys=True) + "\n"),
                          (args.markdown_out, text)):
        if path is not None:
            path.parent.mkdir(parents=True, exist_ok=True)
            write_text_retry(path, payload)
            print(f"wrote {path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
