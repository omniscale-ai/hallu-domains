"""Run-to-run verdict agreement — the same detector, arm and items, asked twice.

    python -m analysis.replicate_agreement --replicate results/predictions/<file>.jsonl

The protocol fixes `temperature: 0`, `top_p: 1` and a seed, but this endpoint **ignores the
seed** and is not in fact deterministic at temperature 0. That was measured on *extraction*
calls, which are free prose with thousands of tokens of output space. It does **not** carry
to the numbers this project reports, because every one of them comes from a **forced tool
call constrained to a three-value enum**, where variance may be nil.

This module measures it there. It joins two runs of the *identical* configuration on
`item_id` and reports how often the verdict moved.

**What it reports, and why each piece is separate:**

* **Agreement over items scored in both runs.** An item either run failed to score
  cannot contribute to a flip rate (it has no pair of verdicts to compare), so it is
  excluded and counted explicitly rather than silently dropped.
* **Agreement per benchmark.** ClimateCheck and TRIVIA+ differ in prompt length by an
  order of magnitude and in claims per item; a pooled rate could hide a real split.
* **The full 3x3 of original verdict against replicate verdict.** A flip rate is one
  number and says nothing about *which* verdicts are unstable. If the off-diagonal mass
  sits in `supported <-> not_mentioned` that is a very different finding from mass in
  `supported <-> contradicted`, and the over-call check is about exactly that column.
* **Balanced accuracy for each run on the shared scored items**, all three scopes.
  Restricting both sides to the same items is what makes the difference attributable to
  verdict flips rather than to a different denominator. Each run's own full-set BA is
  reported beside it for context.
* **Parse-failure rate per run**, against the 5% void threshold.

**A CI on the BA *difference* is deliberately not computed here.** `score.delta_with_ci`
resamples the two sides' clusters **independently**, which is correct for two different
item sets (as in `paired_contamination_delta`) and **wrong** for one item set measured
twice: the runs share every cluster, so independent resampling treats a paired comparison
as unpaired and misstates the interval. The correct design is a paired cluster bootstrap
(resample the cluster list once, apply the same draw to both runs), and that is a change
to how the bootstrap resamples, which this module does not make. Per-run intervals below
use the repo's existing machinery unchanged; the delta is reported as a point difference
only.

Makes no API call; reads committed predictions and item files only.
"""

from __future__ import annotations

import argparse
import json
import logging
from pathlib import Path
from typing import Any, Final, Sequence

from src.artifacts import read_items
from src.schema import GOLD_3CLASS
from src.score import SCOPES, CellResult, score_cell

logger = logging.getLogger(__name__)

__all__ = ["compare", "load_predictions", "render"]

PILOT_ITEMS: Final[Path] = Path("items/items_pilot.jsonl")

#: The completed run being replicated: Nemotron 3 Ultra, `reasoning_max`, condition A,
#: all 600 pilot items. The replicate is configured identically down to `prompt_sha256`.
ORIGINAL_PRED: Final[Path] = Path(
    "results/predictions/predictions_20260804T204759Z_condA_reasoning_max.jsonl")

#: Verdict values a prediction row may carry. Anything else is a failure to score.
_LABELS: Final[tuple[str, ...]] = tuple(GOLD_3CLASS)


def load_predictions(path: Path) -> dict[str, dict[str, Any]]:
    """`item_id` -> prediction row. Raises on a duplicate id."""
    rows: dict[str, dict[str, Any]] = {}
    for line in path.read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        record = json.loads(line)
        item_id = record["item_id"]
        if item_id in rows:
            raise ValueError(f"{path}: duplicate item_id {item_id!r}")
        rows[item_id] = record
    return rows


def _verdict(record: dict[str, Any] | None) -> str | None:
    """The 3-class verdict, or None when the run did not score this item.

    `parse_failure`, `client_error` and a missing row are all "not scored" — they are
    distinguished in the failure breakdown, never folded into a label.
    """
    if record is None:
        return None
    pred = record.get("pred_3class")
    return pred if pred in _LABELS else None


def _failure_kinds(
    items: Sequence[dict[str, Any]], preds: dict[str, dict[str, Any]]
) -> dict[str, int]:
    """Count why each unscored item is unscored, as the reporting rule requires."""
    kinds: dict[str, int] = {}
    for item in items:
        record = preds.get(item["item_id"])
        if record is None:
            kinds["missing_row"] = kinds.get("missing_row", 0) + 1
            continue
        if _verdict(record) is None:
            key = str(record.get("parse_status") or "unknown")
            kinds[key] = kinds.get(key, 0) + 1
    return kinds


def _records(
    items: Sequence[dict[str, Any]],
    preds: dict[str, dict[str, Any]],
    *,
    restrict_to: set[str] | None = None,
) -> list[dict[str, Any]]:
    """Scorer-shaped records for the items this run scored.

    `restrict_to` limits the set to ids scored by both runs, which is what makes the two
    sides' balanced accuracies attributable to verdict flips rather than to a differing
    denominator.
    """
    out: list[dict[str, Any]] = []
    for item in items:
        item_id = item["item_id"]
        if restrict_to is not None and item_id not in restrict_to:
            continue
        verdict = _verdict(preds.get(item_id))
        if verdict is None:
            continue
        out.append({
            "gold_3class": item["gold_3class"],
            "pred_3class": verdict,
            "cluster_id": item["cluster_id"],
        })
    return out


def _ba_by_scope(
    records: Sequence[dict[str, Any]], *, with_ci: bool, resamples: int | None
) -> dict[str, dict[str, Any]]:
    out: dict[str, dict[str, Any]] = {}
    for scope in SCOPES:
        kwargs: dict[str, Any] = {"scope": scope, "with_ci": with_ci}
        if resamples is not None:
            kwargs["resamples"] = resamples
        cell: CellResult = score_cell(records, **kwargs)
        entry: dict[str, Any] = {
            "balanced_accuracy": cell.balanced_accuracy,
            "n_scored": cell.n_scored,
            "n_clusters": cell.n_clusters,
        }
        interval = cell.ci.get("balanced_accuracy")
        if interval is not None:
            entry["ci_lo"] = interval.lo
            entry["ci_hi"] = interval.hi
            entry["se"] = interval.se
        out[scope] = entry
    return out


def compare(
    *,
    original: Path = ORIGINAL_PRED,
    replicate: Path,
    items_path: Path = PILOT_ITEMS,
    with_ci: bool = True,
    resamples: int | None = None,
) -> dict[str, Any]:
    """Join two runs of the identical configuration and measure verdict movement."""
    items = read_items(items_path)
    # CAP's answers carry only a two-class label; graded here on three classes they would count as
    # wrong, silently. Runs on the final matched benchmark go through analysis.replicate_delta_ci.
    from analysis.final_benchmark_stats import refuse_binary_only
    refuse_binary_only(items, str(items_path))
    by_id = {i["item_id"]: i for i in items}
    preds_a = load_predictions(original)
    preds_b = load_predictions(replicate)

    shared: set[str] = set()
    only_a, only_b, neither = 0, 0, 0
    for item in items:
        va = _verdict(preds_a.get(item["item_id"]))
        vb = _verdict(preds_b.get(item["item_id"]))
        if va is not None and vb is not None:
            shared.add(item["item_id"])
        elif va is not None:
            only_a += 1
        elif vb is not None:
            only_b += 1
        else:
            neither += 1

    # ---- agreement, overall and per benchmark -----------------------------------
    matrix: dict[str, dict[str, int]] = {
        g: {p: 0 for p in _LABELS} for g in _LABELS}
    per_benchmark: dict[str, dict[str, int]] = {}
    changed: list[dict[str, str]] = []
    for item_id in sorted(shared):
        item = by_id[item_id]
        va = _verdict(preds_a[item_id])
        vb = _verdict(preds_b[item_id])
        assert va is not None and vb is not None
        matrix[va][vb] += 1
        bench = item["benchmark"]
        cell = per_benchmark.setdefault(bench, {"n": 0, "agree": 0})
        cell["n"] += 1
        if va == vb:
            cell["agree"] += 1
        else:
            changed.append({
                "item_id": item_id,
                "benchmark": bench,
                "gold_3class": item["gold_3class"],
                "original": va,
                "replicate": vb,
            })

    n_shared = len(shared)
    n_agree = sum(matrix[v][v] for v in _LABELS)
    for cell in per_benchmark.values():
        cell["agreement_rate"] = cell["agree"] / cell["n"] if cell["n"] else 0.0
        cell["changed"] = cell["n"] - cell["agree"]

    # ---- balanced accuracy, shared items and full sets ---------------------------
    shared_a = _records(items, preds_a, restrict_to=shared)
    shared_b = _records(items, preds_b, restrict_to=shared)
    full_a = _records(items, preds_a)
    full_b = _records(items, preds_b)

    ba_shared_a = _ba_by_scope(shared_a, with_ci=with_ci, resamples=resamples)
    ba_shared_b = _ba_by_scope(shared_b, with_ci=with_ci, resamples=resamples)

    scopes: dict[str, Any] = {}
    for scope in SCOPES:
        scopes[scope] = {
            "ba_original": ba_shared_a[scope],
            "ba_replicate": ba_shared_b[scope],
            # Point difference only — see the module docstring on why no CI is given.
            "delta_point": (ba_shared_b[scope]["balanced_accuracy"]
                            - ba_shared_a[scope]["balanced_accuracy"]),
        }

    def _run_summary(path: Path, preds: dict[str, dict[str, Any]],
                     records: Sequence[dict[str, Any]]) -> dict[str, Any]:
        kinds = _failure_kinds(items, preds)
        n_unscored = sum(kinds.values())
        return {
            "predictions": str(path),
            "n_rows": len(preds),
            "n_items_requested": len(items),
            "n_scored": len(records),
            "n_unscored": n_unscored,
            "failure_rate": n_unscored / len(items) if items else 0.0,
            "exceeds_void_threshold": (n_unscored / len(items) if items else 0.0) > 0.05,
            "failure_kinds": kinds,
            "ba_full_set": _ba_by_scope(
                records, with_ci=False, resamples=resamples),
        }

    return {
        "items": str(items_path),
        "n_items": len(items),
        "original": _run_summary(original, preds_a, full_a),
        "replicate": _run_summary(replicate, preds_b, full_b),
        "shared": {
            "n": n_shared,
            "n_agree": n_agree,
            "n_changed": n_shared - n_agree,
            "agreement_rate": n_agree / n_shared if n_shared else 0.0,
            "excluded_original_only": only_a,
            "excluded_replicate_only": only_b,
            "excluded_neither": neither,
            "excluded_total": only_a + only_b + neither,
        },
        "per_benchmark": per_benchmark,
        "matrix_original_vs_replicate": matrix,
        "scopes": scopes,
        "changed_items": changed,
    }


def render(result: dict[str, Any]) -> str:
    sh = result["shared"]
    lines = [
        "Run-to-run verdict agreement — identical model, arm, prompt and items",
        "",
        f"  original  : {result['original']['predictions']}",
        f"  replicate : {result['replicate']['predictions']}",
        f"  items     : {result['items']}  (n={result['n_items']})",
        "",
        "Coverage",
        "--------",
    ]
    for side in ("original", "replicate"):
        run = result[side]
        flag = "  ⛔ EXCEEDS 5% VOID THRESHOLD" if run["exceeds_void_threshold"] else ""
        kinds = ", ".join(f"{k}={v}" for k, v in sorted(run["failure_kinds"].items()))
        lines.append(
            f"  {side:<10}: scored {run['n_scored']}/{run['n_items_requested']}, "
            f"unscored {run['n_unscored']} ({run['failure_rate']:.1%}){flag}")
        if kinds:
            lines.append(f"              {kinds}")

    lines += [
        "",
        f"  compared on {sh['n']} items scored by BOTH runs; "
        f"{sh['excluded_total']} excluded "
        f"(original-only {sh['excluded_original_only']}, "
        f"replicate-only {sh['excluded_replicate_only']}, "
        f"neither {sh['excluded_neither']})",
        "",
        "Agreement",
        "---------",
        f"  overall        : {sh['agreement_rate']:.1%}  "
        f"({sh['n_agree']}/{sh['n']} identical, {sh['n_changed']} changed)",
    ]
    for bench in sorted(result["per_benchmark"]):
        cell = result["per_benchmark"][bench]
        lines.append(
            f"  {bench:<15}: {cell['agreement_rate']:.1%}  "
            f"({cell['agree']}/{cell['n']} identical, {cell['changed']} changed)")

    lines += ["", "Original verdict (rows) vs replicate verdict (columns)", "-" * 53]
    head = "  " + " " * 16 + "".join(f"{p:>16}" for p in _LABELS) + f"{'total':>10}"
    lines.append(head)
    matrix = result["matrix_original_vs_replicate"]
    for a in _LABELS:
        row = matrix[a]
        lines.append(
            f"  {a:<16}" + "".join(f"{row[p]:>16d}" for p in _LABELS)
            + f"{sum(row.values()):>10d}")
    lines.append(
        f"  {'total':<16}"
        + "".join(f"{sum(matrix[a][p] for a in _LABELS):>16d}" for p in _LABELS))

    lines += [
        "",
        "Balanced accuracy on the shared items (same denominator both sides)",
        "-" * 67,
        f"  {'scope':<6}{'original':>26}{'replicate':>26}{'Δ point':>12}",
    ]
    for scope in SCOPES:
        entry = result["scopes"][scope]
        a, b = entry["ba_original"], entry["ba_replicate"]

        def _fmt(cell: dict[str, Any]) -> str:
            if "ci_lo" in cell:
                return (f"{cell['balanced_accuracy']:.3f} "
                        f"[{cell['ci_lo']:.3f}, {cell['ci_hi']:.3f}]")
            return f"{cell['balanced_accuracy']:.3f}"

        lines.append(
            f"  {scope:<6}{_fmt(a):>26}{_fmt(b):>26}{entry['delta_point']:>+12.3f}")

    lines += [
        "",
        "  ⚠️  No CI on Δ: `delta_with_ci` resamples the two sides independently, which",
        "      is wrong for one item set measured twice. A paired cluster bootstrap is",
        "      the correct design; adding it changes the method, so it needs approval first.",
    ]
    return "\n".join(lines)


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument(
        "--replicate", required=True, type=Path,
        help="predictions file for the replicate run (use the NEWEST/complete one)")
    parser.add_argument("--original", type=Path, default=ORIGINAL_PRED)
    parser.add_argument("--items", dest="items_path", type=Path, default=PILOT_ITEMS)
    parser.add_argument(
        "--resamples", type=int, default=None,
        help="bootstrap resamples (default: the repo's 10,000)")
    parser.add_argument("--no-ci", dest="with_ci", action="store_false")
    parser.add_argument("--json-out", type=Path, default=None)
    args = parser.parse_args(argv)

    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(name)s: %(message)s")
    result = compare(
        original=args.original,
        replicate=args.replicate,
        items_path=args.items_path,
        with_ci=args.with_ci,
        resamples=args.resamples,
    )
    print(render(result))
    if args.json_out:
        args.json_out.parent.mkdir(parents=True, exist_ok=True)
        args.json_out.write_text(
            json.dumps(result, indent=2, sort_keys=True) + "\n", encoding="utf-8")
        print(f"\nwrote {args.json_out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
