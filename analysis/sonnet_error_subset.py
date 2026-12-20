"""Derive the item subset one run got wrong, as a `--item-ids-from` pairing file.

The use: run the items `claude-sonnet-5-cc`/`effort_high` got wrong through
`claude-opus-5-cc` on the same arm, to see whether Opus recovers them.

**Read this before reading any number produced from the output file.**

The subset is selected *on the reference run's errors*, so the reference run scores
**0 / N on it by construction**. That has three consequences, and none of them are
softened by how good the comparison model turns out to be:

1. **A raw score on this subset is an error-recovery rate, never a head-to-head.** Any
   value above 0% looks like a win. A detector strictly *worse* than the reference
   overall still scores ~33% here purely by being wrong in different places, because
   the label space has three values. "Opus beat Sonnet" is not a sentence this file can
   support.
2. **The balanced design is destroyed.** `items_pilot.jsonl` is 100/100/100 per
   benchmark by construction, and that balance is the premise of `--balanced` tables,
   T11's trivial baseline and the cluster bootstrap. An error subset is whatever
   shape the reference run's mistakes happened to be (measured here: 55/28/42 on
   ClimateCheck, 19/33/57 on TRIVIA+). Do not compute ΔBA from it.
3. **Regression to the mean is not controlled.** Hard and ambiguous items are
   over-represented in an error set, and on the CLI subscription route decoding is
   sampled with no seed available, so some fraction of the reference run's
   errors are generation variance that the reference model would itself "recover" on a
   re-run. Without a same-model re-run arm, the recovery rate has no noise floor and
   is an upper bound on real recovery.

The honest comparison is the full 600-item pilot on both models, which is directly
comparable row-for-row and *contains* this subset for free. This file answers the
cheaper question, with the caveats above.

**A parse failure is not a wrong answer.** It is a missing one, excluded from metrics,
so it is excluded here too; otherwise the subset would silently conflate "the
detector was wrong" with "the detector never answered", and the recovery rate would be
measuring transport reliability as if it were accuracy. The reference run has 0 of
these, so the filter is currently a no-op that documents intent.

Output is a **predictions-shaped JSONL** because that is what `run.py --item-ids-from`
reads (it takes `item_id` and ignores every other field). It carries ids, labels and
counts only (no source text), so it is committable under either benchmark's licence.
"""

from __future__ import annotations

import argparse
import json
from collections import Counter
from pathlib import Path
from typing import Any

from src.artifacts import configure_console, write_items, write_sha256

DEFAULT_PREDICTIONS = Path(
    "results/predictions/predictions_20260815T180545Z_condA_effort_high.jsonl"
)
DEFAULT_OUT = Path("results/subsets/sonnet5_cc_effort_high_errors.jsonl")
CLASSES = ("supported", "contradicted", "not_mentioned")


def load_rows(path: Path) -> list[dict[str, Any]]:
    with path.open(encoding="utf-8") as handle:
        return [json.loads(line) for line in handle if line.strip()]


#: Condition `UN`'s fourth verdict. Spelled out because this module reads
#: committed predictions and nothing else; pinned against `src.parse.UNSURE` by
#: `tests/test_condition_unsure.py`.
_UNSURE: str = "unsure"


def split_rows(rows: list[dict[str, Any]]) -> tuple[list, list, list]:
    """``(wrong, right, unscored)`` — unscored is anything without a parsed verdict.

    A declared `unsure` is unscored, not wrong. Its `parse_status` is
    `tool_call` and its `pred_3class` is not None, so it passes both existing tests and
    then fails the equality below (gold is never `unsure`), which would put every
    abstention into `wrong` and into the committed error-subset file. That subset is the
    input to a recovery probe, so the contamination would silently redefine what the
    probe is measuring.
    """
    wrong, right, unscored = [], [], []
    for row in rows:
        if (row.get("parse_status") != "tool_call"
                or row.get("pred_3class") is None
                or row.get("pred_3class") == _UNSURE):
            unscored.append(row)
        elif row["gold_3class"] != row["pred_3class"]:
            wrong.append(row)
        else:
            right.append(row)
    return wrong, right, unscored


def report(rows: list[dict[str, Any]], wrong: list, right: list, unscored: list) -> None:
    print(f"reference run rows : {len(rows)}")
    print(f"  correct          : {len(right)}")
    print(f"  WRONG (selected) : {len(wrong)}")
    print(f"  unscored/excluded: {len(unscored)}  (parse failures and declared "
          f"`unsure` are not errors)")
    print()
    for bench in sorted({r["benchmark"] for r in rows}):
        sub = [r for r in rows if r["benchmark"] == bench]
        sub_wrong = [r for r in wrong if r["benchmark"] == bench]
        by_gold = Counter(r["gold_3class"] for r in sub_wrong)
        shape = " / ".join(f"{by_gold.get(c, 0)} {c}" for c in CLASSES)
        pct = 100.0 * len(sub_wrong) / len(sub) if sub else 0.0
        print(f"{bench:<14} {len(sub_wrong):>3} wrong of {len(sub):<4} ({pct:4.1f}%)   {shape}")
    print()
    print("⚠️  gold-class shape above is the destroyed balance: the pilot is 100/100/100")
    print("    per benchmark by construction, and this subset is not. --balanced tables,")
    print("    T11's baseline and the cluster bootstrap do not apply to it.")
    print("⚠️  the reference run scores 0/{} here BY CONSTRUCTION — a score from the".format(len(wrong)))
    print("    comparison model is an error-RECOVERY rate, not evidence it is better.")


def main() -> int:
    configure_console()
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--predictions", type=Path, default=DEFAULT_PREDICTIONS,
                    help="reference run whose errors define the subset")
    ap.add_argument("--out", type=Path, default=DEFAULT_OUT)
    ap.add_argument("--dry-run", action="store_true", help="report only, write nothing")
    args = ap.parse_args()

    if not args.predictions.exists():
        print(f"ABORT: no such predictions file: {args.predictions}")
        return 1

    rows = load_rows(args.predictions)
    wrong, right, unscored = split_rows(rows)
    report(rows, wrong, right, unscored)

    if not wrong:
        print("ABORT: the reference run has no errors — nothing to select.")
        return 1

    # Every selected row must trace to a row of the reference file. Asserted rather
    # than trusted: this is the one place a fabricated item id could enter a run.
    ref_ids = {r["item_id"] for r in rows}
    assert {r["item_id"] for r in wrong} <= ref_ids, "selected an id the reference lacks"
    assert len({r["item_id"] for r in wrong}) == len(wrong), "duplicate item_id selected"

    if args.dry_run:
        print(f"\n--dry-run: would write {len(wrong)} rows to {args.out}")
        return 0

    args.out.parent.mkdir(parents=True, exist_ok=True)
    write_items(args.out, wrong)
    digest = write_sha256(args.out)
    print(f"\nwrote {len(wrong)} rows -> {args.out}")
    print(f"sha256 {digest}")
    print(f"\nreference run: {args.predictions.name}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
