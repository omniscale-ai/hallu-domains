"""Paired head-to-head: the RefChecker wrapper vs. the raw LLM, on the same items.

Both detectors ran the same model (Nemotron 3 Ultra), the same arm (`reasoning_max`)
and the same item file (`items/items_pilot.jsonl`), so every item can be matched by
`item_id` and the comparison is *paired*. That is what makes McNemar's test the right
one: it conditions on the discordant pairs only, discarding the items both detectors
got right and the items both got wrong, because those carry no information about which
detector is better.

    +---------------------------+-------------------------+
    |                           |  RefChecker right/wrong |
    +---------------------------+------------+------------+
    | baseline right            |     a      |     b      |
    | baseline wrong            |     c      |     d      |
    +---------------------------+------------+------------+

`b` = baseline right, RefChecker wrong.  `c` = baseline wrong, RefChecker right.
Net = c - b.  The exact two-sided test is the binomial sign test on (b, c) with
p = 0.5, which is exact rather than the chi-square approximation -- at these counts
(b + c under 50) the approximation is not trustworthy.

Items where either detector failed to parse are dropped, and the count of dropped
items is always reported. A parse failure is missing data, never a label, so
scoring it as "wrong" would credit whichever detector happened to fail less often with
an accuracy difference it did not earn.

Correctness is the 3-class match (`pred_3class == gold_3class`) by default; `--scope`
switches to the binary scopes.

Usage:
    python -m analysis.paired_refchecker_mcnemar
    python -m analysis.paired_refchecker_mcnemar --benchmark triviaplus
    python -m analysis.paired_refchecker_mcnemar --scope S1 --markdown-out out.md

There is no S2 (the binary scope that dropped gold `not_mentioned`).
"""
from __future__ import annotations

import argparse
import json
from dataclasses import dataclass
from math import comb
from pathlib import Path

REPO = Path(__file__).resolve().parent.parent
PRED = REPO / "results" / "predictions"

# The raw-LLM baseline: one forced tool call per item, no wrapper. 600 pilot items,
# both benchmarks, `reasoning_max`.
BASELINE = PRED / "predictions_20260804T204759Z_condA_reasoning_max.jsonl"

# The RefChecker joint(5) wrapper runs, one per benchmark. The ClimateCheck run was
# resumed after the daily cap, so several predictions files describe it; only the newest
# is complete and it is the only one that may be reported from.
REFCHECKER = {
    "triviaplus": PRED / "predictions_20260814T103941Z_condRC_reasoning_max.jsonl",
    "climatecheck": PRED / "predictions_20260815T001219Z_condRC_reasoning_max.jsonl",
}

_PARSE_FAILURE = "parse_failure"


def load(path: Path) -> dict[str, dict]:
    rows = [
        json.loads(line)
        for line in path.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]
    by_id: dict[str, dict] = {}
    for r in rows:
        if r["item_id"] in by_id:
            raise ValueError(f"duplicate item_id {r['item_id']!r} in {path.name}")
        by_id[r["item_id"]] = r
    return by_id


#: Spelled out rather than imported, matching `_PARSE_FAILURE` above and this
#: module's deliberate independence from `src`: it reads committed predictions and
#: nothing else. `tests/test_condition_unsure.py` asserts it equals `src.parse.UNSURE`,
#: so the duplication cannot drift silently.
_UNSURE: str = "unsure"


def is_failure(row: dict) -> bool:
    """A parse failure is missing data. It is never scored as a wrong answer."""
    return row.get("pred_3class") in (None, _PARSE_FAILURE) or row.get(
        "parse_status"
    ) not in ("tool_call", "content_regex")


def correct(row: dict, scope: str) -> bool | None:
    """Is this row's prediction right, under the given comparison scope (S1 or S3)?

    Every scope scores every item (there is no S2, which dropped gold `not_mentioned`).

    None for a declared `unsure`, which is not scoreable in any scope. The
    binary branches below are `(gold != "supported") == (pred != "supported")`, and
    `"unsure" != "supported"` is True, so without this an abstention would be scored as
    the confident assertion "not grounded", landing in the same cell as `not_mentioned`
    and being counted right or wrong by accident. `is_failure` cannot catch it: an
    `unsure` row's `parse_status` is `tool_call`, by specification.
    """
    gold, pred = row["gold_3class"], row["pred_3class"]
    if pred == _UNSURE:
        return None
    if scope == "S3":
        return gold == pred
    if scope == "S1":
        return (gold != "supported") == (pred != "supported")
    raise ValueError(f"unknown scope {scope!r}")


def binom_two_sided(b: int, c: int) -> float:
    """Exact two-sided McNemar = binomial sign test on the discordant pairs, p=0.5.

    Two-sided by the doubled-smaller-tail convention, clamped at 1.0.
    """
    n = b + c
    if n == 0:
        return 1.0
    k = min(b, c)
    tail = sum(comb(n, i) for i in range(k + 1)) / (2**n)
    return min(1.0, 2 * tail)


@dataclass
class Result:
    benchmark: str
    scope: str
    both_right: int
    baseline_right_rc_wrong: int
    baseline_wrong_rc_right: int
    both_wrong: int
    dropped_parse: int
    dropped_scope: int
    n_matched: int
    baseline_file: str
    refchecker_file: str

    @property
    def n_scored(self) -> int:
        return (
            self.both_right
            + self.baseline_right_rc_wrong
            + self.baseline_wrong_rc_right
            + self.both_wrong
        )

    @property
    def net(self) -> int:
        return self.baseline_wrong_rc_right - self.baseline_right_rc_wrong

    @property
    def p_value(self) -> float:
        return binom_two_sided(
            self.baseline_right_rc_wrong, self.baseline_wrong_rc_right
        )

    @property
    def baseline_acc(self) -> float:
        return (self.both_right + self.baseline_right_rc_wrong) / self.n_scored

    @property
    def refchecker_acc(self) -> float:
        return (self.both_right + self.baseline_wrong_rc_right) / self.n_scored


def compare(benchmark: str, scope: str) -> Result:
    base_all = load(BASELINE)
    rc_all = load(REFCHECKER[benchmark])

    base = {k: v for k, v in base_all.items() if v["benchmark"] == benchmark}
    rc = {k: v for k, v in rc_all.items() if v["benchmark"] == benchmark}

    shared = sorted(set(base) & set(rc))
    cells = {"a": 0, "b": 0, "c": 0, "d": 0}
    dropped_parse = 0
    dropped_scope = 0

    for item_id in shared:
        rb, rr = base[item_id], rc[item_id]
        assert rb["gold_3class"] == rr["gold_3class"], f"gold mismatch on {item_id}"
        if is_failure(rb) or is_failure(rr):
            dropped_parse += 1
            continue
        cb, cr = correct(rb, scope), correct(rr, scope)
        if cb is None or cr is None:
            dropped_scope += 1
            continue
        if cb and cr:
            cells["a"] += 1
        elif cb and not cr:
            cells["b"] += 1
        elif not cb and cr:
            cells["c"] += 1
        else:
            cells["d"] += 1

    return Result(
        benchmark=benchmark,
        scope=scope,
        both_right=cells["a"],
        baseline_right_rc_wrong=cells["b"],
        baseline_wrong_rc_right=cells["c"],
        both_wrong=cells["d"],
        dropped_parse=dropped_parse,
        dropped_scope=dropped_scope,
        n_matched=len(shared),
        baseline_file=BASELINE.name,
        refchecker_file=REFCHECKER[benchmark].name,
    )


_SCOPE_NAME = {
    "S1": "S1 — binary, all classes (grounded vs. not)",
    "S3": "S3 — native 3-class",
}


def render(r: Result) -> str:
    p = r.p_value
    verdict = (
        "a clean significant result"
        if p < 0.05
        else "borderline — not a clean significant result"
    )
    lines = [
        f"### {r.benchmark} — RefChecker joint(5) vs. the raw LLM, paired",
        "",
        f"Same {r.n_matched} items, same model, same `reasoning_max` arm "
        f"(`{r.refchecker_file}` vs. `{r.baseline_file}`). "
        f"Correctness scope: **{_SCOPE_NAME[r.scope]}**.",
        "",
        "| | count |",
        "|---|---:|",
        f"| both right | {r.both_right} |",
        f"| **baseline right, RefChecker wrong** | **{r.baseline_right_rc_wrong}** |",
        f"| baseline wrong, RefChecker right | {r.baseline_wrong_rc_right} |",
        f"| both wrong | {r.both_wrong} |",
        "",
        f"Net {r.net:+d} — McNemar exact two-sided **p = {p:.4f}** — {verdict}.",
        "",
        f"Accuracy on the {r.n_scored} scored items: "
        f"baseline **{r.baseline_acc:.1%}**, RefChecker **{r.refchecker_acc:.1%}** "
        f"({r.refchecker_acc - r.baseline_acc:+.1%}).",
    ]
    dropped = []
    if r.dropped_parse:
        dropped.append(
            f"{r.dropped_parse} item(s) dropped because one or both detectors "
            f"returned a parse failure (missing data, never a label)"
        )
    if r.dropped_scope:
        dropped.append(
            f"{r.dropped_scope} item(s) not scoreable in this scope (a declared `unsure`)"
        )
    if dropped:
        lines += ["", "> " + "; ".join(dropped) + "."]
    return "\n".join(lines)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument(
        "--benchmark",
        choices=["climatecheck", "triviaplus", "both"],
        default="both",
    )
    ap.add_argument("--scope", choices=["S1", "S3", "all"], default="S3")
    ap.add_argument("--markdown-out", type=Path, default=None)
    ap.add_argument("--json-out", type=Path, default=None)
    args = ap.parse_args()

    benchmarks = (
        ["climatecheck", "triviaplus"] if args.benchmark == "both" else [args.benchmark]
    )
    scopes = ["S1", "S3"] if args.scope == "all" else [args.scope]

    results = [compare(b, s) for b in benchmarks for s in scopes]
    doc = "\n\n---\n\n".join(render(r) for r in results)
    print(doc)

    if args.markdown_out:
        args.markdown_out.write_text(doc + "\n", encoding="utf-8")
    if args.json_out:
        args.json_out.write_text(
            json.dumps(
                [
                    {
                        **vars(r),
                        "net": r.net,
                        "p_value": r.p_value,
                        "n_scored": r.n_scored,
                        "baseline_acc": r.baseline_acc,
                        "refchecker_acc": r.refchecker_acc,
                    }
                    for r in results
                ],
                indent=2,
            ),
            encoding="utf-8",
        )


if __name__ == "__main__":
    main()
