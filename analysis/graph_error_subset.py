"""Ten short items the raw Sonnet baseline got wrong, for the condition-GR recovery probe.

The purpose: ten items the raw detector failed, re-judged with a graph in place of
the source document, to see whether the representation rescues any of them, and to find
out how long the graphs come out on documents longer than the first shape probe's three
tiny abstracts.

**The item set is biased by construction and the baseline scores 0/10 on it.** Every
item here is one the reference run got wrong, so there is no possible regression to
observe and nothing computed from this draw is a balanced comparison: it measures
recovery only. `analysis/sonnet_error_subset.py` records the same trap for the Opus error
probe, and it is the first thing any table built from this file must say.

**Why this exists rather than `--limit 10`.** `run.stratified_subsample` buckets on
`(benchmark, gold_3class)` and is **blind to document length**, which is the axis this
draw is built on: the graphs must come from documents long enough to say something about
the length ratio and short enough to keep ten extraction calls cheap. It is also blind to
whether the baseline got the item right, which is the whole selection criterion.

### The four filters, all of which must hold

1. present in `items/items_pilot.jsonl`;
2. **wrong** in `results/predictions/predictions_20260815T180545Z_condA_effort_high.jsonl`
   (`claude-sonnet-5-cc`, condition A, `effort_high`), compared on `gold_3class` vs
   `pred_3class`, re-derived from the baseline here rather than trusting the committed
   `results/subsets/sonnet5_cc_effort_high_errors.jsonl`, which is then asserted to agree;
3. in the **first three** bands of `src.score.LENGTH_BANDS`: `<1K`, `1K-2.5K`, `2.5K-5K`.
   The bound is read off that constant, never hard-coded;
4. 5 per benchmark, spread over the three bands and the three gold classes.

### How the spread is achieved at n=5

Five slots cannot be apportioned proportionally across nine `(class, band)` cells
without most of them rounding to zero, so this does **not** use
`refchecker_context_subset.apportion`. It is a coverage-first greedy instead: at each of
the five steps take the **least-represented class**, and within it the least-represented
**band** that still has stock, tie-breaking on pool size and then on a fixed order. With
five slots and three of each that gives 2/2/1 over classes and 2/2/1 over bands whenever
the pool allows, which is the most spread five items can carry.

Cluster diversity wins the within-cell tie-break, exactly as `sample_pilot.py` and
`refchecker_context_subset.py` do it: a ClimateCheck claim can carry up to 17 abstracts,
so a draw that ignored `cluster_id` could put several pairs of one claim in ten items.

**Never pad, never duplicate, never substitute.** If a benchmark cannot supply five
items passing all four filters, the shortfall is printed explicitly and the draw
continues short: `sample_pilot.py`'s standing rule.

### What it writes

Two predictions-shaped pinning files, because the probe is gated: the first graph is
generated and inspected alone before the other nine are spent.

    results/subsets/graph_recovery_sonnet_errors_10.jsonl   all ten
    results/subsets/graph_recovery_sonnet_errors_1.jsonl    the first item only

Each row carries **ids, labels, character counts and bands only, no source text**, so
both are committable under either licence, and each is written with its `.sha256`.
`--item-ids-from` reads `item_id` and ignores the rest, so the extra columns cost nothing
and make a table traceable without re-joining the baseline.

It writes no item file and freezes nothing. `items/items_pilot.jsonl` is untouched.
"""

from __future__ import annotations

import argparse
import json
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any

from src.artifacts import configure_console, write_items, write_sha256
from src.score import LENGTH_BAND_NAMES, LENGTH_BANDS, length_band

DEFAULT_ITEMS = Path("items/items_pilot.jsonl")
DEFAULT_BASELINE = Path(
    "results/predictions/predictions_20260815T180545Z_condA_effort_high.jsonl")
#: The committed 234-item error list. Used as a cross-check, never as the source of
#: truth: the draw is derived from the baseline predictions and then asserted to agree
#: with this file, so a stale subset shows up as a failed assertion rather than as a
#: quietly different draw.
DEFAULT_ERRORS = Path("results/subsets/sonnet5_cc_effort_high_errors.jsonl")
DEFAULT_OUT = Path("results/subsets/graph_recovery_sonnet_errors_10.jsonl")

CLASSES = ("supported", "contradicted", "not_mentioned")
BENCHMARKS = ("climatecheck", "triviaplus")

#: Derived from `src.score.LENGTH_BANDS`, never typed: the exclusive upper edge of its
#: third band. Re-banding the corpus moves this automatically instead of leaving a stale
#: literal that still runs.
SHORT_BANDS: tuple[str, ...] = LENGTH_BAND_NAMES[:3]
MAX_EVIDENCE_CHARS: int = LENGTH_BANDS[2][2]        # the `2.5K-5K` band's upper edge


def read_jsonl(path: Path) -> list[dict[str, Any]]:
    return [json.loads(line) for line in
            path.read_text(encoding="utf-8").splitlines() if line.strip()]


#: Condition `UN`'s fourth verdict: a declined judgement, never an error.
_UNSURE: str = "unsure"


def eligible(items: list[dict[str, Any]], baseline: list[dict[str, Any]]
             ) -> tuple[list[dict[str, Any]], dict[str, str]]:
    """The pool, and each pooled item's baseline prediction.

    "Wrong" is the **3-class** comparison (`pred_3class != gold_3class`), which is
    what the baseline's own `gold_3class` column supports directly. A binary reading
    would call a `contradicted` item predicted `not_mentioned` *correct*, because both
    map to `gold_binary` 1, and quietly change the item set.
    """
    by_id = {i["item_id"]: i for i in items}
    pool: list[dict[str, Any]] = []
    wrong_pred: dict[str, str] = {}
    for row in baseline:
        if row["pred_3class"] == row["gold_3class"]:
            continue
        # An item the baseline declined to judge (condition UN's `unsure`) is not an item
        # it got wrong. Gold is never `unsure`, so the inequality above admits every
        # abstention, and this module's whole premise ("these are the baseline's errors")
        # would then be false for those rows. `_UNSURE` is spelled out to match this
        # module's independence from `src`; pinned against `src.parse.UNSURE` by test.
        if row["pred_3class"] == _UNSURE:
            continue
        item = by_id.get(row["item_id"])
        if item is None:                       # not in this item file
            continue
        if item["evidence_chars"] >= MAX_EVIDENCE_CHARS:
            continue
        pool.append(item)
        wrong_pred[item["item_id"]] = row["pred_3class"]
    return pool, wrong_pred


def draw(pool: list[dict[str, Any]], per_benchmark: int) -> list[dict[str, Any]]:
    """Coverage-first greedy: least-represented class, then least-represented band.

    Deterministic without a seed: every tie is broken on a fixed order, so there is no
    shuffle to reproduce. That is deliberate at n=5: a seeded shuffle would make the draw
    look arbitrary when in fact each of the five picks is forced by the coverage rule.
    """
    by_cell: dict[tuple[str, str, str], list[dict[str, Any]]] = defaultdict(list)
    for item in pool:
        by_cell[(item["benchmark"], item["gold_3class"],
                 length_band(item["evidence_chars"]))].append(item)
    for bucket in by_cell.values():
        bucket.sort(key=lambda i: i["item_id"])

    picked: list[dict[str, Any]] = []
    seen_clusters: set[str] = set()
    for benchmark in BENCHMARKS:
        taken: dict[tuple[str, str], int] = defaultdict(int)
        class_n: Counter = Counter()
        band_n: Counter = Counter()
        for _ in range(per_benchmark):
            best = None
            for gold in CLASSES:
                for band in SHORT_BANDS:
                    stock = by_cell[(benchmark, gold, band)]
                    if taken[(gold, band)] >= len(stock):
                        continue
                    # least-represented class, then least-represented band, then the
                    # bigger pool (so the tail is not exhausted first), then fixed order.
                    key = (class_n[gold], band_n[band], -len(stock),
                           CLASSES.index(gold), SHORT_BANDS.index(band))
                    if best is None or key < best[0]:
                        best = (key, gold, band)
            if best is None:                    # the pool is exhausted for this half
                break
            _, gold, band = best
            stock = by_cell[(benchmark, gold, band)]
            # Cluster diversity first: a claim not yet drawn outranks one already
            # represented, so ten items are ten clusters wherever the pool allows.
            remaining = [i for i in stock if i["item_id"] not in
                         {p["item_id"] for p in picked}]
            fresh = [i for i in remaining if i["cluster_id"] not in seen_clusters]
            chosen = (fresh or remaining)[0]
            picked.append(chosen)
            seen_clusters.add(chosen["cluster_id"])
            taken[(gold, band)] += 1
            class_n[gold] += 1
            band_n[band] += 1
    picked.sort(key=lambda i: i["item_id"])
    return picked


def row_of(item: dict[str, Any], wrong_pred: dict[str, str]) -> dict[str, Any]:
    """One predictions-shaped row. Ids, labels, counts and bands only."""
    return {
        "item_id": item["item_id"],
        "benchmark": item["benchmark"],
        "cluster_id": item["cluster_id"],
        "gold_3class": item["gold_3class"],
        "gold_binary": item["gold_binary"],
        "evidence_chars": item["evidence_chars"],
        "candidate_chars": item["candidate_chars"],
        "length_band": length_band(item["evidence_chars"]),
        # What the baseline answered, so a recovery table needs no re-join. It is a
        # label, not source text.
        "baseline_pred_3class": wrong_pred[item["item_id"]],
        "baseline_run_id": "20260815T180545Z_condA_effort_high",
    }


def report(picked: list[dict[str, Any]], pool: list[dict[str, Any]],
           wrong_pred: dict[str, str], per_benchmark: int) -> None:
    print(f"eligible pool: {len(pool)} item(s) "
          f"(wrong in the baseline AND evidence_chars < {MAX_EVIDENCE_CHARS:,})")
    for benchmark in BENCHMARKS:
        n_pool = sum(1 for i in pool if i["benchmark"] == benchmark)
        n_drew = sum(1 for i in picked if i["benchmark"] == benchmark)
        print(f"  {benchmark:13s} pool {n_pool:4d}   drew {n_drew}")
        if n_drew < per_benchmark:
            # Never pad, never duplicate, never substitute: print it and continue.
            print(f"  ⚠️ SHORTFALL: {benchmark} supplied {n_drew} of "
                  f"{per_benchmark} requested; the draw continues short.")
    print(f"\ndrew {len(picked)} item(s)\n")
    header = f"{'item_id':48s} {'bench':13s} {'gold':14s} {'baseline':14s} " \
             f"{'ev_chars':>9s} {'band':9s}"
    print(header)
    print("-" * len(header))
    for item in picked:
        print(f"{item['item_id']:48s} {item['benchmark']:13s} "
              f"{item['gold_3class']:14s} {wrong_pred[item['item_id']]:14s} "
              f"{item['evidence_chars']:9,d} "
              f"{length_band(item['evidence_chars']):9s}")
    print()
    for benchmark in BENCHMARKS:
        half = [i for i in picked if i["benchmark"] == benchmark]
        if not half:
            continue
        bands = Counter(length_band(i["evidence_chars"]) for i in half)
        classes = Counter(i["gold_3class"] for i in half)
        chars = sorted(i["evidence_chars"] for i in half)
        print(f"{benchmark}: {len(half)} item(s), "
              f"{len({i['cluster_id'] for i in half})} distinct cluster(s)")
        print("  bands   " + "  ".join(f"{b}={bands[b]}" for b in SHORT_BANDS))
        print("  classes " + "  ".join(f"{c}={classes[c]}" for c in CLASSES))
        print(f"  evidence_chars min={chars[0]:,} "
              f"median={chars[len(chars) // 2]:,} max={chars[-1]:,}")
    print()


def main(argv: list[str] | None = None) -> int:
    configure_console()
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--items", type=Path, default=DEFAULT_ITEMS)
    parser.add_argument("--baseline", type=Path, default=DEFAULT_BASELINE)
    parser.add_argument("--errors", type=Path, default=DEFAULT_ERRORS,
                        help="the committed 234-item error list, used as a CROSS-CHECK")
    parser.add_argument("--out", type=Path, default=DEFAULT_OUT)
    parser.add_argument("--per-benchmark", type=int, default=5)
    parser.add_argument("--dry-run", action="store_true",
                        help="report the draw and write nothing")
    parser.add_argument("--force", action="store_true",
                        help="overwrite existing subset files")
    args = parser.parse_args(argv)

    items = read_jsonl(args.items)
    baseline = read_jsonl(args.baseline)
    print(f"loaded {len(items)} item(s) from {args.items}")
    print(f"loaded {len(baseline)} prediction(s) from {args.baseline}")

    pool, wrong_pred = eligible(items, baseline)

    # The committed error list is verified against the baseline, not trusted. A stale
    # file must surface as a failed assertion, never as a quietly different draw.
    all_wrong = {r["item_id"] for r in baseline
                 if r["pred_3class"] != r["gold_3class"]}
    if args.errors.exists():
        recorded = {r["item_id"] for r in read_jsonl(args.errors)}
        assert recorded == all_wrong, (
            f"{args.errors} disagrees with {args.baseline}: "
            f"{len(recorded - all_wrong)} only in the subset, "
            f"{len(all_wrong - recorded)} only in the baseline")
        print(f"cross-check: {args.errors.name} matches the baseline exactly "
              f"({len(recorded)} wrong item(s))")
    else:
        print(f"⚠️ {args.errors} is absent; the cross-check was SKIPPED, not passed")

    picked = draw(pool, args.per_benchmark)
    report(picked, pool, wrong_pred, args.per_benchmark)

    # Assertions, not hopes. Each of these silently corrupts the probe.
    ids = [i["item_id"] for i in picked]
    assert len(ids) == len(set(ids)), "duplicate item_id in the draw"
    assert set(ids) <= {i["item_id"] for i in items}, "an item was fabricated"
    assert set(ids) <= all_wrong, "an item the baseline got RIGHT reached the draw"
    for item in picked:
        assert item["evidence_chars"] < MAX_EVIDENCE_CHARS, (
            f"{item['item_id']} is {item['evidence_chars']} chars, outside the "
            f"first three bands")
        assert length_band(item["evidence_chars"]) in SHORT_BANDS

    # The single-item file must be a ClimateCheck one, and that is checked here rather
    # than assumed from the id sort. The gate exists because the first graph is inspected
    # by hand before the other nine are spent, and ClimateCheck is the MIT half.
    first = picked[0]
    if first["benchmark"] != "climatecheck":
        print(f"ABORT: the first item is {first['item_id']} "
              f"({first['benchmark']}), not a ClimateCheck one. The one-item probe file "
              f"is inspected by hand before nine more graphs are spent, and it was "
              f"specified as ClimateCheck.")
        return 1
    print(f"first item (the one-item probe): {first['item_id']}  "
          f"[{first['benchmark']}, gold {first['gold_3class']}, "
          f"{first['evidence_chars']:,} chars, "
          f"{length_band(first['evidence_chars'])}]")

    one_out = args.out.with_name(args.out.name.replace("_10.jsonl", "_1.jsonl"))
    assert one_out != args.out, (
        f"--out must end in _10.jsonl so the one-item file gets a distinct name; "
        f"got {args.out.name}")

    if args.dry_run:
        print("\n--dry-run: nothing written")
        return 0
    for path in (args.out, one_out):
        if path.exists() and not args.force:
            print(f"ABORT: {path} already exists. Pass --force to overwrite.")
            return 1

    args.out.parent.mkdir(parents=True, exist_ok=True)
    for path, rows in ((args.out, picked), (one_out, picked[:1])):
        write_items(path, [row_of(i, wrong_pred) for i in rows])
        print(f"wrote {path}  ({len(rows)} row(s))  sha256 {write_sha256(path)}")

    print("\nPin every arm to these files so they score the IDENTICAL items:")
    print(f"  --item-ids-from {one_out.as_posix()}     # the one-graph probe")
    print(f"  --item-ids-from {args.out.as_posix()}    # all ten")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
