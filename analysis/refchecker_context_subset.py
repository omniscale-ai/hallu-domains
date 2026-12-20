"""A 100-item draw from the pilot, stratified by benchmark x class x length band.

The draw is 50 items from each benchmark, with varied lengths and labels, for the
RefChecker-on-`claude-sonnet-5-cc` effort comparison, with `--claim-context` on.

**Why this exists rather than `--limit 100`.** `run.stratified_subsample` buckets on
`(benchmark, gold_3class)` **only**. It is blind to length, so `--limit 100` would spread
the labels evenly and let the length distribution fall wherever the item ids happen to
sort, and length is the one thing this draw has to control. The same blindness is a
silent hazard for the matched arms.

### What "vary the lengths" can and cannot mean here

The two benchmarks have completely different length shapes, and the draw does **not**
pretend otherwise:

* **ClimateCheck is an abstract corpus.** 227 of its 300 pilot items sit in `1K-2.5K`,
  and `>=20K` holds **3 items in the entire benchmark half**. An even draw across bands
  is not available, and manufacturing one would mean taking the same handful of long
  abstracts repeatedly.
* **TRIVIA+ is spread across all five bands**, so its draw genuinely varies.

So the rule is **proportional apportionment with a floor of one**: every band that has
any item in a cell contributes at least one, and the remainder is apportioned by the
cell's own shape using largest remainders — the same idiom `sample_matched_arms.py`
uses. That covers the tail without inventing a uniformity the data does not have.

**The result is therefore not length-matched between the benchmarks**, and no table
from it may read a benchmark difference as a length effect. It is length-*varied* within
each benchmark, which is what was asked. `T10` bands the results, so the per-band counts
below are what any length claim has to be checked against.

### What is held fixed

* **Labels stay balanced**: 17 / 17 / 16 per benchmark, so `--balanced` tables and T11's
  trivial baseline still mean what they mean on the full pilot.
* **Cluster diversity is maximised** the way `sample_pilot.py` does it: within a band,
  a claim not yet drawn wins the tie-break before any claim takes a second pair. On
  ClimateCheck one claim can carry up to 17 abstracts, so uniform sampling would shrink
  the effective n well below 50.
* **Seed 20260731**, the project-wide seed. The draw is byte-reproducible.

Output is a **predictions-shaped JSONL**, because that is what `run.py --item-ids-from`
reads (it takes `item_id` and ignores everything else). It carries ids, labels, lengths
and bands only — **no source text** — so it is committable under either licence.

It writes no item file and freezes nothing: `items/items_pilot.jsonl` is untouched,
and this is a pinning file for a comparison, not a new evaluation set.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import random
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any

from src.artifacts import configure_console, write_items, write_sha256
from src.score import LENGTH_BAND_NAMES, SEED, length_band

DEFAULT_ITEMS = Path("items/items_pilot.jsonl")
DEFAULT_OUT = Path("results/subsets/refchecker_effort_context_100.jsonl")
CLASSES = ("supported", "contradicted", "not_mentioned")
BENCHMARKS = ("climatecheck", "triviaplus")


def apportion(total: int, weights: dict[str, int]) -> dict[str, int]:
    """Split ``total`` across ``weights`` by largest remainder, floor 1 where non-zero.

    The floor is what makes the tail appear at all: ClimateCheck's ``>=20K`` band holds
    3 items in 300, so a purely proportional split would round it to zero and the draw
    would silently contain no long abstracts.

    When the floors alone exceed ``total`` the floors win and the largest cells give
    way, because a draw that covers every band is closer to what was asked than one that
    matches proportions and omits two of them.
    """
    live = {k: v for k, v in weights.items() if v > 0}
    if not live:
        return {}
    if len(live) >= total:                      # floors alone fill or overflow it
        order = sorted(live, key=lambda k: (-live[k], LENGTH_BAND_NAMES.index(k)))
        return {k: 1 for k in order[:total]}

    alloc = {k: 1 for k in live}
    remaining = total - len(live)
    pool = sum(live.values())
    exact = {k: remaining * v / pool for k, v in live.items()}
    for k in live:
        alloc[k] += int(exact[k])
    short = total - sum(alloc.values())
    # Largest fractional remainder first; band order breaks exact ties deterministically.
    by_rem = sorted(live, key=lambda k: (-(exact[k] - int(exact[k])),
                                         LENGTH_BAND_NAMES.index(k)))
    for k in by_rem[:short]:
        alloc[k] += 1
    # Never allocate more than a band actually holds; spill to the next band that has room.
    for k in list(alloc):
        if alloc[k] > live[k]:
            spill = alloc[k] - live[k]
            alloc[k] = live[k]
            for other in by_rem:
                room = live[other] - alloc[other]
                if room > 0:
                    take = min(room, spill)
                    alloc[other] += take
                    spill -= take
                    if not spill:
                        break
    return alloc


def draw(items: list[dict[str, Any]], per_benchmark: int, seed: int
         ) -> list[dict[str, Any]]:
    """The stratified draw. Deterministic given ``seed``."""
    rng = random.Random(seed)
    by_cell: dict[tuple[str, str, str], list[dict[str, Any]]] = defaultdict(list)
    for item in items:
        band = length_band(item["evidence_chars"])
        by_cell[(item["benchmark"], item["gold_3class"], band)].append(item)
    for bucket in by_cell.values():
        bucket.sort(key=lambda i: i["item_id"])   # stable before shuffling
        rng.shuffle(bucket)

    # 50 -> 17 / 17 / 16, largest remainder over equal shares.
    base, extra = divmod(per_benchmark, len(CLASSES))
    class_target = {c: base + (1 if n < extra else 0) for n, c in enumerate(CLASSES)}

    picked: list[dict[str, Any]] = []
    seen_clusters: set[str] = set()
    for benchmark in BENCHMARKS:
        for gold in CLASSES:
            weights = {b: len(by_cell[(benchmark, gold, b)]) for b in LENGTH_BAND_NAMES}
            alloc = apportion(class_target[gold], weights)
            for band, want in alloc.items():
                pool = by_cell[(benchmark, gold, band)]
                # Cluster diversity first, exactly as `sample_pilot.py` does it: a
                # claim not yet drawn outranks one already represented. On ClimateCheck a
                # claim carries up to 17 abstracts, so without this the effective sample
                # size collapses well below the nominal 50.
                fresh = [i for i in pool if i["cluster_id"] not in seen_clusters]
                reused = [i for i in pool if i["cluster_id"] in seen_clusters]
                chosen = (fresh + reused)[:want]
                for item in chosen:
                    seen_clusters.add(item["cluster_id"])
                picked.extend(chosen)
    picked.sort(key=lambda i: i["item_id"])
    return picked


def row_of(item: dict[str, Any]) -> dict[str, Any]:
    """One predictions-shaped row: ids, labels, lengths and bands only."""
    return {
        "item_id": item["item_id"],
        "benchmark": item["benchmark"],
        "cluster_id": item["cluster_id"],
        "gold_3class": item["gold_3class"],
        "gold_binary": item["gold_binary"],
        "evidence_chars": item["evidence_chars"],
        "candidate_chars": item["candidate_chars"],
        "length_band": length_band(item["evidence_chars"]),
    }


def report(picked: list[dict[str, Any]]) -> None:
    print(f"drew {len(picked)} item(s)\n")
    for benchmark in BENCHMARKS:
        half = [i for i in picked if i["benchmark"] == benchmark]
        print(f"--- {benchmark}: {len(half)} item(s), "
              f"{len({i['cluster_id'] for i in half})} distinct cluster(s) ---")
        header = " ".join(f"{b:>9s}" for b in LENGTH_BAND_NAMES)
        print(f"{'class':15s} {header}   total")
        counts = Counter((i["gold_3class"], length_band(i["evidence_chars"]))
                         for i in half)
        for gold in CLASSES:
            row = [counts[(gold, b)] for b in LENGTH_BAND_NAMES]
            print(f"{gold:15s} " + " ".join(f"{v:9d}" for v in row) + f"   {sum(row)}")
        band_totals = [sum(counts[(g, b)] for g in CLASSES) for b in LENGTH_BAND_NAMES]
        print(f"{'ALL':15s} " + " ".join(f"{v:9d}" for v in band_totals)
              + f"   {len(half)}")
        chars = sorted(i["evidence_chars"] for i in half)
        print(f"  evidence_chars: min={chars[0]:,} median={chars[len(chars)//2]:,} "
              f"max={chars[-1]:,}\n")


def main(argv: list[str] | None = None) -> int:
    configure_console()
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--items", type=Path, default=DEFAULT_ITEMS)
    parser.add_argument("--out", type=Path, default=DEFAULT_OUT)
    parser.add_argument("--per-benchmark", type=int, default=50)
    parser.add_argument("--seed", type=int, default=SEED)
    parser.add_argument("--dry-run", action="store_true",
                        help="report the draw and write nothing")
    parser.add_argument("--force", action="store_true",
                        help="overwrite an existing subset file")
    args = parser.parse_args(argv)

    items = [json.loads(line) for line in
             args.items.read_text(encoding="utf-8").splitlines() if line.strip()]
    print(f"loaded {len(items)} item(s) from {args.items}")

    picked = draw(items, args.per_benchmark, args.seed)
    report(picked)

    # Assertions, not hopes: every one of these silently corrupts a comparison.
    ids = [i["item_id"] for i in picked]
    assert len(ids) == len(set(ids)), "duplicate item_id in the draw"
    source_ids = {i["item_id"] for i in items}
    assert set(ids) <= source_ids, "an item was fabricated rather than drawn"
    for benchmark in BENCHMARKS:
        n = sum(1 for i in picked if i["benchmark"] == benchmark)
        assert n == args.per_benchmark, f"{benchmark}: drew {n}, wanted {args.per_benchmark}"

    if args.dry_run:
        print("--dry-run: nothing written")
        return 0
    if args.out.exists() and not args.force:
        print(f"ABORT: {args.out} already exists. Pass --force to overwrite.")
        return 1

    args.out.parent.mkdir(parents=True, exist_ok=True)
    write_items(args.out, [row_of(i) for i in picked])
    digest = write_sha256(args.out)
    print(f"wrote {args.out}  ({len(picked)} rows)")
    print(f"sha256 {digest}")
    print("\nPin every arm to this file so they score the IDENTICAL items:")
    print(f"  --item-ids-from {args.out.as_posix()}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
