"""Build the big final-benchmark pilot: the final pilot's 600 statements plus more, a bigger copy of the final benchmark.

The remaining runs were capped at $100, so instead of the whole final matched benchmark
(``items/items_bandmatched_four_*``, 1,956 + 2,009 statements) the configurations run on a pilot sized to cost about
$90 without the document cache, counting the answers that already exist (plain Sonnet 5.5, plain Opus 5.5 and the
wrapper answered every statement of the benchmark; the claim-fix wrapper all of the scientific half and 179 general
statements; the final pilot's three briefs runs wrote briefs for all of its 600).

What is kept:

* **the final pilot, whole** (``items/items_final_pilot_*``): every one of its 600 rows is in the big
  pilot, so the answers, briefs and runs already made on them carry over, and the final pilot stays a part of it.
* **halves in the benchmark's own proportion** (1,956 : 2,009), as in the final matched benchmark, not equal halves.
* **each half's make-up, from its own arm**, by largest remainder with the final pilot's counts as floors: first
  every (length step, matched label), so inside every length band the label mix is the arm's and the bands and the
  ``>=20K`` steps hold the arm's shares (the benchmark matches its arms on exactly these shares, so the halves stay
  matched); then source x label x version inside each, the version saying whether a statement is also in the
  three-class version. Label totals are then brought as close to their shares as moves inside one step
  allow, and source, label and version totals as moves inside one (step, matched label) allow, never below a floor.
* **the clusters**: the added statements are drawn as whole clusters (MSumBench as whole summaries in the fewest
  articles) by the final pilot's own search (``src.sample_final_pilot``), from the rows the final pilot does not
  hold, so every unit in the big pilot is complete. A cell that whole units cannot fill to its share (CAP's
  unsupported 12K-20K answers sit in papers of seven) is held where it is and its place goes to another source of the
  same (step, matched label), so the band's label mix does not move.
* **the lengths inside every band**: an added one-statement unit is then swapped for an undrawn one in exactly the
  same cell while that brings the band's mean and median document length (final pilot and additions together)
  closer to the arm's for that source (``polish_lengths``); MSumBench is drawn per step at the step's mean already.

Only cell counts and structure enter any choice, never an answer a detector gave. Seeded (20260731), deterministic.

Every row is a verbatim row of the final benchmark (same ``item_id``, same strata, nothing added).
The files are wired into the run path: ``src/paths.py`` (``FINAL_BIGPILOT_ITEMS`` / ``_SHA256``, the tier
``results/full_final_bigpilot_runs/``) and ``src.final_benchmark.is_final_family_file`` know these files, so a run on them
takes the final benchmark's run path (the lenient prompt by default, the text digests, the pictures, a fresh cache, both
versions' tables); ``BIGPILOT=1`` on the drivers; ``src.bigpilot_reuse`` names the full-benchmark runs reused on it.
The paper reports this statement set only.

Usage::

    python -m src.sample_final_bigpilot --dry-run     # build + every check; writes nothing
    python -m src.sample_final_bigpilot               # refuses to overwrite; --force redraws
"""

from __future__ import annotations

import argparse
import json
import logging
import statistics
import sys
from bisect import bisect_left, insort
from collections import Counter
from pathlib import Path
from typing import Any, Callable, Final, Hashable, Mapping, Sequence

from src import final_benchmark as FB
from src.artifacts import sha256_file, write_items, write_sha256, write_text_retry
from src.paths import FINAL_BENCHMARK_ITEMS, FINAL_PILOT_ITEMS
from src.sample_final_pilot import (ARMS, EXPECTED_ARM_ROWS, SEED, SOURCES, STEPS, SUMMARY_SOURCE, TWO_LABELS,
                                    FinalPilotError, _draw_summaries, _draw_whole_clusters, _lengths, _marginals,
                                    _matched_of_cell, _part, cell_key, cell_order, cluster_stats, fine_label,
                                    labels_of, matched_label, unit_of)
from src.schema import validate_item

logger = logging.getLogger(__name__)

Item = dict[str, Any]

#: Statements in the big pilot, both halves together. Chosen so that one run of every configuration of the final
#: grid (Sonnet 5.5's seven, plain Opus 5.5, GPT-6 Luna's seven) is projected to cost about $90 without the
#: document cache, counting the existing answers, by the project's API cost method.
TOTAL: Final[int] = 970
BIGPILOT_ITEMS: Final[dict[str, Path]] = {
    "scientific": Path("items/items_final_bigpilot_scientific.jsonl"),
    "general": Path("items/items_final_bigpilot_general.jsonl"),
}
REPORT_JSON: Final[Path] = Path("results/final_bigpilot_sampling_report.json")
#: The most swaps the length polish makes in one band (it stops sooner when no swap helps).
POLISH_ROUNDS: Final[int] = 300


def arm_sizes(total: int) -> dict[str, int]:
    """Both halves in the benchmark's own proportion (1,956 : 2,009)."""
    n = sum(EXPECTED_ARM_ROWS.values())
    sci = round(total * EXPECTED_ARM_ROWS["scientific"] / n)
    return {"scientific": sci, "general": total - sci}


# ---------------------------------------------------------------------------------------
# the allocation, with the final pilot's counts as floors
# ---------------------------------------------------------------------------------------
def _apportion(total: int, pools: Mapping[Hashable, int], floors: Mapping[Hashable, int],
               order: Sequence[Hashable], capacity: Mapping[Hashable, int] | None = None) -> dict[Hashable, int]:
    """Largest remainder over ``order``, every key at least its floor and at most its capacity (its pool unless
    ``capacity`` says less).

    Seats go one at a time to the key furthest below its exact share ``total * pool / P`` (integer arithmetic,
    because floating-point shares can mis-order keys that are tied); if the floors alone overshoot, seats come off the keys furthest above it, never
    below a floor. Ties go to the fixed key order.
    """
    cap = {k: pools[k] if capacity is None else min(pools[k], capacity.get(k, pools[k])) for k in order}
    P = sum(pools[k] for k in order)
    rank = {k: i for i, k in enumerate(order)}
    seats = {k: max(floors.get(k, 0), min(cap[k], total * pools[k] // P)) for k in order}

    def short(k: Hashable) -> int:          # (exact share - seats) * P
        return total * pools[k] - seats[k] * P

    while sum(seats.values()) < total:
        room = [k for k in order if seats[k] < cap[k]]
        if not room:
            raise FinalPilotError(f"cannot place {total} seats in pools of {P}")
        seats[max(room, key=lambda k: (short(k), -rank[k]))] += 1
    while sum(seats.values()) > total:
        spare = [k for k in order if seats[k] > floors.get(k, 0)]
        if not spare:
            raise FinalPilotError(f"the floors alone exceed {total} seats")
        seats[min(spare, key=lambda k: (short(k), rank[k]))] -= 1
    return seats


def _rebalance(quota: dict[Hashable, int], pools: Mapping[Hashable, int], floors: Mapping[Hashable, int],
               group: Callable[[Hashable], Hashable], dims: Sequence[Callable[[Hashable], Hashable]],
               order: Sequence[Hashable], capacity: Mapping[Hashable, int] | None = None) -> dict[Hashable, int]:
    """``src.sample_final_pilot._rebalance`` with floors: single seats move between keys of one group while that
    brings the keys and every dimension's totals strictly closer to their shares; a key never drops below its
    floor nor rises above its capacity (its pool unless ``capacity`` says less). Group totals never change."""
    quota = {k: quota.get(k, 0) for k in order if pools.get(k, 0)}
    cap = {k: pools[k] if capacity is None else min(pools[k], capacity.get(k, pools[k])) for k in quota}
    total, pool = sum(quota.values()), sum(pools[k] for k in quota)
    rank = {k: i for i, k in enumerate(order)}

    def miss(seats: int, weight: int) -> int:
        return seats * pool - total * weight

    dim_pool = [Counter() for _ in dims]
    dim_seats = [Counter() for _ in dims]
    for k in quota:
        for d, f in enumerate(dims):
            dim_pool[d][f(k)] += pools[k]
            dim_seats[d][f(k)] += quota[k]
    members: dict[Hashable, list[Hashable]] = {}
    for k in quota:
        members.setdefault(group(k), []).append(k)
    while True:
        best = None
        for keys in members.values():
            for a in keys:
                if quota[a] <= floors.get(a, 0):
                    continue
                for b in keys:
                    if b == a or quota[b] >= cap[b]:
                        continue
                    delta = (miss(quota[a] - 1, pools[a]) ** 2 - miss(quota[a], pools[a]) ** 2
                             + miss(quota[b] + 1, pools[b]) ** 2 - miss(quota[b], pools[b]) ** 2)
                    for d, f in enumerate(dims):
                        va, vb = f(a), f(b)
                        if va == vb:
                            continue
                        sa, sb, pa, pb = dim_seats[d][va], dim_seats[d][vb], dim_pool[d][va], dim_pool[d][vb]
                        delta += (miss(sa - 1, pa) ** 2 - miss(sa, pa) ** 2
                                  + miss(sb + 1, pb) ** 2 - miss(sb, pb) ** 2)
                    key = (delta, rank[a], rank[b])
                    if delta < 0 and (best is None or key < best[0]):
                        best = (key, a, b)
        if best is None:
            return quota
        _, a, b = best
        quota[a] -= 1
        quota[b] += 1
        for d, f in enumerate(dims):
            dim_seats[d][f(a)] -= 1
            dim_seats[d][f(b)] += 1


def _group(cell: str) -> tuple[str, str]:
    return _part(cell, 2), _matched_of_cell(cell)


def allocate(arms: Mapping[str, Sequence[Item]], pilot: Mapping[str, Sequence[Item]], three_ids: set[str],
             sizes: Mapping[str, int], held: Mapping[tuple[str, str], int] | None = None) -> dict[str, dict[str, int]]:
    """Seats per cell for each half: its arm's shares, the final pilot's counts as floors (see the docstring).

    ``held`` caps a cell (``(arm, cell) -> seats``) that whole units cannot fill to its share (``unreachable``);
    its seat goes to another cell of the same (step, matched label), so the band's label mix does not move.
    """
    held = held or {}
    quota: dict[str, dict[str, int]] = {}
    order = cell_order()
    for arm in ARMS:
        cells = Counter(cell_key(r, three_ids) for r in arms[arm])
        have = Counter(cell_key(r, three_ids) for r in pilot[arm])
        cap = {c: held.get((arm, c), n) for c, n in cells.items()}
        g_pool, g_have = Counter(), Counter()
        for c, n in cells.items():
            g_pool[_group(c)] += n
        for c, n in have.items():
            g_have[_group(c)] += n
        # 1. (length step, matched label): the arm's shares, so every band holds the arm's label mix
        g_order = [(s, g) for s in STEPS for g in labels_of(s) if g_pool[(s, g)]]
        g_seats = _apportion(sizes[arm], g_pool, g_have, g_order)
        g_seats = _rebalance(g_seats, g_pool, g_have, group=lambda k: k[0],
                             dims=[lambda k: (labels_of(k[0]) == TWO_LABELS, k[1])], order=g_order)
        # 2. source x label x version inside each (step, matched label), then their totals
        got: dict[str, int] = {}
        for g in g_order:
            inside = [c for c in order if cells.get(c) and _group(c) == g]
            if g_seats[g]:
                got.update(_apportion(g_seats[g], cells, have, inside, capacity=cap))
        got = _rebalance(got, cells, have, group=_group,
                         dims=[lambda c: _part(c, 0), lambda c: _part(c, 1), lambda c: _part(c, 3)],
                         order=[c for c in order if cells.get(c)], capacity=cap)
        quota[arm] = {c: v for c, v in got.items() if v}
        if sum(quota[arm].values()) != sizes[arm]:
            raise FinalPilotError(f"{arm}: allocated {sum(quota[arm].values())} seats, not {sizes[arm]}")
        short = {c: have[c] - quota[arm].get(c, 0) for c in have if have[c] > quota[arm].get(c, 0)}
        if short:
            raise FinalPilotError(f"{arm}: a cell holds fewer seats than the final pilot already has: {short}")
    return quota


# ---------------------------------------------------------------------------------------
# the draw: the final pilot, plus whole units from what it does not hold
# ---------------------------------------------------------------------------------------
def _additions(rows: Sequence[Item], quota: Mapping[str, int], pilot_rows: Sequence[Item], three_ids: set[str],
               source: str) -> tuple[list[Item], dict[str, str], dict[str, int]]:
    """One source's pool (the arm's rows the final pilot does not hold), each row's cell, and the seats to add."""
    cell_of = {r["item_id"]: cell_key(r, three_ids) for r in rows}
    have = Counter(cell_of[r["item_id"]] for r in pilot_rows)
    taken = {r["item_id"] for r in pilot_rows}
    pool = [r for r in rows if r["strata"]["arm_source"] == source and r["item_id"] not in taken]
    add = {c: n - have.get(c, 0) for c, n in quota.items() if _part(c, 0) == source and n > have.get(c, 0)}
    return pool, cell_of, add


def unreachable(pool: Sequence[Item], cell_of: Mapping[str, str], add: Mapping[str, int]) -> dict[str, int]:
    """Cells whose added seats no set of whole units can give: cell -> the most it can take without overshooting.

    A unit (a cluster; an MSumBench summary) is drawn whole, so a cell can grow only by sums of its units' counts
    in it: CAP's last unsupported 12K-20K answers sit in two papers of seven, so that cell can take 0 or 7, never 1.
    """
    units: dict[str, Counter] = {}
    for r in pool:
        units.setdefault(unit_of(r), Counter())[cell_of[r["item_id"]]] += 1
    out: dict[str, int] = {}
    for c, want in add.items():
        reach = {0}
        for n in (u[c] for u in units.values() if u.get(c)):
            reach |= {x + n for x in reach if x + n <= want}
        if want not in reach:
            out[c] = max(reach)
    return out


def _median_swapped(A: Sequence[int], out: int, inn: int) -> float:
    """The median of sorted ``A`` with one ``out`` taken away and ``inn`` put in."""
    j = bisect_left(A, out)
    if j == len(A) or A[j] != out:
        raise FinalPilotError(f"length {out} is not in the band it is swapped out of")
    B = list(A[:j]) + list(A[j + 1:])
    insort(B, inn)
    n = len(B)
    return float(B[n // 2]) if n % 2 else (B[n // 2 - 1] + B[n // 2]) / 2


def polish_lengths(pool: Sequence[Item], fixed: Sequence[Item], drawn: Sequence[Item],
                   ref: Sequence[Item], three_ids: set[str]) -> list[Item]:
    """Bring each length band's document lengths closer to the arm's, without touching a single cell.

    A drawn statement that is a unit on its own (a one-statement cluster) is swapped for an undrawn one-statement
    unit in exactly the same cell (source, label, step, version), so every cell stays filled exactly and no cluster
    size moves; a swap is kept only when it lowers, for that band, ``|mean / arm mean - 1| + |median / arm median -
    1|`` of the document lengths of the final pilot's and the added statements together (the arm's rows of the
    same source and band as reference). Greedy, best swap first, deterministic.
    """
    units = Counter(unit_of(r) for r in pool)       # the pool holds whole units, the drawn ones included
    single = lambda r: units[unit_of(r)] == 1                                   # noqa: E731
    band = lambda r: r["strata"]["arm_band"]                                    # noqa: E731
    cell = lambda r: (r["strata"]["arm_step"], fine_label(r), r["item_id"] in three_ids)  # noqa: E731
    drawn = list(drawn)
    taken = {r["item_id"] for r in drawn}
    spare: dict[tuple, list[Item]] = {}
    for r in sorted(pool, key=lambda r: r["item_id"]):
        if r["item_id"] not in taken and single(r):
            spare.setdefault(cell(r), []).append(r)
    for b in dict.fromkeys(band(r) for r in drawn):
        ref_l = [r["evidence_chars"] for r in ref if band(r) == b]
        if not ref_l:
            continue
        ref_mean, ref_med = statistics.fmean(ref_l), statistics.median(ref_l)
        for _ in range(POLISH_ROUNDS):
            union = sorted([r["evidence_chars"] for r in fixed if band(r) == b]
                           + [r["evidence_chars"] for r in drawn if band(r) == b])
            n, total = len(union), sum(union)
            now = abs(total / n / ref_mean - 1) + abs(statistics.median(union) / ref_med - 1)
            best = None
            for i, r in enumerate(drawn):
                if band(r) != b or not single(r):
                    continue
                for s in spare.get(cell(r), ()):
                    x, y = r["evidence_chars"], s["evidence_chars"]
                    after = (abs((total - x + y) / n / ref_mean - 1)
                             + abs(_median_swapped(union, x, y) / ref_med - 1))
                    key = (after, r["item_id"], s["item_id"])
                    if after < now - 1e-12 and (best is None or key < best[0]):
                        best = (key, i, s)
            if best is None:
                break
            _, i, s = best
            out = drawn[i]
            spare[cell(out)].append(out)
            spare[cell(out)].sort(key=lambda r: r["item_id"])
            spare[cell(s)].remove(s)
            drawn[i] = s
    return drawn


def draw_arm(rows: Sequence[Item], arm: str, quota: Mapping[str, int], pilot_rows: Sequence[Item],
             three_ids: set[str]) -> list[Item]:
    """The final pilot's rows, plus each source's added seats filled with whole units (its own search), the
    whole-cluster sources then polished so every length band's lengths sit closer to the arm's."""
    chosen = list(pilot_rows)
    for source in SOURCES:
        pool, cell_of, add = _additions(rows, quota, pilot_rows, three_ids, source)
        if not add:
            continue
        if source == SUMMARY_SOURCE:        # drawn per step at the step's own mean length already
            chosen += _draw_summaries(pool, cell_of, add, f"bigpilot|{arm}|{source}")
            continue
        drawn = _draw_whole_clusters(pool, cell_of, add, f"bigpilot|{arm}|{source}")
        fixed = [r for r in pilot_rows if r["strata"]["arm_source"] == source]
        ref = [r for r in rows if r["strata"]["arm_source"] == source]
        chosen += polish_lengths(pool, fixed, drawn, ref, three_ids)
    return sorted(chosen, key=lambda r: r["item_id"])


def allocate_reachable(arms: Mapping[str, Sequence[Item]], pilot: Mapping[str, Sequence[Item]], three_ids: set[str],
                       sizes: Mapping[str, int]) -> tuple[dict[str, dict[str, int]], dict[tuple[str, str], int]]:
    """``allocate``, then hold every cell whole units cannot fill (``unreachable``) and allocate again, until none."""
    held: dict[tuple[str, str], int] = {}
    for _ in range(10):
        quota = allocate(arms, pilot, three_ids, sizes, held)
        more: dict[tuple[str, str], int] = {}
        for arm in ARMS:
            have = Counter(cell_key(r, three_ids) for r in pilot[arm])
            for source in SOURCES:
                pool, cell_of, add = _additions(arms[arm], quota[arm], pilot[arm], three_ids, source)
                for c, reach in unreachable(pool, cell_of, add).items():
                    more[(arm, c)] = have.get(c, 0) + reach
        if not more:
            return quota, held
        held.update(more)
    raise FinalPilotError("the allocation kept asking for cells that whole units cannot fill")


# ---------------------------------------------------------------------------------------
# the checks
# ---------------------------------------------------------------------------------------
def _check_half(arm: str, big: Sequence[Item], rows: Sequence[Item], pilot_rows: Sequence[Item],
                quota: Mapping[str, int], three_ids: set[str], size: int) -> None:
    by_id = {r["item_id"]: r for r in rows}
    ids = [r["item_id"] for r in big]
    if len(big) != size:
        raise FinalPilotError(f"{arm}: drew {len(big)}, wanted {size}")
    if len(set(ids)) != len(ids) or ids != sorted(ids):
        raise FinalPilotError(f"{arm}: a statement twice, or not in item-id order")
    missing = {r["item_id"] for r in pilot_rows} - set(ids)
    if missing:
        raise FinalPilotError(f"{arm}: {len(missing)} final-pilot statements are not in the big pilot")
    for r in big:
        if by_id.get(r["item_id"]) != r:          # byte for byte the benchmark's row
            raise FinalPilotError(f"{arm}: {r['item_id']} is not a verbatim row of the final benchmark")
        if r["strata"].get("arm") != arm:
            raise FinalPilotError(f"{arm}: {r['item_id']} carries strata.arm={r['strata'].get('arm')!r}")
        validate_item(r)
    got = Counter(cell_key(r, three_ids) for r in big)
    if dict(got) != dict(quota):
        off = {k: got.get(k, 0) - quota.get(k, 0) for k in set(got) | set(quota) if got.get(k, 0) != quota.get(k, 0)}
        raise FinalPilotError(f"{arm}: the draw does not fill every cell exactly: {off}")
    in_arm = Counter(unit_of(r) for r in rows)
    for unit, n in Counter(unit_of(r) for r in big).items():
        if n != in_arm[unit]:
            raise FinalPilotError(f"{arm}: {unit} drawn partially ({n} of {in_arm[unit]})")


def matching_table(big: Mapping[str, Sequence[Item]]) -> dict[str, dict[str, list[int]]]:
    """step -> matched label -> [scientific, general] counts."""
    out: dict[str, dict[str, list[int]]] = {}
    for step in STEPS:
        row = {label: [sum(1 for r in big[arm] if r["strata"]["arm_step"] == step and matched_label(r) == label)
                       for arm in ARMS] for label in labels_of(step)}
        if any(sum(v) for v in row.values()):
            out[step] = row
    return out


# ---------------------------------------------------------------------------------------
# the build and its report
# ---------------------------------------------------------------------------------------
def build(total: int = TOTAL) -> dict[str, Any]:
    try:
        arms = FB.complete_items()          # both files, checked against their pinned sha256
        pilot = FB.pilot_items()            # the final pilot, checked against its pinned sha256
        three_ids = FB.three_class_ids()
    except FB.FinalBenchmarkError as exc:
        raise FinalPilotError(str(exc)) from exc
    for arm in ARMS:
        if len(arms[arm]) != EXPECTED_ARM_ROWS[arm]:
            raise FinalPilotError(f"{arm}: {len(arms[arm])} rows, the final benchmark froze {EXPECTED_ARM_ROWS[arm]}")
    sizes = arm_sizes(total)
    for arm in ARMS:
        if sizes[arm] < len(pilot[arm]):
            raise FinalPilotError(f"{arm}: {sizes[arm]} statements cannot hold the final pilot's {len(pilot[arm])}")
    quota, held = allocate_reachable(arms, pilot, three_ids, sizes)
    big = {arm: draw_arm(arms[arm], arm, quota[arm], pilot[arm], three_ids) for arm in ARMS}
    for arm in ARMS:
        _check_half(arm, big[arm], arms[arm], pilot[arm], quota[arm], three_ids, sizes[arm])

    report: dict[str, Any] = {
        "generated_by": "python -m src.sample_final_bigpilot",
        "seed": SEED,
        "total": total,
        "sizes": sizes,
        "contains": {"path": [str(p).replace("\\", "/") for p in FINAL_PILOT_ITEMS.values()],
                     "sha256": {arm: sha256_file(p) for arm, p in FINAL_PILOT_ITEMS.items()}},
        "inputs": {arm: {"path": str(p).replace("\\", "/"), "sha256": sha256_file(p)}
                   for arm, p in FINAL_BENCHMARK_ITEMS.items()},
        "matching": matching_table(big),
        # cells held below their share because whole units cannot fill them (their seats went to the same band
        # and label in other sources)
        "held": {f"{arm}|{cell}": seats for (arm, cell), seats in sorted(held.items())},
        "arms": {},
    }
    for arm in ARMS:
        rows, drawn = arms[arm], big[arm]
        report["arms"][arm] = {
            "arm_rows": len(rows),
            "big_pilot_rows": len(drawn),
            "added_rows": len(drawn) - len(pilot[arm]),
            "marginals": {"arm": _marginals(rows, three_ids), "big_pilot": _marginals(drawn, three_ids)},
            "cluster_structure": {
                s: {"arm": cluster_stats([r for r in rows if r["strata"]["arm_source"] == s]),
                    "big_pilot": cluster_stats([r for r in drawn if r["strata"]["arm_source"] == s])}
                for s in SOURCES if any(r["strata"]["arm_source"] == s for r in rows)},
            "evidence_chars": {"arm": _lengths(rows), "big_pilot": _lengths(drawn)},
            "allocation": dict(sorted(quota[arm].items(), key=lambda kv: cell_order().index(kv[0]))),
        }
    return {"big": big, "report": report}


def _print_summary(report: Mapping[str, Any]) -> None:
    for arm, a in report["arms"].items():
        n, size = a["arm_rows"], a["big_pilot_rows"]
        mm, am = a["marginals"]["big_pilot"], a["marginals"]["arm"]
        print(f"\n{arm}: {n:,} -> {size} (the final pilot's 300 + {a['added_rows']})")
        for dim in ("source", "label", "two_class", "band", "version"):
            cells = "  ".join(f"{k} {mm[dim].get(k, 0)} ({100 * mm[dim].get(k, 0) / size:.1f}% vs {100 * v / n:.1f}%)"
                              for k, v in am[dim].items())
            print(f"  {dim:<9} {cells}")
        for source, cs in a["cluster_structure"].items():
            p, q = cs["big_pilot"], cs["arm"]
            print(f"  {source:<23} clusters {p['clusters']:>3} · per cluster {p['mean_size']:.2f} vs {q['mean_size']:.2f}"
                  f" · effective {p['effective_size']:.2f} vs {q['effective_size']:.2f}")
        L = a["evidence_chars"]
        print(f"  length    median {L['big_pilot']['median']:,.0f} vs {L['arm']['median']:,.0f} · "
              f"mean {L['big_pilot']['mean']:,.0f} vs {L['arm']['mean']:,.0f}")
    sizes = report["sizes"]
    for cell, seats in report["held"].items():
        print(f"\nheld below its share (whole units cannot fill it): {cell} at {seats}")
    print("\nevery step, matched label: scientific / general (share of its half)")
    for step, row in report["matching"].items():
        print(f"  {step:<8} " + "  ".join(
            f"{label} {sci}/{gen} ({100 * sci / sizes['scientific']:.1f}% / {100 * gen / sizes['general']:.1f}%)"
            for label, (sci, gen) in row.items()))


def _main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--dry-run", action="store_true", help="build and check; write nothing")
    parser.add_argument("--force", action="store_true", help="overwrite the existing big-pilot files")
    parser.add_argument("--total", type=int, default=TOTAL, help=f"statements, both halves (default {TOTAL})")
    args = parser.parse_args(argv)
    for stream in (sys.stdout, sys.stderr):
        if hasattr(stream, "reconfigure"):
            stream.reconfigure(encoding="utf-8", errors="replace")
    logging.basicConfig(level=logging.WARNING, format="%(levelname)s %(name)s: %(message)s")
    outputs = [*BIGPILOT_ITEMS.values(), REPORT_JSON]
    existing = [p for p in outputs if p.exists()]
    if existing and not args.force and not args.dry_run:
        print("⛔ refusing to overwrite: " + ", ".join(str(p) for p in existing) + " — the big pilot is frozen once "
              "written and runs are keyed to it; pass --force only if you have decided to redraw.", file=sys.stderr)
        return 1
    try:
        result = build(args.total)
    except FinalPilotError as exc:
        print(f"⛔ draw stopped: {exc}", file=sys.stderr)
        return 1
    _print_summary(result["report"])
    if args.dry_run:
        print("\ndry run — nothing written")
        return 0
    for arm, path in BIGPILOT_ITEMS.items():
        digest = write_items(path, result["big"][arm])
        if write_sha256(path) != digest:
            raise FinalPilotError(f"{path}: sidecar digest differs from the bytes written")
        print(f"  wrote {path}  sha256 {digest}")
    REPORT_JSON.parent.mkdir(parents=True, exist_ok=True)
    write_text_retry(REPORT_JSON, json.dumps(result["report"], indent=2, ensure_ascii=False) + "\n")
    print(f"  wrote {REPORT_JSON}")
    return 0


if __name__ == "__main__":
    raise SystemExit(_main())
