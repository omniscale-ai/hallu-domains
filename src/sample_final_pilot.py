"""Build the final-benchmark pilot ("the final pilot"): 300 statements per arm, a small copy of the final benchmark.

The final matched benchmark (option 4: ``items/items_bandmatched_four_*``, 1,956 + 2,009 statements) is what every
new configuration is run on, and neither existing pilot looks like it: the balanced pilot
(``items/items_pilot.jsonl``) is a third ``not_mentioned``, and the mirrored pilot (``src.sample_mirror_pilot``)
was drawn from the older matched arms (``src.sample_matched_arms``), so it holds no MSumBench, no ClimateCheck
train-2026 portion and no CAP paper with its pictures. This module draws the pilot from the final benchmark itself. A run on it costs about
15% of a full run and is built like one, so it shows what a full run would use (a subscription window, an API
price) and how far a configuration's answers move between runs.

What is kept, at 300 statements per arm:

* **the benchmark's matching, exactly.** Every length step (the six bands, ``>=20K`` cut into its steps:
  ``strata.arm_step``) holds the same number of statements in both halves, and inside every step both halves
  hold the same number of each matched label: supported / contradicted / not mentioned below 12K, supported /
  not supported in ``12K-20K`` and ``>=20K`` (where CAP is). Both are apportioned once, from the two arms
  pooled, by largest remainder; the label totals are then brought to their own best rounding by moving seats
  between labels inside one step (the mirrored pilot's rule), which no step total and no half-to-half match can feel.
* **each arm's finer make-up**, by largest remainder inside each (step, matched label): source part x label x
  version, the version saying whether a statement is also in the three-class version, so the pilot's
  three-class version is a small copy of that version too. Source, label and version totals are then brought
  as close to their shares as moves inside one (step, matched label) allow.
* **the clusters.** Statements are drawn as whole clusters (a ClimateCheck claim, a TRIVIA+ answer, a CAP
  paper) at the source's own clusters-per-statement density, every cell filled exactly (the mirrored pilot's
  search), so answers that move together between runs, or share a document, are drawn together. MSumBench is the
  exception: its 25 articles hold 14 to 38 statements each, so no set of whole articles fills its share. It is
  drawn per length step as the fewest articles whose whole summaries (a summary's sentences that are in the
  benchmark) fill the step's cells exactly, so its statements still share a document several at a time, as in
  the full benchmark, which is what the prompt cache sees.

Among exact fills the one closest to the arm on cluster size and document length wins. Only cell counts
and structure enter any choice, never an answer a detector gave. Seeded (20260731) and deterministic.

Every row is a verbatim row of the final benchmark: same ``item_id``, same strata, nothing added. So:

* a run on it takes the final benchmark's run path (``src.final_benchmark.is_final_family_file``): every text
  checked against the committed digests, CAP's pictures sent as pictures (on sheets to MiMo), the shared
  ``cache/`` refused, and both versions' tables from one report;
* every run gets a fresh ``--cache-dir`` with ``runN`` in its name: the ids are the loaders' own;
* it carries ``strata.arm``, so ``src.run`` refuses ``--limit`` / ``--benchmark`` on it, as on the arms.

Usage::

    python -m src.sample_final_pilot --dry-run     # build + every check; writes nothing
    python -m src.sample_final_pilot               # refuses to overwrite; --force redraws
"""

from __future__ import annotations

import argparse
import json
import logging
import math
import random
import statistics
import sys
from collections import Counter, defaultdict
from itertools import combinations
from pathlib import Path
from typing import Any, Callable, Final, Hashable, Mapping, Sequence

from src import final_benchmark as FB
from src.artifacts import sha256_file, write_items, write_sha256, write_text_retry
from src.paths import FINAL_BENCHMARK_ITEMS, FINAL_PILOT_ITEMS
from src.sample_bandmatched_arms import source_of
from src.sample_bandmatched_arms_four import TWO_LABEL_BANDS
from src.sample_matched_arms import arm_band, largest_remainder
from src.schema import GOLD_3CLASS, validate_item

logger = logging.getLogger(__name__)

Item = dict[str, Any]

SEED: Final[int] = 20260731
PER_ARM: Final[int] = 300
ARMS: Final[tuple[str, str]] = ("scientific", "general")
#: The final benchmark as frozen. A different count means the files moved under us: stop.
EXPECTED_ARM_ROWS: Final[dict[str, int]] = {"scientific": 1_956, "general": 2_009}
REPORT_JSON: Final[Path] = Path("results/final_pilot_sampling_report.json")

#: The final benchmark's length steps, shortest first (``strata.arm_step``; ``>=20K`` is cut into four).
STEPS: Final[tuple[str, ...]] = ("<1K", "1K-2.5K", "2.5K-5K", "5K-12K", "12K-20K", "20K-40K", "40K-60K",
                                 "60K-80K", ">=80K")
TWO_LABELS: Final[tuple[str, str]] = ("supported", "not_supported")
#: A row's own label: the three classes, or CAP's binary-only "not supported".
FINE_LABELS: Final[tuple[str, ...]] = (*GOLD_3CLASS, "not_supported")
SOURCES: Final[tuple[str, ...]] = ("climatecheck_test", "climatecheck_train2026", "msumbench_medical", "covidqa",
                                   "cap_english", "triviaplus_general")
#: "both": in the three-class version as well; "complete": in the complete version only.
VERSIONS: Final[tuple[str, str]] = ("both", "complete")
#: The source drawn as whole summaries inside the fewest articles, not as whole clusters (see the docstring).
SUMMARY_SOURCE: Final[str] = "msumbench_medical"

#: The whole-cluster search (the mirrored pilot's): each restart stops as soon as it fills every cell exactly.
DRAW_RESTARTS: Final[int] = 64
DRAW_STEPS: Final[int] = 60_000
#: Weight on the statement-total term relative to one cell's squared miss.
TOTAL_WEIGHT: Final[int] = 4


class FinalPilotError(RuntimeError):
    """The inputs drifted or the draw broke an invariant. Never written past."""


# ---------------------------------------------------------------------------------------
# what a row is
# ---------------------------------------------------------------------------------------
def _chars(text: str) -> int:
    """'2.5K' -> 2500."""
    return round(float(text.removesuffix("K")) * 1000)


def step_span(step: str) -> tuple[int, int | None]:
    """A step's half-open character range: '<1K' -> (0, 1000), '>=80K' -> (80000, None)."""
    if step.startswith("<"):
        return 0, _chars(step[1:])
    if step.startswith(">="):
        return _chars(step[2:]), None
    lo, hi = step.split("-")
    return _chars(lo), _chars(hi)


def fine_label(item: Mapping[str, Any]) -> str:
    """The row's own label: its three-class gold, or CAP's binary-only 'not_supported' / 'supported'."""
    if item["gold_3class"] is not None:
        return item["gold_3class"]
    return "supported" if item["gold_binary"] == 0 else "not_supported"


def labels_of(step: str) -> tuple[str, ...]:
    """The labels a step is matched on: two in the 12K-20K and >=20K bands, three below."""
    lo, _ = step_span(step)
    return TWO_LABELS if arm_band(lo) in TWO_LABEL_BANDS else GOLD_3CLASS


def matched_label(item: Mapping[str, Any]) -> str:
    """The label the benchmark matches the two arms on, in this row's band."""
    if item["strata"]["arm_band"] in TWO_LABEL_BANDS:
        return "supported" if item["gold_binary"] == 0 else "not_supported"
    if item["gold_3class"] is None:
        raise FinalPilotError(f"{item['item_id']}: a binary-only row in a band matched on three labels")
    return item["gold_3class"]


def cell_key(item: Mapping[str, Any], three_ids: set[str]) -> str:
    """``source|label|step|version``, every part re-derived from the row and checked against its stamps.

    Re-derived rather than trusted: a stamp that disagreed with ``evidence_chars`` would copy a length mix
    the benchmark does not have.
    """
    strata, chars = item["strata"], item["evidence_chars"]
    source, step = source_of(item), strata.get("arm_step")
    if strata.get("arm_source") != source:
        raise FinalPilotError(f"{item['item_id']}: stamped {strata.get('arm_source')!r}, derives as {source!r}")
    if strata.get("arm_band") != arm_band(chars):
        raise FinalPilotError(f"{item['item_id']}: stamped {strata.get('arm_band')!r} for {chars} chars")
    if step not in STEPS:
        raise FinalPilotError(f"{item['item_id']}: unknown length step {step!r}")
    lo, hi = step_span(step)
    if not (lo <= chars and (hi is None or chars < hi)) or arm_band(lo) != strata["arm_band"]:
        raise FinalPilotError(f"{item['item_id']}: {chars} chars are not in its step {step!r}")
    version = "both" if item["item_id"] in three_ids else "complete"
    return f"{source}|{fine_label(item)}|{step}|{version}"


def _part(cell: str, i: int) -> str:
    return cell.split("|")[i]


def _matched_of_cell(cell: str) -> str:
    """The matched label of a cell: its own label, or 'not_supported' for any unsupported one in a two-label step."""
    label, step = _part(cell, 1), _part(cell, 2)
    if labels_of(step) == TWO_LABELS:
        return "supported" if label == "supported" else "not_supported"
    return label


def cell_order() -> list[str]:
    """Every possible cell in a fixed order: the deterministic tie-break for every apportionment."""
    return [f"{s}|{g}|{t}|{v}" for s in SOURCES for g in FINE_LABELS for t in STEPS for v in VERSIONS]


# ---------------------------------------------------------------------------------------
# the allocation
# ---------------------------------------------------------------------------------------
def _rebalance(quota: dict[Hashable, int], pools: Mapping[Hashable, int], capacity: Mapping[Hashable, int],
               group: Callable[[Hashable], Hashable], dims: Sequence[Callable[[Hashable], Hashable]],
               order: Sequence[Hashable]) -> dict[Hashable, int]:
    """Move single seats between keys of one group until no move brings the totals closer to their shares.

    The objective is the sum, over every dimension and every value of it, of the squared miss of that value's
    seats against its exact share, plus the squared miss of every key: ``seats * P - total * pool`` in integer
    arithmetic (floating-point shares can mis-order keys that are tied), ``P`` being the pools' sum. A move must lower it strictly, so the loop
    ends; ties go to the fixed key order. Group totals never change, so whatever was matched across groups
    stays matched.
    """
    quota = {k: quota.get(k, 0) for k in order if pools.get(k, 0)}
    total, pool = sum(quota.values()), sum(pools.values())
    rank = {k: i for i, k in enumerate(order)}

    def miss(seats: int, weight: int) -> int:
        return seats * pool - total * weight

    dim_pool = [Counter() for _ in dims]
    dim_seats = [Counter() for _ in dims]
    for k in quota:
        for d, f in enumerate(dims):
            dim_pool[d][f(k)] += pools[k]
            dim_seats[d][f(k)] += quota[k]
    members: dict[Hashable, list[Hashable]] = defaultdict(list)
    for k in quota:
        members[group(k)].append(k)

    while True:
        best: tuple[int, int, int, Hashable, Hashable] | None = None
        for keys in members.values():
            for a in keys:
                if quota[a] == 0:
                    continue
                for b in keys:
                    if b == a or quota[b] >= capacity[b]:
                        continue
                    delta = (miss(quota[a] - 1, pools[a]) ** 2 - miss(quota[a], pools[a]) ** 2
                             + miss(quota[b] + 1, pools[b]) ** 2 - miss(quota[b], pools[b]) ** 2)
                    for d, f in enumerate(dims):
                        va, vb = f(a), f(b)
                        if va == vb:
                            continue
                        sa, sb = dim_seats[d][va], dim_seats[d][vb]
                        pa, pb = dim_pool[d][va], dim_pool[d][vb]
                        delta += (miss(sa - 1, pa) ** 2 - miss(sa, pa) ** 2
                                  + miss(sb + 1, pb) ** 2 - miss(sb, pb) ** 2)
                    key = (delta, rank[a], rank[b], a, b)
                    if delta < 0 and (best is None or key[:3] < best[:3]):
                        best = key
        if best is None:
            return quota
        _, _, _, a, b = best
        quota[a] -= 1
        quota[b] += 1
        for d, f in enumerate(dims):
            dim_seats[d][f(a)] -= 1
            dim_seats[d][f(b)] += 1


def allocate(arms: Mapping[str, Sequence[Item]], three_ids: set[str]) -> dict[str, dict[str, int]]:
    """Seats per cell for both arms, with the benchmark's matching kept exactly (see the module docstring)."""
    cells = {arm: Counter(cell_key(r, three_ids) for r in arms[arm]) for arm in ARMS}

    # 1. the steps, one apportionment for both arms, from the arms pooled
    pooled_steps = Counter()
    for arm in ARMS:
        for cell, n in cells[arm].items():
            pooled_steps[_part(cell, 2)] += n
    step_seats = largest_remainder(PER_ARM, dict(pooled_steps), list(STEPS))

    # 2. the matched labels inside each step, one apportionment for both arms
    pooled: Counter = Counter()
    least: dict[tuple[str, str], int] = {}
    for step in STEPS:
        for label in labels_of(step):
            per_arm = [sum(n for c, n in cells[arm].items() if _part(c, 2) == step and _matched_of_cell(c) == label)
                       for arm in ARMS]
            pooled[(step, label)] = sum(per_arm)
            least[(step, label)] = min(per_arm)
    group_order = [(s, g) for s in STEPS for g in labels_of(s)]
    groups: dict[tuple[str, str], int] = {}
    for step in STEPS:
        groups.update(largest_remainder(step_seats[step], {(step, g): pooled[(step, g)] for g in labels_of(step)},
                                        [(step, g) for g in labels_of(step)]))
    # the label totals to their own best rounding, moving seats only inside one step
    groups = _rebalance(groups, pooled, least, group=lambda k: k[0],
                        dims=[lambda k: (labels_of(k[0]) == TWO_LABELS, k[1])], order=group_order)
    for (step, label), seats in groups.items():
        if seats > least[(step, label)]:
            raise FinalPilotError(f"{step} / {label}: {seats} seats, but an arm holds only {least[(step, label)]}")

    # 3. each arm's cells inside every (step, matched label), then its totals within reach of their shares
    order = cell_order()
    quota: dict[str, dict[str, int]] = {}
    for arm in ARMS:
        got: dict[str, int] = {}
        for (step, label), seats in groups.items():
            inside = {c: n for c, n in cells[arm].items() if _part(c, 2) == step and _matched_of_cell(c) == label}
            if seats:
                got.update(largest_remainder(seats, inside, [c for c in order if c in inside]))
        quota[arm] = _rebalance(got, cells[arm], cells[arm],
                                group=lambda c: (_part(c, 2), _matched_of_cell(c)),
                                dims=[lambda c: _part(c, 0), lambda c: _part(c, 1), lambda c: _part(c, 3)],
                                order=order)
        quota[arm] = {c: v for c, v in quota[arm].items() if v}
        if sum(quota[arm].values()) != PER_ARM:
            raise FinalPilotError(f"{arm}: allocated {sum(quota[arm].values())} seats, not {PER_ARM}")
    return quota


# ---------------------------------------------------------------------------------------
# the draw
# ---------------------------------------------------------------------------------------
def _profile(sizes: Sequence[int], chars: Sequence[int]) -> tuple[float, float, float]:
    """Effective (Kish) cluster size, mean and median document length."""
    return sum(s * s for s in sizes) / sum(sizes), statistics.fmean(chars), statistics.median(chars)


def _distance(profile: Sequence[float], reference: Sequence[float]) -> float:
    return sum(abs(p / r - 1) for p, r in zip(profile, reference))


def _draw_whole_clusters(rows: Sequence[Item], cell_of: Mapping[str, str], target: Mapping[str, int],
                         seed_key: str) -> list[Item]:
    """Complete clusters of one source whose statements fill ``target`` exactly (the mirrored pilot's search, unchanged).

    The number of clusters is fixed at the source's own density, and the search only swaps one chosen cluster
    for one unchosen one. Its cost is the squared miss on every cell plus a weighted squared miss on the
    statement total, 0 exactly when every cell is filled; simulated annealing from a seeded random start,
    restarted. Every exact restart is a candidate, and the one closest to the source in the arm on effective
    cluster size and mean and median length wins.
    """
    cells: dict[str, dict[str, int]] = defaultdict(dict)
    members: dict[str, list[Item]] = defaultdict(list)
    for r in sorted(rows, key=lambda r: r["item_id"]):
        c = cells[r["cluster_id"]]
        c[cell_of[r["item_id"]]] = c.get(cell_of[r["item_id"]], 0) + 1
        members[r["cluster_id"]].append(r)
    ids = sorted(cells)
    size = {c: len(members[c]) for c in ids}
    want_rows = sum(target.values())
    want_clusters = round(want_rows * len(ids) / len(rows))
    if not 0 < want_clusters <= len(ids):
        raise FinalPilotError(f"{seed_key}: cannot hold {want_clusters} of {len(ids)} clusters")
    cell_keys = {c: frozenset(cells[c]) for c in ids}
    chars = {c: [r["evidence_chars"] for r in members[c]] for c in ids}
    reference = _profile(list(size.values()), [x for c in ids for x in chars[c]])

    def distance(sel: Sequence[str]) -> float:
        return _distance(_profile([size[c] for c in sel], [x for c in sel for x in chars[c]]), reference)

    exact: list[list[str]] = []
    best: tuple[int, list[str]] | None = None
    for restart in range(DRAW_RESTARTS):
        rng = random.Random(f"{SEED}|final_pilot|{seed_key}|{restart}")
        chosen = rng.sample(ids, want_clusters)
        chosen_set = set(chosen)
        spare = [c for c in ids if c not in chosen_set]
        at_in = {c: i for i, c in enumerate(chosen)}
        at_out = {c: i for i, c in enumerate(spare)}
        tot: dict[str, int] = {}
        for c in chosen:
            for k, v in cells[c].items():
                tot[k] = tot.get(k, 0) + v
        n_rows = sum(size[c] for c in chosen)
        cost = (sum((tot.get(k, 0) - target.get(k, 0)) ** 2 for k in set(tot) | set(target))
                + TOTAL_WEIGHT * (n_rows - want_rows) ** 2)
        run_best = (cost, sorted(chosen))
        temp = 20.0
        for _ in range(DRAW_STEPS):
            if cost == 0 or not spare:
                break
            add = spare[rng.randrange(len(spare))]
            drop = chosen[rng.randrange(len(chosen))]
            c_add, c_drop = cells[add], cells[drop]
            delta = 0
            for k in cell_keys[add] | cell_keys[drop]:
                t, old = target.get(k, 0), tot.get(k, 0)
                new = old - c_drop.get(k, 0) + c_add.get(k, 0)
                delta += (new - t) ** 2 - (old - t) ** 2
            new_rows = n_rows - size[drop] + size[add]
            delta += TOTAL_WEIGHT * ((new_rows - want_rows) ** 2 - (n_rows - want_rows) ** 2)
            if delta <= 0 or rng.random() < math.exp(-delta / temp):
                for k, v in c_drop.items():
                    tot[k] = tot.get(k, 0) - v
                for k, v in c_add.items():
                    tot[k] = tot.get(k, 0) + v
                n_rows, cost = new_rows, cost + delta
                i, j = at_in.pop(drop), at_out.pop(add)
                chosen[i], spare[j] = add, drop
                at_in[add], at_out[drop] = i, j
                if cost < run_best[0]:
                    run_best = (cost, sorted(chosen))
            temp = max(0.02, temp * 0.9998)
        if best is None or run_best[0] < best[0]:
            best = run_best
        if run_best[0] == 0:
            exact.append(run_best[1])
    if not exact:
        raise FinalPilotError(f"{seed_key}: no restart filled every cell exactly (best miss {best[0] if best else '?'})")
    pick = min(exact, key=distance)
    return [r for c in pick for r in members[c]]


def summary_of(item: Mapping[str, Any]) -> str:
    """An MSumBench statement's summary: its item id without the sentence (``...:<summarizer>:s03``)."""
    return item["item_id"].rsplit(":", 1)[0]


def _draw_summaries(rows: Sequence[Item], cell_of: Mapping[str, str], target: Mapping[str, int],
                    seed_key: str) -> list[Item]:
    """MSumBench: per length step, the fewest articles whose whole summaries fill the step's cells exactly.

    An article is one document, so all its statements sit in one step. For each step the search tries every
    set of k articles for the smallest k that works, starting at the step's own articles-per-statement density
    (rounded up), and every combination of whole summaries inside them that gives each chosen article at least
    one; the fills that hit every cell exactly are candidates. The winner's mean length is closest to the
    step's in the arm, then its summary count closest to the step's density; a seeded draw breaks what is left.
    """
    by_step: dict[str, list[Item]] = defaultdict(list)
    for r in rows:
        by_step[r["strata"]["arm_step"]].append(r)
    chosen: list[Item] = []
    for step in STEPS:
        want = {c: n for c, n in target.items() if _part(c, 2) == step}
        if not want:
            continue
        pool = by_step[step]
        articles: dict[str, dict[str, list[Item]]] = defaultdict(lambda: defaultdict(list))
        for r in sorted(pool, key=lambda r: r["item_id"]):
            articles[r["cluster_id"]][summary_of(r)].append(r)
        n_want = sum(want.values())
        n_units = sum(len(s) for s in articles.values())
        unit_density = n_want * n_units / len(pool)
        mean_ref = statistics.fmean(r["evidence_chars"] for r in pool)

        def options(article: str) -> list[tuple[tuple[str, ...], Counter]]:
            """Every non-empty set of this article's summaries whose cells all fit inside ``want``."""
            units = sorted(articles[article])
            out = []
            for k in range(1, len(units) + 1):
                for pick in combinations(units, k):
                    got = Counter(cell_of[r["item_id"]] for u in pick for r in articles[article][u])
                    if all(want.get(c, 0) >= n for c, n in got.items()):
                        out.append((pick, got))
            return out

        start = max(1, math.ceil(n_want * len(articles) / len(pool)))
        found: list[tuple[tuple[str, ...], tuple[str, ...]]] = []
        for k in range(start, len(articles) + 1):
            for arts in combinations(sorted(articles), k):
                opts = [options(a) for a in arts]

                def walk(i: int, have: Counter, picked: tuple[str, ...]) -> None:
                    if i == len(arts):
                        if have == Counter(want):
                            found.append((arts, picked))
                        return
                    for pick, got in opts[i]:
                        total = have + got
                        if all(want.get(c, 0) >= n for c, n in total.items()):
                            walk(i + 1, total, picked + pick)

                walk(0, Counter(), ())
            if found:
                break
        if not found:
            raise FinalPilotError(f"{seed_key}: no set of whole summaries fills {step} exactly")
        rng = random.Random(f"{SEED}|final_pilot|{seed_key}|{step}")
        tiebreak = {i: rng.random() for i in range(len(found))}

        def score(i: int) -> tuple[float, float, float]:
            arts, picked = found[i]
            lengths = [articles[a][u][0]["evidence_chars"] for a in arts for u in articles[a] if u in picked
                       for _ in articles[a][u]]
            return (abs(statistics.fmean(lengths) / mean_ref - 1), abs(len(picked) - unit_density), tiebreak[i])

        arts, picked = found[min(range(len(found)), key=score)]
        chosen += [r for a in arts for u in sorted(articles[a]) if u in picked for r in articles[a][u]]
    return chosen


def draw_arm(rows: Sequence[Item], arm: str, quota: Mapping[str, int], three_ids: set[str]) -> list[Item]:
    """Fill the arm's allocation, one source at a time; returned in item-id order, like the benchmark's files."""
    cell_of = {r["item_id"]: cell_key(r, three_ids) for r in rows}
    chosen: list[Item] = []
    for source in SOURCES:
        part = [r for r in rows if r["strata"]["arm_source"] == source]
        target = {c: n for c, n in quota.items() if _part(c, 0) == source}
        if not target:
            continue
        draw = _draw_summaries if source == SUMMARY_SOURCE else _draw_whole_clusters
        chosen += draw(part, cell_of, target, f"{arm}|{source}")
    return sorted(chosen, key=lambda r: r["item_id"])


# ---------------------------------------------------------------------------------------
# the checks
# ---------------------------------------------------------------------------------------
def unit_of(item: Mapping[str, Any]) -> str:
    """What is drawn whole: the cluster, or for MSumBench the summary."""
    return summary_of(item) if item["strata"]["arm_source"] == SUMMARY_SOURCE else item["cluster_id"]


def _check_pilot(arm: str, pilot: Sequence[Item], rows: Sequence[Item], quota: Mapping[str, int],
                 three_ids: set[str]) -> None:
    by_id = {r["item_id"]: r for r in rows}
    ids = [r["item_id"] for r in pilot]
    if len(pilot) != PER_ARM:
        raise FinalPilotError(f"{arm}: drew {len(pilot)}, wanted {PER_ARM}")
    if len(set(ids)) != len(ids):
        raise FinalPilotError(f"{arm}: a statement drawn twice")
    if ids != sorted(ids):
        raise FinalPilotError(f"{arm}: the draw is not in item-id order")
    for r in pilot:
        # byte for byte the benchmark's row: the run path, the digests and the cache all key on it
        if by_id.get(r["item_id"]) != r:
            raise FinalPilotError(f"{arm}: {r['item_id']} is not a verbatim row of the final benchmark")
        if r["strata"].get("arm") != arm:
            raise FinalPilotError(f"{arm}: {r['item_id']} carries strata.arm={r['strata'].get('arm')!r}")
        validate_item(r)
    got = Counter(cell_key(r, three_ids) for r in pilot)
    if dict(got) != dict(quota):
        off = {k: got.get(k, 0) - quota.get(k, 0) for k in set(got) | set(quota) if got.get(k, 0) != quota.get(k, 0)}
        raise FinalPilotError(f"{arm}: the draw does not fill every cell exactly: {off}")
    # every unit drawn is complete: the point of drawing clusters (summaries) rather than statements
    in_arm = Counter(unit_of(r) for r in rows)
    for unit, n in Counter(unit_of(r) for r in pilot).items():
        if n != in_arm[unit]:
            raise FinalPilotError(f"{arm}: {unit} drawn partially ({n} of {in_arm[unit]})")


def matching_table(pilot: Mapping[str, Sequence[Item]]) -> dict[str, dict[str, list[int]]]:
    """step -> matched label -> [scientific, general] counts."""
    out: dict[str, dict[str, list[int]]] = {}
    for step in STEPS:
        row = {}
        for label in labels_of(step):
            row[label] = [sum(1 for r in pilot[arm] if r["strata"]["arm_step"] == step and matched_label(r) == label)
                          for arm in ARMS]
        if any(sum(v) for v in row.values()):
            out[step] = row
    return out


def _check_matching(pilot: Mapping[str, Sequence[Item]]) -> None:
    for step, row in matching_table(pilot).items():
        for label, (sci, gen) in row.items():
            if sci != gen:
                raise FinalPilotError(f"{step} / {label}: {sci} scientific against {gen} general — the halves "
                                      "must match exactly, as the benchmark's do")


# ---------------------------------------------------------------------------------------
# the build and its report
# ---------------------------------------------------------------------------------------
def _marginals(rows: Sequence[Item], three_ids: set[str]) -> dict[str, dict[str, int]]:
    cells = Counter(cell_key(r, three_ids) for r in rows)

    def by(i: int, order: Sequence[str]) -> dict[str, int]:
        c = Counter()
        for cell, n in cells.items():
            c[_part(cell, i)] += n
        return {k: c[k] for k in order if c[k]}

    bands = Counter(r["strata"]["arm_band"] for r in rows)
    return {
        "source": by(0, SOURCES),
        "label": by(1, FINE_LABELS),
        "two_class": dict(Counter("supported" if r["gold_binary"] == 0 else "unsupported" for r in rows)),
        "band": {b: bands[b] for b in dict.fromkeys(arm_band(step_span(s)[0]) for s in STEPS) if bands[b]},
        "step": by(2, STEPS),
        "version": by(3, VERSIONS),
    }


def cluster_stats(rows: Sequence[Item]) -> dict[str, Any]:
    """Cluster structure: count, mean and effective (Kish) size, and how often labels mix."""
    labels: dict[str, list[str]] = defaultdict(list)
    for r in rows:
        labels[r["cluster_id"]].append(fine_label(r))
    sizes = [len(v) for v in labels.values()]
    n = sum(sizes)
    return {
        "clusters": len(sizes),
        "mean_size": round(n / len(sizes), 2),
        "effective_size": round(sum(s * s for s in sizes) / n, 2),
        "largest": max(sizes),
        "share_mixing_labels": round(sum(len(set(v)) > 1 for v in labels.values()) / len(sizes), 3),
    }


def _lengths(rows: Sequence[Item]) -> dict[str, float]:
    chars = [r["evidence_chars"] for r in rows]
    return {"median": float(statistics.median(chars)), "mean": round(statistics.fmean(chars), 1)}


def build() -> dict[str, Any]:
    """Read and check the final benchmark, draw both halves, check them; return the draw and its report."""
    try:
        arms = FB.complete_items()          # both files, checked against their pinned sha256
        three_ids = FB.three_class_ids()
    except FB.FinalBenchmarkError as exc:
        raise FinalPilotError(str(exc)) from exc
    for arm in ARMS:
        if len(arms[arm]) != EXPECTED_ARM_ROWS[arm]:
            raise FinalPilotError(f"{arm}: {len(arms[arm])} rows, the final benchmark froze {EXPECTED_ARM_ROWS[arm]}")
        if any(r["strata"].get("arm") != arm for r in arms[arm]):
            raise FinalPilotError(f"{arm}: a row does not carry strata.arm == {arm!r}")

    quota = allocate(arms, three_ids)
    pilot = {arm: draw_arm(arms[arm], arm, quota[arm], three_ids) for arm in ARMS}
    for arm in ARMS:
        _check_pilot(arm, pilot[arm], arms[arm], quota[arm], three_ids)
    _check_matching(pilot)

    report: dict[str, Any] = {
        "generated_by": "python -m src.sample_final_pilot",
        "seed": SEED,
        "per_arm": PER_ARM,
        "inputs": {arm: {"path": str(p).replace("\\", "/"), "sha256": sha256_file(p)}
                   for arm, p in FINAL_BENCHMARK_ITEMS.items()},
        "matching": matching_table(pilot),
        "arms": {},
    }
    for arm in ARMS:
        rows, drawn = arms[arm], pilot[arm]
        report["arms"][arm] = {
            "arm_rows": len(rows),
            "pilot_rows": len(drawn),
            "marginals": {"arm": _marginals(rows, three_ids), "pilot": _marginals(drawn, three_ids)},
            "cluster_structure": {
                s: {"arm": cluster_stats([r for r in rows if r["strata"]["arm_source"] == s]),
                    "pilot": cluster_stats([r for r in drawn if r["strata"]["arm_source"] == s])}
                for s in SOURCES if any(r["strata"]["arm_source"] == s for r in rows)},
            "evidence_chars": {"arm": _lengths(rows), "pilot": _lengths(drawn)},
            "allocation": dict(sorted(quota[arm].items(), key=lambda kv: cell_order().index(kv[0]))),
        }
    return {"pilot": pilot, "report": report}


def _print_summary(report: Mapping[str, Any]) -> None:
    for arm, a in report["arms"].items():
        n, mm, am = a["arm_rows"], a["marginals"]["pilot"], a["marginals"]["arm"]
        print(f"\n{arm}: {n:,} -> {a['pilot_rows']}")
        for dim in ("source", "label", "two_class", "band", "version"):
            cells = "  ".join(f"{k} {mm[dim].get(k, 0)} ({100 * mm[dim].get(k, 0) / PER_ARM:.1f}% vs {100 * v / n:.1f}%)"
                              for k, v in am[dim].items())
            print(f"  {dim:<9} {cells}")
        for source, cs in a["cluster_structure"].items():
            p, q = cs["pilot"], cs["arm"]
            print(f"  {source:<23} clusters {p['clusters']:>3} · per cluster {p['mean_size']:.2f} vs {q['mean_size']:.2f}"
                  f" · effective {p['effective_size']:.2f} vs {q['effective_size']:.2f}")
        L = a["evidence_chars"]
        print(f"  length    median {L['pilot']['median']:,.0f} vs {L['arm']['median']:,.0f} · "
              f"mean {L['pilot']['mean']:,.0f} vs {L['arm']['mean']:,.0f}")
    print("\nmatching (scientific / general), every step:")
    for step, row in report["matching"].items():
        print(f"  {step:<8} " + "  ".join(f"{label} {sci}/{gen}" for label, (sci, gen) in row.items()))


def _main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--dry-run", action="store_true", help="build and check; write nothing")
    parser.add_argument("--force", action="store_true", help="overwrite the existing pilot files")
    args = parser.parse_args(argv)
    for stream in (sys.stdout, sys.stderr):
        if hasattr(stream, "reconfigure"):
            stream.reconfigure(encoding="utf-8", errors="replace")
    logging.basicConfig(level=logging.WARNING, format="%(levelname)s %(name)s: %(message)s")

    outputs = [*FINAL_PILOT_ITEMS.values(), REPORT_JSON]
    existing = [p for p in outputs if p.exists()]
    if existing and not args.force and not args.dry_run:
        print("⛔ refusing to overwrite: " + ", ".join(str(p) for p in existing) + " — the pilot is frozen once "
              "written and runs are keyed to it; pass --force only if you have decided to redraw.",
              file=sys.stderr)
        return 1
    try:
        result = build()
    except FinalPilotError as exc:
        print(f"⛔ draw stopped: {exc}", file=sys.stderr)
        return 1
    _print_summary(result["report"])
    if args.dry_run:
        print("\ndry run — nothing written")
        return 0
    for arm, path in FINAL_PILOT_ITEMS.items():
        digest = write_items(path, result["pilot"][arm])
        if write_sha256(path) != digest:
            raise FinalPilotError(f"{path}: sidecar digest differs from the bytes written")
        print(f"  wrote {path}  sha256 {digest}")
    REPORT_JSON.parent.mkdir(parents=True, exist_ok=True)
    write_text_retry(REPORT_JSON, json.dumps(result["report"], indent=2, ensure_ascii=False) + "\n")
    print(f"  wrote {REPORT_JSON}")
    return 0


if __name__ == "__main__":
    raise SystemExit(_main())
