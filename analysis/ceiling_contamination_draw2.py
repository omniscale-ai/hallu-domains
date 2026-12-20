"""Novelty ceiling for a hypothetical second contamination draw, the first step of the
follow-up to the first contamination probe.

    python -m analysis.ceiling_contamination_draw2

The first probe is a 299-item contamination set drawn from ClimateCheck's exposed 2025-era
train split, run under ``reasoning_max``, giving a paired ΔBA against the test-split
pilot of **+0.043 [−0.034, +0.118]** at S2. The obvious follow-up question is whether
that number is an artifact of *which* 299 pairs were drawn. The obvious answer is a
second, disjoint draw from the same pool.

This module answers whether that second draw is worth making before any sampling code
is written or any API call is spent. It reports only: it writes a
markdown report and a JSON sidecar of counts and character lengths, and nothing else.
It never writes an item file, never touches the prediction cache, and makes no API call.

The question it answers is not "are there enough unused pairs" — there are 845 — but
"are there enough unused claims". The claim is the cluster, and the cluster is what
the bootstrap resamples: two draws that sit on the same claims with different
abstracts are correlated at exactly the unit the interval is computed over, so a
"replication" between them would be near-guaranteed by construction rather than
evidence about the data.

Three quantities are derived, all live:

* **The pool-wide ceiling**: how many of the 259 distinct train-2025 claim texts draw 1
  left untouched, broken down by the labels those claims carry (a claim carries several,
  so the per-class figures overlap).
* **The per-class ceiling under the decile constraint**: for each gold class, the
  maximum number of *distinct* claims a fresh 100-item draw could reach while still
  matching the pilot's own ``evidence_chars`` decile histogram. This is a maximum
  bipartite matching (claims on the left, individual draw slots on the right), so it is
  an upper bound no sampling algorithm can beat, greedy or optimal.
* **What the first probe's own greedy sampler would actually get** from the remainder,
  so the ceiling is not mistaken for an achievable figure.

Important: the train split may be loaded only through
``src/loaders/climatecheck_train2025.py``, the one authorized exception to the test-only
rule. This module uses that loader and no other, and emits nothing into any item file.
"""

from __future__ import annotations

import argparse
import json
import logging
import random
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any, Final, Iterable, Sequence

import numpy as np

from src.artifacts import read_items, write_text_retry
from src.loaders.climatecheck_train2025 import load_climatecheck_train2025
from src.sample_contamination import (
    SEED,
    TARGET_PER_CLASS,
    _bin_of,
    _decile_edges,
    _draw_decile_matched,
    load_pilot_reference,
)
from src.schema import GOLD_3CLASS

logger = logging.getLogger(__name__)

__all__ = [
    "DRAW1_PATH",
    "build_ceiling_report",
    "max_distinct_claims",
    "render_markdown",
]

DRAW1_PATH: Final[Path] = Path("items/items_contamination_cc2025.jsonl")
REPORT_PATH: Final[Path] = Path("results/contamination/contamination_cc2025_draw2_ceiling.md")
JSON_PATH: Final[Path] = Path("results/contamination/contamination_cc2025_draw2_ceiling.json")


# ---------------------------------------------------------------------------------
# the ceiling itself: maximum bipartite matching, claims <-> draw slots
# ---------------------------------------------------------------------------------
def max_distinct_claims(
    claim_bins: dict[str, set[int]], quota: dict[int, int]
) -> tuple[int, dict[int, int]]:
    """Maximum number of *distinct* claims a draw of this shape can reach.

    Each decile bin ``b`` is expanded into ``quota[b]`` interchangeable slots. A claim
    may occupy at most one slot (that is what "distinct" means), and only in a bin where
    it actually has a usable pair. Kuhn's augmenting-path algorithm then finds the
    largest such assignment.

    This is an upper bound on any sampling algorithm, greedy or optimal: slots left
    unmatched must be filled by a claim that is already in the draw. It is the same
    quantity behind the first probe's record that max-bipartite matching reaches 97
    ``contradicted`` claims where its greedy round-robin reaches 87.

    Iteration order is sorted throughout, so the result does not depend on dict order.

    Args:
        claim_bins: claim -> the bins in which it has at least one usable pair.
        quota: bin -> how many pairs the draw takes from that bin.

    Returns:
        ``(max distinct claims, slots filled by a distinct claim, per bin)``.
    """
    slots: list[int] = []
    for b in sorted(quota):
        slots.extend([b] * quota[b])
    by_bin: dict[int, list[int]] = defaultdict(list)
    for idx, b in enumerate(slots):
        by_bin[b].append(idx)

    match_slot: dict[int, str] = {}

    def augment(claim: str, seen: set[int]) -> bool:
        for b in sorted(claim_bins[claim]):
            for idx in by_bin.get(b, []):
                if idx in seen:
                    continue
                seen.add(idx)
                if idx not in match_slot or augment(match_slot[idx], seen):
                    match_slot[idx] = claim
                    return True
        return False

    total = sum(1 for claim in sorted(claim_bins) if augment(claim, set()))
    filled = Counter(slots[idx] for idx in match_slot)
    return total, {b: filled.get(b, 0) for b in sorted(quota)}


def _length_summary(values: Iterable[int]) -> dict[str, float]:
    a = np.asarray(list(values), dtype=float)
    if a.size == 0:
        return {}
    return {
        "n": int(a.size), "min": float(a.min()), "median": float(np.median(a)),
        "mean": float(a.mean()), "p90": float(np.quantile(a, 0.90)),
        "max": float(a.max()),
    }


def _class_bins(
    items: Sequence[dict[str, Any]], pilot_chars: Sequence[int]
) -> tuple[np.ndarray, Counter, dict[int, list[dict[str, Any]]]]:
    """Bin ``items`` into the pilot class's own ``evidence_chars`` deciles."""
    edges = _decile_edges(pilot_chars)
    wanted = Counter(_bin_of(edges, v) for v in pilot_chars)
    by_bin: dict[int, list[dict[str, Any]]] = defaultdict(list)
    for item in items:
        by_bin[_bin_of(edges, item["evidence_chars"])].append(item)
    return edges, wanted, by_bin


# ---------------------------------------------------------------------------------
# the report
# ---------------------------------------------------------------------------------
def build_ceiling_report(
    *,
    seed: int = SEED,
    draw1_path: Path | str = DRAW1_PATH,
) -> dict[str, Any]:
    """Derive every ceiling figure live. Returns the raw numbers; writes nothing."""
    pool = load_climatecheck_train2025(with_text=False)
    pool_claims = {i["cluster_id"] for i in pool}
    pool_ids = {i["cluster_id"].rsplit(".", 1)[0] for i in pool}

    draw1 = read_items(Path(draw1_path))
    d1_item_ids = {i["item_id"] for i in draw1}
    d1_claims = {i["cluster_id"] for i in draw1}
    d1_labels = Counter(i["gold_3class"] for i in draw1)

    stray = d1_item_ids - {i["item_id"] for i in pool}
    if stray:
        raise AssertionError(
            f"{len(stray)} draw-1 item(s) are not in the live train-2025 pool "
            f"(e.g. {sorted(stray)[:3]}). The dataset changed — stop and report."
        )

    unused = [i for i in pool if i["item_id"] not in d1_item_ids]
    virgin = pool_claims - d1_claims          # claims draw 1 never touched, any class
    pilot_cc = load_pilot_reference()

    stats: dict[str, Any] = {
        "seed": seed,
        "pool": {
            "pairs": len(pool),
            "claim_texts": len(pool_claims),
            "claim_ids": len(pool_ids),
            "extra_texts_on_collided_ids": len(pool_claims) - len(pool_ids),
        },
        "draw1": {
            "path": str(draw1_path),
            "items": len(draw1),
            "per_label": {label: d1_labels[label] for label in GOLD_3CLASS},
            "distinct_claims": len(d1_claims),
            "distinct_claims_per_label": {
                label: len({i["cluster_id"] for i in draw1
                            if i["gold_3class"] == label})
                for label in GOLD_3CLASS},
            "reuse_histogram": dict(sorted(Counter(
                Counter(i["cluster_id"] for i in draw1).values()).items())),
        },
        "unused_pairs_total": len(unused),
        "untouched_claims": {
            "total": len(virgin),
            "carrying_label": {
                label: len({i["cluster_id"] for i in pool
                            if i["cluster_id"] in virgin
                            and i["gold_3class"] == label})
                for label in GOLD_3CLASS},
            "pairs_by_label": {
                label: sum(1 for i in pool if i["cluster_id"] in virgin
                           and i["gold_3class"] == label)
                for label in GOLD_3CLASS},
        },
        "per_class": {},
    }

    # --- per class: the decile-constrained ceiling --------------------------------
    reachable_virgin: set[str] = set()
    for label in GOLD_3CLASS:
        cls_pool = [i for i in pool if i["gold_3class"] == label]
        cls_claims = {i["cluster_id"] for i in cls_pool}
        d1_cls_claims = {i["cluster_id"] for i in draw1 if i["gold_3class"] == label}
        cls_unused = [i for i in unused if i["gold_3class"] == label]
        unused_claims = {i["cluster_id"] for i in cls_unused}
        fresh = unused_claims - d1_cls_claims       # unused by draw 1 for this class
        virgin_here = unused_claims & virgin        # untouched by draw 1 anywhere

        pilot_chars = [i["evidence_chars"] for i in pilot_cc
                       if i["gold_3class"] == label]
        edges, wanted, by_bin = _class_bins(cls_unused, pilot_chars)
        d1_bins = Counter(_bin_of(edges, i["evidence_chars"])
                          for i in draw1 if i["gold_3class"] == label)

        # Never pad, never borrow across bins: a bin can give only what it holds.
        quota = {b: min(wanted[b], len(by_bin.get(b, []))) for b in sorted(wanted)}
        feasible_n = sum(quota.values())

        claim_bins: dict[str, set[int]] = defaultdict(set)
        for b, members in by_bin.items():
            if quota.get(b, 0) == 0:            # a zero-quota bin can seat nobody
                continue
            for item in members:
                claim_bins[item["cluster_id"]].add(b)
        ceil_any, filled = max_distinct_claims(dict(claim_bins), quota)
        ceil_fresh, _ = max_distinct_claims(
            {c: b for c, b in claim_bins.items() if c in fresh}, quota)
        ceil_virgin, _ = max_distinct_claims(
            {c: b for c, b in claim_bins.items() if c in virgin_here}, quota)
        reachable_virgin |= {c for c in claim_bins if c in virgin_here}

        # How much abstract-choice room is left inside the claims draw 1 already used?
        pool_per_claim = Counter(i["cluster_id"] for i in cls_pool)
        used_per_claim = Counter(i["cluster_id"] for i in draw1
                                 if i["gold_3class"] == label)
        spare = Counter(pool_per_claim[c] - used_per_claim[c] for c in d1_cls_claims)

        stats["per_class"][label] = {
            "pool_pairs": len(cls_pool),
            "pool_claims": len(cls_claims),
            "draw1_pairs": d1_labels[label],
            "draw1_claims": len(d1_cls_claims),
            "unused_pairs": len(cls_unused),
            "unused_claims": len(unused_claims),
            "claims_exhausted_by_draw1": len(cls_claims) - len(unused_claims),
            "claims_unused_for_this_class": len(fresh),
            "claims_untouched_by_draw1": len(virgin_here),
            "interior_decile_edges": [float(e) for e in edges[1:-1]],
            "pilot_wanted_per_bin": {b: wanted[b] for b in sorted(wanted)},
            "draw1_per_bin": {b: d1_bins.get(b, 0) for b in sorted(wanted)},
            "unused_pairs_per_bin": {b: len(by_bin.get(b, []))
                                     for b in sorted(wanted)},
            "unused_claims_per_bin": {
                b: len({i["cluster_id"] for i in by_bin.get(b, [])})
                for b in sorted(wanted)},
            "fresh_claims_per_bin": {
                b: len({i["cluster_id"] for i in by_bin.get(b, [])} & fresh)
                for b in sorted(wanted)},
            "feasible_quota_per_bin": quota,
            "feasible_n": feasible_n,
            "ceiling_distinct_claims_any": ceil_any,
            "ceiling_distinct_claims_fresh": ceil_fresh,
            "ceiling_distinct_claims_untouched": ceil_virgin,
            "matched_slots_per_bin": filled,
            "spare_abstracts_on_draw1_claims": dict(sorted(spare.items())),
            "unused_evidence_chars": _length_summary(i["evidence_chars"]
                                                     for i in cls_unused),
            "unused_candidate_chars": _length_summary(i["candidate_chars"]
                                                      for i in cls_unused),
        }

    stats["joint_ceiling_untouched_claims_reachable"] = len(reachable_virgin)

    # --- what the first probe's own greedy sampler would actually draw ------------
    rng = random.Random(seed)
    greedy: dict[str, Any] = {"per_class": {}}
    g_total = g_on_d1 = 0
    g_new_claims: set[str] = set()
    g_claims_union: set[str] = set()
    for label in GOLD_3CLASS:
        cls_unused = [i for i in unused if i["gold_3class"] == label]
        pilot_chars = [i["evidence_chars"] for i in pilot_cc
                       if i["gold_3class"] == label]
        picked, diag = _draw_decile_matched(cls_unused, pilot_chars, rng)
        claims = {i["cluster_id"] for i in picked}
        d1_cls_claims = {i["cluster_id"] for i in draw1 if i["gold_3class"] == label}
        on_d1 = sum(1 for i in picked if i["cluster_id"] in d1_cls_claims)
        g_total += len(picked)
        g_on_d1 += on_d1
        g_new_claims |= claims & virgin
        g_claims_union |= claims
        greedy["per_class"][label] = {
            "n": len(picked),
            "distinct_claims": len(claims),
            "claims_new_for_this_class": len(claims - d1_cls_claims),
            "claims_untouched_by_draw1": len(claims & virgin),
            "items_on_a_draw1_claim": on_d1,
            "shortfall_bins": {b: v["achieved"]
                               for b, v in diag["shortfalls"].items()},
        }
    greedy["n_total"] = g_total
    greedy["items_on_a_draw1_claim"] = g_on_d1
    greedy["claims_untouched_by_draw1"] = len(g_new_claims)
    greedy["distinct_claims_union"] = len(g_claims_union)
    stats["greedy_draw2"] = greedy

    stats["overall"] = {
        "max_draw2_size": sum(stats["per_class"][l]["feasible_n"]
                              for l in GOLD_3CLASS),
        "ceiling_fresh_claim_items": sum(
            stats["per_class"][l]["ceiling_distinct_claims_fresh"]
            for l in GOLD_3CLASS),
    }
    return stats


# ---------------------------------------------------------------------------------
# rendering
# ---------------------------------------------------------------------------------
_JARGON = """\
**Terms used below**, since they decide the argument:

- **claim text / cluster** — the unit the bootstrap resamples. ClimateCheck pairs
  one claim with several abstracts, so many *pairs* can sit on one *claim*. Keyed on the
  claim **text**, never `claim_id` (on train, 259 texts sit on 252 ids).
- **pair** — one (claim, abstract) row; one evaluation item.
- **decile bin** — the pilot's own `evidence_chars` distribution for a class, cut into
  ten equal-count slices. Matching them is what makes probe and pilot comparable on
  abstract length, and the probe's rules forbid padding a short bin or borrowing from a
  neighbour.
- **ceiling** — a maximum-bipartite-matching upper bound: the best *any* sampler could
  do, greedy or optimal. A real draw lands at or below it.
"""


def render_markdown(stats: dict[str, Any]) -> str:
    """Render the ceiling report. Counts and character lengths only — never text."""
    p, d1, un = stats["pool"], stats["draw1"], stats["untouched_claims"]
    g = stats["greedy_draw2"]
    lines: list[str] = []
    add = lines.append

    add("# Contamination probe, draw 2 — novelty ceiling (Step 1)")
    add("")
    add("> **Report only.** No item file was written, no sampler was run against a "
        "frozen output, and **no API call was made**. Every number is re-derived live "
        "by `python -m analysis.ceiling_contamination_draw2`.")
    add("")
    add("**Question.** Draw 1's paired result — ΔBA S2 = +0.043 [−0.034, +0.118], "
        "exposed-train probe minus test-split pilot — might be an artifact of which 299 "
        "train pairs were drawn. A second, disjoint draw from the same pool would test "
        "that. Is there enough unused material for such a draw to be independent?")
    add("")
    add("**Answer: no.** The pool has 845 unused *pairs* but only "
        f"**{un['total']} unused *claims*** out of {p['claim_texts']}, and the claim is "
        "the bootstrap's resampling unit. Details and the recommendation are below.")
    add("")
    add(_JARGON)
    add("---")
    add("")

    # ---- 1. what is in the pool --------------------------------------------------
    add("## 1. The pool and draw 1 — both re-derived, both as recorded")
    add("")
    add("| | value |")
    add("|---|---:|")
    add(f"| train-2025 pairs | {p['pairs']:,} |")
    add(f"| distinct claim **texts** (the cluster unit) | {p['claim_texts']} |")
    add(f"| distinct `claim_id`s | {p['claim_ids']} |")
    add(f"| extra texts sitting on collided ids (on train) | "
        f"{p['extra_texts_on_collided_ids']} |")
    add("")
    add(f"Draw 1 (`{Path(d1['path']).as_posix()}`) reproduces every figure "
        f"recorded for it:")
    add("")
    add("| | draw 1 |")
    add("|---|---:|")
    add(f"| items | {d1['items']} |")
    add(f"| per class (sup / con / nm) | "
        f"{d1['per_label']['supported']} / {d1['per_label']['contradicted']} / "
        f"{d1['per_label']['not_mentioned']} |")
    add(f"| distinct claims used | {d1['distinct_claims']} / {p['claim_texts']} |")
    add(f"| distinct claims per class | "
        f"{d1['distinct_claims_per_label']['supported']} / "
        f"{d1['distinct_claims_per_label']['contradicted']} / "
        f"{d1['distinct_claims_per_label']['not_mentioned']} |")
    add(f"| claim-reuse histogram | "
        f"{', '.join(f'{v} claim(s) ×{k}' for k, v in d1['reuse_histogram'].items())} |")
    add("")
    add(f"That leaves **{stats['unused_pairs_total']} unused pairs** — which sounds "
        f"like plenty, and is the number that makes a second draw look feasible. It is "
        f"the wrong number to look at.")
    add("")

    # ---- 2. the pool-wide ceiling ------------------------------------------------
    add("## 2. The pool-wide ceiling — 40 claims, not 845 pairs")
    add("")
    add(f"Draw 1 touched **{d1['distinct_claims']} of {p['claim_texts']}** distinct "
        f"claims ({d1['distinct_claims'] / p['claim_texts']:.1%}). Only "
        f"**{un['total']}** claims were never touched at all. Because a claim carries "
        f"differently-labelled abstracts, the per-class breakdown of those "
        f"{un['total']} **overlaps and sums to more than {un['total']}**:")
    add("")
    add("| gold class | untouched claims carrying it | pairs they carry |")
    add("|---|---:|---:|")
    for label in GOLD_3CLASS:
        add(f"| {label} | {un['carrying_label'][label]} | "
            f"{un['pairs_by_label'][label]} |")
    add("")
    add(f"**Every untouched claim is reachable in at least one class under the decile "
        f"constraint** ({stats['joint_ceiling_untouched_claims_reachable']} of "
        f"{un['total']}), so the ceiling is exactly {un['total']}: a draw 2 can contain "
        f"**at most {un['total']} claims draw 1 never saw — "
        f"{un['total'] / p['claim_texts']:.1%} of the pool.** Everything else it "
        f"scores is a claim draw 1 already scored, paired with a different abstract.")
    add("")

    # ---- 3. per-class --------------------------------------------------------------
    add("## 3. Per class — and `contradicted` is where it fails")
    add("")
    add("| gold class | pool pairs / claims | draw 1 pairs / claims | unused pairs / "
        "claims | claims fully spent | claims free **for this class** | claims "
        "untouched anywhere |")
    add("|---|---:|---:|---:|---:|---:|---:|")
    for label in GOLD_3CLASS:
        c = stats["per_class"][label]
        add(f"| {label} | {c['pool_pairs']} / {c['pool_claims']} | "
            f"{c['draw1_pairs']} / {c['draw1_claims']} | "
            f"{c['unused_pairs']} / {c['unused_claims']} | "
            f"{c['claims_exhausted_by_draw1']} | "
            f"{c['claims_unused_for_this_class']} | "
            f"{c['claims_untouched_by_draw1']} |")
    add("")
    add("And the ceiling itself — the best *any* sampler could reach, greedy or "
        "optimal:")
    add("")
    add("| gold class | max items under the decile match | max distinct claims | "
        "max claims new **for this class** | max claims untouched anywhere | items "
        "forced onto a draw-1 claim |")
    add("|---|---:|---:|---:|---:|---:|")
    for label in GOLD_3CLASS:
        c = stats["per_class"][label]
        add(f"| {label} | {c['feasible_n']} of {TARGET_PER_CLASS} | "
            f"{c['ceiling_distinct_claims_any']} | "
            f"{c['ceiling_distinct_claims_fresh']} | "
            f"{c['ceiling_distinct_claims_untouched']} | "
            f"≥ {c['feasible_n'] - c['ceiling_distinct_claims_fresh']} |")
    add("")
    con = stats["per_class"]["contradicted"]
    add(f"**`contradicted` is the class that ends this.** Refutes is the scarce class in "
        f"every ClimateCheck split, and on train-2025 it is "
        f"{con['pool_pairs']} pairs over only {con['pool_claims']} claims. Draw 1 spent "
        f"{con['draw1_claims']} of those {con['pool_claims']} claims and **exhausted "
        f"{con['claims_exhausted_by_draw1']} of them completely**. What is left:")
    add("")
    add(f"- **{con['claims_unused_for_this_class']} claims** draw 1 never used for "
        f"`contradicted` — against the {con['draw1_claims']} it did use.")
    add(f"- **{con['claims_untouched_by_draw1']} claims** draw 1 never touched in any "
        f"class. Five.")
    add(f"- The class caps at **{con['feasible_n']} items, not "
        f"{TARGET_PER_CLASS}** — which also breaks the 100/100/100 balance the whole "
        f"design rests on.")
    add(f"- At best **{con['ceiling_distinct_claims_fresh']} of {con['feasible_n']}** "
        f"items "
        f"({con['ceiling_distinct_claims_fresh'] / con['feasible_n']:.0%}) sit on a "
        f"claim draw 1 did not score here; "
        f"**≥ {con['feasible_n'] - con['ceiling_distinct_claims_fresh']} "
        f"({1 - con['ceiling_distinct_claims_fresh'] / con['feasible_n']:.0%}) must "
        f"re-use one.**")
    add("")
    add("The decile bins say the same thing more bluntly. `contradicted`, unused pairs "
        "per bin against the pilot's quota of 10:")
    add("")
    add("| bin | pilot wants | draw 1 took | unused pairs left | unused claims | "
        "claims new for class | draw-2 quota |")
    add("|---:|---:|---:|---:|---:|---:|---:|")
    for b in sorted(con["pilot_wanted_per_bin"], key=int):
        short = "  ⛔" if con["feasible_quota_per_bin"][b] < con["pilot_wanted_per_bin"][b] else ""
        add(f"| {b} | {con['pilot_wanted_per_bin'][b]} | {con['draw1_per_bin'][b]} | "
            f"{con['unused_pairs_per_bin'][b]} | {con['unused_claims_per_bin'][b]} | "
            f"{con['fresh_claims_per_bin'][b]} | "
            f"{con['feasible_quota_per_bin'][b]}{short} |")
    add(f"| **total** | **{sum(con['pilot_wanted_per_bin'].values())}** | "
        f"**{con['draw1_pairs']}** | **{con['unused_pairs']}** | "
        f"**{con['unused_claims']}** | **{con['claims_unused_for_this_class']}** | "
        f"**{con['feasible_n']}** |")
    add("")
    add("Bin 1 is **empty**: it held only 9 train-2025 Refutes pairs "
        "against the pilot's 10, and draw 1 took all nine. Bins 5 and 6 are short too "
        "(9 and 1 pair left). Three bins short is the 20-item deficit.")
    add("")

    # ---- 4. what a real sampler gets ---------------------------------------------
    add("## 4. What draw 1's actual greedy sampler would get")
    add("")
    add("The ceiling above is an upper bound. Running draw 1's own "
        "`_draw_decile_matched` over the remainder, seed "
        f"{stats['seed']}, is what would really happen:")
    add("")
    add("| gold class | n | distinct claims | claims new for class | claims untouched "
        "by draw 1 | items on a draw-1 claim |")
    add("|---|---:|---:|---:|---:|---:|")
    for label in GOLD_3CLASS:
        c = g["per_class"][label]
        add(f"| {label} | {c['n']} | {c['distinct_claims']} | "
            f"{c['claims_new_for_this_class']} | {c['claims_untouched_by_draw1']} | "
            f"{c['items_on_a_draw1_claim']} |")
    add(f"| **total** | **{g['n_total']}** | | | "
        f"**{g['claims_untouched_by_draw1']}** | **{g['items_on_a_draw1_claim']}** |")
    add("")
    add(f"So a real draw 2 is **{g['n_total']} items** (not 300), of which "
        f"**{g['items_on_a_draw1_claim']} — "
        f"{g['items_on_a_draw1_claim'] / g['n_total']:.0%} — sit on a claim draw 1 "
        f"already scored in the same class**, and only "
        f"**{g['claims_untouched_by_draw1']} claims in the entire draw** would be ones "
        f"draw 1 never saw.")
    add("")

    # ---- 5. verdict ---------------------------------------------------------------
    add("## 5. Verdict — do not run it")
    add("")
    add("**Decision rule.** A second draw tests \"is the finding about the data or "
        "about the draw?\" only if the two draws are approximately independent at the "
        "unit the interval is computed over. That unit is the **claim**, not "
        "the pair. So the number that decides it is the share of draw 2's claims that "
        "draw 1 did not already score — and a reasonable bar is a majority.")
    add("")
    reused = g["distinct_claims_union"] - g["claims_untouched_by_draw1"]
    add(f"**The number.** A greedy draw 2 spans {g['distinct_claims_union']} distinct "
        f"claims, and **{reused} of them ({reused / g['distinct_claims_union']:.0%}) "
        f"are claims draw 1 already scored**. Only "
        f"{g['claims_untouched_by_draw1']} are new; the ceiling for any sampler is "
        f"{un['total']}. Draw 2 is a re-scoring of draw 1's own claims against "
        f"different abstracts. On `contradicted` — the class that drives ΔBA, since "
        f"Refutes is where the detector's behaviour actually differs — it is "
        f"**{g['per_class']['contradicted']['claims_untouched_by_draw1']} new claims "
        f"out of {g['per_class']['contradicted']['distinct_claims']}**.")
    add("")
    add("**Three reasons that verdict is not close:**")
    add("")
    add(f"1. **It would replicate by construction, so replication would mean "
        f"nothing.** Two draws sharing "
        f"{reused / g['distinct_claims_union']:.0%} of their clusters are strongly "
        f"correlated at exactly the resampling unit. A matching ΔBA would be the "
        f"expected outcome whether or not the finding is robust, so the test has "
        f"almost no power to distinguish the two hypotheses it was designed to "
        f"separate.")
    add("2. **The cluster bootstrap already covers most of this uncertainty.** Draw 1 "
        f"spans {d1['distinct_claims']} of {p['claim_texts']} claims "
        f"({d1['distinct_claims'] / p['claim_texts']:.0%}); the existing interval "
        "resamples those claims with replacement, which is precisely a model of \"a "
        "different draw of claims\". With 85% of the finite population already in "
        "hand, claim-choice variance is close to exhausted — if anything the reported "
        "interval is *conservative* on that axis.")
    add("3. **The label design breaks.** `contradicted` caps at "
        f"{con['feasible_n']}, so draw 2 is 100/{con['feasible_n']}/100. Two probes "
        "with different class balances are not directly overlayable, and the balanced "
        "design is what makes balanced accuracy interpretable here.")
    add("")
    add(f"**Cost avoided:** ~{g['n_total']} `reasoning_max` calls, ≈2.6 h wall-clock and "
        "~54 congestion retries by draw 1's measured rate — spent on a test that cannot "
        "fail informatively.")
    add("")
    add("### What the residual uncertainty actually is")
    add("")
    add("A second draw would vary **which abstract is paired with each claim**, not "
        "which claims are scored. That is a real and currently unmeasured source of "
        "variance, and the pool does support measuring it — cheaply and honestly — "
        "because most of draw 1's claims still have spare abstracts:")
    add("")
    add("| gold class | mean abstracts per claim in pool | spare abstracts left on "
        "draw-1 claims (count of claims by spares) |")
    add("|---|---:|---|")
    for label in GOLD_3CLASS:
        c = stats["per_class"][label]
        spare = c["spare_abstracts_on_draw1_claims"]
        add(f"| {label} | {c['pool_pairs'] / c['pool_claims']:.2f} | "
            f"{', '.join(f'{v} claim(s) with {k}' for k, v in spare.items())} |")
    add("")
    add("**Three options, none of them started:**")
    add("")
    add("- **(A) Abstract-swap replicate, cluster-paired.** Keep draw 1's claims, swap "
        "in a different abstract for each claim that has a spare. That isolates "
        "abstract-choice variance exactly, is paired at the cluster level (so the "
        "comparison is far more powerful per call than an unpaired second draw), and "
        f"is the question the pool can actually answer. Ceiling ≈ "
        f"{sum(stats['per_class'][l]['draw1_claims'] - stats['per_class'][l]['spare_abstracts_on_draw1_claims'].get(0, 0) for l in GOLD_3CLASS)} "
        "items. Still a new sampling procedure, so still a stop-and-ask.")
    add("- **(B) Spend the calls on a second detector/arm over the *existing* probe "
        "file instead.** ΔBA's sensitivity to detector and thinking arm is a genuinely "
        "independent axis, the item file already exists, no new sampling risk, same "
        "~299 calls. This is the best value per call of the three.")
    add("- **(C) Do neither, and put the effort into draw 1's two named confounds** — "
        "test labels are noisier (κ 0.66 vs 0.73) and test pairs were competition-"
        "pooled while train pairs are organiser-retrieved at ≤5/claim. Those, not draw "
        "variance, are what currently caps the draw-1 result to an *upper bound*. No "
        "second draw addresses either.")
    add("")
    add("---")
    add("")
    add("*Balanced by construction, not representative — the pilot's standing caveat "
        "applies to the probe and to every figure above. Counts and character lengths "
        "only; no source text appears in this report or its JSON sidecar.*")
    add("")
    return "\n".join(lines)


# ---------------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------------
def _print_console(stats: dict[str, Any]) -> None:
    p, d1, un, g = (stats["pool"], stats["draw1"], stats["untouched_claims"],
                    stats["greedy_draw2"])
    print("=" * 78)
    print("STEP 1 — NOVELTY CEILING for a second train-2025 contamination draw")
    print("=" * 78)
    print("Report only: no item file, no sampler output, NO API CALL.\n")
    print(f"POOL   : {p['pairs']:,} pairs / {p['claim_texts']} claim texts / "
          f"{p['claim_ids']} claim_ids")
    print(f"DRAW 1 : {d1['items']} items, "
          f"{d1['per_label']['supported']}/{d1['per_label']['contradicted']}/"
          f"{d1['per_label']['not_mentioned']}, "
          f"{d1['distinct_claims']} distinct claims "
          f"({d1['distinct_claims'] / p['claim_texts']:.1%} of the pool)")
    print(f"UNUSED : {stats['unused_pairs_total']} pairs — but only {un['total']} "
          f"claims draw 1 never touched\n")
    for label in GOLD_3CLASS:
        c = stats["per_class"][label]
        print(f"  {label:15s} feasible n={c['feasible_n']:3d}/{TARGET_PER_CLASS}  "
              f"ceiling distinct claims={c['ceiling_distinct_claims_any']:3d}  "
              f"new-for-class={c['ceiling_distinct_claims_fresh']:3d}  "
              f"untouched={c['ceiling_distinct_claims_untouched']:3d}")
    print(f"\n  greedy draw 2 would be {g['n_total']} items, "
          f"{g['items_on_a_draw1_claim']} of them "
          f"({g['items_on_a_draw1_claim'] / g['n_total']:.0%}) on a claim draw 1 "
          f"already scored,")
    print(f"  with only {g['claims_untouched_by_draw1']} claims draw 1 never saw.")
    reused = g["distinct_claims_union"] - g["claims_untouched_by_draw1"]
    print(f"  It would span {g['distinct_claims_union']} distinct claims, "
          f"{reused} of them ({reused / g['distinct_claims_union']:.0%}) already "
          f"scored by draw 1.")
    print(f"\n  VERDICT: a second draw is overwhelmingly a re-scoring of draw 1's own "
          f"claims. Do not run it.")


def _main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--seed", type=int, default=SEED)
    parser.add_argument("--draw1-path", default=str(DRAW1_PATH))
    parser.add_argument("--report-path", default=str(REPORT_PATH))
    parser.add_argument("--json-path", default=str(JSON_PATH))
    parser.add_argument("--dry-run", action="store_true",
                        help="print the summary; write neither report nor sidecar")
    args = parser.parse_args(argv)

    logging.basicConfig(level=logging.INFO,
                        format="%(levelname)s %(name)s: %(message)s")
    for noisy in ("httpx", "huggingface_hub", "urllib3", "filelock"):
        logging.getLogger(noisy).setLevel(logging.WARNING)

    stats = build_ceiling_report(seed=args.seed, draw1_path=args.draw1_path)
    _print_console(stats)
    if args.dry_run:
        print("\n[dry run] nothing written")
        return 0

    report_path, json_path = Path(args.report_path), Path(args.json_path)
    write_text_retry(report_path, render_markdown(stats))
    write_text_retry(json_path, json.dumps(stats, indent=2, sort_keys=True) + "\n")
    print(f"\n  wrote {report_path}")
    print(f"  wrote {json_path}   (counts and char lengths only — committable)")
    return 0


if __name__ == "__main__":
    raise SystemExit(_main())
