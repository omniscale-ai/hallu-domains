"""Contamination probe, second draw — a replication set for the first contamination draw.

The first draw (``src.sample_contamination``) took 299 pairs from ClimateCheck's exposed
2025-era train split and ran them under
``reasoning_max``, giving a paired ΔBA against the test-split pilot of **+0.043
[−0.034, +0.118]** at S2. This module draws a **second, pair-disjoint set from the same
pool**, so the question "is that number about the data, or about which 299 pairs we
happened to draw?" can be asked directly.

**The ceiling analysis says this draw is mostly a re-scoring of draw 1's own claims,
and that was reported before it was built.** ``python -m analysis.ceiling_contamination_draw2``
derives the numbers: the pool has 845 unused *pairs* but only **40 unused *claims***, and
the claim is the unit ``score.py``'s bootstrap resamples. Draw 2 was built and run
deliberately after that finding was known. Every table from it must carry the overlap
caveat the report states.

The sampling rules, in force here:

* **Source**: the 2025 train portion, loaded only through
  ``src/loaders/climatecheck_train2025.py`` (the one authorized train-split loader), **minus every
  ``(claim_id, abstract_id)`` pair in** ``items/items_contamination_cc2025.jsonl``.
  Pair-level disjointness from draw 1 is asserted, not assumed.
* **Labels**: target 100/100/100, the same design as draw 1 and the pilot.
* **Length**: within each class, decile-histogram matched against **the same reference
  draw 1 used** — the pilot-300's ClimateCheck per-class ``evidence_chars`` deciles.
  Keeping the reference identical is what makes draw 1 and draw 2 comparable to each
  other *and* to the test-split pilot.
* **Claim diversity, with novelty preferred**: within a bin, one pair per claim before
  any claim takes a second (draw 1's round-robin), and *within* each round the claims
  draw 1 never used go first. This is the one deliberate departure from draw 1's own
  ``_draw_decile_matched``, whose key carries no novelty term. Draw 1's function is left
  untouched, so draw 1 stays byte-reproducible.

  The stricter reading — novelty outranking the round-robin entirely
  (``--novelty-priority first``) — was measured and **rejected**. Both orderings reach
  **the same 40 untouched claims** (that is the pool's ceiling either way), but
  novelty-first collapses draw 2 from **206 distinct claims to 152**, because a virgin
  claim takes a second and third pair before a used claim takes its first. The
  bootstrap resamples clusters, so novelty-first buys no extra novelty at all and pays
  54 clusters for it.
* **Never pad, never duplicate, never borrow across bins.** A short bin is reported and
  left short. That is why draw 1 emitted 299 and this one emits fewer still.

Emitted to ``items/items_contamination_cc2025_draw2.jsonl`` in the same
``climatecheck:train2025:`` namespace, with IDs, labels, strata and char counts only —
never merged into ``items.jsonl`` or ``items_pilot.jsonl``. This module makes no API
call and starts no run.
"""

from __future__ import annotations

import argparse
import json
import logging
import random
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any, Final, Sequence

import numpy as np

from src.artifacts import (
    read_items,
    sidecar_path,
    write_items,
    write_sha256,
    write_text_retry,
)
from src.loaders.climatecheck import load_climatecheck
from src.loaders.climatecheck_train2025 import (
    TRAIN2025_ID_PREFIX,
    load_climatecheck_train2025,
)
from src.sample_contamination import (
    ContaminationSampleError,
    _bin_of,
    _decile_edges,
    check_disjoint_from_test,
    load_pilot_reference,
)
from src.sample_pilot import _assert_nothing_fabricated, _write_preview
from src.schema import GOLD_3CLASS, Item, strip_text, validate_item

logger = logging.getLogger(__name__)

__all__ = [
    "DRAW1_PATH",
    "ITEMS_PATH",
    "SEED",
    "TARGET_PER_CLASS",
    "build_draw2_sample",
    "check_disjoint_from_draw1",
    "draw_decile_matched_preferring_novel",
]

SEED: Final[int] = 20260731
TARGET_PER_CLASS: Final[int] = 100
_N_DECILES: Final[int] = 10

DRAW1_PATH: Final[Path] = Path("items/items_contamination_cc2025.jsonl")
ITEMS_PATH: Final[Path] = Path("items/items_contamination_cc2025_draw2.jsonl")
PILOT_PATH: Final[Path] = Path("items/items_pilot.jsonl")
PREVIEW_PATH: Final[Path] = Path("data/preview/contamination_cc2025_draw2.csv")
FIGURES_DIR: Final[Path] = Path("results/contamination/figures_contamination_cc2025_draw2")
REPORT_PATH: Final[Path] = Path("results/contamination/contamination_cc2025_draw2_sampling_report.md")


# ---------------------------------------------------------------------------------
# the draw
# ---------------------------------------------------------------------------------
def _key_for(candidates, prior_usage: Counter, used: Counter, novelty_priority: str):
    """Sort key for "which pair in this bin next": diversity and novelty, ordered."""
    if novelty_priority == "first":
        return lambda j: (prior_usage[candidates[j]["cluster_id"]],
                          used[candidates[j]["cluster_id"]])
    return lambda j: (used[candidates[j]["cluster_id"]],          # "tiebreak", default
                      prior_usage[candidates[j]["cluster_id"]])


def draw_decile_matched_preferring_novel(
    pool: list[Item],
    pilot_chars: Sequence[int],
    rng: random.Random,
    prior_usage: Counter,
    novelty_priority: str = "tiebreak",
    topup: bool = False,
) -> tuple[list[Item], dict[str, Any]]:
    """Decile-match the pilot class, preferring claims ``prior_usage`` has not seen.

    Identical in shape to ``src.sample_contamination._draw_decile_matched`` — round-robin over bins, one
    slot per open bin per pass, per-bin shortfalls recorded and never borrowed — with a
    novelty preference added to the tie-break inside a bin. Draw 1's key is
    ``used_in_this_draw[claim]`` alone.

    ``novelty_priority`` chooses between two readings of the draw-2 rule
    *"prefer claims draw 1 never used, then claims it used least, then round-robin one
    pair per claim before any claim takes a second"*:

    * ``"tiebreak"`` (**default**) — key ``(used_in_this_draw, prior_usage)``. Honours
      the round-robin clause exactly: every claim in a bin gets a first pair before any
      takes a second, and *within* each round the never-used claims go first.
    * ``"first"`` — key ``(prior_usage, used_in_this_draw)``. Novelty outranks the
      round-robin, so a never-used claim can take a second pair before a used claim
      takes its first. Measured: reaches the same 40 untouched claims as
      ``"tiebreak"`` while collapsing draw 2 to **152 clusters against 206**. Strictly
      worse here; kept selectable so the measurement stays reproducible.

    ``prior_usage`` counts draw 1's use of a claim across **all** classes, because the
    bootstrap clusters on claim text regardless of label: a claim the detector already
    judged under any label is not a fresh cluster.

    Args:
        pool: candidate items for one gold class, draw-1 pairs already removed.
        pilot_chars: that class's ``evidence_chars`` in the pilot reference.
        rng: seeded RNG; the only source of nondeterminism.
        prior_usage: claim (``cluster_id``) -> how many pairs draw 1 took from it.
        novelty_priority: ``"tiebreak"`` or ``"first"``, as above.
        topup: fill a short bin from its nearest neighbours. Weakens the
            length match on purpose; every topped-up pair is stamped with its
            intended and source bin. Off by default.

    Returns:
        ``(drawn items, diagnostics)``.
    """
    if novelty_priority not in ("tiebreak", "first"):
        raise ValueError(
            f"novelty_priority must be 'tiebreak' or 'first', got "
            f"{novelty_priority!r}"
        )
    edges = _decile_edges(pilot_chars)
    wanted = Counter(_bin_of(edges, v) for v in pilot_chars)

    by_bin: dict[int, list[Item]] = defaultdict(list)
    unbinnable = 0
    for item in pool:
        b = _bin_of(edges, item["evidence_chars"])
        if b in wanted:
            by_bin[b].append(item)
        else:  # cannot happen with quantile edges over an occupied pilot class
            unbinnable += 1

    remaining: dict[int, list[Item]] = {}
    for b in sorted(wanted):
        # Sort before shuffling so the draw depends only on the seed, never on the
        # loader's row order.
        members = sorted(by_bin.get(b, []), key=lambda i: i["item_id"])
        rng.shuffle(members)
        remaining[b] = members
    pool_pairs_per_bin = {b: len(remaining[b]) for b in sorted(wanted)}
    pool_claims_per_bin = {
        b: len({i["cluster_id"] for i in remaining[b]}) for b in sorted(wanted)
    }
    novel_claims_per_bin = {
        b: len({i["cluster_id"] for i in remaining[b] if not prior_usage[i["cluster_id"]]})
        for b in sorted(wanted)
    }

    used: Counter = Counter()
    chosen_by_bin: dict[int, list[Item]] = {b: [] for b in wanted}
    while True:
        progress = False
        for b in sorted(wanted):
            if len(chosen_by_bin[b]) >= wanted[b] or not remaining[b]:
                continue
            candidates = remaining[b]
            pick = min(range(len(candidates)),
                       key=_key_for(candidates, prior_usage, used, novelty_priority))
            item = candidates.pop(pick)
            chosen_by_bin[b].append(item)
            used[item["cluster_id"]] += 1
            progress = True
        if not progress:
            break

    # ----- optional top-up from neighbouring bins ---------------------------------
    # Off by default, and it is a deliberate weakening of the length match: every
    # topped-up pair sits in the wrong length bin on purpose. Each one is stamped with
    # its intended and source bin so the skew stays visible and the set can be scored
    # with the top-up excluded. An authorised exception to the never-borrow rule.
    topup_plan: list[dict[str, int]] = []
    if topup:
        deficits = {b: wanted[b] - len(chosen_by_bin[b])
                    for b in sorted(wanted) if len(chosen_by_bin[b]) < wanted[b]}
        spare = {b: len(remaining[b]) for b in sorted(wanted)}
        n_bins = len(wanted)
        for target_bin in sorted(deficits):
            need = deficits[target_bin]
            radius = 1
            while need > 0 and radius < n_bins:
                # Alternate one pair at a time between the two sides at this radius,
                # so a deficit is filled symmetrically and the class mean moves as
                # little as the pool allows. Draining one side first would skew it.
                while need > 0:
                    took_any = False
                    for src in (target_bin - radius, target_bin + radius):
                        if need == 0:
                            break
                        if spare.get(src, 0) <= 0:
                            continue
                        candidates = remaining[src]
                        pick = min(range(len(candidates)), key=_key_for(
                            candidates, prior_usage, used, novelty_priority))
                        item = candidates.pop(pick)
                        used[item["cluster_id"]] += 1
                        spare[src] -= 1
                        need -= 1
                        took_any = True
                        chosen_by_bin[target_bin].append(item)
                        topup_plan.append({
                            "item_index": len(topup_plan),
                            "intended_bin": target_bin,
                            "source_bin": src,
                            "distance": abs(src - target_bin),
                            "evidence_chars": item["evidence_chars"],
                            "item_id": item["item_id"],
                        })
                    if not took_any:
                        break
                radius += 1

    drawn = [item for b in sorted(chosen_by_bin) for item in chosen_by_bin[b]]
    achieved = {b: len(chosen_by_bin[b]) for b in sorted(wanted)}
    shortfalls = {
        b: {"wanted": wanted[b], "achieved": achieved[b],
            "pool_pairs": pool_pairs_per_bin[b]}
        for b in sorted(wanted) if achieved[b] < wanted[b]
    }
    claims_used = set(used)
    diagnostics: dict[str, Any] = {
        # Floats, exactly as used for binning — truncating to int would make the
        # committed report unable to reproduce its own histograms (draw 1's convention).
        "interior_edges": [float(e) for e in edges[1:-1]],
        "n_bins": len(edges) - 1,
        "wanted_per_bin": {b: wanted[b] for b in sorted(wanted)},
        "achieved_per_bin": achieved,
        "pool_pairs_per_bin": pool_pairs_per_bin,
        "pool_claims_per_bin": pool_claims_per_bin,
        "novel_claims_per_bin": novel_claims_per_bin,
        "shortfalls": shortfalls,
        "unbinnable_pool_items": unbinnable,
        "reuse_histogram": dict(Counter(n for n in used.values() if n > 1)),
        "topup_used": bool(topup_plan),
        "topup_plan": topup_plan,
        "topup_n": len(topup_plan),
        "distinct_claims_used": len(claims_used),
        "distinct_claims_novel": sum(1 for c in claims_used if not prior_usage[c]),
        "items_on_a_draw1_claim": sum(1 for i in drawn if prior_usage[i["cluster_id"]]),
    }
    return drawn, diagnostics


# ---------------------------------------------------------------------------------
# integrity
# ---------------------------------------------------------------------------------
def check_disjoint_from_draw1(
    draw2: list[Item], draw1: list[dict[str, Any]]
) -> dict[str, Any]:
    """Assert draw 2 shares no ``(claim_id, abstract_id)`` pair with draw 1.

    Pair-level disjointness is the one property that makes draw 2 a replication rather
    than a partial re-run, so it raises rather than filters. Claim-level overlap is
    expected and large — it is measured and reported, never treated as an error.
    """
    ids1 = {i["item_id"] for i in draw1}
    ids2 = {i["item_id"] for i in draw2}
    shared = ids1 & ids2
    if shared:
        raise ContaminationSampleError(
            f"{len(shared)} pair(s) appear in BOTH contamination draws "
            f"(e.g. {sorted(shared)[:3]}). Draw 2 must be pair-disjoint from draw 1 — "
            f"STOP, do not weaken this check."
        )
    claims1 = {i["cluster_id"] for i in draw1}
    claims2 = {i["cluster_id"] for i in draw2}
    return {
        "pair_overlap": 0,
        "draw2_claims": len(claims2),
        "claims_shared_with_draw1": len(claims1 & claims2),
        "claims_new_vs_draw1": len(claims2 - claims1),
        "draw1_claims_not_reused": len(claims1 - claims2),
        "items_on_a_draw1_claim": sum(1 for i in draw2 if i["cluster_id"] in claims1),
    }


def _topup_summary(
    per_class: dict[str, dict[str, Any]],
    pilot_cc: list[dict[str, Any]],
    drawn: list[Item],
) -> dict[str, Any]:
    """Aggregate the top-up and state the length skew it bought. Counts only."""
    allocation: list[dict[str, Any]] = []
    per_label: dict[str, int] = {}
    for label, diag in per_class.items():
        plan = diag.get("topup_plan", [])
        per_label[label] = len(plan)
        agg = Counter((e["intended_bin"], e["source_bin"]) for e in plan)
        for (target, src), n in sorted(agg.items()):
            allocation.append({
                "gold_3class": label, "intended_bin": target, "source_bin": src,
                "distance": abs(src - target), "n": n,
            })

    skew: dict[str, Any] = {}
    for label in GOLD_3CLASS:
        pilot_vals = np.asarray([i["evidence_chars"] for i in pilot_cc
                                 if i["gold_3class"] == label], dtype=float)
        all_vals = np.asarray([i["evidence_chars"] for i in drawn
                               if i["gold_3class"] == label], dtype=float)
        clean = np.asarray([i["evidence_chars"] for i in drawn
                            if i["gold_3class"] == label
                            and not i["strata"]["topup_from_neighbour_bin"]],
                           dtype=float)
        skew[label] = {
            "pilot_mean": float(pilot_vals.mean()),
            "pilot_median": float(np.median(pilot_vals)),
            "drawn_mean": float(all_vals.mean()),
            "drawn_median": float(np.median(all_vals)),
            "drawn_mean_excluding_topup": float(clean.mean()) if clean.size else None,
            "mean_shift_vs_pilot": float(all_vals.mean() - pilot_vals.mean()),
        }
    return {
        "n_total": sum(per_label.values()),
        "per_label": per_label,
        "allocation": allocation,
        "max_bin_distance": max((a["distance"] for a in allocation), default=0),
        "evidence_chars_skew": skew,
    }


def _stamp_topup(
    drawn: list[Item], per_class: dict[str, dict[str, Any]]
) -> list[Item]:
    """Stamp every item with whether it came from a neighbouring length bin.

    **Every** item gets the three keys, not just the topped-up ones, so the schema is
    uniform across the file and a groupby on ``strata.topup_from_neighbour_bin`` never
    hits a missing key. On a normally-drawn pair the flag is ``False`` and the two bin
    fields are ``None``.

    This is what makes the weakened length match *auditable rather than hidden*: the
    set can be scored whole, or with ``topup_from_neighbour_bin`` filtered out to
    recover an exactly length-matched subset.
    """
    stamps: dict[str, dict[str, int]] = {}
    for diag in per_class.values():
        for entry in diag.get("topup_plan", []):
            stamps[entry["item_id"]] = {
                "intended": entry["intended_bin"],
                "source": entry["source_bin"],
            }

    stamped: list[Item] = []
    for item in drawn:
        mark = stamps.get(item["item_id"])
        copy = dict(item)
        copy["strata"] = {
            **item["strata"],
            "topup_from_neighbour_bin": mark is not None,
            "topup_intended_bin": mark["intended"] if mark else None,
            "topup_source_bin": mark["source"] if mark else None,
        }
        validate_item(copy)
        stamped.append(copy)  # type: ignore[arg-type]
    return stamped


def _length_summary(values: Sequence[int]) -> dict[str, float]:
    a = np.asarray(list(values), dtype=float)
    return {
        "n": int(a.size), "min": float(a.min()), "median": float(np.median(a)),
        "mean": float(a.mean()), "p90": float(np.quantile(a, 0.90)),
        "p95": float(np.quantile(a, 0.95)), "max": float(a.max()),
    }


# ---------------------------------------------------------------------------------
# the build
# ---------------------------------------------------------------------------------
def build_draw2_sample(
    *,
    seed: int = SEED,
    pilot_path: Path | str = PILOT_PATH,
    draw1_path: Path | str = DRAW1_PATH,
    novelty_priority: str = "tiebreak",
    topup: bool = False,
) -> tuple[list[Item], dict[str, Any]]:
    """Draw the pair-disjoint replication sample. Returns ``(items, stats)``."""
    print("=" * 78)
    print(f"CONTAMINATION PROBE — DRAW 2 (replication), seed={seed}, "
          f"target {TARGET_PER_CLASS} per class")
    print("=" * 78)
    print("⛔ Loads the TRAIN split, through the train-2025 loader only. Own namespace, own")
    print("   item file; never merged into items.jsonl or items_pilot.jsonl.")
    print("⚠️ The ceiling analysis (analysis/ceiling_contamination_draw2) found only 40")
    print("   unused CLAIMS behind the 845 unused pairs. Built deliberately")
    print("   after that finding; every table from it carries the overlap caveat.")
    print("BALANCED BY CONSTRUCTION, NOT REPRESENTATIVE — the pilot's standing caveat.")

    pilot_cc = load_pilot_reference(pilot_path)
    print(f"\n  pilot reference: {len(pilot_cc)} ClimateCheck items, "
          f"{dict(Counter(i['gold_3class'] for i in pilot_cc))}")

    draw1 = read_items(Path(draw1_path))
    d1_ids = {i["item_id"] for i in draw1}
    prior_usage: Counter = Counter(i["cluster_id"] for i in draw1)
    print(f"  draw 1         : {len(draw1)} items, "
          f"{dict(Counter(i['gold_3class'] for i in draw1))}, "
          f"{len(prior_usage)} distinct claims")

    train_items = load_climatecheck_train2025(with_text=True)
    n_clusters = len({i["cluster_id"] for i in train_items})
    stray = d1_ids - {i["item_id"] for i in train_items}
    if stray:
        raise ContaminationSampleError(
            f"{len(stray)} draw-1 item(s) are absent from the live train-2025 pool "
            f"(e.g. {sorted(stray)[:3]}). The dataset changed — STOP and report."
        )
    print(f"\n  2025-train pool: {len(train_items)} pairs over {n_clusters} claims")

    pool = [i for i in train_items if i["item_id"] not in d1_ids]
    print(f"  minus draw 1   : {len(pool)} unused pairs over "
          f"{len({i['cluster_id'] for i in pool})} claims")
    virgin = {i["cluster_id"] for i in pool} - set(prior_usage)
    print(f"  claims draw 1 NEVER touched, still available: {len(virgin)} "
          f"of {n_clusters}")

    # Cross-split integrity before sampling: any overlap voids the comparison.
    print("\n  cross-split integrity vs the test split:")
    test_items = load_climatecheck(with_text=True)
    disjoint = check_disjoint_from_test(train_items, test_items)
    print(f"     claim-text overlap             : {disjoint['claim_text_overlap']}  ✓")
    print(f"     (claim_id, abstract_id) overlap: {disjoint['pair_overlap']}  ✓")
    print(f"     bare claim_id overlap          : "
          f"{disjoint['bare_claim_id_overlap']}  ✓")

    print(f"\n  length match: per class, the pilot's own {label_note()} — the SAME "
          f"reference draw 1 used.")

    rng = random.Random(seed)
    drawn: list[Item] = []
    per_class: dict[str, dict[str, Any]] = {}
    for label in GOLD_3CLASS:
        cls_pool = [i for i in pool if i["gold_3class"] == label]
        pilot_chars = [i["evidence_chars"] for i in pilot_cc
                       if i["gold_3class"] == label]
        picked, diag = draw_decile_matched_preferring_novel(
            cls_pool, pilot_chars, rng, prior_usage,
            novelty_priority=novelty_priority, topup=topup)
        per_class[label] = diag

        print(f"\n  --- {label}: drew {len(picked)} of {TARGET_PER_CLASS} ---")
        print(f"     {'bin':>4} {'pilot':>6} {'drawn':>6} {'pool pairs':>11} "
              f"{'pool claims':>12} {'novel claims':>13}")
        for b in sorted(diag["wanted_per_bin"]):
            w, a = diag["wanted_per_bin"][b], diag["achieved_per_bin"][b]
            flag = "   *** SHORTFALL ***" if a < w else ""
            print(f"     {b:>4} {w:>6} {a:>6} {diag['pool_pairs_per_bin'][b]:>11} "
                  f"{diag['pool_claims_per_bin'][b]:>12} "
                  f"{diag['novel_claims_per_bin'][b]:>13}{flag}")
        if len(picked) < TARGET_PER_CLASS:
            message = (
                f"SHORTFALL: climatecheck-train2025 draw 2 / {label} — took all "
                f"{len(picked)} available under the decile constraint against a target "
                f"of {TARGET_PER_CLASS}. Not padded, not duplicated, not borrowed from "
                f"adjacent bins."
            )
            logger.warning(message)
            print(f"     !! {message}")
        print(f"     distinct claims used: {diag['distinct_claims_used']}"
              f"   of which draw 1 never saw: {diag['distinct_claims_novel']}"
              f"   items on a draw-1 claim: {diag['items_on_a_draw1_claim']}")
        drawn.extend(picked)

    drawn.sort(key=lambda i: i["item_id"])

    ids = [i["item_id"] for i in drawn]
    assert len(set(ids)) == len(ids), "duplicate (claim_id, abstract_id) in the output"
    assert all(i["item_id"].startswith(TRAIN2025_ID_PREFIX) for i in drawn)
    assert all(i["strata"]["exposure_probe"] for i in drawn)
    assert all(i["strata"]["data_version"] == "2025" for i in drawn)
    # Provenance is checked before the top-up stamp is applied, because the check
    # demands byte-equality with the loaded row and the stamp is the one field this
    # module adds. Nothing else about any item is ever altered.
    _assert_nothing_fabricated(drawn, train_items)
    drawn = _stamp_topup(drawn, per_class)
    overlap = check_disjoint_from_draw1(drawn, draw1)

    # ----- summary ----------------------------------------------------------------
    claims_used = {i["cluster_id"] for i in drawn}
    claims_per_label = {
        label: len({i["cluster_id"] for i in drawn if i["gold_3class"] == label})
        for label in GOLD_3CLASS
    }
    overall_reuse = Counter(
        n for n in Counter(i["cluster_id"] for i in drawn).values() if n > 1
    )
    _FIELDS = ("evidence_chars", "candidate_chars")
    length_stats = {
        field: {
            "pilot_cc300": _length_summary([i[field] for i in pilot_cc]),
            "draw1": _length_summary([i[field] for i in draw1]),
            "draw2": _length_summary([i[field] for i in drawn]),
        }
        for field in _FIELDS
    }
    per_class_length_stats = {
        label: {
            field: {
                key: _length_summary([i[field] for i in items
                                      if i["gold_3class"] == label])
                for key, items in (("pilot_cc300", pilot_cc), ("draw1", draw1),
                                   ("draw2", drawn))
            }
            for field in _FIELDS
        }
        for label in GOLD_3CLASS
    }

    print("\n" + "=" * 78)
    print(f"DRAW 2: {len(drawn)} items")
    print("=" * 78)
    print(f"  per label       : {dict(Counter(i['gold_3class'] for i in drawn))}")
    print(f"  distinct claims : {len(claims_used)}")
    print(f"  pair overlap with draw 1        : {overlap['pair_overlap']}  ✓")
    print(f"  claims shared with draw 1       : "
          f"{overlap['claims_shared_with_draw1']} of {len(claims_used)}"
          f"  ({overlap['claims_shared_with_draw1'] / len(claims_used):.0%})")
    print(f"  claims draw 1 never saw         : {overlap['claims_new_vs_draw1']}")
    print(f"  items sitting on a draw-1 claim : "
          f"{overlap['items_on_a_draw1_claim']} of {len(drawn)}"
          f"  ({overlap['items_on_a_draw1_claim'] / len(drawn):.0%})")

    topup_stats = _topup_summary(per_class, pilot_cc, drawn)
    if topup_stats["n_total"]:
        print(f"\n  ⛔ TOP-UP FROM NEIGHBOURING LENGTH BINS: "
              f"{topup_stats['n_total']} pairs")
        print(f"     These sit in the WRONG length bin on purpose. Each is stamped")
        print(f"     strata.topup_from_neighbour_bin=true, so the set can be scored")
        print(f"     whole or filtered back to an exactly length-matched subset.")
        for a in topup_stats["allocation"]:
            print(f"       {a['gold_3class']:13s} bin {a['intended_bin']} <- "
                  f"{a['n']} from bin {a['source_bin']}  (distance {a['distance']})")
        print(f"     furthest donor bin: {topup_stats['max_bin_distance']} away")
        for label in GOLD_3CLASS:
            s = topup_stats["evidence_chars_skew"][label]
            if not topup_stats["per_label"].get(label):
                continue
            print(f"     {label} evidence_chars mean: pilot {s['pilot_mean']:.0f} -> "
                  f"drawn {s['drawn_mean']:.0f} "
                  f"({s['mean_shift_vs_pilot']:+.0f} chars, "
                  f"{s['mean_shift_vs_pilot'] / s['pilot_mean']:+.1%})")

    stats: dict[str, Any] = {
        "seed": seed,
        "novelty_priority": novelty_priority,
        "topup_from_neighbour_bins": topup,
        "target_per_class": TARGET_PER_CLASS,
        "n_total": len(drawn),
        "per_label": {l: sum(1 for i in drawn if i["gold_3class"] == l)
                      for l in GOLD_3CLASS},
        "draw1_per_label": {l: sum(1 for i in draw1 if i["gold_3class"] == l)
                            for l in GOLD_3CLASS},
        "pilot_per_label": {l: sum(1 for i in pilot_cc if i["gold_3class"] == l)
                            for l in GOLD_3CLASS},
        "pool_pairs_total": len(train_items),
        "pool_claims_total": n_clusters,
        "unused_pool_pairs": len(pool),
        "claims_never_touched_by_draw1": len(virgin),
        "distinct_claims_used": len(claims_used),
        "draw1_distinct_claims": len({i["cluster_id"] for i in draw1}),
        "distinct_claims_per_label": claims_per_label,
        "draw1_distinct_claims_per_label": {
            l: len({i["cluster_id"] for i in draw1 if i["gold_3class"] == l})
            for l in GOLD_3CLASS},
        "overall_reuse_histogram": dict(overall_reuse),
        "draw1_reuse_histogram": dict(sorted(Counter(
            Counter(i["cluster_id"] for i in draw1).values()).items())),
        "draw2_reuse_histogram": dict(sorted(Counter(
            Counter(i["cluster_id"] for i in drawn).values()).items())),
        "reuse_histogram_excluding_topup": dict(sorted(Counter(
            Counter(i["cluster_id"] for i in drawn
                    if not i["strata"]["topup_from_neighbour_bin"]).values()
        ).items())),
        "per_class_matching": per_class,
        "cross_split_disjointness": disjoint,
        "overlap_with_draw1": overlap,
        "length_stats": length_stats,
        "per_class_length_stats": per_class_length_stats,
        "narrative_groups": _narrative_groups(drawn, draw1),
        "decile_histograms": _decile_histograms(pilot_cc, draw1, drawn),
        "topup": topup_stats,
    }
    return drawn, stats


def label_note() -> str:
    return "`evidence_chars` decile histogram of its own 100 pilot items"


def _narrative_groups(
    drawn: list[Item], draw1: list[dict[str, Any]]
) -> dict[str, Any]:
    """Narrative groups are multi-label: a claim counts in every group it carries."""
    def tally(items: Sequence[dict[str, Any]]) -> dict[str, int]:
        c: Counter = Counter()
        for item in items:
            for group in item["strata"]["narrative_groups"]:
                c[group] += 1
        return dict(sorted(c.items()))

    return {
        "note": "multi-label: groups OVERLAP and sum to more than n",
        "draw2": tally(drawn),
        "draw1": tally(draw1),
        "draw2_multi_narrative_items": sum(
            1 for i in drawn if i["strata"]["is_multi_narrative"]),
        "draw1_multi_narrative_items": sum(
            1 for i in draw1 if i["strata"]["is_multi_narrative"]),
    }


def _decile_histograms(
    pilot_cc: list[dict[str, Any]],
    draw1: list[dict[str, Any]],
    drawn: list[Item],
) -> dict[str, Any]:
    """Per class, the bin-by-bin counts for all three sets on the pilot's own edges."""
    out: dict[str, Any] = {}
    for label in GOLD_3CLASS:
        pilot_chars = [i["evidence_chars"] for i in pilot_cc
                       if i["gold_3class"] == label]
        edges = _decile_edges(pilot_chars)
        bins = sorted(Counter(_bin_of(edges, v) for v in pilot_chars))

        def hist(items: Sequence[dict[str, Any]]) -> dict[int, int]:
            c = Counter(_bin_of(edges, i["evidence_chars"])
                        for i in items if i["gold_3class"] == label)
            return {b: c.get(b, 0) for b in bins}

        pilot_h, d1_h, d2_h = hist(pilot_cc), hist(draw1), hist(drawn)
        ranges = {}
        for b in bins:
            vals = [v for v in pilot_chars if _bin_of(edges, v) == b]
            ranges[b] = [min(vals), max(vals)]
        out[label] = {
            "pilot": pilot_h, "draw1": d1_h, "draw2": d2_h,
            "pilot_char_range_per_bin": ranges,
            "draw2_minus_pilot": {b: d2_h[b] - pilot_h[b] for b in bins},
            "draw2_minus_draw1": {b: d2_h[b] - d1_h[b] for b in bins},
            "max_abs_gap_vs_pilot": max(abs(d2_h[b] - pilot_h[b]) for b in bins),
            "max_abs_gap_vs_draw1": max(abs(d2_h[b] - d1_h[b]) for b in bins),
        }
    return out


# ---------------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------------
def _main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--seed", type=int, default=SEED)
    parser.add_argument("--topup-neighbour-bins", action="store_true",
                        help="fill short bins from their nearest neighbours to reach "
                             "the 100-per-class target. WEAKENS the length "
                             "match; every such pair is stamped in strata.")
    parser.add_argument("--novelty-priority", default="tiebreak",
                        choices=["tiebreak", "first"],
                        help="how novelty competes with the round-robin inside a "
                             "bin; see draw_decile_matched_preferring_novel")
    parser.add_argument("--items-path", default=str(ITEMS_PATH))
    parser.add_argument("--draw1-path", default=str(DRAW1_PATH))
    parser.add_argument("--pilot-path", default=str(PILOT_PATH))
    parser.add_argument("--preview-path", default=str(PREVIEW_PATH))
    parser.add_argument("--figures-dir", default=str(FIGURES_DIR))
    parser.add_argument("--report-path", default=str(REPORT_PATH))
    parser.add_argument("--force", action="store_true",
                        help="overwrite an existing item file")
    parser.add_argument("--dry-run", action="store_true",
                        help="report only; write nothing")
    args = parser.parse_args(argv)

    logging.basicConfig(level=logging.INFO,
                        format="%(levelname)s %(name)s: %(message)s")
    for noisy in ("httpx", "huggingface_hub", "urllib3", "filelock"):
        logging.getLogger(noisy).setLevel(logging.WARNING)

    # Refuse before anything loads, so the guard needs no network to fire.
    items_path = Path(args.items_path)
    if items_path.exists() and not args.force and not args.dry_run:
        print(f"\nREFUSING TO OVERWRITE {items_path}.")
        print("Contamination item files are written once and hashed; regenerating one")
        print("orphans every cached response keyed on its items. Pass --force only if")
        print("you have decided that is what you want.")
        return 1

    drawn, stats = build_draw2_sample(
        seed=args.seed, pilot_path=args.pilot_path, draw1_path=args.draw1_path,
        novelty_priority=args.novelty_priority, topup=args.topup_neighbour_bins)
    if args.dry_run:
        print("\n[dry run] nothing written")
        return 0

    stripped = [strip_text(item) for item in drawn]
    for item in stripped:
        validate_item(item)
        assert all(item[f] is None for f in ("evidence", "query", "candidate")), \
            "source text must never reach the committed item file"

    digest = write_items(items_path, stripped)
    sidecar_digest = write_sha256(items_path)
    assert digest == sidecar_digest, "in-memory and on-disk hashes disagree"
    stats["items_sha256"] = digest
    stats["items_path"] = str(items_path)

    _write_preview(Path(args.preview_path), drawn)

    from src.report_contamination_draw2 import render_report, write_figures

    pilot_cc = load_pilot_reference(args.pilot_path)
    draw1 = read_items(Path(args.draw1_path))
    figures_dir = Path(args.figures_dir)
    figures = write_figures(pilot_cc, draw1, drawn, figures_dir)

    report_path = Path(args.report_path)
    write_text_retry(report_path, render_report(stats))
    json_path = figures_dir / "sampling_report.json"
    write_text_retry(json_path, json.dumps(stats, indent=2, sort_keys=True) + "\n")

    print(f"\n  wrote {items_path}  ({len(stripped)} items, source text stripped)")
    print(f"  wrote {sidecar_path(items_path)}")
    print(f"  items_contamination_cc2025_draw2.sha256 = {digest}")
    print(f"  wrote {args.preview_path}  (gitignored, WITH text)")
    for figure in figures:
        print(f"  wrote {figure}  (counts and lengths only — committable)")
    print(f"  wrote {report_path}")
    print(f"  wrote {json_path}  (counts only — committable)")
    return 0


if __name__ == "__main__":
    raise SystemExit(_main())
