"""Contamination-probe evaluation set for ClimateCheck.

The 2025-era portion of ClimateCheck's train split (1,144 pairs over 259 claims) has
been public with gold labels since April 2025 — the part of the corpus most exposed to
training-data contamination. The test split's gold labels were only published
2026-06-19. Running the judge on an exposed-train sample and comparing against its
test-split performance directly measures how much contamination inflates measured
performance. If performance on exposed pairs is not inflated, contamination is not a
practical concern and those train pairs become usable evaluation material. The
measurement is worth having whichever way it comes out.

This module only prepares the item file — it makes no API call and starts no run.

The sample is 300 pairs, the same size as the pilot's ClimateCheck half, matched to it
on both distributions so the two result sets can be overlaid directly:

* **Labels**: target 100/100/100 across supported/contradicted/not_mentioned —
  identical to the pilot. On a shortfall: take everything available, warn explicitly,
  never pad, never duplicate, never fail.
* **Length**: within each class, decile-histogram matched on ``evidence_chars``
  against the pilot-300's ClimateCheck per-class deciles — the same technique
  ``sample.py`` uses for TRIVIA+ length controls. Equal n per class on both sides
  means the target is 10 items per decile per class. On a per-bin shortfall the
  deficit is reported, never padded and never borrowed from an adjacent bin.
* **Claim diversity**: within each class, one pair per claim before any claim
  contributes a second — the pilot's rule. Where length matching and claim diversity
  conflict, the decile match wins and the diversity cost is reported: length
  comparability is what the contamination comparison rests on.

Items are emitted to ``items/items_contamination_cc2025.jsonl`` in their own
``climatecheck:train2025:`` namespace — never merged into ``items.jsonl`` or
``items_pilot.jsonl`` — with IDs, labels, strata and char counts only (``hydrate.py``
re-attaches text at call time).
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

from src.artifacts import (
    read_items,
    sidecar_path,
    write_items,
    write_sha256,
    write_text_retry,
)
from src.loaders.climatecheck import load_climatecheck
from src.loaders.climatecheck_train2025 import (
    EXPECTED_2025_LABEL_COUNTS,
    TRAIN2025_ID_PREFIX,
    load_climatecheck_train2025,
)
from src.sample_pilot import _assert_nothing_fabricated, _write_preview
from src.schema import GOLD_3CLASS, Item, strip_text, validate_item

logger = logging.getLogger(__name__)

__all__ = [
    "SEED",
    "TARGET_PER_CLASS",
    "ContaminationSampleError",
    "build_contamination_sample",
    "check_disjoint_from_test",
    "load_pilot_reference",
]

#: Frozen seed for everything. Not 42.
SEED: Final[int] = 20260731

#: 300 = exactly 100 per class — the same shape as the pilot's ClimateCheck half.
TARGET_PER_CLASS: Final[int] = 100

_N_DECILES: Final[int] = 10

ITEMS_PATH: Final[Path] = Path("items/items_contamination_cc2025.jsonl")
PILOT_PATH: Final[Path] = Path("items/items_pilot.jsonl")
PREVIEW_PATH: Final[Path] = Path("data/preview/contamination_cc2025.csv")
FIGURES_DIR: Final[Path] = Path("results/contamination/figures_contamination_cc2025")


class ContaminationSampleError(RuntimeError):
    """A precondition of the contamination comparison does not hold. Stop, report."""


# ---------------------------------------------------------------------------------
# the pilot reference — the distribution being matched
# ---------------------------------------------------------------------------------
def load_pilot_reference(path: Path | str = PILOT_PATH) -> list[dict[str, Any]]:
    """The pilot's ClimateCheck half: 300 items, 100 per class, from the frozen file."""
    pilot = [i for i in read_items(Path(path)) if i["benchmark"] == "climatecheck"]
    counts = Counter(i["gold_3class"] for i in pilot)
    if len(pilot) != 3 * TARGET_PER_CLASS or any(
        counts.get(label, 0) != TARGET_PER_CLASS for label in GOLD_3CLASS
    ):
        raise ContaminationSampleError(
            f"pilot ClimateCheck half is not the expected 300 items at 100 per class "
            f"(got {len(pilot)} items, {dict(counts)}) — refusing to match against it"
        )
    return pilot


# ---------------------------------------------------------------------------------
# decile-histogram matching (the technique sample.py uses for TRIVIA+ controls)
# ---------------------------------------------------------------------------------
def _decile_edges(values: Sequence[int]) -> np.ndarray:
    lengths = np.asarray(values, dtype=float)
    edges = np.quantile(lengths, np.linspace(0, 1, _N_DECILES + 1))
    # Interior decile edges; outer bins are open so nothing falls outside.
    edges[0], edges[-1] = -np.inf, np.inf
    return np.unique(edges)


def _bin_of(edges: np.ndarray, n_chars: int) -> int:
    return int(np.searchsorted(edges, n_chars, side="right") - 1)


def _draw_decile_matched(
    pool: list[Item],
    pilot_chars: Sequence[int],
    rng: random.Random,
) -> tuple[list[Item], dict[str, Any]]:
    """Match the pilot class's ``evidence_chars`` decile histogram, preferring
    distinct claims.

    Selection is a round-robin over bins: each pass fills one slot per still-open bin,
    and within a bin the candidate whose claim has been used least in this class wins
    (ties broken by a seeded shuffle). That satisfies the decile histogram exactly
    where the pool allows, while spreading claim reuse as thinly as the bins permit.
    On a per-bin shortfall the deficit is recorded — never padded, never borrowed
    from an adjacent bin.

    The greedy is not optimal on diversity: a max-bipartite-matching assignment
    over the same bins was measured at 97 distinct `contradicted` claims
    against the greedy's 87 (the other classes are optimal at 100). Swapping the
    algorithm is a sampling-procedure change, not a tidy-up, and would regenerate a
    different item file.
    """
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
        # Sort before shuffling so the draw depends only on the seed, never on
        # input order.
        members = sorted(by_bin.get(b, []), key=lambda i: i["item_id"])
        rng.shuffle(members)
        remaining[b] = members
    pool_pairs_per_bin = {b: len(remaining[b]) for b in sorted(wanted)}
    pool_claims_per_bin = {
        b: len({i["cluster_id"] for i in remaining[b]}) for b in sorted(wanted)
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
                       key=lambda j: used[candidates[j]["cluster_id"]])
            item = candidates.pop(pick)
            chosen_by_bin[b].append(item)
            used[item["cluster_id"]] += 1
            progress = True
        if not progress:
            break

    drawn = [item for b in sorted(chosen_by_bin) for item in chosen_by_bin[b]]
    achieved = {b: len(chosen_by_bin[b]) for b in sorted(wanted)}
    shortfalls = {
        b: {"wanted": wanted[b], "achieved": achieved[b],
            "pool_pairs": pool_pairs_per_bin[b]}
        for b in sorted(wanted) if achieved[b] < wanted[b]
    }
    diagnostics: dict[str, Any] = {
        # Floats, exactly as used for binning (sample.py's convention). Truncating to
        # int would make the committed report unable to reproduce its own histograms:
        # an item whose evidence_chars equals a truncated edge flips bins.
        "interior_edges": [float(e) for e in edges[1:-1]],
        "n_bins": len(edges) - 1,
        "wanted_per_bin": {b: wanted[b] for b in sorted(wanted)},
        "achieved_per_bin": achieved,
        "pool_pairs_per_bin": pool_pairs_per_bin,
        "pool_claims_per_bin": pool_claims_per_bin,
        "shortfalls": shortfalls,
        "unbinnable_pool_items": unbinnable,
        "reuse_histogram": dict(Counter(
            n for n in used.values() if n > 1
        )),
        "distinct_claims_used": len(used),
    }
    return drawn, diagnostics


# ---------------------------------------------------------------------------------
# cross-split integrity
# ---------------------------------------------------------------------------------
def _pair_of(item: dict[str, Any]) -> tuple[int, int]:
    """``climatecheck:<split>:claimNNNN:absNNNNNNN`` -> ``(claim_id, abstract_id)``."""
    parts = item["item_id"].split(":")
    return int(parts[2].removeprefix("claim")), int(parts[3].removeprefix("abs"))


def check_disjoint_from_test(
    train_items: list[Item], test_items: list[Item]
) -> dict[str, int]:
    """Assert the 2025-train portion shares nothing with the test split.

    Claim-text or pair overlap would confound the contamination comparison — the same
    material would sit on both sides of it. Bare
    ``claim_id`` overlap would not confound the comparison, but it is what keeps the
    two splits' text-keyed ``cluster_id``s in disjoint namespaces, so it is asserted
    here too — in-band, not only in the test suite. Raises rather than filters: an
    overlap means the dataset changed, and that is a finding to report, not to
    smooth over.
    """
    for name, items in (("train2025", train_items), ("test", test_items)):
        if any(i["candidate"] is None for i in items):
            raise ContaminationSampleError(
                f"{name} items lack claim text — load with with_text=True to check "
                f"disjointness"
            )

    train_texts = {i["candidate"] for i in train_items}
    test_texts = {i["candidate"] for i in test_items}
    text_overlap = train_texts & test_texts

    train_pairs = {_pair_of(i) for i in train_items}
    test_pairs = {_pair_of(i) for i in test_items}
    pair_overlap = train_pairs & test_pairs

    id_overlap = {p[0] for p in train_pairs} & {p[0] for p in test_pairs}

    if text_overlap or pair_overlap:
        examples = [t[:80] for t in sorted(text_overlap)[:3]]
        raise ContaminationSampleError(
            f"cross-split overlap between 2025-train and test: "
            f"{len(text_overlap)} shared claim text(s), {len(pair_overlap)} shared "
            f"(claim_id, abstract_id) pair(s). STOP — this confounds the contamination "
            f"comparison. First shared texts: {examples}"
        )
    if id_overlap:
        raise ContaminationSampleError(
            f"{len(id_overlap)} bare claim_id(s) shared between 2025-train and test "
            f"(e.g. {sorted(id_overlap)[:5]}). This does not confound the comparison "
            f"itself, but it breaks the guarantee that train2025 cluster_ids live in "
            f"a namespace disjoint from test's. STOP and report — the cluster_id "
            f"scheme would need a split-specific prefix before anything is emitted."
        )
    return {
        "claim_text_overlap": 0,
        "pair_overlap": 0,
        "bare_claim_id_overlap": 0,
    }


# ---------------------------------------------------------------------------------
# the build
# ---------------------------------------------------------------------------------
def _length_summary(values: Iterable[int]) -> dict[str, float]:
    a = np.asarray(list(values), dtype=float)
    return {
        "min": float(a.min()),
        "median": float(np.median(a)),
        "mean": float(a.mean()),
        "p95": float(np.quantile(a, 0.95)),
        "max": float(a.max()),
    }


def build_contamination_sample(
    *,
    seed: int = SEED,
    pilot_path: Path | str = PILOT_PATH,
) -> tuple[list[Item], dict[str, Any]]:
    """Draw the 300-pair exposure-probe sample, matched to the pilot's cc half."""
    print("=" * 74)
    print(f"CONTAMINATION PROBE — ClimateCheck train-2025, seed={seed}, "
          f"{TARGET_PER_CLASS} per class")
    print("=" * 74)
    print("⛔ This loads the TRAIN split — the one thing the repo otherwise never does.")
    print("   Authorized to MEASURE contamination. These")
    print("   items live in their own climatecheck:train2025: namespace and are never")
    print("   merged into items.jsonl or items_pilot.jsonl.")
    print("BALANCED BY CONSTRUCTION, NOT REPRESENTATIVE — same caveat as the pilot.")

    pilot_cc = load_pilot_reference(pilot_path)
    print(f"\n  pilot reference: {len(pilot_cc)} ClimateCheck items, "
          f"{dict(Counter(i['gold_3class'] for i in pilot_cc))}")

    train_items = load_climatecheck_train2025(with_text=True)

    raw_values = sorted({i["gold_label_source"].split("value=")[1]
                         for i in train_items})
    versions = sorted({i["strata"]["data_version"] for i in train_items})
    print(f"\n  actual `annotation` literals in the 2025 portion : {raw_values}")
    print(f"  actual `data_version` values on emitted items    : {versions}")
    print(f"  (pre-filter uniques for the FULL train split are logged by the loader "
          f"above)")

    n_clusters = len({i["cluster_id"] for i in train_items})
    print(f"\n  2025-train pool: {len(train_items)} pairs over {n_clusters} distinct "
          f"claims (checkpoint 1,144 / 259: PASSED in the loader)")

    # Claim ids carrying several claim texts, on train — report what the variant scheme found, either way.
    ids_with_variants = Counter(
        i["cluster_id"].rsplit(".", 1)[0] for i in {i["cluster_id"]: i
                                                    for i in train_items}.values()
    )
    collided = {k: v for k, v in ids_with_variants.items() if v > 1}
    print(f"  on train: {len(collided)} claim_id(s) carry more than one claim "
          f"text (test has 4; train's worst carries 3 texts, test's worst 2).")
    print(f"    cluster_id is keyed on claim TEXT via the same variant scheme as test: "
          f"{dict(sorted(collided.items()))}")

    print("\n  per-label pool (pairs AND distinct claims — the binding constraint):")
    for label in GOLD_3CLASS:
        sub = [i for i in train_items if i["gold_3class"] == label]
        n_claims = len({i["cluster_id"] for i in sub})
        note = "" if n_claims >= TARGET_PER_CLASS else \
            f"   -> {TARGET_PER_CLASS - n_claims} claims must contribute a 2nd pair"
        print(f"     {label:15s} pairs={len(sub):5d}  distinct claims={n_claims:4d}"
              f"{note}")

    # Cross-split integrity before sampling: any overlap voids the whole comparison.
    print("\n  cross-split integrity vs the test split (loads test via the existing "
          "loader):")
    test_items = load_climatecheck(with_text=True)
    disjoint = check_disjoint_from_test(train_items, test_items)
    print(f"     claim-text overlap          : {disjoint['claim_text_overlap']}  ✓")
    print(f"     (claim_id, abstract_id) overlap: {disjoint['pair_overlap']}  ✓")
    print(f"     bare claim_id overlap       : {disjoint['bare_claim_id_overlap']}"
          f"  (id spaces are disjoint, so train2025 cluster_ids cannot collide "
          f"with test ones)")

    # The draw: per class, decile-matched to the pilot, preferring distinct claims.
    print(f"\n  length match: per class, `evidence_chars` decile histogram of the "
          f"pilot's own {TARGET_PER_CLASS} items of that class.")
    print(f"  Equal n per class on both sides -> the target is "
          f"{TARGET_PER_CLASS // _N_DECILES} items per decile per class (ties in the "
          f"pilot can shift a bin by one — the pilot's ACTUAL histogram is the target).")

    rng = random.Random(seed)
    drawn: list[Item] = []
    per_class: dict[str, dict[str, Any]] = {}
    for label in GOLD_3CLASS:
        pool = [i for i in train_items if i["gold_3class"] == label]
        pilot_chars = [i["evidence_chars"] for i in pilot_cc
                       if i["gold_3class"] == label]
        picked, diag = _draw_decile_matched(pool, pilot_chars, rng)
        per_class[label] = diag

        print(f"\n  --- {label}: drew {len(picked)} of {TARGET_PER_CLASS} ---")
        print(f"     interior decile edges (pilot): "
              f"{[round(e, 1) for e in diag['interior_edges']]}")
        print(f"     {'bin':>4} {'pilot':>6} {'drawn':>6} {'pool pairs':>11} "
              f"{'pool claims':>12}")
        for b in sorted(diag["wanted_per_bin"]):
            w = diag["wanted_per_bin"][b]
            a = diag["achieved_per_bin"][b]
            flag = "   *** SHORTFALL ***" if a < w else ""
            print(f"     {b:>4} {w:>6} {a:>6} {diag['pool_pairs_per_bin'][b]:>11} "
                  f"{diag['pool_claims_per_bin'][b]:>12}{flag}")
        if len(picked) < TARGET_PER_CLASS:
            message = (
                f"SHORTFALL: climatecheck-train2025 / {label} — took all "
                f"{len(picked)} available under the decile constraint against a "
                f"target of {TARGET_PER_CLASS}. Not padded, not duplicated, not "
                f"borrowed from adjacent bins: the decile match wins."
            )
            logger.warning(message)
            print(f"     !! {message}")
        reuse = diag["reuse_histogram"]
        print(f"     distinct claims used: {diag['distinct_claims_used']}"
              f"   claims contributing >1 pair: {sum(reuse.values()) if reuse else 0}"
              f"   {('reuse histogram ' + str(reuse)) if reuse else '(no reuse)'}")
        drawn.extend(picked)

    drawn.sort(key=lambda i: i["item_id"])

    ids = [i["item_id"] for i in drawn]
    assert len(set(ids)) == len(ids), "duplicate (claim_id, abstract_id) in the output"
    assert all(i["item_id"].startswith(TRAIN2025_ID_PREFIX) for i in drawn)
    _assert_nothing_fabricated(drawn, train_items)

    # ----- summary ----------------------------------------------------------------
    claims_used = {i["cluster_id"] for i in drawn}
    claims_per_label = {
        label: len({i["cluster_id"] for i in drawn if i["gold_3class"] == label})
        for label in GOLD_3CLASS
    }
    overall_reuse = Counter(
        n for n in Counter(i["cluster_id"] for i in drawn).values() if n > 1
    )

    length_stats = {}
    for field in ("evidence_chars", "candidate_chars"):
        length_stats[field] = {
            "pilot_cc300": _length_summary(i[field] for i in pilot_cc),
            "contamination": _length_summary(i[field] for i in drawn),
        }

    print("\n" + "=" * 74)
    print(f"CONTAMINATION SAMPLE: {len(drawn)} items")
    print("=" * 74)
    print(f"  per label      : {dict(Counter(i['gold_3class'] for i in drawn))}")
    print(f"  distinct claims: {len(claims_used)} / {n_clusters}"
          f"  ({len(claims_used) / n_clusters:.1%} of the 2025-train pool)")
    for label in GOLD_3CLASS:
        print(f"     {label:15s} distinct claims={claims_per_label[label]:4d}")
    print(f"  claims contributing >1 pair overall: {sum(overall_reuse.values())}"
          f"   histogram {dict(overall_reuse) or '(none)'}")
    print(f"     (counts appearances across labels too — a claim legitimately carries"
          f" differently-labelled abstracts; within-class reuse is per class above)")
    for field in ("evidence_chars", "candidate_chars"):
        print(f"  {field} summary (pilot vs contamination):")
        for side in ("pilot_cc300", "contamination"):
            s = length_stats[field][side]
            print(f"     {side:14s} min={s['min']:7.0f} median={s['median']:7.0f} "
                  f"mean={s['mean']:7.0f} p95={s['p95']:7.0f} max={s['max']:7.0f}")

    stats: dict[str, Any] = {
        "seed": seed,
        "target_per_class": TARGET_PER_CLASS,
        "n_total": len(drawn),
        "per_label": dict(Counter(i["gold_3class"] for i in drawn)),
        "pool_pairs": len(train_items),
        "pool_claims": n_clusters,
        "pool_per_label": {
            label: {
                "pairs": sum(1 for i in train_items if i["gold_3class"] == label),
                "claims": len({i["cluster_id"] for i in train_items
                               if i["gold_3class"] == label}),
            }
            for label in GOLD_3CLASS
        },
        "expected_2025_label_counts": dict(EXPECTED_2025_LABEL_COUNTS),
        "distinct_claims_used": len(claims_used),
        "distinct_claims_per_label": claims_per_label,
        "overall_reuse_histogram": dict(overall_reuse),
        "per_class_matching": per_class,
        "cross_split_disjointness": disjoint,
        "d02_on_train_collided_ids": {k: v for k, v in sorted(collided.items())},
        "length_stats": length_stats,
    }
    return drawn, stats


# ---------------------------------------------------------------------------------
# figures — counts and char lengths only, no source text, committable
# ---------------------------------------------------------------------------------
#: Reference dataviz palette (light mode): slot-1 blue = pilot, slot-2 orange = probe.
_VIZ: Final[dict[str, str]] = {
    "surface": "#fcfcfb", "ink": "#0b0b0b", "secondary": "#52514e",
    "muted": "#898781", "grid": "#e1e0d9", "baseline": "#c3c2b7",
    "pilot": "#2a78d6", "probe": "#eb6834",
}
_PILOT_NAME: Final[str] = "pilot test-split 300"
_PROBE_NAME: Final[str] = "contamination train2025 sample"


def _style_axes(ax: Any) -> None:
    ax.set_facecolor(_VIZ["surface"])
    for spine in ("top", "right"):
        ax.spines[spine].set_visible(False)
    for spine in ("left", "bottom"):
        ax.spines[spine].set_color(_VIZ["baseline"])
    ax.tick_params(colors=_VIZ["muted"], labelsize=9)
    ax.yaxis.grid(True, color=_VIZ["grid"], linewidth=0.8)
    ax.xaxis.grid(False)
    ax.set_axisbelow(True)


def write_figures(
    pilot_cc: list[dict[str, Any]],
    drawn: list[Item],
    out_dir: Path = FIGURES_DIR,
) -> list[Path]:
    """Write the comparison PNGs. They carry only counts and character lengths."""
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    plt.rcParams.update({
        "font.family": ["Segoe UI", "DejaVu Sans", "sans-serif"],
        "text.color": _VIZ["ink"],
        "axes.labelcolor": _VIZ["secondary"],
        "figure.facecolor": _VIZ["surface"],
        "savefig.facecolor": _VIZ["surface"],
    })
    out_dir.mkdir(parents=True, exist_ok=True)
    written: list[Path] = []

    # --- label distribution: grouped bars, raw counts, both balanced -------------
    fig, ax = plt.subplots(figsize=(7.2, 4.2), dpi=200)
    _style_axes(ax)
    x = np.arange(len(GOLD_3CLASS))
    pilot_counts = Counter(i["gold_3class"] for i in pilot_cc)
    probe_counts = Counter(i["gold_3class"] for i in drawn)
    for offset, counts, color, name in (
        (-0.18, pilot_counts, _VIZ["pilot"], _PILOT_NAME),
        (+0.18, probe_counts, _VIZ["probe"], _PROBE_NAME),
    ):
        heights = [counts.get(label, 0) for label in GOLD_3CLASS]
        bars = ax.bar(x + offset, heights, width=0.32, color=color, label=name)
        for bar, h in zip(bars, heights):
            ax.annotate(str(h), (bar.get_x() + bar.get_width() / 2, h),
                        textcoords="offset points", xytext=(0, 3),
                        ha="center", fontsize=9, color=_VIZ["ink"])
    ax.set_xticks(x, GOLD_3CLASS)
    ax.set_ylabel("claim–abstract pairs")
    ax.set_title("Gold label distribution — pilot vs contamination probe",
                 fontsize=12, color=_VIZ["ink"], pad=14)
    ax.text(0, 1.02, "both n≈300, balanced by construction (target 100 per class) — "
                     "not representative of natural prevalence",
            transform=ax.transAxes, fontsize=8.5, color=_VIZ["secondary"])
    ax.legend(frameon=False, fontsize=9, labelcolor=_VIZ["secondary"])
    fig.tight_layout()
    target = out_dir / "label_distribution.png"
    fig.savefig(target, bbox_inches="tight")
    plt.close(fig)
    written.append(target)

    # --- length distributions: overlaid ECDFs -------------------------------------
    for field, xlabel, log_x in (
        ("evidence_chars", "abstract length (characters)", True),
        ("candidate_chars", "claim length (characters)", False),
    ):
        fig, ax = plt.subplots(figsize=(7.2, 4.2), dpi=200)
        _style_axes(ax)
        for items, color, name in (
            (pilot_cc, _VIZ["pilot"], _PILOT_NAME),
            (drawn, _VIZ["probe"], _PROBE_NAME),
        ):
            values = np.sort(np.asarray([i[field] for i in items], dtype=float))
            ecdf = np.arange(1, len(values) + 1) / len(values)
            ax.step(values, ecdf, where="post", color=color, linewidth=2,
                    label=f"{name} (n={len(values)})")
        if log_x:
            ax.set_xscale("log")
        ax.set_ylim(0, 1.02)
        ax.set_xlabel(xlabel)
        ax.set_ylabel("cumulative share of items")
        ax.set_title(f"{field} — ECDF, pilot vs contamination probe",
                     fontsize=12, color=_VIZ["ink"], pad=14)
        ax.text(0, 1.02, "matched per class on the pilot's evidence_chars deciles "
                         "(seed 20260731)",
                transform=ax.transAxes, fontsize=8.5, color=_VIZ["secondary"])
        ax.legend(frameon=False, fontsize=9, loc="lower right",
                  labelcolor=_VIZ["secondary"])
        fig.tight_layout()
        target = out_dir / f"{field}_ecdf.png"
        fig.savefig(target, bbox_inches="tight")
        plt.close(fig)
        written.append(target)

    for path in written:
        logger.info("wrote figure %s", path)
    return written


# ---------------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------------
def _main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--seed", type=int, default=SEED)
    parser.add_argument("--items-path", default=str(ITEMS_PATH))
    parser.add_argument("--pilot-path", default=str(PILOT_PATH))
    parser.add_argument("--preview-path", default=str(PREVIEW_PATH))
    parser.add_argument("--figures-dir", default=str(FIGURES_DIR))
    parser.add_argument("--force", action="store_true",
                        help="overwrite an existing item file")
    parser.add_argument("--dry-run", action="store_true",
                        help="report only; write nothing")
    args = parser.parse_args(argv)

    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(name)s: %(message)s")
    for noisy in ("httpx", "huggingface_hub", "urllib3", "filelock"):
        logging.getLogger(noisy).setLevel(logging.WARNING)

    # Refuse before anything is loaded, so the guard needs no network to fire.
    items_path = Path(args.items_path)
    if items_path.exists() and not args.force and not args.dry_run:
        print(f"\nREFUSING TO OVERWRITE {items_path}.")
        print("The contamination item file is written once and hashed; regenerating it")
        print("would invalidate any cached responses keyed on its items. Pass --force")
        print("only if you have decided that is what you want.")
        return 1

    drawn, stats = build_contamination_sample(seed=args.seed,
                                              pilot_path=args.pilot_path)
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

    _write_preview(Path(args.preview_path), drawn)

    pilot_cc = load_pilot_reference(args.pilot_path)
    figures_dir = Path(args.figures_dir)
    figures = write_figures(pilot_cc, drawn, figures_dir)

    report_path = figures_dir / "sampling_report.json"
    write_text_retry(report_path, json.dumps(stats, indent=2, sort_keys=True) + "\n")

    print(f"\n  wrote {items_path}  ({len(stripped)} items, source text stripped)")
    print(f"  wrote {sidecar_path(items_path)}")
    print(f"  items_contamination_cc2025.sha256 = {digest}")
    print(f"  wrote {args.preview_path}  (gitignored, WITH text)")
    for figure in figures:
        print(f"  wrote {figure}  (counts and lengths only — committable)")
    print(f"  wrote {report_path}  (counts only — committable)")
    print("\n  ⚠️ Do NOT start a run over this file yet: the run itself is a separate,")
    print("     later decision (it needs the Claude API key and a go-ahead).")
    return 0


if __name__ == "__main__":
    raise SystemExit(_main())
