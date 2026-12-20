"""Matched evaluation arms — the scientific arm and the general arm.

**Design: the matched-arms design.** It is
authoritative for every count in this module; this file is its executable form. Where the
two disagree, the design wins and the disagreement is a bug here.

The problem this solves. The project's headline comparison has been "TRIVIA+ against
ClimateCheck", read as a **domain** effect. That reading only holds if the two sides are
otherwise alike, and they are not: the evidence-silent class is 46.7% of ClimateCheck
against 4.2% of TRIVIA+, and the long-evidence tail is 49 items against 1,156. Either
difference alone could produce a domain-shaped result for reasons that have nothing to do
with domain. This module rebuilds the two benchmarks into two **arms** matched on both.

    scientific arm = ClimateCheck test (NEI trimmed) + all of TRIVIA+'s CovidQA slice
    general arm    = TRIVIA+ minus CovidQA, long bands capped to the scientific arm's

The four operations, in the order they are applied:

1. **Trim ClimateCheck's silent class from 889 to 80** — Option A. Every ``Supports``
   and every ``Refutes`` pair is kept, so the 749:266 ratio is untouched; only NEI is
   cut. 80 rather than the 46 that would land the share exactly on TRIVIA+'s, because at
   the pilot's ~82% silent-class recall 80 items narrow the 95% interval from about +/-11
   points to about +/-8. The cost is a silent share of 6.5% against 3.6%.
2. **Match the three long bands, leave the three short bands whole.** The long bands are
   capped band-by-band to whatever the scientific arm can supply. The short bands are
   deliberately left unmatched — matching them would cost far more
   data than the long-tail match does.
3. **Move CovidQA into the scientific arm.** All 153 of its sentences. This is the only
   top-up; the ClimateCheck 2025 train pool is **not** used here.
   Without it the scientific long tail is 22 items; with it, 172.
4. **Drop ``supplementary`` everywhere** — 29 sentences corpus-wide.

Three things about the implementation are load-bearing rather than stylistic:

* **The long-band caps are derived from the scientific arm, never hard-coded.** The
  scientific arm is built first; its long-band counts (29 / 31 / 112) then become the
  general arm's targets. A hard-coded 29/31/112 would keep matching after the data
  stopped supporting it — the match would silently become a fiction. The derived caps
  are checked against the design's numbers and the run fails if they differ.
* **Nothing is padded, duplicated, or borrowed across bands.** A short band is
  reported short. The one authorized exception in this project (the neighbour-bin
  top-up of ``sample_contamination_draw2``) applies to a different file and is not
  generalised here.
* **The arm is stamped, not inferred.** ``strata.arm`` is written onto every item even
  though the design notes the arm is derivable as
  ``(benchmark == "climatecheck") or (strata.src == "covid")``. A derivable fact that
  four call sites each re-derive is a fact four call sites can get wrong. The stamp is
  applied **after** the nothing-fabricated check, which demands byte-equality with the
  loaded row — the same ordering ``sample_contamination_draw2`` uses for its top-up stamp.

**This samples the ClimateCheck test split**, which the project otherwise treats
as a census — one of the few unambiguous strengths of the run. 809 of 889 NEI pairs are
discarded. That is a deliberate, approved trade and it
needs to be stated wherever these arms are reported.

**Two arm files are written, and no combined file, on purpose.** ``report.py`` groups
every table by ``benchmark``, and ``join_predictions`` raises when a predictions file
references an item id absent from the item file. So a single combined file could be run
but could not be reported per arm, and each arm's tables come from running and reporting
that arm's file on its own. See the note in
``build_matched_arms``.

This module makes no API call and starts no run.
"""

from __future__ import annotations

import argparse
import json
import logging
import random
from collections import Counter
from pathlib import Path
from typing import Any, Final, Mapping, Sequence

from src.artifacts import (
    configure_console,
    sidecar_path,
    write_items,
    write_sha256,
    write_text_retry,
)
from src.loaders.climatecheck import load_climatecheck
from src.loaders.triviaplus import DEFAULT_PARQUET, load_triviaplus
from src.sample_pilot import _assert_nothing_fabricated, _write_preview
from src.schema import GOLD_3CLASS, Item, strip_text, validate_item
from src.score import LENGTH_BANDS as SCORE_LENGTH_BANDS

logger = logging.getLogger(__name__)

__all__ = [
    "ARM_BANDS",
    "ARM_BAND_NAMES",
    "ARM_GENERAL",
    "ARM_SCIENTIFIC",
    "GENERAL_ITEMS_PATH",
    "LONG_BANDS",
    "MatchedArmsError",
    "NEI_KEEP",
    "SCIENTIFIC_ITEMS_PATH",
    "SEED",
    "SHORT_BANDS",
    "arm_band",
    "arm_source",
    "build_general_arm",
    "build_matched_arms",
    "build_scientific_arm",
    "is_frozen_config",
    "largest_remainder",
    "render_report",
]


class MatchedArmsError(RuntimeError):
    """The live data does not match what the design document asserts about it.

    Raised rather than worked around. A silent mismatch here produces two arms that are
    not actually matched, with no error anywhere — which is precisely the failure this
    whole construction exists to prevent.
    """


# ---------------------------------------------------------------------------------
# constants
# ---------------------------------------------------------------------------------
#: The project seed. Not 42, and the same everywhere.
SEED: Final[int] = 20260731

#: Option A: keep 80 of ClimateCheck's 889 NEI pairs. See the module docstring.
NEI_KEEP: Final[int] = 80

ARM_SCIENTIFIC: Final[str] = "scientific"
ARM_GENERAL: Final[str] = "general"

#: Six fixed cut points on ``evidence_chars``, half-open ``[lo, hi)`` and low-inclusive.
#:
#: These **refine** ``score.LENGTH_BANDS`` rather than competing with it: the only
#: difference is that ``score``'s single ``5K-20K`` band is split at 12K, because the
#: long tail is where the two benchmarks diverge most and one band there would hide the
#: divergence. Every other boundary is identical, and ``_assert_bands_refine_score_bands``
#: proves the nesting at import time — so a future edit to either scheme fails loudly
#: instead of quietly making matched-arms tables incomparable with T10's.
ARM_BANDS: Final[tuple[tuple[str, int, int | None], ...]] = (
    ("<1K", 0, 1_000),
    ("1K-2.5K", 1_000, 2_500),
    ("2.5K-5K", 2_500, 5_000),
    ("5K-12K", 5_000, 12_000),
    ("12K-20K", 12_000, 20_000),
    (">=20K", 20_000, None),
)
ARM_BAND_NAMES: Final[tuple[str, ...]] = tuple(name for name, _, _ in ARM_BANDS)

#: The three bands matched band-by-band on item count, and the three left whole.
SHORT_BANDS: Final[tuple[str, ...]] = ("<1K", "1K-2.5K", "2.5K-5K")
LONG_BANDS: Final[tuple[str, ...]] = ("5K-12K", "12K-20K", ">=20K")

#: The sampler writes an intermediate, not the canonical arm file.
#: It draws the arms as the design specifies, which includes TRIVIA+'s exact-copy rows (up to
#: three LLMs answered each document+question). Those are removed by the second stage,
#: `python -m src.dedup_arms`, which writes items/items_arm_{scientific,general}.jsonl.
#: Pointing this module back at the canonical names would regenerate the duplicated arms
#: under the de-duplicated names - no error, and every downstream count silently wrong.
#: These two files are gitignored: they are regenerable and are not a deliverable.
SCIENTIFIC_ITEMS_PATH: Final[Path] = Path("items/items_arm_scientific_raw.jsonl")
GENERAL_ITEMS_PATH: Final[Path] = Path("items/items_arm_general_raw.jsonl")
PREVIEW_DIR: Final[Path] = Path("data/preview")
REPORT_PATH: Final[Path] = Path("results/matched_arms_sampling_report.md")
REPORT_JSON_PATH: Final[Path] = Path("results/matched_arms_sampling_report.json")

# --- expected inputs, from the design's "Verified inputs" -----------------------------------------
# Hard-coded and asserted, exactly as the loaders hard-code their census counts. If the
# live data drifts, this fails loudly rather than drawing a different pair of arms and
# calling them matched.

#: ClimateCheck test, band -> (Supports, Refutes, NEI).
EXPECTED_CC_BAND_CLASS: Final[dict[str, tuple[int, int, int]]] = {
    "<1K": (104, 36, 138),
    "1K-2.5K": (552, 210, 628),
    "2.5K-5K": (77, 17, 93),
    "5K-12K": (10, 3, 16),
    "12K-20K": (1, 0, 7),
    ">=20K": (5, 0, 7),
}
#: TRIVIA+ CovidQA at the sentence unit, ``supplementary`` dropped.
EXPECTED_COVID_BAND_CLASS: Final[dict[str, tuple[int, int, int]]] = {
    "<1K": (0, 0, 0),
    "1K-2.5K": (0, 0, 0),
    "2.5K-5K": (2, 1, 0),
    "5K-12K": (14, 1, 0),
    "12K-20K": (26, 3, 0),
    ">=20K": (90, 15, 1),
}
#: TRIVIA+ minus CovidQA at the sentence unit, ``supplementary`` dropped.
EXPECTED_GENERAL_BAND_CLASS: Final[dict[str, tuple[int, int, int]]] = {
    "<1K": (557, 332, 34),
    "1K-2.5K": (455, 374, 18),
    "2.5K-5K": (495, 85, 28),
    "5K-12K": (228, 57, 24),
    "12K-20K": (156, 43, 19),
    ">=20K": (339, 105, 27),
}

#: 166 of the 176 ClimateCheck claims carry at least one Supports/Refutes pair and so
#: survive the trim automatically. The other 10 survive only if the 80-pair NEI draw
#: reaches them — which is what the novelty preference in ``_draw_round_robin`` is for.
EXPECTED_CC_CLUSTERS: Final[int] = 176
EXPECTED_CC_CLUSTERS_WITH_SR: Final[int] = 166
EXPECTED_CC_NEI_ONLY_CLUSTERS: Final[int] = 10

#: The NEI apportionment of 80 across the six bands, by largest remainder.
EXPECTED_NEI_KEPT_PER_BAND: Final[dict[str, int]] = {
    "<1K": 12, "1K-2.5K": 57, "2.5K-5K": 8, "5K-12K": 1, "12K-20K": 1, ">=20K": 1,
}

# --- expected outputs, from the design's "exact draw" tables -----------------------
#: band -> (supported, contradicted, not_mentioned)
EXPECTED_SCIENTIFIC_BAND_CLASS: Final[dict[str, tuple[int, int, int]]] = {
    "<1K": (104, 36, 12),
    "1K-2.5K": (552, 210, 57),
    "2.5K-5K": (79, 18, 8),
    "5K-12K": (24, 4, 1),
    "12K-20K": (27, 3, 1),
    ">=20K": (95, 15, 2),
}
EXPECTED_GENERAL_ARM_BAND_CLASS: Final[dict[str, tuple[int, int, int]]] = {
    "<1K": (557, 332, 34),
    "1K-2.5K": (455, 374, 18),
    "2.5K-5K": (495, 85, 28),
    "5K-12K": (22, 5, 2),
    "12K-20K": (22, 6, 3),
    ">=20K": (81, 25, 6),
}
EXPECTED_SCIENTIFIC_TOTAL: Final[int] = 1_248
EXPECTED_GENERAL_TOTAL: Final[int] = 2_550
#: Bootstrap units. The design writes these as "~314" and "~2,397"; they are exact.
#: 314 = ClimateCheck's 176 claim texts + CovidQA's 138 responses.
EXPECTED_SCIENTIFIC_CLUSTERS: Final[int] = 314
EXPECTED_GENERAL_CLUSTERS: Final[int] = 2_397

#: TRIVIA+ census counts, asserted here rather than inherited from the loader.
#: ``load_triviaplus`` guards its own corpus assertion with
#: ``if splits is None and not exclude_covidqa and not drop_supplementary``
#: (``triviaplus.py``), so passing ``drop_supplementary=True`` **silently switches the
#: 3,558-sentence integrity check off**. Both numbers are therefore checked here, from
#: two loads, which is the design's preflight assertion 2.
EXPECTED_TP_SENTENCES: Final[int] = 3_558
EXPECTED_TP_SENTENCES_NO_SUPPLEMENTARY: Final[int] = 3_529
EXPECTED_TP_SUPPLEMENTARY: Final[int] = 29
#: Dropping ``supplementary`` removes one whole CovidQA response — ``resp2818``, whose
#: only sentence carries that label. Verified, not assumed.
EXPECTED_COVID_RESPONSES: Final[int] = 138
EXPECTED_COVID_ITEMS: Final[int] = 153
#: The matched long-band counts, derived from the scientific arm and applied to the
#: general one. Checked, never used as the source of truth.
EXPECTED_LONG_BAND_CAPS: Final[dict[str, int]] = {
    "5K-12K": 29, "12K-20K": 31, ">=20K": 112,
}

#: The class order used for display, for apportionment and as the largest-remainder
#: tie-break of last resort. Taken from the schema rather than re-typed, so a change to
#: the label space cannot leave this module apportioning against a stale order.
_GOLD_ORDER: Final[tuple[str, ...]] = GOLD_3CLASS
assert _GOLD_ORDER == ("supported", "contradicted", "not_mentioned"), (
    "the label space changed; every band x class table in this module and in "
    "the design is written in the old order"
)


def _assert_bands_refine_score_bands() -> None:
    """Prove at import time that ``ARM_BANDS`` refines ``score.LENGTH_BANDS``.

    Every arm band must sit wholly inside exactly one score band, and the two schemes
    must cover the same range. This is the same discipline ``score.LENGTH_BAND_TO_T7``
    applies one level up, and it exists so nobody can quietly move a cut point on one
    side and leave matched-arms tables incomparable with T10's.
    """
    for name, lo, hi in ARM_BANDS:
        top = float("inf") if hi is None else float(hi)
        enclosing = [
            s_name for s_name, s_lo, s_hi in SCORE_LENGTH_BANDS
            if s_lo <= lo and top <= (float("inf") if s_hi is None else float(s_hi))
        ]
        if len(enclosing) != 1:
            raise MatchedArmsError(
                f"arm band {name!r} [{lo}, {top}) is not contained in exactly one "
                f"score.LENGTH_BANDS band (found {enclosing}). The two length schemes "
                f"have diverged — matched-arms tables would no longer be comparable "
                f"with T10's."
            )
    edges = {lo for _, lo, _ in ARM_BANDS} | {hi for _, _, hi in ARM_BANDS if hi}
    score_edges = {lo for _, lo, _ in SCORE_LENGTH_BANDS} | {
        hi for _, _, hi in SCORE_LENGTH_BANDS if hi
    }
    if not score_edges <= edges:
        raise MatchedArmsError(
            f"score.LENGTH_BANDS has cut points {sorted(score_edges - edges)} that "
            f"ARM_BANDS does not, so the refinement is not a refinement"
        )


_assert_bands_refine_score_bands()


# ---------------------------------------------------------------------------------
# banding and apportionment
# ---------------------------------------------------------------------------------
def arm_band(evidence_chars: int) -> str:
    """Band an item by the length of its **source document**.

    A pure function of ``evidence_chars`` with no branching on benchmark or source, so
    CovidQA — whose articles run ~23x those of DROP — bands by exactly the same rule as a
    ClimateCheck abstract. Half-open and low-inclusive: 1000 chars is ``1K-2.5K``,
    never ``<1K``.
    """
    if evidence_chars < 0:
        raise ValueError(f"evidence_chars must be non-negative, got {evidence_chars}")
    for name, lo, hi in ARM_BANDS:
        if lo <= evidence_chars and (hi is None or evidence_chars < hi):
            return name
    raise AssertionError(  # pragma: no cover - the bands cover [0, inf)
        f"arm bands do not cover {evidence_chars}"
    )


def largest_remainder(
    total: int, weights: Mapping[str, int], order: Sequence[str]
) -> dict[str, int]:
    """Apportion ``total`` across ``weights`` by the largest-remainder (Hamilton) rule.

    Floor every exact share, then hand the leftover seats to the largest fractional
    parts. This is what produces the design's 12 / 57 / 8 / 1 / 1 / 1 rather than a
    rounding that misses 80 — the two smallest bands both floor to zero and would
    vanish under naive rounding, taking the arm's long-band silent items with them.

    **Ties are broken deterministically and are never left to the RNG**: equal
    remainders go to the larger pool first, and a genuine dead heat falls back to
    ``order``, which is the fixed band order. A tie decided by a shuffled dict would
    make the draw depend on insertion order rather than on the seed. Every tie that is
    actually broken is logged, so a silent coin-flip is visible in the run log.

    Args:
        total: seats to hand out. Must not exceed ``sum(weights.values())``.
        weights: key -> pool size. Keys with weight 0 always receive 0.
        order: the deterministic fallback ordering; must contain every key.

    Returns:
        key -> seats, summing to ``total``.
    """
    if total < 0:
        raise ValueError(f"total must be non-negative, got {total}")
    missing = set(weights) - set(order)
    if missing:
        raise ValueError(f"order is missing keys {sorted(missing)}")
    pool = sum(weights.values())
    if total > pool:
        raise MatchedArmsError(
            f"cannot apportion {total} seats over a pool of only {pool}; "
            f"never pad, never duplicate"
        )
    if pool == 0:
        return {key: 0 for key in weights}

    rank = {key: i for i, key in enumerate(order)}
    # Integer arithmetic, deliberately. The floor is `weights * total // pool` and the
    # remainder is compared as `weights * total - seats * pool`, which is the true
    # remainder scaled by the positive constant `pool` — so the ordering is identical and
    # exact. Sorting on the float remainder lets two mathematically-equal remainders
    # differ by one unit in the last place and be ordered by that noise, ahead of the
    # documented pool-size rule, while the tie warning below still fires and claims a
    # resolution that has not happened. For example, `largest_remainder(2, {"a":1,"b":1,"c":4}, [...])`
    # on floats gave the seat to "a" where the documented rule gives it to "c".
    seats = {key: weights[key] * total // pool for key in weights}
    numerator = {key: weights[key] * total - seats[key] * pool for key in weights}
    leftover = total - sum(seats.values())

    remainders = sorted(
        weights, key=lambda key: (-numerator[key], -weights[key], rank[key])
    )
    winners = remainders[:leftover]
    if leftover and len(remainders) > leftover:
        cut, nxt = remainders[leftover - 1], remainders[leftover]
        if numerator[cut] == numerator[nxt]:
            logger.warning(
                "largest_remainder: exact tie on the last seat between %r (pool %d) "
                "and %r (pool %d), remainder %.6f; broke it by pool size, then by the "
                "given order",
                cut, weights[cut], nxt, weights[nxt], numerator[cut] / pool,
            )
    for key in winners:
        seats[key] += 1

    if sum(seats.values()) != total:
        raise MatchedArmsError("apportionment lost or invented a seat")
    over = [k for k in weights if seats[k] > weights[k]]
    if over:
        raise MatchedArmsError(f"apportioned more seats than {over} hold")
    return seats


# ---------------------------------------------------------------------------------
# the draw
# ---------------------------------------------------------------------------------
def _draw_round_robin(
    pool: Sequence[Item],
    target: int,
    rng: random.Random,
    *,
    used: Counter,
    prefer_clusters: frozenset[str] = frozenset(),
) -> list[Item]:
    """Take ``target`` items, spreading across clusters as widely as possible.

    Round-robin over clusters: every cluster contributes one item before any contributes
    a second. That is what "maximise distinct claims" means operationally, and it
    matters because a ClimateCheck claim carries up to 17 abstracts — uniform row
    sampling would concentrate the draw on a handful of heavily-annotated claims and
    make the effective sample far smaller than the item count suggests.

    ``prefer_clusters`` adds the design's **novelty preference** as the tie-break
    *inside* a round: among clusters tied on how many items they have already given,
    one in ``prefer_clusters`` goes first. It orders choices within a band and never
    changes any band's count. On the ClimateCheck NEI draw this set is the 10 NEI-only
    claims — the ones that carry no ``Supports`` or ``Refutes`` pair and would otherwise
    be dropped from the arm entirely, taking 10 of its 176 bootstrap clusters with them.

    ``used`` is passed in and mutated so it can be **shared across bands**: a claim that
    gave a pair in ``<1K`` is then deprioritised in ``1K-2.5K``. Sharing it is strictly
    better for cluster coverage than a per-band counter and costs nothing.

    On a shortfall the whole pool is returned — never padded, never duplicated.
    """
    # Sort before shuffling so the draw depends only on the seed, never on the order
    # the loader happened to emit rows in.
    candidates = sorted(pool, key=lambda i: i["item_id"])
    rng.shuffle(candidates)

    drawn: list[Item] = []
    while candidates and len(drawn) < target:
        pick = min(
            range(len(candidates)),
            key=lambda j: (
                used[candidates[j]["cluster_id"]],
                0 if candidates[j]["cluster_id"] in prefer_clusters else 1,
            ),
        )
        item = candidates.pop(pick)
        used[item["cluster_id"]] += 1
        drawn.append(item)
    return drawn


def _band_class_matrix(items: Sequence[Item]) -> dict[str, tuple[int, int, int]]:
    """band -> (supported, contradicted, not_mentioned), every band present."""
    counts: dict[str, Counter] = {name: Counter() for name in ARM_BAND_NAMES}
    for item in items:
        counts[arm_band(item["evidence_chars"])][item["gold_3class"]] += 1
    return {
        name: tuple(counts[name].get(label, 0) for label in _GOLD_ORDER)  # type: ignore
        for name in ARM_BAND_NAMES
    }


def _check_matrix(
    what: str, actual: dict[str, tuple[int, int, int]],
    expected: dict[str, tuple[int, int, int]],
) -> None:
    """Fail loudly on any band x class cell that does not match the design."""
    bad = {b: (expected[b], actual[b]) for b in ARM_BAND_NAMES if actual[b] != expected[b]}
    if bad:
        lines = "\n".join(
            f"    {b:9s} design={exp}  live={act}" for b, (exp, act) in bad.items()
        )
        raise MatchedArmsError(
            f"{what}: the live data does not reproduce the matched-arms design.\n"
            f"  band -> (supported, contradicted, not_mentioned)\n{lines}\n"
            f"  Do NOT adjust the expected values to match. Report the discrepancy — "
            f"trust the data and surface it."
        )


def is_frozen_config(seed: int, nei_keep: int) -> bool:
    """Is this the exact configuration the matched-arms design describes?

    The design's **input** assertions — that the live data still reproduces its
    ClimateCheck and TRIVIA+ band x class tables — hold whatever parameters are passed,
    and are always made. Its **output** assertions cannot: `--nei-keep 46` produces a
    legitimately different pair of arms, and asserting the 1,248/2,550 totals against it
    would report a parameter choice as a dataset drift.

    So the output assertions are gated on this, and a non-frozen configuration is
    labelled **exploratory** in the console banner, in the stats dict and at the top of
    the sampling report — because the one thing that must never happen is an
    unverified draw that reads like the frozen one.
    """
    return seed == SEED and nei_keep == NEI_KEEP


def _exploratory_banner(seed: int, nei_keep: int) -> None:
    if is_frozen_config(seed, nei_keep):
        return
    print("\n" + "!" * 78)
    print("EXPLORATORY DRAW — this is NOT the configuration the design describes.")
    print(f"  seed={seed} (design {SEED})   nei_keep={nei_keep} (design {NEI_KEEP})")
    print("  The design's expected-OUTPUT assertions are SKIPPED, because a different")
    print("  parameter legitimately produces different arms and asserting the frozen")
    print("  totals against it would report your choice as a dataset drift. Every")
    print("  expected-INPUT assertion still runs.")
    print("  ⛔ Do not write this to the default item paths, and do not report it as")
    print("     the matched arms. The report it writes is stamped EXPLORATORY.")
    print("!" * 78)


def _exploratory_banner_general(seed: int, long_band_caps: Mapping[str, int]) -> None:
    """The general arm's own banner. Its caps, not ``nei_keep``, decide its frozenness."""
    if seed == SEED and dict(long_band_caps) == EXPECTED_LONG_BAND_CAPS:
        return
    print("\n" + "!" * 78)
    print("EXPLORATORY GENERAL ARM — not the configuration the design describes.")
    print(f"  seed={seed} (design {SEED})")
    print(f"  long_band_caps={dict(long_band_caps)} (design {EXPECTED_LONG_BAND_CAPS})")
    print("  The design's expected-OUTPUT assertions are SKIPPED. Every expected-INPUT")
    print("  assertion still runs.")
    print("!" * 78)


def _check_clusters(what: str, items: Sequence[Item], expected: int) -> None:
    """The bootstrap unit count. The bootstrap resamples clusters, so this is the real n."""
    actual = len({i["cluster_id"] for i in items})
    if actual != expected:
        raise MatchedArmsError(
            f"{what} carries {actual} bootstrap clusters, design says {expected}"
        )


def _check_sample_weights(items: Sequence[Item]) -> None:
    """Every item stays at ``sample_weight = 1.0``, and that is a decision.

    The sampling plan ties ``sample_weight = 1.0`` to ClimateCheck being a **census**, and the
    scientific arm keeps only 80 of 889 NEI pairs — 9.0% — so the census premise no
    longer holds for that class. The weights are nonetheless left at 1.0, deliberately:

    * ``score.py`` never reads ``sample_weight`` at all (it appears only in the loaders,
      ``schema.validate_item`` and ``sample.py``'s assertions), so a weight written here
      would change nothing and would read as a correction that had been applied.
    * The headline metric is **balanced accuracy**, which averages per-class recall with
      equal weight and is insensitive to class prevalence either way.

    The consequence, which belongs in any writeup: the arms' **absolute class shares
    are by construction**, so plain accuracy (T11), its trivial baseline, precision and
    macro-F1 are not prevalence-weighted estimates of anything. Balanced accuracy and
    per-class recall are.
    """
    bad = [i["item_id"] for i in items if i["sample_weight"] != 1.0]
    if bad:
        raise MatchedArmsError(
            f"{len(bad)} item(s) carry a sample_weight other than 1.0; this module "
            f"does not reweight. First few: {bad[:5]}"
        )


def _print_matrix(title: str, matrix: dict[str, tuple[int, int, int]]) -> None:
    print(f"\n  {title}")
    print(f"     {'band':9s} {'total':>7s} {'sup':>7s} {'con':>7s} {'silent':>7s}")
    totals = [0, 0, 0]
    for name in ARM_BAND_NAMES:
        row = matrix[name]
        for i, v in enumerate(row):
            totals[i] += v
        print(f"     {name:9s} {sum(row):7d} {row[0]:7d} {row[1]:7d} {row[2]:7d}")
    print(f"     {'TOTAL':9s} {sum(totals):7d} {totals[0]:7d} {totals[1]:7d} {totals[2]:7d}")


def _preflight_triviaplus(
    path: Path | str,
) -> tuple[list[Item], list[Item]]:
    """Load TRIVIA+ twice and assert the census counts the loader stops checking.

    ``load_triviaplus`` only runs its own 3,558-sentence assertion when **no** filter
    argument is passed. ``drop_supplementary=True`` switches it off silently — so the
    design's preflight assertion 2 has to be made here, from two loads, or it is not
    made at all.

    Returns:
        ``(unfiltered, supplementary_dropped)``, both with source text attached.
    """
    unfiltered = load_triviaplus(with_text=True, path=path)
    dropped = load_triviaplus(with_text=True, path=path, drop_supplementary=True)

    n_supp = sum(1 for i in unfiltered if i["strata"]["is_supplementary"])
    for what, actual, expected in (
        ("TRIVIA+ sentences, unfiltered", len(unfiltered), EXPECTED_TP_SENTENCES),
        ("TRIVIA+ sentences, `supplementary` dropped", len(dropped),
         EXPECTED_TP_SENTENCES_NO_SUPPLEMENTARY),
        ("`supplementary` sentences", n_supp, EXPECTED_TP_SUPPLEMENTARY),
    ):
        if actual != expected:
            raise MatchedArmsError(
                f"{what}: got {actual}, design says {expected}. The dataset changed — "
                f"stop, do not adjust the assertion."
            )
    if any(i["strata"]["is_supplementary"] for i in dropped):
        raise MatchedArmsError("`drop_supplementary=True` did not drop them")

    covid = [i for i in dropped if i["strata"]["src"] == "covid"]
    n_covid_responses = len({i["cluster_id"] for i in covid})
    if len(covid) != EXPECTED_COVID_ITEMS or n_covid_responses != EXPECTED_COVID_RESPONSES:
        raise MatchedArmsError(
            f"CovidQA after the `supplementary` drop is {len(covid)} items over "
            f"{n_covid_responses} responses; design says {EXPECTED_COVID_ITEMS} over "
            f"{EXPECTED_COVID_RESPONSES}"
        )
    return unfiltered, dropped


# ---------------------------------------------------------------------------------
# stamping
# ---------------------------------------------------------------------------------
def arm_source(item: Item) -> str:
    """Which half of an arm an item came from: the ClimateCheck, CovidQA or general side.

    Shared by :func:`_stamp_arm` and :func:`_arm_stats` rather than duplicated, because
    the duplicate was a bug: ``_arm_stats`` runs **before** the stamp is applied, so
    reading ``strata["arm_source"]`` there recorded ``{"?": 1248}`` into the committed
    sampling report while the stamp on the items themselves was perfectly correct.
    """
    if item["benchmark"] == "climatecheck":
        return "climatecheck"
    if item["strata"].get("src") == "covid":
        return "covidqa"
    return "triviaplus_general"


def _stamp_arm(items: Sequence[Item], arm: str) -> list[Item]:
    """Add ``arm``, ``arm_band`` and ``arm_source`` to every item's strata.

    **Every** item gets all three keys, so the schema is uniform across the file and a
    groupby never hits a missing key — the convention ``sample_contamination_draw2``
    established for its top-up stamp.

    ``arm_source`` separates the scientific arm's two halves (``climatecheck`` and
    ``covidqa``), which is what makes the design's own limitation 2 checkable: below
    2.5K the scientific arm is entirely ClimateCheck and above 5K it is 87% CovidQA, so
    a length effect measured *within* that arm is confounded with a sub-benchmark
    effect. A reader can only see that if the split is recorded.

    Called **after** ``_assert_nothing_fabricated``, which demands byte-equality with
    the loaded row. These three keys are the only fields this module adds; nothing else
    about any item is ever altered.
    """
    if arm not in (ARM_SCIENTIFIC, ARM_GENERAL):
        raise ValueError(f"unknown arm {arm!r}")
    stamped: list[Item] = []
    for item in items:
        copy = dict(item)
        copy["strata"] = {
            **item["strata"],
            "arm": arm,
            "arm_band": arm_band(item["evidence_chars"]),
            "arm_source": arm_source(item),
        }
        validate_item(copy)
        stamped.append(copy)  # type: ignore[arg-type]
    return stamped


# ---------------------------------------------------------------------------------
# the scientific arm
# ---------------------------------------------------------------------------------
def build_scientific_arm(
    *,
    seed: int = SEED,
    nei_keep: int = NEI_KEEP,
    triviaplus_path: Path | str = DEFAULT_PARQUET,
    triviaplus_items: Sequence[Item] | None = None,
) -> tuple[list[Item], dict[str, Any]]:
    """ClimateCheck test with NEI trimmed to ``nei_keep``, plus all of CovidQA.

    Built **first**, because its long-band counts become the general arm's targets.

    ``triviaplus_items`` is the ``supplementary``-dropped pool, passed in by
    :func:`build_matched_arms` so the parquet is parsed once. Left ``None`` the function
    loads and preflights it itself, so it stays independently callable from a test.
    """
    frozen = is_frozen_config(seed, nei_keep)
    _exploratory_banner(seed, nei_keep)
    print("\n" + "=" * 78)
    print("SCIENTIFIC ARM  —  ClimateCheck test (NEI trimmed) + all of TRIVIA+ CovidQA")
    print("=" * 78)

    # ----- ClimateCheck ------------------------------------------------------------
    cc_all = load_climatecheck(with_text=True)
    cc_matrix = _band_class_matrix(cc_all)
    print(f"  ClimateCheck test: {len(cc_all)} pairs over "
          f"{len({i['cluster_id'] for i in cc_all})} claim clusters")
    _print_matrix("as released, band x class:", cc_matrix)
    _check_matrix("ClimateCheck test", cc_matrix, EXPECTED_CC_BAND_CLASS)

    n_clusters = len({i["cluster_id"] for i in cc_all})
    if n_clusters != EXPECTED_CC_CLUSTERS:
        raise MatchedArmsError(
            f"ClimateCheck has {n_clusters} clusters, design says {EXPECTED_CC_CLUSTERS}"
        )

    kept_sr = [i for i in cc_all if i["gold_3class"] != "not_mentioned"]
    nei_pool = [i for i in cc_all if i["gold_3class"] == "not_mentioned"]
    sr_clusters = {i["cluster_id"] for i in kept_sr}
    nei_only = frozenset({i["cluster_id"] for i in nei_pool} - sr_clusters)
    print(f"\n  keeping every Supports/Refutes pair : {len(kept_sr)} "
          f"over {len(sr_clusters)} claims")
    print(f"  claims carrying no Supports/Refutes : {len(nei_only)} "
          f"(NEI-only; they survive only if the {nei_keep}-pair draw reaches them)")
    if len(sr_clusters) != EXPECTED_CC_CLUSTERS_WITH_SR:
        raise MatchedArmsError(
            f"{len(sr_clusters)} claims carry a Supports/Refutes pair, design says "
            f"{EXPECTED_CC_CLUSTERS_WITH_SR}"
        )
    if len(nei_only) != EXPECTED_CC_NEI_ONLY_CLUSTERS:
        raise MatchedArmsError(
            f"{len(nei_only)} NEI-only claims, design says "
            f"{EXPECTED_CC_NEI_ONLY_CLUSTERS}"
        )

    # ----- apportion the NEI keep across bands, largest remainder ------------------
    nei_by_band = {name: cc_matrix[name][2] for name in ARM_BAND_NAMES}
    nei_per_band = largest_remainder(nei_keep, nei_by_band, ARM_BAND_NAMES)
    print(f"\n  trimming NEI {sum(nei_by_band.values())} -> {nei_keep}, apportioned "
          f"across bands by largest remainder:")
    for name in ARM_BAND_NAMES:
        pool_n = nei_by_band[name]
        exact = pool_n * nei_keep / max(sum(nei_by_band.values()), 1)
        print(f"     {name:9s} pool={pool_n:5d}  exact={exact:8.4f}  keep={nei_per_band[name]:4d}")
    if frozen and nei_per_band != EXPECTED_NEI_KEPT_PER_BAND:
        raise MatchedArmsError(
            f"NEI apportionment is {nei_per_band}, design says "
            f"{EXPECTED_NEI_KEPT_PER_BAND}"
        )

    # ----- draw the NEI pairs ------------------------------------------------------
    # One shared `used` counter across bands, and the novelty preference pointed at the
    # NEI-only claims, so the arm keeps all 176 clusters rather than 166.
    rng = random.Random(seed)
    used: Counter = Counter()
    nei_kept: list[Item] = []
    nei_shortfalls: dict[str, dict[str, int]] = {}
    for name in ARM_BAND_NAMES:
        want = nei_per_band[name]
        if want == 0:
            continue
        band_pool = [i for i in nei_pool if arm_band(i["evidence_chars"]) == name]
        picked = _draw_round_robin(
            band_pool, want, rng, used=used, prefer_clusters=nei_only
        )
        if len(picked) < want:
            # Unreachable by construction, and it raises rather than carrying on.
            # `largest_remainder` refuses to apportion more seats than a key holds, and
            # this band's apportionment weight is this band's pool, so `want` can never
            # exceed it. A genuine shortage surfaces earlier, out of `largest_remainder`,
            # with its own message. Recording a shortfall and continuing would advertise
            # graceful handling that cannot happen, and leave a structurally-empty
            # `nei_shortfalls` key in a committed artifact.
            nei_shortfalls[name] = {
                "wanted": want, "achieved": len(picked), "pool": len(band_pool),
            }
            raise MatchedArmsError(
                f"climatecheck NEI band {name}: drew {len(picked)} of {want} from a "
                f"pool of {len(band_pool)}. This should be impossible — "
                f"largest_remainder cannot over-apportion a band. Stop and report."
            )
        nei_kept.extend(picked)

    cc_kept = kept_sr + nei_kept
    cc_kept.sort(key=lambda i: i["item_id"])
    nei_only_reached = len(nei_only & {i["cluster_id"] for i in nei_kept})
    print(f"\n  NEI kept: {len(nei_kept)} pairs over "
          f"{len({i['cluster_id'] for i in nei_kept})} claims; of the "
          f"{len(nei_only)} NEI-only claims the draw reached {nei_only_reached}")

    cc_clusters = {i["cluster_id"] for i in cc_kept}
    if frozen and len(cc_clusters) != EXPECTED_CC_CLUSTERS:
        raise MatchedArmsError(
            f"the trimmed ClimateCheck half carries {len(cc_clusters)} of "
            f"{EXPECTED_CC_CLUSTERS} claim clusters, so the arm has lost bootstrap "
            f"clusters and the design's preflight assertion 6 does not hold. The draw "
            f"reached {nei_only_reached} of the {len(nei_only)} NEI-only claims with "
            f"nei_keep={nei_keep}. Stop and report."
        )
    if not frozen and nei_only_reached < len(nei_only):
        print(f"  !! nei_keep={nei_keep} reached only {nei_only_reached} of "
              f"{len(nei_only)} NEI-only claims, so this arm carries "
              f"{len(cc_clusters)} of {EXPECTED_CC_CLUSTERS} ClimateCheck clusters. "
              f"That is the seat count, not a failure of the novelty preference.")

    # ----- CovidQA, taken whole ----------------------------------------------------
    tp_all = (
        list(triviaplus_items) if triviaplus_items is not None
        else _preflight_triviaplus(triviaplus_path)[1]
    )
    covid = [i for i in tp_all if i["strata"]["src"] == "covid"]
    covid_matrix = _band_class_matrix(covid)
    print(f"\n  CovidQA, taken whole (no sampling): {len(covid)} sentences over "
          f"{len({i['cluster_id'] for i in covid})} responses")
    _print_matrix("CovidQA, band x class:", covid_matrix)
    _check_matrix("TRIVIA+ CovidQA", covid_matrix, EXPECTED_COVID_BAND_CLASS)

    # ----- assemble ----------------------------------------------------------------
    drawn = cc_kept + covid
    drawn.sort(key=lambda i: i["item_id"])
    matrix = _band_class_matrix(drawn)
    _print_matrix("SCIENTIFIC ARM, band x class:", matrix)

    # Provenance and structural checks run unconditionally — they are true of any draw.
    _assert_nothing_fabricated(cc_kept, cc_all)
    _assert_nothing_fabricated(covid, tp_all)
    ids = [i["item_id"] for i in drawn]
    if len(set(ids)) != len(ids):
        raise MatchedArmsError("duplicate item_id in the scientific arm")
    if any(i["strata"].get("is_supplementary") for i in drawn):
        raise MatchedArmsError("a `supplementary` sentence leaked into the scientific arm")
    _check_sample_weights(drawn)

    # Expected-output checks: only meaningful for the frozen configuration.
    long_caps = {name: sum(matrix[name]) for name in LONG_BANDS}
    if frozen:
        _check_matrix("scientific arm", matrix, EXPECTED_SCIENTIFIC_BAND_CLASS)
        if len(drawn) != EXPECTED_SCIENTIFIC_TOTAL:
            raise MatchedArmsError(
                f"scientific arm is {len(drawn)} items, design says "
                f"{EXPECTED_SCIENTIFIC_TOTAL}"
            )
        _check_clusters("scientific arm", drawn, EXPECTED_SCIENTIFIC_CLUSTERS)
        if long_caps != EXPECTED_LONG_BAND_CAPS:
            raise MatchedArmsError(
                f"derived long-band caps {long_caps} do not match the design's "
                f"{EXPECTED_LONG_BAND_CAPS}"
            )

    print(f"\n  long-band counts DERIVED from this arm, to cap the general arm: "
          f"{long_caps}")

    stats = _arm_stats(ARM_SCIENTIFIC, drawn, matrix)
    stats.update({
        "frozen_config": frozen,
        "climatecheck_pairs_as_released": len(cc_all),
        "climatecheck_pairs_kept": len(cc_kept),
        "climatecheck_pairs_discarded": len(cc_all) - len(cc_kept),
        "climatecheck_clusters": len(cc_clusters),
        "climatecheck_clusters_nei_only": len(nei_only),
        "climatecheck_clusters_nei_only_reached": nei_only_reached,
        "nei_as_released": sum(nei_by_band.values()),
        "nei_kept": len(nei_kept),
        "nei_kept_per_band": nei_per_band,
        "covidqa_items": len(covid),
        "covidqa_responses": len({i["cluster_id"] for i in covid}),
        "long_band_caps": long_caps,
    })
    return _stamp_arm(drawn, ARM_SCIENTIFIC), stats


# ---------------------------------------------------------------------------------
# the general arm
# ---------------------------------------------------------------------------------
def build_general_arm(
    *,
    long_band_caps: Mapping[str, int],
    seed: int = SEED,
    triviaplus_path: Path | str = DEFAULT_PARQUET,
    triviaplus_items: Sequence[Item] | None = None,
) -> tuple[list[Item], dict[str, Any]]:
    """TRIVIA+ minus CovidQA, with the three long bands capped to ``long_band_caps``.

    The short bands are kept whole, deliberately. Each long band's draw preserves **that
    band's own class mix**, apportioned by largest remainder — the design's Option (a).

    Option (b), mirroring the scientific long tail's 146/22/4, was rejected: it would
    have left *both* arms with 4 silent items in the long tail, and balanced accuracy is
    insensitive to class mix, so (a) keeps more information at no cost to the headline
    metric.
    """
    print("\n" + "=" * 78)
    print("GENERAL ARM  —  TRIVIA+ minus CovidQA, long bands capped to the "
          "scientific arm")
    print("=" * 78)

    # Derived, never a parameter. A `frozen: bool = True` parameter would be a
    # footgun in both directions for the test and analysis callers the docstring invites:
    # left at its default on a legitimate exploratory cap set it would raise "the live data
    # does not reproduce the matched-arms design" — sending a reader hunting a
    # dataset drift that did not exist — and passed False on the real draw it would silently
    # skip every output assertion. The caps are the general arm's whole input, so
    # whether this is the frozen configuration is fully determined here.
    frozen = seed == SEED and dict(long_band_caps) == EXPECTED_LONG_BAND_CAPS
    _exploratory_banner_general(seed, long_band_caps)

    tp_all = (
        list(triviaplus_items) if triviaplus_items is not None
        else _preflight_triviaplus(triviaplus_path)[1]
    )
    pool = [i for i in tp_all if i["strata"]["src"] != "covid"]
    matrix_before = _band_class_matrix(pool)
    print(f"  TRIVIA+ minus CovidQA, `supplementary` dropped: {len(pool)} sentences "
          f"over {len({i['cluster_id'] for i in pool})} responses")
    _print_matrix("as released, band x class:", matrix_before)
    _check_matrix("TRIVIA+ general pool", matrix_before, EXPECTED_GENERAL_BAND_CLASS)

    unknown = set(long_band_caps) - set(LONG_BANDS)
    if unknown:
        raise ValueError(f"long_band_caps names non-long bands {sorted(unknown)}")
    if set(long_band_caps) != set(LONG_BANDS):
        raise ValueError(
            f"long_band_caps must cover every long band {LONG_BANDS}, "
            f"got {sorted(long_band_caps)}"
        )

    rng = random.Random(seed)
    used: Counter = Counter()
    drawn: list[Item] = []
    per_band_plan: dict[str, dict[str, int]] = {}
    shortfalls: dict[str, dict[str, Any]] = {}

    for name in ARM_BAND_NAMES:
        band_pool = [i for i in pool if arm_band(i["evidence_chars"]) == name]
        if name in SHORT_BANDS:
            # Kept whole, deliberately unmatched.
            drawn.extend(band_pool)
            continue

        cap = long_band_caps[name]
        by_class = {
            label: [i for i in band_pool if i["gold_3class"] == label]
            for label in _GOLD_ORDER
        }
        weights = {label: len(by_class[label]) for label in _GOLD_ORDER}
        plan = largest_remainder(cap, weights, _GOLD_ORDER)
        per_band_plan[name] = plan
        print(f"\n  {name}: drawing {cap} of {len(band_pool)}, preserving this band's "
              f"own class mix")
        for label in _GOLD_ORDER:
            share = weights[label] / max(len(band_pool), 1)
            print(f"     {label:15s} pool={weights[label]:5d} ({share:6.1%})  "
                  f"draw={plan[label]:4d}")
            picked = _draw_round_robin(by_class[label], plan[label], rng, used=used)
            if len(picked) < plan[label]:
                # Unreachable, for the same reason as the NEI branch above: the
                # apportionment weight is the pool handed to the draw.
                shortfalls.setdefault(name, {})[label] = {
                    "wanted": plan[label], "achieved": len(picked),
                }
                raise MatchedArmsError(
                    f"triviaplus general {name}/{label}: drew {len(picked)} of "
                    f"{plan[label]} from a pool of {weights[label]}. This should be "
                    f"impossible — largest_remainder cannot over-apportion. Stop and "
                    f"report."
                )
            drawn.extend(picked)

    drawn.sort(key=lambda i: i["item_id"])
    matrix = _band_class_matrix(drawn)
    _print_matrix("GENERAL ARM, band x class:", matrix)
    if frozen:
        _check_matrix("general arm", matrix, EXPECTED_GENERAL_ARM_BAND_CLASS)
        if len(drawn) != EXPECTED_GENERAL_TOTAL:
            raise MatchedArmsError(
                f"general arm is {len(drawn)} items, design says "
                f"{EXPECTED_GENERAL_TOTAL}"
            )
        _check_clusters("general arm", drawn, EXPECTED_GENERAL_CLUSTERS)

    _assert_nothing_fabricated(drawn, tp_all)
    ids = [i["item_id"] for i in drawn]
    if len(set(ids)) != len(ids):
        raise MatchedArmsError("duplicate item_id in the general arm")
    if any(i["strata"]["src"] == "covid" for i in drawn):
        raise MatchedArmsError("CovidQA leaked into the general arm")
    if any(i["strata"].get("is_supplementary") for i in drawn):
        raise MatchedArmsError("a `supplementary` sentence leaked into the general arm")
    _check_sample_weights(drawn)

    stats = _arm_stats(ARM_GENERAL, drawn, matrix)
    stats.update({
        "frozen_config": frozen,
        "pool_items": len(pool),
        "pool_band_class": {b: list(matrix_before[b]) for b in ARM_BAND_NAMES},
        # The general arm's own source pool, per class — the honest "before" for any
        # statement about what the long-band cap did. The whole-corpus figure is not,
        # because it still contains CovidQA.
        "pool_band_class_per_class": {
            label: sum(matrix_before[b][j] for b in ARM_BAND_NAMES)
            for j, label in enumerate(_GOLD_ORDER)
        },
        "long_band_caps": dict(long_band_caps),
        "long_band_class_plan": per_band_plan,
        "discarded_long_band_cap": len(pool) - len(drawn),
    })
    return _stamp_arm(drawn, ARM_GENERAL), stats


# ---------------------------------------------------------------------------------
# statistics
# ---------------------------------------------------------------------------------
def _arm_stats(
    arm: str, items: Sequence[Item], matrix: dict[str, tuple[int, int, int]]
) -> dict[str, Any]:
    """Counts and character lengths only — never source text, so this is committable."""
    n = len(items)
    per_class = Counter(i["gold_3class"] for i in items)
    per_cluster = Counter(i["cluster_id"] for i in items)
    sizes = list(per_cluster.values())
    mean_size = n / len(per_cluster) if per_cluster else 0.0
    # This is Kish's **effective cluster size** b_eff = Σs²/Σs, not the design effect,
    # and the distinction is load-bearing because `score.py` publishes a different
    # quantity under the same word. The design effect is `1 + (b_eff - 1)·rho`; quoting
    # b_eff as the deff silently assumes rho = 1, the intra-cluster-correlation ceiling.
    # `score.py` measures the real one from the bootstrap — `(se_cluster / se_item)**2`,
    # with `report.py`'s own footnote calling it "measured, not assumed" — and it will be
    # smaller than this, with a correspondingly larger effective n. Naming them apart is
    # what stops a reader reconciling two numbers that are not the same number.
    b_eff = (sum(s * s for s in sizes) / n) if n else 0.0
    long_items = [i for i in items if arm_band(i["evidence_chars"]) in LONG_BANDS]
    return {
        "arm": arm,
        "n": n,
        "per_class": {label: per_class.get(label, 0) for label in _GOLD_ORDER},
        "per_class_share": {
            label: round(per_class.get(label, 0) / n, 4) if n else 0.0
            for label in _GOLD_ORDER
        },
        "band_class": {b: list(matrix[b]) for b in ARM_BAND_NAMES},
        "band_totals": {b: sum(matrix[b]) for b in ARM_BAND_NAMES},
        "clusters": len(per_cluster),
        "items_per_cluster_mean": round(mean_size, 4),
        "items_per_cluster_max": max(sizes) if sizes else 0,
        "effective_cluster_size_kish": round(b_eff, 4),
        # The floor on effective n — what it would be at rho = 1. `score.py` measures
        # the real one per cell and it will be larger. Named so nobody quotes it as the
        # measured figure.
        "effective_n_at_rho_1_floor": round(n / b_eff, 1) if b_eff else 0.0,
        "long_tail_n": len(long_items),
        "long_tail_per_class": {
            label: sum(1 for i in long_items if i["gold_3class"] == label)
            for label in _GOLD_ORDER
        },
        # The long tails are matched on items, not on clusters, and the two are not
        # the same number on the scientific side. The design says
        # "every long-band draw is far smaller than its band's cluster count, so every
        # drawn item lands on a distinct cluster" — true of the general arm, false of
        # the scientific one, whose long bands are taken whole rather than drawn (all
        # ClimateCheck Supports/Refutes + all CovidQA). Measured: 172 scientific
        # long-tail items sit on 155 clusters. Anyone sizing that tail's bootstrap from
        # the item count overstates its independence, so the cluster count is recorded.
        "long_tail_clusters": len({i["cluster_id"] for i in long_items}),
        "long_band_clusters": {
            band: len({i["cluster_id"] for i in items
                       if arm_band(i["evidence_chars"]) == band})
            for band in LONG_BANDS
        },
        "per_benchmark": dict(Counter(i["benchmark"] for i in items)),
        "per_domain": dict(Counter(i["domain"] for i in items)),
        # TRIVIA+ pools train + valid + test, per the pilot's own rule: this is
        # inference-time prompting of a judge, not training, so there is no leakage
        # concern — and the `not-mentioned` class is unreachable from test alone. It is
        # recorded because both arms come out ~70% train rows, and a writeup that sets
        # these arms beside the train-2025 contamination probes should say so rather than
        # let a reader assume "test split".
        "per_split": dict(Counter(
            i["strata"].get("split", "n/a — climatecheck test") for i in items
        )),
        # Derived, not read from `strata`: this runs before `_stamp_arm`.
        "per_source": dict(Counter(arm_source(i) for i in items)),
        "evidence_chars": _length_summary([i["evidence_chars"] for i in items]),
    }


def _length_summary(values: Sequence[int]) -> dict[str, float]:
    """Descriptive stats on ``evidence_chars``. Counts and lengths only — committable.

    ``median`` averages the two central values on an even ``n``. Taking the upper
    central order statistic instead — ``ordered[n // 2]`` — is off by the gap between
    them, which is unbounded: on the general arm it read 1263 against a true 1262, but
    on a future draw whose two central values straddled a band edge it would place the
    arm's median in the wrong band.

    ``p90_nearest_rank`` is named for its convention. The nearest-rank value is not what
    numpy, pandas or `statistics.quantiles` return by default (they interpolate), and an
    unlabelled ``p90`` invites a reader to compare it with one that does. It is
    ``ceil(0.9n) - 1`` in integer arithmetic: ``int(0.9 * n)`` agrees only when ``0.9n``
    is non-integral, and ``0.9 * 2550`` is exactly 2295 — the general arm's own size.
    """
    ordered = sorted(values)
    n = len(ordered)
    if not n:
        return {"n": 0}
    mid = n // 2
    median = float(ordered[mid]) if n % 2 else (ordered[mid - 1] + ordered[mid]) / 2
    return {
        "n": n,
        "min": float(ordered[0]),
        "median": median,
        "mean": round(sum(ordered) / n, 1),
        "p90_nearest_rank": float(ordered[max(0, -(-9 * n // 10) - 1)]),
        "max": float(ordered[-1]),
    }


# ---------------------------------------------------------------------------------
# the sampling report
# ---------------------------------------------------------------------------------
def render_report(stats: dict[str, Any]) -> str:
    """Render the committable markdown sampling report.

    Counts and character lengths only — no source text — so this may be committed under
    either benchmark's licence. It reproduces the three tables of the design document
    from live data, which is what makes those tables checkable rather than asserted.
    """
    sci, gen = stats["scientific"], stats["general"]
    disc = stats["discarded"]
    out: list[str] = [
        "# Matched evaluation arms — sampling report",
        "",
        "Generated by `python -m src.sample_matched_arms`. Every number here is computed "
        "from the live datasets; none is typed by hand.",
        "",
        *([] if stats.get("frozen_config", True) else [
            "> ⛔ **EXPLORATORY DRAW — NOT the matched arms.** This was built with "
            f"`seed={stats['seed']}` / `nei_keep={stats['nei_keep']}` against the "
            f"design's `{SEED}` / `{NEI_KEEP}`, so the design's expected-output "
            "assertions were skipped and these are not the frozen arms. Do not report "
            "it as such.", ""]),
        f"- seed: `{stats['seed']}`",
        f"- NEI kept: **{stats['nei_keep']}** of {sci['nei_as_released']} "
        f"(design Option A)",
        f"- scientific arm: `{stats['scientific_items_path']}` — "
        f"**{sci['n']}** items, sha256 `{stats.get('scientific_items_sha256', 'n/a')}`",
        f"- general arm: `{stats['general_items_path']}` — "
        f"**{gen['n']}** items, sha256 `{stats.get('general_items_sha256', 'n/a')}`",
        "",
        "⚠️ **Balanced by construction on neither side.** These arms preserve each "
        "source's own class mix except where the design deliberately trims it. They are "
        "matched on the evidence-silent share and on long-band item counts, and "
        "deliberately **not** matched on the supported/contradicted ratio or on the "
        "short-band shape.",
        "",
        "⚠️ **This samples the ClimateCheck test split**, which the project had until "
        "now treated as a census.",
        "",
        "## Table 1 — label composition",
        "",
    ]

    def _class_row(
        label: str, n: int, per: Mapping[str, int], supplementary: int = 0
    ) -> str:
        cells = []
        for cls in _GOLD_ORDER:
            # `supplementary` maps to gold `supported`, so it is inside the
            # supported count on an as-released row. Subtracting it back out and giving
            # it its own column is what makes the four rows comparable: every other row
            # here has already had it dropped, and folding it in would report TRIVIA+'s
            # supported share as 67.2% against the 66.4% every other document uses.
            v = per.get(cls, 0) - (supplementary if cls == "supported" else 0)
            cells.append(f"{v} — {v / n:.1%}" if n else "0")
        supp = f"{supplementary} — {supplementary / n:.1%}" if supplementary else "—"
        return f"| {label} | {n} | " + " | ".join(cells) + f" | {supp} |"

    n_supp = stats["triviaplus_supplementary_dropped"]
    n_tp = stats["triviaplus_sentences_as_released"]
    out += [
        "| set | items | supported | contradicted | not-mentioned | supplementary |",
        "|---|---:|---:|---:|---:|---:|",
        _class_row("TRIVIA+ sentences, as released",
                   stats["triviaplus_sentences_as_released"],
                   stats["triviaplus_per_class_as_released"], n_supp),
        _class_row("TRIVIA+ minus CovidQA, supplementary dropped "
                   "*(the general arm's own pool)*",
                   gen["pool_items"], stats["general_pool_per_class"]),
        _class_row("**General arm, after**", gen["n"], gen["per_class"]),
        _class_row("ClimateCheck test, as released",
                   sci["climatecheck_pairs_as_released"],
                   stats["climatecheck_per_class_as_released"]),
        _class_row("**Scientific arm, after**", sci["n"], sci["per_class"]),
        "",
        f"The evidence-silent gap closed from "
        f"**{stats['silent_gap_before_pts']:.1f}** points to "
        f"**{stats['silent_gap_after_pts']:.1f}**. That was the operation's purpose.",
        "",
        f"⛔ **Read the effect of any operation off row 2, not row 1.** Row 1 is the "
        f"whole TRIVIA+ corpus, which still contains the 153 CovidQA sentences that end "
        f"up in the *scientific* arm — so differencing rows 1 and 3 attributes CovidQA's "
        f"change of arm to the long-band cap. Row 2 is the general arm's actual source "
        f"pool, and the design pins its shares as the ones to use. "
        f"On row 2's basis the silent gap before is "
        f"**{stats['silent_gap_before_general_pool_pts']:.1f}** points, not "
        f"{stats['silent_gap_before_pts']:.1f}.",
        "",
        f"⚠️ `supplementary` gets its own column because the project maps it to gold "
        f"`supported`. Leaving it folded in would report TRIVIA+'s as-released "
        f"supported share as "
        f"{stats['triviaplus_per_class_as_released']['supported'] / n_tp:.1%} where the "
        f"table above says "
        f"{(stats['triviaplus_per_class_as_released']['supported'] - n_supp) / n_tp:.1%},"
        f" and would make the as-released row incomparable with the three rows below it "
        f"— all of which have already had it dropped.",
        "",
        "## Table 2 — length bands",
        "",
        "| band | general pool, before | general arm | ClimateCheck, before "
        "| scientific arm: CC kept | + CovidQA | = total |",
        "|---|---:|---:|---:|---:|---:|---:|",
    ]
    gen_before = stats["general_pool_band_totals"]
    gen_before_n = sum(gen_before.values())
    cc_before = stats["climatecheck_band_totals"]
    cc_before_n = sum(cc_before.values())
    band_src = stats["scientific_band_source"]
    for band in ARM_BAND_NAMES:
        mark = "**" if band in LONG_BANDS else ""
        out.append(
            f"| {band} "
            f"| {gen_before[band]} — {gen_before[band]/gen_before_n:.1%} "
            f"| {mark}{gen['band_totals'][band]}{mark} — "
            f"{gen['band_totals'][band]/gen['n']:.1%} "
            f"| {cc_before[band]} — {cc_before[band]/cc_before_n:.1%} "
            f"| {band_src[band]['climatecheck']} "
            f"| {band_src[band]['covidqa']} "
            f"| {mark}{sci['band_totals'][band]}{mark} — "
            f"{sci['band_totals'][band]/sci['n']:.1%} |"
        )
    cc_kept_total = sum(v["climatecheck"] for v in band_src.values())
    covid_total = sum(v["covidqa"] for v in band_src.values())
    out += [
        f"| **total** | {gen_before_n} | {gen['n']} | {cc_before_n} "
        f"| {cc_kept_total} | {covid_total} | {sci['n']} |",
        f"| of which >5K | {sum(gen_before[b] for b in LONG_BANDS)} "
        f"| **{gen['long_tail_n']}** "
        f"| {sum(cc_before[b] for b in LONG_BANDS)} "
        f"| {sum(band_src[b]['climatecheck'] for b in LONG_BANDS)} "
        f"| {sum(band_src[b]['covidqa'] for b in LONG_BANDS)} "
        f"| **{sci['long_tail_n']}** |",
        "",
        "The three long bands hold identical counts on both sides. ⚠️ The match is on "
        "**counts, not shares** — the arms differ in total size, so the same 172 items "
        f"are {sci['long_tail_n']/sci['n']:.1%} of the scientific arm against "
        f"{gen['long_tail_n']/gen['n']:.1%} of the general one.",
        "",
        f"⛔ **The scientific column is split because before and after are otherwise "
        f"different populations.** ClimateCheck goes {cc_before_n} -> "
        f"**{cc_kept_total}**, a discard of {cc_before_n - cc_kept_total}; the arm then "
        f"totals {sci['n']} only because {covid_total} CovidQA sentences are added. "
        f"Reading `{cc_before_n} -> {sci['n']}` as the ClimateCheck trim understates "
        f"that discard by {covid_total} pairs — and in the long bands it inverts the "
        f"story entirely: `>=20K` reads 12 -> 112, which looks like a trim *creating* "
        f"items, when ClimateCheck contributes "
        f"{band_src['>=20K']['climatecheck']} of those {sci['band_totals']['>=20K']}. "
        f"Of the scientific long tail's {sci['long_tail_n']} items, "
        f"{sum(band_src[b]['covidqa'] for b in LONG_BANDS)} are CovidQA.",
        "",
        "## Table 3 — what was discarded",
        "",
        "| benchmark | reason | items | share of that benchmark | of what |",
        "|---|---|---:|---:|---:|",
    ]
    for row in disc:
        out.append(
            f"| {row['benchmark']} | {row['reason']} | {row['items']} "
            f"| {row['share']:.1%} | {row['denominator']} |"
        )
    out += [
        "",
        "Nothing was padded, duplicated, or invented; every kept item traces to a "
        "loaded row (`_assert_nothing_fabricated`).",
        "",
        "⚠️ The two `share` columns use different denominators — 1,904 ClimateCheck "
        "pairs and 3,558 TRIVIA+ sentences — so the percentages are comparable down a "
        "benchmark, never across one.",
        "",
        "## How to run and report these — three silent hazards",
        "",
        "Each produces a plausible WRONG table and no error. None can be fixed in the "
        "sampler: two are properties of `run.py` and `report.py`, and changing what "
        "those compute is a stop-and-ask.",
        "",
        "Run and report each arm **separately** — there is no combined file, because "
        "`report.py`'s `join_predictions` refuses a predictions row whose `item_id` is "
        "absent from the item file, so one arm could never be reported out of a "
        "combined run.",
        "",
        "1. ⛔ **Never pass `--benchmark`.** It filters the `benchmark` *field*, and the "
        "scientific arm holds both values: `--benchmark climatecheck` silently runs "
        f"{sum(v['climatecheck'] for v in stats['scientific_band_source'].values())} of "
        f"{sci['n']} items — dropping the whole CovidQA half — and the resulting "
        "predictions file is indistinguishable from a complete run.",
        "2. ⛔ **Never pass `--limit`.** `stratified_subsample` buckets on "
        "`(benchmark, gold_3class)` only and is blind to length band, cluster and arm, "
        "so it destroys the band-by-band match that is the entire point of these files. "
        "A cheaper run must be a new, smaller item file drawn with the band structure "
        "preserved.",
        "3. ⛔ **Never pass `--balanced`, and ignore T1's headline delta on the "
        "scientific arm.** `--balanced` prints \"balanced by construction\", false for "
        "both arms. And T1 emits its `Headline delta (S3)` block whenever a predictions "
        "set spans two `benchmark` values — so on the scientific arm it prints "
        "`Δ BA (climatecheck − triviaplus)`, which **there** is a within-domain "
        "ClimateCheck-versus-CovidQA delta, under the heading this project reads "
        "everywhere else as the domain delta. The general arm has one benchmark and "
        "correctly omits the block, so the two arms' T1s differ structurally in a way "
        "that is easy to misread.",
        "",
        "⚠️ **The arm-level metric does not come out of `report.py` at all** — it groups "
        "every table by `benchmark`, so the scientific arm renders as a `climatecheck` "
        "block plus a `triviaplus` block, never one arm row. The "
        "scientific-versus-general ΔBA needs an analysis step that does not exist yet.",
        "",
        "## Bootstrap units",
        "",
        "| arm | items | clusters | items/cluster | b_eff (Kish) | eff. n at rho=1 |",
        "|---|---:|---:|---:|---:|---:|",
    ]
    for arm in (sci, gen):
        out.append(
            f"| {arm['arm']} | {arm['n']} | {arm['clusters']} "
            f"| {arm['items_per_cluster_mean']:.2f} "
            f"| {arm['effective_cluster_size_kish']:.2f} "
            f"| {arm['effective_n_at_rho_1_floor']:.0f} |"
        )
    out += [
        "",
        "⚠️ The bootstrap resamples **clusters**, so the scientific arm's intervals "
        "will be considerably wider than its item count suggests. Report the design "
        "effect and effective n alongside every interval from these arms.",
        "",
        "⛔ **These two columns are NOT the design effect `score.py` reports, and must "
        "not be quoted as if they were.** `b_eff = sum(s^2)/sum(s)` is Kish's effective "
        "*cluster size*; the design effect is `1 + (b_eff - 1) * rho`, so treating "
        "`b_eff` as the deff assumes `rho = 1` — the ceiling. `score.py` **measures** "
        "the real one from the bootstrap as `(se_cluster / se_item)^2`, per cell, and "
        "`report.py`'s own T1 footnote calls it *measured, not assumed*. It will be "
        "smaller than the number above and the effective n larger. The column here is a "
        "**worst case** for sizing a run, computable before any call is made; the "
        "measured one only exists once an arm has been scored.",
        "",
        "## Long tail, by class",
        "",
        "| arm | long-tail items | clusters | supported | contradicted | not-mentioned |",
        "|---|---:|---:|---:|---:|---:|",
    ]
    for arm in (sci, gen):
        lt = arm["long_tail_per_class"]
        out.append(
            f"| {arm['arm']} | {arm['long_tail_n']} | {arm['long_tail_clusters']} "
            f"| {lt['supported']} | {lt['contradicted']} | {lt['not_mentioned']} |"
        )
    out += [
        "",
        f"⚠️ **The long tails are matched on items, not on clusters.** The same 172 "
        f"items sit on **{sci['long_tail_clusters']}** clusters in the scientific arm "
        f"and **{gen['long_tail_clusters']}** in the general one, because the "
        f"scientific long bands are taken *whole* rather than drawn — so several "
        f"ClimateCheck abstracts share a claim, and several CovidQA sentences share a "
        f"response. The bootstrap resamples clusters, so the scientific long tail is less "
        f"independent than its item count suggests. "
        f"⛔ The design states the opposite (*\"every drawn item "
        f"lands on a distinct cluster\"*); that is true of the general arm only.",
        "",
        "⛔ **The long-tail comparison can only speak about the `supported` class.** The "
        f"scientific long tail holds {sci['long_tail_per_class']['contradicted']} "
        f"contradicted and {sci['long_tail_per_class']['not_mentioned']} silent items; "
        "a per-class recall on that is not a measurement. This follows from "
        "ClimateCheck having almost no long pairs and CovidQA almost no silent ones — "
        "no choice in the design fixes it.",
        "",
        "## Scientific arm — length is nearly the same variable as sub-benchmark",
        "",
        "| band | ClimateCheck | CovidQA |",
        "|---|---:|---:|",
    ]
    for band in ARM_BAND_NAMES:
        split = stats["scientific_band_source"][band]
        out.append(f"| {band} | {split['climatecheck']} | {split['covidqa']} |")
    out += [
        "",
        "⛔ Below 2.5K the scientific arm is entirely ClimateCheck; in the long tail it "
        "is overwhelmingly CovidQA. A length effect measured *within* that arm is "
        "confounded with a ClimateCheck-versus-CovidQA effect — different task, "
        "question present versus absent, and a very different label mix.",
        "",
    ]
    return "\n".join(out) + "\n"


# ---------------------------------------------------------------------------------
# downstream hazards
# ---------------------------------------------------------------------------------
def _print_downstream_hazards(scientific_path: Path, general_path: Path) -> None:
    """Print the three ways these two files can be misused, and how to run them.

    Each of these would be a **silent** failure — a plausible table rather than an error.
    All three are **refused** by ``run.py`` and ``report.py``,
    keyed on ``strata.arm`` so that only these two files are affected and every
    pre-existing command means exactly what it always did.

    They are still printed here, at the point the files are created, because the
    refusals explain *what* is blocked and this explains *why* — and because a guard
    keyed on a strata field is one careless edit away from being keyed on nothing.
    """
    print("\n" + "-" * 78)
    print("HOW TO RUN AND REPORT THESE — three hazards, now REFUSED by the pipeline")
    print("-" * 78)
    print(f"""
  Run and report each arm SEPARATELY. There is no combined file, because
  `report.py`'s join_predictions refuses a predictions row whose item_id is not in
  the item file, so one arm could never be reported out of a combined run.

      python -m src.run    --items {scientific_path} ...
      python -m src.report --items {scientific_path} \\
          --predictions results/predictions/predictions_<run_id>.jsonl \\
          --tables-dir results/full_benchmarks_run/raw_llm/tables_<arm>_arm_scientific

  (1) ** --benchmark is REFUSED on these files. **
      It filters on the `benchmark` FIELD, and the scientific arm holds both values.
      `--benchmark climatecheck` silently runs 1,095 of 1,248 items — it drops the
      whole CovidQA half — and nothing downstream records that the arm was truncated.
      The resulting predictions file is indistinguishable from a complete run.

  (2) ** --limit is REFUSED on these files. **
      `stratified_subsample` buckets on (benchmark, gold_3class) only. It knows
      nothing about evidence_chars, length band, cluster or arm, so it destroys the
      band-by-band long-tail match that is the entire point of these files. A cheaper
      run has to be a NEW, SMALLER item file drawn with the band structure preserved,
      not a --limit on these.

  (3) ** --balanced is REFUSED, and T1 no longer prints a within-arm delta. **
      --balanced printed "balanced by construction", which is false for both arms.
      And T1 emitted its `Headline delta (S3)` block whenever a predictions set spans
      two benchmark values -- so on the scientific arm it printed
      `delta BA (climatecheck - triviaplus)`, which THERE is a WITHIN-DOMAIN
      ClimateCheck-versus-CovidQA delta, not the domain delta that heading is read
      as everywhere else in this project.
      The general arm has one benchmark, so its T1 correctly omits the block; the two
      arms' T1s therefore differ structurally in a way that is easy to misread.

  T1 now emits a block naming what its two groups actually are and pointing here
  instead. The arm-level metric does not come out of `report.py` at all -- it groups
  every table by `benchmark` -- so it comes from `analysis/domain_delta.py`:
      python -m analysis.domain_delta --contrast matched-arms \
          --scientific-predictions <...> --general-predictions <...>""")


# ---------------------------------------------------------------------------------
# orchestration
# ---------------------------------------------------------------------------------
def build_matched_arms(
    *,
    seed: int = SEED,
    nei_keep: int = NEI_KEEP,
    triviaplus_path: Path | str = DEFAULT_PARQUET,
    scientific_path: Path = SCIENTIFIC_ITEMS_PATH,
    general_path: Path = GENERAL_ITEMS_PATH,
    preview_dir: Path = PREVIEW_DIR,
    report_path: Path = REPORT_PATH,
    report_json_path: Path = REPORT_JSON_PATH,
    write: bool = True,
) -> dict[str, Any]:
    """Build both arms, write both item files, hash them, write the sampling report.

    **Two files, no combined file, on purpose.** ``report.py`` groups every table by
    ``benchmark`` and ``join_predictions`` raises on a predictions row whose item id is
    absent from the item file — so a combined file could be run but its two arms could
    not be reported separately, which is the only reason the arms exist. Each arm is
    run and reported on its own::

        python -m src.dedup_arms                 # derive the de-duplicated files first
        python -m src.run --items items/items_arm_scientific.jsonl ...
        python -m src.report --items items/items_arm_scientific.jsonl \\
            --predictions ... --tables-dir results/full_benchmarks_run/raw_llm/tables_<arm>_arm_scientific

    Reporting a single arm file yields tables split by **benchmark**, so the
    scientific arm renders as two rows — ``climatecheck`` and ``triviaplus`` (its
    CovidQA half) — and not as one arm-level row. The arm-level difference comes from a
    report over both arm files together, or from ``analysis/domain_delta.py``.
    """
    print("=" * 78)
    print(f"MATCHED EVALUATION ARMS — seed={seed}, NEI kept={nei_keep}")
    print("=" * 78)
    print("Design: the matched-arms design (approved 2026-08-18). Every count below")
    print("is asserted against that document; a mismatch stops the build rather than")
    print("quietly producing two arms that are not matched.")

    # One preflight, one parquet parse, shared by both builders. It also makes the
    # census assertions the loader stops making once `drop_supplementary` is passed.
    tp_unfiltered, tp_dropped = _preflight_triviaplus(triviaplus_path)
    print(f"\n  TRIVIA+ preflight: {len(tp_unfiltered)} sentences unfiltered -> "
          f"{len(tp_dropped)} with `supplementary` dropped "
          f"({len(tp_unfiltered) - len(tp_dropped)} removed)")

    scientific, sci_stats = build_scientific_arm(
        seed=seed, nei_keep=nei_keep, triviaplus_path=triviaplus_path,
        triviaplus_items=tp_dropped,
    )
    general, gen_stats = build_general_arm(
        long_band_caps=sci_stats["long_band_caps"],
        seed=seed,
        triviaplus_path=triviaplus_path,
        triviaplus_items=tp_dropped,
    )

    # ----- cross-arm checks --------------------------------------------------------
    # This check is not the shortfall detector.
    # `largest_remainder` raises on over-apportionment rather than clamping, and
    # `build_general_arm` apportions against `len(by_class[label])` and then draws from
    # that same list, so the draw always returns exactly its target. **This equality is
    # unconditionally true**, and `largest_remainder`'s refusal is the real shortfall
    # guarantee. The check is kept as a cheap end-to-end invariant on the thing the arms
    # exist for, not because it can catch anything the apportionment would let through.
    #
    # That the caps are genuinely derived rather than hard-coded is observable, and
    # measured: an exploratory `--nei-keep 46` run moves the scientific long bands to
    # 29/30/111 and the general arm follows, to 2,548 items.
    for band in LONG_BANDS:
        if sci_stats["band_totals"][band] != gen_stats["band_totals"][band]:
            raise MatchedArmsError(
                f"long band {band} is not matched: scientific "
                f"{sci_stats['band_totals'][band]} vs general "
                f"{gen_stats['band_totals'][band]}"
            )
    overlap = {i["item_id"] for i in scientific} & {i["item_id"] for i in general}
    if overlap:
        raise MatchedArmsError(
            f"{len(overlap)} item(s) appear in BOTH arms; first few: "
            f"{sorted(overlap)[:5]}"
        )

    # ----- the composition figures the design and the artifact page quote ----------
    cc_all = load_climatecheck(with_text=False)
    tp_per_class = Counter(i["gold_3class"] for i in tp_unfiltered)
    n_supplementary = sum(1 for i in tp_unfiltered if i["strata"]["is_supplementary"])
    tp_kept = sci_stats["covidqa_items"] + gen_stats["n"]

    silent_before = abs(
        Counter(i["gold_3class"] for i in cc_all)["not_mentioned"] / len(cc_all)
        - tp_per_class["not_mentioned"] / len(tp_unfiltered)
    ) * 100
    silent_after = abs(
        sci_stats["per_class"]["not_mentioned"] / sci_stats["n"]
        - gen_stats["per_class"]["not_mentioned"] / gen_stats["n"]
    ) * 100

    band_source: dict[str, dict[str, int]] = {}
    for band in ARM_BAND_NAMES:
        members = [i for i in scientific if i["strata"]["arm_band"] == band]
        band_source[band] = {
            "climatecheck": sum(1 for i in members if arm_source(i) == "climatecheck"),
            "covidqa": sum(1 for i in members if arm_source(i) == "covidqa"),
        }

    discarded = [
        {"benchmark": "ClimateCheck test", "reason": "kept",
         "items": sci_stats["climatecheck_pairs_kept"],
         "share": sci_stats["climatecheck_pairs_kept"] / len(cc_all),
         "denominator": len(cc_all)},
        {"benchmark": "ClimateCheck test",
         "reason": f"discarded — NEI trimmed from {sci_stats['nei_as_released']} "
                   f"to {sci_stats['nei_kept']}",
         "items": sci_stats["climatecheck_pairs_discarded"],
         "share": sci_stats["climatecheck_pairs_discarded"] / len(cc_all),
         "denominator": len(cc_all)},
        {"benchmark": "TRIVIA+ sentences",
         "reason": f"kept — {gen_stats['n']} general arm + "
                   f"{sci_stats['covidqa_items']} CovidQA",
         "items": tp_kept, "share": tp_kept / len(tp_unfiltered),
         "denominator": len(tp_unfiltered)},
        {"benchmark": "TRIVIA+ sentences", "reason": "discarded — long-band cap",
         "items": gen_stats["discarded_long_band_cap"],
         "share": gen_stats["discarded_long_band_cap"] / len(tp_unfiltered),
         "denominator": len(tp_unfiltered)},
        {"benchmark": "TRIVIA+ sentences", "reason": "discarded — `supplementary` dropped",
         "items": n_supplementary, "share": n_supplementary / len(tp_unfiltered),
         "denominator": len(tp_unfiltered)},
    ]
    accounted = tp_kept + gen_stats["discarded_long_band_cap"] + n_supplementary
    if accounted != len(tp_unfiltered):
        raise MatchedArmsError(
            f"TRIVIA+ accounting does not close: {accounted} accounted for against "
            f"{len(tp_unfiltered)} sentences"
        )

    stats: dict[str, Any] = {
        "seed": seed,
        "nei_keep": nei_keep,
        "frozen_config": is_frozen_config(seed, nei_keep),
        "scientific": sci_stats,
        "general": gen_stats,
        "scientific_items_path": str(scientific_path),
        "general_items_path": str(general_path),
        "n_total": len(scientific) + len(general),
        "triviaplus_sentences_as_released": len(tp_unfiltered),
        "triviaplus_per_class_as_released": dict(tp_per_class),
        "triviaplus_supplementary_dropped": n_supplementary,
        "climatecheck_per_class_as_released":
            dict(Counter(i["gold_3class"] for i in cc_all)),
        "climatecheck_band_totals":
            {b: sum(v) for b, v in _band_class_matrix(cc_all).items()},
        "general_pool_band_totals": {
            b: sum(gen_stats["pool_band_class"][b]) for b in ARM_BAND_NAMES
        },
        "scientific_band_source": band_source,
        # Rounded once, to the precision every consumer prints at. Rounding to 2dp here
        # and formatting at 1dp downstream would make the console say 42.4 and the report say
        # 42.5 for the same quantity (42.447).
        "silent_gap_before_pts": round(silent_before, 1),
        # The honest "before" for the general side: its own pool, not the whole
        # TRIVIA+ corpus. The corpus figure counts the 153 CovidQA sentences that end up
        # in the scientific arm, so a difference taken against it credits the long-band
        # cap with CovidQA's change of arm.
        "silent_gap_before_general_pool_pts": round(abs(
            Counter(i["gold_3class"] for i in cc_all)["not_mentioned"] / len(cc_all)
            - gen_stats["pool_band_class_per_class"]["not_mentioned"]
            / gen_stats["pool_items"]
        ) * 100, 1),
        "general_pool_per_class": gen_stats["pool_band_class_per_class"],
        "silent_gap_after_pts": round(silent_after, 1),
        "discarded": discarded,
    }

    print("\n" + "=" * 78)
    print(f"BOTH ARMS: {stats['n_total']} items "
          f"({len(scientific)} scientific + {len(general)} general)")
    print("=" * 78)
    print(f"  evidence-silent gap : {stats['silent_gap_before_pts']:.1f} pts -> "
          f"{stats['silent_gap_after_pts']:.1f} pts")
    print(f"  long tail           : {sci_stats['long_tail_n']} = "
          f"{gen_stats['long_tail_n']} items, band by band")
    print(f"  clusters            : scientific {sci_stats['clusters']} "
          f"(b_eff {sci_stats['effective_cluster_size_kish']:.2f}, eff n floor "
          f"{sci_stats['effective_n_at_rho_1_floor']:.0f}) | general "
          f"{gen_stats['clusters']} "
          f"(b_eff {gen_stats['effective_cluster_size_kish']:.2f}, eff n floor "
          f"{gen_stats['effective_n_at_rho_1_floor']:.0f})")
    print(f"  scientific per class: {sci_stats['per_class']}")
    print(f"  general per class   : {gen_stats['per_class']}")
    print("\n  !! The supported/contradicted shares are NOT matched "
          f"({sci_stats['per_class_share']['supported']:.1%}/"
          f"{sci_stats['per_class_share']['contradicted']:.1%} against "
          f"{gen_stats['per_class_share']['supported']:.1%}/"
          f"{gen_stats['per_class_share']['contradicted']:.1%}). Balanced accuracy is")
    print("     insensitive to that; plain accuracy, its baseline, precision and")
    print("     macro-F1 are not. Any table comparing those must say the mixes differ.")
    _print_downstream_hazards(scientific_path, general_path)

    if not write:
        return stats

    for arm_items, path, name in (
        (scientific, scientific_path, ARM_SCIENTIFIC),
        (general, general_path, ARM_GENERAL),
    ):
        stripped = [strip_text(item) for item in arm_items]
        for item in stripped:
            validate_item(item)
            # `raise`, not `assert`: `python -O` strips assertions, and this is the
            # only in-module guard on the CC BY-NC-ND boundary. A licence check that
            # evaporates under an optimisation flag is not a check.
            leaked = [f for f in ("evidence", "query", "candidate")
                      if item[f] is not None]
            if leaked:
                raise MatchedArmsError(
                    f"{item['item_id']} still carries {leaked}; source text must never "
                    f"reach a committed item file (TRIVIA+ is CC BY-NC-ND)"
                )
        digest = write_items(path, stripped)
        sidecar_digest = write_sha256(path)
        if digest != sidecar_digest:
            raise MatchedArmsError(
                f"in-memory and on-disk hashes disagree for {path}: "
                f"{digest} vs {sidecar_digest}"
            )
        stats[f"{name}_items_sha256"] = digest
        _write_preview(preview_dir / f"arm_{name}.csv", list(arm_items))
        print(f"\n  wrote {path}  ({len(stripped)} items, source text stripped)")
        print(f"  wrote {sidecar_path(path)}")
        print(f"  {path.stem}.sha256 = {digest}")
        print(f"  wrote {preview_dir / f'arm_{name}.csv'}  (gitignored, WITH text)")

    write_text_retry(report_path, render_report(stats))
    write_text_retry(
        report_json_path, json.dumps(stats, indent=2, sort_keys=True) + "\n"
    )
    print(f"\n  wrote {report_path}")
    print(f"  wrote {report_json_path}  (counts and lengths only — committable)")
    print("\n  Reminder: the preview CSVs contain full source text. data/ is gitignored")
    print("  and must stay that way — committing the TRIVIA+ one breaches CC BY-NC-ND.")
    return stats


# ---------------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------------
def _main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--seed", type=int, default=SEED)
    parser.add_argument("--nei-keep", type=int, default=NEI_KEEP,
                        help="how many of ClimateCheck's 889 NEI pairs to keep "
                             "(design Option A keeps 80)")
    parser.add_argument("--scientific-path", default=str(SCIENTIFIC_ITEMS_PATH))
    parser.add_argument("--general-path", default=str(GENERAL_ITEMS_PATH))
    parser.add_argument("--preview-dir", default=str(PREVIEW_DIR))
    parser.add_argument("--report-path", default=str(REPORT_PATH))
    parser.add_argument("--report-json-path", default=str(REPORT_JSON_PATH))
    parser.add_argument("--triviaplus-path", default=str(DEFAULT_PARQUET))
    parser.add_argument("--force", action="store_true",
                        help="overwrite existing item files and reports")
    parser.add_argument("--dry-run", action="store_true",
                        help="report only; write nothing")
    args = parser.parse_args(argv)

    configure_console()
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(name)s: %(message)s")
    for noisy in ("httpx", "huggingface_hub", "urllib3", "filelock"):
        logging.getLogger(noisy).setLevel(logging.WARNING)

    # Refuse before anything loads, so the guard needs no network to fire.
    #
    # The reports are guarded too, and that is not tidiness. They record the item
    # paths and hashes of the build that produced them, so a redirected rebuild
    # (`--scientific-path <tmp>/…`) that still wrote the default report would leave a
    # committed report describing item files that are not on disk. That is why the
    # report paths are arguments too.
    scientific_path = Path(args.scientific_path)
    general_path = Path(args.general_path)
    report_path = Path(args.report_path)
    report_json_path = Path(args.report_json_path)
    # An exploratory draw may never be written to the frozen paths, and `--force`
    # must not buy its way past this. `--nei-keep 46 --force` would otherwise write
    # 1,214/2,548-item files over `items/items_arm_*.jsonl` **and rewrite both .sha256
    # sidecars to match** — internally consistent, passing every downstream integrity
    # check, while the design still says 1,248/2,550 at 9a3fc23e…/30bd3d0f….
    # The banner alone was advisory, and `--report-path` could redirect the one
    # on-disk trace elsewhere. Redirect the item paths instead.
    if not is_frozen_config(args.seed, args.nei_keep):
        frozen_targets = [
            p for p in (scientific_path, general_path, report_path, report_json_path)
            if p in (SCIENTIFIC_ITEMS_PATH, GENERAL_ITEMS_PATH,
                     REPORT_PATH, REPORT_JSON_PATH)
        ]
        if frozen_targets and not args.dry_run:
            print(f"\nREFUSING: seed={args.seed} / nei_keep={args.nei_keep} is NOT the "
                  f"configuration the matched-arms design describes "
                  f"({SEED} / {NEI_KEEP}), so this is an EXPLORATORY draw — and an")
            print("exploratory draw may not be written to the frozen paths:")
            for p in frozen_targets:
                print(f"    {p}")
            print("It would produce a different pair of arms, rewrite the .sha256")
            print("sidecars to match, and pass every downstream integrity check while")
            print("the design document still describes the frozen ones. --force does")
            print("NOT override this. Redirect the paths instead, e.g.")
            print("    --scientific-path scratch/sci.jsonl --general-path scratch/gen.jsonl \\")
            print("    --report-path scratch/report.md --report-json-path scratch/report.json")
            return 1

    existing = [
        p for p in (scientific_path, general_path, report_path, report_json_path)
        if p.exists()
    ]
    if existing and not args.force and not args.dry_run:
        print(f"\nREFUSING TO OVERWRITE {', '.join(str(p) for p in existing)}.")
        print("Item files are written once and hashed; regenerating one orphans every")
        print("cached response keyed on its items, and the sampling report names the")
        print("exact files it describes. Pass --force only if you have decided that is")
        print("what you want — and redirect --report-path too if you redirected the")
        print("item paths, or the committed report will describe files that moved.")
        return 1

    build_matched_arms(
        seed=args.seed,
        nei_keep=args.nei_keep,
        triviaplus_path=args.triviaplus_path,
        scientific_path=scientific_path,
        general_path=general_path,
        preview_dir=Path(args.preview_dir),
        report_path=report_path,
        report_json_path=report_json_path,
        write=not args.dry_run,
    )
    if args.dry_run:
        print("\n[dry run] nothing written")
    return 0


if __name__ == "__main__":
    raise SystemExit(_main())
