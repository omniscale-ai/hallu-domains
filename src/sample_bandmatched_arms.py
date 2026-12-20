"""Band-matched arms — a scientific and a general arm whose label mix matches band by band.

Why. When a detector's F1 falls in a longer length band, the fall can come from the
length, from the domain, or from a different mix of labels in that band. The matched arms
(``src.sample_matched_arms``) match the label mix only overall; here the three label shares
(supported, contradicted, not mentioned) match **inside every length band**, and in the longest band (20,000
characters and up) the document lengths match too, so a band-by-band comparison is not a
comparison of label mixes.

    scientific arm  ClimateCheck test (1,904 claim-abstract pairs)
                    + ClimateCheck train, 2026 portion (1,879 pairs; labels public 15 Dec 2025)
                    + TRIVIA+ CovidQA sentences
                    + MSumBench medical claims (summary sentences, PubMed Central articles)
    general arm     TRIVIA+ without CovidQA

Drops, applied before any matching (each asserted against the report it comes from):

* TRIVIA+ — the 29 ``supplementary`` sentences; then the de-duplication rule of
  ``src.dedup_arms`` on the full TRIVIA+ pool, keyed on (evidence, query, candidate): a group
  whose copies disagree on the gold label loses every copy, an agreeing group keeps its smallest
  ``item_id``. That rule's own 68-row list came from the matched arms, a subset; restricted to
  those rows, the same code reproduces it exactly, which the build asserts.
* MSumBench — the audit's Section 4 (six claims); then the sentences labelled unfaithful
  whose error type is "no error" (no class); then the de-duplication rule. A claim counts once, under
  the first rule that removes it.
* ClimateCheck — nothing.

Matching. Bands are the matched arms' six ``ARM_BANDS`` on ``evidence_chars``. The target label
shares are the general pool's own (TRIVIA+ without CovidQA, after the drops), computed here:

* Every band but the longest is one cell: every general item is kept, and the scientific
  arm takes as many items as it can hold at the general band's shares, split by largest
  remainder.
* ``>=20K`` is cut into 20,000-character steps (``LENGTH_STEPS``). In every step both arms
  take the general pool's shares for that step, and every step holds the same share of the
  band in both arms. A step one arm cannot fill — nothing in it, or a class the shares need
  missing — is merged with its neighbour until it can be matched, and every merge is
  recorded. Where keeping more items in one arm would cost items in the other, the split
  is chosen to make the arm comparison most precise: it minimises 1/n_scientific +
  1/n_general, to which the variance of a difference between the arms' scores is
  proportional.
* ``5K-12K`` and ``12K-20K`` are not cut into steps: the two bands are matched whole, like the
  shorter ones.

Inside every cell (arm x band or step x class) the items are drawn with seed 20260731 by
the matched arms' round-robin, one item per cluster before any cluster gives a second, the sources
pooled. Clusters: ClimateCheck by claim text, TRIVIA+ by response, MSumBench by document.

Every row is a verbatim loader row plus strata stamps: ``arm``, ``arm_band``, ``arm_step``
(the cell its labels were matched in), ``arm_source`` (``climatecheck_test``,
``climatecheck_train2026``, ``covidqa``, ``msumbench_medical``, ``triviaplus_general``) and
the de-duplication's ``dup_group_id`` / ``dup_copies_removed``. Item files carry no source text.

The item ids are the loaders' own, so they are shared with earlier runs: any run on these
files needs a fresh ``--cache-dir``, or it silently re-serves old answers.
``strata.arm`` is stamped, so ``run.py`` refuses ``--benchmark``/``--limit`` and
``report.py`` refuses ``--balanced`` on these files, as on the matched arms.

Adding a source later (CAP was considered and left out: it ships no paper text): write its
loader, add it to ``ARM_SOURCES``, ``ID_PATTERNS`` and ``source_of``, and its loading and
drops to ``prepare_sources``; the matching itself takes any pools and re-runs unchanged,
long-band steps and merges included. Expect every scientific count to move. CAP itself has
a projection, ``src.sample_bandmatched_arms_cap``, which writes a second
report and no item file: it runs ``match_sources`` over these pools plus CAP's, with a
``LabelScheme`` per cell (two labels where CAP is, three elsewhere). Every hook it uses
defaults to this build's own behaviour, and that build is pinned byte for byte by its tests.
``src.sample_bandmatched_arms_four`` writes CAP's version as item files: two labels in
``12K-20K`` and ``>=20K``, the general arm drawn on three there (``general_draw_scheme_for``).

    python -m src.sample_bandmatched_arms --dry-run       # build and check; write nothing
    python -m src.sample_bandmatched_arms                 # write both arms + the report
    python -m src.sample_bandmatched_arms --report-only   # re-check the arms, rewrite the report

This module makes no API call.
"""

from __future__ import annotations

import argparse
import contextlib
import copy
import json
import logging
import math
import random
import re
import statistics
import sys
from collections import Counter, defaultdict
from dataclasses import dataclass, field, replace
from pathlib import Path
from typing import Any, Callable, Final, Iterable, Iterator, Mapping, Sequence

from src.artifacts import (
    read_items,
    sha256_bytes,
    sidecar_path,
    verify_sha256,
    write_items,
    write_sha256,
    write_text_retry,
)
from src.dedup_arms import REMOVED_ROWS_PATH as D81_REMOVED_ROWS_PATH
from src.dedup_arms import dedup_key, plan_dedup
from src.loaders.climatecheck import load_climatecheck
from src.loaders.climatecheck_train2026 import (
    LABELS_PUBLIC_DATE,
    TRAIN2026_ID_PREFIX,
    load_climatecheck_train2026,
)
from src.loaders.msumbench import RELEASE_COMMIT, claim_item, load_msumbench_claims, section4_removals
from src.loaders.triviaplus import DEFAULT_PARQUET
from src.paths import BANDMATCHED_ARM_ITEMS, MATCHED_ARM_ITEMS
from src.sample_contamination_cc2026 import HF_REVISION, check_disjoint
from src.sample_matched_arms import (
    ARM_BAND_NAMES,
    ARM_BANDS,
    ARM_GENERAL,
    ARM_SCIENTIFIC,
    EXPECTED_CC_BAND_CLASS,
    EXPECTED_COVID_BAND_CLASS,
    EXPECTED_GENERAL_BAND_CLASS,
    LONG_BANDS,
    SHORT_BANDS,
    _draw_round_robin,
    _preflight_triviaplus,
    arm_band,
    largest_remainder,
)
from src.sample_pilot import _assert_nothing_fabricated
from src.schema import GOLD_3CLASS, Item, strip_text, validate_item

logger = logging.getLogger(__name__)

__all__ = [
    "ARM_SOURCES",
    "BandMatchError",
    "LENGTH_STEPS",
    "SEED",
    "apportion",
    "build",
    "choose_long_band",
    "feasible_counts",
    "plan_cells",
    "render_report",
]


class BandMatchError(RuntimeError):
    """The live data or the draw broke something this construction asserts. Never written past."""


# ---------------------------------------------------------------------------------------
# constants
# ---------------------------------------------------------------------------------------
SEED: Final[int] = 20260731
LABELS: Final[tuple[str, ...]] = GOLD_3CLASS


@dataclass(frozen=True)
class LabelScheme:
    """The labels a cell's shares are matched on, and how an item is read into one of them.

    This build matches every cell on the three classes (``THREE_CLASS``). The CAP projection
    (``src.sample_bandmatched_arms_cap``) matches the cells that hold a CAP answer on two
    classes, because CAP has only supported / not supported; ``plan_band`` takes that choice
    per cell as ``scheme_for``, and the plan carries it to the draw and the checks. A label
    outside the scheme stops the build: a record never drops out of a count silently.
    """

    name: str
    labels: tuple[str, ...]
    key: Callable[[Mapping[str, Any]], Any]

    def of(self, item: Mapping[str, Any]) -> str:
        label = self.key(item)
        if label not in self.labels:
            raise BandMatchError(f"{item['item_id']}: label {label!r} is not one of the "
                                 f"{self.name} labels {self.labels}")
        return label

    def count(self, items: Iterable[Mapping[str, Any]]) -> dict[str, int]:
        counts = Counter(self.of(i) for i in items)
        return {label: counts.get(label, 0) for label in self.labels}


THREE_CLASS: Final[LabelScheme] = LabelScheme("three-class", LABELS, lambda item: item["gold_3class"])

SCIENTIFIC_ITEMS_PATH: Final[Path] = BANDMATCHED_ARM_ITEMS["scientific"]
GENERAL_ITEMS_PATH: Final[Path] = BANDMATCHED_ARM_ITEMS["general"]
REPORT_PATH: Final[Path] = Path("structural_analysis/matched_arms/3-band-matched-arms.md")
ITEM_PATHS: Final[dict[str, Path]] = {ARM_SCIENTIFIC: SCIENTIFIC_ITEMS_PATH,
                                      ARM_GENERAL: GENERAL_ITEMS_PATH}

#: ``strata.arm_source`` value -> (arm, how the report names it). The order is the report's.
#: The matched arms use the same field with the value ``climatecheck`` for the test split;
#: here the test split and the train 2026 portion are told apart.
ARM_SOURCES: Final[dict[str, tuple[str, str]]] = {
    "climatecheck_test": (ARM_SCIENTIFIC, "ClimateCheck, test split"),
    "climatecheck_train2026": (ARM_SCIENTIFIC, "ClimateCheck, train 2026 portion"),
    "covidqa": (ARM_SCIENTIFIC, "TRIVIA+ CovidQA"),
    "msumbench_medical": (ARM_SCIENTIFIC, "MSumBench medical"),
    "triviaplus_general": (ARM_GENERAL, "TRIVIA+ without CovidQA"),
}
SCIENTIFIC_SOURCES: Final[tuple[str, ...]] = tuple(
    s for s, (arm, _) in ARM_SOURCES.items() if arm == ARM_SCIENTIFIC)

#: The bands cut into length steps, and their steps: the longest band only. Half-open and
#: low-inclusive, like the bands. Every band not listed here is one cell.
LENGTH_STEPS: Final[dict[str, tuple[tuple[str, int, int | None], ...]]] = {
    ">=20K": (("20K-40K", 20_000, 40_000), ("40K-60K", 40_000, 60_000),
              ("60K-80K", 60_000, 80_000), ("80K-100K", 80_000, 100_000),
              (">=100K", 100_000, None)),
}


def _assert_steps_partition_bands() -> None:
    """Every stepped band is cut into contiguous steps that start and end where it does."""
    bounds = {name: (lo, hi) for name, lo, hi in ARM_BANDS}
    unknown = set(LENGTH_STEPS) - set(bounds)
    if unknown:
        raise BandMatchError(f"length steps for bands that do not exist: {sorted(unknown)}")
    for band, steps in LENGTH_STEPS.items():
        lo, hi = bounds[band]
        if steps[0][1] != lo or steps[-1][2] != hi:
            raise BandMatchError(f"the steps of {band} do not span [{lo}, {hi})")
        for (_, _, a_hi), (_, b_lo, _) in zip(steps, steps[1:]):
            if a_hi != b_lo:
                raise BandMatchError(f"the steps of {band} leave a gap or overlap at {a_hi}/{b_lo}")


_assert_steps_partition_bands()

# --- the counts each source's report gives, asserted before any drop ---------------------
#: ClimateCheck train, 2026 portion (the train-2026 exposure pilot's sampling report): band -> pairs; and labels.
EXPECTED_TRAIN2026_BANDS: Final[dict[str, int]] = {
    "<1K": 228, "1K-2.5K": 1340, "2.5K-5K": 227, "5K-12K": 49, "12K-20K": 14, ">=20K": 21,
}
EXPECTED_TRAIN2026_LABELS: Final[dict[str, int]] = {
    "supported": 953, "contradicted": 210, "not_mentioned": 716,
}
#: TRIVIA+'s 29 ``supplementary`` sentences, by side: one is CovidQA's (resp2818's only
#: sentence), so CovidQA goes 154 -> 153 and the rest 3,404 -> 3,376.
EXPECTED_SUPPLEMENTARY: Final[dict[str, int]] = {"covidqa": 1, "triviaplus_general": 28}
#: The de-duplication's removal list, restricted to the arms it was computed on: (reason -> rows).
EXPECTED_D81_REMOVED: Final[dict[str, int]] = {"conflicting_gold": 11, "duplicate": 57}
#: The de-duplication rule on the full TRIVIA+ pool (after the ``supplementary`` drop), measured
#: when this module was built. Pinned so a drift stops the build: source -> (rows removed
#: as conflicting copies, rows removed as agreeing copies).
EXPECTED_TP_DEDUP: Final[dict[str, tuple[int, int]]] = {
    "covidqa": (0, 3), "triviaplus_general": (20, 71),
}
#: MSumBench drops, in order: rule -> claims it removes (each claim counted once).
EXPECTED_MSUMBENCH_DROPS: Final[dict[str, int]] = {
    "section4": 6, "no_class": 31, "dedup_conflict": 0, "dedup_duplicate": 0,
}
#: Label-0 sentences with error type "no error", on all 1,071 claims.
EXPECTED_MSUMBENCH_NO_CLASS_TOTAL: Final[int] = 32

#: A band or step with fewer items than this in an arm is flagged in the report.
THIN: Final[int] = 30

#: Each source's item-id pattern, as the report prints it and as every row must match it.
ID_PATTERNS: Final[dict[str, tuple[str, str]]] = {
    "climatecheck_test": ("climatecheck:test:claim<NNNN>:abs<NNNNNNN>",
                          r"climatecheck:test:claim\d{4}:abs\d{7}"),
    "climatecheck_train2026": ("climatecheck:train2026:claim<NNNN>:abs<NNNNNNN>",
                               r"climatecheck:train2026:claim\d{4}:abs\d{7}"),
    "covidqa": ("triviaplus:<split>:resp<NNNN>:sent<NN>",
                r"triviaplus:(train|valid|test):resp\d{4}:sent\d{2}"),
    "msumbench_medical": ("msumbench:pubmed:<PMC id>:<summarizer>:s<NN>",
                          r"msumbench:pubmed:PMC\d+:[a-z0-9-]+:s\d{2}"),
    "triviaplus_general": ("triviaplus:<split>:resp<NNNN>:sent<NN>",
                           r"triviaplus:(train|valid|test):resp\d{4}:sent\d{2}"),
}


# ---------------------------------------------------------------------------------------
# small helpers
# ---------------------------------------------------------------------------------------
def _k(n: int) -> str:
    """5000 -> "5K", 7500 -> "7.5K", 100000 -> "100K"."""
    return f"{n / 1000:g}K"


def span_name(lo: int, hi: int | None) -> str:
    """The name of a length range in the style of the band names."""
    return f">={_k(lo)}" if hi is None else f"{_k(lo)}-{_k(hi)}"


def source_of(item: Item) -> str:
    """Which ``ARM_SOURCES`` entry an item belongs to, read from its id and fields."""
    if item["benchmark"] == "climatecheck":
        if item["item_id"].startswith(TRAIN2026_ID_PREFIX):
            return "climatecheck_train2026"
        if item["item_id"].startswith("climatecheck:test:"):
            return "climatecheck_test"
        raise BandMatchError(f"{item['item_id']}: a ClimateCheck item from neither the test split nor train 2026")
    if item["benchmark"] == "triviaplus":
        return "covidqa" if item["strata"].get("src") == "covid" else "triviaplus_general"
    if item["benchmark"] == "msumbench":
        return "msumbench_medical"
    if item["benchmark"] == "cap":   # the CAP projection only; never in this build's pools
        return "cap_english"
    raise BandMatchError(f"{item['item_id']}: unknown benchmark {item['benchmark']!r}")


def _labels(items: Iterable[Item]) -> dict[str, int]:
    counts = Counter(i["gold_3class"] for i in items)
    return {label: counts.get(label, 0) for label in LABELS}


def _band_class(items: Sequence[Item]) -> dict[str, tuple[int, int, int]]:
    """band -> (supported, contradicted, not_mentioned), every band present."""
    out: dict[str, Counter] = {b: Counter() for b in ARM_BAND_NAMES}
    for item in items:
        out[arm_band(item["evidence_chars"])][item["gold_3class"]] += 1
    return {b: tuple(out[b].get(label, 0) for label in LABELS) for b in ARM_BAND_NAMES}  # type: ignore[misc]


def _check_matrix(what: str, actual: Mapping[str, Sequence[int]], expected: Mapping[str, Sequence[int]]) -> None:
    bad = {b: (tuple(expected[b]), tuple(actual[b])) for b in expected if tuple(actual[b]) != tuple(expected[b])}
    if bad:
        raise BandMatchError(
            f"{what} does not reproduce its report (band -> (supported, contradicted, not mentioned)): "
            f"{bad}. STOP — trust the data and report it; do not adjust the expectation."
        )


# ---------------------------------------------------------------------------------------
# apportionment and what a pool can hold
# ---------------------------------------------------------------------------------------
def apportion(total: int, weights: Mapping[str, int], order: Sequence[str]) -> dict[str, int]:
    """Largest-remainder (Hamilton) apportionment of ``total`` over ``weights``.

    The matched arms' ``largest_remainder`` with its tie rules, also for a ``total`` larger than the
    weights' sum: there the weights are scaled by a whole number, which leaves every share,
    every remainder's order and every tie-break unchanged (all are ratios of weights), so the
    seats are exactly Hamilton's. ``largest_remainder`` refuses ``total > sum`` only to stop a
    draw asking more of a pool than it holds; here the weights are target shares, not a pool.
    """
    pool = sum(weights.values())
    if pool <= 0:
        raise BandMatchError(f"cannot apportion {total} seats over empty weights {dict(weights)}")
    scale = max(1, -(-total // pool))
    if scale == 1:
        return largest_remainder(total, weights, order)
    return largest_remainder(total, {k: v * scale for k, v in weights.items()}, order)


@contextlib.contextmanager
def _quiet_ties() -> Iterator[None]:
    """Silence ``largest_remainder``'s tie warning while scanning many candidate sizes.

    Ties are broken by its fixed rule either way; the warning is meant for a draw, and a
    scan over every size would print hundreds that change nothing.
    """
    tie_logger = logging.getLogger("src.sample_matched_arms")
    level = tie_logger.level
    tie_logger.setLevel(logging.ERROR)
    try:
        yield
    finally:
        tie_logger.setLevel(level)


def feasible_counts(target: Mapping[str, int], available: Mapping[str, int],
                    labels: Sequence[str] = LABELS) -> list[int]:
    """Every arm size ``n`` (ascending) whose split by ``target``'s shares fits ``available``.

    Not a threshold. Largest remainder can hand a class one more seat at a smaller total
    (the remainders reorder), so a size can be infeasible below the largest feasible one:
    general mix (160, 48, 13) against a pool of (34, 6, 1) fits 23 and 26 but not 24 or 25.
    ``labels`` are the cell's (its ``LabelScheme``'s); the default is the three classes.
    """
    if sum(target.values()) == 0:
        return [0]
    out = []
    with _quiet_ties():
        for n in range(sum(available.values()) + 1):
            split = apportion(n, target, labels)
            if all(split[label] <= available.get(label, 0) for label in labels):
                out.append(n)
    return out


# ---------------------------------------------------------------------------------------
# cells: the bands, and the long bands' steps with their merges
# ---------------------------------------------------------------------------------------
@dataclass(frozen=True)
class Cell:
    """A length range inside one band in which the label shares are matched."""

    band: str
    lo: int
    hi: int | None
    steps: tuple[str, ...]  # the length steps it covers; () for a short band

    @property
    def name(self) -> str:
        return self.band if not self.steps else (self.steps[0] if len(self.steps) == 1
                                                 else span_name(self.lo, self.hi))

    def holds(self, n_chars: int) -> bool:
        return n_chars >= self.lo and (self.hi is None or n_chars < self.hi)


def _counts_in(cell: Cell, items: Sequence[Item], scheme: LabelScheme = THREE_CLASS) -> dict[str, int]:
    return scheme.count(i for i in items if cell.holds(i["evidence_chars"]))


#: Picks a cell's ``LabelScheme`` from the scientific pool's items in that cell.
SchemeFor = Callable[[Sequence[Item]], LabelScheme]


def _three_class(_: Sequence[Item]) -> LabelScheme:
    return THREE_CLASS


def scheme_of(cell: Cell, scientific: Sequence[Item], scheme_for: SchemeFor | None) -> LabelScheme:
    """The scheme a cell is matched on: three classes unless ``scheme_for`` says otherwise."""
    return (scheme_for or _three_class)([i for i in scientific if cell.holds(i["evidence_chars"])])


def why_unmatchable(general: Mapping[str, int], scientific: Mapping[str, int],
                    labels: Sequence[str] = LABELS) -> str | None:
    """Why a cell cannot be matched, or ``None`` if it can.

    The general pool's shares are the target, so the cell needs an item in both pools and,
    in the scientific pool, every class the general pool has there (``labels``: the cell's
    scheme's classes, three by default).
    """
    g, s = sum(general.values()), sum(scientific.values())
    if not g and not s:
        return "neither pool has an item there"
    if not g:
        return "the general pool has no item there"
    if not s:
        return "the scientific pool has no item there"
    missing = [label for label in labels if general[label] and not scientific[label]]
    if missing:
        return ("the scientific pool has no " + " or ".join(m.replace("_", "-") for m in missing)
                + " item there, which the general shares need")
    return None


def plan_cells(band: str, scientific: Sequence[Item], general: Sequence[Item], *,
               scheme_for: SchemeFor | None = None) -> tuple[list[Cell], list[dict[str, Any]]]:
    """The cells of one band, and every merge it took to make them matchable.

    A band without length steps is one cell, and it must be matchable as it stands: there is
    no neighbour to merge with, since cells never cross a band edge. A stepped band starts as
    its length steps; while any step cannot be matched, the longest such step is merged with
    its shorter neighbour (with its longer one if it is the band's first step), and the merge
    is recorded with its reason. Each cell, merged or not, is tested on its own scheme
    (``scheme_for``; three classes when it is not given).
    """
    def reason_for(c: Cell) -> str | None:
        scheme = scheme_of(c, scientific, scheme_for)
        return why_unmatchable(_counts_in(c, general, scheme), _counts_in(c, scientific, scheme), scheme.labels)

    lo, hi = next((lo, hi) for name, lo, hi in ARM_BANDS if name == band)
    if band not in LENGTH_STEPS:
        cell = Cell(band, lo, hi, ())
        reason = reason_for(cell)
        if reason:
            raise BandMatchError(f"band {band} cannot be matched: {reason}")
        return [cell], []
    cells = [Cell(band, s_lo, s_hi, (s_name,)) for s_name, s_lo, s_hi in LENGTH_STEPS[band]]
    merges: list[dict[str, Any]] = []
    while True:
        reasons = [reason_for(c) for c in cells]
        bad = [i for i, r in enumerate(reasons) if r]
        if not bad:
            return cells, merges
        i = bad[-1]
        if len(cells) == 1:
            raise BandMatchError(f"band {band} cannot be matched even whole: {reasons[0]}")
        j = i - 1 if i > 0 else i + 1
        a, b = sorted((i, j))
        merged = Cell(band, cells[a].lo, cells[b].hi, cells[a].steps + cells[b].steps)
        merges.append({"band": band, "step": cells[i].name, "reason": reasons[i],
                       "merged_with": cells[j].name, "into": merged.name})
        cells[a:b + 1] = [merged]


# ---------------------------------------------------------------------------------------
# choosing how many items each arm keeps
# ---------------------------------------------------------------------------------------
def _max_total(weights: Sequence[int], fits: Sequence[Any], upper: int) -> tuple[int, list[int]]:
    """The largest N <= ``upper`` whose split of N by ``weights`` fits every cell, and the split.

    ``fits[t]`` is either an int (the cell holds at most that many) or a set of the sizes
    the cell can hold.
    """
    keys = [str(t) for t in range(len(weights))]
    w = dict(zip(keys, weights))
    with _quiet_ties():
        for n in range(upper, -1, -1):
            split = apportion(n, w, keys)
            counts = [split[k] for k in keys]
            if all((c <= f) if isinstance(f, int) else (c in f) for c, f in zip(counts, fits)):
                return n, counts
    raise BandMatchError("no arm size fits — not even zero")  # pragma: no cover - 0 always fits


def choose_long_band(general_sizes: Sequence[int], scientific_feasible: Sequence[Sequence[int]]) -> dict[str, Any]:
    """Split a long band's cells between the arms so the step shares agree.

    ``general_sizes[t]`` is the general pool in cell t (any size up to it keeps the general
    shares exactly). ``scientific_feasible[t]`` lists the sizes the scientific pool can hold
    there at those shares; its maximum is the cell's capacity S_t.

    Both arms must give cell t the same share w_t of the band. With x_t the general arm's
    count, the scientific arm's is lambda * x_t, and x_t = min(G_t, S_t / lambda). The
    quantity to minimise, 1/N_gen + 1/N_sci, is monotone between the breakpoints
    lambda_j = S_j / G_j, so the best split sits at one of them. At breakpoint j the shares
    are proportional to W_t = min(G_t * S_j, S_t * G_j) — whole numbers, so each arm's cell
    counts are the largest-remainder split of its total by W, the total being the largest
    one every cell can hold. Ties go to more items kept, then to the earlier breakpoint.
    """
    G = list(general_sizes)
    feas = [set(f) for f in scientific_feasible]
    S = [max(f) for f in feas]
    if any(g <= 0 for g in G) or any(s <= 0 for s in S):
        raise BandMatchError(f"an unmatchable cell reached the split: general {G}, scientific capacity {S}")
    candidates = []
    for j in range(len(G)):
        W = [min(G[t] * S[j], S[t] * G[j]) for t in range(len(G))]
        n_gen, gen_counts = _max_total(W, G, sum(G))
        n_sci, sci_counts = _max_total(W, feas, sum(S))
        candidates.append({
            "breakpoint": j, "weights": W, "n_general": n_gen, "n_scientific": n_sci,
            "general": gen_counts, "scientific": sci_counts,
            "objective": (1 / n_gen + 1 / n_sci) if n_gen and n_sci else math.inf,
        })
    best = min(candidates, key=lambda c: (c["objective"], -(c["n_general"] + c["n_scientific"]), c["breakpoint"]))
    alt_total = max(candidates, key=lambda c: (c["n_general"] + c["n_scientific"], -c["breakpoint"]))
    return {"chosen": best, "candidates": candidates, "max_total": alt_total,
            "general_capacity": G, "scientific_capacity": S}


# ---------------------------------------------------------------------------------------
# the sources and their drops
# ---------------------------------------------------------------------------------------
@dataclass
class SourcePool:
    """One source: what it released, each drop in order, and the pool left for matching."""

    name: str
    released: Counter                               # label (None = no class) -> count
    drops: list[dict[str, Any]] = field(default_factory=list)  # {"rule", "removed": Counter, "ids"}
    pool: list[Item] = field(default_factory=list)  # after the drops, with text
    population: list[Item] = field(default_factory=list)  # the loader rows the pool came from

    def left_after(self, k: int) -> Counter:
        left = Counter(self.released)
        for step in self.drops[: k + 1]:
            left.subtract(step["removed"])
        return +left


def _provisional(item: Item, arm: str) -> dict[str, Any]:
    """A copy carrying the two strata ``plan_dedup`` reads — never written anywhere."""
    out = copy.deepcopy(item)
    out["strata"] = {**item["strata"], "arm": arm, "arm_band": arm_band(item["evidence_chars"])}
    return out


def prepare_climatecheck() -> tuple[SourcePool, SourcePool, dict[str, Any]]:
    """The test split and the train 2026 portion, both read at the pinned Hub revision."""
    test = load_climatecheck(with_text=True, revision=HF_REVISION)
    train = load_climatecheck_train2026(with_text=True, revision=HF_REVISION)
    _check_matrix("ClimateCheck test", _band_class(test), EXPECTED_CC_BAND_CLASS)
    bands = {b: sum(v) for b, v in _band_class(train).items()}
    if bands != EXPECTED_TRAIN2026_BANDS or _labels(train) != EXPECTED_TRAIN2026_LABELS:
        raise BandMatchError(
            f"ClimateCheck train 2026 is {bands} / {_labels(train)}; its report says "
            f"{EXPECTED_TRAIN2026_BANDS} / {EXPECTED_TRAIN2026_LABELS}. STOP and report."
        )
    disjoint = check_disjoint(train, test, "the test split")
    if {i["cluster_id"] for i in train} & {i["cluster_id"] for i in test}:
        raise BandMatchError("a ClimateCheck cluster id is shared by the test split and train 2026")
    # Exact copies are not removed from ClimateCheck (only TRIVIA+ and MSumBench are
    # de-duplicated); counted so the report can say whether any exist.
    keys = Counter(dedup_key(i) for i in test + train)
    facts = {
        "disjoint": disjoint,
        "exact_copy_rows": sum(n for n in keys.values() if n > 1),
        "hf_revision": HF_REVISION,
    }
    pools = []
    for name, items in (("climatecheck_test", test), ("climatecheck_train2026", train)):
        pools.append(SourcePool(name, Counter(i["gold_3class"] for i in items),
                                pool=list(items), population=list(items)))
    return pools[0], pools[1], facts


def _d81_arm_rows() -> tuple[set[str], dict[str, str]]:
    """The TRIVIA+ ids of the matched arms and the de-duplication's removal list (id -> reason)."""
    if not verify_sha256(D81_REMOVED_ROWS_PATH):
        raise BandMatchError(f"{D81_REMOVED_ROWS_PATH} does not match its .sha256 sidecar")
    removed = {r["item_id"]: r["reason"] for r in read_items(D81_REMOVED_ROWS_PATH)}
    arm_ids: set[str] = set(removed)
    for path in MATCHED_ARM_ITEMS.values():
        if not verify_sha256(path):
            raise BandMatchError(f"{path} does not match its .sha256 sidecar")
        arm_ids |= {r["item_id"] for r in read_items(path)}
    return {i for i in arm_ids if i.startswith("triviaplus:")}, removed


def prepare_triviaplus(path: Path | str = DEFAULT_PARQUET) -> tuple[list[Item], list[Item], dict[str, Any]]:
    """TRIVIA+ after the ``supplementary`` drop, split into CovidQA and the rest, checked.

    Returns the two post-``supplementary`` lists (de-duplication runs later, jointly with
    MSumBench, so the build has one group numbering), the unfiltered rows, and the counts.
    """
    unfiltered, dropped = _preflight_triviaplus(path)   # 3,558 / 3,529 / 29; CovidQA 153 over 138
    supp = Counter(source_of(i) for i in unfiltered if i["strata"]["is_supplementary"])
    if dict(supp) != EXPECTED_SUPPLEMENTARY:
        raise BandMatchError(f"`supplementary` by side is {dict(supp)}, expected {EXPECTED_SUPPLEMENTARY}")
    covid = [i for i in dropped if source_of(i) == "covidqa"]
    general = [i for i in dropped if source_of(i) == "triviaplus_general"]
    _check_matrix("TRIVIA+ CovidQA", _band_class(covid), EXPECTED_COVID_BAND_CLASS)
    _check_matrix("TRIVIA+ without CovidQA", _band_class(general), EXPECTED_GENERAL_BAND_CLASS)

    # The de-duplication rule, restricted to the rows it was run on, must give its own list.
    arm_ids, d81 = _d81_arm_rows()
    subset = [_provisional(i, ARM_SCIENTIFIC if source_of(i) == "covidqa" else ARM_GENERAL)
              for i in dropped if i["item_id"] in arm_ids]
    if len(subset) != len(arm_ids):
        raise BandMatchError(f"{len(arm_ids) - len(subset)} matched-arm row(s) are not TRIVIA+ rows after the drop")
    replay = {r["item_id"]: r["reason"] for r in plan_dedup(subset)["removed"]}
    if replay != d81 or dict(Counter(d81.values())) != EXPECTED_D81_REMOVED:
        raise BandMatchError(
            f"The de-duplication rule, re-run on the matched-arm rows, removes {dict(Counter(replay.values()))} "
            f"rows, not its recorded {dict(Counter(d81.values()))} (or the two lists differ). STOP."
        )
    return covid, general, {"unfiltered": unfiltered, "supplementary": dict(supp)}


def prepare_msumbench() -> tuple[list[Item], dict[str, Any]]:
    """MSumBench medical after the audit's Section 4 and the no-class sentences.

    Returns the items left for the de-duplication (all have a class) and the per-rule record.
    """
    claims = load_msumbench_claims()   # 1,071 claims; Table 2 and Table 8 asserted inside
    groups = section4_removals([(c.doc_id, c.summarizer, c.text, c.fv_label) for c in claims])
    rule1 = sorted(set(groups["repeats"]) | set(groups["fragments"]))
    no_class = [i for i, c in enumerate(claims) if c.gold_3class is None]
    if len(no_class) != EXPECTED_MSUMBENCH_NO_CLASS_TOTAL:
        raise BandMatchError(f"{len(no_class)} claims have no class, expected {EXPECTED_MSUMBENCH_NO_CLASS_TOTAL}")
    in_rule1 = set(rule1)
    rule2 = [i for i in no_class if i not in in_rule1]
    gone = in_rule1 | set(rule2)
    left = [claim_item(c) for i, c in enumerate(claims) if i not in gone]
    record = {
        "claims": claims,
        "released": Counter(c.gold_3class for c in claims),
        "section4": [claims[i] for i in rule1],
        "section4_groups": {k: len(v) for k, v in groups.items()},
        "no_class": [claims[i] for i in rule2],
        "no_class_already_in_section4": len(set(no_class) & set(rule1)),
        "label_error_pairs": Counter((c.fv_label, c.fv_error_type) for c in claims),
        "population": [claim_item(c) for c in claims if c.gold_3class is not None],
    }
    return left, record


def prepare_sources(triviaplus_path: Path | str = DEFAULT_PARQUET) -> tuple[dict[str, SourcePool], dict[str, Any]]:
    """Load, check and drop, source by source. Returns the pools and the facts behind them."""
    cc_test, cc_train, cc_facts = prepare_climatecheck()
    covid, general, tp_facts = prepare_triviaplus(triviaplus_path)
    ms_left, ms_record = prepare_msumbench()

    # The de-duplication rule over TRIVIA+ (all of it) and MSumBench, in one call so that every
    # group in the build has its own number. Its key holds the document, so no group can
    # span the two benchmarks (plan_dedup refuses one that does).
    candidates = ([_provisional(i, ARM_SCIENTIFIC) for i in covid]
                  + [_provisional(i, ARM_GENERAL) for i in general]
                  + [_provisional(i, ARM_SCIENTIFIC) for i in ms_left])
    plan = plan_dedup(candidates)
    removed_by: dict[str, dict[str, list[dict[str, Any]]]] = defaultdict(lambda: defaultdict(list))
    tp_by_id = {i["item_id"]: i for i in covid + general + ms_left}
    for row in plan["removed"]:
        removed_by[source_of(tp_by_id[row["item_id"]])][row["reason"]].append(row)

    pools: dict[str, SourcePool] = {"climatecheck_test": cc_test, "climatecheck_train2026": cc_train}
    unfiltered = tp_facts["unfiltered"]
    for name, rows in (("covidqa", covid), ("triviaplus_general", general)):
        released = [i for i in unfiltered if source_of(i) == name]
        supp = [i for i in released if i["strata"]["is_supplementary"]]
        pool = SourcePool(name, Counter(i["gold_3class"] for i in released), population=released)
        pool.drops.append({"rule": "supplementary", "removed": Counter(i["gold_3class"] for i in supp),
                           "ids": sorted(i["item_id"] for i in supp)})
        for rule, reason in (("dedup_conflict", "conflicting_gold"), ("dedup_duplicate", "duplicate")):
            gone = removed_by[name][reason]
            pool.drops.append({"rule": rule, "removed": Counter(r["gold_3class"] for r in gone),
                               "ids": sorted(r["item_id"] for r in gone)})
        got = (len(removed_by[name]["conflicting_gold"]), len(removed_by[name]["duplicate"]))
        if got != EXPECTED_TP_DEDUP[name]:
            raise BandMatchError(f"{name}: the de-duplication rule on the full pool removes {got}, expected "
                                 f"{EXPECTED_TP_DEDUP[name]} (conflicting, duplicate). STOP.")
        pool.pool = [i for i in rows if i["item_id"] in plan["keep"]]
        pools[name] = pool

    ms = SourcePool("msumbench_medical", ms_record["released"], population=ms_record["population"])
    ms.drops.append({"rule": "section4", "removed": Counter(c.gold_3class for c in ms_record["section4"]),
                     "ids": sorted(c.item_id for c in ms_record["section4"])})
    ms.drops.append({"rule": "no_class", "removed": Counter(c.gold_3class for c in ms_record["no_class"]),
                     "ids": sorted(c.item_id for c in ms_record["no_class"])})
    for rule, reason in (("dedup_conflict", "conflicting_gold"), ("dedup_duplicate", "duplicate")):
        gone = removed_by["msumbench_medical"][reason]
        ms.drops.append({"rule": rule, "removed": Counter(r["gold_3class"] for r in gone),
                         "ids": sorted(r["item_id"] for r in gone)})
    got = {step["rule"]: sum(step["removed"].values()) for step in ms.drops}
    if got != EXPECTED_MSUMBENCH_DROPS:
        raise BandMatchError(f"MSumBench drops are {got}, expected {EXPECTED_MSUMBENCH_DROPS}. STOP.")
    ms.pool = [i for i in ms_left if i["item_id"] in plan["keep"]]
    pools["msumbench_medical"] = ms

    for pool in pools.values():   # every pool closes: released - every drop = what is left
        if pool.left_after(len(pool.drops) - 1) != Counter(i["gold_3class"] for i in pool.pool):
            raise BandMatchError(f"{pool.name}: released minus the drops does not equal the pool")

    facts = {
        "climatecheck": cc_facts,
        "dedup_plan": plan,
        "msumbench": {k: ms_record[k] for k in ("section4_groups", "no_class_already_in_section4",
                                                "label_error_pairs")},
        "msumbench_release": RELEASE_COMMIT,
    }
    return {name: pools[name] for name in ARM_SOURCES}, facts


# ---------------------------------------------------------------------------------------
# matching one band
# ---------------------------------------------------------------------------------------
@dataclass
class BandPlan:
    """How many items of each class each arm takes in each cell of one band."""

    band: str
    cells: list[Cell]
    merges: list[dict[str, Any]]
    pool: dict[str, dict[str, dict[str, int]]]      # arm -> cell -> label -> pool count
    capacity: dict[str, dict[str, int]]              # arm -> cell -> most it can hold at the shares
    take: dict[str, dict[str, dict[str, int]]]       # arm -> cell -> label -> items taken
    without_length: dict[str, dict[str, dict[str, int]]]  # the same with no length match
    weights: list[int] | None = None                 # the step shares both arms follow
    choice: dict[str, Any] | None = None
    schemes: dict[str, LabelScheme] = field(default_factory=dict)  # cell -> its labels (default three)
    #: arm -> cell -> {"scheme", "pool", "take", "without_length"} for a cell that arm draws on
    #: finer labels than the cell is matched on (``general_draw_scheme_for``). Empty by default.
    draw: dict[str, dict[str, dict[str, Any]]] = field(default_factory=dict)

    def scheme(self, cell: str) -> LabelScheme:
        return self.schemes.get(cell, THREE_CLASS)

    def for_draw(self, arm: str) -> "BandPlan":
        """The plan ``draw_arm`` reads for ``arm``: this one, or, where the arm draws a cell on finer
        labels, a copy whose scheme and counts for that cell are the finer ones. The coarse
        ``take`` stays the sum of the finer one, so ``check_arms`` reads both."""
        finer = self.draw.get(arm)
        if not finer:
            return self
        return replace(
            self,
            schemes={**self.schemes, **{n: d["scheme"] for n, d in finer.items()}},
            take={**self.take, arm: {**self.take[arm], **{n: dict(d["take"]) for n, d in finer.items()}}},
            without_length={**self.without_length,
                            arm: {**self.without_length[arm],
                                  **{n: dict(d["without_length"]) for n, d in finer.items()}}},
        )


#: Given a cell's ``LabelScheme``, the finer scheme the general arm draws that cell on, or None to
#: draw it on the cell's own.
DrawSchemeFor = Callable[[LabelScheme], "LabelScheme | None"]


def _coarsening(items: Sequence[Item], finer: LabelScheme, coarse: LabelScheme) -> dict[str, str]:
    """How ``finer``'s labels fold into ``coarse``'s, read off ``items``: each finer label must fold
    into one coarse label, or the build stops."""
    out: dict[str, str] = {}
    for item in items:
        f, c = finer.of(item), coarse.of(item)
        if out.setdefault(f, c) != c:
            raise BandMatchError(f"the {finer.name} label {f!r} folds into both {out[f]!r} and {c!r}")
    return out


def _coarsen(counts: Mapping[str, int], coarsening: Mapping[str, str], labels: Sequence[str]) -> dict[str, int]:
    out = {label: 0 for label in labels}
    for label, n in counts.items():
        if n:
            out[coarsening[label]] += n
    return out


def plan_band(band: str, scientific: Sequence[Item], general: Sequence[Item], *,
              scheme_for: SchemeFor | None = None,
              general_draw_scheme_for: DrawSchemeFor | None = None) -> BandPlan:
    """The cell counts for one band. ``scientific``/``general`` are the arms' pools.

    Every cell is matched on its own ``LabelScheme`` (``scheme_for``, read off the scientific
    pool in the cell; three classes when it is not given): its labels are the ones counted,
    apportioned and drawn.

    ``general_draw_scheme_for`` lets the general arm draw a cell on finer labels than the
    cell is matched on (three where the cell is matched on two), at its own pool's shares of those
    labels, so its split inside the coarse labels stays its pool's, within rounding. Only the general
    arm can: its target is its pool, so any size up to the pool fits the finer shares too, and the
    split between the arms (``choose_long_band``) does not change. Its coarse ``take`` becomes the
    sum of the finer one, which is within rounding of the coarse target as well. Not given (the
    default), nothing here changes.
    """
    cells, merges = plan_cells(band, scientific, general, scheme_for=scheme_for)
    names = [c.name for c in cells]
    schemes = {c.name: scheme_of(c, scientific, scheme_for) for c in cells}
    pool = {ARM_GENERAL: {c.name: _counts_in(c, general, schemes[c.name]) for c in cells},
            ARM_SCIENTIFIC: {c.name: _counts_in(c, scientific, schemes[c.name]) for c in cells}}
    target = pool[ARM_GENERAL]   # the general pool's own shares are the target everywhere
    feasible = {n: feasible_counts(target[n], pool[ARM_SCIENTIFIC][n], schemes[n].labels) for n in names}
    capacity = {ARM_GENERAL: {n: sum(target[n].values()) for n in names},
                ARM_SCIENTIFIC: {n: max(feasible[n]) for n in names}}
    weights = choice = None
    if band not in LENGTH_STEPS:
        totals = {ARM_GENERAL: dict(capacity[ARM_GENERAL]), ARM_SCIENTIFIC: dict(capacity[ARM_SCIENTIFIC])}
    else:
        choice = choose_long_band([capacity[ARM_GENERAL][n] for n in names], [feasible[n] for n in names])
        weights = choice["chosen"]["weights"]
        totals = {ARM_GENERAL: dict(zip(names, choice["chosen"]["general"])),
                  ARM_SCIENTIFIC: dict(zip(names, choice["chosen"]["scientific"]))}
    empty = [(arm, n) for arm in totals for n in names if totals[arm][n] == 0]
    if empty:
        raise BandMatchError(f"{band}: the split leaves {empty} without an item — that step is not matched")
    take = {arm: {n: apportion(totals[arm][n], target[n], schemes[n].labels) for n in names} for arm in totals}
    without = {arm: {n: apportion(capacity[arm][n], target[n], schemes[n].labels) for n in names}
               for arm in totals}
    draw: dict[str, dict[str, dict[str, Any]]] = {}
    for c in (cells if general_draw_scheme_for is not None else []):
        finer = general_draw_scheme_for(schemes[c.name])
        if finer is None or finer is schemes[c.name]:
            continue
        in_cell = [i for i in general if c.holds(i["evidence_chars"])]
        folds = _coarsening(in_cell, finer, schemes[c.name])
        f_pool = finer.count(in_cell)
        f_take = apportion(totals[ARM_GENERAL][c.name], f_pool, finer.labels)
        f_free = apportion(capacity[ARM_GENERAL][c.name], f_pool, finer.labels)
        take[ARM_GENERAL][c.name] = _coarsen(f_take, folds, schemes[c.name].labels)
        without[ARM_GENERAL][c.name] = _coarsen(f_free, folds, schemes[c.name].labels)
        draw.setdefault(ARM_GENERAL, {})[c.name] = {"scheme": finer, "pool": f_pool, "take": f_take,
                                                    "without_length": f_free}
    for arm in take:   # nothing asks a pool for more than it holds
        for n in names:
            short = {label: (take[arm][n][label], pool[arm][n][label]) for label in schemes[n].labels
                     if take[arm][n][label] > pool[arm][n][label]}
            if short:
                raise BandMatchError(f"{arm} {band}/{n} asks more than the pool holds: {short}")
    for arm, by_cell in draw.items():   # nor does a finer draw
        for n, d in by_cell.items():
            short = {label: (d["take"][label], d["pool"][label]) for label in d["scheme"].labels
                     if d["take"][label] > d["pool"][label]}
            if short:
                raise BandMatchError(f"{arm} {band}/{n} asks more than the pool holds on "
                                     f"{d['scheme'].name} labels: {short}")
    return BandPlan(band, cells, merges, pool, capacity, take, without, weights, choice, schemes, draw)


def shared_documents(items: Sequence[Item]) -> dict[str, dict[str, int]]:
    """Per band: rows whose document also sits under another cluster in the same arm.

    Clusters follow the claim (ClimateCheck), the response (TRIVIA+) or the document
    (MSumBench). A ClimateCheck abstract paired with several claims, or a TRIVIA+ article
    answered by several models, links rows the cluster bootstrap treats as independent.
    Counted on the text, before it is stripped; reported, not acted on.
    """
    clusters_of: dict[str, set[str]] = defaultdict(set)
    for i in items:
        clusters_of[sha256_bytes(i["evidence"].encode("utf-8"))].add(i["cluster_id"])
    out: dict[str, dict[str, int]] = {b: {"rows": 0, "shared": 0} for b in ARM_BAND_NAMES}
    for i in items:
        cell = out[arm_band(i["evidence_chars"])]
        cell["rows"] += 1
        cell["shared"] += len(clusters_of[sha256_bytes(i["evidence"].encode("utf-8"))]) > 1
    return out


# ---------------------------------------------------------------------------------------
# drawing, stamping, checking
# ---------------------------------------------------------------------------------------
def _cell_rng(arm: str, band: str, cell: str, label: str) -> random.Random:
    """One generator per (arm, cell, class), seeded on its name: a draw depends only on the
    seed, the data and the cluster spread so far, never on dict order."""
    return random.Random(f"{SEED}|bandmatched|{arm}|{band}|{cell}|{label}")


def draw_arm(arm: str, plans: Sequence[BandPlan], pool: Sequence[Item]) -> tuple[list[tuple[Item, Cell]], dict[str, Any]]:
    """Draw every cell of one arm by the matched arms' round-robin, one cluster counter for the whole arm.

    Returns the kept items with their cells, and per (band, source) how many items were
    lost to the label match and to the length match. The draw order of a cell is computed
    as far as the larger of "kept" and "kept without the length match", so the items the
    length match costs are exactly the ones between those two points of one ordering.
    """
    used: Counter = Counter()
    kept: list[tuple[Item, Cell]] = []
    lost: dict[tuple[str, str], Counter] = defaultdict(Counter)
    for plan in plans:
        band_items = [i for i in pool if arm_band(i["evidence_chars"]) == plan.band]
        for cell in plan.cells:
            in_cell = [i for i in band_items if cell.holds(i["evidence_chars"])]
            scheme = plan.scheme(cell.name)
            for label in scheme.labels:
                candidates = sorted((i for i in in_cell if scheme.of(i) == label), key=lambda i: i["item_id"])
                n_take = plan.take[arm][cell.name][label]
                n_free = plan.without_length[arm][cell.name][label]
                need = max(n_take, n_free)
                order = (_draw_round_robin(candidates, need, _cell_rng(arm, plan.band, cell.name, label),
                                           used=Counter(used)) if need else [])
                if len(order) != need:
                    raise BandMatchError(f"{arm} {plan.band}/{cell.name}/{label}: drew {len(order)} of {need}")
                taken = order[:n_take]
                for item in taken:
                    used[item["cluster_id"]] += 1
                    kept.append((item, cell))
                for item in candidates:
                    lost[(plan.band, source_of(item))]["pool"] += 1
                for item in order[:n_free]:
                    lost[(plan.band, source_of(item))]["without_length"] += 1
                for item in taken:
                    lost[(plan.band, source_of(item))]["kept"] += 1
    accounting = {}
    for (band, source), c in sorted(lost.items()):
        accounting[(band, source)] = {
            "pool": c["pool"], "kept": c["kept"],
            "lost_to_labels": c["pool"] - c["without_length"],
            "lost_to_length": c["without_length"] - c["kept"],
        }
    return kept, accounting


_STAMPS: Final[tuple[str, ...]] = ("arm", "arm_band", "arm_step", "arm_source",
                                   "dup_group_id", "dup_copies_removed")


def stamp(item: Item, arm: str, cell: Cell, dup: tuple[str | None, int], *,
          validate_two_class: Callable[[dict[str, Any]], None] | None = None) -> Item:
    """A copy of a loader row with the strata this construction adds — nothing else changes.

    An item is checked by ``validate_item``. A record without a three-class label (a CAP
    answer, in the CAP projection) is not an item; it is checked by ``validate_two_class``,
    and refused when none is given, so it can never reach this build's arms.
    """
    clash = set(_STAMPS) & set(item["strata"])
    if clash:
        raise BandMatchError(f"{item['item_id']}: the loader already sets {sorted(clash)}")
    out = dict(item)
    out["strata"] = {**item["strata"], "arm": arm, "arm_band": cell.band, "arm_step": cell.name,
                     "arm_source": source_of(item), "dup_group_id": dup[0], "dup_copies_removed": dup[1]}
    if out["gold_3class"] is not None:
        validate_item(out)
    elif validate_two_class is None:
        raise BandMatchError(f"{item['item_id']}: a record without a three-class label reached the build")
    else:
        validate_two_class(out)
    return out  # type: ignore[return-value]


def _within_rounding(counts: Mapping[str, int], weights: Mapping[str, int]) -> bool:
    """Is every count less than one item away from its exact share? (Integer arithmetic.)"""
    n, pool = sum(counts.values()), sum(weights.values())
    return all(abs(counts[k] * pool - n * weights[k]) < pool for k in weights)


def check_arms(arms: Mapping[str, Sequence[Item]], plans: Sequence[BandPlan], *,
               sources: Mapping[str, tuple[str, str]] = ARM_SOURCES,
               id_patterns: Mapping[str, tuple[str, str]] = ID_PATTERNS) -> None:
    """Every invariant the construction promises, on the stamped rows. Raises on the first.

    Each cell is counted on its plan's ``LabelScheme``; ``sources``/``id_patterns`` default to
    this build's five sources (the CAP projection passes its six).
    """
    ids = {arm: [i["item_id"] for i in rows] for arm, rows in arms.items()}
    for arm, arm_ids in ids.items():
        if len(set(arm_ids)) != len(arm_ids):
            raise BandMatchError(f"an item_id repeats in the {arm} arm")
    if set(ids[ARM_SCIENTIFIC]) & set(ids[ARM_GENERAL]):
        raise BandMatchError("an item sits in both arms")
    for arm, rows in arms.items():
        for r in rows:
            s = r["strata"]
            if not re.fullmatch(id_patterns[s["arm_source"]][1], r["item_id"]):
                raise BandMatchError(f"{r['item_id']} does not match its source's id pattern")
            if sources[s["arm_source"]][0] != arm or s["arm"] != arm:
                raise BandMatchError(f"{r['item_id']} is stamped {s['arm']}/{s['arm_source']} in the {arm} arm")
            if s["arm_band"] != arm_band(r["evidence_chars"]) or s["arm_source"] != source_of(r):
                raise BandMatchError(f"{r['item_id']}: a stamp disagrees with the row")
            if any(r[f] is not None for f in ("evidence", "query", "candidate")):
                raise BandMatchError(f"{r['item_id']} carries source text")
    general = arms[ARM_GENERAL]
    if any(r["strata"].get("src") == "covid" for r in general):
        raise BandMatchError("CovidQA leaked into the general arm")
    if any(r["strata"].get("is_supplementary") for r in arms[ARM_SCIENTIFIC] + list(general)):
        raise BandMatchError("a `supplementary` sentence leaked into an arm")

    for plan in plans:
        names = [c.name for c in plan.cells]
        for arm, rows in arms.items():
            got = {n: plan.scheme(n).count(r for r in rows if r["strata"]["arm_band"] == plan.band
                                           and r["strata"]["arm_step"] == n) for n in names}
            for n in names:   # the labels: the planned split, within rounding of the target
                if got[n] != plan.take[arm][n]:
                    raise BandMatchError(f"{arm} {plan.band}/{n}: drew {got[n]}, planned {plan.take[arm][n]}")
                if not _within_rounding(got[n], plan.pool[ARM_GENERAL][n]):
                    raise BandMatchError(f"{arm} {plan.band}/{n}: label shares are not within rounding")
            if plan.weights is not None:   # the step shares, within rounding of the common weights
                sizes = {n: sum(got[n].values()) for n in names}
                if not _within_rounding(sizes, dict(zip(names, plan.weights))):
                    raise BandMatchError(f"{arm} {plan.band}: step shares are not within rounding")
            if plan.band not in LENGTH_STEPS and arm == ARM_GENERAL:
                if got[plan.band] != plan.pool[ARM_GENERAL][plan.band]:
                    raise BandMatchError(f"the general arm does not keep every item of {plan.band}")
        for arm, by_cell in plan.draw.items():   # a cell an arm drew on finer labels
            for n, d in by_cell.items():
                got_f = d["scheme"].count(r for r in arms[arm] if r["strata"]["arm_band"] == plan.band
                                          and r["strata"]["arm_step"] == n)
                if got_f != d["take"]:
                    raise BandMatchError(f"{arm} {plan.band}/{n}: drew {got_f} on {d['scheme'].name} labels, "
                                         f"planned {d['take']}")
                if not _within_rounding(got_f, d["pool"]):
                    raise BandMatchError(f"{arm} {plan.band}/{n}: {d['scheme'].name} shares are not within "
                                         "rounding of its pool's")


# ---------------------------------------------------------------------------------------
# the build
# ---------------------------------------------------------------------------------------
def build(triviaplus_path: Path | str = DEFAULT_PARQUET) -> dict[str, Any]:
    """Load, drop, match, draw, stamp and check. Returns the two arms (text stripped) and
    everything the report needs. Writes nothing."""
    pools, facts = prepare_sources(triviaplus_path)
    return match_sources(pools, facts)


def match_sources(pools: Mapping[str, SourcePool], facts: dict[str, Any], *,
                  sources: Mapping[str, tuple[str, str]] = ARM_SOURCES,
                  scheme_for: SchemeFor | None = None,
                  validate_two_class: Callable[[dict[str, Any]], None] | None = None,
                  id_patterns: Mapping[str, tuple[str, str]] = ID_PATTERNS,
                  general_draw_scheme_for: DrawSchemeFor | None = None) -> dict[str, Any]:
    """Match, draw, stamp and check prepared pools; ``build`` is this over ``prepare_sources``.

    The keyword arguments exist for the CAP projection (``src.sample_bandmatched_arms_cap``),
    which matches the same pools plus CAP's, and for the four-benchmark arms
    (``src.sample_bandmatched_arms_four``: ``general_draw_scheme_for``); their defaults are
    this build's own behaviour. ``facts`` gains ``shared_document``: pass a copy to match the
    same pools twice.
    """
    arm_pool = {arm: [i for s, p in pools.items() if sources[s][0] == arm for i in p.pool]
                for arm in (ARM_SCIENTIFIC, ARM_GENERAL)}
    plans = [plan_band(band, arm_pool[ARM_SCIENTIFIC], arm_pool[ARM_GENERAL], scheme_for=scheme_for,
                       general_draw_scheme_for=general_draw_scheme_for)
             for band in ARM_BAND_NAMES]

    population = [i for p in pools.values() for i in p.population]
    by_id = {i["item_id"]: i for i in population}
    dup = {item_id: decision for item_id, decision in facts["dedup_plan"]["keep"].items()}
    arms: dict[str, list[Item]] = {}
    accounting: dict[str, dict[tuple[str, str], dict[str, int]]] = {}
    facts["shared_document"] = {}
    for arm in (ARM_SCIENTIFIC, ARM_GENERAL):
        drawn, accounting[arm] = draw_arm(arm, [p.for_draw(arm) for p in plans], arm_pool[arm])
        _assert_nothing_fabricated([item for item, _ in drawn if item["gold_3class"] is not None], population)
        for item in (item for item, _ in drawn if item["gold_3class"] is None):   # two-class records
            if by_id.get(item["item_id"]) != item:
                raise BandMatchError(f"{item['item_id']} differs from the record its loader produced")
        facts["shared_document"][arm] = shared_documents([item for item, _ in drawn])
        stamped = [stamp(item, arm, cell, dup.get(item["item_id"], (None, 0)),
                         validate_two_class=validate_two_class) for item, cell in drawn]
        for row, (item, _) in zip(stamped, drawn):   # the stamps are the only difference
            if {**row, "strata": {k: v for k, v in row["strata"].items() if k not in _STAMPS}} != item:
                raise BandMatchError(f"{item['item_id']}: stamping changed more than the stamps")
        arms[arm] = sorted((strip_text(r) for r in stamped), key=lambda r: r["item_id"])
    check_arms(arms, plans, sources=sources, id_patterns=id_patterns)

    # per source: released - drops - lost to labels - lost to length = kept
    for name, pool in pools.items():
        arm = sources[name][0]
        acc = [v for (band, source), v in accounting[arm].items() if source == name]
        kept = sum(1 for r in arms[arm] if r["strata"]["arm_source"] == name)
        left = sum(pool.left_after(len(pool.drops) - 1).values())
        if sum(a["pool"] for a in acc) != left or sum(a["kept"] for a in acc) != kept:
            raise BandMatchError(f"{name}: the accounting does not close")
    return {"arms": arms, "pools": pools, "plans": plans, "accounting": accounting, "facts": facts}


# ---------------------------------------------------------------------------------------
# statistics the report prints
# ---------------------------------------------------------------------------------------
def length_summary(values: Sequence[int]) -> dict[str, float] | None:
    """Minimum, quartiles (inclusive method), median, mean and maximum."""
    v = sorted(values)
    if not v:
        return None
    q1, _, q3 = statistics.quantiles(v, n=4, method="inclusive") if len(v) > 1 else (v[0], v[0], v[0])
    return {"n": len(v), "min": v[0], "q1": q1, "median": statistics.median(v), "q3": q3,
            "mean": statistics.fmean(v), "max": v[-1]}


def icc_oneway(values: Sequence[float], groups: Sequence[str]) -> float:
    """One-way ANOVA intraclass correlation — the estimator the ClimateCheck and MSumBench
    audits use (``climatecheck_analysis.icc_oneway``), in plain Python. NaN when undefined."""
    by: dict[str, list[float]] = defaultdict(list)
    for y, g in zip(values, groups, strict=True):
        by[g].append(float(y))
    n, k = len(values), len(by)
    if k < 2 or n == k:
        return math.nan
    grand = sum(values) / n
    means = {g: sum(ys) / len(ys) for g, ys in by.items()}
    ssb = sum(len(ys) * (means[g] - grand) ** 2 for g, ys in by.items())
    ssw = sum((y - means[g]) ** 2 for g, ys in by.items() for y in ys)
    msb, msw = ssb / (k - 1), ssw / (n - k)
    n0 = (n - sum(len(ys) ** 2 for ys in by.values()) / n) / (k - 1)
    denom = msb + (n0 - 1) * msw
    return (msb - msw) / denom if denom else math.nan


def cluster_summary(rows: Sequence[Item]) -> dict[str, float]:
    """Clusters, Kish's effective cluster size, the label ICC and the effective number.

    The outcome is the gold label's not-supported indicator, so the effective number says how
    many independent items the arm's labels are worth; a detector's correctness clusters in
    its own way. Design effect 1 + (m - 1) * rho, with rho floored at 0 (the audits' rule).
    """
    sizes = Counter(r["cluster_id"] for r in rows)
    n = len(rows)
    m = sum(s * s for s in sizes.values()) / n if n else 0.0
    rho = icc_oneway([r["gold_binary"] for r in rows], [r["cluster_id"] for r in rows])
    deff = 1 + (m - 1) * max(rho, 0.0) if not math.isnan(rho) else math.nan
    return {"n": n, "clusters": len(sizes), "multi": sum(1 for v in sizes.values() if v > 1),
            "kish": m, "rho": rho, "deff": deff,
            "n_eff": n / deff if deff and not math.isnan(deff) else math.nan}


# ---------------------------------------------------------------------------------------
# the report
# ---------------------------------------------------------------------------------------
_LABEL_WORDS: Final[dict[str, str]] = {
    "supported": "Supported", "contradicted": "Contradicted", "not_mentioned": "Not mentioned",
}
_SOURCE_SHORT: Final[dict[str, str]] = {
    "climatecheck_test": "ClimateCheck test", "climatecheck_train2026": "ClimateCheck train 2026",
    "covidqa": "CovidQA", "msumbench_medical": "MSumBench", "triviaplus_general": "TRIVIA+ general",
}
_FORBIDDEN_IN_REPORT: Final[str] = (
    r"[A-Za-z]:\\|/Users/|\.py\b|\.jsonl\b|\bdata/|\bitems/|\bsrc[./]|\bD-\d\d|\bscratchpad"
)


def _n(x: float) -> str:
    return f"{int(round(x)):,}"


def _stat(x: float) -> str:
    """A statistic: whole numbers stay whole, everything else gets one decimal."""
    return f"{int(x):,}" if float(x).is_integer() else f"{x:,.1f}"


def _cell(count: int, den: int) -> str:
    return f"{count:,} — {100 * count / den:.1f}%" if den else f"{count:,} — –"


def _table(header: Sequence[str], align: str, rows: Iterable[Sequence[str]]) -> list[str]:
    cols = {"l": "---", "r": "---:"}
    out = ["| " + " | ".join(header) + " |", "|" + "|".join(cols[a] for a in align) + "|"]
    out += ["| " + " | ".join(r) + " |" for r in rows]
    return out


def _code(name: str) -> str:
    return f"`{name}`"


def _rows_in(rows: Sequence[Item], band: str, lo: int | None = None, hi: int | None = None,
             source: str | None = None) -> list[Item]:
    out = [r for r in rows if r["strata"]["arm_band"] == band]
    if lo is not None:
        out = [r for r in out if r["evidence_chars"] >= lo and (hi is None or r["evidence_chars"] < hi)]
    if source is not None:
        out = [r for r in out if r["strata"]["arm_source"] == source]
    return out


def _long_date(iso: str) -> str:
    """2025-12-15 -> 15 December 2025."""
    year, month, day = (int(x) for x in iso.split("-"))
    months = ("January", "February", "March", "April", "May", "June", "July", "August",
              "September", "October", "November", "December")
    return f"{day} {months[month - 1]} {year}"


def _say(n: int) -> str:
    words = ("zero", "one", "two", "three", "four", "five", "six", "seven", "eight", "nine", "ten")
    return words[n] if 0 <= n < len(words) else f"{n:,}"


#: The report's tables, in order. A reference to a table is computed from this list, so the
#: prose can never point at the wrong number.
_TABLES: Final[tuple[str, ...]] = (
    "sources", "msumbench_labels", "removals", "pools", "label_mix",
    *(f"steps:{band}" for band in LENGTH_STEPS), "length_long", "lost",
    "length_short", "sci_sources", "cc_split", "per_band", "claim_length", "clusters",
)


def _ref(key: str) -> str:
    return f"Table {_TABLES.index(key) + 1}"


def _signed(x: float, unit: str = "") -> str:
    """+1.2 / −1.2 (a typographic minus), or 0.0."""
    if round(x, 1) == 0:
        return f"0.0{unit}"
    return f"{'+' if x > 0 else '−'}{abs(x):.1f}{unit}"


def _range(values: Sequence[float]) -> str:
    lo, hi = min(values), max(values)
    return f"{lo:.1f}%" if round(lo, 1) == round(hi, 1) else f"{lo:.1f}% to {hi:.1f}%"


def _share(rows: Sequence[Item], label: str) -> float:
    return 100 * sum(1 for r in rows if r["gold_3class"] == label) / len(rows) if rows else 0.0


def _source_names(names: Iterable[str]) -> str:
    """'ClimateCheck' when both ClimateCheck partitions and nothing else, else the sources."""
    names = set(names)
    if names and names <= {"climatecheck_test", "climatecheck_train2026"}:
        return "ClimateCheck"
    return " and ".join(_SOURCE_SHORT[s] for s in ARM_SOURCES if s in names)


def render_report(result: Mapping[str, Any]) -> str:
    """The report for readers outside the project. Every number is computed here from
    ``result``; no path, run id or internal reference may appear in it (checked)."""
    arms: Mapping[str, list[Item]] = result["arms"]
    pools: Mapping[str, SourcePool] = result["pools"]
    plans: Sequence[BandPlan] = result["plans"]
    facts = result["facts"]
    acc = result["accounting"]
    sci, gen = arms[ARM_SCIENTIFIC], arms[ARM_GENERAL]
    out: list[str] = []
    w = out.append
    emitted: list[str] = []

    def title(key: str, text: str) -> None:
        if out and out[-1] != "":
            w("")
        emitted.append(key)
        if emitted != list(_TABLES[: len(emitted)]):
            raise BandMatchError(f"table {key!r} is out of order; the prose's references would be wrong")
        w(f"**{_ref(key)}. {text}**")
        w("")

    def read(text: str) -> None:
        w("")
        w(f"*How to read this:* {text}")
        w("")

    def in_cell(rows: Sequence[Item], band: str, cell: str) -> list[Item]:
        return [r for r in rows if r["strata"]["arm_band"] == band and r["strata"]["arm_step"] == cell]

    gaps = label_gaps(arms, plans)
    worst_band = max((g for g in gaps if g["cell"] is None), key=lambda g: g["max_abs_gap"])
    worst_step = max((g for g in gaps if g["cell"] is not None), key=lambda g: g["max_abs_gap"])
    pool_rows = {arm: [i for s, (a, _) in ARM_SOURCES.items() if a == arm for i in pools[s].pool]
                 for arm in (ARM_SCIENTIFIC, ARM_GENERAL)}

    def pool_in(arm: str, band: str) -> list[Item]:
        return [i for i in pool_rows[arm] if arm_band(i["evidence_chars"]) == band]

    # ---- 1 ----------------------------------------------------------------------------------
    w("# Band-matched arms: scientific and general text with the label mix matched in every length band")
    w("")
    w("## 1. What this benchmark is, and why it is matched this way")
    w("")
    w("This benchmark has two *arms*, two sets of test items on which a hallucination detector is scored. "
      "Each item gives the detector a *document* and a *claim*, and the detector says whether the document "
      "supports the claim, contradicts it, or does not mention it; the item's gold *label* is one of those "
      "three answers. The **scientific arm** holds claims about climate science checked against paper "
      "abstracts, sentences of model-written summaries checked against the medical journal articles they "
      "summarise, and answers to questions about COVID-19 research articles. The **general arm** holds "
      "answers to questions about general-knowledge texts such as Wikipedia passages and web pages.")
    w("")
    w(f"Items fall into six *length bands* by the number of characters in their document: {_code('<1K')} "
      f"(under 1,000), {_code('1K-2.5K')}, {_code('2.5K-5K')}, {_code('5K-12K')}, {_code('12K-20K')} and "
      f"{_code('>=20K')} (20,000 or more); a band includes its lower edge. **Inside every band the two arms "
      "hold the same shares of supported, contradicted and not-mentioned items**, and in the longest band "
      "their documents also fall into the same 20,000-character steps in the same proportions. The reason: "
      "when a detector's F1 falls in "
      "a longer band, the fall should be readable as an effect of length or of the domain, not of a "
      "different mix of labels in that band. The mix changes from band to band (Section 4), so matching it "
      "only over the whole arm would not be enough.")
    w("")
    equal = sum(1 for b in ARM_BAND_NAMES if len(_rows_in(sci, b)) == len(_rows_in(gen, b)))
    differ = "every band" if not equal else f"{_say(len(ARM_BAND_NAMES) - equal)} of the six bands"
    w(f"The scientific arm holds **{len(sci):,}** items and the general arm **{len(gen):,}**. The two "
      f"arms' sizes differ in {differ} (Section 9): the shares follow the general side's mix, and each "
      "arm keeps as many items as that allows.")
    w("")

    # ---- 2 ----------------------------------------------------------------------------------
    w("## 2. Sources and identifiers")
    w("")
    w("Five sources feed the two arms. Every item keeps the identifier its own benchmark gives it, so it "
      "can be traced back and its text attached again when a detector is run; the item files hold "
      "identifiers, labels, groupings and character counts, and no text. A field on every item, "
      f"{_code('arm_source')}, names the source and partition it comes from, so nobody has to read that "
      "out of the identifier.")
    w("")
    title("sources", "The five sources")
    claim_cc = "a claim about climate science, as written"
    doc_cc = "the abstract of a scientific paper"
    claim_tp = "one sentence of a model's answer, judged with the question it answers"
    labels_cc = "`Supports` → supported · `Refutes` → contradicted · `Not Enough Information` → not mentioned"
    labels_tp = "`supports` → supported · `contradicts` → contradicted · `not-mentioned` → not mentioned"
    descr = {
        "climatecheck_test": (claim_cc, doc_cc, "the claim", labels_cc),
        "climatecheck_train2026": (claim_cc, doc_cc, "the claim", labels_cc),
        "covidqa": (claim_tp, "a COVID-19 research article", "the answer", labels_tp),
        "msumbench_medical": ("one sentence of a model-written summary, word for word; no question",
                              "the medical journal article the summary was written from, as the benchmark "
                              "ships it", "the article", f"by faithfulness and error type ({_ref('msumbench_labels')})"),
        "triviaplus_general": (claim_tp, "a general-knowledge text such as a Wikipedia passage or web page",
                               "the answer", labels_tp),
    }
    rows = [[display, _code(ID_PATTERNS[name][0]), _code(name), arm.capitalize(), *descr[name]]
            for name, (arm, display) in ARM_SOURCES.items()]
    out.extend(_table(["Source", "Identifier", "`arm_source`", "Arm", "Claim", "Document", "Cluster", "Labels"],
                      "llllllll", rows))
    slugs = ", ".join(_code(s) for s in sorted({r["item_id"].split(":")[3] for r in sci
                                                if r["strata"]["arm_source"] == "msumbench_medical"}))
    read("one row per source. In the identifiers, `<NNNN>` and the like stand for the source's own claim, "
         "abstract, answer (response) or sentence number, `<split>` for TRIVIA+'s train, valid or test "
         "split, `<PMC id>` for the article's PubMed Central identifier and `<summarizer>` for the model that "
         f"wrote the summary ({slugs}). A *cluster* is a group of items that share a claim, an answer or an "
         "article; such items are not independent tests, so a score's uncertainty is estimated by "
         "resampling whole clusters. The ClimateCheck *train 2026 portion* is the part of its training split "
         f"added for the 2026 edition; its gold labels have been public since {_long_date(LABELS_PUBLIC_DATE)}.")
    title("msumbench_labels", "How MSumBench's labels become the three labels")
    pairs = facts["msumbench"]["label_error_pairs"]
    meaning = {
        "out-of-article error": "out-of-article error: adds facts, opinions or biases the article does not support",
        "entity error": "entity error: a wrong or misrepresented entity, such as a number or the main subject",
        "relation error": "relation error: a wrong relationship, through the wrong verb, preposition or adjective",
        "sentence error": "sentence error: contradicts the article and would need rewriting or removing",
        "no error": "no error",
    }
    order = [(1, "no error", "supported"), (0, "out-of-article error", "not mentioned"),
             (0, "entity error", "contradicted"), (0, "relation error", "contradicted"),
             (0, "sentence error", "contradicted"), (0, "no error", "none: removed (Section 3)")]
    rows = [["faithful (1)" if x == 1 else "unfaithful (0)", meaning[e], label, _n(pairs[(x, e)])]
            for x, e, label in order]
    rows.append(["**Total**", "", "", f"**{sum(pairs.values()):,}**"])
    out.extend(_table(["Label in the benchmark", "Error type", "Label here", "Claims"], "lllr", rows))
    read("MSumBench marks each summary sentence faithful (stored as 1) or unfaithful (0) to its article "
         "and gives each unfaithful sentence an error type, as defined in the benchmark paper's Appendix C. "
         "The counts are over all medical claims, before anything is removed. An unfaithful sentence with "
         "the error type \"no error\" carries two answers that disagree, so it gets no label here.")
    w("CAP (Confabulations from ACL Publications) was considered for the scientific arm and left out of "
      "this version, because it ships no paper text.")
    w("")

    # ---- 3 ----------------------------------------------------------------------------------
    w("## 3. What was removed before matching")
    w("")
    w("Items that cannot be scored fairly were removed from each source before anything was matched. A "
      "claim is counted once, under the first rule that removes it.")
    w("")
    ms = facts["msumbench"]
    no_class_total = pairs[(0, "no error")]
    overlap = ms["no_class_already_in_section4"]
    w("- *`supplementary` sentences* (TRIVIA+): sentences TRIVIA+ labels as adding supporting detail and "
      "counts as supported; left out of both arms.")
    w("- *Exact copies* (TRIVIA+ and MSumBench): items with the same document, question and claim. TRIVIA+ "
      "gave each document and question to up to three models, so short answers recur word for word. Where "
      "the copies' labels differ, every copy goes, because the benchmark gives two answers to one item; "
      "where they agree, one copy stays (the one with the smallest identifier).")
    w(f"- *The removals our MSumBench report proposed* ({_say(sum(ms['section4_groups'].values()))} claims): "
      f"{_say(ms['section4_groups']['repeats'])} sentences that two summarizers wrote word for word on the "
      "same article, where one copy is labelled faithful and the other unfaithful, and "
      f"{_say(ms['section4_groups']['fragments'])} *citation fragments*: the word \"Text:\" left over from "
      "the summarisation prompt followed by a bare literature citation, with nothing to check.")
    w(f"- *Unfaithful with the error type \"no error\"* (MSumBench): {no_class_total} sentences with no label "
      f"here ({_ref('msumbench_labels')}). {_say(overlap).capitalize()} of them "
      f"{'is' if overlap == 1 else 'are'} already among those, so this rule removes "
      f"{no_class_total - overlap}.")
    cc_copies = facts["climatecheck"]["exact_copy_rows"]
    w("- ClimateCheck: nothing" + (" (it holds no exact copies)." if not cc_copies else
                                  f"; {cc_copies} of its items are exact copies of another and were kept."))
    w("")
    title("removals", "Removals by source and rule")
    rule_words = {
        "supplementary": "removed: `supplementary` sentences",
        "dedup_conflict": "removed: exact copies whose labels differ",
        "dedup_duplicate": "removed: exact copies with the same label",
        "section4": "removed: our MSumBench report's removals",
        "no_class": "removed: unfaithful with \"no error\"",
    }
    rows = []
    for name, pool in pools.items():

        def fmt(c: Counter, bold: bool = False) -> list[str]:
            vals = [c.get(label, 0) for label in LABELS]
            cells = [_n(v) for v in vals] + [_n(c.get(None, 0)) if name == "msumbench_medical" else "–",
                                             _n(sum(c.values()))]
            return [f"**{v}**" for v in cells] if bold else cells

        rows.append([ARM_SOURCES[name][1], "as released", *fmt(pool.released)])
        if not pool.drops:
            rows.append(["", "removed: nothing", "0", "0", "0", "–", "0"])
        rows.extend(["", rule_words[step["rule"]], *fmt(step["removed"])] for step in pool.drops)
        rows.append(["", "**left**", *fmt(pool.left_after(len(pool.drops) - 1), bold=True)])
    out.extend(_table(["Source", "Step", "Supported", "Contradicted", "Not mentioned", "No label", "Total"],
                      "llrrrrr", rows))
    read("each block follows one source from what it releases to what is left for matching; a removed row "
         "gives what that rule took away, by gold label. *No label* counts MSumBench sentences that get no "
         f"label here ({_ref('msumbench_labels')}). Left is as released minus every removal.")

    # ---- 4 ----------------------------------------------------------------------------------
    w("## 4. The pools before matching")
    w("")
    w(f"A source's *pool* is what it has left after Section 3. {_ref('pools')} splits every pool by length "
      "band and label. The general pool's own label shares are the target: in every band, both arms take "
      "them.")
    w("")
    title("pools", "The pools by length band, source and label")
    rows = []
    for band in ARM_BAND_NAMES:
        first = True
        for side in (ARM_SCIENTIFIC, ARM_GENERAL):
            side_rows = pool_in(side, band)
            c = _labels(side_rows)
            rows.append([_code(band) if first else "", f"**{side.capitalize()} pool**", f"**{len(side_rows):,}**",
                         *[f"**{_cell(c[label], len(side_rows))}**" for label in LABELS]])
            first = False
            if side == ARM_SCIENTIFIC:
                for s in SCIENTIFIC_SOURCES:
                    src_rows = [i for i in side_rows if source_of(i) == s]
                    if src_rows:
                        cs = _labels(src_rows)
                        rows.append(["", ARM_SOURCES[s][1], _n(len(src_rows)),
                                     *[_cell(cs[label], len(src_rows)) for label in LABELS]])
    out.extend(_table(["Band", "Pool or source", "Items", "Supported", "Contradicted", "Not mentioned"],
                      "llrrrr", rows))
    read("each band shows the scientific pool, each scientific source in it, and the general pool (TRIVIA+ "
         "without CovidQA). Each label cell gives the count and its share of that row's items; a source with "
         "nothing in a band is left out.")
    gen_con = [_share(pool_in(ARM_GENERAL, b), "contradicted") for b in ARM_BAND_NAMES]
    sci_nm_short = [_share(pool_in(ARM_SCIENTIFIC, b), "not_mentioned") for b in SHORT_BANDS]
    gen_nm_short = [_share(pool_in(ARM_GENERAL, b), "not_mentioned") for b in SHORT_BANDS]
    sci_con_long = [_share(pool_in(ARM_SCIENTIFIC, b), "contradicted") for b in LONG_BANDS]
    gen_con_long = [_share(pool_in(ARM_GENERAL, b), "contradicted") for b in LONG_BANDS]
    w(f"The general pool's share of contradicted items runs from {_range(gen_con)} across the bands, which "
      "is why the shares are matched band by band. Not-mentioned items make up "
      f"{_range(sci_nm_short)} of the scientific pool in each of the three shortest bands against "
      f"{_range(gen_nm_short)} of the general pool, and contradicted items {_range(sci_con_long)} of the "
      f"scientific pool in each of the three longest bands against {_range(gen_con_long)}: the scientific "
      "arm can use only a part of its pool.")
    w("")

    # ---- 5 ----------------------------------------------------------------------------------
    w("## 5. The label mix of the two arms, band by band")
    w("")
    w("In every band but the longest, every general item is kept, and the scientific arm takes as many "
      "items as it can hold at the general pool's shares in that band. The count for each label is split "
      "by *largest remainder*: each label gets its exact share rounded down, and the items left over go to "
      f"the labels with the largest fractions. In {_code('>=20K')} the same is done length step by length "
      "step (Section 6). Inside each band or step and label, items are drawn at random (seed 20260731), "
      "one per cluster before any cluster gives a second, with the arm's sources pooled.")
    w("")
    title("label_mix", "Label mix per band, scientific and general arm side by side")
    rows = []
    for band in ARM_BAND_NAMES:
        s_rows, g_rows = _rows_in(sci, band), _rows_in(gen, band)
        sc, gc = _labels(s_rows), _labels(g_rows)
        rows.append([_code(band), _n(len(s_rows)), *[_cell(sc[l], len(s_rows)) for l in LABELS],
                     _n(len(g_rows)), *[_cell(gc[l], len(g_rows)) for l in LABELS],
                     *[_signed(_share(s_rows, l) - _share(g_rows, l)) for l in LABELS]])
    sc, gc = _labels(sci), _labels(gen)
    rows.append(["**Total**", f"**{len(sci):,}**", *[f"**{_cell(sc[l], len(sci))}**" for l in LABELS],
                 f"**{len(gen):,}**", *[f"**{_cell(gc[l], len(gen))}**" for l in LABELS],
                 *[f"**{_signed(_share(sci, l) - _share(gen, l))}**" for l in LABELS]])
    out.extend(_table(["Band", "Scientific: items", "Supported", "Contradicted", "Not mentioned",
                       "General: items", "Supported", "Contradicted", "Not mentioned",
                       "Δ supported (pp)", "Δ contradicted (pp)", "Δ not mentioned (pp)"],
                      "lrrrrrrrrrrr", rows))
    read("each label cell gives the count and its share of that arm's items in the band. The three Δ "
         "columns give the scientific share minus the general share in *percentage points* (pp). The shares "
         "match to within rounding: in each arm, every label's count is less than one item away from its "
         "exact share of the general mix.")
    lab = max(LABELS, key=lambda l: abs(worst_band["gap"][l]))
    lab_s = max(LABELS, key=lambda l: abs(worst_step["gap"][l]))
    w(f"The largest difference in any band is {abs(worst_band['gap'][lab]):.1f} pp "
      f"({_LABEL_WORDS[lab].lower()}, {_code(worst_band['band'])}). Inside a length step it is "
      f"{abs(worst_step['gap'][lab_s]):.1f} pp ({_LABEL_WORDS[lab_s].lower()}, {_code(worst_step['cell'])}), "
      f"a step where the arms hold {worst_step['shares'][ARM_SCIENTIFIC]['n']} and "
      f"{worst_step['shares'][ARM_GENERAL]['n']} items, so one item there moves a share by up to "
      f"{100 / min(worst_step['shares'][a]['n'] for a in (ARM_SCIENTIFIC, ARM_GENERAL)):.1f} points. Over all "
      f"bands together the mixes differ ({' / '.join(f'{_share(sci, l):.1f}%' for l in LABELS)} against "
      f"{' / '.join(f'{_share(gen, l):.1f}%' for l in LABELS)}, supported / contradicted / not mentioned), "
      "because the arms hold different shares of their items in each band (Section 9).")
    w("")

    # ---- 6 ----------------------------------------------------------------------------------
    w("## 6. Length in the three longest bands")
    w("")
    unmatched = [b for b in LONG_BANDS if b not in LENGTH_STEPS]
    stepped = [b for b in LONG_BANDS if b in LENGTH_STEPS]
    steps_text = "; ".join(", ".join(_code(n) for n, _, _ in LENGTH_STEPS[b]) for b in stepped)
    if unmatched:
        w(" and ".join(_code(b) for b in unmatched) + " are matched as whole bands, like the three shortest: "
          "every general item is kept, and the scientific arm takes as many items as it can hold at the "
          "band's label shares. Inside them the documents are not matched on length "
          f"({_ref('length_long')} shows how close they are).")
        w("")
    w(f"{_code(stepped[0])} is cut into *length steps* of 20,000 characters: {steps_text}. In every step "
      "both arms take the general pool's label shares for that step, and every step holds the same share "
      "of the band in both arms, so the two arms' documents spread over the same steps. A step that one "
      "arm cannot fill, because it has nothing there or lacks a label the shares need, is merged with its "
      "neighbour until it can be matched. Because a step's share must be equal in both arms, "
      "keeping more items in one arm can cost items in the other; the split was chosen to make the "
      "comparison between the arms as precise as possible, by making 1/*n*<sub>scientific</sub> + "
      "1/*n*<sub>general</sub> as small as it can be (the uncertainty of a difference between the two "
      "arms' scores grows with that sum).")
    w("")
    for plan in plans:
        if plan.band not in LENGTH_STEPS:
            continue
        if plan.merges:
            parts = [f"{_code(m['step'])} joins {_code(m['merged_with'])} because {m['reason']}"
                     for m in plan.merges]
            w(f"Merges in {_code(plan.band)}: " + "; then ".join(parts) + ". The band is matched as "
              f"{_say(len(plan.cells))} steps, " + " and ".join(_code(c.name) for c in plan.cells) + ".")
        else:
            w(f"No step of {_code(plan.band)} needed merging.")
        w("")
        unit = "20,000-character steps" if plan.band == ">=20K" else "length step"
        title(f"steps:{plan.band}", f"{_code(plan.band)}: items by {unit}, arm, source and label")
        s_band, g_band = _rows_in(sci, plan.band), _rows_in(gen, plan.band)
        rows = []
        for cell in plan.cells:
            for step_name in cell.steps:
                _, lo, hi = next(s for s in LENGTH_STEPS[plan.band] if s[0] == step_name)
                matched = _code(cell.name) + (", merged" if len(cell.steps) > 1 else "")
                first = True
                for arm, arm_rows, band_rows in ((ARM_SCIENTIFIC, sci, s_band), (ARM_GENERAL, gen, g_band)):
                    sel = _rows_in(arm_rows, plan.band, lo, hi)
                    c = _labels(sel)
                    rows.append([_code(step_name) if first else "", matched if first else "",
                                 f"**{arm.capitalize()} arm**", f"**{_cell(len(sel), len(band_rows))}**",
                                 *[_cell(c[l], len(sel)) for l in LABELS]])
                    first = False
                    if arm == ARM_SCIENTIFIC:
                        for s in SCIENTIFIC_SOURCES:
                            src = [r for r in sel if r["strata"]["arm_source"] == s]
                            if src:
                                cs = _labels(src)
                                rows.append(["", "", ARM_SOURCES[s][1], _n(len(src)), *[_n(cs[l]) for l in LABELS]])
            if len(cell.steps) > 1:
                first = True
                for arm, arm_rows, band_rows in ((ARM_SCIENTIFIC, sci, s_band), (ARM_GENERAL, gen, g_band)):
                    sel = in_cell(arm_rows, plan.band, cell.name)
                    c = _labels(sel)
                    rows.append([f"*{_code(cell.name)} together*" if first else "", "", f"{arm.capitalize()} arm",
                                 _cell(len(sel), len(band_rows)), *[_cell(c[l], len(sel)) for l in LABELS]])
                    first = False
        for arm, band_rows in ((ARM_SCIENTIFIC, s_band), (ARM_GENERAL, g_band)):
            c = _labels(band_rows)
            rows.append(["**Band total**" if arm == ARM_SCIENTIFIC else "", "", f"**{arm.capitalize()} arm**",
                         f"**{len(band_rows):,}**", *[f"**{_cell(c[l], len(band_rows))}**" for l in LABELS]])
        out.extend(_table(["Length step", "Matched as", "Arm or source", "Items", "Supported",
                           "Contradicted", "Not mentioned"], "lllrrrr", rows))
        read("one block per length step. *Items* gives the count and its share of that arm's items in the "
             "band; each label cell gives the count and its share of that row's items (source rows give "
             "counts only). Merged steps were matched together, so their label shares match in the row "
             "that adds them up, not step by step.")
        thin = [(c.name, arm, n) for c in plan.cells for arm, arm_rows in ((ARM_SCIENTIFIC, sci), (ARM_GENERAL, gen))
                for n in [len(in_cell(arm_rows, plan.band, c.name))] if n < THIN]
        if thin:
            w("Thin steps, with fewer than 30 items in an arm, where one item moves a share by several points: "
              + "; ".join(f"{_code(name)} in the {arm} arm ({n})" for name, arm, n in thin) + ".")
            w("")

    title("length_long", "Document length per arm in the three longest bands (characters)")
    out.extend(_length_table(LONG_BANDS, sci, gen))
    read("one block per band: the shortest document, the lower quartile (a quarter of the items have shorter "
         "documents), the median, the upper quartile, the mean and the longest, counting each item's document "
         f"once per item. The difference row is scientific minus general. Only {_code(stepped[0])} is matched "
         "on length, by its steps.")
    w(_length_sentence(LONG_BANDS, sci, gen))
    w("")
    title("lost", "Items lost to the label match and to the length match, per source")
    rows = []
    totals: dict[str, Counter] = defaultdict(Counter)
    for band in LONG_BANDS:
        first = True
        for s, (arm, display) in ARM_SOURCES.items():
            v = acc[arm].get((band, s))
            if not v:
                continue
            rows.append([_code(band) if first else "", display, _n(v["pool"]), _n(v["lost_to_labels"]),
                         _n(v["lost_to_length"]), _n(v["kept"])])
            first = False
            totals[s].update(v)
    first = True
    for s, (arm, display) in ARM_SOURCES.items():
        if s in totals:
            v = totals[s]
            rows.append(["**All three**" if first else "", f"**{display}**", f"**{v['pool']:,}**",
                         f"**{v['lost_to_labels']:,}**", f"**{v['lost_to_length']:,}**", f"**{v['kept']:,}**"])
            first = False
    out.extend(_table(["Band", "Source", "In the pool", "Lost to the label match",
                       "Lost to the length match", "Kept"], "llrrrr", rows))
    read("*lost to the label match* counts the items a source could not contribute because each band or step holds "
         "the general pool's label shares (a pool with many supported but few contradicted items can use "
         "only as many supported items as its contradicted ones allow). *Lost to the length match* counts the "
         "items it would have kept at those shares but gave up so that every step holds the same share of the "
         f"band in both arms; only {_code(stepped[0])} has steps, so the other bands lose nothing to it. In the "
         "pool = both losses + kept.")

    # ---- 7 ----------------------------------------------------------------------------------
    w("## 7. Length in the three shortest bands")
    w("")
    w(f"These bands are not length-matched: inside each one, the two arms' documents can sit at different "
      f"lengths. {_ref('length_short')} shows how far apart they are.")
    w("")
    title("length_short", "Document length per arm in the three shortest bands (characters)")
    out.extend(_length_table(SHORT_BANDS, sci, gen))
    read(f"as for {_ref('length_long')}.")
    w(_length_sentence(SHORT_BANDS, sci, gen))
    w("")

    # ---- 8 ----------------------------------------------------------------------------------
    w("## 8. Where the scientific arm's items come from")
    w("")
    title("sci_sources", "The scientific arm by band, length step and source")
    rows = []
    for plan in plans:
        levels = [(plan.band, True)] + ([(c.name, False) for c in plan.cells] if plan.band in LENGTH_STEPS else [])
        for name, is_band in levels:
            sel = _rows_in(sci, plan.band) if is_band else in_cell(sci, plan.band, name)
            counts = [sum(1 for r in sel if r["strata"]["arm_source"] == s) for s in SCIENTIFIC_SOURCES]
            cells = [_cell(c, len(sel)) for c in counts] + [_n(len(sel))]
            rows.append([f"**{_code(name)}**" if is_band else f"· {_code(name)}",
                         *([f"**{c}**" for c in cells] if is_band else cells)])
    counts = [sum(1 for r in sci if r["strata"]["arm_source"] == s) for s in SCIENTIFIC_SOURCES]
    rows.append(["**Total**", *[f"**{_cell(c, len(sci))}**" for c in counts], f"**{len(sci):,}**"])
    out.extend(_table(["Band or step", *[ARM_SOURCES[s][1] for s in SCIENTIFIC_SOURCES], "Items"],
                      "lrrrrr", rows))
    read(f"one row per band, in bold, and for {_code(stepped[0])} its matched length steps. Each source cell "
         "gives the count and its share of that row's scientific items.")
    title("cc_split", "ClimateCheck test split and train 2026 portion in each cell of the scientific arm")
    rows = []
    for plan in plans:
        for cell in plan.cells:
            for l in LABELS:
                sel = [r for r in in_cell(sci, plan.band, cell.name) if r["gold_3class"] == l]
                t = sum(1 for r in sel if r["strata"]["arm_source"] == "climatecheck_test")
                n26 = sum(1 for r in sel if r["strata"]["arm_source"] == "climatecheck_train2026")
                if t + n26:
                    rows.append([_code(plan.band), _code(cell.name) if cell.steps else "–", _LABEL_WORDS[l],
                                 _n(t), _n(n26), f"{100 * n26 / (t + n26):.1f}%", _n(len(sel))])
    n_test = sum(1 for r in sci if r["strata"]["arm_source"] == "climatecheck_test")
    n26 = sum(1 for r in sci if r["strata"]["arm_source"] == "climatecheck_train2026")
    rows.append(["**Total**", "", "", f"**{n_test:,}**", f"**{n26:,}**",
                 f"**{100 * n26 / (n_test + n26):.1f}%**", f"**{len(sci):,}**"])
    out.extend(_table(["Band", "Length step", "Label", "ClimateCheck test", "ClimateCheck train 2026",
                       "Train 2026 share", "Scientific items in the cell"], "lllrrrr", rows))
    read(f"one row per band (and length step, in {_code(stepped[0])}) and label that holds any ClimateCheck "
         "item. The share is of the cell's ClimateCheck items; the last column counts every scientific item "
         "in the cell, CovidQA and MSumBench included. The two ClimateCheck partitions were pooled before "
         "the draw, and neither was preferred.")

    # ---- 9 ----------------------------------------------------------------------------------
    w("## 9. What is not matched")
    w("")
    w("The arms are matched on the label shares inside every band and step, and on document length inside "
      f"{_code(stepped[0])}, by its steps. Anything else can differ. Everything below is measured; whatever this "
      "report does not measure should not be read as matched.")
    w("")
    title("per_band", "Items per band in each arm")
    rows = [[_code(b), _cell(len(_rows_in(sci, b)), len(sci)), _cell(len(_rows_in(gen, b)), len(gen))]
            for b in ARM_BAND_NAMES]
    rows.append(["**Total**", f"**{len(sci):,}**", f"**{len(gen):,}**"])
    out.extend(_table(["Band", "Scientific arm", "General arm"], "lrr", rows))
    read("each cell gives the count and its share of that arm's items.")
    w(f"- **Items per band.** The arms hold different numbers of items in each band and spread differently "
      f"over the bands ({_ref('per_band')}). A score pooled over all bands weights the bands differently in "
      "the two arms, so a pooled difference between the arms mixes length into the domain difference. "
      "Compare the arms band by band.")
    q_by_band = {b: _share_source(_rows_in(sci, b), "covidqa") for b in ARM_BAND_NAMES}
    with_q = sum(1 for r in sci if r["strata"]["arm_source"] == "covidqa")
    w(f"- **Task, and whether a question is shown.** Every general item is an answer judged together with "
      f"its question. In the scientific arm only the CovidQA items are ({with_q:,} of {len(sci):,}, "
      f"{100 * with_q / len(sci):.1f}%; {_range(list(q_by_band.values()))} of a band). The rest are claims "
      "checked against an abstract (ClimateCheck) or summary sentences checked against the article they "
      "summarise (MSumBench), with no question.")
    title("claim_length", "Claim length per band (characters)")
    rows = []
    shorter = 0
    for b in ARM_BAND_NAMES:
        s_c = [r["candidate_chars"] for r in _rows_in(sci, b)]
        g_c = [r["candidate_chars"] for r in _rows_in(gen, b)]
        shorter += statistics.median(g_c) < statistics.median(s_c)
        rows.append([_code(b), _stat(statistics.median(s_c)), _stat(round(statistics.fmean(s_c), 1)),
                     _stat(statistics.median(g_c)), _stat(round(statistics.fmean(g_c), 1))])
    out.extend(_table(["Band", "Scientific: median", "Scientific: mean", "General: median", "General: mean"],
                      "lrrrr", rows))
    read("the length of the claim itself (the sentence or answer being judged), counted per item.")
    in_bands = "all six bands" if shorter == len(ARM_BAND_NAMES) else f"{_say(shorter)} of the six bands"
    w(f"- **Claim length** is not matched: the general arm's median claim is shorter in {in_bands} "
      f"({_ref('claim_length')}).")
    title("clusters", "Clusters and effective sample size per band")
    rows = []
    for b in ARM_BAND_NAMES:
        for arm, arm_rows in ((ARM_SCIENTIFIC, sci), (ARM_GENERAL, gen)):
            cs = cluster_summary(_rows_in(arm_rows, b))
            rows.append([_code(b) if arm == ARM_SCIENTIFIC else "", arm.capitalize(), _n(cs["n"]), _n(cs["clusters"]),
                         _n(cs["multi"]), f"{cs['kish']:.2f}", "–" if math.isnan(cs["rho"]) else f"{cs['rho']:.3f}",
                         "–" if math.isnan(cs["deff"]) else f"{cs['deff']:.2f}",
                         "–" if math.isnan(cs["n_eff"]) else _n(cs["n_eff"])])
    out.extend(_table(["Band", "Arm", "Items", "Clusters", "Clusters with 2+ items", "Items per cluster (Kish)",
                       "Label correlation within clusters", "Design effect", "Effective items"],
                      "llrrrrrrr", rows))
    read("a cluster is a claim (ClimateCheck), an answer (TRIVIA+) or an article (MSumBench). *Items per "
         "cluster (Kish)* is the size of the cluster an average item sits in (sum of squared sizes divided "
         "by the number of items). *Label correlation within clusters* says how much more alike the gold "
         "labels of one cluster's items are than those of items in different clusters (one-way analysis of "
         "variance; 0 means not at all, and a negative estimate is treated as 0). The *design effect* is "
         "1 + (Kish size − 1) × correlation, and *effective items* is items divided by the design effect: "
         "roughly how many independent items the band's labels are worth. Where most clusters hold a single "
         "item, the correlation rests on the few that hold more and is imprecise. A detector's right and "
         "wrong answers can cluster more or less than the labels do.")
    w(f"- **Clusters and effective sample size** differ between the arms band by band ({_ref('clusters')}).")
    shared = facts["shared_document"]
    s_sh = sum(v["shared"] for v in shared[ARM_SCIENTIFIC].values())
    g_sh = sum(v["shared"] for v in shared[ARM_GENERAL].values())
    w(f"- **Documents shared across clusters.** {s_sh:,} scientific items ({100 * s_sh / len(sci):.1f}%) and "
      f"{g_sh:,} general items ({100 * g_sh / len(gen):.1f}%) have a document that also belongs to another "
      "cluster in the same arm: an abstract paired with several ClimateCheck claims, or an article on which "
      "several TRIVIA+ answers were written. Resampling clusters treats those items as independent, so the "
      "effective sizes above are, if anything, too high.")
    w(f"- **Labels published before the test split's.** {n26:,} of the scientific arm's {len(sci):,} items "
      f"({100 * n26 / len(sci):.1f}%) come from the ClimateCheck train 2026 portion, whose gold labels have "
      f"been public since {_long_date(LABELS_PUBLIC_DATE)} ({_ref('cc_split')} gives them cell by cell); the "
      f"test split's labels were published in June 2026. A detector whose training data runs past "
      f"{_long_date(LABELS_PUBLIC_DATE).split(' ', 1)[1]} may have "
      "seen them.")
    thin_bands = [(b, arm, len(_rows_in(rows_, b))) for b in ARM_BAND_NAMES
                  for arm, rows_ in ((ARM_SCIENTIFIC, sci), (ARM_GENERAL, gen)) if len(_rows_in(rows_, b)) < THIN]
    thin_steps = [(p.band, c.name, arm, n) for p in plans if p.band in LENGTH_STEPS for c in p.cells
                  for arm, rows_ in ((ARM_SCIENTIFIC, sci), (ARM_GENERAL, gen))
                  for n in [len(in_cell(rows_, p.band, c.name))] if n < THIN]
    if thin_bands:
        w("- **Small bands.** " + "; ".join(f"{_code(b)} holds only {n} items in the {a} arm"
                                             for b, a, n in thin_bands) + ".")
    if thin_steps:
        one = len(thin_steps) == 1
        w(f"- **Small steps.** {'No band holds' if not thin_bands else 'Beyond those bands, no other band holds'} "
          f"fewer than {THIN} items in either arm, but {'one length step does' if one else 'some length steps do'}: "
          + "; ".join(f"{_code(c)} ({n} in the {a} arm)" for _, c, a, n in thin_steps)
          + f". {'Its' if one else 'Their'} label shares can differ by a few points from rounding alone.")
    by_level = {}
    for plan in plans:
        by_level[plan.band] = {r["strata"]["arm_source"] for r in _rows_in(sci, plan.band)}
        if plan.band in LENGTH_STEPS:
            for c in plan.cells:
                by_level[c.name] = {r["strata"]["arm_source"] for r in in_cell(sci, plan.band, c.name)}
    single: dict[str, list[str]] = defaultdict(list)
    for name, srcs in by_level.items():
        if len({"climatecheck" if x.startswith("climatecheck") else x for x in srcs}) == 1:
            single[_source_names(srcs)].append(_code(name))
    if single:
        phrases = [f"{' and '.join(levels)} hold{'s' if len(levels) == 1 else ''} {src} items only"
                   for src, levels in single.items()]
        w("- **Source and length go together inside the scientific arm.** Which source fills a band changes "
          f"with length ({_ref('sci_sources')}): " + ", and ".join(phrases)
          + ". A length effect measured inside the scientific arm is partly a difference between its sources.")
    w("- **Not measured here**, among other things: how each benchmark's labels were annotated and how well "
      "the annotators agreed, the topics of the documents, and how the texts were prepared (MSumBench's "
      "articles are lower-cased, with special characters removed). Nothing in this report shows that these "
      "differences are harmless.")
    w("")

    report = "\n".join(out).rstrip() + "\n"
    if emitted != list(_TABLES):
        raise BandMatchError(f"the report emitted tables {emitted}, expected {list(_TABLES)}")
    found = re.search(_FORBIDDEN_IN_REPORT, report)
    if found:
        raise BandMatchError(f"the report mentions {found.group(0)!r}: a path, script or internal reference")
    return report


def _share_source(rows: Sequence[Item], source: str) -> float:
    return 100 * sum(1 for r in rows if r["strata"]["arm_source"] == source) / len(rows) if rows else 0.0


def _length_table(bands: Sequence[str], sci: Sequence[Item], gen: Sequence[Item]) -> list[str]:
    rows = []
    keys = ("min", "q1", "median", "q3", "mean", "max")
    for band in bands:
        s = length_summary([r["evidence_chars"] for r in _rows_in(sci, band)])
        g = length_summary([r["evidence_chars"] for r in _rows_in(gen, band)])
        rows.append([_code(band), "Scientific", _n(s["n"]), *[_stat(round(s[k], 1)) for k in keys]])
        rows.append(["", "General", _n(g["n"]), *[_stat(round(g[k], 1)) for k in keys]])
        rows.append(["", "*Difference*", "", *[_signed_chars(s[k] - g[k]) for k in keys]])
    return _table(["Band", "Arm", "Items", "Min", "Lower quartile", "Median", "Upper quartile", "Mean", "Max"],
                  "llrrrrrrr", rows)


def _signed_chars(x: float) -> str:
    x = round(x, 1)
    if x == 0:
        return "0"
    return ("+" if x > 0 else "−") + _stat(abs(x))


def _length_sentence(bands: Sequence[str], sci: Sequence[Item], gen: Sequence[Item]) -> str:
    parts = []
    for band in bands:
        s = length_summary([r["evidence_chars"] for r in _rows_in(sci, band)])
        g = length_summary([r["evidence_chars"] for r in _rows_in(gen, band)])
        parts.append(f"{_code(band)} {_signed(100 * (s['median'] - g['median']) / g['median'], '%')} at the "
                     f"median and {_signed(100 * (s['mean'] - g['mean']) / g['mean'], '%')} at the mean")
    return "Scientific documents against general ones: " + "; ".join(parts) + "."


# ---------------------------------------------------------------------------------------
# console summary
# ---------------------------------------------------------------------------------------
def _pct(n: int, d: int) -> float:
    return 100.0 * n / d if d else 0.0


def label_gaps(arms: Mapping[str, Sequence[Item]], plans: Sequence[BandPlan]) -> list[dict[str, Any]]:
    """Per band and per cell, the label shares of both arms and their gap in points."""
    out = []
    for plan in plans:
        levels = [(plan.band, None)] + ([(plan.band, c.name) for c in plan.cells] if plan.weights is not None else [])
        for band, cell in levels:
            shares = {}
            for arm, rows in arms.items():
                sel = [r for r in rows if r["strata"]["arm_band"] == band
                       and (cell is None or r["strata"]["arm_step"] == cell)]
                counts = _labels(sel)
                shares[arm] = {label: _pct(counts[label], len(sel)) for label in LABELS} | {"n": len(sel)}
            gap = {label: shares[ARM_SCIENTIFIC][label] - shares[ARM_GENERAL][label] for label in LABELS}
            out.append({"band": band, "cell": cell, "shares": shares, "gap": gap,
                        "max_abs_gap": max(abs(v) for v in gap.values())})
    return out


def print_summary(result: Mapping[str, Any]) -> None:
    arms, plans = result["arms"], result["plans"]
    print("=" * 78)
    print("BAND-MATCHED ARMS — dry summary")
    print("=" * 78)
    for name, pool in result["pools"].items():
        drops = ", ".join(f"{d['rule']} {sum(d['removed'].values())}" for d in pool.drops) or "none"
        print(f"  {name:24s} released {sum(pool.released.values()):5d}  drops: {drops}  -> pool {len(pool.pool)}")
    for plan in plans:
        print(f"\n  {plan.band}")
        for m in plan.merges:
            print(f"    merge: {m['step']} ({m['reason']}) + {m['merged_with']} -> {m['into']}")
        for c in plan.cells:
            g, s = plan.pool[ARM_GENERAL][c.name], plan.pool[ARM_SCIENTIFIC][c.name]
            tg, ts = plan.take[ARM_GENERAL][c.name], plan.take[ARM_SCIENTIFIC][c.name]
            print(f"    {c.name:10s} pool gen {sum(g.values()):5d} {tuple(g.values())}  sci {sum(s.values()):5d} "
                  f"{tuple(s.values())}  cap sci {plan.capacity[ARM_SCIENTIFIC][c.name]:5d}  ->  "
                  f"gen {sum(tg.values()):4d} {tuple(tg.values())}  sci {sum(ts.values()):4d} {tuple(ts.values())}")
        if plan.choice:
            ch = plan.choice
            for cand in ch["candidates"]:
                flag = " <- chosen" if cand is ch["chosen"] else (" (max total)" if cand is ch["max_total"] else "")
                print(f"      breakpoint {cand['breakpoint']}: gen {cand['n_general']:4d} {cand['general']}  "
                      f"sci {cand['n_scientific']:4d} {cand['scientific']}  1/n+1/n={cand['objective']:.5f}{flag}")
    print()
    for row in label_gaps(arms, plans):
        where = row["band"] + (f" / {row['cell']}" if row["cell"] else "")
        print(f"  {where:22s} sci {row['shares'][ARM_SCIENTIFIC]['n']:5d}  gen {row['shares'][ARM_GENERAL]['n']:5d}  "
              f"gap (pp) " + "  ".join(f"{l[:3]} {row['gap'][l]:+5.2f}" for l in LABELS))
    print(f"\n  scientific arm {len(arms[ARM_SCIENTIFIC])} items · general arm {len(arms[ARM_GENERAL])} items")
    for arm, acc in result["accounting"].items():
        for (band, source), v in acc.items():
            if v["lost_to_length"] or v["lost_to_labels"]:
                print(f"    {arm:10s} {band:8s} {source:24s} pool {v['pool']:5d}  lost to labels "
                      f"{v['lost_to_labels']:5d}  lost to length {v['lost_to_length']:5d}  kept {v['kept']:5d}")


# ---------------------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------------------
def serialize(items: Sequence[Item]) -> bytes:
    """The exact bytes ``artifacts.write_items`` writes (sorted keys, compact, one per line)."""
    lines = [json.dumps(item, ensure_ascii=False, sort_keys=True, separators=(",", ":")) for item in items]
    return ("\n".join(lines) + "\n" if lines else "").encode("utf-8")


OUTPUTS: Final[tuple[Path, ...]] = (SCIENTIFIC_ITEMS_PATH, sidecar_path(SCIENTIFIC_ITEMS_PATH),
                                    GENERAL_ITEMS_PATH, sidecar_path(GENERAL_ITEMS_PATH), REPORT_PATH)


def _main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--dry-run", action="store_true", help="build and check everything; write nothing")
    mode.add_argument("--report-only", action="store_true",
                      help="rebuild, require the written arms to match it byte for byte, rewrite the report")
    parser.add_argument("--force", action="store_true", help="overwrite existing arms and report")
    parser.add_argument("--triviaplus-path", default=str(DEFAULT_PARQUET))
    args = parser.parse_args(argv)
    for stream in (sys.stdout, sys.stderr):
        if hasattr(stream, "reconfigure"):
            stream.reconfigure(encoding="utf-8", errors="replace")
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(name)s: %(message)s")
    for noisy in ("httpx", "huggingface_hub", "urllib3", "filelock"):
        logging.getLogger(noisy).setLevel(logging.WARNING)

    # Refuse before anything loads. Item files are written once and hashed: runs are keyed
    # on their item ids, and the report describes exactly these files.
    existing = [p for p in OUTPUTS if p.exists()]
    if existing and not (args.dry_run or args.report_only or args.force):
        print("⛔ refusing to overwrite: " + ", ".join(str(p) for p in existing) + ". Use --report-only "
              "to rewrite the report from a byte-identical rebuild, or --force if you have decided to "
              "redraw the arms.", file=sys.stderr)
        return 1
    try:
        result = build(args.triviaplus_path)
        report = render_report(result)
    except BandMatchError as exc:
        print(f"⛔ build stopped: {exc}", file=sys.stderr)
        return 1
    print_summary(result)

    if args.dry_run:
        print(f"\ndry run — nothing written (the report would be {len(report):,} characters)")
        return 0
    if args.report_only:
        for arm, path in ITEM_PATHS.items():
            if not path.exists() or not verify_sha256(path):
                print(f"⛔ {path} is missing or does not match its .sha256 sidecar", file=sys.stderr)
                return 1
            if path.read_bytes() != serialize(result["arms"][arm]):
                print(f"⛔ {path} differs from a fresh build: the data or the code changed. The report "
                      f"would describe files that are not on disk; stop and find out why.", file=sys.stderr)
                return 1
        write_text_retry(REPORT_PATH, report)
        print(f"\n  wrote {REPORT_PATH} (the arms match a fresh build byte for byte)")
        return 0
    for arm, path in ITEM_PATHS.items():
        digest = write_items(path, result["arms"][arm])
        if digest != sha256_bytes(serialize(result["arms"][arm])) or write_sha256(path) != digest:
            raise BandMatchError(f"{path}: the bytes written, their sidecar and the build disagree")
        print(f"\n  wrote {path}  ({len(result['arms'][arm]):,} items, no source text)")
        print(f"  wrote {sidecar_path(path)}  sha256 {digest}")
    write_text_retry(REPORT_PATH, report)
    print(f"  wrote {REPORT_PATH}")
    print("\n  ⛔ Any run on these files needs a FRESH --cache-dir: their item ids are shared with earlier runs.")
    return 0


if __name__ == "__main__":
    raise SystemExit(_main())
