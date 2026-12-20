"""Band-matched arms with equal band shares — a subset of the band-matched arms in which every length band
holds the same share of both arms.

Why. In the band-matched arms of ``src.sample_bandmatched_arms`` (the *current version*) the two arms spread differently over the six
length bands: ``<1K`` is 8.1% of the scientific arm and 28.8% of the general arm. A score pooled over
all bands therefore weights the bands differently in the two arms, and a pooled difference between the
arms mixes length into the domain difference. Here every band holds the same share of its arm in both
arms, so a pooled score weights the bands alike.

What it is. A subset of the current version: every row is a verbatim row of the current arm file it
comes from (same ``item_id``, same fields, same bytes); nothing is added, no source changes, and no item
moves between arms. Both current item files are pinned by their sha256 (``CURRENT_SHA256``) and the
build refuses to run if either changes. The build also rebuilds the current version from its sources
and requires it byte for byte, so the targets it reads off that build's plans are exactly the ones that
produced the files.

Every match of the current version is kept, within rounding (every count less than one item from its
exact share):

* inside every band each arm holds the general pool's label shares, the current build's own targets
  (``BandPlan.pool[general]``), per length step in ``>=20K``;
* inside ``>=20K`` the steps ``20K-40K`` and ``>=40K`` hold the same share of the band in both arms,
  at the current build's step weights (``BandPlan.weights``);

and one match is added: every band holds the same share of its arm in both arms. The arms may differ in
size.

The common band shares (``choose_band_shares``) follow the rule the current build applies to the steps
of ``>=20K`` (``choose_long_band``): minimise 1/n_scientific + 1/n_general. S_b and G_b are the arms'
current counts in band b, the most each can hold there at the matched label shares. The candidates are
the breakpoints lambda_b = S_b / G_b, between which the objective is monotone; at breakpoint j the
shares are proportional to W_b = min(G_b * S_j, S_b * G_j). Monotone for fractional items only: with
whole items a ratio just beside a breakpoint can keep a few more (measured: 1,799 / 1,965
against the chosen 1,801 / 1,961, objective 0.04% lower). The candidates are fixed as the
breakpoints by design, and ``choose_long_band`` has the same property. Largest remainder is not monotone, so every
candidate size is checked on its own (``band_feasible``): a band's size fits an arm only if its split
over the steps (in ``>=20K``) and then over the labels fits the items that arm holds there now.
``choose_long_band`` takes the general side as "any size up to its pool"; here the general arm is a
subset too, so both sides are feasibility sets. ``choose_band_shares`` is ``choose_long_band`` with that
one generalisation, and reduces to it exactly when the general side can take any size (tested).

Which items. Inside every cell (arm x band or step x label) the items are drawn from those the current
arm holds there, with seed 20260731, by the matched arms' round-robin: one item per cluster before any cluster
gives a second, one cluster counter per arm across all cells, in band, step and label order, as the
current build draws. The generators are named ``bandmatched_equalbands``, so this draw is its own.

    python -m src.sample_bandmatched_equal_bands --dry-run      # build and check; write nothing
    python -m src.sample_bandmatched_equal_bands                # write both arms + the report
    python -m src.sample_bandmatched_equal_bands --report-only  # re-check the arms, rewrite the report

The item ids are the loaders' own, shared with earlier runs: any run on these files needs a fresh
``--cache-dir``, or it silently re-serves old answers. ``strata.arm`` is kept, so the matched arms' guards
(``--benchmark``, ``--limit``, ``--balanced`` refused) apply. Being a subset, predictions already made
on the current arms can be re-scored on this version by keeping the rows whose item_id it holds.

This module makes no API call.
"""

from __future__ import annotations

import argparse
import json
import logging
import math
import random
import re
import statistics
import sys
from collections import Counter, defaultdict
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Final, Iterable, Mapping, Sequence

from src.artifacts import (
    read_items,
    sha256_bytes,
    sidecar_path,
    verify_sha256,
    write_items,
    write_sha256,
    write_text_retry,
)
from src.loaders.climatecheck_train2026 import LABELS_PUBLIC_DATE
from src.loaders.triviaplus import DEFAULT_PARQUET
from src.paths import BANDMATCHED_ARM_ITEMS, BANDMATCHED_EQUALBANDS_ARM_ITEMS
from src.sample_bandmatched_arms import (
    _FORBIDDEN_IN_REPORT,
    _LABEL_WORDS,
    ARM_SOURCES,
    LABELS,
    LENGTH_STEPS,
    SEED,
    THIN,
    THREE_CLASS,
    BandMatchError,
    BandPlan,
    LabelScheme,
    _cell,
    _code,
    _labels,
    _length_sentence,
    _length_table,
    _long_date,
    _max_total,
    _n,
    _quiet_ties,
    _range,
    _rows_in,
    _say,
    _share,
    _signed,
    _stat,
    _table,
    _within_rounding,
    apportion,
    cluster_summary,
    feasible_counts,
    match_sources,
    prepare_sources,
    serialize,
    shared_documents,
)
from src.sample_matched_arms import ARM_BAND_NAMES, ARM_GENERAL, ARM_SCIENTIFIC, _draw_round_robin
from src.schema import Item

logger = logging.getLogger(__name__)

__all__ = [
    "CURRENT_SHA256",
    "ITEM_PATHS",
    "REPORT_PATH",
    "band_feasible",
    "build_equal_bands",
    "choose_band_shares",
    "render_report",
]

# ---------------------------------------------------------------------------------------
# constants
# ---------------------------------------------------------------------------------------
ARMS: Final[tuple[str, str]] = (ARM_SCIENTIFIC, ARM_GENERAL)

#: The current version's item files, and the sha256 of each as frozen. The
#: build refuses to run if either file differs: this version is defined as a subset of those bytes.
CURRENT_PATHS: Final[dict[str, Path]] = {ARM_SCIENTIFIC: BANDMATCHED_ARM_ITEMS["scientific"],
                                         ARM_GENERAL: BANDMATCHED_ARM_ITEMS["general"]}
CURRENT_SHA256: Final[dict[str, str]] = {
    ARM_SCIENTIFIC: "b6e3bd94e676ce719810509c9773d7977269f59b0770dece61cc0aa1a57a3a0c",
    ARM_GENERAL: "d3d8adea290d6ac583ccf824dfa1a7e3401b21d319b006263ded6f4f2eb54927",
}

ITEM_PATHS: Final[dict[str, Path]] = {ARM_SCIENTIFIC: BANDMATCHED_EQUALBANDS_ARM_ITEMS["scientific"],
                                      ARM_GENERAL: BANDMATCHED_EQUALBANDS_ARM_ITEMS["general"]}
REPORT_PATH: Final[Path] = Path("structural_analysis/matched_arms/5-band-matched-arms-equal-bands.md")
OUTPUTS: Final[tuple[Path, ...]] = tuple(p for path in ITEM_PATHS.values()
                                         for p in (path, sidecar_path(path))) + (REPORT_PATH,)

#: Each arm's sources, in the report's order.
SOURCES_OF: Final[dict[str, tuple[str, ...]]] = {
    arm: tuple(s for s, (a, _) in ARM_SOURCES.items() if a == arm) for arm in ARMS
}


# ---------------------------------------------------------------------------------------
# the current version: pinned, read, and its matching targets
# ---------------------------------------------------------------------------------------
def read_current() -> dict[str, list[Item]]:
    """The current version's two arms, each file pinned by its sha256 and checked against its sidecar."""
    out = {}
    for arm, path in CURRENT_PATHS.items():
        if not path.exists():
            raise BandMatchError(f"{path} is missing: the current version is not on disk — stop")
        digest = sha256_bytes(path.read_bytes())
        if digest != CURRENT_SHA256[arm]:
            raise BandMatchError(
                f"{path} has sha256 {digest}, but this version is pinned to {CURRENT_SHA256[arm]}: the "
                "current version changed. STOP — do not re-pin without finding out why."
            )
        if not verify_sha256(path):
            raise BandMatchError(f"{path} does not match its .sha256 sidecar")
        out[arm] = read_items(path)
    return out


def current_lines(path: Path) -> dict[str, bytes]:
    """item_id -> the exact line (with its newline) the current file holds for it."""
    out: dict[str, bytes] = {}
    for line in path.read_bytes().splitlines(keepends=True):
        item_id = json.loads(line)["item_id"]
        if item_id in out:
            raise BandMatchError(f"{path}: {item_id} appears twice")
        out[item_id] = line
    return out


@dataclass(frozen=True)
class BandTarget:
    """What one band is matched on, read off the current build's plan for it."""

    band: str
    cells: tuple[str, ...]                         # its matched cells: the band itself, or its steps
    bounds: Mapping[str, tuple[int, int | None]]   # cell -> its document-length range
    labels: Mapping[str, Mapping[str, int]]        # cell -> label -> the general pool's count (the target)
    steps: Mapping[str, int] | None                # cell -> step weight, for a band cut into steps
    #: cell -> the labels it is counted and drawn on (the four-benchmark arms). None (this build): three in every cell.
    schemes: Mapping[str, LabelScheme] | None = None

    def scheme(self, cell: str) -> LabelScheme:
        return THREE_CLASS if self.schemes is None else self.schemes.get(cell, THREE_CLASS)


def band_targets(plans: Sequence[BandPlan]) -> list[BandTarget]:
    """Every band's cells, label targets and step weights, exactly as the current build used them."""
    out = []
    for plan in plans:
        names = tuple(c.name for c in plan.cells)
        if any(plan.scheme(n) is not THREE_CLASS for n in names):
            raise BandMatchError(f"{plan.band}: the current build matched a cell on other than three labels")
        stepped = plan.band in LENGTH_STEPS
        if stepped != (plan.weights is not None) or (not stepped and names != (plan.band,)):
            raise BandMatchError(f"{plan.band}: its plan does not have the shape this build expects")
        out.append(BandTarget(
            band=plan.band, cells=names, bounds={c.name: (c.lo, c.hi) for c in plan.cells},
            labels={n: dict(plan.pool[ARM_GENERAL][n]) for n in names},
            steps=dict(zip(names, plan.weights)) if stepped else None,
        ))
    if [t.band for t in out] != list(ARM_BAND_NAMES):
        raise BandMatchError(f"the current build planned bands {[t.band for t in out]}, not {list(ARM_BAND_NAMES)}")
    return out


def held_counts(rows: Iterable[Item], targets: Sequence[BandTarget]) -> dict[str, dict[str, dict[str, int]]]:
    """band -> cell -> label -> how many of ``rows`` sit there (every band, cell and label present), on
    each cell's labels (``BandTarget.scheme``: three unless the target says otherwise)."""
    out = {t.band: {c: {label: 0 for label in t.scheme(c).labels} for c in t.cells} for t in targets}
    target_of = {t.band: t for t in targets}
    for r in rows:
        band, cell = r["strata"]["arm_band"], r["strata"]["arm_step"]
        if band not in out or cell not in out[band]:
            raise BandMatchError(f"{r['item_id']}: {band}/{cell} is not a cell of the current build")
        out[band][cell][target_of[band].scheme(cell).of(r)] += 1
    return out


# ---------------------------------------------------------------------------------------
# what a band can hold, and the common band shares
# ---------------------------------------------------------------------------------------
def band_feasible(target: BandTarget, held: Mapping[str, Mapping[str, int]]) -> list[int]:
    """Every size (ascending) the band can take in an arm that holds ``held`` there now.

    A band without steps takes a size when its largest-remainder split over the labels, at the band's
    target shares, fits what the arm holds (``feasible_counts``). ``>=20K`` takes a size when its split
    over the steps, at the step weights, gives every step a size that step can take in the same sense.
    Not a threshold: largest remainder is not monotone, so a size below the largest feasible one can
    fail, and every size is checked on its own.
    """
    per_cell = {c: set(feasible_counts(target.labels[c], held[c], target.scheme(c).labels)) for c in target.cells}
    if target.steps is None:
        return sorted(per_cell[target.cells[0]])
    out = []
    with _quiet_ties():
        for n in range(sum(sum(held[c].values()) for c in target.cells) + 1):
            split = apportion(n, target.steps, target.cells)
            if all(split[c] in per_cell[c] for c in target.cells):
                out.append(n)
    return out


def choose_band_shares(feasible: Mapping[str, Sequence[Sequence[int]]]) -> dict[str, Any]:
    """Pick the common band shares: ``choose_long_band``'s rule, with both arms given as feasibility sets.

    ``feasible[arm][b]`` lists the sizes band b can take in that arm; its maximum is the band's
    capacity (S_b for the scientific arm, G_b for the general one). With r the ratio of the scientific
    arm's size to the general arm's, band b keeps x_b = min(G_b, S_b / r) general items and r * x_b
    scientific ones, and 1/n_general + 1/n_scientific is monotone between the breakpoints
    r_j = S_j / G_j (``choose_long_band``'s docstring), so the best shares sit at one of them. At
    breakpoint j the shares are proportional to W_b = min(G_b * S_j, S_b * G_j), whole numbers; each
    arm keeps the largest total whose largest-remainder split by W fits every band (``_max_total``).
    Ties go to more items kept, then to the earlier breakpoint.

    ``choose_long_band`` takes the general side as "any size up to G_b"; given that as the general
    sets, this returns exactly what it returns (tested). Here the general arm is a subset of the
    current one, so its feasibility is a set like the scientific arm's.
    """
    fs = [set(f) for f in feasible[ARM_SCIENTIFIC]]
    fg = [set(f) for f in feasible[ARM_GENERAL]]
    if not fs or len(fs) != len(fg):
        raise BandMatchError("both arms need a feasibility set for every band")
    S = [max(f) for f in fs]
    G = [max(f) for f in fg]
    if any(v <= 0 for v in S + G):
        raise BandMatchError(f"a band one arm cannot fill reached the split: general {G}, scientific {S}")
    candidates = []
    for j in range(len(G)):
        W = [min(G[t] * S[j], S[t] * G[j]) for t in range(len(G))]
        n_gen, gen_counts = _max_total(W, fg, sum(G))
        n_sci, sci_counts = _max_total(W, fs, sum(S))
        candidates.append({
            "breakpoint": j, "weights": W, "n_general": n_gen, "n_scientific": n_sci,
            "general": gen_counts, "scientific": sci_counts,
            "objective": (1 / n_gen + 1 / n_sci) if n_gen and n_sci else math.inf,
        })
    best = min(candidates, key=lambda c: (c["objective"], -(c["n_general"] + c["n_scientific"]), c["breakpoint"]))
    alt_total = max(candidates, key=lambda c: (c["n_general"] + c["n_scientific"], -c["breakpoint"]))
    return {"chosen": best, "candidates": candidates, "max_total": alt_total,
            "general_capacity": G, "scientific_capacity": S}


def plan_counts(targets: Sequence[BandTarget] | Mapping[str, Sequence[BandTarget]],
                chosen: Mapping[str, Any]) -> dict[str, dict[str, dict[str, dict[str, int]]]]:
    """arm -> band -> cell -> label -> items to keep: each band's size split over its steps, then labels.

    ``targets`` is shared by both arms, or (the four-benchmark arms) given per arm, where the arms are matched on different
    labels in some cells; each cell's split uses its target's labels.
    """
    per_arm = targets if isinstance(targets, Mapping) else {arm: targets for arm in ARMS}
    take: dict[str, dict[str, dict[str, dict[str, int]]]] = {}
    for arm in ARMS:
        take[arm] = {}
        for t, n_band in zip(per_arm[arm], chosen[arm]):
            sizes = {t.cells[0]: n_band} if t.steps is None else apportion(n_band, t.steps, t.cells)
            take[arm][t.band] = {c: apportion(sizes[c], t.labels[c], t.scheme(c).labels) for c in t.cells}
    return take


# ---------------------------------------------------------------------------------------
# drawing and checking
# ---------------------------------------------------------------------------------------
def _cell_rng(arm: str, band: str, cell: str, label: str, tag: str = "bandmatched_equalbands") -> random.Random:
    """One generator per (arm, cell, label), seeded on its name: the draw depends only on the seed, the
    current arm and the cluster spread so far, never on dict order. ``tag`` names the build (the four-benchmark arms have their own)."""
    return random.Random(f"{SEED}|{tag}|{arm}|{band}|{cell}|{label}")


def draw_arm(arm: str, rows: Sequence[Item], targets: Sequence[BandTarget],
             take: Mapping[str, Mapping[str, Mapping[str, int]]], *,
             tag: str = "bandmatched_equalbands") -> list[Item]:
    """Keep ``take`` items in every cell, drawn from the arm's current rows there by the matched arms' round-robin,
    one cluster counter for the whole arm. Returns the kept rows, sorted by item_id. Each cell is drawn on
    its target's labels (three unless the target says otherwise)."""
    used: Counter = Counter()
    kept: list[Item] = []
    for t in targets:
        for cell in t.cells:
            scheme = t.scheme(cell)
            for label in scheme.labels:
                candidates = sorted((r for r in rows if r["strata"]["arm_band"] == t.band
                                     and r["strata"]["arm_step"] == cell and scheme.of(r) == label),
                                    key=lambda r: r["item_id"])
                k = take[t.band][cell][label]
                order = (_draw_round_robin(candidates, k, _cell_rng(arm, t.band, cell, label, tag),
                                           used=Counter(used))
                         if k else [])
                if len(order) != k:
                    raise BandMatchError(f"{arm} {t.band}/{cell}/{label}: drew {len(order)} of {k}")
                for r in order:
                    used[r["cluster_id"]] += 1
                kept.extend(order)
    return sorted(kept, key=lambda r: r["item_id"])


def _counts(rows: Iterable[Item], key: Any) -> Counter:
    return Counter(key(r) for r in rows)


def check_equal_bands(arms: Mapping[str, Sequence[Item]], targets: Sequence[BandTarget],
                      chosen: Mapping[str, Any], take: Mapping[str, Any]) -> None:
    """Every promise this version makes, on the rows it would write. Raises on the first broken one."""
    ids = {arm: [r["item_id"] for r in rows] for arm, rows in arms.items()}
    for arm, arm_ids in ids.items():
        if len(set(arm_ids)) != len(arm_ids):
            raise BandMatchError(f"an item_id repeats in the {arm} arm")
    if set(ids[ARM_SCIENTIFIC]) & set(ids[ARM_GENERAL]):
        raise BandMatchError("an item sits in both arms")

    # every row a verbatim row of the current arm it came from; the file a line-filter of the current one
    for arm, rows in arms.items():
        lines = current_lines(CURRENT_PATHS[arm])
        for r in rows:
            if r["strata"]["arm"] != arm or r["item_id"] not in lines:
                raise BandMatchError(f"{r['item_id']} is not a row of the current {arm} arm")
            if serialize([r]) != lines[r["item_id"]]:
                raise BandMatchError(f"{r['item_id']}: the row differs from the current {arm} arm's line")
            if any(r[f] is not None for f in ("evidence", "query", "candidate")):
                raise BandMatchError(f"{r['item_id']} carries source text")
        keep = set(ids[arm])
        if serialize(rows) != b"".join(line for item_id, line in lines.items() if item_id in keep):
            raise BandMatchError(f"the {arm} arm is not the current file with lines removed, in its order")
    if any(r["strata"].get("src") == "covid" or r["strata"].get("is_supplementary") for r in arms[ARM_GENERAL]):
        raise BandMatchError("CovidQA or a `supplementary` sentence is in the general arm")

    W = dict(zip(ARM_BAND_NAMES, chosen["weights"]))
    for arm, rows in arms.items():
        bands = _counts(rows, lambda r: r["strata"]["arm_band"])
        sizes = {b: bands.get(b, 0) for b in ARM_BAND_NAMES}
        if [sizes[b] for b in ARM_BAND_NAMES] != list(chosen[arm]):
            raise BandMatchError(f"{arm}: band counts {sizes} are not the chosen {chosen[arm]}")
        if not _within_rounding(sizes, W):   # the new match: the band shares
            raise BandMatchError(f"{arm}: band shares are not within rounding of the common shares")
        held = held_counts(rows, targets)
        for t in targets:
            for cell in t.cells:   # the label shares, cell by cell, at the current build's targets
                if held[t.band][cell] != dict(take[arm][t.band][cell]):
                    raise BandMatchError(f"{arm} {t.band}/{cell}: holds {held[t.band][cell]}, planned "
                                         f"{dict(take[arm][t.band][cell])}")
                if not _within_rounding(held[t.band][cell], t.labels[cell]):
                    raise BandMatchError(f"{arm} {t.band}/{cell}: label shares are not within rounding")
            if t.steps is not None:   # the step shares, at the current build's step weights
                steps = {c: sum(held[t.band][c].values()) for c in t.cells}
                if not _within_rounding(steps, t.steps):
                    raise BandMatchError(f"{arm} {t.band}: step shares are not within rounding")


# ---------------------------------------------------------------------------------------
# the build
# ---------------------------------------------------------------------------------------
def build_equal_bands(triviaplus_path: Path | str = DEFAULT_PARQUET) -> dict[str, Any]:
    """Read and pin the current version, rebuild it to read its targets, choose the band shares, draw,
    check. Returns both versions and everything the report needs. Writes nothing."""
    current = read_current()
    pools, facts = prepare_sources(triviaplus_path)
    base = match_sources(pools, facts)
    for arm, path in CURRENT_PATHS.items():
        if path.read_bytes() != serialize(base["arms"][arm]):
            raise BandMatchError(f"{path} differs from a fresh build of the current version: the targets read "
                                 "off that build would not be the ones behind the file — stop.")
    targets = band_targets(base["plans"])
    held = {arm: held_counts(current[arm], targets) for arm in ARMS}
    feasible = {arm: [band_feasible(t, held[arm][t.band]) for t in targets] for arm in ARMS}
    for arm in ARMS:   # S_b and G_b: each arm can hold what it holds now, and no more
        now = [sum(sum(held[arm][t.band][c].values()) for c in t.cells) for t in targets]
        if [max(f) for f in feasible[arm]] != now:
            raise BandMatchError(f"{arm}: the largest size each band can take {[max(f) for f in feasible[arm]]} "
                                 f"is not its current count {now}")

    choice = choose_band_shares(feasible)
    best = choice["chosen"]
    chosen = {"weights": best["weights"], ARM_SCIENTIFIC: best["scientific"], ARM_GENERAL: best["general"]}
    if math.isinf(best["objective"]) or any(n == 0 for arm in ARMS for n in chosen[arm]):
        raise BandMatchError(f"no band split satisfies all the matches at once: {chosen} — stop and report")
    take = plan_counts(targets, chosen)
    for arm in ARMS:   # nothing asks an arm for more than it holds now
        for t in targets:
            for cell in t.cells:
                over = {label: (take[arm][t.band][cell][label], held[arm][t.band][cell][label])
                        for label in LABELS if take[arm][t.band][cell][label] > held[arm][t.band][cell][label]}
                if over:
                    raise BandMatchError(f"{arm} {t.band}/{cell} asks more than the arm holds: {over}")
    arms = {arm: draw_arm(arm, current[arm], targets, take[arm]) for arm in ARMS}
    check_equal_bands(arms, targets, chosen, take)

    # documents shared across clusters, counted on the text the rebuild holds; the count for the
    # current arms must equal what the current build counted, or the text is not the measured one
    text = {i["item_id"]: i["evidence"] for p in pools.values() for i in p.pool}
    shared = {}
    for version, rows_by_arm in (("current", current), ("new", arms)):
        shared[version] = {}
        for arm in ARMS:
            hydrated = []
            for r in rows_by_arm[arm]:
                doc = text.get(r["item_id"])
                if doc is None or len(doc) != r["evidence_chars"]:
                    raise BandMatchError(f"{r['item_id']}: the rebuild holds no text of its measured length")
                hydrated.append({**r, "evidence": doc})
            shared[version][arm] = shared_documents(hydrated)
    if shared["current"] != facts["shared_document"]:
        raise BandMatchError("documents shared across clusters, recounted on the current arms, differ from the "
                             "current build's own count")
    return {"arms": arms, "current": current, "targets": targets, "choice": choice, "chosen": chosen,
            "take": take, "held": held, "feasible": feasible, "shared": shared, "base": base}


# ---------------------------------------------------------------------------------------
# the report
# ---------------------------------------------------------------------------------------
#: The report's tables, in order; a reference to a table is computed from this list.
_TABLES: Final[tuple[str, ...]] = ("kept", "candidates", "band_shares", "label_mix", "steps", "cut",
                                   "length", "claim_length", "clusters")


def _ref(key: str) -> str:
    return f"Table {_TABLES.index(key) + 1}"


def _bold(cells: Sequence[str]) -> list[str]:
    return [f"**{c}**" if c else "" for c in cells]


def _codes(names: Sequence[str]) -> str:
    """`a`; `a` and `b`; `a`, `b` and `c`."""
    names = [_code(n) for n in names]
    return names[0] if len(names) == 1 else ", ".join(names[:-1]) + " and " + names[-1]


def _band_pct(rows: Sequence[Item], band: str) -> float:
    return 100 * len(_rows_in(rows, band)) / len(rows)


def _in_cell(rows: Sequence[Item], band: str, cell: str) -> list[Item]:
    return [r for r in rows if r["strata"]["arm_band"] == band and r["strata"]["arm_step"] == cell]


def _signed2(x: float) -> str:
    """+0.03 / −20.73 (a typographic minus), or 0.00: band-share gaps are too small for one decimal."""
    if round(x, 2) == 0:
        return "0.00"
    return f"{'+' if x > 0 else '−'}{abs(x):.2f}"


def _join(parts: Sequence[str]) -> str:
    """a; a and b; a, b and c."""
    return parts[0] if len(parts) == 1 else ", ".join(parts[:-1]) + " and " + parts[-1]


def _cluster_cells(rows: Sequence[Item]) -> list[str]:
    """Table cells for ``cluster_summary``. Where every cluster holds one item the correlation cannot be
    measured, and it does not matter: Kish's size is 1, so the design effect is exactly 1."""
    cs = cluster_summary(rows)
    if cs["multi"] == 0:
        return [_n(cs["n"]), _n(cs["clusters"]), "0", f"{cs['kish']:.2f}", "–", "1.00", _n(cs["n"])]
    return [_n(cs["n"]), _n(cs["clusters"]), _n(cs["multi"]), f"{cs['kish']:.2f}",
            "–" if math.isnan(cs["rho"]) else f"{cs['rho']:.3f}",
            "–" if math.isnan(cs["deff"]) else f"{cs['deff']:.2f}",
            "–" if math.isnan(cs["n_eff"]) else _n(cs["n_eff"])]


def render_report(result: Mapping[str, Any]) -> str:
    """The report for readers outside the project. Every number is computed here from ``result``; no
    path, run id or internal reference may appear in it (checked)."""
    arms, current = result["arms"], result["current"]
    sci, gen = arms[ARM_SCIENTIFIC], arms[ARM_GENERAL]
    cur_sci, cur_gen = current[ARM_SCIENTIFIC], current[ARM_GENERAL]
    targets: Sequence[BandTarget] = result["targets"]
    choice = result["choice"]
    stepped = next(t for t in targets if t.steps is not None)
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

    def count(rows: Sequence[Item], band: str) -> int:
        return len(_rows_in(rows, band))

    n_s0, n_g0, n_s, n_g = len(cur_sci), len(cur_gen), len(sci), len(gen)

    # ---- the answer ----------------------------------------------------------------------
    w("# Band-matched arms with equal band shares: every length band the same share of both arms")
    w("")
    w(f"**Every length band now holds the same share of both arms.** The scientific arm keeps **{n_s:,}** of its "
      f"{n_s0:,} items and the general arm **{n_g:,}** of its {n_g0:,}: making the band shares equal cut "
      f"**{n_s0 - n_s:,}** scientific items ({100 * (n_s0 - n_s) / n_s0:.1f}%) and **{n_g0 - n_g:,}** general "
      f"items ({100 * (n_g0 - n_g) / n_g0:.1f}%). {_ref('kept')} gives every band.")
    w("")
    w("The *band-matched arms* are two sets of test items on which a hallucination detector is scored, a "
      "*scientific arm* and a *general arm*. Each item gives the detector a *document* and a *claim*, and the "
      "detector says whether the document supports the claim, contradicts it or does not mention it; the item's "
      "gold *label* is the right answer. The scientific arm holds claims about climate science checked against "
      "paper abstracts (ClimateCheck), sentences of model-written summaries checked against the medical journal "
      "articles they summarise (MSumBench), and answers to questions about COVID-19 research articles (CovidQA). "
      "The general arm holds answers to questions about general-knowledge texts such as Wikipedia passages and "
      "web pages (TRIVIA+ without CovidQA). Items fall into six *length bands* by the number of characters in "
      f"their document: {_code('<1K')} (under 1,000), {_code('1K-2.5K')}, {_code('2.5K-5K')}, {_code('5K-12K')}, "
      f"{_code('12K-20K')} and {_code('>=20K')} (20,000 or more); a band includes its lower edge.")
    w("")
    w(f"In the *current version* of the arms, inside every band the two arms hold the same shares of the three "
      f"labels, and {_code(stepped.band)} is also split into two *length steps*, "
      f"{_codes(list(stepped.cells))}, that hold the same share of the band in both arms. This version keeps "
      "both matches and adds a third. Every item in it is an item of the current version, unchanged: nothing "
      "is added and no item moves between the arms. The current version stays as it is.")
    w("")
    title("kept", "Items per band: the current version and this one")
    rows = []
    for b in ARM_BAND_NAMES:
        s0, s1, g0, g1 = count(cur_sci, b), count(sci, b), count(cur_gen, b), count(gen, b)
        rows.append([_code(b), _n(s0), _n(s1), _n(s0 - s1), _n(g0), _n(g1), _n(g0 - g1)])
    rows.append(_bold(["Total", f"{n_s0:,}", f"{n_s:,}", f"{n_s0 - n_s:,}", f"{n_g0:,}", f"{n_g:,}", f"{n_g0 - n_g:,}"]))
    out.extend(_table(["Band", "Scientific: current", "Scientific: kept", "Scientific: cut", "General: current",
                       "General: kept", "General: cut"], "lrrrrrr", rows))
    read("*current* is what an arm holds in the current version, *kept* what it holds in this one, and *cut* "
         "the difference. Section 2 gives each band's share of its arm.")

    # ---- 1 --------------------------------------------------------------------------------
    w("## 1. What changed, and why")
    w("")
    gaps_now = {b: _band_pct(cur_sci, b) - _band_pct(cur_gen, b) for b in ARM_BAND_NAMES}
    worst = sorted(ARM_BAND_NAMES, key=lambda b: -abs(gaps_now[b]))[:2]
    w("**The limitation this removes.** In the current version the two arms spread differently over the bands: "
      + ", ".join(f"{_code(b)} holds {_band_pct(cur_sci, b):.1f}% of the scientific arm and "
                  f"{_band_pct(cur_gen, b):.1f}% of the general arm" for b in worst[:1])
      + "".join(f", {_code(b)} {_band_pct(cur_sci, b):.1f}% against {_band_pct(cur_gen, b):.1f}%" for b in worst[1:])
      + f" ({_ref('band_shares')} gives every band). A score pooled over all bands counts each band in "
      "proportion to its items, so the two arms' pooled scores weighted the bands differently, and a "
      "difference between them mixed the effect of document length into the effect of the domain. Here every "
      "band holds the same share of both arms, so a pooled score weights the bands alike in both arms.")
    w("")
    w("**What stays as it was.** Inside every band each arm holds the same label shares as in the current "
      "version: the shares of the general side's *pool* there, that is of every general item that was "
      f"available for matching (in {_code(stepped.band)}, step by step). Inside {_code(stepped.band)} the two "
      "steps hold the same share of the band in both arms, as before. Every count is less than one item away "
      "from its exact share; this report calls that *within rounding*.")
    w("")
    j = choice["chosen"]["breakpoint"]
    S, G = choice["scientific_capacity"], choice["general_capacity"]
    small = min(range(len(ARM_BAND_NAMES)), key=lambda t: S[t] / G[t])
    w("**How the common band shares are chosen.** An arm can keep at most the items it holds now in a band, so "
      "the arm that holds relatively fewer items in a band limits the other arm there: in "
      f"{_code(ARM_BAND_NAMES[small])} the scientific arm holds {S[small]:,} items and the general arm "
      f"{G[small]:,}, so {_code(ARM_BAND_NAMES[small])} can be the same share of both arms only if the general "
      f"arm keeps far fewer of its {G[small]:,} or the scientific arm as a whole is much smaller. The shares "
      "are chosen to make 1/*n*<sub>scientific</sub> + 1/*n*<sub>general</sub> as small as possible, where *n* "
      "is an arm's number of items: the uncertainty of a difference between the two arms' scores grows with "
      f"that sum. The current version uses the same rule to share {_code(stepped.band)} between its two steps.")
    w("")
    w("Write *r* for the ratio of the scientific arm's size to the general arm's. At a given *r*, a band keeps "
      "all its general items if the scientific arm holds at least *r* times as many there, and otherwise all "
      "its scientific items with 1/*r* times as many general ones. If items could be split into fractions, the "
      "sum could only fall or only rise as *r* moves between two of the bands' own ratios (scientific items "
      "over general items in the band, in the current version), so the best *r* would be one of those six. "
      f"The rule therefore compares those six ({_ref('candidates')}): at each, an arm's count in each band is "
      "its total split by the common shares with *largest remainder* (each band gets its exact share rounded "
      "down, and the items left over go to the bands with the largest fractions), and its total is the largest "
      "whose split fits what the arm holds in every band, labels and steps included. Because items are whole, "
      "a ratio just beside one of the six can keep a few items more or fewer in an arm; the rule does not look "
      "between them.")
    w("")
    title("candidates", "The candidate band shares")
    rows = []
    for cand in sorted(choice["candidates"], key=lambda c: S[c["breakpoint"]] / G[c["breakpoint"]]):
        t = cand["breakpoint"]
        cells = [_code(ARM_BAND_NAMES[t]), f"{S[t] / G[t]:.3f}", f"{cand['n_scientific']:,}", f"{cand['n_general']:,}",
                 f"{cand['n_scientific'] + cand['n_general']:,}", f"{cand['objective']:.7f}"]
        rows.append(_bold(cells) if cand is choice["chosen"] else cells)
    out.extend(_table(["Shares set by", "Ratio in that band", "Scientific arm", "General arm", "Both arms",
                       "1/*n*<sub>scientific</sub> + 1/*n*<sub>general</sub>"], "lrrrrr", rows))
    read("one row per band, in order of its ratio of scientific to general items in the current version. Each "
         "row is one set of common shares: the one at which the named band keeps every item of both arms, and "
         "every other band every item of one arm (to within rounding). The arm columns give each arm's size at "
         "those shares and the last column the sum the rule makes as small as possible; the chosen row is in "
         "bold.")
    kept_all = {arm: [b for b in ARM_BAND_NAMES if count(arms[arm], b) == count(current[arm], b)] for arm in ARMS}
    both = [b for b in kept_all[ARM_SCIENTIFIC] if b in kept_all[ARM_GENERAL]]
    only = {arm: [b for b in kept_all[arm] if b not in both] for arm in ARMS}
    parts = []
    if both:
        parts.append(f"{_codes(both)} keep{'s' if len(both) == 1 else ''} every item of both arms")
    for arm in (ARM_GENERAL, ARM_SCIENTIFIC):
        if only[arm]:
            parts.append(f"{_codes(only[arm])} every {arm} item")
    neither = [b for b in ARM_BAND_NAMES if b not in kept_all[ARM_SCIENTIFIC] + kept_all[ARM_GENERAL]]
    w(f"The chosen shares are those of {_code(ARM_BAND_NAMES[j])} (ratio {S[j] / G[j]:.3f}): "
      + (", ".join(parts[:-1]) + ", and " + parts[-1] if len(parts) > 1 else parts[0])
      + "; in each band the other arm keeps as many items as the common share allows"
      + (f" ({_codes(neither)} keep{'s' if len(neither) == 1 else ''} every item of neither arm, by rounding)"
         if neither else "") + ".")
    w("")
    w("**Which items are kept.** Inside each band (in "
      f"{_code(stepped.band)}, each step) and label, the items an arm keeps are drawn at random (seed "
      f"{SEED}) from those it holds there in the current version, one per *cluster* before any cluster gives a "
      "second. A cluster is a group of items that share a claim (ClimateCheck), an answer (TRIVIA+, CovidQA "
      "included) or an article (MSumBench); such items are not independent tests, so spreading the draw over "
      "clusters keeps as many independent tests as it can.")
    w("")

    # ---- 2 --------------------------------------------------------------------------------
    w("## 2. Each band's share of each arm")
    w("")
    title("band_shares", "Items per band and their share of each arm")
    rows = []
    gaps = {b: _band_pct(sci, b) - _band_pct(gen, b) for b in ARM_BAND_NAMES}
    for b in ARM_BAND_NAMES:
        rows.append([_code(b), _n(count(sci, b)), f"{_band_pct(sci, b):.2f}%", _n(count(gen, b)),
                     f"{_band_pct(gen, b):.2f}%", _signed2(gaps[b]), _signed2(gaps_now[b])])
    rows.append(_bold(["Total", f"{n_s:,}", "100.00%", f"{n_g:,}", "100.00%", "", ""]))
    out.extend(_table(["Band", "Scientific: items", "Share of the arm", "General: items", "Share of the arm",
                       "Gap (pp)", "Gap in the current version (pp)"], "lrrrrrr", rows))
    read("each share is the band's items as a share of that arm's items, to two decimals because the gaps are "
         "small. *Gap* is the scientific share minus the general share, in *percentage points* (pp: the "
         "difference between two percentages). In each arm every band's count is less than one item away from "
         "its exact share of the arm.")
    b_max = max(ARM_BAND_NAMES, key=lambda b: abs(gaps[b]))
    b_max_now = max(ARM_BAND_NAMES, key=lambda b: abs(gaps_now[b]))
    w(f"The largest gap is {abs(gaps[b_max]):.2f} pp ({_code(b_max)}), against {abs(gaps_now[b_max_now]):.2f} pp "
      f"in the current version ({_code(b_max_now)}).")
    w("")

    # ---- 3 --------------------------------------------------------------------------------
    w("## 3. The label mix of the two arms, band by band")
    w("")
    w("Inside every band both arms hold the label shares of the general pool in that band, as in the current "
      f"version; in {_code(stepped.band)} they hold them step by step (Section 4).")
    w("")
    title("label_mix", "Label mix per band, scientific and general arm side by side")
    rows = []
    band_gaps = {}
    for b in ARM_BAND_NAMES:
        s_rows, g_rows = _rows_in(sci, b), _rows_in(gen, b)
        sc, gc = _labels(s_rows), _labels(g_rows)
        band_gaps[b] = {l: _share(s_rows, l) - _share(g_rows, l) for l in LABELS}
        rows.append([_code(b), _n(len(s_rows)), *[_cell(sc[l], len(s_rows)) for l in LABELS],
                     _n(len(g_rows)), *[_cell(gc[l], len(g_rows)) for l in LABELS],
                     *[_signed(band_gaps[b][l]) for l in LABELS]])
    sc, gc = _labels(sci), _labels(gen)
    rows.append(_bold([f"Total", f"{n_s:,}", *[_cell(sc[l], n_s) for l in LABELS], f"{n_g:,}",
                       *[_cell(gc[l], n_g) for l in LABELS], *[_signed(_share(sci, l) - _share(gen, l)) for l in LABELS]]))
    out.extend(_table(["Band", "Scientific: items", "Supported", "Contradicted", "Not mentioned",
                       "General: items", "Supported", "Contradicted", "Not mentioned",
                       "Δ supported (pp)", "Δ contradicted (pp)", "Δ not mentioned (pp)"],
                      "lrrrrrrrrrrr", rows))
    read("each label cell gives the count and its share of that arm's items in the band. The three Δ columns "
         "give the scientific share minus the general share in percentage points. The shares match to within "
         "rounding: in each arm, every label's count is less than one item away from its exact share of the "
         f"general pool's mix (in {_code(stepped.band)}, step by step).")
    worst_b = max(ARM_BAND_NAMES, key=lambda b: max(abs(v) for v in band_gaps[b].values()))
    worst_l = max(LABELS, key=lambda l: abs(band_gaps[worst_b][l]))
    all_gap = max(abs(_share(sci, l) - _share(gen, l)) for l in LABELS)
    all_gap_now = max(abs(_share(cur_sci, l) - _share(cur_gen, l)) for l in LABELS)
    w(f"The largest difference in any band is {abs(band_gaps[worst_b][worst_l]):.1f} pp "
      f"({_LABEL_WORDS[worst_l].lower()}, {_code(worst_b)}). Over all bands together the two arms now hold the "
      f"same mix as well: {' / '.join(f'{_share(sci, l):.1f}%' for l in LABELS)} against "
      f"{' / '.join(f'{_share(gen, l):.1f}%' for l in LABELS)} (supported / contradicted / not mentioned), at "
      f"most {all_gap:.1f} pp apart, where the current version's differ by up to {all_gap_now:.1f} pp. The mix "
      "over all bands matches because both of its parts do: every band holds the same share of both arms, and "
      "the same label shares inside.")
    w("")

    # ---- 4 --------------------------------------------------------------------------------
    w(f"## 4. The two length steps of {_code(stepped.band)}")
    w("")
    last = stepped.cells[-1]
    w(f"{_code(stepped.band)} is matched in two length steps: {_code(stepped.cells[0])} and {_code(last)} "
      f"({stepped.bounds[last][0]:,} characters or more). The current version cut the band into "
      f"{LENGTH_STEPS[stepped.band][0][2] - LENGTH_STEPS[stepped.band][0][1]:,}-character steps and merged the "
      f"steps from {stepped.bounds[last][0]:,} characters up into one, because the scientific side holds too "
      "few items there to match each step on its own. Both steps hold the same share of the band in both arms, "
      "and inside each step both arms hold the general pool's label shares for that step.")
    w("")
    title("steps", f"{_code(stepped.band)}: items by length step, arm and label")
    s_band, g_band = _rows_in(sci, stepped.band), _rows_in(gen, stepped.band)
    rows = []
    for cell in stepped.cells:
        for arm, band_rows in ((ARM_SCIENTIFIC, s_band), (ARM_GENERAL, g_band)):
            sel = _in_cell(arms[arm], stepped.band, cell)
            c = _labels(sel)
            rows.append([_code(cell) if arm == ARM_SCIENTIFIC else "", arm.capitalize(),
                         _cell(len(sel), len(band_rows)), *[_cell(c[l], len(sel)) for l in LABELS]])
    for arm, band_rows in ((ARM_SCIENTIFIC, s_band), (ARM_GENERAL, g_band)):
        c = _labels(band_rows)
        rows.append(_bold(["Band total" if arm == ARM_SCIENTIFIC else "", arm.capitalize(), f"{len(band_rows):,}",
                           *[_cell(c[l], len(band_rows)) for l in LABELS]]))
    out.extend(_table(["Length step", "Arm", "Items", "Supported", "Contradicted", "Not mentioned"],
                      "llrrrr", rows))
    read("*Items* gives the count and its share of that arm's items in the band; each label cell gives the "
         "count and its share of that row's items.")
    step_gap = max(abs(100 * len(_in_cell(sci, stepped.band, c)) / len(s_band)
                       - 100 * len(_in_cell(gen, stepped.band, c)) / len(g_band)) for c in stepped.cells)
    thin = [(c, arm, len(_in_cell(arms[arm], stepped.band, c))) for c in stepped.cells for arm in ARMS
            if len(_in_cell(arms[arm], stepped.band, c)) < THIN]
    text = f"The two steps' shares of the band differ by at most {step_gap:.1f} pp between the arms."
    if thin:
        by_step: dict[str, list[tuple[str, int]]] = defaultdict(list)
        for c, arm, n in thin:
            by_step[c].append((arm, n))
        text += " " + " ".join(
            f"{_code(c)} holds fewer than {THIN} items in {'both arms' if len(v) == 2 else 'the ' + v[0][0] + ' arm'} "
            f"({', '.join(f'{n} {arm}' for arm, n in v)}), so one item there moves a label share by "
            f"{100 / min(n for _, n in v):.1f} points." for c, v in by_step.items())
    w(text)
    w("")

    # ---- 5 --------------------------------------------------------------------------------
    w("## 5. What was cut")
    w("")
    w("An arm keeps, in every band, only as many items as the common share allows (Section 1); the rest are "
      "cut. Inside a band and label an arm's sources were drawn from together, and no source was preferred.")
    w("")
    title("cut", "Items cut, by band, arm and source")
    rows = []
    totals: dict[tuple[str, str], list[int]] = defaultdict(lambda: [0, 0])
    for b in ARM_BAND_NAMES:
        first_band = True
        for arm in ARMS:
            first_arm = True
            for s in SOURCES_OF[arm]:
                c0 = sum(1 for r in _rows_in(current[arm], b) if r["strata"]["arm_source"] == s)
                c1 = sum(1 for r in _rows_in(arms[arm], b) if r["strata"]["arm_source"] == s)
                if not c0:
                    continue
                totals[(arm, s)][0] += c0
                totals[(arm, s)][1] += c1
                rows.append([_code(b) if first_band else "", arm.capitalize() if first_arm else "",
                             ARM_SOURCES[s][1], _n(c0), _n(c1), _n(c0 - c1)])
                first_band = first_arm = False
    first_band = True
    for arm in ARMS:
        first_arm = True
        for s in SOURCES_OF[arm]:
            c0, c1 = totals[(arm, s)]
            rows.append(_bold(["All bands" if first_band else "", arm.capitalize() if first_arm else "",
                               ARM_SOURCES[s][1], f"{c0:,}", f"{c1:,}", f"{c0 - c1:,}"]))
            first_band = first_arm = False
    out.extend(_table(["Band", "Arm", "Source", "Current", "Kept", "Cut"], "lllrrr", rows))
    read("one row per band, arm and source that holds items in the current version; *cut* is current minus "
         "kept. The last block adds the bands up. ClimateCheck's items come from its *test split* and from its "
         "*train 2026 portion*, the part of its training split added for its 2026 edition.")
    partition = {"climatecheck_test": "the test split", "climatecheck_train2026": "the train 2026 portion"}
    sentences = []
    for arm in (ARM_GENERAL, ARM_SCIENTIFIC):
        cut = {b: count(current[arm], b) - count(arms[arm], b) for b in ARM_BAND_NAMES}
        losing = sorted((b for b in ARM_BAND_NAMES if cut[b]), key=lambda b: -cut[b])
        whole = [b for b in ARM_BAND_NAMES if not cut[b]]
        if not losing:
            sentences.append(f"The {arm} arm loses no item.")
            continue
        listed = [f"{_code(b)} ({cut[b]:,} of its {count(current[arm], b):,} items there)" if k == 0 else
                  f"{_code(b)} ({cut[b]:,} of {count(current[arm], b):,})" for k, b in enumerate(losing[:2])]
        text = (f"The {arm} arm loses items only in {listed[0]}" if len(losing) == 1 else
                f"The {arm} arm loses most in {_join(listed)}")
        lost = {s: totals[(arm, s)][0] - totals[(arm, s)][1] for s in SOURCES_OF[arm]}
        lost = {s: v for s, v in lost.items() if v}
        if len(SOURCES_OF[arm]) > 1:
            if set(lost) <= set(partition):
                text += (", all of them ClimateCheck: "
                         + _join([f"{v:,} from {partition[s]}" for s, v in lost.items()]))
            else:
                text += ", from " + _join([f"{ARM_SOURCES[s][1]} ({v:,})" for s, v in lost.items()])
        if whole and len(losing) > 1:
            text += f", and keeps every item of {_codes(whole)}"
        sentences.append(text + ".")
    w(" ".join(sentences))
    w("")

    # ---- 6 --------------------------------------------------------------------------------
    w("## 6. Document length in each band")
    w("")
    w(f"Only the steps of {_code(stepped.band)} are matched on length; inside the other bands the two arms' "
      "documents can sit at different lengths.")
    w("")
    title("length", "Document length per arm and band (characters)")
    out.extend(_length_table(ARM_BAND_NAMES, sci, gen))
    read("one block per band: the shortest document, the lower quartile (a quarter of the items have shorter "
         "documents), the median, the upper quartile, the mean and the longest, counting each item's document "
         "once per item. The difference row is scientific minus general.")
    w(_length_sentence(ARM_BAND_NAMES, sci, gen))
    w("")

    # ---- 7 --------------------------------------------------------------------------------
    w("## 7. What is still not matched")
    w("")
    w("The arms are matched on each band's share of the arm, on the label shares inside every band and, in "
      f"{_code(stepped.band)}, on its two steps. Anything else can differ. Everything below is measured; "
      "whatever this report does not measure should not be read as matched.")
    w("")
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
    q_by_band = [100 * sum(1 for r in _rows_in(sci, b) if r["strata"]["arm_source"] == "covidqa") / count(sci, b)
                 for b in ARM_BAND_NAMES]
    with_q = sum(1 for r in sci if r["strata"]["arm_source"] == "covidqa")
    w(f"- **Task, and whether a question is shown.** Every general item is an answer judged together with its "
      f"question. In the scientific arm only the CovidQA items are ({with_q:,} of {n_s:,}, "
      f"{100 * with_q / n_s:.1f}%; {_range(q_by_band)} of a band). The rest are claims checked against an "
      "abstract (ClimateCheck) or summary sentences checked against the article they summarise (MSumBench), "
      "with no question.")
    title("clusters", "Clusters and effective sample size per band")
    rows = []
    singles = False
    for b in ARM_BAND_NAMES:
        for arm in ARMS:
            band_rows = _rows_in(arms[arm], b)
            singles |= cluster_summary(band_rows)["multi"] == 0
            rows.append([_code(b) if arm == ARM_SCIENTIFIC else "", arm.capitalize(), *_cluster_cells(band_rows)])
    out.extend(_table(["Band", "Arm", "Items", "Clusters", "Clusters with 2+ items", "Items per cluster (Kish)",
                       "Label correlation within clusters", "Design effect", "Effective items"],
                      "llrrrrrrr", rows))
    read("a cluster is a claim (ClimateCheck), an answer (TRIVIA+) or an article (MSumBench). *Items per "
         "cluster (Kish)* is the size of the cluster an average item sits in (sum of squared sizes divided by the "
         "number of items). *Label correlation within clusters* says how much more alike the gold labels of one "
         "cluster's items are than those of items in different clusters (one-way analysis of variance; 0 means "
         "not at all, and a negative estimate is treated as 0). The *design effect* is 1 + (Kish size − 1) × "
         "correlation, and *effective items* is items divided by the design effect: roughly how many independent "
         "items the band's labels are worth. "
         + ("A dash means no cluster in the band holds two items, so there is no correlation to measure; the "
            "design effect there is exactly 1, because every cluster is a single item. " if singles else "")
         + "Where most clusters hold a single item, the correlation rests on the few that hold more and is "
         "imprecise. A detector's right and wrong answers can cluster more or less than the labels do.")
    w(f"- **Clusters and effective sample size** differ between the arms band by band ({_ref('clusters')}).")
    shared = result["shared"]["new"]
    s_sh = sum(v["shared"] for v in shared[ARM_SCIENTIFIC].values())
    g_sh = sum(v["shared"] for v in shared[ARM_GENERAL].values())
    w(f"- **Documents shared across clusters.** {s_sh:,} scientific items ({100 * s_sh / n_s:.1f}%) and {g_sh:,} "
      f"general items ({100 * g_sh / n_g:.1f}%) have a document that also belongs to another cluster in the same "
      "arm: an abstract paired with several ClimateCheck claims, or an article on which several TRIVIA+ answers "
      "were written. Resampling clusters treats those items as independent, so the effective sizes above are, if "
      "anything, too high.")
    n26 = sum(1 for r in sci if r["strata"]["arm_source"] == "climatecheck_train2026")
    by_band26 = [100 * sum(1 for r in _rows_in(sci, b) if r["strata"]["arm_source"] == "climatecheck_train2026")
                 / count(sci, b) for b in ARM_BAND_NAMES]
    published = _long_date(LABELS_PUBLIC_DATE)
    w(f"- **Labels published before the test split's.** {n26:,} of the scientific arm's {n_s:,} items "
      f"({100 * n26 / n_s:.1f}%; {_range(by_band26)} of a band) come from the ClimateCheck train 2026 portion, "
      f"whose gold labels have been public since {published}; the test split's labels were published in June "
      f"2026. A detector whose training data runs past {published.split(' ', 1)[1]} may have seen them.")
    def thin_text(levels: Sequence[tuple[str, Sequence[Item] | None, Sequence[Item] | None]]) -> list[str]:
        """'`x` (26 scientific, 28 general)' for every level under ``THIN`` items in either arm."""
        found = []
        for name, s_rows, g_rows in levels:
            small_arms = [(arm, len(r)) for arm, r in ((ARM_SCIENTIFIC, s_rows), (ARM_GENERAL, g_rows)) if len(r) < THIN]
            if small_arms:
                where = "both arms" if len(small_arms) == 2 else f"the {small_arms[0][0]} arm"
                found.append(f"{_code(name)} in {where} ({', '.join(f'{n} {arm}' for arm, n in small_arms)})")
        return found

    thin_bands = thin_text([(b, _rows_in(sci, b), _rows_in(gen, b)) for b in ARM_BAND_NAMES])
    thin_steps = thin_text([(c, _in_cell(sci, stepped.band, c), _in_cell(gen, stepped.band, c))
                            for c in stepped.cells])
    text = ("No band holds fewer than 30 items in either arm" if not thin_bands else
            f"Bands with fewer than {THIN} items: " + "; ".join(thin_bands))
    if thin_steps:
        one = len(thin_steps) == 1
        text += (f", but {'one length step does' if one else 'some length steps do'}: " + "; ".join(thin_steps)
                 + f". {'Its' if one else 'Their'} label shares can differ by a few points from rounding alone.")
    else:
        text += ", and no length step does."
    w(f"- **Small bands and steps.** {text}")
    w("")

    report = "\n".join(out).rstrip() + "\n"
    if emitted != list(_TABLES):
        raise BandMatchError(f"the report emitted tables {emitted}, expected {list(_TABLES)}")
    found = re.search(_FORBIDDEN_IN_REPORT, report)
    if found:
        raise BandMatchError(f"the report mentions {found.group(0)!r}: a path, script or internal reference")
    return report


# ---------------------------------------------------------------------------------------
# console summary
# ---------------------------------------------------------------------------------------
def print_summary(result: Mapping[str, Any]) -> None:
    arms, current, choice = result["arms"], result["current"], result["choice"]
    S, G = choice["scientific_capacity"], choice["general_capacity"]
    print("=" * 78)
    print("BAND-MATCHED ARMS WITH EQUAL BAND SHARES — dry summary")
    print("=" * 78)
    print(f"  current version: scientific {len(current[ARM_SCIENTIFIC])} · general {len(current[ARM_GENERAL])}"
          f"  (S = {S}, G = {G})")
    for cand in sorted(choice["candidates"], key=lambda c: S[c["breakpoint"]] / G[c["breakpoint"]]):
        t = cand["breakpoint"]
        flag = " <- chosen" if cand is choice["chosen"] else (" (max total)" if cand is choice["max_total"] else "")
        print(f"    {ARM_BAND_NAMES[t]:8s} ratio {S[t] / G[t]:.4f}: sci {cand['n_scientific']:5d} {cand['scientific']}  "
              f"gen {cand['n_general']:5d} {cand['general']}  1/n+1/n={cand['objective']:.7f}{flag}")
    print()
    for b in ARM_BAND_NAMES:
        line = []
        for arm in ARMS:
            c0, c1 = len(_rows_in(current[arm], b)), len(_rows_in(arms[arm], b))
            line.append(f"{arm[:3]} {c0:5d} -> {c1:5d} ({100 * c1 / len(arms[arm]):5.2f}%)")
        print(f"  {b:8s} " + "   ".join(line))
    for arm in ARMS:
        print(f"  {arm}: {len(current[arm])} -> {len(arms[arm])}  (cut {len(current[arm]) - len(arms[arm])})")
        by_source = Counter(r["strata"]["arm_source"] for r in current[arm])
        by_source.subtract(Counter(r["strata"]["arm_source"] for r in arms[arm]))
        print("    cut by source: " + ", ".join(f"{s} {v}" for s, v in by_source.items() if v))


# ---------------------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------------------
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

    # Refuse before anything loads: item files are written once and hashed.
    existing = [p for p in OUTPUTS if p.exists()]
    if existing and not (args.dry_run or args.report_only or args.force):
        print("⛔ refusing to overwrite: " + ", ".join(str(p) for p in existing) + ". Use --report-only to "
              "rewrite the report from a byte-identical rebuild, or --force if you have decided to redraw.",
              file=sys.stderr)
        return 1
    try:
        result = build_equal_bands(args.triviaplus_path)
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
                print(f"⛔ {path} differs from a fresh build: the data or the code changed. The report would "
                      "describe files that are not on disk; stop and find out why.", file=sys.stderr)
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
