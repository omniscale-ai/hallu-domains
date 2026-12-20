"""Band-matched arms with CAP added — a projection: one report, never item files.

Why. To decide whether converting CAP's papers to text is worth it, this answers one question:
how many CAP answers would end up in the scientific arm of the band-matched arms
(``src.sample_bandmatched_arms``) if CAP were added? CAP ships no paper text, so its answers can
be neither hydrated nor run: this module builds the arms with CAP in memory, checks them, and
renders its report (``REPORT_PATH``). It writes nothing else. The current version (both item files, their sidecars,
its report and ``python -m src.sample_bandmatched_arms``) is untouched, and every
build re-derives it from the same pools and requires it byte for byte.

What changes. CAP English (``src.loaders.cap_english``) joins the scientific arm as
``strata.arm_source`` ``cap_english``: one answer, used whole, judged with its question against
its paper, clustered by paper, banded by the paper's main-text length (provisional: the CAP
audit's ``pdftotext`` extraction). Everything else is the band-matched arms': sources, removals, bands, steps,
split rule, seed and draw, run by ``src.sample_bandmatched_arms.match_sources``.

Removals, before matching, each answer counted once under the first rule: the CAP audit's
Section 4 (190 answers in five groups, leaving 398: 61 supported, 337 not supported, on 96
papers), then the exact-copy de-duplication rule, as for TRIVIA+ and MSumBench (it removes 20 more: agreeing
copies of one answer to one question on one paper; none conflict).

Labels. CAP has two classes — supported / not supported (``has_factual_mistakes`` n / y) — and
never gets a third. A final cell (a band, or a ``>=20K`` step after merges) whose pools hold a CAP
answer is matched on two classes (``TWO_CLASS``): both arms take the general pool's shares of
supported and not supported there, the not-supported group counting contradicted, not mentioned
and CAP's not supported together, for the draw too. Every other cell is matched exactly as in
the band-matched arms, on three. While steps merge, a step holding CAP is matchable when both pools
have items and the scientific pool has every two-class label the general step has; a step without
CAP takes the band-matched arms' three-class test.

Checks that stop the build: CAP's census and every removal group reproduce the CAP audit; the
current version rebuilt from the same pools equals the frozen item files and report byte for
byte; every band whose pools hold no CAP answer holds exactly the frozen version's items, by id
and by row; every cell's label shares within rounding on its own scheme, every ``>=20K`` step share
within rounding; no item id repeats; the general arm holds no CovidQA, no ``supplementary``
sentence and no CAP answer.

    python -m src.sample_bandmatched_arms_cap --dry-run   # build and check everything; write nothing
    python -m src.sample_bandmatched_arms_cap             # write the report; refuses to overwrite it
    python -m src.sample_bandmatched_arms_cap --force     # rewrite the report

This module makes no API call.
"""

from __future__ import annotations

import argparse
import copy
import logging
import math
import re
import statistics
import sys
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any, Callable, Final, Iterable, Mapping, Sequence

from src.artifacts import read_items, verify_sha256, write_text_retry
from src.dedup_arms import GROUP_ID_FORMAT, plan_dedup
from src.loaders.cap_english import (
    LABELS_2CLASS,
    MODEL_NAMES,
    RELEASE_DATE,
    REMOVAL_NAMES,
    REMOVAL_ORDER,
    answer_record,
    load_cap_answers,
    section4_removals,
    validate_answer_record,
)
from src.loaders.climatecheck_train2026 import LABELS_PUBLIC_DATE
from src.loaders.triviaplus import DEFAULT_PARQUET
from src.sample_bandmatched_arms import (
    _FORBIDDEN_IN_REPORT,
    ARM_SOURCES,
    ID_PATTERNS,
    ITEM_PATHS,
    LENGTH_STEPS,
    REPORT_PATH as CURRENT_REPORT_PATH,
    SCIENTIFIC_SOURCES,
    THIN,
    THREE_CLASS,
    BandMatchError,
    BandPlan,
    LabelScheme,
    SourcePool,
    _cell,
    _code,
    _length_sentence,
    _length_table,
    _long_date,
    _n,
    _range,
    _say,
    _signed,
    _stat,
    _table,
    cluster_summary,
    match_sources,
    prepare_sources,
    render_report,
    serialize,
    source_of,
)
from src.sample_matched_arms import ARM_BAND_NAMES, ARM_GENERAL, ARM_SCIENTIFIC, LONG_BANDS, arm_band
from src.schema import Item

logger = logging.getLogger(__name__)

__all__ = [
    "CAP_ARM_SOURCES",
    "CAP_SOURCE",
    "REPORT_PATH",
    "TWO_CLASS",
    "build_cap",
    "cap_scheme_for",
    "prepare_cap",
    "render_cap_report",
]

REPORT_PATH: Final[Path] = Path("structural_analysis/matched_arms/4-band-matched-arms-with-cap.md")
CAP_SOURCE: Final[str] = "cap_english"

#: The band-matched arms' sources with CAP added to the scientific arm, in the order the report uses.
CAP_ARM_SOURCES: Final[dict[str, tuple[str, str]]] = {
    **{name: ARM_SOURCES[name] for name in SCIENTIFIC_SOURCES},
    CAP_SOURCE: (ARM_SCIENTIFIC, "CAP English"),
    **{name: v for name, v in ARM_SOURCES.items() if v[0] == ARM_GENERAL},
}
CAP_SCIENTIFIC_SOURCES: Final[tuple[str, ...]] = tuple(
    s for s, (arm, _) in CAP_ARM_SOURCES.items() if arm == ARM_SCIENTIFIC)
CAP_ID_PATTERNS: Final[dict[str, tuple[str, str]]] = {
    **ID_PATTERNS, CAP_SOURCE: ("cap:en-<split>-<N>", r"cap:en-(train|train2|val|tst)-\d+"),
}


def _two_class_label(item: Mapping[str, Any]) -> str | None:
    """supported / not_supported, read from ``gold_binary`` (derived from the gold label for every
    band-matched source; CAP's ``has_factual_mistakes`` for CAP). Anything else is refused by the scheme."""
    return {0: LABELS_2CLASS[0], 1: LABELS_2CLASS[1]}.get(item["gold_binary"])


#: The cells that hold a CAP answer are matched on these two labels.
TWO_CLASS: Final[LabelScheme] = LabelScheme("two-class", LABELS_2CLASS, _two_class_label)


def cap_scheme_for(scientific_in_cell: Sequence[Item]) -> LabelScheme:
    """Two classes where the scientific pool holds a CAP answer, the usual three everywhere else."""
    return TWO_CLASS if any(i["benchmark"] == "cap" for i in scientific_in_cell) else THREE_CLASS


#: The de-duplication rule on CAP's answers after the audit's Section 4, as measured:
#: rule -> (answers removed, supported, not supported). A drift stops the build.
EXPECTED_CAP_DEDUP: Final[dict[str, tuple[int, int, int]]] = {
    "dedup_conflict": (0, 0, 0), "dedup_duplicate": (20, 7, 13),
}


# ---------------------------------------------------------------------------------------
# CAP's pool
# ---------------------------------------------------------------------------------------
def _provisional_cap(record: dict[str, Any]) -> dict[str, Any]:
    """A copy ``plan_dedup`` can read — never written anywhere. ``plan_dedup`` compares the gold
    label of a group's copies for equality only; a CAP copy carries its two-class label there."""
    out = copy.deepcopy(record)
    out["gold_3class"] = TWO_CLASS.of(record)
    out["strata"] = {**record["strata"], "arm": ARM_SCIENTIFIC, "arm_band": arm_band(record["evidence_chars"])}
    return out


def _renumber(group_id: str | None, offset: int) -> str | None:
    """CAP's de-duplication groups numbered after the build's own, so one number names one group."""
    if group_id is None:
        return None
    n = int(group_id.rsplit("-", 1)[1])
    return GROUP_ID_FORMAT.format(n=n + offset)


def prepare_cap(group_offset: int, *,
                extra_drops: Sequence[tuple[str, Callable[[Mapping[str, Any]], bool]]] = (),
                expected_dedup: Mapping[str, tuple[int, int, int]] = EXPECTED_CAP_DEDUP,
                ) -> tuple[SourcePool, dict[str, Any]]:
    """CAP English after the audit's Section 4 and the de-duplication rule, as a ``SourcePool`` keyed on the
    two labels. ``group_offset`` is the number of de-duplication groups the build already has.

    ``extra_drops`` — ``(rule, drops)`` pairs applied in order after Section 4 and before
    the de-duplication rule, each to what is still left (so an answer counts once, under the first rule that
    removes it), each recorded as a drop step named ``rule``; the four-benchmark arms pass the
    answer-location check here. ``expected_dedup`` is what the de-duplication rule must then remove. The
    defaults are the projection's own behaviour.
    """
    answers = load_cap_answers()      # 588 answers; the census and Section 4 asserted inside
    records = [answer_record(a) for a in answers]
    labels = [TWO_CLASS.of(r) for r in records]
    groups = section4_removals([(a.paper, a.answer, a.not_supported, a.has_fluency_mistakes == "y")
                                for a in answers])
    gone = {i for idx in groups.values() for i in idx}
    left = [r for i, r in enumerate(records) if i not in gone]
    extra: list[tuple[str, list[dict[str, Any]]]] = []
    for rule, drops in extra_drops:
        extra.append((rule, [r for r in left if drops(r)]))
        left = [r for r in left if not drops(r)]

    plan = plan_dedup([_provisional_cap(r) for r in left])
    if any(len({m for m in g["gold_3class"]}) > 1 and not g["conflicting"] for g in plan["groups"]):
        raise BandMatchError("a CAP copy group with different labels was not marked conflicting")
    removed = {"dedup_conflict": [r for r in plan["removed"] if r["reason"] == "conflicting_gold"],
               "dedup_duplicate": [r for r in plan["removed"] if r["reason"] == "duplicate"]}
    got = {rule: (len(rows), sum(r["gold_3class"] == LABELS_2CLASS[0] for r in rows),
                  sum(r["gold_3class"] == LABELS_2CLASS[1] for r in rows)) for rule, rows in removed.items()}
    if got != dict(expected_dedup):
        raise BandMatchError(f"The de-duplication rule on CAP removes {got}, expected {dict(expected_dedup)} "
                             "(answers, supported, not supported). STOP and report.")

    pool = SourcePool(CAP_SOURCE, Counter(labels), population=records)
    for k in REMOVAL_ORDER:
        pool.drops.append({"rule": f"section4:{k}", "removed": Counter(labels[i] for i in groups[k]),
                           "ids": sorted(records[i]["item_id"] for i in groups[k])})
    for rule, rows in extra:
        pool.drops.append({"rule": rule, "removed": Counter(TWO_CLASS.of(r) for r in rows),
                           "ids": sorted(r["item_id"] for r in rows)})
    for rule, rows in removed.items():
        pool.drops.append({"rule": rule, "removed": Counter(r["gold_3class"] for r in rows),
                           "ids": sorted(r["item_id"] for r in rows)})
    pool.pool = [r for r in left if r["item_id"] in plan["keep"]]
    if pool.left_after(len(pool.drops) - 1) != Counter(TWO_CLASS.of(r) for r in pool.pool):
        raise BandMatchError("CAP: released minus the drops does not equal the pool")

    keep = {item_id: (_renumber(g, group_offset), n) for item_id, (g, n) in plan["keep"].items()}
    by_paper = Counter(a.paper for a in answers)
    facts = {
        "answers": answers,
        "groups": groups,
        "keep": keep,
        "dedup_groups": len(plan["groups"]),
        "papers": len(by_paper),
        "papers_left": len({r["cluster_id"] for r in left}),
        "papers_pool": len({r["cluster_id"] for r in pool.pool}),
        "lost_papers": sorted({a.paper for a in answers} - {r["strata"]["paper"] for r in left}),
    }
    return pool, facts


# ---------------------------------------------------------------------------------------
# the build
# ---------------------------------------------------------------------------------------
def _frozen_arms() -> dict[str, list[Item]]:
    """The current version as committed: both item files, each checked against its sidecar."""
    out = {}
    for arm, path in ITEM_PATHS.items():
        if not path.exists() or not verify_sha256(path):
            raise BandMatchError(f"{path} is missing or does not match its .sha256 sidecar")
        out[arm] = read_items(path)
    return out


def check_current_version(base: Mapping[str, Any]) -> dict[str, list[Item]]:
    """The current version rebuilt from the pools the CAP build uses must be the frozen one."""
    frozen = _frozen_arms()
    for arm, path in ITEM_PATHS.items():
        if path.read_bytes() != serialize(base["arms"][arm]):
            raise BandMatchError(f"{path} differs from a fresh build of the current version: the data or "
                                 "the code changed. The comparison 'without CAP' would be wrong — stop.")
    if CURRENT_REPORT_PATH.read_text(encoding="utf-8") != render_report(base):
        raise BandMatchError(f"{CURRENT_REPORT_PATH} is not what the current version renders — stop.")
    return frozen


def cap_bands(plans: Sequence[BandPlan], pools: Mapping[str, SourcePool]) -> set[str]:
    """The bands whose pools hold a CAP answer."""
    return {arm_band(r["evidence_chars"]) for r in pools[CAP_SOURCE].pool} & {p.band for p in plans}


def check_cap(result: Mapping[str, Any], frozen: Mapping[str, Sequence[Item]]) -> None:
    """The promises the CAP version adds to ``check_arms``'s. Raises on the first broken one."""
    arms, plans, pools = result["arms"], result["plans"], result["pools"]
    with_cap = cap_bands(plans, pools)
    for band in (b for b in ARM_BAND_NAMES if b not in with_cap):
        for arm in (ARM_SCIENTIFIC, ARM_GENERAL):
            now = sorted((r for r in arms[arm] if r["strata"]["arm_band"] == band), key=lambda r: r["item_id"])
            before = sorted((r for r in frozen[arm] if r["strata"]["arm_band"] == band), key=lambda r: r["item_id"])
            if [r["item_id"] for r in now] != [r["item_id"] for r in before]:
                raise BandMatchError(f"band {band} holds no CAP answer but its {arm} items changed")
            if serialize(now) != serialize(before):
                raise BandMatchError(f"band {band} holds no CAP answer but a {arm} row changed")
    if any(r["benchmark"] == "cap" or r["strata"]["arm_source"] == CAP_SOURCE for r in arms[ARM_GENERAL]):
        raise BandMatchError("a CAP answer leaked into the general arm")
    ids = [r["item_id"] for arm in arms for r in arms[arm]]
    if len(ids) != len(set(ids)):
        raise BandMatchError("an item id repeats")
    for plan in plans:   # a CAP answer sits only in a two-class cell, every two-class cell holds CAP
        for cell in plan.cells:
            holds_cap = any(arm_band(r["evidence_chars"]) == plan.band and cell.holds(r["evidence_chars"])
                            for r in pools[CAP_SOURCE].pool)
            if holds_cap != (plan.scheme(cell.name) is TWO_CLASS):
                raise BandMatchError(f"{plan.band}/{cell.name}: matched on {plan.scheme(cell.name).name} "
                                     f"but its pool {'holds' if holds_cap else 'holds no'} CAP answer")
    if any(r["gold_3class"] is not None for r in arms[ARM_SCIENTIFIC] if r["strata"]["arm_source"] == CAP_SOURCE):
        raise BandMatchError("a CAP answer carries a three-class label")


def build_cap(triviaplus_path: Path | str = DEFAULT_PARQUET) -> dict[str, Any]:
    """Both versions from one load: the current one (checked against the frozen files) and the
    one with CAP (checked as above). Returns everything the report needs. Writes nothing."""
    pools, facts = prepare_sources(triviaplus_path)
    base = match_sources(pools, dict(facts))
    frozen = check_current_version(base)

    cap_pool, cap_facts = prepare_cap(len(facts["dedup_plan"]["groups"]))
    all_pools = {name: (cap_pool if name == CAP_SOURCE else pools[name]) for name in CAP_ARM_SOURCES}
    facts_cap = {**facts, "dedup_plan": {**facts["dedup_plan"],
                                         "keep": {**facts["dedup_plan"]["keep"], **cap_facts["keep"]}}}
    result = match_sources(all_pools, facts_cap, sources=CAP_ARM_SOURCES, scheme_for=cap_scheme_for,
                           validate_two_class=validate_answer_record, id_patterns=CAP_ID_PATTERNS)
    check_cap(result, frozen)
    return {"cap": result, "base": base, "cap_facts": cap_facts}


# ---------------------------------------------------------------------------------------
# what the report counts
# ---------------------------------------------------------------------------------------
#: A row's kind in the report: a three-class label of the other sources, or one of CAP's two.
KINDS: Final[tuple[str, ...]] = ("supported", "contradicted", "not_mentioned", "cap_supported", "cap_not_supported")
_KIND_WORDS: Final[dict[str, str]] = {"supported": "supported", "contradicted": "contradicted",
                                      "not_mentioned": "not mentioned", "cap_supported": "CAP, supported",
                                      "cap_not_supported": "CAP, not supported"}
#: What one cluster of each source is, for running text.
_CLUSTER_NOUN: Final[dict[str, str]] = {
    "climatecheck_test": "claims", "climatecheck_train2026": "claims", "covidqa": "answers",
    "msumbench_medical": "articles", CAP_SOURCE: "papers", "triviaplus_general": "answers",
}
#: Short source names for running text.
_SHORT: Final[dict[str, str]] = {
    "climatecheck_test": "ClimateCheck's test split", "climatecheck_train2026": "ClimateCheck's train 2026 portion",
    "covidqa": "CovidQA", "msumbench_medical": "MSumBench", CAP_SOURCE: "CAP",
    "triviaplus_general": "TRIVIA+ without CovidQA",
}
_SCHEME_WORDS: Final[dict[str, str]] = {TWO_CLASS.name: "two labels", THREE_CLASS.name: "three labels"}


def kind_of(row: Mapping[str, Any]) -> str:
    if row["gold_3class"] is not None:
        return row["gold_3class"]
    return "cap_supported" if TWO_CLASS.of(row) == LABELS_2CLASS[0] else "cap_not_supported"


def _supported_count(k: Mapping[str, int]) -> int:
    return k["supported"] + k["cap_supported"]


def kinds(rows: Iterable[Mapping[str, Any]]) -> dict[str, int]:
    counts = Counter(kind_of(r) for r in rows)
    return {k: counts.get(k, 0) for k in KINDS}


def band_scheme(plan: BandPlan) -> LabelScheme:
    """Two labels for a band any of whose cells is matched on two (the band's shares then match on
    those two), three otherwise."""
    return TWO_CLASS if any(plan.scheme(c.name) is TWO_CLASS for c in plan.cells) else THREE_CLASS


def cap_label_gaps(arms: Mapping[str, Sequence[Item]], plans: Sequence[BandPlan]) -> list[dict[str, Any]]:
    """Per band, and per cell of a stepped band: both arms' shares on the labels matched there."""
    out = []
    for plan in plans:
        levels = [(None, band_scheme(plan))] + ([(c.name, plan.scheme(c.name)) for c in plan.cells]
                                                 if plan.weights is not None else [])
        for cell, scheme in levels:
            shares = {}
            for arm, rows in arms.items():
                sel = [r for r in rows if r["strata"]["arm_band"] == plan.band
                       and (cell is None or r["strata"]["arm_step"] == cell)]
                counts = scheme.count(sel)
                shares[arm] = {label: 100 * counts[label] / len(sel) for label in scheme.labels} | {"n": len(sel)}
            gap = {label: shares[ARM_SCIENTIFIC][label] - shares[ARM_GENERAL][label] for label in scheme.labels}
            out.append({"band": plan.band, "cell": cell, "scheme": scheme, "shares": shares, "gap": gap,
                        "max_abs_gap": max(abs(v) for v in gap.values())})
    return out


def prior_usage(rows: Sequence[Item], plans: Sequence[BandPlan], band: str, cell: str, label: str) -> Counter:
    """How many items each cluster had given to the arm just before the draw of (band, cell, label).

    The draw runs band by band, cell by cell and label by label in the scheme's order, with one
    cluster counter for the whole arm (``draw_arm``), so the counter at that point is exactly the
    kept rows of everything drawn before it.
    """
    order: list[tuple[str, str, str]] = [(p.band, c.name, lab) for p in plans for c in p.cells
                                         for lab in p.scheme(c.name).labels]
    before = set(order[: order.index((band, cell, label))])
    plan_of = {p.band: p for p in plans}
    return Counter(r["cluster_id"] for r in rows
                   if (r["strata"]["arm_band"], r["strata"]["arm_step"],
                       plan_of[r["strata"]["arm_band"]].scheme(r["strata"]["arm_step"]).of(r)) in before)


# ---------------------------------------------------------------------------------------
# the report
# ---------------------------------------------------------------------------------------
_TABLES: Final[tuple[str, ...]] = (
    "answer", "cap_source", "cap_removals", "pools", "cells", "sizes", "label_mix", "steps",
    "length_long", "shift", "lost", "claim_length", "clusters",
)


def _ref(key: str) -> str:
    return f"Table {_TABLES.index(key) + 1}"


def _bold(cells: Sequence[str]) -> list[str]:
    return [f"**{c}**" if c not in ("", "–") else c for c in cells]


def _arrow(a: int, b: int) -> str:
    return f"{a:,}" if a == b else f"{a:,} → {b:,}"


def _change(a: int, b: int) -> str:
    return "0" if a == b else f"{'+' if b > a else '−'}{abs(b - a):,}"


def _and(parts: Sequence[str]) -> str:
    parts = list(parts)
    return parts[0] if len(parts) == 1 else ", ".join(parts[:-1]) + " and " + parts[-1]


def render_cap_report(built: Mapping[str, Any]) -> str:
    """The second report, for readers outside the project. Every number is computed here from
    ``built``; no path, run id or internal reference may appear in it (checked)."""
    res, base, cf = built["cap"], built["base"], built["cap_facts"]
    arms, plans, pools, acc = res["arms"], res["plans"], res["pools"], res["accounting"]
    sci, gen = arms[ARM_SCIENTIFIC], arms[ARM_GENERAL]
    sci0, gen0 = base["arms"][ARM_SCIENTIFIC], base["arms"][ARM_GENERAL]
    plan_of = {p.band: p for p in plans}
    base_plan_of = {p.band: p for p in base["plans"]}
    stepped = [p for p in plans if p.band in LENGTH_STEPS]
    long_plan = stepped[0]
    cap_pool = pools[CAP_SOURCE].pool
    cap_records = {r["item_id"]: r for r in pools[CAP_SOURCE].population}
    with_cap = [b for b in ARM_BAND_NAMES if b in cap_bands(plans, pools)]
    no_cap = [b for b in ARM_BAND_NAMES if b not in with_cap]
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

    def in_band(rows: Sequence[Item], band: str) -> list[Item]:
        return [r for r in rows if r["strata"]["arm_band"] == band]

    def in_cell(rows: Sequence[Item], band: str, cell: str) -> list[Item]:
        return [r for r in in_band(rows, band) if r["strata"]["arm_step"] == cell]

    def of(rows: Sequence[Item], source: str) -> list[Item]:
        return [r for r in rows if r["strata"]["arm_source"] == source]

    def pool_band(items: Sequence[Item], band: str, cell: Any = None) -> list[Item]:
        sel = [i for i in items if arm_band(i["evidence_chars"]) == band]
        return sel if cell is None else [i for i in sel if cell.holds(i["evidence_chars"])]

    def sch(plan: BandPlan, cell: str | None = None) -> str:
        return _SCHEME_WORDS[(plan.scheme(cell) if cell else band_scheme(plan)).name]

    pool_rows = {arm: [i for s, (a, _) in CAP_ARM_SOURCES.items() if a == arm for i in pools[s].pool]
                 for arm in (ARM_SCIENTIFIC, ARM_GENERAL)}
    cap_in = of(sci, CAP_SOURCE)
    k_cap, k_pool = kinds(cap_in), kinds(cap_pool)
    gaps = cap_label_gaps(arms, plans)

    # ---- the answer ----------------------------------------------------------------------
    n_cap = len(cap_in)
    answers_all = cf["answers"]
    w("# Band-matched arms with CAP added: a projection")
    w("")
    w("*This projection bands CAP by the length of the main text extracted from each paper's PDF, measured before the "
      "papers were converted. The final matched benchmark bands each CAP paper by the length of its markdown "
      "conversion instead, the text the detectors read, and was drawn on those lengths.*")
    w("")
    w(f"If CAP were added to the scientific arm of the band-matched arms, **{n_cap:,} of its answers** would end "
      f"up in that arm: **{_supported_count(k_cap):,} supported** and **{_not_supported_count(k_cap):,} not "
      f"supported**, all in the two longest length bands. Of CAP's {len(answers_all):,} answers, "
      f"{len(cap_pool):,} are left after the removals described in Section 3, so "
      f"{100 * n_cap / len(cap_pool):.1f}% of those get in (Section 1). "
      f"Adding them also changes which other items the scientific arm holds in those two bands: it grows by "
      f"{len(sci) - len(sci0):,} items in all, and its effective sample size there falls (Sections 1, 7 and 8).")
    w("")
    w("The *band-matched arms* are two sets of test items, a *scientific arm* and a *general arm*, on which a "
      "hallucination detector is scored. Each item gives the detector a *document* and a *claim*, and the "
      "detector says whether the document supports the claim; the item's gold *label* says what the right "
      "answer is. Items fall into six *length bands* by the number of characters in their document "
      f"({_code('<1K')}, {_code('1K-2.5K')}, {_code('2.5K-5K')}, {_code('5K-12K')}, {_code('12K-20K')} and "
      f"{_code('>=20K')}, 20,000 or more), and the longest band is cut further into *length steps* of 20,000 "
      "characters (Section 6). Inside every band and step the two arms hold the same shares of the gold "
      "labels (Section 2 explains what CAP changes there). CAP is a set of model answers to questions about "
      "research papers (Section 2).")
    w("")
    w("This is a *projection*. CAP does not ship the text of its papers, so no CAP item can be given to a "
      "detector yet, and none was written to an item file. CAP enters the scientific arm; everything else "
      "(the other sources, what is removed from them, the bands, the length steps, the rule that splits "
      "the longest band between the arms, the random seed and the draw) is exactly as in the version "
      "without CAP, which stays as it is. Both versions are built from the same data, and every number "
      "below comes from those two builds.")
    w("")
    w("## 1. How many CAP answers would end up in the scientific arm")
    w("")
    min_main = min(r["evidence_chars"] for r in cap_pool)
    w(f"Of the {len(cap_pool):,} CAP answers left after the removals ({_supported_count(k_pool):,} supported, "
      f"{_not_supported_count(k_pool):,} not supported; Section 3), {n_cap:,} end up in the scientific arm: "
      f"{_supported_count(k_cap):,} supported and {_not_supported_count(k_cap):,} not supported. All of them sit "
      f"in the two longest bands, {_and([_code(b) for b in with_cap])}: the shortest CAP paper runs to "
      f"{min_main:,} characters.")
    w("")
    title("answer", "CAP answers in the scientific arm, by band and length step")
    rows = []
    for band in with_cap:
        plan = plan_of[band]
        levels = [(band, None)] + ([(c.name, c) for c in plan.cells] if band in LENGTH_STEPS else [])
        for name, cell in levels:
            p_sel = pool_band(cap_pool, band, cell)
            a_sel = of(in_band(sci, band) if cell is None else in_cell(sci, band, cell.name), CAP_SOURCE)
            arm_sel = in_band(sci, band) if cell is None else in_cell(sci, band, cell.name)
            kp, ka = kinds(p_sel), kinds(a_sel)
            cells = [_n(len(p_sel)), _n(kp["cap_supported"]), _n(kp["cap_not_supported"]),
                     _n(len(a_sel)), _n(ka["cap_supported"]), _n(ka["cap_not_supported"]),
                     f"{100 * len(a_sel) / len(arm_sel):.1f}%"]
            if cell is None:
                rows.append(_bold([_code(name), *cells]) if band in LENGTH_STEPS else [_code(name), *cells])
            else:
                rows.append([f"· {_code(name)}", *cells])
    rows.append(_bold(["Total", _n(len(cap_pool)), _n(k_pool["cap_supported"]), _n(k_pool["cap_not_supported"]),
                       _n(n_cap), _n(k_cap["cap_supported"]), _n(k_cap["cap_not_supported"]),
                       f"{100 * n_cap / len(sci):.1f}%"]))
    out.extend(_table(["Band or step", "Left after the removals", "Supported", "Not supported",
                       "In the scientific arm", "Supported", "Not supported", "Share of the scientific arm there"],
                      "lrrrrrrr", rows))
    read("one row per band that holds CAP, and for the longest band one row per length step (as matched, "
         "Section 6). *Left after the removals* is what CAP could contribute there; *in the scientific arm* "
         "is what it does contribute. The last column is CAP's share of all the scientific arm's items in "
         "that band or step (in the total row, of the whole arm).")
    for band in with_cap:
        plan = plan_of[band]
        p_k = kinds(pool_band(cap_pool, band))
        a_k = kinds(of(in_band(sci, band), CAP_SOURCE))
        binding = {label for c in plan.cells if plan.scheme(c.name) is TWO_CLASS for label in _binding(plan, c.name)}
        where = "in every step" if band in LENGTH_STEPS else "there"
        g_sup = 100 * _supported_count(kinds(in_band(gen, band))) / len(in_band(gen, band))
        if a_k == p_k:
            text = f"In {_code(band)} every CAP answer left gets in ({sum(a_k.values()):,} of {sum(p_k.values()):,})"
        else:
            got_sup = (f"all {p_k['cap_supported']:,} supported CAP answers get in"
                       if a_k["cap_supported"] == p_k["cap_supported"] else
                       f"{a_k['cap_supported']:,} of the {p_k['cap_supported']:,} supported CAP answers get in")
            text = (f"In {_code(band)} {got_sup}, but only {a_k['cap_not_supported']:,} of the "
                    f"{p_k['cap_not_supported']:,} not-supported ones")
        if binding == {LABELS_2CLASS[1]}:
            text += (f": {where} the scientific pool holds fewer not-supported items than the general arm's "
                     f"shares ({g_sup:.1f}% supported) could use, so every one of them is kept, CAP's included.")
        elif binding == {LABELS_2CLASS[0]}:
            text += (f": {where} the scientific pool runs out of supported items first, and at the general "
                     f"arm's shares ({g_sup:.1f}% supported) a step can take not-supported items only in "
                     "proportion to its supported ones.")
        else:
            text += "."
        w(text)
        w("")
    grow = len(sci) - len(sci0)
    others = {s: len(of(sci, s)) - len(of(sci0, s)) for s in SCIENTIFIC_SOURCES}
    top = max(others, key=lambda s: others[s])
    base_cells = [(base_plan_of[b], c.name) for b in with_cap for c in base_plan_of[b].cells]
    held = ("without CAP, the scientific arm used up its contradicted items there, in every band and step, and "
            "they set its size; now contradicted and not-mentioned items count together with CAP's "
            "not-supported answers" if all("contradicted" in _binding(bp, c) for bp, c in base_cells)
            else "contradicted and not-mentioned items now count together with CAP's not-supported answers")
    w(f"Adding CAP changes more than CAP's own items. The scientific arm grows from {len(sci0):,} to "
      f"{len(sci):,} items and the general arm from {len(gen0):,} to {len(gen):,}. Only {n_cap:,} of the "
      f"{grow:,} items the scientific arm gains are CAP answers. The other {grow - n_cap:,} come from "
      f"matching {_and([_code(b) for b in with_cap])} on two labels instead of three: {held}, so the other "
      f"sources can contribute more supported items. {_SHORT[top]} gains the most "
      f"({_change(len(of(sci0, top)), len(of(sci, top)))}; Section 7).")
    w("")

    # ---- 2 -------------------------------------------------------------------------------
    answers = cf["answers"]
    w("## 2. What CAP is and how it enters")
    w("")
    models = _and(sorted(MODEL_NAMES.values()))
    w("CAP (Confabulations from ACL Publications) is a benchmark for hallucinations in answers about "
      "science. For each of about a hundred award-winning research papers in natural language processing, "
      "an annotator wrote one question about the paper; two small open language models, "
      f"{models}, answered it from the paper's title and first author, in some cases also given the start "
      "of its abstract; and the annotator who wrote the question marked every answer for factual mistakes "
      f"against the paper. This report uses the English part as released: {len(answers):,} answers to "
      f"{cf['papers']:,} questions about {cf['papers']:,} papers.")
    w("")
    w("- **The item** is one answer, used whole: an answer can run to several sentences, and it is judged "
      "together with its question against the paper. (In the general arm an item is one sentence of a "
      "model's answer, judged with its question.)")
    w("- **The cluster** is the paper. The answers about one paper answer the same question about the same "
      "text, so they are not independent tests; a score's uncertainty is estimated by resampling whole "
      "clusters.")
    w("- **The document** is the paper's *main text*: the text before its reference list. CAP ships each "
      "paper's title, authors, abstract and a link, but not its text. The lengths used here were measured "
      "on a text extracted from each paper's PDF for our earlier review of CAP, and they are *provisional*: "
      "the papers are to be converted to text again with a different tool, which will move the lengths.")
    w("- **Two labels.** CAP marks each answer *supported* (no factual mistake) or *not supported* (at least "
      "one). It does not say whether a mistaken answer contradicts the paper or adds something the paper "
      "never mentions, so a CAP answer gets neither of those two labels.")
    w("")
    title("cap_source", "CAP as a source of the scientific arm")
    out.extend(_table(["Source", "Identifier", "`arm_source`", "Arm", "Claim", "Document", "Cluster", "Labels"],
                      "llllllll",
                      [["CAP English", _code(CAP_ID_PATTERNS[CAP_SOURCE][0]), _code(CAP_SOURCE), "Scientific",
                        "a model's whole answer, judged with the question it answers",
                        "the paper's main text, before its reference list", "the paper",
                        "`n` → supported · `y` → not supported"]]))
    read("the row has the layout of the sources table in the report on the version without CAP; the other "
         "five sources are as described there. In the identifier, `<split>` is the release's part "
         "(`train`, `train2`, `val` or `tst`) and `<N>` the answer's number in it, both as CAP gives them. "
         "The label comes from CAP's field for factual mistakes.")
    w("**Why the cells that hold CAP are matched on two labels.** Everywhere else both arms hold the same "
      "shares of supported, contradicted and not-mentioned items. A CAP answer that is not supported cannot "
      "be counted as either of the last two, so where CAP is in the scientific pool, a band or step (a "
      "*cell*) is matched on two labels instead: both arms take the general pool's shares of *supported* "
      "and *not supported* there, and the not-supported group counts contradicted, not-mentioned and CAP's "
      "not-supported items together, in both arms and in the random draw. A cell whose pools hold no CAP "
      "answer is matched on three labels, exactly as before. When the length steps of the longest band are "
      "merged (Section 6), a step that holds CAP can be matched when both pools have items there and the "
      "scientific pool has every one of the two labels the general pool has; a step without CAP takes the "
      "three-label test, as before.")
    w("")

    # ---- 3 -------------------------------------------------------------------------------
    w("## 3. What is removed from CAP before matching")
    w("")
    groups = cf["groups"]
    w("Before matching, CAP loses the answers our earlier review of CAP proposed to remove, in five groups. "
      "Each answer is counted once, under the first group it belongs to:")
    w("")
    descr = {
        "empty": "an empty answer, only punctuation, or a run of numbers, with nothing in it to check",
        "declines": "says the paper cannot be found or accessed, asks for more context or suggests where "
                    "to look, and says nothing about the paper",
        "no_statement": "only asks a question, or gives a link, a date or a bare reference, so it states "
                        "nothing about what the paper says",
        "conflicting_repeat": "the same answer twice on the same paper, one copy labelled supported and the "
                              "other not; whatever a detector answers, one copy marks it wrong",
        "not_fluent": "the annotator marked a fluency mistake (minor issues included); CAP defines a "
                      "hallucination as an answer that is fluent but false",
    }
    for k in REMOVAL_ORDER:
        w(f"- *{REMOVAL_NAMES[k]}* ({len(groups[k]):,}): {descr[k]}.")
    dd = {d["rule"]: d for d in pools[CAP_SOURCE].drops}
    n_dup, n_conf = sum(dd["dedup_duplicate"]["removed"].values()), sum(dd["dedup_conflict"]["removed"].values())
    w("")
    w("Then the rule the other sources follow removes *exact copies*: the same answer to the same question on "
      "the same paper. Where the copies' labels differ every copy goes; where they agree, one copy stays "
      f"(the one with the smallest identifier). It removes {n_dup + n_conf:,} more answers, "
      + (f"all of them copies with the same label, in {cf['dedup_groups']:,} groups of copies; no copies "
         "left after the five groups disagree on their label." if not n_conf else
         f"{n_conf:,} of them copies whose labels differ."))
    w("")
    title("cap_removals", "CAP's removals, by label")
    s_rows = []
    rel = pools[CAP_SOURCE].released
    s_rows.append(["as released", _n(sum(rel.values())), _n(rel[LABELS_2CLASS[0]]), _n(rel[LABELS_2CLASS[1]]),
                   _n(cf["papers"])])
    names = {**{f"section4:{k}": f"removed: {REMOVAL_NAMES[k][0].lower()}{REMOVAL_NAMES[k][1:]}" for k in REMOVAL_ORDER},
             "dedup_conflict": "removed: exact copies whose labels differ",
             "dedup_duplicate": "removed: exact copies with the same label"}
    for d in pools[CAP_SOURCE].drops:
        c = d["removed"]
        s_rows.append([names[d["rule"]], _n(sum(c.values())), _n(c.get(LABELS_2CLASS[0], 0)),
                       _n(c.get(LABELS_2CLASS[1], 0)),
                       _n(len({cap_records[i]["strata"]["paper"] for i in d["ids"]}))])
    left = pools[CAP_SOURCE].left_after(len(pools[CAP_SOURCE].drops) - 1)
    s_rows.append(_bold(["left", _n(sum(left.values())), _n(left[LABELS_2CLASS[0]]), _n(left[LABELS_2CLASS[1]]),
                         _n(cf["papers_pool"])]))
    out.extend(_table(["Step", "Answers", "Supported", "Not supported", "Papers"], "lrrrr", s_rows))
    read("one row per step, from what CAP releases to what is left for matching. A removed row gives what that "
         "rule took away; *papers* counts the papers those answers are about (for the first and last rows, all "
         "papers).")
    lost = cf["lost_papers"]
    w(f"{_say(len(lost)).capitalize()} papers lose every answer, so {cf['papers_pool']:,} papers are left, "
      f"carrying {len(cap_pool):,} answers, {100 * _not_supported_count(k_pool) / len(cap_pool):.1f}% of them "
      "not supported.")
    w("")

    # ---- 4 -------------------------------------------------------------------------------
    w("## 4. The pools with CAP added")
    w("")
    w(f"A source's *pool* is what it has left after its removals. {_ref('pools')} splits every pool by length "
      "band and label, with CAP's not-supported answers in a column of their own. The general pool's own "
      "shares are the target: in every band, both arms take them.")
    w("")
    title("pools", "The pools by length band, source and label, with CAP added")

    def label_cells(c: Mapping[str, int], n: int, source: str | None) -> list[str]:
        """Supported (CAP's included), contradicted, not mentioned, CAP not supported; a dash for a
        label the row cannot have."""
        cap_only = source == CAP_SOURCE
        has_cap = source in (CAP_SOURCE, "scientific")
        return [_cell(_supported_count(c), n),
                "–" if cap_only else _cell(c["contradicted"], n),
                "–" if cap_only else _cell(c["not_mentioned"], n),
                _cell(c["cap_not_supported"], n) if has_cap else "–"]

    rows = []
    for band in ARM_BAND_NAMES:
        s_items = pool_band(pool_rows[ARM_SCIENTIFIC], band)
        g_items = pool_band(pool_rows[ARM_GENERAL], band)
        has_cap = band in with_cap
        rows.append(_bold([_code(band), "Scientific pool", _n(len(s_items)),
                           *label_cells(kinds(s_items), len(s_items), "scientific" if has_cap else None)]))
        rows[-1][0] = _code(band)
        for s in CAP_SCIENTIFIC_SOURCES:
            src = pool_band(pools[s].pool, band)
            if src:
                rows.append(["", CAP_ARM_SOURCES[s][1], _n(len(src)), *label_cells(kinds(src), len(src), s)])
        rows.append(_bold(["", "General pool", _n(len(g_items)), *label_cells(kinds(g_items), len(g_items), None)]))
    out.extend(_table(["Band", "Pool or source", "Items", "Supported", "Contradicted", "Not mentioned",
                       "CAP, not supported"], "llrrrrr", rows))
    read("each band shows the scientific pool, each scientific source in it, and the general pool (TRIVIA+ "
         "without CovidQA). Each label cell gives the count and its share of that row's items; a dash marks a "
         "label a source cannot have, and a source with nothing in a band is left out.")
    title("cells", "How each band and length step is matched")
    rows = []
    for plan in plans:
        first = True
        for cell in plan.cells:
            n_c = len(pool_band(cap_pool, plan.band, cell))
            matched = _code(cell.name) + (f" (merged: {_and([_code(s) for s in cell.steps])})"
                                          if len(cell.steps) > 1 else "")
            rows.append([_code(plan.band) if first else "", matched, _n(n_c), sch(plan, cell.name)])
            first = False
    out.extend(_table(["Band", "Matched as", "CAP answers in the scientific pool", "Matched on"], "llrl", rows))
    read("one row per cell the shares are matched in: a whole band, or in the longest band a length step "
         "after merges (Section 6). A cell is matched on two labels, supported and not supported, when CAP "
         "is in its scientific pool, and on three otherwise.")
    w(f"The {_say(len(no_cap))} shortest bands hold no CAP answer and are matched on three labels as before; "
      "each holds exactly the same items, in both arms, as in the version without CAP. "
      + " and ".join([_code(b) for b in with_cap if b not in LENGTH_STEPS]
                     + [f"every matched step of {_code(b)}" for b in with_cap if b in LENGTH_STEPS])
      + " hold CAP and are matched on two labels.")
    w("")

    # ---- 5 -------------------------------------------------------------------------------
    w("## 5. The two arms, band by band, with and without CAP")
    w("")
    title("sizes", "Items per band and arm, without and with CAP")
    rows = []
    for band in ARM_BAND_NAMES:
        s0, s1, g0, g1 = in_band(sci0, band), in_band(sci, band), in_band(gen0, band), in_band(gen, band)
        rows.append([_code(band), sch(plan_of[band]), _cell(len(s0), len(sci0)), _cell(len(s1), len(sci)),
                     _n(len(of(s1, CAP_SOURCE))), _change(len(s0), len(s1)),
                     _cell(len(g0), len(gen0)), _cell(len(g1), len(gen)), _change(len(g0), len(g1))])
    rows.append(_bold(["Total", "", _n(len(sci0)), _n(len(sci)), _n(n_cap), _change(len(sci0), len(sci)),
                       _n(len(gen0)), _n(len(gen)), _change(len(gen0), len(gen))]))
    out.extend(_table(["Band", "Matched on", "Scientific: without CAP", "Scientific: with CAP", "of which CAP",
                       "Change", "General: without CAP", "General: with CAP", "Change"], "llrrrrrrr", rows))
    read("each arm's items per band in the version without CAP and in this one, with the count and its share "
         "of that arm's items. *Of which CAP* counts the CAP answers among the scientific arm's items with CAP; "
         "*change* is with minus without.")
    title("label_mix", "Label mix per band with CAP, scientific and general arm side by side")
    rows = []
    for band in ARM_BAND_NAMES:
        two = band_scheme(plan_of[band]) is TWO_CLASS
        s_rows_, g_rows_ = in_band(sci, band), in_band(gen, band)
        sk, gk = kinds(s_rows_), kinds(g_rows_)

        def mix(k: Mapping[str, int], n: int, has_cap: bool) -> list[str]:
            cap_cells = ([_cell(k["cap_supported"], n), _cell(k["cap_not_supported"], n)] if has_cap else ["–", "–"])
            return [_cell(_supported_count(k), n), _cell(_not_supported_count(k), n), _cell(k["supported"], n),
                    _cell(k["contradicted"], n), _cell(k["not_mentioned"], n), *cap_cells]

        def pp(k: Mapping[str, int], n: int) -> list[float]:
            return [100 * _supported_count(k) / n, 100 * _not_supported_count(k) / n,
                    *[100 * k[x] / n for x in ("supported", "contradicted", "not_mentioned", "cap_supported",
                                               "cap_not_supported")]]

        rows.append([_code(band), sch(plan_of[band]), "Scientific", _n(len(s_rows_)), *mix(sk, len(s_rows_), two)])
        rows.append(["", "", "General", _n(len(g_rows_)), *mix(gk, len(g_rows_), False)])
        diff = [a - b for a, b in zip(pp(sk, len(s_rows_)), pp(gk, len(g_rows_)))]
        rows.append(["", "", "*Difference (pp)*", "", *[_signed(d) for d in diff[:5]],
                     *([_signed(d) for d in diff[5:]] if two else ["–", "–"])])
    out.extend(_table(["Band", "Matched on", "Arm", "Items", "Supported", "Not supported", "Other sources: supported",
                       "Contradicted", "Not mentioned", "CAP: supported", "CAP: not supported"],
                      "lllrrrrrrrr", rows))
    read("each label cell gives the count and its share of that arm's items in the band. *Supported* is the "
         "other sources' supported items plus CAP's; *not supported* is contradicted plus not mentioned plus "
         "CAP's not-supported answers; contradicted and not mentioned are always other sources' items, since "
         "CAP has neither label. The difference row is the scientific share minus the general share, in "
         "*percentage points* (pp). In a band matched on two labels only *supported* and *not supported* are "
         "matched, and the columns to their right show how each splits, which the match leaves free. In a "
         "band matched on three labels, supported, contradicted and not mentioned are each matched.")
    band_gaps = [g for g in gaps if g["cell"] is None]
    step_gaps = [g for g in gaps if g["cell"] is not None]
    wb = max(band_gaps, key=lambda g: g["max_abs_gap"])
    lab_b = max(wb["scheme"].labels, key=lambda l: abs(wb["gap"][l]))
    words2 = {"supported": "supported", "not_supported": "not supported", "contradicted": "contradicted",
              "not_mentioned": "not mentioned"}
    text = (f"On the labels each band is matched on, the largest difference between the arms in any band is "
            f"{abs(wb['gap'][lab_b]):.1f} pp ({words2[lab_b]}, {_code(wb['band'])}, matched on "
            f"{_SCHEME_WORDS[wb['scheme'].name]}).")
    if step_gaps:
        ws = max(step_gaps, key=lambda g: g["max_abs_gap"])
        lab_s = max(ws["scheme"].labels, key=lambda l: abs(ws["gap"][l]))
        n_min = min(ws["shares"][a]["n"] for a in (ARM_SCIENTIFIC, ARM_GENERAL))
        text += (f" Inside a length step it is {abs(ws['gap'][lab_s]):.1f} pp ({words2[lab_s]}, "
                 f"{_code(ws['cell'])}, matched on {_SCHEME_WORDS[ws['scheme'].name]}), a step where the arms "
                 f"hold {ws['shares'][ARM_SCIENTIFIC]['n']:,} and {ws['shares'][ARM_GENERAL]['n']:,} items, so "
                 f"one item there moves a share by up to {100 / n_min:.1f} points.")
    w(text)
    w("")
    shifts = []
    for band in with_cap:
        sk, gk = kinds(in_band(sci, band)), kinds(in_band(gen, band))
        s_ns, g_ns = _not_supported_count(sk), _not_supported_count(gk)
        shifts.append(
            f"in {_code(band)} the scientific arm's {s_ns:,} not-supported items are "
            f"{100 * sk['cap_not_supported'] / s_ns:.1f}% CAP answers, {100 * sk['contradicted'] / s_ns:.1f}% "
            f"contradicted and {100 * sk['not_mentioned'] / s_ns:.1f}% not mentioned, against "
            f"{100 * gk['contradicted'] / g_ns:.1f}% contradicted and {100 * gk['not_mentioned'] / g_ns:.1f}% not "
            f"mentioned among the general arm's {g_ns:,}")
    w("What the two-label match lets shift is the make-up of the not-supported items: " + "; ".join(shifts) + ".")
    w("")

    # ---- 6 -------------------------------------------------------------------------------
    w("## 6. Length in the three longest bands")
    w("")
    steps_text = ", ".join(_code(n) for n, _, _ in LENGTH_STEPS[long_plan.band])
    w(f"{_code(long_plan.band)} is cut into *length steps* of 20,000 characters: {steps_text}. In every step "
      "both arms take the general pool's label shares for that step, and every step holds the same share of "
      "the band in both arms, so the two arms' documents spread over the same steps. A step that one arm "
      "cannot fill is merged with its neighbour until it can be matched. Because a step's share must be "
      "equal in both arms, keeping more items in one arm can cost items in the other; as in the version "
      "without CAP, the split makes 1/*n*<sub>scientific</sub> + 1/*n*<sub>general</sub> as small as it can "
      "be (the uncertainty of a difference between the two arms' scores grows with that sum). The other "
      "long bands are matched whole.")
    w("")
    base_long = base_plan_of[long_plan.band]
    if long_plan.merges:
        parts = [f"{_code(m['step'])} joins {_code(m['merged_with'])} because {m['reason']}" for m in long_plan.merges]
        w(f"Merges in {_code(long_plan.band)} with CAP: " + "; then ".join(parts) + ". The band is matched as "
          f"{_say(len(long_plan.cells))} steps, " + _and([_code(c.name) for c in long_plan.cells])
          + f". Without CAP it was matched as {_say(len(base_long.cells))}, "
          + _and([_code(c.name) for c in base_long.cells]) + ": CAP's papers fill steps the scientific pool "
          "could not fill before.")
    else:
        w(f"No step of {_code(long_plan.band)} needed merging.")
    w("")
    title("steps", f"{_code(long_plan.band)} with CAP: items by 20,000-character steps, arm, source and label")
    s_band, g_band = in_band(sci, long_plan.band), in_band(gen, long_plan.band)

    def arm_cells(sel: Sequence[Item], n_band: int, has_cap: bool) -> list[str]:
        k = kinds(sel)
        return [_cell(len(sel), n_band), _cell(_supported_count(k), len(sel)), _cell(_not_supported_count(k), len(sel)),
                _cell(k["contradicted"], len(sel)), _cell(k["not_mentioned"], len(sel)),
                _cell(k["cap_not_supported"], len(sel)) if has_cap else "–"]

    rows = []
    for cell in long_plan.cells:
        for step_name in cell.steps:
            _, lo, hi = next(s for s in LENGTH_STEPS[long_plan.band] if s[0] == step_name)
            matched = _code(cell.name) + (", merged" if len(cell.steps) > 1 else "")
            first = True
            for arm, band_rows in ((ARM_SCIENTIFIC, s_band), (ARM_GENERAL, g_band)):
                sel = [r for r in band_rows if r["evidence_chars"] >= lo and (hi is None or r["evidence_chars"] < hi)]
                c_ = arm_cells(sel, len(band_rows), arm == ARM_SCIENTIFIC)
                rows.append([_code(step_name) if first else "", matched if first else "",
                             f"**{arm.capitalize()} arm**", f"**{c_[0]}**", *c_[1:]])
                first = False
                if arm == ARM_SCIENTIFIC:
                    for s in CAP_SCIENTIFIC_SOURCES:
                        src = of(sel, s)
                        if src:
                            k = kinds(src)
                            rows.append(["", "", CAP_ARM_SOURCES[s][1], _n(len(src)), _n(_supported_count(k)),
                                         _n(_not_supported_count(k)),
                                         "–" if s == CAP_SOURCE else _n(k["contradicted"]),
                                         "–" if s == CAP_SOURCE else _n(k["not_mentioned"]),
                                         _n(k["cap_not_supported"]) if s == CAP_SOURCE else "–"])
        if len(cell.steps) > 1:
            first = True
            for arm, arm_rows, band_rows in ((ARM_SCIENTIFIC, sci, s_band), (ARM_GENERAL, gen, g_band)):
                sel = in_cell(arm_rows, long_plan.band, cell.name)
                rows.append([f"*{_code(cell.name)} together*" if first else "", "", f"{arm.capitalize()} arm",
                             *arm_cells(sel, len(band_rows), arm == ARM_SCIENTIFIC)])
                first = False
    for arm, band_rows in ((ARM_SCIENTIFIC, s_band), (ARM_GENERAL, g_band)):
        c_ = arm_cells(band_rows, len(band_rows), arm == ARM_SCIENTIFIC)
        rows.append(_bold(["Band total" if arm == ARM_SCIENTIFIC else "", "", f"{arm.capitalize()} arm",
                           _n(len(band_rows)), *c_[1:]]))
    out.extend(_table(["Length step", "Matched as", "Arm or source", "Items", "Supported", "Not supported",
                       "Contradicted", "Not mentioned", "CAP, not supported"], "lllrrrrrr", rows))
    read("one block per length step. *Items* gives the count and its share of that arm's items in the band; each "
         "label cell gives the count and its share of that row's items (source rows give counts only). Every "
         "step is matched on two labels, supported and not supported; merged steps were matched together, so "
         "their shares match in the row that adds them up.")
    thin = [(c.name, arm, n) for c in long_plan.cells for arm, arm_rows in ((ARM_SCIENTIFIC, sci), (ARM_GENERAL, gen))
            for n in [len(in_cell(arm_rows, long_plan.band, c.name))] if n < THIN]
    if thin:
        w(f"Thin steps, with fewer than {THIN} items in an arm, where one item moves a share by several points: "
          + "; ".join(f"{_code(name)} in the {arm} arm ({n})" for name, arm, n in thin) + ".")
        w("")
    title("length_long", "Document length per arm in the three longest bands, with CAP (characters)")
    out.extend(_length_table(LONG_BANDS, sci, gen))
    read("one block per band: the shortest document, the lower quartile (a quarter of the items have shorter "
         "documents), the median, the upper quartile, the mean and the longest, counting each item's document "
         "once per item. The difference row is scientific minus general. Only the longest band is matched on "
         "length, by its steps.")
    w(_length_sentence(LONG_BANDS, sci, gen))
    w("")
    cap_len = sorted(r["evidence_chars"] for r in cap_in)
    w(f"CAP's lengths are those of each paper's main text, measured on a provisional extraction of its PDF; "
      f"the {n_cap:,} CAP answers in the arm sit on papers of {cap_len[0]:,} to {cap_len[-1]:,} characters "
      f"(median {_stat(statistics.median(cap_len))}). Once the papers are converted to text again, every "
      "length, and with it every band, step and count in this report, can move.")
    w("")

    # ---- 7 -------------------------------------------------------------------------------
    w("## 7. What CAP pushes out of the scientific arm")
    w("")
    w(f"The {_say(len(no_cap))} shortest bands do not change. {_ref('shift')} follows every source through "
      f"the bands that hold CAP, label by label; {_ref('lost')} gives what each source keeps and loses there.")
    w("")
    title("shift", "Items per source and label in the bands that hold CAP, without CAP → with CAP")
    rows = []
    for band in with_cap:
        first = True
        for s, (arm, display) in CAP_ARM_SOURCES.items():
            r0 = of(in_band(base["arms"][arm], band), s)
            r1 = of(in_band(arms[arm], band), s)
            if not r0 and not r1:
                continue
            k0, k1 = kinds(r0), kinds(r1)
            rows.append([_code(band) if first else "", display, _arrow(len(r0), len(r1)),
                         _arrow(_supported_count(k0), _supported_count(k1)),
                         "–" if s == CAP_SOURCE else _arrow(k0["contradicted"], k1["contradicted"]),
                         "–" if s == CAP_SOURCE else _arrow(k0["not_mentioned"], k1["not_mentioned"]),
                         _arrow(k0["cap_not_supported"], k1["cap_not_supported"]) if s == CAP_SOURCE else "–"])
            first = False
    out.extend(_table(["Band", "Source", "Items", "Supported", "Contradicted", "Not mentioned", "CAP, not supported"],
                      "llrrrrr", rows))
    read("each cell gives the count without CAP, then with CAP (one number when it does not change). The "
         "general arm's source is TRIVIA+ without CovidQA.")
    pushed = []
    for band in with_cap:
        for s in SCIENTIFIC_SOURCES:
            k0, k1 = kinds(of(in_band(sci0, band), s)), kinds(of(in_band(sci, band), s))
            losses = [f"{_KIND_WORDS[k]} {k0[k]:,} → {k1[k]:,}" for k in ("contradicted", "not_mentioned") if k1[k] < k0[k]]
            if losses:
                pushed.append(f"{_SHORT[s]} in {_code(band)} ({', '.join(losses)})")
    sup_lost = any(kinds(of(in_band(sci, b), s))["supported"] < kinds(of(in_band(sci0, b), s))["supported"]
                   for b in with_cap for s in SCIENTIFIC_SOURCES)
    if pushed:
        lead = ("CAP pushes out contradicted and not-mentioned items" + ("" if sup_lost else ", never supported ones")
                + ": ")
        w(lead + "; ".join(pushed) + ".")
        w("")
    # why CAP's answers win the not-supported places: the draw spreads over clusters
    best = None
    for plan in plans:
        for cell in plan.cells:
            if plan.scheme(cell.name) is not TWO_CLASS:
                continue
            ns_rows = [r for r in in_cell(sci, plan.band, cell.name) if TWO_CLASS.of(r) == LABELS_2CLASS[1]]
            n_c = len(of(ns_rows, CAP_SOURCE))
            if best is None or n_c > best[2]:
                best = (plan, cell, n_c, len(ns_rows))
    if best is not None:
        plan, cell, n_c, n_ns = best
        used = prior_usage(sci, plans, plan.band, cell.name, LABELS_2CLASS[1])
        cand = [i for i in pool_band(pool_rows[ARM_SCIENTIFIC], plan.band, cell) if TWO_CLASS.of(i) == LABELS_2CLASS[1]]
        cap_cand = [i for i in cand if i["benchmark"] == "cap"]
        cap_clusters = {i["cluster_id"] for i in cap_cand}
        fresh = sum(1 for c in cap_clusters if used[c] == 0)
        other = [(s, {i["cluster_id"] for i in cand if source_of(i) == s}) for s in SCIENTIFIC_SOURCES]
        heavy = max(((s, cl) for s, cl in other if cl), key=lambda x: min(used[c] for c in x[1]))
        heavy_used = sorted(used[c] for c in heavy[1])
        w(f"Inside the not-supported group the draw takes one item per cluster before any cluster gives a second, "
          f"counting what each cluster has already given to the arm. In {_code(cell.name)} CAP's {len(cap_cand):,} "
          f"not-supported answers sit on {len(cap_clusters):,} papers, {fresh:,} of which had given nothing to the "
          f"arm yet, while {_SHORT[heavy[0]]}'s sit on {len(heavy[1]):,} {_CLUSTER_NOUN[heavy[0]]} that had already "
          f"given {heavy_used[0]:,} to {heavy_used[-1]:,} items each. CAP's answers come before theirs and take "
          f"{n_c:,} of the {n_ns:,} not-supported places there.")
        w("")
    title("lost", "Items kept and lost per source in the bands that hold CAP")
    rows = []
    totals: dict[str, Counter] = defaultdict(Counter)
    for band in with_cap:
        first = True
        for s, (arm, display) in CAP_ARM_SOURCES.items():
            v = acc[arm].get((band, s))
            if not v:
                continue
            kept0 = len(of(in_band(base["arms"][arm], band), s))
            rows.append([_code(band) if first else "", display, _n(v["pool"]), _n(kept0), _n(v["kept"]),
                         _change(kept0, v["kept"]), _n(v["lost_to_labels"]), _n(v["lost_to_length"])])
            first = False
            totals[s].update({**v, "kept0": kept0})
    first = True
    for s, (arm, display) in CAP_ARM_SOURCES.items():
        if s in totals:
            v = totals[s]
            rows.append(_bold(["Both bands" if first else "", display, _n(v["pool"]), _n(v["kept0"]), _n(v["kept"]),
                               _change(v["kept0"], v["kept"]), _n(v["lost_to_labels"]), _n(v["lost_to_length"])]))
            first = False
    out.extend(_table(["Band", "Source", "In the pool", "Kept without CAP", "Kept with CAP", "Change",
                       "Lost to the label match", "Lost to the length match"], "llrrrrrr", rows))
    read("*in the pool* is what a source has in the band after its removals (CAP has none without CAP). The "
         "last two columns are for the version with CAP: *lost to the label match* counts the items a source "
         "could not contribute because each cell holds the general pool's label shares, and *lost to the "
         "length match* those it would have kept at those shares but gave up so that every step of the "
         "longest band holds the same share of the band in both arms. In the pool = both losses + kept with CAP.")

    # ---- 8 -------------------------------------------------------------------------------
    w("## 8. What is not matched")
    w("")
    w("The arms are matched on the label shares inside every band and step, and on document length inside the "
      "longest band, by its steps. Anything else can differ. Everything below is measured; whatever this "
      "report does not measure should not be read as matched.")
    w("")
    w(f"- **Items per band.** The arms hold different numbers of items in each band and spread differently "
      f"over the bands ({_ref('sizes')}). A score pooled over all bands weights the bands differently in the "
      "two arms, so a pooled difference between the arms mixes length into the domain difference. Compare "
      "the arms band by band.")
    partial = [c.name for c in long_plan.cells if long_plan.scheme(c.name) is TWO_CLASS
               and sum(long_plan.take[ARM_GENERAL][c.name].values()) < sum(long_plan.pool[ARM_GENERAL][c.name].values())]
    text = ("- **The split of not-supported items, where CAP is.** In the cells matched on two labels the arms "
            "match on supported against not supported only, so the shares of contradicted and not-mentioned "
            f"items are no longer matched there ({_ref('label_mix')}): a detector that handles contradictions "
            "and omissions differently can score differently in the two arms for that reason alone.")
    if partial:
        big = max(partial, key=lambda c: len(in_cell(gen, long_plan.band, c)))
        arm_k = kinds(in_cell(gen, long_plan.band, big))
        cell_obj = next(c for c in long_plan.cells if c.name == big)
        pool_k = kinds(pool_band(pool_rows[ARM_GENERAL], long_plan.band, cell_obj))
        text += (f" In {_and([_code(c) for c in partial])}, where the general arm keeps only part of its pool, "
                 "even the general arm's own split is set by the random draw rather than by its pool's shares: in "
                 f"{_code(big)} its not-supported items are {100 * arm_k['contradicted'] / _not_supported_count(arm_k):.1f}% "
                 f"contradicted, against {100 * pool_k['contradicted'] / _not_supported_count(pool_k):.1f}% in its pool.")
    w(text)
    q_sci = [r for r in sci if r["strata"]["arm_source"] in ("covidqa", CAP_SOURCE)]
    q_by_band = [100 * len([r for r in in_band(sci, b) if r["strata"]["arm_source"] in ("covidqa", CAP_SOURCE)])
                 / len(in_band(sci, b)) for b in ARM_BAND_NAMES]
    w(f"- **Task, and whether a question is shown.** Every general item is an answer judged together with its "
      f"question. In the scientific arm the CovidQA items and the CAP answers are too ({len(q_sci):,} of "
      f"{len(sci):,}, {100 * len(q_sci) / len(sci):.1f}%; {_range(q_by_band)} of a band). The rest are claims "
      "checked against an abstract (ClimateCheck) or summary sentences checked against the article they "
      "summarise (MSumBench), with no question.")
    title("claim_length", "Claim length per band, with CAP (characters)")
    rows = []
    for b in ARM_BAND_NAMES:
        s_c = [r["candidate_chars"] for r in in_band(sci, b)]
        g_c = [r["candidate_chars"] for r in in_band(gen, b)]
        c_c = [r["candidate_chars"] for r in of(in_band(sci, b), CAP_SOURCE)]
        rows.append([_code(b), _stat(statistics.median(s_c)), _stat(round(statistics.fmean(s_c), 1)),
                     _stat(statistics.median(g_c)), _stat(round(statistics.fmean(g_c), 1)),
                     _stat(statistics.median(c_c)) if c_c else "–", _stat(round(statistics.fmean(c_c), 1)) if c_c else "–"])
    out.extend(_table(["Band", "Scientific: median", "Scientific: mean", "General: median", "General: mean",
                       "CAP answers: median", "CAP answers: mean"], "lrrrrrr", rows))
    read("the length of the claim itself (the sentence or answer being judged), counted per item; the last two "
         "columns count the CAP answers alone, which are part of the scientific arm.")
    by_model = Counter(r["strata"]["answering_model"] for r in cap_in)
    with_abs = sum(1 for r in cap_in if r["strata"]["prompt_with_abstract"])
    model_parts = [f"{by_model[m]:,} by {MODEL_NAMES[m]}" for m in sorted(by_model, key=lambda m: MODEL_NAMES[m])]
    cap_claims = [r["candidate_chars"] for r in cap_in]
    w(f"- **What CAP adds that the other items do not have.** A CAP item is a whole answer, not one sentence: "
      f"the {n_cap:,} in the arm run to a median of {_stat(statistics.median(cap_claims))} characters "
      f"({_ref('claim_length')}). They were written by two small models ({_and(model_parts)}), which saw only the "
      f"paper's title and first author and, for {with_abs:,} of the {n_cap:,}, the start of its abstract: they "
      "never saw the paper beyond that. Each was labelled once, by the annotator who wrote the question, so no "
      "figure for agreement between annotators exists.")
    title("clusters", "Clusters and effective sample size per band, with CAP")
    rows = []
    for b in ARM_BAND_NAMES:
        for arm, arm_rows in ((ARM_SCIENTIFIC, sci), (ARM_GENERAL, gen)):
            cs = cluster_summary(in_band(arm_rows, b))
            rows.append([_code(b) if arm == ARM_SCIENTIFIC else "", arm.capitalize(), _n(cs["n"]), _n(cs["clusters"]),
                         _n(cs["multi"]), f"{cs['kish']:.2f}", "–" if math.isnan(cs["rho"]) else f"{cs['rho']:.3f}",
                         "–" if math.isnan(cs["deff"]) else f"{cs['deff']:.2f}",
                         "–" if math.isnan(cs["n_eff"]) else _n(cs["n_eff"])])
    out.extend(_table(["Band", "Arm", "Items", "Clusters", "Clusters with 2+ items", "Items per cluster (Kish)",
                       "Label correlation within clusters", "Design effect", "Effective items"],
                      "llrrrrrrr", rows))
    read("a cluster is a claim (ClimateCheck), an answer (TRIVIA+), an article (MSumBench) or a paper (CAP). "
         "*Items per cluster (Kish)* is the size of the cluster an average item sits in (sum of squared sizes "
         "divided by the number of items). *Label correlation within clusters* says how much more alike the "
         "supported / not-supported labels of one cluster's items are than those of items in different clusters "
         "(one-way analysis of variance; 0 means not at all, and a negative estimate is treated as 0). The "
         "*design effect* is 1 + (Kish size − 1) × correlation, and *effective items* is items divided by the "
         "design effect: roughly how many independent items the band's labels are worth. Where most clusters "
         "hold a single item, the correlation rests on the few that hold more and is imprecise.")
    eff = []
    for b in with_cap:
        c0, c1 = cluster_summary(in_band(sci0, b)), cluster_summary(in_band(sci, b))
        eff.append(f"{_code(b)} from {_n(c0['n_eff'])} to {_n(c1['n_eff'])} while its items go from "
                   f"{c0['n']:,} to {c1['n']:,}")
    tops = []
    for b in with_cap:
        t_rows = of(in_band(sci, b), top)
        sup = _supported_count(kinds(t_rows))
        tops.append(f"in {_code(b)} {len(t_rows):,} of the arm's {len(in_band(sci, b)):,} items come from "
                    f"{len({r['cluster_id'] for r in t_rows}):,} {_SHORT[top]} {_CLUSTER_NOUN[top]}"
                    + (", all of them supported" if sup == len(t_rows) else f", {100 * sup / len(t_rows):.1f}% "
                       "of them supported"))
    w(f"- **Clusters and effective sample size** differ between the arms band by band ({_ref('clusters')}). "
      "Adding CAP lowers the scientific arm's effective items in the bands that hold it, although it raises "
      f"their items: {'; '.join(eff)}. The two-label match fills those bands with items from a few large "
      f"clusters: {'; '.join(tops)}.")
    shared = res["facts"]["shared_document"]
    s_sh = sum(v["shared"] for v in shared[ARM_SCIENTIFIC].values())
    g_sh = sum(v["shared"] for v in shared[ARM_GENERAL].values())
    w(f"- **Documents shared across clusters.** {s_sh:,} scientific items ({100 * s_sh / len(sci):.1f}%) and "
      f"{g_sh:,} general items ({100 * g_sh / len(gen):.1f}%) have a document that also belongs to another "
      "cluster in the same arm. A CAP paper is its own cluster, so CAP adds none. Resampling clusters treats "
      "such items as independent, so the effective sizes above are, if anything, too high.")
    n26 = len(of(sci, "climatecheck_train2026"))
    w(f"- **Labels published before the test split's.** {n26:,} of the scientific arm's {len(sci):,} items "
      f"({100 * n26 / len(sci):.1f}%) come from the ClimateCheck train 2026 portion, whose gold labels have been "
      f"public since {_long_date(LABELS_PUBLIC_DATE)}. CAP's labels are public too: the release used here, of "
      f"{_long_date(RELEASE_DATE)}, carries all of them ({n_cap:,} items, {100 * n_cap / len(sci):.1f}%). A "
      "detector whose training data runs past those dates may have seen them.")
    thin_all = [(p.band, c.name, arm, n) for p in plans for c in p.cells
                for arm, rows_ in ((ARM_SCIENTIFIC, sci), (ARM_GENERAL, gen))
                for n in [len(in_cell(rows_, p.band, c.name))] if n < THIN]
    thin_bands = [(b, arm) for b in ARM_BAND_NAMES for arm, rows_ in ((ARM_SCIENTIFIC, sci), (ARM_GENERAL, gen))
                  if len(in_band(rows_, b)) < THIN]
    if thin_bands:
        raise BandMatchError(f"a band holds fewer than {THIN} items in an arm: {thin_bands}; revise the report")
    if thin_all:
        one = len(thin_all) == 1
        w(f"- **Small steps.** No band holds fewer than {THIN} items in either arm, but "
          f"{'one length step does' if one else 'some length steps do'}: "
          + "; ".join(f"{_code(c)} ({n} in the {a} arm)" for _, c, a, n in thin_all)
          + f". {'Its' if one else 'Their'} label shares can differ by many points from rounding alone "
          f"({_ref('steps')}).")
    by_level = {}
    for plan in plans:
        by_level[plan.band] = {r["strata"]["arm_source"] for r in in_band(sci, plan.band)}
        if plan.band in LENGTH_STEPS:
            for c in plan.cells:
                by_level[c.name] = {r["strata"]["arm_source"] for r in in_cell(sci, plan.band, c.name)}
    single: dict[str, list[str]] = defaultdict(list)
    for name, srcs in by_level.items():
        families = {"climatecheck" if x.startswith("climatecheck") else x for x in srcs}
        if len(families) == 1:
            label = "ClimateCheck" if families == {"climatecheck"} else CAP_ARM_SOURCES[next(iter(srcs))][1]
            single[label].append(_code(name))
    if single:
        phrases = [f"{_and(levels)} hold{'s' if len(levels) == 1 else ''} {src} items only"
                   for src, levels in single.items()]
        w("- **Source and length go together inside the scientific arm.** Which source fills a band changes with "
          "length (" + _ref("steps") + "): " + ", and ".join(phrases) + ". A length effect measured inside the "
          "scientific arm is partly a difference between its sources.")
    w("- **Not measured here**, among other things: how each benchmark's labels were annotated and how well the "
      "annotators agreed, the topics of the documents, and how the texts were prepared (MSumBench's articles "
      "are lower-cased, with special characters removed; CAP's papers have yet to be converted to text). "
      "Nothing in this report shows that these differences are harmless.")
    w("")

    report = "\n".join(line for line in out if line is not None).rstrip() + "\n"
    if emitted != list(_TABLES):
        raise BandMatchError(f"the report emitted tables {emitted}, expected {list(_TABLES)}")
    found = re.search(_FORBIDDEN_IN_REPORT, report)
    if found:
        raise BandMatchError(f"the report mentions {found.group(0)!r}: a path, script or internal reference")
    return report


def _not_supported_count(k: Mapping[str, int]) -> int:
    return k["contradicted"] + k["not_mentioned"] + k["cap_not_supported"]


def _binding(plan: BandPlan, cell: str) -> set[str]:
    """The labels the scientific arm uses up in a cell: what holds its size there."""
    return {label for label in plan.scheme(cell).labels
            if plan.take[ARM_SCIENTIFIC][cell][label] == plan.pool[ARM_SCIENTIFIC][cell][label]}


# ---------------------------------------------------------------------------------------
# console summary
# ---------------------------------------------------------------------------------------
def print_summary(built: Mapping[str, Any]) -> None:
    res, base = built["cap"], built["base"]
    print("=" * 78)
    print("BAND-MATCHED ARMS WITH CAP — a projection (no item file is written)")
    print("=" * 78)
    for name, pool in res["pools"].items():
        drops = ", ".join(f"{d['rule']} {sum(d['removed'].values())}" for d in pool.drops) or "none"
        print(f"  {name:24s} released {sum(pool.released.values()):5d}  drops: {drops}  -> pool {len(pool.pool)}")
    for plan in res["plans"]:
        print(f"\n  {plan.band}")
        for m in plan.merges:
            print(f"    merge: {m['step']} ({m['reason']}) + {m['merged_with']} -> {m['into']}")
        for c in plan.cells:
            g, s = plan.pool[ARM_GENERAL][c.name], plan.pool[ARM_SCIENTIFIC][c.name]
            tg, ts = plan.take[ARM_GENERAL][c.name], plan.take[ARM_SCIENTIFIC][c.name]
            print(f"    {c.name:10s} [{plan.scheme(c.name).name}] pool gen {sum(g.values()):5d} {tuple(g.values())}  "
                  f"sci {sum(s.values()):5d} {tuple(s.values())}  cap sci {plan.capacity[ARM_SCIENTIFIC][c.name]:5d}  ->  "
                  f"gen {sum(tg.values()):4d} {tuple(tg.values())}  sci {sum(ts.values()):4d} {tuple(ts.values())}")
        if plan.choice:
            ch = plan.choice
            for cand in ch["candidates"]:
                flag = " <- chosen" if cand is ch["chosen"] else (" (max total)" if cand is ch["max_total"] else "")
                print(f"      breakpoint {cand['breakpoint']}: gen {cand['n_general']:4d} {cand['general']}  "
                      f"sci {cand['n_scientific']:4d} {cand['scientific']}  1/n+1/n={cand['objective']:.5f}{flag}")
    for arm in (ARM_SCIENTIFIC, ARM_GENERAL):
        print(f"\n  {arm}: {len(base['arms'][arm])} without CAP -> {len(res['arms'][arm])} with CAP")
        for band in ARM_BAND_NAMES:
            b0 = sum(1 for r in base["arms"][arm] if r["strata"]["arm_band"] == band)
            b1 = [r for r in res["arms"][arm] if r["strata"]["arm_band"] == band]
            n_cap = sum(1 for r in b1 if r["strata"]["arm_source"] == CAP_SOURCE)
            print(f"    {band:8s} {b0:5d} -> {len(b1):5d}  (CAP {n_cap})")


# ---------------------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------------------
def _main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--dry-run", action="store_true", help="build and check everything; write nothing")
    parser.add_argument("--force", action="store_true", help="overwrite the report")
    parser.add_argument("--triviaplus-path", default=str(DEFAULT_PARQUET))
    args = parser.parse_args(argv)
    for stream in (sys.stdout, sys.stderr):
        if hasattr(stream, "reconfigure"):
            stream.reconfigure(encoding="utf-8", errors="replace")
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(name)s: %(message)s")
    for noisy in ("httpx", "huggingface_hub", "urllib3", "filelock"):
        logging.getLogger(noisy).setLevel(logging.WARNING)

    if REPORT_PATH.exists() and not (args.dry_run or args.force):   # refuse before anything loads
        print(f"⛔ refusing to overwrite {REPORT_PATH}. Use --force to rewrite it, or --dry-run to "
              "build and check without writing.", file=sys.stderr)
        return 1
    try:
        built = build_cap(args.triviaplus_path)
        report = render_cap_report(built)
    except BandMatchError as exc:
        print(f"⛔ build stopped: {exc}", file=sys.stderr)
        return 1
    print_summary(built)
    if args.dry_run:
        print(f"\ndry run — nothing written (the report would be {len(report):,} characters)")
        return 0
    write_text_retry(REPORT_PATH, report)
    print(f"\n  wrote {REPORT_PATH} (a projection: no item file is written)")
    return 0


if __name__ == "__main__":
    raise SystemExit(_main())
