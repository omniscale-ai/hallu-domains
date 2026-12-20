"""Band-matched arms with four benchmarks and equal band shares — CAP joins the scientific arm.

Why. When a detector's F1 falls in a longer length band, the fall can come from the length, from the
domain, or from a different mix of labels in that band; and when the two arms are compared as wholes,
a different spread over the bands mixes length into the domain difference. So the arms are matched
three ways: inside every band the label shares are the same; every band holds the same share of both
arms; and in ``>=20K`` the documents fall into the same 20,000-character steps in the same proportions.

    scientific arm  ClimateCheck test (1,904 claim-abstract pairs)
                    + ClimateCheck train, 2026 portion (1,879 pairs; labels public 15 Dec 2025)
                    + TRIVIA+ CovidQA sentences
                    + MSumBench medical claims (summary sentences, PubMed Central articles)
                    + CAP English answers (588; two labels only)
    general arm     TRIVIA+ without CovidQA

Drops, before any matching: the band-matched arms' for the first four sources (asserted in
``src.sample_bandmatched_arms``); for CAP the CAP audit's Section 4 (190 answers, five groups), then the
answer-location check (the answers of a question whose recorded section starts after the reference
list: the detector is given the text before it, ``cap_english.check_answer_locations``), then the
exact-copy de-duplication rule. Each answer counts once, under the first rule that removes it.

Two stages.

1. **The label match** (``build_label_matched``) — the band-matched arms' machinery (``match_sources``)
   over their pools plus CAP's: bands ``<1K`` … ``5K-12K`` matched on three labels, ``12K-20K`` and ``>=20K``
   on two (supported / not supported) in every cell, because CAP has only two (``scheme_for_four``); inside
   the two-label cells the general arm is drawn on three labels at its own pool's shares, so its
   contradicted / not-mentioned split stays its pool's (``general_draw_scheme_four``). Every band below
   20K keeps every general item and as many scientific items as the shares allow; ``>=20K`` is cut into
   20K steps with equal step shares (``choose_long_band``). These arms are an intermediate: pinned by
   sha256 (``LABEL_MATCHED_SHA256``), never written. Bands 1-4 are the band-matched arms' rows (asserted).
2. **The equal band shares** (``equalise``) — the method of ``src.sample_bandmatched_equal_bands`` on
   those arms: every band is cut to a share common to both arms, the shares chosen to minimise
   1/n_scientific + 1/n_general over the breakpoints (``choose_band_shares``), each band's size split
   over its steps and labels at the label stage's own targets (the scientific arm on two labels and the
   general arm on three in the two longest bands), the items drawn by the matched arms' round-robin from what the
   label stage holds. Every row is a verbatim row of the label stage.

Every CAP row carries the binary-only marker (``strata.gold_scheme``): ``gold_3class`` None,
``gold_binary`` CAP's own label, never a contradicted / not-mentioned label.

A CAP answer's length is its paper's MinerU markdown, the document the detector
reads (``src.loaders.cap_markdown``: picture links removed, every whitespace run one character), for all 96
papers of CAP's pool; ``strata.length_source`` says so. The provisional pdftotext extraction still drives
Section 4's removals, the answer-location check and the spaced-letter measure, and nothing else. An earlier
draw banded CAP by that extraction; this one replaces it.

    python -m src.sample_bandmatched_arms_four --dry-run      # build and check everything; write nothing
    python -m src.sample_bandmatched_arms_four                # write both arms + the report
    python -m src.sample_bandmatched_arms_four --report-only  # re-check the arms, rewrite the report
    python -m src.sample_bandmatched_arms_four --force        # redraw (a decision, not a fix)

The item ids are the loaders' own, so they are shared with earlier runs: any run on these files
needs a fresh ``--cache-dir``. ``strata.arm`` is stamped, so the matched arms' guards apply.
A CAP row cannot be scored at any comparison scope yet: ``score.select_scope`` refuses a gold of None.

This module makes no API call.
"""

from __future__ import annotations

import argparse
import logging
import math
import re
import statistics
import sys
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any, Final, Iterable, Mapping, Sequence

from src.artifacts import sha256_bytes, sidecar_path, verify_sha256, write_items, write_sha256, write_text_retry
from src.loaders.cap_english import (
    DEFAULT_TEXT_DIR as CAP_TEXT_DIR,
)
from src.loaders.cap_english import flat as cap_english_flat
from src.loaders.cap_english import (
    LABELS_2CLASS,
    LOCATION_ORDER,
    LOCATION_STATUSES,
    MODEL_NAMES,
    REMOVAL_NAMES,
    REMOVAL_ORDER,
    SPACED_LETTERS,
    AnswerLocation,
    check_answer_locations,
    load_cap_answers,
    validate_answer_record,
)
from src.loaders import cap_markdown
from src.loaders.cap_english import RELEASE_COMMIT as CAP_RELEASE_COMMIT
from src.loaders.cap_english import RELEASE_DATE as CAP_RELEASE_DATE
from src.loaders.climatecheck_train2026 import LABELS_PUBLIC_DATE
from src.loaders.msumbench import RELEASE_COMMIT as MSUMBENCH_RELEASE_COMMIT
from src.loaders.triviaplus import DEFAULT_PARQUET
from src.paths import BANDMATCHED_FOUR_ARM_ITEMS
from src.sample_bandmatched_arms import (
    _FORBIDDEN_IN_REPORT,
    LABELS,
    LENGTH_STEPS,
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
    _within_rounding,
    cluster_summary,
    match_sources,
    prepare_sources,
    serialize,
    shared_documents,
)
from src.sample_bandmatched_arms_cap import (
    CAP_ARM_SOURCES,
    CAP_ID_PATTERNS,
    CAP_SCIENTIFIC_SOURCES,
    CAP_SOURCE,
    TWO_CLASS,
    check_current_version,
    kinds,
    prepare_cap,
)
from src.sample_bandmatched_equal_bands import (
    BandTarget,
    band_feasible,
    choose_band_shares,
    draw_arm,
    held_counts,
    plan_counts,
)
from src.sample_matched_arms import ARM_BAND_NAMES, ARM_GENERAL, ARM_SCIENTIFIC, LONG_BANDS, SHORT_BANDS, arm_band
from src.schema import GOLD_SCHEME_BINARY_ONLY, GOLD_SCHEME_FIELD, Item, is_binary_only, validate_item

logger = logging.getLogger(__name__)

__all__ = [
    "GENERAL_ITEMS_PATH",
    "LABEL_MATCHED_SHA256",
    "REPORT_PATH",
    "SCIENTIFIC_ITEMS_PATH",
    "TWO_LABEL_BANDS",
    "build_four",
    "build_label_matched",
    "equalise",
    "general_draw_scheme_four",
    "mark_binary_only",
    "render_four_report",
    "scheme_for_four",
]

# ---------------------------------------------------------------------------------------
# constants
# ---------------------------------------------------------------------------------------
ARMS: Final[tuple[str, str]] = (ARM_SCIENTIFIC, ARM_GENERAL)
SCIENTIFIC_ITEMS_PATH: Final[Path] = BANDMATCHED_FOUR_ARM_ITEMS["scientific"]
GENERAL_ITEMS_PATH: Final[Path] = BANDMATCHED_FOUR_ARM_ITEMS["general"]
ITEM_PATHS: Final[dict[str, Path]] = {ARM_SCIENTIFIC: SCIENTIFIC_ITEMS_PATH, ARM_GENERAL: GENERAL_ITEMS_PATH}
REPORT_PATH: Final[Path] = Path("structural_analysis/matched_arms/6-band-matched-arms-four-benchmarks-equal-bands.md")
OUTPUTS: Final[tuple[Path, ...]] = (SCIENTIFIC_ITEMS_PATH, sidecar_path(SCIENTIFIC_ITEMS_PATH),
                                    GENERAL_ITEMS_PATH, sidecar_path(GENERAL_ITEMS_PATH), REPORT_PATH)

#: The bands matched on two labels, supported / not supported (CAP has only these two). The other
#: four bands are matched on three, exactly as in the band-matched arms.
TWO_LABEL_BANDS: Final[tuple[str, ...]] = ("12K-20K", ">=20K")
THREE_LABEL_BANDS: Final[tuple[str, ...]] = tuple(b for b in ARM_BAND_NAMES if b not in TWO_LABEL_BANDS)

#: The drop step the answer-location check writes into CAP's pool.
LOCATION_RULE: Final[str] = "location"

#: The equal-band draw's generators are its own (``src.sample_bandmatched_equal_bands``' say ``bandmatched_equalbands``).
EQUAL_TAG: Final[str] = "bandmatched_four_equalbands"

#: The label stage's two arms: sha256 of each arm's bytes (``serialize``). The equal band shares are a
#: subset of exactly these rows; a drift stops the build. Pinned with CAP banded by its markdown
#: lengths; an earlier build with extraction lengths had 15a7c59f6a89… / cca147e93e88….
LABEL_MATCHED_SHA256: Final[dict[str, str]] = {
    ARM_SCIENTIFIC: "4e77ffc99415db3f60aedd2927cfe712b2d4104f4b63f076d0988af51d7efdeb",
    ARM_GENERAL: "dea3574713229931b8f46fb14f21603a30772b091e09fcd0b85fe1bc34917d96",
}

# --- what this build measured, pinned so a drift stops it (never adjusted) ----------------------
#: The answer-location check: status -> questions (98 in all).
EXPECTED_LOCATION_STATUS: Final[dict[str, int]] = {
    "main_text": 97, "after_references": 0, "not_placed": 0, "not_given": 1,
}
#: Questions placed by their first heading-form line while lines of the same form also stand after
#: the reference list (numbered list items, table cells and footnote numbers; all 15 were read, and
#: none is a section heading).
EXPECTED_LOCATION_LATER: Final[int] = 15
#: What the location check removes from what Section 4 leaves: (answers, supported, not supported).
EXPECTED_LOCATION_DROP: Final[tuple[int, int, int]] = (0, 0, 0)
#: The de-duplication rule on CAP after Section 4 and the location check: rule -> (answers, supported, not supported).
EXPECTED_CAP_DEDUP_FOUR: Final[dict[str, tuple[int, int, int]]] = {
    "dedup_conflict": (0, 0, 0), "dedup_duplicate": (20, 7, 13),
}
#: Words broken into spaced letters, per paper, on the whole extracted text (the CAP audit's sign of
#: a machine-read scan): (papers above ``OCR_MAX_DIGITAL``, fewest and most in them, most elsewhere).
OCR_MAX_DIGITAL: Final[int] = 2
EXPECTED_OCR: Final[tuple[int, int, int, int]] = (5, 47, 268, 2)


# ---------------------------------------------------------------------------------------
# the label schemes and the binary-only marker
# ---------------------------------------------------------------------------------------
def scheme_for_four(scientific_in_cell: Sequence[Item]) -> LabelScheme:
    """Two labels in ``12K-20K`` and ``>=20K``, three in every other band — by band, whatever the
    cell's pool holds. Read off the items' band; an empty cell has no band to read and gets three,
    which never decides anything (``why_unmatchable`` stops at an empty pool before any label)."""
    bands = {arm_band(i["evidence_chars"]) for i in scientific_in_cell}
    if len(bands) > 1:
        raise BandMatchError(f"a cell spans two bands: {sorted(bands)}")
    return TWO_CLASS if bands & set(TWO_LABEL_BANDS) else THREE_CLASS


def general_draw_scheme_four(scheme: LabelScheme) -> LabelScheme | None:
    """The general arm draws a two-label cell on three labels, at its own pool's shares."""
    return THREE_CLASS if scheme is TWO_CLASS else None


def mark_binary_only(record: Mapping[str, Any]) -> dict[str, Any]:
    """A copy of a CAP loader record with the binary-only marker in its strata — nothing else changes."""
    if GOLD_SCHEME_FIELD in record["strata"]:
        raise BandMatchError(f"{record['item_id']}: the loader already sets {GOLD_SCHEME_FIELD}")
    out = dict(record)
    out["strata"] = {**record["strata"], GOLD_SCHEME_FIELD: GOLD_SCHEME_BINARY_ONLY}
    return out


def validate_cap_item(record: dict[str, Any]) -> None:
    """A CAP row is checked twice: against CAP's record contract and against the item contract,
    whose one binary-only case it must meet."""
    validate_answer_record(record)
    if not is_binary_only(record):
        raise BandMatchError(f"{record['item_id']}: a CAP row without the binary-only marker")
    validate_item(record)


# ---------------------------------------------------------------------------------------
# CAP's pool: Section 4, the answer-location check, the de-duplication rule
# ---------------------------------------------------------------------------------------
def _two(c: Mapping[str, int]) -> tuple[int, int, int]:
    return (sum(c.values()), c.get(LABELS_2CLASS[0], 0), c.get(LABELS_2CLASS[1], 0))


def ocr_signature(papers: Iterable[str], text_dir: Path | str = CAP_TEXT_DIR) -> dict[str, int]:
    """Per paper, how many words its whole extracted text breaks into spaced letters (the CAP audit's
    measure of a machine-read scan, ``SPACED_LETTERS``)."""
    text_dir = Path(text_dir)
    return {p: len(SPACED_LETTERS.findall((text_dir / f"{p}.txt").read_text(encoding="utf-8")))
            for p in sorted(papers)}


#: Where a CAP row's length comes from.
LENGTH_SOURCE: Final[str] = "markdown"


def markdown_texts(papers: Iterable[str]) -> dict[str, str]:
    """Each paper's markdown as its length is measured: picture links removed, whitespace runs collapsed
    (``cap_markdown.markdown_length`` is the length of exactly this text). A paper without markdown stops the build
    (``CapMarkdownError``): it could be neither banded nor read."""
    return {p: cap_english_flat(cap_markdown.strip_image_links(cap_markdown.load_paper(p).text))
            for p in sorted(set(papers))}


def markdown_record(record: Mapping[str, Any], texts: Mapping[str, str]) -> dict[str, Any]:
    """A CAP record measured on its paper's markdown: ``evidence`` and ``evidence_chars`` from the markdown,
    ``strata.length_source`` in place of the extraction's ``main_text_provisional``. Nothing else changes."""
    text = texts[record["strata"]["paper"]]
    strata = {k: v for k, v in record["strata"].items() if k != "main_text_provisional"}
    return {**record, "evidence": text, "evidence_chars": len(text),
            "strata": {**strata, "length_source": LENGTH_SOURCE}}


def prepare_cap_four(group_offset: int) -> tuple[SourcePool, dict[str, Any]]:
    """CAP English after Section 4, the answer-location check and the de-duplication rule, every record marked
    binary-only. Every count is asserted against the CAP audit or this build's pinned measurement."""
    answers = load_cap_answers()              # the census and Section 4 asserted inside
    located = check_answer_locations(answers)  # the audit's Table 2 asserted inside
    statuses = Counter(loc.status for loc in located.values())
    got = {s: statuses.get(s, 0) for s in LOCATION_STATUSES}
    if got != EXPECTED_LOCATION_STATUS:
        raise BandMatchError(f"the answer-location check gives {got}, expected {EXPECTED_LOCATION_STATUS}. "
                             "STOP and report.")
    later = sum(1 for loc in located.values() if loc.later)
    if later != EXPECTED_LOCATION_LATER:
        raise BandMatchError(f"{later} placed locations also have heading-form lines after the reference list, "
                             f"expected {EXPECTED_LOCATION_LATER}: read them again before trusting the check.")
    after = frozenset(p for p, loc in located.items() if loc.status == "after_references")
    pool, facts = prepare_cap(group_offset, extra_drops=[(LOCATION_RULE, lambda r: r["strata"]["paper"] in after)],
                              expected_dedup=EXPECTED_CAP_DEDUP_FOUR)
    rules = [d["rule"] for d in pool.drops]
    if rules != [f"section4:{k}" for k in REMOVAL_ORDER] + [LOCATION_RULE, "dedup_conflict", "dedup_duplicate"]:
        raise BandMatchError(f"CAP's drops are {rules}")
    loc_drop = pool.drops[len(REMOVAL_ORDER)]
    if _two(loc_drop["removed"]) != EXPECTED_LOCATION_DROP:
        raise BandMatchError(f"the location check removes {_two(loc_drop['removed'])} (answers, supported, not "
                             f"supported), expected {EXPECTED_LOCATION_DROP}. STOP and report.")
    # Every pool paper banded by its markdown. A record of a paper Section 4 removed whole (no
    # markdown was made for it) keeps its extraction record: it is never in the pool, so never drawn.
    texts = markdown_texts(r["strata"]["paper"] for r in pool.pool)
    pool.population = [markdown_record(r, texts) if r["strata"]["paper"] in texts else r
                       for r in pool.population]
    pool.pool = [markdown_record(r, texts) for r in pool.pool]
    pool.population = [mark_binary_only(r) for r in pool.population]
    pool.pool = [mark_binary_only(r) for r in pool.pool]
    ocr = ocr_signature(located)
    over = [n for n in ocr.values() if n > OCR_MAX_DIGITAL]
    got_ocr = (len(over), min(over, default=0), max(over, default=0),
               max((n for n in ocr.values() if n <= OCR_MAX_DIGITAL), default=0))
    if got_ocr != EXPECTED_OCR:
        raise BandMatchError(f"spaced-letter words per paper give {got_ocr}, expected {EXPECTED_OCR}")
    return pool, {**facts, "located": located, "ocr": ocr}


# ---------------------------------------------------------------------------------------
# stage 1: the label match
# ---------------------------------------------------------------------------------------
def build_label_matched(triviaplus_path: Path | str = DEFAULT_PARQUET) -> dict[str, Any]:
    """The band-matched arms from their pools (checked byte for byte against their files and report), then the
    four-benchmark label match from the same pools plus CAP's, pinned by ``LABEL_MATCHED_SHA256``."""
    pools, facts = prepare_sources(triviaplus_path)
    base = match_sources(pools, dict(facts))
    frozen = check_current_version(base)
    cap_pool, cap_facts = prepare_cap_four(len(facts["dedup_plan"]["groups"]))
    all_pools = {name: (cap_pool if name == CAP_SOURCE else pools[name]) for name in CAP_ARM_SOURCES}
    facts_four = {**facts, "dedup_plan": {**facts["dedup_plan"],
                                          "keep": {**facts["dedup_plan"]["keep"], **cap_facts["keep"]}}}
    result = match_sources(all_pools, facts_four, sources=CAP_ARM_SOURCES, scheme_for=scheme_for_four,
                           validate_two_class=validate_cap_item, id_patterns=CAP_ID_PATTERNS,
                           general_draw_scheme_for=general_draw_scheme_four)
    check_label_matched(result, frozen, cap_facts)
    for arm in ARMS:
        digest = sha256_bytes(serialize(result["arms"][arm]))
        if digest != LABEL_MATCHED_SHA256[arm]:
            raise BandMatchError(f"the label-matched {arm} arm has sha256 {digest}, pinned "
                                 f"{LABEL_MATCHED_SHA256[arm]}: the data or the code changed. STOP — do not "
                                 "re-pin without finding out why.")
    return {"label_matched": result, "base": base, "cap_facts": cap_facts}


def _rows(rows: Sequence[Item], band: str, cell: str | None = None) -> list[Item]:
    return [r for r in rows if r["strata"]["arm_band"] == band and (cell is None or r["strata"]["arm_step"] == cell)]


def general_split(rows: Sequence[Mapping[str, Any]]) -> tuple[int, int]:
    """(contradicted, not mentioned) among rows."""
    c = Counter(r["gold_3class"] for r in rows)
    return c.get("contradicted", 0), c.get("not_mentioned", 0)


def _check_rows(arms: Mapping[str, Sequence[Item]]) -> None:
    """Row-level promises that hold at both stages."""
    for arm, rows in arms.items():
        for r in rows:
            cap = r["strata"]["arm_source"] == CAP_SOURCE
            if cap != (r["benchmark"] == "cap") or cap != is_binary_only(r) or cap != (r["gold_3class"] is None):
                raise BandMatchError(f"{r['item_id']}: CAP, the binary-only marker and a missing three-class "
                                     "label do not agree")
            if cap and (arm != ARM_SCIENTIFIC or r["strata"]["arm_band"] not in TWO_LABEL_BANDS):
                raise BandMatchError(f"{r['item_id']}: a CAP answer outside the two-label bands of the scientific arm")
            if any(r[f] is not None for f in ("evidence", "query", "candidate")):
                raise BandMatchError(f"{r['item_id']} carries source text")
            validate_item(r)
    general = arms[ARM_GENERAL]
    if any(r["strata"].get("src") == "covid" or r["strata"].get("is_supplementary") or r["benchmark"] != "triviaplus"
           for r in general):
        raise BandMatchError("the general arm holds an item that is not a TRIVIA+ general sentence")
    ids = [r["item_id"] for rows in arms.values() for r in rows]
    if len(ids) != len(set(ids)):
        raise BandMatchError("an item id repeats")


def check_label_matched(result: Mapping[str, Any], frozen: Mapping[str, Sequence[Item]],
                        cap_facts: Mapping[str, Any]) -> None:
    """The label stage's promises beyond ``check_arms`` (which ``match_sources`` already ran)."""
    arms, plans, pools = result["arms"], result["plans"], result["pools"]
    for plan in plans:   # the schemes, by band; the general arm's finer draw exactly where they are two
        want = TWO_CLASS if plan.band in TWO_LABEL_BANDS else THREE_CLASS
        for cell in plan.cells:
            if plan.scheme(cell.name) is not want:
                raise BandMatchError(f"{plan.band}/{cell.name} is matched on {plan.scheme(cell.name).name}")
        finer = plan.draw.get(ARM_GENERAL, {})
        if set(finer) != ({c.name for c in plan.cells} if want is TWO_CLASS else set()) or set(plan.draw) - {ARM_GENERAL}:
            raise BandMatchError(f"{plan.band}: the general arm's finer draw is not exactly its two-label cells")
        for name, d in finer.items():   # its contradicted / not-mentioned split, within rounding of its pool's
            got_c, got_n = general_split(_rows(arms[ARM_GENERAL], plan.band, name))
            pool_c, pool_n = d["pool"]["contradicted"], d["pool"]["not_mentioned"]
            if pool_c + pool_n and not _within_rounding({"c": got_c, "n": got_n}, {"c": pool_c, "n": pool_n}):
                raise BandMatchError(f"general {plan.band}/{name}: contradicted / not mentioned {got_c} / {got_n} "
                                     f"is not within rounding of the pool's {pool_c} / {pool_n}")
    _check_rows(arms)
    for band in THREE_LABEL_BANDS:   # bands 1-4: the band-matched arms' rows, by id and byte for byte
        for arm in ARMS:
            now = sorted(_rows(arms[arm], band), key=lambda r: r["item_id"])
            before = sorted(_rows(frozen[arm], band), key=lambda r: r["item_id"])
            if serialize(now) != serialize(before):
                raise BandMatchError(f"band {band}: the {arm} rows differ from the three-benchmark version's")
    after = {p for p, loc in cap_facts["located"].items() if loc.status == "after_references"}
    if any(r["strata"].get("paper") in after for r in arms[ARM_SCIENTIFIC] if r["benchmark"] == "cap"):
        raise BandMatchError("an answer located after the reference list reached the scientific arm")
    for name, pool in pools.items():   # every pool closes on its own labels
        key = TWO_CLASS.of if name == CAP_SOURCE else (lambda i: i["gold_3class"])
        if pool.left_after(len(pool.drops) - 1) != Counter(key(i) for i in pool.pool):
            raise BandMatchError(f"{name}: released minus the drops does not equal the pool")


# ---------------------------------------------------------------------------------------
# stage 2: the equal band shares (src.sample_bandmatched_equal_bands' method on the label-matched arms)
# ---------------------------------------------------------------------------------------
def four_targets(plans: Sequence[BandPlan]) -> dict[str, list[BandTarget]]:
    """Per arm, every band's cells, label targets and step weights, exactly as the label stage used them:
    the general pool's three labels in bands 1-4 for both arms; in the two-label bands its two labels
    for the scientific arm and, for the general arm, the three labels it was drawn on there."""
    out: dict[str, list[BandTarget]] = {arm: [] for arm in ARMS}
    for plan in plans:
        names = tuple(c.name for c in plan.cells)
        bounds = {c.name: (c.lo, c.hi) for c in plan.cells}
        steps = dict(zip(names, plan.weights)) if plan.weights is not None else None
        finer = plan.draw.get(ARM_GENERAL, {})
        for arm in ARMS:
            if arm == ARM_GENERAL and finer:
                schemes = {n: finer[n]["scheme"] for n in names}
                labels = {n: dict(finer[n]["pool"]) for n in names}
            else:
                schemes = {n: plan.scheme(n) for n in names}
                labels = {n: dict(plan.pool[ARM_GENERAL][n]) for n in names}
            out[arm].append(BandTarget(plan.band, names, bounds, labels, steps, schemes))
    if [[t.band for t in out[arm]] for arm in ARMS] != [list(ARM_BAND_NAMES)] * 2:
        raise BandMatchError("the label stage did not plan the six bands in order")
    return out


def equalise(label_matched: Mapping[str, Any]) -> dict[str, Any]:
    """Cut every band to a share common to both arms (``src.sample_bandmatched_equal_bands``' rule), keeping every label and step match.
    Returns the arms and everything the report needs. Writes nothing."""
    current = label_matched["arms"]
    targets = four_targets(label_matched["plans"])
    held = {arm: held_counts(current[arm], targets[arm]) for arm in ARMS}
    feasible = {arm: [band_feasible(t, held[arm][t.band]) for t in targets[arm]] for arm in ARMS}
    for arm in ARMS:   # S_b and G_b: each arm can hold what the label stage gave it, and no more
        now = [sum(sum(held[arm][t.band][c].values()) for c in t.cells) for t in targets[arm]]
        if [max(f) for f in feasible[arm]] != now:
            raise BandMatchError(f"{arm}: the largest size each band can take {[max(f) for f in feasible[arm]]} "
                                 f"is not what the label stage holds {now}")
    choice = choose_band_shares(feasible)
    best = choice["chosen"]
    chosen = {"weights": best["weights"], ARM_SCIENTIFIC: best["scientific"], ARM_GENERAL: best["general"]}
    if math.isinf(best["objective"]) or any(n == 0 for arm in ARMS for n in chosen[arm]):
        raise BandMatchError(f"no band split satisfies all the matches at once: {chosen} — stop and report")
    take = plan_counts(targets, chosen)
    for arm in ARMS:   # nothing asks an arm for more than the label stage holds
        for t in targets[arm]:
            for cell in t.cells:
                over = {label: (take[arm][t.band][cell][label], held[arm][t.band][cell][label])
                        for label in t.scheme(cell).labels
                        if take[arm][t.band][cell][label] > held[arm][t.band][cell][label]}
                if over:
                    raise BandMatchError(f"{arm} {t.band}/{cell} asks more than the label stage holds: {over}")
    arms = {arm: draw_arm(arm, current[arm], targets[arm], take[arm], tag=EQUAL_TAG) for arm in ARMS}
    check_equal_four(arms, current, targets, chosen, take)
    return {"arms": arms, "targets": targets, "held": held, "feasible": feasible, "choice": choice,
            "chosen": chosen, "take": take}


def check_equal_four(arms: Mapping[str, Sequence[Item]], current: Mapping[str, Sequence[Item]],
                     targets: Mapping[str, Sequence[BandTarget]], chosen: Mapping[str, Any],
                     take: Mapping[str, Any]) -> None:
    """Every promise of the written arms. Raises on the first broken one."""
    _check_rows(arms)
    for arm, rows in arms.items():   # verbatim rows of the label stage, its file with lines removed
        line = {r["item_id"]: serialize([r]) for r in current[arm]}
        if any(r["strata"]["arm"] != arm or line.get(r["item_id"]) != serialize([r]) for r in rows):
            raise BandMatchError(f"a {arm} row is not a verbatim row of the label stage's {arm} arm")
        keep = {r["item_id"] for r in rows}
        if serialize(rows) != b"".join(line[r["item_id"]] for r in current[arm] if r["item_id"] in keep):
            raise BandMatchError(f"the {arm} arm is not the label stage's arm with rows removed, in its order")
    W = dict(zip(ARM_BAND_NAMES, chosen["weights"]))
    for arm, rows in arms.items():
        sizes = {b: len(_rows(rows, b)) for b in ARM_BAND_NAMES}
        if [sizes[b] for b in ARM_BAND_NAMES] != list(chosen[arm]):
            raise BandMatchError(f"{arm}: band counts {sizes} are not the chosen {chosen[arm]}")
        if not _within_rounding(sizes, W):   # the band shares
            raise BandMatchError(f"{arm}: band shares are not within rounding of the common shares")
        held = held_counts(rows, targets[arm])
        for t in targets[arm]:
            for cell in t.cells:   # the label shares, cell by cell, at the label stage's targets
                if held[t.band][cell] != dict(take[arm][t.band][cell]):
                    raise BandMatchError(f"{arm} {t.band}/{cell}: holds {held[t.band][cell]}, planned "
                                         f"{dict(take[arm][t.band][cell])}")
                if not _within_rounding(held[t.band][cell], t.labels[cell]):
                    raise BandMatchError(f"{arm} {t.band}/{cell}: label shares are not within rounding")
                if arm == ARM_GENERAL and t.band in TWO_LABEL_BANDS:   # and on the two labels matched there
                    two = TWO_CLASS.count(_rows(rows, t.band, cell))
                    target2 = next(x for x in targets[ARM_SCIENTIFIC] if x.band == t.band).labels[cell]
                    if not _within_rounding(two, target2):
                        raise BandMatchError(f"general {t.band}/{cell}: two-label shares are not within rounding")
            if t.steps is not None:   # the step shares, at the label stage's step weights
                steps = {c: sum(held[t.band][c].values()) for c in t.cells}
                if not _within_rounding(steps, t.steps):
                    raise BandMatchError(f"{arm} {t.band}: step shares are not within rounding")


def lost_items(label_matched: Mapping[str, Any], arms: Mapping[str, Sequence[Item]]) -> dict[tuple[str, str], dict[str, int]]:
    """(band, source) -> in the pool / lost to the label match / to the step match / to the equal band
    shares / kept. Pool = the four losses' complement, asserted."""
    out: dict[tuple[str, str], dict[str, int]] = {}
    for arm, acc in label_matched["accounting"].items():
        final = Counter((r["strata"]["arm_band"], r["strata"]["arm_source"]) for r in arms[arm])
        for key, v in acc.items():
            kept = final.get(key, 0)
            row = {"pool": v["pool"], "lost_to_labels": v["lost_to_labels"], "lost_to_length": v["lost_to_length"],
                   "lost_to_bands": v["kept"] - kept, "kept": kept}
            if row["pool"] != row["lost_to_labels"] + row["lost_to_length"] + row["lost_to_bands"] + kept or row["lost_to_bands"] < 0:
                raise BandMatchError(f"{key}: the accounting does not close")
            out[key] = row
    return out


def build_four(triviaplus_path: Path | str = DEFAULT_PARQUET) -> dict[str, Any]:
    """Both stages, every check. Returns the written arms and everything the report needs. Writes nothing."""
    stage1 = build_label_matched(triviaplus_path)
    lm = stage1["label_matched"]
    eq = equalise(lm)
    # documents shared across clusters, recounted on the text the build holds; on the label stage's arms
    # the recount must equal match_sources' own count, or the text is not the measured one
    text = {i["item_id"]: i["evidence"] for p in lm["pools"].values() for i in p.pool}
    shared = {}
    for stage, rows_by_arm in (("label_matched", lm["arms"]), ("equal", eq["arms"])):
        shared[stage] = {}
        for arm in ARMS:
            hydrated = []
            for r in rows_by_arm[arm]:
                doc = text.get(r["item_id"])
                if doc is None or len(doc) != r["evidence_chars"]:
                    raise BandMatchError(f"{r['item_id']}: the build holds no text of its measured length")
                hydrated.append({**r, "evidence": doc})
            shared[stage][arm] = shared_documents(hydrated)
    if shared["label_matched"] != lm["facts"]["shared_document"]:
        raise BandMatchError("documents shared across clusters, recounted, differ from the label stage's own count")
    return {**stage1, **eq, "lost": lost_items(lm, eq["arms"]), "shared": shared}


# ---------------------------------------------------------------------------------------
# counting for the report
# ---------------------------------------------------------------------------------------
def _sup(k: Mapping[str, int]) -> int:
    return k["supported"] + k["cap_supported"]


def _ns(k: Mapping[str, int]) -> int:
    return k["contradicted"] + k["not_mentioned"] + k["cap_not_supported"]


def two_label_gaps(arms: Mapping[str, Sequence[Item]], plans: Sequence[BandPlan]) -> list[dict[str, Any]]:
    """Per band and per cell of ``>=20K``: both arms' shares on the labels matched there, and their gap.
    A cell empty in either arm has no shares and is left out."""
    out = []
    for plan in plans:
        levels = [(None, TWO_CLASS if plan.band in TWO_LABEL_BANDS else THREE_CLASS)]
        if plan.weights is not None:
            levels += [(c.name, plan.scheme(c.name)) for c in plan.cells]
        for cell, scheme in levels:
            sel = {arm: _rows(rows, plan.band, cell) for arm, rows in arms.items()}
            if not all(sel.values()):
                continue
            shares = {}
            for arm, rows in sel.items():
                counts = scheme.count(rows)
                shares[arm] = {label: 100 * counts[label] / len(rows) for label in scheme.labels} | {"n": len(rows)}
            gap = {label: shares[ARM_SCIENTIFIC][label] - shares[ARM_GENERAL][label] for label in scheme.labels}
            out.append({"band": plan.band, "cell": cell, "scheme": scheme, "shares": shares, "gap": gap,
                        "max_abs_gap": max(abs(v) for v in gap.values())})
    return out


def _band_pct(rows: Sequence[Item], band: str) -> float:
    return 100 * len(_rows(rows, band)) / len(rows) if rows else 0.0


def _signed2(x: float) -> str:
    """+0.03 / −20.73 (a typographic minus), or 0.00: band-share gaps are too small for one decimal."""
    if round(x, 2) == 0:
        return "0.00"
    return f"{'+' if x > 0 else '−'}{abs(x):.2f}"


# ---------------------------------------------------------------------------------------
# the report
# ---------------------------------------------------------------------------------------
_TABLES: Final[tuple[str, ...]] = (
    "sources", "msumbench_labels", "locations", "removals", "pools", "cells", "band_shares", "candidates",
    "lost", "mix_three", "mix_two", "steps", "length_long", "length_short", "sci_sources", "cc_split",
    "claim_length", "clusters",
)
_WORDS: Final[dict[str, str]] = {"supported": "supported", "not_supported": "not supported",
                                 "contradicted": "contradicted", "not_mentioned": "not mentioned"}
_STATUS_WORDS: Final[dict[str, str]] = {
    "main_text": "Starts before the reference list", "after_references": "Starts after the reference list",
    "not_placed": "Not found in the text (not checked)", "not_given": "No location recorded",
}


def _ref(key: str) -> str:
    return f"Table {_TABLES.index(key) + 1}"


def _bold(cells: Sequence[str]) -> list[str]:
    return [f"**{c}**" if c not in ("", "–") else c for c in cells]


def _and(parts: Sequence[str]) -> str:
    parts = list(parts)
    if not parts:
        return ""
    return parts[0] if len(parts) == 1 else ", ".join(parts[:-1]) + " and " + parts[-1]


def _pct(n: float, d: float) -> str:
    return f"{100 * n / d:.1f}%" if d else "–"


def render_four_report(built: Mapping[str, Any]) -> str:
    """The report for readers outside the project. Every number is computed here from ``built``; no
    path, run id or internal reference may appear in it (checked)."""
    lm, base, cf = built["label_matched"], built["base"], built["cap_facts"]
    arms = built["arms"]
    plans, pools = lm["plans"], lm["pools"]
    sci, gen = arms[ARM_SCIENTIFIC], arms[ARM_GENERAL]
    sci1, gen1 = lm["arms"][ARM_SCIENTIFIC], lm["arms"][ARM_GENERAL]
    sci0, gen0 = base["arms"][ARM_SCIENTIFIC], base["arms"][ARM_GENERAL]
    plan_of = {p.band: p for p in plans}
    long_plan = plan_of[">=20K"]
    located: Mapping[str, AnswerLocation] = cf["located"]
    answers = cf["answers"]
    cap_pool = pools[CAP_SOURCE].pool
    cap_in = [r for r in sci if r["strata"]["arm_source"] == CAP_SOURCE]
    lost = built["lost"]
    choice, chosen = built["choice"], built["chosen"]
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

    def of(rows: Sequence[Item], source: str) -> list[Item]:
        return [r for r in rows if r["strata"]["arm_source"] == source]

    def pool_band(items: Sequence[Item], band: str, cell: Any = None) -> list[Item]:
        sel = [i for i in items if arm_band(i["evidence_chars"]) == band]
        return sel if cell is None else [i for i in sel if cell.holds(i["evidence_chars"])]

    pool_rows = {arm: [i for s, (a, _) in CAP_ARM_SOURCES.items() if a == arm for i in pools[s].pool]
                 for arm in ARMS}

    # ---- 1 ----------------------------------------------------------------------------------
    w("# Band-matched arms with four benchmarks: the label mix matched in every length band, and every band "
      "the same share of both arms")
    w("")
    w("## 1. What this benchmark is, and why it is matched this way")
    w("")
    w("This benchmark has two *arms*, two sets of test items on which a hallucination detector is scored. Each "
      "item gives the detector a *document* and a *claim*, and the detector says whether the document supports "
      "the claim; the item's gold *label* says what the right answer is. The **scientific arm** draws on four "
      "benchmarks: claims about climate science checked against paper abstracts (ClimateCheck), sentences of "
      "model-written summaries checked against the medical journal articles they summarise (MSumBench), "
      "answers to questions about COVID-19 research articles (the CovidQA part of TRIVIA+), and answers to "
      "questions about research papers in natural language processing, checked against the paper (CAP). The "
      "**general arm** holds answers to questions about general-knowledge texts such as Wikipedia passages and "
      "web pages (TRIVIA+ without CovidQA).")
    w("")
    w(f"Items fall into six *length bands* by the number of characters in their document: {_code('<1K')} "
      f"(under 1,000), {_code('1K-2.5K')}, {_code('2.5K-5K')}, {_code('5K-12K')}, {_code('12K-20K')} and "
      f"{_code('>=20K')} (20,000 or more); a band includes its lower edge. The two arms are matched three ways:")
    w("")
    first = ARM_BAND_NAMES[0]
    w(f"- **Every band holds the same share of both arms.** {_code(first)}, for example, is "
      f"{_band_pct(sci, first):.1f}% of the scientific arm and {_band_pct(gen, first):.1f}% of the general arm. A "
      "score pooled over all bands therefore weighs the bands alike in both arms, so a difference between the "
      "arms' pooled scores is not a difference in how long their documents are.")
    w("- **Inside every band the two arms hold the same shares of the gold labels**: *supported*, "
      "*contradicted* and *not mentioned* in the four shorter bands; *supported* and *not supported* in the two "
      "longest, because CAP gives only those two. There the general arm keeps its own pool's split of "
      "not-supported items into contradicted and not mentioned. When a detector's F1 falls in a longer band, "
      "the fall can then be read as an effect of length or of the domain, not of a different mix of labels in "
      "that band; the mix changes from band to band (Section 4).")
    w(f"- **In the longest band** the two arms' documents also fall into the same 20,000-character steps in the "
      f"same proportions.")
    w("")
    w(f"The scientific arm holds **{len(sci):,}** items, **{len(cap_in):,}** of them CAP answers, and the general "
      f"arm **{len(gen):,}**. They were reached in two stages: first each arm took as many items as the label "
      f"shares allow in every band ({len(sci1):,} scientific and {len(gen1):,} general items), then every band was "
      "cut to a share common to both arms (Section 5).")
    w("")

    # ---- 2 ----------------------------------------------------------------------------------
    w("## 2. Sources and identifiers")
    w("")
    w("Six sources feed the two arms. Every item keeps the identifier its own benchmark gives it, so it can be "
      "traced back and its text attached again when a detector is run; the item files hold identifiers, labels, "
      f"groupings and character counts, and no text. A field on every item, {_code('arm_source')}, names the "
      "source and partition it comes from, so nobody has to read that out of the identifier.")
    w("")
    title("sources", "The six sources")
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
                              "the medical journal article the summary was written from, as the benchmark ships it",
                              "the article", f"three labels, from faithfulness and error type ({_ref('msumbench_labels')})"),
        CAP_SOURCE: ("a model's whole answer, judged with the question it answers",
                     "the paper up to its reference list, converted from its PDF to markdown: tables and figures "
                     "as pictures, each table picture with a model-written description",
                     "the paper", "two labels only: `n` → supported · `y` → not supported"),
        "triviaplus_general": (claim_tp, "a general-knowledge text such as a Wikipedia passage or web page",
                               "the answer", labels_tp),
    }
    rows = [[display, _code(CAP_ID_PATTERNS[name][0]), _code(name), arm.capitalize(), *descr[name]]
            for name, (arm, display) in CAP_ARM_SOURCES.items()]
    out.extend(_table(["Source", "Identifier", "`arm_source`", "Arm", "Claim", "Document", "Cluster", "Labels"],
                      "llllllll", rows))
    slugs = ", ".join(_code(s) for s in sorted({r["item_id"].split(":")[3] for r in of(sci1, "msumbench_medical")}))
    read("one row per source. In the identifiers, `<NNNN>` and the like stand for the source's own claim, "
         "abstract, answer (response) or sentence number, `<split>` for TRIVIA+'s train, valid or test split, "
         "`<PMC id>` for the article's PubMed Central identifier, `<summarizer>` for the model that wrote the "
         f"summary ({slugs}), and in CAP's `cap:en-<split>-<N>` the release's part (`train`, `train2`, `val` or "
         "`tst`) and the answer's number in it, both as CAP gives them. A *cluster* is a group of items that share "
         "a claim, an answer, an article or a paper; such items are not independent tests, so a score's "
         "uncertainty is estimated by resampling whole clusters. The ClimateCheck *train 2026 portion* is the part "
         "of its training split added for the 2026 edition; its gold labels have been public since "
         f"{_long_date(LABELS_PUBLIC_DATE)}.")
    title("msumbench_labels", "How MSumBench's labels become the three labels")
    pairs = lm["facts"]["msumbench"]["label_error_pairs"]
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
    rows = [["faithful (1)" if x == 1 else "unfaithful (0)", meaning[e], label, _n(pairs[(x, e)])] for x, e, label in order]
    rows.append(["**Total**", "", "", f"**{sum(pairs.values()):,}**"])
    out.extend(_table(["Label in the benchmark", "Error type", "Label here", "Claims"], "lllr", rows))
    read("MSumBench marks each summary sentence faithful (stored as 1) or unfaithful (0) to its article and gives "
         "each unfaithful sentence an error type, as defined in the benchmark paper's Appendix C. The counts are "
         "over all medical claims, before anything is removed. An unfaithful sentence with the error type "
         "\"no error\" carries two answers that disagree, so it gets no label here.")
    n_ans, n_pap = len(answers), len({a.paper for a in answers})
    w(f"**CAP.** For each of {n_pap} award-winning research papers in natural language processing, an annotator "
      "wrote one question; two small open language models "
      f"({_and(sorted(MODEL_NAMES.values()))}) answered it from the paper's title and first author, in some cases "
      "also given the start of its abstract, and the annotator who wrote the question marked each answer for "
      f"factual mistakes against the paper ({n_ans:,} answers in the English part). Three things set CAP apart from "
      "the other sources:")
    w("")
    w("- **Two labels.** An answer is *supported* (no factual mistake) or *not supported* (at least one). CAP does "
      "not say whether a mistaken answer contradicts the paper or adds something the paper never mentions, so a "
      "CAP answer never gets either of those two labels; its item records the two-label answer alone and is "
      "marked as having two labels only.")
    w("- **A whole answer** is one item, judged with its question; it can run to several sentences.")
    w("- **The document is the paper converted to markdown.** CAP ships each paper's title, abstract and a link but "
      "not its text, so each paper's pages up to its reference list were converted from PDF to markdown: tables and "
      "figures are pictures in their places, and each table picture is followed by a short description of its rows, "
      "columns and metrics (never its values), written by a Claude Opus model. A CAP item's length is its "
      "markdown's, with picture links removed and every run of whitespace counted as one character, and the bands "
      "below rest on it. The annotators labelled each answer against the whole paper, so an answer that only a part "
      "after the reference list could confirm would be unfair to the detector: those answers are removed (next "
      "table). That check reads the text extracted from each PDF, which keeps the reference list; for the one paper "
      "whose extracted text has no references heading, the whole text counts as before it.")
    w("")
    title("locations", "Where each CAP question's answer lies, and whether the detector sees that part")
    rows = []
    tot: Counter = Counter()
    by_paper_answers = Counter(a.paper for a in answers)
    for kind in LOCATION_ORDER:
        locs = [loc for loc in located.values() if loc.kind == kind]
        if not locs:
            continue
        q, a = len(locs), sum(by_paper_answers[loc.paper] for loc in locs)
        st = Counter(loc.status for loc in locs)
        rows.append([kind, _n(q), _n(a), *[_n(st.get(s, 0)) for s in LOCATION_STATUSES]])
        tot.update({"q": q, "a": a, **{s: st.get(s, 0) for s in LOCATION_STATUSES}})
    rows.append(_bold(["Total", _n(tot["q"]), _n(tot["a"]), *[_n(tot[s]) for s in LOCATION_STATUSES]]))
    out.extend(_table(["Location recorded", "Questions", "Answers", *[_STATUS_WORDS[s] for s in LOCATION_STATUSES]],
                      "lrrrrrr", rows))
    n_later = sum(1 for loc in located.values() if loc.later)
    n_placed = sum(1 for loc in located.values() if loc.status in ("main_text", "after_references"))
    read("one row per kind of location the annotators recorded (the abstract, a numbered section, two sections, "
         "the limitations section, or none); the last four columns count questions. A section is looked up in "
         "the extracted text by its heading: the section's number at the start of a line, on its own or followed "
         "by a word with a capital letter, or the word Abstract or Limitations on a line of its own. It is taken "
         "to start at the first such line in reading order, and that line is compared with the line where the "
         "reference list starts.")
    removed_q = [p for p, loc in located.items() if loc.status == "after_references"]
    not_given = [p for p, loc in located.items() if loc.status == "not_given"]
    loc_drop = next(d for d in pools[CAP_SOURCE].drops if d["rule"] == LOCATION_RULE)
    n_loc_drop = sum(loc_drop["removed"].values())
    text = (f"All {n_placed:,} recorded locations were found in the extracted text, and "
            if tot["not_placed"] == 0 else f"{n_placed:,} recorded locations were found in the extracted text, and ")
    if not removed_q:
        text += "every one of them starts before the reference list, so no answer is removed for lying after it. "
    else:
        text += (f"{len(removed_q):,} start after the reference list; their questions' answers are removed "
                 f"({n_loc_drop:,} of them still left after the removals above). ")
    text += (f"For {n_placed - n_later:,} of them, no line after the reference list even has the form of the "
             f"section's heading. For the other {n_later:,}, lines of that form also occur after the reference list, "
             "such as numbered list items and numbers in tables of the appendices; there the first line in reading "
             "order decides. A wrong match before a section's real heading, such as a footnote number, can only "
             "place the section earlier, never later.")
    w(text)
    if not_given:
        n_ng = sum(by_paper_answers[p] for p in not_given)
        ng_pool = [r for r in cap_pool if r["strata"]["paper"] in not_given]
        ng_arm = [r for r in cap_in if r["strata"]["paper"] in not_given]
        one = len(not_given) == 1
        head = (f"{_say(len(not_given)).capitalize()} question{' has' if one else 's have'} no recorded location, so "
                f"the check cannot place {'it' if one else 'them'}; {'it is' if one else 'they are'} kept. ")
        if n_ng == 1:
            fate = ("Its one answer is left after the other removals (Section 3)" if ng_pool else
                    "Its one answer is removed by another rule (Section 3)")
            if ng_pool:
                fate += (" and is drawn into the scientific arm." if ng_arm else
                         ", but is not drawn into the scientific arm.")
            else:
                fate += "."
        else:
            fate = (f"Of {'its' if one else 'their'} {_n(n_ng)} answers, {_n(len(ng_pool))} are left after the other "
                    f"removals (Section 3) and {_n(len(ng_arm))} are drawn into the scientific arm.")
        w("")
        w(head + fate)
    w("")

    # ---- 3 ----------------------------------------------------------------------------------
    w("## 3. What was removed before matching")
    w("")
    w("Items that cannot be scored fairly were removed from each source before anything was matched. An item is "
      "counted once, under the first rule that removes it. Within each source the rules run in the order of "
      f"{_ref('removals')}: TRIVIA+, `supplementary` sentences, then exact copies; MSumBench, our review's removals, "
      "then \"no error\", then exact copies; CAP, our review's removals, then the answer-location check, then exact "
      "copies.")
    w("")
    ms = lm["facts"]["msumbench"]
    no_class_total = pairs[(0, "no error")]
    overlap = ms["no_class_already_in_section4"]
    w("- *`supplementary` sentences* (TRIVIA+): sentences TRIVIA+ labels as adding supporting detail and counts as "
      "supported; left out of both arms.")
    w("- *Exact copies* (TRIVIA+, MSumBench and CAP): items with the same document, question and claim. TRIVIA+ "
      "gave each document and question to up to three models, so short answers recur word for word; in CAP the "
      "same model sometimes gave the same answer twice. Where the copies' labels differ, every copy goes, "
      "because the benchmark gives two answers to one item; where they agree, one copy stays (the one with the "
      "smallest identifier).")
    w(f"- *The removals our MSumBench review proposed* ({_say(sum(ms['section4_groups'].values()))} claims): "
      f"{_say(ms['section4_groups']['repeats'])} sentences that two summarizers wrote word for word on the same "
      "article, where one copy is labelled faithful and the other unfaithful, and "
      f"{_say(ms['section4_groups']['fragments'])} *citation fragments*: the word \"Text:\" left over from the "
      "summarisation prompt followed by a bare literature citation, with nothing to check.")
    w(f"- *Unfaithful with the error type \"no error\"* (MSumBench): {no_class_total} sentences with no label here "
      f"({_ref('msumbench_labels')}). {_say(overlap).capitalize()} of them {'is' if overlap == 1 else 'are'} "
      f"already among those, so this rule removes {no_class_total - overlap}.")
    groups = cf["groups"]
    cap_descr = {
        "empty": "an empty answer, only punctuation, or a run of numbers, with nothing in it to check",
        "declines": "says the paper cannot be found or accessed, asks for more context or suggests where to look, "
                    "and says nothing about the paper",
        "no_statement": "only asks a question, or gives a link, a date or a bare reference, so it states nothing "
                        "about what the paper says",
        "conflicting_repeat": "the same answer twice on the same paper, one copy labelled supported and the other "
                              "not; whatever a detector answers, one copy marks it wrong",
        "not_fluent": "the annotator marked a fluency mistake (minor issues included); CAP defines a hallucination "
                      "as an answer that is fluent but false",
    }
    w("- *The removals our CAP review proposed* (CAP), in five groups: "
      + "; ".join(f"*{REMOVAL_NAMES[k].lower()}* ({len(groups[k]):,}): {cap_descr[k]}" for k in REMOVAL_ORDER) + ".")
    w(f"- *Answer after the reference list* (CAP): the answers of a question whose answer lies after the reference "
      f"list ({_ref('locations')}); {'none' if not n_loc_drop else _n(n_loc_drop)}.")
    cc_copies = lm["facts"]["climatecheck"]["exact_copy_rows"]
    w("- ClimateCheck: nothing" + (" (it holds no exact copies)." if not cc_copies else
                                  f"; {cc_copies} of its items are exact copies of another and were kept."))
    w("")
    title("removals", "Removals by source and rule")
    rule_words = {
        "supplementary": "removed: `supplementary` sentences",
        "dedup_conflict": "removed: exact copies whose labels differ",
        "dedup_duplicate": "removed: exact copies with the same label",
        "section4": "removed: our MSumBench review's removals",
        "no_class": "removed: unfaithful with \"no error\"",
        LOCATION_RULE: "removed: answer after the reference list",
        **{f"section4:{k}": f"removed: {REMOVAL_NAMES[k][0].lower()}{REMOVAL_NAMES[k][1:]}" for k in REMOVAL_ORDER},
    }
    rows = []
    for name, pool in pools.items():
        cap = name == CAP_SOURCE

        def fmt(c: Counter, bold: bool = False) -> list[str]:
            if cap:
                vals = [_n(c.get(LABELS_2CLASS[0], 0)), "–", "–", _n(c.get(LABELS_2CLASS[1], 0)), "–"]
            else:
                vals = [_n(c.get(label, 0)) for label in LABELS] + [
                    "–", _n(c.get(None, 0)) if name == "msumbench_medical" else "–"]
            cells = vals + [_n(sum(c.values()))]
            return [f"**{v}**" if v != "–" else v for v in cells] if bold else cells

        rows.append([CAP_ARM_SOURCES[name][1], "as released", *fmt(pool.released)])
        if not pool.drops:
            rows.append(["", "removed: nothing", "0", "0", "0", "–", "–", "0"])
        rows.extend(["", rule_words[step["rule"]], *fmt(step["removed"])] for step in pool.drops)
        rows.append(["", "**left**", *fmt(pool.left_after(len(pool.drops) - 1), bold=True)])
    out.extend(_table(["Source", "Step", "Supported", "Contradicted", "Not mentioned", "Not supported (two labels)",
                       "No label", "Total"], "llrrrrrr", rows))
    read("each block follows one source from what it releases to what is left for matching; a removed row gives "
         "what that rule took away, by gold label. CAP's answers have two labels only, so they count under "
         "*supported* or *not supported (two labels)*. *No label* counts MSumBench sentences that get no label "
         f"here ({_ref('msumbench_labels')}). Left is as released minus every removal.")
    cap_left = pools[CAP_SOURCE].left_after(len(pools[CAP_SOURCE].drops) - 1)
    lost_papers = sorted({a.paper for a in answers} - {r["strata"]["paper"] for r in cap_pool})
    w(f"CAP keeps {sum(cap_left.values()):,} answers ({cap_left[LABELS_2CLASS[0]]:,} supported, "
      f"{cap_left[LABELS_2CLASS[1]]:,} not supported) on {len({r['cluster_id'] for r in cap_pool}):,} papers; "
      f"{_say(len(lost_papers))} papers lose every answer.")
    w("")

    # ---- 4 ----------------------------------------------------------------------------------
    w("## 4. The pools before matching")
    w("")
    w(f"A source's *pool* is what it has left after Section 3. {_ref('pools')} splits every pool by length band "
      "and label, with CAP's not-supported answers in a column of their own. The general pool's own label shares "
      "are the target: in every band, and in every length step of the longest band, both arms take them.")
    w("")
    title("pools", "The pools by length band, source and label")

    def label_cells(c: Mapping[str, int], n: int, source: str | None) -> list[str]:
        cap_only = source == CAP_SOURCE
        has_cap = source in (CAP_SOURCE, "scientific")
        return [_cell(_sup(c), n), "–" if cap_only else _cell(c["contradicted"], n),
                "–" if cap_only else _cell(c["not_mentioned"], n), _cell(c["cap_not_supported"], n) if has_cap else "–"]

    rows = []
    for band in ARM_BAND_NAMES:
        s_items, g_items = pool_band(pool_rows[ARM_SCIENTIFIC], band), pool_band(pool_rows[ARM_GENERAL], band)
        has_cap = bool(pool_band(cap_pool, band))
        rows.append([_code(band), *_bold(["Scientific pool", _n(len(s_items)),
                                          *label_cells(kinds(s_items), len(s_items), "scientific" if has_cap else None)])])
        for s in CAP_SCIENTIFIC_SOURCES:
            src = pool_band(pools[s].pool, band)
            if src:
                rows.append(["", CAP_ARM_SOURCES[s][1], _n(len(src)), *label_cells(kinds(src), len(src), s)])
        rows.append(["", *_bold(["General pool", _n(len(g_items)), *label_cells(kinds(g_items), len(g_items), None)])])
    out.extend(_table(["Band", "Pool or source", "Items", "Supported", "Contradicted", "Not mentioned",
                       "CAP, not supported"], "llrrrrr", rows))
    read("each band shows the scientific pool, each scientific source in it, and the general pool (TRIVIA+ without "
         "CovidQA). Each label cell gives the count and its share of that row's items; *supported* includes CAP's "
         "supported answers. A dash marks a label a source cannot have, and a source with nothing in a band is "
         "left out.")
    gen_con = [100 * kinds(pool_band(pool_rows[ARM_GENERAL], b))["contradicted"] / len(pool_band(pool_rows[ARM_GENERAL], b))
               for b in ARM_BAND_NAMES]
    w(f"The general pool's share of contradicted items runs from {_range(gen_con)} across the bands, which is why the "
      "shares are matched band by band.")
    w("")
    title("cells", "How each band and length step is matched")
    rows = []
    for plan in plans:
        first_row = True
        for cell in plan.cells:
            matched = _code(cell.name) + (f" (merged: {_and([_code(s) for s in cell.steps])})" if len(cell.steps) > 1 else "")
            two = plan.scheme(cell.name) is TWO_CLASS
            rows.append([_code(plan.band) if first_row else "", matched,
                         "supported / not supported" if two else "supported / contradicted / not mentioned",
                         "three labels, at its pool's own shares" if two else "as matched",
                         _n(len(pool_band(cap_pool, plan.band, cell)))])
            first_row = False
    out.extend(_table(["Band", "Matched as", "Labels matched", "General arm drawn on", "CAP answers in the pool"],
                      "llllr", rows))
    read("one row per *cell*, the unit inside which the label shares are matched: a whole band, or in the longest "
         "band a length step after merges (Section 7). In the two longest bands the scientific arm is drawn on the "
         "two labels it is matched on, and the general arm on three, at its own pool's shares, so that its "
         "not-supported items keep the pool's split into contradicted and not mentioned.")

    # ---- 5 ----------------------------------------------------------------------------------
    w("## 5. How many items each band holds")
    w("")
    S, G = choice["scientific_capacity"], choice["general_capacity"]
    worst = max(ARM_BAND_NAMES, key=lambda b: abs(_band_pct(sci1, b) - _band_pct(gen1, b)))
    w("The arms are built in two stages. **First the label shares**: in every band below 20,000 characters every "
      "general item is kept and the scientific arm takes as many items as it can hold at the general pool's label "
      f"shares in that band; in {_code('>=20K')} the same is done step by step, with the steps holding the same "
      "share of the band in both arms (Section 7). The count for each label is split by *largest remainder*: each "
      "label gets its exact share rounded down, and the items left over go to the labels with the largest "
      "fractions. Those sizes (*after the label match* in "
      f"{_ref('band_shares')}) spread differently over the bands: {_code(worst)} would hold "
      f"{_band_pct(sci1, worst):.1f}% of the scientific arm and {_band_pct(gen1, worst):.1f}% of the general arm.")
    w("")
    w("**Then the band shares**: every band is cut to a share common to both arms. Cutting a band costs items, and "
      "keeping more in one arm can mean keeping fewer in the other, so the shares are chosen to make the comparison "
      "between the arms as precise as possible, by making 1/*n*<sub>scientific</sub> + 1/*n*<sub>general</sub> as "
      "small as it can be (the uncertainty of a difference between the two arms' scores grows with that sum). With "
      "*r* the ratio of the scientific arm's size to the general arm's, band *b* can keep at most "
      "min(*G*<sub>b</sub>, *S*<sub>b</sub> / *r*) general items and *r* times as many scientific ones, where "
      "*S*<sub>b</sub> and *G*<sub>b</sub> are its sizes after the label match. Between the bands' own ratios "
      f"*S*<sub>b</sub> / *G*<sub>b</sub> the sum moves in one direction, so the best *r* is one of them "
      f"({_ref('candidates')}). Inside every band the items to keep are drawn at random from those the label match "
      "kept there, keeping its label shares and, in the longest band, its step shares.")
    w("")
    title("band_shares", "Items per band: after the label match, and kept with equal band shares")
    rows = []
    for t, b in enumerate(ARM_BAND_NAMES):
        s_k, g_k = len(_rows(sci, b)), len(_rows(gen, b))
        rows.append([_code(b), _n(S[t]), _n(s_k), f"{_band_pct(sci, b):.2f}%", _n(G[t]), _n(g_k),
                     f"{_band_pct(gen, b):.2f}%", _signed2(_band_pct(sci, b) - _band_pct(gen, b))])
    rows.append(_bold(["Total", _n(sum(S)), _n(len(sci)), "100.00%", _n(sum(G)), _n(len(gen)), "100.00%", ""]))
    out.extend(_table(["Band", "Scientific: after the label match", "Scientific: kept", "Share of the arm",
                       "General: after the label match", "General: kept", "Share of the arm", "Δ share (pp)"],
                      "lrrrrrrr", rows))
    read("*after the label match* is the most each arm can hold in the band at its label shares; *kept* is what it "
         "holds here, and *share of the arm* is kept over the arm's total. The last column is the scientific share "
         "minus the general share in *percentage points* (pp); the shares match to within rounding (each band's "
         "count is less than one item away from its exact share of the arm).")
    best, most = choice["chosen"], choice["max_total"]
    rows = []
    for cand in choice["candidates"]:
        j = cand["breakpoint"]
        notes = (["chosen"] if cand is best else []) + (["most items in total"] if cand is most else [])
        rows.append([_code(ARM_BAND_NAMES[j]), f"{S[j] / G[j]:.3f}", _n(cand["n_scientific"]), _n(cand["n_general"]),
                     _n(cand["n_scientific"] + cand["n_general"]), f"{cand['objective']:.6f}", "; ".join(notes)])
    title("candidates", "The candidate band shares, one per band whose ratio sets them")
    out.extend(_table(["Ratio set by", "Its ratio S / G", "Scientific items", "General items", "Both arms",
                       "1/n scientific + 1/n general", "Note"], "lrrrrrl", rows))
    read("each row sets *r* to one band's ratio of scientific to general items after the label match, and keeps in "
         "every band as many items as that ratio allows. The chosen row has the smallest sum, the most precise "
         "comparison between the arms"
         + ("; it also keeps the most items in both arms together." if best is most else
            "; the row marked *most items in total* keeps the most items in both arms together."))
    n_cut_s, n_cut_g = len(sci1) - len(sci), len(gen1) - len(gen)
    w(f"The equal shares cost {n_cut_s:,} scientific items ({100 * n_cut_s / len(sci1):.1f}% of {len(sci1):,}) and "
      f"{n_cut_g:,} general items ({100 * n_cut_g / len(gen1):.1f}% of {len(gen1):,}). {_ref('lost')} gives every item a "
      "source could not contribute, by band and by the match that cost it.")
    w("")
    title("lost", "Items lost to each match, per source and band")
    rows = []
    totals: dict[str, Counter] = defaultdict(Counter)
    for band in ARM_BAND_NAMES:
        first_row = True
        for s, (arm, display) in CAP_ARM_SOURCES.items():
            v = lost.get((band, s))
            if not v:
                continue
            rows.append([_code(band) if first_row else "", display, _n(v["pool"]), _n(v["lost_to_labels"]),
                         _n(v["lost_to_length"]), _n(v["lost_to_bands"]), _n(v["kept"])])
            first_row = False
            totals[s].update(v)
    first_row = True
    for s, (arm, display) in CAP_ARM_SOURCES.items():
        if s in totals:
            v = totals[s]
            rows.append(_bold(["All bands" if first_row else "", display, _n(v["pool"]), _n(v["lost_to_labels"]),
                               _n(v["lost_to_length"]), _n(v["lost_to_bands"]), _n(v["kept"])]))
            first_row = False
    out.extend(_table(["Band", "Source", "In the pool", "Lost to the label match", "Lost to the step match",
                       "Lost to the equal band shares", "Kept"], "llrrrrr", rows))
    read("*in the pool* is what a source has in the band after its removals. *Lost to the label match* counts the "
         "items it could not contribute because each band or step holds the general pool's label shares (a pool "
         "with many supported but few not-supported items can use only as many supported items as its "
         "not-supported ones allow); *lost to the step match* those it would have kept at those shares but gave up "
         f"so that every step of {_code('>=20K')} holds the same share of the band in both arms; *lost to the equal "
         "band shares* those cut so that every band holds the same share of both arms. In the pool = the three "
         "losses + kept.")

    # ---- 6 ----------------------------------------------------------------------------------
    w("## 6. The label mix of the two arms, band by band")
    w("")
    w("Inside each band, or each length step of the longest band, and each label, items are drawn at random (seed "
      "20260731), one per cluster before any cluster gives a second, with the arm's sources pooled.")
    w("")
    title("mix_three", "Label mix in the four shorter bands, scientific and general arm side by side (three labels)")
    rows = []

    def three_row(label: str, s_rows: Sequence[Item], g_rows: Sequence[Item], bold: bool = False) -> list[str]:
        sk, gk = kinds(s_rows), kinds(g_rows)
        cells = [label, _n(len(s_rows)), *[_cell(sk[l], len(s_rows)) for l in LABELS],
                 _n(len(g_rows)), *[_cell(gk[l], len(g_rows)) for l in LABELS],
                 *[_signed(100 * sk[l] / len(s_rows) - 100 * gk[l] / len(g_rows)) for l in LABELS]]
        return _bold(cells) if bold else cells

    for band in THREE_LABEL_BANDS:
        rows.append(three_row(_code(band), _rows(sci, band), _rows(gen, band)))
    rows.append(three_row("Bands 1–4", [r for b in THREE_LABEL_BANDS for r in _rows(sci, b)],
                          [r for b in THREE_LABEL_BANDS for r in _rows(gen, b)], bold=True))
    out.extend(_table(["Band", "Scientific: items", "Supported", "Contradicted", "Not mentioned",
                       "General: items", "Supported", "Contradicted", "Not mentioned",
                       "Δ supported (pp)", "Δ contradicted (pp)", "Δ not mentioned (pp)"], "lrrrrrrrrrrr", rows))
    read("each label cell gives the count and its share of that arm's items in the row. The three Δ columns give "
         "the scientific share minus the general share in percentage points. In each band the shares match to within "
         "rounding: in each arm, every label's count is less than one item away from its exact share of the general "
         "pool's mix. The last row adds the four bands up.")
    title("mix_two", "Label mix in the two longest bands, scientific and general arm side by side (two labels)")
    rows = []

    def two_row(label: str, s_rows: Sequence[Item], g_rows: Sequence[Item], bold: bool = False) -> list[str]:
        sk, gk = kinds(s_rows), kinds(g_rows)
        cells = [label, _n(len(s_rows)), _cell(_sup(sk), len(s_rows)), _cell(_ns(sk), len(s_rows)),
                 _cell(sk["contradicted"], len(s_rows)), _cell(sk["not_mentioned"], len(s_rows)),
                 _cell(sk["cap_not_supported"], len(s_rows)),
                 _n(len(g_rows)), _cell(_sup(gk), len(g_rows)), _cell(_ns(gk), len(g_rows)),
                 _cell(gk["contradicted"], len(g_rows)), _cell(gk["not_mentioned"], len(g_rows)),
                 _signed(100 * _sup(sk) / len(s_rows) - 100 * _sup(gk) / len(g_rows)),
                 _signed(100 * _ns(sk) / len(s_rows) - 100 * _ns(gk) / len(g_rows))]
        return _bold(cells) if bold else cells

    for band in TWO_LABEL_BANDS:
        rows.append(two_row(_code(band), _rows(sci, band), _rows(gen, band)))
    rows.append(two_row("Bands 5–6", [r for b in TWO_LABEL_BANDS for r in _rows(sci, b)],
                        [r for b in TWO_LABEL_BANDS for r in _rows(gen, b)], bold=True))
    rows.append(two_row("All six bands", sci, gen, bold=True))
    out.extend(_table(["Band", "Scientific: items", "Supported", "Not supported", "of which contradicted",
                       "of which not mentioned", "of which CAP", "General: items", "Supported", "Not supported",
                       "of which contradicted", "of which not mentioned", "Δ supported (pp)", "Δ not supported (pp)"],
                      "lrrrrrrrrrrrrr", rows))
    read("each cell gives the count and its share of that arm's items in the row. *Supported* includes CAP's "
         "supported answers; *not supported* is contradicted plus not mentioned plus CAP's not-supported answers, "
         "whose split CAP does not give (*of which CAP*). Only *supported* and *not supported* are matched in these "
         "bands, within rounding in each band and length step; the columns between show how the not-supported "
         "items split where that is known. The last two rows add bands up.")
    gaps = two_label_gaps(arms, plans)
    band_gaps = [g for g in gaps if g["cell"] is None]
    step_gaps = [g for g in gaps if g["cell"] is not None]
    wb = max(band_gaps, key=lambda g: g["max_abs_gap"])
    lab_b = max(wb["scheme"].labels, key=lambda l: abs(wb["gap"][l]))
    text = (f"On the labels each band is matched on, the largest difference between the arms in any band is "
            f"{abs(wb['gap'][lab_b]):.1f} pp ({_WORDS[lab_b]}, {_code(wb['band'])}).")
    if step_gaps:
        ws = max(step_gaps, key=lambda g: g["max_abs_gap"])
        lab_s = max(ws["scheme"].labels, key=lambda l: abs(ws["gap"][l]))
        n_min = min(ws["shares"][a]["n"] for a in ARMS)
        text += (f" Inside a length step of {_code('>=20K')} it is {abs(ws['gap'][lab_s]):.1f} pp ({_WORDS[lab_s]}, "
                 f"{_code(ws['cell'])}), a step where the arms hold {ws['shares'][ARM_SCIENTIFIC]['n']:,} and "
                 f"{ws['shares'][ARM_GENERAL]['n']:,} items, so one item there moves a share by up to "
                 f"{100 / n_min:.1f} points.")
    all_s, all_g = kinds(sci), kinds(gen)
    text += (f" Because every band is the same share of both arms, the mix over all six bands matches too: "
             f"{_pct(_sup(all_s), len(sci))} supported in the scientific arm against {_pct(_sup(all_g), len(gen))} in the "
             "general arm.")
    w(text)
    w("")
    partial = [c for c in long_plan.cells
               if len(_rows(gen, ">=20K", c.name)) < len(pool_band(pool_rows[ARM_GENERAL], ">=20K", c))]
    cell_txt = []
    for c in partial:
        g_k = kinds(_rows(gen, ">=20K", c.name))
        p_k = kinds(pool_band(pool_rows[ARM_GENERAL], ">=20K", c))
        if not _ns(g_k):
            cell_txt.append(f"{_code(c.name)} holds no not-supported general item")
        elif _ns(g_k) == 1:
            cell_txt.append(f"in {_code(c.name)} its one not-supported item is "
                            f"{'contradicted' if g_k['contradicted'] else 'not mentioned'}, against "
                            f"{_pct(p_k['contradicted'], _ns(p_k))} contradicted in its pool there")
        else:
            cell_txt.append(f"in {_code(c.name)} {g_k['contradicted']:,} of its {_ns(g_k):,} not-supported items are "
                            f"contradicted, against {_pct(p_k['contradicted'], _ns(p_k))} in its pool there")
    g5 = kinds(_rows(gen, "12K-20K"))
    p5 = kinds(pool_band(pool_rows[ARM_GENERAL], "12K-20K"))
    text = ("Inside every cell of the two longest bands the general arm's not-supported items split into contradicted "
            "and not mentioned as its pool's do, within rounding (each count less than one item from its exact "
            f"share): in {_code('12K-20K')} {g5['contradicted']:,} of its {_ns(g5):,} are contradicted, against "
            f"{_pct(p5['contradicted'], _ns(p5))} in its pool")
    text += ("; " + "; ".join(cell_txt) if cell_txt else "") + "."
    w(text)
    w("")

    # ---- 7 ----------------------------------------------------------------------------------
    w("## 7. Length in the three longest bands")
    w("")
    w(f"{_code('5K-12K')} and {_code('12K-20K')} are matched as whole bands, like the three shortest. Inside them "
      f"the documents are not matched on length ({_ref('length_long')} shows how close they are).")
    w("")
    steps_text = ", ".join(_code(n) for n, _, _ in LENGTH_STEPS[">=20K"])
    w(f"{_code('>=20K')} is cut into *length steps* of 20,000 characters: {steps_text}. In every step both arms take "
      "the general pool's label shares for that step, and every step holds the same share of the band in both "
      "arms, so the two arms' documents spread over the same steps. A step that one arm cannot fill, because it "
      "has nothing there or lacks a label the shares need, is merged with its neighbour until it can be matched. "
      "At the label stage, keeping more items in one arm could cost items in the other there; the split made "
      "1/*n*<sub>scientific</sub> + 1/*n*<sub>general</sub> as small as it could be, the same rule as for the band "
      "shares.")
    w("")
    if long_plan.merges:
        parts = [f"{_code(m['step'])} joins {_code(m['merged_with'])} because {m['reason']}" for m in long_plan.merges]
        w(f"Merges in {_code('>=20K')}: " + "; then ".join(parts) + ". The band is matched as "
          f"{_say(len(long_plan.cells))} steps, " + _and([_code(c.name) for c in long_plan.cells]) + ".")
    else:
        w(f"No step of {_code('>=20K')} needed merging.")
    w("")
    title("steps", f"{_code('>=20K')}: items by 20,000-character step, arm, source and label")
    s_band, g_band = _rows(sci, ">=20K"), _rows(gen, ">=20K")

    def arm_cells(sel: Sequence[Item], n_band: int, has_cap: bool) -> list[str]:
        k = kinds(sel)
        return [_cell(len(sel), n_band), _cell(_sup(k), len(sel)), _cell(_ns(k), len(sel)),
                _cell(k["contradicted"], len(sel)), _cell(k["not_mentioned"], len(sel)),
                _cell(k["cap_not_supported"], len(sel)) if has_cap else "–"]

    rows = []
    for cell in long_plan.cells:
        for step_name in cell.steps:
            _, lo, hi = next(s for s in LENGTH_STEPS[">=20K"] if s[0] == step_name)
            matched = _code(cell.name) + (", merged" if len(cell.steps) > 1 else "")
            first_row = True
            for arm, band_rows in ((ARM_SCIENTIFIC, s_band), (ARM_GENERAL, g_band)):
                sel = [r for r in band_rows if r["evidence_chars"] >= lo and (hi is None or r["evidence_chars"] < hi)]
                c_ = arm_cells(sel, len(band_rows), arm == ARM_SCIENTIFIC)
                rows.append([_code(step_name) if first_row else "", matched if first_row else "",
                             f"**{arm.capitalize()} arm**", f"**{c_[0]}**", *c_[1:]])
                first_row = False
                if arm == ARM_SCIENTIFIC:
                    for s in CAP_SCIENTIFIC_SOURCES:
                        src = of(sel, s)
                        if src:
                            k = kinds(src)
                            rows.append(["", "", CAP_ARM_SOURCES[s][1], _n(len(src)), _n(_sup(k)), _n(_ns(k)),
                                         "–" if s == CAP_SOURCE else _n(k["contradicted"]),
                                         "–" if s == CAP_SOURCE else _n(k["not_mentioned"]),
                                         _n(k["cap_not_supported"]) if s == CAP_SOURCE else "–"])
        if len(cell.steps) > 1:
            first_row = True
            for arm, arm_rows, band_rows in ((ARM_SCIENTIFIC, sci, s_band), (ARM_GENERAL, gen, g_band)):
                sel = _rows(arm_rows, ">=20K", cell.name)
                rows.append([f"*{_code(cell.name)} together*" if first_row else "", "", f"{arm.capitalize()} arm",
                             *arm_cells(sel, len(band_rows), arm == ARM_SCIENTIFIC)])
                first_row = False
    for arm, band_rows in ((ARM_SCIENTIFIC, s_band), (ARM_GENERAL, g_band)):
        c_ = arm_cells(band_rows, len(band_rows), arm == ARM_SCIENTIFIC)
        rows.append(_bold(["Band total" if arm == ARM_SCIENTIFIC else "", "", f"{arm.capitalize()} arm",
                           _n(len(band_rows)), *c_[1:]]))
    out.extend(_table(["Length step", "Matched as", "Arm or source", "Items", "Supported", "Not supported",
                       "Contradicted", "Not mentioned", "CAP, not supported"], "lllrrrrrr", rows))
    read("one block per 20,000-character step, in order of length. *Items* gives the count and its share of that "
         "arm's items in the band; each label cell gives the count and its share of that row's items (source rows "
         "give counts only). Every step is matched on two labels, supported and not supported; merged steps were "
         "matched together, so their shares match in the row that adds them up.")
    thin = [(c.name, arm, n) for c in long_plan.cells for arm, arm_rows in ((ARM_SCIENTIFIC, sci), (ARM_GENERAL, gen))
            for n in [len(_rows(arm_rows, ">=20K", c.name))] if n < THIN]
    if thin:
        w(f"Thin steps, with fewer than {THIN} items in an arm, where one item moves a share by several points: "
          + "; ".join(f"{_code(name)} in the {arm} arm ({n})" for name, arm, n in thin) + ".")
        w("")
    title("length_long", "Document length per arm in the three longest bands (characters)")
    out.extend(_length_table(LONG_BANDS, sci, gen))
    read("one block per band: the shortest document, the lower quartile (a quarter of the items have shorter "
         "documents), the median, the upper quartile, the mean and the longest, counting each item's document once "
         f"per item. The difference row is scientific minus general. Only {_code('>=20K')} is matched on length, by "
         "its steps.")
    w(_length_sentence(LONG_BANDS, sci, gen))
    w("")
    step_lost = {s: sum(v["lost_to_length"] for (b, s2), v in lost.items() if s2 == s) for s in CAP_ARM_SOURCES}
    losers = [f"{CAP_ARM_SOURCES[s][1]} {n:,}" for s, n in step_lost.items() if n]
    w(f"Lost to the step match ({_ref('lost')}): " + (_and(losers) if losers else "nothing")
      + f", all in {_code('>=20K')}; no other source and no other band.")
    w("")

    # ---- 8 ----------------------------------------------------------------------------------
    w("## 8. Length in the three shortest bands")
    w("")
    w("These bands are not length-matched: inside each one, the two arms' documents can sit at different lengths. "
      f"{_ref('length_short')} shows how far apart they are.")
    w("")
    title("length_short", "Document length per arm in the three shortest bands (characters)")
    out.extend(_length_table(SHORT_BANDS, sci, gen))
    read(f"as for {_ref('length_long')}.")
    w(_length_sentence(SHORT_BANDS, sci, gen))
    w("")

    # ---- 9 ----------------------------------------------------------------------------------
    w("## 9. Where the scientific arm's items come from")
    w("")
    title("sci_sources", "The scientific arm by band, length step and source")
    rows = []
    for plan in plans:
        levels = [(plan.band, True)] + ([(c.name, False) for c in plan.cells] if plan.band in LENGTH_STEPS else [])
        for name, is_band in levels:
            sel = _rows(sci, plan.band) if is_band else _rows(sci, plan.band, name)
            counts = [len(of(sel, s)) for s in CAP_SCIENTIFIC_SOURCES]
            cells = [_cell(c, len(sel)) for c in counts] + [_n(len(sel))]
            rows.append([f"**{_code(name)}**" if is_band else f"· {_code(name)}",
                         *([f"**{c}**" for c in cells] if is_band else cells)])
    counts = [len(of(sci, s)) for s in CAP_SCIENTIFIC_SOURCES]
    rows.append(_bold(["Total", *[_cell(c, len(sci)) for c in counts], _n(len(sci))]))
    out.extend(_table(["Band or step", *[CAP_ARM_SOURCES[s][1] for s in CAP_SCIENTIFIC_SOURCES], "Items"],
                      "lrrrrrr", rows))
    read(f"one row per band, in bold, and for {_code('>=20K')} its matched length steps. Each source cell gives the "
         "count and its share of that row's scientific items.")
    title("cc_split", "ClimateCheck test split and train 2026 portion in each cell of the scientific arm")
    rows = []
    for plan in plans:
        scheme = TWO_CLASS if plan.band in TWO_LABEL_BANDS else THREE_CLASS
        for cell in plan.cells:
            for l in scheme.labels:
                sel = [r for r in _rows(sci, plan.band, cell.name) if scheme.of(r) == l]
                t_ = len(of(sel, "climatecheck_test"))
                n26_ = len(of(sel, "climatecheck_train2026"))
                if t_ + n26_:
                    rows.append([_code(plan.band), _code(cell.name) if cell.steps else "–", _WORDS[l].capitalize(),
                                 _n(t_), _n(n26_), f"{100 * n26_ / (t_ + n26_):.1f}%", _n(len(sel))])
    n_test, n26 = len(of(sci, "climatecheck_test")), len(of(sci, "climatecheck_train2026"))
    rows.append(_bold(["Total", "", "", _n(n_test), _n(n26), f"{100 * n26 / (n_test + n26):.1f}%", _n(len(sci))]))
    out.extend(_table(["Band", "Length step", "Label", "ClimateCheck test", "ClimateCheck train 2026",
                       "Train 2026 share", "Scientific items in the cell"], "lllrrrr", rows))
    read(f"one row per band (and length step, in {_code('>=20K')}) and label that holds any ClimateCheck item; in "
         "the two longest bands the labels are the two they are matched on. The share is of the cell's ClimateCheck "
         "items; the last column counts every scientific item in the cell and label, the other sources included. "
         "The two ClimateCheck partitions were pooled before the draw, and neither was preferred.")

    # ---- 10 ---------------------------------------------------------------------------------
    w("## 10. What is not matched")
    w("")
    w("The arms are matched on the share of each band, on the label shares inside every band and step (on two "
      f"labels in the two longest bands), and on document length inside {_code('>=20K')}, by its steps. Anything "
      "else can differ. Everything below is measured; whatever this report does not measure should not be read as "
      "matched.")
    w("")
    w(f"- **The arms' sizes.** The scientific arm holds {len(sci):,} items and the general arm {len(gen):,}: every "
      "band is the same share of both, but a band's count differs between the arms, so a score in it is more "
      "precise in the larger arm.")
    q_sci = [r for r in sci if r["strata"]["arm_source"] in ("covidqa", CAP_SOURCE)]
    q_by_band = [100 * len([r for r in _rows(sci, b) if r["strata"]["arm_source"] in ("covidqa", CAP_SOURCE)])
                 / len(_rows(sci, b)) for b in ARM_BAND_NAMES]
    w(f"- **Task, and whether a question is shown.** Every general item is an answer judged together with its "
      f"question. In the scientific arm the CovidQA items and the CAP answers are too ({len(q_sci):,} of {len(sci):,}, "
      f"{100 * len(q_sci) / len(sci):.1f}%; {_range(q_by_band)} of a band). The rest are claims checked against an "
      "abstract (ClimateCheck) or summary sentences checked against the article they summarise (MSumBench), with "
      "no question. A CAP item is a whole answer of one or more sentences, every other item one sentence or claim.")
    split_txt = []
    for band in TWO_LABEL_BANDS:
        sk, gk = kinds(_rows(sci, band)), kinds(_rows(gen, band))
        split_txt.append(f"in {_code(band)} the scientific arm's {_ns(sk):,} not-supported items are "
                         f"{_pct(sk['cap_not_supported'], _ns(sk))} CAP answers, {_pct(sk['contradicted'], _ns(sk))} "
                         f"contradicted and {_pct(sk['not_mentioned'], _ns(sk))} not mentioned, against "
                         f"{_pct(gk['contradicted'], _ns(gk))} contradicted and {_pct(gk['not_mentioned'], _ns(gk))} "
                         f"not mentioned among the general arm's {_ns(gk):,}")
    w("- **The three-label mix inside the two longest bands.** There the arms are matched on supported against not "
      f"supported only ({_ref('mix_two')}): " + "; ".join(split_txt) + ". A detector that handles contradictions "
      "and omissions differently can score differently in the two arms for that reason alone, and CAP's "
      "not-supported answers cannot be split at all.")
    len_txt = []
    for band in ("5K-12K", "12K-20K"):
        s_l = [r["evidence_chars"] for r in _rows(sci, band)]
        g_l = [r["evidence_chars"] for r in _rows(gen, band)]
        len_txt.append(f"in {_code(band)} the scientific arm's documents run "
                       f"{_signed(100 * (statistics.median(s_l) - statistics.median(g_l)) / statistics.median(g_l), '%')} at "
                       f"the median and {_signed(100 * (statistics.fmean(s_l) - statistics.fmean(g_l)) / statistics.fmean(g_l), '%')} "
                       "at the mean against the general arm's")
    w("- **Document length inside bands 4 and 5.** These bands are matched whole, not by length step: "
      + "; ".join(len_txt) + f" ({_ref('length_long')}). The three shortest bands are not length-matched either "
      f"({_ref('length_short')}).")
    title("claim_length", "Claim length per band (characters)")
    rows = []
    shorter = 0
    for b in ARM_BAND_NAMES:
        s_c = [r["candidate_chars"] for r in _rows(sci, b)]
        g_c = [r["candidate_chars"] for r in _rows(gen, b)]
        c_c = [r["candidate_chars"] for r in of(_rows(sci, b), CAP_SOURCE)]
        shorter += statistics.median(g_c) < statistics.median(s_c)
        rows.append([_code(b), _stat(statistics.median(s_c)), _stat(round(statistics.fmean(s_c), 1)),
                     _stat(statistics.median(g_c)), _stat(round(statistics.fmean(g_c), 1)),
                     _stat(statistics.median(c_c)) if c_c else "–", _stat(round(statistics.fmean(c_c), 1)) if c_c else "–"])
    out.extend(_table(["Band", "Scientific: median", "Scientific: mean", "General: median", "General: mean",
                       "CAP answers: median", "CAP answers: mean"], "lrrrrrr", rows))
    read("the length of the claim itself (the sentence or answer being judged), counted per item; the last two "
         "columns count the CAP answers alone, which are part of the scientific arm.")
    in_bands = "all six bands" if shorter == len(ARM_BAND_NAMES) else f"{_say(shorter)} of the six bands"
    w(f"- **Claim length** is not matched: the general arm's median claim is shorter in {in_bands} ({_ref('claim_length')}).")
    title("clusters", "Clusters and effective sample size per band")
    rows = []
    for b in ARM_BAND_NAMES:
        for arm, arm_rows in ((ARM_SCIENTIFIC, sci), (ARM_GENERAL, gen)):
            cs = cluster_summary(_rows(arm_rows, b))
            if cs["multi"] == 0:   # every cluster one item: Kish's size is 1, the design effect exactly 1
                cells = [_n(cs["n"]), _n(cs["clusters"]), "0", f"{cs['kish']:.2f}", "–", "1.00", _n(cs["n"])]
            else:
                cells = [_n(cs["n"]), _n(cs["clusters"]), _n(cs["multi"]), f"{cs['kish']:.2f}",
                         "–" if math.isnan(cs["rho"]) else f"{cs['rho']:.3f}",
                         "–" if math.isnan(cs["deff"]) else f"{cs['deff']:.2f}",
                         "–" if math.isnan(cs["n_eff"]) else _n(cs["n_eff"])]
            rows.append([_code(b) if arm == ARM_SCIENTIFIC else "", arm.capitalize(), *cells])
    out.extend(_table(["Band", "Arm", "Items", "Clusters", "Clusters with 2+ items", "Items per cluster (Kish)",
                       "Label correlation within clusters", "Design effect", "Effective items"], "llrrrrrrr", rows))
    read("a cluster is a claim (ClimateCheck), an answer (TRIVIA+), an article (MSumBench) or a paper (CAP). *Items "
         "per cluster (Kish)* is the size of the cluster an average item sits in (sum of squared sizes divided by the "
         "number of items). *Label correlation within clusters* says how much more alike the supported / "
         "not-supported labels of one cluster's items are than those of items in different clusters (one-way "
         "analysis of variance; 0 means not at all, and a negative estimate is treated as 0). The *design effect* is "
         "1 + (Kish size − 1) × correlation, and *effective items* is items divided by the design effect: roughly how "
         "many independent items the band's labels are worth. Where every cluster holds one item the correlation "
         "cannot be estimated (a dash) and the design effect is exactly 1; where most clusters hold one item, the "
         "correlation rests on the few that hold more and is imprecise.")
    eff = []
    for b in TWO_LABEL_BANDS:
        cs_s, cs_g = cluster_summary(_rows(sci, b)), cluster_summary(_rows(gen, b))
        g_eff = cs_g["n"] if cs_g["multi"] == 0 else cs_g["n_eff"]
        eff.append(f"{_code(b)} {_n(cs_s['n_eff'])} scientific against {_n(g_eff)} general effective items "
                   f"({len(_rows(sci, b)):,} and {len(_rows(gen, b)):,} items)")
    w(f"- **Clusters and effective sample size** differ between the arms band by band ({_ref('clusters')}); in the "
      f"two longest bands, where CAP's papers and MSumBench's articles each carry many items: {'; '.join(eff)}.")
    shared = built["shared"]["equal"]
    s_sh = sum(v["shared"] for v in shared[ARM_SCIENTIFIC].values())
    g_sh = sum(v["shared"] for v in shared[ARM_GENERAL].values())
    w(f"- **Documents shared across clusters.** {s_sh:,} scientific items ({100 * s_sh / len(sci):.1f}%) and "
      f"{g_sh:,} general items ({100 * g_sh / len(gen):.1f}%) have a document that also belongs to another cluster "
      "in the same arm: an abstract paired with several ClimateCheck claims, or an article on which several "
      "TRIVIA+ answers were written. A CAP paper is its own cluster. Resampling clusters treats those items as "
      "independent, so the effective sizes above are, if anything, too high.")
    ocr = cf["ocr"]
    scans = sorted(p for p, n in ocr.items() if n > OCR_MAX_DIGITAL)
    cap_scan = [r for r in cap_in if r["strata"]["paper"] in scans]
    cap_papers_in = {r["strata"]["paper"] for r in cap_in}
    w(f"- **The quality of CAP's text.** CAP's documents are the papers converted from PDF to markdown, each table "
      "picture followed by a short model-written description of its rows, columns and metrics; the bands of CAP's "
      f"items rest on the markdown's length, those descriptions included. {_say(len(scans)).capitalize()} papers are "
      "pages scanned from print and read by machine (in the text first extracted from their PDFs, words broken into "
      f"single spaced letters occur {min(ocr[p] for p in scans):,} to {max(ocr[p] for p in scans):,} times in each, "
      f"against at most {max(n for p, n in ocr.items() if p not in scans):,} in any other paper); "
      f"{_n(len(cap_scan))} of the arm's {len(cap_in):,} CAP answers are about those papers "
      f"({len(cap_papers_in & set(scans)):,} of the {len(cap_papers_in):,} CAP papers in the arm). The conversion's "
      "own notes record that five of the first 86 papers converted and all ten converted later were read page by "
      "page against their PDFs, and estimate that the first 86 still hold a few hundred slips that change a number "
      "or a meaning, mostly in inline formulas and in the papers read by machine; this report does not measure them.")
    w(f"- **Labels published before the test split's.** {n26:,} of the scientific arm's {len(sci):,} items "
      f"({100 * n26 / len(sci):.1f}%) come from the ClimateCheck train 2026 portion, whose gold labels have been "
      f"public since {_long_date(LABELS_PUBLIC_DATE)} ({_ref('cc_split')} gives them cell by cell); the test "
      "split's labels were published in June 2026. CAP's labels are public too: the release used here, of "
      f"{_long_date(CAP_RELEASE_DATE)}, carries all of them ({len(cap_in):,} items, {100 * len(cap_in) / len(sci):.1f}%). "
      "A detector whose training data runs past those dates may have seen them.")
    thin_bands = [(b, arm, len(_rows(rows_, b))) for b in ARM_BAND_NAMES
                  for arm, rows_ in ((ARM_SCIENTIFIC, sci), (ARM_GENERAL, gen)) if len(_rows(rows_, b)) < THIN]
    if thin_bands:
        w("- **Small bands.** " + "; ".join(f"{_code(b)} holds only {n} items in the {a} arm" for b, a, n in thin_bands) + ".")
    if thin:
        one = len(thin) == 1
        w(f"- **Small steps.** {'No band holds' if not thin_bands else 'Beyond those bands, no other band holds'} "
          f"fewer than {THIN} items in either arm, but {'one length step does' if one else 'some length steps do'}: "
          + "; ".join(f"{_code(c)} ({n} in the {a} arm)" for c, a, n in thin)
          + f". {'Its' if one else 'Their'} label shares can differ by many points from rounding alone ({_ref('steps')}).")
    by_level = {}
    for plan in plans:
        by_level[plan.band] = {r["strata"]["arm_source"] for r in _rows(sci, plan.band)}
        if plan.band in LENGTH_STEPS:
            for c in plan.cells:
                by_level[c.name] = {r["strata"]["arm_source"] for r in _rows(sci, plan.band, c.name)}
    single: dict[str, list[str]] = defaultdict(list)
    for name, srcs in by_level.items():
        families = {"climatecheck" if x.startswith("climatecheck") else x for x in srcs}
        if len(families) == 1:
            label = "ClimateCheck" if families == {"climatecheck"} else CAP_ARM_SOURCES[next(iter(srcs))][1]
            single[label].append(_code(name))
    if single:
        phrases = [f"{_and(levels)} hold{'s' if len(levels) == 1 else ''} {src} items only" for src, levels in single.items()]
        w("- **Source and length go together inside the scientific arm.** Which source fills a band changes with "
          f"length ({_ref('sci_sources')}): " + ", and ".join(phrases) + ". A length effect measured inside the "
          "scientific arm is partly a difference between its sources.")
    w("- **Not measured here**, among other things: how each benchmark's labels were annotated and how well the "
      "annotators agreed (each CAP answer was labelled once, by the annotator who wrote the question), the topics of "
      "the documents, and how the texts were prepared (MSumBench's articles are lower-cased, with special "
      "characters removed). Nothing in this report shows that these differences are harmless.")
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
def print_summary(built: Mapping[str, Any]) -> None:
    lm, cf = built["label_matched"], built["cap_facts"]
    print("=" * 78)
    print("BAND-MATCHED ARMS WITH FOUR BENCHMARKS AND EQUAL BAND SHARES — dry summary")
    print("=" * 78)
    for name, pool in lm["pools"].items():
        drops = ", ".join(f"{d['rule']} {sum(d['removed'].values())}" for d in pool.drops) or "none"
        print(f"  {name:24s} released {sum(pool.released.values()):5d}  drops: {drops}  -> pool {len(pool.pool)}")
    statuses = Counter(loc.status for loc in cf["located"].values())
    print(f"\n  CAP answer locations: {dict(statuses)}")
    for loc in sorted(cf["located"].values(), key=lambda l: l.paper):
        if loc.later or loc.status != "main_text":
            print(f"    {loc.status:16s} {loc.paper:22s} {loc.recorded!r:24s} first line {loc.first} "
                  f"reference list at {loc.reference_line}; {loc.later} same-form line(s) after it")
    choice = built["choice"]
    print("\n  equal band shares — candidates (breakpoint = the band whose ratio sets the shares):")
    for cand in choice["candidates"]:
        flag = " <- chosen" if cand is choice["chosen"] else (" (max total)" if cand is choice["max_total"] else "")
        print(f"    {ARM_BAND_NAMES[cand['breakpoint']]:8s} sci {cand['n_scientific']:5d} {cand['scientific']}  "
              f"gen {cand['n_general']:5d} {cand['general']}  1/n+1/n={cand['objective']:.6f}{flag}")
    for arm in ARMS:
        rows = built["arms"][arm]
        print(f"\n  {arm}: label match {len(lm['arms'][arm])} -> equal band shares {len(rows)}")
        for band in ARM_BAND_NAMES:
            b1 = sum(1 for r in lm["arms"][arm] if r["strata"]["arm_band"] == band)
            b2 = [r for r in rows if r["strata"]["arm_band"] == band]
            n_cap = sum(1 for r in b2 if r["strata"]["arm_source"] == CAP_SOURCE)
            print(f"    {band:8s} {b1:5d} -> {len(b2):5d} ({100 * len(b2) / len(rows):5.2f}%)  (CAP {n_cap})")
    print()
    for g in two_label_gaps(built["arms"], lm["plans"]):
        where = g["band"] + (f" / {g['cell']}" if g["cell"] else "")
        print(f"  {where:22s} [{g['scheme'].name}] sci {g['shares'][ARM_SCIENTIFIC]['n']:5d}  gen "
              f"{g['shares'][ARM_GENERAL]['n']:5d}  gap (pp) "
              + "  ".join(f"{l[:7]} {g['gap'][l]:+6.2f}" for l in g["scheme"].labels))
    for (band, source), v in sorted(built["lost"].items()):
        if v["lost_to_labels"] or v["lost_to_length"] or v["lost_to_bands"]:
            print(f"    {band:8s} {source:24s} pool {v['pool']:5d}  labels {v['lost_to_labels']:5d}  steps "
                  f"{v['lost_to_length']:4d}  band shares {v['lost_to_bands']:5d}  kept {v['kept']:5d}")
    print(f"\n  releases: MSumBench {MSUMBENCH_RELEASE_COMMIT[:7]} · CAP {CAP_RELEASE_COMMIT[:7]}")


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

    # Refuse before anything loads. Item files are written once and hashed: runs are keyed on their
    # item ids, and the report describes exactly these files.
    existing = [p for p in OUTPUTS if p.exists()]
    if existing and not (args.dry_run or args.report_only or args.force):
        print("⛔ refusing to overwrite: " + ", ".join(str(p) for p in existing) + ". Use --report-only to "
              "rewrite the report from a byte-identical rebuild, or --force if you have decided to redraw the "
              "arms.", file=sys.stderr)
        return 1
    try:
        built = build_four(args.triviaplus_path)
        report = render_four_report(built)
    except BandMatchError as exc:
        print(f"⛔ build stopped: {exc}", file=sys.stderr)
        return 1
    print_summary(built)
    arms = built["arms"]

    if args.dry_run:
        print(f"\ndry run — nothing written (the report would be {len(report):,} characters)")
        return 0
    if args.report_only:
        for arm, path in ITEM_PATHS.items():
            if not path.exists() or not verify_sha256(path):
                print(f"⛔ {path} is missing or does not match its .sha256 sidecar", file=sys.stderr)
                return 1
            if path.read_bytes() != serialize(arms[arm]):
                print(f"⛔ {path} differs from a fresh build: the data or the code changed. The report would "
                      "describe files that are not on disk; stop and find out why.", file=sys.stderr)
                return 1
        write_text_retry(REPORT_PATH, report)
        print(f"\n  wrote {REPORT_PATH} (the arms match a fresh build byte for byte)")
        return 0
    for arm, path in ITEM_PATHS.items():
        digest = write_items(path, arms[arm])
        if digest != sha256_bytes(serialize(arms[arm])) or write_sha256(path) != digest:
            raise BandMatchError(f"{path}: the bytes written, their sidecar and the build disagree")
        print(f"\n  wrote {path}  ({len(arms[arm]):,} items, no source text)")
        print(f"  wrote {sidecar_path(path)}  sha256 {digest}")
    write_text_retry(REPORT_PATH, report)
    print(f"  wrote {REPORT_PATH}")
    print("\n  ⛔ Any run on these files needs a FRESH --cache-dir: their item ids are shared with earlier runs.")
    return 0


if __name__ == "__main__":
    raise SystemExit(_main())
