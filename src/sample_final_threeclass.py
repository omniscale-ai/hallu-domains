"""The final matched benchmark's three-class version: a strict subset of its complete version.

The final matched benchmark (option 4) is run once per configuration, on its complete version:
both arms, every row, graded on two classes (supported / unsupported), which is what lets
CAP's answers be scored at all. Its three-class version is graded on supported / contradicted / not
mentioned, so CAP (two labels only) cannot be in it. Taking CAP's rows (124) out of the scientific
arm's two longest bands breaks option 4's three promises there, and this module restores them by
removing general (TRIVIA+) rows only, in those two bands only (option 3's recipe):

1. **Equal band shares.** The four shorter bands keep every row of both arms. The general arm keeps
   the largest number of rows whose split over the six bands, at the scientific arm's band sizes,
   reproduces those four bands exactly (largest remainder; more rows keeps the arm comparison
   tighter, the rule of ``src.sample_bandmatched_equal_bands``): 190 rows in ``12K-20K`` and 185 in ``>=20K``.
2. **Step shares inside >=20K**, on option 3's two steps, ``20K-40K`` and ``>=40K``: without
   CAP the scientific arm has 27 rows above 40,000 characters, too few for option 4's four steps.
3. **Labels inside every cell, on three labels, at the scientific arm's mix**: only general rows may
   leave, so the general arm follows the scientific side, not the general pool as in option 3.
   ``12K-20K`` cannot follow it exactly: its scientific rows are 14.1% not mentioned, and the
   general arm has 18 not-mentioned rows there against the 27 that share asks for. There supported
   is matched exactly (two labels), all 18 not-mentioned rows stay, contradicted fills the rest:
   contradicted +4.5, not mentioned -4.6 points. Asserted here and stated in the report.
   (Counts for the current draw, with CAP banded by its markdown length; an earlier draw gave 189 / 198
   rows, 30, and +6.1 / -6.2.)

Which rows leave: inside every cell and label, the matched arms' seeded round-robin (seed 20260731, one row per
cluster before any cluster gives a second, the cluster count shared across cells; this build's own
tag) picks the rows that stay, from the complete version's rows there. Every written line is a
verbatim line of the complete version's file, in that file's order.

    python -m src.sample_final_threeclass --dry-run      # build and check; write nothing
    python -m src.sample_final_threeclass                # write both files + the report (refuses to overwrite)
    python -m src.sample_final_threeclass --report-only  # rebuild, require byte equality, rewrite the report

Never run these files: one run of the complete version yields both versions' tables, and
``src.run`` refuses them. This module makes no API call and reads no source text.
"""

from __future__ import annotations

import argparse
import json
import random
import sys
from collections import Counter
from pathlib import Path
from typing import Any, Final, Mapping, Sequence

from src.artifacts import sha256_bytes, sidecar_path, verify_sha256, write_items, write_sha256, write_text_retry
from src.paths import FINAL_BENCHMARK_ITEMS, FINAL_BENCHMARK_SHA256, FINAL_BENCHMARK_THREECLASS_ITEMS
from src.sample_bandmatched_arms import (SEED, BandMatchError, _quiet_ties, _within_rounding, apportion,
                                         serialize)
from src.sample_matched_arms import ARM_BAND_NAMES, ARM_GENERAL, ARM_SCIENTIFIC, _draw_round_robin
from src.schema import GOLD_3CLASS, Item, validate_item

__all__ = ["EXPECTED", "LONG_BANDS", "REPORT_PATH", "STEPS", "build", "cell_targets", "check", "render_report"]

ARMS: Final[tuple[str, str]] = (ARM_SCIENTIFIC, ARM_GENERAL)
L3: Final[tuple[str, str, str]] = tuple(GOLD_3CLASS)  # type: ignore[assignment]
LONG_BANDS: Final[tuple[str, str]] = ("12K-20K", ">=20K")
SHORT_BANDS: Final[tuple[str, ...]] = tuple(b for b in ARM_BAND_NAMES if b not in LONG_BANDS)
#: Option 3's two steps of ``>=20K``: (name, low, high), half-open on the document length.
STEPS: Final[tuple[tuple[str, int, int | None], ...]] = (("20K-40K", 20_000, 40_000), (">=40K", 40_000, None))
STEP_NAMES: Final[tuple[str, ...]] = tuple(name for name, _, _ in STEPS)
#: The cells the long bands are matched in: (band, step or None).
CELLS: Final[tuple[tuple[str, str | None], ...]] = (("12K-20K", None), (">=20K", "20K-40K"), (">=20K", ">=40K"))
TAG: Final[str] = "final_threeclass"
REPORT_PATH: Final[Path] = Path("structural_analysis/matched_arms/8-three-class-version.md")
OUTPUTS: Final[tuple[Path, ...]] = (
    *(p for path in FINAL_BENCHMARK_THREECLASS_ITEMS.values() for p in (path, sidecar_path(path))), REPORT_PATH)

#: What this build measured, pinned so a drift stops it (never adjusted). Measured on the complete
#: version with CAP banded by its markdown; an earlier build on the first draw gave 1,843 / 1,894.
EXPECTED: Final[dict[str, Any]] = {
    "n": {ARM_SCIENTIFIC: 1_832, ARM_GENERAL: 1_882},
    "removed": {
        ("12K-20K", None): {"supported": 1, "contradicted": 17, "not_mentioned": 0},
        (">=20K", "20K-40K"): {"supported": 33, "contradicted": 46, "not_mentioned": 7},
        (">=20K", ">=40K"): {"supported": 10, "contradicted": 10, "not_mentioned": 3},
    },
    "inexact_cells": [("12K-20K", None)],
}


def step_of(row: Mapping[str, Any]) -> str:
    """The option-3 step of a ``>=20K`` row, from its document length."""
    n = row["evidence_chars"]
    return next(name for name, lo, hi in STEPS if n >= lo and (hi is None or n < hi))


def in_cell(row: Mapping[str, Any], band: str, step: str | None) -> bool:
    return row["strata"]["arm_band"] == band and (step is None or step_of(row) == step)


def labels(rows: Sequence[Mapping[str, Any]]) -> dict[str, int]:
    counts = Counter(r["gold_3class"] for r in rows)
    return {label: counts.get(label, 0) for label in L3}


def read_complete() -> dict[str, dict[str, Any]]:
    """Both complete files, pinned by sha256: their raw lines and parsed rows."""
    out: dict[str, dict[str, Any]] = {}
    for arm in ARMS:
        path = FINAL_BENCHMARK_ITEMS[arm]
        data = path.read_bytes()
        if sha256_bytes(data) != FINAL_BENCHMARK_SHA256[arm]:
            raise BandMatchError(f"{path} is not the frozen complete version (sha256 {sha256_bytes(data)}); "
                                 "the three-class version is defined on that file alone — stop")
        lines = data.decode("utf-8").splitlines(keepends=True)
        rows = [json.loads(line) for line in lines]
        out[arm] = {"lines": lines, "rows": rows}
    return out


def cell_targets(n: int, sci: Mapping[str, int], have: Mapping[str, int]) -> tuple[dict[str, int], bool]:
    """The general arm's label counts in one cell of ``n`` rows, and whether they match the scientific
    mix exactly (within rounding). Three labels when the general rows allow it; otherwise supported
    on two labels, every not-mentioned row the share asks for that the general arm has, and
    contradicted for the rest."""
    three = apportion(n, sci, L3)
    if all(three[label] <= have[label] for label in L3):
        return three, True
    two = apportion(n, {"supported": sci["supported"],
                        "unsupported": sci["contradicted"] + sci["not_mentioned"]}, ("supported", "unsupported"))
    nm = min(have["not_mentioned"], three["not_mentioned"])
    out = {"supported": two["supported"], "contradicted": two["unsupported"] - nm, "not_mentioned": nm}
    if any(out[label] < 0 or out[label] > have[label] for label in L3):
        raise BandMatchError(f"no general draw fits {n} rows at the scientific mix {dict(sci)} with {dict(have)}")
    return out, False


def plan(sci: Sequence[Item], gen: Sequence[Item]) -> dict[str, Any]:
    """Every size the general arm keeps: per band, per >=20K step, per label."""
    s_band = {b: sum(1 for r in sci if r["strata"]["arm_band"] == b) for b in ARM_BAND_NAMES}
    g_band = {b: sum(1 for r in gen if r["strata"]["arm_band"] == b) for b in ARM_BAND_NAMES}
    fits = []
    with _quiet_ties():
        for total in range(sum(g_band[b] for b in SHORT_BANDS), len(gen) + 1):
            split = apportion(total, s_band, ARM_BAND_NAMES)
            if all(split[b] == g_band[b] for b in SHORT_BANDS) and all(split[b] <= g_band[b] for b in LONG_BANDS):
                fits.append((total, split))
    if not fits:
        raise BandMatchError("no general size keeps the four shorter bands whole at equal band shares")
    total, sizes = fits[-1]
    s_step = {name: sum(1 for r in sci if r["strata"]["arm_band"] == ">=20K" and step_of(r) == name)
              for name in STEP_NAMES}
    steps = apportion(sizes[">=20K"], s_step, STEP_NAMES)
    n_of = {("12K-20K", None): sizes["12K-20K"], (">=20K", "20K-40K"): steps["20K-40K"],
            (">=20K", ">=40K"): steps[">=40K"]}
    targets: dict[tuple[str, str | None], dict[str, int]] = {}
    exact: dict[tuple[str, str | None], bool] = {}
    for cell in CELLS:
        s_lab = labels([r for r in sci if in_cell(r, *cell)])
        g_lab = labels([r for r in gen if in_cell(r, *cell)])
        targets[cell], exact[cell] = cell_targets(n_of[cell], s_lab, g_lab)
    return {"total": total, "candidates": [t for t, _ in fits], "band_sizes": sizes, "scientific_bands": s_band,
            "complete_general_bands": g_band, "steps": steps, "scientific_steps": s_step, "targets": targets,
            "exact": exact}


def draw(gen: Sequence[Item], the_plan: Mapping[str, Any]) -> set[str]:
    """The general rows that stay: every short-band row, and in each long cell and label the plan's
    count, picked by the matched arms' round-robin with one cluster counter for the whole arm."""
    kept = {r["item_id"] for r in gen if r["strata"]["arm_band"] in SHORT_BANDS}
    used: Counter = Counter()
    for band, step in CELLS:
        for label in L3:
            k = the_plan["targets"][(band, step)][label]
            pool = [r for r in gen if in_cell(r, band, step) and r["gold_3class"] == label]
            rng = random.Random(f"{SEED}|{TAG}|{ARM_GENERAL}|{band}|{step or band}|{label}")
            order = _draw_round_robin(pool, k, rng, used=Counter(used)) if k else []
            if len(order) != k:
                raise BandMatchError(f"general {band}/{step}/{label}: drew {len(order)} of {k}")
            for r in order:
                used[r["cluster_id"]] += 1
            kept.update(r["item_id"] for r in order)
    return kept


def build() -> dict[str, Any]:
    """Both three-class arms and everything the report needs. Writes nothing."""
    complete = read_complete()
    sci_all, gen_all = complete[ARM_SCIENTIFIC]["rows"], complete[ARM_GENERAL]["rows"]
    sci = [r for r in sci_all if r["benchmark"] != "cap"]
    the_plan = plan(sci, gen_all)
    keep = draw(gen_all, the_plan)
    gen = [r for r in gen_all if r["item_id"] in keep]
    lines = {ARM_SCIENTIFIC: [line for line, r in zip(complete[ARM_SCIENTIFIC]["lines"], sci_all) if r["benchmark"] != "cap"],
             ARM_GENERAL: [line for line, r in zip(complete[ARM_GENERAL]["lines"], gen_all) if r["item_id"] in keep]}
    built = {"complete": {ARM_SCIENTIFIC: sci_all, ARM_GENERAL: gen_all}, "arms": {ARM_SCIENTIFIC: sci, ARM_GENERAL: gen},
             "lines": lines, "plan": the_plan}
    check(built)
    return built


def check(built: Mapping[str, Any]) -> None:
    """Every promise of the written arms. Raises on the first broken one."""
    arms, complete, the_plan = built["arms"], built["complete"], built["plan"]
    for arm in ARMS:
        rows = arms[arm]
        if serialize(rows) != "".join(built["lines"][arm]).encode("utf-8"):
            raise BandMatchError(f"{arm}: the rows are not verbatim lines of the complete version, in its order")
        if len({r["item_id"] for r in rows}) != len(rows):
            raise BandMatchError(f"{arm}: an item id repeats")
        for r in rows:
            validate_item(r)
            if r["benchmark"] == "cap" or r["gold_3class"] not in L3:
                raise BandMatchError(f"{r['item_id']}: a row without a three-class label in the three-class version")
        if len(rows) != EXPECTED["n"][arm]:
            raise BandMatchError(f"{arm}: {len(rows)} rows, pinned {EXPECTED['n'][arm]}")
    sci, gen = arms[ARM_SCIENTIFIC], arms[ARM_GENERAL]
    if [r["item_id"] for r in sci] != [r["item_id"] for r in complete[ARM_SCIENTIFIC] if r["benchmark"] != "cap"]:
        raise BandMatchError("the scientific arm is not the complete one minus exactly its CAP rows")
    s_band = {b: sum(1 for r in sci if r["strata"]["arm_band"] == b) for b in ARM_BAND_NAMES}
    g_band = {b: sum(1 for r in gen if r["strata"]["arm_band"] == b) for b in ARM_BAND_NAMES}
    if not _within_rounding(g_band, s_band):
        raise BandMatchError(f"band shares are not within rounding: general {g_band}, scientific {s_band}")
    for b in SHORT_BANDS:   # the four shorter bands: every row of both arms, untouched
        for arm in ARMS:
            want = [r["item_id"] for r in complete[arm] if r["strata"]["arm_band"] == b]
            if [r["item_id"] for r in arms[arm] if r["strata"]["arm_band"] == b] != want:
                raise BandMatchError(f"{arm} {b}: a shorter band lost a row")
    g_step = {name: sum(1 for r in gen if r["strata"]["arm_band"] == ">=20K" and step_of(r) == name) for name in STEP_NAMES}
    if not _within_rounding(g_step, the_plan["scientific_steps"]):
        raise BandMatchError(f">=20K step shares are not within rounding: {g_step} vs {the_plan['scientific_steps']}")
    inexact = []
    for cell in CELLS:
        g_lab = labels([r for r in gen if in_cell(r, *cell)])
        s_lab = labels([r for r in sci if in_cell(r, *cell)])
        if g_lab != the_plan["targets"][cell]:
            raise BandMatchError(f"general {cell}: holds {g_lab}, planned {the_plan['targets'][cell]}")
        if _within_rounding(g_lab, s_lab):
            continue
        if the_plan["exact"][cell]:
            raise BandMatchError(f"{cell}: labels planned exact but not within rounding")
        two_g = {"supported": g_lab["supported"], "unsupported": g_lab["contradicted"] + g_lab["not_mentioned"]}
        two_s = {"supported": s_lab["supported"], "unsupported": s_lab["contradicted"] + s_lab["not_mentioned"]}
        if not _within_rounding(two_g, two_s):
            raise BandMatchError(f"{cell}: not even the two labels are within rounding")
        inexact.append(cell)
    if inexact != EXPECTED["inexact_cells"]:
        raise BandMatchError(f"cells off the three-label match: {inexact}, pinned {EXPECTED['inexact_cells']}")
    complete_gen = complete[ARM_GENERAL]
    for cell, want in EXPECTED["removed"].items():
        removed = {label: labels([r for r in complete_gen if in_cell(r, *cell)])[label] - labels(
            [r for r in gen if in_cell(r, *cell)])[label] for label in L3}
        if removed != want:
            raise BandMatchError(f"general {cell}: removed {removed}, pinned {want}")


# ---------------------------------------------------------------------------------------
# the report (rendered; never hand-edited)
# ---------------------------------------------------------------------------------------
_NAMES: Final[dict[str, str]] = {"supported": "Supported", "contradicted": "Contradicted", "not_mentioned": "Not mentioned"}


def _table(header: Sequence[str], align: str, rows: Sequence[Sequence[str]]) -> list[str]:
    return ["| " + " | ".join(header) + " |", "|" + "|".join("---:" if a == "r" else "---" for a in align) + "|",
            *("| " + " | ".join(row) + " |" for row in rows)]


def _pct(n: int, d: int) -> str:
    return f"{100 * n / d:.1f}%" if d else "–"


def _cell_name(cell: tuple[str, str | None]) -> str:
    band, step = cell
    return f"`{band}`" if step is None else f"`{band}`, step `{step}`"


def render_report(built: Mapping[str, Any]) -> str:
    arms, complete, the_plan = built["arms"], built["complete"], built["plan"]
    sci, gen = arms[ARM_SCIENTIFIC], arms[ARM_GENERAL]
    n_s, n_g = len(sci), len(gen)
    n_cap = sum(1 for r in complete[ARM_SCIENTIFIC] if r["benchmark"] == "cap")
    out: list[str] = ["# The final matched benchmark's three-class version", ""]
    out += [
        "The final matched benchmark is scored in two versions, both from one run of each detector. The "
        "**complete version** holds every statement and is graded on two labels, *supported* and *unsupported*; "
        "that is what lets CAP's answers, which carry only those two labels, be scored. The **three-class "
        "version** is graded on *supported*, *contradicted* and *not mentioned*, so CAP cannot be in it. It is a "
        "subset of the complete version: every statement in it is a statement of the complete version, unchanged.",
        "",
        f"CAP sat only in the two longest bands, `12K-20K` and `>=20K`, so taking its {n_cap:,} answers out leaves the "
        "scientific arm smaller and more often *supported* there. To keep the benchmark's three promises, general "
        "statements are removed in those two bands, and nowhere else: every band stays the same share of both arms; "
        "inside `>=20K` both arms spread the same way over two steps, `20K-40K` and `>=40K`; and inside every band "
        "and step both arms hold the same label shares, now on three labels. Only general statements leave, so the "
        "general arm follows the scientific arm's label mix there.",
        "",
        f"The three-class version holds **{n_s:,}** scientific and **{n_g:,}** general statements.",
        "",
        "**Table 1. Statements per band: the complete version and the three-class version**",
        "",
    ]
    rows = []
    for b in ARM_BAND_NAMES:
        cs = sum(1 for r in complete[ARM_SCIENTIFIC] if r["strata"]["arm_band"] == b)
        cg = sum(1 for r in complete[ARM_GENERAL] if r["strata"]["arm_band"] == b)
        ts = sum(1 for r in sci if r["strata"]["arm_band"] == b)
        tg = sum(1 for r in gen if r["strata"]["arm_band"] == b)
        rows.append([f"`{b}`", f"{cs:,}", f"{ts:,}", f"{ts / n_s:.2%}", f"{cg:,}", f"{tg:,}", f"{tg / n_g:.2%}",
                     f"{100 * (ts / n_s - tg / n_g):+.2f}"])
    rows.append(["**Total**", f"**{len(complete[ARM_SCIENTIFIC]):,}**", f"**{n_s:,}**", "**100.00%**",
                 f"**{len(complete[ARM_GENERAL]):,}**", f"**{n_g:,}**", "**100.00%**", ""])
    out += _table(["Band", "Scientific: complete", "Scientific: three-class", "Share of the arm", "General: complete",
                   "General: three-class", "Share of the arm", "Δ share (pp)"], "lrrrrrrr", rows)
    out += ["", "*How to read this:* the scientific arm loses exactly its CAP answers; the general arm loses "
            "statements only in the two longest bands. *Δ share* is the scientific share minus the general share, "
            "in percentage points (pp).", ""]

    out += ["**Table 2. General statements removed, by band, step and label**", ""]
    rows = []
    complete_gen = complete[ARM_GENERAL]
    for cell in CELLS:
        before = labels([r for r in complete_gen if in_cell(r, *cell)])
        after = labels([r for r in gen if in_cell(r, *cell)])
        rows.append([_cell_name(cell), *(f"{before[l] - after[l]}" for l in L3),
                     f"{sum(before.values()) - sum(after.values())}"])
    out += _table(["Band or step", "Supported", "Contradicted", "Not mentioned", "Removed"], "lrrrr", rows)
    out += ["", "*How to read this:* statements removed from the complete version's general arm. Inside each band, "
            "step and label, the statements that stay were drawn at random (seed 20260731), one per answer before "
            "any answer gives a second.", ""]

    out += ["**Table 3. Label mix in the two longest bands, three labels**", ""]
    rows = []
    for cell in CELLS:
        s_lab = labels([r for r in sci if in_cell(r, *cell)])
        g_lab = labels([r for r in gen if in_cell(r, *cell)])
        ns, ng = sum(s_lab.values()), sum(g_lab.values())
        rows.append([_cell_name(cell), f"{ns}", *(f"{s_lab[l]} — {_pct(s_lab[l], ns)}" for l in L3),
                     f"{ng}", *(f"{g_lab[l]} — {_pct(g_lab[l], ng)}" for l in L3),
                     *(f"{100 * (s_lab[l] / ns - g_lab[l] / ng):+.1f}" for l in L3)])
    out += _table(["Band or step", "Scientific", "Supported", "Contradicted", "Not mentioned", "General", "Supported",
                   "Contradicted", "Not mentioned", "Δ supported (pp)", "Δ contradicted (pp)", "Δ not mentioned (pp)"],
                  "lrrrrrrrrrrr", rows)
    out += ["", "*How to read this:* each label cell gives the count and its share of that arm's statements in the "
            "row; the Δ columns give the scientific share minus the general share. The four shorter bands keep "
            "both arms' statements unchanged and are matched as in the complete version.", ""]

    s12 = labels([r for r in sci if in_cell(r, "12K-20K", None)])
    g12 = labels([r for r in gen if in_cell(r, "12K-20K", None)])
    s20 = labels([r for r in sci if in_cell(r, ">=20K", None)])
    out += [
        "## What is not matched",
        "",
        f"- **The split of unsupported statements in `12K-20K`.** The scientific arm's {sum(s12.values())} statements "
        f"there are {_pct(s12['not_mentioned'], sum(s12.values()))} *not mentioned*; the general arm has "
        f"{g12['not_mentioned']} such statements in that band, fewer than that share needs. *Supported* is matched "
        f"exactly, all {g12['not_mentioned']} *not mentioned* general statements are kept, and *contradicted* makes "
        f"up the rest: {_pct(g12['contradicted'], sum(g12.values()))} contradicted in the general arm against "
        f"{_pct(s12['contradicted'], sum(s12.values()))} in the scientific arm.",
        f"- **Few unsupported statements in `>=20K`.** Without CAP the scientific arm's {sum(s20.values())} statements "
        f"there are {_pct(s20['supported'], sum(s20.values()))} *supported*, with {s20['contradicted']} contradicted "
        f"and {s20['not_mentioned']} not mentioned; the general arm matches that mix, so a score in this band rests "
        "on few unsupported statements in either arm.",
        "- Everything the complete version does not match (task, question shown, claim length, document length inside "
        "the shorter bands, clusters) is unmatched here too.",
        "",
    ]
    return "\n".join(out)


def print_summary(built: Mapping[str, Any]) -> None:
    arms, the_plan = built["arms"], built["plan"]
    print(f"three-class version: scientific {len(arms[ARM_SCIENTIFIC]):,} · general {len(arms[ARM_GENERAL]):,}")
    print(f"  general totals that keep the four shorter bands whole: {the_plan['candidates']} -> {the_plan['total']}")
    print(f"  general long bands: {the_plan['band_sizes']['12K-20K']} / {the_plan['band_sizes']['>=20K']} "
          f"(steps {dict(the_plan['steps'])})")
    for cell in CELLS:
        flag = "" if the_plan["exact"][cell] else "  ⚠️ not within rounding on three labels (stated in the report)"
        print(f"  {cell}: keep {the_plan['targets'][cell]}{flag}")


def _main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--dry-run", action="store_true", help="build and check everything; write nothing")
    mode.add_argument("--report-only", action="store_true",
                      help="rebuild, require the written files to match it byte for byte, rewrite the report")
    parser.add_argument("--force", action="store_true", help="overwrite the existing files and report")
    args = parser.parse_args(argv)
    for stream in (sys.stdout, sys.stderr):
        if hasattr(stream, "reconfigure"):
            stream.reconfigure(encoding="utf-8", errors="replace")
    existing = [p for p in OUTPUTS if p.exists()]
    if existing and not (args.dry_run or args.report_only or args.force):
        print("⛔ refusing to overwrite: " + ", ".join(str(p) for p in existing) + ". Use --report-only to rewrite "
              "the report from a byte-identical rebuild, or --force if you have decided to redraw.", file=sys.stderr)
        return 1
    try:
        built = build()
        report = render_report(built)
    except BandMatchError as exc:
        print(f"⛔ build stopped: {exc}", file=sys.stderr)
        return 1
    print_summary(built)
    if args.dry_run:
        print(f"\ndry run — nothing written (the report would be {len(report):,} characters)")
        return 0
    if args.report_only:
        for arm, path in FINAL_BENCHMARK_THREECLASS_ITEMS.items():
            if not path.exists() or not verify_sha256(path) or path.read_bytes() != serialize(built["arms"][arm]):
                print(f"⛔ {path} is missing, fails its sidecar, or differs from a fresh build — stop", file=sys.stderr)
                return 1
        write_text_retry(REPORT_PATH, report)
        print(f"\n  wrote {REPORT_PATH} (the files match a fresh build byte for byte)")
        return 0
    for arm, path in FINAL_BENCHMARK_THREECLASS_ITEMS.items():
        digest = write_items(path, built["arms"][arm])
        if digest != sha256_bytes(serialize(built["arms"][arm])) or write_sha256(path) != digest:
            raise BandMatchError(f"{path}: the bytes written, their sidecar and the build disagree")
        print(f"\n  wrote {path}  ({len(built['arms'][arm]):,} items, no source text)  sha256 {digest}")
    write_text_retry(REPORT_PATH, report)
    print(f"  wrote {REPORT_PATH}")
    print("\n  ⛔ Never run these files: one run of the complete version yields both versions' tables.")
    return 0


if __name__ == "__main__":
    raise SystemExit(_main())
