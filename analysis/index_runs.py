"""Generate ``results/README.md`` - the index of every run directory on disk.

The runs under ``results/`` are filed in seven tiers (``smoke_tests``, ``probe_runs``,
``full_og_pilot_runs``, ``full_mirror_pilot_runs``, ``full_final_pilot_runs``, ``full_final_bigpilot_runs``,
``full_benchmarks_run``), each split by
detector (``raw_llm``, ``llm_with_wrapper``,
``llm_with_rationale``, ``llm_with_critic``). This module walks that tree and writes the
index, so the map cannot drift from the directories the way a hand-typed one would.

**It reads committed tables only and makes no API call.** Every field comes off disk:
the run id from the directory's own ``T9.md``, the item count from the matching
``results/predictions/predictions_<run_id>.jsonl``, and the sidecar counts from the
filenames. Nothing is inferred and nothing is typed by hand.

**A directory with no ``T*.md`` is listed too, marked ``no tables``.** Five such
directories exist: a run wrote its ``claims_``/``reasoning_`` sidecar there but the tables
were never built, or were built elsewhere. Dropping them from the index would make the
index disagree with the disk, which is the one thing it exists to prevent.

**The two contamination probes sit outside the tier tree**, in
``results/contamination/``, so that a probe's tables, figures, sampling reports and paired
delta live together rather than being scattered across four places. They are scanned as
their own section for the same reason the tables-less directories are listed: an index
that silently omits two runs is worse than no index. The MVKG comparison's two subset reports
(``results/mvkg_comparison_research142/``) are scanned as their own section for the same reason.

    python -m analysis.index_runs              # writes results/README.md
    python -m analysis.index_runs --dry-run    # prints it, writes nothing
"""

from __future__ import annotations

import argparse
import re
import sys
from pathlib import Path
from typing import Final, NamedTuple

REPO: Final[Path] = Path(__file__).resolve().parent.parent
RESULTS: Final[Path] = REPO / "results"
PREDICTIONS: Final[Path] = RESULTS / "predictions"

#: The tiers, in the order they are reported - smallest kind of run first.
TIERS: Final[tuple[tuple[str, str], ...]] = (
    ("smoke_tests", "the 40-item smoke-test gate runs"),
    ("probe_runs", "small exploratory runs, 1-100 items"),
    ("full_og_pilot_runs", "the reportable runs over the original balanced pilot "
                           "(items_pilot.jsonl) and subsets of it, 101-600 items"),
    ("full_mirror_pilot_runs", "the reportable runs over the mirrored pilot, drawn "
                               "from the matched arms (300 + 300 statements)"),
    ("full_final_pilot_runs", "the reportable runs over the final-benchmark pilot, "
                              "drawn from the final matched benchmark (300 + 300 statements). A run "
                              "reused from the big pilot is cut to it (`_cut`)"),
    ("full_final_bigpilot_runs", "the reportable runs over the big pilot, drawn from the final "
                                 "matched benchmark (479 + 491 statements): the statement set the paper "
                                 "reports. A run reused from the full benchmark is cut to it (`_cut`)"),
    ("full_benchmarks_run", "runs over a FULL constructed benchmark, not a sample of "
                            "one - the matched arms, and the census when it is built"),
)

#: Detector folder -> the prompt condition that produces it. The mapping is derived from
#: the run id, never guessed: `condA` is the raw detector, `condRC` the RefChecker
#: wrapper, `condAR` the audit-record arm, `condAC` the critic over an AR run.
DETECTORS: Final[dict[str, tuple[str, str]]] = {
    "raw_llm": ("condition A (and AL, AN)",
                "the model answering directly; AL and AN with lenient prompts"
                ""),
    "llm_with_wrapper": ("condition RC", "the RefChecker wrapper"),
    "llm_with_rationale": ("condition AR", "verdict + structured audit record"),
    "llm_with_critic": ("condition AC", "a second pass over an AR run"),
}

#: The contamination probes live here rather than in a tier: the two probes produce tables,
#: figures, a ceiling analysis, two sampling reports and a paired delta, and keeping the
#: run beside the artifacts that explain it is worth more than tier symmetry.
CONTAMINATION: Final[str] = "contamination"
#: The MVKG comparison lives here rather than in a tier, for the same reason: two pinned-subset reports
#: (``src.report --subset``, MGN and raw Sonnet 5.5 on the same 142 statements) and the README saying what may be
#: compared between them stay in one folder (``src.paths.MVKG_COMPARISON_DIR``).
MVKG_COMPARISON: Final[str] = "mvkg_comparison_research142"

_RUN_ID = re.compile(r"202\d{5}T\d{6}Z_cond[A-Z]+_[a-z_0-9]+")


class RunDir(NamedTuple):
    """One run directory, as it is on disk."""

    name: str
    run_id: str | None
    n_items: int | None
    n_tables: int
    n_sidecars: int


def _run_ids_of(tables_dir: Path) -> list[str]:
    """Every run a directory documents, read out of its own ``T9.md``.

    T9 names the runs behind its own directory and no others. That is usually
    exactly one; a merged report (the matched arms: two item files but one sweep)
    documents two, and indexing only the first would record half the work.

    Sidecar filenames are not used here: a directory accumulates one sidecar per resumed
    leg, so the newest filename is not reliably the run that was reported.
    """
    t9 = tables_dir / "T9.md"
    if not t9.exists():
        return []
    seen: list[str] = []
    for found in _RUN_ID.finditer(t9.read_text(encoding="utf-8")):
        if found.group(0) not in seen:
            seen.append(found.group(0))
    return seen


def _run_id_of(tables_dir: Path) -> str | None:
    """The first run a directory documents, or ``None``. Kept for callers wanting one."""
    ids = _run_ids_of(tables_dir)
    return ids[0] if ids else None


def _item_count(run_id: str | None) -> int | None:
    """Rows in the run's committed predictions file, or ``None`` when it is absent.

    Note: absent is a real state, not an error. ``tables_effort_medium_nemotron_super``'s
    predictions file is missing from disk and the repository has no commits, so it cannot
    be recovered - see ``analysis/domain_delta.py``, contrast ``super-pilot``.
    """
    if run_id is None:
        return None
    path = PREDICTIONS / f"predictions_{run_id}.jsonl"
    if not path.exists():
        return None
    return sum(1 for line in path.read_text(encoding="utf-8").splitlines() if line.strip())


#: A run reused on the big pilot (``src.report --cut``), or on the final-benchmark pilot, states in
#: its T9 how many statements its tables hold; its predictions files are the whole runs', so their row counts would
#: overstate it.
_CUT_NOTE = re.compile(r"These tables report the (?:big pilot|final-benchmark pilot)'s ([\d,]+) statements")
#: a pinned-subset report (``src.report --subset``) states its own statement count the same way
_SUBSET_NOTE = re.compile(r"These tables report the ([\d,]+) statements of the pinned subset")


def _describe(d: Path) -> RunDir:
    """Describe one run directory from what is on disk. Counts only."""
    run_ids = _run_ids_of(d)
    t9 = d / "T9.md"
    text = t9.read_text(encoding="utf-8") if t9.exists() else ""
    cut = _CUT_NOTE.search(text) or _SUBSET_NOTE.search(text)
    if cut:
        n_items: int | None = int(cut.group(1).replace(",", ""))
    else:
        known = [c for c in (_item_count(r) for r in run_ids) if c is not None]
        n_items = sum(known) if known else None
    return RunDir(
        name=d.name,
        run_id=" + ".join(run_ids) if run_ids else None,
        n_items=n_items,
        n_tables=len(list(d.glob("T*.md"))),
        n_sidecars=(len(list(d.glob("claims_*.jsonl")))
                    + len(list(d.glob("reasoning_*.jsonl")))
                    + len(list(d.glob("rationales_*.jsonl")))),
    )


def scan(results: Path = RESULTS) -> dict[str, dict[str, list[RunDir]]]:
    """Walk the tiered tree and describe every run directory in it."""
    tree: dict[str, dict[str, list[RunDir]]] = {}
    for tier, _ in TIERS:
        tier_dir = results / tier
        if not tier_dir.is_dir():
            continue
        for detector in sorted(p.name for p in tier_dir.iterdir() if p.is_dir()):
            runs = [_describe(d) for d in sorted((tier_dir / detector).iterdir())
                    if d.is_dir()]
            if runs:
                tree.setdefault(tier, {})[detector] = runs
    return tree


def scan_contamination(results: Path = RESULTS) -> list[RunDir]:
    """The two contamination probes' run directories in ``results/contamination/``.

    These are deliberately outside the tier tree, so `scan` cannot see them. They are
    still runs and still belong in the index: a `tables_*` directory that no index lists
    is exactly how a result gets quietly forgotten.
    """
    root = results / CONTAMINATION
    if not root.is_dir():
        return []
    return [_describe(d) for d in sorted(root.iterdir())
            if d.is_dir() and d.name.startswith("tables_")]


def scan_mvkg_comparison(results: Path = RESULTS) -> list[RunDir]:
    """The MVKG comparison's two subset reports in ``results/mvkg_comparison_research142/``.

    Outside the tier tree like the contamination probes, so `scan` cannot see them; every subfolder holding a
    ``T9.md`` is listed (their names carry no ``tables_`` prefix).
    """
    root = results / MVKG_COMPARISON
    if not root.is_dir():
        return []
    return [_describe(d) for d in sorted(root.iterdir()) if d.is_dir() and (d / "T9.md").exists()]


def _run_table(runs: list[RunDir]) -> list[str]:
    """One markdown table of run directories."""
    rows = ["| directory | run id | items | tables | sidecars |",
            "|---|---|---:|---:|---:|"]
    rows += [f"| `{r.name}` | `{r.run_id or '-'}` | "
             f"{r.n_items if r.n_items is not None else '-'} | "
             f"{r.n_tables or '**no tables**'} | {r.n_sidecars} |" for r in runs]
    return rows


def render(tree: dict[str, dict[str, list[RunDir]]],
           contamination: list[RunDir] | None = None,
           mvkg_comparison: list[RunDir] | None = None) -> str:
    """Render the index. Counts only - never a verdict, a metric or any source text."""
    contamination = contamination or []
    mvkg_comparison = mvkg_comparison or []
    total = (sum(len(runs) for dets in tree.values() for runs in dets.values())
             + len(contamination) + len(mvkg_comparison))
    out: list[str] = [
        "# `results/` - what is in here",
        "",
        "> **Generated by `python -m analysis.index_runs`. Do not hand-edit.**",
        "> It reads committed tables and predictions only, and makes no API call.",
        "",
        f"**{total} run directories**, filed by *what kind of run it was*, then by "
        "*which detector produced it*.",
        "",
        "The detector folder is derived from the condition in the run id, never guessed:",
        "",
        "| folder | condition | what it is |",
        "|---|---|---|",
    ]
    out += [f"| `{det}` | {cond} | {what} |" for det, (cond, what) in DETECTORS.items()]
    out += [
        "",
        "⭐ **Directory names are unchanged from the old flat layout** - only their parent "
        "moved, so every name written in the project's notes and in any `T9.md` still "
        "resolves by basename.",
        "",
        "⚠️ **`report.py` does not place a run for you.** Pass `--tables-dir` with the full "
        "tiered path; its `run_N` fallback still writes to `results/run_N` at the top "
        "level, which is how the flat clutter came about.",
        "",
        "⚠️ **`items` is the row count of the run's committed predictions file**, not a "
        "count of what was requested. `-` means that file is not on disk. A run reused on the "
        "big pilot or the final-benchmark pilot (`_cut`) shows the statements its T9 says "
        "its tables hold.",
        "",
    ]
    for tier, blurb in TIERS:
        if tier not in tree:
            continue
        out += [f"## `{tier}/` - {blurb}", ""]
        for detector, runs in tree[tier].items():
            out += [f"### `{detector}/`", ""] + _run_table(runs) + [""]

    if contamination:
        out += [
            "## `contamination/` - the exposure probes",
            "",
            "⚠️ **Outside the tier tree on purpose.** These two runs come with figures, "
            "two sampling reports, a ceiling analysis and a paired delta, so the whole "
            "probe is kept in one folder instead of being split across four places. They "
            "are condition A (`raw_llm`) runs of 299 and 300 items.",
            "",
            "⛔ **They load ClimateCheck's TRAIN split** - the one authorized exception to "
            "the never-load-train rule, in its own `climatecheck:train2025:` "
            "namespace and its own item file. Nothing else in the repo may touch it.",
            "",
        ] + _run_table(contamination) + [
            "",
            "Alongside them in that folder:",
            "",
            "- `figures_contamination_cc2025/`, `figures_contamination_cc2025_draw2/` - "
            "the comparison PNGs, each with the draw's `sampling_report.json`. ⚠️ The "
            "report `.md` links these by **relative** path, so the figures must stay "
            "siblings of it.",
            "- `contamination_cc2025_draw2_ceiling.json` - the max-bipartite-matching "
            "ceiling that asked whether a second draw could be independent. ⚠️ Its `.md` "
            "render was deleted 2026-08-28; regenerate with "
            "`python -m analysis.ceiling_contamination_draw2`.",
            "- `contamination_cc2025_draw2_sampling_report.md` - the draw-2 report.",
            "- `contamination_paired_delta.json` - ⭐ the number both probes exist to "
            "produce: ΔBA (exposed train) − (protected test), all three scopes, both "
            "draws, with and without the neighbour-bin top-up.",
            "",
        ]

    if mvkg_comparison:
        out += [
            f"## `{MVKG_COMPARISON}/` - MGN and raw Sonnet 5.5 on the same 142 research-paper statements",
            "",
            "⚠️ **Outside the tier tree on purpose**, like `contamination/`: two pinned-subset reports "
            "(`src.report --subset results/subsets/mvkg_research_142.jsonl`, a subset of the big pilot's "
            "scientific half) and the `README.md` beside them, which says what may and may not be compared "
            "between them. `items` is the statements each report's T9 says its tables hold.",
            "",
        ] + _run_table(mvkg_comparison) + [""]

    out += [
        "## Not filed here",
        "",
        "Everything else at `results/` top level is **not a run**:",
        "",
        "- `predictions/` - one `predictions_<run_id>.jsonl` per run, plus "
        "`superseded_<date>/` holding the partial files a resume replaced. "
        "⛔ Never report from a superseded file.",
        "- `contamination/` - the exposure probes, indexed in their own section "
        "above. Not loose files: a run folder with its figures and reports.",
        *([f"- `{MVKG_COMPARISON}/` - the MVKG comparison's two subset reports, indexed in their own "
           "section above, with their README."] if mvkg_comparison else []),
        "- `probes/` - the thinking-probe JSON reports. Aggregate stats only.",
        "- `subsets/` - the `--item-ids-from` pairing files. Ids, labels and counts only.",
        "- `reasoning/`, `figures_*/` - sidecars and generated figures.",
        "- `comparisons/` - 17 JSON outputs of `analysis/*.py` comparing runs "
        "(`domain_delta_*`, `critic_vs_first_pass*`, `replicate_delta_ci*`, "
        "`replicate_agreement*`, and three one-offs). Not runs themselves.",
        "- `matched_arms_sampling_report.json` - a sampling RECIPE, not a "
        "comparison, so it stays at top level. ⛔ Read by a test; do not move it.",
        "",
        "`manifest/` is at the repo root, not here.",
        "",
        "⛔ **`claims_*.jsonl`, `reasoning_*.jsonl` and `rationales_*.jsonl` are gitignored "
        "by filename prefix, at any depth**, because they carry source-derived text and "
        "TRIVIA+ is CC BY-NC-ND. The `sidecars` column counts them; it "
        "never reproduces them.",
        "",
    ]
    return "\n".join(out)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Index the run directories in results/.")
    parser.add_argument("--dry-run", action="store_true",
                        help="print the index and write nothing")
    parser.add_argument("--out", type=Path, default=RESULTS / "README.md",
                        help="where to write (default: results/README.md)")
    args = parser.parse_args(argv)

    text = render(scan(), scan_contamination(), scan_mvkg_comparison())
    if args.dry_run:
        sys.stdout.write(text)
        return 0
    args.out.write_text(text, encoding="utf-8")
    print(f"wrote {args.out.relative_to(REPO)}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
