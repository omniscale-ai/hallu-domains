"""Where every generated artifact goes - one source of truth for the output layout.

The ``results/`` layout is a convention rather than a pile: run tables are filed by tier and
detector, cross-run comparisons go to
``results/comparisons/``, and the narrative write-up of a comparison goes to the write-ups folder (``DOCS_DIR``).
A convention that lives only in prose drifts the first time someone is in a hurry, so the
derivation lives here and everything else imports it.

    from src.paths import tables_dir_for, comparison_json, comparison_md

**This module computes paths. It never creates, moves or deletes anything.** Callers
decide whether to write; keeping the decision and the derivation apart is what makes the
derivation safe to call from a ``--dry-run``.

The rules, in full:

===========================  ==================================================
a run's tables               ``results/<tier>/<detector>/tables_<arm>_<model>/``
a cross-run comparison JSON  ``results/comparisons/<stem>.json``
a comparison write-up        ``DOCS_DIR/<stem>.md``
a run's own response cache   ``caches/<name>/`` (the shared ``cache/`` stays at the root)
===========================  ==================================================

**The tier is a function of item count and the detector is a function of the run id.**
Neither is guessed: the condition is embedded in every run id (``condA``, ``condRC``,
``condAR``, ``condAC``), and the tiers are the kinds of run this project actually makes - a
40-item pilot gate, a small probe, a reportable run over the original balanced pilot
(``full_og_pilot_runs``), over the mirrored pilot (``full_mirror_pilot_runs``), over the
final-benchmark pilot (``full_final_pilot_runs``) or over the big pilot
(``full_final_bigpilot_runs``), or a full-benchmark run.

**The last of those is a flag, not an inference.** A run over a full constructed
benchmark (the matched arms, the census) is distinguished by the item file it was
given, not by its size - the matched arms are 1,248 and 2,550 items and would otherwise
be filed beside the 600-item pilots. Pass ``full_benchmark=True``.

**The contamination probes are a deliberate exception** and live in
``results/contamination/`` regardless of size, so that a probe's tables, figures, sampling
reports and paired delta stay together. `tables_dir_for` takes ``contamination=True`` for
them rather than trying to detect it - the item file, not the run id, is what makes a run
a contamination probe, and this module does not read item files.

**The MVKG comparison is the second such exception**: ``results/mvkg_comparison_research142/``
(``MVKG_COMPARISON_DIR``) holds two pinned-subset reports (``src.report --subset``) and the README
that says what may be compared between them, whatever their size.
"""

from __future__ import annotations

import logging
from pathlib import Path, PurePosixPath
from typing import Final

__all__ = [
    "COMPARISONS_DIR", "CONTAMINATION_DIR", "DOCS_DIR", "FINAL_DOCS_DIR", "RESULTS_DIR", "final_md",
    "MVKG_COMPARISON_DIR", "MVKG_COMPARISON_REPORTS",
    "SMOKE_TESTS", "PROBE_RUNS", "FULL_OG_PILOT_RUNS", "FULL_MIRROR_PILOT_RUNS",
    "FULL_FINAL_PILOT_RUNS", "FULL_FINAL_BIGPILOT_RUNS", "FULL_BENCHMARKS_RUN",
    "comparison_json", "comparison_md", "condition_of", "detector_folder",
    "auto_tables_name", "is_comparison_json_path", "tables_dir_for", "tier_for",
    "FULL_BENCHMARK_ITEM_FILES", "is_full_benchmark_items",
    "MIRROR_PILOT_ITEM_FILES", "is_mirror_pilot_items", "OLDER_PILOT_ITEMS", "OLDER_PILOT_SHA256",
    "FINAL_BENCHMARK_ITEMS", "FINAL_BENCHMARK_THREECLASS_ITEMS", "FINAL_BENCHMARK_SHA256",
    "FINAL_BENCHMARK_THREECLASS_SHA256",
    "FINAL_BENCHMARK_DIR", "FINAL_BENCHMARK_FILE", "FINAL_BENCHMARK_TEXT_DIGESTS",
    "is_final_benchmark_items", "is_final_benchmark_threeclass_items",
    "FINAL_PILOT_ITEMS", "FINAL_PILOT_ITEM_FILES", "FINAL_PILOT_SHA256", "is_final_pilot_items",
    "FINAL_BIGPILOT_ITEMS", "FINAL_BIGPILOT_ITEM_FILES", "FINAL_BIGPILOT_SHA256", "is_final_bigpilot_items",
    "CACHES_DIR", "SHARED_CACHE_DIR", "CacheDirConflict", "cache_roots", "resolve_cache_dir",
]

logger = logging.getLogger(__name__)

RESULTS_DIR: Final[Path] = Path("results")
#: Write-ups go to two folders: ``FINAL_DOCS_DIR`` (the md files for the research paper) and
#: ``DOCS_DIR`` (every other write-up). A new write-up goes to ``DOCS_DIR`` unless it is meant for the paper.
DOCS_DIR: Final[Path] = Path("docs") / "everything_else"
FINAL_DOCS_DIR: Final[Path] = Path("docs") / "final_stuff"
COMPARISONS_DIR: Final[Path] = RESULTS_DIR / "comparisons"
CONTAMINATION_DIR: Final[Path] = RESULTS_DIR / "contamination"
#: The MVKG comparison's tables: MGN and raw Sonnet 5.5 on the same 142 research-paper
#: statements of the big pilot, two pinned-subset reports (``src.report --subset``) side by side with a README saying
#: what may be compared between them. Outside the tier tree for the contamination probes' reason: the two table sets
#: and their README stay in one folder. Its two subfolders are named in ``MVKG_COMPARISON_REPORTS``.
MVKG_COMPARISON_DIR: Final[Path] = RESULTS_DIR / "mvkg_comparison_research142"
#: the MVKG comparison's two subset reports: MGN's own run, and raw Sonnet 5.5's reused run cut to the 142
MVKG_COMPARISON_REPORTS: Final[tuple[str, str]] = ("mvkg_sonnet55_effort_high_run1", "raw_sonnet55_effort_high_cut")

SMOKE_TESTS: Final[str] = "smoke_tests"
PROBE_RUNS: Final[str] = "probe_runs"
#: The reportable runs over the original balanced pilot (`items/items_pilot.jsonl`) and
#: subsets of it. Formerly named `full_pilot_runs`; renamed when the mirrored pilot got
#: its own tier beside it. The run directories inside kept their names.
FULL_OG_PILOT_RUNS: Final[str] = "full_og_pilot_runs"
#: The reportable runs over the mirrored pilot (300 + 300 statements drawn from
#: the matched arms). Size cannot detect this: its files are 300 items, exactly the size
#: of an OG pilot half, so the item file decides it, as it does for `FULL_BENCHMARKS_RUN`.
FULL_MIRROR_PILOT_RUNS: Final[str] = "full_mirror_pilot_runs"
#: The reportable runs over the final-benchmark pilot (300 + 300 statements drawn from the
#: final matched benchmark, option 4). Its halves are 300 items like the mirror's, so the item file
#: decides it, never the size.
FULL_FINAL_PILOT_RUNS: Final[str] = "full_final_pilot_runs"
#: The reportable runs over the big pilot (479 + 491 statements drawn from the final matched benchmark,
#: the final-benchmark pilot's 600 among them): the statement set the paper reports. By the item
#: file, never the size; a full-benchmark run cut to the big pilot (`src.report --cut`) files here too.
FULL_FINAL_BIGPILOT_RUNS: Final[str] = "full_final_bigpilot_runs"
#: A run over a full constructed benchmark rather than a sample of one - the
#: matched arms, and the census when it is built. Size cannot detect this: the
#: scientific arm is 1,248 items and the general arm 2,550, so both would otherwise
#: land in `full_og_pilot_runs` beside the 600-item pilots and read as more of the same.
#: The item file is what makes a run a full-benchmark run, and this module does not
#: read item files - so the caller says so, exactly as it does for a contamination
#: probe.
FULL_BENCHMARKS_RUN: Final[str] = "full_benchmarks_run"

#: The item files that are a full constructed benchmark rather than a sample of one.
#: This is the only thing that distinguishes `FULL_BENCHMARKS_RUN` from
#: `FULL_OG_PILOT_RUNS` - size cannot, because the matched arms straddle the pilots.
#: `items.jsonl` is listed although it has never been built: the census is the
#: original full-benchmark run, and listing it now means it cannot be misfiled later.
FULL_BENCHMARK_ITEM_FILES: Final[frozenset[str]] = frozenset({
    "items_arm_scientific.jsonl",     # the matched arms, 1,245 items - de-duplicated
    "items_arm_general.jsonl",        # the matched arms, 2,485 items - de-duplicated
    "items_bandmatched_scientific.jsonl",  # the band-matched arms (3 benchmarks)
    "items_bandmatched_general.jsonl",     # the band-matched arms
    "items_bandmatched_equalbands_scientific.jsonl",  # a subset of the band-matched arms: equal band shares
    "items_bandmatched_equalbands_general.jsonl",     # the same, general arm
    "items_bandmatched_four_scientific.jsonl",  # the band-matched arms with CAP (4 benchmarks)
    "items_bandmatched_four_general.jsonl",     # the same, general arm
    "items.jsonl",                    # the census - not yet built
})

#: The item files of the mirrored pilot. The only thing that distinguishes
#: `FULL_MIRROR_PILOT_RUNS` from `FULL_OG_PILOT_RUNS`.
MIRROR_PILOT_ITEM_FILES: Final[frozenset[str]] = frozenset({
    "items_mirror_pilot_scientific.jsonl",   # 300 (264 ClimateCheck + 36 CovidQA)
    "items_mirror_pilot_general.jsonl",      # 300
})

#: The older pilots: the original balanced pilot and the mirrored pilot. No model
#: makes calls on them unless one is named explicitly (`src.final_benchmark.run_refusal`, ``ALLOW_PILOTS``); the
#: final-benchmark pilot and the big pilot are not among them. Known by name, and by content (the committed sha256s)
#: for a copy.
OLDER_PILOT_ITEMS: Final[dict[str, tuple[Path, ...]]] = {
    "og": (Path("items/items_pilot.jsonl"),),
    "mirror": (Path("items/items_mirror_pilot_scientific.jsonl"), Path("items/items_mirror_pilot_general.jsonl")),
}
OLDER_PILOT_SHA256: Final[dict[str, frozenset[str]]] = {
    "og": frozenset({"611e84140008c5f0db97ee072f87b96dd1050b5020867e1bfee1cf150b35e163"}),
    "mirror": frozenset({"1edd26540f1505c006b4a116b30f4d002a1e4af510f1aa9af940a51fe948dbdf",
                         "6391609bf9282957cb609b40c7d22419776a2db9ce6b3b5ee28448db051e46cf"}),
}

#: The matched arms. There is exactly one version of each arm file and
#: it is the de-duplicated one: the 11 rows whose exact copies carried conflicting gold
#: are gone, and agreeing exact copies are collapsed to the smallest item_id.
#: The superseded pre-de-duplication pair (1,248 / 2,550) was deleted, together with the
#: tables built from it, and the four committed predictions files were rewritten to drop
#: the same 68 rows. Every artefact in the repo is therefore on one footing.
#: `items/items_arm_v2_removed_rows.jsonl` lists the 68 by id, and is the exclusion list
#: to hand anyone still scoring against the old pair.
MATCHED_ARM_ITEMS: Final[dict[str, Path]] = {
    "scientific": Path("items/items_arm_scientific.jsonl"),
    "general": Path("items/items_arm_general.jsonl"),
}

#: The band-matched arms: ClimateCheck (test + train 2026), CovidQA and MSumBench
#: medical against TRIVIA+ minus CovidQA, with the three label shares matched inside every
#: length band (and inside every 20K step of >=20K). A second constructed benchmark beside the
#: matched arms, which it does not replace. Written by `python -m src.sample_bandmatched_arms`.
#: Its item ids are shared with earlier runs (verbatim loader ids), so any run on these
#: files needs a fresh --cache-dir: the shared cache would re-serve old answers silently.
BANDMATCHED_ARM_ITEMS: Final[dict[str, Path]] = {
    "scientific": Path("items/items_bandmatched_scientific.jsonl"),
    "general": Path("items/items_bandmatched_general.jsonl"),
}

#: The band-matched arms with equal band shares: a subset of `BANDMATCHED_ARM_ITEMS` in which
#: every length band also holds the same share of both arms. Every row is a verbatim row of the
#: band-matched file of its arm. Written by `python -m src.sample_bandmatched_equal_bands`, which pins
#: the band-matched arms' two files by sha256. Fresh --cache-dir for any run on them, as for those.
BANDMATCHED_EQUALBANDS_ARM_ITEMS: Final[dict[str, Path]] = {
    "scientific": Path("items/items_bandmatched_equalbands_scientific.jsonl"),
    "general": Path("items/items_bandmatched_equalbands_general.jsonl"),
}

#: The band-matched arms with four benchmarks: the band-matched arms' sources plus CAP English in the
#: scientific arm, as item files. Bands 1-4 matched on three labels, `12K-20K` and `>=20K` on two
#: (CAP has only supported / not supported), the general arm keeping its own contradicted /
#: not-mentioned split there. CAP rows are binary-only (`schema.is_binary_only`). Written by
#: `python -m src.sample_bandmatched_arms_four`. Fresh --cache-dir for any run on them.
BANDMATCHED_FOUR_ARM_ITEMS: Final[dict[str, Path]] = {
    "scientific": Path("items/items_bandmatched_four_scientific.jsonl"),
    "general": Path("items/items_bandmatched_four_general.jsonl"),
}

#: The final matched benchmark, in two versions that always run together.
#: * the complete version: option 4's two files, every row, graded on two
#:   classes (supported / unsupported) so CAP's binary-only answers are scored;
#: * the three-class version: a strict subset of it, every line verbatim
#:   (CAP's 122 rows out, and 124 TRIVIA+ rows of the two longest bands), graded on three.
#: The three-class version is never run on its own: one run of the complete version yields both
#: versions' tables (`src.final_benchmark`). `src.run` refuses its files.
FINAL_BENCHMARK_ITEMS: Final[dict[str, Path]] = BANDMATCHED_FOUR_ARM_ITEMS
FINAL_BENCHMARK_THREECLASS_ITEMS: Final[dict[str, Path]] = {
    "scientific": Path("items/items_bandmatched_four_threeclass_scientific.jsonl"),
    "general": Path("items/items_bandmatched_four_threeclass_general.jsonl"),
}
#: sha256 of the complete version's two files, so a copy of them anywhere is still recognised.
#: Redrawn 2026-10-07 with CAP banded by its markdown's length; the first draw's files were
#: 36f25272e63c... / a0a185e68b1d....
FINAL_BENCHMARK_SHA256: Final[dict[str, str]] = {
    "scientific": "c84241feb36b5dc5831f0d52a92bf01c11d3df71ffd5206318c6d53f5d28ad2c",
    "general": "b16d99057976f09c11ec1ec0b4e6a77b06007847299f65f4233cb919eed631c9",
}
#: sha256 of the three-class version's two files (written by `src.sample_final_threeclass`; rebuilt
#: 2026-10-07 on the redrawn complete version).
FINAL_BENCHMARK_THREECLASS_SHA256: Final[dict[str, str]] = {
    "scientific": "f92af51235dcd517e8deda5d02989104768f78f3685b48f0f5e140e5a9bf7b9b",
    "general": "3bb20210b0c429008d4c5730f665203392d094791a5f163de9bd866f759ff895",
}
#: The self-contained file (every statement with its texts, both versions marked) and the
#: committed list of each statement's text digests both it and hydrate are checked against.
#: The file holds TRIVIA+ text (CC BY-NC-ND): it lives under gitignored data/.
FINAL_BENCHMARK_DIR: Final[Path] = Path("data/final_matched_benchmark")
FINAL_BENCHMARK_FILE: Final[Path] = FINAL_BENCHMARK_DIR / "final_matched_benchmark.jsonl"
FINAL_BENCHMARK_TEXT_DIGESTS: Final[Path] = Path("items/items_bandmatched_four_text_sha256.jsonl")


def is_final_benchmark_items(items_path: str | Path | None) -> bool:
    """Is this one of the final matched benchmark's two (complete) item files? By basename."""
    if not items_path:
        return False
    name = PurePosixPath(str(items_path).replace("\\", "/")).name
    return name in {p.name for p in FINAL_BENCHMARK_ITEMS.values()}


def is_final_benchmark_threeclass_items(items_path: str | Path | None) -> bool:
    """Is this one of the three-class version's item files (never run on their own)? By basename."""
    if not items_path:
        return False
    name = PurePosixPath(str(items_path).replace("\\", "/")).name
    return name in {p.name for p in FINAL_BENCHMARK_THREECLASS_ITEMS.values()}


#: The final-benchmark pilot ("the final pilot"): 300 statements per arm drawn from the
#: final matched benchmark, every row a verbatim row of it, with its matching kept exactly (every length
#: step and every matched label inside it holds the same count in both halves). Written by
#: `python -m src.sample_final_pilot`. Runs on it take the final benchmark's run path: the text digests,
#: the pictures, a fresh cache, both versions' tables (`src.final_benchmark.is_final_family_file`).
FINAL_PILOT_ITEMS: Final[dict[str, Path]] = {
    "scientific": Path("items/items_final_pilot_scientific.jsonl"),
    "general": Path("items/items_final_pilot_general.jsonl"),
}
FINAL_PILOT_ITEM_FILES: Final[frozenset[str]] = frozenset(p.name for p in FINAL_PILOT_ITEMS.values())
#: sha256 of the pilot's two files, so a copy of them anywhere is still recognised.
FINAL_PILOT_SHA256: Final[dict[str, str]] = {
    "scientific": "9eb0d77615c459ed6f67281fafc41722a62c578a9a88aabf53bfdc38588b7dac",
    "general": "82db779d6a22ab4cb30b455b8e8b822b232c32740c70d52fcce17913f02aceab",
}


def is_final_pilot_items(items_path: str | Path | None) -> bool:
    """Is this one half of the final-benchmark pilot? By basename, like the other item-file checks."""
    if not items_path:
        return False
    return PurePosixPath(str(items_path).replace("\\", "/")).name in FINAL_PILOT_ITEM_FILES


#: The big pilot: 479 + 491 statements drawn from the final matched benchmark by
#: `python -m src.sample_final_bigpilot` (2026-10-27), every row a verbatim row of it, the final-benchmark pilot's 600
#: included. The paper reports this statement set only. Runs on it take the final benchmark's
#: run path (`src.final_benchmark.is_final_family_file`): the text digests, the pictures, a fresh cache, both
#: versions' tables. Frozen: never edited or redrawn.
FINAL_BIGPILOT_ITEMS: Final[dict[str, Path]] = {
    "scientific": Path("items/items_final_bigpilot_scientific.jsonl"),
    "general": Path("items/items_final_bigpilot_general.jsonl"),
}
FINAL_BIGPILOT_ITEM_FILES: Final[frozenset[str]] = frozenset(p.name for p in FINAL_BIGPILOT_ITEMS.values())
#: sha256 of the big pilot's two files, so a copy of them anywhere is still recognised.
FINAL_BIGPILOT_SHA256: Final[dict[str, str]] = {
    "scientific": "af98e26a8539d96e7876260495c0196f180ae78b9ab24e97b23dca7cac7b13dd",
    "general": "58a0c8a449cbe074c6f26fda9bb84a6679615101c1f59b82d44cc40c0a9d4ff1",
}


def is_final_bigpilot_items(items_path: str | Path | None) -> bool:
    """Is this one half of the big pilot? By basename, like the other item-file checks."""
    if not items_path:
        return False
    return PurePosixPath(str(items_path).replace("\\", "/")).name in FINAL_BIGPILOT_ITEM_FILES


#: Prompt condition -> detector folder. The condition is in the run id, so this is a
#: lookup rather than a judgement. Adding a condition means adding it here, not in a
#: second copy somewhere downstream.
DETECTOR_BY_CONDITION: Final[dict[str, str]] = {
    "A": "raw_llm",
    # The lenient prompt. Still the raw model answering directly, one call per item, on the full
    # item set; only the system prompt is a lenient rewrite of A's. Filed beside A, and
    # its tables directories carry `lenient` in their names (`_CONDITION_SLUG`).
    "AL": "raw_llm",
    # The third raw prompt (AL plus a "do not use not_mentioned for" list); the
    # raw model answering directly, filed beside A and AL with the slug `lenient2`.
    "AN": "raw_llm",
    "RC": "llm_with_wrapper",
    "AR": "llm_with_rationale",
    # AR on the lenient + list prompt: the same audit-record arm, filed beside AR with the slug
    # `rationale_lenient2`.
    "ARN": "llm_with_rationale",
    "AC": "llm_with_critic",
    # AC and BR on the lenient + list prompt, filed beside them (slugs `critic_lenient2`, `briefs_lenient2`).
    "ACN": "llm_with_critic",
    # One call per item like `A`, but the prompt also carries two briefs
    # generated in advance from the evidence and the claim separately.
    "BR": "llm_with_briefs",
    "BRN": "llm_with_briefs",
    # One call per item like `A`, but the source document is replaced by
    # a graph of concepts and links built from it in a prior call. The judge never sees
    # the document.
    "GR": "llm_with_graph",
    # `GR`'s graph with each concept cut back to id/name/aliases/kind, links
    # untouched, and the source document restored alongside. Its own folder rather
    # than sharing `llm_with_graph`: the judge here sees the document, which is the one
    # thing condition GR is defined by not seeing, so filing the two together invites
    # reading a number from one as a number from the other.
    "GD": "llm_with_graph_doc",
    # `GD` cut further — link `rationale` and non-assumption concept
    # attributes are gone too. Its own folder for `GD`'s reason: the arms differ in
    # what the judge is shown, and filing them together invites reading across them.
    "GS": "llm_with_graph_slim",
    # The full graph and the document — `GR`'s graph with the source
    # restored, so the document is the only thing that varies against `GR`.
    "GF": "llm_with_graph_full_doc",
    # The MVKG graph of each document (another system's knowledge graph of the whole paper) beside
    # the document, on AN's lenient + list prompt. Its own folder: a different graph and a different judge
    # prompt from GD / GF, and filing them together invites reading one arm's number as another's.
    "MGN": "llm_with_mvkg_graph_doc",
    # One call per item like `A`, same prompt but for the verdict list, and a
    # fourth verdict `unsure` in the forced tool. Its own folder rather than sharing
    # `raw_llm` with condition A, because its tables are scored on a smaller,
    # self-selected item set (the abstentions are excluded) and filing the two together
    # invites reading a BA from one beside a BA from the other.
    "UN": "llm_with_unsure",
    # The summary graph, built for one statement from the document, the statement
    # and the question, then judged two ways: SGD = graph + document, SGO = graph only.
    # Not `src.run` conditions: its first pilot ran outside src.run and has no manifest.
    # These codes exist so its tables file under one folder; the two judges get separate
    # tables directories inside it.
    "SGD": "llm_with_summary_graph",
    "SGO": "llm_with_summary_graph",
}

#: The pilot smoke gate is a **40-item** run - that is its definition, not a size band.
#: Size alone cannot separate a gate from a probe: the RefChecker effort probes are
#: 10 items and are probes, not gates. So a run counts as a smoke test only when it is
#: exactly this size, or when the caller says so with ``smoke=True``.
SMOKE_ITEMS: Final[int] = 40

#: The largest item count that still counts as an exploratory probe. Above this a run is
#: reportable: the smallest reportable run in the project is the 299-item contamination
#: draw, and the pilots are 300 and 600.
PROBE_MAX_ITEMS: Final[int] = 100


def is_full_benchmark_items(items_path: str | Path | None) -> bool:
    r"""Is this item file a full constructed benchmark rather than a sample of one?

    Matched on the basename, so it survives the ``items/`` prefix and the Windows
    separator a manifest records (``items\items_arm_general.jsonl``). ``None`` is
    False rather than an error - a caller with no manifest gets the size-band rule,
    which is the safe default.
    """
    if not items_path:
        return False
    return PurePosixPath(str(items_path).replace("\\", "/")).name in FULL_BENCHMARK_ITEM_FILES


def is_mirror_pilot_items(items_path: str | Path | None) -> bool:
    """Is this item file one half of the mirrored pilot?

    Matched on the basename exactly as :func:`is_full_benchmark_items` is, and ``None``
    is False for the same reason.
    """
    if not items_path:
        return False
    return PurePosixPath(str(items_path).replace("\\", "/")).name in MIRROR_PILOT_ITEM_FILES


def condition_of(run_id: str) -> str:
    """The prompt condition embedded in a run id, e.g. ``AR`` from ``..._condAR_...``.

    Raises ``ValueError`` on a run id with no ``cond<X>`` segment rather than guessing.
    A misfiled run is worse than a loud failure: it is invisible.
    """
    for part in run_id.split("_"):
        if part.startswith("cond") and len(part) > 4:
            return part[4:]
    raise ValueError(
        f"no `cond<X>` segment in run id {run_id!r} - cannot derive the detector folder. "
        f"Expected something like `20260828T122619Z_condAC_reasoning_max`."
    )


def detector_folder(run_id: str) -> str:
    """The detector folder a run belongs in, derived from its condition."""
    condition = condition_of(run_id)
    try:
        return DETECTOR_BY_CONDITION[condition]
    except KeyError:
        raise ValueError(
            f"unknown prompt condition {condition!r} in run id {run_id!r}. Add it to "
            f"`DETECTOR_BY_CONDITION` in src/paths.py - known: "
            f"{sorted(DETECTOR_BY_CONDITION)}."
        ) from None


def tier_for(n_items: int, *, smoke: bool = False, full_benchmark: bool = False,
             mirror_pilot: bool = False, final_pilot: bool = False, final_bigpilot: bool = False) -> str:
    """Which run-type folder an ``n_items``-item run belongs in.

    **Size alone cannot tell a pilot gate from a small probe, and pretending otherwise
    misfiles runs.** The gate is *defined* as a 40-item run; the RefChecker effort probes
    are 10 items and are probes. So only an exactly-`SMOKE_ITEMS` run is inferred to be a
    gate - anything else small is a probe - and ``smoke=True`` lets a caller that knows
    better say so. This asymmetry is deliberate: a probe misfiled as a gate reads as a
    protocol check that was never run.

    The contamination draws are called probes throughout the project and are 299 and
    300 items; they are filed by `CONTAMINATION_DIR`, not by this function.

    ``full_benchmark=True`` files a run over a full constructed benchmark - a
    matched arm, or the census - under `FULL_BENCHMARKS_RUN` instead. It is a flag rather
    than an inference for the same reason ``contamination`` is: what distinguishes such a
    run is the item file it was given, which this module never reads. It wins over the
    size bands, but not over ``smoke`` - a 40-item gate is a gate whatever it was run on.

    ``mirror_pilot=True`` files a reportable run over the mirrored pilot under
    `FULL_MIRROR_PILOT_RUNS`, and ``final_pilot=True`` one over the final-benchmark pilot
    under `FULL_FINAL_PILOT_RUNS`, by the same flag-not-inference rule; ``final_bigpilot=True`` one
    over the big pilot under `FULL_FINAL_BIGPILOT_RUNS`. Everything else of reportable size
    goes to `FULL_OG_PILOT_RUNS`.
    """
    if n_items <= 0:
        raise ValueError(f"n_items must be positive, got {n_items}")
    if sum((full_benchmark, mirror_pilot, final_pilot, final_bigpilot)) > 1:
        raise ValueError("a run is over ONE of: a full benchmark, the mirrored pilot, the final pilot, "
                         "the big pilot")
    if smoke or n_items == SMOKE_ITEMS:
        return SMOKE_TESTS
    if n_items <= PROBE_MAX_ITEMS:
        return PROBE_RUNS
    if full_benchmark:
        return FULL_BENCHMARKS_RUN
    if mirror_pilot:
        return FULL_MIRROR_PILOT_RUNS
    if final_pilot:
        return FULL_FINAL_PILOT_RUNS
    if final_bigpilot:
        return FULL_FINAL_BIGPILOT_RUNS
    return FULL_OG_PILOT_RUNS


def tables_dir_for(run_id: str, n_items: int, name: str, *,
                   contamination: bool = False, smoke: bool = False, full_benchmark: bool = False,
                   mirror_pilot: bool = False, final_pilot: bool = False, final_bigpilot: bool = False) -> Path:
    """The directory a run's ``T1..T11`` tables belong in.

    ``name`` is the directory's own name and is passed through unchanged - the convention
    is ``tables_<arm>_<model>``, and run directory names are deliberately stable so that
    every path already written in the documentation and any ``T9.md`` keeps
    resolving by basename.

    Set ``contamination=True`` for a contamination (exposure) probe: those live together in
    ``results/contamination/`` whatever their size.

    Set ``full_benchmark=True`` for a run over a full constructed benchmark rather than a
    sample of one - the matched arms, or the census.

    Set ``mirror_pilot=True`` for a run over the mirrored pilot, ``final_pilot=True`` for one
    over the final-benchmark pilot, ``final_bigpilot=True`` for one over the big pilot.
    """
    if not name.startswith("tables_"):
        raise ValueError(
            f"a run directory is named `tables_<arm>_<model>`, got {name!r}. The prefix is "
            f"what `analysis/index_runs.py` scans for."
        )
    if contamination:
        return CONTAMINATION_DIR / name
    return (RESULTS_DIR / tier_for(n_items, smoke=smoke, full_benchmark=full_benchmark,
                                   mirror_pilot=mirror_pilot, final_pilot=final_pilot,
                                   final_bigpilot=final_bigpilot)
            / detector_folder(run_id) / name)


#: Prompt condition -> the word this project uses for it in a directory name. `A` adds
#: nothing (it is the default arm) and `RC` is omitted because its runs already carry
#: ``detector="refchecker"``, which says the same thing without saying it twice.
_CONDITION_SLUG: Final[dict[str, str]] = {"AR": "rationale", "AC": "critic",
                                          "BR": "briefs", "GR": "graph",
                                          "UN": "unsure", "AL": "lenient",
                                          "AN": "lenient2", "ARN": "rationale_lenient2",
                                          "ACN": "critic_lenient2", "BRN": "briefs_lenient2",
                                          "MGN": "mvkg_lenient2"}


def auto_tables_name(sub_condition: str, model_key: str, *,
                     detector: str = "direct", prompt_condition: str = "A") -> str:
    """A serviceable ``tables_<...>`` directory name derived from a run's manifest.

    **This is the fallback, not the goal.** It exists so that a report can never
    land in a numbered directory at the top level and be lost - not because a generated
    name is as good as a chosen one. A hand-picked name carries what the run was *for*
    (``tables_reasoning_max_pilot_ultra_replicate`` says it is a re-ask;
    ``tables_refchecker_joint5ctx_effort_high_sonnet5_subscription_600`` says the batch
    size, the context flag and the size), and none of that is in the manifest. **Prefer
    `--tables-dir` with a name you thought about.**

    Every component comes off the manifest, so the name cannot disagree with the run:

    >>> auto_tables_name("reasoning_max", "nemotron")
    'tables_reasoning_max_nemotron'
    >>> auto_tables_name("reasoning_max", "nemotron", detector="refchecker")
    'tables_refchecker_reasoning_max_nemotron'
    >>> auto_tables_name("effort_xhigh", "claude-sonnet-5-cc", prompt_condition="AC")
    'tables_critic_effort_xhigh_claude_sonnet_5_cc'
    """
    if not sub_condition or not model_key:
        raise ValueError(
            f"need both sub_condition and model_key to name a run directory, got "
            f"{sub_condition!r} and {model_key!r}"
        )
    parts = ["tables"]
    if detector and detector != "direct":
        parts.append(_slug(detector))
    if prompt_condition in _CONDITION_SLUG:
        parts.append(_CONDITION_SLUG[prompt_condition])
    parts.append(_slug(sub_condition))
    parts.append(_slug(model_key))
    return "_".join(parts)


def _slug(s: str) -> str:
    """Lower-case, and reduce anything that is not a word character to ``_``."""
    out = "".join(c if (c.isalnum() or c == "_") else "_" for c in s.lower())
    while "__" in out:
        out = out.replace("__", "_")
    return out.strip("_")


def comparison_json(stem: str) -> Path:
    """Where a cross-run comparison's machine-readable output goes."""
    return COMPARISONS_DIR / f"{_clean(stem)}.json"


def comparison_md(stem: str) -> Path:
    """Where a comparison's human-readable write-up goes.

    ``DOCS_DIR``, not ``results/``. A rendered table in ``results/`` reads like
    data when it is really prose; the narrative belongs with the other write-ups. A write-up
    meant for the research paper goes to :func:`final_md` instead.
    """
    return DOCS_DIR / f"{_clean(stem)}.md"


def final_md(stem: str) -> Path:
    """Where a write-up for the research paper goes: ``FINAL_DOCS_DIR/<stem>.md``."""
    return FINAL_DOCS_DIR / f"{_clean(stem)}.md"


def is_comparison_json_path(path: Path | str) -> bool:
    """Is ``path`` inside ``results/comparisons/``?

    Used to warn - never to refuse. A caller writing a comparison elsewhere may have a
    reason (``contamination_paired_delta.json`` deliberately lives with its probe), and a
    hard refusal would turn a naming convention into an obstacle.
    """
    parts = Path(path).parts
    return "comparisons" in parts and "results" in parts


def _clean(stem: str) -> str:
    """Reject a stem carrying its own extension or directory, which would double up."""
    if not stem or "/" in stem or "\\" in stem:
        raise ValueError(f"stem must be a bare file stem, got {stem!r}")
    for ext in (".json", ".md"):
        if stem.endswith(ext):
            raise ValueError(
                f"pass a bare stem without an extension, got {stem!r} - "
                f"`comparison_json`/`comparison_md` add it."
            )
    return stem


# ── Response-cache roots ─────────────────────────────────────────────────────

#: The shared response cache: every command's default ``--cache-dir``, and the root many
#: analysis scripts read by this name. It stays at the repo root.
SHARED_CACHE_DIR: Final[str] = "cache"

#: Every other cache root - a replicate's fresh cache, a probe's own cache - lives in here,
#: so the repo root holds one folder instead of fifty.
CACHES_DIR: Final[Path] = Path("caches")

#: This checkout's top level. An absolute path to a cache root there - a script that builds
#: ``ROOT / "cache_x"`` by hand - is filed exactly as the bare name would be.
_REPO_ROOT: Path = Path(__file__).resolve().parents[1]

_reported: set[Path] = set()


class CacheDirConflict(ValueError):
    """One cache root exists both at the repo root and under ``caches/``."""


def _within_repo(path: Path) -> tuple[Path, Path] | None:
    """``(top level, path relative to it)`` for an absolute path sitting directly in this
    checkout's top level or in its ``caches/``; None for anything else (a test's tmp_path)."""
    parent = path.parent
    if parent.resolve() == _REPO_ROOT:
        return parent, Path(path.name)
    if parent.name == CACHES_DIR.name and parent.parent.resolve() == _REPO_ROOT:
        return parent.parent, Path(CACHES_DIR.name, path.name)
    return None


def resolve_cache_dir(cache_dir: str | Path, *, root: str | Path = ".") -> Path:
    """Where the cache root named by ``--cache-dir`` actually is.

    A bare name such as ``cache_run1_mirror_sonnet55_effort_high``, the same name written
    as ``caches/cache_run1_mirror_sonnet55_effort_high``, and either one spelled as an
    absolute path into this checkout are one cache root, and this returns wherever it
    really is:

    * ``caches/<name>`` - its home, and where a new root is made;
    * ``<name>`` at the root, if it is still there (a run started before the move). It is
      used in place: an empty folder under ``caches/`` would make a resumed run re-ask
      every statement, with no error;
    * both places - refused (``CacheDirConflict``), since one copy would be silently ignored.

    The shared ``cache``, any other relative path with a directory part, and absolute paths
    outside this checkout's top level come back as given. ``root`` anchors relative paths;
    the default ``"."`` is the current directory, which ``--cache-dir`` has always been
    relative to. Checks only - this creates nothing; the client makes the folder.
    """
    base = Path(root)
    given = Path(cache_dir)
    if given.is_absolute():
        inside = _within_repo(given)
        if inside is None:
            return given
        base, given = inside
    parts = given.parts
    if len(parts) == 1:
        name = parts[0]
    elif len(parts) == 2 and parts[0] == CACHES_DIR.name:
        name = parts[1]
    else:
        return base / given
    if name in (SHARED_CACHE_DIR, ".", ".."):
        return base / given
    legacy, filed = base / name, base / CACHES_DIR / name
    if legacy.is_dir() and filed.is_dir():
        raise CacheDirConflict(
            f"cache root {name!r} exists twice, at {legacy} and at {filed}; one copy would "
            f"be silently ignored. Merge them into {filed} before running."
        )
    if legacy.is_dir():
        if legacy not in _reported:
            _reported.add(legacy)
            logger.warning(
                "cache root %s is still at the repo root; using it there. Move it into "
                "%s/ once no run is using it.", legacy, CACHES_DIR,
            )
        return legacy
    if filed not in _reported:   # say where it went, once: a session counting files by hand
        _reported.add(filed)     # for the 1:1 check must look there, not at the top level
        logger.info("cache root: %s", filed)
    return filed


def cache_roots(root: str | Path = ".") -> list[Path]:
    """Every cache root on disk: the shared one, any left at the root, all under ``caches/``."""
    base = Path(root)
    shared = base / SHARED_CACHE_DIR
    roots = [shared] if shared.is_dir() else []
    roots += sorted(p for p in base.glob("cache_*") if p.is_dir())
    filed = base / CACHES_DIR
    if filed.is_dir():
        roots += sorted(p for p in filed.iterdir() if p.is_dir())
    return roots
