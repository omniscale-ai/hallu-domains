"""The research-paper part of the big pilot plus as many matched TRIVIA+ statements, as one package for the
MVKG graph method.

The same package as ``scripts/export_research_paper_subset.py`` (its selection rules, checks, README and writer are
reused unchanged), drawn from the big pilot (``src.sample_final_bigpilot``: 970 statements of the final matched
benchmark) instead of the whole benchmark:

* **research-paper statements**: the pilot's MSumBench statements on research articles (by PubMed Central article
  type), and all its CovidQA and CAP statements;
* **TRIVIA+**: in every (length step, two-class label) cell, as many statements of the pilot's general half, drawn at
  random (seed 20260731), first from the statements already in the earlier package's TRIVIA+ half, so MVKG results
  made on that package can be reused, then from the rest. A short cell stops the build: nothing is padded.

Every row is the self-contained file's row unchanged, plus ``subset_group``; every text and picture is checked
against the committed digests before anything is written. Four README sentences that describe the whole benchmark
are replaced by the pilot's (each must be found exactly once).

The package holds TRIVIA+ text (CC BY-NC-ND 4.0): it is written under ``data/`` (gitignored) for private sharing,
and the writer refuses a folder git does not ignore. No API call.

    python -m scripts.export_bigpilot_research_paper_subset --dry-run   # build + every check; writes nothing
    python -m scripts.export_bigpilot_research_paper_subset             # refuses to overwrite; --force rewrites
"""

from __future__ import annotations

import argparse
import logging
import random
import sys
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any, Final, Mapping, Sequence

from scripts import export_research_paper_subset as E
from src.artifacts import read_items, sha256_file
from src.final_benchmark import verify_texts
from src.paths import FINAL_BENCHMARK_FILE
from src.sample_final_bigpilot import BIGPILOT_ITEMS

DEFAULT_OUT_DIR: Final[Path] = E.REPO_ROOT / "data" / "research_paper_subset_bigpilot"
#: The big pilot this selection is made on. A redrawn pilot is a new selection: check it, then re-pin.
BIGPILOT_SHA256: Final[dict[str, str]] = {
    "scientific": "af98e26a8539d96e7876260495c0196f180ae78b9ab24e97b23dca7cac7b13dd",
    "general": "58a0c8a449cbe074c6f26fda9bb84a6679615101c1f59b82d44cc40c0a9d4ff1",
}
BIGPILOT_ROWS: Final[int] = 970
EXPECTED_PAPER_ROWS: Final[dict[str, int]] = {E.MSUMBENCH_PART: 79, E.COVIDQA_PART: 33, E.CAP_PART: 30}
EXPECTED_GENERAL_ROWS: Final[int] = 491
TYPE_NAMES: Final[dict[str, tuple[str, str]]] = {"case-report": ("case report", "case reports"),
                                                 "review-article": ("review", "reviews"),
                                                 "discussion": ("discussion piece", "discussion pieces")}


def bigpilot_ids() -> set[str]:
    ids: set[str] = set()
    for arm, path in BIGPILOT_ITEMS.items():
        if sha256_file(path) != BIGPILOT_SHA256[arm]:
            raise E.SubsetError(f"{path} is not the big pilot this selection was made on — a redrawn pilot is a new "
                                "selection: check it and re-pin BIGPILOT_SHA256")
        ids |= {r["item_id"] for r in read_items(path)}
    return ids


def match_preferring(paper: Sequence[Mapping[str, Any]], general: Sequence[Mapping[str, Any]], earlier: set[str],
                     seed: int = E.SEED) -> list[dict[str, Any]]:
    """``E.match_general``'s draw, except that inside each cell the statements in ``earlier`` are drawn first."""
    for row in general:
        if row["source_part"] != E.GENERAL_PART or row["arm"] != "general":
            raise E.SubsetError(f"{row['item_id']}: not a row of the general half's TRIVIA+ part")
    need = Counter(E.cell_of(r) for r in paper)
    pool: dict[tuple[str, str], list[Mapping[str, Any]]] = defaultdict(list)
    for row in general:
        pool[E.cell_of(row)].append(row)
    rank = E.step_order([*paper, *general])
    rng = random.Random(seed)
    chosen: set[str] = set()
    short = []
    for cell in sorted(need, key=lambda c: (rank[c[0]], E.LABELS.index(c[1]))):
        candidates = sorted(pool.get(cell, []), key=lambda r: r["item_id"])
        if len(candidates) < need[cell]:
            short.append(f"{cell}: need {need[cell]}, have {len(candidates)}")
            continue
        first = [r for r in candidates if r["item_id"] in earlier]
        rest = [r for r in candidates if r["item_id"] not in earlier]
        k = min(need[cell], len(first))
        chosen.update(r["item_id"] for r in rng.sample(first, k) + rng.sample(rest, need[cell] - k))
    if short:
        raise E.SubsetError(f"the pilot's general half is short in {len(short)} cell(s): {short} — nothing is padded")
    return [dict(r) for r in general if r["item_id"] in chosen]


def build(source: Sequence[Mapping[str, Any]], types: Mapping[str, str]) -> tuple[list[dict[str, Any]], dict]:
    """The package's rows (research-paper rows, then their TRIVIA+ match, each in the source's order) and facts."""
    earlier = E.build_rows(source, types)           # the earlier package, redrawn exactly (same source, rules, seed)
    earlier_paper = {r["item_id"] for r in earlier if r["subset_group"] == E.GROUP_PAPER}
    earlier_match = {r["item_id"] for r in earlier if r["subset_group"] == E.GROUP_MATCH}
    ids = bigpilot_ids()
    pilot = [r for r in source if r["item_id"] in ids]
    if len(pilot) != BIGPILOT_ROWS or len(ids) != BIGPILOT_ROWS:
        raise E.SubsetError(f"{len(pilot)} of the big pilot's {len(ids)} statements are in the source")
    paper = E.select_paper_rows(pilot, types)
    if dict(Counter(r["source_part"] for r in paper)) != EXPECTED_PAPER_ROWS:
        raise E.SubsetError(f"the research-paper part is {dict(Counter(r['source_part'] for r in paper))}, not "
                            f"{EXPECTED_PAPER_ROWS} — stop")
    general = [r for r in pilot if r["source_part"] == E.GENERAL_PART]
    if len(general) != EXPECTED_GENERAL_ROWS:
        raise E.SubsetError(f"the pilot's general half holds {len(general)} TRIVIA+ rows, not {EXPECTED_GENERAL_ROWS}")
    match = match_preferring(paper, general, earlier_match)
    if Counter(E.cell_of(r) for r in match) != Counter(E.cell_of(r) for r in paper):
        raise E.SubsetError("the TRIVIA+ match does not have the research-paper part's cells")
    rows = ([{**r, "subset_group": E.GROUP_PAPER} for r in paper]
            + [{**r, "subset_group": E.GROUP_MATCH} for r in match])
    if len({r["item_id"] for r in rows}) != len(rows):
        raise E.SubsetError("a statement is selected twice")
    msum_docs = {E.msumbench_doc(r) for r in pilot if r["source_part"] == E.MSUMBENCH_PART}
    facts = {"pilot_sizes": {arm: sum(1 for r in pilot if r["arm"] == arm) for arm in ("scientific", "general")},
             "paper_in_earlier": sum(1 for r in paper if r["item_id"] in earlier_paper),
             "match_in_earlier": sum(1 for r in match if r["item_id"] in earlier_match),
             "msum_docs": len(msum_docs),
             "msum_types": Counter(types[d] for d in msum_docs)}
    return rows, facts


def readme_for_pilot(rows: Sequence[Mapping[str, Any]], file_sha256: str, facts: Mapping[str, Any]) -> str:
    """The earlier package's README with its four whole-benchmark sentences replaced by the pilot's."""
    text = BASE_RENDER(rows, file_sha256)
    sizes = facts["pilot_sizes"]
    types = facts["msum_types"]
    left_out = [f"{n} {TYPE_NAMES[t][0] if n == 1 else TYPE_NAMES[t][1]}" for t, n in sorted(types.items())
                if t != E.RESEARCH_ARTICLE]
    n_match = sum(1 for r in rows if r["subset_group"] == E.GROUP_MATCH)
    swaps = [
        ("# Research-paper subset of our final matched benchmark", "# Research-paper subset of our pilot"),
        ("are the statements of our final matched benchmark whose documents are research papers, from the three "
         "sources described below.",
         "are the statements of our pilot whose documents are research papers, from the three sources described "
         f"below. The pilot is a {sum(sizes.values()):,}-statement part of our final matched benchmark "
         f"({sizes['scientific']} scientific and {sizes['general']} general statements) with the benchmark's "
         "make-up: each source's share, the length groups and the label mix inside each group."),
        ("Only its 14 research articles are here, by their PubMed Central article type; its 6 case reports, "
         "4 reviews and 1 discussion piece are left out.",
         f"Only research articles are here, by their PubMed Central article type: {types[E.RESEARCH_ARTICLE]} of "
         f"the {facts['msum_docs']} MSumBench articles in our pilot"
         + (f" ({' and '.join(left_out)} left out)." if left_out else ".")),
        (f"drawn at random (seed {E.SEED}) from the general half of our benchmark, so that every length group holds "
         "as many supported and as many unsupported statements as the research-paper half.",
         "drawn from the general half of our pilot so that every length group holds as many supported and as many "
         f"unsupported statements as the research-paper half. Inside each group they are drawn at random (seed "
         f"{E.SEED}), first from the statements already in our earlier research-paper package and then from the "
         f"rest: {facts['match_in_earlier']} of these {n_match} are in that package, and so are all "
         f"{facts['paper_in_earlier']} research-paper statements, so results made on it can be reused."),
    ]
    for old, new in swaps:
        if text.count(old) != 1:
            raise E.SubsetError(f"the earlier README no longer reads {old[:50]!r}... exactly once — update the swaps")
        text = text.replace(old, new)
    return text


BASE_RENDER = E.render_readme


def _main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0],
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--source", type=Path, default=E.REPO_ROOT / FINAL_BENCHMARK_FILE,
                        help="the final matched benchmark's self-contained file")
    parser.add_argument("--pmc-dir", type=Path, default=E.DEFAULT_PMC_DIR, help="the MSumBench audit's PMC XML cache")
    parser.add_argument("--out-dir", type=Path, default=DEFAULT_OUT_DIR, help="the package folder (gitignored)")
    parser.add_argument("--force", action="store_true", help="rewrite a non-empty --out-dir")
    parser.add_argument("--no-zip", action="store_true", help="skip the .zip beside --out-dir")
    parser.add_argument("--dry-run", action="store_true", help="build and check everything; write nothing")
    args = parser.parse_args(argv)
    for stream in (sys.stdout, sys.stderr):
        if hasattr(stream, "reconfigure"):
            stream.reconfigure(encoding="utf-8", errors="replace")
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(message)s")
    try:
        source, raw = E.read_source(args.source)
        types = E.pmc_article_types(args.pmc_dir, (E.msumbench_doc(r) for r in source
                                                   if r["source_part"] == E.MSUMBENCH_PART))
        E.check_article_types(types)
        rows, facts = build(source, types)
        E.check_verbatim(rows, raw)
        E.check_readme_facts(rows)
        n = verify_texts(rows, image_root=args.source.parent)
        print(f"{n} selected statements match the committed text digests (texts and pictures)")
        for line in E.summary_lines(rows):
            print(line)
        print(f"already in the earlier package: research-paper statements {facts['paper_in_earlier']} of "
              f"{sum(EXPECTED_PAPER_ROWS.values())}, TRIVIA+ {facts['match_in_earlier']} of {len(rows) // 2}")
        E.render_readme = lambda r, sha: readme_for_pilot(r, sha, facts)   # the writer renders through this
        if args.dry_run:
            E.render_readme(rows, "dry-run")                              # every README swap checked
            print("dry run: nothing written")
            return 0
        written = E.write_package(rows, source_dir=args.source.parent, out_dir=args.out_dir, force=args.force,
                                  make_zip=not args.no_zip)
    except E.SubsetError as exc:
        print(f"STOP: {exc}", file=sys.stderr)
        return 1
    finally:
        E.render_readme = BASE_RENDER
    print(f"wrote {written['file']} ({written['bytes']:,} bytes, sha256 {written['sha256']}) with "
          f"{written['images']} pictures and {E.README_NAME}")
    if "zip" in written:
        z = written["zip"]
        print(f"zip: {z['path']} ({z['bytes']:,} bytes, {z['members']} files, sha256 {z['sha256']})")
    return 0


if __name__ == "__main__":
    raise SystemExit(_main())
