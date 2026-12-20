"""The MVKG trial set: 10 statements from each half of the MVKG package, drawn by a fixed rule.

The package ``data/research_paper_subset_bigpilot/`` has a research-paper half (CAP, MSumBench, CovidQA) and a
TRIVIA+ half matched to it; ``scripts/mvkg_make_pdfs.py`` made every document a PDF. The trial pick follows these
rules, and the script checks each one again on the result:

1. 10 statements per half, each on a different document.
2. 5 supported and 5 unsupported (``gold_2class``) per half.
3. Research-paper half: CAP, MSumBench and CovidQA all present.
4. TRIVIA+ half matched to it: every length group (``length_step``, the group the package's halves are matched on,
   as its README defines it) holds as many supported and as many unsupported statements on both halves.
5. TRIVIA+ pool: every TRIVIA+ source of the package (Natural Questions, TriviaQA, MS MARCO), not Wikipedia
   documents only: the package's TriviaQA documents are mostly web pages anyway. ``--trivia-sources`` narrows it
   (e.g. ``nq,trivia``).
6. Only statements whose document's PDF passed its check in ``data/mvkg/pdf_manifest.jsonl``: out go the four
   TRIVIA+ documents whose Arabic or Hebrew words pdftotext returns reordered.

The draw (seed 20260731, one ``random.Random`` for both halves): the research half takes 5 supported and 5
unsupported statements with ``random.sample`` from the sorted pools, drawn again until rules 1 and 3 hold and a
TRIVIA+ match for its length groups exists; the TRIVIA+ half then takes, per (length group, label), the needed
number with ``random.sample`` from that cell's pool, drawn again until its 10 documents differ. Every valid pick is
equally likely. A rule that can never be met stops the script, naming it.

Writes ``results/subsets/mvkg_trial_10_10.jsonl`` (+ ``.sha256``): ids, labels, lengths, the document's
``text_sha256.evidence`` and its PDF path, no text. Never overwritten: an existing file is kept when it holds the same
bytes, otherwise the script stops.

    python -m scripts.mvkg_pick_trial --dry-run   # the pick and every check; writes nothing
    python -m scripts.mvkg_pick_trial
"""

from __future__ import annotations

import argparse
import json
import random
import sys
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any, Final, Sequence

from src.artifacts import configure_console, sha256_bytes, verify_sha256

REPO: Final[Path] = Path(__file__).resolve().parents[1]
PACKAGE: Final[Path] = REPO / "data" / "research_paper_subset_bigpilot" / "research_paper_subset.jsonl"
MANIFEST: Final[Path] = REPO / "data" / "mvkg" / "pdf_manifest.jsonl"
OUT: Final[Path] = REPO / "results" / "subsets" / "mvkg_trial_10_10.jsonl"
SEED: Final[int] = 20260731
PER_HALF: Final[int] = 10
PER_LABEL: Final[int] = 5
RESEARCH, TRIVIA = "research_paper", "triviaplus_match"
RESEARCH_SOURCES: Final[dict[str, str]] = {"cap_english": "cap", "msumbench_medical": "msumbench",
                                           "covidqa": "covidqa"}
TRIVIA_SOURCES: Final[tuple[str, ...]] = ("nq", "trivia", "msmarco")
LENGTH_GROUPS: Final[tuple[str, ...]] = ("<1K", "1K-2.5K", "2.5K-5K", "5K-12K", "12K-20K", "20K-40K", "40K-60K",
                                         "60K-80K", ">=80K")
LABELS: Final[tuple[str, ...]] = ("supported", "unsupported")
MAX_ATTEMPTS: Final[int] = 1_000_000


class PickError(RuntimeError):
    """A rule cannot be met, or an input is not what it should be: nothing is written."""


def source_of(row: dict[str, Any]) -> str:
    return RESEARCH_SOURCES[row["source_part"]] if row["subset_group"] == RESEARCH else row["strata"]["src"]


def doc_of(row: dict[str, Any]) -> str:
    return row["text_sha256"]["evidence"]


def cell_of(row: dict[str, Any]) -> tuple[str, str]:
    return row["length_step"], row["gold_2class"]


def load(trivia_sources: Sequence[str]) -> tuple[list[dict[str, Any]], list[dict[str, Any]], dict[str, Any], list[str]]:
    """The two eligible pools (sorted by item_id), the manifest by document, and what was left out and why."""
    if not verify_sha256(PACKAGE):
        raise PickError(f"{PACKAGE} does not match its .sha256")
    rows = [json.loads(line) for line in PACKAGE.read_text(encoding="utf-8").splitlines() if line.strip()]
    manifest = {r["evidence_sha256"]: r for r in
                (json.loads(line) for line in MANIFEST.read_text(encoding="utf-8").splitlines() if line.strip())}
    research, trivia, notes = [], [], []
    failed_docs: dict[str, list[str]] = defaultdict(list)
    no_pdf: list[str] = []
    other_source = Counter()
    for row in sorted(rows, key=lambda r: r["item_id"]):
        if row["length_step"] not in LENGTH_GROUPS or row["gold_2class"] not in LABELS:
            raise PickError(f"{row['item_id']}: length group {row['length_step']!r} or label {row['gold_2class']!r} "
                            "is not one the README defines")
        pdf = manifest.get(doc_of(row))
        if pdf is None:
            no_pdf.append(row["item_id"])
            continue
        if row["item_id"] not in pdf["item_ids"]:
            raise PickError(f"{row['item_id']}: the manifest's document does not list it")
        if not pdf["check_passed"]:
            failed_docs[pdf["doc"]].append(row["item_id"])
            continue
        if row["subset_group"] == RESEARCH:
            research.append(row)
        elif source_of(row) in trivia_sources:
            trivia.append(row)
        else:
            other_source[source_of(row)] += 1
    for doc, ids in sorted(failed_docs.items()):
        notes.append(f"{doc}: its PDF did not pass its check; its {len(ids)} statement(s) are out")
    if no_pdf:
        notes.append(f"{len(no_pdf)} statement(s) have no PDF in the manifest and are out: {', '.join(no_pdf)}")
    for src, n in sorted(other_source.items()):
        notes.append(f"TRIVIA+ source {src}: {n} statement(s) out by --trivia-sources")
    return research, trivia, manifest, notes


def trivia_feasible(cells: Counter[tuple[str, str]], trivia: Sequence[dict[str, Any]]) -> bool:
    """Can the TRIVIA+ pool give these (length group, label) counts on all-different documents? A document has one
    length group, so each group is its own two-slot-type matching; Hall's condition decides it."""
    docs: dict[tuple[str, str], set[str]] = defaultdict(set)
    for row in trivia:
        docs[cell_of(row)].add(doc_of(row))
    for group in {g for g, _ in cells}:
        need_s, need_u = cells[(group, "supported")], cells[(group, "unsupported")]
        sup, uns = docs[(group, "supported")], docs[(group, "unsupported")]
        if len(sup) < need_s or len(uns) < need_u or len(sup | uns) < need_s + need_u:
            return False
    return True


def draw(research: Sequence[dict[str, Any]], trivia: Sequence[dict[str, Any]]) -> tuple[list, list, dict[str, int]]:
    rng = random.Random(SEED)
    pools = {label: [r for r in research if r["gold_2class"] == label] for label in LABELS}
    for label, pool in pools.items():
        if len({doc_of(r) for r in pool}) < PER_LABEL:
            raise PickError(f"rule 2 cannot be met: the research half has {len({doc_of(r) for r in pool})} "
                            f"documents with a {label} statement")
    missing = set(RESEARCH_SOURCES.values()) - {source_of(r) for r in research}
    if missing:
        raise PickError(f"rule 3 cannot be met: no eligible research statement from {sorted(missing)}")
    rejected: Counter[str] = Counter()
    for attempt in range(1, MAX_ATTEMPTS + 1):
        pick = [r for label in LABELS for r in rng.sample(pools[label], PER_LABEL)]
        if len({doc_of(r) for r in pick}) < PER_HALF:
            rejected["rule 1: two statements on one document"] += 1
        elif {source_of(r) for r in pick} != set(RESEARCH_SOURCES.values()):
            rejected["rule 3: a research source missing"] += 1
        elif not trivia_feasible(Counter(cell_of(r) for r in pick), trivia):
            rejected["rule 4: no TRIVIA+ match for its length groups"] += 1
        else:
            research_pick, research_attempts = pick, attempt
            break
    else:
        raise PickError(f"no valid research pick in {MAX_ATTEMPTS:,} draws; rejections: {dict(rejected)}")
    cells = Counter(cell_of(r) for r in research_pick)
    cell_pools = {cell: [r for r in trivia if cell_of(r) == cell] for cell in sorted(cells)}
    for attempt in range(1, MAX_ATTEMPTS + 1):
        pick = [r for cell in sorted(cells) for r in rng.sample(cell_pools[cell], cells[cell])]
        if len({doc_of(r) for r in pick}) == PER_HALF:
            trivia_pick, trivia_attempts = pick, attempt
            break
    else:
        raise PickError(f"no TRIVIA+ match on 10 different documents in {MAX_ATTEMPTS:,} draws")
    tally = {"research draws": research_attempts, "TRIVIA+ draws": trivia_attempts,
             **{f"research draws rejected, {k}": v for k, v in sorted(rejected.items())}}
    return research_pick, trivia_pick, tally


def require(ok: bool, what: str) -> None:
    if not ok:
        raise PickError(f"the pick breaks {what}")


def check(research_pick: Sequence[dict[str, Any]], trivia_pick: Sequence[dict[str, Any]],
          trivia_sources: Sequence[str], manifest: dict[str, Any]) -> None:
    """Every rule, again, on the result."""
    for half, pick in ((RESEARCH, research_pick), (TRIVIA, trivia_pick)):
        require(len(pick) == PER_HALF and len({r["item_id"] for r in pick}) == PER_HALF, f"rule 1 ({half}: count)")
        require(len({doc_of(r) for r in pick}) == PER_HALF, f"rule 1 ({half}: documents)")
        require(all(r["subset_group"] == half for r in pick), f"rule 1 ({half}: a statement of the other half)")
        require(Counter(r["gold_2class"] for r in pick) == {label: PER_LABEL for label in LABELS}, f"rule 2 ({half})")
        require(all(manifest[doc_of(r)]["check_passed"] and r["item_id"] in manifest[doc_of(r)]["item_ids"]
                    for r in pick), f"rule 6 ({half})")
    require({source_of(r) for r in research_pick} == set(RESEARCH_SOURCES.values()), "rule 3")
    require(Counter(map(cell_of, research_pick)) == Counter(map(cell_of, trivia_pick)), "rule 4")
    require(all(source_of(r) in trivia_sources for r in trivia_pick), "rule 5")


def output_row(row: dict[str, Any], manifest: dict[str, Any]) -> dict[str, Any]:
    pdf = manifest[doc_of(row)]
    return {"item_id": row["item_id"], "half": row["subset_group"], "source": source_of(row),
            "gold_2class": row["gold_2class"], "gold_3class": row["gold_3class"], "length_group": row["length_step"],
            "length_chars": row["length_chars"], "evidence_sha256": doc_of(row), "pdf_path": pdf["pdf_path"]}


def write_once(path: Path, data: bytes) -> str:
    if path.exists():
        if path.read_bytes() == data:
            return "unchanged"
        raise PickError(f"{path} exists and differs from this pick: not overwritten")
    path.write_bytes(data)
    return "written"


def main(argv: Sequence[str] | None = None) -> int:
    configure_console()
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--dry-run", action="store_true", help="the pick and every check; writes nothing")
    parser.add_argument("--trivia-sources", default=",".join(TRIVIA_SOURCES),
                        help=f"TRIVIA+ sources the TRIVIA+ half may draw from (default: {','.join(TRIVIA_SOURCES)})")
    args = parser.parse_args(argv)
    trivia_sources = tuple(s for s in args.trivia_sources.split(",") if s)
    unknown = set(trivia_sources) - set(TRIVIA_SOURCES)
    if unknown:
        parser.error(f"unknown TRIVIA+ source(s): {sorted(unknown)}")
    try:
        research, trivia, manifest, notes = load(trivia_sources)
        print(f"eligible: {len(research)} research-paper statements, {len(trivia)} TRIVIA+ statements "
              f"({', '.join(trivia_sources)})")
        for note in notes:
            print(f"  out: {note}")
        research_pick, trivia_pick, tally = draw(research, trivia)
        check(research_pick, trivia_pick, trivia_sources, manifest)
    except PickError as exc:
        print(f"⛔ {exc}", file=sys.stderr)
        return 2
    print("draws: " + "; ".join(f"{k} {v}" for k, v in tally.items()))
    order = {g: i for i, g in enumerate(LENGTH_GROUPS)}
    rows = sorted((output_row(r, manifest) for r in [*research_pick, *trivia_pick]),
                  key=lambda r: (r["half"] != RESEARCH, order[r["length_group"]], r["gold_2class"], r["item_id"]))
    print("\n| half | item_id | source | label | length group | document length |")
    print("|---|---|---|---|---|---:|")
    for r in rows:
        print(f"| {'research' if r['half'] == RESEARCH else 'TRIVIA+'} | `{r['item_id']}` | {r['source']} | "
              f"{r['gold_2class']} | {r['length_group']} | {r['length_chars']:,} |")
    if args.dry_run:
        print("\n--dry-run: nothing written")
        return 0
    text = "".join(json.dumps(r, ensure_ascii=False, sort_keys=True, separators=(",", ":")) + "\n" for r in rows)
    data = text.encode("utf-8")
    sidecar = OUT.with_suffix(".sha256")
    sidecar_data = (sha256_bytes(data) + "  " + OUT.name + "\n").encode("utf-8")
    try:
        OUT.parent.mkdir(parents=True, exist_ok=True)
        print(f"\n{write_once(OUT, data)}: {OUT.relative_to(REPO).as_posix()}")
        print(f"{write_once(sidecar, sidecar_data)}: {sidecar.relative_to(REPO).as_posix()}")
    except PickError as exc:
        print(f"⛔ {exc}", file=sys.stderr)
        return 2
    return 0


if __name__ == "__main__":
    sys.exit(main())
