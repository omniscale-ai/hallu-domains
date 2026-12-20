"""The MVKG research-paper set: every research-paper statement of the big pilot's MVKG package (TRIVIA+ leaves
the MVKG work after the 20-statement trial, so condition MGN runs on the research papers only).

The package ``data/research_paper_subset_bigpilot/`` holds 142 research-paper statements on 51 documents (CAP,
MSumBench, CovidQA). This script takes all of them through the trial pick's own loader and row format
(``scripts.mvkg_pick_trial``: the package checked against its .sha256, every statement's PDF in
``data/mvkg/pdf_manifest.jsonl`` with its check passed) and checks that

1. there are 142 statements on 51 different documents: 30 CAP, 79 MSumBench, 33 CovidQA;
2. every statement is in the big pilot's scientific item file (so one ``src.run`` call covers them);
3. every document is mapped to an MVKG article of collection 20 (``items/mvkg_article_map.jsonl``), so MGN finds a
   graph for each once ``python -m src.mvkg fetch`` has frozen them.

Writes ``results/subsets/mvkg_research_142.jsonl`` (+ ``.sha256``): ids, labels, lengths, the document's
``text_sha256.evidence`` and its PDF path, no text. Never overwritten: an existing file is kept when it holds the same
bytes, otherwise the script stops.

    python -m scripts.mvkg_research_pin --dry-run   # every check; writes nothing
    python -m scripts.mvkg_research_pin
"""

from __future__ import annotations

import argparse
import json
import sys
from collections import Counter
from pathlib import Path
from typing import Any, Final, Sequence

from scripts.mvkg_pick_trial import (LENGTH_GROUPS, PACKAGE, REPO, RESEARCH, TRIVIA_SOURCES, PickError, load,
                                     output_row, write_once)
from src.artifacts import configure_console, read_items, sha256_bytes
from src.mvkg import ARTICLE_MAP, read_article_map
from src.paths import FINAL_BIGPILOT_ITEMS

OUT: Final[Path] = REPO / "results" / "subsets" / "mvkg_research_142.jsonl"
COLLECTION_ID: Final[int] = 20
EXPECTED_SOURCES: Final[dict[str, int]] = {"cap": 30, "msumbench": 79, "covidqa": 33}
EXPECTED_DOCUMENTS: Final[int] = 51


def build() -> list[dict[str, Any]]:
    """Every research-paper statement as a pin row, after every check; raises PickError on any failure."""
    research, _, manifest, _ = load(TRIVIA_SOURCES)  # checks the package's .sha256 first
    rows = [output_row(r, manifest) for r in research]
    in_package = {r["item_id"] for r in (json.loads(line) for line in PACKAGE.read_text(encoding="utf-8").splitlines()
                                         if line.strip()) if r["subset_group"] == RESEARCH}
    left_out = sorted(in_package - {r["item_id"] for r in rows})
    if left_out:
        raise PickError(f"{len(left_out)} research-paper statement(s) have no checked PDF: {left_out[:5]}")
    if any(r["half"] != RESEARCH for r in rows):
        raise PickError("a statement outside the research-paper half")
    sources = dict(Counter(r["source"] for r in rows))
    if sources != EXPECTED_SOURCES or len(rows) != sum(EXPECTED_SOURCES.values()):
        raise PickError(f"the research-paper half holds {sources}, not {EXPECTED_SOURCES}")
    docs = {r["evidence_sha256"] for r in rows}
    if len(docs) != EXPECTED_DOCUMENTS:
        raise PickError(f"{len(docs)} documents, not {EXPECTED_DOCUMENTS}")
    scientific = {i["item_id"] for i in read_items(REPO / FINAL_BIGPILOT_ITEMS["scientific"])}
    outside = sorted(r["item_id"] for r in rows if r["item_id"] not in scientific)
    if outside:
        raise PickError(f"{len(outside)} statement(s) not in the big pilot's scientific item file: {outside[:5]}")
    links = read_article_map(REPO / ARTICLE_MAP)
    unmapped = sorted(d for d in docs if d not in links or links[d].collection_id != COLLECTION_ID)
    if unmapped:
        raise PickError(f"{len(unmapped)} document(s) not mapped to an article of collection {COLLECTION_ID}: "
                        f"first {unmapped[0][:12]}…")
    order = {g: i for i, g in enumerate(LENGTH_GROUPS)}
    return sorted(rows, key=lambda r: (order[r["length_group"]], r["gold_2class"], r["item_id"]))


def main(argv: Sequence[str] | None = None) -> int:
    configure_console()
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--dry-run", action="store_true", help="every check; writes nothing")
    args = parser.parse_args(argv)
    try:
        rows = build()
    except PickError as exc:
        print(f"⛔ {exc}", file=sys.stderr)
        return 2
    links = read_article_map(REPO / ARTICLE_MAP)
    articles = sorted({links[r["evidence_sha256"]].article_id for r in rows})
    print(f"{len(rows)} research-paper statements on {EXPECTED_DOCUMENTS} documents: "
          + ", ".join(f"{s} {n}" for s, n in EXPECTED_SOURCES.items())
          + f"; labels {dict(Counter(r['gold_2class'] for r in rows))}; MVKG articles {articles[0]}-{articles[-1]} "
          f"({len(articles)})")
    if args.dry_run:
        print("--dry-run: nothing written")
        return 0
    data = "".join(json.dumps(r, ensure_ascii=False, sort_keys=True, separators=(",", ":")) + "\n"
                   for r in rows).encode("utf-8")
    sidecar = OUT.with_suffix(".sha256")
    try:
        OUT.parent.mkdir(parents=True, exist_ok=True)
        print(f"{write_once(OUT, data)}: {OUT.relative_to(REPO).as_posix()}")
        print(f"{write_once(sidecar, (sha256_bytes(data) + '  ' + OUT.name + chr(10)).encode('utf-8'))}: "
              f"{sidecar.relative_to(REPO).as_posix()}")
    except PickError as exc:
        print(f"⛔ {exc}", file=sys.stderr)
        return 2
    return 0


if __name__ == "__main__":
    sys.exit(main())
