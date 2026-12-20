"""The research-paper part of the final matched benchmark, plus as many matched TRIVIA+ statements, as one
self-contained package to share.

It is for a graph method built for long research papers. This writes, from the final matched
benchmark's self-contained file, every statement whose document is a research
paper, plus the same number of TRIVIA+ statements with the same label mix in every length group. That method
can then run on both halves, and its results sit beside our detectors' on the same statements: every row
keeps the benchmark's own ``item_id``.

    python -m scripts.export_research_paper_subset --dry-run   # build + every check; writes nothing
    python -m scripts.export_research_paper_subset             # refuses to overwrite; --force rewrites

What is selected:

* **MSumBench medical**: only the statements whose document is a research article by its PubMed Central
  article type, 14 of the 25 documents (221 of 424 statements). The 6 case reports, 4 reviews and 1
  discussion piece are left out. Each document's type is read from its PMC XML (the MSumBench audit's cache,
  ``data/msumbench/pmc/``) and must agree with the audit's published lists, pinned below.
* **TRIVIA+ CovidQA**: every statement (136).
* **CAP English**: every answer (124), with the pictures its documents link.
* **TRIVIA+ without CovidQA**: in every (length step, two-class label) cell, as many statements as the
  research-paper part holds, drawn at random (seed 20260731) from the benchmark's general arm, so the two
  halves have the same label mix in every length group. Two labels (supported / unsupported) because CAP
  gives only two. A short cell stops the build: nothing is padded or borrowed from a neighbouring cell.

Every output row is the self-contained file's row unchanged, plus one field, ``subset_group``
(``research_paper`` / ``triviaplus_match``). Every selected text and picture is checked against the
committed text digests (``items/items_bandmatched_four_text_sha256.jsonl``) before anything is written, and
the written package (and its zip) is read back and checked.

The package's ``README.md`` is written for the person running a detector on it, not for this pipeline:
where each part comes from, which fields to give a detector, and every column. It is rendered
here from the rows, never hand-edited; every column it explains and every fact it states about the rows is
checked first (``check_readme_facts``), so a row with an unexplained column stops the build.

The output holds TRIVIA+ text (CovidQA included), CC BY-NC-ND 4.0. It is written under ``data/``, which
is gitignored, and is for private sharing only, like the constructed-benchmark package. The build refuses a location
git does not ignore. This script makes no API call.
"""

from __future__ import annotations

import argparse
import json
import logging
import random
import statistics
import subprocess
import sys
import xml.etree.ElementTree as ET
import zipfile
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any, Final, Iterable, Mapping, Sequence

from src.artifacts import sha256_bytes, sha256_file, sidecar_path, write_sha256, write_text_retry
from src.final_benchmark import FILE_FORMAT, IMAGES_DIRNAME, serialize_rows, verify_texts
from src.paths import FINAL_BENCHMARK_FILE

logger = logging.getLogger(__name__)

REPO_ROOT: Final[Path] = Path(__file__).resolve().parents[1]

SEED: Final[int] = 20260731

#: The self-contained file the selection is drawn from. A different file is a different
#: selection, so the build stops on one; after a deliberate rebuild of the benchmark, re-pin it here.
SOURCE_SHA256: Final[str] = "6d1ff3c4f62f5b018fac274d980889deee26e72e51c31cc21ae0efb1af6007cb"

DEFAULT_PMC_DIR: Final[Path] = REPO_ROOT / "data" / "msumbench" / "pmc"
DEFAULT_OUT_DIR: Final[Path] = REPO_ROOT / "data" / "research_paper_subset"
FILE_NAME: Final[str] = "research_paper_subset.jsonl"
README_NAME: Final[str] = "README.md"
#: Files an earlier build of the package wrote and this one no longer does (the README replaced the data
#: card). Removed on --force, so the folder holds exactly the package.
RETIRED_FILES: Final[tuple[str, ...]] = ("DATA_CARD.md",)

GROUP_PAPER: Final[str] = "research_paper"
GROUP_MATCH: Final[str] = "triviaplus_match"

MSUMBENCH_PART: Final[str] = "msumbench_medical"
COVIDQA_PART: Final[str] = "covidqa"
CAP_PART: Final[str] = "cap_english"
GENERAL_PART: Final[str] = "triviaplus_general"
#: The research-paper parts, in the order the README lists them.
PAPER_PARTS: Final[tuple[str, ...]] = (MSUMBENCH_PART, COVIDQA_PART, CAP_PART)
LABELS: Final[tuple[str, str]] = ("supported", "unsupported")

RESEARCH_ARTICLE: Final[str] = "research-article"
#: Each MSumBench medical document's PubMed Central article type, as the project's MSumBench audit recorded it.
#: Every build re-reads the types from the PMC XML and stops unless they are exactly these.
PMC_ARTICLE_TYPES: Final[dict[str, str]] = {
    **{doc: RESEARCH_ARTICLE for doc in (
        "PMC3150187", "PMC3204212", "PMC3996979", "PMC4005540", "PMC4261957", "PMC4377769", "PMC4386075",
        "PMC4424908", "PMC4534910", "PMC4535111", "PMC4617039", "PMC5111486", "PMC5319539", "PMC5339402")},
    **{doc: "case-report" for doc in (
        "PMC2872831", "PMC3118082", "PMC3342549", "PMC4914389", "PMC5039122", "PMC5256062")},
    **{doc: "review-article" for doc in ("PMC3010740", "PMC3124316", "PMC3675252", "PMC5367521")},
    "PMC4477363": "discussion",
}

#: The source file's rows of each part used here, and how many the selection keeps. A change means a
#: different benchmark, so the build stops rather than writing a package that no longer matches this note.
EXPECTED_PART_ROWS: Final[dict[str, int]] = {MSUMBENCH_PART: 424, COVIDQA_PART: 136, CAP_PART: 124,
                                             GENERAL_PART: 2_009}
EXPECTED_PAPER_ROWS: Final[dict[str, int]] = {MSUMBENCH_PART: 221, COVIDQA_PART: 136, CAP_PART: 124}

#: How the README names each part.
PART_NAMES: Final[dict[str, str]] = {
    MSUMBENCH_PART: "MSumBench medical, research articles",
    COVIDQA_PART: "CovidQA (part of TRIVIA+)",
    CAP_PART: "CAP English",
    GENERAL_PART: "TRIVIA+ without CovidQA",
}


class SubsetError(RuntimeError):
    """The source, the article types, the draw or the written package is not what it must be. Never
    written past."""


# ---------------------------------------------------------------------------------------
# reading the source
# ---------------------------------------------------------------------------------------
def read_source(path: Path, *, expected_sha256: str = SOURCE_SHA256) -> tuple[list[dict[str, Any]], dict[str, str]]:
    """The self-contained file's rows, and each row's raw line by item id (to prove the output verbatim).
    Stops unless the file matches its sidecar and the pinned sha256."""
    if not path.is_file():
        raise SubsetError(f"{path} not found: build it with `python -m src.final_benchmark --build`")
    got = sha256_file(path)
    sidecar = sidecar_path(path)
    if not sidecar.exists() or sidecar.read_text(encoding="utf-8").split()[0] != got:
        raise SubsetError(f"{path} does not match its .sha256 sidecar — stop")
    if got != expected_sha256:
        raise SubsetError(f"{path} has sha256 {got}, not the file this selection was made on ({expected_sha256}). "
                          "A rebuilt benchmark is a new selection: check the counts and re-pin SOURCE_SHA256.")
    rows: list[dict[str, Any]] = []
    raw: dict[str, str] = {}
    with open(path, encoding="utf-8") as handle:
        for line in handle:
            row = json.loads(line)
            if row.get("format") != FILE_FORMAT:
                raise SubsetError(f"{path}: a row of format {row.get('format')!r}, not {FILE_FORMAT}")
            if row["item_id"] in raw:
                raise SubsetError(f"{path}: {row['item_id']} appears twice")
            rows.append(row)
            raw[row["item_id"]] = line
    return rows, raw


def check_source_counts(rows: Sequence[Mapping[str, Any]]) -> None:
    counts = Counter(r["source_part"] for r in rows)
    differ = {p: (counts.get(p, 0), n) for p, n in EXPECTED_PART_ROWS.items() if counts.get(p, 0) != n}
    if differ:
        raise SubsetError(f"the source's part sizes moved (got, expected): {differ} — a different benchmark, stop")


# ---------------------------------------------------------------------------------------
# MSumBench: which documents are research articles
# ---------------------------------------------------------------------------------------
def msumbench_doc(row: Mapping[str, Any]) -> str:
    """The PubMed Central id of an MSumBench row's document (its cluster is the article)."""
    prefix = "msumbench:pubmed:"
    cluster = row["cluster_id"]
    if not cluster.startswith(prefix) or not row["item_id"].startswith(cluster + ":"):
        raise SubsetError(f"{row['item_id']}: not an MSumBench medical row (cluster {cluster!r})")
    doc = cluster[len(prefix):]
    if not doc.startswith("PMC"):
        raise SubsetError(f"{row['item_id']}: no PubMed Central id in {cluster!r}")
    return doc


def pmc_article_types(pmc_dir: Path, docs: Iterable[str]) -> dict[str, str]:
    """Each document's ``article-type``, read from its PMC XML exactly as the MSumBench audit reads it."""
    out: dict[str, str] = {}
    for doc in sorted(set(docs)):
        path = pmc_dir / f"{doc}.xml"
        if not path.is_file():
            raise SubsetError(f"{path} not found: this export needs the MSumBench articles' PubMed Central XML "
                              "in this folder")
        article = ET.parse(path).getroot().find(".//article")
        if article is None:
            raise SubsetError(f"{path}: no <article>")
        out[doc] = article.get("article-type", "unknown")
    return out


def check_article_types(types: Mapping[str, str]) -> None:
    """Stop unless the PMC XML gives exactly the types the audit published."""
    if dict(types) != PMC_ARTICLE_TYPES:
        differ = sorted(set(types) ^ set(PMC_ARTICLE_TYPES)
                        | {d for d in set(types) & set(PMC_ARTICLE_TYPES) if types[d] != PMC_ARTICLE_TYPES[d]})
        raise SubsetError(f"MSumBench article types differ from the audit's for {differ[:5]} — stop")


# ---------------------------------------------------------------------------------------
# the selection
# ---------------------------------------------------------------------------------------
def select_paper_rows(rows: Sequence[Mapping[str, Any]], types: Mapping[str, str]) -> list[dict[str, Any]]:
    """MSumBench rows on research articles, every CovidQA row, every CAP row: in the source's order."""
    out = []
    for row in rows:
        part = row["source_part"]
        if part == MSUMBENCH_PART:
            doc = msumbench_doc(row)
            if doc not in types:
                raise SubsetError(f"{row['item_id']}: no article type for {doc}")
            if types[doc] == RESEARCH_ARTICLE:
                out.append(dict(row))
        elif part in (COVIDQA_PART, CAP_PART):
            out.append(dict(row))
    for row in out:
        if row["arm"] != "scientific":
            raise SubsetError(f"{row['item_id']}: a research-paper row outside the scientific arm")
    return out


def cell_of(row: Mapping[str, Any]) -> tuple[str, str]:
    """The matching cell: the benchmark's length step and the two-class label."""
    if row["gold_2class"] not in LABELS:
        raise SubsetError(f"{row['item_id']}: two-class label {row['gold_2class']!r}")
    return row["length_step"], row["gold_2class"]


def step_order(rows: Iterable[Mapping[str, Any]]) -> dict[str, int]:
    """Each length step's rank, shortest first (by the shortest document in it)."""
    lowest: dict[str, int] = {}
    for row in rows:
        step = row["length_step"]
        lowest[step] = min(lowest.get(step, row["length_chars"]), row["length_chars"])
    return {step: rank for rank, step in enumerate(sorted(lowest, key=lambda s: (lowest[s], s)))}


def match_general(paper: Sequence[Mapping[str, Any]], general: Sequence[Mapping[str, Any]],
                  seed: int = SEED) -> list[dict[str, Any]]:
    """In every (step, label) cell of ``paper``, as many rows of ``general`` drawn at random. Returned in
    ``general``'s order. Stops on a short cell, never pads."""
    for row in general:
        if row["source_part"] != GENERAL_PART or row["arm"] != "general":
            raise SubsetError(f"{row['item_id']}: not a row of the general arm's TRIVIA+ part")
    need = Counter(cell_of(r) for r in paper)
    pool: dict[tuple[str, str], list[Mapping[str, Any]]] = defaultdict(list)
    for row in general:
        pool[cell_of(row)].append(row)
    rank = step_order([*paper, *general])
    rng = random.Random(seed)
    chosen: set[str] = set()
    short = []
    for cell in sorted(need, key=lambda c: (rank[c[0]], LABELS.index(c[1]))):
        candidates = sorted(pool.get(cell, []), key=lambda r: r["item_id"])
        if len(candidates) < need[cell]:
            short.append(f"{cell}: need {need[cell]}, have {len(candidates)}")
            continue
        chosen.update(r["item_id"] for r in rng.sample(candidates, need[cell]))
    if short:
        raise SubsetError(f"the general arm is short in {len(short)} cell(s): {short} — nothing is padded, stop")
    return [dict(r) for r in general if r["item_id"] in chosen]


def build_rows(source: Sequence[Mapping[str, Any]], types: Mapping[str, str],
               seed: int = SEED) -> list[dict[str, Any]]:
    """The package's rows: the research-paper rows, then their TRIVIA+ match, each in the source's order, each
    the source row plus ``subset_group``."""
    check_source_counts(source)
    check_article_types(types)
    paper = select_paper_rows(source, types)
    kept = Counter(r["source_part"] for r in paper)
    if dict(kept) != EXPECTED_PAPER_ROWS:
        raise SubsetError(f"the research-paper part is {dict(kept)}, not {EXPECTED_PAPER_ROWS} — stop")
    match = match_general(paper, [r for r in source if r["source_part"] == GENERAL_PART], seed)
    if Counter(cell_of(r) for r in match) != Counter(cell_of(r) for r in paper):
        raise SubsetError("the TRIVIA+ match does not have the research-paper part's cells")
    rows = [{**r, "subset_group": GROUP_PAPER} for r in paper] + [{**r, "subset_group": GROUP_MATCH} for r in match]
    if len({r["item_id"] for r in rows}) != len(rows):
        raise SubsetError("a statement is selected twice")
    return rows


def check_verbatim(rows: Sequence[Mapping[str, Any]], raw: Mapping[str, str]) -> None:
    """Every row, without ``subset_group``, is its source line byte for byte."""
    for row in rows:
        plain = {k: v for k, v in row.items() if k != "subset_group"}
        if serialize_rows([plain]).decode("utf-8") != raw[row["item_id"]]:
            raise SubsetError(f"{row['item_id']}: the row is not its source line verbatim")


# ---------------------------------------------------------------------------------------
# the README (rendered; never hand-edited)
# ---------------------------------------------------------------------------------------
#: TRIVIA+'s source datasets as ``strata.src`` writes them (the general part; CovidQA's is ``covid``).
TRIVIAPLUS_SOURCES: Final[dict[str, str]] = {"nq": "Natural Questions", "trivia": "TriviaQA",
                                              "msmarco": "MS MARCO", "drop": "DROP"}

#: What the README says each part is: (benchmark, domain, task_type). Checked on every row.
PART_FACTS: Final[dict[str, tuple[str, str, str]]] = {
    MSUMBENCH_PART: ("msumbench", "biomedical", "summary_faithfulness"),
    COVIDQA_PART: ("triviaplus", "biomedical", "rag_qa_faithfulness"),
    CAP_PART: ("cap", "scientific", "qa_faithfulness"),
    GENERAL_PART: ("triviaplus", "general", "rag_qa_faithfulness"),
}

#: The models the README names, per part and strata field. Checked on every row.
NAMED_MODELS: Final[dict[str, tuple[str, frozenset[str]]]] = {
    COVIDQA_PART: ("generator", frozenset({"claude", "gemma", "mixtral_8x7b"})),
    GENERAL_PART: ("generator", frozenset({"claude", "gemma", "mixtral_8x7b"})),
    CAP_PART: ("answering_model", frozenset({"meta-llama/Meta-Llama-3-8B-Instruct", "lmsys/vicuna-7b-v1.5"})),
}

#: The values the README lists for a field, per part (``None`` for a part where it is null). Checked on every row.
LISTED_VALUES: Final[dict[str, dict[str, frozenset[Any]]]] = {
    "dataset_split": {MSUMBENCH_PART: frozenset({None}), COVIDQA_PART: frozenset({"train", "valid", "test"}),
                      GENERAL_PART: frozenset({"train", "valid", "test"}),
                      CAP_PART: frozenset({"train1", "train2", "validation", "test"})},
    "strata.fv_error_type": {MSUMBENCH_PART: frozenset({"no error", "out-of-article error", "entity error",
                                                         "relation error", "sentence error"})},
    "strata.src": {COVIDQA_PART: frozenset({"covid"}), GENERAL_PART: frozenset(TRIVIAPLUS_SOURCES)},
    "strata.src_raw": {COVIDQA_PART: frozenset({"covid"}),
                       GENERAL_PART: frozenset({"nq", "trivia", "msmarco", "ms_marco", "drop"})},
    "strata.len_band": {COVIDQA_PART: frozenset({"medium_1k_5k", "long_gt5k"}),
                        GENERAL_PART: frozenset({"medium_1k_5k", "long_gt5k"})},
    "strata.gold_scheme": {CAP_PART: frozenset({"binary_only"})},
    "strata.length_source": {CAP_PART: frozenset({"markdown"})},
}

#: Every top-level column, in the rows' order, and what it means. ``{msumbench_id}`` / ``{trivia_id}`` /
#: ``{cap_id}`` are filled with real ids from the rows.
COLUMNS: Final[tuple[tuple[str, str], ...]] = (
    ("item_id", "The statement's identifier, the same as in the full benchmark: the source's own ids joined, "
                "e.g. `{msumbench_id}` (article, summarising model, sentence), `{trivia_id}` (TRIVIA+ split, "
                "answer, sentence) or `{cap_id}` (CAP's id of the answer)."),
    ("arm", "The half of the full benchmark the statement is in: `scientific` for every statement of the "
            "research-paper half (CovidQA included), `general` for every statement of the TRIVIA+ half."),
    ("source_part", "The part as a code: `msumbench_medical`, `covidqa`, `cap_english` or `triviaplus_general`."),
    ("source_part_name", "The same, readable: `MSumBench medical`, `TRIVIA+ CovidQA`, `CAP English` or "
                         "`TRIVIA+ without CovidQA`."),
    ("dataset", "The original dataset, with its public identifier."),
    ("dataset_split", "The original dataset's own split: TRIVIA+'s `train`, `valid` or `test`; CAP's `train1`, "
                      "`train2`, `validation` or `test`; `null` for MSumBench, which has none. All splits are "
                      "used together."),
    ("versions", "The versions of the full benchmark the statement is in: `complete` always, plus "
                 "`three_class` when it is also in the three-class version (never for CAP). This package "
                 "matches its halves on two labels only."),
    ("cluster_id", "Statements that are not independent tests share a cluster: one model answer (TRIVIA+, "
                   "CovidQA), one article (MSumBench) or one paper (CAP)."),
    ("parent", "What the statement was taken from (below)."),
    ("query", "The question the statement answers; `null` for MSumBench, which has no questions."),
    ("candidate", "The statement to check."),
    ("evidence", "The document to check it against. For CAP, the paper's main text in markdown, its tables and "
                 "figures linked in place as `![alt](images/<name>.jpg)`."),
    ("evidence_chars", "Characters in `evidence`."),
    ("images", "CAP only, empty elsewhere: the pictures `evidence` links, in reading order, each with `path` "
               "(relative to this folder), `sha256`, `bytes`, `media_type` (`image/jpeg`) and `alt` (the link's "
               "text, often empty or a label such as `Table 1`)."),
    ("length_chars", "The document length the length groups use: `evidence_chars`, except for CAP, where it is "
                     "`markdown_length_chars`."),
    ("length_band", "The length group of `length_chars`, in characters: `<1K`, `1K-2.5K`, `2.5K-5K`, `5K-12K`, "
                    "`12K-20K` or `>=20K`."),
    ("length_step", "A finer group inside `>=20K`: `20K-40K`, `40K-60K`, `60K-80K` or `>=80K`; below 20K it "
                    "equals `length_band`. The halves are matched on this group and the label."),
    ("markdown_length_chars", "CAP only, `null` elsewhere: the markdown's length with picture links removed and "
                              "every run of whitespace counted as one character."),
    ("candidate_chars", "Characters in `candidate`."),
    ("gold_3class", "The label: `supported`, `contradicted` or `not_mentioned`; `null` for CAP, which gives two "
                    "labels only."),
    ("gold_2class", "The label on two classes: `supported` or `unsupported`. Contradicted and not mentioned are "
                    "both unsupported, and so is a CAP answer with a factual mistake. The halves are matched on "
                    "this label."),
    ("gold_binary", "`gold_2class` as a number: 0 supported, 1 unsupported."),
    ("gold_raw", "The label as the source writes it: TRIVIA+'s `supports`, `contradicts` or `not-mentioned`; "
                 "MSumBench's `fv_label` (1 faithful, 0 not) and `fv_error_type`; CAP's "
                 "`has_factual_mistakes` (`y` or `n`)."),
    ("gold_label_source", "The source field the label was read from; for TRIVIA+ and MSumBench the brackets "
                          "give the sentence's position in its answer or summary."),
    ("text_sha256", "sha256 of `evidence`, `query` and `candidate` (`null` where the text is `null`), to check a "
                    "copy. Statements with the same `text_sha256.evidence` have the same document."),
    ("benchmark", "The source benchmark: `msumbench`, `triviaplus` (CovidQA included) or `cap`."),
    ("domain", "`biomedical` (MSumBench, CovidQA), `scientific` (CAP) or `general` (TRIVIA+ without CovidQA)."),
    ("task_type", "The kind of statement: `summary_faithfulness` (a sentence of a summary), "
                  "`rag_qa_faithfulness` (a sentence of an answer written from the document) or "
                  "`qa_faithfulness` (an answer about a paper)."),
    ("sample_weight", "1.0 for every row."),
    ("strata", "The source's grouping fields (below)."),
    ("format", "The full benchmark file's format version; each row is that file's row with `subset_group` "
               "added."),
    ("subset_group", "This package's half: `research_paper` or `triviaplus_match`."),
)

#: The keys of ``parent``: (key, MSumBench, CovidQA and TRIVIA+, CAP).
PARENT_FIELDS: Final[tuple[tuple[str, str, str, str], ...]] = (
    ("kind", "`summary`", "`response`", "`question`"),
    ("id", "the summary: `msumbench:pubmed:<article>:<model>`", "the answer (= `cluster_id`)",
     "the paper (= `cluster_id`)"),
    ("text", "the whole summary, its sentences joined with single spaces", "the model's whole answer",
     "the question (= `query`)"),
    ("sentence_index", "the statement's position in the summary, from 0", "the same, in the answer", "`null`"),
    ("n_sentences", "the summary's number of sentences", "the answer's number of sentences", "`null`"),
    ("answer_index", "–", "–", "CAP's id of the answer"),
    ("paper_id", "–", "–", "the paper's ACL Anthology id"),
    ("paper_title", "–", "–", "the paper's title"),
)

#: The keys of ``strata``: (key, which parts carry it, meaning). A key on a row that is not here stops the build.
STRATA_FIELDS: Final[tuple[tuple[str, str, str], ...]] = (
    ("arm, arm_source, arm_band, arm_step", "all", "The same as `arm`, `source_part`, `length_band` and "
     "`length_step`."),
    ("dup_group_id, dup_copies_removed", "all", "Where the source held exact copies of a statement (same "
     "document, question and statement), one copy was kept: `dup_group_id` names the group (`null` for a "
     "statement without copies) and `dup_copies_removed` counts the copies left out. Copies whose labels "
     "disagreed were all left out."),
    ("doc_id", "MSumBench", "The article's PubMed Central id."),
    ("uid", "MSumBench", "MSumBench's id of the summary."),
    ("summarizer", "MSumBench", "The model that wrote the summary."),
    ("sentence_idx, n_sentences_in_summary", "MSumBench", "The statement's position in the summary (from 0) "
     "and the summary's number of sentences."),
    ("fv_label, fv_error_type", "MSumBench", "MSumBench's label (1 faithful, 0 not) and error type (`no error`, "
     "`out-of-article error`, `entity error`, `relation error` or `sentence error`)."),
    ("generator", "CovidQA, TRIVIA+", "The model that wrote the answer, as the data labels it: `claude`, `gemma` "
     "(Gemma 7B) or `mixtral_8x7b` (Mixtral 8x7B)."),
    ("src, src_raw", "CovidQA, TRIVIA+", "The question-answering dataset the question and document come from: "
     "`covid` (CovidQA), `nq` (Natural Questions), `trivia` (TriviaQA), `msmarco` (MS MARCO) or `drop` (DROP); "
     "`src_raw` as TRIVIA+ writes it, where MS MARCO is both `msmarco` and `ms_marco`."),
    ("split", "CovidQA, TRIVIA+, CAP", "The source's own split, as in `dataset_split`."),
    ("sentence_idx, n_sentences_in_response", "CovidQA, TRIVIA+", "The statement's position in the answer "
     "(from 0) and the answer's number of sentences."),
    ("sentence_label_raw", "CovidQA, TRIVIA+", "The sentence's label as TRIVIA+ writes it."),
    ("is_supplementary", "CovidQA, TRIVIA+", "Always `false`: TRIVIA+'s fourth sentence label, supplementary, is "
     "not used."),
    ("len_band", "CovidQA, TRIVIA+", "A coarser length group of the document: `medium_1k_5k` (1,000 to 4,999 "
     "characters) or `long_gt5k` (5,000 or more); the matching uses `length_step`."),
    ("paper", "CAP", "The paper's ACL Anthology id."),
    ("index", "CAP", "CAP's id of the answer."),
    ("answering_model", "CAP", "The model that wrote the answer."),
    ("prompt_with_abstract", "CAP", "`true` when the model's prompt carried the start of the paper's abstract."),
    ("has_factual_mistakes", "CAP", "CAP's label: `y` (the answer has a factual mistake) or `n`."),
    ("has_fluency_mistakes", "CAP", "CAP's fluency label; always `n` here, because the benchmark leaves out "
     "answers marked as not fluent."),
    ("gold_scheme", "CAP", "`binary_only`: CAP gives two labels only."),
    ("length_source", "CAP", "`markdown`: the length groups use the markdown's length."),
)


def _strata_keys() -> set[str]:
    return {k.strip() for keys, _, _ in STRATA_FIELDS for k in keys.split(",")}


def check_readme_facts(rows: Sequence[Mapping[str, Any]]) -> None:
    """Stop unless every column and strata key is explained, and every fact the README states holds."""
    want = [name for name, _ in COLUMNS]
    if any(list(r) != want for r in rows):
        raise SubsetError("a row's columns are not the README's (in order) — explain the new column first")
    unexplained = {k for r in rows for k in r["strata"]} - _strata_keys()
    if unexplained:
        raise SubsetError(f"strata keys the README does not explain: {sorted(unexplained)}")
    for row in rows:
        part, iid = row["source_part"], row["item_id"]
        if part not in PART_FACTS:
            raise SubsetError(f"{iid}: a part the README does not describe ({part})")
        if (row["benchmark"], row["domain"], row["task_type"]) != PART_FACTS[part]:
            raise SubsetError(f"{iid}: benchmark / domain / task type are not the README's")
        if (row["query"] is None) != (part == MSUMBENCH_PART):
            raise SubsetError(f"{iid}: the README says only MSumBench has no question")
        if row["images"] and part != CAP_PART:
            raise SubsetError(f"{iid}: the README says only CAP has pictures")
        if part in NAMED_MODELS and row["strata"][NAMED_MODELS[part][0]] not in NAMED_MODELS[part][1]:
            raise SubsetError(f"{iid}: a model the README does not name")
        if part == GENERAL_PART and row["strata"]["src"] not in TRIVIAPLUS_SOURCES:
            raise SubsetError(f"{iid}: a TRIVIA+ source the README does not name")
        if part in (COVIDQA_PART, GENERAL_PART) and row["strata"]["is_supplementary"] is not False:
            raise SubsetError(f"{iid}: the README says no supplementary sentence is used")
        if part == CAP_PART and (row["strata"]["has_fluency_mistakes"] != "n"
                                 or row["length_chars"] != row["markdown_length_chars"]):
            raise SubsetError(f"{iid}: the README says CAP answers are fluent and banded by the markdown")
        if part != CAP_PART and row["length_chars"] != row["evidence_chars"]:
            raise SubsetError(f"{iid}: the README says the length groups use evidence_chars here")
        if part == CAP_PART and "three_class" in row["versions"]:
            raise SubsetError(f"{iid}: the README says no CAP answer is in the three-class version")
        if any(img["media_type"] != "image/jpeg" for img in row["images"]):
            raise SubsetError(f"{iid}: the README says every picture is a JPEG")
        for field, per_part in LISTED_VALUES.items():
            if part in per_part:
                value = row["strata"].get(field[len("strata."):]) if field.startswith("strata.") else row[field]
                if value not in per_part[part]:
                    raise SubsetError(f"{iid}: {field} is {value!r}, which the README does not list")
    missing = [PART_NAMES[p] for p in PART_FACTS if not any(r["source_part"] == p for r in rows)]
    if missing:
        raise SubsetError(f"the README describes four parts; the rows hold none of {missing}")


def _documents(rows: Iterable[Mapping[str, Any]]) -> dict[str, int]:
    """Distinct documents (by the sha256 of ``evidence``) and their characters."""
    return {r["text_sha256"]["evidence"]: r["evidence_chars"] for r in rows}


def _fmt(n: int) -> str:
    return f"{n:,}"


def _pct(part: int, whole: int) -> str:
    return f"{100 * part / whole:.1f}%"


def render_readme(rows: Sequence[Mapping[str, Any]], file_sha256: str) -> str:
    check_readme_facts(rows)
    paper = [r for r in rows if r["subset_group"] == GROUP_PAPER]
    match = [r for r in rows if r["subset_group"] == GROUP_MATCH]
    by_part = {p: [r for r in rows if r["source_part"] == p] for p in (*PAPER_PARTS, GENERAL_PART)}
    docs = {p: _documents(sel) for p, sel in by_part.items()}
    docs_paper, docs_match = _documents(paper), _documents(match)
    n_images = len({img["path"] for r in rows for img in r["images"]})
    two_p, two_m = Counter(r["gold_2class"] for r in paper), Counter(r["gold_2class"] for r in match)
    if two_p != two_m:
        raise SubsetError("the two halves' labels differ")
    three_p = Counter(r["gold_3class"] for r in paper if r["gold_3class"] is not None)
    three_m = Counter(r["gold_3class"] for r in match)
    n_three = sum(r["gold_3class"] is not None for r in rows)
    sources = Counter(r["strata"]["src"] for r in by_part[GENERAL_PART])
    sources_text = ", ".join(f"{TRIVIAPLUS_SOURCES[s]} {n}" for s, n in sources.most_common())
    example = {p: sel[0]["item_id"] for p, sel in by_part.items()}

    def part_row(half: str, part: str) -> str:
        sel = by_part[part]
        two, three = Counter(r["gold_2class"] for r in sel), Counter(r["gold_3class"] for r in sel)
        cap = part == CAP_PART
        return (f"| {half} | {PART_NAMES[part]} | {_fmt(len(sel))} | {_fmt(len(docs[part]))} | "
                f"{_fmt(two['supported'])} | {_fmt(two['unsupported'])} | "
                f"{'–' if cap else _fmt(three['contradicted'])} | {'–' if cap else _fmt(three['not_mentioned'])} |")

    parts_table = ["| Half | Part | Statements | Documents | Supported | Unsupported | Contradicted | Not mentioned |",
                   "|---|---|---:|---:|---:|---:|---:|---:|",
                   *(part_row("Research papers", p) for p in PAPER_PARTS),
                   f"| **Research papers** | **all** | **{_fmt(len(paper))}** | **{_fmt(len(docs_paper))}** | "
                   f"**{_fmt(two_p['supported'])}** | **{_fmt(two_p['unsupported'])}** | | |",
                   part_row("TRIVIA+", GENERAL_PART)]

    rank = step_order(rows)
    cells_p, cells_m = Counter(cell_of(r) for r in paper), Counter(cell_of(r) for r in match)
    length_table = ["| Length group (characters) | Research papers: supported | Research papers: unsupported | "
                    "TRIVIA+: supported | TRIVIA+: unsupported |", "|---|---:|---:|---:|---:|"]
    for step in sorted({r["length_step"] for r in rows}, key=lambda s: rank[s]):
        length_table.append(f"| {step} | {cells_p[(step, 'supported')]} | {cells_p[(step, 'unsupported')]} | "
                            f"{cells_m[(step, 'supported')]} | {cells_m[(step, 'unsupported')]} |")
    length_table.append(f"| **all** | **{two_p['supported']}** | **{two_p['unsupported']}** | "
                        f"**{two_m['supported']}** | **{two_m['unsupported']}** |")
    median_p = int(statistics.median(r["length_chars"] for r in paper))
    median_m = int(statistics.median(r["length_chars"] for r in match))

    detector_table = ["| Part | Statement | Question | Document |", "|---|---|---|---|",
                      "| MSumBench | `candidate` | none (`query` is `null`) | `evidence` |",
                      "| CovidQA | `candidate` | `query` | `evidence` |",
                      "| CAP | `candidate` | `query` | `evidence`, with the pictures listed in `images` |",
                      "| TRIVIA+ | `candidate` | `query` | `evidence` |"]
    ids = {"msumbench_id": example[MSUMBENCH_PART], "trivia_id": example[GENERAL_PART], "cap_id": example[CAP_PART]}
    columns_table = ["| Column | Meaning |", "|---|---|",
                     *(f"| `{name}` | {meaning.format(**ids)} |" for name, meaning in COLUMNS)]
    parent_table = ["| Key | MSumBench | CovidQA and TRIVIA+ | CAP |", "|---|---|---|---|",
                    *(f"| `{key}` | {m} | {t} | {c} |" for key, m, t, c in PARENT_FIELDS)]
    strata_table = ["| Keys | In | Meaning |", "|---|---|---|",
                    *(f"| {', '.join(f'`{k.strip()}`' for k in keys.split(','))} | {where} | {meaning} |"
                      for keys, where, meaning in STRATA_FIELDS)]

    out = [
        "# Research-paper subset of our final matched benchmark",
        "",
        f"This package holds {_fmt(len(rows))} statements for testing hallucination detectors, each with the "
        f"document it must be checked against. Half of them ({_fmt(len(paper))}) are the statements of our final "
        "matched benchmark whose documents are research papers, from the three sources described below. The "
        "other half "
        f"({_fmt(len(match))}) are TRIVIA+ statements on general-domain documents, chosen to match the first half "
        "in length and labels. A detector run on both halves shows how it does on research papers against "
        "general text of the same length.",
        "",
        "## Files",
        "",
        "| File | Contents |",
        "|---|---|",
        f"| `{FILE_NAME}` | The {_fmt(len(rows))} statements, one JSON object per line (UTF-8): the research-paper "
        "half first, then the TRIVIA+ half. |",
        f"| `{sidecar_path(Path(FILE_NAME)).name}` | The file's sha256 checksum: `{file_sha256}`. |",
        f"| `{IMAGES_DIRNAME}/` | {n_images} pictures (JPEG): the tables and figures of CAP's papers, which CAP's "
        "documents link. |",
        f"| `{README_NAME}` | This file. |",
        "",
        "## Where each part comes from",
        "",
        f"### The research-paper half: {_fmt(len(paper))} statements on {_fmt(len(docs_paper))} papers",
        "",
        f"**MSumBench, medical: {_fmt(len(by_part[MSUMBENCH_PART]))} statements on {len(docs[MSUMBENCH_PART])} "
        "research articles.** MSumBench (Min et al., ACL 2025) tests whether summaries are faithful to their "
        "document: eight models summarised documents, and crowd workers marked each summary sentence as "
        "faithful or not, with an error type, starting from a label proposed by a debate between language "
        "models. Its medical documents are 25 articles from PubMed Central, taken from the PubMed summarisation "
        "dataset of Cohan et al. (2018). Only its 14 research articles are here, by their PubMed Central "
        "article type; its 6 case reports, 4 reviews and 1 discussion piece are left out.",
        "",
        "- *Statement:* one sentence of a model's summary of the article. There is no question.",
        "- *Document:* the article's body text, as MSumBench ships it and as the summaries were written from it. "
        "It has no title, abstract or reference list; figures and tables are left out, apart from some caption "
        "text and one table in one article; it is lower-cased with special characters removed, and about one "
        "body sentence in five is missing, mostly short ones.",
        "- *Label:* a faithful sentence is supported. An \"out-of-article error\" (the sentence adds what the "
        "article never says) is not mentioned; an \"entity error\", \"relation error\" or \"sentence error\" is "
        "contradicted.",
        "",
        f"**CovidQA: {_fmt(len(by_part[COVIDQA_PART]))} statements on {len(docs[COVIDQA_PART])} papers.** CovidQA "
        "is the scientific part of TRIVIA+ (Chen et al., ACL 2026), which tests whether answers written from a "
        "document stay faithful to it: three models (Gemma 7B, Mixtral 8x7B and a commercial model the data "
        "labels `claude`) answered questions taken from existing question-answering datasets, each with the "
        "question's reference document, and annotators labelled the answers sentence by sentence. In this part "
        "the questions and documents come from the CovidQA dataset: scientific papers on infectious disease, "
        "most of them about coronaviruses. These papers were not screened by article type.",
        "",
        "- *Statement:* one sentence of a model's answer.",
        "- *Question:* the question the model answered.",
        "- *Document:* the paper, as TRIVIA+ ships it.",
        "- *Label:* the annotators' majority vote for the sentence: supports, contradicts or not-mentioned.",
        "",
        f"**CAP, English: {_fmt(len(by_part[CAP_PART]))} answers on {len(docs[CAP_PART])} papers.** CAP (Gamba et "
        "al., LREC 2026) tests hallucination in answers about science: an annotator wrote one question about "
        "each of about 100 award-winning papers from the ACL Anthology, small open models (here Llama 3 8B "
        "Instruct and Vicuna 7B) answered it from the paper's title and first author, sometimes with the start "
        "of its abstract but never with the paper itself, and the annotator marked each answer for factual "
        "mistakes.",
        "",
        "- *Statement:* the model's whole answer, which can run to several sentences.",
        "- *Question:* the question it answers.",
        f"- *Document:* the paper's main text, converted from its PDF to markdown, without the reference list. "
        f"Its tables and figures are pictures in `{IMAGES_DIRNAME}/`, linked in place as "
        "`![alt](images/<name>.jpg)`; their captions are text, but the tables' contents exist only in the "
        "pictures.",
        "- *Label:* two classes only. An answer with a factual mistake is unsupported, an answer without one is "
        "supported; CAP does not say whether a mistake contradicts the paper or adds what it never says.",
        "",
        f"### The TRIVIA+ half: {_fmt(len(match))} statements on {_fmt(len(docs_match))} documents",
        "",
        f"TRIVIA+ statements from every source but CovidQA ({sources_text}), drawn at random (seed {SEED}) from "
        "the general half of our benchmark, so that every length group holds as many supported and as many "
        "unsupported statements as the research-paper half. Their documents are general-domain texts, such as "
        "Wikipedia articles and web pages, not research papers. Statements, questions, documents and labels "
        "are as for CovidQA above.",
        "",
        "The halves are matched on two labels only, supported and unsupported, because CAP gives only two. The "
        "split of unsupported statements into contradicted and not mentioned is not matched: outside CAP the "
        f"research-paper half has {three_p['contradicted']} contradicted and {three_p['not_mentioned']} not "
        f"mentioned, the TRIVIA+ half {three_m['contradicted']} and {three_m['not_mentioned']}.",
        "",
        *parts_table,
        "",
        "Length groups are by document length in characters (`length_chars`); `2.5K-5K` means 2,500 to 4,999. "
        "Both halves hold the same number of statements of each label in every group:",
        "",
        *length_table,
        "",
        f"Median document length over the statements: research papers {_fmt(median_p)} characters, TRIVIA+ "
        f"{_fmt(median_m)}.",
        "",
        "## How to run a detector on it",
        "",
        "Each statement is checked on its own, against its own document. Give the detector these fields of the "
        "row:",
        "",
        *detector_table,
        "",
        "For a CovidQA row, for example: send the statement (`candidate`), the question (`query`) and the paper "
        "(`evidence`), and take the detector's verdict on whether the paper supports the statement. The "
        "question matters: many answer sentences, such as \"10 years\", only make sense with it.",
        "",
        "- **The verdict.** Our plain detectors (one model call per statement) are given exactly these fields "
        "and choose one of three verdicts: *supported* (everything the statement asserts is stated in the "
        "document or follows from it), *contradicted* (the document says something incompatible with it) or "
        "*not mentioned* (it asserts specific content the document neither states nor contradicts). They are "
        "told to judge against the document alone, not against what they know. A detector may also answer just "
        "supported or unsupported.",
        "- **CAP's pictures.** Our detectors receive each picture in place of its link (`images` lists them in "
        "reading order). A detector that reads only text can take `evidence` as it is: it then sees the "
        "captions but not the tables' contents.",
        "- **Context our detectors do not get.** `parent.text` holds the whole summary or answer a statement "
        "comes from. Our detectors do not see it, so leave it out to compare with them.",
        f"- **Shared documents.** Statements often share a document (the {_fmt(len(paper))} research-paper "
        f"statements are on {_fmt(len(docs_paper))} papers). Statements with the same `text_sha256.evidence` "
        "have the same document, so each document needs processing only once.",
        f"- **Grading.** Compare the verdicts with `gold_2class` on all {_fmt(len(rows))} statements, counting "
        f"contradicted and not mentioned as unsupported. Outside CAP ({_fmt(n_three)} statements), `gold_3class` "
        f"also allows a three-class comparison. Each half is {two_p['supported']} supported to "
        f"{two_p['unsupported']} unsupported, so answering \"supported\" every time already scores "
        f"{_pct(two_p['supported'], len(paper))} accuracy; balanced accuracy or macro-F1, which weight the two "
        "labels equally, are fairer summaries. Statements with the same `cluster_id` are not independent "
        "tests: for confidence intervals, resample whole clusters.",
        "",
        "## Columns",
        "",
        "Every row has these columns, in this order.",
        "",
        *columns_table,
        "",
        "### `parent`",
        "",
        *parent_table,
        "",
        "### `strata`",
        "",
        *strata_table,
        "",
        "## Licences",
        "",
        "- **TRIVIA+** (CovidQA included): CC BY-NC-ND 4.0. This package contains TRIVIA+ text, so it is for "
        "private use and private sharing only; no derivative may be shared publicly.",
        "- **MSumBench**: its release states no licence.",
        "- **CAP**: its GitHub release has no licence file; its Hugging Face copy is MPL-2.0. The papers' text is "
        "the papers' own, under the licences the ACL Anthology states for them.",
        "",
    ]
    return "\n".join(out)


# ---------------------------------------------------------------------------------------
# writing and checking the package
# ---------------------------------------------------------------------------------------
def _is_gitignored(path: Path) -> bool | None:
    try:
        done = subprocess.run(["git", "check-ignore", "-q", str(path)], cwd=REPO_ROOT,
                              capture_output=True, timeout=30)
    except (OSError, subprocess.SubprocessError):
        return None
    return {0: True, 1: False}.get(done.returncode)


def _refuse_out_dir(out_dir: Path, source_dir: Path) -> None:
    out, src = out_dir.resolve(), source_dir.resolve()
    if out == src or out in src.parents or out in (REPO_ROOT, REPO_ROOT / "data"):
        raise SubsetError(f"refusing --out-dir {out_dir}: it is the source's folder, an ancestor of it, the "
                          "repository or data/")
    ignored = _is_gitignored(out / FILE_NAME)
    if ignored is False:
        raise SubsetError(f"refusing --out-dir {out_dir}: git does not ignore it, and the package holds TRIVIA+ "
                          "text (CC BY-NC-ND 4.0), which must never be committed")
    if ignored is None:
        logger.warning("could not ask git whether %s is ignored; make sure it is never committed", out_dir)


def package_files(rows: Sequence[Mapping[str, Any]]) -> list[str]:
    """Every file of the package, relative to its folder, in the zip's order."""
    images = sorted({img["path"] for r in rows for img in r["images"]})
    return [FILE_NAME, sidecar_path(Path(FILE_NAME)).name, README_NAME, *images]


def write_package(rows: Sequence[Mapping[str, Any]], *, source_dir: Path, out_dir: Path, force: bool,
                  make_zip: bool) -> dict[str, Any]:
    """Write the file, its sidecar, the pictures and the README (and the zip beside the folder), then read
    everything back. Returns what was written."""
    _refuse_out_dir(out_dir, source_dir)
    target = out_dir / FILE_NAME
    if out_dir.exists() and any(out_dir.iterdir()) and not force:
        raise SubsetError(f"{out_dir} is not empty — refusing to overwrite (pass --force after deciding to)")
    readme = render_readme(rows, sha256_bytes(serialize_rows(rows)))   # every README check before any write
    out_dir.mkdir(parents=True, exist_ok=True)
    payload = serialize_rows(rows)
    target.write_bytes(payload)
    digest = write_sha256(target)
    if digest != sha256_bytes(payload):
        raise SubsetError(f"{target}: the bytes written and their sidecar disagree")
    images_dir = out_dir / IMAGES_DIRNAME
    images_dir.mkdir(exist_ok=True)
    wanted = {img["path"]: img["sha256"] for r in rows for img in r["images"]}
    for rel, sha in sorted(wanted.items()):
        dest = out_dir / rel
        if not dest.exists() or sha256_file(dest) != sha:
            dest.write_bytes((source_dir / rel).read_bytes())
    stray = sorted(p for p in images_dir.iterdir() if f"{IMAGES_DIRNAME}/{p.name}" not in wanted)
    for path in stray:   # only reachable with --force: an earlier build's pictures no row names any more
        path.unlink()
    for name in RETIRED_FILES:   # only reachable with --force: what an earlier build wrote and this one does not
        (out_dir / name).unlink(missing_ok=True)
    write_text_retry(out_dir / README_NAME, readme)
    extra = sorted(p.name for p in out_dir.iterdir() if p.name not in {FILE_NAME, sidecar_path(target).name,
                                                                         README_NAME, IMAGES_DIRNAME})
    if extra:
        logger.warning("%s also holds %s, which is not part of the package (left alone, not zipped)", out_dir, extra)
    verify_package(out_dir, rows)
    written: dict[str, Any] = {"file": target, "sha256": digest, "bytes": len(payload), "images": len(wanted)}
    if make_zip:
        written["zip"] = write_zip(out_dir, rows)
    return written


def verify_package(out_dir: Path, rows: Sequence[Mapping[str, Any]]) -> str:
    """The written file is ``rows`` byte for byte and matches its sidecar; every picture is there and is the
    one the rows name. Returns the file's sha256."""
    target = out_dir / FILE_NAME
    if target.read_bytes() != serialize_rows(rows):
        raise SubsetError(f"{target} is not the rows built — stop")
    digest = sha256_file(target)
    if sidecar_path(target).read_text(encoding="utf-8").split()[0] != digest:
        raise SubsetError(f"{target} does not match its sidecar")
    for row in rows:
        for img in row["images"]:
            path = out_dir / img["path"]
            if not path.is_file() or sha256_file(path) != img["sha256"]:
                raise SubsetError(f"{row['item_id']}: picture {img['path']} is missing or changed")
    return digest


def write_zip(out_dir: Path, rows: Sequence[Mapping[str, Any]]) -> dict[str, Any]:
    """The package folder as one zip beside it (the folder inside), written aside, checked, then moved in."""
    zip_path = out_dir.parent / f"{out_dir.name}.zip"
    partial = zip_path.with_suffix(".zip.partial")
    names = package_files(rows)
    with zipfile.ZipFile(partial, "w", compression=zipfile.ZIP_DEFLATED, compresslevel=6) as archive:
        for rel in names:
            stored = rel.endswith(".jpg")   # pictures are compressed already
            archive.write(out_dir / rel, f"{out_dir.name}/{rel}",
                          compress_type=zipfile.ZIP_STORED if stored else zipfile.ZIP_DEFLATED)
    with zipfile.ZipFile(partial) as archive:
        if archive.testzip() is not None:
            raise SubsetError(f"{partial}: a damaged member")
        if archive.namelist() != [f"{out_dir.name}/{rel}" for rel in names]:
            raise SubsetError(f"{partial}: its members are not the package's files")
        inner = sha256_bytes(archive.read(f"{out_dir.name}/{FILE_NAME}"))
    if inner != sha256_file(out_dir / FILE_NAME):
        raise SubsetError(f"{partial}: the file inside is not the one written")
    partial.replace(zip_path)
    return {"path": zip_path, "bytes": zip_path.stat().st_size, "sha256": sha256_file(zip_path),
            "members": len(names)}


# ---------------------------------------------------------------------------------------
# command line
# ---------------------------------------------------------------------------------------
def summary_lines(rows: Sequence[Mapping[str, Any]]) -> list[str]:
    paper = [r for r in rows if r["subset_group"] == GROUP_PAPER]
    match = [r for r in rows if r["subset_group"] == GROUP_MATCH]
    lines = [f"research-paper statements: {len(paper)} "
             f"({', '.join(f'{PART_NAMES[p]} {n}' for p, n in Counter(r['source_part'] for r in paper).items())}); "
             f"documents {len(_documents(paper))}",
             f"TRIVIA+ match: {len(match)}; documents {len(_documents(match))}"]
    rank = step_order(rows)
    cp, cm = Counter(cell_of(r) for r in paper), Counter(cell_of(r) for r in match)
    for cell in sorted(cp, key=lambda c: (rank[c[0]], LABELS.index(c[1]))):
        lines.append(f"  {cell[0]:8s} {cell[1]:11s} papers {cp[cell]:4d}   TRIVIA+ {cm[cell]:4d}")
    return lines


def _main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0],
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--source", type=Path, default=REPO_ROOT / FINAL_BENCHMARK_FILE,
                        help="the final matched benchmark's self-contained file")
    parser.add_argument("--pmc-dir", type=Path, default=DEFAULT_PMC_DIR, help="the MSumBench audit's PMC XML cache")
    parser.add_argument("--out-dir", type=Path, default=DEFAULT_OUT_DIR, help="the package folder (gitignored)")
    parser.add_argument("--force", action="store_true", help="rewrite a non-empty --out-dir")
    parser.add_argument("--no-zip", action="store_true", help="skip the .zip beside --out-dir")
    parser.add_argument("--dry-run", action="store_true", help="build and check everything; write nothing")
    args = parser.parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(message)s")

    try:
        source, raw = read_source(args.source)
        types = pmc_article_types(args.pmc_dir, (msumbench_doc(r) for r in source
                                                 if r["source_part"] == MSUMBENCH_PART))
        rows = build_rows(source, types)
        check_verbatim(rows, raw)
        check_readme_facts(rows)
        n = verify_texts(rows, image_root=args.source.parent)
        print(f"{n} selected statements match the committed text digests (texts and pictures)")
        for line in summary_lines(rows):
            print(line)
        if args.dry_run:
            print("dry run: nothing written")
            return 0
        written = write_package(rows, source_dir=args.source.parent, out_dir=args.out_dir, force=args.force,
                                make_zip=not args.no_zip)
    except SubsetError as exc:
        print(f"STOP: {exc}", file=sys.stderr)
        return 1
    print(f"wrote {written['file']} ({written['bytes']:,} bytes, sha256 {written['sha256']}) with "
          f"{written['images']} pictures and {README_NAME}")
    if "zip" in written:
        z = written["zip"]
        print(f"zip: {z['path']} ({z['bytes']:,} bytes, {z['members']} files, sha256 {z['sha256']})")
    return 0


if __name__ == "__main__":
    raise SystemExit(_main())
