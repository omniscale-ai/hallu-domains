"""CAP loader — the English part of CAP, Confabulations from ACL Publications.

CAP (Gamba et al., LREC 2026) tests hallucination detection on answers about science. For each
of about 100 award-winning ACL Anthology papers an annotator wrote one question; two small open
models (Llama 3 8B Instruct, Vicuna 7B v1.5) answered it from the paper's title and first author,
sometimes with the start of its abstract, and the same annotator marked every answer for factual
mistakes against the paper. This module reads the English part — 588 answers to 98 questions
about 98 papers — the way the project's audit of CAP read it:

* **answer** — one model output (``output_text``), used whole: it can run to several sentences
  and makes sense only with its question;
* **question** — ``question``, shown with the answer (the record's ``query``);
* **document** — the paper's main text: the audit's ``pdftotext`` extraction of the PDF the ACL
  Anthology serves, cut before the reference list (:func:`split_main_text`), whitespace runs
  collapsed (:func:`flat`). ``evidence_chars`` is its length. Provisional: CAP ships no paper
  text, and the document a detector is given is a different conversion of the papers
  (``src.loaders.cap_markdown``), with other lengths;
* **cluster** — the paper: its 1-9 answers answer one question about one text (the audit's
  design effect is 3.16).

Labels: two classes. ``has_factual_mistakes`` ``n`` -> supported (``gold_binary`` 0), ``y`` -> not
supported (``gold_binary`` 1). Any other value stops the load. A CAP answer never gets a
three-class label: the release cannot tell an answer the paper contradicts from one it never
mentions. ``gold_3class`` is ``None`` on every record, so a record is not a regular item —
``schema.validate_item`` refuses it on purpose, and :func:`validate_answer_record` checks it
instead. The records feed the band-matched arms' CAP projection
(``src.sample_bandmatched_arms_cap``), which writes no item file, and the four-benchmark arms
(``src.sample_bandmatched_arms_four``), which do: there a record gets the binary-only marker
(``strata.gold_scheme``, ``schema.is_binary_only``), which ``validate_item`` accepts, and
``src.hydrate`` attaches the paper's document (benchmark ``cap``: its markdown, not this
extraction).

The audit's removal rules (its Section 4), its main-text cut, its answer-location reader and its
spaced-letter measure live here, moved unchanged from
the audit's script, which now imports them (as was done for
MSumBench): the rule a build applies is the rule the audit reports. This module also holds the
answer-location check (:func:`check_answer_locations`): where each question's recorded section
starts in the extracted text, before or after the reference list.

Containment. The release is pinned to commit ``e03e1bb`` (16 March 2026) by the sha256 of each
of the eight English files read, and the extraction (Poppler ``pdftotext`` 24.04.0, 2 October
2026) by one digest over its 98 text files. Nothing here downloads or converts anything: a missing
or changed text file stops the load. Fetch the release, from the repository root::

    git clone https://github.com/Helsinki-NLP/shroom_cap.git data/cap/repo
    git -C data/cap/repo checkout e03e1bb7f9ce7c6661baeef4d9b92daaaecb3300

The text files are the ones the audit writes into ``data/cap/papers_txt/`` when it first runs.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import logging
import re
import statistics
from collections import Counter, defaultdict
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Final, Sequence

from src.schema import TEXT_FIELDS

logger = logging.getLogger(__name__)

__all__ = [
    "ABSTRACT_PROMPT",
    "AnswerLocation",
    "CapAnswer",
    "CapDataError",
    "DEFAULT_REPO",
    "DEFAULT_TEXT_DIR",
    "ID_PREFIX",
    "LABELS_2CLASS",
    "LOCATION_ORDER",
    "LOCATION_STATUSES",
    "RELEASE_COMMIT",
    "REMOVAL_NAMES",
    "REMOVAL_ORDER",
    "SPACED_LETTERS",
    "answer_record",
    "check_answer_locations",
    "classify",
    "extraction_digest",
    "flat",
    "load_cap_answers",
    "load_cap_english",
    "load_locations",
    "load_release",
    "load_release_records",
    "location_kind",
    "location_sections",
    "place_section",
    "reference_heading_index",
    "section4_removals",
    "split_main_text",
    "validate_answer_record",
]

# --------------------------------------------------------------------------------------
# the release and the extraction this module is pinned to
# --------------------------------------------------------------------------------------
DEFAULT_REPO: Final[Path] = Path("data/cap/repo")
DEFAULT_TEXT_DIR: Final[Path] = Path("data/cap/papers_txt")
#: The commit the audit read (16 March 2026).
RELEASE_COMMIT: Final[str] = "e03e1bb7f9ce7c6661baeef4d9b92daaaecb3300"
RELEASE_DATE: Final[str] = "2026-03-16"
#: sha256 of every English file read, at that commit.
RELEASE_SHA256: Final[dict[str, str]] = {
    "train1/en_train_data.jsonl": "f41916f23ed4a7e5044f41ba0cb63a572a6e480396f8cd0e707ce2681061138b",
    "train1/en_train_label.jsonl": "504f0fc83ead5f729d34b11c109832bdb1f0c862ffad64ffe11d51f7a0b69196",
    "train2/en_train2_data.jsonl": "4412581e1f7a47d2c0933ba186aca3df91d5c9862fc030280fc5d633feb836d6",
    "train2/en_train2_label.jsonl": "b2dd59239a43f8477c43359101e0ddeb559f5ea0443693e6f9db906718bd3ac2",
    "validation/en_valid_data.jsonl": "d5985184bcea54078c37fa1539b192317134f21ff8d9325737ababff1605e732",
    "validation/en_valid_label.jsonl": "48489f465001758e673fa1ed90eb1383ba03485a3ec36afd580d0fab7f3c0903",
    "test/en_test_data.jsonl": "f55c0e484be15852a690ef755e4716e7e2667377a33170da4825ce189374332b",
    "test/en_test_label.jsonl": "1d0cbe9197597836ee3d6e12c7f77b22f0eb576974553b4f5c3ac3178cc1b124",
}
#: sha256 over ``"<paper id>\\x1f<sha256 of its text file>\\n"`` for the 98 papers in id order:
#: the audit's extraction of 2 October 2026. A re-extraction changes it, on purpose.
EXTRACTION_DIGEST: Final[str] = "3663e868a3ed3d2bb5841eeb3e2fdd79e96a0b70bb7926b1a19b469b65591f9d"

#: ``cap:<index>`` — the release's own answer id kept verbatim (``en-train-0``, ``en-train2-515``,
#: ``en-val-0``, ``en-tst-527``): unique (asserted) and stable (read from the row, never a counter).
ID_PREFIX: Final[str] = "cap:"
#: The two labels, in the order every table uses.
LABELS_2CLASS: Final[tuple[str, str]] = ("supported", "not_supported")

# --------------------------------------------------------------------------------------
# moved unchanged from the CAP audit's script
# --------------------------------------------------------------------------------------
ANTHOLOGY = "https://aclanthology.org/"

# The English release, split by split: (folder, data file, label file, index prefix).
SPLITS = {
    "train1": ("train1", "en_train_data.jsonl", "en_train_label.jsonl", "en-train-"),
    "train2": ("train2", "en_train2_data.jsonl", "en_train2_label.jsonl", "en-train2-"),
    "validation": ("validation", "en_valid_data.jsonl", "en_valid_label.jsonl", "en-val-"),
    "test": ("test", "en_test_data.jsonl", "en_test_label.jsonl", "en-tst-"),
}
DATA_FIELDS = ("index", "title", "abstract", "doi", "url", "extracted", "datafile",
               "authors", "question", "model_id", "model_config", "prompt", "output_text",
               "output_tokens", "output_logits")

VICUNA = "lmsys/vicuna-7b-v1.5"
MODEL_NAMES = {"meta-llama/Meta-Llama-3-8B-Instruct": "Llama 3 8B Instruct",
               VICUNA: "Vicuna 7B v1.5"}
ABSTRACT_PROMPT = "Here is the start of the article abstract for your reference:"

# --- reading the papers' PDF text ------------------------------------------------------

# The reference list starts at the first line that is only a references heading.
REFS_HEADING = re.compile(r"^\s*(\d+\.?\s*)?(references|bibliography)\s*$", re.I)
# A word broken into single spaced letters ("i m p r o v e m e n t"), a mark of a
# machine-read (OCR) text layer. Moved from the audit, which imports it.
SPACED_LETTERS = re.compile(r"(?<!\S)(?:[A-Za-z] ){3,}[A-Za-z](?!\S)")

# --- answers with nothing to check --------------------------------------------------------

# Links, "the article is available at" phrases, dates and a bare reference to the paper.
LINK = re.compile(r"<?\(?https?://[^\s<>()]+[>)]*")
LINK_PHRASE = re.compile(
    r"\(?\s*(note:\s*)?(link( to the article)?:|the (article|paper) (is available|can be "
    r"found) at:?)\s*", re.I)
DATE = re.compile(r"\b\d{4}-\d{2}-\d{2}(,?\s*\d{1,2}:\d{2}(:\d{2})?(\s*UTC)?)?")
BARE_REFERENCE = re.compile(r'^\s*\d{4}\.\s*"[^"]+"\s*by\s+[^"]+et al\.?\s*$')
# A sentence that declines to answer: the article cannot be found or accessed, a request
# for more context, an apology, or advice on where to look.
DECLINE = re.compile("|".join([
    r"\b(couldn['’]?t|could not|can['’]?t|cannot|not able to|unable to)\b[^.?!]*?\b"
    r"(find|access|locate|look (it|this) up|answer|check)\b",
    r"\b(article|paper)\b[^.?!]*\bnot (publicly )?available\b",
    r"\bnot available (online|to me)\b",
    r"\bdon['’]?t have (have )?access\b",
    r"\bnot aware of\b",
    r"\bnot sure (if|what|whether)\b",
    r"\b(apologi[sz]e|sorry)\b",
    r"\bhappy to (help|try)\b",
    r"\bpossible that (the article|you)\b",
    r"\b(provide|give) (me )?(with )?(more |the correct |the |some )?(context|information|"
    r"details|title)\b",
    r"\b(please clarify|clarify (your|the) question)\b",
    r"\bsearching for the article\b|\bacademic databases\b|\bcontacting the authors\b",
    r"\bif you have access to the article\b",
    r"\bI can provide (you with )?(the )?information\b",
]), re.I)
FILLER = re.compile(r"\bassuming you have read the article\b", re.I)
QUESTION_WORD = re.compile(
    r"\b(what|how|which|who|whom|whose|why|when|where|is|are|was|were|do|does|did|can|"
    r"could|would|will|should|has|have)\b", re.I)
QUESTION_LIKE = re.compile(r"\binterested in knowing\b", re.I)
# Sentence boundaries in answers whose line breaks were removed: after . ! ? or a closing
# bracket, before a capital; and where a question word is glued to the previous word.
SENTENCE_SPLIT = re.compile(
    r"(?<=[.!?])\s*(?=[A-Z(\[])|(?<=[.!?][\"”’])\s*(?=[A-Z(\[])|(?<=\))\s*(?=[A-Z])|"
    r"(?<=[?])\s*(?=\d)|"
    r"(?<=[a-z])(?=(?:What|How|Which|Who|Why|When|Where|Is|Are|Can|Could|Do|Does)\b)")
LIST_MARKER = re.compile(r"^\W*\d{1,2}[.)]?\s*(?=[A-Za-z])")
BARE_LIST_NUMBER = re.compile(r"\(?\d{1,2}[.)]")  # "2." left alone by the split
DEGENERATE_MIN = 30  # a letterless answer longer than this is a run of numbers, not an answer

REMOVAL_ORDER = ("empty", "declines", "no_statement", "conflicting_repeat", "not_fluent")
REMOVAL_NAMES = {
    "empty": "Empty, punctuation or a run of numbers",
    "declines": "Declines to answer",
    "no_statement": "A question, link, date or reference instead of an answer",
    "conflicting_repeat": "Exact repeats with opposite labels",
    "not_fluent": "Not fluent",
}
UNSCORABLE = REMOVAL_ORDER[:4]  # the groups with nothing to check or contradictory labels


class CapDataError(RuntimeError):
    """The release or the extraction is not what the audit and this loader assert. Never worked around."""


def flat(text: str) -> str:
    """Whitespace runs collapsed to one space: the text a detector would be given."""
    return " ".join(text.split())


def load_rows(path: Path) -> list[dict[str, Any]]:
    with path.open(encoding="utf-8") as fh:
        return [json.loads(line) for line in fh if line.strip()]


def paper_id(row: dict[str, Any]) -> tuple[str, str]:
    """The paper's ACL Anthology ID, and whether `url` or `doi` gave it."""
    url = row["url"] or ""
    m = re.fullmatch(re.escape(ANTHOLOGY) + r"([A-Za-z0-9.\-]+)\.pdf", url)
    if m:
        return m.group(1), "url"
    m = re.fullmatch(r"10\.18653/v1/([A-Za-z0-9.\-]+)", row["doi"] or "")
    if m:
        return m.group(1), "doi"
    raise CapDataError(f"{row['index']}: no ACL Anthology ID in url {url!r} or doi {row['doi']!r}")


def load_release(repo: Path) -> list[dict[str, Any]]:
    """The English answers of all four splits, each with its split and two labels."""
    rows: list[dict[str, Any]] = []
    for split, (folder, data_name, label_name, prefix) in SPLITS.items():
        base = repo / "data" / "release_folder" / folder
        data, labels = load_rows(base / data_name), load_rows(base / label_name)
        if [r["index"] for r in data] != [r["index"] for r in labels]:
            raise CapDataError(f"{split}: the data and label files list different answers")
        for d, lab in zip(data, labels):
            if tuple(d) != DATA_FIELDS:
                raise CapDataError(f"{d['index']}: fields {tuple(d)}")
            if not d["index"].startswith(prefix):
                raise CapDataError(f"{d['index']}: index outside {prefix}")
            fa, fl = lab["has_factual_mistakes"], lab["has_fluency_mistakes"]
            if fa not in ("y", "n") or fl not in ("y", "n"):
                raise CapDataError(f"{d['index']}: labels {fa!r} / {fl!r}")
            rows.append({**d, "split": split, "not_supported": fa == "y",
                         "fluency_mistake": fl == "y"})
    if len({r["index"] for r in rows}) != len(rows):
        raise CapDataError("an answer index occurs twice")
    return rows


def reference_heading_index(lines: Sequence[str]) -> int | None:
    """The index of the line that starts the reference list, or None when there is none.

    The first line, after the first tenth of the lines, that is only a references heading
    (``REFS_HEADING``). :func:`split_main_text` cuts there, and the answer-location check
    (:func:`check_answer_locations`) compares section headings with it.
    """
    return next((i for i, line in enumerate(lines)
                 if i > len(lines) // 10 and REFS_HEADING.match(line)), None)


def split_main_text(text: str) -> tuple[str, bool]:
    """The text before the reference list, and whether a references heading was found.

    The reference list starts at the first line, after the first tenth of the lines, that is
    only a references heading; the main text is everything before it, which keeps any
    appendices placed before the references. Without a heading, the main text is the whole
    text. Moved from the audit's ``read_paper``; its ``main_chars`` is ``len(flat(main))``.
    """
    lines = text.splitlines()
    heading = reference_heading_index(lines)
    main = "\n".join(lines[:heading]) if heading is not None else text
    return main, heading is not None


def sentences(text: str) -> list[str]:
    """The answer's sentences after links, dates and list numbers are taken out."""
    t = LINK.sub(" ", text)
    t = LINK_PHRASE.sub(" ", t)
    t = DATE.sub(" ", t)
    out = []
    for s in SENTENCE_SPLIT.split(t):
        if BARE_LIST_NUMBER.fullmatch(s.strip()):
            continue
        s = LIST_MARKER.sub("", s.strip())
        s = re.sub(r"^\(?\s*note:\s*", "", s, flags=re.I)
        s = s.strip(" \t\n()[]<>,;:-\"'")
        if re.search(r"[A-Za-z0-9]", s):
            out.append(s)
    return out


def classify(text: str) -> str:
    """'answer', or why the answer has nothing to check."""
    if not any(ch.isalpha() for ch in text) and (
            not any(ch.isdigit() for ch in text) or len(text) > DEGENERATE_MIN):
        return "empty"
    if BARE_REFERENCE.match(text):
        return "no_statement"
    kinds = []
    for s in sentences(text):
        if FILLER.search(s):
            continue
        if DECLINE.search(s):
            kinds.append("decline")
        elif (s.endswith("?") and QUESTION_WORD.search(s)) or QUESTION_LIKE.search(s):
            kinds.append("question")
        else:
            return "answer"
    if "decline" in kinds:
        return "declines"
    return "no_statement"


def section4_removals(answers: Sequence[tuple[str, str, bool, bool]]) -> dict[str, list[int]]:
    """The audit's five removal groups (its Section 4), as indices into ``answers``.

    ``answers`` is a sequence of ``(paper, output_text, not_supported, fluency_mistake)``. Each
    answer lands in the first group it belongs to, in ``REMOVAL_ORDER``:

    * ``empty`` / ``declines`` / ``no_statement`` — :func:`classify` finds nothing to check;
    * ``conflicting_repeat`` — the same text more than once on the same paper with different
      labels: whatever a detector answers, one copy marks it wrong;
    * ``not_fluent`` — a fluency mistake (the release folds "minor" into it).

    Moved unchanged from the audit's ``analyse``, which now calls it.
    """
    same: dict[tuple[str, str], list[bool]] = defaultdict(list)
    for paper, text, not_supported, _ in answers:
        same[(paper, text)].append(not_supported)
    conflict = {k for k, labels in same.items() if len(labels) > 1 and len(set(labels)) > 1}
    groups: dict[str, list[int]] = {k: [] for k in REMOVAL_ORDER}
    for i, (paper, text, _, fluency_mistake) in enumerate(answers):
        kind = classify(text)
        if kind != "answer":
            groups[kind].append(i)
        elif (paper, text) in conflict:
            groups["conflicting_repeat"].append(i)
        elif fluency_mistake:
            groups["not_fluent"].append(i)
    return groups


# --------------------------------------------------------------------------------------
# where each question's answer lies: the annotators' record (moved from the audit), and
# whether it lies in the text a detector is given
# --------------------------------------------------------------------------------------
def load_locations(repo: Path, rows: list[dict[str, Any]]) -> dict[str, str]:
    """The section each question's answer lies in, as the annotators recorded it.

    Read from ``data/english/ref_answers/*_updated_input.jsonl`` (``answer-reference``), keyed on
    (title, question); ``rows`` carry ``title``, ``question`` and ``paper``. Moved unchanged from
    the CAP audit, which imports it; a question without a record stops the load.
    """
    loc: dict[tuple[str, str], str] = {}
    for path in sorted((repo / "data" / "english" / "ref_answers").glob("*_updated_input.jsonl")):
        for r in load_rows(path):
            loc[(r["title"], r["question"])] = r["answer-reference"]
    out = {}
    for r in rows:
        key = (r["title"], r["question"])
        if key not in loc:
            raise CapDataError(f"{r['paper']}: no recorded answer location")
        out[r["paper"]] = loc[key]
    return out


def location_kind(ref: str) -> str:
    """The row of the audit's Table 2 a recorded location falls in. Moved unchanged from the audit."""
    body = ref.removeprefix("Section").strip()
    if body.lower() == "abstract":
        return "Abstract"
    if body.lower() == "limitations":
        return "Limitations section"
    if body in ("?", ""):
        return "Not given"
    parts = [p.strip() for p in body.split(",")]
    if not all(re.fullmatch(r"\d+(\.\d+)*", p) for p in parts):
        raise CapDataError(f"unrecognised answer location {ref!r}")
    if len(parts) > 1:
        return "Two sections"
    return "Section 1" if parts[0] == "1" else "Section 2 or later"


LOCATION_ORDER = ("Abstract", "Section 1", "Section 2 or later", "Two sections",
                  "Limitations section", "Not given")

#: What the answer-location check says about one question, in the order tables use.
LOCATION_STATUSES: Final[tuple[str, ...]] = ("main_text", "after_references", "not_placed", "not_given")


def location_sections(ref: str) -> tuple[str, ...]:
    """The sections a recorded location names, as recorded: ``("3.1", "3.2")``, ``("Abstract",)``,
    ``("Limitations",)``, or ``()`` when none is given (``?``). Anything else stops the load."""
    kind = location_kind(ref)
    body = ref.removeprefix("Section").strip()
    if kind == "Not given":
        return ()
    if kind in ("Abstract", "Limitations section"):
        return (body.capitalize(),)
    return tuple(p.strip() for p in body.split(","))


def _heading(section: str) -> re.Pattern[str]:
    """A line that can start ``section`` in a ``pdftotext`` text.

    A numbered section: its number (an optional period after it) on its own, or followed by a word
    that starts with a capital letter — Poppler often puts a section's number on the line before
    its title. ``Abstract`` or ``Limitations``: the word on its own (any case), after an optional
    section number. A whole-number section's form also matches a footnote marker or a page
    number on its own line; see :func:`place_section` for why that cannot move a section past the
    reference list.
    """
    if section in ("Abstract", "Limitations"):
        return re.compile(rf"^\s*(\d+\.?\s*)?{section}\s*[.:]?\s*$", re.I)
    return re.compile(rf"^\s*{re.escape(section)}\.?(\s+[A-Z].*)?\s*$")


def place_section(lines: Sequence[str], section: str) -> tuple[int, ...]:
    """Every line, in reading order, that has ``section``'s heading form (:func:`_heading`).

    The section is placed at the first of them. Reading order is the paper's order: a section's
    heading comes before its text, and lines of the same form that come later are not its heading
    (in this corpus: numbered list items, table cells and footnote numbers after the references,
    read for all 15 questions that have any). A false match before the true heading (a
    footnote marker) can only place a section earlier, so it can never make a section that starts
    before the reference list look as if it started after it.
    """
    pattern = _heading(section)
    return tuple(i for i, line in enumerate(lines) if pattern.match(line))


@dataclass(frozen=True)
class AnswerLocation:
    """Where one question's answer lies, as the annotators recorded it, and where that section
    starts in the paper's extracted text relative to its reference list."""

    paper: str
    recorded: str                      # as recorded: "Section 3.1, 3.2", "Section Abstract", "Section ?"
    kind: str                          # location_kind(recorded): a row of the audit's Table 2
    sections: tuple[str, ...]          # location_sections(recorded)
    hits: tuple[tuple[int, ...], ...]  # per section, every line with its heading form
    reference_line: int | None         # the line the reference list starts at; None: no heading
    n_lines: int

    @property
    def first(self) -> tuple[int | None, ...]:
        """Per section, the line it is placed at (its first heading-form line), or None."""
        return tuple(h[0] if h else None for h in self.hits)

    @property
    def status(self) -> str:
        """One of ``LOCATION_STATUSES``.

        ``not_given`` — no location recorded; ``after_references`` — a section is placed at or after
        the line the reference list starts at; ``not_placed`` — a section has no heading-form line
        (not checked, never guessed); ``main_text`` — every section is placed before the reference
        list (or the text has no references heading, so the main text is the whole text).
        """
        if not self.sections:
            return "not_given"
        cut = self.reference_line
        if cut is not None and any(f is not None and f >= cut for f in self.first):
            return "after_references"
        if any(f is None for f in self.first):
            return "not_placed"
        return "main_text"

    @property
    def later(self) -> int:
        """Heading-form lines AFTER the reference list, over all sections: printed for review,
        never acted on (the first line in reading order places a section)."""
        cut = self.reference_line
        return 0 if cut is None else sum(1 for h in self.hits for i in h if i >= cut)


# --------------------------------------------------------------------------------------
# the census: the audit's counts, asserted (fail loudly on drift, never adjust)
# --------------------------------------------------------------------------------------
EXPECTED_ANSWERS: Final[int] = 588
EXPECTED_PAPERS: Final[int] = 98
#: (supported, not supported) — the audit's Table 2 / Table 3 totals.
EXPECTED_LABELS: Final[tuple[int, int]] = (95, 493)
#: split -> (answers, papers).
EXPECTED_SPLITS: Final[dict[str, tuple[int, int]]] = {
    "train1": (24, 24), "train2": (84, 14), "validation": (240, 30), "test": (240, 30),
}
#: answering model -> answers (the audit's Table 9, rows added up).
EXPECTED_MODELS: Final[dict[str, int]] = {"meta-llama/Meta-Llama-3-8B-Instruct": 305, VICUNA: 283}
#: The audit's Table 10: group -> (answers, supported, not supported, by Vicuna, papers).
EXPECTED_SECTION4: Final[dict[str, tuple[int, int, int, int, int]]] = {
    "empty": (17, 15, 2, 17, 12),
    "declines": (29, 9, 20, 20, 21),
    "no_statement": (44, 1, 43, 43, 31),
    "conflicting_repeat": (2, 1, 1, 0, 1),
    "not_fluent": (98, 8, 90, 82, 54),
}
EXPECTED_REMOVED: Final[tuple[int, int, int, int, int]] = (190, 34, 156, 162, 69)
EXPECTED_LEFT: Final[tuple[int, int, int, int, int]] = (398, 61, 337, 121, 96)
#: The audit's Table 4, main-text columns: step -> (papers, answers).
MAIN_TEXT_STEPS: Final[tuple[tuple[str, int, int | None], ...]] = (
    ("<20K", 0, 20_000), ("20K-40K", 20_000, 40_000), ("40K-60K", 40_000, 60_000),
    ("60K-80K", 60_000, 80_000), ("80K-100K", 80_000, 100_000), (">=100K", 100_000, None),
)
EXPECTED_MAIN_TEXT_STEPS: Final[dict[str, tuple[int, int]]] = {
    "<20K": (5, 26), "20K-40K": (58, 349), "40K-60K": (30, 205), "60K-80K": (3, 3),
    "80K-100K": (1, 4), ">=100K": (1, 1),
}
#: The audit's Table 7, main text: counted per -> (n, min, median, mean to 0.1, max).
EXPECTED_MAIN_TEXT: Final[dict[str, tuple[int, int, float, float, int]]] = {
    "paper": (98, 15_384, 37_596.5, 38_221.0, 159_236),
    "answer": (588, 15_384, 37_682, 36_515.8, 159_236),
}
#: A references heading was found in 97 of the 98 texts (not in J98-1004).
EXPECTED_REFS_FOUND: Final[int] = 97
#: The audit's Table 2 — location kind -> (questions, answers, supported, not supported).
EXPECTED_LOCATIONS: Final[dict[str, tuple[int, int, int, int]]] = {
    "Abstract": (8, 46, 24, 22),
    "Section 1": (14, 99, 27, 72),
    "Section 2 or later": (71, 417, 40, 377),
    "Two sections": (2, 9, 0, 9),
    "Limitations section": (2, 16, 4, 12),
    "Not given": (1, 1, 0, 1),
}


@dataclass(frozen=True)
class CapAnswer:
    """One answer with its question, its paper's main text and both of its labels."""

    index: str                 # the release's own id, e.g. "en-tst-527"
    split: str                 # train1 / train2 / validation / test
    paper: str                 # ACL Anthology ID, e.g. "2024.emnlp-main.983"
    question: str
    answer: str                # `output_text`, exactly as shipped
    model_id: str              # the answering model
    with_abstract: bool        # the prompt carried the start of the abstract
    has_factual_mistakes: str  # "y" / "n", as shipped
    has_fluency_mistakes: str  # "y" / "n", as shipped ("minor" folded into "y" upstream)
    main_text: str             # the paper's main text, whitespace collapsed (in memory only)

    @property
    def item_id(self) -> str:
        return f"{ID_PREFIX}{self.index}"

    @property
    def cluster_id(self) -> str:
        return f"{ID_PREFIX}{self.paper}"

    @property
    def not_supported(self) -> bool:
        return self.has_factual_mistakes == "y"

    @property
    def label(self) -> str:
        return LABELS_2CLASS[1] if self.not_supported else LABELS_2CLASS[0]

    @property
    def main_chars(self) -> int:
        return len(self.main_text)


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with open(path, "rb") as handle:
        for chunk in iter(lambda: handle.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def extraction_digest(text_dir: Path, papers: Sequence[str]) -> str:
    """sha256 over ``"<paper id>\\x1f<sha256 of its text file>\\n"`` for ``papers`` in id order —
    the quantity ``EXTRACTION_DIGEST`` pins."""
    digest = hashlib.sha256()
    for pid in sorted(papers):
        digest.update(f"{pid}\x1f{_sha256(text_dir / f'{pid}.txt')}\n".encode("utf-8"))
    return digest.hexdigest()


def _step(n_chars: int) -> str:
    return next(name for name, lo, hi in MAIN_TEXT_STEPS if n_chars >= lo and (hi is None or n_chars < hi))


def _stop(what: str, got: Any, expected: Any) -> CapDataError:
    return CapDataError(f"CAP {what} changed: expected {expected}, got {got}. STOP and report — "
                        f"do not adjust the expectation.")


def _check_census(answers: Sequence[CapAnswer], refs_found: int) -> None:
    """The audit's counts before and after its removals, asserted."""
    _check_release_census(answers)
    _check_main_text_census(answers, refs_found)


def _check_release_census(answers: Sequence[CapAnswer]) -> None:
    """The counts that rest on the release alone: answers, papers, labels, splits, models, Section 4."""
    if len(answers) != EXPECTED_ANSWERS:
        raise _stop("answers", len(answers), EXPECTED_ANSWERS)
    papers = {a.paper for a in answers}
    if len(papers) != EXPECTED_PAPERS:
        raise _stop("papers", len(papers), EXPECTED_PAPERS)
    labels = (sum(not a.not_supported for a in answers), sum(a.not_supported for a in answers))
    if labels != EXPECTED_LABELS:
        raise _stop("labels (supported, not supported)", labels, EXPECTED_LABELS)
    splits = {s: (sum(a.split == s for a in answers), len({a.paper for a in answers if a.split == s}))
              for s in SPLITS}
    if splits != EXPECTED_SPLITS:
        raise _stop("answers and papers per split", splits, EXPECTED_SPLITS)
    models = dict(Counter(a.model_id for a in answers))
    if models != EXPECTED_MODELS:
        raise _stop("answers per answering model", models, EXPECTED_MODELS)

    groups = section4_removals([(a.paper, a.answer, a.not_supported, a.has_fluency_mistakes == "y")
                                for a in answers])

    def row(idx: Sequence[int]) -> tuple[int, int, int, int, int]:
        rs = [answers[i] for i in idx]
        return (len(rs), sum(not a.not_supported for a in rs), sum(a.not_supported for a in rs),
                sum(a.model_id == VICUNA for a in rs), len({a.paper for a in rs}))

    got = {k: row(v) for k, v in groups.items()}
    if got != EXPECTED_SECTION4:
        raise _stop("Section 4 removal groups (answers, supported, not supported, by Vicuna, papers)",
                    got, EXPECTED_SECTION4)
    removed = sorted(i for v in groups.values() for i in v)
    if len(removed) != len(set(removed)):
        raise CapDataError("an answer falls in two Section 4 removal groups")
    if row(removed) != EXPECTED_REMOVED:
        raise _stop("Section 4 removals in total", row(removed), EXPECTED_REMOVED)
    gone = set(removed)
    left = row([i for i in range(len(answers)) if i not in gone])
    if left != EXPECTED_LEFT:
        raise _stop("answers left after Section 4", left, EXPECTED_LEFT)


def _check_main_text_census(answers: Sequence[CapAnswer], refs_found: int) -> None:
    """The counts that rest on the extraction: main-text lengths and reference headings."""
    by_paper = {a.paper: a.main_chars for a in answers}
    steps = {name: (sum(1 for n in by_paper.values() if _step(n) == name),
                    sum(1 for a in answers if _step(a.main_chars) == name)) for name, _, _ in MAIN_TEXT_STEPS}
    if steps != EXPECTED_MAIN_TEXT_STEPS:
        raise _stop("main-text length steps (papers, answers)", steps, EXPECTED_MAIN_TEXT_STEPS)
    for per, values in (("paper", list(by_paper.values())), ("answer", [a.main_chars for a in answers])):
        got_len = (len(values), min(values), statistics.median(values), round(statistics.fmean(values), 1),
                   max(values))
        if got_len != EXPECTED_MAIN_TEXT[per]:
            raise _stop(f"main-text length per {per} (n, min, median, mean, max)", got_len,
                        EXPECTED_MAIN_TEXT[per])
    if refs_found != EXPECTED_REFS_FOUND:
        raise _stop("texts with a references heading", refs_found, EXPECTED_REFS_FOUND)


def load_cap_answers(repo: Path | str = DEFAULT_REPO,
                     text_dir: Path | str = DEFAULT_TEXT_DIR) -> list[CapAnswer]:
    """All 588 English answers in release order (split, then file), every census check passed.

    Raises:
        CapDataError: if a release file is missing or not the pinned one, a label is not
            ``y``/``n``, a paper has no text in the audit's extraction or the extraction changed,
            or a count differs from the audit's.
    """
    repo, text_dir = Path(repo), Path(text_dir)
    rows, by_paper = _release_rows(repo)

    missing = [pid for pid in sorted(by_paper) if not (text_dir / f"{pid}.txt").is_file()]
    if missing:
        raise CapDataError(
            f"{len(missing)} paper(s) have no text in the audit's extraction ({text_dir}): {missing}. "
            "STOP — a paper without a main-text length cannot be banded; nothing is converted here.")
    main: dict[str, str] = {}
    refs_found = 0
    for pid in sorted(by_paper):
        text, found = split_main_text((text_dir / f"{pid}.txt").read_text(encoding="utf-8"))
        main[pid] = flat(text)
        refs_found += found
    digest = extraction_digest(text_dir, list(by_paper))
    if digest != EXTRACTION_DIGEST:
        raise CapDataError(
            f"the extraction in {text_dir} is not the audit's of 2 October 2026 (digest "
            f"{digest}, expected {EXTRACTION_DIGEST}). The paper lengths would move — stop.")

    answers = [_answer_of(r, main[r["paper"]]) for r in rows]
    _check_census(answers, refs_found)
    logger.info("loaded %d CAP English answers on %d papers from %s", len(answers), len(by_paper), repo)
    return answers


def _release_rows(repo: Path) -> tuple[list[dict[str, Any]], dict[str, list[dict[str, Any]]]]:
    """The pinned release's rows, each given its paper, and the rows by paper (one question per paper asserted)."""
    base = repo / "data" / "release_folder"
    for rel, expected in RELEASE_SHA256.items():
        path = base / rel
        if not path.is_file():
            raise CapDataError(f"{path} not found. Clone the release (see this module's docstring).")
        got = _sha256(path)
        if got != expected:
            raise CapDataError(f"{path} has sha256 {got}, not the release at commit {RELEASE_COMMIT[:7]} "
                               f"({expected}). The release changed — stop.")
    rows = load_release(repo)

    by_paper: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for r in rows:
        r["paper"] = paper_id(r)[0]
        by_paper[r["paper"]].append(r)
    for pid, rs in by_paper.items():   # one question per paper, all of it in one split
        if len({r["question"] for r in rs}) != 1 or len({r["split"] for r in rs}) != 1:
            raise CapDataError(f"{pid}: more than one question or split")
    if len({r["question"] for r in rows}) != len(by_paper):
        raise CapDataError("a question is asked about more than one paper")
    return rows, by_paper


def _answer_of(r: dict[str, Any], main_text: str) -> CapAnswer:
    return CapAnswer(index=r["index"], split=r["split"], paper=r["paper"], question=r["question"],
                     answer=r["output_text"], model_id=r["model_id"],
                     with_abstract=ABSTRACT_PROMPT in r["prompt"],
                     has_factual_mistakes="y" if r["not_supported"] else "n",
                     has_fluency_mistakes="y" if r["fluency_mistake"] else "n",
                     main_text=main_text)


def load_release_records(repo: Path | str = DEFAULT_REPO) -> list[dict[str, Any]]:
    """All 588 answers as records from the pinned release alone, ordered by ``item_id``: the question, the answer,
    both labels and the paper, with no paper text (``evidence`` and ``evidence_chars`` None). Every release check
    and the release's own counts are asserted; the pdftotext extraction is not read. For hydration
    (``src/hydrate.py``), which attaches each paper's markdown (``src.loaders.cap_markdown``) as its document."""
    rows, _ = _release_rows(Path(repo))
    answers = [_answer_of(r, "") for r in rows]
    _check_release_census(answers)
    records = []
    for a in answers:
        record = answer_record(a, with_text=True)
        record["evidence"] = None
        record["evidence_chars"] = None
        records.append(record)
    records.sort(key=lambda r: r["item_id"])
    return records


def check_answer_locations(answers: Sequence[CapAnswer], repo: Path | str = DEFAULT_REPO,
                           text_dir: Path | str = DEFAULT_TEXT_DIR) -> dict[str, AnswerLocation]:
    """Every question's recorded answer location, placed in its paper's extracted text.

    CAP's answers were labelled against the whole paper, while a detector is given the main text,
    the text before the reference list. A question whose answer lies after the reference list is
    therefore one the detector cannot check; the band-matched arms with CAP drop its answers.
    One record per paper (each paper carries one question), keyed on the paper. The audit's
    Table 2 is asserted on the way; the text files are checked against ``EXTRACTION_DIGEST``.

    ``answers`` are :func:`load_cap_answers`'s (all 588), which pins the release and the texts.
    """
    repo, text_dir = Path(repo), Path(text_dir)
    rows = load_release(repo)
    for r in rows:
        r["paper"] = paper_id(r)[0]
    recorded = load_locations(repo, rows)
    papers = sorted({a.paper for a in answers})
    if sorted(recorded) != papers:
        raise CapDataError("the answer locations and the answers name different papers")
    digest = extraction_digest(text_dir, papers)
    if digest != EXTRACTION_DIGEST:
        raise CapDataError(f"the extraction in {text_dir} is not the audit's (digest {digest}) — stop.")

    out: dict[str, AnswerLocation] = {}
    for pid in papers:
        lines = (text_dir / f"{pid}.txt").read_text(encoding="utf-8").splitlines()
        sections = location_sections(recorded[pid])
        out[pid] = AnswerLocation(paper=pid, recorded=recorded[pid], kind=location_kind(recorded[pid]),
                                  sections=sections, hits=tuple(place_section(lines, s) for s in sections),
                                  reference_line=reference_heading_index(lines), n_lines=len(lines))

    by_kind: dict[str, list[CapAnswer]] = defaultdict(list)
    for a in answers:
        by_kind[out[a.paper].kind].append(a)
    got = {kind: (sum(1 for loc in out.values() if loc.kind == kind), len(by_kind[kind]),
                  sum(not a.not_supported for a in by_kind[kind]), sum(a.not_supported for a in by_kind[kind]))
           for kind in LOCATION_ORDER}
    if got != EXPECTED_LOCATIONS:
        raise _stop("answer locations (questions, answers, supported, not supported) per kind", got,
                    EXPECTED_LOCATIONS)
    return out


# --------------------------------------------------------------------------------------
# answers -> records
# --------------------------------------------------------------------------------------
_RECORD_FIELDS: Final[tuple[str, ...]] = (
    "item_id", "benchmark", "domain", "task_type", "cluster_id", "evidence", "query", "candidate",
    "gold_3class", "gold_binary", "gold_label_source", "strata", "evidence_chars", "candidate_chars",
    "sample_weight",
)


def answer_record(answer: CapAnswer, *, with_text: bool = True) -> dict[str, Any]:
    """An answer in the shape of an item record, with ``gold_3class`` None: not a runnable item."""
    record = {
        "item_id": answer.item_id,
        "benchmark": "cap",
        "domain": "scientific",
        "task_type": "qa_faithfulness",
        # The 1-9 answers about one paper answer one question about one text.
        "cluster_id": answer.cluster_id,
        "evidence": answer.main_text if with_text else None,
        "query": answer.question if with_text else None,
        "candidate": answer.answer if with_text else None,
        "gold_3class": None,      # never a three-class label: CAP has two
        "gold_binary": 1 if answer.not_supported else 0,
        "gold_label_source": f"field=has_factual_mistakes value={answer.has_factual_mistakes!r}",
        "strata": {
            "index": answer.index,
            "split": answer.split,
            "paper": answer.paper,
            "answering_model": answer.model_id,
            "prompt_with_abstract": answer.with_abstract,
            "has_factual_mistakes": answer.has_factual_mistakes,
            "has_fluency_mistakes": answer.has_fluency_mistakes,
            "main_text_provisional": True,
        },
        "evidence_chars": answer.main_chars,
        "candidate_chars": len(answer.answer),
        "sample_weight": 1.0,
    }
    validate_answer_record(record)
    return record


def validate_answer_record(record: dict[str, Any]) -> None:
    """The record contract: every item-record field, ``gold_3class`` None, ``gold_binary`` from the label.

    Raises:
        CapDataError: on the first violation.
    """
    if tuple(sorted(record)) != tuple(sorted(_RECORD_FIELDS)):
        raise CapDataError(f"{record.get('item_id')}: fields {sorted(record)}")
    if record["benchmark"] != "cap" or not str(record["item_id"]).startswith(ID_PREFIX):
        raise CapDataError(f"{record['item_id']}: not a CAP record")
    if record["gold_3class"] is not None:
        raise CapDataError(f"{record['item_id']}: a CAP answer carries the three-class label "
                           f"{record['gold_3class']!r}; CAP has two classes only")
    label = record["strata"].get("has_factual_mistakes")
    if label not in ("y", "n") or record["gold_binary"] != (1 if label == "y" else 0):
        raise CapDataError(f"{record['item_id']}: gold_binary {record['gold_binary']!r} does not follow "
                           f"has_factual_mistakes {label!r}")
    for name in TEXT_FIELDS:
        if record[name] is not None and not isinstance(record[name], str):
            raise CapDataError(f"{record['item_id']}: {name} must be str or None")
    for name in ("evidence_chars", "candidate_chars"):
        value = record[name]
        if not isinstance(value, int) or isinstance(value, bool) or value < 0:
            raise CapDataError(f"{record['item_id']}: {name} must be a non-negative int, got {value!r}")
    if record["evidence"] is not None and len(record["evidence"]) != record["evidence_chars"]:
        raise CapDataError(f"{record['item_id']}: evidence_chars is not the main text's length")


def load_cap_english(*, with_text: bool = True, repo: Path | str = DEFAULT_REPO,
                     text_dir: Path | str = DEFAULT_TEXT_DIR) -> list[dict[str, Any]]:
    """All 588 answers as records, ordered by ``item_id``. Nothing is dropped here: the audit's
    removals (:func:`section4_removals`) and the de-duplication are a sampler's decision."""
    records = [answer_record(a, with_text=with_text) for a in load_cap_answers(repo, text_dir)]
    records.sort(key=lambda r: r["item_id"])
    return records


def _main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--repo", default=str(DEFAULT_REPO))
    parser.add_argument("--text-dir", default=str(DEFAULT_TEXT_DIR))
    parser.add_argument("--no-text", action="store_true", help="strip the text from the printed records")
    parser.add_argument("--limit", type=int, default=0, help="how many sample records to print")
    args = parser.parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(name)s: %(message)s")

    answers = load_cap_answers(args.repo, args.text_dir)
    records = [answer_record(a, with_text=not args.no_text) for a in answers]
    print(f"answers : {len(records)} on {len({r['cluster_id'] for r in records})} papers "
          f"(release {RELEASE_COMMIT[:7]}, census asserted)")
    print(f"labels  : {dict(Counter('not supported' if r['gold_binary'] else 'supported' for r in records))}")
    groups = section4_removals([(a.paper, a.answer, a.not_supported, a.has_fluency_mistakes == "y")
                                for a in answers])
    print("removals: " + ", ".join(f"{k} {len(v)}" for k, v in groups.items()))
    located = check_answer_locations(answers, args.repo, args.text_dir)
    print("locations: " + ", ".join(f"{s} {sum(1 for loc in located.values() if loc.status == s)}"
                                    for s in LOCATION_STATUSES) + " (questions)")
    for record in records[: args.limit]:
        shown = dict(record)
        if isinstance(shown["evidence"], str):
            shown["evidence"] = f"[{len(shown['evidence'])} chars of main text]"
        print(json.dumps(shown, indent=2, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(_main())
