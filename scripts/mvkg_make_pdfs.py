"""Every document of the MVKG package as a PDF, each one checked.

The package ``data/research_paper_subset_bigpilot/`` (its README explains every column) holds 284 statements on 171
documents: 51 research papers (CAP 20, MSumBench 8, CovidQA 23) and 120 TRIVIA+ documents. A statement's document is
its ``evidence``; statements with the same ``text_sha256.evidence`` share it. MVKG takes PDFs, so each document
becomes one:

* **CAP**: the paper's cut PDF (reference list removed), ``CAP/<id>.pdf`` or ``CAP/remaining_10/<id>.pdf``, copied
  unchanged; the copy's sha256 must equal its source's. Never ``data/cap/papers/``: those are the uncut originals.
* **MSumBench, CovidQA, TRIVIA+**: a PDF made with fpdf2 from the row's ``evidence`` exactly as the package has it
  (for MSumBench its own lower-cased text, not the PubMed Central article: the statements were written and labelled
  against this text). Only the text: no title, header, footer, page number or file name. The text's own line
  structure is kept and nothing is added to it: every newline ends a line and an empty line stays an empty line.
  (A gap after every newline was tried first and dropped: some CovidQA texts break their lines every ~50
  characters inside a paragraph, and the gaps made each such line look like a paragraph of its own.)

Fonts: Arial, and for the characters it lacks (``font-check`` lists them) the first of Nirmala UI (Devanagari),
Segoe UI Symbol, Yu Gothic (Japanese) and Microsoft YaHei (Chinese) that has the character. A4, 10 pt, 2 cm margins:
the longest unbroken token of the 151 texts (a 102-character URL) fits one line, so no word is split. No text
shaping: with HarfBuzz the glyphs of Arabic, Hebrew and Devanagari are reordered and pdftotext no longer returns the
source's characters; without it the PDF's text layer holds every character in the source's own order. pdftotext
still reverses the few Arabic and Hebrew runs, which it takes for visual order, so those documents fail the strict
round trip; the manifest's ``diagnosis`` says so.

The round trip: Poppler's ``pdftotext -raw`` (content-stream order; its default mode joins a line ending in "-" to
the next one), compared with the source text after collapsing whitespace. Git's ``pdftotext`` is Xpdf's and comes
first on this machine's PATH, so the Poppler build is looked up by its ``-v`` output.

Subcommands, run in this order:

    python -m scripts.mvkg_make_pdfs font-check    # every character against the fonts; writes nothing
    python -m scripts.mvkg_make_pdfs spot-check    # the hardest documents first: PDF, round trip, first/last page PNG
    python -m scripts.mvkg_make_pdfs build         # every document and its check, then the manifest and build info
    python -m scripts.mvkg_make_pdfs verify        # every PDF on disk against the package and the manifest; no write
    python -m scripts.mvkg_make_pdfs verify --rebuild   # ... and each made PDF rendered again, byte for byte

Nothing is ever overwritten: a file that exists is left alone when its bytes equal the new ones, and the run stops
when they differ. The output is deterministic (a fixed creation date; fpdf2's file id hashes the content), so a
rebuild into an empty ``data/mvkg/`` gives the same bytes.

The PDFs carry TRIVIA+ text (CC BY-NC-ND 4.0): everything is written under ``data/`` (gitignored), and the writer
refuses a path git does not ignore. No API call, no upload.
"""

from __future__ import annotations

import argparse
import dataclasses
import datetime as dt
import difflib
import functools
import hashlib
import json
import logging
import os
import subprocess
import sys
import unicodedata
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any, Final, Sequence

from src.artifacts import configure_console, sha256_bytes, sha256_file, verify_sha256

REPO: Final[Path] = Path(__file__).resolve().parents[1]
PACKAGE: Final[Path] = REPO / "data" / "research_paper_subset_bigpilot" / "research_paper_subset.jsonl"
#: the cut CAP papers (reference lists removed), named by ACL Anthology id; data/cap/papers/ holds the uncut ones
CAP_PDF_DIRS: Final[tuple[Path, ...]] = (REPO / "CAP", REPO / "CAP" / "remaining_10")
UNCUT_CAP_DIR: Final[Path] = REPO / "data" / "cap" / "papers"
OUT: Final[Path] = REPO / "data" / "mvkg"
PDF_ROOT: Final[Path] = OUT / "pdfs"
MANIFEST: Final[Path] = OUT / "pdf_manifest.jsonl"
BUILD_INFO: Final[Path] = OUT / "pdf_build_info.json"
SPOT_DIR: Final[Path] = OUT / "spot_check"

SOURCE_OF_PART: Final[dict[str, str]] = {"cap_english": "cap", "msumbench_medical": "msumbench",
                                         "covidqa": "covidqa", "triviaplus_general": "triviaplus"}
SOURCES: Final[tuple[str, ...]] = ("cap", "msumbench", "covidqa", "triviaplus")
GENERATED: Final[tuple[str, ...]] = ("msumbench", "covidqa", "triviaplus")
PDF_DIR: Final[dict[str, Path]] = {"cap": PDF_ROOT / "research_papers" / "cap",
                                   "msumbench": PDF_ROOT / "research_papers" / "msumbench",
                                   "covidqa": PDF_ROOT / "research_papers" / "covidqa",
                                   "triviaplus": PDF_ROOT / "triviaplus"}
#: (statements, documents) per source, as the task states them; a difference is reported, never papered over
EXPECTED: Final[dict[str, tuple[int, int]]] = {"cap": (30, 20), "msumbench": (79, 8), "covidqa": (33, 23),
                                               "triviaplus": (142, 120)}

PAGE_FORMAT: Final[str] = "A4"
FONT_SIZE_PT: Final[float] = 10.0
LINE_HEIGHT_PT: Final[float] = 13.0
MARGIN_PT: Final[float] = 72 * 2 / 2.54  # 2 cm on every side
#: fixed, so the same text gives the same bytes (fpdf2 writes it into the file and hashes it into the file id)
CREATION_DATE: Final[dt.datetime] = dt.datetime(2026, 10, 29, tzinfo=dt.timezone.utc)
PDFTOTEXT_ARGS: Final[tuple[str, ...]] = ("-enc", "UTF-8", "-raw")
PNG_DPI: Final[int] = 110
LINE_BREAK: Final[str] = "\n"  # the one character not drawn: it ends a line

logger = logging.getLogger("mvkg_make_pdfs")


class MakePdfError(RuntimeError):
    """A check failed: nothing more is written."""


@dataclasses.dataclass(frozen=True)
class FontSpec:
    family: str   # the key fpdf2 knows the font by
    file: str     # in the Windows fonts folder
    index: int = 0  # the font inside a .ttc collection


PRIMARY_FONT: Final[FontSpec] = FontSpec("arial", "arial.ttf")
#: in order: a character Arial lacks comes from the first of these that has it
FALLBACK_FONTS: Final[tuple[FontSpec, ...]] = (FontSpec("nirmalaui", "Nirmala.ttc"),
                                               FontSpec("segoeuisymbol", "seguisym.ttf"),
                                               FontSpec("yugothic", "YuGothR.ttc"),
                                               FontSpec("yahei", "msyh.ttc"))


@dataclasses.dataclass
class Doc:
    source: str                 # cap | msumbench | covidqa | triviaplus
    half: str                   # the package's subset_group: research_paper | triviaplus_match
    evidence_sha256: str
    text: str
    stem: str                   # file name without .pdf
    src: str | None             # TRIVIA+'s own source code (covid, nq, trivia, msmarco); None for CAP and MSumBench
    length_chars: int
    item_ids: list[str] = dataclasses.field(default_factory=list)
    cap_pdf: Path | None = None  # CAP: the cut PDF it is copied from

    @property
    def pdf_path(self) -> Path:
        return PDF_DIR[self.source] / f"{self.stem}.pdf"

    @property
    def non_ascii(self) -> int:
        return sum(ord(ch) > 127 for ch in self.text)

    @property
    def non_ascii_distinct(self) -> int:
        return len({ch for ch in self.text if ord(ch) > 127})


def rel(path: Path) -> str:
    return path.resolve().relative_to(REPO).as_posix()


# ── the package ──────────────────────────────────────────────────────────────────────────────────────────────────

def load_documents() -> tuple[list[Doc], list[str]]:
    """Every document of the package, once, plus the problems found (each one leaves its document out)."""
    if not verify_sha256(PACKAGE):
        raise MakePdfError(f"{rel(PACKAGE)} does not match its .sha256: not the package these PDFs are made from")
    rows = [json.loads(line) for line in PACKAGE.read_text(encoding="utf-8").splitlines() if line.strip()]
    docs: dict[str, Doc] = {}
    problems: list[str] = []
    for row in rows:
        source = SOURCE_OF_PART[row["source_part"]]
        text: str = row["evidence"]
        sha = row["text_sha256"]["evidence"]
        if hashlib.sha256(text.encode("utf-8")).hexdigest() != sha:
            raise MakePdfError(f"{row['item_id']}: its evidence does not hash to its text_sha256.evidence")
        strata = row["strata"]
        if source == "cap":
            if strata["paper"] != row["parent"]["paper_id"]:
                raise MakePdfError(f"{row['item_id']}: strata.paper and parent.paper_id disagree")
            stem = strata["paper"]
        elif source == "msumbench":
            stem = strata["doc_id"]
        else:
            stem = f"{strata['src']}_{sha[:12]}"
        doc = docs.get(sha)
        if doc is None:
            doc = docs[sha] = Doc(source=source, half=row["subset_group"], evidence_sha256=sha, text=text, stem=stem,
                                  src=strata.get("src"), length_chars=row["length_chars"])
        elif (doc.source, doc.half, doc.stem, doc.length_chars) != (source, row["subset_group"], stem,
                                                                   row["length_chars"]):
            raise MakePdfError(f"{row['item_id']}: shares a document with {doc.item_ids[0]} but not its source, "
                               "half, name or length")
        doc.item_ids.append(row["item_id"])
    stems: dict[tuple[str, str], str] = {}
    for doc in docs.values():
        key = (doc.source, doc.stem)
        if key in stems:
            raise MakePdfError(f"two documents would both be {doc.source}/{doc.stem}.pdf")
        stems[key] = doc.evidence_sha256
        doc.item_ids.sort()
    for doc in [d for d in docs.values() if d.source == "cap"]:
        found = [d / f"{doc.stem}.pdf" for d in CAP_PDF_DIRS if (d / f"{doc.stem}.pdf").is_file()]
        if len(found) != 1:
            problems.append(f"cap/{doc.stem}: {'no cut PDF' if not found else 'a cut PDF in two folders'} "
                            f"({', '.join(rel(d) for d in CAP_PDF_DIRS)}); left out, with its "
                            f"{len(doc.item_ids)} statement(s)")
            del docs[doc.evidence_sha256]
            continue
        doc.cap_pdf = found[0]
    by_source = defaultdict(lambda: [0, 0])
    for doc in docs.values():
        by_source[doc.source][0] += len(doc.item_ids)
        by_source[doc.source][1] += 1
    for source, (n_statements, n_docs) in EXPECTED.items():
        got = tuple(by_source[source])
        if got != (n_statements, n_docs):
            problems.append(f"{source}: {got[0]} statements on {got[1]} documents, expected "
                            f"{n_statements} on {n_docs}")
    ordered = sorted(docs.values(), key=lambda d: (SOURCES.index(d.source), d.stem))
    return ordered, problems


# ── fonts ────────────────────────────────────────────────────────────────────────────────────────────────────────

def fonts_dir() -> Path:
    return Path(os.environ.get("WINDIR", r"C:\Windows")) / "Fonts"


@dataclasses.dataclass(frozen=True)
class FontInfo:
    path: Path
    name: str
    sha256: str
    cmap: frozenset[int]


@functools.cache
def font_info(spec: FontSpec) -> FontInfo:
    from fontTools.ttLib import TTCollection, TTFont

    path = fonts_dir() / spec.file
    if not path.is_file():
        raise MakePdfError(f"font {path} is missing")
    font = TTCollection(path).fonts[spec.index] if path.suffix.lower() == ".ttc" else TTFont(path, lazy=True)
    return FontInfo(path=path, name=font["name"].getDebugName(4), sha256=sha256_file(path),
                    cmap=frozenset(font.getBestCmap()))


def font_for(ch: str) -> FontSpec | None:
    """The font a character is drawn with: Arial, else the first fallback that has it."""
    for spec in (PRIMARY_FONT, *FALLBACK_FONTS):
        if ord(ch) in font_info(spec).cmap:
            return spec
    return None


def fallbacks_needed(text: str) -> list[FontSpec]:
    """The fallback fonts this text draws from, in chain order. Leaving the others out changes nothing: each
    character still comes from the first font of the whole chain that has it."""
    used = {font_for(ch) for ch in set(text) - {LINE_BREAK}}
    if None in used:
        raise MakePdfError("a character no font has: run font-check")
    return [spec for spec in FALLBACK_FONTS if spec in used]


def font_check(docs: Sequence[Doc]) -> bool:
    texts = [d for d in docs if d.source in GENERATED]
    where: dict[str, set[str]] = defaultdict(set)
    for doc in texts:
        for ch in set(doc.text) - {LINE_BREAK}:
            where[ch].add(f"{doc.source}/{doc.stem}")
    primary = font_info(PRIMARY_FONT)
    print(f"FONT CHECK over the {len(texts)} texts made into PDFs: {len(where)} distinct characters "
          "(the line break is not counted: it is not drawn, it ends a line)")
    print(f"  {primary.name}  {primary.path}  sha256 {primary.sha256[:16]}…")
    lacking = sorted((ch for ch in where if ord(ch) not in primary.cmap), key=ord)
    print(f"  has {len(where) - len(lacking)}, lacks {len(lacking)}")
    if not lacking:
        return True
    print("  fallback chain, in order:")
    for spec in FALLBACK_FONTS:
        info = font_info(spec)
        print(f"    {info.name:20s} {info.path}  sha256 {info.sha256[:16]}…")
    taken: dict[str | None, list[str]] = defaultdict(list)
    print(f"\n  The {len(lacking)} characters Arial lacks, the font each is drawn with, and the documents they "
          "appear in:")
    for ch in lacking:
        spec = font_for(ch)
        taken[spec.family if spec else None].append(ch)
        font = font_info(spec).name if spec else "⛔ NO FONT"
        print(f"    U+{ord(ch):04X} {ch}  {unicodedata.name(ch, '?'):45s} {font:18s} {', '.join(sorted(where[ch]))}")
    by_doc: dict[str, list[str]] = defaultdict(list)
    for ch in lacking:
        for doc in where[ch]:
            by_doc[doc].append(ch)
    print(f"\n  By document ({len(by_doc)} documents hold a character Arial lacks):")
    for doc, chars in sorted(by_doc.items(), key=lambda kv: (-len(kv[1]), kv[0])):
        print(f"    {doc:34s} {len(chars):3d}  {''.join(chars)[:70]}")
    print("\n  Taken by each fallback: " + ", ".join(
        f"{font_info(spec).name} {len(taken[spec.family])}" for spec in FALLBACK_FONTS))
    if taken[None]:
        print(f"  ⛔ {len(taken[None])} character(s) no font has: {''.join(taken[None])}")
        return False
    print("  ✓ every character has a glyph")
    return True


# ── making and checking one PDF ──────────────────────────────────────────────────────────────────────────────────

def render(text: str) -> tuple[bytes, list[str]]:
    """The PDF of ``text`` and the names of the fonts it uses. Stops on any glyph fpdf2 could not find."""
    from fpdf import FPDF

    pdf = FPDF(orientation="P", unit="pt", format=PAGE_FORMAT)
    pdf.set_creation_date(CREATION_DATE)
    pdf.set_margins(MARGIN_PT, MARGIN_PT, MARGIN_PT)
    pdf.set_auto_page_break(auto=True, margin=MARGIN_PT)
    pdf.c_margin = 0  # the text block runs exactly from margin to margin
    fallbacks = fallbacks_needed(text)
    for spec in (PRIMARY_FONT, *fallbacks):
        info = font_info(spec)
        pdf.add_font(spec.family, "", str(info.path), collection_font_number=spec.index)
    if fallbacks:
        pdf.set_fallback_fonts([spec.family for spec in fallbacks], exact_match=True)
    pdf.add_page()
    pdf.set_font(PRIMARY_FONT.family, size=FONT_SIZE_PT)
    # one cell for the whole text: a newline ends a line, an empty line stays empty, long lines wrap at spaces only
    pdf.multi_cell(w=0, h=LINE_HEIGHT_PT, text=text, align="L", new_x="LMARGIN", new_y="NEXT")
    data = bytes(pdf.output())
    missing = {chr(cp) for font in pdf.fonts.values() for cp in getattr(font, "missing_glyphs", [])}
    if missing:
        raise MakePdfError(f"fpdf2 found no glyph for {''.join(sorted(missing))!r}")
    return data, [font_info(spec).name for spec in (PRIMARY_FONT, *fallbacks)]


@functools.cache
def poppler(tool: str) -> tuple[Path, str]:
    """The Poppler build of ``tool`` on the PATH (and its version line). Xpdf's tools are passed over."""
    others: list[str] = []
    for folder in os.environ.get("PATH", "").split(os.pathsep):
        for candidate in (Path(folder) / f"{tool}.exe", Path(folder) / tool):
            if not candidate.is_file():
                continue
            proc = subprocess.run([str(candidate), "-v"], capture_output=True, text=True, errors="replace")
            banner = (proc.stdout + proc.stderr).strip()
            if "poppler" in banner.lower():
                return candidate, banner.splitlines()[0]
            others.append(str(candidate))
    raise MakePdfError(f"no Poppler {tool} on the PATH (found only {others or 'none'})")


def pdf_pages(path: Path) -> int:
    proc = subprocess.run([str(poppler("pdfinfo")[0]), str(path)], capture_output=True, text=True, errors="replace")
    for line in proc.stdout.splitlines():
        if line.startswith("Pages:"):
            return int(line.split()[1])
    raise MakePdfError(f"pdfinfo gave no page count for {rel(path)}: {proc.stderr.strip()}")


def extract_text(path: Path) -> str:
    proc = subprocess.run([str(poppler("pdftotext")[0]), *PDFTOTEXT_ARGS, str(path), "-"], capture_output=True)
    if proc.returncode != 0:
        raise MakePdfError(f"pdftotext failed on {rel(path)}: {proc.stderr.decode('utf-8', 'replace').strip()}")
    return proc.stdout.decode("utf-8")


def collapse(text: str) -> str:
    return " ".join(text.split())


BIDI_CONTROLS: Final[frozenset[str]] = frozenset("\u200e\u200f\u202a\u202b\u202c\u202d\u202e\u2066\u2067\u2068\u2069")


def is_rtl(ch: str) -> bool:
    return unicodedata.bidirectional(ch) in ("R", "AL")


def rtl_related(diff: dict[str, Any]) -> bool:
    """A differing stretch that holds Arabic or Hebrew on either side, or nothing but pdftotext's bidi marks."""
    source = diff["source"]
    extracted = "".join(ch for ch in diff["extracted"] if ch not in BIDI_CONTROLS)
    return any(is_rtl(ch) for ch in source + extracted) or not (source.strip() or extracted.strip())


def compare(source: str, extracted: str) -> dict[str, Any]:
    """The round trip: equal once whitespace is collapsed? If not, every differing stretch and why."""
    a, b = source.split(), extracted.split()
    if a == b:
        return {"passed": True, "diffs": [], "diagnosis": None}
    diffs = []
    for tag, i1, i2, j1, j2 in difflib.SequenceMatcher(None, a, b, autojunk=False).get_opcodes():
        if tag != "equal":
            diffs.append({"at_token": i1, "source": " ".join(a[i1:i2]), "extracted": " ".join(b[j1:j2]),
                          "before": " ".join(a[max(0, i1 - 5):i1]), "after": " ".join(a[i2:i2 + 5])})
    src_chars = Counter(ch for d in diffs for ch in d["source"] if not ch.isspace())
    out_chars = Counter(ch for d in diffs for ch in d["extracted"] if not ch.isspace() and ch not in BIDI_CONTROLS)
    added_controls = sum(ch in BIDI_CONTROLS for d in diffs for ch in d["extracted"])
    if "".join(a) == "".join(b):
        diagnosis = "whitespace only: the same characters in the same order, split into words differently"
    elif src_chars == out_chars and all(rtl_related(d) for d in diffs):
        rtl = sum(is_rtl(ch) for ch in src_chars.elements())
        diagnosis = (f"right-to-left text reordered by pdftotext: {len(diffs)} stretch(es), each holding Arabic or "
                     f"Hebrew ({rtl} such characters in all), the same characters in another order, none lost or "
                     f"added; pdftotext reverses runs it takes for visual order (the PDF holds them in the "
                     f"source's order) and added {added_controls} bidi control mark(s)")
    elif src_chars == out_chars:
        diagnosis = "the same characters in another order (none lost or added)"
    else:
        lost = src_chars - out_chars
        added = out_chars - src_chars
        diagnosis = (f"characters differ: lost {''.join(sorted(lost.elements()))[:80]!r}, "
                     f"added {''.join(sorted(added.elements()))[:80]!r}")
    return {"passed": False, "diffs": diffs, "diagnosis": diagnosis}


def gitignored(path: Path) -> bool:
    proc = subprocess.run(["git", "check-ignore", "-q", str(path)], cwd=REPO, capture_output=True)
    if proc.returncode not in (0, 1):
        raise MakePdfError(f"git check-ignore failed: {proc.stderr.decode('utf-8', 'replace').strip()}")
    return proc.returncode == 0


def require_ignored() -> None:
    for path in (PDF_ROOT / "probe.pdf", MANIFEST, BUILD_INFO, SPOT_DIR / "probe.png"):
        if not gitignored(path):
            raise MakePdfError(f"git does not ignore {rel(path)}: the PDFs hold TRIVIA+ text (CC BY-NC-ND), so "
                               "nothing is written there")


def write_once(path: Path, data: bytes) -> str:
    """Write ``data`` to a new file. An existing file is kept when it holds the same bytes; otherwise stop."""
    if path.exists():
        if path.read_bytes() == data:
            return "unchanged"
        raise MakePdfError(f"{rel(path)} exists and differs from what this build makes: not overwritten (move it "
                           "away to rebuild)")
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + ".tmp")
    tmp.write_bytes(data)
    os.replace(tmp, path)
    return "written"


def make_generated(doc: Doc) -> dict[str, Any]:
    """Render, write (once) and check one text document. The manifest row."""
    data, fonts = render(doc.text)
    status = write_once(doc.pdf_path, data)
    extracted = extract_text(doc.pdf_path)
    result = compare(doc.text, extracted)
    row = manifest_row(doc, pdf_sha256=sha256_bytes(data), pages=pdf_pages(doc.pdf_path),
                       made_by="fpdf2 from the package's evidence text", fonts=fonts, extracted=extracted)
    row.update(roundtrip_passed=result["passed"], check_passed=result["passed"], diagnosis=result["diagnosis"],
               diffs=result["diffs"])
    row["_status"] = status
    return row


def copy_cap(doc: Doc) -> dict[str, Any]:
    """Copy one cut CAP paper unchanged and confirm the copy's sha256. The manifest row."""
    assert doc.cap_pdf is not None
    if UNCUT_CAP_DIR.resolve() in doc.cap_pdf.resolve().parents:
        raise MakePdfError(f"{rel(doc.cap_pdf)} is an UNCUT paper")
    data = doc.cap_pdf.read_bytes()
    status = write_once(doc.pdf_path, data)
    source_sha, copy_sha = sha256_file(doc.cap_pdf), sha256_file(doc.pdf_path)
    row = manifest_row(doc, pdf_sha256=copy_sha, pages=pdf_pages(doc.pdf_path),
                       made_by=f"copied unchanged from {rel(doc.cap_pdf)}", fonts=None,
                       extracted=extract_text(doc.pdf_path))
    row.update(source_pdf_sha256=source_sha, copy_sha256_matches=source_sha == copy_sha, roundtrip_passed=None,
               check_passed=source_sha == copy_sha, diagnosis=None if source_sha == copy_sha else
               "the copy's sha256 differs from its source's", diffs=[])
    row["_status"] = status
    return row


def manifest_row(doc: Doc, *, pdf_sha256: str, pages: int, made_by: str, fonts: list[str] | None,
                 extracted: str) -> dict[str, Any]:
    return {"source": doc.source, "half": doc.half, "src": doc.src, "doc": doc.stem, "pdf_path": rel(doc.pdf_path),
            "evidence_sha256": doc.evidence_sha256, "pdf_sha256": pdf_sha256, "evidence_chars": len(doc.text),
            "length_chars": doc.length_chars, "pages": pages, "item_ids": doc.item_ids, "made_by": made_by,
            "source_pdf_sha256": None, "fonts": fonts, "extracted_chars": len(extracted),
            "copy_sha256_matches": None}


# ── the spot check ───────────────────────────────────────────────────────────────────────────────────────────────

def spot_check_documents(docs: Sequence[Doc]) -> list[tuple[Doc, str]]:
    """Per made source, the document with the most non-ASCII characters (ties: the longest), and, when another,
    the one with the most distinct non-ASCII characters: a count alone can pick a list full of dashes."""
    picks: list[tuple[Doc, str]] = []
    for source in GENERATED:
        candidates = sorted((d for d in docs if d.source == source), key=lambda d: d.evidence_sha256)
        top = max(candidates, key=lambda d: (d.non_ascii, len(d.text)))
        tied = sum(d.non_ascii == top.non_ascii for d in candidates) - 1
        why = f"most non-ASCII characters ({top.non_ascii}, {top.non_ascii_distinct} distinct)"
        if tied:
            why += f"; tied with {tied} other(s), the longest taken"
        picks.append((top, why))
        varied = max(candidates, key=lambda d: (d.non_ascii_distinct, d.non_ascii, len(d.text)))
        if varied is not top:
            picks.append((varied, f"most distinct non-ASCII characters ({varied.non_ascii_distinct}, "
                                  f"{varied.non_ascii} in all)"))
    return picks


def render_png(pdf: Path, page: int, out: Path) -> Path:
    out.parent.mkdir(parents=True, exist_ok=True)
    prefix = out.with_suffix("")
    proc = subprocess.run([str(poppler("pdftoppm")[0]), "-png", "-r", str(PNG_DPI), "-f", str(page), "-l", str(page),
                           "-singlefile", str(pdf), str(prefix)], capture_output=True, text=True, errors="replace")
    if proc.returncode != 0:
        raise MakePdfError(f"pdftoppm failed on {rel(pdf)} page {page}: {proc.stderr.strip()}")
    return out


def spot_check(docs: Sequence[Doc]) -> bool:
    require_ignored()
    ok = True
    for doc, why in spot_check_documents(docs):
        print(f"\n━━ {doc.source}/{doc.stem}  ({why})")
        print(f"   {len(doc.text):,} characters, {len(doc.item_ids)} statement(s), {doc.text.count(LINE_BREAK)} "
              "line breaks")
        first, _ = render(doc.text)
        again, _ = render(doc.text)
        print(f"   rendered twice: {'identical bytes' if first == again else '⛔ DIFFERENT BYTES'}")
        ok &= first == again
        row = make_generated(doc)
        print(f"   {row['_status']}: {row['pdf_path']}  {row['pages']} page(s)  fonts {', '.join(row['fonts'])}")
        extracted = extract_text(doc.pdf_path)
        src_c, out_c = collapse(doc.text), collapse(extracted)
        if row["roundtrip_passed"]:
            print(f"   round trip: ✓ identical after collapsing whitespace ({len(src_c):,} characters)")
        else:
            ok = False
            print(f"   round trip: ⛔ {len(row['diffs'])} difference(s) — {row['diagnosis']}")
            for d in row["diffs"]:
                print(f"     at word {d['at_token']}: …{d['before']} [{d['source']}] {d['after']}…\n"
                      f"       pdftotext: [{d['extracted']}]")
        print(f"   first 200, source   : {src_c[:200]!r}")
        print(f"   first 200, extracted: {out_c[:200]!r}")
        print(f"   last 200,  source   : {src_c[-200:]!r}")
        print(f"   last 200,  extracted: {out_c[-200:]!r}")
        pngs = [render_png(doc.pdf_path, 1, SPOT_DIR / f"{doc.source}_{doc.stem}_page1.png")]
        if row["pages"] > 1:
            pngs.append(render_png(doc.pdf_path, row["pages"],
                                   SPOT_DIR / f"{doc.source}_{doc.stem}_page{row['pages']}.png"))
        print("   pages to look at: " + ", ".join(rel(p) for p in pngs))
    print(f"\nSPOT CHECK: {'✓ every round trip passed' if ok else '⛔ FAILED: do not build the rest'}")
    return ok


# ── the build ────────────────────────────────────────────────────────────────────────────────────────────────────

def build_info(docs: Sequence[Doc], problems: Sequence[str]) -> dict[str, Any]:
    import fontTools
    import fpdf

    return {
        "package": rel(PACKAGE), "package_sha256": sha256_file(PACKAGE),
        "fpdf2": fpdf.__version__, "fonttools": fontTools.version,
        "pdftotext": poppler("pdftotext")[1], "pdftotext_args": list(PDFTOTEXT_ARGS),
        "layout": {"page": PAGE_FORMAT, "font_size_pt": FONT_SIZE_PT, "line_height_pt": LINE_HEIGHT_PT,
                   "margin_pt": round(MARGIN_PT, 4), "align": "left", "line_breaks": "as in the text",
                   "text_shaping": False, "creation_date": CREATION_DATE.isoformat()},
        "fonts": [{"family": spec.family, "role": "primary" if spec is PRIMARY_FONT else "fallback",
                   "file": spec.file, "collection_index": spec.index, "name": font_info(spec).name,
                   "sha256": font_info(spec).sha256} for spec in (PRIMARY_FONT, *FALLBACK_FONTS)],
        "documents": dict(Counter(d.source for d in docs)),
        "left_out": list(problems),
    }


def jsonl(rows: Sequence[dict[str, Any]]) -> bytes:
    return "".join(json.dumps(r, ensure_ascii=False, sort_keys=True) + "\n" for r in rows).encode("utf-8")


def build(docs: Sequence[Doc], problems: Sequence[str]) -> bool:
    require_ignored()
    if not font_check(docs):
        raise MakePdfError("the font check failed: nothing built")
    spot = {doc.evidence_sha256 for doc, _ in spot_check_documents(docs)}
    rows: dict[str, dict[str, Any]] = {}
    print("\nthe spot-check documents first:")
    for doc in [d for d in docs if d.evidence_sha256 in spot]:
        row = rows[doc.evidence_sha256] = make_generated(doc)
        print(f"  {row['_status']:9s} {row['pdf_path']}  round trip {'✓' if row['roundtrip_passed'] else '⛔'}")
        if not row["roundtrip_passed"]:
            raise MakePdfError(f"spot-check document {doc.stem} failed its round trip: the rest is not built")
    print("then every other document:")
    for doc in docs:
        if doc.evidence_sha256 in rows:
            continue
        row = rows[doc.evidence_sha256] = copy_cap(doc) if doc.source == "cap" else make_generated(doc)
        mark = "✓" if row["check_passed"] else "⛔"
        print(f"  {row['_status']:9s} {row['pdf_path']}  {row['pages']:3d} p  {mark}"
              + ("" if row["check_passed"] else f"  {row['diagnosis']}"))
    ordered = [rows[d.evidence_sha256] for d in docs]
    for row in ordered:
        del row["_status"]
    print()
    print(f"manifest   {write_once(MANIFEST, jsonl(ordered))}: {rel(MANIFEST)}")
    info = json.dumps(build_info(docs, problems), ensure_ascii=False, indent=2, sort_keys=True) + "\n"
    print(f"build info {write_once(BUILD_INFO, info.encode('utf-8'))}: {rel(BUILD_INFO)}")
    return summarize(ordered, problems)


def summarize(rows: Sequence[dict[str, Any]], problems: Sequence[str]) -> bool:
    print("\nper source: documents converted, checks passed")
    for source in SOURCES:
        mine = [r for r in rows if r["source"] == source]
        print(f"  {source:11s} {len(mine):4d} converted, {sum(r['check_passed'] for r in mine):4d} passed "
              f"(expected {EXPECTED[source][1]})")
    failed = [r for r in rows if not r["check_passed"]]
    for r in failed:
        print(f"  ⛔ {r['source']}/{r['doc']}: {r['diagnosis']}")
        for d in r["diffs"]:
            print(f"       at word {d['at_token']}: [{d['source']}] -> pdftotext [{d['extracted']}]")
    for p in problems:
        print(f"  ⚠ {p}")
    return not failed and not problems


# ── verify ───────────────────────────────────────────────────────────────────────────────────────────────────────

def verify(docs: Sequence[Doc], problems: Sequence[str], rebuild: bool) -> bool:
    """Every PDF on disk against the package and the manifest. Writes nothing."""
    require_ignored()
    rows = [json.loads(line) for line in MANIFEST.read_text(encoding="utf-8").splitlines() if line.strip()]
    by_sha = {r["evidence_sha256"]: r for r in rows}
    errors: list[str] = []
    if len(by_sha) != len(rows):
        errors.append("the manifest names a document twice")
    want = {d.evidence_sha256: d for d in docs}
    errors += [f"{want[s].source}/{want[s].stem}: not in the manifest" for s in sorted(set(want) - set(by_sha))]
    errors += [f"{by_sha[s]['doc']}: in the manifest, not in the package" for s in sorted(set(by_sha) - set(want))]
    on_disk = {rel(p) for p in PDF_ROOT.rglob("*.pdf")}
    errors += [f"{p}: on disk, not in the manifest" for p in sorted(on_disk - {r["pdf_path"] for r in rows})]
    for sha, doc in want.items():
        row = by_sha.get(sha)
        if row is None:
            continue
        path = REPO / row["pdf_path"]
        if row["pdf_path"] != rel(doc.pdf_path) or not path.is_file():
            errors.append(f"{row['doc']}: no PDF at {row['pdf_path']}")
            continue
        if sha256_file(path) != row["pdf_sha256"]:
            errors.append(f"{row['doc']}: the PDF's sha256 is not the manifest's")
        if pdf_pages(path) != row["pages"]:
            errors.append(f"{row['doc']}: page count differs from the manifest")
        if row["item_ids"] != doc.item_ids:
            errors.append(f"{row['doc']}: item_ids differ from the package")
        if doc.source == "cap":
            if sha256_file(doc.cap_pdf) != row["pdf_sha256"]:
                errors.append(f"{row['doc']}: the copy is not its source {rel(doc.cap_pdf)}")
            continue
        result = compare(doc.text, extract_text(path))
        if (result["passed"], len(result["diffs"])) != (row["roundtrip_passed"], len(row["diffs"])):
            errors.append(f"{row['doc']}: the round trip now gives {result['passed']} / {len(result['diffs'])} "
                          "difference(s), not the manifest's")
        if rebuild and render(doc.text)[0] != path.read_bytes():
            errors.append(f"{row['doc']}: rendering it again gives different bytes")
    checked = "made again byte for byte, " if rebuild else ""
    for e in errors:
        print(f"  ⛔ {e}")
    for p in problems:
        print(f"  ⚠ {p}")
    print(f"VERIFY: {len(rows)} manifest rows, {len(on_disk)} PDFs on disk; {checked}"
          f"{'✓ all consistent' if not errors else f'⛔ {len(errors)} problem(s)'}")
    return not errors


def main(argv: Sequence[str] | None = None) -> int:
    configure_console()
    logging.basicConfig(level=logging.WARNING, format="%(levelname)s %(name)s: %(message)s")
    logging.getLogger("fontTools.subset").setLevel(logging.ERROR)  # "MERG NOT subset; dropped": harmless
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    sub = parser.add_subparsers(dest="command", required=True)
    sub.add_parser("font-check", help="every character of the texts against the fonts; writes nothing")
    sub.add_parser("spot-check", help="the hardest documents first: PDF, round trip, first/last page as PNG")
    sub.add_parser("build", help="every document and its check, then the manifest and build info")
    verify_parser = sub.add_parser("verify", help="every PDF on disk against the package and the manifest")
    verify_parser.add_argument("--rebuild", action="store_true", help="also render every made PDF again in memory")
    args = parser.parse_args(argv)
    try:
        docs, problems = load_documents()
        for p in problems:
            print(f"⚠ {p}")
        if args.command == "font-check":
            return 0 if font_check(docs) else 1
        if args.command == "spot-check":
            return 0 if font_check(docs) and spot_check(docs) else 1
        if args.command == "build":
            return 0 if build(docs, problems) else 1
        return 0 if verify(docs, problems, args.rebuild) else 1
    except MakePdfError as exc:
        print(f"⛔ {exc}", file=sys.stderr)
        return 2


if __name__ == "__main__":
    sys.exit(main())
