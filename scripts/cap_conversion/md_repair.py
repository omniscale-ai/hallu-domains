#!/usr/bin/env python
"""
md_repair.py — post-process an automated PDF->Markdown conversion.

General purpose: nothing here is specific to any one paper. Every repair is
derived from the document's own content or from structural signatures, so the
same tool runs unchanged across a whole library.

Two kinds of damage need opposite treatment:

  Mechanical  dropped footnotes, flat headings, lost spaces ("ofthe"),
              failed de-hyphenation ("hallucina tion")
              -> deterministic, safe to auto-fix, every change logged.

  Semantic    a vector checkmark read as 'V', a null read as '1',
              two numbers fused into '0.8140.832'
              -> not safely detectable. Flag only, never auto-"correct".

Nearly all semantic damage lives in recognised tables, so by default tables
are not recognised at all: each one is the cropped page image of itself.
`mineru -t false` emits those crops directly; if MinerU ran with tables on,
the HTML tables are swapped for their crops here (needs --content-list).

A picture is invisible to text search, so --table-labels puts a description
of each table (written by Claude, see tools/table_labels.py) under its picture.

Word repairs use a vocabulary built from the document itself. A paper repeats
its own terminology, so a token appearing often elsewhere is evidence for a
join or a split. No wordlist ships with this tool and none is downloaded.

Usage
-----
  # full repair (MinerU: the content list recovers footnotes and table images)
  python md_repair.py paper.md -o paper.repaired.md \
      --content-list paper_content_list.json --pdf paper.pdf \
      --table-labels paper_table_labels.json

  # report only, write nothing
  python md_repair.py paper.md --content-list paper_content_list.json --guard-only

  # PDFs cut to their main text (the CAP library): also remove the reference list their last page
  # still shows — only the References heading and the entries under it
  python md_repair.py paper.md -o paper.repaired.md --content-list cl.json --drop-references

  # Opt-in, only when a paper's tables are needed as text (MinerU -t true):
  # keep the HTML tables, list the crop of every flagged one for visual repair,
  # then splice a corrected table back in (1-based index)
  python md_repair.py paper.md --content-list cl.json --keep-tables --list-crops
  python md_repair.py paper.md --splice-table 1 --table-file fixed_t1.html
"""
from __future__ import annotations

import argparse
import collections
import json
import pathlib
import re
import sys

# --------------------------------------------------------------------------
# Regexes
# --------------------------------------------------------------------------
CELL_RE = re.compile(r"<t[dh][^>]*>(.*?)</t[dh]>", re.S)
ROW_RE = re.compile(r"<tr[^>]*>(.*?)</tr>", re.S)
TABLE_RE = re.compile(r"<table[^>]*>.*?</table>", re.S)
# "Table 4", "TABLE IV", "Table A.1", "Tab. 2" at the start of a caption.
TABLE_NAME_RE = re.compile(r"^\s*((?:Table|TABLE|Tab\.)\s*(?:(?:[A-Z]\.?)?\d+(?:\.\d+)*[a-z]?|[IVXLC]+)\b)")
TAG_RE = re.compile(r"<[^>]+>")
# Stricter: only real tags, so prose like "(< 1K) ... (>5K)" survives.
HTML_TAG_RE = re.compile(r"</?[A-Za-z][^>]*>")
# For --drop-references: the heading, any heading, and what a reference entry looks like.
REFS_HEAD_RE = re.compile(r"^#{1,6}[ \t]*(?:\d+\.?[ \t]+)?(?:References|Bibliography|R[ \t]?EFERENCES)[ \t]*$",
                          re.M | re.I)
ANY_HEAD_RE = re.compile(r"^#{1,6}[ \t]", re.M)
# Symbols set in fonts without a Unicode mapping arrive as raw control codes (ε as \x0f, braces as
# \x00/\x01). They make grep treat the file as binary and can break other tools; the symbol is
# lost either way, so each becomes U+FFFD, the standard "unknown character".
CONTROL_RE = re.compile(r"[\x00-\x08\x0b\x0c\x0e-\x1f\x7f]")
REF_HINT_RE = re.compile(r"\b(?:1[5-9]\d\d|20\d\d)[a-z]?\b|et al\.|arXiv|Proceedings|Conference|Journal|"
                         r"Transactions|Workshop|Association for|\bpages\b|\bpp\.|\bdoi\b|https?://|\bPress\b|"
                         r"\(eds?\.\)|Springer|Verlag|to appear|Technical Report|\bLtd\b|\bInc\b|"
                         r"\bUniversity\b|\bInstitute\b|\bCent(?:re|er)\b|\bTechnology\b|\bcorpus\b", re.I)
# A reference entry MinerU split apart can leave a bare author list: "Kabir Ahuja, Sunayana
# Sitaram, Sandipan Dandapat," — names only, no year. Name-like tokens, particles, initials.
NAME_TOKEN_RE = re.compile(r"^(?:[A-ZÀ-ÖØ-Þ][^\s,;]*|and|van|von|de|der|den|da|di|du|la|le|del|dos|bin|al)$")
# Never removed, whatever surrounds them: pictures, tables, captions, display maths.
NEVER_DROP_RE = re.compile(r"^(?:!\[|<table|<img|\$\$|(?:Table|Figure|Fig\.|Algorithm)\s*[A-Z]?\d+\s*[:.])", re.I)


def _author_list(p: str) -> bool:
    """A run of names before the title: 'Tom B. Brown, Benjamin Mann, Nick Ryder, ...'."""
    head = re.split(r"(?<![A-Z])\.\s+(?=[A-Z])", p, maxsplit=1)[0]    # stop at the title, not at an initial
    if head.count(",") + head.count(";") < 2:
        return False
    toks = [t.strip(",;") for t in head.split() if t.strip(",;")]
    return len(toks) >= 3 and sum(bool(NAME_TOKEN_RE.match(t)) for t in toks) / len(toks) >= 0.85


def _reference_like(p: str) -> bool:
    return not NEVER_DROP_RE.match(p) and bool(REF_HINT_RE.search(p) or _author_list(p))
HEADING_RE = re.compile(r"^(#{1,6})\s+(.*)$", re.M)
WORD_RE = re.compile(r"[A-Za-z][A-Za-z\-']*")
CODE_FENCE_RE = re.compile(r"```.*?```", re.S)


def _text(cell: str) -> str:
    return TAG_RE.sub("", cell).strip()


# --------------------------------------------------------------------------
# Guards — flag, never fix.  Signature-based, so paper-independent.
# --------------------------------------------------------------------------
# Glyphs a text-layer extractor emits when it meets a vector-drawn mark.
#
# Split into two classes, because digits are ambiguous. A lone 'V' or '一' in a
# results table is never real data. A lone '1' or '7' usually is real data —
# a count, a rank — so flagging it unconditionally produces false positives on
# perfectly good tables (e.g. a "#LLMs" column of 1, 6, 7, 3).
ALWAYS_SUSPECT = set("VL Y√×一üı∨".replace(" ", ""))
# Only treated as corruption when the same table already shows an unambiguous
# substitute — i.e. we already know its vector marks were misread.
CONTEXTUAL_SUSPECT = set("17l|")
SUBSTITUTE_GLYPHS = ALWAYS_SUSPECT | CONTEXTUAL_SUSPECT


def guard_tables(md: str) -> list[dict]:
    """Flag tables carrying a known corruption signature. Never modifies."""
    flags: list[dict] = []
    for idx, tbl in enumerate(TABLE_RE.findall(md), start=1):
        rows = ROW_RE.findall(tbl)
        cells = [_text(c) for c in CELL_RE.findall(tbl)]
        reasons: list[str] = []

        # 1. Substitute glyphs: a cell whose entire content is a lookalike char.
        #    Digits count only once an unambiguous substitute proves this
        #    table's vector marks were misread.
        hard = [c for c in cells if len(c) == 1 and c in ALWAYS_SUSPECT]
        soft = [c for c in cells if len(c) == 1 and c in CONTEXTUAL_SUSPECT]
        subs = hard + (soft if hard else [])
        if subs:
            tally = collections.Counter(subs)
            detail = ", ".join(f"{k}x{v}" for k, v in tally.most_common())
            reasons.append(
                f"{len(subs)} substitute-glyph cells ({detail}) "
                f"-> vector marks likely misread; needs visual repair"
            )

        # 2. Fused numbers: two decimal numbers run together with no separator.
        fused = [c for c in cells if re.fullmatch(r"\d+\.\d{2,}\d+\.\d{2,}", c)]
        if fused:
            reasons.append(f"{len(fused)} fused-number cells e.g. {fused[0]!r} -> adjacent cells merged")

        # 3. A null turned into a value: a row of dashes with one stray number.
        for row in rows:
            rc = [_text(c) for c in CELL_RE.findall(row)]
            dashes = sum(1 for c in rc if c in {"-", "--", "—", "–"})
            strays = [c for c in rc if re.fullmatch(r"\d+(\.\d+)?", c)]
            if dashes >= 2 and strays and dashes + len(strays) >= 3:
                reasons.append(
                    f"null-vs-value: a row has {dashes} dashes plus stray {strays[0]!r} "
                    f"-> a missing value may have become a score"
                )
                break

        # 4. Fully empty data rows inside an otherwise populated table.
        if len(rows) > 3:
            empty = [i for i, r in enumerate(rows) if CELL_RE.findall(r) and not any(_text(c) for c in CELL_RE.findall(r))]
            if empty and (len(rows) - len(empty)) >= 3:
                reasons.append(f"{len(empty)} fully empty row(s) at index {empty[:4]} in an otherwise populated table")

        # 5. Ragged rows -> merged or split rows.
        #    Rows carrying colspan/rowspan are excluded: a spanned header row
        #    legitimately has a different cell count, and flagging it is a
        #    false positive on every well-formed multi-level table.
        widths = [
            len(CELL_RE.findall(r))
            for r in rows
            if CELL_RE.findall(r) and not re.search(r"(col|row)span", r)
        ]
        if len(widths) >= 4:
            modal = collections.Counter(widths).most_common(1)[0][0]
            odd = [w for w in widths if w != modal]
            if len(odd) > len(widths) * 0.2:
                reasons.append(
                    f"ragged rows: {len(odd)}/{len(widths)} unspanned rows differ from "
                    f"modal width {modal} -> rows may be merged or split"
                )

        if reasons:
            flags.append({"table": idx, "rows": len(rows), "cells": len(cells), "reasons": reasons})
    return flags


# --------------------------------------------------------------------------
# Heading depth, derived from section numbering.  Works for any numbered paper.
# --------------------------------------------------------------------------
def _depth_for(title: str) -> int | None:
    t = title.strip().strip("*").strip()
    if m := re.match(r"^(\d+(?:\.\d+)*)[.\s]\s*\S", t):        # 3 / 3.1 / 4.2.1
        return 1 + len(m.group(1).split("."))
    if m := re.match(r"^([A-Z]\.\d+(?:\.\d+)*)[.\s]\s*\S", t):  # A.1 / A.5.2
        return 2 + len(m.group(1).split(".")) - 1
    if re.match(r"^[A-Z]\s+\S", t):                              # "A Appendix"
        return 2
    return None


def fix_headings(md: str) -> tuple[str, dict]:
    stats = {"relevelled": 0, "unchanged": 0}
    changes: list[str] = []

    def repl(m: re.Match) -> str:
        hashes, title = m.group(1), m.group(2)
        want = _depth_for(title)
        if want is None or len(hashes) == want:
            stats["unchanged"] += 1
            return m.group(0)
        stats["relevelled"] += 1
        changes.append(f"{'#'*len(hashes)} -> {'#'*want}  {title.strip()[:52]}")
        return "#" * want + " " + title

    out = HEADING_RE.sub(repl, md)
    stats["changes"] = changes
    return out, stats


# --------------------------------------------------------------------------
# Word repair, driven by the document's own vocabulary.
# --------------------------------------------------------------------------
def build_vocab(md: str) -> collections.Counter:
    """Token frequencies from the prose, excluding code fences and HTML tags."""
    prose = CODE_FENCE_RE.sub(" ", md)
    prose = TAG_RE.sub(" ", prose)
    return collections.Counter(w.lower() for w in WORD_RE.findall(prose))


def fix_split_words(md: str, vocab: collections.Counter, min_join: int = 3) -> tuple[str, list[str]]:
    """Rejoin 'hallucina tion' -> 'hallucination'.

    Fires only when the joined form is well attested in this document and the
    split form is not, so it cannot invent a word the paper never uses.
    """
    changes: list[str] = []

    def repl(m: re.Match) -> str:
        a, b = m.group(1), m.group(2)
        joined = a + b
        jf = vocab.get(joined.lower(), 0)
        # The joined form must be common, and clearly more common than the
        # two halves appearing side by side would suggest.
        if jf >= min_join and jf > vocab.get(b.lower(), 0):
            changes.append(f"{a} {b} -> {joined}  (joined seen {jf}x)")
            return joined
        return m.group(0)

    out = re.sub(r"\b([A-Za-z]{3,})\s+([a-z]{2,})\b", repl, md)
    return out, changes


# A closed set of English function words. This is a property of the language,
# not of any paper, so it stays valid across the whole library.
FUNCTION_WORDS = {
    "the", "of", "in", "for", "and", "to", "on", "at", "by", "from", "with",
    "as", "an", "a", "or", "into", "via", "per", "through", "between",
}


def fix_glued_words(md: str, vocab: collections.Counter, min_part: int = 3) -> tuple[str, list[str]]:
    """Split lost-space collisions such as 'ofthe' and 'Associationfor'.

    Precision over recall. Splitting a correct word corrupts the text, while
    missing a collision merely leaves it. So a split fires only when the token
    ends in a function word — the dominant collision pattern in reference
    lists ('Proceedings ofthe', 'Associationfor Computational') — and the
    remainder is attested in this document.

    This deliberately refuses to touch real compounds like 'sometimes',
    'without', 'another' or 'underscore', which a frequency-only rule
    happily destroys because their halves are both common words.
    """
    changes: list[str] = []
    seen: dict[str, str | None] = {}

    def best_split(tok: str) -> str | None:
        low = tok.lower()
        if low in seen:
            return seen[low]
        result = None
        # The token must be essentially unattested on its own: a real word used
        # even a handful of times is not a collision.
        if len(tok) >= 5 and tok.isalpha() and vocab.get(low, 0) <= 1:
            for fw in FUNCTION_WORDS:
                # A 2-letter suffix ('in', 'as', 'of', 'to') is also a common
                # word ending — 'wherein', 'areas' — so require 3+ characters.
                if len(fw) < 3 or not low.endswith(fw):
                    continue
                head = low[: -len(fw)]
                # The head must be a function word ('ofthe') or a word this
                # document actually uses and long enough not to be a fragment.
                head_ok = head in FUNCTION_WORDS or (len(head) >= 4 and vocab.get(head, 0) >= min_part)
                if head_ok:
                    cand = tok[: -len(fw)] + " " + tok[-len(fw):]
                    # Prefer the longest function-word suffix.
                    if result is None or len(fw) > len(result.split()[-1]):
                        result = cand
        seen[low] = result
        return result

    def repl(m: re.Match) -> str:
        tok = m.group(0)
        split = best_split(tok)
        if split:
            changes.append(f"{tok} -> {split}")
            return split
        return tok

    out = WORD_RE.sub(repl, md)
    return out, changes


def fix_escapes(md: str) -> tuple[str, int]:
    """Undo over-escaped underscores outside code spans."""
    return re.subn(r"(?<!\\)\\_", "_", md)


# Ligatures the PDF encodes as one glyph. Extractors sometimes emit the glyph
# short by a character: "difficult" -> "dificult", "official" -> "oficial".
LIGATURE_REPAIRS = [("f", "ff"), ("fi", "ffi"), ("fl", "ffl"), ("ti", "tti")]


def pdf_vocab(pdf_path: pathlib.Path) -> collections.Counter:
    """Token frequencies from the PDF's own text layer — the ground truth."""
    import pypdfium2 as pdfium
    doc = pdfium.PdfDocument(str(pdf_path))
    text = "".join(doc[i].get_textpage().get_text_range() for i in range(len(doc)))
    return collections.Counter(w.lower() for w in WORD_RE.findall(text))


def fix_ligatures(md: str, pv: collections.Counter) -> tuple[str, list[str]]:
    """Restore ligature characters dropped during extraction.

    Only fires when the token is absent from the PDF and a ligature restoration
    of it is present — so the PDF itself adjudicates every change and the rule
    cannot invent a word the paper does not contain.
    """
    changes: list[str] = []
    seen: dict[str, str | None] = {}

    def repair(tok: str) -> str | None:
        low = tok.lower()
        if low in seen:
            return seen[low]
        result = None
        if low not in pv and len(tok) >= 4:
            for a, b in LIGATURE_REPAIRS:
                for i in range(len(low)):
                    cand = low[:i] + low[i:].replace(a, b, 1)
                    if cand != low and cand in pv:
                        result = cand          # cache the lowercase form only
                        break
                if result:
                    break
        seen[low] = result
        return result

    def repl(m: re.Match) -> str:
        tok = m.group(0)
        fixed = repair(tok)
        if not fixed:
            return tok
        # Re-apply this occurrence's own capitalisation. Doing it here rather
        # than in repair() keeps the cache case-neutral — otherwise the first
        # capitalised hit would force every later lowercase one to capitalise.
        if tok[0].isupper():
            fixed = fixed[0].upper() + fixed[1:]
        changes.append(f"{tok} -> {fixed}")
        return fixed

    return WORD_RE.sub(repl, md), changes


# --------------------------------------------------------------------------
# MinerU auxiliary data: footnotes and table images
# --------------------------------------------------------------------------
def load_content_list(path: pathlib.Path) -> list[dict]:
    return json.loads(path.read_text(encoding="utf-8"))


def inject_footnotes(md: str, elements: list[dict]) -> tuple[str, dict]:
    """MinerU drops footnote bodies from the .md but keeps them in the JSON."""
    notes = []
    for el in elements:
        if el.get("type") in {"page_footnote", "aside_text"}:
            txt = TAG_RE.sub("", (el.get("text") or "")).strip()
            # Skip preprint stamps printed in the page margin.
            if txt and not re.match(r"^(arXiv:|Preprint|Under review)", txt, re.I):
                notes.append((el.get("page_idx", 0), txt))
    if not notes:
        return md, {"injected": 0}
    out = [md.rstrip(), "\n\n---\n\n## Footnotes\n"]
    for page, txt in sorted(notes):
        out.append(f"- *(p{page + 1})* {txt}")
    return "\n".join(out) + "\n", {"injected": len(notes)}


def tables_to_images(md: str, elements: list[dict]) -> tuple[str, dict]:
    """Swap each recognised HTML table for the cropped page image of it.

    The default `mineru -t true` recognises tables, and that is where its
    confidently-wrong output lives: a corrupted cell is shaped exactly like a
    good one. A crop of the page cannot be wrong that way.

    MinerU writes each table's markup identically into the .md and into
    content_list.json beside its img_path, so the match is exact; tables with
    identical markup are matched in reading order. Tables with no crop
    (Word/PowerPoint input, read from the file itself rather than recognised)
    are left as they are.
    """
    tables = [e for e in elements if e.get("type") == "table"]
    crops: dict[str, list[str]] = {}
    for e in tables:
        if e.get("table_body") and e.get("img_path"):
            crops.setdefault(e["table_body"].strip(), []).append(e["img_path"])
    stats = {"swapped": 0, "html_left": 0}

    def repl(m: re.Match) -> str:
        queue = crops.get(m.group(0).strip())
        if not queue:
            stats["html_left"] += 1
            return m.group(0)
        stats["swapped"] += 1
        return f"\n![]({queue.pop(0)})\n"

    out = TABLE_RE.sub(repl, md)
    stats["images"] = sum(1 for e in tables if e.get("img_path") and f"]({e['img_path']})" in out)
    return out, stats


def is_table_picture(el: dict) -> bool:
    """A picture showing a table: MinerU's table elements, and the pictures it classed as figures
    whose caption names a table (2020.semeval-1.186 Tables 3-4, two checkmark matrices)."""
    if el.get("type") == "table":
        return True
    return el.get("type") == "image" and any(TABLE_NAME_RE.match(c) for c in el.get("image_caption") or [])


def table_captions(el: dict) -> list[str]:
    return el.get("table_caption" if el.get("type") == "table" else "image_caption") or []


def table_footnotes(el: dict) -> list[str]:
    return el.get("table_footnote" if el.get("type") == "table" else "image_footnote") or []


def table_name(el: dict) -> str:
    """'Table 4' from the table's caption, else where it sits.

    MinerU can hang two captions on one picture (ClimateCheck p6: one picture
    got both 'Table 2:' and 'Table 3:'), so a name is used only when every
    caption naming a table names the same one.
    """
    names = {m.group(1) for c in table_captions(el) if (m := TABLE_NAME_RE.match(c))}
    return names.pop() if len(names) == 1 else f"Table on page {el.get('page_idx', 0) + 1}"


def load_table_labels(path: pathlib.Path) -> dict[str, tuple[str, str]]:
    """{image file name: (table name, description)} from a *_table_labels.json.

    The name is the describer's, who saw every picture against every caption;
    it overrides the caption-derived one, which inherits MinerU's grouping
    errors. Characters that would break the image link are dropped.
    """
    data = json.loads(path.read_text(encoding="utf-8-sig"))
    labels = {}
    for t in data.get("tables", []):
        desc = " ".join(str(t.get("description") or "").split())
        name = " ".join(re.sub(r"[\[\]*_`<>|]", "", str(t.get("table") or "")).split())[:40]
        if t.get("image") and desc:
            labels[pathlib.PurePosixPath(t["image"]).name] = (name, desc)
    return labels


def label_tables(md: str, elements: list[dict], labels: dict[str, tuple[str, str]]) -> tuple[str, dict]:
    """Put a searchable description under each table picture.

    The picture is the faithful copy of a table, but an AI reading or
    searching the Markdown sees only text. A description naming what the
    table compares — its row and column labels, its metrics — lets it find
    the right table, and the link beside it says where the values are.
    """
    stats = {"described": 0, "undescribed": 0, "not_shown": 0}
    for el in elements:
        img = el.get("img_path")
        if not is_table_picture(el) or not img:
            continue
        entry = labels.get(pathlib.PurePosixPath(img).name)
        if f"]({img})" not in md:                     # not shown as a picture
            stats["not_shown"] += bool(entry)
            continue
        if f"[Open the table image]({img})" in md or f"[Open the figure image]({img})" in md:
            continue                                  # already described
        if not entry:
            stats["undescribed"] += 1
            continue
        stored, desc = entry
        name = stored or table_name(el)
        md = md.replace(f"![]({img})", f"![{name}]({img})", 1)
        # After the paragraph holding the picture, so caption, picture and the
        # table's own footnote stay together. MinerU -t false writes them as one
        # paragraph; after tables_to_images the picture stands alone and the
        # table's own caption or footnote printed below it follows as separate
        # paragraphs, which are kept with it too.
        end = md.find("\n\n", md.find(f"]({img})"))
        own = [" ".join(HTML_TAG_RE.sub(" ", s).split())[:24]
               for s in table_captions(el) + table_footnotes(el)]
        own = [o for o in own if len(o) >= 8]
        while end >= 0 and own:
            nxt = end
            while md.startswith("\n", nxt):
                nxt += 1
            head = " ".join(HTML_TAG_RE.sub(" ", md[nxt:nxt + 200]).split())
            if not any(head.startswith(o) for o in own):
                break
            end = md.find("\n\n", nxt)
        end = len(md) if end < 0 else end
        # MinerU sometimes crops a figure as a table; the describer names it "Figure N".
        if name.startswith("Figure"):
            link = f"[Open the figure image]({img})."
        else:
            link = f"[Open the table image]({img}) for the values."
        note = f"\n\n> **{name} (picture only) — contents described by Claude:** {desc} {link}"
        md = md[:end] + note + md[end:]
        stats["described"] += 1
    return md, stats


def drop_references(md: str) -> tuple[str, dict]:
    """Remove the reference list a main-text-only PDF still shows on its last page.

    Only the last References heading and what follows it up to the next heading go, so a section
    placed after the references survives. Every paragraph removed must look like reference text —
    a year, 'et al.', a venue or publisher, or a bare author list left when MinerU split an entry;
    pictures, tables, captions and display maths never qualify. If one paragraph doesn't, nothing
    is removed and the paper is reported instead.
    """
    heads = list(REFS_HEAD_RE.finditer(md))
    if not heads:
        return md, {"status": "no References heading", "dropped": 0}
    head = heads[-1]
    nxt = ANY_HEAD_RE.search(md, head.end())
    end = nxt.start() if nxt else len(md)
    paras = [p.strip() for p in re.split(r"\n[ \t]*\n", md[head.end():end]) if p.strip()]
    odd = [p for p in paras if not _reference_like(p)]
    if odd:
        return md, {"status": "kept", "dropped": 0, "unexpected": [p[:100] for p in odd[:3]]}
    rest = md[end:]
    out = md[:head.start()].rstrip("\n") + ("\n\n" + rest if rest.strip() else "\n")
    return out, {"status": "dropped", "dropped": len(paras), "chars": end - head.start()}


def table_crops(elements: list[dict]) -> list[dict]:
    """Every table element with the crop image that shows it on the page."""
    out = []
    for i, el in enumerate([e for e in elements if e.get("type") == "table"], start=1):
        out.append({
            "table": i,
            "page": el.get("page_idx", 0) + 1,
            "img_path": el.get("img_path", ""),
            "caption": " ".join(el.get("table_caption") or [])[:90],
        })
    return out


def splice_table(md: str, index: int, new_html: str) -> str:
    """Replace the Nth <table> (1-based) with corrected markup."""
    spans = [m.span() for m in TABLE_RE.finditer(md)]
    if not 1 <= index <= len(spans):
        raise IndexError(f"table {index} out of range (document has {len(spans)})")
    s, e = spans[index - 1]
    return md[:s] + new_html.strip() + md[e:]


# --------------------------------------------------------------------------
def main() -> int:
    for stream in (sys.stdout, sys.stderr):        # file names and captions carry α, ≤, ✓ …
        if hasattr(stream, "reconfigure"):
            stream.reconfigure(encoding="utf-8")
    ap = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    ap.add_argument("input", type=pathlib.Path)
    ap.add_argument("-o", "--output", type=pathlib.Path)
    ap.add_argument("--pdf", type=pathlib.Path,
                    help="source PDF — its text layer becomes ground truth for ligature repair")
    ap.add_argument("--content-list", type=pathlib.Path,
                    help="MinerU *_content_list.json — enables footnote recovery and table images")
    ap.add_argument("--table-labels", type=pathlib.Path,
                    help="*_table_labels.json from tools/table_labels.py — puts a text description "
                         "under each table picture (needs --content-list)")
    ap.add_argument("--drop-references", action="store_true",
                    help="remove the reference list at the end (for PDFs cut to their main text)")
    ap.add_argument("--guard-only", action="store_true", help="report and exit, write nothing")
    ap.add_argument("--keep-tables", action="store_true",
                    help="keep MinerU's recognised HTML tables (needs mineru -t true) and flag "
                         "corrupt ones for visual repair, instead of showing page images")
    ap.add_argument("--list-crops", action="store_true",
                    help="print the crop image for each flagged table (implies --keep-tables)")
    ap.add_argument("--splice-table", type=int, metavar="N", help="replace table N with --table-file")
    ap.add_argument("--table-file", type=pathlib.Path, help="corrected markup for --splice-table")
    ap.add_argument("--report", type=pathlib.Path, help="write a JSON change log here")
    ap.add_argument("--no-headings", action="store_true")
    ap.add_argument("--no-words", action="store_true")
    ap.add_argument("--verbose", action="store_true")
    args = ap.parse_args()

    md = args.input.read_text(encoding="utf-8")
    report: dict = {"input": str(args.input), "chars_in": len(md)}
    print(f"input: {args.input.name}  ({len(md):,} chars)")
    md, n_ctrl = CONTROL_RE.subn("�", md)
    report["control_chars"] = n_ctrl
    if n_ctrl:
        print(f"\n=== CONTROL CHARACTERS: {n_ctrl} unmapped font symbol(s) replaced with � ===")

    elements = load_content_list(args.content_list) if args.content_list and args.content_list.exists() else []

    # --- splice mode: apply one visual repair and exit -------------------
    if args.splice_table:
        if not args.table_file:
            print("error: --splice-table requires --table-file", file=sys.stderr)
            return 2
        md = splice_table(md, args.splice_table, args.table_file.read_text(encoding="utf-8"))
        out = args.output or args.input
        out.write_text(md, encoding="utf-8")
        print(f"spliced corrected table {args.splice_table} -> {out}")
        return 0

    # --- tables: page images by default, guarded HTML on request ---------
    flags: list[dict] = []
    if not (args.keep_tables or args.list_crops):
        md, ts = tables_to_images(md, elements)
        report["tables"] = ts
        if not elements:
            print(f"\n=== TABLES: {ts['html_left']} HTML tables in the document ===")
            if ts["html_left"]:
                print("  !! their cells may be misread. Pass --content-list to swap them for")
                print("     page images, or re-run MinerU with -t false.")
        else:
            swapped = f", {ts['swapped']} swapped in for HTML tables" if ts["swapped"] else ""
            print(f"\n=== TABLES: {ts['images']} shown as page images{swapped} ===")
            if ts["html_left"]:
                print(f"  {ts['html_left']} HTML table(s) kept: no matching page image in the content list")
                print("  (normal for .docx/.pptx, whose tables are read from the file, not recognised)")
    else:
        flags = guard_tables(md)
        total = len(TABLE_RE.findall(md))
        report["tables_total"] = total
        report["tables_flagged"] = [f["table"] for f in flags]
        print(f"\n=== TABLE GUARD: {len(flags)} of {total} tables flagged ===")
        for f in flags:
            print(f"  table #{f['table']:<3} ({f['rows']} rows, {f['cells']} cells)")
            for r in f["reasons"]:
                print(f"      - {r}")
        if not flags:
            print("  no known defect signature found")
        print("  NOTE: guards under-report by design. Clean != correct.")

    if args.list_crops:
        crops = {c["table"]: c for c in table_crops(elements)}
        print("\n=== CROP IMAGES FOR FLAGGED TABLES (visual-repair stage) ===")
        for f in flags:
            c = crops.get(f["table"])
            if c:
                print(f"  table #{c['table']:<3} p{c['page']:<3} {c['img_path']}")
                print(f"       {c['caption']}")
            else:
                print(f"  table #{f['table']:<3} (no crop — content list not supplied)")

    if args.guard_only:
        if args.report:
            args.report.write_text(json.dumps(report, indent=2), encoding="utf-8")
        return 0

    # --- mechanical repairs ---------------------------------------------
    if not args.no_headings:
        md, hs = fix_headings(md)
        report["headings"] = {k: v for k, v in hs.items() if k != "changes"}
        print(f"\n=== HEADINGS: {hs['relevelled']} re-levelled, {hs['unchanged']} unchanged ===")
        for c in hs["changes"][: (None if args.verbose else 8)]:
            print(f"  {c}")
        if not args.verbose and len(hs["changes"]) > 8:
            print(f"  ... and {len(hs['changes']) - 8} more")

    if not args.no_words:
        vocab = build_vocab(md)
        md, joins = fix_split_words(md, vocab)
        md, splits = fix_glued_words(md, vocab)
        md, esc = fix_escapes(md)
        ligs = []
        if args.pdf and args.pdf.exists():
            try:
                pv = pdf_vocab(args.pdf)
                md, ligs = fix_ligatures(md, pv)
            except ImportError:
                print("\n  !! LIGATURE REPAIR SKIPPED — pypdfium2 not installed.")
                print("     You are running a Python without it. Use the MinerU venv's")
                print("     interpreter instead, e.g.")
                print("       <mineru venv>/Scripts/python.exe tools/md_repair.py ...")
                print("     Without it, words like 'oficial' and 'dificult' stay broken.\n")
            except Exception as e:
                print(f"\n  !! LIGATURE REPAIR SKIPPED: {e}\n")
        report["words"] = {"joins": len(joins), "splits": len(splits),
                           "unescaped": esc, "ligatures": len(ligs)}
        print(f"\n=== WORDS: {len(joins)} rejoined, {len(splits)} un-glued, {len(ligs)} ligatures restored, {esc} unescaped ===")
        for c in (joins + splits + ligs)[: (None if args.verbose else 12)]:
            print(f"  {c}")
        if not args.verbose and len(joins) + len(splits) + len(ligs) > 12:
            print(f"  ... and {len(joins) + len(splits) + len(ligs) - 12} more")

    # After the word repairs, so the references still count towards their vocabulary and the rest
    # of the paper is repaired exactly as without this option; before the footnotes, which stay.
    if args.drop_references:
        md, rs = drop_references(md)
        report["references"] = rs
        if rs["status"] == "dropped":
            print(f"\n=== REFERENCES: {rs['dropped']} entries removed ({rs['chars']:,} chars) ===")
        elif rs["status"] == "kept":
            print("\n  !! REFERENCES KEPT — text under the heading doesn't look like references:")
            for u in rs["unexpected"]:
                print(f"     {u!r}")
        else:
            print("\n=== REFERENCES: no References heading — nothing removed ===")

    if elements:
        md, fs = inject_footnotes(md, elements)
        report["footnotes"] = fs
        print(f"\n=== FOOTNOTES: {fs['injected']} recovered from content list ===")

    # Last, so the descriptions neither feed nor receive the word repairs.
    if args.table_labels:
        if not args.table_labels.exists():
            print(f"\n  !! TABLE LABELS SKIPPED — {args.table_labels} not found.")
            print("     Describe the tables first: see tools/table_labels.py.")
        elif not elements:
            print("\n  !! TABLE LABELS SKIPPED — they need --content-list to find the tables.")
        else:
            md, ls = label_tables(md, elements, load_table_labels(args.table_labels))
            report["table_labels"] = ls
            print(f"\n=== TABLE LABELS: {ls['described']} table pictures described ===")
            if ls["undescribed"]:
                print(f"  !! {ls['undescribed']} table picture(s) have no description in "
                      f"{args.table_labels.name} — run tools/table_labels.py list on this paper")
            if ls["not_shown"]:
                print(f"  !! {ls['not_shown']} described table(s) are not shown as pictures in this "
                      "file, so their descriptions were left out")

    out = args.output or args.input.with_name(args.input.stem + ".repaired.md")
    out.write_text(md, encoding="utf-8")
    report["chars_out"] = len(md)
    report["output"] = str(out)
    print(f"\nwrote {out}  ({len(md):,} chars)")

    if flags:
        print(f"\n{len(flags)} table(s) still need VISUAL repair.")
        print("  Run with --list-crops to get their images, read each one, then")
        print("  apply with --splice-table N --table-file fixed.html")
    if args.report:
        args.report.write_text(json.dumps(report, indent=2), encoding="utf-8")
        print(f"change log -> {args.report}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
