"""CAP English's papers as markdown: the document a detector reads for a CAP answer.

The main-text PDFs of the 96 papers in CAP's draw pool were converted with MinerU, already cut
before the reference list: 86 on 6 October 2026 (the PDFs in ``CAP/`` at the repository root, the
papers option 4's first draw had picked) and the other 10 on 7 October 2026 (``CAP/remaining_10/``),
so the draw can use the markdown's length for every paper it may pick. Each paper is one file,
``<ACL Anthology ID>.md`` (the same id as a CAP row's
``strata.paper``), and its tables and figures are pictures in one shared ``images/`` folder, linked in
place as ``![alt](images/<64 hex>.jpg)``. Footnotes are collected at the end of each file, tagged
with their page. This replaces the provisional ``pdftotext`` main text (``src.loaders.cap_english``)
as CAP's evidence; that extraction stays only because option 4's bands were built on its lengths.

Nothing is converted here. The converted folder is copied into ``CAP/markdown/`` and pinned by
``MARKDOWN_DIGEST`` over every file in it. A copy may also hold only part of the conversion (a published copy
carries the papers the evaluation set uses): then every file in it must be one of the pinned files, byte for byte,
as listed in ``PINNED_FILES`` (``items/cap_markdown_sha256.jsonl``, which hashes to ``MARKDOWN_DIGEST``). A changed
or added file stops the load, and so does a paper whose file is missing or empty (no document, no call).

One declared edit: J98-1004's file still holds the start of its "Appendix A" (one equation, on the
trimmed PDF's last page, page 21). That section is removed; the footnotes block after it stays,
because every footnote in it belongs to the main text (pages 1-21). The two other lines that start
with "Appendix" (2023.acl-long.36, 2024.emnlp-main.1114) are sentences of the main text, and no
reference list remains in any file (asserted by ``check_store``).

A picture is only a file path to a model. ``src.media`` replaces each link with the picture itself,
as an image block at its place in the text, on both routes; a link that resolves to no file stops.

``markdown_length``: the text with every picture link removed and every run of whitespace counted
as one character, the rule the old extraction's length used. The length tables
keep the band and step option 4 was built with; this length is recorded beside them.
"""

from __future__ import annotations

import hashlib
import re
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path
from typing import Final

from src.loaders.cap_english import REFS_HEADING, SPACED_LETTERS, flat

__all__ = [
    "DEFAULT_MARKDOWN_DIR",
    "EXPECTED_IMAGES",
    "EXPECTED_PAPERS",
    "IMAGE_LINK",
    "IMAGES_SUBDIR",
    "MARKDOWN_DIGEST",
    "MEDIA_TYPE",
    "PAPERS_WITHOUT_PICTURES",
    "PINNED_FILES",
    "SECTION_CUTS",
    "CapMarkdownError",
    "ImageRef",
    "PaperMarkdown",
    "apply_cut",
    "check_store",
    "load_all",
    "load_paper",
    "markdown_length",
    "pinned_files",
    "spaced_letters_outside_formulas",
    "store_digest",
    "strip_image_links",
]

#: Where the converted papers live in this repository (gitignored by ``/CAP/``).
DEFAULT_MARKDOWN_DIR: Final[Path] = Path("CAP/markdown")
#: The folder, inside the markdown folder, that every picture link points into.
IMAGES_SUBDIR: Final[str] = "images"
#: sha256 over ``"<relative path>\\x1f<sha256 of the file>\\n"`` for every file under the markdown
#: folder (96 ``.md`` + 845 ``.jpg``), in path order: the conversions of 6 and 7 October 2026. A new
#: conversion changes it, on purpose; re-pinning is a decision about new evidence, not a fix.
#: (The first batch alone, 86 + 764 files, was 36176fe4c2c9....)
MARKDOWN_DIGEST: Final[str] = "483ea15a7dbf0728479a416f7e463ebfafa549d24a6f65d5f010f6a24c370775"
EXPECTED_PAPERS: Final[int] = 96
EXPECTED_IMAGES: Final[int] = 845
#: The pinned conversion file by file: one row per file, ``{"path": <relative path>, "sha256": ...}``, in path
#: order. Hashed the way ``store_digest`` hashes a folder, it gives ``MARKDOWN_DIGEST`` (``pinned_files`` checks).
PINNED_FILES: Final[Path] = Path(__file__).resolve().parents[2] / "items" / "cap_markdown_sha256.jsonl"
#: Papers whose markdown holds no picture at all: J95-2003, a 1995 scan converted with OCR
#: (7 October 2026). Every other paper has at least one.
PAPERS_WITHOUT_PICTURES: Final[frozenset[str]] = frozenset({"J95-2003"})

#: A picture link as the converter writes it. Every image link in a paper must have exactly this
#: form (``check_store`` / ``load_paper`` stop otherwise), so a link can never slip through as text.
IMAGE_LINK: Final[re.Pattern[str]] = re.compile(r"!\[([^\]\n]*)\]\((images/([0-9a-f]{64})\.jpg)\)")
#: Any markdown image link at all, whatever its target: used to prove every link is an ``IMAGE_LINK``.
_ANY_IMAGE_LINK: Final[re.Pattern[str]] = re.compile(r"!\[[^\]\n]*\]\([^)\n]*\)")
MEDIA_TYPE: Final[str] = "image/jpeg"

#: paper -> (the heading the removed section starts with, the text it ends before). The section
#: between is removed; everything else stays byte for byte.
SECTION_CUTS: Final[dict[str, tuple[str, str]]] = {
    "J98-1004": ("## Appendix A: Singular Value Decomposition", "\n---\n\n## Footnotes"),
}

#: A LaTeX formula as the converter writes it: ``$$ ... $$`` blocks first, then inline ``$ ... $``.
_DISPLAY_MATH: Final[re.Pattern[str]] = re.compile(r"\$\$.*?\$\$", re.S)
_INLINE_MATH: Final[re.Pattern[str]] = re.compile(r"\$[^$\n]+?\$")


class CapMarkdownError(RuntimeError):
    """A CAP paper's markdown is missing, empty, changed, or links to a picture that is not there."""


@dataclass(frozen=True)
class ImageRef:
    """One picture of a paper, as its link names it and as the file holds it."""

    path: str          # "images/<64 hex>.jpg", relative to the markdown folder, as linked
    sha256: str        # of the file's bytes
    n_bytes: int
    media_type: str
    alt: str           # the link's alt text ("Table 1", or "" for most figures)


@dataclass(frozen=True)
class PaperMarkdown:
    """One paper's document: the markdown after the declared cut, its picture links kept."""

    paper: str
    text: str
    images: tuple[ImageRef, ...]   # in reading order, one per link

    @property
    def length(self) -> int:
        return markdown_length(self.text)


def strip_image_links(text: str) -> str:
    """The text with every picture link replaced by a space."""
    return IMAGE_LINK.sub(" ", text)


def markdown_length(text: str) -> int:
    """A markdown document's length: picture links removed, every whitespace run one character."""
    return len(flat(strip_image_links(text)))


def _sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with open(path, "rb") as handle:
        for chunk in iter(lambda: handle.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _file_shas(root: Path) -> dict[str, str]:
    """``{relative path: sha256}`` for every file under ``root``, in path order."""
    paths = sorted((p for p in root.rglob("*") if p.is_file()), key=lambda p: p.relative_to(root).as_posix())
    return {p.relative_to(root).as_posix(): _sha256_file(p) for p in paths}


def _digest_of(shas: dict[str, str]) -> str:
    digest = hashlib.sha256()
    for rel, sha in shas.items():
        digest.update(f"{rel}\x1f{sha}\n".encode("utf-8"))
    return digest.hexdigest()


def store_digest(root: Path | str) -> str:
    """The quantity ``MARKDOWN_DIGEST`` pins, over every file under ``root``."""
    return _digest_of(_file_shas(Path(root)))


@lru_cache(maxsize=1)
def pinned_files() -> dict[str, str]:
    """``{relative path: sha256}`` of the pinned conversion, from ``PINNED_FILES``; refused unless it hashes to
    ``MARKDOWN_DIGEST``."""
    import json

    rows = [json.loads(line) for line in PINNED_FILES.read_text(encoding="utf-8").splitlines() if line.strip()]
    shas = {row["path"]: row["sha256"] for row in sorted(rows, key=lambda row: row["path"])}
    if len(shas) != len(rows) or _digest_of(shas) != MARKDOWN_DIGEST:
        raise CapMarkdownError(f"{PINNED_FILES} is not the pinned conversion's file list (it does not hash to "
                               f"{MARKDOWN_DIGEST})")
    return shas


@lru_cache(maxsize=8)
def _verify_root(root: str) -> None:
    """Stop unless ``root`` holds the pinned conversion: all of it, or part of it with every file byte-identical to
    the pinned one and nothing else. Cached per folder per process."""
    path = Path(root)
    if not path.is_dir():
        raise CapMarkdownError(
            f"{path} not found: CAP's markdown is not in this repository. Copy the converted folder "
            f"there (the .md files and images/) before running anything on a CAP row; nothing is "
            f"converted here.")
    present = _file_shas(path)
    got = _digest_of(present)
    if got == MARKDOWN_DIGEST:
        return
    pinned = pinned_files()
    added = sorted(rel for rel in present if rel not in pinned)
    changed = sorted(rel for rel, sha in present.items() if rel in pinned and pinned[rel] != sha)
    if present and not added and not changed:
        return                        # part of the pinned conversion, every file present unchanged
    raise CapMarkdownError(
        f"{path} is not the conversions of 6-7 October 2026 (digest {got}, expected "
        f"{MARKDOWN_DIGEST}; files not in the conversion: {added[:3]}, changed files: {changed[:3]}). CAP's "
        f"evidence would change under every run — stop. A new conversion is new evidence: re-pin it "
        f"deliberately, with fresh caches.")


def apply_cut(paper: str, text: str) -> str:
    """``text`` with the paper's declared section removed (``SECTION_CUTS``); unchanged otherwise."""
    if paper not in SECTION_CUTS:
        return text
    start_heading, end_marker = SECTION_CUTS[paper]
    start, end = text.find(start_heading), text.find(end_marker)
    if start < 0 or end < 0 or end < start:
        raise CapMarkdownError(f"{paper}: the declared cut ({start_heading!r} .. {end_marker!r}) no "
                               "longer fits its file — the conversion changed")
    return text[:start].rstrip("\n") + "\n" + text[end:]


def _images_in(text: str, root: Path, where: str) -> tuple[ImageRef, ...]:
    links = _ANY_IMAGE_LINK.findall(text)
    strict = IMAGE_LINK.findall(text)
    if len(links) != len(strict):
        odd = [link for link in links if not IMAGE_LINK.fullmatch(link)]
        raise CapMarkdownError(f"{where}: {len(odd)} picture link(s) not of the converter's form, e.g. "
                               f"{odd[:2]} — sent as text they would be a path the model cannot open")
    out = []
    for alt, rel, _ in strict:
        path = root / rel
        if not path.is_file():
            raise CapMarkdownError(f"{where}: picture {rel} is not in {root} — no document, no call")
        out.append(ImageRef(path=rel, sha256=_sha256_file(path), n_bytes=path.stat().st_size,
                            media_type=MEDIA_TYPE, alt=alt))
    return tuple(out)


def load_paper(paper: str, root: Path | str = DEFAULT_MARKDOWN_DIR, *, verify: bool = True) -> PaperMarkdown:
    """One paper's document. ``verify`` checks the whole folder against ``MARKDOWN_DIGEST`` first
    (once per folder per process).

    Raises:
        CapMarkdownError: the folder is not the pinned conversion; the paper's file is missing or
            empty; a picture link has another form or points at no file.
    """
    root = Path(root)
    if verify:
        _verify_root(str(root.resolve()))
    path = root / f"{paper}.md"
    if not path.is_file():
        raise CapMarkdownError(f"{paper}: no markdown at {path} — no document, no call")
    raw = path.read_text(encoding="utf-8")
    if not raw.strip():
        raise CapMarkdownError(f"{paper}: its markdown at {path} is empty — no document, no call")
    text = apply_cut(paper, raw)
    return PaperMarkdown(paper=paper, text=text, images=_images_in(text, root, paper))


def load_all(root: Path | str = DEFAULT_MARKDOWN_DIR) -> dict[str, PaperMarkdown]:
    """Every paper in the folder, keyed by its ACL Anthology ID, after ``check_store``."""
    root = Path(root)
    _verify_root(str(root.resolve()))
    papers = {p.stem: load_paper(p.stem, root, verify=False) for p in sorted(root.glob("*.md"))}
    check_store(papers, root)
    return papers


def _reference_headings(text: str) -> list[str]:
    return [line for line in text.splitlines() if REFS_HEADING.match(line.lstrip("#").strip())]


def spaced_letters_outside_formulas(text: str) -> int:
    """Words broken into spaced single letters (the CAP audit's sign of a misread scan), counted
    outside LaTeX formulas: the converter writes formulas with spaced letters (``d i a g``)."""
    without = _INLINE_MATH.sub(" ", _DISPLAY_MATH.sub(" ", text))
    return len(SPACED_LETTERS.findall(without))


def check_store(papers: dict[str, PaperMarkdown], root: Path | str = DEFAULT_MARKDOWN_DIR) -> None:
    """What this module asserts about the conversion, each measured on 6-7 October 2026."""
    root = Path(root)
    if len(papers) != EXPECTED_PAPERS:
        raise CapMarkdownError(f"{len(papers)} papers in {root}, expected {EXPECTED_PAPERS}")
    linked = [img.path for p in papers.values() for img in p.images]
    on_disk = sorted(f"{IMAGES_SUBDIR}/{p.name}" for p in (root / IMAGES_SUBDIR).iterdir() if p.is_file())
    if len(linked) != EXPECTED_IMAGES or sorted(linked) != on_disk or len(set(linked)) != len(linked):
        raise CapMarkdownError(f"{len(linked)} picture links over {len(set(linked))} files, {len(on_disk)} "
                               f"files on disk: every picture must be linked exactly once "
                               f"(expected {EXPECTED_IMAGES})")
    without = {k for k, p in papers.items() if not p.images}
    if without != PAPERS_WITHOUT_PICTURES:
        raise CapMarkdownError(f"papers without a single picture: {sorted(without)}, expected "
                               f"{sorted(PAPERS_WITHOUT_PICTURES)}: the conversion changed")
    refs = {k: _reference_headings(p.text) for k, p in papers.items()}
    if any(refs.values()):
        raise CapMarkdownError(f"a reference-list heading remains: {[k for k, v in refs.items() if v][:5]}")
    for paper, (heading, _) in SECTION_CUTS.items():
        if heading in papers[paper].text:
            raise CapMarkdownError(f"{paper}: the section {heading!r} was not removed")
    headings = [(k, line) for k, p in papers.items() for line in p.text.splitlines()
                if line.lstrip("#").strip().lower().startswith(("appendix", "appendices"))
                and line.lstrip().startswith("#")]
    if headings:
        raise CapMarkdownError(f"an appendix heading remains: {headings[:3]}")
