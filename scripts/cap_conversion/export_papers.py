#!/usr/bin/env python
"""
export_papers.py — finish converted papers and collect them in one folder.

For each paper MinerU has converted and the label-tables workflow has described, this runs
md_repair.py and copies the finished Markdown into one flat folder, named exactly like the source
PDF, with every picture it links to in a shared images/ folder beside it. The folder is
self-contained: copy it anywhere and the links still work.

  python tools/export_papers.py MinerU/output --out converted --source path/to/pdfs
  python tools/export_papers.py "MinerU/output/2021.iwcs-1.12/auto" --out converted

  converted/
    2021.iwcs-1.12.md       <- the same name as 2021.iwcs-1.12.pdf
    images/<sha256>.jpg     <- tables and figures of all papers (content-hashed, so names never clash)

Run it with the MinerU venv's python: md_repair's ligature repair needs pypdfium2.

A paper is skipped, never half-exported, when any of its tables still lacks a description (unless
--allow-undescribed), or when --source is given and holds no PDF of the same name with the same
pages and text. (Text, not bytes: MinerU rewrites the PDF it keeps as <name>_origin.pdf.)

A table printed sideways (landscape on a portrait page) is cropped by MinerU as it lies, so its
text runs up the picture. The exported copy of such a picture is turned upright; MinerU's own file
is left as it is. Which pictures are sideways is read from the PDF's text layer.
"""
from __future__ import annotations

import argparse
import collections
import io
import json
import math
import os
import pathlib
import re
import shutil
import subprocess
import sys

HERE = pathlib.Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from table_labels import SUFFIX, content_lists, labels_path, paper_tables, read_labels  # noqa: E402

LINK_RE = re.compile(r"\]\((images/[^)\s]+)\)")
# A picture is turned upright only on strong evidence: this many characters of the PDF's text inside
# its box, and this share of them turned the same way. A figure's few sideways axis labels or row
# labels never qualify (2024.emnlp-main.311: photo grids with 22-26 characters, all sideways).
TURN_MIN_CHARS, TURN_MIN_SHARE = 200, 0.75


def same_document(a: pathlib.Path, b: pathlib.Path) -> bool:
    """Same page count and text layer. MinerU re-saves the PDF, so the bytes always differ."""
    import pypdfium2 as pdfium

    def read(p: pathlib.Path) -> tuple[int, str]:
        doc = pdfium.PdfDocument(str(p))
        try:
            text = "".join(doc[i].get_textpage().get_text_range() for i in range(len(doc)))
            return len(doc), " ".join(text.split())
        finally:
            doc.close()
    return read(a) == read(b)


def sideways_pictures(cl: pathlib.Path, pdf: pathlib.Path) -> dict[str, int]:
    """{"images/<file>": 90 | 180 | 270} for pictures whose text lies turned on the PDF page.

    The angle is PDFium's character angle (clockwise), so turning the picture by the same amount
    counter-clockwise puts its text upright. Pages carrying their own /Rotate are left alone.
    """
    import pypdfium2 as pdfium
    import pypdfium2.raw as pdfium_c

    by_page: dict[int, list[dict]] = collections.defaultdict(list)
    for el in json.loads(cl.read_text(encoding="utf-8")):
        if el.get("img_path") and el.get("bbox"):
            by_page[el.get("page_idx", 0)].append(el)
    turns: dict[str, int] = {}
    doc = pdfium.PdfDocument(str(pdf))
    try:
        for p, els in by_page.items():
            page = doc[p]
            if page.get_rotation():
                continue
            tp, (w, h) = page.get_textpage(), page.get_size()
            chars = []
            for i in range(tp.count_chars()):
                angle = pdfium_c.FPDFText_GetCharAngle(tp.raw, i)
                if angle >= 0:
                    l, b, r, t = tp.get_charbox(i)
                    chars.append(((l + r) / 2, (b + t) / 2, round(math.degrees(angle) / 90) % 4 * 90))
            for el in els:
                x0, y0, x1, y1 = (v / 1000 for v in el["bbox"])    # MinerU: 0-1000 of the page, origin top left
                inside = [a for x, y, a in chars if x0 * w <= x <= x1 * w and (1 - y1) * h <= y <= (1 - y0) * h]
                if len(inside) >= TURN_MIN_CHARS:
                    angle, n = collections.Counter(inside).most_common(1)[0]
                    if angle and n >= TURN_MIN_SHARE * len(inside):
                        turns[el["img_path"]] = angle
    finally:
        doc.close()
    return turns


def upright(img: pathlib.Path, angle: int) -> bytes:
    """The picture turned `angle` degrees counter-clockwise (exact pixel moves), as a JPEG."""
    from PIL import Image

    turn = {90: Image.Transpose.ROTATE_90, 180: Image.Transpose.ROTATE_180, 270: Image.Transpose.ROTATE_270}[angle]
    with Image.open(img) as im:
        buf = io.BytesIO()
        im.transpose(turn).save(buf, format="JPEG", quality=95)
    return buf.getvalue()


def export(cl: pathlib.Path, out: pathlib.Path, source: pathlib.Path | None, allow_undescribed: bool,
           drop_references: bool = False) -> str:
    """Finish one paper and copy it into `out`. Returns a one-line result."""
    stem, auto = cl.name[: -len(SUFFIX)], cl.parent
    origin = auto / f"{stem}_origin.pdf"
    if source is not None:
        src = source / f"{stem}.pdf"
        if not src.is_file():
            return f"SKIP  {stem}: no {stem}.pdf in {source}"
        if origin.is_file() and not same_document(src, origin):
            return f"SKIP  {stem}: {src.name} has different pages or text from the PDF MinerU converted"

    labels = labels_path(cl)
    have = read_labels(labels)
    tables = paper_tables(cl)
    missing = [t for t in tables if not have.get(pathlib.PurePosixPath(t["image"]).name, {}).get("description")]
    if missing and not allow_undescribed:
        return f"SKIP  {stem}: {len(missing)} of {len(tables)} tables have no description yet (run label-tables)"

    repaired = auto / f"{stem}.repaired.md"
    cmd = [sys.executable, str(HERE / "md_repair.py"), str(auto / f"{stem}.md"), "-o", str(repaired),
           "--content-list", str(cl), "--report", str(auto / "repair-report.json")]
    if origin.is_file():
        cmd += ["--pdf", str(origin)]
    if labels.is_file():
        cmd += ["--table-labels", str(labels)]
    if drop_references:
        cmd += ["--drop-references"]
    run = subprocess.run(cmd, capture_output=True, text=True, encoding="utf-8",
                         env={**os.environ, "PYTHONUTF8": "1"})
    if run.returncode != 0:
        return f"FAIL  {stem}: md_repair exited {run.returncode}: {run.stderr.strip()[-300:]}"

    md = repaired.read_text(encoding="utf-8")
    turns = sideways_pictures(cl, origin) if origin.is_file() else {}
    (out / "images").mkdir(parents=True, exist_ok=True)
    for rel in sorted(set(LINK_RE.findall(md))):
        src_img, dst_img = auto / rel, out / rel
        if not src_img.is_file():
            return f"FAIL  {stem}: links to {rel}, which MinerU did not write"
        data = upright(src_img, turns[rel]) if rel in turns else src_img.read_bytes()
        if dst_img.exists():
            have = dst_img.read_bytes()
            # MinerU's own (sideways) copy from an earlier export is replaced; anything else is a clash
            if have != data and not (rel in turns and have == src_img.read_bytes()):
                return f"FAIL  {stem}: {rel} already exists in {out} with different content"
            if have == data:
                continue
        dst_img.write_bytes(data)
    shutil.copy2(repaired, out / f"{stem}.md")
    pics = len(set(LINK_RE.findall(md)))
    refs = ""
    if drop_references:
        rs = json.loads((auto / "repair-report.json").read_text(encoding="utf-8")).get("references", {})
        refs = {"dropped": f", {rs.get('dropped')} references removed",
                "kept": ", REFERENCES KEPT: text under the heading isn't all references — check by hand",
                }.get(rs.get("status"), ", no References heading — nothing removed")
    turned = sum(1 for rel in set(LINK_RE.findall(md)) if rel in turns)
    turned = f", {turned} sideways picture(s) turned upright" if turned else ""
    return f"OK    {stem}.md  ({len(md):,} chars, {len(tables)} tables described, {pics} pictures{turned}{refs})"


def main() -> int:
    for stream in (sys.stdout, sys.stderr):
        if hasattr(stream, "reconfigure"):
            stream.reconfigure(encoding="utf-8")
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("paths", nargs="+", help="MinerU output folders, paper folders or *_content_list.json files")
    ap.add_argument("--out", type=pathlib.Path, required=True, help="the one folder the finished papers go into")
    ap.add_argument("--source", type=pathlib.Path,
                    help="folder of the original PDFs: each export must have a PDF of the same name and text there")
    ap.add_argument("--allow-undescribed", action="store_true", help="export papers whose tables lack descriptions")
    ap.add_argument("--drop-references", action="store_true",
                    help="remove the reference list at the end (the CAP PDFs are cut to their main text)")
    args = ap.parse_args()
    try:
        import pypdfium2  # noqa: F401  (md_repair needs it for ligature repair)
    except ImportError:
        sys.exit("error: run this with the MinerU venv's python, e.g. <mineru venv>/Scripts/python.exe")

    cls, unmatched = content_lists(args.paths)
    for m in unmatched:
        print(f"error: {m}: no *{SUFFIX} found", file=sys.stderr)
    stems = [c.name[: -len(SUFFIX)] for c in cls]
    clashes = {s for s in stems if stems.count(s) > 1}
    if clashes:
        sys.exit(f"error: several converted papers share a name, which one folder cannot hold: {sorted(clashes)}")

    args.out.mkdir(parents=True, exist_ok=True)
    results = [export(cl, args.out, args.source, args.allow_undescribed, args.drop_references) for cl in cls]
    for r in results:
        print(r)
    ok = sum(r.startswith("OK") for r in results)
    print(f"\n{ok} of {len(results)} paper(s) exported to {args.out}")
    return 0 if ok == len(results) and not unmatched else 1


if __name__ == "__main__":
    sys.exit(main())
