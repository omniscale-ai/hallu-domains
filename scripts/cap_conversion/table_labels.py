#!/usr/bin/env python
"""
table_labels.py — bookkeeping for Claude's descriptions of table pictures.

Tables are kept as pictures (mineru -t false), so an AI searching a converted
paper finds nothing inside them. Claude looks at each picture and writes a
short description (.claude/workflows/label-tables.js); md_repair.py
--table-labels then puts it under the table. This script is the deterministic
part around that step: it hands out the work and stores the result, so the
agent never reads the large content_list.json and never hand-writes the file.

Standard library only — any Python 3.10+ runs it.

  # tables that still need a description, as JSON (one entry per paper)
  python tools/table_labels.py list MinerU/output
  python tools/table_labels.py list MinerU/output --dirs     # only the paper folders

  # store descriptions for one paper (JSON in a file, or '-' for stdin)
  python tools/table_labels.py save "MinerU/output/<paper>/auto" new.json --model opus

  input: {"tables": [{"image": "images/<file>.jpg", "table": "Table 3", "description": "..."}]}
         ("table" is optional: the real table number, when MinerU's caption grouping is wrong)

The result is <paper>_table_labels.json beside <paper>_content_list.json. New
descriptions are merged in, so a re-run only fills in what is missing. 'save'
exits 1 while an entry was rejected or any of the paper's tables is still
undescribed, so an agent can tell "done" from "not done".
"""
from __future__ import annotations

import argparse
import collections
import json
import os
import pathlib
import re
import sys

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))
from md_repair import (  # noqa: E402  (same folder, stdlib-only import)
    TABLE_NAME_RE, is_table_picture, table_captions, table_footnotes, table_name)

SUFFIX = "_content_list.json"
# A bare table number, as a describer might write it: "3", "A.1", "IV".
TABLE_NUMBER_RE = re.compile(r"(?:[A-Z]\.?)?\d+(?:\.\d+)*[a-z]?|[IVXLC]+")


def content_lists(paths: list[str]) -> tuple[list[pathlib.Path], list[str]]:
    """Each *_content_list.json under the given paths, once; and the paths holding none."""
    found: list[pathlib.Path] = []
    missing: list[str] = []
    for raw in paths:
        p = pathlib.Path(raw)
        if p.is_file() and p.name.endswith(SUFFIX):
            hits = [p]
        elif p.is_dir():
            hits = sorted(p.rglob(f"*{SUFFIX}"))
        else:
            hits = []
        if not hits:
            missing.append(raw)
        found.extend(hits)
    return list(dict.fromkeys(c.resolve() for c in found)), missing


def labels_path(cl: pathlib.Path) -> pathlib.Path:
    return cl.with_name(cl.name[: -len(SUFFIX)] + "_table_labels.json")


def paper_tables(cl: pathlib.Path) -> list[dict]:
    """The paper's table pictures, in reading order (incl. tables MinerU classed as figures)."""
    tables = []
    for el in json.loads(cl.read_text(encoding="utf-8")):
        if is_table_picture(el) and el.get("img_path"):
            tables.append({
                "image": el["img_path"],
                "path": (cl.parent / el["img_path"]).resolve().as_posix(),
                "name": table_name(el),
                "page": el.get("page_idx", 0) + 1,
                "caption": " ".join(table_captions(el)),
                "footnote": " ".join(table_footnotes(el)),
            })
    return tables


def read_labels(path: pathlib.Path) -> dict[str, dict]:
    """Stored entries, keyed by image file name."""
    if not path.exists():
        return {}
    try:
        data = json.loads(path.read_text(encoding="utf-8-sig"))
    except json.JSONDecodeError as e:
        sys.exit(f"error: {path} is not valid JSON ({e}) — fix or delete it")
    if not isinstance(data, dict) or not isinstance(data.get("tables", []), list):
        sys.exit(f'error: {path} is not a labels file (expected {{"tables": [...]}}) — fix or delete it')
    return {pathlib.PurePosixPath(str(t["image"])).name: t
            for t in data.get("tables", []) if isinstance(t, dict) and t.get("image")}


def clean_name(raw: object) -> str | None:
    """'Table 3' (or 'Figure 9') from what a describer wrote: '' when nothing, None when unusable."""
    name = " ".join(re.sub(r"[\[\]*_`<>|]", "", str(raw or "")).split())[:40]
    name = re.sub(r"^table\b", "Table", name, flags=re.I)
    if not name:
        return ""
    # MinerU sometimes crops a figure as a table; the describer then names it as the figure.
    if m := re.fullmatch(r"(?:Figure|Fig\.?)\s*((?:[A-Z]\.?)?\d+[a-z]?)", name, flags=re.I):
        return f"Figure {m.group(1)}"
    if TABLE_NUMBER_RE.fullmatch(name):
        return f"Table {name}"
    if m := TABLE_NAME_RE.match(name):
        return m.group(1)
    if re.fullmatch(r"Table on page \d+", name):
        return name
    return None


def cmd_list(args: argparse.Namespace) -> int:
    cls, missing = content_lists(args.paths)
    for m in missing:
        print(f"error: {m}: no *{SUFFIX} found", file=sys.stderr)
    work, total = [], 0
    for cl in cls:
        have = read_labels(labels_path(cl))
        todo = [
            t for t in paper_tables(cl)
            if args.all or not have.get(pathlib.PurePosixPath(t["image"]).name, {}).get("description")
        ]
        if todo:
            total += len(todo)
            work.append({"paper": cl.name[: -len(SUFFIX)], "dir": cl.parent.as_posix(), "tables": todo})
    print(json.dumps([w["dir"] for w in work] if args.dirs else work, indent=1, ensure_ascii=False))
    print(f"{len(work)} paper(s), {total} table(s) to describe", file=sys.stderr)
    return 2 if missing else 0


def cmd_save(args: argparse.Namespace) -> int:
    cls, _ = content_lists([args.dir])          # the same lookup as 'list'
    if len(cls) != 1:
        sys.exit(f"error: expected one *{SUFFIX} under {args.dir}, found {len(cls)}")
    cl = cls[0]
    known = {pathlib.PurePosixPath(t["image"]).name: t for t in paper_tables(cl)}

    raw = sys.stdin.buffer.read() if args.file == "-" else pathlib.Path(args.file).read_bytes()
    try:
        data = json.loads(raw.decode("utf-8-sig"))
    except (UnicodeDecodeError, json.JSONDecodeError) as e:
        sys.exit(f"error: input is not valid JSON ({e}) — nothing saved")
    items = data.get("tables") if isinstance(data, dict) else data
    if not isinstance(items, list):
        sys.exit('error: expected {"tables": [{"image": ..., "description": ...}]} — nothing saved')

    def key_of(it: object) -> str | None:
        if not isinstance(it, dict):
            return None
        return pathlib.PurePosixPath(str(it.get("image", "")).replace("\\", "/")).name
    counts = collections.Counter(key_of(it) for it in items)

    path = labels_path(cl)
    have = read_labels(path)
    saved, problems, reported = 0, [], set()
    for it in items:
        key = key_of(it)
        if key is None:
            problems.append(f"not an object: {str(it)[:60]!r}")
            continue
        if key not in known:
            problems.append(f"unknown image {it.get('image')!r} — use the paths 'list' printed")
            continue
        t = known[key]
        if counts[key] > 1:                     # which of the copies is meant? save none
            if key not in reported:
                problems.append(f"{t['image']} appears {counts[key]} times — none of them saved")
                reported.add(key)
            continue
        desc = it.get("description")
        if not isinstance(desc, str) or not desc.strip():
            problems.append(f"missing or empty description for {t['image']}")
            continue
        name = clean_name(it.get("table"))
        if name is None:
            problems.append(f"\"table\" for {t['image']} should look like \"Table 3\" (or \"Figure 9\" for a "
                            f"figure), got {it.get('table')!r}")
            continue
        entry = {"image": t["image"],
                 # A corrected name survives a later save that leaves "table" out.
                 "table": name or have.get(key, {}).get("table") or t["name"],
                 "page": t["page"], "model": args.model, "description": " ".join(desc.split())}
        try:
            json.dumps(entry, ensure_ascii=False).encode("utf-8")
        except UnicodeEncodeError:
            problems.append(f"description for {t['image']} holds characters that cannot be saved")
            continue
        have[key] = entry
        saved += 1

    if saved:
        # Paper order first; entries for pictures no longer in the paper are kept at the end.
        ordered = [have[k] for k in known if k in have] + [v for k, v in have.items() if k not in known]
        tmp = path.with_name(path.name + ".tmp")
        tmp.write_text(json.dumps({"tables": ordered}, indent=1, ensure_ascii=False) + "\n", encoding="utf-8")
        os.replace(tmp, path)
    left = [t["image"] for k, t in known.items() if not have.get(k, {}).get("description")]
    print(f"saved {saved} description(s) to {path.name}; {len(left)} table(s) in this paper still undescribed")
    for p in problems:
        print(f"  !! {p}")
    if left:
        print(f"  !! still undescribed: {', '.join(left)}")
    if args.delete_input and not problems and args.file != "-":
        pathlib.Path(args.file).unlink(missing_ok=True)
    return 1 if problems or left else 0


def main() -> int:
    for stream in (sys.stdout, sys.stderr):        # captions carry α, ≤, ✓ …
        if hasattr(stream, "reconfigure"):
            stream.reconfigure(encoding="utf-8")
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    ls = sub.add_parser("list", help="tables that still need a description")
    ls.add_argument("paths", nargs="+", help="output folders, paper folders or *_content_list.json files")
    ls.add_argument("--dirs", action="store_true", help="print only the paper folders")
    ls.add_argument("--all", action="store_true", help="include tables already described")
    sv = sub.add_parser("save", help="store descriptions for one paper")
    sv.add_argument("dir", help="the paper's folder, or any folder holding exactly one *_content_list.json")
    sv.add_argument("file", help="JSON file with the descriptions, or '-' for stdin")
    sv.add_argument("--model", default="unspecified", help="which model wrote them, recorded per table")
    sv.add_argument("--delete-input", action="store_true",
                    help="delete FILE once every entry in it was saved")
    args = ap.parse_args()
    return cmd_list(args) if args.cmd == "list" else cmd_save(args)


if __name__ == "__main__":
    sys.exit(main())
