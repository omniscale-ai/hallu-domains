"""Upload every research-paper PDF of the big pilot's MVKG package into MVKG collection 20, so MVKG extracts it
(TRIVIA+'s general documents leave the MVKG work; none of them is ever uploaded by this script).

The plan is the PDF manifest's ``research_paper`` rows (51: CAP 20, CovidQA 23, MSumBench 8), each PDF checked against
the manifest's sha256 and its check. A document already in the trial's upload record (data/mvkg/mvkg_trial_uploads.jsonl),
in this script's own record, or whose name is an article title in the collection is skipped. The rest go up one by one
through scripts.mvkg_upload_trial's MCP client (the key read from ~/.claude.json, never printed), each answer appended
to data/mvkg/mvkg_research_uploads.jsonl as it arrives, in the trial record's format, so that
``python -m src.mvkg map-uploads data/mvkg/mvkg_research_uploads.jsonl`` can map them. The first error stops it; run
it again to resume.

    python -m scripts.mvkg_upload_research --dry-run   # the plan; no call but the read-only listing
    python -m scripts.mvkg_upload_research --only 1    # upload the first one still missing
    python -m scripts.mvkg_upload_research             # upload every one still missing
"""
from __future__ import annotations

import argparse
import base64
import datetime as dt
import hashlib
import json
import sys
import time
from collections import Counter

from scripts.mvkg_upload_trial import (COLLECTION_ID, MANIFEST, RECORD as TRIAL_RECORD, REPO, Mcp, article_id_of,
                                       collection_titles)

RECORD = REPO / "data" / "mvkg" / "mvkg_research_uploads.jsonl"
SCIENCE_HALF = "research_paper"
SCIENCE_DIR = "data/mvkg/pdfs/research_papers/"
EXPECTED = {"cap": 20, "covidqa": 23, "msumbench": 8}


def is_science(m: dict) -> bool:
    """A research-paper document: all three marks must agree, or the row is never uploaded."""
    return (m.get("half") == SCIENCE_HALF and m.get("source") in EXPECTED
            and str(m.get("pdf_path", "")).startswith(SCIENCE_DIR))


def read_jsonl(path) -> list[dict]:
    if not path.exists():
        return []
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--dry-run", action="store_true")
    ap.add_argument("--only", type=int, default=None)
    args = ap.parse_args()
    manifest = read_jsonl(MANIFEST)
    science = [m for m in manifest if m.get("half") == SCIENCE_HALF]
    mixed = [m["doc"] for m in manifest if (m.get("half") == SCIENCE_HALF) != is_science(m)
             or (m.get("half") != SCIENCE_HALF and SCIENCE_DIR in str(m.get("pdf_path", "")))]
    if mixed:
        raise SystemExit(f"the manifest's marks disagree on {mixed}: nothing uploaded")
    if dict(Counter(m["source"] for m in science)) != EXPECTED:
        raise SystemExit(f"the manifest's research papers are {dict(Counter(m['source'] for m in science))}, "
                         f"not {EXPECTED}: nothing uploaded")
    plan = []
    for m in science:
        path = REPO / m["pdf_path"]
        data = path.read_bytes()
        if hashlib.sha256(data).hexdigest() != m["pdf_sha256"] or m.get("check_passed") is not True:
            raise SystemExit(f"{path}: not the manifest's checked PDF: nothing uploaded")
        plan.append((m, path, data))
    done = {r["doc"] for r in read_jsonl(TRIAL_RECORD) + read_jsonl(RECORD)}
    mcp = Mcp()
    print(f"server {mcp.server.get('name')} {mcp.server.get('version')}; {len(mcp.tools)} tools")
    titles = collection_titles(mcp)
    print(f"collection {COLLECTION_ID} holds {len(titles)} article(s)")
    todo = []
    for m, path, data in plan:
        state = ("already uploaded" if m["doc"] in done else
                 "already in the collection" if m["doc"] in titles else "to upload")
        print(f"  {m['doc']:26s} {m['source']:9s} {len(data):>10,} bytes  {state}")
        if state == "to upload":
            todo.append((m, path, data))
    print(f"{len(plan)} research-paper PDFs: {len(plan) - len(todo)} already there, {len(todo)} to upload "
          f"({sum(len(d) for _, _, d in todo):,} bytes); TRIVIA+ general PDFs: none, by construction")
    if args.dry_run:
        print("--dry-run: nothing sent")
        return 0
    if args.only is not None:
        todo = todo[: args.only]
    for n, (m, path, data) in enumerate(todo, 1):
        if not is_science(m):  # the plan holds research papers only; checked again right before sending
            raise SystemExit(f"{m['doc']} is not a research paper: stopped")
        started = dt.datetime.now(dt.timezone.utc).isoformat(timespec="seconds")
        body = mcp.call("articles_upload_pdf", {"filename": path.name, "collection_id": COLLECTION_ID,
                                                 "base64_content": base64.b64encode(data).decode("ascii")},
                        timeout=600)
        article_id = article_id_of(body)
        rec = {"doc": m["doc"], "item_id": m["item_ids"][0], "half": m["half"], "source": m["source"],
               "pdf_path": m["pdf_path"], "pdf_sha256": m["pdf_sha256"], "mvkg_collection_id": COLLECTION_ID,
               "mvkg_article_id": article_id, "uploaded_utc": started,
               "answer": body if isinstance(body, dict) else str(body)[:500]}
        with RECORD.open("a", encoding="utf-8") as fh:
            fh.write(json.dumps(rec, ensure_ascii=False, sort_keys=True) + "\n")
        print(f"  [{n}/{len(todo)}] uploaded {m['doc']:26s} -> article {article_id}   answer: {json.dumps(body)[:120]}")
        if article_id is None:
            raise SystemExit(f"{m['doc']}: MVKG's answer names no article id: stopped (recorded as is)")
        time.sleep(2)
    return 0


if __name__ == "__main__":
    sys.exit(main())
