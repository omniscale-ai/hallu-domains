"""Upload the MVKG trial's 20 PDFs into MVKG collection 20 ("Test") through MVKG's MCP endpoint.

The trial's PDFs are articles 5678-5697. Run again, it uploads nothing: every document is in the collection.

Reads the pick (results/subsets/mvkg_trial_10_10.jsonl) and the PDF manifest (data/mvkg/pdf_manifest.jsonl), checks each
PDF's sha256 against the manifest, skips a document whose file name is already an article title in the collection
or already in the record, uploads the rest one by one, and appends each answer to data/mvkg/mvkg_trial_uploads.jsonl
as it arrives. The API key is read from ~/.claude.json (the Claude Code MCP config) and never printed.

Never upload through a chat assistant's MCP tool instead: the PDF's base64 would pass through the model (about a million
tokens for one CAP paper).

    python -m scripts.mvkg_upload_trial --dry-run   # the plan; no call but the read-only listing
    python -m scripts.mvkg_upload_trial --only 1    # upload the first one still missing
    python -m scripts.mvkg_upload_trial             # upload every one still missing
"""
from __future__ import annotations

import argparse
import base64
import datetime as dt
import hashlib
import json
import re
import sys
import time
from pathlib import Path

import requests

REPO = Path(__file__).resolve().parents[1]
PICK = REPO / "results" / "subsets" / "mvkg_trial_10_10.jsonl"
MANIFEST = REPO / "data" / "mvkg" / "pdf_manifest.jsonl"
RECORD = REPO / "data" / "mvkg" / "mvkg_trial_uploads.jsonl"
COLLECTION_ID = 20


class Mcp:
    def __init__(self) -> None:
        cfg = json.loads((Path.home() / ".claude.json").read_text(encoding="utf-8"))["mcpServers"]["mvkg"]
        self.url = cfg["url"]
        self.headers = {**cfg["headers"], "Content-Type": "application/json",
                        "Accept": "application/json, text/event-stream"}
        self.next_id = 0
        init = self.rpc("initialize", {"protocolVersion": "2024-11-05", "capabilities": {},
                                       "clientInfo": {"name": "mvkg-trial-upload", "version": "1"}})
        self.server = init.get("serverInfo", {})
        self.notify("notifications/initialized")
        self.tools = {t["name"]: t for t in self.rpc("tools/list", {}).get("tools", [])}

    def _post(self, payload: dict, timeout: float) -> requests.Response:
        resp = requests.post(self.url, headers=self.headers, json=payload, timeout=timeout)
        if "mcp-session-id" in resp.headers:
            self.headers["Mcp-Session-Id"] = resp.headers["mcp-session-id"]
        if resp.status_code >= 400:
            raise RuntimeError(f"HTTP {resp.status_code}: {resp.text[:300]}")
        return resp

    def notify(self, method: str) -> None:
        self._post({"jsonrpc": "2.0", "method": method}, 60)

    def rpc(self, method: str, params: dict, timeout: float = 120) -> dict:
        self.next_id += 1
        resp = self._post({"jsonrpc": "2.0", "id": self.next_id, "method": method, "params": params}, timeout)
        if "text/event-stream" in resp.headers.get("content-type", ""):
            messages = [json.loads(line[5:]) for line in resp.text.splitlines() if line.startswith("data:")]
            msg = next(m for m in reversed(messages) if m.get("id") == self.next_id)
        else:
            msg = resp.json()
        if "error" in msg:
            raise RuntimeError(f"{method}: {msg['error']}")
        return msg["result"]

    def call(self, suffix: str, arguments: dict, timeout: float = 120):
        name = next(n for n in self.tools if n.replace(".", "_").endswith(suffix))
        result = self.rpc("tools/call", {"name": name, "arguments": arguments}, timeout)
        text = "".join(c.get("text", "") for c in result.get("content", []) if c.get("type") == "text")
        if result.get("isError"):
            raise RuntimeError(f"{name}: {text[:300]}")
        if isinstance(result.get("structuredContent"), dict):
            return result["structuredContent"]
        try:
            return json.loads(text)
        except json.JSONDecodeError:
            return {"text": text}


def article_id_of(body) -> int | None:
    """MVKG answers an upload with the text "Uploaded article <id>"."""
    if isinstance(body, dict):
        if isinstance(body.get("id"), int) or isinstance(body.get("article_id"), int):
            return body.get("id") or body.get("article_id")
        found = re.search(r"Uploaded article (\d+)", body.get("text", ""))
        return int(found.group(1)) if found else None
    return None


def collection_titles(mcp: Mcp) -> dict[str, int]:
    titles: dict[str, int] = {}
    page = 1
    while True:
        body = mcp.call("articles_list", {"collection_id": COLLECTION_ID, "page": page, "page_size": 200})
        for item in body["items"]:
            titles[item["title"]] = item["id"]
        if page >= body.get("pages", 1):
            return titles
        page += 1


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--dry-run", action="store_true")
    ap.add_argument("--only", type=int, default=None)
    args = ap.parse_args()
    pick = [json.loads(l) for l in PICK.read_text(encoding="utf-8").splitlines() if l.strip()]
    manifest = {r["pdf_path"]: r for r in
                (json.loads(l) for l in MANIFEST.read_text(encoding="utf-8").splitlines() if l.strip())}
    recorded = {}
    if RECORD.exists():
        recorded = {r["doc"]: r for r in (json.loads(l) for l in RECORD.read_text(encoding="utf-8").splitlines()
                                          if l.strip())}
    plan = []
    for row in pick:
        m = manifest[row["pdf_path"]]
        path = REPO / row["pdf_path"]
        data = path.read_bytes()
        if hashlib.sha256(data).hexdigest() != m["pdf_sha256"]:
            raise SystemExit(f"{path}: sha256 differs from the manifest")
        if m["evidence_sha256"] != row["evidence_sha256"]:
            raise SystemExit(f"{path}: not the pick's document")
        plan.append((row, m, path, data))
    if len(plan) != 20 or len({m["doc"] for _, m, _, _ in plan}) != 20:
        raise SystemExit("the pick does not name 20 different documents")
    mcp = Mcp()
    print(f"server {mcp.server.get('name')} {mcp.server.get('version')}; {len(mcp.tools)} tools")
    titles = collection_titles(mcp)
    print(f"collection {COLLECTION_ID} holds {len(titles)} article(s): {titles}")
    todo = []
    for row, m, path, data in plan:
        state = ("already recorded" if m["doc"] in recorded else
                 "already in the collection" if m["doc"] in titles else "to upload")
        print(f"  {m['doc']:24s} {row['half']:17s} {row['source']:9s} {len(data):>9,} bytes  {state}")
        if state == "to upload":
            todo.append((row, m, path, data))
    if args.dry_run:
        print(f"--dry-run: {len(todo)} to upload, nothing sent")
        return 0
    if args.only is not None:
        todo = todo[: args.only]
    for row, m, path, data in todo:
        started = dt.datetime.now(dt.timezone.utc).isoformat(timespec="seconds")
        body = mcp.call("articles_upload_pdf", {"filename": path.name, "collection_id": COLLECTION_ID,
                                                 "base64_content": base64.b64encode(data).decode("ascii")},
                        timeout=600)
        article_id = article_id_of(body)
        rec = {"doc": m["doc"], "item_id": row["item_id"], "half": row["half"], "source": row["source"],
               "pdf_path": row["pdf_path"], "pdf_sha256": m["pdf_sha256"], "mvkg_collection_id": COLLECTION_ID,
               "mvkg_article_id": article_id, "uploaded_utc": started,
               "answer": body if isinstance(body, dict) else str(body)[:500]}
        with RECORD.open("a", encoding="utf-8") as fh:
            fh.write(json.dumps(rec, ensure_ascii=False, sort_keys=True) + "\n")
        print(f"  uploaded {m['doc']:24s} -> article {article_id}   answer: {json.dumps(body)[:200]}")
        time.sleep(2)
    return 0


if __name__ == "__main__":
    sys.exit(main())
