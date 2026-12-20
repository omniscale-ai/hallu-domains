"""Condition ``MGN``: the judge reads each statement's document and the MVKG graph of that document.

MVKG (an external knowledge-graph system: its own extraction model, Qwen3.5-397B, on its own server) extracts a
graph from each uploaded PDF. This module carries that graph to our usual judge, one call per statement:

    python -m src.mvkg status                                # MVKG's extraction status beside what is mapped/frozen
    python -m src.mvkg map-uploads                           # map the uploaded trial documents (upload record)
    python -m src.mvkg fetch [ids]                           # freeze each completed article's export
    python -m src.mvkg build-store --out results/graphs/graphs_mvkg_<label>.jsonl
    python -m src.mvkg sizes 5674 5675                       # whole export / content fields / trimmed, in chars
    python -m src.mvkg write-prompt [--check]                # condition_mgn_system.txt from AN + the two blocks
    python -m src.mvkg split-pin <pin.jsonl>                 # one pin per big-pilot half, for src.run

1. **Fetch and freeze.** One article's extraction comes from MVKG's MCP endpoint (``articles.get_extraction``),
   authenticated with the API key in ``.env`` (``MVKG_API_KEY``; read from there only, never printed, logged,
   cached or written anywhere). The export is saved unchanged at ``data/mvkg/exports/<article_id>.json``
   (gitignored), with ``<article_id>.meta.json`` beside it (its ``extraction_hash``, ``updated_at``, sha256).
   A saved export is never overwritten: MVKG's copy having changed stops with both hashes named.
2. **Document to article.** :data:`ARTICLE_MAP` maps each document (its ``evidence_sha256``, as the committed
   text digests write it) to one MVKG article. A statement whose document has no mapped article stops the run:
   this condition never judges without a graph.
3. **Trim, for the prompt only** (the saved export stays whole): ``extraction_result[0]``'s top-level fields minus
   :data:`TRIM_DROP` and every empty value, rendered as compact, deterministic JSON (:func:`render_graph`).
4. **The store** ``src.run --condition MGN --mvkg-graphs`` reads: one row per mapped document. Its rendered graph's
   12-hex digest joins the cache key as ``#mg:<hex>``, so a changed graph never gets an old verdict back.

MVKG does not read pictures inside a PDF, so a graph leaves out what tables and figures hold. The judge still
gets CAP's pictures with the document, exactly as in every CAP run (the run path is src.run's own).
Extraction tokens per article are MVKG's own reported figures: :data:`ARTICLE_MAP`'s
``extraction_tokens`` stays null until they arrive and is never estimated.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import logging
import re
import sys
from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Final, Iterable, Mapping

from src.artifacts import configure_console, read_items, sha256_bytes, sha256_file, write_sha256, write_text_retry
from src.graph.prompts import PROMPT_DIR, GraphDocJudgePromptSet

logger = logging.getLogger(__name__)

__all__ = [
    "ARTICLE_MAP", "EXPORTS_DIR", "MVKG_CONDITION", "MVKG_TAG", "TRIM_DROP", "TRIM_SHA",
    "ArticleLink", "ExportChanged", "MvkgError", "MvkgGraph", "MvkgStore",
    "article_statuses", "build_store", "cached_through", "freeze_completed", "freeze_export", "graphs_for",
    "judge_request",
    "load_mvkg_judge_prompts", "map_from_uploads", "prediction_extras", "write_article_map",
    "provenance", "read_article_map", "render_graph", "score_cache_item_id", "trim_extraction",
]

#: The prompt condition: AN's (the lenient + list prompt's) judge with the MVKG graph beside the document. ``N``
#: as in AN / ARN / ACN / BRN: built on the lenient + list prompt, and there is no original-prompt version.
MVKG_CONDITION: Final[str] = "MGN"

# ── MVKG's endpoint ─────────────────────────────────────────────────────────────────────────────────────
API_KEY_ENV: Final[str] = "MVKG_API_KEY"
API_KEY_PREFIX: Final[str] = "mkp_"
#: Required, in ``.env``: the MVKG server's address (``http://<host>:<port>``). Not a credential.
BASE_URL_ENV: Final[str] = "MVKG_URL"
#: JSON-RPC over HTTP; a Bearer API key (the server's own ``www-authenticate: Bearer realm="mvkg"``).
MCP_PATH: Final[str] = "/api/mcp/v1"
MCP_PROTOCOL_VERSION: Final[str] = "2024-11-05"
EXTRACTION_TOOL: Final[str] = "articles.get_extraction"
#: The keys an export carries, and nothing else is expected at its top level.
EXPORT_KEYS: Final[tuple[str, ...]] = ("article_id", "extraction_result", "extraction_hash", "updated_at")

# ── where things live ───────────────────────────────────────────────────────────────────────────────────
#: Gitignored (``data/*``): MVKG's extraction quotes its document, and a TRIVIA+ document's is a derivative.
EXPORTS_DIR: Final[Path] = Path("data/mvkg/exports")
#: Committed: digests, ids and our own document names, no text (a title only where it is our own name).
ARTICLE_MAP: Final[Path] = Path("items/mvkg_article_map.jsonl")
MAP_FIELDS: Final[frozenset[str]] = frozenset(
    {"evidence_sha256", "article_id", "collection_id", "mvkg_title", "document", "extraction_tokens", "pdf_sha256"})
#: The trial's upload record (written by scripts/mvkg_upload_trial.py) and the PDFs' manifest: gitignored.
TRIAL_UPLOADS: Final[Path] = Path("data/mvkg/mvkg_trial_uploads.jsonl")
PDF_MANIFEST: Final[Path] = Path("data/mvkg/pdf_manifest.jsonl")
#: The collection the API key reaches (named "Hallucination Detection Project Dataset").
DEFAULT_COLLECTION: Final[int] = 20
#: MVKG's article status once its extraction is done; anything else (queued, loading, processing) is not frozen.
COMPLETED: Final[str] = "completed"
#: The store's file name must start with this: ``graphs_*.jsonl`` is a gitignored prefix (it holds quotes).
STORE_PREFIX: Final[str] = "graphs_mvkg_"
#: Where the committed text digests are (the mapping's documents must be benchmark documents).
TEXT_DIGESTS: Final[Path] = Path("items/items_bandmatched_four_text_sha256.jsonl")
#: The two halves' item files a trial pin is split across (``split-pin``): the big pilot's.
BIGPILOT_HALVES: Final[dict[str, Path]] = {
    "scientific": Path("items/items_final_bigpilot_scientific.jsonl"),
    "general": Path("items/items_final_bigpilot_general.jsonl"),
}


class MvkgError(RuntimeError):
    """Anything that stops an MVKG step. Its message never carries a credential."""


class ExportChanged(MvkgError):
    """MVKG's copy of an article differs from the one frozen here: reported, never written over."""


# ═══════════════════════════════════════════════════════════════════════════════════════════════════════
# 1. fetch and freeze
# ═══════════════════════════════════════════════════════════════════════════════════════════════════════
def load_api_key(*, env_file: Path | str = ".env") -> str:
    """The MVKG API key, read from ``.env`` only, never from the process environment.

    Raises without ever showing the value: a missing key names the variable and where to put it; a value that
    is not an MVKG key (``mkp_…``) says so and nothing more."""
    from dotenv import dotenv_values

    path = Path(env_file)
    value = (dotenv_values(path).get(API_KEY_ENV) or "").strip() if path.is_file() else ""
    if not value or value.endswith("REPLACE_ME"):
        raise MvkgError(f"{API_KEY_ENV} is not set in {path}. Add the MVKG API key there as "
                        f"{API_KEY_ENV}={API_KEY_PREFIX}... (see .env.example); it is read from there only and "
                        f"never printed.")
    if not value.startswith(API_KEY_PREFIX):
        raise MvkgError(f"{API_KEY_ENV} in {path} does not look like an MVKG API key (those start with "
                        f"{API_KEY_PREFIX}); its value is not shown.")
    return value


def load_base_url(*, env_file: Path | str = ".env") -> str:
    """The MVKG server's address, read from ``.env`` (``MVKG_URL``). There is no default address."""
    from dotenv import dotenv_values

    path = Path(env_file)
    value = (dotenv_values(path).get(BASE_URL_ENV) or "").strip() if path.is_file() else ""
    if not value or "REPLACE_ME" in value:
        raise MvkgError(f"{BASE_URL_ENV} is not set in {path}. Add the MVKG server's address there as "
                        f"{BASE_URL_ENV}=http://<host>:<port> (see .env.example).")
    return value.rstrip("/")


def _sse_messages(text: str) -> list[tuple[dict[str, Any], str]]:
    """The JSON-RPC messages in a ``text/event-stream`` body, each with its raw JSON text (the event's ``data:``
    lines, joined)."""
    out, data = [], []
    for line in text.splitlines() + [""]:
        if line.startswith("data:"):
            data.append(line[5:].lstrip())
        elif not line.strip() and data:
            raw = "\n".join(data)
            try:
                message = json.loads(raw)
            except json.JSONDecodeError as exc:
                raise MvkgError(f"MVKG sent an event that is not JSON: {exc}") from None
            if isinstance(message, dict):
                out.append((message, raw))
            data = []
    return out


def _body_text(resp: Any) -> str:
    """The response body as UTF-8 text (JSON is UTF-8, RFC 8259): never ``requests``' guessed encoding."""
    content = getattr(resp, "content", None)
    if isinstance(content, (bytes, bytearray)):
        return bytes(content).decode("utf-8")
    return resp.text or ""


def _raw_member(raw: str, key: str, expected: Any) -> str:
    """The exact text MVKG sent for ``key``'s value inside the raw JSON message ``raw``, checked to decode to
    ``expected``. Raises when no occurrence of the key decodes to it."""
    decoder, marker, start = json.JSONDecoder(), f'"{key}":', 0
    while (pos := raw.find(marker, start)) >= 0:
        start = pos + len(marker)
        begin = start
        while begin < len(raw) and raw[begin] in " \t\r\n":
            begin += 1
        try:
            value, end = decoder.raw_decode(raw, begin)
        except json.JSONDecodeError:
            continue
        if value == expected:
            return raw[begin:end]
    raise MvkgError(f"could not find MVKG's own text for {key!r} in its answer")


class McpClient:
    """MVKG's MCP endpoint over plain HTTP: JSON-RPC 2.0 POSTs with a Bearer API key.

    The key lives in this object only: it is not in ``repr``, not logged, and no error message carries it
    (an HTTP error shows the status and the server's own body, never the request headers)."""

    def __init__(self, api_key: str, *, base_url: str, http: Any = None, timeout_s: float = 180.0) -> None:
        if http is None:
            import requests

            http = requests.Session()
        self._key = api_key
        self.url = base_url.rstrip("/") + MCP_PATH
        self.http = http
        self.timeout_s = timeout_s
        self.session_id: str | None = None
        self._next_id = 0
        self._ready = False

    def __repr__(self) -> str:
        return f"McpClient(url={self.url!r})"

    def _clean(self, text: Any) -> str:
        """Server-provided text for an error message, with the key masked should a server ever echo it."""
        return str(text).replace(self._key, "<MVKG_API_KEY>") if self._key else str(text)

    def _headers(self) -> dict[str, str]:
        headers = {"Authorization": f"Bearer {self._key}", "Content-Type": "application/json",
                   "Accept": "application/json, text/event-stream"}
        if self.session_id:
            headers["Mcp-Session-Id"] = self.session_id
        return headers

    def _post(self, payload: dict[str, Any]) -> tuple[dict[str, Any] | None, str]:
        """One JSON-RPC POST: the answer (None for a notification) and its raw JSON text."""
        try:
            resp = self.http.post(self.url, json=payload, headers=self._headers(), timeout=self.timeout_s)
        except Exception as exc:  # noqa: BLE001 — a transport failure, named by type only
            raise MvkgError(f"MVKG request {payload.get('method')!r} to {self.url} failed: "
                            f"{type(exc).__name__}") from None
        session = resp.headers.get("Mcp-Session-Id") or resp.headers.get("mcp-session-id")
        if session:
            self.session_id = session
        body = _body_text(resp)
        if resp.status_code in (401, 403):
            raise MvkgError(f"MVKG refused the API key (HTTP {resp.status_code}): check {API_KEY_ENV} in .env "
                            f"and that the key may read this collection (its value is never shown).")
        if resp.status_code >= 400:
            raise MvkgError(f"MVKG answered HTTP {resp.status_code} to {payload.get('method')!r}: "
                            f"{self._clean(body)[:300]}")
        if "id" not in payload or resp.status_code == 202 or not body.strip():
            return None, body
        content_type = (resp.headers.get("Content-Type") or "").lower()
        if content_type.startswith("text/event-stream"):
            messages = [(m, raw) for m, raw in _sse_messages(body) if m.get("id") == payload["id"]]
            if not messages:
                raise MvkgError(f"MVKG's event stream carried no answer to {payload.get('method')!r}")
            return messages[-1]
        try:
            message = json.loads(body)
        except ValueError:
            raise MvkgError(f"MVKG's answer to {payload.get('method')!r} is not JSON: "
                            f"{self._clean(body)[:200]}") from None
        if not isinstance(message, dict):
            raise MvkgError(f"MVKG's answer to {payload.get('method')!r} is not a JSON-RPC message")
        return message, body

    def _request(self, method: str, params: dict[str, Any]) -> tuple[dict[str, Any], str]:
        self._next_id += 1
        message, raw = self._post({"jsonrpc": "2.0", "id": self._next_id, "method": method, "params": params})
        if message is None:
            raise MvkgError(f"MVKG sent no answer to {method!r}")
        if message.get("error"):
            error = message["error"]
            what = error.get("message") if isinstance(error, dict) else error
            raise MvkgError(f"MVKG {method!r} failed: {self._clean(what)}"
                            + (f" (code {error.get('code')})" if isinstance(error, dict) else ""))
        result = message.get("result")
        if not isinstance(result, dict):
            raise MvkgError(f"MVKG's answer to {method!r} has no result object")
        return result, raw

    def initialize(self) -> None:
        if self._ready:
            return
        self._request("initialize", {"protocolVersion": MCP_PROTOCOL_VERSION, "capabilities": {},
                                     "clientInfo": {"name": "running-benchmarks", "version": "1"}})
        self._post({"jsonrpc": "2.0", "method": "notifications/initialized"})
        self._ready = True

    def call_tool_raw(self, name: str, arguments: dict[str, Any]) -> tuple[dict[str, Any], str]:
        """A tool's result and the raw JSON text of the message that carried it."""
        self.initialize()
        result, raw = self._request("tools/call", {"name": name, "arguments": arguments})
        if result.get("isError"):
            raise MvkgError(f"MVKG's {name} returned an error: {self._clean(_result_text(result))[:300]}")
        return result, raw

    def call_tool(self, name: str, arguments: dict[str, Any]) -> dict[str, Any]:
        return self.call_tool_raw(name, arguments)[0]


def _result_text(result: Mapping[str, Any]) -> str:
    return "".join(c.get("text", "") for c in result.get("content") or []
                   if isinstance(c, dict) and c.get("type") == "text")


def export_text_from_result(result: Mapping[str, Any], raw: str | None = None) -> str:
    """The export exactly as MVKG serialised it.

    What MVKG's ``articles.get_extraction`` sends (seen live): the export in ``structuredContent``
    (its four keys), the same four keys copied at the result's top level, and one text part naming the revision
    (``Extraction revision <extraction_hash>.``). The export's text is then MVKG's own bytes for
    ``structuredContent``, cut from the raw message and checked to decode to it — never a re-serialisation, which
    could differ in number formatting. Every copy must agree, or it stops. A result whose only part is the export as
    JSON text (another MCP server's way) is taken as that text."""
    texts = [c.get("text") for c in result.get("content") or [] if isinstance(c, dict) and c.get("type") == "text"]
    structured = result.get("structuredContent")
    if isinstance(structured, dict) and set(structured) == set(EXPORT_KEYS):
        if raw is None:
            raise MvkgError("the raw answer is needed to keep MVKG's own text for the export")
        copies = {k: result[k] for k in EXPORT_KEYS if k in result}
        if copies and copies != {k: structured[k] for k in copies}:
            raise MvkgError("MVKG's tool result carries two different copies of the export")
        named = [t for t in texts if isinstance(t, str) and "revision" in t.lower()]
        if any(structured["extraction_hash"] not in t for t in named):
            raise MvkgError("MVKG's tool result names another revision than the export's extraction_hash")
        return _raw_member(raw, "structuredContent", structured)
    if len(texts) == 1 and isinstance(texts[0], str):
        try:
            parsed = json.loads(texts[0])
        except json.JSONDecodeError:
            parsed = None
        if isinstance(parsed, dict) and set(parsed) == set(EXPORT_KEYS):
            return texts[0]
    raise MvkgError(f"unexpected tool result shape: keys {sorted(result)}, {len(texts)} text part(s), structured "
                    f"{type(structured).__name__}")


def parse_export(text: str, *, where: str = "MVKG's export") -> dict[str, Any]:
    """An export, checked for the shape this module builds on: its four keys and one extraction."""
    try:
        export = json.loads(text)
    except json.JSONDecodeError as exc:
        raise MvkgError(f"{where} is not JSON: {exc}") from None
    if not isinstance(export, dict) or set(export) != set(EXPORT_KEYS):
        raise MvkgError(f"{where}: expected exactly the keys {list(EXPORT_KEYS)}, got "
                        f"{sorted(export) if isinstance(export, dict) else type(export).__name__}")
    entries = export["extraction_result"]
    if not isinstance(entries, list) or len(entries) != 1 or not isinstance(entries[0], dict):
        raise MvkgError(f"{where}: expected extraction_result to hold exactly one extraction, got "
                        f"{len(entries) if isinstance(entries, list) else type(entries).__name__}")
    if not isinstance(export["article_id"], int) or not export["extraction_hash"] \
            or not isinstance(export["extraction_hash"], str) or not isinstance(export["updated_at"], str):
        raise MvkgError(f"{where}: article_id / extraction_hash / updated_at are not what an export carries")
    return export


def export_path(article_id: int, exports_dir: Path = EXPORTS_DIR) -> Path:
    return Path(exports_dir) / f"{int(article_id)}.json"


def meta_path(article_id: int, exports_dir: Path = EXPORTS_DIR) -> Path:
    return Path(exports_dir) / f"{int(article_id)}.meta.json"


@dataclass(frozen=True)
class FrozenExport:
    article_id: int
    path: Path
    extraction_hash: str
    updated_at: str
    export_sha256: str
    chars: int
    #: "written" (first fetch), "unchanged" (MVKG's copy is the saved one), or "meta restored" / "export restored"
    #: (one of the two files was missing and MVKG's copy is exactly what the other one records)
    status: str


def fetch_export_text(client: McpClient, article_id: int) -> str:
    result, raw = client.call_tool_raw(EXTRACTION_TOOL, {"article_id": int(article_id)})
    return export_text_from_result(result, raw)


def freeze_export(article_id: int, client: McpClient, *, exports_dir: Path = EXPORTS_DIR,
                  now: datetime | None = None) -> FrozenExport:
    """Fetch one article's export and save it unchanged, once. Never overwrites, and never reports a change
    away: if a saved export (or the meta record of one) exists and MVKG's copy differs from it (another
    ``extraction_hash``, or the same hash over different bytes), raise :class:`ExportChanged` naming both, and write
    nothing. A missing half of a pair (the meta, or the export) is restored only when MVKG's copy is exactly what
    the other half records."""
    article_id = int(article_id)
    text = fetch_export_text(client, article_id)
    export = parse_export(text, where=f"MVKG's export of article {article_id}")
    if export["article_id"] != article_id:
        raise MvkgError(f"asked MVKG for article {article_id}, it answered for article {export['article_id']}")
    path, meta = export_path(article_id, exports_dir), meta_path(article_id, exports_dir)
    digest = sha256_bytes(text.encode("utf-8"))
    saved_meta = json.loads(meta.read_text(encoding="utf-8")) if meta.is_file() else None
    meta_record = {"article_id": article_id, "extraction_hash": export["extraction_hash"],
                   "updated_at": export["updated_at"], "export_sha256": digest, "export_chars": len(text),
                   "fetched_utc": (now or datetime.now(timezone.utc)).isoformat(timespec="seconds"),
                   "source": f"MCP {EXTRACTION_TOOL} at {client.url} (structuredContent, MVKG's own text)"}

    def frozen(status: str) -> FrozenExport:
        return FrozenExport(article_id, path, export["extraction_hash"], export["updated_at"], digest, len(text),
                            status)

    if path.exists():
        saved_text = path.read_text(encoding="utf-8")
        saved = parse_export(saved_text, where=str(path))
        if saved["extraction_hash"] != export["extraction_hash"]:
            raise ExportChanged(
                f"article {article_id}: MVKG's extraction has CHANGED since it was frozen: extraction_hash "
                f"{saved['extraction_hash']} (updated_at {saved['updated_at']}, saved in {path}) -> "
                f"{export['extraction_hash']} (updated_at {export['updated_at']}). The saved export was NOT "
                f"overwritten. Stop: a re-extraction is a new graph, so decide on it before freezing it.")
        if saved_text != text:
            raise ExportChanged(
                f"article {article_id}: MVKG's export differs from the frozen one under the SAME extraction_hash "
                f"{export['extraction_hash']} (updated_at {saved['updated_at']} -> {export['updated_at']}); the "
                f"saved export was NOT overwritten. Stop and ask before using either.")
        if saved_meta is None:                      # the export was written and the meta was not: restore it
            write_text_retry(meta, json.dumps(meta_record, indent=1, sort_keys=True) + "\n")
            return frozen("meta restored")
        if saved_meta.get("export_sha256") != digest or saved_meta.get("extraction_hash") != export["extraction_hash"]:
            raise MvkgError(f"{meta} does not describe {path} (it was edited by hand?): stop and check both")
        return frozen("unchanged")
    if saved_meta is not None:                      # the export is gone, its meta is not
        if saved_meta.get("extraction_hash") != export["extraction_hash"] or saved_meta.get("export_sha256") != digest:
            raise ExportChanged(
                f"article {article_id}: {path} is missing, and {meta} records the frozen export as extraction_hash "
                f"{saved_meta.get('extraction_hash')} (sha256 {str(saved_meta.get('export_sha256'))[:12]}…); MVKG now "
                f"has {export['extraction_hash']} (sha256 {digest[:12]}…). Nothing was written. Stop and ask.")
        write_text_retry(path, text)
        return frozen("export restored")
    write_text_retry(path, text)                    # the export first, its meta last
    write_text_retry(meta, json.dumps(meta_record, indent=1, sort_keys=True) + "\n")
    return frozen("written")


def article_statuses(client: McpClient, collection_id: int = DEFAULT_COLLECTION) -> dict[int, str]:
    """Every article of a collection and MVKG's status for it (``completed`` once its extraction is done), read
    page by page from ``articles.list``. Titles are not kept: MVKG retitles articles with their documents' own."""
    statuses: dict[int, str] = {}
    page = 1
    while True:
        result = client.call_tool("articles.list", {"collection_id": collection_id, "page": page, "page_size": 200})
        body = result.get("structuredContent") if isinstance(result.get("structuredContent"), dict) else result
        items = body.get("items")
        if not isinstance(items, list):
            raise MvkgError(f"MVKG's article list for collection {collection_id} has no items")
        for item in items:
            statuses[int(item["id"])] = str(item.get("status"))
        if page >= int(body.get("pages") or 1) or not items:
            return statuses
        page += 1


def freeze_completed(article_ids: Iterable[int], client: McpClient, *, collection_id: int = DEFAULT_COLLECTION,
                     exports_dir: Path = EXPORTS_DIR) -> tuple[list[FrozenExport], dict[int, str]]:
    """Freeze each article whose extraction MVKG reports ``completed``; the others are left for later and returned
    with their status (a queued or still-processing extraction is never frozen). An article missing from the
    collection (deleted, or out of the key's reach) stops before anything is fetched."""
    wanted = [int(a) for a in article_ids]
    statuses = article_statuses(client, collection_id)
    absent = [a for a in wanted if a not in statuses]
    if absent:
        raise MvkgError(f"article(s) {absent} are not in collection {collection_id} (deleted, or not reachable with "
                        f"this key): nothing fetched")
    frozen = [freeze_export(a, client, exports_dir=exports_dir) for a in wanted if statuses[a] == COMPLETED]
    waiting = {a: statuses[a] for a in wanted if statuses[a] != COMPLETED}
    return frozen, waiting


def articles_to_fetch(links: Mapping[str, ArticleLink], exports_dir: Path = EXPORTS_DIR,
                      collection_id: int = DEFAULT_COLLECTION) -> list[int]:
    """``fetch`` with no ids: the mapped articles of the collection with no frozen export here yet. A frozen one is
    left alone (it may since have been deleted from MVKG, as #5674 / #5675 were); name it to re-check it."""
    return sorted(link.article_id for link in links.values()
                  if link.collection_id == collection_id and not export_path(link.article_id, exports_dir).is_file())


def load_frozen_export(article_id: int, exports_dir: Path = EXPORTS_DIR) -> tuple[str, dict[str, Any], dict]:
    """A frozen export, its parsed form and its meta record, checked against each other."""
    path, meta = export_path(article_id, exports_dir), meta_path(article_id, exports_dir)
    if not path.is_file() or not meta.is_file():
        raise MvkgError(f"article {article_id} has no frozen export in {exports_dir}: fetch it first "
                        f"(python -m src.mvkg fetch {article_id})")
    text = path.read_text(encoding="utf-8")
    record = json.loads(meta.read_text(encoding="utf-8"))
    export = parse_export(text, where=str(path))
    if sha256_bytes(text.encode("utf-8")) != record.get("export_sha256") \
            or export["extraction_hash"] != record.get("extraction_hash") or export["article_id"] != int(article_id):
        raise MvkgError(f"{path} no longer matches {meta.name}: the frozen export was changed on disk. Stop.")
    return text, export, record


# ═══════════════════════════════════════════════════════════════════════════════════════════════════════
# 2. document -> article
# ═══════════════════════════════════════════════════════════════════════════════════════════════════════
_SHA256_RE: Final[re.Pattern[str]] = re.compile(r"^[0-9a-f]{64}$")


@dataclass(frozen=True)
class ArticleLink:
    """One document's MVKG article. ``document`` is our name for it (CAP: the ACL Anthology id; else the PDF's
    name). ``extraction_tokens`` are MVKG's own reported figures, e.g. ``{"input_tokens": n,
    "output_tokens": n}``: null until then, never estimated.

    Every row proves which article it means, one of two ways:
    - ``mvkg_title`` — the title MVKG shows, checked against the export's ``paper_title`` (the two test papers,
      mapped by hand: a mistyped id then fails instead of serving another paper's graph);
    - ``pdf_sha256`` — the sha256 of the exact PDF whose upload MVKG answered with this article id, from the upload
      record (``map-uploads``, which checks it against the PDF manifest and the PDF on disk). Used for the trial:
      MVKG renames an article to the document's own title as it extracts it (8 of the 20 in the trial), so a title
      is unknown until then, and a TRIVIA+ document's title is its source's text, kept out of this committed file."""

    evidence_sha256: str
    article_id: int
    collection_id: int
    mvkg_title: str | None
    document: str
    extraction_tokens: dict[str, int] | None = None
    pdf_sha256: str | None = None

    def to_row(self) -> dict[str, Any]:
        return {"article_id": self.article_id, "collection_id": self.collection_id, "document": self.document,
                "evidence_sha256": self.evidence_sha256, "extraction_tokens": self.extraction_tokens,
                "mvkg_title": self.mvkg_title, "pdf_sha256": self.pdf_sha256}


def read_article_map(path: Path = ARTICLE_MAP) -> dict[str, ArticleLink]:
    """The mapping, keyed by ``evidence_sha256``. One article per document and one document per article; a row
    with a missing or extra field, a malformed digest or a token count that is not a whole number stops."""
    if not Path(path).is_file():
        raise MvkgError(f"{path} not found: the documents' MVKG articles are mapped there")
    links: dict[str, ArticleLink] = {}
    articles: dict[int, str] = {}
    for n, row in enumerate(read_items(Path(path)), 1):
        if set(row) != MAP_FIELDS:
            raise MvkgError(f"{path} row {n}: expected the fields {sorted(MAP_FIELDS)}, got {sorted(row)}")
        sha, article = row["evidence_sha256"], row["article_id"]
        tokens = row["extraction_tokens"]
        if not isinstance(sha, str) or not _SHA256_RE.match(sha):
            raise MvkgError(f"{path} row {n}: evidence_sha256 is not a sha256")
        if not isinstance(article, int) or article <= 0 or not isinstance(row["collection_id"], int):
            raise MvkgError(f"{path} row {n}: article_id / collection_id must be whole numbers")
        if not row["document"] or not isinstance(row["document"], str):
            raise MvkgError(f"{path} row {n}: document must be named")
        title, pdf = row["mvkg_title"], row["pdf_sha256"]
        if title is not None and (not isinstance(title, str) or not title):
            raise MvkgError(f"{path} row {n}: mvkg_title must be null or a title")
        if pdf is not None and (not isinstance(pdf, str) or not _SHA256_RE.match(pdf)):
            raise MvkgError(f"{path} row {n}: pdf_sha256 is not a sha256")
        if title is None and pdf is None:
            raise MvkgError(f"{path} row {n}: no identity check: give mvkg_title (checked against the export) or "
                            f"pdf_sha256 (the uploaded PDF, from the upload record)")
        if tokens is not None and not (isinstance(tokens, dict) and tokens and all(
                isinstance(v, int) and not isinstance(v, bool) and v >= 0 for v in tokens.values())):
            raise MvkgError(f"{path} row {n}: extraction_tokens must be null (not known yet) or whole numbers "
                            f"from MVKG's developer, never an estimate")
        if sha in links:
            raise MvkgError(f"{path}: document {sha[:12]}… is mapped twice")
        if article in articles:
            raise MvkgError(f"{path}: article {article} is mapped to two documents")
        links[sha] = ArticleLink(sha, article, row["collection_id"], title, row["document"], tokens, pdf)
        articles[article] = sha
    return links


def write_article_map(links: Mapping[str, ArticleLink], path: Path = ARTICLE_MAP) -> None:
    """The map, one row per document in article order (keys sorted): what ``read_article_map`` reads back."""
    rows = sorted(links.values(), key=lambda link: link.article_id)
    write_text_retry(Path(path), "".join(json.dumps(link.to_row(), sort_keys=True) + "\n" for link in rows))


def map_from_uploads(uploads: Path = TRIAL_UPLOADS, *, manifest: Path = PDF_MANIFEST, map_path: Path = ARTICLE_MAP,
                     digests: Path = TEXT_DIGESTS, item_files: Iterable[Path] | None = None) -> list[ArticleLink]:
    """Map every uploaded document to its MVKG article, from the upload record, and add the rows to the map.

    Each row is checked before anything is written: MVKG's own answer names the article id; the document is in
    the PDF manifest with the same pdf path and sha256; the PDF on disk still has that sha256; the uploaded
    statement is one of the document's; the document is a benchmark document (and a CAP one the paper its
    statements name). A document already mapped to the same article is skipped; to another article, it stops; so
    does an article mapped to another document. Returns the rows added."""
    from src.artifacts import sha256_file as _sha256_file

    if not Path(uploads).is_file() or not Path(manifest).is_file():
        raise MvkgError(f"need the upload record {uploads} and the PDF manifest {manifest}")
    by_doc = {row["doc"]: row for row in read_items(Path(manifest))}
    existing = read_article_map(map_path) if Path(map_path).is_file() else {}
    by_article = {link.article_id: link for link in existing.values()}
    added: list[ArticleLink] = []
    seen_docs: set[str] = set()
    for n, up in enumerate(read_items(Path(uploads)), 1):
        doc, article, collection = up.get("doc"), up.get("mvkg_article_id"), up.get("mvkg_collection_id")
        where = f"{uploads} row {n} ({doc})"
        if not isinstance(article, int) or not isinstance(collection, int) or not doc:
            raise MvkgError(f"{where}: no document name, article id or collection id")
        answer = (up.get("answer") or {}).get("text") or ""
        if not re.search(rf"\b{article}\b", answer):
            raise MvkgError(f"{where}: MVKG's answer {answer!r} does not name article {article}")
        if doc in seen_docs:
            raise MvkgError(f"{where}: the document was uploaded twice")
        seen_docs.add(doc)
        made = by_doc.get(doc)
        if made is None:
            raise MvkgError(f"{where}: the document is not in {manifest}")
        if made.get("pdf_sha256") != up.get("pdf_sha256") or made.get("pdf_path") != up.get("pdf_path"):
            raise MvkgError(f"{where}: the uploaded PDF (path / sha256) is not the one {manifest} records")
        pdf = Path(up["pdf_path"])
        if not pdf.is_file() or _sha256_file(pdf) != up["pdf_sha256"]:
            raise MvkgError(f"{where}: {pdf} is missing or no longer the PDF that was uploaded")
        if up.get("item_id") not in (made.get("item_ids") or []):
            raise MvkgError(f"{where}: statement {up.get('item_id')} is not on this document")
        link = ArticleLink(made["evidence_sha256"], article, collection, None, doc, None, up["pdf_sha256"])
        old = existing.get(link.evidence_sha256)
        if old is not None:
            if old.article_id != article:
                raise MvkgError(f"{where}: the document is already mapped to article {old.article_id}, not {article}")
            continue
        other = by_article.get(article)
        if other is not None:
            raise MvkgError(f"{where}: article {article} is already mapped to document {other.document!r}")
        by_article[article] = link
        added.append(link)
    merged = {**existing, **{link.evidence_sha256: link for link in added}}
    check_map_against_benchmark(merged, digests=digests, item_files=item_files)
    if added:
        write_article_map(merged, map_path)
    return added


def check_map_against_benchmark(links: Mapping[str, ArticleLink], *, digests: Path = TEXT_DIGESTS,
                                item_files: Iterable[Path] | None = None) -> dict[str, list[str]]:
    """Each mapped document must be a benchmark document (in the committed text digests); a CAP document's
    ``document`` must be the paper its statements name. Returns the statement ids per document."""
    from src.paths import FINAL_BENCHMARK_ITEMS

    by_doc: dict[str, list[str]] = {sha: [] for sha in links}
    for row in read_items(Path(digests)):
        if row.get("evidence_sha256") in by_doc:
            by_doc[row["evidence_sha256"]].append(row["item_id"])
    unknown = sorted(sha for sha, ids in by_doc.items() if not ids)
    if unknown:
        raise MvkgError(f"{len(unknown)} mapped document(s) are in no statement of the final benchmark "
                        f"({digests}); first: {unknown[0][:12]}…")
    wanted = {i for ids in by_doc.values() for i in ids}
    papers: dict[str, str] = {}
    for item_file in (item_files if item_files is not None else FINAL_BENCHMARK_ITEMS.values()):
        for item in read_items(Path(item_file)):
            if item["item_id"] in wanted and item.get("benchmark") == "cap":
                papers[item["item_id"]] = item["strata"]["paper"]
    for sha, ids in by_doc.items():
        named = {papers[i] for i in ids if i in papers}
        if named and named != {links[sha].document}:
            raise MvkgError(f"article {links[sha].article_id} is mapped to document {links[sha].document!r}, but "
                            f"the statements on that text name paper(s) {sorted(named)}")
    return {sha: sorted(ids) for sha, ids in by_doc.items()}


# ═══════════════════════════════════════════════════════════════════════════════════════════════════════
# 3. the trim, for the prompt only
# ═══════════════════════════════════════════════════════════════════════════════════════════════════════
@dataclass(frozen=True)
class TrimSpec:
    """What the prompt leaves out of ``extraction_result[0]``. ``top_level`` keys go only at the top level,
    ``anywhere`` keys at any depth, ``paths`` at exactly that place (``a.b``: key b of dict a; ``a[].b``: key b
    of each element of list a). With ``drop_empty``, a null, an empty string / list / object (after the trim)
    is left out too, a field or a list element alike; ``0`` and ``false`` are values and stay."""

    top_level: frozenset[str]
    anywhere: frozenset[str]
    paths: frozenset[str]
    drop_empty: bool = True

    def as_json(self) -> dict[str, Any]:
        return {"top_level": sorted(self.top_level), "anywhere": sorted(self.anywhere),
                "paths": sorted(self.paths), "drop_empty": self.drop_empty}


#: The drop list, in one place. The saved export stays whole; this shapes the prompt only.
#: Everything not named here is kept: each item's own evidence quote, ``evidence_refs``, ``attribution``,
#: ``attributed_source``, ``conditions``, ``evidence_status`` — when it holds a value (an empty one is dropped).
#: ``provenance`` is dropped too: on the two test papers 83 of its 87 entries repeat their
#: item's own quote and the rest add a re-anchored one, and its ``page`` numbers are the PDF's, which the judge's
#: document does not have. Dropping it brings the graphs to about 40K / 50K characters.
TRIM_DROP: Final[TrimSpec] = TrimSpec(
    top_level=frozenset({
        # validated_facts repeats the content fields; raw_candidates is MVKG's draft before its checking step
        "validated_facts", "raw_candidates",
        # the paper-level scores (reproducibility.repro_score is in `paths`)
        "intent_vector", "novelty_score", "disruption_score", "cd5", "cd5_at", "cd5_skipped_reason",
        "maturity_stage",
    }),
    anywhere=frozenset({
        # MVKG's confidence in its own extraction
        "confidence_self", "extraction_confidence", "evidence_strength",
        "diagnostics", "extractor_version",
        # the knowledge-base fields
        "wikidata_qid", "iri", "kb_description", "source_kb", "kb_confidence",
        # the position fields (on the test papers mostly inside `provenance`; listed so they go wherever they appear);
        # quote_offset (where a quote starts in MVKG's PDF text) too. `self_score` (part of
        # a competition record, the paper's own result) is content and stays, like `margin` and `winner`.
        "char_offset", "page_offset", "length", "chunk", "page_source", "quote_offset",
        # where each quote sits in the PDF: the quote again and its page (see above)
        "provenance",
    }),
    paths=frozenset({"reproducibility.repro_score", "results[].chunks"}),
)

#: How a trimmed extraction is written into the prompt; part of :data:`TRIM_SHA`, so changing it is a new trim.
RENDER_RULES: Final[str] = ("compact JSON: separators (',', ':'), ensure_ascii=False, MVKG's own key order, "
                            "one line")

#: The trim's fingerprint, stamped on every store row: a store built under another drop list or rendering
#: is refused by src.run (rebuild it), never read as this one.
TRIM_SHA: Final[str] = hashlib.sha256(json.dumps(
    {"drop": TRIM_DROP.as_json(), "render": RENDER_RULES}, sort_keys=True).encode("utf-8")).hexdigest()[:12]


def _is_empty(value: Any) -> bool:
    if value is None:
        return True
    if isinstance(value, str):
        return not value.strip()
    return isinstance(value, (list, dict)) and not value


def trim_extraction(entry: Mapping[str, Any], spec: TrimSpec = TRIM_DROP) -> dict[str, Any]:
    """``extraction_result[0]`` as the prompt shows it: a new object (the input is not touched), every key in
    MVKG's own order."""

    def walk(value: Any, path: str, top: bool) -> Any:
        if isinstance(value, Mapping):
            out: dict[str, Any] = {}
            for key, child in value.items():
                child_path = f"{path}.{key}" if path else key
                if key in spec.anywhere or (top and key in spec.top_level) or child_path in spec.paths:
                    continue
                kept = walk(child, child_path, False)
                if not (spec.drop_empty and _is_empty(kept)):
                    out[key] = kept
            return out
        if isinstance(value, list):
            kept_items = (walk(v, f"{path}[]", False) for v in value)
            return [v for v in kept_items if not (spec.drop_empty and _is_empty(v))]
        return value

    if not isinstance(entry, Mapping):
        raise MvkgError(f"an extraction is a JSON object, got {type(entry).__name__}")
    return walk(entry, "", True)


def render_graph(trimmed: Mapping[str, Any]) -> str:
    """The prompt's graph block: compact, deterministic JSON (:data:`RENDER_RULES`)."""
    return json.dumps(trimmed, ensure_ascii=False, separators=(",", ":"))


def content_fields(entry: Mapping[str, Any]) -> dict[str, Any]:
    """The extraction's content fields, without its two copies (for sizes only)."""
    return {k: v for k, v in entry.items() if k not in ("validated_facts", "raw_candidates")}


# ═══════════════════════════════════════════════════════════════════════════════════════════════════════
# 4. the store src.run reads, and its view of one statement
# ═══════════════════════════════════════════════════════════════════════════════════════════════════════
#: The cache key's tag for this condition's judgement calls (``#gr:`` / ``#br:`` / ``#ac:`` elsewhere).
MVKG_TAG: Final[str] = "#mg:"


def graph_fingerprint(rendered: str) -> str:
    """12 hex digits of exactly what the graph adds to the prompt — the same digest, length and reason as
    :func:`src.graph.store.graph_fingerprint`: a changed graph must never be served an old verdict."""
    return hashlib.sha256(rendered.encode("utf-8")).hexdigest()[:12]


def score_cache_item_id(item_id: str, fingerprint: str) -> str:
    """The cache key's ``item_id`` component for one MGN judgement (a picture-carrying request then gains
    ``#media:<hex>`` in the client, as on every condition)."""
    return f"{item_id}{MVKG_TAG}{fingerprint}"


@dataclass(frozen=True)
class MvkgGraph:
    """One store row: one document's trimmed graph and where it came from."""

    evidence_sha256: str
    article_id: int
    collection_id: int
    mvkg_title: str | None                 # None: mapped from the upload record (ArticleLink)
    document: str
    extraction_hash: str
    updated_at: str
    export_sha256: str
    trim_sha: str
    graph: str
    export_chars: int
    content_chars: int
    extraction_tokens: dict[str, int] | None = None

    @property
    def fingerprint(self) -> str:
        return graph_fingerprint(self.graph)

    @property
    def graph_chars(self) -> int:
        return len(self.graph)

    def to_json(self) -> dict[str, Any]:
        return {"article_id": self.article_id, "collection_id": self.collection_id, "content_chars":
                self.content_chars, "document": self.document, "evidence_sha256": self.evidence_sha256,
                "export_chars": self.export_chars, "export_sha256": self.export_sha256,
                "extraction_hash": self.extraction_hash, "extraction_tokens": self.extraction_tokens,
                "graph": self.graph, "graph_chars": self.graph_chars,
                "graph_sha256": hashlib.sha256(self.graph.encode("utf-8")).hexdigest(),
                "mvkg_title": self.mvkg_title, "trim_sha": self.trim_sha, "updated_at": self.updated_at}

    @classmethod
    def from_json(cls, row: Mapping[str, Any]) -> "MvkgGraph":
        return cls(evidence_sha256=row["evidence_sha256"], article_id=row["article_id"],
                   collection_id=row["collection_id"], mvkg_title=row["mvkg_title"], document=row["document"],
                   extraction_hash=row["extraction_hash"], updated_at=row["updated_at"],
                   export_sha256=row["export_sha256"], trim_sha=row["trim_sha"], graph=row["graph"],
                   export_chars=row["export_chars"], content_chars=row["content_chars"],
                   extraction_tokens=row.get("extraction_tokens"))


def graph_for_link(link: ArticleLink, *, exports_dir: Path = EXPORTS_DIR) -> MvkgGraph:
    """One mapped document's store row, from its frozen export. A row mapped by title: the export's
    ``paper_title`` must be the mapping's ``mvkg_title``, so a mistyped article id fails here, not as a graph of the
    wrong paper. A row mapped from the upload record carries the uploaded PDF's sha256 instead, checked when
    ``map-uploads`` wrote it (MVKG retitles articles as it extracts them)."""
    text, export, _ = load_frozen_export(link.article_id, exports_dir)
    entry = export["extraction_result"][0]
    if link.mvkg_title is not None and entry.get("paper_title") != link.mvkg_title:
        raise MvkgError(f"article {link.article_id}'s export is titled {entry.get('paper_title')!r}, but "
                        f"{ARTICLE_MAP} maps it as {link.mvkg_title!r}: check the article id")
    if link.mvkg_title is None and link.pdf_sha256 is None:
        raise MvkgError(f"article {link.article_id}: its map row has no identity check (title or uploaded PDF)")
    rendered = render_graph(trim_extraction(entry))
    return MvkgGraph(evidence_sha256=link.evidence_sha256, article_id=link.article_id,
                     collection_id=link.collection_id, mvkg_title=link.mvkg_title, document=link.document,
                     extraction_hash=export["extraction_hash"], updated_at=export["updated_at"],
                     export_sha256=sha256_bytes(text.encode("utf-8")), trim_sha=TRIM_SHA, graph=rendered,
                     export_chars=len(text), content_chars=len(render_graph(content_fields(entry))),
                     extraction_tokens=link.extraction_tokens)


def build_store(links: Mapping[str, ArticleLink], out: Path, *, exports_dir: Path = EXPORTS_DIR,
                force: bool = False) -> list[MvkgGraph]:
    """Write the store: one row per mapped document, in article order. Every mapped document needs a frozen
    export (the store covers the mapping exactly); an existing store with other content is refused unless
    ``force``."""
    out = Path(out)
    if not out.name.startswith(STORE_PREFIX) or out.suffix != ".jsonl":
        raise MvkgError(f"the store must be named {STORE_PREFIX}<label>.jsonl: the graphs_ prefix keeps it out of "
                        f"git (it quotes its documents)")
    rows = [graph_for_link(link, exports_dir=exports_dir)
            for link in sorted(links.values(), key=lambda link: link.article_id)]
    text = "".join(json.dumps(r.to_json(), ensure_ascii=False, sort_keys=True) + "\n" for r in rows)
    if out.exists() and out.read_text(encoding="utf-8") != text and not force:
        raise MvkgError(f"{out} exists with other content; pass --force to replace it (a run records the store's "
                        f"sha256, so an old run stays traceable only while you keep the old file)")
    write_text_retry(out, text)
    return rows


class MvkgStore:
    """The store, read and checked: one row per document, each built under this code's trim."""

    def __init__(self, path: Path | str) -> None:
        self.path = Path(path)
        self._rows: dict[str, MvkgGraph] = {}

    def load(self) -> "MvkgStore":
        if not self.path.is_file():
            raise MvkgError(f"MVKG graph store {self.path} not found: build it with "
                            f"python -m src.mvkg build-store --out {self.path}")
        for n, row in enumerate(read_items(self.path), 1):
            try:
                graph = MvkgGraph.from_json(row)
            except KeyError as exc:
                raise MvkgError(f"{self.path} row {n} lacks {exc}") from None
            if graph.trim_sha != TRIM_SHA:
                raise MvkgError(f"{self.path} row {n} was trimmed under another drop list or rendering "
                                f"(trim {graph.trim_sha}, this code's {TRIM_SHA}): rebuild the store")
            if hashlib.sha256(graph.graph.encode("utf-8")).hexdigest() != row.get("graph_sha256"):
                raise MvkgError(f"{self.path} row {n}: its graph does not match its graph_sha256 — the store was "
                                f"edited by hand; rebuild it")
            if graph.evidence_sha256 in self._rows:
                raise MvkgError(f"{self.path}: document {graph.evidence_sha256[:12]}… has two rows")
            self._rows[graph.evidence_sha256] = graph
        return self

    def get(self, evidence_sha256: str) -> MvkgGraph | None:
        return self._rows.get(evidence_sha256)

    def __len__(self) -> int:
        return len(self._rows)

    def rows(self) -> list[MvkgGraph]:
        return [self._rows[k] for k in sorted(self._rows)]


def graphs_for(hydrated: Iterable[Mapping[str, Any]], store: MvkgStore) -> tuple[dict[str, MvkgGraph], list[str]]:
    """Each hydrated statement's graph, found by its document's text digest; and the statements without one
    (the caller stops on any: this condition never judges without a graph)."""
    from src.final_benchmark import text_sha256

    found, missing = {}, []
    for item in hydrated:
        graph = store.get(text_sha256(item.get("evidence")) or "")
        if graph is None:
            missing.append(item["item_id"])
        else:
            found[item["item_id"]] = graph
    return found, missing


def provenance(store: MvkgStore, by_item: Mapping[str, MvkgGraph], *, prompt_sha256: str) -> dict[str, Any]:
    """The manifest's ``mvkg`` record: the store, the trim, and per article its ``extraction_hash`` and the
    extraction tokens (null until MVKG reports them; never estimated)."""
    per_article: dict[int, dict[str, Any]] = {}
    for graph in by_item.values():
        entry = per_article.setdefault(graph.article_id, {
            "article_id": graph.article_id, "collection_id": graph.collection_id, "mvkg_title": graph.mvkg_title,
            "document": graph.document, "evidence_sha256": graph.evidence_sha256,
            "extraction_hash": graph.extraction_hash, "updated_at": graph.updated_at,
            "export_sha256": graph.export_sha256, "graph_fingerprint": graph.fingerprint,
            "graph_chars": graph.graph_chars, "export_chars": graph.export_chars,
            "extraction_tokens": graph.extraction_tokens, "n_statements": 0})
        entry["n_statements"] += 1
    return {
        "condition": MVKG_CONDITION,
        "store_path": str(store.path),
        "store_sha256": sha256_file(store.path),
        "trim_sha": TRIM_SHA,
        "trim_drop": TRIM_DROP.as_json(),
        "judge_prompt_sha256": prompt_sha256,
        "n_items_graphed": len(by_item),
        "articles": [per_article[k] for k in sorted(per_article)],
        "extractor": "MVKG's own extraction model (Qwen3.5-397B, on MVKG's server), from each document's PDF",
        "pictures": "MVKG does not read pictures inside a PDF, so the graphs leave out what tables and figures "
                    "hold; CAP's pictures still reach the judge with the document",
        "extraction_tokens_note": "per article, from MVKG's developer; null until given, never estimated",
    }


def judge_request(item: Mapping[str, Any], graph: MvkgGraph,
                  prompts: GraphDocJudgePromptSet) -> tuple[list[dict[str, str]], str]:
    """What condition MGN sends for ONE statement: its messages (the document, its graph, the question when
    there is one, the statement) and the cache item id (``<item_id>#mg:<fingerprint>``). One function,
    called by src.run and by ``src.probe_mvkg``, so a probe sends exactly what a run would."""
    messages = prompts.render(graph=graph.graph, evidence=item["evidence"], candidate=item["candidate"],
                              query=item.get("query"))
    return messages, score_cache_item_id(item["item_id"], graph.fingerprint)


def cached_through(graph: MvkgGraph) -> str:
    """The document cache, extended through the graph: the text the cacheable start of an MGN
    prompt ends with. The user turn is SOURCE, SOURCE_GRAPH, then QUERY and CANDIDATE, and the document and its graph
    are the same for every statement about one document (one graph per document), so the start that is marked for
    the prompt cache runs through the graph: statements on one document read both back. Handed to
    ``run.document_prefix`` by src.run and by the probe."""
    return graph.graph


def prediction_extras(graph: MvkgGraph, *, store_path: Path | str) -> dict[str, Any]:
    """Condition MGN's fields on the committed prediction row: ids, a hash, a count; never graph text."""
    return {"mvkg_store": str(store_path), "mvkg_article_id": graph.article_id,
            "mvkg_extraction_hash": graph.extraction_hash, "mvkg_graph_fingerprint": graph.fingerprint,
            "mvkg_graph_chars": graph.graph_chars}


# ═══════════════════════════════════════════════════════════════════════════════════════════════════════
# 5. the judge's prompt: AN with its receive block swapped, plus a reading block
# ═══════════════════════════════════════════════════════════════════════════════════════════════════════
MVKG_SYSTEM_FILE: Final[str] = "condition_mgn_system.txt"
#: GF's user template, shared as the summary-graph judge with the document shares it: SOURCE, SOURCE_GRAPH,
#: QUERY (left out when there is none), CANDIDATE. The document comes first, so the document cache applies.
MVKG_USER_FILE: Final[str] = "condition_gf_user.txt"
AN_SYSTEM_FILE: Final[str] = "condition_an_system.txt"

#: AN's (and A's) receive block, verbatim (the same text as src.summary_graph.kit.A_RECEIVE).
A_RECEIVE: Final[str] = """You will receive:
  SOURCE    — a document.
  QUERY     — the question the candidate responded to. May be absent.
  CANDIDATE — the statement you must judge.
"""

#: Declared block 1 of 2: replaces A_RECEIVE.
MVKG_RECEIVE: Final[str] = """You will receive:
  SOURCE       — the source document, as prose. This is the SOURCE: wherever a
                 verdict below refers to the SOURCE, judge against this text.
  SOURCE_GRAPH — a knowledge graph of that same document, extracted from it by
                 another model. It is a guide to where to look in the SOURCE,
                 never evidence and never an authority over it.
  QUERY        — the question the candidate responded to. May be absent.
  CANDIDATE    — the statement you must judge.
"""

#: Declared block 2 of 2: appended after AN's guidance.
MVKG_READING: Final[str] = """
Reading the SOURCE_GRAPH:
  - Another model extracted it from the whole SOURCE, without seeing the
    CANDIDATE or the QUERY: claims, methods, datasets, results and the like,
    each with an evidence quote where it found one. It is a guide to where to
    look, not evidence: the verdict must rest on the SOURCE.
  - Check every point you take from the graph against the SOURCE. An item's
    evidence quote (its `evidence`, `evidence_quote` or `quote` field) was
    copied from the document, so find it in the SOURCE and read it there, in
    its context; line breaks and hyphenation may differ. A number the graph
    took from a table may appear in the SOURCE only in a picture of that
    table.
  - An item marked `evidence_status: "unlocated"`, or with no quote, has
    nothing behind it: use it only after finding the point in the SOURCE
    yourself.
  - The graph covers the whole document, not the CANDIDATE, and it leaves
    things out, figures among them: the other model read the document's
    text, not its pictures. Never conclude not_mentioned from the graph's
    silence: before answering not_mentioned, satisfy yourself that the
    SOURCE itself gives no evidence either way on the central claim.
  - Where the graph and the SOURCE appear to disagree, the SOURCE wins.
"""


def derive_mvkg_system(an_system: str) -> str:
    """AN's system prompt with :data:`A_RECEIVE` swapped for :data:`MVKG_RECEIVE` and :data:`MVKG_READING`
    appended — the derivation the lenient summary-graph judge with the document uses
    (``src.summary_graph.kit.judge_prompts(lenient=True)``). AN's verdicts and guidance survive verbatim."""
    if an_system.count(A_RECEIVE) != 1:
        raise MvkgError(f"{AN_SYSTEM_FILE}'s receive block was not found verbatim, exactly once")
    tail = an_system.split(A_RECEIVE, 1)[1]
    text = an_system.replace(A_RECEIVE, MVKG_RECEIVE) + MVKG_READING
    if tail not in text:
        raise MvkgError("AN's verdicts and guidance must survive verbatim")
    return text


def load_mvkg_judge_prompts(*, prompt_dir: Path = PROMPT_DIR) -> GraphDocJudgePromptSet:
    """Condition MGN's prompt set: :data:`MVKG_SYSTEM_FILE` and GF's user template. The template must carry the
    document, the graph, the question and the statement, or the first statement would fail mid-run."""
    system_path, user_path = Path(prompt_dir) / MVKG_SYSTEM_FILE, Path(prompt_dir) / MVKG_USER_FILE
    for path in (system_path, user_path):
        if not path.is_file():
            raise MvkgError(f"prompt file missing: {path}")
    system, user = system_path.read_text(encoding="utf-8"), user_path.read_text(encoding="utf-8")
    for slot in ("{evidence}", "{graph}", "{query}", "{candidate}"):
        if slot not in user:
            raise MvkgError(f"{user_path} lacks {slot}: condition MGN shows the document, the graph, the question "
                            f"and the statement")
    if "SOURCE_GRAPH" not in system:
        raise MvkgError(f"{system_path} does not describe the SOURCE_GRAPH block it is shown")
    return GraphDocJudgePromptSet(system, user)


# ═══════════════════════════════════════════════════════════════════════════════════════════════════════
# 6. a trial pin, split across the big pilot's two halves (src.run takes one half's statements at a time)
# ═══════════════════════════════════════════════════════════════════════════════════════════════════════
def split_pin(pin: Path, *, halves: Mapping[str, Path] = BIGPILOT_HALVES,
              out_dir: Path | None = None) -> dict[str, Path]:
    """Write ``<pin stem>_<half>.jsonl`` (+ ``.sha256``) per half: the pin's rows whose statement is in that half's
    item file, in the pin's order. A row in neither half (or in both) stops; nothing is written then."""
    rows = read_items(Path(pin))
    in_half = {half: {i["item_id"] for i in read_items(Path(path))} for half, path in halves.items()}
    split: dict[str, list[dict[str, Any]]] = {half: [] for half in halves}
    for row in rows:
        homes = [half for half, ids in in_half.items() if row["item_id"] in ids]
        if len(homes) != 1:
            raise MvkgError(f"{row['item_id']} is in {len(homes)} of the halves' item files, not exactly one")
        split[homes[0]].append(row)
    out_dir = Path(out_dir) if out_dir is not None else Path(pin).parent
    written: dict[str, Path] = {}
    for half, half_rows in split.items():
        if not half_rows:
            continue
        path = out_dir / f"{Path(pin).stem}_{half}.jsonl"
        write_text_retry(path, "".join(json.dumps(r, ensure_ascii=False, sort_keys=True) + "\n" for r in half_rows))
        write_sha256(path)
        written[half] = path
    return written


# ═══════════════════════════════════════════════════════════════════════════════════════════════════════
# the command line
# ═══════════════════════════════════════════════════════════════════════════════════════════════════════
def _sizes_line(article_id: int, exports_dir: Path) -> str:
    text, export, _ = load_frozen_export(article_id, exports_dir)
    entry = export["extraction_result"][0]
    trimmed = render_graph(trim_extraction(entry))
    return (f"{article_id} {entry.get('paper_title')!r}: whole export {len(text):,} chars · content fields "
            f"{len(render_graph(content_fields(entry))):,} · trimmed {len(trimmed):,} (trim {TRIM_SHA}) · "
            f"extraction_hash {export['extraction_hash'][:12]}… updated_at {export['updated_at']}")


def _main(argv: list[str] | None = None) -> int:
    configure_console()
    parser = argparse.ArgumentParser(prog="python -m src.mvkg", description=__doc__.split("\n\n")[0])
    sub = parser.add_subparsers(dest="command", required=True)
    fetch = sub.add_parser("fetch", help="freeze each COMPLETED article's export (never overwrites)")
    fetch.add_argument("article_ids", nargs="*", type=int,
                       help="article ids; none = every article in the map")
    fetch.add_argument("--collection-id", type=int, default=DEFAULT_COLLECTION)
    fetch.add_argument("--map", type=Path, default=ARTICLE_MAP)
    fetch.add_argument("--exports-dir", type=Path, default=EXPORTS_DIR)
    status = sub.add_parser("status", help="MVKG's extraction status per article, beside what is mapped / frozen here")
    status.add_argument("--collection-id", type=int, default=DEFAULT_COLLECTION)
    status.add_argument("--map", type=Path, default=ARTICLE_MAP)
    status.add_argument("--exports-dir", type=Path, default=EXPORTS_DIR)
    uploads = sub.add_parser("map-uploads", help="map the uploaded documents from the upload record (checked)")
    uploads.add_argument("uploads", type=Path, nargs="?", default=TRIAL_UPLOADS)
    uploads.add_argument("--manifest", type=Path, default=PDF_MANIFEST)
    uploads.add_argument("--map", type=Path, default=ARTICLE_MAP)
    build = sub.add_parser("build-store", help="the trimmed graphs src.run --condition MGN reads")
    build.add_argument("--out", type=Path, required=True)
    build.add_argument("--map", type=Path, default=ARTICLE_MAP)
    build.add_argument("--exports-dir", type=Path, default=EXPORTS_DIR)
    build.add_argument("--force", action="store_true")
    sizes = sub.add_parser("sizes", help="a frozen export's sizes before and after the trim (no network)")
    sizes.add_argument("article_ids", nargs="+", type=int)
    sizes.add_argument("--exports-dir", type=Path, default=EXPORTS_DIR)
    prompt = sub.add_parser("write-prompt", help=f"write {MVKG_SYSTEM_FILE} from AN + the two declared blocks")
    prompt.add_argument("--check", action="store_true", help="compare only; exit 1 if the file differs")
    pin = sub.add_parser("split-pin", help="one pin per big-pilot half")
    pin.add_argument("pin", type=Path)
    pin.add_argument("--out-dir", type=Path, default=None)
    args = parser.parse_args(argv)

    try:
        if args.command == "fetch":
            client = McpClient(load_api_key(), base_url=load_base_url())
            wanted = args.article_ids or articles_to_fetch(read_article_map(args.map), args.exports_dir,
                                                           args.collection_id)
            if not wanted:
                print(f"nothing to fetch: every mapped article of collection {args.collection_id} is frozen here")
                return 0
            frozen_list, waiting = freeze_completed(wanted, client, collection_id=args.collection_id,
                                                    exports_dir=args.exports_dir)
            for frozen in frozen_list:
                print(f"{frozen.article_id}: {frozen.status} {frozen.path} ({frozen.chars:,} chars, extraction_hash "
                      f"{frozen.extraction_hash}, updated_at {frozen.updated_at})")
            for article_id, state in sorted(waiting.items()):
                print(f"{article_id}: NOT frozen, MVKG's status is {state!r} (fetch it again once it is "
                      f"{COMPLETED!r})")
            if waiting:
                return 3
        elif args.command == "status":
            client = McpClient(load_api_key(), base_url=load_base_url())
            statuses = article_statuses(client, args.collection_id)
            mapped = {link.article_id: link.document
                      for link in (read_article_map(args.map).values() if args.map.is_file() else [])}
            counts: dict[str, int] = {}
            for article_id, state in sorted(statuses.items()):
                counts[state] = counts.get(state, 0) + 1
                frozen_here = export_path(article_id, args.exports_dir).is_file()
                print(f"{article_id}: {state:<11} mapped {mapped.get(article_id, '-')!s:<26} "
                      f"frozen here {'yes' if frozen_here else 'no'}")
            print(f"collection {args.collection_id}: {len(statuses)} article(s) {counts}; mapped but not in the "
                  f"collection: {sorted(set(mapped) - set(statuses)) or 'none'}")
        elif args.command == "map-uploads":
            added = map_from_uploads(args.uploads, manifest=args.manifest, map_path=args.map)
            print(f"{args.map}: {len(added)} row(s) added from {args.uploads}"
                  + "".join(f"\n  {link.document} -> article {link.article_id} (collection {link.collection_id})"
                            for link in added))
        elif args.command == "build-store":
            links = read_article_map(args.map)
            per_doc = check_map_against_benchmark(links)
            rows = build_store(links, args.out, exports_dir=args.exports_dir, force=args.force)
            print(f"{args.out}: {len(rows)} document graph(s), trim {TRIM_SHA}")
            for row in rows:
                print(f"  article {row.article_id} {row.document!r}: export {row.export_chars:,} chars · content "
                      f"{row.content_chars:,} · trimmed {row.graph_chars:,} · #mg:{row.fingerprint} · "
                      f"{len(per_doc[row.evidence_sha256])} statement(s) in the final benchmark")
        elif args.command == "sizes":
            for article_id in args.article_ids:
                print(_sizes_line(article_id, args.exports_dir))
        elif args.command == "write-prompt":
            target = PROMPT_DIR / MVKG_SYSTEM_FILE
            text = derive_mvkg_system((PROMPT_DIR / AN_SYSTEM_FILE).read_text(encoding="utf-8"))
            current = target.read_text(encoding="utf-8") if target.is_file() else None
            if args.check:
                print(f"{target}: {'matches' if current == text else 'DIFFERS FROM'} AN + the declared blocks")
                return 0 if current == text else 1
            write_text_retry(target, text)
            print(f"{target}: written ({len(text):,} chars)")
        elif args.command == "split-pin":
            for half, path in split_pin(args.pin, out_dir=args.out_dir).items():
                print(f"{half}: {path} ({len(read_items(path))} statement(s))")
    except MvkgError as exc:
        print(f"STOP: {exc}")
        return 2
    return 0


if __name__ == "__main__":
    sys.exit(_main())
