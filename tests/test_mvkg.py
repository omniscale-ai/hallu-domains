"""``src/mvkg.py``: fetching and freezing MVKG exports (mocked HTTP, no network), the API key from ``.env``
only, the trim, the article map, the store, the ``#mg:`` fingerprint and the per-half pin split."""

from __future__ import annotations

import copy
import hashlib
import json
from pathlib import Path
from typing import Any

import pytest

from src import mvkg as M
from src.artifacts import read_items
from src.final_benchmark import text_sha256

KEY = "mkp_test_0123456789abcdef"
#: A made-up server address for the fake clients (no request leaves the test).
URL = "http://mvkg.test:8000"


# ── a minimal export shaped like MVKG's (article 5674's field names) ─────────────────────────────────
def _entry() -> dict[str, Any]:
    content = {
        "method_name": "intrinsic suite", "canonical_name": "intrinsic suite", "full_name": None, "aliases": [],
        "description": "", "category": "tokenizer_evaluation",
        "claims": [{
            "text": "Greedy inference works well.", "claim_type": "performance", "attribution": "original_result",
            "attributed_source": "", "conditions": ["English language"], "evidence_refs": ["Table 3"],
            "evidence": "The proposed suite ranks the four segmenters in the expected order.",
            "evidence_status": "locator_present", "evidence_type": "controlled_experiment",
            "confidence_self": 0.9, "extraction_confidence": 0.95, "evidence_strength": "strong",
            "provenance": [{"evidence": "The proposed suite ranks the four segmenters in the expected order.",
                            "page": 2, "char_offset": 5456, "page_offset": 1323, "length": 142, "chunk": 0,
                            "page_source": "text_offset"}],
        }],
        "results": [{"method": "longest prefix", "score": 0.8584, "chunks": [0], "task": "Morphological"}],
        "citations": [{"name": "Sennrich et al.", "year": 2016, "extractor_version": "prior_methods_v2",
                       "section": "", "quote_offset": 1148}],
        "competitions": [{"name": "BPE", "margin": 0, "winner": "self", "self_score": 0}],
        "contributions": [{"kind": "benchmark", "named": False, "quote": "We create and release a benchmark."}],
        "tasks": [{"name": "Intrinsic evaluation", "evidence_status": "unlocated"}],
        "reproducibility": {"repro_score": 0.6, "code_url": "https://example.org/code", "seeds_reported": False,
                            "compute_estimate": None},
        "complexity": {}, "intent_vector": {"novelty_signal": 0.6}, "novelty_score": 0.65,
        "disruption_score": None, "cd5": None, "cd5_at": None, "cd5_skipped_reason": "no_base_methods",
        "maturity_stage": "", "extraction_confidence": 0.75,
        "diagnostics": {"prior_methods": {"extractor_version": "prior_methods_v2", "total": 8}},
        "wikidata_qid": "", "iri": "", "kb_description": "", "source_kb": "none", "kb_confidence": 0,
        "paper_id": "temp", "paper_title": "2024.acl-short.73", "year": 2024,
    }
    entry = dict(content)
    entry["raw_candidates"] = {"method_name": "draft", "claims": []}
    entry["validated_facts"] = copy.deepcopy(content)
    return entry


def _export(article_id: int = 5674, extraction_hash: str = "a" * 64, updated_at: str = "2026-10-29T06:22:32") -> str:
    """Serialised with spaces on purpose: a re-serialisation would differ, so a test can tell MVKG's own bytes kept
    from the export rewritten."""
    return json.dumps({"article_id": article_id, "extraction_result": [_entry()],
                       "extraction_hash": extraction_hash, "updated_at": updated_at}, separators=(", ", ": "))


def _tool_body(msg_id: int, export_text: str, *, revision: str | None = None,
               copies: dict[str, Any] | None = None) -> str:
    """A tools/call answer the way MVKG sends one (as seen live): a one-line text naming the revision, the
    export's four keys copied at the result's top level, and the export itself as structuredContent."""
    export = json.loads(export_text)
    text = f"Extraction revision {revision or export['extraction_hash']}."
    parts = ['"content":[{"type":"text","text":' + json.dumps(text) + '}]']
    parts += [f'"{k}":{json.dumps(v)}' for k, v in (export if copies is None else copies).items()]
    parts.append('"structuredContent":' + export_text)
    return '{"jsonrpc":"2.0","id":%d,"result":{%s}}' % (msg_id, ",".join(parts))


# ── a fake MVKG endpoint ──────────────────────────────────────────────────────────────────────────────
class _Resp:
    def __init__(self, status: int, payload: Any = None, *, content_type: str = "application/json",
                 text: str | None = None, headers: dict[str, str] | None = None) -> None:
        self.status_code = status
        self.headers = {"Content-Type": content_type, **(headers or {})}
        self.text = text if text is not None else ("" if payload is None else json.dumps(payload))
        self.content = self.text.encode("utf-8")

    def json(self) -> Any:
        return json.loads(self.text)


class _FakeHTTP:
    """MVKG's MCP endpoint, offline. ``result`` replaces the tool result; ``body`` the whole tools/call answer;
    ``status`` / ``error_body`` an HTTP error; ``raise_exc`` a transport failure."""

    def __init__(self, exports: dict[int, str], *, sse: bool = False, status: int = 200,
                 session_id: str | None = None, result: dict[str, Any] | None = None,
                 body: Any = None, error_body: str | None = None, raise_exc: Exception | None = None,
                 statuses: dict[int, str] | None = None, page_size: int = 200) -> None:
        self.exports, self.sse, self.status, self.session_id = exports, sse, status, session_id
        self.result, self.body, self.error_body, self.raise_exc = result, body, error_body, raise_exc
        #: articles.list: id -> MVKG status (default: every export "completed"), paged by `page_size`
        self.statuses = statuses if statuses is not None else {a: "completed" for a in exports}
        self.page_size = page_size
        self.calls: list[tuple[dict[str, Any], dict[str, str]]] = []

    def _listing(self, msg_id: int, page: int) -> str:
        import json as _json

        ids = sorted(self.statuses)
        pages = max(1, -(-len(ids) // self.page_size))
        chunk = ids[(page - 1) * self.page_size: page * self.page_size]
        body = {"items": [{"id": a, "status": self.statuses[a], "title": f"t{a}", "collection_id": 20} for a in chunk],
                "page": page, "page_size": self.page_size, "pages": pages, "total": len(ids)}
        return _json.dumps({"jsonrpc": "2.0", "id": msg_id, "result": {
            "content": [{"type": "text", "text": f"{len(chunk)} articles"}], **body, "structuredContent": body}})

    def post(self, url: str, json: dict[str, Any] | None = None, headers: dict[str, str] | None = None,
             timeout: float | None = None) -> _Resp:
        import json as _json

        self.calls.append((json, dict(headers or {})))
        if self.raise_exc is not None:
            raise self.raise_exc
        if self.status != 200:
            default = _json.dumps({"jsonrpc": "2.0", "id": json.get("id"),
                                   "error": {"code": -32000, "message": "Authentication required."}})
            return _Resp(self.status, text=self.error_body if self.error_body is not None else default)
        extra = {"Mcp-Session-Id": self.session_id} if self.session_id else {}
        if json["method"] == "notifications/initialized":
            return _Resp(202, headers=extra)
        if json["method"] == "initialize":
            text = _json.dumps({"jsonrpc": "2.0", "id": json["id"], "result": {"protocolVersion": "2024-11-05"}})
        elif json["params"]["name"] == "articles.list":
            text = self._listing(json["id"], json["params"]["arguments"].get("page", 1))
        elif self.result is not None:
            text = _json.dumps({"jsonrpc": "2.0", "id": json["id"], "result": self.result})
        elif self.body is not None:
            text = self.body(json["id"]) if callable(self.body) else self.body
        else:
            text = _tool_body(json["id"], self.exports[json["params"]["arguments"]["article_id"]])
        if self.sse:
            return _Resp(200, content_type="text/event-stream", text="event: message\ndata: " + text + "\n\n",
                         headers=extra)
        return _Resp(200, text=text, headers=extra)


# ── the server address and the API key: .env only, the key never shown ────────────────────────────────
def test_the_server_address_is_read_from_env_file_and_has_no_default(tmp_path) -> None:
    env = tmp_path / ".env"
    with pytest.raises(M.MvkgError, match="MVKG_URL is not set"):
        M.load_base_url(env_file=env)
    env.write_text("MVKG_URL=http://REPLACE_ME:8000\n", encoding="utf-8")
    with pytest.raises(M.MvkgError, match="MVKG_URL is not set"):
        M.load_base_url(env_file=env)
    env.write_text("MVKG_URL=http://mvkg.test:8000/\n", encoding="utf-8")
    assert M.load_base_url(env_file=env) == "http://mvkg.test:8000"


def test_the_key_is_read_from_env_file_only_and_never_shown(tmp_path, monkeypatch) -> None:
    env = tmp_path / ".env"
    monkeypatch.setenv(M.API_KEY_ENV, KEY)            # the process environment is not a source
    with pytest.raises(M.MvkgError) as missing:
        M.load_api_key(env_file=env)
    assert M.API_KEY_ENV in str(missing.value) and KEY not in str(missing.value)
    env.write_text(f"OTHER=1\n{M.API_KEY_ENV}=mkp_REPLACE_ME\n", encoding="utf-8")
    with pytest.raises(M.MvkgError, match="not set"):
        M.load_api_key(env_file=env)
    env.write_text(f"{M.API_KEY_ENV}=sk-not-an-mvkg-key-123\n", encoding="utf-8")
    with pytest.raises(M.MvkgError) as wrong:
        M.load_api_key(env_file=env)
    assert "sk-not-an-mvkg-key-123" not in str(wrong.value) and "mkp_" in str(wrong.value)
    env.write_text(f"{M.API_KEY_ENV}={KEY}\n", encoding="utf-8")
    assert M.load_api_key(env_file=env) == KEY
    assert KEY not in repr(M.McpClient(KEY, base_url=URL, http=_FakeHTTP({})))


# ── fetch: JSON-RPC over HTTP with a Bearer key ───────────────────────────────────────────────────────
@pytest.mark.parametrize("sse", [False, True])
def test_a_fetch_initializes_then_calls_the_extraction_tool_with_the_bearer_key(sse) -> None:
    http = _FakeHTTP({5674: _export()}, sse=sse, session_id="s-1")
    client = M.McpClient(KEY, base_url="http://mvkg.test:8000/", http=http)
    assert client.url == "http://mvkg.test:8000/api/mcp/v1"
    assert M.fetch_export_text(client, 5674) == _export()
    methods = [payload["method"] for payload, _ in http.calls]
    assert methods == ["initialize", "notifications/initialized", "tools/call"]
    assert http.calls[2][0]["params"] == {"name": "articles.get_extraction", "arguments": {"article_id": 5674}}
    assert all(h["Authorization"] == f"Bearer {KEY}" for _, h in http.calls)
    assert http.calls[2][1].get("Mcp-Session-Id") == "s-1"        # the session id is echoed back


def test_a_refused_key_stops_without_showing_it() -> None:
    client = M.McpClient(KEY, base_url=URL, http=_FakeHTTP({}, status=401))
    with pytest.raises(M.MvkgError) as exc:
        M.fetch_export_text(client, 5674)
    assert "401" in str(exc.value) and KEY not in str(exc.value)


def test_the_export_is_mvkgs_own_text_for_structured_content_not_a_rewrite() -> None:
    text = _export()
    got = M.fetch_export_text(M.McpClient(KEY, base_url=URL, http=_FakeHTTP({5674: text})), 5674)
    assert got == text and got != json.dumps(json.loads(text), separators=(",", ":"))
    # a server answering with the export as its only text part (another MCP server's way) is read as that text
    plain = _FakeHTTP({}, result={"content": [{"type": "text", "text": text}]})
    assert M.fetch_export_text(M.McpClient(KEY, base_url=URL, http=plain), 5674) == text


@pytest.mark.parametrize("fake, why", [
    (dict(result={"isError": True, "content": [{"type": "text", "text": "article not in your collections"}]}),
     "returned an error"),
    (dict(body=lambda i: _tool_body(i, _export(), revision="b" * 64)), "another revision"),
    (dict(body=lambda i: _tool_body(i, _export(), copies={"extraction_hash": "b" * 64})), "two different copies"),
    (dict(result={"content": [{"type": "text", "text": "Extraction revision x."}]}), "unexpected tool result shape"),
    (dict(result={"content": []}), "unexpected tool result shape"),
])
def test_a_tool_error_or_an_odd_result_stops(fake, why) -> None:
    client = M.McpClient(KEY, base_url=URL, http=_FakeHTTP({}, **fake))
    with pytest.raises(M.MvkgError, match=why):
        M.fetch_export_text(client, 5674)


def test_no_error_path_shows_the_key() -> None:
    echo = '{"detail": "bad request with Authorization: Bearer ' + KEY + '"}'
    for fake in (_FakeHTTP({}, status=500, error_body=echo),
                 _FakeHTTP({}, result={"isError": True, "content": [{"type": "text", "text": "denied " + KEY}]}),
                 _FakeHTTP({}, raise_exc=RuntimeError("connection reset while sending Bearer " + KEY))):
        with pytest.raises(M.MvkgError) as exc:
            M.fetch_export_text(M.McpClient(KEY, base_url=URL, http=fake), 5674)
        assert KEY not in str(exc.value), str(exc.value)
        assert exc.value.__cause__ is None
        assert exc.value.__context__ is None or exc.value.__suppress_context__


@pytest.mark.parametrize("text, why", [
    ("not json", "not JSON"),
    (json.dumps({"article_id": 1, "extraction_result": [{}]}), "expected exactly the keys"),
    (json.dumps({"article_id": 1, "extraction_result": [{}, {}], "extraction_hash": "h", "updated_at": "t"}),
     "exactly one extraction"),
    (json.dumps({"article_id": "1", "extraction_result": [{}], "extraction_hash": "h", "updated_at": "t"}),
     "not what an export carries"),
])
def test_an_export_of_another_shape_is_refused(text, why) -> None:
    with pytest.raises(M.MvkgError, match=why):
        M.parse_export(text)


# ── freeze: saved unchanged, never overwritten ────────────────────────────────────────────────────────
def test_freeze_saves_the_export_byte_for_byte_and_records_its_hash(tmp_path) -> None:
    text = _export()
    frozen = M.freeze_export(5674, M.McpClient(KEY, base_url=URL, http=_FakeHTTP({5674: text})), exports_dir=tmp_path)
    assert frozen.status == "written" and frozen.extraction_hash == "a" * 64
    assert (tmp_path / "5674.json").read_bytes() == text.encode("utf-8")
    meta = json.loads((tmp_path / "5674.meta.json").read_text(encoding="utf-8"))
    assert meta["extraction_hash"] == "a" * 64 and meta["updated_at"] == "2026-10-29T06:22:32"
    assert meta["export_sha256"] == hashlib.sha256(text.encode("utf-8")).hexdigest()
    assert KEY not in (tmp_path / "5674.meta.json").read_text(encoding="utf-8")
    again = M.freeze_export(5674, M.McpClient(KEY, base_url=URL, http=_FakeHTTP({5674: text})), exports_dir=tmp_path)
    assert again.status == "unchanged"


@pytest.mark.parametrize("changed", [
    _export(extraction_hash="b" * 64, updated_at="2026-11-01T00:00:00"),                    # a re-extraction
    _export(updated_at="2026-11-01T00:00:00"),                                              # same hash, other bytes
])
def test_a_changed_export_is_reported_and_never_written_over(tmp_path, changed) -> None:
    M.freeze_export(5674, M.McpClient(KEY, base_url=URL, http=_FakeHTTP({5674: _export()})), exports_dir=tmp_path)
    before = (tmp_path / "5674.json").read_bytes()
    with pytest.raises(M.ExportChanged) as exc:
        M.freeze_export(5674, M.McpClient(KEY, base_url=URL, http=_FakeHTTP({5674: changed})), exports_dir=tmp_path)
    assert "NOT overwritten" in str(exc.value) and "a" * 64 in str(exc.value)
    assert (tmp_path / "5674.json").read_bytes() == before


def test_an_answer_for_another_article_and_a_file_changed_on_disk_are_refused(tmp_path) -> None:
    with pytest.raises(M.MvkgError, match="answered for article 5675"):
        M.freeze_export(5674, M.McpClient(KEY, base_url=URL, http=_FakeHTTP({5674: _export(article_id=5675)})),
                        exports_dir=tmp_path)
    M.freeze_export(5674, M.McpClient(KEY, base_url=URL, http=_FakeHTTP({5674: _export()})), exports_dir=tmp_path)
    (tmp_path / "5674.json").write_text(_export().replace("Greedy", "Greedier"), encoding="utf-8")
    with pytest.raises(M.MvkgError, match="changed on disk"):
        M.load_frozen_export(5674, tmp_path)


def test_a_missing_meta_is_restored_and_a_missing_export_only_when_the_meta_matches(tmp_path) -> None:
    text = _export()
    client = M.McpClient(KEY, base_url=URL, http=_FakeHTTP({5674: text}))
    M.freeze_export(5674, client, exports_dir=tmp_path)
    (tmp_path / "5674.meta.json").unlink()                         # stopped between the two writes
    assert M.freeze_export(5674, client, exports_dir=tmp_path).status == "meta restored"
    M.load_frozen_export(5674, tmp_path)                           # usable again
    (tmp_path / "5674.json").unlink()                              # the export gone, its meta kept
    assert M.freeze_export(5674, client, exports_dir=tmp_path).status == "export restored"
    assert (tmp_path / "5674.json").read_bytes() == text.encode("utf-8")
    (tmp_path / "5674.json").unlink()
    changed = M.McpClient(KEY, base_url=URL, http=_FakeHTTP({5674: _export(extraction_hash="b" * 64)}))
    with pytest.raises(M.ExportChanged, match="Nothing was written"):
        M.freeze_export(5674, changed, exports_dir=tmp_path)
    assert not (tmp_path / "5674.json").exists()
    meta = json.loads((tmp_path / "5674.meta.json").read_text(encoding="utf-8"))
    assert meta["extraction_hash"] == "a" * 64                     # the old record is not replaced


def test_a_meta_that_no_longer_describes_its_export_stops(tmp_path) -> None:
    client = M.McpClient(KEY, base_url=URL, http=_FakeHTTP({5674: _export()}))
    M.freeze_export(5674, client, exports_dir=tmp_path)
    meta = tmp_path / "5674.meta.json"
    meta.write_text(json.dumps({**json.loads(meta.read_text(encoding="utf-8")), "export_sha256": "0" * 64}),
                    encoding="utf-8")
    with pytest.raises(M.MvkgError, match="does not describe"):
        M.freeze_export(5674, client, exports_dir=tmp_path)


# ── the trim ──────────────────────────────────────────────────────────────────────────────────────────
def test_the_trim_drops_exactly_the_list_at_the_right_depths() -> None:
    entry = _entry()
    pristine = copy.deepcopy(entry)
    t = M.trim_extraction(entry)
    assert entry == pristine                                            # the export stays whole
    for gone in ("validated_facts", "raw_candidates", "intent_vector", "novelty_score", "disruption_score",
                 "cd5", "cd5_at", "cd5_skipped_reason", "maturity_stage", "extraction_confidence", "diagnostics",
                 "wikidata_qid", "iri", "kb_description", "source_kb", "kb_confidence"):
        assert gone not in t, gone
    claim = t["claims"][0]
    for gone in ("confidence_self", "extraction_confidence", "evidence_strength", "attributed_source",
                 "provenance"):                                         # attributed_source: empty here
        assert gone not in claim, gone
    assert claim["evidence"] == "The proposed suite ranks the four segmenters in the expected order."  # its own quote stays
    assert '"page"' not in M.render_graph(t)                            # the PDF's pages went with provenance
    assert t["results"] == [{"method": "longest prefix", "score": 0.8584, "task": "Morphological"}]
    assert t["citations"] == [{"name": "Sennrich et al.", "year": 2016}]            # quote_offset: a position
    assert t["reproducibility"] == {"code_url": "https://example.org/code", "seeds_reported": False}


def test_the_trim_keeps_quotes_page_refs_attribution_and_zero_and_false() -> None:
    t = M.trim_extraction(_entry())
    claim = t["claims"][0]
    for kept in ("text", "evidence", "evidence_refs", "attribution", "conditions", "evidence_status"):
        assert kept in claim, kept
    # 0 is a value; self_score is the paper's own result in the comparison, content like margin and winner
    assert t["competitions"] == [{"name": "BPE", "margin": 0, "winner": "self", "self_score": 0}]
    assert t["contributions"][0]["named"] is False and t["contributions"][0]["quote"]
    assert t["tasks"] == [{"name": "Intrinsic evaluation", "evidence_status": "unlocated"}]
    entry = _entry()
    entry["claims"][0]["attributed_source"] = "Smith et al."
    assert M.trim_extraction(entry)["claims"][0]["attributed_source"] == "Smith et al."
    for empty in ("full_name", "aliases", "description", "complexity"):
        assert empty not in t, empty


def test_the_trim_drops_empty_list_elements_and_keeps_mvkgs_key_order() -> None:
    entry = {"b": [None, "", " ", {}, [], {"x": None}, "kept"], "a": {"chunk": 1}, "c": 1}
    assert M.trim_extraction(entry) == {"b": ["kept"], "c": 1}
    assert list(M.trim_extraction(_entry())) == [k for k in _entry() if k in M.trim_extraction(_entry())]


def test_a_paths_rule_applies_only_at_its_path() -> None:
    entry = {"results": [{"chunks": [0], "score": 1}], "tasks": [{"chunks": [1], "name": "t"}],
             "reproducibility": {"repro_score": 0.6, "code_url": "u"}, "other": {"repro_score": 0.1}}
    t = M.trim_extraction(entry)
    assert t["results"] == [{"score": 1}] and t["tasks"] == [{"chunks": [1], "name": "t"}]
    assert t["reproducibility"] == {"code_url": "u"} and t["other"] == {"repro_score": 0.1}
    assert M.trim_extraction({"x": {"novelty_score": 1}}) == {"x": {"novelty_score": 1}}   # paper-level: top only


def test_the_rendering_is_compact_deterministic_and_unescaped() -> None:
    t = M.trim_extraction({"name": "Prüfung – “quoted”", "n": [1, 2]})
    assert M.render_graph(t) == '{"name":"Prüfung – “quoted”","n":[1,2]}'
    assert M.render_graph(M.trim_extraction(_entry())) == M.render_graph(M.trim_extraction(_entry()))


#: The drop list, declared here exactly (`provenance` and `quote_offset` included; `self_score` kept) with
#: its fingerprint: a change to src.mvkg.TRIM_DROP changes every graph the judge is shown (and a store built before
#: it is refused), so it must be made here too, on purpose. (The 3-statement probe ran under the list without
#: `provenance`, trim 127219663885.)
TRIM_SHA_PINNED: str = "b1b68a90221f"
TOP_LEVEL = {"validated_facts", "raw_candidates", "intent_vector", "novelty_score", "disruption_score", "cd5",
             "cd5_at", "cd5_skipped_reason", "maturity_stage"}
ANYWHERE = {"confidence_self", "extraction_confidence", "evidence_strength", "diagnostics", "extractor_version",
            "wikidata_qid", "iri", "kb_description", "source_kb", "kb_confidence",
            "char_offset", "page_offset", "length", "chunk", "page_source", "quote_offset", "provenance"}
PATHS = {"reproducibility.repro_score", "results[].chunks"}


def test_the_drop_list_is_one_constant_and_its_fingerprint_follows_it() -> None:
    assert M.TRIM_DROP.as_json() == {"top_level": sorted(TOP_LEVEL), "anywhere": sorted(ANYWHERE),
                                     "paths": sorted(PATHS), "drop_empty": True}
    assert M.TRIM_SHA == TRIM_SHA_PINNED
    other = M.TrimSpec(M.TRIM_DROP.top_level, M.TRIM_DROP.anywhere - {"length"}, M.TRIM_DROP.paths)
    assert hashlib.sha256(json.dumps({"drop": other.as_json(), "render": M.RENDER_RULES},
                                     sort_keys=True).encode()).hexdigest()[:12] != M.TRIM_SHA


# ── the article map ───────────────────────────────────────────────────────────────────────────────────
def _map_row(**kw: Any) -> dict[str, Any]:
    row = {"evidence_sha256": "1" * 64, "article_id": 5674, "collection_id": 20, "mvkg_title": "2024.acl-short.73",
           "document": "2024.acl-short.73", "extraction_tokens": None, "pdf_sha256": None}
    row.update(kw)
    return row


def _write_jsonl(path: Path, rows: list[dict[str, Any]]) -> Path:
    path.write_text("".join(json.dumps(r) + "\n" for r in rows), encoding="utf-8")
    return path


def test_the_committed_map_holds_the_test_papers_by_title_and_the_trial_by_upload() -> None:
    links = M.read_article_map()
    by_title = {(link.article_id, link.document, link.collection_id) for link in links.values() if link.mvkg_title}
    assert by_title == {(5674, "2024.acl-short.73", 20), (5675, "2023.acl-long.154", 20)}
    by_upload = [link for link in links.values() if link.mvkg_title is None]
    # the 20 trial uploads (5678-5697), then the other 41 research papers (5698-5738): TRIVIA+'s
    # general documents are no longer uploaded, so none of the 41 is one
    assert sorted(link.article_id for link in by_upload) == list(range(5678, 5739))
    assert not [link.document for link in by_upload
                if link.article_id >= 5698 and link.document.startswith(("nq_", "trivia_", "msmarco"))]
    assert all(link.pdf_sha256 and len(link.pdf_sha256) == 64 and link.collection_id == 20 for link in by_upload)
    assert all(link.extraction_tokens is None for link in links.values())       # never estimated
    per_doc = M.check_map_against_benchmark(links)
    assert {"cap:en-tst-344", "cap:en-val-101", "cap:en-val-71"} <= {i for ids in per_doc.values() for i in ids}
    text = M.ARTICLE_MAP.read_text(encoding="utf-8")
    assert "List of" not in text and "Pitch Perfect" not in text      # no MVKG title (a TRIVIA+ document's own text)


@pytest.mark.parametrize("rows, why", [
    ([_map_row(), _map_row(article_id=5675)], "mapped twice"),
    ([_map_row(), _map_row(evidence_sha256="2" * 64)], "two documents"),
    ([_map_row(extraction_tokens={"input_tokens": 1.5})], "never an estimate"),
    ([_map_row(evidence_sha256="xyz")], "not a sha256"),
    ([{**_map_row(), "note": "?"}], "expected the fields"),
    ([_map_row(mvkg_title=None)], "no identity check"),
    ([_map_row(mvkg_title=None, pdf_sha256="abc")], "pdf_sha256 is not a sha256"),
])
def test_a_bad_map_stops(tmp_path, rows, why) -> None:
    with pytest.raises(M.MvkgError, match=why):
        M.read_article_map(_write_jsonl(tmp_path / "map.jsonl", rows))


def test_a_mapped_document_must_be_a_benchmark_document_and_its_paper(tmp_path) -> None:
    links = {"1" * 64: M.ArticleLink("1" * 64, 5674, 20, "t", "2024.acl-short.73")}
    digests = _write_jsonl(tmp_path / "d.jsonl", [{"item_id": "cap:x", "evidence_sha256": "1" * 64}])
    items = _write_jsonl(tmp_path / "i.jsonl", [{"item_id": "cap:x", "benchmark": "cap",
                                                 "strata": {"paper": "2023.acl-long.154"}}])
    with pytest.raises(M.MvkgError, match="name paper"):
        M.check_map_against_benchmark(links, digests=digests, item_files=[items])
    with pytest.raises(M.MvkgError, match="in no statement"):
        M.check_map_against_benchmark(links, digests=_write_jsonl(tmp_path / "e.jsonl", []), item_files=[items])


# ── the store, its view and the fingerprint ───────────────────────────────────────────────────────────
def _frozen_store(tmp_path: Path, title: str = "2024.acl-short.73") -> tuple[Path, dict[str, M.ArticleLink]]:
    M.freeze_export(5674, M.McpClient(KEY, base_url=URL, http=_FakeHTTP({5674: _export()})), exports_dir=tmp_path / "x")
    links = {"1" * 64: M.ArticleLink("1" * 64, 5674, 20, title, "2024.acl-short.73")}
    return tmp_path / "graphs_mvkg_t.jsonl", links


def test_the_store_is_built_from_the_frozen_export_and_read_back(tmp_path) -> None:
    out, links = _frozen_store(tmp_path)
    [row] = M.build_store(links, out, exports_dir=tmp_path / "x")
    assert row.graph == M.render_graph(M.trim_extraction(_entry())) and row.trim_sha == M.TRIM_SHA
    assert row.extraction_hash == "a" * 64 and row.extraction_tokens is None
    store = M.MvkgStore(out).load()
    assert len(store) == 1 and store.get("1" * 64) == row
    assert M.build_store(links, out, exports_dir=tmp_path / "x") == [row]            # same content: no refusal


def test_the_store_refuses_a_wrong_title_a_bad_name_a_stale_trim_and_a_hand_edit(tmp_path) -> None:
    out, links = _frozen_store(tmp_path, title="2023.acl-long.154")
    with pytest.raises(M.MvkgError, match="check the article id"):
        M.build_store(links, out, exports_dir=tmp_path / "x")
    _, links = _frozen_store(tmp_path)
    with pytest.raises(M.MvkgError, match="graphs_mvkg_"):
        M.build_store(links, tmp_path / "mvkg.jsonl", exports_dir=tmp_path / "x")
    M.build_store(links, out, exports_dir=tmp_path / "x")
    row = json.loads(out.read_text(encoding="utf-8"))
    out.write_text(json.dumps({**row, "trim_sha": "000000000000"}) + "\n", encoding="utf-8")
    with pytest.raises(M.MvkgError, match="another drop list"):
        M.MvkgStore(out).load()
    out.write_text(json.dumps({**row, "graph": row["graph"] + " "}) + "\n", encoding="utf-8")
    with pytest.raises(M.MvkgError, match="edited by hand"):
        M.MvkgStore(out).load()
    out.write_text(json.dumps({**row, "graph": "{}"}) + "\n", encoding="utf-8")
    with pytest.raises(M.MvkgError, match="other content"):
        M.build_store(links, out, exports_dir=tmp_path / "x")


def test_each_statement_gets_its_own_documents_graph_or_is_named_missing(tmp_path) -> None:
    out, links = _frozen_store(tmp_path)
    doc = "The document text."
    links = {text_sha256(doc): M.ArticleLink(text_sha256(doc), 5674, 20, "2024.acl-short.73", "d")}
    M.build_store(links, out, exports_dir=tmp_path / "x")
    store = M.MvkgStore(out).load()
    found, missing = M.graphs_for([{"item_id": "a", "evidence": doc}, {"item_id": "b", "evidence": "Other."}],
                                  store)
    assert list(found) == ["a"] and missing == ["b"]


def test_the_graph_joins_the_cache_key_and_a_changed_graph_changes_it(tmp_path) -> None:
    out, links = _frozen_store(tmp_path)
    [row] = M.build_store(links, out, exports_dir=tmp_path / "x")
    assert M.score_cache_item_id("cap:en-val-71", row.fingerprint) == f"cap:en-val-71#mg:{row.fingerprint}"
    assert row.fingerprint == hashlib.sha256(row.graph.encode("utf-8")).hexdigest()[:12]
    changed = M.MvkgGraph(**{**row.__dict__, "graph": row.graph.replace("Greedy", "Greedier")})
    assert changed.fingerprint != row.fingerprint
    prompts = M.load_mvkg_judge_prompts()
    item = {"item_id": "cap:en-val-71", "evidence": "DOC", "candidate": "CLAIM", "query": "Q?"}
    messages, call_id = M.judge_request(item, row, prompts)
    assert call_id == f"cap:en-val-71#mg:{row.fingerprint}"
    user = messages[1]["content"]
    assert user.index("DOC") < user.index(row.graph) < user.index("Q?") < user.index("CLAIM")
    no_query, _ = M.judge_request({**item, "query": None}, row, prompts)
    assert "QUERY:" not in no_query[1]["content"]


def test_the_manifest_record_names_every_article_hash_and_leaves_tokens_null(tmp_path) -> None:
    out, links = _frozen_store(tmp_path)
    [row] = M.build_store(links, out, exports_dir=tmp_path / "x")
    record = M.provenance(M.MvkgStore(out).load(), {"i1": row, "i2": row}, prompt_sha256="p")
    [article] = record["articles"]
    assert article["extraction_hash"] == "a" * 64 and article["extraction_tokens"] is None
    assert article["n_statements"] == 2 and record["trim_sha"] == M.TRIM_SHA and record["condition"] == "MGN"
    extras = M.prediction_extras(row, store_path=out)
    assert extras["mvkg_graph_fingerprint"] == row.fingerprint and row.graph not in json.dumps(extras)


# ── the per-half pin split ────────────────────────────────────────────────────────────────────────────
def test_a_trial_pin_is_split_across_the_halves_in_its_own_order(tmp_path) -> None:
    sci = _write_jsonl(tmp_path / "sci.jsonl", [{"item_id": "s1"}, {"item_id": "s2"}])
    gen = _write_jsonl(tmp_path / "gen.jsonl", [{"item_id": "g1"}])
    pin = _write_jsonl(tmp_path / "trial.jsonl", [{"item_id": "s2"}, {"item_id": "g1"}, {"item_id": "s1"}])
    written = M.split_pin(pin, halves={"scientific": sci, "general": gen})
    assert [r["item_id"] for r in read_items(written["scientific"])] == ["s2", "s1"]
    assert [r["item_id"] for r in read_items(written["general"])] == ["g1"]
    assert written["scientific"].with_suffix(".sha256").exists()
    bad = _write_jsonl(tmp_path / "bad.jsonl", [{"item_id": "zz"}])
    with pytest.raises(M.MvkgError, match="not exactly one"):
        M.split_pin(bad, halves={"scientific": sci, "general": gen})


# ── the trial's documents, mapped from the upload record; MVKG's status before a freeze ───────────────
def _uploads_setup(tmp_path: Path) -> dict[str, Path]:
    pdfs = tmp_path / "pdfs"
    pdfs.mkdir()
    (pdfs / "nq_aaa.pdf").write_bytes(b"%PDF-1.4 nq")
    (pdfs / "cap.pdf").write_bytes(b"%PDF-1.4 cap")
    sha = {name: hashlib.sha256((pdfs / name).read_bytes()).hexdigest() for name in ("nq_aaa.pdf", "cap.pdf")}
    manifest = _write_jsonl(tmp_path / "manifest.jsonl", [
        {"doc": "nq_aaa", "pdf_path": str(pdfs / "nq_aaa.pdf"), "pdf_sha256": sha["nq_aaa.pdf"],
         "evidence_sha256": "1" * 64, "item_ids": ["triviaplus:x"]},
        {"doc": "2021.naacl-main.208", "pdf_path": str(pdfs / "cap.pdf"), "pdf_sha256": sha["cap.pdf"],
         "evidence_sha256": "2" * 64, "item_ids": ["cap:y"]}])
    uploads = _write_jsonl(tmp_path / "uploads.jsonl", [
        {"doc": "nq_aaa", "mvkg_article_id": 5678, "mvkg_collection_id": 20, "pdf_path": str(pdfs / "nq_aaa.pdf"),
         "pdf_sha256": sha["nq_aaa.pdf"], "item_id": "triviaplus:x", "answer": {"text": "Uploaded article 5678"}},
        {"doc": "2021.naacl-main.208", "mvkg_article_id": 5680, "mvkg_collection_id": 20,
         "pdf_path": str(pdfs / "cap.pdf"), "pdf_sha256": sha["cap.pdf"], "item_id": "cap:y",
         "answer": {"text": "Uploaded article 5680"}}])
    digests = _write_jsonl(tmp_path / "digests.jsonl", [{"item_id": "triviaplus:x", "evidence_sha256": "1" * 64},
                                                        {"item_id": "cap:y", "evidence_sha256": "2" * 64}])
    items = _write_jsonl(tmp_path / "items.jsonl", [
        {"item_id": "triviaplus:x", "benchmark": "triviaplus", "strata": {}},
        {"item_id": "cap:y", "benchmark": "cap", "strata": {"paper": "2021.naacl-main.208"}}])
    return {"uploads": uploads, "manifest": manifest, "digests": digests, "items": items, "pdfs": pdfs,
            "map": tmp_path / "map.jsonl"}


def _map_uploads(s: dict[str, Path]) -> list[M.ArticleLink]:
    return M.map_from_uploads(s["uploads"], manifest=s["manifest"], map_path=s["map"], digests=s["digests"],
                              item_files=[s["items"]])


def test_uploads_are_mapped_by_their_pdf_without_a_title_and_only_once(tmp_path) -> None:
    s = _uploads_setup(tmp_path)
    added = _map_uploads(s)
    assert [(link.document, link.article_id, link.mvkg_title) for link in added] == [
        ("nq_aaa", 5678, None), ("2021.naacl-main.208", 5680, None)]
    links = M.read_article_map(s["map"])
    assert {link.article_id: link.pdf_sha256 for link in links.values()} == {
        5678: hashlib.sha256(b"%PDF-1.4 nq").hexdigest(), 5680: hashlib.sha256(b"%PDF-1.4 cap").hexdigest()}
    assert _map_uploads(s) == []                                    # nothing new: nothing written twice


@pytest.mark.parametrize("break_it, why", [
    (lambda s: (s["pdfs"] / "nq_aaa.pdf").write_bytes(b"changed"), "no longer the PDF that was uploaded"),
    (lambda s: s["manifest"].write_text(s["manifest"].read_text(encoding="utf-8").replace(
        hashlib.sha256(b"%PDF-1.4 nq").hexdigest(), "f" * 64), encoding="utf-8"), "not the one"),
    (lambda s: s["uploads"].write_text(s["uploads"].read_text(encoding="utf-8").replace(
        "Uploaded article 5678", "Uploaded article 9999"), encoding="utf-8"), "does not name article 5678"),
    (lambda s: _write_jsonl(s["map"], [_map_row(evidence_sha256="1" * 64, article_id=9999)]),
     "already mapped to article 9999"),
    (lambda s: _write_jsonl(s["map"], [_map_row(evidence_sha256="3" * 64, article_id=5678)]),
     "already mapped to document"),
])
def test_an_upload_that_does_not_check_out_stops_before_anything_is_written(tmp_path, break_it, why) -> None:
    s = _uploads_setup(tmp_path)
    break_it(s)
    before = s["map"].read_bytes() if s["map"].exists() else None
    with pytest.raises(M.MvkgError, match=why):
        _map_uploads(s)
    assert (s["map"].read_bytes() if s["map"].exists() else None) == before


def test_a_row_mapped_by_its_upload_builds_without_the_title_check(tmp_path) -> None:
    M.freeze_export(5674, M.McpClient(KEY, base_url=URL, http=_FakeHTTP({5674: _export()})), exports_dir=tmp_path / "x")
    link = M.ArticleLink("1" * 64, 5674, 20, None, "nq_aaa", None, "a" * 64)    # MVKG's title is never consulted
    [row] = M.build_store({link.evidence_sha256: link}, tmp_path / "graphs_mvkg_u.jsonl", exports_dir=tmp_path / "x")
    assert row.mvkg_title is None and row.document == "nq_aaa"
    assert M.MvkgStore(tmp_path / "graphs_mvkg_u.jsonl").load().get("1" * 64) == row


def test_statuses_are_read_page_by_page_and_only_completed_extractions_are_frozen(tmp_path) -> None:
    fake = _FakeHTTP({5674: _export()}, statuses={5674: "completed", 5678: "queued", 5679: "processing"},
                     page_size=2)
    client = M.McpClient(KEY, base_url=URL, http=fake)
    assert M.article_statuses(client) == {5674: "completed", 5678: "queued", 5679: "processing"}
    frozen, waiting = M.freeze_completed([5674, 5678, 5679], client, exports_dir=tmp_path)
    assert [f.article_id for f in frozen] == [5674] and waiting == {5678: "queued", 5679: "processing"}
    assert not (tmp_path / "5678.json").exists()
    with pytest.raises(M.MvkgError, match="not in collection 20"):
        M.freeze_completed([5674, 5675], client, exports_dir=tmp_path)    # 5675: deleted from MVKG


def test_fetch_without_ids_takes_only_mapped_articles_not_yet_frozen(tmp_path) -> None:
    links = {s: M.ArticleLink(s, a, 20, None, f"d{a}", None, "a" * 64)
             for s, a in (("1" * 64, 5674), ("2" * 64, 5678), ("3" * 64, 5679))}
    links["4" * 64] = M.ArticleLink("4" * 64, 7000, 21, None, "other", None, "a" * 64)    # another collection
    (tmp_path / "5674.json").write_text("{}", encoding="utf-8")                           # already frozen
    assert M.articles_to_fetch(links, tmp_path, 20) == [5678, 5679]
