"""Condition ``MGN`` — the judge on AN's lenient + list prompt with each document's MVKG graph beside it.

* its system prompt is AN's with A's receive list swapped for the MVKG one and a reading block appended (re-derived
  from the files, as BRN's and the summary-graph judges' are); AN and GF's user template stay untouched;
* it is registered everywhere GF / BRN are (manifest, results folder, table slug, the one-call cache check, the
  command line);
* src.run refuses it without a store, under a wrapper, and refuses the store on any other condition, before
  anything is read; a statement with no graph stops the run before any call; end to end with a stub client every
  call carries the graph's ``#mg:`` digest and the manifest records each article's extraction_hash.
"""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import Any

import pytest

from src import final_benchmark as FB
from src import mvkg as M
from src import run as run_module
from src.artifacts import write_items, write_sha256
from src.client import ClientStats
from src.final_benchmark import text_sha256
from src.models import MODELS
from src.prompting import PROMPT_DIR, load_prompt_set

#: The file after its review edits (the page-number sentence cut; "tables and figures" -> "figures":
#: MVKG reads a PDF's text, tables stored as text included, never its pictures; and a sentence that a number taken
#: from a table may be in the SOURCE only as a picture). The two probes ran on the first version (system
#: d34c7db3ce2b…, prompt c10dbe2c91e6…). A reviewed edit changes the blocks in src/mvkg.py, re-writes the file
#: (`python -m src.mvkg write-prompt`) and updates these two pins together.
MGN_SYSTEM_SHA: str = "255d4a4c98d5b9519e7c575ae6b9cb569bf72dfd1a69d10170e5bb82c1c91a86"
MGN_PROMPT_SHA: str = "78d4c97fd9371cf1726636bada95899320547064741a6dc0e1a1fa452e6038dc"
#: What it is built from or sits beside, which must not move (pinned by their own tests too).
AN_PROMPT_SHA: str = "b3e89c963db3482ff1abca226050c2868c356ab0f9ba4d93335503578c14a468"


def _receive_list(system: str) -> str:
    start = system.index("You will receive:\n")
    return system[start:system.index("\n\n", start) + 1]


# ── the prompt ────────────────────────────────────────────────────────────────────────────────────────
def test_mgn_is_AN_with_the_mvkg_receive_list_and_a_reading_block_appended() -> None:
    an = (PROMPT_DIR / "condition_an_system.txt").read_text(encoding="utf-8")
    mgn = (PROMPT_DIR / M.MVKG_SYSTEM_FILE).read_text(encoding="utf-8")
    a_list, mgn_list = _receive_list(an), _receive_list(mgn)
    assert a_list == M.A_RECEIVE and mgn_list == M.MVKG_RECEIVE and an.count(a_list) == 1
    assert mgn == an.replace(a_list, mgn_list) + M.MVKG_READING == M.derive_mvkg_system(an)
    assert an.split(a_list, 1)[1] in mgn                     # AN's verdicts and guidance, verbatim


def test_the_receive_block_is_the_summary_graph_kits() -> None:
    from src.summary_graph.kit import A_RECEIVE
    assert M.A_RECEIVE == A_RECEIVE


def test_the_reading_block_says_what_the_task_asks() -> None:
    reading = M.MVKG_READING
    assert reading.startswith("\nReading the SOURCE_GRAPH:\n")
    flat = " ".join(reading.split())                          # phrases checked across the block's line breaks
    for point in ("Another model extracted it", "not evidence", "Check every point",
                  "find it in the SOURCE", '`evidence_status: "unlocated"`', "or with no quote",
                  "nothing behind it", "covers the whole document, not the CANDIDATE",
                  "figures among them", "text, not its pictures", "Never conclude not_mentioned", "graph's silence",
                  "A number the graph took from a table may appear in the SOURCE only in a picture of that table."):
        assert point in flat, point
    # the graphs carry no page numbers (they went with `provenance`), and MVKG reads a
    # table stored as text in the PDF, so neither "page" nor "tables" may be claimed here
    assert "Page numbers" not in reading and "tables" not in reading


def test_the_files_are_the_written_text_and_their_sources_are_untouched() -> None:
    raw = (PROMPT_DIR / M.MVKG_SYSTEM_FILE).read_bytes()
    assert hashlib.sha256(raw).hexdigest() == MGN_SYSTEM_SHA and b"\r\n" not in raw
    prompts = M.load_mvkg_judge_prompts()
    assert prompts.prompt_sha256 == MGN_PROMPT_SHA
    assert load_prompt_set("AN").prompt_sha256 == AN_PROMPT_SHA
    assert M.MVKG_USER_FILE == "condition_gf_user.txt"
    assert prompts.user_template == (PROMPT_DIR / "condition_gf_user.txt").read_text(encoding="utf-8")
    assert run_module.opens_with_document(prompts.user_template)       # the document prompt cache applies
    assert "You are a strict verification assistant" not in prompts.system
    assert "Do not use the verdict\n    not_mentioned for:" in prompts.system


def test_the_write_prompt_command_agrees_with_the_file(capsys) -> None:
    assert M._main(["write-prompt", "--check"]) == 0
    assert "matches" in capsys.readouterr().out


def test_its_cache_keys_never_collide_with_gf_or_an() -> None:
    from src.client import OpenRouterClient
    from src.graph.prompts import load_graph_full_doc_judge_prompts

    client = OpenRouterClient(cache_dir=Path("cache"), api_key="k")
    common = dict(item_id="i1", sub_condition="effort_high")
    keys = {client.cache_key(prompt_condition=c, prompt_sha256=s, **common) for c, s in (
        ("MGN", MGN_PROMPT_SHA), ("GF", load_graph_full_doc_judge_prompts().prompt_sha256),
        ("AN", AN_PROMPT_SHA))}
    assert len(keys) == 3


# ── registration ──────────────────────────────────────────────────────────────────────────────────────
def test_it_is_registered_everywhere_a_run_condition_needs() -> None:
    from src.manifest import _VALID_CONDITIONS
    from src.paths import DETECTOR_BY_CONDITION, auto_tables_name, detector_folder

    assert M.MVKG_CONDITION == "MGN" and "MGN" in _VALID_CONDITIONS
    assert DETECTOR_BY_CONDITION["MGN"] == "llm_with_mvkg_graph_doc"
    assert detector_folder("20261029T000000Z_condMGN_effort_high") == "llm_with_mvkg_graph_doc"
    assert auto_tables_name("effort_high", "claude-sonnet-5-5-cc", prompt_condition="MGN") == (
        "tables_mvkg_lenient2_effort_high_claude_sonnet_5_5_cc")
    assert "MGN" in FB.ONE_CALL_CONDITIONS                   # its cache holds judge calls only (one each)
    assert "MGN" not in FB.LENIENT_OF and "MGN" not in FB.LENIENT_OF.values()
    assert FB.original_prompt_refusal("MGN", "items/items_final_bigpilot_general.jsonl") is None


def test_the_command_line_takes_the_condition_and_the_store(monkeypatch) -> None:
    seen: dict[str, Any] = {}
    monkeypatch.setattr(run_module, "run", lambda **kw: seen.update(kw) or 0)
    assert run_module._main(["--items", "items/items_final_bigpilot_scientific.jsonl", "--condition", "MGN",
                             "--mvkg-graphs", "results/graphs/graphs_mvkg_x.jsonl",
                             "--model", "claude-sonnet-5-5-cc", "--sub", "effort_high"]) == 0
    assert seen["condition"] == "MGN" and seen["mvkg_graphs"] == Path("results/graphs/graphs_mvkg_x.jsonl")


# ── src.run, end to end with a stub client ────────────────────────────────────────────────────────────
def _item(n: int) -> dict[str, Any]:
    gold = ("supported", "contradicted", "not_mentioned")[n % 3]
    return {"item_id": f"climatecheck:test:claim{n:04d}:abs{n:07d}", "benchmark": "climatecheck",
            "domain": "scientific", "task_type": "claim_verification", "cluster_id": f"climatecheck:claim{n:04d}.0",
            "evidence": None, "query": None, "candidate": None, "gold_3class": gold,
            "gold_binary": 0 if gold == "supported" else 1, "gold_label_source": "test", "strata": {},
            "evidence_chars": 50, "candidate_chars": 27, "sample_weight": 1.0}


def _evidence(item_id: str) -> str:
    # two statements share one document (n=1, 2), the third has its own (n=3)
    return "Global mean sea level rose." if not item_id.endswith("3") else "Arctic sea ice declined."


def _hydrated(items: list[dict[str, Any]]) -> list[dict[str, Any]]:
    return [{**i, "evidence": _evidence(i["item_id"]), "candidate": "Sea level rose.", "query": None}
            for i in items]


class _Stub:
    def __init__(self, seen: list[Any]) -> None:
        self.seen, self.stats, self.spec, self.min_interval_s = seen, ClientStats(), MODELS["nemotron"], 0.0

    def call(self, **kwargs):
        self.seen.append(kwargs)
        self.stats.calls += 1
        self.stats.providers.add("Nvidia")

        class _R:
            pass

        result = _R()
        result.body = {"choices": [{"finish_reason": "tool_calls", "message": {
            "content": "", "reasoning": "r", "tool_calls": [{"type": "function", "function": {
                "name": "submit_verdict", "arguments": json.dumps({"verdict": "supported"})}}]}}],
            "provider": "Nvidia", "usage": {"prompt_tokens": 100, "completion_tokens": 50}}
        result.from_cache, result.item_id = False, kwargs["item_id"]
        return result

    def evict(self, **kwargs):
        return False

    def assert_provider_constant(self):
        return None


def _store(tmp_path: Path, documents: list[str]) -> Path:
    path = tmp_path / "graphs_mvkg_test.jsonl"
    rows = []
    for n, doc in enumerate(documents, 1):
        graph = json.dumps({"claims": [{"text": f"claim {n}", "evidence": doc}]}, separators=(",", ":"))
        rows.append(M.MvkgGraph(evidence_sha256=text_sha256(doc), article_id=9000 + n, collection_id=20,
                                mvkg_title=f"paper-{n}", document=f"paper-{n}", extraction_hash=f"{n}" * 64,
                                updated_at="2026-10-29T00:00:00", export_sha256="e" * 64, trim_sha=M.TRIM_SHA,
                                graph=graph, export_chars=1000, content_chars=500).to_json())
    path.write_text("".join(json.dumps(r, sort_keys=True) + "\n" for r in rows), encoding="utf-8")
    return path


@pytest.fixture()
def offline(tmp_path, monkeypatch):
    items_path = tmp_path / "items_test.jsonl"
    write_items(items_path, [_item(n) for n in range(1, 4)])
    write_sha256(items_path)
    monkeypatch.setattr(run_module, "hydrate", _hydrated)
    from src import manifest as manifest_module
    original_write = manifest_module.RunManifest.write
    monkeypatch.setattr(manifest_module.RunManifest, "write",
                        lambda self, manifest_dir=tmp_path / "manifest", **kw: original_write(self, manifest_dir, **kw))
    seen: list[Any] = []
    monkeypatch.setattr(run_module, "_client_for", lambda *a, **k: _Stub(seen))

    def go(condition: str = "MGN", **kw: Any) -> tuple[int, Path | None]:
        out = tmp_path / f"out_{condition}"
        rc = run_module.run(items_path=items_path, condition=condition, sub_condition="reasoning_max", limit=None,
                            pilot=False, cache_dir=tmp_path / f"cache_{condition}", results_dir=out,
                            daily_budget=950, skip_quota_check=True, workers=1, **kw)
        found = list((out / "predictions").glob("predictions_*.jsonl")) if (out / "predictions").is_dir() else []
        return rc, (found[0] if found else None)

    return go, seen, tmp_path


def test_a_run_judges_each_statement_with_its_own_documents_graph(offline) -> None:
    go, seen, tmp_path = offline
    store = _store(tmp_path, ["Global mean sea level rose.", "Arctic sea ice declined."])
    rc, predictions = go(mvkg_graphs=store)
    assert rc == 0 and predictions is not None and "_condMGN_" in predictions.name
    assert len(seen) == 3 and all(c["prompt_condition"] == "MGN" and c.get("tool") is None for c in seen)
    rows = M.MvkgStore(store).load()
    for call in seen:
        item_id, digest = call["item_id"].split("#mg:")
        graph = rows.get(text_sha256(_evidence(item_id)))
        assert digest == graph.fingerprint                                 # the graph joins the cache key
        user = call["messages"][1]["content"]
        assert user.startswith(f"SOURCE:\n{_evidence(item_id)}\n\nSOURCE_GRAPH:\n{graph.graph}\n\n")
        assert "QUERY:" not in user and user.rstrip().endswith("CANDIDATE:\nSea level rose.")
        assert "Reading the SOURCE_GRAPH:" in call["messages"][0]["content"]
        assert call["prompt_sha256"] == MGN_PROMPT_SHA
        # the start marked for the prompt cache runs through the document and its graph
        assert call["cache_prefix"] == f"SOURCE:\n{_evidence(item_id)}\n\nSOURCE_GRAPH:\n{graph.graph}\n\n"
    prefixes = [call["cache_prefix"] for call in sorted(seen, key=lambda c: c["item_id"])]
    assert prefixes[0] == prefixes[1] != prefixes[2]          # one document, one shared start; the other its own
    out = [json.loads(line) for line in predictions.read_text(encoding="utf-8").splitlines() if line.strip()]
    assert [r["prompt_condition"] for r in out] == ["MGN"] * 3
    assert {r["mvkg_article_id"] for r in out} == {9001, 9002}
    run_id = predictions.name[len("predictions_"):-len(".jsonl")]
    manifest = json.loads((tmp_path / "manifest" / f"{run_id}.json").read_text(encoding="utf-8"))
    record = manifest["mvkg"]
    assert record["trim_sha"] == M.TRIM_SHA and record["n_items_graphed"] == 3
    assert [(a["article_id"], a["extraction_hash"], a["extraction_tokens"], a["n_statements"])
            for a in record["articles"]] == [(9001, "1" * 64, None, 2), (9002, "2" * 64, None, 1)]


def test_a_statement_without_a_graph_stops_the_run_before_any_call(offline, capsys) -> None:
    go, seen, tmp_path = offline
    rc, predictions = go(mvkg_graphs=_store(tmp_path, ["Global mean sea level rose."]))
    assert rc == 1 and predictions is None and not seen
    assert "never judges without a graph" in capsys.readouterr().out
    assert not (tmp_path / "manifest").exists()                            # stopped before the manifest


@pytest.mark.parametrize("kwargs, why", [
    (dict(condition="MGN"), "needs the store"),
    (dict(condition="AN", mvkg_graphs=Path("graphs_mvkg_x.jsonl")), "does not read it"),
    (dict(condition="MGN", mvkg_graphs=Path("nowhere/graphs_mvkg_x.jsonl")), "not found"),
])
def test_the_guards_refuse_before_anything_is_read(offline, capsys, kwargs, why) -> None:
    go, seen, _ = offline
    condition = kwargs.pop("condition")
    rc, _ = go(condition, **kwargs)
    assert rc == 1 and not seen and why in capsys.readouterr().out


def test_it_has_no_meaning_under_the_wrapper(offline, capsys) -> None:
    # src.run's own RefChecker check refuses every condition but RC under the wrapper, MGN included, before
    # anything is read (an item file nobody refuses, so it is that check that answers)
    go, seen, tmp_path = offline
    rc, predictions = go("MGN", detector="refchecker", mvkg_graphs=_store(tmp_path, ["x"]))
    out = capsys.readouterr().out
    assert rc == 1 and predictions is None and not seen
    assert "--detector refchecker runs prompt condition 'RC', not 'MGN'" in out


# ── the probe's limits (no call: each refusal comes before the CLI is even looked at) ─────────────────────
def test_the_probe_takes_at_most_six_named_statements_on_the_cli_route(tmp_path) -> None:
    from src import probe_mvkg as P

    common = dict(mvkg_graphs=tmp_path / "graphs_mvkg_x.jsonl", cache_dir=tmp_path / "cache_probe",
                  items_path=Path("items/items_bandmatched_four_scientific.jsonl"))
    with pytest.raises(P.ProbeError, match="between 1 and 6"):
        P.run_probe(item_ids=[f"cap:{n}" for n in range(7)], **common)
    with pytest.raises(P.ProbeError, match="between 1 and 6"):
        P.run_probe(item_ids=["cap:a", "cap:a"], **common)
    with pytest.raises(P.ProbeError, match="Claude Code CLI route only"):
        P.run_probe(item_ids=["cap:a"], model="nemotron", sub_condition="reasoning_max", **common)
    (tmp_path / "cache_probe" / "ab").mkdir(parents=True)
    (tmp_path / "cache_probe" / "ab" / "ab12.json").write_text("{}", encoding="utf-8")
    with pytest.raises(P.ProbeError, match="FRESH cache"):
        P.run_probe(item_ids=["cap:a"], **common)


def test_resume_reads_back_only_this_probes_own_statements(tmp_path) -> None:
    from src import probe_mvkg as P

    cache = tmp_path / "cache_probe"
    (cache / "aa").mkdir(parents=True)
    (cache / "aa" / "aa1.json").write_text(json.dumps({"item_id": "cap:en-val-71#mg:abc#media:def"}),
                                           encoding="utf-8")
    assert P.check_cache_holds_only(cache, {"cap:en-val-71#mg:abc"}) == 1
    (cache / "aa" / "aa2.json").write_text(json.dumps({"item_id": "cap:en-val-99#mg:abc"}), encoding="utf-8")
    with pytest.raises(P.ProbeError, match="another request"):
        P.check_cache_holds_only(cache, {"cap:en-val-71#mg:abc"})


def test_the_cache_mark_lands_after_the_graph_even_with_pictures_in_the_document() -> None:
    from src import media
    from src.run import document_prefix

    picture = "![](images/" + "a" * 64 + ".jpg)"
    graph = M.MvkgGraph(evidence_sha256="1" * 64, article_id=1, collection_id=20, mvkg_title=None, document="d",
                        extraction_hash="h", updated_at="t", export_sha256="e", trim_sha=M.TRIM_SHA,
                        graph='{"claims":[{"text":"x"}]}', export_chars=1, content_chars=1)
    prompts = M.load_mvkg_judge_prompts()
    item = {"item_id": "cap:x", "evidence": f"Intro.\n\n{picture}\n\nTable 1 shows it.", "candidate": "A claim.",
            "query": "What does it show?"}
    messages, _ = M.judge_request(item, graph, prompts)
    prefix = document_prefix(messages, M.cached_through(graph))
    user = messages[1]["content"]
    assert prefix.endswith(graph.graph + "\n\n") and user.startswith(prefix) and "QUERY:" not in prefix
    assert media.document_cut(user, prefix) == len(prefix)    # the mark goes on the block ending with the graph
