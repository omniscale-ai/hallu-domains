"""``src.run`` end to end on the direct API routes: the Anthropic API and OpenAI's
Responses API, for every configuration of the final grid that ``src.run`` drives.

What is pinned, offline (no key, no network — the two client classes are replaced by fakes that
speak the design's normalized body shapes, so ``src.run``'s real dispatch, ``_worker_clients`` and
``_merge_worker_stats`` all run):

* conditions AN, ARN, ACN (over the ARN run's own output), BRN (with a tiny brief store) and RC
  (joint + claim context) on ``claude-sonnet-5-5-api`` (structured output) and ``gpt-6-luna``
  (forced function), each arm's payload reaching the client as the route needs it;
* ``--workers`` 1 / 5 / 50 write the same rows in item order; every worker gets the same spend
  guard, no daily budget and undivided pacing; the manifest's ``api_usage`` is the sum over all of
  them (the run's own client makes no call under workers);
* the spend cap stops a run cleanly mid-run (a prefix of rows, no failure rows, a resume line that
  carries what was spent), ``--spent-usd`` counts against it, ``--max-usd`` is required on a paid
  direct-API run and refused elsewhere, and ``--workers 51`` is refused;
* a refusal is counted (``n_refusals``) and recorded as missing data — never a label, on both
  routes;
* T9 shows the billed usage, fresh vs total, in dollars.
"""

from __future__ import annotations

import hashlib
import json
import re
from itertools import count
from pathlib import Path
from typing import Any

import pytest

from src import api_limits
from src import client_anthropic as client_anthropic_module
from src import client_openai as client_openai_module
from src import run as run_module
from src.api_limits import (
    RateGate, SpendGuard, UsageLedger, anthropic_call_cost, openai_call_cost,
)
from src.artifacts import write_items, write_sha256
from src.briefs import (
    CLAIM_KIND, EVIDENCE_KIND, BriefRecord, BriefStore, claim_input, evidence_input,
    load_brief_prompts, store_key,
)
from src.client import CallResult, ClientStats
from src.critic import CRITIC_TOOL
from src.models import MODELS
from src.parse import PARSE_FAILURE, REFUSAL
from src.rationale import RATIONALE_TOOL_FLAT

VERDICTS = ("supported", "contradicted", "not_mentioned")
SONNET, LUNA = "claude-sonnet-5-5-api", "gpt-6-luna"
API_MODELS = (SONNET, LUNA)
N_ITEMS = 12
#: The fake's usage per call: 1,000 input tokens and 300 output tokens.
#: Sonnet 5.5: 1000 x $2/M + 300 x $10/M = $0.005. GPT-6 Luna: $0.0001 + $0.00015 = $0.00025.
COST_PER_CALL = {SONNET: 0.005, LUNA: 0.00025}


def _item(n: int) -> dict[str, Any]:
    gold = VERDICTS[n % 3]
    return {
        "item_id": f"climatecheck:test:claim{n:04d}:abs{n:07d}",
        "benchmark": "climatecheck", "domain": "scientific",
        "task_type": "claim_verification", "cluster_id": f"climatecheck:claim{n:04d}.0",
        "evidence": None, "query": None, "candidate": None,
        "gold_3class": gold, "gold_binary": 0 if gold == "supported" else 1,
        "gold_label_source": "test", "strata": {}, "evidence_chars": 60,
        "candidate_chars": 27, "sample_weight": 1.0,
    }


ITEM_IDS = [_item(n)["item_id"] for n in range(1, N_ITEMS + 1)]


def _hydrated(item: dict[str, Any]) -> dict[str, Any]:
    """Each statement its own document, so grouping statements by document makes no chains here."""
    return {**item, "evidence": f"Global mean sea level rose 3.4 mm/yr. (abstract {item['item_id'][-7:]})",
            "candidate": "Sea level rise has stopped."}


def _verdict_for(item_id: str) -> str:
    """Deterministic per statement, so runs can be compared row for row."""
    return VERDICTS[int(hashlib.sha256(item_id.encode()).hexdigest(), 16) % 3]


def _base_id(item_id: str) -> str:
    """The statement a (possibly composed) cache item id belongs to: `#br:`, `#ac:`, `#extract`…"""
    return item_id.split("#")[0]


# ── the fake clients ────────────────────────────────────────────────────────────────────
class Script:
    """What the fakes answer, and everything they were handed — shared by every fake of a test."""

    def __init__(self) -> None:
        self.refuse: set[str] = set()
        self.calls: list[dict[str, Any]] = []
        self.built: list[FakeAPIClient] = []


class FakeAPIClient:
    """The direct API clients' interface (design doc, "Both new clients"): the constructor's
    keywords, ``call``, the accounting methods, and the normalized body shapes. The spend guard
    is checked before a "request", the cost is computed with ``src.api_limits`` from the
    provider-shaped usage, added to the guard and the ledger — the real clients' order."""

    script: Script

    def __init__(self, *, cache_dir: Any = "cache", spec: Any, api_key: Any = None,
                 timeout: Any = None, min_interval_s: float = 1.0, max_attempts: int = 5,
                 daily_budget: Any = None, env_file: Any = ".env", disable_cache: bool = False,
                 spend_guard: SpendGuard | None = None, rate_gate: RateGate | None = None) -> None:
        self.spec = spec
        self.cache_dir = Path(cache_dir)
        self.daily_budget = daily_budget
        self.min_interval_s = min_interval_s
        self.disable_cache = disable_cache
        self.item_time_limit_s: float | None = None
        self.stats = ClientStats()
        self.spend_guard = spend_guard if spend_guard is not None else SpendGuard(None)
        self.rate_gate = rate_gate if rate_gate is not None else RateGate("test")
        self.usage = UsageLedger()
        self.script.built.append(self)

    # accounting, as the real clients name it
    def api_usage_report(self) -> dict[str, Any]:
        return self.usage.report(self.spec, self.spend_guard, self.rate_gate)

    def merge_api_usage_from(self, others: list[Any]) -> None:
        self.usage.merge([o.usage for o in others if o is not self])

    def evict(self, **_: Any) -> bool:
        return False

    def assert_provider_constant(self) -> None:
        return None

    # the answer
    def _answer(self, kw: dict[str, Any]) -> tuple[str, Any]:
        """``("tool", (name, input))`` / ``("prose", text)`` / ``("refusal", None)``."""
        base = _base_id(kw["item_id"])
        if base in self.script.refuse:
            return "refusal", None
        tool = kw.get("tool")
        if not kw.get("send_tools", True):
            # RefChecker's extraction (prose): two fact triplets in its own format.
            return "prose", ('("sea level", "rose by", "3.4 mm/yr")\n'
                             '("sea level rise", "has", "stopped")')
        name = "submit_verdict" if tool is None else tool["function"]["name"]
        verdict = _verdict_for(base)
        if name == "submit_verdict_with_rationale":
            payload: dict[str, Any] = {
                "evidence_spans": ["Global mean sea level rose 3.4 mm/yr."],
                "candidate_claims": ["Sea level rise has stopped."],
                "inference": ["The source reports a continuing rise."],
                "searched_for": "", "why_this_verdict": "The span settles it.",
                "closest_other_verdict": "not_mentioned" if verdict != "not_mentioned" else "supported",
                "why_not_that_verdict": "The source speaks to it directly.",
                "confidence": "high", "verdict": verdict}
        elif name == "submit_critic_verdict":
            payload = {"result": {"prior_verdict_correct": True, "verdict": verdict}}
        elif name == "submit_labels":
            n = tool["function"]["parameters"]["properties"]["labels"]["minItems"]
            payload = {"labels": ["Entailment"] * n}
        elif name == "submit_label":
            payload = {"verdict": "Entailment"}
        else:
            payload = {"verdict": verdict}
        return "tool", (name, payload)

    def call(self, **kw: Any) -> CallResult:
        self.script.calls.append({**kw, "_client": id(self)})
        self.spend_guard.check(kw["item_id"])
        kind, answer = self._answer(kw)
        body, cost = self._render(kind, answer, kw)
        self.spend_guard.add(cost.usd)
        self.usage.record(cost, fresh=True)
        self.stats.calls += 1
        self.stats.providers.add(self.spec.provider_display)
        return CallResult(kw["item_id"], "fake-key", body, from_cache=False)


class FakeAnthropic(FakeAPIClient):
    """Normalized Anthropic bodies: on the structured-output channel the JSON reply's text block
    stays and a synthetic ``tool_use`` named after the tool is appended."""

    def _render(self, kind: str, answer: Any, kw: dict[str, Any]) -> tuple[dict[str, Any], Any]:
        usage = {"input_tokens": 1000, "output_tokens": 300, "cache_creation_input_tokens": 0,
                 "cache_read_input_tokens": 0}
        thinking = {"type": "thinking", "thinking": "a summary of the reasoning", "signature": "s"}
        if kind == "refusal":
            content: list[dict[str, Any]] = []
            stop = "refusal"
        elif kind == "prose":
            content, stop = [thinking, {"type": "text", "text": answer}], "end_turn"
        else:
            name, payload = answer
            content = [thinking, {"type": "text", "text": json.dumps(payload)},
                       {"type": "tool_use", "id": "structured_output", "name": name,
                        "input": payload, "synthetic": "structured_output"}]
            stop = "end_turn"
        body = {"id": "msg_fake", "type": "message", "role": "assistant",
                "model": self.spec.model_id, "content": content, "stop_reason": stop,
                "stop_details": None, "usage": usage}
        return body, anthropic_call_cost(self.spec, usage)


class FakeOpenAI(FakeAPIClient):
    """Normalized OpenAI Responses bodies, in the chat-completions shape `src.parse` reads."""

    def _render(self, kind: str, answer: Any, kw: dict[str, Any]) -> tuple[dict[str, Any], Any]:
        # `effort: none` (the `direct` arm) thinks not at all: no reasoning tokens billed.
        reasoning = 0 if (kw.get("reasoning") or {}).get("effort") == "none" else 250
        raw_usage = {"input_tokens": 1000, "output_tokens": 300,
                     "input_tokens_details": {"cached_tokens": 0},
                     "output_tokens_details": {"reasoning_tokens": reasoning}}
        message: dict[str, Any] = {"role": "assistant", "content": None, "refusal": None,
                                   "reasoning": None}
        if kind == "refusal":
            message["refusal"] = "I can't help with that."
            finish = "content_filter"
        elif kind == "prose":
            message["content"], finish = answer, "stop"
        else:
            name, payload = answer
            message["tool_calls"] = [{"id": "call_1", "type": "function",
                                      "function": {"name": name, "arguments": json.dumps(payload)}}]
            finish = "tool_calls"
        body = {"id": "resp_fake", "model": self.spec.model_id, "provider": "OpenAI",
                "status": "completed", "incomplete_details": None,
                "choices": [{"index": 0, "finish_reason": finish, "message": message}],
                "usage": {"prompt_tokens": 1000, "completion_tokens": 300, "total_tokens": 1300,
                          "completion_tokens_details": {"reasoning_tokens": reasoning},
                          "prompt_tokens_details": {"cached_tokens": 0, "cache_write_tokens": 0}}}
        return body, openai_call_cost(self.spec, raw_usage)


# ── fixtures ────────────────────────────────────────────────────────────────────────────
@pytest.fixture
def ws(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    """An item file, hydration without datasets, manifests in tmp, unique run ids, and the
    fake client classes in place of the real ones (so `src.run._client_for` builds the fakes)."""
    items_path = tmp_path / "items_api.jsonl"
    write_items(items_path, [_item(n) for n in range(1, N_ITEMS + 1)])
    write_sha256(items_path)
    monkeypatch.setattr(run_module, "hydrate", lambda items: [_hydrated(i) for i in items])
    from src import manifest as manifest_module

    original_write = manifest_module.RunManifest.write
    monkeypatch.setattr(manifest_module.RunManifest, "write",
                        lambda self, manifest_dir=tmp_path / "manifest", **kw:
                        original_write(self, manifest_dir, **kw))
    ids = count(1)
    monkeypatch.setattr(run_module, "new_run_id",
                        lambda condition, sub: f"20990101T{next(ids):06d}Z_cond{condition}_{sub}")
    script = Script()
    monkeypatch.setattr(FakeAPIClient, "script", script, raising=False)
    monkeypatch.setattr(client_anthropic_module, "AnthropicClient", FakeAnthropic)
    monkeypatch.setattr(client_openai_module, "OpenAIClient", FakeOpenAI)
    return {"items": items_path, "tmp": tmp_path, "script": script}


def _run(ws: dict[str, Any], *, model: str, out: str, condition: str = "AN",
         sub: str = "effort_high", workers: int = 1, max_usd: float | None = 5.0,
         **kwargs: Any) -> int:
    return run_module.run(
        items_path=ws["items"], condition=condition, sub_condition=sub, limit=None,
        pilot=False, cache_dir=ws["tmp"] / "cache", results_dir=ws["tmp"] / out,
        daily_budget=950, skip_quota_check=True, model=model, allow_paid=True,
        workers=workers, max_usd=max_usd, **kwargs)


def _predictions(ws: dict[str, Any], out: str) -> Path:
    files = list((ws["tmp"] / out / "predictions").glob("predictions_*.jsonl"))
    assert len(files) == 1, files
    return files[0]


def _rows(ws: dict[str, Any], out: str) -> list[dict[str, Any]]:
    return [json.loads(line) for line in
            _predictions(ws, out).read_text(encoding="utf-8").splitlines() if line.strip()]


def _manifest(ws: dict[str, Any], out: str) -> dict[str, Any]:
    run_id = _predictions(ws, out).stem[len("predictions_"):]
    return json.loads((ws["tmp"] / "manifest" / f"{run_id}.json").read_text(encoding="utf-8"))


def _write_brief_store(ws: dict[str, Any]) -> Path:
    """Both briefs for every statement, addressed as `src.run` looks them up."""
    path = ws["tmp"] / "briefs" / "briefs_api_test.jsonl"
    store = BriefStore(path).load()
    for item in (_hydrated(_item(n)) for n in range(1, N_ITEMS + 1)):
        for kind, source, text in ((EVIDENCE_KIND, evidence_input(item), "Brief: a rise is reported."),
                                   (CLAIM_KIND, claim_input(item), "Note: the claim says it stopped.")):
            store.append(BriefRecord(
                kind=kind, source_sha256=store_key(source),
                prompt_sha256=load_brief_prompts(kind).prompt_sha256, brief=text,
                source_chars=60, benchmark="climatecheck", model_key="test",
                sub_condition="effort_high", run_id="test", example_item_id=item["item_id"]))
    return path


# ── every configuration of the final grid, on both routes ──────────────────────────────
@pytest.mark.parametrize("model", API_MODELS)
@pytest.mark.parametrize("workers", [1, 5, 50])
def test_the_plain_detector_runs_on_both_routes_at_every_worker_count(ws, model, workers):
    assert _run(ws, model=model, out=f"an_{workers}", workers=workers) == 0
    rows = _rows(ws, f"an_{workers}")
    assert [r["item_id"] for r in rows] == ITEM_IDS                 # item order, every worker count
    assert [r["pred_3class"] for r in rows] == [_verdict_for(i) for i in ITEM_IDS]
    assert all(r["parse_status"] == "tool_call" and r["failure_kind"] is None for r in rows)
    built = ws["script"].built
    assert len(built) == (1 if workers == 1 else 1 + workers)
    # one guard for the run's client and every worker; no daily budget; undivided pacing
    assert len({id(c.spend_guard) for c in built}) == 1
    assert built[0].spend_guard.cap_usd == 5.0
    assert all(c.daily_budget is None for c in built)
    assert len({c.min_interval_s for c in built}) == 1
    assert all(c.item_time_limit_s == 480.0 for c in built)          # the per-statement time limit on every client: 8 minutes
    manifest = _manifest(ws, f"an_{workers}")
    usage = manifest["api_usage"]
    # merged over the workers: under --workers the run's own client made no call
    assert usage["fresh"]["calls"] == N_ITEMS == manifest["n_calls"]
    assert usage["fresh"]["cost_usd"] == pytest.approx(N_ITEMS * COST_PER_CALL[model])
    assert usage["total_including_cached"]["calls"] == N_ITEMS
    assert usage["spend_cap"]["cap_usd"] == 5.0
    assert usage["spend_cap"]["spent_total_usd"] == pytest.approx(N_ITEMS * COST_PER_CALL[model])
    assert usage["route"] == MODELS[model].provider_api
    assert manifest["cli_usage"] is None                             # never filed as the CLI's
    assert manifest["provider_api"] == MODELS[model].provider_api
    assert manifest["temperature"] is None and manifest["top_p"] is None
    assert any(note.startswith("spend cap (--max-usd)") for note in manifest["notes"])
    if workers > 1:
        assert any(n.startswith(f"workers={workers}") and "one spend cap" in n
                   for n in manifest["notes"])
    assert manifest["providers_observed"] == [MODELS[model].provider_display]


@pytest.mark.parametrize("model", API_MODELS)
def test_each_route_receives_its_own_arm_payload(ws, model, capsys):
    assert _run(ws, model=model, out="payload") == 0
    out = capsys.readouterr().out
    assert f"API usage on the {MODELS[model].provider_api} API" in out
    assert "FRESH (billed by this process): 12 call(s)" in out
    assert "spend cap: $" in out
    if model == LUNA:
        assert "reasoning chains : NONE — expected on the OpenAI route" in out
        assert "12/12 row(s) billed some" in out
    else:
        assert "reasoning chains : " in out and "traces)" in out    # Anthropic summaries kept
    calls = ws["script"].calls
    assert len(calls) == N_ITEMS
    first = calls[0]
    assert "tool" not in first                                      # the default tool, unchanged
    if model == SONNET:
        # thinking / effort / streaming, never OpenRouter's `reasoning`
        assert first["thinking"] == {"type": "adaptive", "display": "summarized"}
        assert first["output_config"] == {"effort": "high"}
        assert first["stream"] is True
        assert first["reasoning"] is None
    else:
        assert first["reasoning"] == {"effort": "high"}             # Responses reasoning.effort
        assert "thinking" not in first and "output_config" not in first
    assert first["max_tokens"] == 32_768


@pytest.mark.parametrize("model", API_MODELS)
def test_rationale_then_critic_over_its_own_first_pass(ws, model):
    # ARN: the flat audit-record tool (all nine fields required) — the HTTP shape
    assert _run(ws, model=model, out="arn", condition="ARN", sub="effort_xhigh") == 0
    arn_rows = _rows(ws, "arn")
    assert [r["pred_3class"] for r in arn_rows] == [_verdict_for(i) for i in ITEM_IDS]
    assert all(r.get("rationale_chars") for r in arn_rows)           # the audit record was read
    assert all(c["tool"] is RATIONALE_TOOL_FLAT for c in ws["script"].calls)
    sidecar = next((ws["tmp"] / "arn" / "reasoning").glob("rationales_*.jsonl"))
    # ACN over that run: the critic tool, the first pass pinned by --item-ids-from
    ws["script"].calls.clear()
    assert _run(ws, model=model, out="acn", condition="ACN", sub="effort_xhigh",
                item_ids_from=_predictions(ws, "arn"), first_pass_rationales=sidecar) == 0
    acn_rows = _rows(ws, "acn")
    assert [r["item_id"] for r in acn_rows] == ITEM_IDS
    assert all(r["critic_prior_verdict"] == _verdict_for(r["item_id"]) for r in acn_rows)
    assert all(r["pred_3class"] == _verdict_for(r["item_id"]) for r in acn_rows)
    assert all(c["tool"] is CRITIC_TOOL and "#ac:" in c["item_id"] for c in ws["script"].calls)
    manifest = _manifest(ws, "acn")
    assert manifest["first_pass"]["condition"] == "ACN"
    assert manifest["api_usage"]["fresh"]["calls"] == N_ITEMS


@pytest.mark.parametrize("model", API_MODELS)
def test_the_briefs_judge_runs_with_a_store(ws, model):
    briefs = _write_brief_store(ws)
    assert _run(ws, model=model, out="brn", condition="BRN", sub="effort_xhigh",
                briefs=briefs, workers=5) == 0
    rows = _rows(ws, "brn")
    assert [r["pred_3class"] for r in rows] == [_verdict_for(i) for i in ITEM_IDS]
    assert all("#br:" in c["item_id"] for c in ws["script"].calls)  # the briefs join the key
    assert _manifest(ws, "brn")["briefs"]["n_items_briefed"] == N_ITEMS


@pytest.mark.parametrize("model", API_MODELS)
@pytest.mark.parametrize("workers", [1, 5])
def test_the_wrapper_runs_joint_with_the_claim_fix(ws, model, workers):
    assert _run(ws, model=model, out=f"rc_{workers}", condition="RC", detector="refchecker",
                claim_format="triplet", joint=True, claim_context=True, workers=workers) == 0
    rows = _rows(ws, f"rc_{workers}")
    assert [r["item_id"] for r in rows] == ITEM_IDS
    assert all(r["pred_3class"] == "supported" and r["n_triplets"] == 2 for r in rows)
    calls = ws["script"].calls
    extractions = [c for c in calls if "#extract" in c["item_id"]]
    checks = [c for c in calls if "#check:joint:" in c["item_id"]]
    assert len(extractions) == len(checks) == N_ITEMS
    assert all(c["send_tools"] is False for c in extractions)       # prose, no schema
    assert all(c["tool"]["function"]["name"] == "submit_labels" for c in checks)
    manifest = _manifest(ws, f"rc_{workers}")
    assert manifest["calls_per_item"] == 2.0
    assert manifest["api_usage"]["fresh"]["calls"] == 2 * N_ITEMS


# ── refusals: counted, never labelled ──────────────────────────────────────────────────
@pytest.mark.parametrize("model", API_MODELS)
def test_a_refusal_is_counted_and_never_a_label(ws, model):
    refused = ITEM_IDS[4]
    ws["script"].refuse.add(refused)
    assert _run(ws, model=model, out="ref", workers=5) == 0
    rows = {r["item_id"]: r for r in _rows(ws, "ref")}
    assert len(rows) == N_ITEMS
    assert rows[refused]["pred_3class"] == PARSE_FAILURE
    assert rows[refused]["failure_kind"] == REFUSAL
    assert sum(r["failure_kind"] == REFUSAL for r in rows.values()) == 1
    manifest = _manifest(ws, "ref")
    assert manifest["n_refusals"] == 1 and manifest["n_parse_failures"] == 1
    assert any("refusal" in note for note in manifest["notes"])


@pytest.mark.parametrize("model", API_MODELS)
def test_a_refused_extraction_is_a_refusal_not_an_empty_answer(ws, model):
    refused = ITEM_IDS[2]
    ws["script"].refuse.add(refused)
    assert _run(ws, model=model, out="rcref", condition="RC", detector="refchecker",
                claim_format="triplet", joint=True, claim_context=True) == 0
    row = {r["item_id"]: r for r in _rows(ws, "rcref")}[refused]
    assert row["failure_kind"] == REFUSAL and row["pred_3class"] == PARSE_FAILURE
    # one extraction call, never re-asked as an "empty" extraction
    assert sum(c["item_id"].startswith(refused) for c in ws["script"].calls) == 1


# ── the spend cap ───────────────────────────────────────────────────────────────────────
def test_the_spend_cap_stops_the_run_cleanly_mid_run(ws, capsys):
    # $0.005 a call: calls 1-3 spend $0.015; the 4th is refused by the guard before it is sent.
    rc = _run(ws, model=SONNET, out="cap", max_usd=0.012)
    assert rc == 1
    rows = _rows(ws, "cap")
    assert [r["item_id"] for r in rows] == ITEM_IDS[:3]
    assert all(r["pred_3class"] != PARSE_FAILURE for r in rows)    # no failure row invented
    assert len(ws["script"].calls) == 4                             # the 4th never billed
    out = capsys.readouterr().out
    assert "SPEND CAP" in out and "not a daily quota" in out
    resume = next(line for line in out.splitlines() if "python -m src.run" in line)
    assert "--spent-usd 0.015000" in resume and "--max-usd NEW_CAP_USD" in resume
    manifest = _manifest(ws, "cap")
    assert manifest["finished_utc"]                                 # bookkeeping completed
    assert manifest["api_usage"]["fresh"]["cost_usd"] == pytest.approx(0.015)
    assert manifest["api_usage"]["spend_cap"]["spent_total_usd"] == pytest.approx(0.015)
    manifest_path = next((ws["tmp"] / "manifest").glob("*.json"))
    assert api_limits.spent_in_manifests([manifest_path]) == pytest.approx(0.015)


def test_spent_usd_counts_against_the_cap(ws):
    # $0.012 already spent of $0.02: calls 1-2 bring it to $0.022, the 3rd is refused.
    assert _run(ws, model=SONNET, out="spent", max_usd=0.02, spent_usd=0.012) == 1
    assert [r["item_id"] for r in _rows(ws, "spent")] == ITEM_IDS[:2]
    cap = _manifest(ws, "spent")["api_usage"]["spend_cap"]
    assert cap["already_spent_usd"] == pytest.approx(0.012)
    assert cap["spent_this_process_usd"] == pytest.approx(0.010)


@pytest.mark.parametrize("workers", [5, 50])
def test_the_spend_cap_stops_cleanly_under_workers(ws, workers):
    assert _run(ws, model=SONNET, out=f"capw{workers}", workers=workers, max_usd=0.012) == 1
    ids = [r["item_id"] for r in _rows(ws, f"capw{workers}")]
    assert ids == ITEM_IDS[:len(ids)] and len(ids) < N_ITEMS        # a prefix, in item order
    assert all(r["pred_3class"] != PARSE_FAILURE for r in _rows(ws, f"capw{workers}"))
    usage = _manifest(ws, f"capw{workers}")["api_usage"]
    assert usage["fresh"]["cost_usd"] >= 0.012                      # in-flight calls still billed


# ── the gates ───────────────────────────────────────────────────────────────────────────
@pytest.mark.parametrize("model", API_MODELS)
def test_a_paid_direct_api_run_needs_max_usd_before_anything_is_read(ws, model, capsys):
    assert _run(ws, model=model, out="nocap", max_usd=None) == 1
    assert "--max-usd" in capsys.readouterr().out
    assert ws["script"].built == []                                 # no client, no call
    assert not (ws["tmp"] / "nocap").exists() and not (ws["tmp"] / "manifest").exists()


@pytest.mark.parametrize("model", API_MODELS)
def test_fifty_one_workers_are_refused(ws, model, capsys):
    assert _run(ws, model=model, out="w51", workers=51) == 1
    assert "between 1 and 50" in capsys.readouterr().out
    assert ws["script"].built == []


def test_max_usd_is_refused_off_the_direct_api_routes(ws, capsys):
    rc = run_module.run(
        items_path=ws["items"], condition="A", sub_condition="direct", limit=None, pilot=False,
        cache_dir=ws["tmp"] / "cache", results_dir=ws["tmp"] / "x", daily_budget=950,
        skip_quota_check=True, model="nemotron", max_usd=1.0)
    assert rc == 1 and "Drop the flags" in capsys.readouterr().out


@pytest.mark.parametrize("bad, needle", [(dict(max_usd=0.0), "positive"),
                                         (dict(max_usd=-1.0), "positive"),
                                         (dict(max_usd=1.0, spent_usd=-0.5), "negative"),
                                         (dict(max_usd=None, spent_usd=0.5), "needs --max-usd")])
def test_bad_cap_values_are_refused(ws, capsys, bad, needle):
    kwargs = {"max_usd": bad.get("max_usd"), "spent_usd": bad.get("spent_usd", 0.0)}
    assert _run(ws, model=LUNA, out="bad", **kwargs) == 1
    assert needle in capsys.readouterr().out


def test_the_key_check_runs_for_openai_before_the_manifest(ws, monkeypatch, capsys):
    """Placeholder keys fail the check by content, whatever any .env holds."""
    monkeypatch.setenv("OPENAI_API_KEY", "sk-REPLACE_ME")
    rc = run_module.run(
        items_path=ws["items"], condition="AN", sub_condition="effort_high", limit=None,
        pilot=False, cache_dir=ws["tmp"] / "cache", results_dir=ws["tmp"] / "k",
        daily_budget=950, skip_quota_check=False, model=LUNA, allow_paid=True, max_usd=1.0)
    assert rc == 1
    out = capsys.readouterr().out
    assert "quota check failed" in out and "OPENAI_API_KEY" in out
    assert not (ws["tmp"] / "manifest").exists()
    assert ws["script"].built == []


def test_check_api_key_on_each_route(monkeypatch):
    from src.quota import QuotaError

    monkeypatch.setenv("ANTHROPIC_API_KEY", "sk-ant-REPLACE_ME")
    monkeypatch.setenv("OPENAI_API_KEY", "sk-REPLACE_ME")
    for key in (SONNET, LUNA):
        with pytest.raises(QuotaError):
            run_module.check_api_key(MODELS[key])
    monkeypatch.setenv("ANTHROPIC_API_KEY", "sk-ant-test-not-a-real-key")
    monkeypatch.setenv("OPENAI_API_KEY", "sk-test-not-a-real-key")
    for key in (SONNET, LUNA):
        run_module.check_api_key(MODELS[key])                       # no request is sent
    run_module.check_api_key(MODELS["nemotron"])                    # a no-op off the API routes


# ── the dispatch itself, with the real client classes (constructed offline, never called) ─
def test_client_for_builds_the_real_api_clients_with_the_shared_guard(tmp_path):
    from src.client_anthropic import AnthropicClient
    from src.client_openai import OpenAIClient

    guard = SpendGuard(3.0)
    for key, cls in ((SONNET, AnthropicClient), ("claude-opus-5-5-api", AnthropicClient),
                     (LUNA, OpenAIClient), ("claude-sonnet-5", AnthropicClient)):
        client = run_module._client_for(MODELS[key], cache_dir=tmp_path / "c", daily_budget=950,
                                        spend_guard=guard)
        assert isinstance(client, cls)
        assert client.spend_guard is guard
        assert client.daily_budget is None
    workers = run_module._worker_clients(MODELS[LUNA], cache_dir=tmp_path / "c", daily_budget=950,
                                         workers=3, min_interval_s=1.0, spend_guard=guard)
    assert all(w.spend_guard is guard and w.daily_budget is None for w in workers)
    assert all(w.min_interval_s == pytest.approx(1.0) for w in workers)
    assert len({id(w.rate_gate) for w in workers}) == 1             # one gate per provider


def test_merge_folds_the_api_ledgers(tmp_path):
    from src.client_openai import OpenAIClient

    into, a, b = (OpenAIClient(cache_dir=tmp_path / "c", spec=MODELS[LUNA]) for _ in range(3))
    cost = openai_call_cost(MODELS[LUNA], {"input_tokens": 1000, "output_tokens": 300})
    a.usage.record(cost, fresh=True)
    b.usage.record(cost, fresh=True)
    b.usage.record(cost, fresh=False)
    run_module._merge_worker_stats(into, [a, b])
    report = into.api_usage_report()
    assert report["fresh"]["calls"] == 2
    assert report["total_including_cached"]["calls"] == 3
    assert report["fresh"]["cost_usd"] == pytest.approx(2 * cost.usd)


# ── the resume line, the summary and T9 ────────────────────────────────────────────────
def test_the_resume_line_after_a_cap_stop_replaces_both_flags():
    argv = ["C:/repo/src/run.py", "--model", LUNA, "--max-usd", "5", "--spent-usd=1.5",
            "--workers", "50"]
    out = run_module.resume_after_spend_cap(argv, 6.25)
    assert out[:2] == ["C:/repo/src/run.py", "--model"]
    assert "--spent-usd=1.5" not in out and out.count("--max-usd") == 1
    assert out[-4:] == ["--spent-usd", "6.250000", "--max-usd", run_module.NEW_CAP_PLACEHOLDER]
    line = run_module._resume_command(out)
    assert line.startswith("python -m src.run --model gpt-6-luna") and "--workers 50" in line


def test_the_t9_table_shows_billed_usage_fresh_and_total(ws):
    from src.report import table_t9

    assert _run(ws, model=LUNA, out="t9", workers=5) == 0
    run_id = _predictions(ws, "t9").stem[len("predictions_"):]
    text = table_t9(_rows(ws, "t9"), ws["tmp"] / "manifest", run_id=run_id)
    assert "## Billed usage (direct API route)" in text
    assert "FRESH — billed by this run" in text and "TOTAL — incl. cached replays" in text
    assert "$0.0030" in text                                        # 12 x $0.00025
    assert "**Spend cap** (`--max-usd`)" in text
    # reasoning tokens are reported on the OpenAI route (n/a only on the Anthropic one)
    assert re.search(r"\| FRESH — billed by this run \| 12 \| [\d,]+ \| 0 \| 0 \| 3,600 \| 3,000 \|",
                     text)


def test_t9_without_api_usage_is_unchanged(tmp_path):
    from src.report import _t9_api_usage_note

    assert _t9_api_usage_note({"provider_api": "openrouter"}) == []
    assert _t9_api_usage_note({"api_usage": None}) == []


def test_the_summary_lines_name_both_buckets_and_the_cap():
    ledger = UsageLedger()
    cost = anthropic_call_cost(MODELS[SONNET], {"input_tokens": 1000, "output_tokens": 300})
    ledger.record(cost, fresh=True)
    ledger.record(cost, fresh=False)
    guard = SpendGuard(2.0, already_spent_usd=0.5)
    guard.add(cost.usd)
    lines = run_module.api_usage_lines(ledger.report(MODELS[SONNET], guard))
    joined = "\n".join(lines)
    assert "FRESH (billed by this process): 1 call(s)" in joined
    assert "arm total incl. 1 cached replay(s)" in joined
    assert "spend cap: $0.5050 of $2.00 spent" in joined
    assert run_module.api_usage_lines(None) == []


def test_main_passes_the_cap_flags_through(monkeypatch):
    seen: dict[str, Any] = {}
    monkeypatch.setattr(run_module, "run", lambda **kw: seen.update(kw) or 0)
    assert run_module._main(["--model", LUNA, "--sub", "effort_high", "--allow-paid",
                             "--max-usd", "12.5", "--spent-usd", "2.25", "--workers", "50"]) == 0
    assert seen["max_usd"] == 12.5 and seen["spent_usd"] == 2.25 and seen["workers"] == 50


# ── brief generation on the API routes ─────────────────────────────────────────────────
@pytest.mark.parametrize("model", API_MODELS)
def test_brief_generation_shares_one_guard_and_records_api_usage(ws, model, monkeypatch):
    import src.generate_briefs as gb

    monkeypatch.setattr(gb, "hydrate", lambda items: [_hydrated(i) for i in items])
    store = ws["tmp"] / "briefs" / "briefs_gen_test.jsonl"
    rc = gb.generate(items_path=ws["items"], model=model, sub_condition="effort_xhigh",
                     out=store, cache_dir=ws["tmp"] / "cache", results_dir=ws["tmp"] / "r",
                     allow_paid=True, skip_quota_check=True, workers=5, max_usd=5.0)
    assert rc == 0
    built = ws["script"].built
    assert len(built) == 1 + 5 and len({id(c.spend_guard) for c in built}) == 1
    assert all(c.daily_budget is None for c in built)
    # 12 distinct documents + 1 distinct claim (every candidate is the same sentence)
    assert len(ws["script"].calls) == 13
    assert all(c["send_tools"] is False for c in ws["script"].calls)  # prose, no schema
    manifest = json.loads(next((ws["tmp"] / "manifest").glob("*_condBR_*.json")).read_text(
        encoding="utf-8"))
    assert manifest["api_usage"]["fresh"]["calls"] == 13
    assert manifest["api_usage"]["fresh"]["cost_usd"] == pytest.approx(13 * COST_PER_CALL[model])
    report = json.loads(store.with_name("brief_generation_gen_test.json").read_text(encoding="utf-8"))
    assert report["api_usage"]["fresh"]["calls"] == 13


def test_brief_generation_stops_at_the_spend_cap(ws, monkeypatch, capsys):
    import src.generate_briefs as gb

    monkeypatch.setattr(gb, "hydrate", lambda items: [_hydrated(i) for i in items])
    store = ws["tmp"] / "briefs" / "briefs_cap_test.jsonl"
    rc = gb.generate(items_path=ws["items"], model=SONNET, sub_condition="effort_xhigh",
                     out=store, cache_dir=ws["tmp"] / "cache", results_dir=ws["tmp"] / "r",
                     allow_paid=True, skip_quota_check=True, max_usd=0.012)
    assert rc == 1
    assert len(ws["script"].calls) == 4                             # the 4th refused by the guard
    assert len(BriefStore(store).load()) == 3                       # every finished brief kept
    out = capsys.readouterr().out
    assert "SPEND CAP" in out and "--spent-usd 0.015000" in out and "NEW_CAP_USD" in out


def test_brief_generation_from_the_self_contained_file_needs_no_cap_markdown(monkeypatch, tmp_path, capsys):
    """A copy of the repository holds data/final_matched_benchmark/ but no CAP/markdown (gitignored). With
    --text-from the pictures are read beside the file, so the text check before any call must look there too:
    looking in CAP/markdown stops on the pilot's first CAP picture. A dry run, so nothing is called."""
    import src.generate_briefs as gb
    from src import media
    from src.loaders import cap_markdown
    from src.paths import FINAL_BENCHMARK_FILE, FINAL_PILOT_ITEMS

    repo = Path(__file__).resolve().parents[1]
    if not (repo / FINAL_BENCHMARK_FILE).is_file():
        pytest.skip("needs the self-contained benchmark file, data/final_matched_benchmark/")
    monkeypatch.setattr(cap_markdown, "DEFAULT_MARKDOWN_DIR", tmp_path / "no_CAP_markdown")
    monkeypatch.setattr(media, "_root_override", None)       # the run points it at the file's folder; undone after
    rc = gb._main(["--items", str(repo / FINAL_PILOT_ITEMS["scientific"]), "--model", LUNA,
                   "--sub", "effort_xhigh", "--kind", "evidence", "--out", str(tmp_path / "briefs_x.jsonl"),
                   "--cache-dir", str(tmp_path / "cache"), "--allow-paid", "--max-usd", "1",
                   "--text-from", str(repo / FINAL_BENCHMARK_FILE), "--dry-run"])
    out = capsys.readouterr().out
    assert rc == 0, out
    assert "300 hydrated statement(s) match the committed text digests" in out   # 19 CAP answers with pictures
    assert "nothing was called and nothing was written" in out


# ── the probes on the API routes ───────────────────────────────────────────────────────
@pytest.mark.parametrize("model", API_MODELS)
def test_the_thinking_probe_runs_its_d28_control_on_both_routes(ws, model, monkeypatch):
    from src import probe_thinking

    monkeypatch.setattr(probe_thinking, "hydrate", lambda items: [_hydrated(i) for i in items])
    guard = SpendGuard(1.0)
    report = probe_thinking.probe(
        spec=MODELS[model], arms=MODELS[model].arms_for_probe(), items=[_item(1), _item(2)],
        condition="A", cache_dir=ws["tmp"] / "cache", fresh=True, spend_guard=guard)
    arms = {a["arm"]: a for a in report.arms}
    # Sonnet 5.5 probes at `effort_low`; GPT-6 Luna at `effort_medium`, the lowest effort a run uses
    # (at `low` it skips reasoning under any answer format, so a probe there says nothing).
    thinking_arm = next(a for a in MODELS[model].arms_for_probe() if a != "direct")
    assert thinking_arm == ("effort_medium" if model == LUNA else "effort_low")
    control = arms[f"{thinking_arm}__no_tools"]
    assert control["n_tool_call"] == 0 and control["thinking_detected"]
    tooled = arms[thinking_arm]
    assert tooled["n_tool_call"] == 2                               # the structured-output answer counts
    assert tooled["verdicts"] and tooled["thinking_detected"]
    assert all(c.spend_guard is guard for c in ws["script"].built)
    if model == LUNA:
        assert control["reasoning_tokens"]["max"] == 250            # billed reasoning tokens
        assert arms["direct"]["n_tool_call"] == 2
    else:
        assert control["reasoning_tokens"] is None                  # never a fake zero here
        assert control["thinking_blocks"]["max"] == 1
    assert report.api_usage["fresh"]["calls"] == sum(a["n_succeeded"] for a in report.arms)
    assert f"USE: {thinking_arm}" in report.conclusion


def test_the_d28_conclusion_reads_thinking_blocks_on_the_anthropic_route():
    """The "forcing the tool call silenced thinking" message used to index the control's reasoning-token
    stats, which are None on the Anthropic API (it reports thinking blocks, not tokens) — a crash exactly
    when that check fired."""
    from src.probe_thinking import ProbeReport, _conclude

    report = ProbeReport(model_key=SONNET, model_id="m", provider_tag="anthropic",
                         quantization="unknown", started_utc="2099", n_items=2,
                         item_ids=["a", "b"], prompt_sha256="p")
    report.arms = [
        {"arm": "effort_low__no_tools", "n_succeeded": 2, "thinking_detected": True,
         "reasoning_tokens": None, "thinking_blocks": {"min": 1, "mean": 1, "p95": 1, "max": 1},
         "errors": []},
        {"arm": "effort_low", "n_succeeded": 2, "thinking_detected": False,
         "reasoning_tokens": None, "thinking_blocks": {"min": 0, "mean": 0, "p95": 0, "max": 0},
         "errors": []},
    ]
    conclusion = _conclude(report)
    assert "TOOL SUPPRESSION DETECTED" in conclusion and "thinking blocks (max 1 per response)" in conclusion


@pytest.mark.parametrize("model", API_MODELS)
def test_the_stability_probe_runs_on_both_routes_with_the_cache_off(ws, model, monkeypatch):
    from src import probe_stability

    monkeypatch.setattr(probe_stability, "hydrate", lambda items: [_hydrated(i) for i in items])
    report = probe_stability.probe_stability(
        model_key=model, sub_condition="effort_high", items=[_item(1), _item(2)], repeats=2,
        condition="A", cache_dir=ws["tmp"] / "cache", spend_guard=SpendGuard(1.0))
    assert report.n_calls == 4 and report.flip_rate == 0.0
    assert all(c.disable_cache for c in ws["script"].built)
    calls = ws["script"].calls
    if model == LUNA:
        # the effort travels on `reasoning` on this route; omitting it sampled the default
        assert all(c["reasoning"] == {"effort": "high"} for c in calls)
    else:
        assert all(c["output_config"] == {"effort": "high"} for c in calls)
    assert report.api_usage["fresh"]["calls"] == 4


def test_the_stability_probe_stops_at_the_cap_instead_of_counting_failures(ws, monkeypatch):
    from src import probe_stability

    monkeypatch.setattr(probe_stability, "hydrate", lambda items: [_hydrated(i) for i in items])
    with pytest.raises(api_limits.SpendCapReached):
        probe_stability.probe_stability(
            model_key=SONNET, sub_condition="effort_high", items=[_item(1), _item(2)],
            repeats=3, condition="A", cache_dir=ws["tmp"] / "cache",
            spend_guard=SpendGuard(0.007))
    assert len(ws["script"].calls) == 3                             # stopped, not swallowed


@pytest.mark.parametrize("tool", ["src.probe_thinking", "src.probe_stability"])
def test_a_paid_probe_needs_a_cap(tool, capsys):
    import importlib

    module = importlib.import_module(tool)
    argv = ["--model", LUNA, "--allow-paid"] + (["--sub", "effort_high"]
                                                if tool.endswith("stability") else [])
    assert module._main(argv) == 1
    assert "--max-usd" in capsys.readouterr().out


# ── the cost preflight on the API routes ───────────────────────────────────────────────
def test_the_preflight_counts_with_the_conditions_own_tool(monkeypatch):
    from src import preflight_cost

    monkeypatch.setattr(preflight_cost, "hydrate", lambda items: [_hydrated(i) for i in items])
    seen: list[Any] = []

    def counter(messages, tool):
        seen.append(tool)
        return 2_000

    items = [_item(n) for n in range(1, 4)]
    summary = preflight_cost.estimate(spec=MODELS[SONNET], sub_condition="effort_high",
                                      items=items, condition="ARN", assumed_output_tokens=1_000,
                                      counter=counter)
    assert seen == [RATIONALE_TOOL_FLAT] * 3
    assert summary["input_tokens_measured"] == 6_000 and summary["input_is_estimate"] is False
    assert summary["cost_standard_usd"] == pytest.approx(round(6_000 * 2 / 1e6 + 3_000 * 10 / 1e6, 2))
    seen.clear()
    preflight_cost.estimate(spec=MODELS[SONNET], sub_condition="effort_high", items=items,
                            condition="AN", assumed_output_tokens=10, counter=counter)
    assert seen == [None] * 3                                       # the default tool


def test_the_openai_preflight_is_an_estimate_and_says_so(monkeypatch):
    from src import preflight_cost

    monkeypatch.setattr(preflight_cost, "hydrate", lambda items: [_hydrated(i) for i in items])
    summary = preflight_cost.estimate(spec=MODELS[LUNA], sub_condition="effort_high",
                                      items=[_item(1)], condition="AN", assumed_output_tokens=100)
    assert summary["input_is_estimate"] is True and "input_tokens_measured" not in summary
    assert summary["input_tokens_estimated"] > 0
    assert summary["chars_per_token_estimate"] == 4.0


@pytest.mark.parametrize("condition", ["ACN", "BRN", "RC"])
def test_the_preflight_refuses_what_it_cannot_count(condition):
    from src import preflight_cost

    with pytest.raises(SystemExit, match="not counted here"):
        preflight_cost.estimate(spec=MODELS[SONNET], sub_condition="effort_high", items=[],
                                condition=condition, assumed_output_tokens=10,
                                counter=lambda m, t: 0)
