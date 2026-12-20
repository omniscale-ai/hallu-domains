"""The summary graph's tracked port, ``src/summary_graph/``.

Four groups:

1. The fingerprints every earlier summary-graph run recorded, pinned.
2. Byte identity with the original runners the port came from (``src/summary_graph_runners/``) — the prompts,
   the judges, every keyword of the extraction call, the checks, the unwrapping, the document prefix.
3. The structured-output decision: the tolerant envelope cannot be sent as ``output_config.format``, the strict
   one-key wrapping can, and each route is sent the right one.
4. End to end on fake clients (no network, no key, nothing billed): Sonnet 5.5 on the Anthropic API and GPT-6
   Luna on OpenAI, graph + SGD judge over a tiny synthetic two-half item file, then the report; a resume served
   from the cache; the spend cap's clean stop and its resume; refusals, truncations and transport failures;
   and the final-benchmark report's two table sets on the real (frozen) final-pilot item files.

The fake client implements the design's call contract (cache read → spend guard check → request → cost →
spend guard add → cache write) and returns the normalized bodies the real API clients return: the Messages body
with a synthetic ``tool_use`` block on Anthropic's structured output, the chat-completions shape on OpenAI.
"""

from __future__ import annotations

import hashlib
import importlib
import json
import threading
from pathlib import Path
from typing import Any

import pytest

from src import final_benchmark as FB
from src.api_limits import CallCost, SpendGuard, UsageLedger, anthropic_call_cost, openai_call_cost
from src.client import CallResult, ClientError, ClientStats, tool_schema_sha
from src.models import get_model
from src.summary_graph import kit as K
from src.summary_graph import report as sg_report
from src.summary_graph import run as sg_run

REPO = Path(__file__).resolve().parents[1]
#: The original runners the port came from.
RUNNERS = REPO / "src" / "summary_graph_runners"
HAS_RUNNERS = all((RUNNERS / name).exists() for name in (
    "probe_summary_graph.py", "probe_summary_graph_v2.py", "run_summary_graph_50.py",
    "run_summary_graph_nemotron.py"))
needs_runners = pytest.mark.skipif(not HAS_RUNNERS, reason="the original runners are not in this copy: nothing to compare")

#: What the earlier runs recorded in their state files.
EXTRACT_SHA = "d556bd8bf70322d88c48ef7f6a1bbcd636d9594f7e0292325c5c07dff215d256"
ENVELOPE_SHA12 = "530633beb3fd"
SGD_ORIGINAL = "5125ed197b6f3deb9d224536756c254def6936a3d566e0b1af446ace7b85c558"
SGO_ORIGINAL = "1a023cace9625bee7a2cace58e32892c6960dc92d6e66ebcc9c75e50468dae48"

GRAPH = {
    "summaries": [
        {"id": "s1", "gist": "the measured trend", "text": "The study reports a rise of 1.5 (95% CI -0.3 to 3.5)."},
        {"id": "s2", "gist": "the cited prior work", "aliases": ["PW"],
         "text": "Earlier studies, cited by the authors, found no trend."},
    ],
    "links": [{"id": "l1", "members": ["s1", "s2"], "label": "differs from", "polarity": "asserted",
               "attribution": "finding", "rationale": {"basis": "inferred"}}],
}


def _runner(name: str) -> Any:
    return importlib.import_module(f"src.summary_graph_runners.{name}")


# ======================================================================================
# 1. the recorded fingerprints
# ======================================================================================
class TestTheRecordedFingerprints:

    def test_the_extraction_prompt_is_every_summary_graph_runs(self):
        kit = K.load_kit()
        assert kit.prompts[3] == EXTRACT_SHA
        assert kit.prompts[3] == K.sha256(f"{kit.prompts[0]}\x00{kit.prompts[1]}\x00{kit.prompts[2]}")

    def test_the_envelope_tool_is_the_cli_and_openrouter_runs(self):
        kit = K.load_kit()
        assert tool_schema_sha(kit.tool) == ENVELOPE_SHA12
        assert kit.tool["function"]["name"] == "submit_summary_graph_v2"
        assert kit.tool["function"]["parameters"] == json.loads(K.SCHEMA.read_text(encoding="utf-8"))

    def test_the_original_judges_are_the_recorded_ones(self):
        kit = K.load_kit(lenient=False)
        assert (kit.sgd.prompt_sha256, kit.sgo.prompt_sha256) == (SGD_ORIGINAL, SGO_ORIGINAL)
        assert kit.judge_prompt == "original" and kit.cond == ("SGD2", "SGO2") and kit.judge_tag == "sg2"

    def test_the_lenient_judges_are_AN_with_exactly_the_three_declared_edits(self):
        """Not pinned by hash: AN may change by a declared edit and these judges follow it."""
        lenient, original = K.load_kit(lenient=True), K.load_kit(lenient=False)
        an = (K.PROMPTS_DIR / "condition_an_system.txt").read_text(encoding="utf-8")
        head, tail = an.split(K.A_RECEIVE, 1)
        for system, receive, which in ((lenient.sgd.system, K.SGD_RECEIVE, "SGD"),
                                        (lenient.sgo.system, K.SGO_RECEIVE, "SGO")):
            assert system.startswith(head + receive + tail)
            for key in ("common", which):
                old, new = K.LENIENT_READING_EDITS[key]
                assert new in system and old not in system
        assert lenient.prompts == original.prompts            # the graph prompt is the same either way
        assert lenient.sgd.user_template == original.sgd.user_template
        assert lenient.judge_prompt == "lenient"


def test_the_run_records_name_the_prompts_source():
    """What every committed summary-graph run record says under ``generation`` (``prompt_doc`` / ``schema``)."""
    assert K.RECORDED_PROMPT_DOC == "src/prompts/summary_graph_v2_extract_*.txt"
    assert K.RECORDED_SCHEMA == "src/prompts/summary_graph_v2_schema.json"
    # both name the files the kit reads
    assert sorted(p.name for p in K.ROOT.glob(K.RECORDED_PROMPT_DOC)) == sorted(
        (K.EXTRACT_SYSTEM_FILE, K.EXTRACT_TEMPLATE_FILE, K.EXTRACT_USER_FILE, K.EXTRACT_QUERY_BLOCK_FILE))
    assert K.ROOT / K.RECORDED_SCHEMA == K.SCHEMA


# ======================================================================================
# 2. byte identity with the original runners
# ======================================================================================
class _Recorder:
    """A client that records every keyword it is called with and answers from a list of bodies."""

    def __init__(self, spec: Any, bodies: list[dict[str, Any]]) -> None:
        self.spec, self._bodies = spec, list(bodies)
        self.calls: list[dict[str, Any]] = []
        self.evicts: list[dict[str, Any]] = []

    def call(self, **kwargs: Any) -> CallResult:
        self.calls.append(kwargs)
        return CallResult(kwargs["item_id"], f"key{len(self.calls)}", self._bodies.pop(0), from_cache=False)

    def evict(self, **kwargs: Any) -> bool:
        self.evicts.append(kwargs)
        return True


def _chat_body(tool_name: str, payload: dict[str, Any]) -> dict[str, Any]:
    return {"choices": [{"index": 0, "finish_reason": "tool_calls", "message": {
        "role": "assistant", "content": None,
        "tool_calls": [{"id": "c1", "type": "function",
                        "function": {"name": tool_name, "arguments": json.dumps(payload)}}]}}],
        "usage": {"prompt_tokens": 10, "completion_tokens": 5}}


def _anthropic_tool_body(tool_name: str, payload: dict[str, Any], stop: str = "end_turn") -> dict[str, Any]:
    return {"type": "message", "role": "assistant", "content": [
        {"type": "text", "text": json.dumps(payload)},
        {"type": "tool_use", "id": "t1", "name": tool_name, "input": payload}],
        "stop_reason": stop, "usage": {"input_tokens": 10, "output_tokens": 5}}


def _body_for(spec: Any, tool: dict[str, Any], payload: dict[str, Any]) -> dict[str, Any]:
    name = spec.response_tool_name(tool)
    if spec.provider_api in ("claude_cli", "anthropic"):
        return _anthropic_tool_body(name, payload)
    return _chat_body(name, payload)


ITEMS_FOR_IDENTITY = [
    {"item_id": "climatecheck:test:claim0001:abs0000001", "evidence": "An abstract {with braces} and $x$.",
     "candidate": "A claim.", "query": None, "gold_3class": "supported", "benchmark": "climatecheck"},
    {"item_id": "triviaplus:test:resp0001:sent00", "evidence": "An article.\n\nSecond paragraph.",
     "candidate": "An answer sentence.", "query": "Which question?", "gold_3class": "contradicted",
     "benchmark": "triviaplus"},
    {"item_id": "triviaplus:test:resp0002:sent00", "evidence": "Text.", "candidate": "x",
     "query": "   ", "gold_3class": "not_mentioned", "benchmark": "triviaplus"},
]


@needs_runners
class TestByteIdentityWithTheScratchpad:

    @pytest.mark.parametrize("lenient", [False, True])
    def test_the_kit_is_version_kit_v2final(self, lenient):
        R = _runner("run_summary_graph_50")
        theirs, mine = R.version_kit("v2final", lenient=lenient), K.load_kit(lenient=lenient)
        assert mine.prompts == theirs["prompts"]
        assert mine.schema == theirs["schema"]
        assert json.dumps(mine.schema) == json.dumps(theirs["schema"])        # key order too
        for name in ("sgd", "sgo"):
            assert getattr(mine, name).system == theirs[name].system
            assert getattr(mine, name).user_template == theirs[name].user_template
            assert getattr(mine, name).prompt_sha256 == theirs[name].prompt_sha256
        assert (mine.judge_tag, mine.cond, mine.judge_prompt) == (
            theirs["judge_tag"], theirs["cond"], theirs["judge_prompt"])

    def test_the_constants_are_the_original_runners(self):
        P1, P2 = _runner("probe_summary_graph"), _runner("probe_summary_graph_v2")
        for name in ("A_RECEIVE", "SGD_RECEIVE", "SGO_RECEIVE"):
            assert getattr(K, name) == getattr(P1, name), name
        for name in ("READING_COMMON", "READING_SGD", "READING_SGO", "LENIENT_READING_EDITS", "RULE7",
                     "RULE7_TEXT", "MAX_EMPTY_RETRIES", "RESULT_KEY"):
            assert getattr(K, name) == getattr(P2, name), name
        assert K.VERDICT_WORDS.pattern == P1.VERDICT_WORDS.pattern
        assert K.VERDICT_WORDS.flags == P1.VERDICT_WORDS.flags
        assert K.envelope_schema(GRAPH) == P2.envelope_schema(GRAPH)

    @pytest.mark.parametrize("model", ["nemotron", "mimo-v2-6-pro", "claude-sonnet-5",
                                       "claude-sonnet-5-5-cc"])
    @pytest.mark.parametrize("lenient", [False, True])
    def test_the_extraction_call_is_byte_identical_where_the_envelope_is_sent(self, model, lenient):
        """Every keyword of ``client.call`` — messages, ids, condition, hashes, arm payloads, the tool —
        and of the eviction after an unusable answer, against the original runners' ``generate_tolerant``."""
        R = _runner("run_summary_graph_50")
        spec = get_model(model)
        sub = spec.sub(spec.default_sub if model.startswith(("nemotron", "mimo")) else "effort_medium")
        theirs_kit, mine = R.version_kit("v2final", lenient=lenient), K.load_kit(lenient=lenient)
        tool = mine.tool_for(spec)
        assert tool == mine.tool                                    # the envelope on every route but one
        for item in ITEMS_FOR_IDENTITY:
            bad = _body_for(spec, tool, {"other": 1, "more": 2, "third": 3})
            good = _body_for(spec, tool, {"summary_graph": GRAPH})
            theirs, ours = _Recorder(spec, [bad, good]), _Recorder(spec, [bad, good])
            g1, _, shape1 = theirs_kit["gen"](theirs, spec, sub, item)
            g2, _, shape2 = K.generate_graph(ours, sub, tool, mine.prompts, item, say=lambda *a, **k: None)
            assert ours.calls == theirs.calls and len(ours.calls) == 2
            assert ours.evicts == theirs.evicts and len(ours.evicts) == 1
            assert (g1, shape1) == (g2, shape2) == (GRAPH, "plain")

    @pytest.mark.parametrize("model", ["claude-sonnet-5-5-api", "claude-opus-5-5-api", "gpt-6-luna"])
    def test_on_structured_output_only_the_schema_differs(self, model):
        R = _runner("run_summary_graph_50")
        spec = get_model(model)
        sub = spec.sub("effort_medium")
        theirs_kit, mine = R.version_kit("v2final", lenient=True), K.load_kit(lenient=True)
        tool = mine.tool_for(spec)
        item = ITEMS_FOR_IDENTITY[1]
        good = _body_for(spec, tool, {"summary_graph": GRAPH})
        theirs, ours = _Recorder(spec, [good]), _Recorder(spec, [good])
        theirs_kit["gen"](theirs, spec, sub, item)
        K.generate_graph(ours, sub, tool, mine.prompts, item)
        a, b = dict(theirs.calls[0]), dict(ours.calls[0])
        assert a.pop("tool")["function"]["parameters"] == mine.schema
        assert b.pop("tool")["function"]["parameters"] == K.strict_schema(K.graph_part(mine.schema))
        assert a == b                                               # prompts, ids, hashes, arm payloads

    @pytest.mark.parametrize("lenient", [False, True])
    def test_the_judges_render_identically(self, lenient):
        R = _runner("run_summary_graph_50")
        theirs, mine = R.version_kit("v2final", lenient=lenient), K.load_kit(lenient=lenient)
        gjson = json.dumps(GRAPH, indent=2, ensure_ascii=False)
        for item in ITEMS_FOR_IDENTITY:
            kw = dict(graph=gjson, candidate=item["candidate"], query=item["query"])
            assert mine.sgo.render(**kw) == theirs["sgo"].render(**kw)
            assert mine.sgd.render(evidence=item["evidence"], **kw) == theirs["sgd"].render(
                evidence=item["evidence"], **kw)

    def test_render_extraction_and_the_document_prefix_match(self):
        P1, N = _runner("probe_summary_graph"), _runner("run_summary_graph_nemotron")
        kit = K.load_kit(lenient=True)
        system, user, qb, _ = kit.prompts
        gjson = json.dumps(GRAPH, indent=2, ensure_ascii=False)
        for item in ITEMS_FOR_IDENTITY:
            kw = dict(document=item["evidence"], claim=item["candidate"], query=item["query"])
            messages = K.render_extraction(system, user, qb, **kw)
            assert messages == P1.render_extraction(system, user, qb, **kw)
            judged = kit.sgd.render(graph=gjson, evidence=item["evidence"], candidate=item["candidate"],
                                    query=item["query"])
            alone = kit.sgo.render(graph=gjson, candidate=item["candidate"], query=item["query"])
            for msgs in (messages, judged, alone):
                assert K.summary_graph_prefix(msgs) == N.summary_graph_prefix(msgs)
            assert K.summary_graph_prefix(messages).endswith(item["evidence"] + "\n</document>\n\n")
            assert K.summary_graph_prefix(judged) == f"SOURCE:\n{item['evidence']}\n\n"
            assert K.summary_graph_prefix(alone) is None

    def test_the_checks_and_the_unwrapping_match(self):
        R, P2 = _runner("run_summary_graph_50"), _runner("probe_summary_graph_v2")
        theirs, mine = R.version_kit("v2final"), K.load_kit()
        long_graph = {"summaries": [{"id": f"s{i}", "gist": "g" * 90, "text": ("Word. " * 90).strip(),
                                     "extra": 1} for i in range(10)],
                      "links": [{"id": "l1", "members": ["s1", "s1"], "label": "supports the claim",
                                 "polarity": "negated", "attribution": "finding",
                                 "rationale": {"basis": "stated"}, "odd": True},
                                {"id": "l2", "members": ["s1", "s99"], "label": "x" * 70}]}
        for graph in (GRAPH, long_graph, {"summaries": [], "links": []}):
            for doc in ("", "Earlier studies, cited by the authors, found no trend at all in the data."):
                assert mine.check(graph, doc) == theirs["check"](graph, theirs["schema"], doc)
        payloads = [
            None, {}, {"summary_graph": GRAPH}, {"summary_graph": {"summary_graph": GRAPH}},
            {"$PARAMETER_NAME": GRAPH}, {"$PARAMETER_NAME": "summary_graph", "$PARAMETER_VALUE": GRAPH},
            {"summary_graph": GRAPH, "other": GRAPH}, {"summary_graph": "not a graph"},
            {"summary_graph": GRAPH, "n": 3}, {"a": "x", "b": "y"}, {"a": GRAPH, "b": "t", "c": "u"},
        ]
        for payload in payloads:
            assert K.unwrap_envelope(payload) == P2.unwrap_envelope(payload), payload


# ======================================================================================
# 3. structured output
# ======================================================================================
class TestTheStructuredOutputSchema:

    def test_the_envelope_cannot_be_sent_as_structured_output(self):
        problems = K.structured_output_problems(K.load_kit().schema)
        text = " ".join(problems)
        assert "minProperties" in text and "maxProperties" in text
        assert "additionalProperties must be false" in text

    def test_the_strict_wrapping_passes_and_is_the_envelopes_own_branch(self):
        kit = K.load_kit()
        strict = kit.strict_tool["function"]["parameters"]
        assert K.structured_output_problems(strict) == []
        assert strict in kit.schema["properties"]["summary_graph"]["anyOf"]
        assert K.graph_part(strict) == K.graph_part(kit.schema)
        assert strict["required"] == ["summary_graph"] and strict["additionalProperties"] is False
        assert kit.strict_tool["function"]["name"] == kit.tool["function"]["name"]
        # a strict answer is read as the canonical wrapping
        assert K.unwrap_envelope({"summary_graph": GRAPH}) == (GRAPH, "plain")

    @pytest.mark.parametrize("model,strict", [
        ("claude-sonnet-5-5-api", True), ("claude-opus-5-5-api", True), ("gpt-6-luna", True),   # all on structured output
        ("claude-sonnet-5", False), ("nemotron", False), ("mimo-v2-6-pro", False), ("claude-sonnet-5-5-cc", False)])
    def test_each_route_is_sent_the_right_schema(self, model, strict):
        kit, spec = K.load_kit(), get_model(model)
        assert (kit.tool_for(spec) is kit.strict_tool) is strict
        assert kit.schema_sha12(spec) == (tool_schema_sha(kit.strict_tool) if strict else ENVELOPE_SHA12)

    @pytest.mark.parametrize("schema,needle", [
        ({"type": "object", "properties": {"a": {"type": "string"}}}, "without additionalProperties"),
        ({"type": "object", "properties": {"a": {"type": "string", "minLength": 2}},
          "additionalProperties": False}, "minLength"),
        ({"type": "object", "properties": {"a": {"type": "array", "items": {"type": "string"}, "maxItems": 3}},
          "additionalProperties": False}, "maxItems"),
        ({"type": "object", "properties": {"a": {"type": "array", "items": {"type": "string"}, "minItems": 2}},
          "additionalProperties": False}, "minItems 2"),
        ({"type": "object", "properties": {"a": {"enum": [{"x": 1}]}}, "additionalProperties": False},
         "complex values"),
        ({"type": "object", "properties": {"a": {"type": "string", "format": "regex"}},
          "additionalProperties": False}, "format"),
        ({"type": "object", "properties": {f"p{i}": {"type": "string"} for i in range(25)},
          "additionalProperties": False}, "optional properties"),
        ({"type": "object", "properties": {f"p{i}": {"anyOf": [{"type": "string"}, {"type": "null"}]}
                                           for i in range(17)},
          "required": [f"p{i}" for i in range(17)], "additionalProperties": False}, "union parameters"),
    ])
    def test_each_documented_limit_is_checked(self, schema, needle):
        assert any(needle in p for p in K.structured_output_problems(schema))


# ======================================================================================
# 4. end to end on fake clients
# ======================================================================================
def _anthropic_body(model_id: str, payload: dict[str, Any] | None, tool_name: str, *,
                    stop: str = "end_turn") -> dict[str, Any]:
    """The normalized Messages body the Anthropic client returns on structured output: the text block with
    the JSON, and a synthetic ``tool_use`` block named after the tool (none on a refusal or a truncation)."""
    content: list[dict[str, Any]] = [{"type": "thinking", "thinking": "weighing it", "signature": "s"}]
    if payload is not None:
        content.append({"type": "text", "text": json.dumps(payload)})
        if stop not in ("refusal", "max_tokens"):
            content.append({"type": "tool_use", "id": "structured_output", "name": tool_name,
                            "input": payload, "synthetic": "structured_output"})
    return {"id": "msg_fake", "type": "message", "role": "assistant", "model": model_id, "content": content,
            "stop_reason": stop, "stop_sequence": None,
            "usage": {"input_tokens": 1000, "output_tokens": 200, "cache_read_input_tokens": 0,
                      "cache_creation_input_tokens": 0}}


def _openai_body(model_id: str, payload: dict[str, Any] | None, tool_name: str, *,
                 refusal: str | None = None, finish: str | None = None) -> dict[str, Any]:
    """The normalized (chat-completions-shaped) body the OpenAI client returns for a Responses answer."""
    message: dict[str, Any] = {"role": "assistant", "content": None, "refusal": refusal,
                               "reasoning": "a returned chain" if model_id.endswith(":free") else None}
    if payload is not None and refusal is None and finish != "length":
        message["tool_calls"] = [{"id": "call_fake", "type": "function",
                                  "function": {"name": tool_name, "arguments": json.dumps(payload)}}]
    return {"id": "resp_fake", "model": model_id, "provider": "OpenAI",
            "status": "incomplete" if finish == "length" else "completed", "incomplete_details": None,
            "choices": [{"index": 0, "finish_reason": finish or ("content_filter" if refusal else "tool_calls"),
                         "message": message}],
            "usage": {"prompt_tokens": 1000, "completion_tokens": 200, "total_tokens": 1200,
                      "completion_tokens_details": {"reasoning_tokens": 150},
                      "prompt_tokens_details": {"cached_tokens": 0, "cache_write_tokens": 0}}}


_RAW_USAGE = {
    "anthropic": {"input_tokens": 1000, "output_tokens": 200, "cache_read_input_tokens": 0,
                  "cache_creation_input_tokens": 0},
    "openai": {"input_tokens": 1000, "input_tokens_details": {"cached_tokens": 0, "cache_write_tokens": 0},
               "output_tokens": 200, "output_tokens_details": {"reasoning_tokens": 150}},
}


class FakeWorld:
    """The fake API: per-statement behaviours, a log of every fresh request, and one lock."""

    def __init__(self) -> None:
        self.lock = threading.Lock()
        self.fresh: list[dict[str, Any]] = []
        #: base item id -> "refuse" | "truncate_once" | "transport_once" | "transport"
        self.graph_behaviour: dict[str, str] = {}
        self._seen: dict[str, int] = {}
        self.verdicts: dict[str, str] = {}

    def respond(self, spec: Any, *, item_id: str, tool: dict[str, Any] | None) -> tuple[dict[str, Any], dict]:
        base = item_id.split("#", 1)[0]
        route = "anthropic" if spec.provider_api == "anthropic" else "openai"   # OpenRouter: chat-shaped too
        extraction = item_id.endswith(K.EXTRACT_SUFFIX)
        name = tool["function"]["name"] if tool else "submit_verdict"
        payload: dict[str, Any] = ({"summary_graph": GRAPH} if extraction
                                   else {"verdict": self.verdicts.get(base, "supported")})
        behaviour = self.graph_behaviour.get(base) if extraction else None
        with self.lock:
            n = self._seen[item_id] = self._seen.get(item_id, 0) + 1
        if behaviour in ("transport", "transport_once") and (behaviour == "transport" or n == 1):
            raise ClientError(f"{item_id}: giving up after 5 attempts. Last error: connection reset")
        if route == "anthropic":
            if behaviour == "refuse":
                return _anthropic_body(spec.model_id, None, name, stop="refusal"), _RAW_USAGE[route]
            if behaviour == "truncate_once" and n == 1:
                return _anthropic_body(spec.model_id, None, name, stop="max_tokens"), _RAW_USAGE[route]
            return _anthropic_body(spec.model_id, payload, name), _RAW_USAGE[route]
        if behaviour == "refuse":
            return _openai_body(spec.model_id, None, name, refusal="I can't help with that."), _RAW_USAGE[route]
        if behaviour == "truncate_once" and n == 1:
            return _openai_body(spec.model_id, None, name, finish="length"), _RAW_USAGE[route]
        return _openai_body(spec.model_id, payload, name), _RAW_USAGE[route]


class FakeAPIClient:
    """Stands in for ``AnthropicClient`` / ``OpenAIClient``: the design's call contract, offline."""

    def __init__(self, spec: Any, *, cache_dir: Path, spend_guard: SpendGuard | None, world: FakeWorld) -> None:
        self.spec, self.spend_guard, self.world = spec, spend_guard, world
        self.cache_dir = Path(cache_dir)
        self.cache_dir.mkdir(parents=True, exist_ok=True)
        self.stats = ClientStats()
        self.usage = UsageLedger()
        self.min_interval_s = 0.0
        self.item_time_limit_s: float | None = None
        self.api_key = "sk-test-not-a-real-key"

    def _key(self, item_id: str, prompt_condition: str, sub_condition: str, prompt_sha256: str,
             tool: dict[str, Any] | None) -> str:
        name = tool["function"]["name"] if tool else "submit_verdict"
        return hashlib.sha256("\x00".join([self.spec.model_id, prompt_condition, sub_condition, item_id,
                                            prompt_sha256, name]).encode("utf-8")).hexdigest()

    def call(self, *, item_id: str, messages: list[dict[str, Any]], prompt_condition: str, sub_condition: str,
             prompt_sha256: str, max_tokens: int = 512, reasoning: Any = None, omit_reasoning: bool = False,
             system_prefix: str = "", extra_body: Any = None, tool_choice: str = "forced",
             send_tools: bool = True, tool: dict[str, Any] | None = None, cache_prefix: str | None = None,
             thinking: Any = None, output_config: Any = None, stream: bool = False) -> CallResult:
        sub = self.spec.sub(sub_condition)
        # the route's own payloads, exactly as the arm defines them
        if self.spec.provider_api == "anthropic":
            assert (thinking, output_config, stream) == (sub.thinking, sub.output_config, sub.streaming)
            assert reasoning is None
        else:
            assert reasoning == sub.reasoning and thinking is None and output_config is None
        assert max_tokens == sub.max_tokens and send_tools and tool_choice == "forced"
        if tool is not None and K.uses_structured_output(self.spec):
            assert K.structured_output_problems(tool["function"]["parameters"]) == []
        key = self._key(item_id, prompt_condition, sub_condition, prompt_sha256, tool)
        path = self.cache_dir / key[:2] / f"{key}.json"
        if path.exists():
            entry = json.loads(path.read_text(encoding="utf-8"))
            self.stats.cached += 1
            self.usage.record(CallCost.from_dict(entry.get("usage_cost")), fresh=False)
            return CallResult(item_id, key, entry["response"], from_cache=True)
        if self.spend_guard is not None:
            self.spend_guard.check(item_id)
        body, raw = self.world.respond(self.spec, item_id=item_id, tool=tool)
        cost = (anthropic_call_cost if self.spec.provider_api == "anthropic" else openai_call_cost)(self.spec, raw)
        if self.spend_guard is not None:
            self.spend_guard.add(cost.usd)
        self.usage.record(cost, fresh=True)
        self.stats.calls += 1
        with self.world.lock:
            self.world.fresh.append({"item_id": item_id, "condition": prompt_condition, "tool": tool,
                                     "cache_prefix": cache_prefix, "messages": messages})
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps({
            "cache_key": key, "item_id": item_id, "model": self.spec.model_id,
            "prompt_condition": prompt_condition, "sub_condition": sub_condition, "prompt_sha256": prompt_sha256,
            "tool_name": tool["function"]["name"] if tool else "submit_verdict",
            "tool_schema_sha": tool_schema_sha(tool), "answer_channel": self.spec.answer_channel,
            "usage_cost": cost.to_dict(), "cost_usd": cost.usd, "response": body}), encoding="utf-8")
        return CallResult(item_id, key, body, from_cache=False)

    def evict(self, *, item_id: str, prompt_condition: str, sub_condition: str, prompt_sha256: str,
              system_prefix: str = "", tool_choice: str = "forced", send_tools: bool = True,
              tool_name: str = "submit_verdict", tool: dict[str, Any] | None = None) -> bool:
        key = self._key(item_id, prompt_condition, sub_condition, prompt_sha256, tool)
        path = self.cache_dir / key[:2] / f"{key}.json"
        if path.exists():
            path.unlink()
            return True
        return False

    def api_usage_report(self) -> dict[str, Any]:
        return self.usage.report(self.spec, self.spend_guard)

    def merge_api_usage_from(self, others: list[Any]) -> None:
        self.usage.merge([o.usage for o in others])


#: The synthetic benchmark: two halves; two scientific statements share one document (the document grouping).
DOCS = {"A": "Document A reports a rise of 1.5 in the measured trend.", "B": "Document B says nothing relevant.",
        "C": "Document C describes earlier studies.", "D": "Article D about a city.", "E": "Article E, a river."}
STATEMENTS = {
    "scientific": [("A", "The trend rose.", None, "supported"), ("A", "The trend fell.", None, "contradicted"),
                   ("B", "Funding doubled.", None, "not_mentioned"), ("C", "Studies agree.", None, "supported")],
    "general": [("D", "It is large.", "How big is the city?", "supported"),
                ("E", "It is short.", "How long is the river?", "contradicted"),
                ("E", "Nobody knows.", "Who named the river?", "not_mentioned")],
}


def _write_items(folder: Path) -> tuple[dict[str, Path], dict[str, dict[str, Any]]]:
    paths, texts = {}, {}
    for half, rows in STATEMENTS.items():
        bench = "climatecheck" if half == "scientific" else "triviaplus"
        lines = []
        for i, (doc, claim, query, gold) in enumerate(rows):
            item_id = f"{bench}:synthetic:{half}{i}"
            texts[item_id] = {"evidence": DOCS[doc], "candidate": claim, "query": query}
            lines.append({"item_id": item_id, "benchmark": bench, "domain": half,
                          "task_type": "claim_verification", "cluster_id": f"{bench}:c{half}{i}",
                          "evidence": None, "query": None, "candidate": None, "gold_3class": gold,
                          "gold_binary": 0 if gold == "supported" else 1, "gold_label_source": "synthetic",
                          # what the standard tables read: ClimateCheck's narrative groups (T3), TRIVIA+'s
                          # length band and source (T4, T5)
                          "strata": ({"arm": half, "arm_source": bench, "arm_band": "<1K",
                                      "narrative_groups": ["1"], "narrative_group": "1"}
                                     if bench == "climatecheck" else
                                     {"arm": half, "arm_source": bench, "arm_band": "<1K",
                                      "len_band": "short_lt1k", "src": "trivia"}),
                          "evidence_chars": len(DOCS[doc]), "candidate_chars": len(claim), "sample_weight": 1.0})
        paths[half] = folder / f"items_synthetic_{half}.jsonl"
        paths[half].write_text("".join(json.dumps(r) + "\n" for r in lines), encoding="utf-8")
    return paths, texts


@pytest.fixture
def world(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> dict[str, Any]:
    """Every output path in tmp_path, the fake API in place of the clients, and hydration from DOCS."""
    monkeypatch.setattr(sg_run, "STATE_DIR", tmp_path / "state")
    monkeypatch.setattr(sg_run, "GRAPHS_DIR", tmp_path / "graphs")
    monkeypatch.setattr(sg_report, "RECORD_DIR", tmp_path / "record")
    monkeypatch.setattr(sg_report, "RESAMPLES", 200)
    benchmarks = {**sg_report.BENCHMARKS,
                  "synthetic": {"stem": "synthetic_{half}", "label": "synthetic", "tier": tmp_path / "tables",
                                "what": "a synthetic two-half set", "halves": "one per synthetic half"}}
    for name in ("final", "final_pilot"):
        benchmarks[name] = {**benchmarks[name], "tier": tmp_path / "tables"}
    monkeypatch.setattr(sg_report, "BENCHMARKS", benchmarks)
    fake = FakeWorld()
    built: list[FakeAPIClient] = []

    def make_client(spec, *, cache_dir, daily_budget, guard):
        client = FakeAPIClient(spec, cache_dir=cache_dir, spend_guard=guard, world=fake)
        built.append(client)
        return client

    monkeypatch.setattr(sg_run, "_make_client", make_client)
    items, texts = _write_items(tmp_path)
    monkeypatch.setattr(sg_run, "hydrate", lambda rows: [{**r, **texts[r["item_id"]]} for r in rows])
    return {"fake": fake, "items": items, "texts": texts, "tmp": tmp_path, "built": built}


def _argv(w: dict[str, Any], half: str, model: str, *extra: str, cap: str | None = "5",
          judges: str = "SGD", workers: str = "2") -> list[str]:
    argv = ["--items", str(w["items"][half]), "--tag", "run1",
            "--cache-dir", str(w["tmp"] / f"cache_run1_sg_{model.replace('-', '_')}"),
            "--model", model, "--gen-sub", "effort_medium", "--judge-sub", "effort_high",
            "--judges", judges, "--workers", workers, "--allow-paid", *extra]
    if cap is not None:
        argv += ["--max-usd", cap]
    return argv


def _state(w: dict[str, Any], half: str, model: str) -> dict[str, Any]:
    return json.loads(sg_run.state_path("run1", w["items"][half], model, "effort_medium").read_text(encoding="utf-8"))


def _store(w: dict[str, Any], half: str, model: str) -> list[dict[str, Any]]:
    return sg_run.read_jsonl(sg_run.store_path("run1", w["items"][half], model, "effort_medium"))


def _cache_files(w: dict[str, Any], model: str) -> list[Path]:
    return list((w["tmp"] / f"cache_run1_sg_{model.replace('-', '_')}").rglob("*.json"))


class TestEndToEnd:

    @pytest.mark.parametrize("model", ["claude-sonnet-5-5-api", "gpt-6-luna"])
    def test_both_halves_then_the_report(self, world, model, capsys):
        w, spec = world, get_model(model)
        if model == "gpt-6-luna":       # one refused graph on the OpenAI route: kept, never re-asked
            w["fake"].graph_behaviour["triviaplus:synthetic:general2"] = "refuse"
        for i, (_, _, _, gold) in enumerate(STATEMENTS["general"]):
            w["fake"].verdicts[f"triviaplus:synthetic:general{i}"] = gold
        for half in ("scientific", "general"):
            assert sg_run.main(_argv(w, half, model)) == 0
        out = capsys.readouterr().out
        kit = K.load_kit()
        state = _state(w, "scientific", model)
        assert state["config"]["schema_sha12"] == kit.schema_sha12(spec)
        assert state["config"]["route"] == spec.provider_api
        assert state["config"]["answer_channel"] == spec.answer_channel
        assert state["api_usage"]["fresh"]["cost_usd"] > 0
        assert state["api_usage"]["by_leg"][0]["report"]["fresh"]["calls"] == 8
        # the extraction went out with the route's tool, the document prefix for the prompt cache
        extractions = [c for c in w["fake"].fresh if c["condition"] == "SG2"]
        assert extractions and all(c["tool"] == kit.tool_for(spec) for c in extractions)
        assert all(c["cache_prefix"].startswith("# The document\n\n<document>\n") for c in extractions)
        judged = [c for c in w["fake"].fresh if c["condition"] == "SGD2"]
        assert all(c["cache_prefix"].startswith("SOURCE:\n") for c in judged)
        assert not [c for c in w["fake"].fresh if c["condition"] == "SGO2"]      # --judges SGD
        sci = _store(w, "scientific", model)
        assert [r["verdicts"] for r in sci] == [{"SGD": "supported"}] * 4
        assert {r["envelope"] for r in sci} == {"plain"}
        gen = _store(w, "general", model)
        if model == "gpt-6-luna":
            assert gen[2]["failure_kind"] == "refusal" and gen[2]["refused_key"]
            assert sum(1 for r in gen if "verdicts" in r) == 2
        assert "FAILED (refusal)" in out if model == "gpt-6-luna" else "FAILED" not in out

        assert sg_report.main(["--benchmark", "synthetic", "--tag", "run1", "--model", model,
                               "--gen-sub", "effort_medium", "--judges", "SGD"]) == 0
        slug = model.replace("-", "_")
        run_json = json.loads((w["tmp"] / "record" /
                               f"summarygraph_v2_synthetic_{slug}_effort_medium_run1_run.json").read_text())
        assert run_json["route"] == spec.provider_api
        assert run_json["cache_check"]["missing"] == run_json["cache_check"]["extra"] == 0
        # both routes answer through structured output (GPT-6 Luna included), each in its own field
        assert run_json["generation"]["sent_as"].startswith(
            "text.format" if model == "gpt-6-luna" else "output_config.format")
        assert run_json["halves"]["scientific"]["api_usage"]["fresh_cost_usd"] > 0
        tokens = run_json["halves"]["scientific"]["tokens"]
        assert tokens["generation"]["calls"] == 4 and tokens["generation"]["usd"] > 0
        assert (tokens["generation"]["reasoning"] is None) is (model == "claude-sonnet-5-5-api")
        record = (w["tmp"] / "record" / f"summarygraph_v2_synthetic_general_{slug}_effort_medium_run1.jsonl")
        rows = [json.loads(line) for line in record.read_text(encoding="utf-8").splitlines()]
        if model == "gpt-6-luna":
            assert rows[2]["judge_graph_doc"] == {"pred_3class": "parse_failure", "parse_status": "refusal"}
        tables = w["tmp"] / "tables" / (f"tables_summary_graph_doc_effort_high_synthetic_"
                                        f"{sg_report.MODEL_TEXT[model]['suffix']}_run1")
        t9 = (tables / "T9.md").read_text(encoding="utf-8")
        assert "src/summary_graph/run.py" in t9 and "Cost at list prices" in t9
        assert not (w["tmp"] / "tables" / f"tables_summary_graph_only_effort_high_synthetic_"
                    f"{sg_report.MODEL_TEXT[model]['suffix']}_run1").exists()
        assert (tables / "T1.md").exists()

    def test_a_resume_is_served_from_the_cache(self, world, capsys):
        w, model = world, "claude-sonnet-5-5-api"
        assert sg_run.main(_argv(w, "scientific", model)) == 0
        n_fresh, n_files = len(w["fake"].fresh), len(_cache_files(w, model))
        assert n_fresh == n_files == 8
        capsys.readouterr()
        assert sg_run.main(_argv(w, "scientific", model, "--spent-usd", "0.032")) == 0
        assert len(w["fake"].fresh) == n_fresh                      # nothing asked again
        assert "4 statement(s) already judged in this run" in capsys.readouterr().out
        state = _state(w, "scientific", model)
        assert len(state["legs"]) == 2 and state["api_usage"]["by_leg"][1]["fresh_cost_usd"] == 0
        assert state["api_usage"]["fresh"]["cost_usd"] == state["api_usage"]["by_leg"][0]["fresh_cost_usd"]

    def test_the_spend_cap_stops_cleanly_and_the_resume_line_carries_the_spend(self, world, capsys):
        """$0.004 a call on Sonnet 5.5 here: a $0.010 cap stops at the fourth call (the second statement's
        judge) — one statement kept, the second statement's graph cached, nothing recorded as a failure."""
        w, model = world, "claude-sonnet-5-5-api"
        assert sg_run.main(_argv(w, "scientific", model, cap="0.010", workers="1")) == 1
        out = capsys.readouterr().out
        assert "SPEND CAP reached" in out and "--spent-usd 0.012000" in out
        store = _store(w, "scientific", model)
        assert len(store) == 1 and "verdicts" in store[0] and not any("failure_kind" in r for r in store)
        assert len(w["fake"].fresh) == 3
        state = _state(w, "scientific", model)
        assert state["api_usage"]["fresh"]["cost_usd"] == pytest.approx(0.012)
        # resume with a higher cap and what was spent: only what is missing is asked
        assert sg_run.main(_argv(w, "scientific", model, "--spent-usd", "0.012", cap="1")) == 0
        assert len(w["fake"].fresh) == 8                            # 3 before + 5 now: nothing paid twice
        state = _state(w, "scientific", model)
        assert state["api_usage"]["fresh"]["cost_usd"] == pytest.approx(0.032)
        assert len(_store(w, "scientific", model)) == 4

    @pytest.mark.parametrize("model", ["claude-sonnet-5-5-api", "gpt-6-luna"])
    def test_a_refused_graph_is_kept_and_never_asked_again(self, world, model):
        w = world
        w["fake"].graph_behaviour["climatecheck:synthetic:scientific2"] = "refuse"
        assert sg_run.main(_argv(w, "scientific", model)) == 0
        row = _store(w, "scientific", model)[2]
        assert row["failure_kind"] == "refusal" and row["refused_key"]
        asked = len(w["fake"].fresh)
        assert sg_run.main(_argv(w, "scientific", model)) == 0       # the refusal is read back, not re-rolled
        assert len(w["fake"].fresh) == asked
        assert _store(w, "scientific", model)[2]["failure_kind"] == "refusal"

    @pytest.mark.parametrize("model", ["claude-sonnet-5-5-api", "gpt-6-luna"])
    def test_a_truncated_graph_is_evicted_logged_and_asked_again(self, world, model):
        w = world
        w["fake"].graph_behaviour["climatecheck:synthetic:scientific3"] = "truncate_once"
        assert sg_run.main(_argv(w, "scientific", model)) == 0
        assert "verdicts" in _store(w, "scientific", model)[3]
        assert len(_cache_files(w, model)) == 8                      # the truncation was evicted: still 1:1
        rejects = w["tmp"] / "graphs" / (f"graphs_rejected_summarygraph_synthetic_scientific_"
                                         f"{model.replace('-', '_')}_effort_medium_run1.jsonl")
        logged = [json.loads(line) for line in rejects.read_text(encoding="utf-8").splitlines()]
        assert len(logged) == 1 and logged[0]["reason"].startswith("truncated")

    def test_a_transport_failure_exits_1_and_is_asked_on_the_next_leg(self, world, capsys):
        w, model = world, "gpt-6-luna"
        w["fake"].graph_behaviour["climatecheck:synthetic:scientific1"] = "transport_once"
        assert sg_run.main(_argv(w, "scientific", model)) == 1
        assert "network/transport errors" in capsys.readouterr().out
        assert _store(w, "scientific", model)[1]["failure_kind"] == "transport"
        assert sg_run.main(_argv(w, "scientific", model)) == 0
        assert all("verdicts" in r for r in _store(w, "scientific", model))

    def test_five_failed_statements_in_a_row_stop_the_leg(self, world, capsys):
        w, model = world, "gpt-6-luna"
        rows = [(f"D", f"claim {i}", "q?", "supported") for i in range(7)]
        lines = [json.loads(line) for line in w["items"]["general"].read_text().splitlines()]
        template = lines[0]
        many = []
        for i in range(7):
            item_id = f"triviaplus:synthetic:many{i}"
            w["texts"][item_id] = {"evidence": DOCS["D"], "candidate": rows[i][1], "query": "q?"}
            many.append({**template, "item_id": item_id, "cluster_id": f"c{i}"})
            w["fake"].graph_behaviour[item_id] = "transport"
        w["items"]["general"].write_text("".join(json.dumps(r) + "\n" for r in many), encoding="utf-8")
        assert sg_run.main(_argv(w, "general", model, workers="1")) == 1
        assert "5 consecutive generation failures" in capsys.readouterr().out
        assert len(_store(w, "general", model)) == 5

    def test_the_state_refuses_an_invocation_that_disagrees(self, world):
        w, model = world, "gpt-6-luna"
        assert sg_run.main(_argv(w, "scientific", model)) == 0
        argv = _argv(w, "scientific", model)
        argv[argv.index("--judge-sub") + 1] = "effort_xhigh"
        with pytest.raises(SystemExit, match="state disagrees"):
            sg_run.main(argv)

    def test_a_probe_writes_nothing_but_the_cache_and_its_store(self, world):
        w, model = world, "claude-sonnet-5-5-api"
        ids = w["tmp"] / "probe_ids.txt"
        ids.write_text("climatecheck:synthetic:scientific0\n", encoding="utf-8")
        out = w["tmp"] / "graphs_probe.jsonl"
        assert sg_run.main(_argv(w, "scientific", model, "--probe-ids", str(ids), "--probe-out", str(out))) == 0
        assert len(sg_run.read_jsonl(out)) == 1
        assert not (w["tmp"] / "state").exists()
        assert len(_cache_files(w, model)) == 2

    def test_openrouter_still_runs_and_its_sidecar_survives_a_resume(self, world, capsys):
        """The free Nemotron route, as the original OpenRouter runner ran it: no cap (none is accepted),
        the daily budget split across the workers, the returned chains in a ``reasoning_`` sidecar that a
        resumed leg rebuilds from the cache rather than dropping."""
        w, model = world, "nemotron"
        argv = _argv(w, "scientific", model, cap=None)
        argv[argv.index("--gen-sub") + 1] = argv[argv.index("--judge-sub") + 1] = "reasoning_max"
        argv += ["--reasoning-dir", str(w["tmp"] / "tables"), "--daily-budget", "100"]
        assert sg_run.main(argv) == 0
        assert len(w["built"]) == 2 and all(c.spend_guard is None for c in w["built"])
        sidecar = next((w["tmp"] / "tables").glob("reasoning_*_summarygraph_synthetic_scientific_*.jsonl"))
        first = sidecar.read_text(encoding="utf-8").splitlines()
        assert len(first) == 8 and {json.loads(line)["stage"] for line in first} == {"extract", "SGD"}
        assert "api_usage" not in json.loads(sg_run.state_path("run1", w["items"]["scientific"], model,
                                                                 "reasoning_max").read_text())
        assert sg_run.main(argv) == 0                                    # every statement reused
        assert sidecar.read_text(encoding="utf-8").splitlines() == first

    def test_print_state_path(self, world, capsys):
        w = world
        assert sg_run.main(_argv(w, "scientific", "gpt-6-luna", "--print-state-path")) == 0
        assert capsys.readouterr().out.strip().endswith("run1_synthetic_scientific_gpt_6_luna_effort_medium.json")


class TestTheSmallParts:

    def test_text_from_reads_the_file_points_media_at_it_and_needs_a_picture_reader(self, monkeypatch, tmp_path):
        from src import media

        rows = [{"item_id": "cap:x:1", "benchmark": "cap"}]
        text_from = tmp_path / "final_matched_benchmark.jsonl"
        seen: dict[str, Any] = {}
        monkeypatch.setattr(FB, "texts_from_file",
                            lambda path, items: [{**items[0], "evidence": f"A table: ![](images/{'ab' * 32}.jpg)"}])
        monkeypatch.setattr(media, "set_image_root", lambda path: seen.setdefault("root", path))
        hydrated, note = sg_run._load_texts(rows, tmp_path / "items_final_pilot_scientific.jsonl", text_from,
                                            get_model("claude-sonnet-5-5-api"))
        assert seen["root"] == tmp_path and "cap:x:1" in hydrated and "texts from" in note
        with pytest.raises(media.MediaError):
            sg_run._load_texts(rows, tmp_path / "x.jsonl", text_from, get_model("nemotron"))

    @pytest.mark.parametrize("argv,want", [
        (["--items", "a"], ["--items", "a", "--spent-usd", "1.250000"]),
        (["--spent-usd", "0.5", "--items", "a"], ["--spent-usd", "1.250000", "--items", "a"]),
        (["--spent-usd=0.5"], ["--spent-usd=1.250000"]),
    ])
    def test_the_resume_line_carries_everything_spent(self, argv, want):
        guard = SpendGuard(10.0, already_spent_usd=0.5)
        guard.add(0.75)
        assert sg_run._resume_line(argv, guard) == " ".join(["python", "-m", "src.summary_graph.run", *want])
        assert sg_run._resume_line(argv, None).endswith(" ".join(argv))

    def test_the_state_is_what_src_api_limits_reads_as_spend(self, tmp_path):
        from src.api_limits import spent_in_manifests

        state = tmp_path / "s.json"
        state.write_text(json.dumps({"api_usage": {"fresh": {"cost_usd": 1.5}, "by_leg": []}}))
        assert spent_in_manifests([state]) == 1.5


class TestTheRefusals:

    @pytest.mark.parametrize("extra,cap,match", [
        ((), None, "never starts without a cap"),
        (("--spent-usd", "-1"), "5", "must not be negative"),
        (("--workers", "51"), "5", "--workers must be 1-50"),
        (("--text-from", "data/final_matched_benchmark/final_matched_benchmark.jsonl"), "5",
         "--text-from reads the final matched benchmark"),
    ])
    def test_an_api_run_is_refused_before_any_call(self, world, extra, cap, match):
        with pytest.raises(SystemExit, match=match):
            sg_run.main(_argv(world, "scientific", "claude-sonnet-5-5-api", *extra, cap=cap))
        assert world["fake"].fresh == [] and world["built"] == []

    def test_paid_without_allow_paid(self, world):
        argv = [a for a in _argv(world, "scientific", "gpt-6-luna") if a != "--allow-paid"]
        with pytest.raises(SystemExit, match="BILLED"):
            sg_run.main(argv)

    def test_the_cli_route_keeps_its_own_runner(self, world):
        with pytest.raises(SystemExit, match="run_summary_graph_claude_mirror"):
            sg_run.main(_argv(world, "scientific", "claude-sonnet-5-5-cc", cap=None))

    def test_no_cap_on_openrouter(self, world):
        with pytest.raises(SystemExit, match="enforced on the anthropic and openai routes only"):
            sg_run.main(_argv(world, "scientific", "mimo-v2-6-pro"))

    def test_the_shared_cache_and_an_untagged_cache(self, world):
        argv = _argv(world, "scientific", "gpt-6-luna")
        argv[argv.index("--cache-dir") + 1] = "cache"
        with pytest.raises(SystemExit, match="shared cache"):
            sg_run.main(argv)
        argv[argv.index("--cache-dir") + 1] = str(world["tmp"] / "cache_other")
        with pytest.raises(SystemExit, match="must carry the tag"):
            sg_run.main(argv)

    def test_the_three_class_file(self, world):
        argv = _argv(world, "scientific", "gpt-6-luna")
        argv[argv.index("--items") + 1] = "items/items_bandmatched_four_threeclass_scientific.jsonl"
        with pytest.raises(SystemExit, match="THREE-CLASS"):
            sg_run.main(argv)


# ======================================================================================
# the final-benchmark report: both table sets, on the real final-pilot item files
# ======================================================================================
def test_the_final_pilot_report_writes_both_table_sets(world, monkeypatch, capsys):
    """The pilot's 600 frozen rows (no text needed for the report), dummy texts for the run, the committed
    digests waived for those dummy texts only. Lenient judges by default, SGD only."""
    w, model = world, "claude-sonnet-5-5-api"
    pilot = {half: REPO / f"items/items_final_pilot_{half}.jsonl" for half in ("scientific", "general")}
    rows = {half: sg_run.read_jsonl(path) for half, path in pilot.items()}
    texts = {r["item_id"]: {"evidence": f"Document of {r['cluster_id']}.", "candidate": f"Claim {r['item_id']}.",
                            "query": r.get("query")} for half in rows for r in rows[half]}
    monkeypatch.setattr(sg_run, "hydrate", lambda rs: [{**r, **texts[r["item_id"]]} for r in rs])
    monkeypatch.setattr(FB, "verify_texts", lambda hydrated, **_: len(list(hydrated)))
    for half in ("scientific", "general"):
        for r in rows[half]:
            w["fake"].verdicts[r["item_id"]] = r["gold_3class"] or "contradicted"
    for half, path in pilot.items():
        argv = ["--items", str(path), "--tag", "run1", "--cache-dir", str(w["tmp"] / "cache_run1_pilot_sg"),
                "--model", model, "--gen-sub", "effort_medium", "--judge-sub", "effort_high", "--judges", "SGD",
                "--workers", "8", "--allow-paid", "--max-usd", "50"]
        assert sg_run.main(argv) == 0
    state = json.loads(sg_run.state_path("run1", pilot["scientific"], model, "effort_medium").read_text())
    assert state["config"]["judge_prompt"] == "lenient"
    capsys.readouterr()
    assert sg_report.main(["--benchmark", "final_pilot", "--tag", "run1", "--model", model,
                           "--gen-sub", "effort_medium", "--judges", "SGD"]) == 0
    tables = w["tmp"] / "tables" / "tables_summary_graph_doc_effort_high_final_pilot_sonnet55_api_run1"
    for t9 in (tables / "T9.md", tables / "three_class_version" / "T9.md", tables / "complete_version" / "T9.md"):
        text = t9.read_text(encoding="utf-8")
        assert "src/summary_graph/run.py" in text and "the lenient + list prompt's judge." in text
        assert "These tables were built from **2 runs**" not in text
    assert (tables / "three_class_version" / "T1.md").exists() and (tables / "complete_version" / "T1.md").exists()
    preds = sorted((w["tmp"] / "record").glob("predictions_*_condSGD_effort_high.jsonl"))
    assert len(preds) == 2
    first = json.loads(preds[0].read_text(encoding="utf-8").splitlines()[0])
    assert first["judge_prompt"] == "lenient" and first["prompt_condition"] == "SGD"


def test_a_big_pilot_run_is_cut_to_the_final_pilot_for_its_tables(world, monkeypatch, capsys):
    """GPT-6 Luna's summary-graph pilot run 1 is its big-pilot run cut to the pilot's 600 statements, with no
    call. The big-pilot run is checked and recorded as always; the tables are the pilot's."""
    w, model = world, "gpt-6-luna"
    monkeypatch.setitem(sg_report.BENCHMARKS, "final_bigpilot",
                        {**sg_report.BENCHMARKS["final_bigpilot"], "tier": w["tmp"] / "tables_big"})
    big = {half: REPO / f"items/items_final_bigpilot_{half}.jsonl" for half in ("scientific", "general")}
    rows = {half: sg_run.read_jsonl(path) for half, path in big.items()}
    texts = {r["item_id"]: {"evidence": f"Document of {r['cluster_id']}.", "candidate": f"Claim {r['item_id']}.",
                            "query": r.get("query")} for half in rows for r in rows[half]}
    monkeypatch.setattr(sg_run, "hydrate", lambda rs: [{**r, **texts[r["item_id"]]} for r in rs])
    monkeypatch.setattr(FB, "verify_texts", lambda hydrated, **_: len(list(hydrated)))
    for half in rows:
        for r in rows[half]:
            w["fake"].verdicts[r["item_id"]] = r["gold_3class"] or "contradicted"
    for half, path in big.items():
        argv = ["--items", str(path), "--tag", "run1", "--cache-dir", str(w["tmp"] / "cache_run1_bigpilot_sg"),
                "--model", model, "--gen-sub", "effort_medium", "--judge-sub", "effort_high", "--judges", "SGD",
                "--workers", "8", "--allow-paid", "--max-usd", "50"]
        assert sg_run.main(argv) == 0
    capsys.readouterr()
    base = ["--tag", "run1", "--model", model, "--gen-sub", "effort_medium", "--judges", "SGD"]
    with pytest.raises(SystemExit, match="--cut-to-pilot cuts a big-pilot run"):
        sg_report.main(["--benchmark", "final_pilot", *base, "--cut-to-pilot"])
    with pytest.raises(SystemExit, match="give one of them"):
        sg_report.main(["--benchmark", "final_bigpilot", *base, "--cut-to-pilot", "--record-only"])
    assert sg_report.main(["--benchmark", "final_bigpilot", *base, "--cut-to-pilot"]) == 0
    tables = w["tmp"] / "tables" / "tables_summary_graph_doc_effort_high_final_pilot_gpt6_luna_run1_cut"
    for t9 in (tables / "T9.md", tables / "three_class_version" / "T9.md", tables / "complete_version" / "T9.md"):
        text = t9.read_text(encoding="utf-8")
        assert text.count("**The answers behind these tables.**") == 1
        assert "These tables report the final-benchmark pilot's 600 statements, with the answers of " in text
        assert "(scientific half): 300 rows" in text and "(general half): 300 rows" in text
        assert "src/summary_graph/run.py" in text and "These tables were built from **2 runs**" not in text
    assert (tables / "three_class_version" / "T1.md").exists() and (tables / "complete_version" / "T1.md").exists()
    assert not (w["tmp"] / "tables_big").exists()              # the big pilot's own tables are a separate report
    record = w["tmp"] / "record" / "summarygraph_v2_final_bigpilot_general_gpt_6_luna_effort_medium_run1.jsonl"
    assert len(record.read_text(encoding="utf-8").splitlines()) == 491      # the record is the whole run's
    # the big pilot's own report afterwards: the same record, reproduced exactly, and its own tables
    assert sg_report.main(["--benchmark", "final_bigpilot", *base]) == 0
    assert (w["tmp"] / "tables_big" / "tables_summary_graph_doc_effort_high_final_bigpilot_gpt6_luna_run1"
            / "complete_version" / "T1.md").exists()


# ======================================================================================
# through the real API clients: only the transports are fake
# ======================================================================================
class _FakeMessage:
    def __init__(self, body: dict[str, Any]) -> None:
        self._body = body

    @property
    def stop_reason(self) -> Any:
        return self._body.get("stop_reason")

    def model_dump(self, mode: str = "json") -> dict[str, Any]:
        return json.loads(json.dumps(self._body))


class _FakeStream:
    def __init__(self, body: dict[str, Any]) -> None:
        self._message = _FakeMessage(body)

    def __iter__(self):
        yield {"type": "message_stop"}

    def close(self) -> None:
        pass

    def get_final_message(self) -> _FakeMessage:
        return self._message

    @property
    def current_message_snapshot(self) -> _FakeMessage:
        return self._message


class _FakeStreamManager:
    def __init__(self, body: dict[str, Any]) -> None:
        self._stream = _FakeStream(body)

    def __enter__(self) -> _FakeStream:
        return self._stream

    def __exit__(self, *exc: Any) -> bool:
        return False


class _FakeAnthropicSDK:
    """Answers a structured-output request from the schema it is held to: the graph or a verdict."""

    def __init__(self, sent: list[dict[str, Any]]) -> None:
        self.messages, self.sent = self, sent

    def with_options(self, **_: Any) -> _FakeAnthropicSDK:
        return self

    def stream(self, **kwargs: Any) -> _FakeStreamManager:
        self.sent.append(kwargs)
        schema = kwargs["output_config"]["format"]["schema"]
        payload = ({"summary_graph": GRAPH} if "summary_graph" in schema.get("properties", {})
                   else {"verdict": "supported"})
        return _FakeStreamManager({
            "id": "msg_x", "type": "message", "role": "assistant", "model": kwargs["model"],
            "content": [{"type": "thinking", "thinking": "a summary", "signature": "sig"},
                        {"type": "text", "text": json.dumps(payload)}],
            "stop_reason": "end_turn", "stop_sequence": None, "stop_details": None,
            "usage": {"input_tokens": 1000, "output_tokens": 200, "cache_creation_input_tokens": 0,
                      "cache_read_input_tokens": 0}})


class _FakeHTTPResponse:
    def __init__(self, payload: dict[str, Any]) -> None:
        self.status_code, self._payload, self.headers = 200, payload, {}
        self.text = json.dumps(payload)

    @property
    def ok(self) -> bool:
        return True

    def json(self) -> dict[str, Any]:
        return self._payload

    def iter_content(self, chunk_size: Any = None):
        yield self.text.encode("utf-8")

    def close(self) -> None:
        pass


def _responses_body(request: dict[str, Any]) -> dict[str, Any]:
    """A Responses API answer to ``request``, with the graph or a verdict: on the structured-output channel
    (``text.format``, as for GPT-6 Luna) a message whose text is the JSON; on the forced channel the
    function call."""
    structured = "text" in request
    name = request["text"]["format"]["name"] if structured else request["tools"][0]["name"]
    payload = {"summary_graph": GRAPH} if name == K.TOOL_NAME else {"verdict": "supported"}
    answer = ({"type": "message", "id": "msg_1", "status": "completed", "role": "assistant",
               "content": [{"type": "output_text", "text": json.dumps(payload), "annotations": []}]}
              if structured else
              {"type": "function_call", "id": "fc_1", "call_id": "call_1", "name": name,
               "arguments": json.dumps(payload), "status": "completed"})
    return {"id": "resp_x", "object": "response", "created_at": 1, "status": "completed", "error": None,
            "incomplete_details": None, "model": "gpt-6-luna-2026-05-18", "store": False,
            "output": [{"type": "reasoning", "id": "rs_1", "summary": []}, answer],
            "usage": {"input_tokens": 1000, "input_tokens_details": {"cached_tokens": 0, "cache_write_tokens": 0},
                      "output_tokens": 200, "output_tokens_details": {"reasoning_tokens": 150},
                      "total_tokens": 1200}}


@pytest.mark.parametrize("model", ["claude-sonnet-5-5-api", "gpt-6-luna"])
def test_through_the_real_clients(model, tmp_path, monkeypatch):
    """The runner and the report on the real ``AnthropicClient`` / ``OpenAIClient`` built by
    ``src.run._client_for`` with the run's spend guard — the joined parts, offline. Only the transports
    are fake: the SDK object on Anthropic's route, ``requests.post`` on OpenAI's."""
    import inspect
    import time as time_mod

    import requests

    from src import run as src_run

    if "spend_guard" not in inspect.signature(src_run._client_for).parameters:
        pytest.skip("src.run._client_for takes no spend_guard yet")
    monkeypatch.setattr(sg_run, "STATE_DIR", tmp_path / "state")
    monkeypatch.setattr(sg_run, "GRAPHS_DIR", tmp_path / "graphs")
    monkeypatch.setattr(sg_report, "RECORD_DIR", tmp_path / "record")
    monkeypatch.setattr(sg_report, "RESAMPLES", 200)
    monkeypatch.setattr(sg_report, "BENCHMARKS", {
        "synthetic": {"stem": "synthetic_{half}", "label": "synthetic", "tier": tmp_path / "tables",
                      "what": "a synthetic two-half set", "halves": "one per synthetic half"}})
    items, texts = _write_items(tmp_path)
    monkeypatch.setattr(sg_run, "hydrate", lambda rows: [{**r, **texts[r["item_id"]]} for r in rows])
    monkeypatch.setenv("ANTHROPIC_API_KEY", "sk-ant-test-not-a-real-key")
    monkeypatch.setenv("OPENAI_API_KEY", "sk-test-not-a-real-key")
    monkeypatch.setattr(time_mod, "sleep", lambda s: None)
    sent: list[dict[str, Any]] = []
    built: list[Any] = []
    real_make = sg_run._make_client

    def make(spec, *, cache_dir, daily_budget, guard):
        client = real_make(spec, cache_dir=cache_dir, daily_budget=daily_budget, guard=guard)
        client.min_interval_s = 0.0
        if spec.provider_api == "anthropic":
            client._sdk = _FakeAnthropicSDK(sent)
        built.append(client)
        return client

    monkeypatch.setattr(sg_run, "_make_client", make)

    def fake_post(url: str, **kwargs: Any) -> _FakeHTTPResponse:
        sent.append(kwargs["json"])
        return _FakeHTTPResponse(_responses_body(kwargs["json"]))

    monkeypatch.setattr(requests, "post", fake_post)
    for half in ("scientific", "general"):
        argv = ["--items", str(items[half]), "--tag", "run1", "--cache-dir", str(tmp_path / "cache_run1_real"),
                "--model", model, "--gen-sub", "effort_medium", "--judge-sub", "effort_high", "--judges", "SGD",
                "--workers", "3", "--allow-paid", "--max-usd", "5"]
        assert sg_run.main(argv) == 0
    spec, kit = get_model(model), K.load_kit()
    assert len({id(c.spend_guard) for c in built}) == 2     # one guard per process, shared by its workers
    assert len(sent) == 14              # 7 statements x (graph + SGD verdict): nothing asked twice
    if model == "gpt-6-luna":
        # the strict one-key wrapping in `text.format`, its one optional field sent nullable
        from src.client_openai import strict_output_schema

        formats = [r["text"]["format"] for r in sent]
        assert all(f["type"] == "json_schema" and f["strict"] is True for f in formats)
        graph_formats = [f for f in formats if f["name"] == K.TOOL_NAME]
        strict_sent, nullable = strict_output_schema(kit.strict_tool)
        assert nullable == ("$.summary_graph.summaries[].aliases",)
        assert len(graph_formats) == 7 and all(f["schema"] == strict_sent for f in graph_formats)
        assert all("tools" not in r and "tool_choice" not in r for r in sent)
    else:
        formats = [r["output_config"]["format"]["schema"] for r in sent]
        graph_formats = [f for f in formats if "summary_graph" in f.get("properties", {})]
        assert len(graph_formats) == 7
        assert all(f == kit.strict_tool["function"]["parameters"] for f in graph_formats)
        assert all("tools" not in r and "tool_choice" not in r for r in sent)
    store = _store({"items": items}, "scientific", model)
    assert [r["verdicts"] for r in store] == [{"SGD": "supported"}] * 4
    assert sg_report.main(["--benchmark", "synthetic", "--tag", "run1", "--model", model,
                           "--gen-sub", "effort_medium", "--judges", "SGD"]) == 0
    slug = model.replace("-", "_")
    run_json = json.loads((tmp_path / "record" / f"summarygraph_v2_synthetic_{slug}_effort_medium_run1_run.json")
                          .read_text(encoding="utf-8"))
    assert run_json["generation"]["tool_schema_sha"] == kit.schema_sha12(spec)
    assert run_json["cache_check"]["entries"] == 14 and run_json["cache_check"]["extra"] == 0
    assert run_json["halves"]["general"]["api_usage"]["fresh_cost_usd"] > 0
