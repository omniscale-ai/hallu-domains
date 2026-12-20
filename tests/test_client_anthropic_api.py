"""The direct Anthropic API route for Sonnet 5.5 / Opus 5.5, `src/client_anthropic.py`.

What is pinned here, offline (a fake SDK; no request ever leaves):

* the structured-output channel: no ``tools`` / ``tool_choice`` sent, the tool's schema (sanitised)
  in ``output_config.format`` beside the arm's effort, and the JSON reply turned back into a
  ``tool_use`` block that `src.parse`, ``tool_input_of`` and RefChecker read unchanged — for the default
  verdict, the flat rationale tool, the critic, the unsure tool and RefChecker's label tools;
* refusals, truncations and another model's answer stay missing data, never a label;
* the prompt-cache marks (system block; document's end with ``cache_prefix``), pictures in place
  with the composed ``#media:`` id, and ``evict`` deleting exactly what ``call`` wrote;
* the shared guards: the spend cap (a clean stop before any call), the rate gate on a 429, the
  account's spend limit, the usage ledger (fresh vs cached), and the wall clock on a stream;
* ``claude-sonnet-5`` (the forced-tool path) keeps its request and its keys.
"""

from __future__ import annotations

import copy
import hashlib
import json
import threading
import time
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any

import anthropic
import httpx
import pytest

from src import api_limits as AL
from src import media
from src.client import (VERDICT_TOOL, ClientError, DailyQuotaExhausted, FatalAPIError,
                        ItemTimeLimitExceeded, tool_schema_sha)
from src.client_anthropic import (API_CACHE_CONTROL, STRUCTURED_OUTPUT_TOOL_CHOICE,
                                  SYNTHETIC_TOOL_USE_ID, AnthropicClient,
                                  AnthropicSpendLimitReached, _rate_limit_wait, _same_model,
                                  structured_output_schema)
from src.critic import CRITIC_TOOL
from src.models import get_model
from src.parse import (REFCHECKER_LABEL, REFUSAL, SCHEMA_FAILURE, TRUNCATED, content_text,
                       count_thinking_blocks, has_tool_call, parse_response, schema_for_tool,
                       tool_input_of)
from src.rationale import RATIONALE_TOOL_FLAT, rationale_tool_for, unwrap_key_for
from src.refchecker import LABEL_TOOL, _joint_labels, joint_label_tool
from src.unsure import UNSURE_TOOL

SONNET55 = "claude-sonnet-5-5-api"
OPUS55 = "claude-opus-5-5-api"
H1, H2 = "1" * 64, "2" * 64

MESSAGES = [
    {"role": "system", "content": "You are a strict verification assistant."},
    {"role": "user", "content": "SOURCE:\ns\n\nCANDIDATE:\nc\n"},
]
BASE = dict(item_id="climatecheck:test:claim0001:abs0000001", messages=MESSAGES,
            prompt_condition="AN", sub_condition="effort_high", prompt_sha256="h" * 64)


# ── fake SDK plumbing — no network, ever ─────────────────────────────────────────────
class FakeMessage:
    def __init__(self, body: dict[str, Any]) -> None:
        self._body = copy.deepcopy(body)

    @property
    def stop_reason(self) -> Any:
        return self._body.get("stop_reason")

    def model_dump(self, mode: str = "json") -> dict[str, Any]:
        return copy.deepcopy(self._body)


class FakeStream:
    """What ``messages.stream(...).__enter__`` returns: iterable events, a final message, close().

    ``events`` items are yielded in order; a callable is called first (e.g. to sleep), an exception
    is raised. ``block=True`` then waits — as a stream that only pings would, since the SDK swallows
    pings — until ``close()`` is called, and fails the read the way a closed connection does."""

    def __init__(self, message: FakeMessage | None, events: list[Any] | None = None, *,
                 block: bool = False, snapshot: FakeMessage | None = None) -> None:
        self._message = message
        self._events = list(events) if events is not None else [{"type": "message_stop"}]
        self._block = block
        self._snapshot = snapshot
        self.closed = threading.Event()

    def __iter__(self):
        for event in self._events:
            if isinstance(event, BaseException):
                raise event
            if callable(event):
                event()
            yield event
        if self._block:
            if not self.closed.wait(timeout=10):
                raise AssertionError("the watchdog never closed the stream")
            raise httpx.ReadError("the connection was closed")

    def close(self) -> None:
        self.closed.set()

    def get_final_message(self) -> FakeMessage:
        if self._message is None:
            raise AssertionError("no message")
        return self._message

    @property
    def current_message_snapshot(self) -> FakeMessage:
        if self._snapshot is None:
            raise AssertionError("no snapshot")
        return self._snapshot


class _StreamManager:
    def __init__(self, stream: FakeStream) -> None:
        self.stream = stream

    def __enter__(self) -> FakeStream:
        return self.stream

    def __exit__(self, *exc: Any) -> bool:
        self.stream.close()
        return False


class FakeMessages:
    def __init__(self, outcomes: list[Any]) -> None:
        self.outcomes = list(outcomes)
        self.create_calls: list[dict[str, Any]] = []
        self.stream_calls: list[dict[str, Any]] = []
        self.count_calls: list[dict[str, Any]] = []

    def _next(self) -> Any:
        outcome = self.outcomes.pop(0)
        if isinstance(outcome, BaseException):
            raise outcome
        return outcome

    def create(self, **kwargs: Any) -> FakeMessage:
        self.create_calls.append(copy.deepcopy(kwargs))
        outcome = self._next()
        return outcome if isinstance(outcome, FakeMessage) else FakeMessage(outcome)

    def stream(self, **kwargs: Any) -> _StreamManager:
        self.stream_calls.append(copy.deepcopy(kwargs))
        outcome = self._next()
        if isinstance(outcome, FakeStream):
            return _StreamManager(outcome)
        return _StreamManager(FakeStream(FakeMessage(outcome)))

    def count_tokens(self, **kwargs: Any) -> Any:
        self.count_calls.append(copy.deepcopy(kwargs))

        class _Count:
            input_tokens = 1234

        return _Count()

    @property
    def sent(self) -> list[dict[str, Any]]:
        return self.create_calls + self.stream_calls


class FakeSDK:
    def __init__(self, outcomes: list[Any]) -> None:
        self.messages = FakeMessages(outcomes)
        self.timeouts: list[float] = []

    def with_options(self, *, timeout: float) -> FakeSDK:
        self.timeouts.append(timeout)
        return self


def _client(tmp_path: Path, outcomes: list[Any], *, key: str = SONNET55,
            **kwargs: Any) -> AnthropicClient:
    kwargs.setdefault("rate_gate", AL.RateGate(f"test-{key}"))
    cli = AnthropicClient(cache_dir=tmp_path / "c", spec=get_model(key),
                          api_key="sk-ant-test-not-real", min_interval_s=0.0, **kwargs)
    cli._sdk = FakeSDK(outcomes)
    return cli


def _arm(key: str = SONNET55, name: str = "effort_high") -> dict[str, Any]:
    sub = get_model(key).sub(name)
    return {"max_tokens": sub.max_tokens, **sub.call_kwargs()}


def _reply(text: str | None = '{"verdict": "contradicted"}', *, model: str = "claude-sonnet-5-5",
           stop: str = "end_turn", thinking: bool = True, usage: dict[str, Any] | None = None,
           extra: tuple[dict[str, Any], ...] = ()) -> dict[str, Any]:
    content: list[dict[str, Any]] = []
    if thinking:
        content.append({"type": "thinking", "thinking": "a summary", "signature": "sig"})
    if text is not None:
        content.append({"type": "text", "text": text})
    content.extend(extra)
    return {"id": "msg_test", "type": "message", "role": "assistant", "model": model,
            "content": content, "stop_reason": stop, "stop_sequence": None,
            "stop_details": None,
            "usage": usage or {"input_tokens": 1000, "output_tokens": 200,
                               "cache_creation_input_tokens": 300,
                               "cache_read_input_tokens": 5000}}


def _entry(cli: AnthropicClient, key: str) -> dict[str, Any]:
    return json.loads(cli._cache_path(key).read_text(encoding="utf-8"))


def _sha(parts: list[str]) -> str:
    return hashlib.sha256("\x00".join(parts).encode("utf-8")).hexdigest()


def _status_error(cls: type, status: int, *, headers: dict[str, str] | None = None,
                  body: Any = None, message: str = "synthetic test error") -> Exception:
    request = httpx.Request("POST", "https://api.anthropic.com/v1/messages")
    response = httpx.Response(status, request=request, headers=headers or {})
    return cls(message, response=response, body=body)


@pytest.fixture
def no_sleep(monkeypatch) -> list[float]:
    slept: list[float] = []
    monkeypatch.setattr("src.client_anthropic.time.sleep", lambda s: slept.append(s))
    monkeypatch.setattr("src.api_limits.random.uniform", lambda a, b: 0.0)
    return slept


# =====================================================================================
# 1. the request: structured output, never a tool
# =====================================================================================
class TestTheStructuredOutputRequest:
    @pytest.mark.parametrize("key", [SONNET55, OPUS55])
    def test_no_tool_the_schema_in_format_beside_the_effort(self, tmp_path, key) -> None:
        cli = _client(tmp_path, [_reply(model=get_model(key).model_id)], key=key)
        cli.call(**BASE, **_arm(key))
        (sent,) = cli._sdk.messages.stream_calls
        assert "tools" not in sent and "tool_choice" not in sent
        assert sent["output_config"]["effort"] == "high"
        fmt = sent["output_config"]["format"]
        assert fmt == {"type": "json_schema", "schema": VERDICT_TOOL["function"]["parameters"]}
        assert sent["thinking"] == {"type": "adaptive", "display": "summarized"}
        assert sent["model"] == get_model(key).model_id
        for banned in ("temperature", "top_p", "top_k", "seed", "fallbacks", "response_format",
                       "structured_outputs", "output_format", "betas", "extra_headers"):
            assert banned not in sent, banned

    def test_the_prompt_text_is_sent_unchanged(self, tmp_path) -> None:
        cli = _client(tmp_path, [_reply()])
        cli.call(**BASE, **_arm())
        (sent,) = cli._sdk.messages.stream_calls
        assert sent["system"][0]["text"] == MESSAGES[0]["content"]
        assert sent["messages"] == [MESSAGES[1]]       # text-only, no prefix: a plain string

    def test_every_arm_streams_and_sends_its_own_effort(self, tmp_path) -> None:
        spec = get_model(SONNET55)
        for name, sub in spec.sub_conditions.items():
            cli = _client(tmp_path / name, [_reply()])
            cli.call(**{**BASE, "sub_condition": name}, **_arm(SONNET55, name))
            (sent,) = cli._sdk.messages.stream_calls
            assert sent["output_config"]["effort"] == sub.output_config["effort"]
            assert sent["max_tokens"] == sub.max_tokens
            assert cli._sdk.messages.create_calls == []

    def test_build_kwargs_without_a_tool_carries_the_verdict_schema(self, tmp_path) -> None:
        """The contract `tests/test_models_and_thinking.py` pins, restated where it is built."""
        kwargs = _client(tmp_path, []).build_kwargs(
            system_text="s", user_messages=[{"role": "user", "content": "u"}],
            max_tokens=512, thinking={"type": "adaptive"}, output_config={"effort": "high"})
        assert kwargs["output_config"]["format"]["schema"]["properties"]["verdict"]["enum"] == [
            "supported", "contradicted", "not_mentioned"]
        assert "tools" not in kwargs and "tool_choice" not in kwargs

    def test_a_prose_call_sends_no_format_at_all(self, tmp_path) -> None:
        cli = _client(tmp_path, [_reply("(\"s\", \"p\", \"o\")")])
        result = cli.call(**{**BASE, "item_id": "x#extract"}, send_tools=False, **_arm())
        (sent,) = cli._sdk.messages.stream_calls
        assert sent["output_config"] == {"effort": "high"}
        assert not has_tool_call(result.body)
        assert content_text(result.body) == "(\"s\", \"p\", \"o\")"

    def test_auto_tool_choice_and_an_arm_format_are_refused(self, tmp_path) -> None:
        cli = _client(tmp_path, [_reply()])
        with pytest.raises(ClientError, match="no meaning on the structured-output"):
            cli.call(**BASE, tool_choice="auto", **_arm())
        with pytest.raises(ClientError, match="format"):
            cli.build_kwargs(system_text="s", user_messages=[{"role": "user", "content": "u"}],
                             max_tokens=8, thinking=None,
                             output_config={"effort": "high", "format": {}})
        assert cli._sdk.messages.sent == []

    def test_a_misconfigured_request_is_refused_before_the_cache_is_read(self, tmp_path) -> None:
        cli = _client(tmp_path, [_reply()])
        cli.call(**BASE, **_arm())                      # an answer now sits under the key
        with pytest.raises(ClientError, match="no meaning on the structured-output"):
            cli.call(**BASE, tool_choice="auto", **_arm())
        arm = _arm()
        arm["output_config"] = {"effort": "high", "format": {"type": "json_schema"}}
        with pytest.raises(ClientError, match="format"):
            cli.call(**BASE, **arm)
        assert cli.stats.cached == 0

    def test_the_openrouter_fields_are_still_refused(self, tmp_path) -> None:
        cli = _client(tmp_path, [_reply()])
        with pytest.raises(ClientError, match="OpenRouter body field"):
            cli.call(**BASE, reasoning={"effort": "high"}, **_arm())
        with pytest.raises(ClientError, match="extra_body"):
            cli.call(**BASE, extra_body={"x": 1}, **_arm())


# =====================================================================================
# 2. the schema as sent
# =====================================================================================
class TestTheSchemaSanitiser:
    def test_the_verdict_schema_needs_no_change_and_is_a_copy(self) -> None:
        schema, stripped = structured_output_schema(None)
        assert schema == VERDICT_TOOL["function"]["parameters"] and stripped == ()
        assert schema is not VERDICT_TOOL["function"]["parameters"]
        schema["properties"]["verdict"]["enum"].append("x")
        assert VERDICT_TOOL["function"]["parameters"]["properties"]["verdict"]["enum"] == [
            "supported", "contradicted", "not_mentioned"]

    def test_unsupported_keywords_go_min_items_0_and_1_stay(self) -> None:
        before = copy.deepcopy(RATIONALE_TOOL_FLAT)
        schema, stripped = structured_output_schema(RATIONALE_TOOL_FLAT)
        props = schema["properties"]
        assert props["evidence_spans"]["minItems"] == 0
        assert props["candidate_claims"]["minItems"] == 1
        for name in ("evidence_spans", "candidate_claims", "inference"):
            assert "maxItems" not in props[name]
        assert set(stripped) == {"$.properties.evidence_spans.maxItems",
                                 "$.properties.candidate_claims.maxItems",
                                 "$.properties.inference.maxItems"}
        assert RATIONALE_TOOL_FLAT == before                    # never mutated

    def test_joint_label_lengths_are_stripped_and_rechecked_downstream(self) -> None:
        schema, stripped = structured_output_schema(joint_label_tool(3))
        assert "minItems" not in schema["properties"]["labels"]
        assert "maxItems" not in schema["properties"]["labels"]
        assert set(stripped) == {"$.properties.labels.minItems", "$.properties.labels.maxItems"}
        one, _ = structured_output_schema(joint_label_tool(1))
        assert one["properties"]["labels"]["minItems"] == 1      # 1 is supported: kept

    def test_a_property_named_like_a_keyword_is_a_name_not_a_keyword(self) -> None:
        tool = {"type": "function", "function": {"name": "t", "parameters": {
            "type": "object", "required": ["pattern"],
            "properties": {"pattern": {"type": "string", "maxLength": 9},
                           "minimum": {"type": "object", "properties": {
                               "n": {"type": "integer", "minimum": 0}}}}}}}
        schema, stripped = structured_output_schema(tool)
        assert set(schema["properties"]) == {"pattern", "minimum"}
        assert schema["additionalProperties"] is False
        assert schema["properties"]["minimum"]["additionalProperties"] is False
        assert set(stripped) == {"$.properties.pattern.maxLength",
                                 "$.properties.minimum.properties.n.minimum"}

    def test_an_open_object_is_refused_never_silently_closed(self) -> None:
        tool = {"type": "function", "function": {"name": "t", "parameters": {
            "type": "object", "properties": {"x": {"type": "string"}},
            "additionalProperties": True}}}
        with pytest.raises(ClientError, match="additionalProperties"):
            structured_output_schema(tool)

    @pytest.mark.parametrize("tool", [None, RATIONALE_TOOL_FLAT, CRITIC_TOOL, UNSURE_TOOL,
                                      LABEL_TOOL, *(joint_label_tool(n) for n in range(1, 6))],
                             ids=["verdict", "rationale_flat", "critic", "unsure", "label",
                                  "joint1", "joint2", "joint3", "joint4", "joint5"])
    def test_every_grid_tool_is_within_the_documented_limits(self, tool) -> None:
        schema, _ = structured_output_schema(tool)

        def walk(node: Any) -> int:
            optional = 0
            if isinstance(node, dict):
                if node.get("type") == "object":
                    assert node.get("additionalProperties") is False
                    props = node.get("properties", {})
                    optional += len(set(props) - set(node.get("required", [])))
                for key, value in node.items():
                    if key == "properties":
                        optional += sum(walk(sub) for sub in value.values())
                    elif isinstance(value, (dict, list)):
                        optional += walk(value)
                    if key == "minItems":
                        assert value in (0, 1)
                    assert key not in ("maxItems", "minLength", "maxLength", "minimum",
                                       "maximum", "pattern", "multipleOf")
            elif isinstance(node, list):
                optional += sum(walk(sub) for sub in node)
            return optional

        assert walk(schema) <= 24          # the API's limit on optional parameters


# =====================================================================================
# 3. the reply, normalised: what src.parse and RefChecker read
# =====================================================================================
class TestTheNormalisedReply:
    def test_the_json_reply_becomes_a_tool_use_block_parse_reads(self, tmp_path) -> None:
        cli = _client(tmp_path, [_reply('\n{"verdict": "contradicted"}\n')])
        result = cli.call(**BASE, **_arm())
        content = result.body["content"]
        assert [b["type"] for b in content] == ["thinking", "text", "tool_use"]
        block = content[-1]
        assert block == {"type": "tool_use", "id": SYNTHETIC_TOOL_USE_ID,
                         "name": "submit_verdict", "input": {"verdict": "contradicted"},
                         "synthetic": SYNTHETIC_TOOL_USE_ID}
        parsed = parse_response(result.body, allow_content_regex=False)
        assert parsed.verdict == "contradicted" and parsed.status == "tool_call"
        assert count_thinking_blocks(result.body) == 1
        assert result.body["stop_reason"] == "end_turn"          # what the API said, kept

    def test_the_flat_rationale_tool_reads_through_tool_input_of(self, tmp_path) -> None:
        tool = rationale_tool_for(get_model(SONNET55))
        assert tool is RATIONALE_TOOL_FLAT                        # an HTTP route: flat
        record = {"evidence_spans": ["a"], "candidate_claims": ["b"], "inference": ["c"],
                  "searched_for": "", "why_this_verdict": "w", "closest_other_verdict":
                  "supported", "why_not_that_verdict": "n", "confidence": "high",
                  "verdict": "not_mentioned"}
        cli = _client(tmp_path, [_reply(json.dumps(record))])
        result = cli.call(**{**BASE, "prompt_condition": "ARN"}, tool=tool,
                          **_arm(name="effort_xhigh"))
        name = get_model(SONNET55).response_tool_name(tool)
        payload, n_blocks = tool_input_of(result.body, name, unwrap_key=unwrap_key_for(tool))
        assert payload == record and list(payload) == list(record) and n_blocks == 1
        parsed = parse_response(result.body, allow_content_regex=False,
                                schema=schema_for_tool(name, unwrap_key=unwrap_key_for(tool)))
        assert parsed.verdict == "not_mentioned"
        (sent,) = cli._sdk.messages.stream_calls
        assert "maxItems" not in json.dumps(sent["output_config"]["format"])
        entry = _entry(cli, result.cache_key)
        assert entry["schema_stripped"] and entry["tool_name"] == name

    def test_the_nested_critic_and_the_unsure_tool(self, tmp_path) -> None:
        cli = _client(tmp_path, [_reply('{"result": {"prior_verdict_correct": false, '
                                        '"verdict": "supported"}}'),
                                 _reply('{"verdict": "unsure"}')])
        critic = cli.call(**{**BASE, "prompt_condition": "ACN"}, tool=CRITIC_TOOL,
                          **_arm(name="effort_xhigh"))
        name = CRITIC_TOOL["function"]["name"]
        assert parse_response(critic.body, allow_content_regex=False, schema=schema_for_tool(
            name, unwrap_key=unwrap_key_for(CRITIC_TOOL))).verdict == "supported"
        unsure = cli.call(**{**BASE, "prompt_condition": "UN"}, tool=UNSURE_TOOL, **_arm())
        uname = UNSURE_TOOL["function"]["name"]
        values = tuple(UNSURE_TOOL["function"]["parameters"]["properties"]["verdict"]["enum"])
        assert parse_response(unsure.body, allow_content_regex=False,
                              schema=schema_for_tool(uname, values=values)).verdict == "unsure"

    def test_refchecker_label_tools_read_through_structured_output(self, tmp_path) -> None:
        cli = _client(tmp_path, [_reply('{"verdict": "Entailment"}'),
                                 _reply('{"labels": ["Entailment", "Neutral", "Contradiction"]}'),
                                 _reply('{"labels": ["Entailment"]}')])
        spec = get_model(SONNET55)
        single = cli.call(**{**BASE, "prompt_condition": "RC", "item_id": "x#check:0"},
                          tool=LABEL_TOOL, **_arm())
        assert spec.response_tool_name(LABEL_TOOL) == REFCHECKER_LABEL.tool_name
        assert parse_response(single.body, allow_content_regex=False,
                              schema=REFCHECKER_LABEL).verdict == "Entailment"
        joint = cli.call(**{**BASE, "prompt_condition": "RC", "item_id": "x#check:joint:0@joint"},
                         tool=joint_label_tool(3), **_arm())
        name = spec.response_tool_name(joint_label_tool(3))
        assert _joint_labels(joint.body, 3, tool_name=name) == [
            "Entailment", "Neutral", "Contradiction"]
        # the API does not enforce the length here: a short list still fails the whole batch
        short = cli.call(**{**BASE, "prompt_condition": "RC", "item_id": "x#check:joint:1@joint"},
                         tool=joint_label_tool(2), **_arm())
        assert _joint_labels(short.body, 2, tool_name=name) is None

    def test_a_refusal_never_gets_a_tool_use_block(self, tmp_path) -> None:
        refused = _reply('{"verdict": "suppo', stop="refusal")
        refused["stop_details"] = {"type": "refusal", "category": "bio", "explanation": None}
        cli = _client(tmp_path, [refused])
        result = cli.call(**BASE, **_arm())
        assert not has_tool_call(result.body)
        parsed = parse_response(result.body, allow_content_regex=False)
        assert parsed.verdict is None and parsed.failure_kind == REFUSAL
        again = cli.call(**BASE, **_arm())                       # cached, never re-asked
        assert again.from_cache and len(cli._sdk.messages.sent) == 1

    def test_a_cut_reply_is_a_truncation_and_evict_lets_it_be_asked_again(self, tmp_path) -> None:
        cli = _client(tmp_path, [_reply('{"verd', stop="max_tokens"), _reply()])
        first = cli.call(**BASE, **_arm())
        parsed = parse_response(first.body, allow_content_regex=False)
        assert parsed.failure_kind == TRUNCATED
        assert cli.evict(item_id=BASE["item_id"], prompt_condition="AN",
                         sub_condition="effort_high", prompt_sha256="h" * 64) is True
        second = cli.call(**BASE, **_arm())
        assert not second.from_cache
        assert parse_response(second.body, allow_content_regex=False).verdict == "contradicted"

    def test_a_complete_reply_at_max_tokens_still_stands(self, tmp_path) -> None:
        cli = _client(tmp_path, [_reply(stop="max_tokens")])
        parsed = parse_response(cli.call(**BASE, **_arm()).body, allow_content_regex=False)
        assert parsed.verdict == "contradicted" and parsed.warnings

    def test_prose_on_a_thinking_arm_is_a_failure_never_a_label(self, tmp_path) -> None:
        cli = _client(tmp_path, [_reply("The answer is not_mentioned.")])
        parsed = parse_response(cli.call(**BASE, **_arm()).body, allow_content_regex=False)
        assert parsed.verdict is None and parsed.failure_kind == SCHEMA_FAILURE

    @pytest.mark.parametrize("served", ["claude-sonnet-5", "claude-opus-5-5", "claude-sonnet-5-5x"])
    def test_another_models_answer_is_a_refusal(self, tmp_path, served) -> None:
        cli = _client(tmp_path, [_reply(model=served)])
        result = cli.call(**BASE, **_arm())
        assert result.body["stop_reason"] == "refusal"
        assert result.body["served_by_other_model"] == served
        assert parse_response(result.body, allow_content_regex=False).failure_kind == REFUSAL

    def test_a_fallback_iteration_or_block_is_a_refusal_too(self, tmp_path) -> None:
        via_usage = _reply()
        via_usage["usage"]["iterations"] = [{"type": "message"},
                                            {"type": "fallback_message", "model": "claude-opus-5"}]
        via_block = _reply(extra=({"type": "fallback", "from": {"model": "claude-sonnet-5-5"},
                                   "to": {"model": "claude-sonnet-5"}},))
        cli = _client(tmp_path, [via_usage, via_block])
        first = cli.call(**BASE, **_arm())
        second = cli.call(**{**BASE, "item_id": "other"}, **_arm())
        assert first.body["served_by_other_model"] == "claude-opus-5"
        assert second.body["served_by_other_model"] == "claude-sonnet-5"
        assert {first.body["stop_reason"], second.body["stop_reason"]} == {"refusal"}

    def test_a_dated_snapshot_of_the_requested_model_is_the_same_model(self) -> None:
        assert _same_model("claude-sonnet-5-5", "claude-sonnet-5-5")
        assert _same_model("claude-sonnet-5-5-20261001", "claude-sonnet-5-5")
        assert not _same_model("claude-sonnet-5-5", "claude-sonnet-5")   # a prefix is not enough
        assert not _same_model("claude-sonnet-5", "claude-sonnet-5-5")


# =====================================================================================
# 4. the prompt cache marks
# =====================================================================================
class TestPromptCacheMarks:
    def test_without_a_prefix_only_the_system_block_is_marked(self, tmp_path) -> None:
        cli = _client(tmp_path, [_reply()])
        result = cli.call(**BASE, **_arm())
        (sent,) = cli._sdk.messages.stream_calls
        assert sent["system"] == [{"type": "text", "text": MESSAGES[0]["content"],
                                   "cache_control": {"type": "ephemeral"}}]
        assert json.dumps(sent["messages"]).count("cache_control") == 0
        assert _entry(cli, result.cache_key)["prompt_cache"] == {
            "ttl": "5m", "system": True, "document": False}

    def test_with_a_prefix_the_documents_end_is_marked(self, tmp_path) -> None:
        cli = _client(tmp_path, [_reply()])
        prefix = "SOURCE:\ns\n\n"
        result = cli.call(**BASE, cache_prefix=prefix, **_arm())
        (sent,) = cli._sdk.messages.stream_calls
        (turn,) = sent["messages"]
        assert turn["content"] == [
            {"type": "text", "text": prefix, "cache_control": {"type": "ephemeral"}},
            {"type": "text", "text": "CANDIDATE:\nc\n"}]
        assert "".join(b["text"] for b in turn["content"]) == MESSAGES[1]["content"]
        assert json.dumps(sent).count("cache_control") == 2           # <= 4 breakpoints
        assert "ttl" not in json.dumps(sent)                          # 5 minutes, the default
        entry = _entry(cli, result.cache_key)
        assert entry["prompt_cache"]["document"] is True

    def test_the_marks_are_not_in_the_key(self, tmp_path) -> None:
        cli = _client(tmp_path, [_reply()])
        first = cli.call(**BASE, **_arm())
        again = cli.call(**BASE, cache_prefix="SOURCE:\ns\n\n", **_arm())
        assert again.from_cache and again.cache_key == first.cache_key

    def test_the_forced_tool_route_sends_no_mark_at_all(self, tmp_path) -> None:
        body = json.loads((Path(__file__).parent / "fixtures" /
                           "anthropic_response_direct.json").read_text(encoding="utf-8"))
        cli = _client(tmp_path, [body], key="claude-sonnet-5")
        cli.call(**{**BASE, "sub_condition": "direct"}, cache_prefix="SOURCE:\ns\n\n",
                 thinking={"type": "disabled"})
        (sent,) = cli._sdk.messages.create_calls
        assert "cache_control" not in json.dumps(sent)
        assert sent["system"] == MESSAGES[0]["content"] and sent["messages"] == [MESSAGES[1]]
        assert sent["tool_choice"] == {"type": "tool", "name": "submit_verdict"}


# =====================================================================================
# 5. pictures
# =====================================================================================
@pytest.fixture
def root(tmp_path: Path):
    images = tmp_path / "pictures"
    (images / "images").mkdir(parents=True)
    for name in (H1, H2):
        (images / "images" / f"{name}.jpg").write_bytes(b"\xff\xd8\xff" + name.encode())
    media.set_image_root(images)
    yield images
    media.set_image_root(None)


DOC = (f"Intro.\n\n![Table 1](images/{H1}.jpg)  \nTable 1: caption\n\nMore.\n"
       f"![](images/{H2}.jpg)\nEnd.")


def _doc_messages() -> list[dict[str, str]]:
    return [{"role": "system", "content": "SYSTEM"},
            {"role": "user", "content": f"SOURCE:\n{DOC}\n\nCANDIDATE:\nan answer\n"}]


class TestPictures:
    def test_pictures_go_in_place_and_join_the_key(self, root, tmp_path) -> None:
        cli = _client(tmp_path, [_reply()])
        result = cli.call(**{**BASE, "item_id": "cap:en-tst-1", "messages": _doc_messages()},
                          **_arm())
        plan = media.plan(_doc_messages())
        assert result.item_id == f"cap:en-tst-1#media:{plan.digest[:12]}"
        (sent,) = cli._sdk.messages.stream_calls
        blocks = sent["messages"][0]["content"]
        assert [b["type"] for b in blocks] == ["text", "image", "text", "image", "text"]
        assert blocks[1]["source"] == {"type": "base64", "media_type": "image/jpeg",
                                       "data": plan.parts[1][1].b64}
        assert not any("images/" in b.get("text", "") for b in blocks)
        entry = _entry(cli, result.cache_key)
        assert entry["media"] == {"images": 2, "image_bytes": plan.image_bytes,
                                  "digest": plan.digest}
        assert "data" not in json.dumps({k: v for k, v in entry.items() if k != "response"})

    def test_evict_deletes_exactly_what_call_wrote(self, root, tmp_path) -> None:
        cli = _client(tmp_path, [_reply(), _reply()])
        kwargs = {**BASE, "item_id": "cap:en-tst-1", "messages": _doc_messages()}
        first = cli.call(**kwargs, **_arm())
        assert cli._cache_path(first.cache_key).exists()
        assert cli.evict(item_id="cap:en-tst-1", prompt_condition="AN",
                         sub_condition="effort_high", prompt_sha256="h" * 64) is True
        assert not cli._cache_path(first.cache_key).exists()
        assert not cli.call(**kwargs, **_arm()).from_cache

    def test_the_document_mark_lands_after_the_last_picture_block(self, root, tmp_path) -> None:
        cli = _client(tmp_path, [_reply()])
        cli.call(**{**BASE, "item_id": "cap:en-tst-1", "messages": _doc_messages()},
                 cache_prefix=f"SOURCE:\n{DOC}\n\n", **_arm())
        blocks = cli._sdk.messages.stream_calls[0]["messages"][0]["content"]
        marked = [i for i, b in enumerate(blocks) if "cache_control" in b]
        assert marked == [4] and blocks[4]["text"] == "\nEnd.\n\n"
        assert blocks[5] == {"type": "text", "text": "CANDIDATE:\nan answer\n"}

    def test_a_model_not_registered_for_pictures_is_refused_before_a_call(
            self, root, tmp_path) -> None:
        cli = _client(tmp_path, [_reply()], key="claude-sonnet-5")
        with pytest.raises(media.MediaError, match="reading pictures"):
            cli.call(**{**BASE, "item_id": "cap:en-tst-1", "messages": _doc_messages(),
                        "sub_condition": "direct"}, thinking={"type": "disabled"})
        assert cli._sdk.messages.sent == []


# =====================================================================================
# 6. cache keys, eviction, and what each entry records
# =====================================================================================
class TestKeysAndEntries:
    def _parts(self, key: str = SONNET55) -> list[str]:
        spec = get_model(key)
        return [spec.model_id, spec.provider_tag, "AN", "effort_high", BASE["item_id"], "h" * 64]

    def test_the_structured_channel_says_so_in_its_key(self, tmp_path) -> None:
        cli = _client(tmp_path, [_reply(), _reply('{"verdict": "Neutral"}'), _reply("p")])
        verdict = cli.call(**BASE, **_arm())
        assert verdict.cache_key == _sha(self._parts() + ["tool_choice=json_schema"])
        label = cli.call(**BASE, tool=LABEL_TOOL, **_arm())
        assert label.cache_key == _sha(self._parts() + ["tool_choice=json_schema",
                                                        "tool=submit_label"])
        prose = cli.call(**BASE, send_tools=False, **_arm())
        assert prose.cache_key == _sha(self._parts() + ["send_tools=false"])
        assert STRUCTURED_OUTPUT_TOOL_CHOICE == "json_schema"

    @pytest.mark.parametrize("tool,send_tools", [(None, True), (LABEL_TOOL, True),
                                                 (joint_label_tool(4), True),
                                                 (RATIONALE_TOOL_FLAT, True), (None, False)])
    def test_evict_computes_the_identical_key(self, tmp_path, tool, send_tools) -> None:
        cli = _client(tmp_path, [_reply()])
        result = cli.call(**BASE, tool=tool, send_tools=send_tools, **_arm())
        assert cli._cache_path(result.cache_key).exists()
        evict_kwargs = dict(item_id=BASE["item_id"], prompt_condition="AN",
                            sub_condition="effort_high", prompt_sha256="h" * 64,
                            send_tools=send_tools)
        if tool is not None:
            evict_kwargs["tool"] = tool
        assert cli.evict(**evict_kwargs) is True
        assert not cli._cache_path(result.cache_key).exists()

    def test_an_entry_can_recompute_its_own_key(self, tmp_path) -> None:
        """What `test_real_cached_responses_are_still_addressable` reads off an entry."""
        cli = _client(tmp_path, [_reply(), _reply("prose")])
        for kwargs in ({"tool": LABEL_TOOL}, {"send_tools": False}):
            result = cli.call(**BASE, **kwargs, **_arm())
            entry = _entry(cli, result.cache_key)
            assert cli.cache_key(
                item_id=entry["item_id"], prompt_condition=entry["prompt_condition"],
                sub_condition=entry["sub_condition"], prompt_sha256=entry["prompt_sha256"],
                system_prefix=entry.get("system_prefix") or "",
                tool_choice=entry.get("tool_choice") or "forced",
                send_tools=entry.get("send_tools", True),
                tool_name=entry["tool_name"] or "submit_verdict",
            ) == entry["cache_key"] == result.cache_key
            cli.evict(item_id=BASE["item_id"], prompt_condition="AN",
                      sub_condition="effort_high", prompt_sha256="h" * 64, **kwargs)

    def test_every_entry_records_the_sent_schemas_shape(self, tmp_path) -> None:
        cli = _client(tmp_path, [_reply(), _reply('{"verdict": "Neutral"}'), _reply("p")])
        verdict = _entry(cli, cli.call(**BASE, **_arm()).cache_key)
        sent_schema, _ = structured_output_schema(None)
        assert verdict["tool_schema_sha"] == hashlib.sha256(json.dumps(
            sent_schema, sort_keys=True, separators=(",", ":")).encode()).hexdigest()[:12]
        assert verdict["answer_channel"] == "structured_output"
        assert verdict["output_config"] == {"effort": "high"}     # the arm's, no format
        assert verdict["tool_choice"] == "json_schema" and verdict["send_tools"] is True
        label = _entry(cli, cli.call(**BASE, tool=LABEL_TOOL, **_arm()).cache_key)
        assert label["tool_schema_sha"] and label["tool_schema_sha"] != verdict["tool_schema_sha"]
        prose = _entry(cli, cli.call(**BASE, send_tools=False, **_arm()).cache_key)
        assert prose["tool_schema_sha"] is None and "schema_stripped" not in prose
        for entry in (verdict, label, prose):
            assert entry["seed"] is None and entry["temperature"] is None
            assert "sk-ant" not in json.dumps(entry) and "x-api-key" not in json.dumps(entry)

    def test_a_reshaped_schema_under_the_same_name_is_asked_again(self, tmp_path) -> None:
        cli = _client(tmp_path, [_reply('{"labels": ["Neutral", "Neutral"]}'),
                                 _reply('{"labels": ["Neutral", "Neutral", "Neutral"]}')])
        cli.call(**BASE, tool=joint_label_tool(2), **_arm())
        again = cli.call(**BASE, tool=joint_label_tool(3), **_arm())      # same name, new shape
        assert not again.from_cache

    def test_a_changed_effort_is_asked_again(self, tmp_path) -> None:
        cli = _client(tmp_path, [_reply(), _reply()])
        cli.call(**BASE, **_arm())
        arm = _arm()
        arm["output_config"] = {"effort": "xhigh"}
        assert not cli.call(**BASE, **arm).from_cache


class TestTheForcedToolRouteIsUnchanged:
    """`claude-sonnet-5` (answer_channel forced_tool) keeps its request and its keys."""

    def _parts(self) -> list[str]:
        return ["claude-sonnet-5", "anthropic", "A", "direct", "i", "h"]

    def test_its_keys_are_the_historical_ones(self, tmp_path) -> None:
        cli = _client(tmp_path, [], key="claude-sonnet-5")
        assert cli.cache_key(item_id="i", prompt_condition="A", sub_condition="direct",
                             prompt_sha256="h") == _sha(self._parts())
        assert cli._key_parts(None, "forced", True) == {"tool_name": "submit_verdict",
                                                        "tool_choice": "forced"}
        assert cli._key_parts(LABEL_TOOL, "forced", True) == {"tool_name": "submit_label",
                                                              "tool_choice": "forced"}

    def test_a_custom_tool_is_forced_by_name(self, tmp_path) -> None:
        body = {"id": "m", "type": "message", "role": "assistant", "model": "claude-sonnet-5",
                "content": [{"type": "tool_use", "id": "toolu_1", "name": "submit_label",
                             "input": {"verdict": "Neutral"}}],
                "stop_reason": "tool_use", "usage": {"input_tokens": 10, "output_tokens": 2}}
        cli = _client(tmp_path, [body], key="claude-sonnet-5")
        result = cli.call(item_id="i", messages=MESSAGES, prompt_condition="RC",
                          sub_condition="direct", prompt_sha256="h", tool=LABEL_TOOL,
                          thinking={"type": "disabled"})
        (sent,) = cli._sdk.messages.create_calls
        assert sent["tools"] == [{"name": "submit_label",
                                  "description": LABEL_TOOL["function"]["description"],
                                  "input_schema": LABEL_TOOL["function"]["parameters"]}]
        assert sent["tool_choice"] == {"type": "tool", "name": "submit_label"}
        assert "output_config" not in sent
        assert result.cache_key == _sha(["claude-sonnet-5", "anthropic", "RC", "direct", "i",
                                         "h", "tool=submit_label"])
        entry = _entry(cli, result.cache_key)
        assert entry["tool_schema_sha"] == tool_schema_sha(LABEL_TOOL)
        assert entry["tool_choice"] == "forced" and entry["answer_channel"] == "forced_tool"
        assert entry["prompt_cache"] is None and "schema_stripped" not in entry
        assert result.body == {**body}                       # served as received
        assert cli.evict(item_id="i", prompt_condition="RC", sub_condition="direct",
                         prompt_sha256="h", tool=LABEL_TOOL) is True


# =====================================================================================
# 7. the shared guards: spend cap, ledger, rate gate, the account's limit
# =====================================================================================
class TestSpendCapAndLedger:
    def test_a_spent_cap_stops_before_any_call(self, tmp_path) -> None:
        guard = AL.SpendGuard(1.00, already_spent_usd=1.00)
        cli = _client(tmp_path, [_reply()], spend_guard=guard)
        with pytest.raises(AL.SpendCapReached) as caught:
            cli.call(**BASE, **_arm())
        assert isinstance(caught.value, DailyQuotaExhausted)
        assert cli._sdk.messages.sent == []

    def test_the_cap_stops_the_next_call_once_spent(self, tmp_path) -> None:
        guard = AL.SpendGuard(0.01)
        expensive = {"input_tokens": 10_000, "output_tokens": 1_000}    # $0.03 on Sonnet 5.5
        cli = _client(tmp_path, [_reply(usage=expensive), _reply()], spend_guard=guard)
        cli.call(**BASE, **_arm())
        assert guard.spent_usd == pytest.approx((10_000 * 2.0 + 1_000 * 10.0) / 1e6)
        with pytest.raises(AL.SpendCapReached):
            cli.call(**{**BASE, "item_id": "next"}, **_arm())
        assert len(cli._sdk.messages.sent) == 1

    def test_a_cached_replay_is_served_even_with_the_cap_spent(self, tmp_path) -> None:
        guard = AL.SpendGuard(0.01)
        cli = _client(tmp_path, [_reply(usage={"input_tokens": 10_000, "output_tokens": 1_000})],
                      spend_guard=guard)
        cli.call(**BASE, **_arm())
        assert cli.call(**BASE, **_arm()).from_cache

    def test_the_ledger_keeps_fresh_and_cached_apart(self, tmp_path) -> None:
        usage = {"input_tokens": 1000, "output_tokens": 200, "cache_creation_input_tokens": 300,
                 "cache_read_input_tokens": 5000}
        cli = _client(tmp_path, [_reply(usage=usage)], spend_guard=AL.SpendGuard(5.0))
        first = cli.call(**BASE, **_arm())
        cli.call(**BASE, **_arm())                                        # cached replay
        expected = AL.anthropic_call_cost(get_model(SONNET55), usage)
        entry = _entry(cli, first.cache_key)
        assert entry["usage_cost"] == expected.to_dict()
        assert entry["cost_usd"] == pytest.approx(expected.usd)
        report = cli.api_usage_report()
        assert report["route"] == "anthropic" and report["answer_channel"] == "structured_output"
        assert report["fresh"]["calls"] == 1 and report["total_including_cached"]["calls"] == 2
        assert report["fresh"]["cost_usd"] == pytest.approx(expected.usd)
        assert report["total_including_cached"]["cost_usd"] == pytest.approx(2 * expected.usd)
        assert report["fresh"]["cache_read_tokens"] == 5000
        assert report["spend_cap"]["spent_total_usd"] == pytest.approx(expected.usd)

    def test_worker_ledgers_merge_into_the_runs_client(self, tmp_path) -> None:
        guard, gate = AL.SpendGuard(None), AL.RateGate("test-merge")
        main = _client(tmp_path, [], spend_guard=guard, rate_gate=gate)
        workers = [_client(tmp_path / str(i), [_reply()], spend_guard=guard, rate_gate=gate)
                   for i in range(2)]
        for i, worker in enumerate(workers):
            worker.call(**{**BASE, "item_id": f"item{i}"}, **_arm())
        main.merge_api_usage_from([main, *workers])
        assert main.api_usage_report()["fresh"]["calls"] == 2
        assert not hasattr(main, "usage_report") and not hasattr(main, "merge_usage_from")


class TestRateGateAndLimits:
    def test_a_429_closes_the_shared_gate_for_the_wait_it_names(self, tmp_path, no_sleep) -> None:
        gate = AL.RateGate("test-shared")
        first = _client(tmp_path / "a", [
            _status_error(anthropic.RateLimitError, 429, headers={"retry-after": "7"}),
            _reply()], rate_gate=gate)
        other = _client(tmp_path / "b", [_reply()], rate_gate=gate)
        result = first.call(**BASE, **_arm())
        assert not result.from_cache and result.attempts == 1
        assert gate.closures == 1 and first.stats.http_429 == 1
        assert no_sleep and no_sleep[0] == pytest.approx(7.0, abs=0.25)
        # The sleep was faked, so the gate is still closed: another worker waits there too.
        other.call(**{**BASE, "item_id": "b"}, **_arm())
        assert len(no_sleep) == 2 and no_sleep[1] == pytest.approx(7.0, abs=0.25)

    def test_the_reset_headers_set_the_wait_when_retry_after_is_absent(self) -> None:
        now = datetime(2026, 10, 15, 12, 0, 0, tzinfo=timezone.utc)

        def at(seconds: float) -> str:
            return (now + timedelta(seconds=seconds)).isoformat().replace("+00:00", "Z")

        headers = httpx.Headers({
            "anthropic-ratelimit-requests-remaining": "40",
            "anthropic-ratelimit-requests-reset": at(3),
            "anthropic-ratelimit-input-tokens-remaining": "0",
            "anthropic-ratelimit-input-tokens-reset": at(25),
        })
        assert _rate_limit_wait(headers, now=now) == pytest.approx(25.0)
        assert _rate_limit_wait(httpx.Headers({"retry-after": "4"}), now=now) == 4.0
        assert _rate_limit_wait(httpx.Headers({"retry-after": "9999"}), now=now) == 120.0
        assert _rate_limit_wait(httpx.Headers({}), now=now) is None
        for junk in ("nan", "inf", "soon"):            # never a non-finite or unreadable wait
            assert _rate_limit_wait(httpx.Headers({"retry-after": junk}), now=now) is None

    def test_a_429_with_no_wait_named_uses_the_default(self, tmp_path, no_sleep) -> None:
        gate = AL.RateGate("test-default")
        cli = _client(tmp_path, [_status_error(anthropic.RateLimitError, 429), _reply()],
                      rate_gate=gate)
        cli.call(**BASE, **_arm())
        assert no_sleep[0] == pytest.approx(15.0, abs=0.25)

    def test_the_organisations_spend_cap_is_a_clean_stop(self, tmp_path, no_sleep) -> None:
        body = {"type": "error", "error": {
            "type": "rate_limit_error",
            "message": "You have reached your API usage limits: your organization has crossed "
                       "its monthly API usage threshold.",
            "details": {"error_code": "enforced_spend_limit_reached"}}}
        gate = AL.RateGate("test-spend")
        cli = _client(tmp_path, [_status_error(anthropic.RateLimitError, 429, body=body),
                                 _reply()], rate_gate=gate)
        with pytest.raises(AnthropicSpendLimitReached) as caught:
            cli.call(**BASE, **_arm())
        assert isinstance(caught.value, DailyQuotaExhausted)
        assert len(cli._sdk.messages.sent) == 1 and gate.closures == 0 and no_sleep == []
        assert not list((tmp_path / "c").rglob("*.json"))

    def test_a_console_spend_limit_400_is_a_clean_stop_too(self, tmp_path) -> None:
        body = {"type": "error", "error": {
            "type": "invalid_request_error",
            "message": "You have reached your specified API usage limits. You will regain "
                       "access on 2026-11-01 at 00:00 UTC."}}
        cli = _client(tmp_path, [_status_error(anthropic.BadRequestError, 400, body=body)])
        with pytest.raises(AnthropicSpendLimitReached):
            cli.call(**BASE, **_arm())

    def test_a_low_credit_balance_400_is_a_clean_stop_too(self, tmp_path) -> None:
        body = {"type": "error", "error": {
            "type": "invalid_request_error",
            "message": "Your credit balance is too low to access the Anthropic API. Please go to "
                       "Plans & Billing to upgrade or purchase credits."}}
        cli = _client(tmp_path, [_status_error(anthropic.BadRequestError, 400, body=body)])
        with pytest.raises(AnthropicSpendLimitReached, match="credit is used up"):
            cli.call(**BASE, **_arm())
        assert len(cli._sdk.messages.sent) == 1
        assert not list((tmp_path / "c").rglob("*.json"))

    def test_an_ordinary_400_is_a_per_item_failure(self, tmp_path) -> None:
        body = {"type": "error", "error": {"type": "invalid_request_error",
                                           "message": "Schema is too complex for compilation."}}
        cli = _client(tmp_path, [_status_error(anthropic.BadRequestError, 400, body=body)])
        with pytest.raises(ClientError, match="too complex") as caught:
            cli.call(**BASE, **_arm())
        assert not isinstance(caught.value, (DailyQuotaExhausted, FatalAPIError))

    def test_a_402_is_fatal(self, tmp_path) -> None:
        cli = _client(tmp_path, [_status_error(anthropic.APIStatusError, 402)])
        with pytest.raises(FatalAPIError, match="402"):
            cli.call(**BASE, **_arm())

    def test_an_overloaded_error_mid_stream_is_retried(self, tmp_path, monkeypatch) -> None:
        monkeypatch.setattr("src.client.time.sleep", lambda s: None)
        overloaded = _status_error(anthropic.APIStatusError, 200, body={
            "type": "error", "error": {"type": "overloaded_error", "message": "Overloaded"}})
        cli = _client(tmp_path, [overloaded, httpx.RemoteProtocolError("peer closed"),
                                 _reply()])
        result = cli.call(**BASE, **_arm())
        assert result.attempts == 3 and cli.stats.http_5xx == 1 and cli.stats.retries == 2


# =====================================================================================
# 8. the wall clock on a streamed answer
# =====================================================================================
class TestTheWallClock:
    def test_a_stream_still_talking_at_the_limit_is_skipped(self, tmp_path) -> None:
        def slow() -> None:
            time.sleep(0.15)

        stream = FakeStream(FakeMessage(_reply()), [slow] * 12)
        cli = _client(tmp_path, [stream])
        cli.item_time_limit_s = 0.3
        started = time.monotonic()
        with pytest.raises(ItemTimeLimitExceeded, match="still streaming"):
            cli.call(**BASE, **_arm())
        assert time.monotonic() - started < 1.5
        assert not list((tmp_path / "c").rglob("*.json"))          # nothing cached

    def test_a_stream_that_only_pings_is_cut_by_the_watchdog(self, tmp_path) -> None:
        snapshot = FakeMessage({"usage": {"input_tokens": 20_000, "output_tokens": 500}})
        stream = FakeStream(None, [], block=True, snapshot=snapshot)
        guard = AL.SpendGuard(None)
        cli = _client(tmp_path, [stream], spend_guard=guard)
        cli.item_time_limit_s = 0.3
        started = time.monotonic()
        with pytest.raises(ItemTimeLimitExceeded):
            cli.call(**BASE, **_arm())
        assert 0.25 <= time.monotonic() - started < 3.0
        assert stream.closed.is_set()
        # the cut call's billed tokens still count against the cap
        assert guard.spent_usd == pytest.approx((20_000 * 2.0 + 500 * 10.0) / 1e6)
        assert cli.api_usage_report()["fresh"]["calls"] == 1

    def test_a_stream_that_finishes_in_time_is_read_whole(self, tmp_path) -> None:
        cli = _client(tmp_path, [FakeStream(FakeMessage(_reply()), [{"type": "x"}] * 3)])
        cli.item_time_limit_s = 5.0
        result = cli.call(**BASE, **_arm())
        assert parse_response(result.body, allow_content_regex=False).verdict == "contradicted"
        assert cli._sdk.timeouts == [5.0]           # the limit caps the request timeout too


# =====================================================================================
# 9. token counting
# =====================================================================================
def test_count_tokens_is_shaped_like_the_real_request(tmp_path) -> None:
    cli = _client(tmp_path, [])
    assert cli.count_input_tokens(messages=MESSAGES) == 1234
    (sent,) = cli._sdk.messages.count_calls
    assert "tools" not in sent and "tool_choice" not in sent
    assert sent["output_config"]["format"]["schema"] == structured_output_schema(None)[0]
    forced = _client(tmp_path / "f", [], key="claude-sonnet-5")
    forced.count_input_tokens(messages=MESSAGES)
    (sent,) = forced._sdk.messages.count_calls
    assert sent["tools"][0]["name"] == "submit_verdict" and "output_config" not in sent


# =====================================================================================
# 10. the real SDK over a mock transport — SSE parsing, a real 429, a real error event
# =====================================================================================
def _sse(events: list[tuple[str, dict[str, Any]]]) -> bytes:
    return b"".join(f"event: {name}\ndata: {json.dumps(data)}\n\n".encode("utf-8")
                    for name, data in events)


_START = ("message_start", {"type": "message_start", "message": {
    "id": "msg_real", "type": "message", "role": "assistant", "model": "claude-sonnet-5-5",
    "content": [], "stop_reason": None, "stop_sequence": None,
    "usage": {"input_tokens": 1000, "output_tokens": 1, "cache_creation_input_tokens": 300,
              "cache_read_input_tokens": 5000}}})


def _structured_events(json_text: str) -> list[tuple[str, dict[str, Any]]]:
    half = len(json_text) // 2
    return [
        _START,
        ("content_block_start", {"type": "content_block_start", "index": 0,
                                 "content_block": {"type": "thinking", "thinking": "",
                                                   "signature": ""}}),
        ("ping", {"type": "ping"}),
        ("content_block_delta", {"type": "content_block_delta", "index": 0,
                                 "delta": {"type": "thinking_delta", "thinking": "a summary"}}),
        ("content_block_delta", {"type": "content_block_delta", "index": 0,
                                 "delta": {"type": "signature_delta", "signature": "sig"}}),
        ("content_block_stop", {"type": "content_block_stop", "index": 0}),
        ("content_block_start", {"type": "content_block_start", "index": 1,
                                 "content_block": {"type": "text", "text": ""}}),
        ("content_block_delta", {"type": "content_block_delta", "index": 1,
                                 "delta": {"type": "text_delta", "text": json_text[:half]}}),
        ("content_block_delta", {"type": "content_block_delta", "index": 1,
                                 "delta": {"type": "text_delta", "text": json_text[half:]}}),
        ("content_block_stop", {"type": "content_block_stop", "index": 1}),
        ("message_delta", {"type": "message_delta",
                           "delta": {"stop_reason": "end_turn", "stop_sequence": None},
                           "usage": {"output_tokens": 200}}),
        ("message_stop", {"type": "message_stop"}),
    ]


def _sse_response(events: list[tuple[str, dict[str, Any]]]) -> httpx.Response:
    return httpx.Response(200, headers={"content-type": "text/event-stream"},
                          content=_sse(events))


def _client_over(tmp_path: Path, handler: Any, **kwargs: Any) -> AnthropicClient:
    kwargs.setdefault("rate_gate", AL.RateGate("test-real-sdk"))
    cli = AnthropicClient(cache_dir=tmp_path / "c", spec=get_model(SONNET55),
                          api_key="sk-ant-test-not-real", min_interval_s=0.0, **kwargs)
    cli._sdk = anthropic.Anthropic(
        api_key="sk-ant-test-not-real", max_retries=0, base_url="https://api.anthropic.test",
        http_client=httpx.Client(transport=httpx.MockTransport(handler)))
    return cli


class TestTheRealSDK:
    def test_a_structured_reply_streams_end_to_end(self, tmp_path) -> None:
        seen: list[httpx.Request] = []

        def handler(request: httpx.Request) -> httpx.Response:
            seen.append(request)
            return _sse_response(_structured_events('{"verdict": "supported"}'))

        cli = _client_over(tmp_path, handler, spend_guard=AL.SpendGuard(5.0))
        result = cli.call(**BASE, cache_prefix="SOURCE:\ns\n\n", **_arm())
        (request,) = seen
        sent = json.loads(request.content)
        assert "tools" not in sent and "tool_choice" not in sent and sent["stream"] is True
        assert sent["output_config"] == {"effort": "high", "format": {
            "type": "json_schema", "schema": VERDICT_TOOL["function"]["parameters"]}}
        assert sent["system"][0]["cache_control"] == {"type": "ephemeral"}
        assert sent["messages"][0]["content"][0]["cache_control"] == {"type": "ephemeral"}
        assert "fallbacks" not in sent and "temperature" not in sent
        assert request.headers["x-api-key"] == "sk-ant-test-not-real"
        assert "anthropic-beta" not in request.headers
        parsed = parse_response(result.body, allow_content_regex=False)
        assert parsed.verdict == "supported" and count_thinking_blocks(result.body) == 1
        entry = _entry(cli, result.cache_key)
        assert "sk-ant" not in json.dumps(entry)
        assert entry["usage_cost"]["input_tokens"] == 1000
        assert entry["usage_cost"]["output_tokens"] == 200
        assert entry["usage_cost"]["cache_read_tokens"] == 5000
        assert cli.spend_guard.spent_usd == pytest.approx(entry["cost_usd"])

    def test_a_real_429_names_its_wait_and_the_next_request_succeeds(
            self, tmp_path, no_sleep) -> None:
        replies = iter([
            httpx.Response(429, headers={"retry-after": "2"}, json={
                "type": "error", "error": {"type": "rate_limit_error",
                                          "message": "Number of request tokens has exceeded "
                                                     "your per-minute rate limit"}}),
            _sse_response(_structured_events('{"verdict": "contradicted"}'))])
        gate = AL.RateGate("test-real-429")
        cli = _client_over(tmp_path, lambda request: next(replies), rate_gate=gate)
        result = cli.call(**BASE, **_arm())
        assert parse_response(result.body, allow_content_regex=False).verdict == "contradicted"
        assert gate.closures == 1 and no_sleep[0] == pytest.approx(2.0, abs=0.25)

    def test_the_real_spend_cap_429_is_a_clean_stop(self, tmp_path, no_sleep) -> None:
        def handler(request: httpx.Request) -> httpx.Response:
            return httpx.Response(429, json={"type": "error", "error": {
                "type": "rate_limit_error",
                "message": "You have reached your API usage limits: your organization has "
                           "crossed its monthly API usage threshold.",
                "details": {"error_code": "enforced_spend_limit_reached"}}})

        cli = _client_over(tmp_path, handler)
        with pytest.raises(AnthropicSpendLimitReached, match="monthly"):
            cli.call(**BASE, **_arm())
        assert no_sleep == []

    def test_an_sse_error_event_mid_stream_is_retried(self, tmp_path, monkeypatch) -> None:
        monkeypatch.setattr("src.client.time.sleep", lambda s: None)
        replies = iter([
            _sse_response([_START, ("error", {"type": "error", "error": {
                "type": "overloaded_error", "message": "Overloaded"}})]),
            _sse_response(_structured_events('{"verdict": "not_mentioned"}'))])
        cli = _client_over(tmp_path, lambda request: next(replies))
        result = cli.call(**BASE, **_arm())
        assert result.attempts == 2 and cli.stats.http_5xx == 1
        assert parse_response(result.body, allow_content_regex=False).verdict == "not_mentioned"

    def test_a_stream_that_only_pings_is_cut_at_the_limit(self, tmp_path) -> None:
        class PingsForever(httpx.SyncByteStream):
            """Pings until the connection is closed — and the SDK swallows every ping."""

            def __init__(self) -> None:
                self.closed = threading.Event()

            def __iter__(self):
                yield _sse([_START])
                while not self.closed.wait(0.02):
                    yield _sse([("ping", {"type": "ping"})])
                raise httpx.ReadError("the connection was closed")

            def close(self) -> None:
                self.closed.set()

        body = PingsForever()
        cli = _client_over(tmp_path, lambda request: httpx.Response(
            200, headers={"content-type": "text/event-stream"}, stream=body))
        cli.item_time_limit_s = 0.4
        started = time.monotonic()
        with pytest.raises(ItemTimeLimitExceeded):
            cli.call(**BASE, **_arm())
        assert 0.35 <= time.monotonic() - started < 5.0
        assert body.closed.is_set()
        # message_start's usage is billed and counted: 1000 in, 1 out, 5000 read, 300 written
        expected = AL.anthropic_call_cost(get_model(SONNET55), {
            "input_tokens": 1000, "output_tokens": 1, "cache_read_input_tokens": 5000,
            "cache_creation_input_tokens": 300})
        report = cli.api_usage_report()
        assert report["fresh"]["calls"] == 1
        assert report["fresh"]["cost_usd"] == pytest.approx(expected.usd)
        assert not list((tmp_path / "c").rglob("*.json"))
