"""The OpenAI Responses route (`src/client_openai.py`) — request body, normalization, costs, guards.

No test here makes a network call: ``requests.post`` is replaced with a fake that records every
request and answers with canned Responses bodies or error responses. Every client is built with
``min_interval_s=0.0``, its own rate gate and an ``env_file`` that does not exist, so nothing reads
the real ``.env`` and nothing sleeps.
"""

from __future__ import annotations

import base64
import hashlib
import json
import time
from dataclasses import replace
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import pytest
import requests

import src.client as client_mod
import src.client_openai as co
from src import api_limits as AL
from src import media
from src.client import ClientError, FatalAPIError, ItemTimeLimitExceeded, VERDICT_TOOL
from src.client_openai import (
    DOCUMENT_CACHE_BREAKPOINT, OPENAI_ENV_VAR, OPENAI_ORG_ENV_VAR, OPENAI_PROJECT_ENV_VAR,
    PROMPT_CACHE_OPTIONS, RESPONSES_ENDPOINT, OpenAIClient, load_openai_api_key,
    normalize_response, prompt_cache_key, responses_tool,
)
from src.critic import CRITIC_RESULT_KEY, CRITIC_TOOL, CRITIC_TOOL_NAME
from src.models import get_model
from src.parse import (
    REFCHECKER_LABEL, REFUSAL, TRUNCATED, content_text, extract_provider, extract_usage,
    finish_reason_of, has_tool_call, is_refusal, parse_response, reasoning_text, schema_for_tool,
    tool_input_of, was_truncated,
)
from src.quota import QuotaError, redact
from src.rationale import ALL_RESULT_FIELDS, RATIONALE_TOOL_FLAT, RATIONALE_TOOL_NAME, rationale_tool_for
from src.refchecker import LABEL_TOOL, _joint_labels, joint_label_tool

#: The registry entry: structured output (`text.format`, strict; no tool sent).
SPEC = get_model("gpt-6-luna")
#: The forced function call, still implemented for a spec that names it. Most tests below exercise the
#: client's mechanics (key, retries, cache, costs, errors) on this channel; `TestStructuredOutputChannel`
#: covers the registry's own.
FORCED = replace(SPEC, answer_channel="forced_tool")
KEY = "sk-test-0123456789abcdef-secret"
MESSAGES = [{"role": "system", "content": "You are a strict verification assistant."},
            {"role": "user", "content": "SOURCE:\nthe source text\n\nCANDIDATE:\na statement\n"}]
CALL = dict(item_id="climatecheck:test:claim0001:abs0000001", messages=MESSAGES,
            prompt_condition="AN", sub_condition="effort_high", prompt_sha256="a" * 64,
            max_tokens=32_768, reasoning={"effort": "high"})
SERVED = "gpt-6-luna-2026-05-18"
USAGE = {"input_tokens": 1_200, "input_tokens_details": {"cached_tokens": 0, "cache_write_tokens": 0},
         "output_tokens": 300, "output_tokens_details": {"reasoning_tokens": 280},
         "total_tokens": 1_500}


# ── fakes ─────────────────────────────────────────────────────────────────────────────────
def raw_body(*, verdict: str | None = "supported", tool: str = "submit_verdict",
             arguments: Any = None, text: str | None = None, refusal: str | None = None,
             status: str = "completed", reason: str | None = None, usage: Any = USAGE,
             model: str = SERVED, summary: str | None = None, call_status: str = "completed",
             error: Any = None) -> dict[str, Any]:
    """A Responses API body: a reasoning item, then a message and/or a function call."""
    output: list[dict[str, Any]] = [{"type": "reasoning", "id": "rs_1", "summary": (
        [{"type": "summary_text", "text": summary}] if summary else [])}]
    content: list[dict[str, Any]] = []
    if text is not None:
        content.append({"type": "output_text", "text": text, "annotations": []})
    if refusal is not None:
        content.append({"type": "refusal", "refusal": refusal})
    if content:
        output.append({"type": "message", "id": "msg_1", "status": "completed", "role": "assistant",
                       "content": content})
    if verdict is not None or arguments is not None:
        args = arguments if arguments is not None else json.dumps({"verdict": verdict})
        output.append({"type": "function_call", "id": "fc_1", "call_id": "call_1", "name": tool,
                       "arguments": args, "status": call_status})
    return {"id": "resp_1", "object": "response", "created_at": 1, "status": status,
            "error": error, "incomplete_details": {"reason": reason} if reason else None,
            "model": model, "output": output, "usage": usage, "store": False}


class FakeResponse:
    def __init__(self, status: int = 200, payload: Any = None, *, headers: dict | None = None,
                 text: str | None = None, chunks: list[bytes] | None = None) -> None:
        self.status_code = status
        self._payload = payload
        self.headers = dict(headers or {})
        self.text = text if text is not None else (json.dumps(payload) if payload is not None else "")
        self._chunks = chunks
        self.closed = False

    @property
    def ok(self) -> bool:
        return 200 <= self.status_code < 300

    def json(self) -> Any:
        if self._payload is None:
            raise ValueError("not JSON")
        return self._payload

    def iter_content(self, chunk_size: Any = None):
        yield from (self._chunks if self._chunks is not None else [self.text.encode("utf-8")])

    def close(self) -> None:
        self.closed = True


def error_response(status: int, code: str = "", message: str = "", etype: str = "",
                   headers: dict | None = None) -> FakeResponse:
    return FakeResponse(status, {"error": {"message": message, "type": etype, "param": None,
                                           "code": code or None}}, headers=headers)


class RecordingGate(AL.RateGate):
    """A gate that records every closure and never sleeps."""

    def __init__(self) -> None:
        super().__init__("test-openai")
        self.closed_for: list[float] = []

    def close_for(self, seconds: float, *, reason: str = "") -> None:
        self.closed_for.append(seconds)

    def wait(self) -> float:
        return 0.0


@pytest.fixture(autouse=True)
def _no_sleep(monkeypatch):
    monkeypatch.setattr(time, "sleep", lambda s: None)


@pytest.fixture(autouse=True)
def _cache_marks_on(monkeypatch):
    """The marks are on unless OPENAI_PROMPT_CACHE=off, read from the environment and then from the repository's
    .env. A .env may carry that line (the way out if OpenAI rejects the marks), which must not turn
    these tests red, so the environment (which wins over .env) pins them on. A test of the switch sets it itself."""
    monkeypatch.setenv("OPENAI_PROMPT_CACHE", "on")


@pytest.fixture
def post(monkeypatch):
    """Replace ``requests.post``. ``post.queue`` is answered in order (then a plain verdict);
    ``post.seen`` records every request: url, headers, json, timeout, stream."""
    state = SimpleNamespace(queue=[], seen=[])

    def fake_post(url, headers=None, json=None, timeout=None, stream=None):  # noqa: A002
        state.seen.append({"url": url, "headers": headers, "json": json, "timeout": timeout,
                           "stream": stream})
        nxt = state.queue.pop(0) if state.queue else FakeResponse(200, raw_body())
        if isinstance(nxt, BaseException):
            raise nxt
        return nxt

    monkeypatch.setattr(requests, "post", fake_post)
    return state


def make(tmp_path: Path, **kw: Any) -> OpenAIClient:
    """A client on the forced channel unless ``spec=`` says otherwise (``spec=SPEC``: the registry's)."""
    kw.setdefault("spec", FORCED)
    kw.setdefault("api_key", KEY)
    kw.setdefault("rate_gate", RecordingGate())
    return OpenAIClient(cache_dir=tmp_path / "cache", min_interval_s=0.0,
                        env_file=tmp_path / "absent.env", **kw)


def cache_files(tmp_path: Path) -> list[Path]:
    return sorted((tmp_path / "cache").rglob("*.json"))


# ── the key ───────────────────────────────────────────────────────────────────────────────
class TestKey:
    def test_the_environment_wins_over_the_env_file(self, tmp_path, monkeypatch):
        env = tmp_path / ".env"
        env.write_text(f"{OPENAI_ENV_VAR}=sk-from-file\n", encoding="utf-8")
        monkeypatch.setenv(OPENAI_ENV_VAR, "sk-from-env")
        assert load_openai_api_key(env_file=env) == "sk-from-env"

    def test_the_env_file_is_the_fallback_and_an_empty_variable_is_missing(self, tmp_path,
                                                                            monkeypatch):
        env = tmp_path / ".env"
        env.write_text(f"{OPENAI_ENV_VAR}=sk-from-file\n", encoding="utf-8")
        monkeypatch.setenv(OPENAI_ENV_VAR, "   ")
        assert load_openai_api_key(env_file=env) == "sk-from-file"

    @pytest.mark.parametrize("value", ["", "sk-REPLACE_ME", "sk-proj-REPLACE_ME"])
    def test_missing_empty_or_placeholder_is_refused_naming_the_fix(self, tmp_path, monkeypatch,
                                                                    value):
        monkeypatch.delenv(OPENAI_ENV_VAR, raising=False)
        env = tmp_path / ".env"
        env.write_text(f"{OPENAI_ENV_VAR}={value}\n", encoding="utf-8")
        with pytest.raises(QuotaError, match=OPENAI_ENV_VAR) as caught:
            load_openai_api_key(env_file=env)
        assert ".env.example" in str(caught.value)

    def test_an_odd_key_is_warned_about_redacted(self, tmp_path, monkeypatch, caplog):
        monkeypatch.setenv(OPENAI_ENV_VAR, "pk-live-this-is-the-whole-key")
        with caplog.at_level("WARNING"):
            assert load_openai_api_key(env_file=tmp_path / "x.env") == "pk-live-this-is-the-whole-key"
        assert "pk-live-this-is-the-whole-key" not in caplog.text
        assert redact("pk-live-this-is-the-whole-key") in caplog.text

    def test_no_key_is_needed_to_build_a_client(self, tmp_path, monkeypatch):
        monkeypatch.delenv(OPENAI_ENV_VAR, raising=False)
        cli = OpenAIClient(cache_dir=tmp_path / "c", spec=SPEC, env_file=tmp_path / "x.env",
                           rate_gate=RecordingGate())
        with pytest.raises(QuotaError):
            _ = cli.api_key

    def test_headers_carry_the_key_and_org_project_only_when_set(self, tmp_path, monkeypatch,
                                                                 post):
        monkeypatch.delenv(OPENAI_ORG_ENV_VAR, raising=False)
        monkeypatch.delenv(OPENAI_PROJECT_ENV_VAR, raising=False)
        make(tmp_path).call(**CALL)
        assert post.seen[0]["headers"]["Authorization"] == f"Bearer {KEY}"
        assert "OpenAI-Organization" not in post.seen[0]["headers"]
        assert "OpenAI-Project" not in post.seen[0]["headers"]
        monkeypatch.setenv(OPENAI_ORG_ENV_VAR, "org-abc")
        monkeypatch.setenv(OPENAI_PROJECT_ENV_VAR, "proj_xyz")
        make(tmp_path / "2").call(**CALL)
        assert post.seen[1]["headers"]["OpenAI-Organization"] == "org-abc"
        assert post.seen[1]["headers"]["OpenAI-Project"] == "proj_xyz"
        assert post.seen[1]["url"] == RESPONSES_ENDPOINT

    def test_the_key_never_reaches_the_cache(self, tmp_path, post):
        make(tmp_path).call(**CALL)
        (entry,) = cache_files(tmp_path)
        text = entry.read_text(encoding="utf-8")
        assert KEY not in text and KEY[:12] not in text
        assert "Authorization" not in text

    def test_a_401_is_fatal_and_redacted(self, tmp_path, post):
        post.queue = [error_response(401, "invalid_api_key", "Incorrect API key provided: sk-tes***")]
        with pytest.raises(FatalAPIError) as caught:
            make(tmp_path).call(**CALL)
        assert KEY not in str(caught.value) and redact(KEY) in str(caught.value)
        assert len(post.seen) == 1


# ── the client's guards ───────────────────────────────────────────────────────────────────
class TestConstruction:
    def test_only_the_openai_route(self, tmp_path):
        with pytest.raises(ClientError, match="provider_api"):
            OpenAIClient(cache_dir=tmp_path / "c", spec=get_model("claude-sonnet-5-5-api"),
                         api_key=KEY, rate_gate=RecordingGate())

    def test_a_sampling_parameter_on_the_spec_is_refused(self, tmp_path):
        with pytest.raises(ClientError, match="temperature"):
            OpenAIClient(cache_dir=tmp_path / "c", spec=replace(SPEC, temperature=0.0),
                         api_key=KEY, rate_gate=RecordingGate())

    def test_a_daily_budget_is_ignored(self, tmp_path):
        assert make(tmp_path, daily_budget=950).daily_budget is None

    def test_workers_share_one_gate_by_default_and_never_the_anthropic_one(self, tmp_path):
        a = OpenAIClient(cache_dir=tmp_path / "a", spec=SPEC, api_key=KEY)
        b = OpenAIClient(cache_dir=tmp_path / "b", spec=SPEC, api_key=KEY)
        assert a.rate_gate is b.rate_gate is AL.rate_gate("openai")
        assert a.rate_gate is not AL.rate_gate("anthropic")
        assert OpenAIClient.KEYS_ON_TOOL_SCHEMA is False

    def test_anthropic_payloads_and_extra_body_are_refused_before_any_request(self, tmp_path,
                                                                              post):
        cli = make(tmp_path)
        for bad in ({"thinking": {"type": "adaptive"}}, {"output_config": {"effort": "high"}},
                    {"stream": True}, {"extra_body": {"chat_template_kwargs": {}}}):
            with pytest.raises(ClientError):
                cli.call(**CALL, **bad)
        assert post.seen == []


# ── the request body ──────────────────────────────────────────────────────────────────────
class TestRequestBody:
    def test_the_forced_tool_call_in_the_responses_shape(self, tmp_path, post):
        make(tmp_path).call(**CALL)
        body = post.seen[0]["json"]
        assert body["model"] == "gpt-6-luna"
        assert body["instructions"] == MESSAGES[0]["content"]
        assert body["input"] == [{"role": "user", "content": [
            {"type": "input_text", "text": MESSAGES[1]["content"]}]}]
        assert body["tools"] == [{"type": "function", "name": "submit_verdict",
                                  "description": VERDICT_TOOL["function"]["description"],
                                  "parameters": VERDICT_TOOL["function"]["parameters"],
                                  "strict": False}]
        assert body["tool_choice"] == {"type": "function", "name": "submit_verdict"}
        assert body["parallel_tool_calls"] is False
        assert body["reasoning"] == {"effort": "high"}
        assert body["max_output_tokens"] == 32_768
        assert body["store"] is False
        assert body["prompt_cache_options"] == PROMPT_CACHE_OPTIONS == {"mode": "explicit"}
        for banned in ("temperature", "top_p", "seed", "messages", "response_format", "text",
                       "structured_outputs", "fallbacks", "background"):
            assert banned not in body, banned

    def test_the_schema_sent_is_the_shared_object(self):
        tool = responses_tool(VERDICT_TOOL)
        assert tool["parameters"] is VERDICT_TOOL["function"]["parameters"]
        assert tool["strict"] is False

    def test_auto_and_no_tools(self, tmp_path):
        cli = make(tmp_path)
        auto = cli.build_request(messages=MESSAGES, max_tokens=512, reasoning=None,
                                 tool_choice="auto")
        assert auto["tool_choice"] == "auto" and "reasoning" not in auto
        bare = cli.build_request(messages=MESSAGES, max_tokens=512, reasoning={"effort": "low"},
                                 send_tools=False)
        for field in ("tools", "tool_choice", "parallel_tool_calls"):
            assert field not in bare

    def test_a_custom_tool_is_forced_by_its_own_name(self, tmp_path):
        body = make(tmp_path).build_request(messages=MESSAGES, max_tokens=512,
                                            reasoning={"effort": "high"}, tool=LABEL_TOOL)
        assert body["tool_choice"] == {"type": "function", "name": "submit_label"}
        assert body["tools"][0]["parameters"]["properties"]["verdict"]["enum"] == [
            "Entailment", "Neutral", "Contradiction"]

    @pytest.mark.parametrize("reasoning", [{"enabled": False}, {"effort": "high", "exclude": False},
                                           {"effort": "turbo"}, "high"])
    def test_anything_but_one_known_effort_is_refused(self, tmp_path, reasoning):
        with pytest.raises(ClientError):
            make(tmp_path).build_request(messages=MESSAGES, max_tokens=512, reasoning=reasoning)

    def test_a_budget_below_the_documented_floor_is_refused(self, tmp_path):
        with pytest.raises(ClientError, match="16"):
            make(tmp_path).build_request(messages=MESSAGES, max_tokens=8, reasoning=None)

    @pytest.mark.parametrize("messages", [
        [{"role": "system", "content": "s"}],
        [{"role": "system", "content": "s"}, {"role": "assistant", "content": "a"}],
        [{"role": "user", "content": "u"}, {"role": "system", "content": "s"}],
        [{"role": "user", "content": ["parts"]}],
    ])
    def test_unexpected_message_shapes_are_refused(self, tmp_path, messages):
        with pytest.raises(ClientError):
            make(tmp_path).build_request(messages=messages, max_tokens=512, reasoning=None)

    def test_the_system_prefix_reaches_the_instructions_and_the_key(self, tmp_path, post):
        cli = make(tmp_path)
        plain = cli.call(**CALL)
        prefixed = cli.call(**CALL, system_prefix="<|think|>\n")
        assert post.seen[1]["json"]["instructions"].startswith("<|think|>\n")
        assert plain.cache_key != prefixed.cache_key

    def test_omit_reasoning_sends_none(self, tmp_path, post):
        make(tmp_path).call(**{**CALL, "reasoning": {"effort": "high"}}, omit_reasoning=True)
        assert "reasoning" not in post.seen[0]["json"]


class TestPromptCache:
    PREFIX = "SOURCE:\nthe source text\n\n"

    def test_the_key_is_the_documented_digest(self):
        expected = hashlib.sha256("\x00".join(
            ("gpt-6-luna", "AN", "a" * 64, self.PREFIX)).encode("utf-8")).hexdigest()[:32]
        assert prompt_cache_key("gpt-6-luna", "AN", "a" * 64, self.PREFIX) == expected
        assert prompt_cache_key("gpt-6-luna", "AN", "a" * 64, None) != expected

    def test_the_document_is_split_off_and_marked_without_changing_the_text(self, tmp_path, post):
        make(tmp_path).call(**CALL, cache_prefix=self.PREFIX)
        body = post.seen[0]["json"]
        parts = body["input"][0]["content"]
        assert [p["type"] for p in parts] == ["input_text", "input_text"]
        assert parts[0]["text"] == self.PREFIX
        assert parts[0]["prompt_cache_breakpoint"] == DOCUMENT_CACHE_BREAKPOINT
        assert "prompt_cache_breakpoint" not in parts[1]
        assert parts[0]["text"] + parts[1]["text"] == MESSAGES[1]["content"]
        assert body["prompt_cache_key"] == prompt_cache_key("gpt-6-luna", "AN", "a" * 64,
                                                            self.PREFIX)
        (entry,) = cache_files(tmp_path)
        record = json.loads(entry.read_text(encoding="utf-8"))["prompt_cache"]
        assert record == {"key": body["prompt_cache_key"], "options": {"mode": "explicit"},
                          "breakpoint": "document", "breakpoint_text_chars": len(self.PREFIX)}

    def test_a_prefix_the_turn_does_not_open_with_marks_nothing(self, tmp_path, post):
        make(tmp_path).call(**CALL, cache_prefix="ANOTHER DOCUMENT\n\n")
        parts = post.seen[0]["json"]["input"][0]["content"]
        assert parts == [{"type": "input_text", "text": MESSAGES[1]["content"]}]

    def test_cache_marks_are_not_in_the_cache_key(self, tmp_path, post):
        cli = make(tmp_path)
        first = cli.call(**CALL, cache_prefix=self.PREFIX)
        again = cli.call(**CALL)
        assert again.from_cache and again.cache_key == first.cache_key
        assert len(post.seen) == 1

    @pytest.mark.parametrize("value", ["off", "0"])
    def test_switched_off_the_request_carries_no_marks_and_the_same_text(self, tmp_path, post, monkeypatch, value):
        """The way out if OpenAI rejects the marks: OPENAI_PROMPT_CACHE=off sends the request without them."""
        monkeypatch.setenv("OPENAI_PROMPT_CACHE", value)
        make(tmp_path).call(**CALL, cache_prefix=self.PREFIX)
        body = post.seen[0]["json"]
        parts = body["input"][0]["content"]
        assert "prompt_cache_options" not in body
        assert not any("prompt_cache_breakpoint" in p for p in parts)
        assert "".join(p["text"] for p in parts) == MESSAGES[1]["content"]


# ── pictures ──────────────────────────────────────────────────────────────────────────────
H1, H2 = "1" * 64, "2" * 64


@pytest.fixture
def root(tmp_path: Path):
    images = tmp_path / "img_root" / "images"
    images.mkdir(parents=True)
    for name in (H1, H2):
        (images / f"{name}.jpg").write_bytes(b"\xff\xd8\xff" + name.encode())
    media.set_image_root(tmp_path / "img_root")
    yield tmp_path / "img_root"
    media.set_image_root(None)


DOC = f"Intro.\n\n![Table 1](images/{H1}.jpg)  \nTable 1: caption\n\nMore.\n![](images/{H2}.jpg)\nEnd."
PIC_MESSAGES = [{"role": "system", "content": "SYSTEM"},
                {"role": "user", "content": f"SOURCE:\n{DOC}\n\nCANDIDATE:\nan answer\n"}]


class TestPictures:
    def test_pictures_go_in_place_as_high_detail_data_urls(self, tmp_path, post, root):
        result = make(tmp_path).call(**{**CALL, "messages": PIC_MESSAGES})
        parts = post.seen[0]["json"]["input"][0]["content"]
        assert [p["type"] for p in parts] == ["input_text", "input_image", "input_text",
                                              "input_image", "input_text"]
        image = parts[1]
        expected = base64.b64encode(b"\xff\xd8\xff" + H1.encode()).decode("ascii")
        assert image == {"type": "input_image", "image_url": f"data:image/jpeg;base64,{expected}",
                         "detail": "high"}
        assert not any("images/" in p.get("text", "") for p in parts)
        plan = media.plan(PIC_MESSAGES)
        assert result.item_id == plan.cache_item_id(CALL["item_id"])
        assert "#media:" in result.item_id
        (entry,) = cache_files(tmp_path)
        data = json.loads(entry.read_text(encoding="utf-8"))
        assert data["media"] == {"images": 2, "image_bytes": plan.image_bytes, "digest": plan.digest}
        assert expected not in json.dumps(data["response"])   # pictures are never cached

    def test_the_document_mark_with_pictures_keeps_every_picture_and_byte(self, tmp_path, post,
                                                                          root):
        prefix = f"SOURCE:\n{DOC}\n\n"
        make(tmp_path).call(**{**CALL, "messages": PIC_MESSAGES}, cache_prefix=prefix)
        parts = post.seen[0]["json"]["input"][0]["content"]
        marked = [i for i, p in enumerate(parts) if "prompt_cache_breakpoint" in p]
        assert marked == [4] and parts[4]["type"] == "input_text"
        assert parts[5] == {"type": "input_text", "text": "CANDIDATE:\nan answer\n"}
        texts = "".join(p["text"] for p in parts if p["type"] == "input_text")
        unsplit = "".join(p for p in media.split_text(PIC_MESSAGES[1]["content"])
                          if isinstance(p, str))
        assert texts == unsplit
        assert sum(p["type"] == "input_image" for p in parts) == 2

    def test_a_model_that_cannot_read_pictures_is_refused_before_a_request(self, tmp_path, post,
                                                                           root):
        cli = make(tmp_path, spec=replace(SPEC, accepts_images=False))
        with pytest.raises(media.MediaError):
            cli.call(**{**CALL, "messages": PIC_MESSAGES})
        assert post.seen == []

    def test_evict_finds_the_picture_carrying_entry(self, tmp_path, post, root):
        cli = make(tmp_path)
        cli.call(**{**CALL, "messages": PIC_MESSAGES})
        assert cache_files(tmp_path)
        assert cli.evict(item_id=CALL["item_id"], prompt_condition="AN",
                         sub_condition="effort_high", prompt_sha256="a" * 64) is True
        assert cache_files(tmp_path) == []


# ── normalization ─────────────────────────────────────────────────────────────────────────
class TestNormalization:
    def test_a_forced_call_reads_as_a_chat_completions_tool_call(self):
        body = normalize_response(raw_body(verdict="contradicted"), requested_model="gpt-6-luna")
        assert finish_reason_of(body) == "tool_calls" and has_tool_call(body)
        call = body["choices"][0]["message"]["tool_calls"][0]
        assert call == {"id": "call_1", "type": "function",
                        "function": {"name": "submit_verdict",
                                     "arguments": '{"verdict": "contradicted"}'}}
        parsed = parse_response(body, allow_content_regex=False)
        assert parsed.ok and parsed.verdict == "contradicted" and parsed.status == "tool_call"
        assert extract_provider(body) == "OpenAI"
        assert "error" not in body

    def test_usage_maps_onto_the_chat_completions_fields(self):
        body = normalize_response(raw_body(usage={
            "input_tokens": 20_000, "input_tokens_details": {"cached_tokens": 15_000,
                                                             "cache_write_tokens": 1_000},
            "output_tokens": 2_000, "output_tokens_details": {"reasoning_tokens": 1_800},
            "total_tokens": 22_000}), requested_model="gpt-6-luna")
        assert extract_usage(body) == {"prompt_tokens": 20_000, "completion_tokens": 2_000,
                                       "total_tokens": 22_000, "reasoning_tokens": 1_800}
        assert body["usage"]["prompt_tokens_details"] == {"cached_tokens": 15_000,
                                                          "cache_write_tokens": 1_000}

    def test_a_refusal_part_is_a_refusal(self):
        body = normalize_response(raw_body(verdict=None, refusal="I can't help with that."),
                                  requested_model="gpt-6-luna")
        assert finish_reason_of(body) == "content_filter"
        assert body["choices"][0]["message"]["refusal"] == "I can't help with that."
        parsed = parse_response(body)
        assert parsed.failure_kind == REFUSAL and parsed.status == REFUSAL and not parsed.ok
        assert is_refusal(body)

    def test_an_empty_refusal_part_still_refuses(self):
        body = normalize_response(raw_body(verdict=None, refusal=""), requested_model="gpt-6-luna")
        assert parse_response(body).failure_kind == REFUSAL

    def test_a_refusal_beside_a_call_is_still_a_refusal(self):
        body = normalize_response(raw_body(verdict="supported", refusal="no"),
                                  requested_model="gpt-6-luna")
        assert parse_response(body).failure_kind == REFUSAL

    def test_cut_at_the_budget_with_no_call_is_truncation_never_a_label(self):
        body = normalize_response(raw_body(verdict=None, status="incomplete",
                                           reason="max_output_tokens"),
                                  requested_model="gpt-6-luna")
        assert finish_reason_of(body) == "length" and was_truncated(body)
        assert parse_response(body, allow_content_regex=False).failure_kind == TRUNCATED

    def test_cut_at_the_budget_after_a_complete_call_keeps_the_verdict_with_a_warning(self):
        body = normalize_response(raw_body(verdict="supported", status="incomplete",
                                           reason="max_output_tokens"),
                                  requested_model="gpt-6-luna")
        assert finish_reason_of(body) == "length"
        parsed = parse_response(body, allow_content_regex=False)
        assert parsed.verdict == "supported"
        assert any("truncation" in w for w in parsed.warnings)

    def test_a_content_filter_stop_is_a_refusal(self):
        body = normalize_response(raw_body(verdict=None, text="partial", status="incomplete",
                                           reason="content_filter"),
                                  requested_model="gpt-6-luna")
        assert finish_reason_of(body) == "content_filter"
        assert parse_response(body, allow_content_regex=True).failure_kind == REFUSAL

    def test_another_incomplete_reason_is_passed_through(self):
        body = normalize_response(raw_body(verdict=None, status="incomplete", reason="steered"),
                                  requested_model="gpt-6-luna")
        assert finish_reason_of(body) == "steered"
        assert not parse_response(body, allow_content_regex=False).ok

    def test_a_snapshot_is_the_requested_model_and_another_model_is_a_refusal(self):
        mine = normalize_response(raw_body(), requested_model="gpt-6-luna")
        assert "served_by_other_model" not in mine and parse_response(mine).ok
        other = normalize_response(raw_body(model="gpt-5.6-terra"), requested_model="gpt-6-luna")
        assert other["served_by_other_model"] == "gpt-5.6-terra"
        assert parse_response(other).failure_kind == REFUSAL

    def test_text_and_reasoning_summary(self):
        body = normalize_response(raw_body(verdict=None, text="supported", summary="I compared."),
                                  requested_model="gpt-6-luna")
        assert content_text(body) == "supported"
        assert reasoning_text(body) == "I compared."
        assert finish_reason_of(body) == "stop"
        # the thinking-arm rule holds on this route: prose is a verdict only where the arm allows it
        assert parse_response(body, allow_content_regex=True).verdict == "supported"
        assert not parse_response(body, allow_content_regex=False).ok
        none = normalize_response(raw_body(), requested_model="gpt-6-luna")
        assert none["choices"][0]["message"]["reasoning"] is None and reasoning_text(none) == ""


class TestTools:
    """Every tool the final grid forces, read back through the shared accessors."""

    def test_the_rationale_tool_is_flat_here_and_read_in_emitted_order(self, tmp_path, post):
        tool = rationale_tool_for(SPEC)
        assert tool is RATIONALE_TOOL_FLAT
        record = {name: (["x"] if name in ("evidence_spans", "candidate_claims", "inference")
                         else "x") for name in reversed(ALL_RESULT_FIELDS)}
        record["verdict"] = "not_mentioned"
        record["confidence"] = "high"
        post.queue = [FakeResponse(200, raw_body(tool=RATIONALE_TOOL_NAME,
                                                 arguments=json.dumps(record)))]
        result = make(tmp_path).call(**CALL, tool=tool)
        sent = post.seen[0]["json"]["tools"][0]
        assert sent["name"] == RATIONALE_TOOL_NAME and sent["strict"] is False
        assert sent["parameters"] is RATIONALE_TOOL_FLAT["function"]["parameters"]
        payload, n = tool_input_of(result.body, RATIONALE_TOOL_NAME)
        assert n == 1 and list(payload) == list(record)
        parsed = parse_response(result.body, allow_content_regex=False,
                                schema=schema_for_tool(RATIONALE_TOOL_NAME))
        assert parsed.verdict == "not_mentioned"

    def test_the_critic_tool_unwraps(self, tmp_path, post):
        args = {CRITIC_RESULT_KEY: {"prior_verdict_correct": False, "verdict": "contradicted"}}
        post.queue = [FakeResponse(200, raw_body(tool=CRITIC_TOOL_NAME, arguments=json.dumps(args)))]
        result = make(tmp_path).call(**CALL, tool=CRITIC_TOOL)
        parsed = parse_response(result.body, allow_content_regex=False,
                                schema=schema_for_tool(CRITIC_TOOL_NAME,
                                                       unwrap_key=CRITIC_RESULT_KEY))
        assert parsed.verdict == "contradicted"

    def test_refcheckers_label_and_joint_tools(self, tmp_path, post):
        post.queue = [
            FakeResponse(200, raw_body(tool="submit_label",
                                       arguments=json.dumps({"verdict": "Entailment"}))),
            FakeResponse(200, raw_body(tool="submit_labels", arguments=json.dumps(
                {"labels": ["Entailment", "Neutral", "Contradiction"]}))),
        ]
        cli = make(tmp_path)
        single = cli.call(**{**CALL, "item_id": "x#check:0"}, tool=LABEL_TOOL)
        assert parse_response(single.body, allow_content_regex=False,
                              schema=REFCHECKER_LABEL).verdict == "Entailment"
        joint = cli.call(**{**CALL, "item_id": "x#check:joint:0@joint"}, tool=joint_label_tool(3))
        assert _joint_labels(joint.body, 3) == ["Entailment", "Neutral", "Contradiction"]
        assert _joint_labels(joint.body, 4) is None      # a short list is never padded
        assert post.seen[1]["json"]["tool_choice"] == {"type": "function", "name": "submit_labels"}


# ── the structured-output channel: GPT-6 Luna's own ──────────────────────────────────────
def structured_reply(payload: Any, **kw: Any) -> FakeResponse:
    """What the Responses API returns on this channel: a reasoning item, then a message whose text is JSON."""
    text = payload if isinstance(payload, str) else json.dumps(payload)
    return FakeResponse(200, raw_body(verdict=None, text=text, **kw))


class TestStructuredOutputChannel:
    """The schema goes in ``text.format`` (strict), no tool is sent, and the JSON reply is turned back into a
    function call named after the tool, so `src.parse`, RefChecker and the critic read it unchanged."""

    def test_the_registry_entry_answers_through_it(self, tmp_path):
        assert SPEC.answer_channel == "structured_output"
        assert make(tmp_path, spec=SPEC).structured_output is True
        assert make(tmp_path / "f", spec=FORCED).structured_output is False

    def test_the_schema_rides_in_text_format_and_no_tool_is_sent(self, tmp_path, post):
        post.queue = [structured_reply({"verdict": "supported"})]
        make(tmp_path, spec=SPEC).call(**CALL)
        body = post.seen[0]["json"]
        assert body["text"] == {"format": {
            "type": "json_schema", "name": "submit_verdict",
            "description": VERDICT_TOOL["function"]["description"],
            "schema": VERDICT_TOOL["function"]["parameters"], "strict": True}}
        assert body["text"]["format"]["schema"] is not VERDICT_TOOL["function"]["parameters"]   # a copy
        for absent in ("tools", "tool_choice", "parallel_tool_calls", "response_format",
                       "temperature", "top_p", "seed"):
            assert absent not in body, absent
        assert body["reasoning"] == {"effort": "high"} and body["max_output_tokens"] == 32_768
        assert body["instructions"] == MESSAGES[0]["content"] and body["store"] is False

    def test_the_reply_is_read_as_a_call_named_after_the_tool(self, tmp_path, post):
        post.queue = [structured_reply({"verdict": "contradicted"})]
        result = make(tmp_path, spec=SPEC).call(**CALL)
        choice = result.body["choices"][0]
        (call,) = choice["message"]["tool_calls"]
        assert call["function"]["name"] == "submit_verdict"
        assert call["id"] == call["synthetic"] == co.SYNTHETIC_CALL_ID
        assert json.loads(call["function"]["arguments"]) == {"verdict": "contradicted"}
        assert choice["finish_reason"] == "tool_calls"
        assert choice["message"]["content"] == '{"verdict": "contradicted"}'      # the text is kept
        assert parse_response(result.body, allow_content_regex=False).verdict == "contradicted"
        assert extract_usage(result.body)["reasoning_tokens"] == 280

    def test_an_optional_field_is_sent_nullable_and_its_null_read_as_omitted(self, tmp_path, post):
        post.queue = [structured_reply({CRITIC_RESULT_KEY: {"prior_verdict_correct": None,
                                                            "verdict": "supported"}}),
                      structured_reply({CRITIC_RESULT_KEY: {"prior_verdict_correct": False,
                                                            "verdict": "contradicted"}})]
        cli = make(tmp_path, spec=SPEC)
        omitted = cli.call(**CALL, tool=CRITIC_TOOL)
        inner = post.seen[0]["json"]["text"]["format"]["schema"]["properties"][CRITIC_RESULT_KEY]
        assert inner["required"] == ["verdict", "prior_verdict_correct"]
        assert inner["properties"]["prior_verdict_correct"]["type"] == ["boolean", "null"]
        original = CRITIC_TOOL["function"]["parameters"]["properties"][CRITIC_RESULT_KEY]
        assert original["required"] == ["verdict"]                         # the shared tool is untouched
        assert original["properties"]["prior_verdict_correct"]["type"] == "boolean"
        payload, n = tool_input_of(omitted.body, CRITIC_TOOL_NAME)
        assert n == 1 and payload == {CRITIC_RESULT_KEY: {"verdict": "supported"}}
        given = cli.call(**{**CALL, "item_id": "climatecheck:test:claim0002:abs0000002"}, tool=CRITIC_TOOL)
        schema = schema_for_tool(CRITIC_TOOL_NAME, unwrap_key=CRITIC_RESULT_KEY)
        assert parse_response(given.body, allow_content_regex=False, schema=schema).verdict == "contradicted"
        assert tool_input_of(given.body, CRITIC_TOOL_NAME)[0][CRITIC_RESULT_KEY]["prior_verdict_correct"] is False

    def test_the_rationale_and_refchecker_tools_read_unchanged(self, tmp_path, post):
        record = {name: (["x"] if name in ("evidence_spans", "candidate_claims", "inference")
                         else "x") for name in ALL_RESULT_FIELDS}
        record["verdict"], record["confidence"] = "not_mentioned", "high"
        post.queue = [structured_reply(record), structured_reply({"verdict": "Entailment"}),
                      structured_reply({"labels": ["Entailment", "Neutral", "Contradiction"]})]
        cli = make(tmp_path, spec=SPEC)
        rationale = cli.call(**CALL, tool=rationale_tool_for(SPEC))
        assert co.strict_output_schema(RATIONALE_TOOL_FLAT)[1] == ()        # already strict: nothing nullable
        assert parse_response(rationale.body, allow_content_regex=False,
                              schema=schema_for_tool(RATIONALE_TOOL_NAME)).verdict == "not_mentioned"
        single = cli.call(**{**CALL, "item_id": "x#check:0"}, tool=LABEL_TOOL)
        assert parse_response(single.body, allow_content_regex=False,
                              schema=REFCHECKER_LABEL).verdict == "Entailment"
        joint = cli.call(**{**CALL, "item_id": "x#check:joint:0@joint"}, tool=joint_label_tool(3))
        sent = post.seen[2]["json"]["text"]["format"]
        assert sent["name"] == "submit_labels"
        assert sent["schema"]["properties"]["labels"]["minItems"] == 3       # kept: strict mode takes it
        assert _joint_labels(joint.body, 3) == ["Entailment", "Neutral", "Contradiction"]
        assert _joint_labels(joint.body, 4) is None      # a short list is never padded

    def test_strict_output_schema_refuses_what_strict_mode_cannot_take(self):
        schema, nullable = co.strict_output_schema(None)
        assert schema == VERDICT_TOOL["function"]["parameters"] and nullable == ()
        assert co.strict_output_schema(CRITIC_TOOL)[1] == (f"$.{CRITIC_RESULT_KEY}.prior_verdict_correct",)

        def tool(parameters: dict[str, Any]) -> dict[str, Any]:
            return {"type": "function", "function": {"name": "t", "parameters": parameters}}

        with pytest.raises(ClientError, match="additionalProperties"):
            co.strict_output_schema(tool({"type": "object", "properties": {"x": {"type": "string"}},
                                          "required": ["x"], "additionalProperties": True}))
        with pytest.raises(ClientError, match="minProperties"):
            co.strict_output_schema(tool({"type": "object", "minProperties": 1, "properties": {},
                                          "additionalProperties": False}))
        closed, _ = co.strict_output_schema(tool({"type": "object", "properties": {
            "x": {"type": "string", "enum": ["a", "b"]}, "y": {"$ref": "#/$defs/z"}}}))
        assert closed["additionalProperties"] is False and closed["required"] == ["x", "y"]
        assert closed["properties"]["x"] == {"type": ["string", "null"], "enum": ["a", "b", None]}
        assert closed["properties"]["y"] == {"anyOf": [{"$ref": "#/$defs/z"}, {"type": "null"}]}

    def test_the_keys_say_which_channel_wrote_them_and_a_prose_call_keys_as_before(self, tmp_path):
        structured, forced = make(tmp_path, spec=SPEC), make(tmp_path / "f", spec=FORCED)
        base = dict(item_id="x", prompt_condition="AN", sub_condition="effort_high", prompt_sha256="a" * 64)
        assert structured._key_parts(None, "forced", True) == {
            "tool_name": "submit_verdict", "tool_choice": co.STRUCTURED_OUTPUT_TOOL_CHOICE}
        assert (structured.cache_key(**base, **structured._key_parts(None, "forced", True))
                != forced.cache_key(**base, **forced._key_parts(None, "forced", True)))
        assert (structured.cache_key(**base, send_tools=False,
                                     **structured._key_parts(None, "forced", False))
                == forced.cache_key(**base, send_tools=False, **forced._key_parts(None, "forced", False)))

    def test_a_truncated_reply_stays_a_truncation_and_evict_deletes_it(self, tmp_path, post):
        post.queue = [structured_reply('{"verd', status="incomplete", reason="max_output_tokens"),
                      structured_reply({"verdict": "supported"})]
        cli = make(tmp_path, spec=SPEC)
        first = cli.call(**CALL, tool=LABEL_TOOL)
        assert was_truncated(first.body) and not first.body["choices"][0]["message"].get("tool_calls")
        assert parse_response(first.body, allow_content_regex=False,
                              schema=REFCHECKER_LABEL).failure_kind == TRUNCATED
        assert cli.evict(item_id=CALL["item_id"], prompt_condition="AN", sub_condition="effort_high",
                         prompt_sha256="a" * 64, tool=LABEL_TOOL) is True
        assert cache_files(tmp_path) == []
        assert not cli.call(**CALL, tool=LABEL_TOOL).from_cache and len(post.seen) == 2

    def test_a_refusal_stays_a_refusal(self, tmp_path, post):
        post.queue = [FakeResponse(200, raw_body(verdict=None, refusal="I can't help with that."))]
        result = make(tmp_path, spec=SPEC).call(**CALL)
        assert is_refusal(result.body) and not result.body["choices"][0]["message"].get("tool_calls")
        assert parse_response(result.body, allow_content_regex=False).failure_kind == REFUSAL

    def test_a_reply_that_is_not_one_json_object_gets_no_call(self, tmp_path, post):
        post.queue = [structured_reply("the verdict is supported"), structured_reply("[1, 2]")]
        cli = make(tmp_path, spec=SPEC)
        for item in ("a", "b"):
            body = cli.call(**{**CALL, "item_id": item}).body
            assert not body["choices"][0]["message"].get("tool_calls")
            parsed = parse_response(body, allow_content_regex=False)
            assert parsed.verdict is None and parsed.status == "parse_failure"

    def test_tool_choice_auto_is_refused_before_anything_is_read_or_sent(self, tmp_path, post):
        with pytest.raises(ClientError, match="structured-output"):
            make(tmp_path, spec=SPEC).call(**CALL, tool_choice="auto")
        assert post.seen == []

    def test_a_prose_call_sends_neither_format_nor_tool(self, tmp_path, post):
        post.queue = [structured_reply('("the source", "says", "something")')]
        result = make(tmp_path, spec=SPEC).call(**CALL, send_tools=False)
        body = post.seen[0]["json"]
        for absent in ("text", "tools", "tool_choice"):
            assert absent not in body, absent
        assert not result.body["choices"][0]["message"].get("tool_calls")

    def test_the_entry_records_the_channel_and_the_schema_sent(self, tmp_path, post):
        post.queue = [structured_reply({CRITIC_RESULT_KEY: {"verdict": "supported"}})]
        make(tmp_path, spec=SPEC).call(**CALL, tool=CRITIC_TOOL)
        (path,) = cache_files(tmp_path)
        entry = json.loads(path.read_text(encoding="utf-8"))
        assert entry["tool_choice"] == co.STRUCTURED_OUTPUT_TOOL_CHOICE
        assert entry["answer_channel"] == "structured_output" and entry["tool_name"] == CRITIC_TOOL_NAME
        assert entry["tool_schema_sha"] == client_mod.tool_schema_sha(CRITIC_TOOL)   # the tool's
        assert entry["sent_schema_sha"] == co._schema_digest(co.strict_output_schema(CRITIC_TOOL)[0])
        assert entry["schema_nullable"] == [f"$.{CRITIC_RESULT_KEY}.prior_verdict_correct"]

    def test_an_entry_sent_under_another_strict_schema_is_asked_again(self, tmp_path, post):
        post.queue = [structured_reply({"verdict": "supported"}),
                      structured_reply({"verdict": "contradicted"})]
        cli = make(tmp_path, spec=SPEC)
        cli.call(**CALL)
        assert cli.call(**CALL).from_cache and len(post.seen) == 1
        (path,) = cache_files(tmp_path)
        entry = json.loads(path.read_text(encoding="utf-8"))
        entry["sent_schema_sha"] = "000000000000"
        path.write_text(json.dumps(entry), encoding="utf-8")
        again = cli.call(**CALL)
        assert not again.from_cache and len(post.seen) == 2


# ── the call: cache, costs, ledger, cap ───────────────────────────────────────────────────
class TestCacheAndCosts:
    def test_a_fresh_call_writes_the_documented_entry(self, tmp_path, post):
        post.queue = [FakeResponse(200, raw_body(), headers={"x-request-id": "req_123"})]
        result = make(tmp_path).call(**CALL)
        assert not result.from_cache and result.http_status == 200 and result.attempts == 1
        (path,) = cache_files(tmp_path)
        entry = json.loads(path.read_text(encoding="utf-8"))
        assert path.stem == entry["cache_key"] == result.cache_key
        for field, value in {"model": "gpt-6-luna", "provider_requested": "openai",
                             "prompt_condition": "AN", "sub_condition": "effort_high",
                             "seed": None, "temperature": None, "top_p": None,
                             "max_tokens": 32_768, "reasoning": {"effort": "high"},
                             "tool_choice": "forced", "send_tools": True,
                             "tool_name": "submit_verdict", "tool_schema_sha": "",
                             "answer_channel": "forced_tool", "http_status": 200,
                             "request_id": "req_123"}.items():
            assert entry[field] == value, field
        assert entry["response"] == result.body
        assert entry["raw_response"]["object"] == "response"
        expected = AL.openai_call_cost(SPEC, USAGE)
        assert entry["usage_cost"] == expected.to_dict() and entry["cost_usd"] == expected.usd

    def test_every_entry_records_the_tool_shape_it_was_asked_under(self, tmp_path, post):
        """The closed set: a custom tool's fingerprint is persisted on every entry this
        transport writes — answers and refusals alike — so a reshape is caught on read.
        (`tests/test_client.py::TestTheResidualIsAClosedSet.COVERED` should name OpenAIClient.)"""
        post.queue = [FakeResponse(200, raw_body(tool="submit_label",
                                                 arguments=json.dumps({"verdict": "Neutral"}))),
                      error_response(400, "invalid_prompt", "flagged as potentially violating")]
        cli = make(tmp_path)
        cli.call(**{**CALL, "item_id": "a"}, tool=LABEL_TOOL)
        cli.call(**{**CALL, "item_id": "b"}, tool=LABEL_TOOL)
        entries = [json.loads(p.read_text(encoding="utf-8")) for p in cache_files(tmp_path)]
        assert len(entries) == 2
        assert {e["tool_schema_sha"] for e in entries} == {client_mod.tool_schema_sha(LABEL_TOOL)}
        assert {e["tool_name"] for e in entries} == {"submit_label"}

    def test_the_key_is_the_inherited_one(self, tmp_path):
        cli = make(tmp_path)
        assert cli.cache_key(item_id="i", prompt_condition="AN", sub_condition="effort_high",
                             prompt_sha256="a" * 64) == hashlib.sha256("\x00".join(
            ["gpt-6-luna", "openai", "AN", "effort_high", "i", "a" * 64]).encode()).hexdigest()

    def test_a_replay_is_served_from_the_cache_and_priced_as_cached(self, tmp_path, post):
        cli = make(tmp_path)
        cli.call(**CALL)
        again = cli.call(**CALL)
        assert again.from_cache and len(post.seen) == 1 and cli.stats.cached == 1
        report = cli.api_usage_report()
        cost = AL.openai_call_cost(SPEC, USAGE).usd
        assert report["fresh"]["calls"] == 1 and report["fresh"]["cost_usd"] == pytest.approx(cost)
        assert report["total_including_cached"]["calls"] == 2
        assert report["total_including_cached"]["cost_usd"] == pytest.approx(2 * cost)
        assert report["total_including_cached"]["reasoning_tokens"] == 560
        assert report["route"] == "openai" and report["answer_channel"] == "forced_tool"

    def test_a_changed_budget_or_effort_is_re_asked(self, tmp_path, post):
        cli = make(tmp_path)
        cli.call(**CALL)
        cli.call(**{**CALL, "max_tokens": 65_536})
        cli.call(**{**CALL, "max_tokens": 65_536, "reasoning": {"effort": "xhigh"}})
        assert len(post.seen) == 3

    def test_a_reshaped_tool_is_re_asked(self, tmp_path, post):
        cli = make(tmp_path)
        cli.call(**CALL, tool=LABEL_TOOL)
        reshaped = json.loads(json.dumps(LABEL_TOOL))
        reshaped["function"]["parameters"]["properties"]["verdict"]["enum"].append("Unsure")
        cli.call(**CALL, tool=reshaped)
        assert len(post.seen) == 2

    def test_cached_input_cache_writes_and_long_context_are_priced(self, tmp_path, post):
        usage = {"input_tokens": 300_000, "input_tokens_details": {"cached_tokens": 200_000,
                                                                   "cache_write_tokens": 50_000},
                 "output_tokens": 4_000, "output_tokens_details": {"reasoning_tokens": 3_000}}
        post.queue = [FakeResponse(200, raw_body(usage=usage))]
        cli = make(tmp_path)
        cli.call(**CALL)
        expected = ((50_000 * 0.10 + 200_000 * 0.01 + 50_000 * 0.125) * 2.0
                    + 4_000 * 0.50 * 1.5) / 1e6
        report = cli.api_usage_report()["fresh"]
        assert report["cost_usd"] == pytest.approx(expected)
        assert report["long_context_calls"] == 1
        assert (report["input_tokens"], report["cache_read_tokens"],
                report["cache_write_tokens"]) == (50_000, 200_000, 50_000)

    def test_worker_ledgers_merge(self, tmp_path, post):
        a, b = make(tmp_path / "a"), make(tmp_path / "b")
        a.call(**CALL)
        b.call(**{**CALL, "item_id": "other"})
        a.merge_api_usage_from([a, b])
        assert a.api_usage_report()["fresh"]["calls"] == 2

    def test_disable_cache_neither_reads_nor_writes(self, tmp_path, post):
        cli = make(tmp_path, disable_cache=True)
        cli.call(**CALL)
        cli.call(**CALL)
        assert len(post.seen) == 2 and cache_files(tmp_path) == []


class TestSpendCap:
    def test_a_spent_cap_stops_before_any_request(self, tmp_path, post):
        guard = AL.SpendGuard(1.00, already_spent_usd=1.00)
        with pytest.raises(AL.SpendCapReached):
            make(tmp_path, spend_guard=guard).call(**CALL)
        assert post.seen == []

    def test_the_cap_counts_every_call_and_stops_the_next(self, tmp_path, post):
        guard = AL.SpendGuard(1e-6)
        cli = make(tmp_path, spend_guard=guard)
        cli.call(**CALL)                       # $0.00027 > the cap
        assert guard.spent_usd == pytest.approx(AL.openai_call_cost(SPEC, USAGE).usd)
        with pytest.raises(AL.SpendCapReached):
            cli.call(**{**CALL, "item_id": "another"})
        assert cli.call(**CALL).from_cache   # a saved answer is still read: it costs nothing
        assert len(post.seen) == 1

    def test_workers_share_one_cap(self, tmp_path, post):
        guard = AL.SpendGuard(1e-6)
        a, b = make(tmp_path / "a", spend_guard=guard), make(tmp_path / "b", spend_guard=guard)
        a.call(**CALL)
        with pytest.raises(AL.SpendCapReached):
            b.call(**{**CALL, "item_id": "b"})


# ── errors, the gate, the time limit ──────────────────────────────────────────────────────
class TestErrors:
    def test_a_rate_limit_closes_the_shared_gate_for_the_named_wait_and_retries(self, tmp_path,
                                                                             post):
        gate = RecordingGate()
        post.queue = [error_response(429, "rate_limit_exceeded", "Rate limit reached",
                                     headers={"retry-after": "7"}),
                      FakeResponse(200, raw_body())]
        cli = make(tmp_path, rate_gate=gate)
        result = cli.call(**CALL)
        assert parse_response(result.body).ok
        assert gate.closed_for == [7.0] and result.attempts == 1
        assert cli.stats.http_429 == 1 and len(post.seen) == 2

    @pytest.mark.parametrize("headers, expected", [
        ({"retry-after-ms": "2500"}, 2.5),
        ({"x-ratelimit-reset-requests": "6m0s", "x-ratelimit-remaining-requests": "0",
          "x-ratelimit-reset-tokens": "1s", "x-ratelimit-remaining-tokens": "5000"}, 300.0),
        ({"x-ratelimit-reset-requests": "20ms", "x-ratelimit-remaining-requests": "0"}, 1.0),
        ({"x-ratelimit-reset-tokens": "1m30s"}, 90.0),
        ({}, 15.0),
    ])
    def test_the_wait_follows_the_providers_headers(self, tmp_path, post, headers, expected):
        gate = RecordingGate()
        post.queue = [error_response(429, "slow_down", "Your request rate increased too quickly",
                                     "rate_limit_error", headers=headers),
                      FakeResponse(200, raw_body())]
        make(tmp_path, rate_gate=gate).call(**CALL)
        assert gate.closed_for == [pytest.approx(expected)]

    def test_durations(self):
        assert co._parse_duration_s("6m0s") == 360.0
        assert co._parse_duration_s("1h2m3.5s") == pytest.approx(3723.5)
        assert co._parse_duration_s("20ms") == pytest.approx(0.02)
        assert co._parse_duration_s("12") == 12.0
        assert co._parse_duration_s("soon") is None and co._parse_duration_s(None) is None

    @pytest.mark.parametrize("code, message", [
        ("insufficient_quota", "You exceeded your current quota"),
        ("credit_balance_exhausted", "Your organization has no prepaid credits remaining."),
        ("organization_spend_limit_exceeded", "spend limit"),
        ("project_spend_limit_exceeded", "spend limit"),
        ("organization_usage_limit_exceeded", "usage limit"),
        ("", "You exceeded your current quota, please check your plan and billing details."),
    ])
    def test_a_billing_429_is_fatal_and_never_retried(self, tmp_path, post, code, message):
        gate = RecordingGate()
        post.queue = [error_response(429, code, message, "rate_limit_error")]
        with pytest.raises(FatalAPIError, match="429"):
            make(tmp_path, rate_gate=gate).call(**CALL)
        assert len(post.seen) == 1 and gate.closed_for == []

    def test_sustained_rate_limits_end_the_item_not_the_run(self, tmp_path, post, monkeypatch):
        monkeypatch.setattr(co, "_RATE_LIMIT_MAX_ATTEMPTS", 3)
        post.queue = [error_response(429, "rate_limit_exceeded", "slow") for _ in range(5)]
        with pytest.raises(ClientError, match="NOT a daily cap") as caught:
            make(tmp_path).call(**CALL)
        assert not isinstance(caught.value, FatalAPIError) and len(post.seen) == 3

    @pytest.mark.parametrize("status", [403, 404])
    def test_403_and_404_are_fatal(self, tmp_path, post, status):
        post.queue = [error_response(status, "model_not_found", "The model does not exist")]
        with pytest.raises(FatalAPIError, match=str(status)):
            make(tmp_path).call(**CALL)
        assert len(post.seen) == 1

    def test_a_400_names_the_error_and_is_neither_retried_nor_cached(self, tmp_path, post):
        post.queue = [error_response(400, "context_length_exceeded",
                                     "Your input exceeds the context window of this model.")]
        with pytest.raises(ClientError, match="context_length_exceeded") as caught:
            make(tmp_path).call(**CALL)
        assert not isinstance(caught.value, FatalAPIError)
        assert len(post.seen) == 1 and cache_files(tmp_path) == []

    def test_a_usage_policy_block_is_a_cached_refusal_never_retried(self, tmp_path, post):
        post.queue = [error_response(400, "invalid_prompt",
                                     "Invalid prompt: your prompt was flagged as potentially "
                                     "violating our usage policy.", "invalid_request_error")]
        cli = make(tmp_path)
        result = cli.call(**CALL)
        parsed = parse_response(result.body)
        assert parsed.failure_kind == REFUSAL and is_refusal(result.body)
        assert cli.call(**CALL).from_cache and len(post.seen) == 1
        assert cli.api_usage_report()["fresh"]["calls"] == 1

    def test_a_failed_response_is_retried_and_never_cached(self, tmp_path, post):
        post.queue = [FakeResponse(200, raw_body(status="failed", verdict=None, usage=None,
                                                 error={"code": "server_error", "message": "oops"})),
                      FakeResponse(200, raw_body(verdict="contradicted"))]
        cli = make(tmp_path)
        result = cli.call(**CALL)
        assert parse_response(result.body).verdict == "contradicted"
        assert cli.stats.upstream_errors == 1 and len(post.seen) == 2
        (path,) = cache_files(tmp_path)
        assert json.loads(path.read_text(encoding="utf-8"))["raw_response"]["status"] == "completed"

    def test_a_failed_response_about_our_input_is_not_retried(self, tmp_path, post):
        post.queue = [FakeResponse(200, raw_body(status="failed", verdict=None, usage=None,
                                                 error={"code": "invalid_image",
                                                        "message": "bad image"}))]
        with pytest.raises(ClientError, match="invalid_image"):
            make(tmp_path).call(**CALL)
        assert len(post.seen) == 1

    def test_a_failed_policy_block_is_a_refusal(self, tmp_path, post):
        post.queue = [FakeResponse(200, raw_body(status="failed", verdict=None, usage=None,
                                                 error={"code": "invalid_prompt",
                                                        "message": "flagged"}))]
        result = make(tmp_path).call(**CALL)
        assert parse_response(result.body).failure_kind == REFUSAL

    def test_5xx_backs_off_and_retries_and_a_named_wait_closes_the_gate(self, tmp_path, post):
        gate = RecordingGate()
        post.queue = [FakeResponse(500, None, text="boom"),
                      error_response(503, "server_is_overloaded", "overloaded",
                                     "service_unavailable_error", headers={"Retry-After": "2"}),
                      FakeResponse(200, raw_body())]
        cli = make(tmp_path, rate_gate=gate)
        assert parse_response(cli.call(**CALL).body).ok
        assert cli.stats.http_5xx == 2 and gate.closed_for == [2.0] and len(post.seen) == 3

    def test_not_json_is_retried(self, tmp_path, post):
        post.queue = [FakeResponse(200, None, text="<html>"), FakeResponse(200, raw_body())]
        assert parse_response(make(tmp_path).call(**CALL).body).ok
        assert len(post.seen) == 2

    def test_the_attempt_budget_ends_in_a_client_error(self, tmp_path, post):
        post.queue = [FakeResponse(502, None, text="bad gateway") for _ in range(5)]
        with pytest.raises(ClientError, match="giving up"):
            make(tmp_path).call(**CALL)
        assert len(post.seen) == 5


class TestTimeLimit:
    def test_without_a_limit_nothing_is_streamed(self, tmp_path, post):
        make(tmp_path).call(**CALL)
        assert post.seen[0]["stream"] is None
        assert post.seen[0]["timeout"] == pytest.approx(60 + 32_768 / 12.0)

    def test_a_limited_call_is_read_against_the_clock_and_capped(self, tmp_path, post):
        cli = make(tmp_path)
        cli.item_time_limit_s = 600.0
        post.queue = [FakeResponse(200, raw_body(), chunks=[b'{"partial":', b' true}'])]
        assert parse_response(cli.call(**CALL).body).ok
        assert post.seen[0]["stream"] is True and post.seen[0]["timeout"] == 600.0

    def test_a_silent_server_skips_the_statement_without_a_retry(self, tmp_path, post):
        cli = make(tmp_path)
        cli.item_time_limit_s = 600.0
        post.queue = [requests.ReadTimeout("read timed out")]
        with pytest.raises(ItemTimeLimitExceeded):
            cli.call(**CALL)
        assert len(post.seen) == 1 and cli.stats.timeouts == 1

    def test_a_body_still_arriving_at_the_limit_is_cut(self, tmp_path, post, monkeypatch):
        cli = make(tmp_path)
        cli.item_time_limit_s = 600.0
        monkeypatch.setattr(client_mod, "time",
                            SimpleNamespace(monotonic=lambda: float("inf"), sleep=lambda s: None))
        post.queue = [FakeResponse(200, raw_body(), chunks=[b"{", b"}"])]
        with pytest.raises(ItemTimeLimitExceeded):
            cli.call(**CALL)

    def test_without_a_limit_a_timeout_is_retried_once(self, tmp_path, post):
        post.queue = [requests.ReadTimeout("t1"), requests.ReadTimeout("t2")]
        with pytest.raises(ClientError, match="timed out 2x"):
            make(tmp_path).call(**CALL)
        assert len(post.seen) == 2


class TestEvict:
    def test_truncation_is_cached_then_evicted_and_re_asked(self, tmp_path, post):
        post.queue = [FakeResponse(200, raw_body(verdict=None, status="incomplete",
                                                 reason="max_output_tokens")),
                      FakeResponse(200, raw_body(verdict="supported"))]
        cli = make(tmp_path)
        first = cli.call(**CALL)
        assert parse_response(first.body, allow_content_regex=False).is_truncation
        assert cli.evict(item_id=CALL["item_id"], prompt_condition="AN",
                         sub_condition="effort_high", prompt_sha256="a" * 64) is True
        assert parse_response(cli.call(**CALL).body).verdict == "supported"
        assert len(post.seen) == 2

    def test_evict_addresses_a_custom_tool_and_a_tools_off_call(self, tmp_path, post):
        cli = make(tmp_path)
        cli.call(**{**CALL, "item_id": "x#check:0"}, tool=LABEL_TOOL)
        post.queue = [FakeResponse(200, raw_body(verdict=None, text="(a, b, c)"))]
        cli.call(**{**CALL, "item_id": "x#extract"}, send_tools=False)
        assert len(cache_files(tmp_path)) == 2
        assert cli.evict(item_id="x#check:0", prompt_condition="AN", sub_condition="effort_high",
                         prompt_sha256="a" * 64, tool=LABEL_TOOL) is True
        assert cli.evict(item_id="x#extract", prompt_condition="AN", sub_condition="effort_high",
                         prompt_sha256="a" * 64, send_tools=False) is True
        assert cache_files(tmp_path) == []
        assert cli.evict(item_id="x#extract", prompt_condition="AN", sub_condition="effort_high",
                         prompt_sha256="a" * 64, send_tools=False) is False

    def test_a_refusal_answer_is_cached_and_never_retried(self, tmp_path, post):
        post.queue = [FakeResponse(200, raw_body(verdict=None, refusal="I can't help with that."))]
        cli = make(tmp_path)
        first = cli.call(**CALL)
        assert parse_response(first.body).failure_kind == REFUSAL
        again = cli.call(**CALL)
        assert again.from_cache and len(post.seen) == 1
