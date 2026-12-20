"""`src.parse` on chat-completions bodies: the refusal path added for the OpenAI route.

A truthy ``message.refusal`` (checked first) or ``finish_reason: content_filter`` with no tool call is
``failure_kind: refusal`` — its own status, never a label, never truncation, never a schema failure.
Every other body parses exactly as before: OpenRouter bodies carry ``refusal: null`` at most, which
the sweep over real cached responses below pins.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import pytest

from src.parse import (
    PARSE_FAILURE, REFCHECKER_LABEL, REFUSAL, SCHEMA_FAILURE, TRUNCATED, is_refusal,
    parse_response,
)


def body(*, verdict: str | None = None, content: str | None = None, refusal: Any = None,
         finish: str = "stop", tool: str = "submit_verdict", include_refusal: bool = True
         ) -> dict[str, Any]:
    message: dict[str, Any] = {"role": "assistant", "content": content}
    if include_refusal:
        message["refusal"] = refusal
    if verdict is not None:
        message["tool_calls"] = [{"id": "c1", "type": "function", "function": {
            "name": tool, "arguments": json.dumps({"verdict": verdict})}}]
    return {"id": "x", "provider": "Nvidia", "choices": [
        {"index": 0, "finish_reason": finish, "message": message}]}


class TestRefusal:
    def test_a_refusal_text_is_a_refusal_before_anything_is_read(self):
        for kwargs in ({"refusal": "I can't help with that."},
                       {"refusal": "no", "verdict": "supported", "finish": "tool_calls"},
                       {"refusal": "no", "content": "supported"}):
            parsed = parse_response(body(**kwargs), allow_content_regex=True)
            assert parsed.verdict is None and parsed.status == REFUSAL
            assert parsed.failure_kind == REFUSAL and not parsed.is_truncation
            assert not parsed.is_parse_failure        # its own status, as on the Anthropic path

    def test_a_content_filter_stop_without_a_call_is_a_refusal_even_with_prose(self):
        parsed = parse_response(body(content="supported", finish="content_filter"),
                                allow_content_regex=True)
        assert parsed.failure_kind == REFUSAL and parsed.status == REFUSAL
        assert parse_response(body(finish="content_filter")).failure_kind == REFUSAL

    def test_a_content_filter_stop_after_a_complete_call_keeps_the_verdict(self):
        parsed = parse_response(body(verdict="contradicted", finish="content_filter"))
        assert parsed.ok and parsed.verdict == "contradicted"

    def test_a_null_or_empty_refusal_changes_nothing(self):
        for refusal in (None, "", False):
            parsed = parse_response(body(verdict="supported", refusal=refusal, finish="tool_calls"))
            assert parsed.ok and parsed.verdict == "supported" and parsed.failure_kind is None
        assert parse_response(body(include_refusal=False, verdict="not_mentioned")).ok

    def test_every_other_outcome_is_unchanged(self):
        truncated = parse_response(body(finish="length"), allow_content_regex=False)
        assert truncated.failure_kind == TRUNCATED and truncated.status == PARSE_FAILURE
        prose = parse_response(body(content="supported"), allow_content_regex=True)
        assert prose.verdict == "supported" and prose.status == "content_regex"
        schema = parse_response(body(verdict="maybe", finish="tool_calls"))
        assert schema.failure_kind == SCHEMA_FAILURE
        label = parse_response(body(verdict="Neutral", tool="submit_label", finish="tool_calls"),
                               schema=REFCHECKER_LABEL)
        assert label.verdict == "Neutral"


class TestIsRefusal:
    def test_it_agrees_with_parse_response_on_chat_bodies(self):
        cases = [body(refusal="no"), body(finish="content_filter"),
                 body(content="x", finish="content_filter"), body(verdict="supported"),
                 body(verdict="supported", finish="content_filter"), body(finish="length"),
                 body(refusal="", verdict="supported")]
        for case in cases:
            assert is_refusal(case) == (parse_response(case).failure_kind == REFUSAL), case

    def test_anthropic_and_cli_refusals(self):
        anthropic = {"type": "message", "content": [{"type": "text", "text": "partial"}],
                     "stop_reason": "refusal", "usage": {}}
        cli_d95 = {"type": "message", "model": "m", "content": [], "stop_reason": "refusal",
                   "refusal_detail": "another model answered"}
        assert is_refusal(anthropic) and is_refusal(cli_d95)
        assert parse_response(anthropic).failure_kind == REFUSAL
        tool_use = {"type": "message", "stop_reason": "tool_use", "content": [
            {"type": "tool_use", "name": "submit_verdict", "input": {"verdict": "supported"}}]}
        assert not is_refusal(tool_use)

    @pytest.mark.parametrize("odd", [None, [], "refusal", {}, {"choices": []}])
    def test_odd_input_is_not_a_refusal(self, odd):
        assert is_refusal(odd) is False


def test_no_cached_openrouter_body_takes_the_new_branches():
    """Nothing else changes behaviour, measured on the cache: OpenRouter bodies
    carry ``refusal: null`` at most and never stop on ``content_filter`` (a grep over cache/ and
    caches/ found zero of either), so none of them parses as a refusal."""
    seen = 0
    for path in list(Path("cache").rglob("*.json"))[:400]:
        try:
            entry = json.loads(path.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError):
            continue
        response = entry.get("response")
        if not isinstance(response, dict) or "choices" not in response:
            continue
        seen += 1
        assert parse_response(response).failure_kind != REFUSAL, path.name
        assert not is_refusal(response), path.name
    if seen == 0:
        pytest.skip("no cached OpenRouter-shaped responses on this machine")
