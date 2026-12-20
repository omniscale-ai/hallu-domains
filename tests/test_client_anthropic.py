"""The Anthropic route — registry entry, transport, parser, cache keys, probes, report.

**The two `anthropic_response_*.json` fixtures are synthetic** — hand-authored from
Anthropic's documented response shape, because no API key existed to
capture a real one. They pin the *parser's handling of the documented shape*, not the
model's behaviour. Replace them with real captured responses after the first probe run
and delete the `_synthetic` marker keys.

No test here makes a network call: the SDK client object is replaced with a fake whose
`messages.create` / `messages.stream` return canned bodies or raise typed SDK
exceptions constructed over dummy httpx objects.

The direct API route for Sonnet 5.5 / Opus 5.5 (structured output, cache marks, pictures,
the shared rate gate / spend cap / ledger, the stream's wall clock) is pinned in
`tests/test_client_anthropic_api.py`; this file keeps `claude-sonnet-5`'s forced-tool route.
"""

from __future__ import annotations

import hashlib
import json
from pathlib import Path

import anthropic
import httpx
import pytest

from src.api_limits import RateGate
from src.client import ClientError, FatalAPIError, OpenRouterClient
from src.client_anthropic import (
    ANTHROPIC_ENV_VAR,
    ANTHROPIC_TOOL_CHOICE,
    ANTHROPIC_VERDICT_TOOL,
    AnthropicClient,
    load_anthropic_api_key,
)
from src.manifest import RunManifest
from src.models import (
    MODELS, PaidEndpointRefused, assert_free, free_models, get_model,
)
from src.parse import (
    PARSE_FAILURE, REFUSAL, TRUNCATED, content_text, count_thinking_blocks,
    extract_provider, extract_usage, finish_reason_of, has_tool_call,
    parse_response, reasoning_text, was_truncated,
)
from src.quota import QuotaError

FIXTURES = Path(__file__).parent / "fixtures"
DIRECT_BODY = json.loads(
    (FIXTURES / "anthropic_response_direct.json").read_text(encoding="utf-8")
)
THINKING_BODY = json.loads(
    (FIXTURES / "anthropic_response_thinking.json").read_text(encoding="utf-8")
)

MESSAGES = [
    {"role": "system", "content": "You are a strict verification assistant."},
    {"role": "user", "content": "SOURCE:\ns\n\nCANDIDATE:\nc\n"},
]

CALL_KWARGS = dict(
    item_id="climatecheck:test:claim0001:abs0000001",
    messages=MESSAGES,
    prompt_condition="A",
    sub_condition="direct",
    prompt_sha256="h" * 64,
)


def _spec():
    return get_model("claude-sonnet-5")


# -------------------------------------------------------------------------------------
# fake SDK plumbing — no network, ever
# -------------------------------------------------------------------------------------
class _FakeMessage:
    def __init__(self, body):
        self._body = body

    def model_dump(self, mode="json"):
        return dict(self._body)


class _FakeStream:
    def __init__(self, message):
        self._message = message

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        return False

    def get_final_message(self):
        return self._message


class _FakeMessagesAPI:
    def __init__(self, outcomes):
        self.outcomes = list(outcomes)
        self.create_calls: list[dict] = []
        self.stream_calls: list[dict] = []

    def _next(self):
        outcome = self.outcomes.pop(0)
        if isinstance(outcome, Exception):
            raise outcome
        return _FakeMessage(outcome)

    def create(self, **kwargs):
        self.create_calls.append(kwargs)
        return self._next()

    def stream(self, **kwargs):
        self.stream_calls.append(kwargs)
        return _FakeStream(self._next())


class _FakeSDK:
    def __init__(self, outcomes):
        self.messages = _FakeMessagesAPI(outcomes)
        self.timeouts: list[float] = []

    def with_options(self, *, timeout):
        self.timeouts.append(timeout)
        return self


def _client(tmp_path, outcomes, **kwargs):
    # A private rate gate: the default is the process-wide one, and a simulated 429 would
    # otherwise close it for every later test in this process (with a real sleep).
    kwargs.setdefault("rate_gate", RateGate("test-anthropic"))
    cli = AnthropicClient(cache_dir=tmp_path / "c", spec=_spec(),
                          min_interval_s=0.0, **kwargs)
    cli._sdk = _FakeSDK(outcomes)
    return cli


def _sdk_error(cls, status, headers=None):
    request = httpx.Request("POST", "https://api.anthropic.com/v1/messages")
    response = httpx.Response(status, request=request, headers=headers or {})
    return cls("synthetic test error", response=response, body=None)


# =====================================================================================
# 1. registry entry
# =====================================================================================
class TestSonnetRegistryEntry:
    def test_registered_with_the_exact_undated_id(self) -> None:
        spec = _spec()
        assert spec.model_id == "claude-sonnet-5"  # a date suffix 404s
        assert spec.provider_api == "anthropic"
        assert spec.provider_tag == "anthropic"
        assert spec.context_length == 1_000_000
        assert spec.max_completion_tokens == 128_000

    def test_it_is_paid_and_refused_without_the_explicit_opt_in(self) -> None:
        spec = _spec()
        assert spec.is_paid
        assert (spec.price_in_per_m, spec.price_out_per_m) == (3.00, 15.00)
        with pytest.raises(PaidEndpointRefused, match="BILLED endpoint"):
            assert_free(spec)
        assert_free(spec, allow_paid=True)  # the only way through

    def test_free_models_set_admits_no_billed_endpoint(self) -> None:
        """The free-only guard: no endpoint that charges money may appear in the free list.

        The exact-set pin includes the Claude Code CLI route's entries, deliberately and
        for one reason (`claude-sonnet-5-cc`, `claude-opus-5-cc`, and their 5.5 versions
        below): that route reaches these models through a flat-rate subscription, whose
        marginal price per call is genuinely zero, so
        `is_free` is True and `assert_free` lets them run without --allow-paid. That is
        the correct reading of "the run must cost nothing" — it is about spend.

        Zero *spend* is not zero *usage*, and the gap is wider on the Opus route than
        on the Sonnet one: both consume the subscription's rolling limits, and Opus does
        so materially faster (list rate $5/$25 per MTok against Sonnet 5's $2/$10). The
        free-only rule is satisfied; a spent usage window is more likely here, not less. This test is not
        the place that notices that — nothing is, which is why it is written down.

        The test that matters is the property, not the list, so it is asserted both
        ways: the membership pin catches an unintended addition, and the price
        check catches the failure the guard actually exists for — a billed endpoint
        becoming runnable by default. `claude-sonnet-5` (the API route, $3/$15) must
        stay out of this set forever.
        """
        free = set(free_models())
        # `claude-sonnet-5-5-cc` and `claude-opus-5-5-cc`: the same CLI subscription
        # route, pointed at Sonnet 5.5 and Opus 5.5. Same reasoning as above.
        assert free == {
            "nemotron", "nemotron-sampled", "nemotron-super", "gemma-free",
            "claude-sonnet-5-cc", "claude-opus-5-cc", "claude-sonnet-5-5-cc",
            "claude-opus-5-5-cc",
        }
        # The invariant behind the pin: nothing with a price is in there.
        for key in free:
            spec = MODELS[key]
            assert (spec.price_in_per_m, spec.price_out_per_m) == (0.0, 0.0), key
            assert not spec.is_paid, key
        # ...and the billed twin of the subscription route is still refused.
        assert "claude-sonnet-5" not in free
        with pytest.raises(PaidEndpointRefused):
            assert_free(MODELS["claude-sonnet-5"])

    def test_the_arms_are_exactly_the_specified_table(self) -> None:
        spec = _spec()
        assert set(spec.sub_conditions) == {
            "direct", "effort_low", "effort_medium", "effort_high", "effort_xhigh",
            "effort_max", "probe_default",
        }
        expected = {
            "effort_low": 4_096, "effort_medium": 16_384, "effort_high": 32_768,
            "effort_xhigh": 65_536, "effort_max": 128_000,
        }
        for name, budget in expected.items():
            sub = spec.sub(name)
            assert sub.max_tokens == budget, name
            assert sub.thinking == {"type": "adaptive", "display": "summarized"}, name
            assert sub.output_config == {"effort": name.removeprefix("effort_")}, name
            assert sub.streaming, f"{name} must stream (SDK ValueError otherwise)"
            assert sub.thinking_enabled and not sub.allow_content_regex, name

    def test_direct_sends_disabled_explicitly_not_by_omission(self) -> None:
        """Omitting `thinking` runs adaptive thinking on this model — the reasoning-disabled check is
        a code requirement here."""
        sub = _spec().sub("direct")
        assert sub.thinking == {"type": "disabled"}
        assert sub.output_config is None  # server default (high) applies; recorded
        assert sub.max_tokens == 512  # comparable with every other model's direct
        assert not sub.streaming
        assert not sub.thinking_enabled

    def test_probe_default_omits_the_thinking_field_to_measure_the_default(self) -> None:
        sub = _spec().sub("probe_default")
        assert sub.thinking is None
        assert sub.thinking_enabled  # the docs say omission = adaptive; probe verifies
        assert not sub.allow_content_regex

    def test_every_arm_keeps_the_forced_tool_call(self) -> None:
        """First-party supports forced tool_choice alongside adaptive thinking —
        the reason this route is first-party and not Bedrock-routable."""
        for sub in _spec().sub_conditions.values():
            assert sub.tool_choice == "forced", sub.name

    def test_no_openrouter_reasoning_payload_on_any_arm(self) -> None:
        for sub in _spec().sub_conditions.values():
            assert sub.reasoning is None, sub.name


# =====================================================================================
# 2. request shape
# =====================================================================================
class TestAnthropicRequestShape:
    def test_no_sampling_parameter_can_ever_appear(self, tmp_path) -> None:
        cli = _client(tmp_path, [])
        for sub_name in _spec().sub_conditions:
            sub = _spec().sub(sub_name)
            kwargs = cli.build_kwargs(
                system_text="s", user_messages=[{"role": "user", "content": "u"}],
                max_tokens=sub.max_tokens, thinking=sub.thinking,
                output_config=sub.output_config,
            )
            for banned in ("temperature", "top_p", "top_k", "seed"):
                assert banned not in kwargs, (sub_name, banned)

    def test_direct_kwargs_exactly(self, tmp_path) -> None:
        cli = _client(tmp_path, [])
        kwargs = cli.build_kwargs(
            system_text="s", user_messages=[{"role": "user", "content": "u"}],
            max_tokens=512, thinking={"type": "disabled"}, output_config=None,
        )
        assert set(kwargs) == {"model", "max_tokens", "system", "messages",
                               "tools", "tool_choice", "thinking"}
        assert kwargs["model"] == "claude-sonnet-5"
        assert kwargs["thinking"] == {"type": "disabled"}

    def test_thinking_none_omits_the_field(self, tmp_path) -> None:
        kwargs = _client(tmp_path, []).build_kwargs(
            system_text="s", user_messages=[{"role": "user", "content": "u"}],
            max_tokens=8192, thinking=None, output_config=None,
        )
        assert "thinking" not in kwargs
        assert "output_config" not in kwargs

    def test_tool_is_anthropic_shaped_and_schema_identical_to_openrouter(self) -> None:
        from src.client import VERDICT_TOOL

        assert "input_schema" in ANTHROPIC_VERDICT_TOOL
        assert "parameters" not in ANTHROPIC_VERDICT_TOOL
        assert "function" not in ANTHROPIC_VERDICT_TOOL
        # the same schema object, so the two routes can never drift apart
        assert ANTHROPIC_VERDICT_TOOL["input_schema"] is (
            VERDICT_TOOL["function"]["parameters"]
        )
        schema = ANTHROPIC_VERDICT_TOOL["input_schema"]
        assert schema["properties"]["verdict"]["enum"] == [
            "supported", "contradicted", "not_mentioned"
        ]
        assert schema["required"] == ["verdict"]
        assert schema["additionalProperties"] is False

    def test_strict_is_proposed_not_adopted(self) -> None:
        """`strict: true` would guarantee validation; adopting it is a spec-adjacent
        change to how structure is enforced — proposed, not taken."""
        assert "strict" not in ANTHROPIC_VERDICT_TOOL

    def test_forced_tool_choice_is_the_flat_anthropic_form(self, tmp_path) -> None:
        kwargs = _client(tmp_path, []).build_kwargs(
            system_text="s", user_messages=[{"role": "user", "content": "u"}],
            max_tokens=512, thinking=None, output_config=None,
        )
        assert kwargs["tool_choice"] == {"type": "tool", "name": "submit_verdict"}
        assert kwargs["tool_choice"] == ANTHROPIC_TOOL_CHOICE
        auto = _client(tmp_path, []).build_kwargs(
            system_text="s", user_messages=[{"role": "user", "content": "u"}],
            max_tokens=512, thinking=None, output_config=None, tool_choice="auto",
        )
        assert auto["tool_choice"] == {"type": "auto"}

    def test_send_tools_false_sends_neither_tools_nor_tool_choice(self, tmp_path) -> None:
        kwargs = _client(tmp_path, []).build_kwargs(
            system_text="s", user_messages=[{"role": "user", "content": "u"}],
            max_tokens=512, thinking=None, output_config=None, send_tools=False,
        )
        assert "tools" not in kwargs and "tool_choice" not in kwargs

    def test_system_travels_as_its_own_parameter_with_prefix_applied(self) -> None:
        system, users = AnthropicClient._split_messages(MESSAGES, "<|prefix|>\n")
        assert system.startswith("<|prefix|>\nYou are a strict")
        assert users == [MESSAGES[1]]


# =====================================================================================
# 3. route guards
# =====================================================================================
class TestRouteGuards:
    def test_openrouter_client_refuses_an_anthropic_route_spec(self, tmp_path) -> None:
        with pytest.raises(ClientError, match="provider_api"):
            OpenRouterClient(cache_dir=tmp_path / "c", api_key="k", spec=_spec())

    def test_anthropic_client_refuses_an_openrouter_spec(self, tmp_path) -> None:
        with pytest.raises(ClientError, match="provider_api"):
            AnthropicClient(cache_dir=tmp_path / "c", spec=get_model("nemotron"))

    def test_openrouter_reasoning_payload_is_refused_not_dropped(self, tmp_path) -> None:
        cli = _client(tmp_path, [DIRECT_BODY])
        with pytest.raises(ClientError, match="OpenRouter body field"):
            cli.call(**CALL_KWARGS, reasoning={"enabled": False})

    def test_extra_body_is_refused_not_dropped(self, tmp_path) -> None:
        cli = _client(tmp_path, [DIRECT_BODY])
        with pytest.raises(ClientError, match="extra_body"):
            cli.call(**CALL_KWARGS, extra_body={"chat_template_kwargs": {}})

    def test_daily_budget_is_ignored_so_daily_quota_exhausted_cannot_fire(
        self, tmp_path
    ) -> None:
        """Anthropic limits are per-minute; 'today is done' does not exist here."""
        cli = AnthropicClient(cache_dir=tmp_path / "c", spec=_spec(),
                              daily_budget=950)
        assert cli.daily_budget is None


# =====================================================================================
# 4. cache keys — the regression that must never move
# =====================================================================================
class TestAnthropicCacheKeys:
    def test_nemotron_key_is_still_the_bare_six_component_sha256(self, tmp_path) -> None:
        """Pinned again here, from the file that introduces the change nearest to it:
        the None-guard in cache_key must leave every greedy OpenRouter key untouched
        (~1,239 cached Nemotron responses stay addressable)."""
        cli = OpenRouterClient(cache_dir=tmp_path / "c", api_key="k")
        expected = hashlib.sha256("\x00".join([
            MODELS["nemotron"].model_id, MODELS["nemotron"].provider_tag,
            "A", "direct", "i", "h",
        ]).encode("utf-8")).hexdigest()
        assert cli.cache_key(item_id="i", prompt_condition="A",
                             sub_condition="direct", prompt_sha256="h") == expected

    def test_sonnet_key_is_the_bare_six_components_none_never_stringified(
        self, tmp_path
    ) -> None:
        """temperature=None / top_p=None mean 'nothing was sent' — treated as absent.
        If either were stringified the key would differ from this literal."""
        cli = _client(tmp_path, [])
        expected = hashlib.sha256("\x00".join([
            "claude-sonnet-5", "anthropic", "A", "direct", "i", "h",
        ]).encode("utf-8")).hexdigest()
        assert cli.cache_key(item_id="i", prompt_condition="A",
                             sub_condition="direct", prompt_sha256="h") == expected
        assert "None" not in "\x00".join([
            "claude-sonnet-5", "anthropic", "A", "direct", "i", "h",
        ])

    def test_sonnet_and_nemotron_keys_can_never_collide(self, tmp_path) -> None:
        base = dict(item_id="i", prompt_condition="A", sub_condition="direct",
                    prompt_sha256="h")
        a = _client(tmp_path, []).cache_key(**base)
        b = OpenRouterClient(cache_dir=tmp_path / "c2", api_key="k").cache_key(**base)
        assert a != b


# =====================================================================================
# 5. the call — cache, retries, streaming, errors (fake SDK, no network)
# =====================================================================================
class TestAnthropicCall:
    def test_success_persists_the_full_raw_body_and_no_key_material(
        self, tmp_path
    ) -> None:
        cli = _client(tmp_path, [DIRECT_BODY])
        result = cli.call(**CALL_KWARGS, thinking={"type": "disabled"})
        assert not result.from_cache
        stored = json.loads(
            (tmp_path / "c" / result.cache_key[:2] / f"{result.cache_key}.json")
            .read_text(encoding="utf-8")
        )
        assert stored["response"] == DIRECT_BODY
        assert stored["temperature"] is None and stored["top_p"] is None
        assert stored["seed"] is None  # the API has no seed parameter
        assert stored["thinking"] == {"type": "disabled"}
        blob = json.dumps(stored)
        assert "sk-ant" not in blob and "Authorization" not in blob
        assert "x-api-key" not in blob

    def test_a_cached_key_is_never_re_called(self, tmp_path) -> None:
        cli = _client(tmp_path, [DIRECT_BODY])
        cli.call(**CALL_KWARGS, thinking={"type": "disabled"})
        again = cli.call(**CALL_KWARGS, thinking={"type": "disabled"})
        assert again.from_cache
        assert len(cli._sdk.messages.create_calls) == 1

    def test_changed_thinking_payload_forces_a_re_call(self, tmp_path) -> None:
        """The key excludes request config, so the entry's recorded payloads are
        the guard against re-serving an answer made under other decoding settings, on
        the new route."""
        cli = _client(tmp_path, [DIRECT_BODY, THINKING_BODY])
        cli.call(**CALL_KWARGS, thinking={"type": "disabled"})
        second = cli.call(
            **CALL_KWARGS,
            thinking={"type": "adaptive", "display": "summarized"}, stream=True,
        )
        assert not second.from_cache

    def test_disable_cache_neither_reads_nor_writes(self, tmp_path) -> None:
        """The stability probe's contract: fresh generations, and nothing a real run
        could later re-read as the item's verdict."""
        cli = _client(tmp_path, [DIRECT_BODY, DIRECT_BODY], disable_cache=True)
        cli.call(**CALL_KWARGS, thinking={"type": "disabled"})
        second = cli.call(**CALL_KWARGS, thinking={"type": "disabled"})
        assert not second.from_cache
        assert len(cli._sdk.messages.create_calls) == 2
        assert not list((tmp_path / "c").rglob("*.json"))

    def test_thinking_arms_stream_and_direct_does_not(self, tmp_path) -> None:
        cli = _client(tmp_path, [DIRECT_BODY, THINKING_BODY])
        cli.call(**CALL_KWARGS, thinking={"type": "disabled"})
        assert len(cli._sdk.messages.create_calls) == 1
        cli.call(**dict(CALL_KWARGS, sub_condition="effort_low"),
                 thinking={"type": "adaptive", "display": "summarized"},
                 output_config={"effort": "low"}, max_tokens=4096, stream=True)
        assert len(cli._sdk.messages.stream_calls) == 1

    def test_the_derived_timeout_reaches_the_sdk_per_request(self, tmp_path) -> None:
        cli = _client(tmp_path, [DIRECT_BODY])
        cli.call(**CALL_KWARGS, thinking={"type": "disabled"})
        assert cli._sdk.timeouts == [cli.timeout_for(512)]

    def test_401_is_fatal_and_never_retried(self, tmp_path) -> None:
        cli = _client(tmp_path, [
            _sdk_error(anthropic.AuthenticationError, 401), DIRECT_BODY,
        ])
        with pytest.raises(FatalAPIError, match="401"):
            cli.call(**CALL_KWARGS, thinking={"type": "disabled"})
        assert len(cli._sdk.messages.create_calls) == 1

    def test_404_names_the_undated_model_id_rule(self, tmp_path) -> None:
        cli = _client(tmp_path, [_sdk_error(anthropic.NotFoundError, 404)])
        with pytest.raises(FatalAPIError, match="date suffix"):
            cli.call(**CALL_KWARGS, thinking={"type": "disabled"})

    def test_429_waits_and_retries_and_is_never_a_daily_cap(self, tmp_path,
                                                            monkeypatch) -> None:
        """The wait happens at the shared rate gate (src.api_limits), so a 429
        seen by one worker pauses every worker — not only the one that received it."""
        slept: list[float] = []
        monkeypatch.setattr("src.client_anthropic.time.sleep",
                            lambda s: slept.append(s))
        monkeypatch.setattr("src.api_limits.random.uniform", lambda a, b: 0.0)
        gate = RateGate("test-429")
        cli = _client(tmp_path, [
            _sdk_error(anthropic.RateLimitError, 429, {"retry-after": "3"}),
            DIRECT_BODY,
        ], rate_gate=gate)
        result = cli.call(**CALL_KWARGS, thinking={"type": "disabled"})
        assert not result.from_cache
        # honoured the retry-after header, at the gate every worker passes
        assert len(slept) == 1 and slept[0] == pytest.approx(3.0, abs=0.25)
        assert gate.closures == 1
        assert cli.stats.http_429 == 1
        # the 429 refunded its general attempt — same discipline as the upstream-congestion 429s
        assert result.attempts == 1

    def test_500_backs_off_and_retries(self, tmp_path, monkeypatch) -> None:
        monkeypatch.setattr("src.client.time.sleep", lambda s: None)
        cli = _client(tmp_path, [
            _sdk_error(anthropic.InternalServerError, 500), DIRECT_BODY,
        ])
        result = cli.call(**CALL_KWARGS, thinking={"type": "disabled"})
        assert result.attempts == 2
        assert cli.stats.http_5xx == 1

    def test_timeout_stops_after_two_attempts(self, tmp_path, monkeypatch) -> None:
        monkeypatch.setattr("src.client.time.sleep", lambda s: None)
        request = httpx.Request("POST", "https://api.anthropic.com/v1/messages")
        cli = _client(tmp_path, [
            anthropic.APITimeoutError(request=request),
            anthropic.APITimeoutError(request=request),
            DIRECT_BODY,
        ])
        with pytest.raises(ClientError, match="timed out 2x"):
            cli.call(**CALL_KWARGS, thinking={"type": "disabled"})
        assert cli.stats.timeouts == 2

    def test_sdk_retries_are_disabled_in_the_constructor(self, tmp_path,
                                                         monkeypatch) -> None:
        """One retry policy, and it lives in the client — the SDK's default of 2
        (which retries timeouts too) would multiply wall-clock underneath ours."""
        seen: dict = {}

        class _Recorder:
            def __init__(self, **kwargs):
                seen.update(kwargs)
                self.messages = _FakeMessagesAPI([])

        monkeypatch.setattr(anthropic, "Anthropic", _Recorder)
        cli = AnthropicClient(cache_dir=tmp_path / "c", spec=_spec(),
                              api_key="sk-ant-TESTKEY-not-real")
        cli._sdk_client()
        assert seen["max_retries"] == 0


# =====================================================================================
# 6. key loading
# =====================================================================================
class TestAnthropicKeyLoading:
    def test_missing_key_fails_fast_naming_the_variable(self, tmp_path,
                                                        monkeypatch) -> None:
        monkeypatch.delenv(ANTHROPIC_ENV_VAR, raising=False)
        with pytest.raises(QuotaError, match=ANTHROPIC_ENV_VAR):
            load_anthropic_api_key(env_file=tmp_path / ".env")

    def test_empty_string_env_var_is_not_a_key(self, tmp_path, monkeypatch) -> None:
        """The SDK gives an empty ANTHROPIC_API_KEY its precedence slot and would
        authenticate with an empty key. Empty is checked, not just unset."""
        monkeypatch.setenv(ANTHROPIC_ENV_VAR, "")
        with pytest.raises(QuotaError, match="empty"):
            load_anthropic_api_key(env_file=tmp_path / ".env")

    def test_the_committed_placeholder_is_refused(self, tmp_path, monkeypatch) -> None:
        monkeypatch.delenv(ANTHROPIC_ENV_VAR, raising=False)
        env = tmp_path / ".env"
        env.write_text(f"{ANTHROPIC_ENV_VAR}=sk-ant-REPLACE_ME\n", encoding="utf-8")
        with pytest.raises(QuotaError, match="placeholder"):
            load_anthropic_api_key(env_file=env)

    def test_environment_beats_dotenv(self, tmp_path, monkeypatch) -> None:
        env = tmp_path / ".env"
        env.write_text(f"{ANTHROPIC_ENV_VAR}=sk-ant-from-file\n", encoding="utf-8")
        monkeypatch.setenv(ANTHROPIC_ENV_VAR, "sk-ant-from-env")
        assert load_anthropic_api_key(env_file=env) == "sk-ant-from-env"

    def test_dotenv_is_the_fallback(self, tmp_path, monkeypatch) -> None:
        monkeypatch.delenv(ANTHROPIC_ENV_VAR, raising=False)
        env = tmp_path / ".env"
        env.write_text(f"{ANTHROPIC_ENV_VAR}=sk-ant-from-file\n", encoding="utf-8")
        assert load_anthropic_api_key(env_file=env) == "sk-ant-from-file"

    def test_env_example_carries_the_placeholder_and_no_real_key(self) -> None:
        text = Path(".env.example").read_text(encoding="utf-8")
        assert f"{ANTHROPIC_ENV_VAR}=sk-ant-REPLACE_ME" in text
        assert "sk-ant-api" not in text


# =====================================================================================
# 7. parsing the anthropic shape
# =====================================================================================
class TestAnthropicParsing:
    def test_direct_fixture_parses_via_the_forced_tool_call(self) -> None:
        parsed = parse_response(DIRECT_BODY)
        assert parsed.ok and parsed.verdict == "not_mentioned"
        assert parsed.status == "tool_call"
        assert count_thinking_blocks(DIRECT_BODY) == 0
        assert reasoning_text(DIRECT_BODY) == ""

    def test_thinking_fixture_parses_with_the_prose_fallback_off(self) -> None:
        parsed = parse_response(THINKING_BODY, allow_content_regex=False)
        assert parsed.ok and parsed.verdict == "not_mentioned"
        assert count_thinking_blocks(THINKING_BODY) == 1
        assert "different quantity" in reasoning_text(THINKING_BODY)

    def test_extraction_helpers_dispatch_on_the_shape(self) -> None:
        assert finish_reason_of(DIRECT_BODY) == "tool_use"
        assert has_tool_call(DIRECT_BODY)
        assert content_text(DIRECT_BODY) == ""
        assert extract_provider(DIRECT_BODY) == "Anthropic"
        assert not was_truncated(DIRECT_BODY)

    def test_usage_maps_tokens_and_reports_no_reasoning_token_field(self) -> None:
        """Anthropic folds thinking into output_tokens; reasoning_tokens must be None
        (unreported), never 0 (which would read as 'did not think')."""
        usage = extract_usage(THINKING_BODY)
        assert usage["prompt_tokens"] == 1207
        assert usage["completion_tokens"] == 486
        assert usage["reasoning_tokens"] is None

    def test_cached_prompt_tokens_are_counted_as_prompt_tokens(self) -> None:
        """`input_tokens` alone is not the prompt size under prompt caching.

        The usage object below is the real one from the first subscription-route run
        (`20260814T211948Z_condA_effort_high`, item climatecheck:claim3657). Reading
        `input_tokens` alone gives 1 for a ~1,829-token prompt — a ~1,800x
        under-report that made the manifest's `tokens_in` read 3 for a 3-item run.
        """
        body = {
            "id": "msg_c", "type": "message", "role": "assistant",
            "model": "claude-sonnet-5", "content": [],
            "stop_reason": "tool_use", "stop_sequence": None,
            "usage": {
                "input_tokens": 1,
                "cache_creation_input_tokens": 0,
                "cache_read_input_tokens": 1828,
                "output_tokens": 118,
            },
        }
        usage = extract_usage(body)
        assert usage["prompt_tokens"] == 1829, "cached prompt tokens must be counted"
        assert usage["completion_tokens"] == 118
        assert usage["total_tokens"] == 1947

    def test_uncached_usage_is_unchanged_by_the_cache_aware_sum(self) -> None:
        """The fix must be a no-op when no cache fields are present."""
        body = {
            "id": "msg_u", "type": "message", "role": "assistant",
            "model": "claude-sonnet-5", "content": [],
            "stop_reason": "tool_use", "stop_sequence": None,
            "usage": {"input_tokens": 900, "output_tokens": 12},
        }
        usage = extract_usage(body)
        assert usage["prompt_tokens"] == 900
        assert usage["total_tokens"] == 912

    def test_refusal_gets_its_own_status_and_is_never_a_label(self) -> None:
        body = {
            "id": "msg_x", "type": "message", "role": "assistant",
            "model": "claude-sonnet-5", "content": [],
            "stop_reason": "refusal", "stop_sequence": None,
            "stop_details": None,  # may be null — branch on stop_reason only
            "usage": {"input_tokens": 10, "output_tokens": 0},
        }
        parsed = parse_response(body)
        assert not parsed.ok
        assert parsed.status == REFUSAL
        assert parsed.failure_kind == REFUSAL
        assert not parsed.is_truncation  # never retried as truncation
        assert parsed.status != PARSE_FAILURE  # not silently merged

    def test_refusal_with_partial_content_still_never_yields_a_verdict(self) -> None:
        body = {
            "id": "msg_x", "type": "message", "role": "assistant",
            "model": "claude-sonnet-5",
            "content": [
                {"type": "tool_use", "id": "t", "name": "submit_verdict",
                 "input": {"verdict": "supported"}},
            ],
            "stop_reason": "refusal", "stop_sequence": None,
            "stop_details": {"type": "refusal", "category": "cyber",
                             "explanation": None},
            "usage": {"input_tokens": 10, "output_tokens": 5},
        }
        parsed = parse_response(body)
        assert parsed.status == REFUSAL and not parsed.ok
        assert "cyber" in parsed.detail

    def test_max_tokens_with_no_tool_call_is_truncation_never_a_label(self) -> None:
        body = {
            "id": "msg_x", "type": "message", "role": "assistant",
            "model": "claude-sonnet-5",
            "content": [{"type": "thinking", "thinking": "", "signature": "s"}],
            "stop_reason": "max_tokens", "stop_sequence": None,
            "usage": {"input_tokens": 10, "output_tokens": 512},
        }
        parsed = parse_response(body, allow_content_regex=False)
        assert parsed.failure_kind == TRUNCATED
        assert parsed.is_truncation  # eligible for run.py's truncation retry

    def test_tool_call_that_landed_before_the_cut_still_counts(self) -> None:
        body = dict(THINKING_BODY, stop_reason="max_tokens")
        parsed = parse_response(body, allow_content_regex=False)
        assert parsed.ok and parsed.verdict == "not_mentioned"
        assert any("marginal" in w for w in parsed.warnings)

    def test_prose_on_a_thinking_arm_is_a_failure_not_a_label(self) -> None:
        """The thinking-arm rule travels to the new route: deliberation text never becomes a verdict."""
        body = {
            "id": "msg_x", "type": "message", "role": "assistant",
            "model": "claude-sonnet-5",
            "content": [
                {"type": "thinking", "thinking": "leaning not_mentioned",
                 "signature": "s"},
                {"type": "text", "text": "The candidate is not_mentioned."},
            ],
            "stop_reason": "end_turn", "stop_sequence": None,
            "usage": {"input_tokens": 10, "output_tokens": 50},
        }
        parsed = parse_response(body, allow_content_regex=False)
        assert not parsed.ok and parsed.status == PARSE_FAILURE

    def test_empty_display_omitted_thinking_still_counts_as_presence(self) -> None:
        body = {
            "id": "msg_x", "type": "message", "role": "assistant",
            "model": "claude-sonnet-5",
            "content": [
                {"type": "thinking", "thinking": "", "signature": "s"},
                {"type": "tool_use", "id": "t", "name": "submit_verdict",
                 "input": {"verdict": "supported"}},
            ],
            "stop_reason": "tool_use", "stop_sequence": None,
            "usage": {"input_tokens": 10, "output_tokens": 50},
        }
        assert count_thinking_blocks(body) == 1
        assert reasoning_text(body) == ""  # chars say nothing; presence does

    def test_wrong_tool_name_fails(self) -> None:
        body = {
            "id": "msg_x", "type": "message", "role": "assistant",
            "model": "claude-sonnet-5",
            "content": [{"type": "tool_use", "id": "t", "name": "other",
                         "input": {"verdict": "supported"}}],
            "stop_reason": "tool_use", "stop_sequence": None,
            "usage": {"input_tokens": 1, "output_tokens": 1},
        }
        parsed = parse_response(body)
        assert not parsed.ok and "submit_verdict" in parsed.detail

    def test_out_of_enum_verdict_fails(self) -> None:
        body = {
            "id": "msg_x", "type": "message", "role": "assistant",
            "model": "claude-sonnet-5",
            "content": [{"type": "tool_use", "id": "t", "name": "submit_verdict",
                         "input": {"verdict": "unsure"}}],
            "stop_reason": "tool_use", "stop_sequence": None,
            "usage": {"input_tokens": 1, "output_tokens": 1},
        }
        parsed = parse_response(body)
        assert not parsed.ok and "enum" in parsed.detail

    def test_openai_shaped_bodies_are_untouched_by_the_dispatch(self) -> None:
        real = json.loads(
            (FIXTURES / "response_tool_call.json").read_text(encoding="utf-8")
        )
        parsed = parse_response(real)
        assert parsed.ok and parsed.status == "tool_call"
        assert count_thinking_blocks(real) == 0
        assert extract_provider(real) == "Nvidia"

    # --- the agent loop can emit several tool_use blocks in one turn -----------------

    @staticmethod
    def _agent_loop_body() -> dict:
        """The real shape captured from `triviaplus:train:resp1857:sent00`, effort_xhigh.

        The Claude Code CLI leaked an unfilled `$PARAMETER_NAME` template twice, then
        the model corrected itself. Block order is verbatim from the cache entry.
        """
        return {
            "id": "msg_loop", "type": "message", "role": "assistant",
            "model": "claude-sonnet-5",
            "content": [
                {"type": "thinking", "thinking": "", "signature": "s"},
                {"type": "tool_use", "id": "t1", "name": "submit_verdict",
                 "input": {"$PARAMETER_NAME": {"verdict": "supported"}}},
                {"type": "tool_use", "id": "t2", "name": "submit_verdict",
                 "input": {"$PARAMETER_NAME": {"verdict": "supported"}}},
                {"type": "thinking", "thinking": "", "signature": "s"},
                {"type": "tool_use", "id": "t3", "name": "submit_verdict",
                 "input": {"verdict": "supported"}},
            ],
            "stop_reason": "tool_use", "stop_sequence": None,
            "usage": {"input_tokens": 5, "output_tokens": 966},
        }

    def test_the_last_resolved_tool_call_wins_not_the_first(self) -> None:
        """Reading the first block threw away a verdict the CLI had recovered.

        The malformed attempts and the correction are all named `submit_verdict`, so
        the tool name cannot separate them — only position and validity can.
        """
        parsed = parse_response(self._agent_loop_body(), allow_content_regex=False)
        assert parsed.ok, "the corrected block must be found"
        assert parsed.verdict == "supported"
        assert parsed.status == "tool_call"
        assert any("used the LAST that resolved" in w for w in parsed.warnings), (
            "a multi-block turn must be visible in the record, never silently repaired"
        )

    def test_a_single_tool_use_block_is_completely_unaffected(self) -> None:
        """The no-op guarantee: 3,918 of 3,919 cached responses take this path."""
        body = self._agent_loop_body()
        body["content"] = [body["content"][0], body["content"][4]]
        parsed = parse_response(body, allow_content_regex=False)
        assert parsed.ok and parsed.verdict == "supported"
        assert not any("LAST" in w for w in parsed.warnings), (
            "no multi-block warning may appear when the model answered once"
        )

    def test_when_no_block_resolves_the_first_ones_error_is_reported(self) -> None:
        """A genuine failure must still describe the model's own first attempt.

        Scanning backwards is a recovery mechanism, not a licence to re-word the
        diagnostic — and it must never invent a verdict out of the wrapper.
        """
        body = self._agent_loop_body()
        body["content"] = body["content"][:3]  # both malformed, no correction
        parsed = parse_response(body, allow_content_regex=False)
        assert not parsed.ok
        assert parsed.verdict is None
        assert "$PARAMETER_NAME" in parsed.detail

    def test_an_out_of_enum_last_block_does_not_beat_a_valid_earlier_one(self) -> None:
        """Last *that resolves* — not last unconditionally.

        Preferring the final block blindly would let a malformed retry overwrite a
        verdict the model had already stated correctly.
        """
        body = self._agent_loop_body()
        body["content"] = [
            {"type": "tool_use", "id": "t1", "name": "submit_verdict",
             "input": {"verdict": "contradicted"}},
            {"type": "tool_use", "id": "t2", "name": "submit_verdict",
             "input": {"$PARAMETER_NAME": {"verdict": "supported"}}},
        ]
        parsed = parse_response(body, allow_content_regex=False)
        assert parsed.ok and parsed.verdict == "contradicted"


# =====================================================================================
# 8. manifest and report
# =====================================================================================
class TestManifestAndReport:
    def _manifest(self, **overrides) -> RunManifest:
        base = dict(
            run_id="r", started_utc="t", prompt_condition="A",
            sub_condition="direct", items_path="i", items_sha256="x",
            prompt_sha256="y",
        )
        base.update(overrides)
        return RunManifest(**base)

    def test_none_sampling_is_valid_only_on_the_anthropic_route(self) -> None:
        good = self._manifest(temperature=None, top_p=None,
                              provider_api="anthropic")
        good.assert_ready_to_run()
        bad = self._manifest(temperature=None, top_p=None)
        with pytest.raises(ValueError, match="provider_api"):
            bad.assert_ready_to_run()

    def test_greedy_openrouter_manifests_are_unchanged(self) -> None:
        self._manifest().assert_ready_to_run()
        with pytest.raises(ValueError, match="deterministic"):
            self._manifest(temperature=1.0).assert_ready_to_run()

    def test_sonnet_tables_carry_the_sampled_decoding_footnote(self, tmp_path) -> None:
        from src.report import build_all_tables

        items = [
            {"item_id": f"climatecheck:test:claim{i:04d}:abs{i:07d}",
             "benchmark": "climatecheck", "domain": "scientific",
             "cluster_id": f"climatecheck:claim{i:04d}.0",
             "gold_3class": gold, "gold_binary": 0 if gold == "supported" else 1,
             "evidence_chars": 1500, "candidate_chars": 100,
             "strata": {"narrative_groups": ["0"]}, "sample_weight": 1.0}
            for i, gold in enumerate(
                ["supported", "contradicted", "not_mentioned"] * 4
            )
        ]
        items_path = tmp_path / "items.jsonl"
        items_path.write_text(
            "\n".join(json.dumps(i) for i in items) + "\n", encoding="utf-8"
        )
        run_id = "20260810T000000Z_condA_direct"
        predictions = [
            {"item_id": i["item_id"], "pred_3class": i["gold_3class"],
             "parse_status": "tool_call", "prompt_condition": "A",
             "sub_condition": "direct", "completion_tokens": 40,
             "model": "claude-sonnet-5"}
            for i in items
        ]
        predictions_path = tmp_path / f"predictions_{run_id}.jsonl"
        predictions_path.write_text(
            "\n".join(json.dumps(p) for p in predictions) + "\n", encoding="utf-8"
        )
        manifest_dir = tmp_path / "manifest"
        manifest_dir.mkdir()
        (manifest_dir / f"{run_id}.json").write_text(
            json.dumps({"run_id": run_id, "model_key": "claude-sonnet-5",
                        "model": "claude-sonnet-5"}),
            encoding="utf-8",
        )
        written = build_all_tables(
            items_path=items_path, predictions_path=predictions_path,
            tables_dir=tmp_path / "tables", manifest_dir=manifest_dir, resamples=5,
        )
        for name in ("T1", "T5", "T11"):
            text = written[name].read_text(encoding="utf-8")
            assert "**Sampled decoding.**" in text, name
            assert "anti-conservative" in text, name

    def test_nemotron_tables_carry_no_such_footnote(self, tmp_path) -> None:
        from src.report import _sampled_decoding_footnote

        run_id = "20260810T000001Z_condA_direct"
        predictions_path = tmp_path / f"predictions_{run_id}.jsonl"
        predictions_path.write_text(
            json.dumps({"item_id": "x", "pred_3class": "supported",
                        "model": "nemotron"}) + "\n",
            encoding="utf-8",
        )
        manifest_dir = tmp_path / "manifest"
        manifest_dir.mkdir()
        (manifest_dir / f"{run_id}.json").write_text(
            json.dumps({"model_key": "nemotron"}), encoding="utf-8"
        )
        assert _sampled_decoding_footnote(predictions_path, manifest_dir) is None

    @staticmethod
    def _footnote_for(tmp_path, model_key: str, reasoning_chars: int) -> str:
        """Build a one-row run under ``model_key`` and return its sampling-variance footnote."""
        from src.report import _sampled_decoding_footnote

        run_id = "20260819T000000Z_condA_effort_high"
        predictions_path = tmp_path / f"predictions_{run_id}.jsonl"
        predictions_path.write_text(
            json.dumps({"item_id": "x", "pred_3class": "supported",
                        "model": model_key, "reasoning_chars": reasoning_chars}) + "\n",
            encoding="utf-8",
        )
        manifest_dir = tmp_path / "manifest"
        manifest_dir.mkdir()
        (manifest_dir / f"{run_id}.json").write_text(
            json.dumps({"model_key": model_key}), encoding="utf-8"
        )
        footnote = _sampled_decoding_footnote(predictions_path, manifest_dir)
        assert footnote is not None
        return footnote

    @pytest.mark.parametrize("model_key", ["claude-sonnet-5-cc", "claude-opus-5-cc",
                                       "claude-sonnet-5-5-cc", "claude-opus-5-5-cc"])
    def test_a_run_with_no_reasoning_text_never_claims_summarized_thinking(
        self, tmp_path, model_key: str
    ) -> None:
        """The subscription CLI route returns thinking blocks but no thinking text.

        Asserting "summarized thinking" there would describe a measurement the
        predictions do not contain: every row of a CLI run carries
        ``reasoning_chars: 0``.
        """
        footnote = self._footnote_for(tmp_path, model_key, reasoning_chars=0)
        # The false claim, not the bare word.
        assert "measure Anthropic's *summarized* thinking" not in footnote
        assert "Reasoning lengths from this run" not in footnote
        assert "no reasoning text at all" in footnote
        assert "without returning what it thought." in footnote
        assert "Nemotron" not in footnote
        # The sampling half of the caveat is the true half and must survive untouched.
        assert "**Sampled decoding.**" in footnote
        assert "anti-conservative" in footnote
        # The route, not just the model, is named — the two differ in what they send.
        assert "subscription CLI" in footnote

    def test_a_run_that_DOES_carry_reasoning_text_keeps_the_D33_wording(
        self, tmp_path
    ) -> None:
        """The clause is keyed on the data, so a transport that returns summaries keeps
        it with no edit to the route list — there is no route list."""
        footnote = self._footnote_for(
            tmp_path, "claude-sonnet-5", reasoning_chars=1234
        )
        assert "summarized" in footnote
        assert "not a verbatim chain" in footnote
        assert "no reasoning text at all" not in footnote


# =====================================================================================
# 9. probes
# =====================================================================================
class TestProbeAdaptations:
    def test_thinking_blocks_are_a_detection_signal(self) -> None:
        from src.probe_thinking import ArmResult

        detected = ArmResult(arm="a", control="c", request="r")
        detected.thinking_blocks.append(1)
        assert detected.thinking_detected

        silent = ArmResult(arm="a", control="c", request="r")
        silent.thinking_blocks.append(0)
        assert not silent.thinking_detected

    def test_openrouter_reasoning_tokens_still_decide_alone(self) -> None:
        from src.probe_thinking import ArmResult

        result = ArmResult(arm="a", control="c", request="r")
        result.reasoning_tokens.append(591)
        assert result.thinking_detected

    def test_stability_probe_refuses_a_greedy_model(self) -> None:
        from src.probe_stability import probe_stability

        with pytest.raises(SystemExit, match="greedy"):
            probe_stability(
                model_key="nemotron", sub_condition="direct", items=[],
                repeats=2, condition="A", cache_dir=Path("cache"),
            )

    def test_stability_probe_reports_aggregates_only(self, tmp_path,
                                                     monkeypatch) -> None:
        """Counts and rates, no source text — the report must be committable."""
        from src import probe_stability as ps
        from src.client import CallResult

        evidence = "SECRET-EVIDENCE-TEXT-MUST-NOT-APPEAR"
        items = [
            {"item_id": f"climatecheck:test:claim{i:04d}:abs{i:07d}",
             "benchmark": "climatecheck", "gold_3class": "supported",
             "evidence": evidence, "candidate": "SECRET-CANDIDATE", "query": None}
            for i in range(2)
        ]
        monkeypatch.setattr(ps, "hydrate", lambda x: x)
        bodies = iter([
            DIRECT_BODY, DIRECT_BODY,   # item 1: stable
            DIRECT_BODY,                # item 2 call 1
            {**DIRECT_BODY, "content": [
                {"type": "tool_use", "id": "t", "name": "submit_verdict",
                 "input": {"verdict": "supported"}}]},  # item 2 call 2: flip
        ])
        monkeypatch.setattr(
            ps.AnthropicClient if hasattr(ps, "AnthropicClient") else AnthropicClient,
            "call",
            lambda self, **kw: CallResult(kw["item_id"], "k", next(bodies),
                                          from_cache=False),
        )
        report = ps.probe_stability(
            model_key="claude-sonnet-5", sub_condition="direct", items=items,
            repeats=2, condition="A", cache_dir=tmp_path,
        )
        assert report.flip_rate == 0.5
        blob = json.dumps(
            {"items": report.items, "conclusion": report.conclusion}
        )
        assert "SECRET" not in blob