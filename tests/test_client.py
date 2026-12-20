"""OpenRouter client and runner.

**No network calls.** `requests.post` is monkeypatched throughout, and the response
fixture under `tests/fixtures/` is a real cached response from the 40-item smoke test
of 2026-08-02 — it carries no key, no request headers and no benchmark source text.
"""

from __future__ import annotations

import json
from collections import Counter
from pathlib import Path
from typing import Any

import pytest

from src import client as client_mod
from src import run as run_mod
from src.client import (
    CHAT_ENDPOINT,
    ClientError,
    DailyQuotaExhausted,
    FatalAPIError,
    OpenRouterClient,
)
from src.parse import parse_response

FIXTURES = Path(__file__).parent / "fixtures"
REAL_RESPONSE = json.loads((FIXTURES / "response_tool_call.json").read_text(encoding="utf-8"))

MESSAGES = [{"role": "system", "content": "sys"}, {"role": "user", "content": "usr"}]
CALL_KWARGS: dict[str, Any] = {
    "item_id": "climatecheck:test:claim0001:abs0000001",
    "messages": MESSAGES,
    "prompt_condition": "A",
    "sub_condition": "direct",
    "prompt_sha256": "deadbeef" * 8,
}


class FakeResponse:
    def __init__(self, status: int, payload: Any = None, text: str = "") -> None:
        self.status_code = status
        self._payload = payload if payload is not None else REAL_RESPONSE
        self.text = text or "fake body"

    @property
    def ok(self) -> bool:
        return 200 <= self.status_code < 300

    def json(self) -> Any:
        if isinstance(self._payload, Exception):
            raise self._payload
        return self._payload


@pytest.fixture
def no_sleep(monkeypatch):
    monkeypatch.setattr(client_mod.time, "sleep", lambda _s: None)


@pytest.fixture
def cli(tmp_path: Path) -> OpenRouterClient:
    return OpenRouterClient(cache_dir=tmp_path / "cache", api_key="sk-or-test-key",
                            min_interval_s=0.0)


def _patch_post(monkeypatch, responses: list[FakeResponse]) -> list[dict[str, Any]]:
    """Record every request that would have been sent."""
    import requests

    seen: list[dict[str, Any]] = []
    queue = list(responses)

    def fake_post(url, headers=None, json=None, timeout=None):  # noqa: A002, ANN001
        seen.append({"url": url, "headers": headers, "body": json})
        return queue.pop(0) if queue else FakeResponse(200)

    monkeypatch.setattr(requests, "post", fake_post)
    return seen


# =================================================================================
# the request body
# =================================================================================
class TestRequestBody:
    def test_only_the_supported_parameters_are_sent(self, cli) -> None:
        body = cli.build_request(messages=MESSAGES, max_tokens=512,
                                 reasoning={"enabled": False})
        assert set(body) == {
            "model", "messages", "temperature", "top_p", "seed", "max_tokens",
            "reasoning", "tools", "tool_choice", "usage", "provider",
        }

    def test_response_format_is_never_sent(self, cli) -> None:
        """The free endpoint drops it silently with require_parameters=false."""
        body = cli.build_request(messages=MESSAGES, max_tokens=512,
                                 reasoning={"enabled": False})
        assert "response_format" not in body
        assert "structured_outputs" not in body
        assert "response_format" not in json.dumps(body)

    def test_banned_parameters_are_an_assertion_not_a_convention(self, cli, monkeypatch) -> None:
        monkeypatch.setattr(client_mod, "_BANNED_PARAMS", frozenset({"seed"}))
        with pytest.raises(ClientError, match="unsupported parameter"):
            cli.build_request(messages=MESSAGES, max_tokens=512,
                              reasoning={"enabled": False})

    def test_decoding_is_deterministic(self, cli) -> None:
        body = cli.build_request(messages=MESSAGES, max_tokens=512,
                                 reasoning={"enabled": False})
        assert body["temperature"] == 0
        assert body["top_p"] == 1
        assert body["seed"] == 20260731

    def test_provider_is_pinned_with_fallbacks_off(self, cli) -> None:
        body = cli.build_request(messages=MESSAGES, max_tokens=512,
                                 reasoning={"enabled": False})
        assert body["provider"] == {
            "order": ["nvidia"], "allow_fallbacks": False, "require_parameters": True,
        }

    def test_forced_tool_choice_and_enum(self, cli) -> None:
        body = cli.build_request(messages=MESSAGES, max_tokens=512,
                                 reasoning={"enabled": False})
        assert body["tool_choice"]["function"]["name"] == "submit_verdict"
        params = body["tools"][0]["function"]["parameters"]
        assert params["properties"]["verdict"]["enum"] == [
            "supported", "contradicted", "not_mentioned"
        ]
        assert params["additionalProperties"] is False
        assert params["required"] == ["verdict"]

    def test_no_abstention_in_the_enum(self, cli) -> None:
        enum = client_mod.VERDICT_TOOL["function"]["parameters"]["properties"]["verdict"]["enum"]
        assert "unsure" not in enum and "abstain" not in enum and len(enum) == 3

    def test_request_goes_to_the_chat_completions_endpoint(self, cli, monkeypatch) -> None:
        seen = _patch_post(monkeypatch, [FakeResponse(200)])
        cli.call(**CALL_KWARGS)
        assert seen[0]["url"] == CHAT_ENDPOINT


# =================================================================================
# secrets
# =================================================================================
class TestSecrets:
    def test_key_is_sent_but_never_cached(self, cli, monkeypatch, tmp_path) -> None:
        seen = _patch_post(monkeypatch, [FakeResponse(200)])
        cli.call(**CALL_KWARGS)
        assert seen[0]["headers"]["Authorization"] == "Bearer sk-or-test-key"

        cached = list((tmp_path / "cache").rglob("*.json"))
        assert cached, "response should have been cached"
        for path in cached:
            text = path.read_text(encoding="utf-8")
            assert "sk-or-test-key" not in text
            assert "Authorization" not in text
            assert "Bearer" not in text

    def test_401_message_redacts_the_key(self, cli, monkeypatch) -> None:
        _patch_post(monkeypatch, [FakeResponse(401, text="unauthorized")])
        with pytest.raises(FatalAPIError) as exc:
            cli.call(**CALL_KWARGS)
        assert "sk-or-test-key" not in str(exc.value)
        assert "sk-or-te" in str(exc.value)

    def test_constructing_a_client_needs_no_key(self, tmp_path) -> None:
        OpenRouterClient(cache_dir=tmp_path / "c")   # must not raise


# =================================================================================
# error handling — the error-code table: one response per status
# =================================================================================
class TestErrorHandling:
    def test_401_is_never_retried(self, cli, monkeypatch) -> None:
        seen = _patch_post(monkeypatch, [FakeResponse(401), FakeResponse(200)])
        with pytest.raises(FatalAPIError):
            cli.call(**CALL_KWARGS)
        assert len(seen) == 1

    def test_402_is_never_retried(self, cli, monkeypatch) -> None:
        seen = _patch_post(monkeypatch, [FakeResponse(402), FakeResponse(200)])
        with pytest.raises(FatalAPIError, match="402"):
            cli.call(**CALL_KWARGS)
        assert len(seen) == 1

    def test_429_backs_off_then_succeeds(self, cli, monkeypatch, no_sleep) -> None:
        seen = _patch_post(monkeypatch,
                           [FakeResponse(429), FakeResponse(429), FakeResponse(200)])
        result = cli.call(**CALL_KWARGS)
        assert len(seen) == 3
        assert result.attempts == 3
        assert cli.stats.http_429 == 2
        assert cli.stats.retries == 2

    def test_sustained_429_is_treated_as_the_daily_cap(self, cli, monkeypatch, no_sleep) -> None:
        """Sleep to the reset rather than burning retries.

        The message says "account-level 429s", because a second 429 class exists:
        a busy *provider* pool, which must not stop the run. `FakeResponse`'s default
        body carries no upstream marker, so this is still the account-cap path —
        see `TestUpstreamCongestionVsDailyCap` in `test_models_and_thinking.py`.
        """
        _patch_post(monkeypatch, [FakeResponse(429) for _ in range(6)])
        with pytest.raises(DailyQuotaExhausted, match="consecutive account-level 429s"):
            cli.call(**CALL_KWARGS)

    def test_5xx_backs_off_then_succeeds(self, cli, monkeypatch, no_sleep) -> None:
        seen = _patch_post(monkeypatch, [FakeResponse(503), FakeResponse(200)])
        cli.call(**CALL_KWARGS)
        assert len(seen) == 2
        assert cli.stats.http_5xx == 1

    def test_gives_up_after_max_attempts(self, tmp_path, monkeypatch, no_sleep) -> None:
        cli = OpenRouterClient(cache_dir=tmp_path / "c", api_key="k",
                               min_interval_s=0.0, max_attempts=3)
        seen = _patch_post(monkeypatch, [FakeResponse(500) for _ in range(5)])
        with pytest.raises(ClientError, match="giving up"):
            cli.call(**CALL_KWARGS)
        assert len(seen) == 3

    def test_malformed_json_is_retried(self, cli, monkeypatch, no_sleep) -> None:
        bad = FakeResponse(200, payload=json.JSONDecodeError("bad", "", 0))
        seen = _patch_post(monkeypatch, [bad, FakeResponse(200)])
        cli.call(**CALL_KWARGS)
        assert len(seen) == 2

    def test_4xx_other_than_401_402_429_fails_immediately(self, cli, monkeypatch) -> None:
        _patch_post(monkeypatch, [FakeResponse(400, text="bad request")])
        with pytest.raises(ClientError, match="400"):
            cli.call(**CALL_KWARGS)


class TestUpstreamPassthroughUnderA4xx:
    """A 404 can be a provider failure relayed under a 404 wrapper.

    Observed live mid-run, on a model id that served 259 calls in that same
    run: `{"error":{"message":"Provider returned error","code":404,
    "metadata":{"raw":"","provider_name":"..."}}}`. Without a branch for it the client
    raised on the first attempt with no retry; `run.py` recorded a per-item parse_failure
    and continued, losing 41 of 300 items (13.7%) while the run reported success.
    """

    BODY = ('{"error":{"message":"Provider returned error","code":404,'
            '"metadata":{"raw":"","provider_name":"Nvidia"}}}')

    def test_is_retried_not_fatal(self, cli, monkeypatch, no_sleep) -> None:
        seen = _patch_post(monkeypatch,
                           [FakeResponse(404, text=self.BODY), FakeResponse(200)])
        result = cli.call(**CALL_KWARGS)
        assert len(seen) == 2, "an upstream passthrough must be retried"
        assert result.body == REAL_RESPONSE
        assert cli.stats.upstream_errors == 1

    def test_is_never_cached(self, cli, monkeypatch, tmp_path, no_sleep) -> None:
        _patch_post(monkeypatch,
                    [FakeResponse(404, text=self.BODY), FakeResponse(200)])
        cli.call(**CALL_KWARGS)
        for path in (tmp_path / "cache").rglob("*.json"):
            stored = json.loads(path.read_text(encoding="utf-8"))
            assert not stored["response"].get("error")

    def test_persistent_passthrough_eventually_gives_up(
        self, cli, monkeypatch, no_sleep
    ) -> None:
        _patch_post(monkeypatch,
                    [FakeResponse(404, text=self.BODY) for _ in range(6)])
        with pytest.raises(ClientError, match="giving up"):
            cli.call(**CALL_KWARGS)

    def test_a_bare_404_stays_fatal(self, cli, monkeypatch) -> None:
        """A wrong or retired model id must still fail loudly on the first attempt —
        retrying a configuration error five times only delays the diagnosis."""
        seen = _patch_post(monkeypatch,
                           [FakeResponse(404, text="Not Found"), FakeResponse(200)])
        with pytest.raises(ClientError, match="404"):
            cli.call(**CALL_KWARGS)
        assert len(seen) == 1

    def test_a_bare_400_stays_fatal(self, cli, monkeypatch) -> None:
        seen = _patch_post(monkeypatch,
                           [FakeResponse(400, text="bad request"), FakeResponse(200)])
        with pytest.raises(ClientError, match="400"):
            cli.call(**CALL_KWARGS)
        assert len(seen) == 1

    def test_marker_detection(self) -> None:
        from src.client import _is_upstream_passthrough

        assert _is_upstream_passthrough(self.BODY)
        assert _is_upstream_passthrough('{"error":{"message":"Provider returned error"}}')
        assert not _is_upstream_passthrough("Not Found")
        assert not _is_upstream_passthrough('{"error":{"message":"no such model"}}')


# =================================================================================
# cache
# =================================================================================
class TestCache:
    def test_key_is_deterministic(self, cli) -> None:
        a = cli.cache_key(item_id="i", prompt_condition="A", sub_condition="direct",
                          prompt_sha256="h")
        b = cli.cache_key(item_id="i", prompt_condition="A", sub_condition="direct",
                          prompt_sha256="h")
        assert a == b and len(a) == 64

    @pytest.mark.parametrize("field,value", [
        ("item_id", "other"), ("prompt_condition", "B"),
        ("sub_condition", "reasoning_high"), ("prompt_sha256", "different"),
    ])
    def test_every_component_busts_the_key(self, cli, field, value) -> None:
        base = dict(item_id="i", prompt_condition="A", sub_condition="direct",
                    prompt_sha256="h")
        assert cli.cache_key(**base) != cli.cache_key(**(base | {field: value}))

    def test_model_and_provider_bust_the_key(self, tmp_path) -> None:
        base = dict(item_id="i", prompt_condition="A", sub_condition="direct",
                    prompt_sha256="h")
        a = OpenRouterClient(cache_dir=tmp_path / "c", api_key="k").cache_key(**base)
        b = OpenRouterClient(cache_dir=tmp_path / "c", api_key="k",
                             model="other/model").cache_key(**base)
        c = OpenRouterClient(cache_dir=tmp_path / "c", api_key="k",
                             provider="deepinfra").cache_key(**base)
        assert len({a, b, c}) == 3

    def test_a_cached_key_is_never_re_called(self, cli, monkeypatch) -> None:
        seen = _patch_post(monkeypatch, [FakeResponse(200)])
        first = cli.call(**CALL_KWARGS)
        second = cli.call(**CALL_KWARGS)
        assert len(seen) == 1, "second call must come from cache"
        assert not first.from_cache and second.from_cache
        assert second.body == first.body
        assert cli.stats.calls == 1 and cli.stats.cached == 1

    def test_full_raw_body_is_persisted(self, cli, monkeypatch, tmp_path) -> None:
        _patch_post(monkeypatch, [FakeResponse(200)])
        cli.call(**CALL_KWARGS)
        path = next((tmp_path / "cache").rglob("*.json"))
        stored = json.loads(path.read_text(encoding="utf-8"))
        assert stored["response"] == REAL_RESPONSE
        assert stored["response"]["usage"]["prompt_tokens"] == 1160

    def test_cache_survives_a_new_client_instance(self, tmp_path, monkeypatch) -> None:
        seen = _patch_post(monkeypatch, [FakeResponse(200)])
        OpenRouterClient(cache_dir=tmp_path / "c", api_key="k",
                         min_interval_s=0.0).call(**CALL_KWARGS)
        result = OpenRouterClient(cache_dir=tmp_path / "c", api_key="k",
                                  min_interval_s=0.0).call(**CALL_KWARGS)
        assert result.from_cache and len(seen) == 1

    def test_corrupt_cache_entry_is_re_called_not_crashed(self, cli, monkeypatch, tmp_path) -> None:
        seen = _patch_post(monkeypatch, [FakeResponse(200), FakeResponse(200)])
        cli.call(**CALL_KWARGS)
        next((tmp_path / "cache").rglob("*.json")).write_text("{{{", encoding="utf-8")
        cli.call(**CALL_KWARGS)
        assert len(seen) == 2


class TestDerivedTimeout:
    """A flat timeout cannot serve both sub-conditions."""

    def test_scales_with_max_tokens(self, cli) -> None:
        """Above the floor the derivation still orders by budget.

        512 and 1024 both land on `_MIN_TIMEOUT_S`, so they are equal rather than
        ordered — the floor is doing its job there, not the formula.
        """
        assert cli.timeout_for(65536) > cli.timeout_for(16384) > cli.timeout_for(1024)
        assert cli.timeout_for(1024) == cli.timeout_for(512) == client_mod._MIN_TIMEOUT_S

    def test_direct_stays_tight(self, cli) -> None:
        """2,861 direct calls in the census, so it must not inherit a reasoning budget.

        The band is 150-300 s because of the floor: the formula alone derives 103 s, only
        2x margin over the slowest `direct` call actually observed (51.5 s over 560
        calls), because the formula scales with *output* size and `direct` is bound by
        its *input*. The point is that
        `direct` stays far below the reasoning arms, and 180 s is still 1/8th of
        `reasoning_high`.
        """
        assert 150 <= cli.timeout_for(512) <= 300
        assert cli.timeout_for(512) < cli.timeout_for(16384) / 5

    def test_direct_clears_the_slowest_call_ever_observed(self, cli) -> None:
        """51.5 s was the worst of 560 `direct` calls; a timeout there costs an item."""
        assert cli.timeout_for(512) >= 51.5 * 3

    def test_reasoning_high_gets_room(self, cli) -> None:
        """16384 tok at the measured 24.3 tok/s is ~11 min; the budget doubles that."""
        assert cli.timeout_for(16384) > 11 * 60

    def test_rate_carries_a_safety_margin_under_the_measurement(self) -> None:
        """Measured 24.3-29.8 tok/s; the constant is half the slowest, on purpose."""
        assert client_mod._ASSUMED_TOKENS_PER_S <= 24.3 / 2

    def test_explicit_timeout_overrides_the_derivation(self, tmp_path) -> None:
        cli = OpenRouterClient(cache_dir=tmp_path / "c", api_key="k", timeout=42.0)
        assert cli.timeout_for(512) == 42.0 == cli.timeout_for(16384)

    def test_derived_value_is_actually_passed_to_requests(self, cli, monkeypatch) -> None:
        import requests

        seen: list[float] = []

        def fake_post(url, headers=None, json=None, timeout=None):  # noqa: A002, ANN001
            seen.append(timeout)
            return FakeResponse(200)

        monkeypatch.setattr(requests, "post", fake_post)
        cli.call(**(CALL_KWARGS | {"max_tokens": 16384}))
        assert seen[0] == cli.timeout_for(16384)
        assert seen[0] > 500


class TestTimeoutRetryCap:
    """Every attempt reached the API and was billed — bound the damage."""

    @staticmethod
    def _timeout_post(monkeypatch, n_timeouts: int) -> list[int]:
        import requests

        calls: list[int] = []

        def fake_post(url, headers=None, json=None, timeout=None):  # noqa: A002, ANN001
            calls.append(1)
            if len(calls) <= n_timeouts:
                raise requests.Timeout("read timed out")
            return FakeResponse(200)

        monkeypatch.setattr(requests, "post", fake_post)
        return calls

    def test_gives_up_after_two_attempts(self, cli, monkeypatch, no_sleep) -> None:
        calls = self._timeout_post(monkeypatch, 99)
        with pytest.raises(ClientError, match="timed out"):
            cli.call(**CALL_KWARGS)
        assert len(calls) == 2, "must not burn all 5 attempts on a timeout"
        assert cli.stats.timeouts == 2

    def test_one_timeout_then_success_still_works(self, cli, monkeypatch, no_sleep) -> None:
        calls = self._timeout_post(monkeypatch, 1)
        result = cli.call(**CALL_KWARGS)
        assert len(calls) == 2
        assert result.attempts == 2
        assert cli.stats.timeouts == 1

    def test_error_names_the_budget_and_the_quota_cost(self, cli, monkeypatch, no_sleep) -> None:
        self._timeout_post(monkeypatch, 99)
        with pytest.raises(ClientError) as exc:
            cli.call(**(CALL_KWARGS | {"max_tokens": 16384}))
        assert "max_tokens=16384" in str(exc.value)
        assert "quota" in str(exc.value)

    def test_ordinary_network_errors_still_get_five_attempts(self, cli, monkeypatch, no_sleep) -> None:
        """A blip often succeeds on retry; a timeout usually does not."""
        import requests

        calls: list[int] = []

        def fake_post(url, headers=None, json=None, timeout=None):  # noqa: A002, ANN001
            calls.append(1)
            raise requests.ConnectionError("connection reset")

        monkeypatch.setattr(requests, "post", fake_post)
        with pytest.raises(ClientError, match="giving up"):
            cli.call(**CALL_KWARGS)
        assert len(calls) == 5

    def test_timeouts_are_counted_separately_from_retries(self, cli, monkeypatch, no_sleep) -> None:
        self._timeout_post(monkeypatch, 1)
        cli.call(**CALL_KWARGS)
        assert cli.stats.timeouts == 1


class TestUpstreamErrorInA200:
    """OpenRouter returns HTTP 200 with an `error` object when the provider fails.

    Observed live: `{"code": 502, "message": "Upstream error from Nvidia:
    ResourceExhausted: Worker local total request limit reached (44/32)"}` arriving with
    a 200 status. Status-code inspection alone reads that as success.
    """

    UPSTREAM = {"error": {"code": 502, "message":
                          "Upstream error from Nvidia: ResourceExhausted: "
                          "Worker local total request limit reached (44/32)"}}

    def test_is_retried_not_accepted(self, cli, monkeypatch, no_sleep) -> None:
        seen = _patch_post(monkeypatch, [
            FakeResponse(200, payload=self.UPSTREAM), FakeResponse(200),
        ])
        result = cli.call(**CALL_KWARGS)
        assert len(seen) == 2, "a 200-with-error must be retried"
        assert result.body == REAL_RESPONSE
        assert cli.stats.upstream_errors == 1

    def test_is_never_cached(self, cli, monkeypatch, tmp_path, no_sleep) -> None:
        """A cached failure is served forever and never retries — the real damage."""
        _patch_post(monkeypatch, [
            FakeResponse(200, payload=self.UPSTREAM), FakeResponse(200),
        ])
        cli.call(**CALL_KWARGS)
        for path in (tmp_path / "cache").rglob("*.json"):
            stored = json.loads(path.read_text(encoding="utf-8"))
            assert not stored["response"].get("error"), \
                "an upstream error must never reach the cache"

    def test_persistent_upstream_error_eventually_gives_up(self, cli, monkeypatch, no_sleep) -> None:
        _patch_post(monkeypatch, [FakeResponse(200, payload=self.UPSTREAM)
                                  for _ in range(6)])
        with pytest.raises(ClientError, match="giving up"):
            cli.call(**CALL_KWARGS)
        assert cli.stats.upstream_errors == 5

    def test_does_not_count_as_a_successful_call(self, cli, monkeypatch, no_sleep) -> None:
        _patch_post(monkeypatch, [
            FakeResponse(200, payload=self.UPSTREAM), FakeResponse(200),
        ])
        cli.call(**CALL_KWARGS)
        assert cli.stats.calls == 1, "only the successful attempt counts"

    def test_parser_still_flags_one_that_slips_through(self) -> None:
        assert parse_response(self.UPSTREAM).is_parse_failure


class TestCacheDecodeGuard:
    """The cache key omits the decoding params, so the entry's own record is checked."""

    def test_same_decoding_serves_from_cache(self, cli, monkeypatch) -> None:
        seen = _patch_post(monkeypatch, [FakeResponse(200)])
        cli.call(**CALL_KWARGS)
        assert cli.call(**CALL_KWARGS).from_cache
        assert len(seen) == 1

    def test_changed_max_tokens_forces_a_re_call(self, cli, monkeypatch) -> None:
        seen = _patch_post(monkeypatch, [FakeResponse(200), FakeResponse(200)])
        cli.call(**(CALL_KWARGS | {"max_tokens": 4096}))
        result = cli.call(**(CALL_KWARGS | {"max_tokens": 16384}))
        assert len(seen) == 2, "must not serve an answer made under the old ceiling"
        assert not result.from_cache

    def test_changed_reasoning_forces_a_re_call(self, cli, monkeypatch) -> None:
        seen = _patch_post(monkeypatch, [FakeResponse(200), FakeResponse(200)])
        cli.call(**(CALL_KWARGS | {"reasoning": {"enabled": False}}))
        cli.call(**(CALL_KWARGS | {"reasoning": {"effort": "high"}}))
        assert len(seen) == 2

    def test_cache_key_itself_is_unchanged(self, cli) -> None:
        """The key composition is as specified; nothing deviates from it."""
        import hashlib

        expected = hashlib.sha256("\x00".join([
            cli.model, cli.provider, "A", "direct",
            CALL_KWARGS["item_id"], CALL_KWARGS["prompt_sha256"],
        ]).encode("utf-8")).hexdigest()
        assert cli.cache_key(
            item_id=CALL_KWARGS["item_id"], prompt_condition="A",
            sub_condition="direct", prompt_sha256=CALL_KWARGS["prompt_sha256"],
        ) == expected

    def test_legacy_entry_without_max_tokens_is_still_served(self, cli, monkeypatch, tmp_path) -> None:
        """Re-calling every pre-existing entry would burn quota for no new information."""
        seen = _patch_post(monkeypatch, [FakeResponse(200)])
        cli.call(**CALL_KWARGS)
        path = next((tmp_path / "cache").rglob("*.json"))
        stored = json.loads(path.read_text(encoding="utf-8"))
        del stored["max_tokens"], stored["reasoning"]
        path.write_text(json.dumps(stored), encoding="utf-8")
        assert cli.call(**CALL_KWARGS).from_cache
        assert len(seen) == 1

    def test_elapsed_is_persisted_for_future_throughput_questions(self, cli, monkeypatch, tmp_path) -> None:
        _patch_post(monkeypatch, [FakeResponse(200)])
        cli.call(**(CALL_KWARGS | {"max_tokens": 16384}))
        stored = json.loads(next((tmp_path / "cache").rglob("*.json")).read_text(encoding="utf-8"))
        assert "elapsed_s" in stored and stored["elapsed_s"] >= 0
        assert stored["timeout_s"] == pytest.approx(cli.timeout_for(16384), abs=0.1)


class TestPacingAndBudget:
    def test_daily_budget_stops_the_run(self, tmp_path, monkeypatch) -> None:
        cli = OpenRouterClient(cache_dir=tmp_path / "c", api_key="k",
                               min_interval_s=0.0, daily_budget=2)
        _patch_post(monkeypatch, [FakeResponse(200) for _ in range(5)])
        for i in range(2):
            cli.call(**(CALL_KWARGS | {"item_id": f"item{i}"}))
        with pytest.raises(DailyQuotaExhausted, match="budget"):
            cli.call(**(CALL_KWARGS | {"item_id": "item2"}))

    def test_cached_reads_do_not_consume_budget(self, tmp_path, monkeypatch) -> None:
        cli = OpenRouterClient(cache_dir=tmp_path / "c", api_key="k",
                               min_interval_s=0.0, daily_budget=1)
        _patch_post(monkeypatch, [FakeResponse(200)])
        cli.call(**CALL_KWARGS)
        for _ in range(5):
            assert cli.call(**CALL_KWARGS).from_cache

    def test_provider_check_is_case_insensitive(self, cli) -> None:
        """We pin the slug `nvidia`; responses report the display name `Nvidia`."""
        cli.stats.providers = {"Nvidia"}
        cli.assert_provider_constant()
        cli.stats.providers = {"Nvidia", "DeepInfra"}
        with pytest.raises(ClientError, match="not constant"):
            cli.assert_provider_constant()


# =================================================================================
# the fixture parses, end to end
# =================================================================================
class TestRealResponseParses:
    def test_real_smoke_test_response_parses(self) -> None:
        result = parse_response(REAL_RESPONSE)
        assert result.verdict == "not_mentioned"
        assert result.status == "tool_call"

    def test_real_response_shows_reasoning_disabled(self) -> None:
        from src.parse import extract_usage, reasoning_text

        assert reasoning_text(REAL_RESPONSE) == ""
        assert extract_usage(REAL_RESPONSE)["reasoning_tokens"] == 0

    def test_free_tier_billed_zero(self) -> None:
        assert REAL_RESPONSE["usage"]["cost"] == 0

    def test_fixture_carries_no_secret_and_no_source_text(self) -> None:
        text = (FIXTURES / "response_tool_call.json").read_text(encoding="utf-8")
        assert "sk-or" not in text
        assert "Authorization" not in text
        assert len(text) < 4000, "a response body should be small; source text would bloat it"


# =================================================================================
# runner
# =================================================================================
class TestStratifiedSubsample:
    ITEMS = [
        {"item_id": f"{b}:{g}:{i}", "benchmark": b, "gold_3class": g}
        for b in ("climatecheck", "triviaplus")
        for g in ("supported", "contradicted", "not_mentioned")
        for i in range(100)
    ]

    def test_takes_exactly_n(self) -> None:
        assert len(run_mod.stratified_subsample(self.ITEMS, 40)) == 40

    def test_spreads_across_both_benchmarks(self) -> None:
        picked = run_mod.stratified_subsample(self.ITEMS, 40)
        counts = Counter(i["benchmark"] for i in picked)
        assert min(counts.values()) >= 19, "roughly 20 per benchmark"

    def test_spreads_across_gold_classes(self) -> None:
        """Gate 4's 3x3 matrix is uninformative if one class dominates."""
        picked = run_mod.stratified_subsample(self.ITEMS, 40)
        counts = Counter(i["gold_3class"] for i in picked)
        assert max(counts.values()) - min(counts.values()) <= 1

    def test_deterministic_under_the_seed(self) -> None:
        a = run_mod.stratified_subsample(self.ITEMS, 40)
        b = run_mod.stratified_subsample(self.ITEMS, 40)
        assert [i["item_id"] for i in a] == [i["item_id"] for i in b]

    def test_larger_draw_is_a_superset_so_the_cache_is_reused(self) -> None:
        small = {i["item_id"] for i in run_mod.stratified_subsample(self.ITEMS, 6)}
        large = {i["item_id"] for i in run_mod.stratified_subsample(self.ITEMS, 40)}
        assert small <= large

    def test_handles_a_pool_smaller_than_n(self) -> None:
        assert len(run_mod.stratified_subsample(self.ITEMS[:5], 40)) == 5


class TestPilotGateLogic:
    """The gate report must not condemn a condition on evidence from another one."""

    @staticmethod
    def _manifest(sub_condition: str, max_tokens: int = 16384):
        from src.manifest import RunManifest

        return RunManifest(
            run_id="t", started_utc="2026-08-02T00:00:00Z", prompt_condition="A",
            sub_condition=sub_condition, items_path="x", items_sha256="a" * 64,
            prompt_sha256="b" * 64, max_tokens=max_tokens,
        )

    @staticmethod
    def _record(**overrides):
        base = {
            "item_id": "i", "benchmark": "climatecheck", "gold_3class": "supported",
            "pred_3class": "supported", "parse_status": "tool_call", "parse_detail": "",
            "reasoning_chars": 0, "reasoning_tokens": 0, "completion_tokens": 10,
            "finish_reason": "tool_calls", "has_tool_call": True, "content_chars": 0,
            "upstream_error": None,
        }
        return base | overrides

    def test_gate1_not_applicable_when_reasoning_was_requested_on(self, capsys) -> None:
        """A reasoning_high run returning reasoning says nothing about `direct`."""
        manifest = self._manifest("reasoning_high")
        records = [self._record(reasoning_chars=500, reasoning_tokens=400)
                   for _ in range(10)]
        run_mod._pilot_report(records, manifest)
        out = capsys.readouterr().out
        assert "NOT APPLICABLE" in out
        assert manifest.reasoning_disabled is None, "must not be overwritten"

    def test_gate1_answered_only_by_a_direct_run(self, capsys) -> None:
        manifest = self._manifest("direct", max_tokens=512)
        run_mod._pilot_report([self._record() for _ in range(10)], manifest)
        assert manifest.reasoning_disabled is True
        assert "YES" in capsys.readouterr().out

    def test_gate1_fires_when_direct_returns_reasoning(self, capsys) -> None:
        manifest = self._manifest("direct", max_tokens=512)
        records = [self._record(reasoning_chars=100) for _ in range(10)]
        run_mod._pilot_report(records, manifest)
        assert manifest.reasoning_disabled is False
        assert "implicitly chain-of-thought" in capsys.readouterr().out

    def test_gate2_upstream_error_is_not_truncation(self, capsys) -> None:
        """An empty response from a provider error must not read as budget exhaustion."""
        manifest = self._manifest("reasoning_high")
        records = [self._record() for _ in range(38)] + [
            self._record(has_tool_call=False, content_chars=0, finish_reason=None,
                         completion_tokens=None, pred_3class="parse_failure",
                         parse_status="parse_failure", upstream_error="502 upstream")
            for _ in range(2)
        ]
        run_mod._pilot_report(records, manifest)
        assert manifest.max_tokens_sufficient is True, \
            "no finish_reason=='length' means the budget was never exhausted"
        assert "upstream API error" in capsys.readouterr().out

    def test_gate2_real_truncation_is_still_caught(self) -> None:
        manifest = self._manifest("reasoning_high")
        records = [self._record() for _ in range(39)] + [
            self._record(finish_reason="length", has_tool_call=False)
        ]
        run_mod._pilot_report(records, manifest)
        assert manifest.max_tokens_sufficient is False

    def test_gate3_separates_model_failures_from_infrastructure(self, capsys) -> None:
        manifest = self._manifest("reasoning_high")
        records = [self._record() for _ in range(38)] + [
            self._record(has_tool_call=False, pred_3class="parse_failure",
                         parse_status="parse_failure", upstream_error="502 upstream")
            for _ in range(2)
        ]
        run_mod._pilot_report(records, manifest)
        out = capsys.readouterr().out
        assert manifest.tool_choice_bound is True, "the schema bound on all 38 responses"
        assert "upstream API errors  : 2" in out

    def test_exactly_five_percent_does_not_void(self, capsys) -> None:
        """The void rule fires when the rate *exceeds* 5%. 2/40 = 5.0% is on the line, not over."""
        manifest = self._manifest("reasoning_high")
        records = [self._record() for _ in range(38)] + [
            self._record(pred_3class="parse_failure", parse_status="parse_failure",
                         has_tool_call=False, upstream_error="502")
            for _ in range(2)
        ]
        run_mod._pilot_report(records, manifest)
        out = capsys.readouterr().out
        assert "VOIDS THIS STRATUM" not in out
        assert "exactly at the 5% line" in out

    def test_above_five_percent_does_void(self, capsys) -> None:
        manifest = self._manifest("reasoning_high")
        records = [self._record() for _ in range(37)] + [
            self._record(pred_3class="parse_failure", parse_status="parse_failure",
                         has_tool_call=False)
            for _ in range(3)
        ]
        run_mod._pilot_report(records, manifest)
        assert "VOIDS THIS STRATUM" in capsys.readouterr().out

    def test_threshold_matches_the_scorer(self) -> None:
        """Two parts of the codebase must not disagree about the same run."""
        from src.score import PARSE_FAILURE_VOID_THRESHOLD

        assert PARSE_FAILURE_VOID_THRESHOLD == 0.05
        assert run_mod.PARSE_FAILURE_VOID_THRESHOLD is PARSE_FAILURE_VOID_THRESHOLD


class TestSubConditions:
    def test_direct_disables_reasoning_at_512(self) -> None:
        assert run_mod.SUB_CONDITIONS["direct"] == {
            "reasoning": {"enabled": False}, "max_tokens": 512
        }

    def test_reasoning_high_ceiling_is_raised_above_the_protocol_figure(self) -> None:
        """The original figure is 4096; we run 16384 because truncation voids a stratum."""
        high = run_mod.SUB_CONDITIONS["reasoning_high"]
        assert high["reasoning"] == {"effort": "high"}
        assert high["max_tokens"] == 16384
        assert high["max_tokens"] <= 65536, "the model ceiling"

    def test_reasoning_budget_covers_probed_usage_with_wide_margin(self) -> None:
        """Probed: ~1,000 tokens (completion + reasoning) at effort=high."""
        assert run_mod.SUB_CONDITIONS["reasoning_high"]["max_tokens"] >= 10 * 1000

    def test_low_effort_fallback_exists_for_gate_1(self) -> None:
        assert run_mod.SUB_CONDITIONS["low_effort"]["reasoning"] == {"effort": "low"}


# =====================================================================================
# the tool schema's shape is validated on read, not hashed into the key
# =====================================================================================
def _tool(name: str, props: dict[str, Any]) -> dict[str, Any]:
    """A forced-tool definition with an arbitrary parameter schema."""
    return {
        "type": "function",
        "function": {
            "name": name,
            "parameters": {"type": "object", "properties": props,
                           "required": list(props), "additionalProperties": False},
        },
    }


_SHAPE_A = _tool("submit_label", {"label": {"type": "string"}})
_SHAPE_B = _tool("submit_label", {"result": {"type": "object", "properties":
                                             {"label": {"type": "string"}}}})


class TestToolSchemaShapeGuard:
    """Reshaping a schema under an unchanged name must not re-serve the old
    shape's answers — the cache permanence bug, which has bitten twice.

    The shape is deliberately **not** in the cache key on this route. Putting it there
    would re-address every entry written under a custom tool (~2,000 committed
    RefChecker check responses, plus condition ``AR``'s), orphaning them and re-spending
    days of quota. So it is persisted and compared when the entry is read.
    """

    def test_the_shape_is_recorded_but_not_hashed_into_the_key(
        self, cli, monkeypatch, tmp_path
    ) -> None:
        """Both halves of the bargain (recorded, not hashed), asserted together."""
        _patch_post(monkeypatch, [FakeResponse(200)])
        result = cli.call(**CALL_KWARGS, tool=_SHAPE_A)
        entry = json.loads(
            (tmp_path / "cache" / result.cache_key[:2] / f"{result.cache_key}.json")
            .read_text(encoding="utf-8"))
        # recorded...
        assert entry["tool_schema_sha"] == client_mod.tool_schema_sha(_SHAPE_A)
        # ...and not hashed: the key is what it was before the field existed.
        assert result.cache_key == cli.cache_key(
            item_id=CALL_KWARGS["item_id"],
            prompt_condition=CALL_KWARGS["prompt_condition"],
            sub_condition=CALL_KWARGS["sub_condition"],
            prompt_sha256=CALL_KWARGS["prompt_sha256"],
            tool_name="submit_label",
        )

    def test_a_reshaped_schema_is_re_called_not_re_served(
        self, cli, monkeypatch
    ) -> None:
        """The defect itself. Same name, same everything else, different shape."""
        _patch_post(monkeypatch, [FakeResponse(200)])
        first = cli.call(**CALL_KWARGS, tool=_SHAPE_A)
        assert not first.from_cache

        seen = _patch_post(monkeypatch, [FakeResponse(200)])
        second = cli.call(**CALL_KWARGS, tool=_SHAPE_B)
        assert second.cache_key == first.cache_key, "the key must NOT have moved"
        assert not second.from_cache, "the old shape's answer was re-served"
        assert len(seen) == 1, "a reshape must cost a fresh call"

    def test_an_unchanged_schema_is_still_served_from_cache(
        self, cli, monkeypatch
    ) -> None:
        """The no-regression twin: the guard must not re-call what has not changed."""
        _patch_post(monkeypatch, [FakeResponse(200)])
        cli.call(**CALL_KWARGS, tool=_SHAPE_A)
        seen = _patch_post(monkeypatch, [FakeResponse(200)])
        assert cli.call(**CALL_KWARGS, tool=_SHAPE_A).from_cache
        assert seen == [], "an unchanged schema must cost nothing"

    def test_the_default_tool_records_an_empty_shape_and_still_hits(
        self, cli, monkeypatch
    ) -> None:
        """The default tool's route must be untouched: no fingerprint, no behaviour change."""
        _patch_post(monkeypatch, [FakeResponse(200)])
        first = cli.call(**CALL_KWARGS)
        seen = _patch_post(monkeypatch, [FakeResponse(200)])
        assert cli.call(**CALL_KWARGS).from_cache
        assert seen == []
        assert first.cache_key == cli.cache_key(
            item_id=CALL_KWARGS["item_id"],
            prompt_condition=CALL_KWARGS["prompt_condition"],
            sub_condition=CALL_KWARGS["sub_condition"],
            prompt_sha256=CALL_KWARGS["prompt_sha256"])

    def test_a_legacy_entry_without_a_fingerprint_is_still_served(self) -> None:
        """The bounded residual, stated as a test rather than left to be discovered.

        Entries written before the fingerprint existed carry none. Re-calling them would burn
        quota to reproduce answers already on disk — the identical trade
        `_decode_params_differ` makes for `max_tokens`. The set cannot grow.
        """
        assert OpenRouterClient._tool_schema_differs({}, "anything") == ""
        assert OpenRouterClient._tool_schema_differs({"tool_schema_sha": None}, "") == ""

    def test_it_reports_the_difference_it_found(self) -> None:
        differs = OpenRouterClient._tool_schema_differs({"tool_schema_sha": "aaa"}, "bbb")
        assert "aaa" in differs and "bbb" in differs

    def test_the_flag_matches_what_tool_key_parts_actually_contributes(
        self, cli, tmp_path
    ) -> None:
        """`KEYS_ON_TOOL_SCHEMA` and the real behaviour must not drift apart.

        Anything recomputing a key from a persisted entry consults the flag, so a flag
        that lies re-breaks `test_real_cached_responses_are_still_addressable`.
        """
        from src.client_claude_cli import ClaudeCLIClient

        assert ("tool_schema_sha" in cli._tool_key_parts(_SHAPE_A, "forced")) is \
            OpenRouterClient.KEYS_ON_TOOL_SCHEMA is False
        assert ("tool_schema_sha" in ClaudeCLIClient._tool_key_parts(
            ClaudeCLIClient.__new__(ClaudeCLIClient), _SHAPE_A, "forced")) is \
            ClaudeCLIClient.KEYS_ON_TOOL_SCHEMA is True

    def test_one_fingerprint_implementation_serves_both_routes(self) -> None:
        """Two copies of a digest that must agree byte-for-byte is how they stop."""
        from src import client_claude_cli

        assert client_claude_cli._tool_schema_sha is client_mod.tool_schema_sha


# =====================================================================================
# "the residual is a closed set", pinned as a property of the code
# =====================================================================================
class TestTheResidualIsAClosedSet:
    """The guarantee that no new unfingerprinted cache entry can be written.

    **Deliberately not a count over the live cache.** A count is stale the moment
    any run writes an entry, needs revising after every eviction, and fails for the
    *wrong* reason — the cache grew — rather than the right one, a writer that stopped
    fingerprinting. It also cannot be written at all while a process started before the
    fingerprint existed is still running.

    What must actually hold is a property of the **writers**, and it needs no cache:
    every transport that can be handed a custom tool records that tool's schema
    fingerprint on the entry it persists. Then `_tool_schema_differs`'s legacy branch
    can only ever fire for entries written before the fingerprint existed — which is
    exactly what "closed set" means.
    """

    #: Every transport reached below. The guard test refuses to let this fall behind the
    #: class hierarchy, so adding a transport that takes `tool=` fails until it is
    #: exercised here. The two direct API clients are included: both take `tool=`
    #: (conditions AR, AC, UN and the wrapper's check stage on those routes).
    COVERED = {"OpenRouterClient", "ClaudeCLIClient", "AnthropicClient", "OpenAIClient"}

    @staticmethod
    def _captured(client, monkeypatch) -> list[dict[str, Any]]:
        """Intercept what `call` would persist, without touching a real cache."""
        written: list[dict[str, Any]] = []
        monkeypatch.setattr(type(client), "_write_cache",
                            lambda _self, _k, payload: written.append(payload))
        return written

    def test_the_openrouter_transport_records_it(self, cli, monkeypatch) -> None:
        written = self._captured(cli, monkeypatch)
        _patch_post(monkeypatch, [FakeResponse(200)])
        cli.call(**CALL_KWARGS, tool=_SHAPE_A)
        _patch_post(monkeypatch, [FakeResponse(200)])
        cli.call(**{**CALL_KWARGS, "item_id": "other"})          # the default tool
        assert len(written) == 2
        assert all("tool_schema_sha" in w for w in written), (
            "a persisted entry with no `tool_schema_sha` is indistinguishable from a "
            "one written before fingerprints were recorded, so it would be grandfathered forever")
        assert written[0]["tool_schema_sha"] == client_mod.tool_schema_sha(_SHAPE_A)
        assert written[1]["tool_schema_sha"] == "", "the default tool fingerprints as empty"

    def test_the_claude_cli_transport_records_it(self, tmp_path, monkeypatch) -> None:
        import subprocess

        from src.client_claude_cli import (
            STRUCTURED_OUTPUT_TOOL_NAME,
            ClaudeCLIClient,
        )
        from src.models import get_model

        payload = {"verdict": "supported"}
        transcript = "\n".join(json.dumps(line) for line in (
            {"type": "assistant", "message": {"content": [
                {"type": "tool_use", "id": "t1",
                 "name": STRUCTURED_OUTPUT_TOOL_NAME, "input": payload}]}},
            {"type": "result", "subtype": "success", "is_error": False,
             "uuid": "u", "structured_output": payload, "num_turns": 1,
             "usage": {"input_tokens": 1, "output_tokens": 1}},
        ))

        class _Done:
            stdout, stderr, returncode = transcript, "", 0

        monkeypatch.setattr("src.client_claude_cli.shutil.which",
                            lambda name: rf"C:\fake\{name}.EXE")
        monkeypatch.setattr(subprocess, "run", lambda *a, **k: _Done())
        client = ClaudeCLIClient(cache_dir=tmp_path / "cache",
                                 spec=get_model("claude-sonnet-5-cc"),
                                 min_interval_s=0.0)
        written = self._captured(client, monkeypatch)
        client.call(**CALL_KWARGS, tool=_SHAPE_A)
        assert len(written) == 1
        assert written[0]["tool_schema_sha"] == client_mod.tool_schema_sha(_SHAPE_A)

    def test_the_anthropic_api_transport_records_it(self, tmp_path, monkeypatch) -> None:
        """The Anthropic API client takes `tool=`. On the structured-output channel it
        records the fingerprint of the schema it actually sent — the sanitised copy — so a custom
        tool and the default tool address different shapes, and a prose call records none (None)."""
        from src import api_limits
        from src.client_anthropic import AnthropicClient
        from src.models import get_model
        from tests.test_client_anthropic_api import FakeSDK, _reply

        monkeypatch.setattr("src.client_anthropic.time.sleep", lambda s: None)
        spec = get_model("claude-sonnet-5-5-api")
        cli = AnthropicClient(cache_dir=tmp_path / "c", spec=spec, api_key="sk-ant-test-not-real",
                              min_interval_s=0.0, rate_gate=api_limits.RateGate("test-closed-set"))
        cli._sdk = FakeSDK([_reply('{"label": "x"}'), _reply(), _reply("prose")])
        written = self._captured(cli, monkeypatch)
        sub = spec.sub("effort_high")
        arm = {**CALL_KWARGS, "sub_condition": sub.name, "max_tokens": sub.max_tokens,
               **sub.call_kwargs()}
        cli.call(**arm, tool=_SHAPE_A)
        cli.call(**{**arm, "item_id": "other"})                     # the default tool
        cli.call(**{**arm, "item_id": "prose"}, send_tools=False)   # no schema at all
        assert len(written) == 3
        assert all("tool_schema_sha" in w for w in written), (
            "a persisted entry with no `tool_schema_sha` is indistinguishable from a "
            "one written before fingerprints were recorded, so it would be grandfathered forever")
        assert written[0]["tool_schema_sha"] and written[1]["tool_schema_sha"]
        assert written[0]["tool_schema_sha"] != written[1]["tool_schema_sha"]
        assert written[2]["tool_schema_sha"] is None

    def test_the_openai_transport_records_it(self, tmp_path, monkeypatch) -> None:
        """The OpenAI Responses client sends the tool as the forced function, with
        the parameters by reference — so its fingerprint is OpenRouter's: the tool's own, and
        empty for the default tool's."""
        import requests

        from src import api_limits
        from src.client_openai import OpenAIClient
        from src.models import get_model
        from tests.test_client_openai import FakeResponse as OpenAIResponse
        from tests.test_client_openai import raw_body

        monkeypatch.setattr("src.client_openai.time.sleep", lambda s: None, raising=False)
        bodies = [raw_body(tool="submit_label", arguments=json.dumps({"label": "x"})), raw_body()]
        monkeypatch.setattr(requests, "post", lambda *a, **k: OpenAIResponse(200, bodies.pop(0)))
        cli = OpenAIClient(cache_dir=tmp_path / "c", spec=get_model("gpt-6-luna"),
                           api_key="sk-test-not-real", min_interval_s=0.0,
                           env_file=tmp_path / "absent.env",
                           rate_gate=api_limits.RateGate("test-closed-set-openai"))
        written = self._captured(cli, monkeypatch)
        arm = {**CALL_KWARGS, "sub_condition": "effort_high", "max_tokens": 32_768,
               "reasoning": {"effort": "high"}}
        cli.call(**arm, tool=_SHAPE_A)
        cli.call(**{**arm, "item_id": "other"})                     # the default tool
        assert len(written) == 2
        assert all("tool_schema_sha" in w for w in written)
        assert written[0]["tool_schema_sha"] == client_mod.tool_schema_sha(_SHAPE_A)
        assert written[1]["tool_schema_sha"] == "", "the default tool fingerprints as empty"

    def test_a_new_transport_cannot_quietly_join_without_fingerprinting(self) -> None:
        """The part that makes 'closed' survive future code rather than today's."""
        import inspect

        def _descendants(cls: type) -> set[type]:
            out = set(cls.__subclasses__())
            for sub in list(out):
                out |= _descendants(sub)
            return out

        import src.client_anthropic  # noqa: F401  — register the subclasses
        import src.client_claude_cli  # noqa: F401
        import src.client_openai  # noqa: F401

        for cls in {OpenRouterClient, *_descendants(OpenRouterClient)}:
            if "call" not in cls.__dict__:
                continue                      # inherits an implementation checked above
            if "tool" not in inspect.signature(cls.call).parameters:
                continue                      # cannot be handed a custom tool
            assert cls.__name__ in self.COVERED, (
                f"{cls.__name__} defines its own `call`, accepts `tool=`, and is not "
                f"exercised by this class. Either it persists `tool_schema_sha` on "
                f"every entry — prove it with a test here and add it to COVERED — or "
                f"it silently reopens the stale-shape gap for everything it writes.")
