"""The direct-API foundation: the three registry entries and `src.api_limits`.

Offline only — no request is made anywhere in this file.
"""

from __future__ import annotations

import json
import threading
import time
from dataclasses import replace

import pytest

from src import api_limits as AL
from src.client import DailyQuotaExhausted
from src.models import (ANSWER_CHANNELS, MODELS, STRUCTURED_OUTPUT_ROUTES, ModelSpec,
                        PaidEndpointRefused, ThinkingControl, assert_free, get_model)

NEW = ("claude-sonnet-5-5-api", "claude-opus-5-5-api", "gpt-6-luna")


class TestTheNewEntries:
    @pytest.mark.parametrize("key", NEW)
    def test_paid_refused_without_opt_in_and_capped_at_fifty_workers(self, key):
        spec = get_model(key)
        assert spec.is_paid
        with pytest.raises(PaidEndpointRefused):
            assert_free(spec)
        assert_free(spec, allow_paid=True)
        assert spec.max_workers == 50
        assert spec.item_time_limit_s == 480.0   # 8 minutes
        assert spec.accepts_images is True
        assert spec.temperature is None and spec.top_p is None
        assert spec.default_sub == "effort_high"

    def test_the_claude_entries_use_structured_output_on_the_anthropic_route(self):
        for key in ("claude-sonnet-5-5-api", "claude-opus-5-5-api"):
            spec = get_model(key)
            assert spec.provider_api == "anthropic"
            assert spec.answer_channel == "structured_output"
            assert spec.provider_tag == "anthropic"

    def test_luna_answers_through_structured_output_on_the_openai_route(self):
        """Under the forced call GPT-6 Luna skipped reasoning on some calls, so its answer comes
        through OpenAI's structured output, and its reasoning probe tests the lowest effort a run uses."""
        spec = get_model("gpt-6-luna")
        assert spec.provider_api == "openai"
        assert spec.answer_channel == "structured_output"
        assert spec.long_context_threshold_tokens == 272_000
        assert spec.probe_arms == ("direct", "effort_medium")
        assert "text" in spec.supported_parameters

    def test_every_older_entry_keeps_the_forced_tool(self):
        for key, spec in MODELS.items():
            if key not in NEW:
                assert spec.answer_channel == "forced_tool", key

    def test_the_claude_api_entries_share_one_arm_factory(self):
        sonnet = get_model("claude-sonnet-5-5-api").sub_conditions
        opus = get_model("claude-opus-5-5-api").sub_conditions
        assert sonnet == opus
        for name, sub in sonnet.items():
            assert sub.output_config == {"effort": name.removeprefix("effort_")}
            assert sub.thinking == {"type": "adaptive", "display": "summarized"}
            assert sub.streaming and sub.thinking_enabled and sub.reasoning is None
            # never thinking: disabled — a 400 on both models
            assert sub.thinking.get("type") != "disabled"

    def test_luna_arms_send_reasoning_effort_by_name(self):
        subs = get_model("gpt-6-luna").sub_conditions
        assert subs["direct"].reasoning == {"effort": "none"}
        assert subs["direct"].thinking_enabled is False
        for level in ("low", "medium", "high", "xhigh", "max"):
            sub = subs[f"effort_{level}"]
            assert sub.reasoning == {"effort": level}
            assert sub.control == ThinkingControl.OPENAI_REASONING
            assert sub.call_kwargs() == {}   # nothing Anthropic-shaped travels on this route

    def test_the_cache_key_parts_never_collide_with_the_cli_entries(self):
        api = {(MODELS[k].model_id, MODELS[k].provider_tag) for k in NEW}
        others = {(s.model_id, s.provider_tag) for k, s in MODELS.items() if k not in NEW}
        assert not api & others

    def test_structured_output_is_refused_off_the_two_routes_that_implement_it(self):
        """The Anthropic and OpenAI clients turn a structured reply back into a tool call; on any
        other route the tool would still be forced while the entry claimed otherwise."""
        assert STRUCTURED_OUTPUT_ROUTES == {"anthropic", "openai"}
        luna = get_model("gpt-6-luna")
        assert replace(luna, answer_channel="forced_tool").answer_channel == "forced_tool"
        for key in ("nemotron", "claude-sonnet-5-5-cc"):          # OpenRouter, the Claude Code CLI
            with pytest.raises(ValueError, match="structured_output"):
                replace(get_model(key), answer_channel="structured_output")
        with pytest.raises(ValueError, match="answer_channel"):
            replace(luna, answer_channel="sometimes")
        assert ANSWER_CHANNELS == {"forced_tool", "structured_output"}


def _spec(**prices) -> ModelSpec:
    return replace(get_model("claude-sonnet-5-5-api"), **prices)


class TestCosts:
    def test_anthropic_prices_each_bucket(self):
        spec = get_model("claude-sonnet-5-5-api")   # 2 / 10, read 0.10, write 2.50 / 4.00
        cost = AL.anthropic_call_cost(spec, {
            "input_tokens": 1_000, "cache_read_input_tokens": 10_000,
            "cache_creation_input_tokens": 3_000,
            "cache_creation": {"ephemeral_5m_input_tokens": 2_000,
                               "ephemeral_1h_input_tokens": 1_000},
            "output_tokens": 500})
        expected = (1_000 * 2 + 10_000 * 0.10 + 2_000 * 2.50 + 1_000 * 4.00 + 500 * 10) / 1e6
        assert cost.usd == pytest.approx(expected)
        assert (cost.input_tokens, cost.cache_read_tokens, cost.cache_write_tokens,
                cost.cache_write_1h_tokens, cost.output_tokens) == (1_000, 10_000, 2_000, 1_000, 500)
        assert cost.reasoning_tokens is None

    def test_the_published_cache_read_prices(self):
        """Anthropic's pricing page (read 2026-10-17): a cache hit on Sonnet 5.5 or Opus 5.5 costs 0.05x the base
        input price, $0.10 and $0.20 per million tokens. Sonnet 5.5 once carried $0.20 (an outdated reference
        said so), which overstated what its cached input costs on the API."""
        for key, read in (("claude-sonnet-5-5-api", 0.10), ("claude-opus-5-5-api", 0.20)):
            spec = get_model(key)
            assert spec.price_cache_read_per_m == read == round(0.05 * spec.price_in_per_m, 4), key

    def test_an_unsplit_write_is_a_five_minute_write(self):
        spec = get_model("claude-opus-5-5-api")     # 4 / 20, write 5.00
        cost = AL.anthropic_call_cost(spec, {"input_tokens": 0,
                                             "cache_creation_input_tokens": 1_000_000,
                                             "output_tokens": 0})
        assert cost.usd == pytest.approx(5.00)

    def test_openai_input_includes_the_cached_part(self):
        spec = get_model("gpt-6-luna")              # 0.10 / 0.50, read 0.01, write 0.125
        cost = AL.openai_call_cost(spec, {
            "input_tokens": 20_000,
            "input_tokens_details": {"cached_tokens": 15_000, "cache_write_tokens": 1_000},
            "output_tokens": 2_000, "output_tokens_details": {"reasoning_tokens": 1_800}})
        expected = (4_000 * 0.10 + 15_000 * 0.01 + 1_000 * 0.125 + 2_000 * 0.50) / 1e6
        assert cost.usd == pytest.approx(expected)
        assert cost.input_tokens == 4_000 and cost.reasoning_tokens == 1_800
        assert cost.long_context is False

    def test_openai_long_context_tier(self):
        spec = get_model("gpt-6-luna")
        cost = AL.openai_call_cost(spec, {"input_tokens": 300_000, "output_tokens": 1_000})
        assert cost.long_context is True
        assert cost.usd == pytest.approx((300_000 * 0.10 * 2.0 + 1_000 * 0.50 * 1.5) / 1e6)

    def test_missing_or_odd_usage_costs_nothing_and_never_raises(self):
        spec = get_model("gpt-6-luna")
        assert AL.openai_call_cost(spec, None).usd == 0.0
        assert AL.anthropic_call_cost(spec, {"input_tokens": "12", "output_tokens": -3}).usd == 0.0

    def test_unset_cache_prices_fall_back_to_the_input_price(self):
        spec = _spec(price_cache_read_per_m=None, price_cache_write_per_m=None,
                     price_cache_write_1h_per_m=None)
        cost = AL.anthropic_call_cost(spec, {"cache_read_input_tokens": 1_000_000})
        assert cost.usd == pytest.approx(2.00)

    def test_a_cost_round_trips_through_a_cache_entry(self):
        cost = AL.CallCost(input_tokens=3, output_tokens=4, reasoning_tokens=2, usd=0.5)
        again = AL.CallCost.from_dict(json.loads(json.dumps(cost.to_dict())))
        assert again == cost
        assert AL.CallCost.from_dict(None) is None


class TestSpendGuard:
    def test_it_stops_once_the_cap_is_spent_as_a_clean_daily_stop(self):
        guard = AL.SpendGuard(1.00, already_spent_usd=0.40)
        guard.check("a")
        guard.add(0.59)
        guard.check("b")
        guard.add(0.02)
        with pytest.raises(AL.SpendCapReached) as caught:
            guard.check("c")
        assert isinstance(caught.value, DailyQuotaExhausted)
        assert guard.spent_usd == pytest.approx(1.01)
        assert guard.remaining_usd == 0.0

    def test_no_cap_never_stops(self):
        guard = AL.SpendGuard(None)
        guard.add(1e6)
        guard.check()
        assert guard.remaining_usd is None

    def test_bad_caps_are_refused(self):
        with pytest.raises(ValueError):
            AL.SpendGuard(0)
        with pytest.raises(ValueError):
            AL.SpendGuard(1.0, already_spent_usd=-1)

    def test_many_workers_add_without_losing_a_cent(self):
        guard = AL.SpendGuard(None)
        threads = [threading.Thread(target=lambda: [guard.add(0.001) for _ in range(1000)])
                   for _ in range(20)]
        for t in threads:
            t.start()
        for t in threads:
            t.join()
        assert guard.spent_usd == pytest.approx(20.0)


class TestRateGate:
    def test_open_gate_returns_at_once(self):
        gate = AL.RateGate("t-open")
        assert gate.wait() == 0.0

    def test_a_closed_gate_holds_every_caller(self, monkeypatch):
        slept: list[float] = []
        monkeypatch.setattr(AL.time, "sleep", lambda s: slept.append(s))
        monkeypatch.setattr(AL.random, "uniform", lambda a, b: 0.0)
        gate = AL.RateGate("t-closed")
        gate.close_for(5.0, reason="429")
        assert gate.wait() == pytest.approx(5.0, abs=0.2)
        assert slept and slept[0] == pytest.approx(5.0, abs=0.2)
        assert gate.closures == 1

    def test_a_shorter_close_never_shortens_a_longer_one(self):
        gate = AL.RateGate("t-max")
        gate.close_for(30.0)
        gate.close_for(1.0)
        assert gate.remaining_s() > 25.0
        assert gate.closures == 1

    def test_one_gate_per_provider_per_process(self):
        assert AL.rate_gate("anthropic") is AL.rate_gate("anthropic")
        assert AL.rate_gate("anthropic") is not AL.rate_gate("openai")


class TestUsageLedger:
    def test_fresh_and_total_are_kept_apart_and_merge(self):
        a, b = AL.UsageLedger(), AL.UsageLedger()
        a.record(AL.CallCost(input_tokens=10, output_tokens=5, usd=0.1), fresh=True)
        b.record(AL.CallCost(input_tokens=20, output_tokens=7, reasoning_tokens=3, usd=0.2),
                 fresh=False)
        b.record(None, fresh=False)
        a.merge([b, a])
        report = a.report(get_model("gpt-6-luna"), AL.SpendGuard(5.0), AL.RateGate("t-led"))
        assert report["fresh"]["calls"] == 1 and report["fresh"]["cost_usd"] == pytest.approx(0.1)
        assert report["total_including_cached"]["calls"] == 2
        assert report["total_including_cached"]["reasoning_tokens"] == 3
        assert report["fresh"]["reasoning_tokens"] is None
        assert report["unpriced_cached_replays"] == 1
        assert report["spend_cap"]["cap_usd"] == 5.0
        assert report["route"] == "openai"


def test_spent_in_manifests_sums_fresh_cost(tmp_path):
    one = tmp_path / "a.json"
    two = tmp_path / "b.json"
    one.write_text(json.dumps({"api_usage": {"fresh": {"cost_usd": 1.25}}}), encoding="utf-8")
    two.write_text(json.dumps({"run_id": "x"}), encoding="utf-8")
    assert AL.spent_in_manifests([one, two]) == pytest.approx(1.25)
    with pytest.raises(ValueError):
        AL.spent_in_manifests([tmp_path / "missing.json"])


def _manifest(folder, run_id: str, cost: float | None) -> None:
    (folder / "manifest").mkdir(exist_ok=True)
    body = {"run_id": run_id, **({"api_usage": {"fresh": {"cost_usd": cost}}} if cost is not None else {})}
    (folder / "manifest" / f"{run_id}.json").write_text(json.dumps(body), encoding="utf-8")


def test_run_spent_is_the_larger_of_the_manifests_its_logs_name_and_its_cache(tmp_path, monkeypatch):
    """Both claim-fix continuations hand on what they spent as the final driver reads it
    (``spent_so_far``): the larger of the fresh dollars in the manifests the leg logs name and the dollars the run's
    own cache holds."""
    monkeypatch.chdir(tmp_path)
    _manifest(tmp_path, "r1", 1.5)
    _manifest(tmp_path, "r2", 2.25)
    logs = tmp_path / "logs"
    logs.mkdir()
    # a Windows log (backslashes, CRLF) names r1 twice and a manifest never written; a POSIX log names r2
    (logs / "a.log").write_bytes(b"x\r\nmanifest written BEFORE the first call: manifest\\r1.json\r\n"
                                 b"manifest written BEFORE the first call: manifest\\r1.json\r\n"
                                 b"manifest written BEFORE the first call: manifest\\killed.json\r\n")
    (logs / "b.log").write_text("manifest written BEFORE the first call: manifest/r2.json\n", encoding="utf-8")
    named = AL.manifests_named_in([logs / "a.log", logs / "b.log", logs / "missing.log"])
    assert [p.as_posix() for p in named] == ["manifest/r1.json", "manifest/r2.json"]
    assert AL.cache_spend("cache_run1_x") == 0.0                                 # no cache yet
    assert AL.run_spent([logs / "a.log", logs / "b.log"], "cache_run1_x") == pytest.approx(3.75)
    cache = tmp_path / "caches" / "cache_run1_x" / "ab"
    cache.mkdir(parents=True)
    (cache / "k1.json").write_text(json.dumps({"cost_usd": 2.0}), encoding="utf-8")
    (cache / "k2.json").write_text(json.dumps({"usage_cost": {"usd": 2.5}}), encoding="utf-8")
    (cache / "k3.json").write_text(json.dumps({"response": {}}), encoding="utf-8")   # no price: counts 0
    (cache / "._k1.json").write_text("not json", encoding="utf-8")                    # a macOS companion: no entry
    assert AL.cache_spend("cache_run1_x") == pytest.approx(4.5)
    assert AL.run_spent([logs / "a.log", logs / "b.log"], "cache_run1_x") == pytest.approx(4.5)
    assert AL.run_spent([], "cache_run1_x") == pytest.approx(4.5)


def test_the_run_spent_cli_prints_six_decimals_and_stops_on_an_unreadable_manifest(tmp_path, monkeypatch, capsys):
    monkeypatch.chdir(tmp_path)
    _manifest(tmp_path, "r1", 1.5)
    (tmp_path / "leg.log").write_text("manifest written BEFORE the first call: manifest/r1.json\n", encoding="utf-8")
    assert AL._main(["--run-spent", "--cache-dir", "cache_run1_x", "--logs", "leg.log", "nowhere.log"]) == 0
    assert capsys.readouterr().out == "1.500000\n"
    assert AL._main(["--run-spent", "--cache-dir", "cache_run1_x"]) == 0               # no logs given: the cache's
    assert capsys.readouterr().out == "0.000000\n"
    (tmp_path / "manifest" / "r1.json").write_text("{broken", encoding="utf-8")
    assert AL._main(["--run-spent", "--cache-dir", "cache_run1_x", "--logs", "leg.log"]) == 2
    assert "cannot read this run's spend so far" in capsys.readouterr().err
    with pytest.raises(SystemExit):
        AL._main(["--run-spent", "--logs", "leg.log"])                                 # the cache is required
    with pytest.raises(SystemExit):
        AL._main(["--run-spent", "--spent", "manifest/r1.json", "--cache-dir", "c"])    # one question at a time
