"""Tests for the Claude Code CLI transport — the subscription route.

No network and no subprocess: every test drives :class:`ClaudeCLIClient` against a
fabricated CLI stdout, so the suite stays offline and fast. The stdout shapes here were
copied from real captures taken against CLI 2.1.195, then trimmed.

The tests that matter most are the ones pinning failures that already happened during
the build, because those are the ones a refactor would quietly reintroduce:

* ``--tools`` must carry the literal value ``none``. A bare ``--tools`` is variadic and
  ate the ``--model`` flag, so the CLI ran ``claude-opus-4-8[1m]`` while the argv said
  ``claude-sonnet-5`` — exit 0, in-enum verdict, clean prediction row.
* The served model is checked against the requested one on every call.
* ``CLAUDE_EFFORT`` must not reach the child process: a VS Code session exports
  ``CLAUDE_EFFORT=xhigh``, which would override the ``--effort`` the arm sets.
* ``ANTHROPIC_API_KEY`` must not reach the child either, or the CLI may bill the
  account instead of using the subscription.
"""

from __future__ import annotations

import json
import subprocess
from pathlib import Path
from typing import Any

import pytest

from src.client import (
    VERDICT_TOOL, ClientError, DailyQuotaExhausted, FatalAPIError,
)
from src.client_claude_cli import (
    CLAUDE_CLI_BASE_FLAGS, KNOWN_SUBSCRIPTION_TYPES, STRUCTURED_OUTPUT_TOOL_NAME,
    VERDICT_SCHEMA, ClaudeCLIClient, SubscriptionLimitExhausted,
    assert_usable_subscription, claude_auth_status, classify_limit_failure,
)
from src.models import MODELS, assert_free, get_model
from src.parse import parse_response, schema_for_tool

_MESSAGES = [
    {"role": "system", "content": "SYSTEM PROMPT"},
    {"role": "user", "content": "SOURCE: a. CANDIDATE: b."},
]


def _spec():
    return get_model("claude-sonnet-5-cc")


def _client(tmp_path: Path, **kw: Any) -> ClaudeCLIClient:
    return ClaudeCLIClient(cache_dir=tmp_path / "cache", spec=_spec(), **kw)


def _stdout(
    verdict: str = "supported",
    *,
    model: str = "claude-sonnet-5",
    thinking: bool = True,
    is_error: bool = False,
    include_result: bool = True,
    side_model: str | None = "claude-haiku-4-5-20251001",
) -> str:
    """A realistic ``--output-format stream-json`` transcript."""
    blocks: list[dict[str, Any]] = []
    if thinking:
        # Real captures carry an empty thinking string — Sonnet 5 defaults to
        # display: "omitted" and the CLI exposes no knob. Presence, not text.
        blocks.append({"type": "thinking", "thinking": "", "signature": "x"})
    blocks.append({
        "type": "tool_use", "id": "toolu_1",
        "name": STRUCTURED_OUTPUT_TOOL_NAME, "input": {"verdict": verdict},
    })
    lines = [json.dumps({"type": "assistant", "message": {"content": blocks}})]
    if include_result:
        model_usage = {model: {
            "inputTokens": 2, "outputTokens": 84,
            "cacheReadInputTokens": 3489, "cacheCreationInputTokens": 1921,
        }}
        if side_model:
            model_usage[side_model] = {
                "inputTokens": 511, "outputTokens": 17,
                "cacheReadInputTokens": 0, "cacheCreationInputTokens": 0,
            }
        lines.append(json.dumps({
            "type": "result", "subtype": "success", "is_error": is_error,
            "stop_reason": "tool_use", "structured_output": {"verdict": verdict},
            "uuid": "u-1", "session_id": "s-1", "total_cost_usd": 0.097,
            "usage": {"input_tokens": 2, "output_tokens": 84},
            "modelUsage": model_usage,
        }))
    return "\n".join(lines) + "\n"


class _Done:
    def __init__(self, stdout: str = "", stderr: str = "", returncode: int = 0) -> None:
        self.stdout, self.stderr, self.returncode = stdout, stderr, returncode


@pytest.fixture
def fake_run(monkeypatch):
    """Capture the subprocess call and return a canned transcript."""
    calls: list[dict[str, Any]] = []

    def _make(stdout: str = "", stderr: str = "", returncode: int = 0):
        def _run(argv, **kwargs):
            calls.append({"argv": argv, **kwargs})
            return _Done(stdout, stderr, returncode)
        monkeypatch.setattr(subprocess, "run", _run)
        return calls

    return _make


@pytest.fixture(autouse=True)
def _fake_binary(monkeypatch):
    monkeypatch.setattr(
        "src.client_claude_cli.shutil.which", lambda name: rf"C:\fake\{name}.EXE"
    )


# =====================================================================================
class TestRegistryEntry:
    def test_it_is_the_subscription_route_and_needs_no_paid_opt_in(self) -> None:
        spec = _spec()
        assert spec.provider_api == "claude_cli"
        assert spec.model_id == "claude-sonnet-5"  # never the `sonnet` alias
        assert spec.is_free and not spec.is_paid
        assert_free(spec)  # no --allow-paid needed: marginal cost is zero

    def test_the_billed_twin_is_a_separate_key_and_still_refused(self) -> None:
        """The two routes must never share a key, a cache entry, or a table."""
        assert MODELS["claude-sonnet-5"].provider_api == "anthropic"
        assert MODELS["claude-sonnet-5"].is_paid
        assert _spec().key != MODELS["claude-sonnet-5"].key

    def test_no_direct_arm_exists(self) -> None:
        """The CLI cannot turn thinking off, so no arm may claim to.

        Registering a `direct` arm here would mean an arm named for thinking-off that
        silently thinks — the failure the thinking checks exist to prevent.
        """
        assert "direct" not in _spec().sub_conditions
        assert set(_spec().sub_conditions) == {
            "effort_low", "effort_medium", "effort_high", "effort_xhigh", "effort_max",
        }

    def test_effort_high_is_adaptive_thinking_at_effort_high(self) -> None:
        """The arm this route was built for: adaptive thinking at effort high."""
        arm = _spec().sub("effort_high")
        assert arm.output_config == {"effort": "high"}
        assert arm.thinking is None  # the CLI carries no thinking payload
        assert arm.thinking_enabled is True
        assert _spec().default_sub == "effort_high"

    def test_no_sampling_parameters_exist_on_this_route(self) -> None:
        assert _spec().temperature is None
        assert _spec().top_p is None


# =====================================================================================
class TestArgvConstruction:
    def test_tools_carries_the_literal_value_none(self) -> None:
        """Regression pin — a bare `--tools` ran the wrong model, silently.

        `--tools` is variadic with a required value list. `--tools --model X` makes the
        CLI swallow the model flag and fall back to the session default: measured
        live, argv said claude-sonnet-5 and `modelUsage` said
        claude-opus-4-8[1m], with exit 0 and a clean in-enum verdict. Moving `--tools`
        to the end instead makes the call fail outright (empty value list). Only an
        explicit value is safe.
        """
        flags = list(CLAUDE_CLI_BASE_FLAGS)
        assert "--tools" in flags
        assert flags[flags.index("--tools") + 1] == "none"

    def test_model_and_effort_are_pinned_explicitly(self, tmp_path) -> None:
        argv = _client(tmp_path).build_argv(
            system_text="S", effort="high", schema=VERDICT_SCHEMA,
        )
        assert argv[argv.index("--model") + 1] == "claude-sonnet-5"
        assert argv[argv.index("--effort") + 1] == "high"

    def test_the_schema_is_the_shared_section_7_3_object(self, tmp_path) -> None:
        """Same enum as the forced tool on every other route — by reference, not copy."""
        assert VERDICT_SCHEMA is VERDICT_TOOL["function"]["parameters"]
        argv = _client(tmp_path).build_argv(
            system_text="S", effort="high", schema=VERDICT_SCHEMA,
        )
        sent = json.loads(argv[argv.index("--json-schema") + 1])
        assert sent["properties"]["verdict"]["enum"] == [
            "supported", "contradicted", "not_mentioned",
        ]

    def test_no_sampling_flag_can_be_emitted(self, tmp_path) -> None:
        argv = _client(tmp_path).build_argv(
            system_text="S", effort="max", schema=VERDICT_SCHEMA,
        )
        joined = " ".join(argv)
        for banned in ("--temperature", "--top-p", "--top-k", "--seed"):
            assert banned not in joined

    def test_the_prompt_body_is_not_in_argv(self, tmp_path, fake_run) -> None:
        """A TRIVIA+ article runs to 94,000 chars; Windows caps argv at 32,767.

        The user turn must go on stdin or the longest items in the corpus fail.
        """
        calls = fake_run(_stdout())
        long_text = "x" * 90_000
        _client(tmp_path).call(
            item_id="i", prompt_condition="A", sub_condition="effort_high",
            prompt_sha256="p", output_config={"effort": "high"},
            messages=[{"role": "system", "content": "S"},
                      {"role": "user", "content": long_text}],
        )
        assert long_text not in " ".join(calls[0]["argv"])
        assert calls[0]["input"] == long_text


# =====================================================================================
class TestEnvironmentIsolation:
    def test_claude_effort_from_a_parent_session_is_stripped(
        self, tmp_path, fake_run, monkeypatch
    ) -> None:
        """Regression pin — running inside VS Code exports CLAUDE_EFFORT=xhigh.

        Inherited, it would override the --effort the arm sets: the independent
        variable of this whole study, chosen by the environment instead of the run.
        """
        monkeypatch.setenv("CLAUDE_EFFORT", "xhigh")
        monkeypatch.setenv("CLAUDECODE", "1")
        calls = fake_run(_stdout())
        _client(tmp_path).call(
            item_id="i", prompt_condition="A", sub_condition="effort_high",
            prompt_sha256="p", messages=_MESSAGES, output_config={"effort": "high"},
        )
        env = calls[0]["env"]
        assert "CLAUDE_EFFORT" not in env
        assert "CLAUDECODE" not in env

    def test_an_api_key_never_reaches_the_child(
        self, tmp_path, fake_run, monkeypatch
    ) -> None:
        """Otherwise the CLI may authenticate with it and bill the account, which
        defeats the entire purpose of the subscription route."""
        monkeypatch.setenv("ANTHROPIC_API_KEY", "sk-ant-should-not-be-used")
        calls = fake_run(_stdout())
        _client(tmp_path).call(
            item_id="i", prompt_condition="A", sub_condition="effort_high",
            prompt_sha256="p", messages=_MESSAGES, output_config={"effort": "high"},
        )
        assert "ANTHROPIC_API_KEY" not in calls[0]["env"]

    def test_path_still_survives(self, tmp_path, fake_run) -> None:
        """Stripping must be surgical — the CLI needs PATH to run at all."""
        calls = fake_run(_stdout())
        _client(tmp_path).call(
            item_id="i", prompt_condition="A", sub_condition="effort_high",
            prompt_sha256="p", messages=_MESSAGES, output_config={"effort": "high"},
        )
        assert any(k.upper() == "PATH" for k in calls[0]["env"])

    def test_the_cwd_is_fixed_and_not_the_repo(self, tmp_path, fake_run) -> None:
        """Claude Code puts cwd + git status in its prompt, so a varying cwd is a
        varying prompt. Pinned to an empty non-git dir under the cache root."""
        calls = fake_run(_stdout())
        client = _client(tmp_path)
        client.call(
            item_id="i", prompt_condition="A", sub_condition="effort_high",
            prompt_sha256="p", messages=_MESSAGES, output_config={"effort": "high"},
        )
        cwd = Path(calls[0]["cwd"])
        assert cwd.is_dir()
        assert not (cwd / ".git").exists()
        assert cwd.name == "claude_cli_cwd"


# =====================================================================================
class TestWrongModelGuard:
    def test_a_different_model_is_refused_loudly(self, tmp_path, fake_run) -> None:
        """The regression pin that matters most.

        This exact failure shipped once: the run exited 0, produced a well-formed
        in-enum verdict and a clean prediction row, and the table would have said
        "Sonnet" for work claude-opus-4-8 did. Exit 0 and a clean row prove nothing on their own.
        """
        fake_run(_stdout(model="claude-opus-4-8[1m]"))
        with pytest.raises(ClientError, match="SILENT WRONG MODEL"):
            _client(tmp_path).call(
                item_id="i", prompt_condition="A", sub_condition="effort_high",
                prompt_sha256="p", messages=_MESSAGES,
                output_config={"effort": "high"},
            )

    def test_a_suffixed_id_for_the_right_model_is_accepted(
        self, tmp_path, fake_run
    ) -> None:
        """modelUsage keys carry suffixes, so the match is a prefix test."""
        fake_run(_stdout(model="claude-sonnet-5[1m]"))
        result = _client(tmp_path).call(
            item_id="i", prompt_condition="A", sub_condition="effort_high",
            prompt_sha256="p", messages=_MESSAGES, output_config={"effort": "high"},
        )
        assert result.body["stop_reason"] == "tool_use"

    def test_the_haiku_side_call_alone_does_not_satisfy_the_guard(
        self, tmp_path, fake_run
    ) -> None:
        fake_run(_stdout(model="claude-opus-4-8", side_model="claude-haiku-4-5"))
        with pytest.raises(ClientError, match="SILENT WRONG MODEL"):
            _client(tmp_path).call(
                item_id="i", prompt_condition="A", sub_condition="effort_high",
                prompt_sha256="p", messages=_MESSAGES,
                output_config={"effort": "high"},
            )


# =====================================================================================
class TestFallbackIsARefusal:
    """CLI >= 2.1.280 re-sends a request the safety classifiers block on the
    requested model to another model, and the served-model guard still passes, because the
    requested model is listed in `modelUsage` too. Seen live on 7 CovidQA statements: Opus
    5.5 wrote nothing and claude-opus-5 wrote the verdict. Such a call is a refusal."""

    @staticmethod
    def _call(client):
        return client.call(
            item_id="i", prompt_condition="A", sub_condition="effort_high",
            prompt_sha256="p", messages=_MESSAGES, output_config={"effort": "high"},
        )

    @staticmethod
    def _parse(body):
        return parse_response(body, allow_content_regex=False,
                              schema=schema_for_tool(_spec().verdict_tool_name))

    def test_an_answer_another_model_wrote_is_a_refusal_not_a_verdict(
        self, tmp_path, fake_run
    ) -> None:
        calls = fake_run(_stdout(side_model="claude-opus-5"))
        result = self._call(_client(tmp_path))
        assert result.body["stop_reason"] == "refusal" and result.body["content"] == []
        parsed = self._parse(result.body)
        assert parsed.verdict is None and parsed.status == "refusal"
        assert len(calls) == 1                      # recorded once, never retried

    def test_a_longer_id_is_another_model_not_this_one(self, tmp_path, fake_run) -> None:
        """The served-model guard is a prefix test; this check is not."""
        fake_run(_stdout(side_model="claude-sonnet-5-5"))
        assert self._call(_client(tmp_path)).body["stop_reason"] == "refusal"

    def test_the_haiku_side_model_is_not_a_fallback(self, tmp_path, fake_run) -> None:
        fake_run(_stdout())                         # side model: claude-haiku-4-5
        assert self._parse(self._call(_client(tmp_path)).body).verdict == "supported"

    @pytest.mark.parametrize("text", [
        # CLI 2.1.195
        "API Error: Claude Code is unable to respond to this request, which appears to "
        "violate our Usage Policy (https://www.anthropic.com/legal/aup).",
        # CLI 2.1.286, Sonnet 5.5
        "API Error: Sonnet 5.5's safeguards flagged this message "
        "(https://www.anthropic.com/legal/aup). Our intentionally broad safeguards allow us "
        "to deliver more capabilities faster, but can sometimes flag legitimate biology "
        "tasks. Claude Code can't respond to this message with Sonnet 5.5.",
    ])
    def test_a_usage_policy_error_is_a_refusal_on_the_first_attempt(
        self, tmp_path, fake_run, text
    ) -> None:
        calls = fake_run(json.dumps({"type": "result", "subtype": "success",
                                     "is_error": True, "api_error_status": 400,
                                     "result": text}) + "\n", returncode=1)
        result = self._call(_client(tmp_path))
        assert result.body["stop_reason"] == "refusal"
        assert len(calls) == 1                      # it used to be retried 5 times

    def test_a_cached_fallback_answer_is_asked_again_not_served(
        self, tmp_path, fake_run
    ) -> None:
        """An answer cached before this check existed must not be served as the model's."""
        client = _client(tmp_path)
        calls = fake_run(_stdout("contradicted"))
        self._call(client)
        path = next((tmp_path / "cache").rglob("*.json"))
        entry = json.loads(path.read_text(encoding="utf-8"))
        entry["cli_raw"]["modelUsage"]["claude-opus-5"] = {"inputTokens": 2,
                                                           "outputTokens": 244}
        path.write_text(json.dumps(entry), encoding="utf-8")
        fake_run(_stdout("supported"))
        result = self._call(client)
        assert result.from_cache is False and len(calls) == 2
        assert self._parse(result.body).verdict == "supported"

    def test_a_cached_refusal_is_served_as_a_refusal(self, tmp_path, fake_run) -> None:
        client = _client(tmp_path)
        calls = fake_run(_stdout(side_model="claude-opus-5"))
        self._call(client)
        fake_run(_stdout("supported"))
        result = self._call(client)
        assert result.from_cache is True and len(calls) == 1
        assert result.body["stop_reason"] == "refusal"


# =====================================================================================
class TestResponseHandling:
    def test_the_verdict_parses_under_the_real_tool_name(
        self, tmp_path, fake_run
    ) -> None:
        """No renamed block: the parser is told the CLI's real tool name."""
        fake_run(_stdout("contradicted"))
        result = _client(tmp_path).call(
            item_id="i", prompt_condition="A", sub_condition="effort_high",
            prompt_sha256="p", messages=_MESSAGES, output_config={"effort": "high"},
        )
        parsed = parse_response(
            result.body, allow_content_regex=False,
            schema=schema_for_tool(_spec().verdict_tool_name),
        )
        assert parsed.verdict == "contradicted"
        assert parsed.status == "tool_call"
        names = [b.get("name") for b in result.body["content"] if b.get("name")]
        assert names == [STRUCTURED_OUTPUT_TOOL_NAME]

    def test_thinking_presence_survives_even_though_text_is_empty(
        self, tmp_path, fake_run
    ) -> None:
        """The reasoning-disabled check needs presence, and presence is all this route can give."""
        from src.parse import count_thinking_blocks

        fake_run(_stdout(thinking=True))
        result = _client(tmp_path).call(
            item_id="i", prompt_condition="A", sub_condition="effort_high",
            prompt_sha256="p", messages=_MESSAGES, output_config={"effort": "high"},
        )
        assert count_thinking_blocks(result.body) == 1
        assert all(b.get("thinking", "") == "" for b in result.body["content"]
                   if b["type"] == "thinking")

    def test_the_raw_cli_envelope_is_persisted_beside_the_normalised_view(
        self, tmp_path, fake_run
    ) -> None:
        fake_run(_stdout())
        client = _client(tmp_path)
        result = client.call(
            item_id="i", prompt_condition="A", sub_condition="effort_high",
            prompt_sha256="p", messages=_MESSAGES, output_config={"effort": "high"},
        )
        entry = json.loads(
            next(Path(client.cache_dir).rglob(f"{result.cache_key}*.json")).read_text(
                encoding="utf-8"
            )
        )
        assert entry["cli_raw"]["structured_output"] == {"verdict": "supported"}
        assert entry["response"]["content"]
        # max_tokens is descriptive here — recorded as declared, never as sent.
        assert "max_tokens" not in entry
        assert entry["max_tokens_declared_not_sent"] == 512
        assert entry["effort"] == "high"
        assert entry["temperature"] is None and entry["seed"] is None

    def test_side_model_tokens_are_counted_separately(
        self, tmp_path, fake_run
    ) -> None:
        """A second model sees the item text; that is recorded, not hidden."""
        fake_run(_stdout())
        client = _client(tmp_path)
        client.call(
            item_id="i", prompt_condition="A", sub_condition="effort_high",
            prompt_sha256="p", messages=_MESSAGES, output_config={"effort": "high"},
        )
        assert client.side_models == {"claude-haiku-4-5-20251001"}
        fresh = client.usage["fresh"]
        # Side model: prompt and output together — the question is "how much did a
        # second model process", not how it split.
        assert fresh["side_model_tokens"] == 511 + 17
        # Prompt tokens include cache reads/creations. `inputTokens` alone is the
        # uncached remainder and under-reported the real prompt ~1,800x live.
        assert fresh["prompt_tokens"] == 2 + 3489 + 1921
        assert fresh["cache_read_tokens"] == 3489
        assert fresh["output_tokens"] == 84

    def test_a_cached_replay_costs_no_subscription_usage(
        self, tmp_path, fake_run
    ) -> None:
        """The fresh / total split that makes these numbers mean anything.

        A cache hit draws nothing from the subscription's rolling limits, so it must
        never land in `fresh`. It does belong in the arm's total, which is recoverable
        because the untouched CLI envelope is persisted in every cache entry.
        """
        fake_run(_stdout())
        kw = dict(item_id="i", prompt_condition="A", sub_condition="effort_high",
                  prompt_sha256="p", messages=_MESSAGES,
                  output_config={"effort": "high"})
        client = _client(tmp_path)
        client.call(**kw)                      # fresh
        assert client.call(**kw).from_cache    # replay

        assert client.usage["fresh"]["calls"] == 1
        assert client.usage["total"]["calls"] == 2
        assert (client.usage["total"]["prompt_tokens"]
                == 2 * client.usage["fresh"]["prompt_tokens"])
        # The cost figure tracks fresh calls only. A replay that re-added it would
        # make a resumed run look like it had spent money it did not.
        report = client.usage_report()
        assert report["fresh"]["calls"] == 1
        assert report["total_including_cached"]["calls"] == 2
        assert report["side_models"] == ["claude-haiku-4-5-20251001"]

    def test_a_run_that_is_entirely_cached_reports_zero_fresh_usage(
        self, tmp_path, fake_run
    ) -> None:
        """The headline claim: re-running a finished arm consumes no subscription."""
        fake_run(_stdout())
        kw = dict(item_id="i", prompt_condition="A", sub_condition="effort_high",
                  prompt_sha256="p", messages=_MESSAGES,
                  output_config={"effort": "high"})
        _client(tmp_path).call(**kw)           # populate the cache, separate client

        fresh_client = _client(tmp_path)
        assert fresh_client.call(**kw).from_cache
        report = fresh_client.usage_report()
        assert report["fresh"] == {
            "calls": 0, "prompt_tokens": 0, "output_tokens": 0,
            "cache_read_tokens": 0, "side_model_tokens": 0,
        }
        assert report["total_including_cached"]["calls"] == 1
        assert report["list_price_equivalent_usd_not_billed"] == 0.0


# =====================================================================================
class TestFailureModes:
    def test_a_not_logged_in_cli_is_fatal_and_never_retried(
        self, tmp_path, fake_run
    ) -> None:
        calls = fake_run("", "Invalid API key · Please run /login", 1)
        with pytest.raises(FatalAPIError, match="not authenticated"):
            _client(tmp_path).call(
                item_id="i", prompt_condition="A", sub_condition="effort_high",
                prompt_sha256="p", messages=_MESSAGES,
                output_config={"effort": "high"},
            )
        assert len(calls) == 1  # not retried

    def test_a_missing_binary_fails_before_any_run_starts(self, tmp_path, monkeypatch):
        monkeypatch.setattr("src.client_claude_cli.shutil.which", lambda name: None)
        with pytest.raises(ClientError, match="not on PATH"):
            _client(tmp_path)

    def test_an_arm_carrying_a_thinking_payload_is_refused(
        self, tmp_path, fake_run
    ) -> None:
        """The CLI cannot send one. Refused rather than silently dropped — the quiet
        failure is the one this project keeps finding."""
        fake_run(_stdout())
        with pytest.raises(ClientError, match="cannot be honoured"):
            _client(tmp_path).call(
                item_id="i", prompt_condition="A", sub_condition="effort_high",
                prompt_sha256="p", messages=_MESSAGES,
                thinking={"type": "adaptive"}, output_config={"effort": "high"},
            )

    def test_openrouter_only_fields_are_refused(self, tmp_path, fake_run) -> None:
        fake_run(_stdout())
        with pytest.raises(ClientError, match="OpenRouter body field"):
            _client(tmp_path).call(
                item_id="i", prompt_condition="A", sub_condition="effort_high",
                prompt_sha256="p", messages=_MESSAGES,
                reasoning={"effort": "high"}, output_config={"effort": "high"},
            )

    def test_a_failed_call_is_never_cached(self, tmp_path, fake_run,
                                           monkeypatch) -> None:
        """The permanence bug: a transient failure must not freeze into a
        permanent parse_failure that never retries.

        The backoff sleep is nullified. "overloaded" classifies as transient, so the
        client correctly runs its full exponential backoff across all five attempts —
        which would cost this one test **32.5 seconds of a 33.2-second file**, purely
        sleeping. What is under test is that nothing was
        cached, never how long the waits are; no test in this repo asserts on real backoff
        timing, and `test_client_anthropic.py` already patches the same hook.
        """
        monkeypatch.setattr("src.client.time.sleep", lambda _s: None)
        fake_run("", "overloaded", 1)
        client = _client(tmp_path)
        with pytest.raises(ClientError):
            client.call(
                item_id="i", prompt_condition="A", sub_condition="effort_high",
                prompt_sha256="p", messages=_MESSAGES,
                output_config={"effort": "high"},
            )
        assert not list(Path(client.cache_dir).rglob("*.json"))

    def test_a_wrong_spec_is_refused_at_construction(self, tmp_path) -> None:
        with pytest.raises(ClientError, match="only speaks the Claude Code CLI"):
            ClaudeCLIClient(cache_dir=tmp_path, spec=get_model("nemotron"))


class TestSubscriptionPlans:
    """This route must work on any Claude subscription, not just Max.

    The governing fact: nothing in `client_claude_cli` reads the plan to decide
    anything. Authentication is entirely the CLI's business, so Max, Team, Enterprise
    and Pro take one identical code path. These tests pin that property rather than
    enumerating plans, so a plan Anthropic adds later cannot silently break the route.
    """

    _OK = {
        "loggedIn": True, "authMethod": "claude.ai", "apiProvider": "firstParty",
        "email": "someone@example.org", "orgId": "org-1", "orgName": "Example Org",
    }

    @pytest.mark.parametrize("plan", sorted(KNOWN_SUBSCRIPTION_TYPES))
    def test_every_known_plan_is_accepted_without_warnings(self, plan: str) -> None:
        assert assert_usable_subscription({**self._OK, "subscriptionType": plan}) == []

    def test_team_and_max_are_indistinguishable_to_this_module(self) -> None:
        """The claim the whole route rests on: swapping the plan changes nothing.

        If any behaviour ever keys off the plan, this fails — which is the point.
        """
        team = assert_usable_subscription({**self._OK, "subscriptionType": "team"})
        maxx = assert_usable_subscription({**self._OK, "subscriptionType": "max"})
        assert team == maxx == []

    def test_an_unknown_plan_warns_but_does_not_block(self) -> None:
        """Refusing an unrecognised plan string would break a working setup for a
        cosmetic reason. Anthropic can add plan names at any time."""
        warnings = assert_usable_subscription(
            {**self._OK, "subscriptionType": "hypothetical_future_plan"}
        )
        assert len(warnings) == 1
        assert "hypothetical_future_plan" in warnings[0]

    def test_a_logged_out_cli_is_refused_before_the_run(self) -> None:
        """`claude --version` succeeds when logged out, so the binary check alone is
        not a preflight. This is."""
        with pytest.raises(ClientError, match="NOT logged in"):
            assert_usable_subscription({"loggedIn": False})

    def test_api_key_auth_is_refused_because_it_would_bill(self) -> None:
        """The run must cost nothing. An apiKey-authenticated CLI bills per
        token and would do it silently."""
        with pytest.raises(ClientError, match="BILLS per token"):
            assert_usable_subscription(
                {**self._OK, "authMethod": "apiKey", "subscriptionType": "max"}
            )

    def test_a_non_first_party_provider_warns_about_the_D28_failure_class(self) -> None:
        """A Team/Enterprise seat can route through Bedrock, where a forced tool call
        requires thinking disabled — a thinking arm that silently does not think."""
        warnings = assert_usable_subscription(
            {**self._OK, "subscriptionType": "enterprise", "apiProvider": "bedrock"}
        )
        assert len(warnings) == 1
        assert "silently not think" in warnings[0]

    def test_unreadable_auth_status_warns_and_proceeds(self) -> None:
        """An older CLI may lack `auth status`. Unknown must not mean blocked."""
        warnings = assert_usable_subscription({})
        assert len(warnings) == 1
        assert "unverified" in warnings[0]

    def test_auth_status_tolerates_a_banner_before_the_json(self, monkeypatch) -> None:
        def fake(argv, **kwargs):
            return subprocess.CompletedProcess(
                argv, 0, stdout='Update available!\n{"loggedIn": true}\n', stderr="",
            )
        monkeypatch.setattr(subprocess, "run", fake)
        assert claude_auth_status("claude") == {"loggedIn": True}

    def test_auth_status_returns_empty_on_garbage_rather_than_raising(
        self, monkeypatch
    ) -> None:
        def fake(argv, **kwargs):
            return subprocess.CompletedProcess(argv, 0, stdout="not json", stderr="")
        monkeypatch.setattr(subprocess, "run", fake)
        assert claude_auth_status("claude") == {}



class TestSubscriptionLimit:
    """A spent allowance stops the run; it never becomes a per-item failure.

    The failure this prevents: `_TRANSIENT_MARKERS` contains "rate limit", so without
    its own check an exhausted window was classified transient, retried 5x, raised `ClientError`,
    and `run.py` recorded a **parse_failure and moved to the next item**. A 600-item run
    exhausting at item 100 would have written 500 failures the detector never made, and
    burnt ~2,500 backoff attempts rediscovering the same wall.
    """

    @pytest.mark.parametrize("text,expected", [
        # Exact user-facing forms from code.claude.com/docs/en/errors (read 2026-08-15).
        ("You have hit your session limit - resets 3:45pm", "exhausted"),
        ("You have hit your weekly limit - resets Mon 12:00am", "exhausted"),
        ("You have hit your Opus limit - resets 3:45pm", "exhausted"),
        ("Claude usage limit reached", "exhausted"),
        # Contains "limit" and even "usage limit" - but says it is not ours.
        ("API Error: Server is temporarily limiting requests (not your usage limit)",
         "transient"),
        ("API Error: Request rejected (429) - this may be a temporary capacity issue.",
         "transient"),
        ("API Error: Repeated 529 Overloaded errors.", "transient"),
        ("something else entirely", ""),
    ])
    def test_exhaustion_is_distinguished_from_throttling(self, text, expected) -> None:
        assert classify_limit_failure(text) == expected

    def test_not_your_usage_limit_is_never_read_as_exhaustion(self) -> None:
        """Order pin. The documented throttle message contains the exact substring
        'usage limit'; matching exhaustion first would stop a healthy run and blame the
        subscription for what is Anthropic's capacity."""
        assert classify_limit_failure(
            "Server is temporarily limiting requests (not your usage limit)"
        ) == "transient"

    def test_an_exhausted_limit_stops_the_run_and_is_not_retried(
        self, tmp_path, fake_run
    ) -> None:
        calls = fake_run("", "You have hit your session limit - resets 3:45pm", 1)
        client = _client(tmp_path)
        with pytest.raises(SubscriptionLimitExhausted):
            client.call(
                item_id="i", prompt_condition="A", sub_condition="effort_high",
                prompt_sha256="p", messages=_MESSAGES,
                output_config={"effort": "high"},
            )
        # Exactly one attempt. Backoff cannot refill a rolling window, and retrying
        # costs minutes per item to rediscover the same wall.
        assert len(calls) == 1

    def test_it_subclasses_the_stop_the_run_exception(self) -> None:
        """Why run.py needed no new catch site: every existing stop-the-run handler
        already catches DailyQuotaExhausted."""
        assert issubclass(SubscriptionLimitExhausted, DailyQuotaExhausted)

    def test_the_stop_message_carries_the_reset_time_and_how_to_resume(
        self, tmp_path, fake_run
    ) -> None:
        stdout = json.dumps({
            "type": "rate_limit_event", "status": "rejected",
            "resetsAt": 4102444800, "rateLimitType": "five_hour",
        }) + "\n"
        fake_run(stdout, "You have hit your session limit", 1)
        client = _client(tmp_path)
        with pytest.raises(SubscriptionLimitExhausted) as excinfo:
            client.call(
                item_id="i", prompt_condition="A", sub_condition="effort_high",
                prompt_sha256="p", messages=_MESSAGES,
                output_config={"effort": "high"},
            )
        assert excinfo.value.resets_at == 4102444800
        assert excinfo.value.limit_type == "five_hour"
        message = str(excinfo.value).lower()
        assert "resets at" in message
        assert "resume" in message

    def test_utilization_at_the_threshold_stops_before_hitting_the_wall(
        self, tmp_path, fake_run
    ) -> None:
        """The 95% soft landing. Only possible when the CLI reports `utilization`,
        which it does near a warning threshold and not before."""
        stdout = json.dumps({
            "type": "rate_limit_event", "status": "allowed",
            "utilization": 0.97, "resetsAt": 4102444800,
            "rateLimitType": "five_hour",
        }) + "\n" + _stdout()
        fake_run(stdout)
        client = _client(tmp_path, stop_at_utilization=0.95)
        with pytest.raises(SubscriptionLimitExhausted, match="STOPPING EARLY"):
            client.call(
                item_id="i", prompt_condition="A", sub_condition="effort_high",
                prompt_sha256="p", messages=_MESSAGES,
                output_config={"effort": "high"},
            )

    def test_utilization_as_a_percentage_is_understood_too(
        self, tmp_path, fake_run
    ) -> None:
        """96 and 0.96 must mean the same thing; the field's unit is undocumented."""
        stdout = json.dumps({
            "type": "rate_limit_event", "status": "allowed", "utilization": 96,
        }) + "\n" + _stdout()
        fake_run(stdout)
        with pytest.raises(SubscriptionLimitExhausted):
            _client(tmp_path, stop_at_utilization=0.95).call(
                item_id="i", prompt_condition="A", sub_condition="effort_high",
                prompt_sha256="p", messages=_MESSAGES,
                output_config={"effort": "high"},
            )

    def test_utilization_below_the_threshold_proceeds_normally(
        self, tmp_path, fake_run
    ) -> None:
        stdout = json.dumps({
            "type": "rate_limit_event", "status": "allowed", "utilization": 0.40,
        }) + "\n" + _stdout()
        fake_run(stdout)
        client = _client(tmp_path, stop_at_utilization=0.95)
        result = client.call(
            item_id="i", prompt_condition="A", sub_condition="effort_high",
            prompt_sha256="p", messages=_MESSAGES, output_config={"effort": "high"},
        )
        assert not result.from_cache
        assert client.last_utilization == 0.40

    def test_the_threshold_can_be_disabled(self, tmp_path, fake_run) -> None:
        stdout = json.dumps({
            "type": "rate_limit_event", "status": "allowed", "utilization": 0.99,
        }) + "\n" + _stdout()
        fake_run(stdout)
        client = _client(tmp_path, stop_at_utilization=None)
        assert client.call(
            item_id="i", prompt_condition="A", sub_condition="effort_high",
            prompt_sha256="p", messages=_MESSAGES, output_config={"effort": "high"},
        ) is not None

    def test_a_missing_rate_limit_event_is_normal_and_not_an_error(
        self, tmp_path, fake_run
    ) -> None:
        """The event is not documented as guaranteed. Absence must be silent."""
        fake_run(_stdout())
        client = _client(tmp_path, stop_at_utilization=0.95)
        client.call(
            item_id="i", prompt_condition="A", sub_condition="effort_high",
            prompt_sha256="p", messages=_MESSAGES, output_config={"effort": "high"},
        )
        assert client.last_rate_limit == {}
        assert client.last_utilization is None
        # Never recorded as 0 - that would read as "usage was nil" on a run that may
        # have been near its ceiling.
        assert "last_reported_utilization" not in client.usage_report()

    def test_an_exhausted_limit_is_never_cached(self, tmp_path, fake_run) -> None:
        """A transient state must not freeze into a permanent result. A spent
        window is the most transient state there is - it clears on a timer."""
        fake_run("", "You have hit your session limit", 1)
        client = _client(tmp_path)
        with pytest.raises(SubscriptionLimitExhausted):
            client.call(
                item_id="i", prompt_condition="A", sub_condition="effort_high",
                prompt_sha256="p", messages=_MESSAGES,
                output_config={"effort": "high"},
            )
        assert not list(Path(client.cache_dir).rglob("*.json"))



class TestAccountProvenance:
    """Which account produced a cached response is recorded, never keyed on.

    Switching from a personal Max seat to a work Team seat changes nothing the model
    sees: same model id, same arm, same prompt. So the account must not enter the cache
    key - keying on it would discard every cached item the moment you switch seats and
    destroy the resumability this route depends on. But "which account produced this
    row?" has to stay answerable, so it is stamped into the entry.
    """

    def test_the_account_is_stamped_into_the_cache_entry(
        self, tmp_path, fake_run
    ) -> None:
        fake_run(_stdout())
        client = _client(tmp_path, account_label="a@b.org · team · org-9")
        client.call(
            item_id="i", prompt_condition="A", sub_condition="effort_high",
            prompt_sha256="p", messages=_MESSAGES, output_config={"effort": "high"},
        )
        entry = json.loads(
            next(Path(client.cache_dir).rglob("*.json")).read_text(encoding="utf-8")
        )
        assert entry["cli_account"] == "a@b.org · team · org-9"

    def test_the_account_is_NOT_part_of_the_cache_key(self, tmp_path) -> None:
        """The load-bearing half. Two seats must resolve to the same key, or switching
        accounts silently re-runs an entire completed arm."""
        kw = dict(item_id="i", prompt_condition="A", sub_condition="effort_high",
                  prompt_sha256="p", tool_choice="structured_output_schema",
                  tool_name="StructuredOutput")
        maxx = _client(tmp_path, account_label="me@personal.org · max · org-1")
        team = _client(tmp_path, account_label="me@work.org · team · org-2")
        assert maxx.cache_key(**kw) == team.cache_key(**kw)

    def test_a_team_seat_reuses_a_max_seats_cached_responses(
        self, tmp_path, fake_run
    ) -> None:
        """The practical consequence, asserted end to end: work already paid for on one
        seat is not re-paid on another."""
        kw = dict(item_id="i", prompt_condition="A", sub_condition="effort_high",
                  prompt_sha256="p", messages=_MESSAGES,
                  output_config={"effort": "high"})
        fake_run(_stdout())
        _client(tmp_path, account_label="me@personal.org · max · org-1").call(**kw)

        team = _client(tmp_path, account_label="me@work.org · team · org-2")
        result = team.call(**kw)
        assert result.from_cache
        assert team.usage["fresh"]["calls"] == 0  # no Team allowance consumed

    def test_an_unknown_account_is_empty_not_guessed(self, tmp_path, fake_run) -> None:
        """--skip-quota-check leaves the account genuinely unknown. Recording a guess
        would be worse than recording nothing."""
        from src.run import _account_label
        assert _account_label(None) == ""
        assert _account_label({}) == ""
        assert _account_label({"email": "a@b.org", "subscriptionType": "team"}) == \
            "a@b.org · team"

        fake_run(_stdout())
        client = _client(tmp_path)
        client.call(
            item_id="i", prompt_condition="A", sub_condition="effort_high",
            prompt_sha256="p", messages=_MESSAGES, output_config={"effort": "high"},
        )
        entry = json.loads(
            next(Path(client.cache_dir).rglob("*.json")).read_text(encoding="utf-8")
        )
        assert entry["cli_account"] == ""



class TestSideModelDisabled:
    """The claude-haiku-4-5 side-call is switched off, and stays off.

    Measured: CLAUDE_CODE_DISABLE_NONESSENTIAL_TRAFFIC=1 took Haiku input
    from 3,872 to 0 on an 18,937-char payload, left Sonnet's own input unchanged at
    6,355, and produced 5/5 identical verdicts on every item that had one.
    """

    def test_the_disabling_variable_is_forced_on(self) -> None:
        from src.client_claude_cli import _FORCED_CHILD_ENV
        assert _FORCED_CHILD_ENV["CLAUDE_CODE_DISABLE_NONESSENTIAL_TRAFFIC"] == "1"

    def test_it_survives_the_env_strip(self, monkeypatch) -> None:
        """Order pin, and the whole reason this needs a test.

        The variable begins with CLAUDE, which is a stripped prefix - the strip exists
        to stop a parent session's CLAUDE_EFFORT overriding the arm. Applying the
        additions before the filter, or relying on the parent to carry the variable,
        drops it silently: the run still works and still produces correct verdicts
        while quietly costing what it was meant to save.
        """
        monkeypatch.setenv("CLAUDE_EFFORT", "xhigh")
        monkeypatch.setenv("CLAUDE_CODE_DISABLE_NONESSENTIAL_TRAFFIC", "0")
        env = ClaudeCLIClient._child_env()
        # The parent's leaked effort is gone...
        assert "CLAUDE_EFFORT" not in env
        # ...but our forced value is present, and is ours, not the parent's "0".
        assert env["CLAUDE_CODE_DISABLE_NONESSENTIAL_TRAFFIC"] == "1"

    def test_a_parent_cannot_switch_the_side_call_back_on(self, monkeypatch) -> None:
        """Forcing must beat inheritance in both directions."""
        monkeypatch.delenv("CLAUDE_CODE_DISABLE_NONESSENTIAL_TRAFFIC", raising=False)
        assert ClaudeCLIClient._child_env()[
            "CLAUDE_CODE_DISABLE_NONESSENTIAL_TRAFFIC"] == "1"

    def test_the_env_var_reaches_the_actual_subprocess(self, tmp_path, fake_run) -> None:
        """Pin the delivery, not just the dict: a refactor could drop the kwarg."""
        calls = fake_run(_stdout(side_model=None))
        _client(tmp_path).call(
            item_id="i", prompt_condition="A", sub_condition="effort_high",
            prompt_sha256="p", messages=_MESSAGES, output_config={"effort": "high"},
        )
        env = calls[0]["env"]
        assert env["CLAUDE_CODE_DISABLE_NONESSENTIAL_TRAFFIC"] == "1"

    def test_no_side_model_tokens_are_recorded_when_none_run(
        self, tmp_path, fake_run
    ) -> None:
        fake_run(_stdout(side_model=None))
        client = _client(tmp_path)
        client.call(
            item_id="i", prompt_condition="A", sub_condition="effort_high",
            prompt_sha256="p", messages=_MESSAGES, output_config={"effort": "high"},
        )
        assert client.usage["fresh"]["side_model_tokens"] == 0
        assert client.side_models == set()
        assert client.usage_report()["side_models"] == []

    def test_a_returning_side_model_warns_loudly(
        self, tmp_path, fake_run, caplog
    ) -> None:
        """The variable is undocumented, so it can stop working without notice. The
        symptom would otherwise be invisible - correct verdicts, quietly costing what
        we meant to save, and a second model reading CC BY-NC-ND text again."""
        import logging
        fake_run(_stdout())  # the fixture does include a haiku side-call
        client = _client(tmp_path)
        with caplog.at_level(logging.WARNING):
            client.call(
                item_id="i", prompt_condition="A", sub_condition="effort_high",
                prompt_sha256="p", messages=_MESSAGES,
                output_config={"effort": "high"},
            )
        assert any("SIDE MODEL" in r.message or "SIDE MODEL" in r.getMessage()
                   for r in caplog.records), caplog.text
        assert client.usage["fresh"]["side_model_tokens"] > 0  # still counted, not hidden


# =====================================================================================
class TestStatementTimeLimit:
    """The per-statement time limit on the subscription route: a `claude -p` past the limit is skipped, once."""

    def test_a_timed_out_cli_call_is_skipped_after_one_attempt(
        self, tmp_path, monkeypatch
    ) -> None:
        from src.client import ItemTimeLimitExceeded

        seen: list[float] = []

        def _run(argv, **kwargs):
            seen.append(kwargs.get("timeout"))
            raise subprocess.TimeoutExpired(argv, kwargs.get("timeout"))

        monkeypatch.setattr(subprocess, "run", _run)
        cli = _client(tmp_path, min_interval_s=0.0)
        cli.item_time_limit_s = 600.0
        with pytest.raises(ItemTimeLimitExceeded):
            cli.call(item_id="i", prompt_condition="A", sub_condition="effort_high",
                     prompt_sha256="p", output_config={"effort": "high"},
                     messages=_MESSAGES, max_tokens=32_768)   # the arm's, as src.run passes
        assert seen == [600.0]        # capped from the derived ~46 min, and not retried
