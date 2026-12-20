"""Claude Code CLI transport — the subscription-backed route.

The third transport, alongside :mod:`src.client` (OpenRouter, HTTP) and
:mod:`src.client_anthropic` (Anthropic first-party, `anthropic` SDK). This one speaks
to no API directly: it shells out to the locally-installed ``claude`` CLI in headless
mode (``claude -p``), which authenticates with the user's **Claude subscription** —
the OAuth credential Claude Code stores after ``/login`` — rather than an API key.

Why it exists
-------------
To run the pipeline on a Claude subscription that is already being paid for, instead of
a billed ``ANTHROPIC_API_KEY``. It needs neither a first-party API key nor
``ant auth login`` (which would mint an SDK-readable OAuth profile): only the ``claude``
CLI, which is the supported way to drive a Claude subscription programmatically.

**Plan-agnostic — Max, Team, Enterprise and Pro all work.** Nothing in this
module reads the subscription type: the credential lives in a file the pipeline never
opens, and authentication is entirely the CLI's business. The plan is *recorded* (see
:func:`claude_auth_status`) and never *branched on*. Note: only ``max`` and ``team`` are
live-verified; the rest are verified by code-path identity and unit test.

What this route cannot do, and why every one of these is recorded rather than
worked around
-----------------------------------------------------------------------------------
The CLI is an **agent harness**, not a bare Messages call. Four guarantees of the
direct request format do not survive the trip:

1. **~330 tokens of foreign harness context ride along on every call** (measured by
   differencing a known-size payload against a trivial one). It is
   irreducible while keeping subscription auth, because ``--bare`` — the flag that
   would strip it — switches auth to ``ANTHROPIC_API_KEY`` only.
   **``prompt_sha256`` therefore hashes our prompt, not the whole prompt.**

   A probe that omits ``--system-prompt`` measures ~6x more (5,362 tokens), because
   that flag **replaces** Claude Code's system prompt rather than appending to it. Bare
   overhead is 4,803 tokens; with ``--system-prompt`` it is 767; with ``--json-schema``
   as well — the request :meth:`build_argv` actually issues — it is 1,295, of which
   ~434 is our own system prompt and ~528 the ``StructuredOutput`` tool definition. So our
   prompt is ~50-55% of what the model sees on a ClimateCheck item, not ~8.5%.
   Reproduced to within ~5% from the live run's own usage records.
2. **No forced ``tool_choice``.** Structure comes from ``--json-schema``, which the
   CLI implements as a tool named ``StructuredOutput``. The *guarantee* is
   equivalent — output is schema-constrained to the three-value verdict enum — but the
   mechanism is not the forced ``submit_verdict`` call. The spec carries the real tool
   name (``ModelSpec.verdict_tool_name``) so the parser is told the truth.
3. **No ``max_tokens``.** The CLI exposes no such flag. ``SubCondition.max_tokens``
   is therefore *descriptive* on this route — recorded in the manifest as what the
   arm means, never as what was sent.
4. **Thinking text is never returned.** ``thinking`` blocks arrive with empty text
   (Sonnet 5 defaults to ``display: "omitted"`` and the CLI exposes no knob), so
   ``reasoning_chars`` is 0 on every item and no reasoning artefact is written.
   Block *presence* is preserved, which is what the pilot's thinking gate actually needs.

Left alone, a second model sees the data: the CLI also makes a small
``claude-haiku-4-5`` call on nearly every invocation, whose token count scales with the
payload (511 tokens on a trivial item, 2,012 on a 1,500-word one), so it receives the
item text. :data:`_FORCED_CHILD_ENV` switches that side-call off; any side-model tokens
that still appear are counted and recorded per call.

Determinism
-----------
The same as on the Anthropic API route and, if anything, weaker: no ``temperature``, no ``top_p``, no
``seed`` exists to fix, and an agent loop sits on top. Intervals from this route are
anti-conservative for the same reason every Sonnet interval is.

The working directory is pinned
-------------------------------
Claude Code injects the working directory and git status into its prompt. Run from
the repo root, the prompt would vary with the repo's git state between runs — a
silently non-reproducible prompt. Every call therefore runs in a fixed, empty,
non-git scratch directory under the cache root.
"""

from __future__ import annotations

import hashlib
import json
import logging
import shutil
import subprocess
import time
import uuid
from datetime import datetime, timezone
from pathlib import Path
from typing import ClassVar, Any, Final

from src.client import (
    VERDICT_TOOL, CallResult, ClientError, DailyQuotaExhausted, FatalAPIError,
    OpenRouterClient, tool_schema_sha,
)
from src import media
from src.models import ModelSpec

logger = logging.getLogger(__name__)

__all__ = [
    "CLAUDE_CLI_BASE_FLAGS",
    "STRUCTURED_OUTPUT_TOOL_NAME",
    "VERDICT_SCHEMA",
    "ClaudeCLIClient",
    "claude_cli_version",
    "resolve_claude_binary",
]

#: The tool the CLI uses to deliver ``--json-schema`` output. Not the default
#: ``submit_verdict`` — recorded under its real name so no artefact claims otherwise.
STRUCTURED_OUTPUT_TOOL_NAME: Final[str] = "StructuredOutput"

#: The same schema object the forced verdict tool carries, taken by reference from
#: :data:`src.client.VERDICT_TOOL` rather than retyped. The mechanism differs across
#: routes (forced tool call vs ``--json-schema``); the label space must not. A second
#: copy here is exactly how the three-value enum would silently drift on one route.
VERDICT_SCHEMA: Final[dict[str, Any]] = VERDICT_TOOL["function"]["parameters"]

#: Flags sent on every call, each one load-bearing:
#:
#: * ``--print`` — headless; without it the CLI opens an interactive session.
#: * ``--output-format stream-json`` + ``--verbose`` — the only shape that returns
#:   content blocks, which is how thinking *presence* is observed.
#:   ``--output-format json`` returns the verdict but no blocks.
#: * ``--safe-mode`` — disables CLAUDE.md discovery, skills, plugins, hooks, MCP and
#:   custom agents. Worth ~4,035 tokens of prompt. Unlike ``--bare`` it leaves
#:   subscription auth working, which is the whole point of this route.
#: * ``--tools none`` — no built-in tools. Worth ~15,754 tokens (25,126 -> 680 on a
#:   trivial item, measured), and it also stops the model reading files or searching
#:   the web mid-verdict.
#:
#:   **The literal value ``none`` is load-bearing, and a bare ``--tools`` is a
#:   silent-wrong-model bug.** ``--tools`` is *variadic* with a required value list,
#:   so a bare ``--tools`` swallows whatever follows it. With ``--tools --model
#:   claude-sonnet-5`` the CLI ate the model flag and ran the session default:
#:   ``modelUsage`` came back ``claude-opus-4-8[1m]`` while the
#:   argv plainly said ``claude-sonnet-5``, with a normal-looking verdict and exit 0.
#:   Putting ``--tools`` last instead makes the call fail outright (empty value list).
#:   Only an explicit value is safe. `_assert_model_actually_used` is the guard that
#:   makes this class of failure loud rather than silent.
#: * ``--disable-slash-commands`` / ``--strict-mcp-config`` / ``--setting-sources ''``
#:   — belt and braces over ``--safe-mode`` so a future settings file cannot leak in.
#: * ``--no-session-persistence`` — a 600-item run must not write 600 resumable
#:   sessions to disk.
CLAUDE_CLI_BASE_FLAGS: Final[tuple[str, ...]] = (
    "--print",
    "--output-format", "stream-json",
    "--verbose",
    "--safe-mode",
    "--strict-mcp-config",
    "--disable-slash-commands",
    "--setting-sources", "",
    "--no-session-persistence",
    "--tools", "none",
)

#: Environment variables the child CLI must not inherit from a parent Claude Code
#: session. Running the pipeline from inside VS Code exports
#: ``CLAUDE_EFFORT=xhigh``, which would silently override the ``--effort`` this route
#: exists to control — the independent variable, set by the environment instead of by
#: the arm. ``ANTHROPIC_*`` is stripped for a different reason: if an API key is
#: present the CLI may authenticate with it and **bill the account**, defeating the
#: entire point of the subscription route. Auth still works, because the subscription
#: credential lives in a file (``~/.claude/.credentials.json``), not in the environment.
_STRIPPED_ENV_PREFIXES: Final[tuple[str, ...]] = ("CLAUDE", "ANTHROPIC", "AI_AGENT")

#: Variables forced on for the child, applied after the strip above.
#:
#: ``CLAUDE_CODE_DISABLE_NONESSENTIAL_TRAFFIC`` removes the ``claude-haiku-4-5``
#: side-call the CLI otherwise makes on nearly every invocation. Measured on an
#: 18,937-char payload: Haiku input **3,872 → 0**, Sonnet's own input **unchanged at
#: 6,355**, exit 0. Verdicts re-derived on all 5 items that had one: **5/5 identical**,
#: including the two the detector got wrong — the borderline cases where a nudge would
#: surface first.
#:
#: Three reasons, in the order they matter:
#:   1. **Methodology.** Every table would otherwise need "Sonnet 5 *and a Claude Code
#:      helper model* saw the item text". Now it is one model, one prompt, one verdict.
#:   2. **Licence.** Sending TRIVIA+ (CC BY-NC-ND) to Anthropic for inference is
#:      allowed, side-call included, but one recipient is strictly better than two.
#:   3. **Usage.** ~71% fewer tokens, ~7% less weighted cost. The smallest reason.
#:
#: Two near-miss names do nothing and were measured doing nothing:
#: ``DISABLE_NON_ESSENTIAL_MODEL_CALLS`` and ``DISABLE_NONESSENTIAL_MODEL_CALLS`` both
#: left Haiku at 3,872. Only the name below works. It is also absent from the published
#: model-config docs — found by measurement, not specification — so a CLI update could
#: change it without notice. That is why `_account` warns when a side model reappears
#: instead of trusting this to keep working.
_FORCED_CHILD_ENV: Final[dict[str, str]] = {
    "CLAUDE_CODE_DISABLE_NONESSENTIAL_TRAFFIC": "1",
}

#: What this route uses in place of a forced ``tool_choice``, in both the cache key
#: and the persisted entry.
#:
#: The two must be the same string. A field that joins the key but is not persisted
#: leaves entries whose key cannot be recomputed from disk — caught by `test_real_cached_responses_are_still_addressable`, which
#: caught this one too. Recording ``"forced"`` here would be doubly wrong: it would not
#: match the key, and nothing is forced on this route.
_CLI_TOOL_MECHANISM: Final[str] = "structured_output_schema"


#: The schema fingerprint lives in :mod:`src.client`, because both routes
#: use it: this one puts it in the cache key, and the OpenRouter route persists it
#: and compares it on read (``OpenRouterClient._tool_schema_differs``). Two copies of a
#: digest that must agree byte-for-byte is how they stop agreeing. Re-exported under the
#: private name this module has always used, so every call site here is unchanged.
_tool_schema_sha = tool_schema_sha


#: Subprocess exit codes the CLI uses for "the model/service refused or failed", as
#: opposed to a usage error. Anything non-zero is retried per the taxonomy in `call`.
#:
#: ``rate limit`` lives here and must stay here: a 429 from server-side throttling is
#: genuinely transient. The subscription-exhaustion markers below are checked first, so
#: a spent allowance never reaches this list — see :func:`classify_limit_failure`.
_TRANSIENT_MARKERS: Final[tuple[str, ...]] = (
    "overloaded", "rate limit", "rate_limit", "timeout", "timed out",
    "503", "529", "500", "502", "504", "econnreset", "socket hang up",
)

#: "Your allowance is spent" — a whole-run condition, never a per-item failure.
#:
#: Strings taken from Claude Code's published error reference (code.claude.com/docs/en/
#: errors), which documents the user-facing forms:
#:   "You've hit your session limit · resets 3:45pm"
#:   "You've hit your weekly limit · resets Mon 12:00am"
#:   "You've hit your Opus limit · resets 3:45pm"
#:
#: Matching is substring-on-lowercase and deliberately loose on the noun ("session",
#: "weekly", "opus", "usage") because the wording has changed before and a missed match
#: degrades to the old behaviour — retry, then a per-item failure — which is exactly the
#: outcome this check exists to prevent (a fake failure written for every remaining item).
_LIMIT_EXHAUSTED_MARKERS: Final[tuple[str, ...]] = (
    "hit your session limit", "hit your weekly limit", "hit your opus limit",
    "hit your usage limit", "usage limit reached", "usage limit has been reached",
    "claude usage limit", "session limit reached", "weekly limit reached",
)

#: Phrases that contain limit-ish words but are not your allowance. Checked before the
#: markers above, because the documented server-throttle message says so in words:
#:   "API Error: Server is temporarily limiting requests (not your usage limit)"
#: Reading that as exhaustion would stop a healthy run and blame the subscription.
_NOT_YOUR_LIMIT_MARKERS: Final[tuple[str, ...]] = (
    "not your usage limit", "temporarily limiting requests",
    "temporary capacity issue", "server is temporarily",
)

#: The safety classifiers declined the request. CLI 2.1.195 reports it as an
#: error ("Claude Code is unable to respond to this request, which appears to violate our
#: Usage Policy ..."), which used to read as transient (it carries an api_error_status) and
#: was retried 5 times. It is a refusal: recorded as one, never a label, never retried.
#: CLI 2.1.286 words it differently for Sonnet 5.5 ("Sonnet 5.5's safeguards flagged this
#: message (https://www.anthropic.com/legal/aup) ... Claude Code can't respond to this
#: message with Sonnet 5.5"). Both link the usage policy, so the link is a marker too.
_REFUSAL_MARKERS: Final[tuple[str, ...]] = (
    "violate our usage policy", "unable to respond to this request",
    "safeguards flagged this message", "can't respond to this message",
    "anthropic.com/legal/aup",
)


def _same_model(name: str, model: str) -> bool:
    """Is a ``modelUsage`` key the requested model? Strict, unlike the served-model
    guard's prefix test: `claude-opus-5-5` starts with `claude-opus-5`, so a prefix test
    cannot tell Opus 5 answering for Opus 5.5 (or the reverse) apart. Only the bracketed
    suffix the CLI adds (`claude-opus-4-8[1m]`) is allowed."""
    return name == model or name.startswith(model + "[")


class SubscriptionLimitExhausted(DailyQuotaExhausted):
    """The Claude subscription's rolling allowance is spent. Stop the run, keep results.

    Subclasses :class:`~src.client.DailyQuotaExhausted` deliberately, so every
    existing stop-the-run catch site in ``run.py`` handles it correctly with no change
    to control flow. The *handling* is identical — stop, keep completed predictions,
    resume later off the cache — even though the *cause* is a 5-hour rolling window
    rather than a daily request cap.

    It must never be caught as a per-item :class:`ClientError`. Doing so writes a
    fake ``parse_failure`` for every remaining item: a 600-item run that exhausts at
    item 100 would record 500 failures the detector never made, and burn ~2,500 retry
    attempts discovering the same wall each time.
    """

    def __init__(self, message: str, *, resets_at: float | None = None,
                 limit_type: str | None = None) -> None:
        super().__init__(message)
        #: Unix seconds when the window clears, from the CLI's `rate_limit_event`.
        #: ``None`` when the CLI did not say — common, and not an error.
        self.resets_at = resets_at
        #: e.g. ``"five_hour"``, ``"seven_day"``. ``None`` when unreported.
        self.limit_type = limit_type


def classify_limit_failure(text: str) -> str:
    """``"exhausted"`` | ``"transient"`` | ``""`` for one CLI failure's combined output.

    Order is load-bearing and is the whole point of this function:

    1. **Not-your-limit phrases win first.** The documented server-throttle message
       literally reads "(not your usage limit)", and it contains the word *limit*.
    2. **Exhaustion next.** A spent allowance is never retried — backoff cannot refill
       a 5-hour window, and each attempt costs minutes discovering that.
    3. **Transient last**, so ``"rate limit"`` keeps its old meaning for real 429s.
    """
    lowered = text.lower()
    if any(marker in lowered for marker in _NOT_YOUR_LIMIT_MARKERS):
        return "transient"
    if any(marker in lowered for marker in _LIMIT_EXHAUSTED_MARKERS):
        return "exhausted"
    if any(marker in lowered for marker in _TRANSIENT_MARKERS):
        return "transient"
    return ""


def resolve_claude_binary(explicit: str | Path | None = None) -> str:
    """Absolute path to the ``claude`` executable, or a clear failure.

    Resolved once and recorded in the manifest with its ``--version``: this route's
    behaviour is a property of the installed CLI, so a run is not reproducible
    without knowing which build produced it.
    """
    if explicit is not None:
        candidate = shutil.which(str(explicit)) or str(explicit)
        if not Path(candidate).exists():
            raise ClientError(
                f"claude binary {explicit!r} does not exist. Pass a real path or "
                f"leave it unset to search PATH."
            )
        return candidate
    found = shutil.which("claude")
    if not found:
        raise ClientError(
            "the `claude` CLI is not on PATH. This route drives your Claude "
            "subscription through Claude Code in headless mode, so the CLI must be "
            "installed and logged in (`claude` then `/login`). Install it, or use "
            "--model claude-sonnet-5 with an ANTHROPIC_API_KEY instead."
        )
    return found


def claude_cli_version(binary: str, *, timeout: float = 30.0) -> str:
    """``claude --version``, for the manifest. Empty string if it cannot be read."""
    try:
        done = subprocess.run(  # noqa: S603 — fixed argv, no shell
            [binary, "--version"], capture_output=True, text=True, timeout=timeout,
        )
    except (OSError, subprocess.SubprocessError) as exc:
        logger.warning("could not read `claude --version`: %s", exc)
        return ""
    return done.stdout.strip()


#: Subscription plans this route is known to work on. Deliberately not a whitelist
#: that gates the run: an unrecognised plan warns and proceeds, because Anthropic can
#: add plan names at any time and refusing an unknown string would break a working
#: setup for a cosmetic reason. `max` and `team` were verified live; the others are
#: accepted on the same code path because **nothing in this module reads the plan** —
#: authentication is entirely the CLI's business.
KNOWN_SUBSCRIPTION_TYPES: Final[frozenset[str]] = frozenset({
    "max", "pro", "team", "enterprise",
})

#: The only `apiProvider` value for which this route's recorded facts hold. A Team or
#: Enterprise seat can be configured to reach Claude through Bedrock or Vertex instead
#: of Anthropic's first-party API, and that is not a cosmetic difference here: **on
#: Bedrock a forced tool call requires thinking disabled** — the failure (forcing the
#: tool switching thinking off) this project has already been bitten by once. A thinking arm served
#: through Bedrock could silently be a non-thinking arm.
_FIRST_PARTY: Final[str] = "firstParty"


def claude_auth_status(binary: str, *, timeout: float = 30.0) -> dict[str, Any]:
    """``claude auth status --json`` — who the CLI will authenticate as.

    Returns the parsed object, or ``{}`` if it cannot be read (an older CLI may not
    have the subcommand). Callers must treat ``{}`` as "unknown", never as "bad":
    :func:`assert_usable_subscription` degrades to a warning in that case rather than
    blocking a run that would have worked.

    Keys observed live on CLI 2.1.195: ``loggedIn``, ``authMethod``,
    ``apiProvider``, ``email``, ``orgId``, ``orgName``, ``subscriptionType``.
    """
    try:
        done = subprocess.run(  # noqa: S603 — fixed argv, no shell
            [binary, "auth", "status", "--json"],
            capture_output=True, text=True, timeout=timeout,
            encoding="utf-8", errors="replace",
        )
    except (OSError, subprocess.SubprocessError) as exc:
        logger.warning("could not read `claude auth status`: %s", exc)
        return {}
    raw = (done.stdout or "").strip()
    if not raw:
        return {}
    # Tolerate a banner or warning line ahead of the JSON body.
    start = raw.find("{")
    if start < 0:
        return {}
    try:
        parsed = json.loads(raw[start:])
    except json.JSONDecodeError:
        logger.warning("`claude auth status --json` did not return JSON")
        return {}
    return parsed if isinstance(parsed, dict) else {}


def assert_usable_subscription(status: dict[str, Any]) -> list[str]:
    """Fail on auth that cannot work; warn on auth that changes what a run means.

    Returns the warnings, so the caller can print them and the manifest can keep them.
    Raises :class:`ClientError` only for states where the run is certain to fail or
    certain to break the rule that the run must cost nothing.

    **Plan-agnostic by design.** Max, Team, Enterprise and Pro take the identical
    code path — this module never reads the plan to decide anything, it only records
    it. The checks here are about whether the CLI can *reach a model at all*, and on
    whose money, which is a different question from which plan is paying.
    """
    warnings: list[str] = []
    if not status:
        return ["could not read `claude auth status` — subscription unverified. "
                "An older CLI may lack the subcommand; the run will proceed."]

    if status.get("loggedIn") is False:
        raise ClientError(
            "the `claude` CLI is installed but NOT logged in. This route drives your "
            "Claude subscription, so it needs an authenticated CLI: run `claude` then "
            "`/login` (or `claude auth login`) and start the run again."
        )

    # The run must cost nothing. `claude.ai` is the subscription credential;
    # an API-key auth method bills per token, which is exactly what this route exists
    # to avoid, and it would do so silently.
    method = status.get("authMethod")
    if method and method != "claude.ai":
        raise ClientError(
            f"the `claude` CLI is authenticated via {method!r}, not a Claude "
            f"subscription. That route BILLS per token, which defeats the point of "
            f"--model claude-sonnet-5-cc (runs on this route must cost nothing). Run `claude auth login` "
            f"and choose your subscription, or use --model claude-sonnet-5 "
            f"--allow-paid if you intend to pay."
        )

    provider = status.get("apiProvider")
    if provider and provider != _FIRST_PARTY:
        warnings.append(
            f"⛔ apiProvider is {provider!r}, not {_FIRST_PARTY!r}. Every fact recorded "
            f"for this route was measured first-party. On Bedrock in particular a "
            f"forced tool call requires thinking DISABLED, so a thinking arm may "
            f"silently not think. Treat any table from this "
            f"run as unverified until the thinking arm is re-probed."
        )

    plan = (status.get("subscriptionType") or "").lower()
    if plan and plan not in KNOWN_SUBSCRIPTION_TYPES:
        warnings.append(
            f"subscription type {plan!r} is not one this route has been run on "
            f"({', '.join(sorted(KNOWN_SUBSCRIPTION_TYPES))}). Nothing here reads the "
            f"plan, so it should work — but it is unverified, so say so in any table."
        )
    return warnings


class ClaudeCLIClient(OpenRouterClient):
    """Cached client for the verdict task, over the Claude Code CLI.

    Interface-compatible with :class:`~src.client.OpenRouterClient` and
    :class:`~src.client_anthropic.AnthropicClient`: ``run.py`` constructs whichever
    the spec's ``provider_api`` names and calls it identically. The cache key
    derivation is inherited unchanged, so these responses sit in the same disk cache
    under their own ``(model, provider)`` prefix and collide with nothing.
    """

    def __init__(
        self,
        *,
        cache_dir: Path | str = "cache",
        spec: ModelSpec,
        api_key: str | None = None,
        timeout: float | None = None,
        min_interval_s: float = 1.0,
        max_attempts: int = 5,
        daily_budget: int | None = None,
        env_file: Path | str = ".env",
        disable_cache: bool = False,
        binary: str | Path | None = None,
        stop_at_utilization: float | None = 0.95,
        account_label: str = "",
    ) -> None:
        if spec.provider_api != "claude_cli":
            raise ClientError(
                f"ClaudeCLIClient was given {spec.key!r}, whose provider_api is "
                f"{spec.provider_api!r}. Route dispatch belongs to the caller; this "
                f"client only speaks the Claude Code CLI."
            )
        if spec.temperature is not None or spec.top_p is not None:
            raise ClientError(
                f"{spec.key}: temperature/top_p must be None on the CLI route — the "
                f"CLI exposes no sampling parameters at all, and None means 'send "
                f"nothing'. Got temperature={spec.temperature!r}, "
                f"top_p={spec.top_p!r}."
            )
        # A subscription has no daily *request* cap to budget against; its limits are
        # rolling usage windows the CLI reports as `rate_limit_event`. Forcing None
        # keeps DailyQuotaExhausted — an OpenRouter concept — structurally unreachable.
        if daily_budget is not None:
            logger.info(
                "ignoring daily_budget=%s — the Claude subscription has no daily "
                "request cap; limits are rolling usage windows", daily_budget,
            )
        super().__init__(
            cache_dir=cache_dir, spec=spec, api_key=api_key, timeout=timeout,
            min_interval_s=min_interval_s, max_attempts=max_attempts,
            daily_budget=None, env_file=env_file,
        )
        self.disable_cache = disable_cache
        self.binary = resolve_claude_binary(binary)
        #: Fixed, empty, non-git cwd. See the module docstring: the CLI puts the
        #: working directory and git status in its prompt, so a varying cwd is a
        #: varying prompt.
        self._cwd = Path(self.cache_dir) / "claude_cli_cwd"
        self._cwd.mkdir(parents=True, exist_ok=True)
        #: Token accounting for the subscription route. Two buckets, because
        #: two different questions get asked of these numbers and one answer cannot
        #: serve both:
        #:
        #: * ``fresh`` — what this run actually consumed from the subscription's rolling
        #:   limits. A cache hit costs nothing and never lands here.
        #: * ``total`` — what the arm costs end to end, cached replays included. This is
        #:   the figure to quote for "what did this experiment cost", and it is
        #:   recoverable on a resumed run because the untouched CLI envelope is
        #:   persisted in every cache entry.
        #:
        #: Reporting only one of them is how a resumed run comes to look free, or a
        #: from-scratch run comes to look twice as expensive as it was.
        self.usage: dict[str, dict[str, int]] = {
            bucket: {
                "calls": 0,
                # Prompt tokens including cache reads/creations. `inputTokens` alone is
                # the uncached remainder and under-reports ~1,800x here.
                "prompt_tokens": 0,
                "output_tokens": 0,
                # Subset of prompt_tokens served from Anthropic's prompt cache — the
                # measure of how much the harness preamble is being amortised.
                "cache_read_tokens": 0,
                # The `claude-haiku-4-5` helper the CLI invokes per call. Its own line,
                # never folded into the model's, because a second model seeing the data
                # is a fact about the run and not a rounding detail.
                "side_model_tokens": 0,
            }
            for bucket in ("fresh", "total")
        }
        self.side_models: set[str] = set()
        #: Not billed. The CLI reports what the same work would have cost at API list
        #: price; a subscription call adds nothing to it. Recorded so the run can be
        #: compared against the billed route, never as an amount owed.
        self.total_cost_usd: float = 0.0

        #: "email · plan · orgId" of the authenticated account, stamped into every cache
        #: entry this client writes. Never part of the cache key — see the write
        #: site. Empty when the caller did not resolve auth (e.g. --skip-quota-check).
        self.account_label: str = account_label

        # --- subscription-limit state ---------------------------------------------
        #: Stop the run when reported utilization reaches this fraction. ``None``
        #: disables it. Only effective when the CLI actually reports `utilization`,
        #: which it does near a warning threshold and not before — so this is a
        #: best-effort early stop, never a guarantee. See `_note_rate_limit`.
        self.stop_at_utilization: float | None = stop_at_utilization
        #: Newest `rate_limit_event` seen, verbatim. Empty until one arrives.
        self.last_rate_limit: dict[str, Any] = {}
        #: Unix seconds when the window clears, when the CLI says.
        self.limit_resets_at: float | None = None
        #: e.g. "five_hour" / "seven_day", when the CLI says.
        self.limit_type: str | None = None
        #: Newest reported utilization as a fraction, when the CLI says.
        self.last_utilization: float | None = None

    # -- subscription limit -----------------------------------------------------------
    def _note_rate_limit(self, event: dict[str, Any]) -> None:
        """Remember the newest ``rate_limit_event``, and stop early if it says to.

        ``utilization`` is absent in normal operation and appears only near a warning
        threshold (anthropics/claude-code#50518, closed as not planned). So this cannot
        pace a run across its whole length — but the one regime where it does report is
        the regime we want to stop in, which makes an opportunistic check worthwhile.
        """
        if not event:
            return
        self.last_rate_limit = dict(event)
        resets = event.get("resetsAt") or event.get("resets_at")
        if isinstance(resets, (int, float)):
            self.limit_resets_at = float(resets)
        limit_type = event.get("rateLimitType") or event.get("rate_limit_type")
        if isinstance(limit_type, str):
            self.limit_type = limit_type

        util = event.get("utilization")
        if isinstance(util, (int, float)):
            # Accept either a fraction or a percentage; >1 can only be a percentage.
            fraction = float(util) / 100.0 if float(util) > 1.0 else float(util)
            self.last_utilization = fraction
            if self.stop_at_utilization is not None and fraction >= self.stop_at_utilization:
                raise self._limit_exhausted(
                    f"utilization {fraction:.1%} reached the configured stop threshold "
                    f"of {self.stop_at_utilization:.0%}",
                    proactive=True,
                )

    def _limit_exhausted(
        self, detail: str, *, proactive: bool = False
    ) -> SubscriptionLimitExhausted:
        """Build the stop-the-run error, with the reset time if the CLI reported one."""
        when = ""
        if self.limit_resets_at:
            stamp = datetime.fromtimestamp(self.limit_resets_at, tz=timezone.utc)
            local = stamp.astimezone()
            delta = max(0, int(self.limit_resets_at - time.time()))
            when = (f" Window resets at {local:%Y-%m-%d %H:%M %Z} "
                    f"(in {delta // 3600}h {delta % 3600 // 60}m).")
        elif not proactive:
            # Absent a reported reset, say what is actually known rather than guessing
            # a duration. Claude subscriptions use rolling windows, commonly 5 hours,
            # but the CLI did not say so here and inventing a number would be worse.
            when = (" The CLI did not report a reset time; Claude subscription windows "
                    "are rolling (commonly 5 hours).")
        kind = "STOPPING EARLY" if proactive else "Subscription allowance spent"
        label = f" [{self.limit_type}]" if self.limit_type else ""
        return SubscriptionLimitExhausted(
            f"{kind}{label}: {detail}.{when} Completed items are already written and "
            f"cached — re-invoke the SAME command after the window clears and it will "
            f"resume, re-calling only what is missing.",
            resets_at=self.limit_resets_at,
            limit_type=self.limit_type,
        )

    # -- usage accounting -------------------------------------------------------------
    def _account(self, result: dict[str, Any], *, fresh: bool) -> None:
        """Fold one CLI ``result`` envelope into the usage buckets.

        ``fresh=False`` is a cached replay: it lands in ``total`` only, so subscription
        consumption is never inflated by re-running a finished arm.
        """
        if not isinstance(result, dict):
            return
        buckets = [self.usage["total"]]
        if fresh:
            buckets.append(self.usage["fresh"])
        for bucket in buckets:
            bucket["calls"] += 1

        for name, usage in (result.get("modelUsage") or {}).items():
            if not isinstance(usage, dict):
                continue
            cache_read = int(usage.get("cacheReadInputTokens") or 0)
            prompt = (
                int(usage.get("inputTokens") or 0)
                + cache_read
                + int(usage.get("cacheCreationInputTokens") or 0)
            )
            output = int(usage.get("outputTokens") or 0)
            is_target = name.startswith(self.model)
            if not is_target:
                # Expected to be unreachable, because the child env forces
                # CLAUDE_CODE_DISABLE_NONESSENTIAL_TRAFFIC=1. Warn once and loudly if a
                # CLI update reinstates the side-call: the variable is undocumented, so
                # it can stop working without notice, and the symptom would otherwise be
                # invisible — correct verdicts, quietly costing what we meant to save,
                # and a second model silently reading CC BY-NC-ND text again.
                if name not in self.side_models and fresh and not name.startswith(
                        "claude-haiku"):
                    logger.warning(
                        "a FALLBACK model (%s) processed this item: the CLI re-sent a "
                        "request the requested model was blocked on. The call is "
                        "recorded as a refusal, never a verdict; its tokens count as "
                        "side-model tokens.", name,
                    )
                elif name not in self.side_models and fresh:
                    logger.warning(
                        "a SIDE MODEL (%s) processed this item despite "
                        "CLAUDE_CODE_DISABLE_NONESSENTIAL_TRAFFIC=1. That flag was measured to take this "
                        "call away; if it is back, the flag has stopped working. A "
                        "second model is reading the source text again — re-check the "
                        "licence position and re-measure before quoting usage.",
                        name,
                    )
                self.side_models.add(name)
            for bucket in buckets:
                if is_target:
                    bucket["prompt_tokens"] += prompt
                    bucket["output_tokens"] += output
                    bucket["cache_read_tokens"] += cache_read
                else:
                    # Side-model prompt and output together: the question it answers is
                    # "how much did a second model process", not "how did it split".
                    bucket["side_model_tokens"] += prompt + output

        if fresh:
            try:
                self.total_cost_usd += float(result.get("total_cost_usd") or 0.0)
            except (TypeError, ValueError):
                pass

    def usage_report(self) -> dict[str, Any]:
        """The manifest-shaped usage record for this run."""
        report: dict[str, Any] = {
            "fresh": dict(self.usage["fresh"]),
            "total_including_cached": dict(self.usage["total"]),
            "side_models": sorted(self.side_models),
            # Never billed — see the attribute's own note.
            "list_price_equivalent_usd_not_billed": round(self.total_cost_usd, 6),
            "stop_at_utilization": self.stop_at_utilization,
        }
        # Only present when the CLI actually reported it. Absent means "not reported",
        # which is the normal case and must not be recorded as 0 — a silent zero here
        # would read as "usage was nil" on a run that may have been near its ceiling.
        if self.last_utilization is not None:
            report["last_reported_utilization"] = self.last_utilization
        if self.limit_resets_at is not None:
            report["limit_resets_at_unix"] = self.limit_resets_at
            report["limit_resets_at_utc"] = datetime.fromtimestamp(
                self.limit_resets_at, tz=timezone.utc
            ).isoformat()
        if self.limit_type:
            report["limit_type"] = self.limit_type
        return report

    def merge_usage_from(self, others: list[ClaudeCLIClient]) -> None:
        """Fold other clients' usage into this one, so ``usage_report`` reads one total.

        For ``--workers``: each worker thread holds its own client, and without
        this the manifest's ``cli_usage`` would count only the main client — which makes
        no calls under ``--workers`` — and read zero for a run that spent real usage.
        Token buckets and the cost figure are summed; the limit state keeps the newest
        reset time and the highest reported utilization.
        """
        for other in others:
            for bucket, counts in other.usage.items():
                for name, value in counts.items():
                    self.usage[bucket][name] += value
            self.side_models |= other.side_models
            self.total_cost_usd += other.total_cost_usd
            if other.last_utilization is not None and (
                    self.last_utilization is None
                    or other.last_utilization > self.last_utilization):
                self.last_utilization = other.last_utilization
            if other.limit_resets_at is not None and (
                    self.limit_resets_at is None
                    or other.limit_resets_at > self.limit_resets_at):
                self.limit_resets_at = other.limit_resets_at
                self.last_rate_limit = dict(other.last_rate_limit)
                self.limit_type = other.limit_type or self.limit_type
            elif self.limit_type is None and other.limit_type:
                self.limit_type = other.limit_type

    # -- key ------------------------------------------------------------------------
    @property
    def api_key(self) -> str:
        """There is no key on this route — auth is the CLI's stored OAuth credential.

        Returned as a marker rather than raising, because the base class touches this
        for logging. Nothing is ever sent anywhere by this client directly.
        """
        return "<claude-code-subscription>"

    # -- request --------------------------------------------------------------------
    #: This route hashes the schema's shape into the key, unlike the base
    #: class. See :attr:`OpenRouterClient.KEYS_ON_TOOL_SCHEMA`.
    KEYS_ON_TOOL_SCHEMA: ClassVar[bool] = True

    def _tool_key_parts(
        self, tool: dict[str, Any] | None, tool_choice: str
    ) -> dict[str, Any]:
        """This route's tool-related :meth:`cache_key` inputs. See the base class.

        Three components rather than the base class's two, and each is load-bearing:

        * ``tool_name`` — identifies *which schema object we used*. The name is never
          sent: the CLI delivers ``--json-schema`` through a tool it always calls
          ``StructuredOutput``. ``None`` means the default verdict tool, whose name is
          ``cache_key``'s default, so nothing is appended and every existing CLI entry
          keeps its address.
        * ``tool_schema_sha`` — the schema's shape, so a reshape under an unchanged name
          invalidates itself. Empty for the default verdict tool.
        * ``tool_choice`` — the route's real mechanism, **not** the default ``"forced"``.
          :meth:`call` refuses any other value before this runs, so the incoming value is
          necessarily ``"forced"`` and always maps to the same string: this is a
          translation, not an override. It also namespaces this route's keys away from
          every existing one.

        Overriding this one method is what keeps eviction correct: ``evict``
        derives all three exactly as ``call`` does, because both call this.
        """
        return {
            "tool_name": (VERDICT_TOOL if tool is None else tool)["function"]["name"],
            "tool_schema_sha": _tool_schema_sha(tool),
            "tool_choice": _CLI_TOOL_MECHANISM,
        }

    def evict(
        self, *, item_id: str, prompt_condition: str, sub_condition: str,
        prompt_sha256: str, system_prefix: str = "", tool_choice: str = "forced",
        send_tools: bool = True, tool_name: str = "submit_verdict",
        tool: dict[str, Any] | None = None,
    ) -> bool:
        """Delete one cached response, addressed the way :meth:`call` addressed it.

        **Overridden because the inherited version could not address anything on this
        route.** The base signature has no ``tool_schema_sha`` and defaults
        ``tool_choice="forced"``, while ``call`` keys on a schema fingerprint and on
        ``"structured_output_schema"``. All three tool shapes mismatched, so every
        eviction here silently deleted nothing — which turns the truncation retry and
        RefChecker's empty-extraction retry into no-ops that burn no calls and fix
        nothing, leaving a bad cached response permanent.

        It never ran on a completed run (every ``claude_cli`` manifest recorded
        ``n_truncation_retries = 0``): a latent defect made safe.

        ``tool_name=`` alone cannot work here — a name does not determine a schema's
        shape, and the shape is in the key. Callers must pass ``tool=``; a caller that
        passes only a non-default ``tool_name`` is refused rather than allowed to compute
        an address that cannot exist.
        """
        # A picture-carrying call was cached under its composed id.
        item_id = self._media_ids.get(item_id, item_id)
        if tool is None and tool_name != VERDICT_TOOL["function"]["name"]:
            raise ClientError(
                f"evict({item_id!r}, tool_name={tool_name!r}) cannot address a cached "
                f"response on the Claude Code CLI route: the key carries the schema's "
                f"SHAPE (tool_schema_sha) and a name does not determine a shape. Pass "
                f"`tool=<the tool object that was sent>` instead. Refusing rather than "
                f"deleting nothing and reporting success."
            )
        parts = self._tool_key_parts(tool, tool_choice)
        path = self._cache_path(self.cache_key(
            item_id=item_id, prompt_condition=prompt_condition,
            sub_condition=sub_condition, prompt_sha256=prompt_sha256,
            system_prefix=system_prefix, send_tools=send_tools, **parts,
        ))
        try:
            path.unlink()
            return True
        except FileNotFoundError:
            return False
        except OSError as exc:
            logger.warning("could not evict cache entry %s: %s", path, exc)
            return False

    def build_argv(
        self,
        *,
        system_text: str,
        effort: str | None,
        schema: dict[str, Any] | None,
        stream_input: bool = False,
    ) -> list[str]:
        """The full ``claude`` command line for one verdict call.

        The prompt body is **not** here — it goes on stdin. A TRIVIA+ article runs to
        94,000 characters and Windows caps a command line at 32,767, so passing the
        user turn as argv would fail on the longest items in the corpus.

        ``schema=None`` omits ``--json-schema`` entirely, which is the only way to ask
        this route for **prose**. It is reached only from ``send_tools=False``, a
        value no arm and no condition sets — RefChecker's *extraction* stage is the sole
        caller, because its extractor returns ``("s", "p", "o")`` lines pulled out by
        regex and there is no verdict to constrain.

        **The flag used to be unconditional, and the resulting bug was silent rather
        than loud.** Measured on the real extraction prompt, same input, only this flag
        varying:

        =========================  ==========================================  ========
        request                    blocks returned                             triplets
        =========================  ==========================================  ========
        with ``--json-schema``     ``text`` **and** ``tool_use`` naming a       6
                                   verdict from the verdict enum (it said
                                   ``not_mentioned`` about a graph-extraction
                                   request)
        without (this branch)      ``text`` only, ``stop_reason: end_turn``     6
        =========================  ==========================================  ========

        The CLI emits the prose *alongside* the forced verdict, so ``content_text`` finds
        the triplets either way and extraction **appears to work**. What it actually
        sends is a different request from the one the OpenRouter arm sends — plus ~528
        tokens per call of an irrelevant tool definition (cache-creation 1,575 vs 1,047).
        A wrong answer that looks right is the failure mode this project keeps meeting;
        this branch is how it is avoided rather than detected later.
        """
        argv = [self.binary, *CLAUDE_CLI_BASE_FLAGS]
        # A request that carries pictures goes to stdin as one stream-json user message
        # with base64 image blocks. False on every text-only call, so
        # their argv is byte-identical to before (`test_the_default_cli_argv_is_byte_identical`).
        if stream_input:
            argv += ["--input-format", "stream-json"]
        # The full model id, never the `sonnet` alias: the
        # alias resolved to claude-sonnet-4-6, which would have silently measured a
        # different model than the registry claims.
        argv += ["--model", self.model]
        if effort is not None:
            argv += ["--effort", effort]
        argv += ["--system-prompt", system_text]
        if schema is not None:
            argv += ["--json-schema", json.dumps(schema, separators=(",", ":"))]
        return argv

    @staticmethod
    def _split_messages(
        messages: list[dict[str, str]], system_prefix: str
    ) -> tuple[str, str]:
        """OpenAI-style messages -> (system text, single user turn).

        The prompt files and ``PromptSet.render`` are untouched across routes, so
        ``prompt_sha256`` stays comparable — with the caveat that on this route it
        describes our prompt, not the whole prompt (the harness adds its own).
        """
        system_text = ""
        user_parts: list[str] = []
        for message in messages:
            if message.get("role") == "system" and not system_text:
                system_text = message["content"]
            else:
                user_parts.append(message.get("content", ""))
        if not any(part.strip() for part in user_parts):
            raise ClientError("messages carry no user turn to send")
        if system_prefix:
            if not system_text:
                raise ClientError(
                    f"system_prefix {system_prefix!r} was requested but the messages "
                    f"carry no system role to prepend it to"
                )
            system_text = system_prefix + system_text
        return system_text, "\n\n".join(part for part in user_parts if part.strip())

    # -- response -------------------------------------------------------------------
    @staticmethod
    def _child_env() -> dict[str, str]:
        """The environment the CLI subprocess runs in, with session state removed.

        See :data:`_STRIPPED_ENV_PREFIXES`. Everything else (PATH, HOME, USERPROFILE,
        APPDATA) is passed through untouched — the CLI needs them to find its own
        binary support files and the stored subscription credential.

        The strip runs first and the additions go on afterwards, and that order is
        load-bearing: every variable in :data:`_FORCED_CHILD_ENV` begins with ``CLAUDE``,
        which is a stripped prefix. Setting them before the filter — or relying on the
        parent to carry them — silently drops them, and the failure is invisible: the
        run works, produces correct verdicts, and quietly costs what it was meant to
        save.
        """
        import os

        env = {
            k: v for k, v in os.environ.items()
            if not any(k.upper().startswith(p) for p in _STRIPPED_ENV_PREFIXES)
        }
        env.update(_FORCED_CHILD_ENV)
        return env

    def _assert_model_actually_used(
        self, result: dict[str, Any], item_id: str
    ) -> None:
        """Fail loudly if the CLI served a model other than the one we asked for.

        This exists because it already happened. A variadic ``--tools`` ate the
        ``--model`` flag and the run completed normally on ``claude-opus-4-8[1m]`` —
        exit 0, a well-formed in-enum verdict, a clean prediction row, and a table that
        would have said "Sonnet". Nothing in the pipeline compared *requested* against
        *served*: a run that exits 0 is not evidence that it did what it was told.

        ``modelUsage`` keys carry suffixes (``claude-opus-4-8[1m]``), so the match is a
        prefix test. The side model is expected and ignored here; it is counted
        separately for the manifest.
        """
        model_usage = result.get("modelUsage") or {}
        if not model_usage:
            # Nothing to check against — do not invent a pass.
            logger.warning(
                "%s: CLI returned no modelUsage; cannot verify which model served "
                "this item", item_id,
            )
            return
        served_main = [
            name for name in model_usage
            if not name.startswith("claude-haiku")
        ]
        if not any(name.startswith(self.model) for name in served_main):
            raise ClientError(
                f"{item_id}: asked for {self.model!r} but the CLI served "
                f"{served_main or sorted(model_usage)}. This is a SILENT WRONG MODEL, "
                f"the exact failure a bare `--tools` caused on 2026-08-14 by eating "
                f"the --model flag. Refusing to record a verdict attributed to a model "
                f"that did not produce it."
            )

    @staticmethod
    def _parse_stream(
        stdout: str,
    ) -> tuple[list[dict[str, Any]], dict[str, Any], dict[str, Any]]:
        """Split stream-json into (content blocks, result event, rate-limit event).

        Unparseable lines are skipped rather than fatal: the CLI may interleave
        diagnostics, and a malformed line is not evidence about the verdict. A missing
        ``result`` event *is* fatal, and is raised by the caller.

        The third return value is the last ``rate_limit_event`` seen. Observed shape
        (anthropics/claude-code#50518)::

            {"status": "allowed", "resetsAt": 1729281600, "rateLimitType": "five_hour"}

        ``utilization`` is **absent while ``status`` is "allowed"** and appears only
        near a warning threshold — which is precisely the regime we want to stop in, so
        capturing it opportunistically is worth more than it looks. An empty dict here
        is normal and never an error: this event is not documented as guaranteed.
        """
        blocks: list[dict[str, Any]] = []
        result: dict[str, Any] = {}
        rate_limit: dict[str, Any] = {}
        for line in stdout.splitlines():
            line = line.strip()
            if not line or not line.startswith("{"):
                continue
            try:
                event = json.loads(line)
            except json.JSONDecodeError:
                continue
            if not isinstance(event, dict):
                continue
            etype = event.get("type")
            if etype == "assistant":
                content = (event.get("message") or {}).get("content")
                if isinstance(content, list):
                    blocks.extend(b for b in content if isinstance(b, dict))
            elif etype == "result":
                result = event
            elif etype == "rate_limit_event":
                # Either the event itself or a nested payload, depending on version.
                payload = event.get("rate_limit") or event.get("rateLimit") or event
                if isinstance(payload, dict):
                    rate_limit = payload
        return blocks, result, rate_limit

    def _other_models_with_output(self, result: dict[str, Any]) -> dict[str, int]:
        """Models other than the requested one that wrote output in this call.

        CLI >= 2.1.280 answers a request the safety classifiers block on the
        requested model by re-sending it to another model: on 7 CovidQA statements Opus
        5.5 wrote 0 output tokens and `claude-opus-5` wrote the verdict, and the served-
        model guard passed, because the requested model still appears in `modelUsage`.
        Whatever such a call returns is not the requested model's answer. The haiku side
        call reads and never answers, and is counted separately, so it is not one
        of these.
        """
        others: dict[str, int] = {}
        for name, usage in (result.get("modelUsage") or {}).items():
            if name.startswith("claude-haiku") or _same_model(name, self.model):
                continue
            output = int((usage or {}).get("outputTokens") or 0) if isinstance(usage, dict) else 0
            if output > 0:
                others[name] = output
        return others

    def _refusal_body(self, result: dict[str, Any], why: str) -> dict[str, Any]:
        """An Anthropic-shaped refusal: ``stop_reason: "refusal"`` and no content,
        so `src.parse` records it exactly as it records the API route's refusals — its
        own status and counter, never a label. ``why`` says which CLI behaviour it was."""
        return {
            "id": result.get("uuid") or result.get("session_id") or "",
            "type": "message",
            "role": "assistant",
            "model": self.model,
            "content": [],
            "stop_reason": "refusal",
            "stop_sequence": None,
            "usage": result.get("usage") or {},
            "refusal_detail": why,
        }

    def _synthesise_body(
        self, blocks: list[dict[str, Any]], result: dict[str, Any]
    ) -> dict[str, Any]:
        """Render the CLI's output as an Anthropic-shaped message body.

        ``src.parse`` already understands that shape (a ``content`` block list plus a
        top-level ``stop_reason``), so the parser, the truncation taxonomy, the
        refusal path and ``count_thinking_blocks`` all work unchanged. Nothing is
        invented: thinking blocks and the tool call are passed through as received,
        under their real names. The untouched CLI envelope is persisted alongside
        this in the cache entry under ``cli_raw``.
        """
        kept: list[dict[str, Any]] = []
        for block in blocks:
            btype = block.get("type")
            if btype in {"thinking", "text", "tool_use"}:
                kept.append(block)

        # The verdict as the CLI validated it against our schema. Preferred over
        # re-reading the tool_use block, because this is the field the CLI guarantees.
        structured = result.get("structured_output")
        has_tool_block = any(b.get("type") == "tool_use" for b in kept)
        if isinstance(structured, dict) and not has_tool_block:
            kept.append({
                "type": "tool_use",
                "id": f"cli_{uuid.uuid4().hex[:16]}",
                "name": STRUCTURED_OUTPUT_TOOL_NAME,
                "input": structured,
            })

        usage = result.get("usage") or {}
        return {
            "id": result.get("uuid") or result.get("session_id") or "",
            "type": "message",
            "role": "assistant",
            "model": self.model,
            "content": kept,
            # The CLI reports the underlying stop_reason; default to tool_use when a
            # verdict block is present, and to end_turn otherwise, so the truncation
            # taxonomy never sees an empty value it would have to guess about.
            "stop_reason": result.get("stop_reason")
            or ("tool_use" if kept and kept[-1].get("type") == "tool_use" else "end_turn"),
            "stop_sequence": None,
            "usage": usage,
        }

    # -- the call -------------------------------------------------------------------
    def call(  # noqa: PLR0912, PLR0915 — branch-per-failure-mode, mirrors src.client
        self,
        *,
        item_id: str,
        messages: list[dict[str, str]],
        prompt_condition: str,
        sub_condition: str,
        prompt_sha256: str,
        max_tokens: int = 512,
        reasoning: dict[str, Any] | None = None,
        omit_reasoning: bool = False,
        system_prefix: str = "",
        extra_body: dict[str, Any] | None = None,
        tool_choice: str = "forced",
        send_tools: bool = True,
        thinking: dict[str, Any] | None = None,
        output_config: dict[str, Any] | None = None,
        stream: bool = False,
        tool: dict[str, Any] | None = None,
        cache_prefix: str | None = None,
    ) -> CallResult:
        """One item's verdict call, from cache when possible.

        ``cache_prefix`` is the start of the user turn through its document, the same for every
        statement about that document. Given one, the turn goes to stdin as one stream-json message in two
        halves, the document's last block marked for the prompt cache (``media.DOCUMENT_CACHE_CONTROL``),
        so a later statement about the same document reads it back instead of paying for it again. The
        text sent is unchanged, and so is the cache key. ``None`` (every caller but ``src.run``'s direct
        path) sends exactly what it always did.

        ``tool`` names the schema object to send, in the same OpenAI-function shape
        :meth:`OpenRouterClient.call` already accepts, so one object serves all three
        transports. ``None`` means the default :data:`~src.client.VERDICT_TOOL` and
        reproduces the historical request **byte for byte** — same argv, same cache key —
        which ``test_the_default_cli_argv_is_byte_identical`` pins. Condition AR passes
        :data:`~src.rationale.RATIONALE_TOOL`.

        Only the schema travels on this route. The CLI delivers ``--json-schema``
        output through a tool it always names ``StructuredOutput``, so the tool's
        own ``name`` is never sent — it identifies *which schema object we used*, and it
        joins the cache key on the existing conditional-append discipline so an AR
        response can never be served to an A request.

        ``reasoning`` / ``extra_body`` are OpenRouter concepts and ``thinking`` is an
        Anthropic-API concept; all three are accepted only so the three clients share
        a signature. A non-empty value is a routing bug and is refused rather than
        silently dropped — the failure mode this project keeps finding is the quiet one.
        """
        if reasoning is not None:
            raise ClientError(
                f"{item_id}: `reasoning` is an OpenRouter body field. The CLI route "
                f"controls thinking depth with --effort only."
            )
        if extra_body:
            raise ClientError(
                f"{item_id}: extra_body {sorted(extra_body)} has no meaning on the "
                f"CLI route; refusing to drop it silently."
            )
        if thinking is not None:
            raise ClientError(
                f"{item_id}: `thinking` is an Anthropic-API body field and the CLI "
                f"exposes no equivalent. On this route adaptive thinking is the "
                f"model default and depth is set by --effort; an arm carrying an "
                f"explicit thinking payload cannot be honoured, so it is refused "
                f"rather than silently ignored."
            )

        if tool_choice != "forced":
            raise ClientError(
                f"{item_id}: tool_choice={tool_choice!r} has no meaning on the CLI "
                f"route — there is no tool_choice parameter to set. Structure comes "
                f"from --json-schema. An arm asking for anything else is misconfigured."
            )

        effort = (output_config or {}).get("effort")

        # A message that links a picture is sent with each picture in place (stdin as one
        # stream-json user message), and what is sent joins the key through the item id. `None`
        # for every text-only request, which is built and keyed byte for byte as before.
        media_plan = media.plan(messages)
        if media_plan is not None:
            media.require_support(self.spec)
            item_id = self._media_item_id(item_id, media_plan)

        # `tool=None` is the default verdict tool and reproduces the historical request exactly: the
        # name is `submit_verdict`, which is `cache_key`'s default, so nothing is
        # appended to the key and the existing CLI cache entries keep their addresses.
        active_tool = VERDICT_TOOL if tool is None else tool
        schema = active_tool["function"]["parameters"]
        # Through the shared accessor, so `evict` computes the same key. It
        # supplies `tool_name`, the schema-shape fingerprint and this route's real
        # `tool_choice` mechanism, and `evict` calls the very same method.
        tool_key_parts = self._tool_key_parts(tool, tool_choice)
        tool_name = tool_key_parts["tool_name"]
        tool_schema_sha = tool_key_parts["tool_schema_sha"]

        key = self.cache_key(
            item_id=item_id, prompt_condition=prompt_condition,
            sub_condition=sub_condition, prompt_sha256=prompt_sha256,
            system_prefix=system_prefix,
            # `tool_name`, `tool_schema_sha` and this route's `tool_choice` all come
            # from `_tool_key_parts`, and all three are persisted below under the same
            # names, so every entry can recompute its own key from itself. A component
            # that joins the key without being persisted leaves entries that cannot state
            # their own key — which is what
            # `test_real_cached_responses_are_still_addressable` exists to catch.
            **tool_key_parts,
            send_tools=send_tools,
        )
        system_text, user_text = self._split_messages(messages, system_prefix)

        if not self.disable_cache:
            cached = self._read_cache(key)
            if cached is not None:
                stale = ""
                if "effort" in cached and cached["effort"] != effort:
                    stale = f"effort {cached['effort']!r} != {effort!r}"
                # An answer written by a fallback model is not this model's.
                # Entries cached before the check existed are re-asked, never served; an
                # entry already recorded as a refusal is served as one.
                if (not stale
                        and (cached.get("response") or {}).get("stop_reason") != "refusal"):
                    others = self._other_models_with_output(cached.get("cli_raw") or {})
                    if others:
                        stale = (f"its answer was written by {sorted(others)}, the CLI's "
                                 f"fallback, not {self.model} itself")
                if stale:
                    logger.warning(
                        "cache entry %s for %s was generated under a different request "
                        "config (%s); re-calling rather than serving it",
                        key[:12], item_id, stale,
                    )
                else:
                    self.stats.cached += 1
                    # The tag, not the display name — see the fresh-call site below.
                    self.stats.providers.add(self.spec.provider_tag)
                    # The untouched CLI envelope was persisted, so a cached replay can
                    # still be accounted — into the `total` bucket only, never `fresh`.
                    # Subscription usage is what fresh calls consumed; a replay costs
                    # nothing and must not inflate it.
                    self._account(cached.get("cli_raw") or {}, fresh=False)
                    return CallResult(
                        item_id, key, cached.get("response", {}), from_cache=True
                    )

        argv = self.build_argv(
            system_text=system_text, effort=effort,
            # `send_tools=False` asks this route for prose, which means omitting
            # `--json-schema` altogether. Every arm and every condition leaves this True,
            # so the direct detector's argv is byte-identical — pinned by
            # `test_the_default_cli_argv_is_byte_identical`. RefChecker's extraction
            # stage is the only caller that sets it False.
            #
            # Not gated on `tool is None`: that would silently un-schema condition A.
            schema=schema if send_tools else None,
            stream_input=media_plan is not None or bool(media.document_cut(user_text, cache_prefix)),
        )
        # With a document prefix, the document's last block carries the cache mark. Without one, a
        # text-only turn is plain stdin exactly as before.
        if media_plan is not None or media.document_cut(user_text, cache_prefix):
            stdin_text = media.claude_stream_message(user_text, cache_prefix=cache_prefix)
        else:
            stdin_text = user_text
        request_timeout = self.timeout_for(max_tokens)

        last_error = ""
        attempt = 0
        while attempt < self.max_attempts:
            attempt += 1
            self._pace()
            started = time.monotonic()
            self._last_call_at = started
            try:
                done = subprocess.run(  # noqa: S603 — fixed argv, no shell
                    argv,
                    input=stdin_text,
                    capture_output=True,
                    text=True,
                    encoding="utf-8",
                    errors="replace",
                    timeout=request_timeout,
                    cwd=str(self._cwd),
                    env=self._child_env(),
                )
            except subprocess.TimeoutExpired:
                # Timeouts get two attempts, not five. Every attempt reached the
                # service and consumed subscription usage.
                self.stats.timeouts += 1
                last_error = f"claude CLI timed out after {request_timeout:.0f}s"
                # Per-statement time limit: subprocess.run has already killed this one `claude -p`.
                self._skip_timed_out_item(item_id, request_timeout)
                if attempt >= 2:
                    raise ClientError(
                        f"{item_id} timed out {attempt}x at {request_timeout:.0f}s. "
                        f"Not retrying further. Record it as a parse_failure."
                    ) from None
                self.stats.retries += 1
                self._sleep_backoff(attempt, reason="timeout")
                continue
            except OSError as exc:
                raise FatalAPIError(
                    f"could not execute the claude CLI at {self.binary!r}: {exc}"
                ) from exc

            elapsed = time.monotonic() - started
            blocks, result, rate_limit = self._parse_stream(done.stdout)
            combined = f"{done.stdout[-2000:]}\n{done.stderr[-2000:]}".lower()
            self._note_rate_limit(rate_limit)

            # --- authentication: fatal, never retried ---------------------------
            if any(marker in combined for marker in
                   ("not logged in", "please run /login", "invalid api key",
                    "authentication_error", "oauth token has expired")):
                raise FatalAPIError(
                    "the Claude CLI is not authenticated (or its subscription token "
                    "has expired). Run `claude` and `/login` to re-authenticate. "
                    f"Not retried. CLI said: {done.stderr.strip()[:300]}"
                )

            refusal_why = ""
            if done.returncode != 0 or not result or result.get("is_error"):
                detail = (
                    result.get("result")
                    or done.stderr.strip()
                    or done.stdout.strip()[-400:]
                    or f"exit code {done.returncode}"
                )
                last_error = f"claude CLI failed: {str(detail)[:400]}"
                kind = classify_limit_failure(combined)
                # First, and never retried: a spent allowance is a whole-run
                # condition. Backoff cannot refill a 5-hour window, and treating this
                # as a per-item failure writes a fake parse_failure for every remaining
                # item.
                if kind == "exhausted":
                    raise self._limit_exhausted(str(detail)[:300])
                # A usage-policy refusal is the service's answer about this
                # request, not a transient failure. Recorded once as a refusal, never
                # retried — it carries an api_error_status, which read as transient.
                if any(marker in combined for marker in _REFUSAL_MARKERS):
                    refusal_why = (f"the CLI reported a usage-policy refusal: "
                                   f"{str(detail)[:200]}")
                else:
                    transient = (
                        kind == "transient"
                        or bool(result.get("api_error_status"))
                    )
                    if transient:
                        self.stats.http_5xx += 1
                        self.stats.retries += 1
                        self._sleep_backoff(attempt, reason="cli-transient")
                        continue
                    # Not recognisably transient. Still worth one retry — a
                    # subscription usage window can clear — but never cached: a transient
                    # failure must not freeze into a permanent parse_failure.
                    if attempt < self.max_attempts:
                        self.stats.retries += 1
                        self._sleep_backoff(attempt, reason="cli-error")
                        continue
                    raise ClientError(f"{item_id}: {last_error}")

            if not refusal_why:
                # Before anything is recorded: did we get the model we asked for?
                self._assert_model_actually_used(result, item_id)
                # ...and did another model write the answer? CLI >= 2.1.280
                # re-sends a request the classifiers block to a fallback model, and the
                # guard above still passes because the requested model is listed too.
                others = self._other_models_with_output(result)
                if others:
                    refusal_why = (
                        f"another model, {sorted(others)}, wrote output in this call (the "
                        f"CLI's automatic fallback), so the answer cannot be attributed "
                        f"to {self.model}")
            if refusal_why:
                logger.warning("%s: recorded as a REFUSAL, not a verdict — %s",
                               item_id, refusal_why)
                body = self._refusal_body(result or {}, refusal_why)
            else:
                body = self._synthesise_body(blocks, result)
            self.stats.calls += 1
            # The tag, not the display name. `assert_provider_constant` compares the
            # pinned provider against what was observed, and on this route nothing
            # observes a provider — the CLI reports none — so the honest value is the
            # identity we pinned. (The other clients seed the display name and get
            # away with it only because theirs match their tag modulo case.)
            self.stats.providers.add(self.spec.provider_tag)

            # --- accounting the manifest needs ---------------------------------
            self._account(result, fresh=True)

            if not self.disable_cache:
                self._write_cache(key, {
                    "cache_key": key,
                    "item_id": item_id,
                    "model": self.model,
                    "provider_requested": self.provider,
                    "prompt_condition": prompt_condition,
                    "sub_condition": sub_condition,
                    "prompt_sha256": prompt_sha256,
                    # No sampling parameters exist on this route at all — recorded as
                    # null so the artefact says "not sent", not merely "not recorded".
                    "seed": None,
                    "temperature": None,
                    "top_p": None,
                    # Descriptive only. The CLI has no max_tokens flag; this is what
                    # the arm means, never what was sent.
                    "max_tokens_declared_not_sent": max_tokens,
                    "effort": effort,
                    "system_prefix": system_prefix,
                    # Byte-identical to the value fed to `cache_key` above, so this
                    # entry's key is always recomputable from the entry itself.
                    "tool_choice": _CLI_TOOL_MECHANISM,
                    # Byte-identical to the value fed to `cache_key` above, for the same
                    # reason `tool_choice` is: an entry must be able to state its own key.
                    "tool_name": tool_name,
                    # Byte-identical to the value fed to `cache_key` above. Empty
                    # string on the default verdict tool, exactly as the key sees it.
                    "tool_schema_sha": tool_schema_sha,
                    "send_tools": send_tools,
                    "cli_binary": self.binary,
                    # Which account produced this response. Deliberately not
                    # in the cache key: the model's answer does not depend on whose
                    # subscription paid for it, and keying on the account would throw
                    # away every cached item the moment you switch seats — destroying
                    # the resumability this route depends on. Recorded so the question
                    # "which account produced this row?" stays answerable afterwards,
                    # which it is not if the field is absent. Empty on entries written
                    # before this field existed, and that is what absence means: unknown,
                    # not none.
                    "cli_account": self.account_label,
                    # The exact command line, with the system prompt replaced by a
                    # marker rather than dropped — an argv with a flag and no value
                    # reads like a bug when you come back to it. The prompt itself is
                    # already pinned by prompt_sha256 (with the caveat that on this
                    # route it hashes our prompt, not the whole prompt).
                    "cli_argv_prompt_elided": [
                        "<system_prompt: see prompt_sha256>" if a == system_text else a
                        for a in argv
                    ],
                    "attempts": attempt,
                    "elapsed_s": round(elapsed, 3),
                    "timeout_s": round(request_timeout, 1),
                    # What the pictures were, when there were any (never their bytes).
                    **({"media": {"images": media_plan.n_images,
                                  "image_bytes": media_plan.image_bytes,
                                  "digest": media_plan.digest}}
                       if media_plan is not None else {}),
                    # Normalised, Anthropic-shaped view the parser reads...
                    "response": body,
                    # ...and the untouched CLI envelope beside it, so nothing is lost.
                    "cli_raw": result,
                })
            return CallResult(item_id, key, body, from_cache=False, attempts=attempt,
                              http_status=200, elapsed_s=elapsed)

        raise ClientError(
            f"giving up on {item_id} after {self.max_attempts} attempts. "
            f"Last error: {last_error}"
        )
