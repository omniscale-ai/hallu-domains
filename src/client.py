"""OpenRouter client: the request format, the response cache and the retry policy.

Non-negotiables enforced here rather than left to the caller:

* **`response_format` and `structured_outputs` are never sent.** The free endpoint
  does not support them. With `require_parameters: true` the request fails; with it
  false the parameter is *silently dropped*, which is worse — you would believe you had
  schema-constrained output and you would not. Structure comes from the forced tool
  call. :data:`_BANNED_PARAMS` makes this an assertion, not a convention.
* **Only the nine supported parameters are sent**, with `require_parameters: true`, so a
  future endpoint change fails loudly instead of degrading quietly.
* **The provider is pinned** (`allow_fallbacks: false`). OpenRouter routes the same
  model id to whichever providers can serve it, and providers may serve different
  quantizations — an unpinned run can silently mix them across the two benchmarks, and
  you would then be measuring quantization, not domain.
* **Disk cache** keyed by `sha256(model + provider + prompt_condition + sub_condition +
  item_id + prompt_hash)`. A cached key is never re-called. The run spans days across
  quota resets, so resumability is a hard requirement.
* **The full raw response body is persisted** for every call. Re-running to recover it
  costs another day of quota.

**The API key never appears in a log line, a cached file, or an error message.** Request
headers are constructed at the call site and never stored; failures log the status code
and response body only. If the key must appear in a diagnostic, `quota.redact` shows
eight characters.
"""

from __future__ import annotations

import hashlib
import json
import logging
import random
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, ClassVar, Final

from src.models import (
    ModelSpec, UnsupportedParameterError, assert_params_supported, get_model,
    refuse_paid_nemotron,
)
from src import media
from src.paths import resolve_cache_dir
from src.quota import ENV_VAR, load_api_key, redact

logger = logging.getLogger(__name__)

__all__ = [
    "CHAT_ENDPOINT",
    "CallResult",
    "ClientError",
    "DailyQuotaExhausted",
    "FatalAPIError",
    "OpenRouterClient",
    "VERDICT_TOOL",
]

CHAT_ENDPOINT: Final[str] = "https://openrouter.ai/api/v1/chat/completions"

#: Defaults kept so that constructing a bare ``OpenRouterClient()`` still means the
#: Nemotron free endpoint, exactly as it did before ``src/models.py`` existed. Every
#: response cached under the completed arms therefore stays addressable — see
#: :meth:`OpenRouterClient.cache_key`.
MODEL_ID: Final[str] = "nvidia/nemotron-3-ultra-550b-a55b:free"
PROVIDER: Final[str] = "nvidia"
SEED: Final[int] = 20260731

#: The forced verdict tool. A single-argument function with an enum gives the same guarantee
#: a JSON schema would.
VERDICT_TOOL: Final[dict[str, Any]] = {
    "type": "function",
    "function": {
        "name": "submit_verdict",
        "description": "Record the verdict for the CANDIDATE statement.",
        "parameters": {
            "type": "object",
            "properties": {
                "verdict": {
                    "type": "string",
                    "enum": ["supported", "contradicted", "not_mentioned"],
                    "description": "How the CANDIDATE stands with respect to the SOURCE.",
                }
            },
            "required": ["verdict"],
            "additionalProperties": False,
        },
    },
}
TOOL_CHOICE: Final[dict[str, Any]] = {
    "type": "function",
    "function": {"name": "submit_verdict"},
}

#: The tool a call uses unless one is passed. Named so the cache key can tell "the
#: default" from "something else" without importing the parser.
_DEFAULT_TOOL_NAME: Final[str] = "submit_verdict"


def tool_schema_sha(tool: dict[str, Any] | None) -> str:
    """The tool's shape as a 12-hex fingerprint, or ``""`` for the default verdict tool.

    **A tool's name does not determine its shape, and the shape is what the model was
    actually asked for.** With only the name in the cache key, reshaping a schema under an
    unchanged name re-serves the old shape's answers (a stale cached answer that is never
    re-fetched), and the change then *looks like it did nothing*, which is precisely the
    conclusion it would be used to draw. This happened twice: when the rationale
    condition's nine audit fields moved inside one wrapper, and again when they were
    flattened back out for the HTTP route.

    **One implementation for the whole codebase.** Both routes fingerprint a schema — the
    CLI route in the key, this one at read time (see
    :meth:`OpenRouterClient._tool_schema_differs`) — and two copies of a digest function
    that must agree byte-for-byte is how they stop agreeing.

    ``sort_keys=True`` so the digest tracks the schema's content rather than the order a
    dict literal happens to be written in: reordering two properties is not a different
    request and must not cost a re-run. Truncated to 12 hex characters — it is a cache
    discriminator, not a security boundary.

    Empty for ``None``, which is the default verdict tool. That is load-bearing on the CLI route,
    where the value is a key component and ``""`` appends nothing, leaving every entry
    that predates the fingerprint byte-identically addressable.
    """
    if tool is None:
        return ""
    return hashlib.sha256(
        json.dumps(tool["function"]["parameters"], sort_keys=True,
                   separators=(",", ":")).encode("utf-8")
    ).hexdigest()[:12]

#: Sending any of these is a bug, not a preference. See the module docstring.
_BANNED_PARAMS: Final[frozenset[str]] = frozenset({
    "response_format", "structured_outputs", "top_k", "logit_bias", "stop",
    "frequency_penalty", "presence_penalty", "repetition_penalty", "min_p",
})

#: 20 req/min is the documented ceiling; 3.2s keeps a margin under it.
_MIN_INTERVAL_SECONDS: Final[float] = 3.2
_MAX_ATTEMPTS: Final[int] = 5
_BACKOFF_BASE: Final[float] = 2.0
_CONSECUTIVE_429_IS_DAILY_CAP: Final[int] = 4

#: **Not every 429 is a quota 429, and treating them alike ends runs that should
#: continue.**
#:
#: Observed live on `google/gemma-4-31b-it:free`, with the account's own
#: `usage_daily` sitting at **0**:
#:
#:     {"error": {"code": 429, "metadata": {
#:        "limit_source": "upstream_provider_shared_pool",
#:        "raw": "... is temporarily rate-limited upstream. Please retry shortly ..."}}}
#:
#: That is the *provider's* free pool being busy — shared across OpenRouter's entire
#: user base — not this account's daily allowance. The two call for opposite responses:
#: a spent daily cap means stop and come back tomorrow, while upstream congestion means
#: wait longer and keep going. Conflating them made a busy minute look like a spent day
#: and aborted the run with 299 items unattempted.
#:
#: Nemotron never surfaced this because its `nvidia` endpoint is not a shared free pool.
#: The distinction only became visible with a second model, which is the argument for
#: keeping both in the pipeline rather than swapping one out.
_UPSTREAM_POOL_MARKERS: Final[tuple[str, ...]] = (
    "upstream_provider_shared_pool",
    "temporarily rate-limited upstream",
    "rate-limited upstream",
)

#: **Congestion retries are cheap, and the first version of this policy assumed the
#: opposite.** Measured live on `google/gemma-4-31b-it:free`:
#:
#: * **68 consecutive requests left `usage_daily` at 0.** An upstream-pool 429 is rejected
#:   *before* it reaches our allowance, so retrying one costs nothing but wall-clock. There
#:   is no budget to conserve, which is the whole premise the old backoff was built on.
#: * **A steady 3.5 s cadence got through on attempt 9, in 38 s.** OpenRouter's own uptime
#:   graph for this endpoint reads ~5%, and the observed rate was ~11% — so the pool is not
#:   "busy until it isn't", it is a lottery you win by buying tickets steadily.
#:
#: The old policy — exponential 15/30/60/120 s inside a 5-attempt budget shared with real
#: errors — was therefore wrong twice over. It spent 225 s to buy 5 tickets where 38 s
#: bought 9, and it let free rejections exhaust the budget reserved for genuine failures.
#: The dashboard graph and the API's `uptime_last_30m: 100` contradicted each other; the
#: graph was right.
#:
#: So: a short steady interval, a large separate budget, and congestion never consumes a
#: general attempt. ~4 s × 60 ≈ 4 minutes of patience per item, which at an 11% per-try
#: rate clears with probability ~0.999.
#:
#: The 60 are attempts, so their length in minutes follows the pacing: ~4.5 min at
#: 3.2 s, ~10 min at the 9.6 s a free model's 3 workers keep. A model may set a time
#: limit instead, ``ModelSpec.congestion_patience_s`` (MiMo: 10 min).
_CONGESTION_INTERVAL_S: Final[float] = 4.0
_CONGESTION_MAX_ATTEMPTS: Final[int] = 60


#: **A 404 is not always "the model does not exist".** Observed live on
#: `nvidia/nemotron-3-ultra-550b-a55b:free`, mid-run, on a model id that had already
#: served 259 calls in that same run:
#:
#:     HTTP 404 {"error":{"message":"Provider returned error","code":404,
#:               "metadata":{"raw":"","provider_name":"..."}}}
#:
#: That is OpenRouter **passing an upstream failure through** with a 404 wrapper and an
#: empty `raw` body — the same class of event as an HTTP 200 carrying an `error` object
#: and as a plain 5xx: transient, provider-side, and retryable. Without a branch for it,
#: it fell to the catch-all `not response.ok` and raised immediately, with **no retry
#: and no backoff**. `run.py` then correctly recorded a per-item `parse_failure` and
#: continued — so the run "succeeded" while silently losing **41 of 300 items (13.7%)**,
#: far past the 5% stratum-voiding threshold.
#:
#: The narrow fix matters: a **bare** 404 really can mean a wrong or retired model id
#: (it is the documented failure for a date-suffixed Anthropic id), and retrying that
#: five times would just delay a clear configuration error. So only a 404 whose body
#: identifies it as a provider passthrough is retried; anything else stays fatal.
_UPSTREAM_PASSTHROUGH_MARKERS: Final[tuple[str, ...]] = (
    "provider returned error",
    "provider_name",
)


def _is_upstream_passthrough(payload: str) -> bool:
    """Whether a non-2xx body is OpenRouter relaying a provider-side failure.

    Matched on body text for the same reason :func:`_is_upstream_congestion` is:
    OpenRouter has moved this information between `metadata.raw`, `metadata.provider_name`
    and the top-level message before. A false positive costs a few seconds of backoff;
    a false negative costs the item, silently.
    """
    lowered = payload.lower()
    return any(marker in lowered for marker in _UPSTREAM_PASSTHROUGH_MARKERS)


def _read_body_by(response: Any, deadline: float) -> None:
    """Read a streamed response body, raising ``requests.Timeout`` at ``deadline``.

    A response sent in pieces (OpenRouter's keep-alive bytes) is checked against the
    monotonic clock after every piece, so the limit holds however lively the connection
    is. A piece that never arrives is caught by the request's own read timeout, which
    ``timeout_for`` has already capped at the same limit. The body is then stored on the
    response so ``.text`` and ``.json()`` work exactly as for an unstreamed one.
    """
    import requests

    chunks: list[bytes] = []
    try:
        for chunk in response.iter_content(chunk_size=None):
            if chunk:
                chunks.append(chunk)
            if time.monotonic() > deadline:
                response.close()
                raise requests.Timeout("no complete answer before the wall-clock limit")
    except requests.exceptions.ConnectionError as exc:
        if "timed out" in str(exc).lower():      # a read timeout while streaming
            raise requests.Timeout(str(exc)) from exc
        raise
    response._content = b"".join(chunks)
    response._content_consumed = True


def _is_upstream_congestion(payload: str) -> bool:
    """Whether a 429 body says the *provider's* shared pool is busy.

    Matched on the body text rather than a parsed field, deliberately: OpenRouter has
    moved this information between `metadata.raw`, `metadata.limit_source` and the
    top-level message before, and a missed rename would silently restore the bug this
    function exists to prevent. A false positive costs one longer sleep; a false
    negative costs the rest of the run.
    """
    lowered = payload.lower()
    return any(marker in lowered for marker in _UPSTREAM_POOL_MARKERS)

#: Generation rate used to size the per-request timeout. Measured over three
#: `reasoning_effort: high` probe calls: 24.3, 26.1 and 29.8 completion tok/s including
#: time-to-first-token. This is **half** the slowest of those, on purpose — an over-long
#: timeout costs only wall-clock, while an under-short one costs a quota call *and*
#: loses the item, because every attempt reached the API and was billed against the
#: daily cap.
_ASSUMED_TOKENS_PER_S: Final[float] = 12.0

#: Fixed allowance for connection, prompt processing and time-to-first-token. The
#: longest prompt in either benchmark is ~28.6K tokens (a 93K-char TRIVIA+ article),
#: which the probe processed inside this budget.
_TIMEOUT_OVERHEAD_S: Final[float] = 60.0

#: Floor under the derived timeout, because the formula above scales with **output**
#: size while a `direct` call is bound by its **input**. A TRIVIA+ article is ~23K
#: prompt tokens and takes real time to process no matter that only ~12 tokens come
#: back, but `max_tokens=512` contributes just 43 s — so `direct` was sized at 103 s
#: against a slowest-observed 51.5 s over 560 calls. **2x margin on the arm the census
#: runs 2,861 times**, on a distribution whose worst call is 32x its median. The
#: reasoning arms are unaffected: their derived values are already far above this.
#: 180 s gives `direct` ~3.5x its observed worst and costs nothing unless a call hangs.
_MIN_TIMEOUT_S: Final[float] = 180.0

#: A timeout is the failure mode where retrying helps least: if generation genuinely
#: needs longer than the budget, it will need it again on the retry. Every attempt is
#: billed, so an unbounded retry on a slow item drains the daily cap for nothing.
#: Two attempts, then let the item become a `parse_failure` and be visible in the tables.
_MAX_TIMEOUT_ATTEMPTS: Final[int] = 2


class ClientError(RuntimeError):
    """Base class for client failures."""


class FatalAPIError(ClientError):
    """401 or 402 — never retried."""


class DailyQuotaExhausted(ClientError):
    """Sustained 429s, or the local pacing budget is spent. Today is done."""


class ItemTimeLimitExceeded(ClientError):
    """One statement's answer ran past the model's per-statement limit.

    A ``ClientError``, so `src.run` records it per item and carries on, as missing data
    with ``failure_kind: "time_limit"`` — never a label. The client never retries it;
    `src.run` asks the statement once more after all the others only where the model's
    ``retry_time_limited`` is on. Raised only when a client carries
    ``item_time_limit_s``, which `src.run` sets from the ModelSpec.
    """


@dataclass
class CallResult:
    """One call's outcome, whether served from cache or from the API."""

    item_id: str
    cache_key: str
    body: dict[str, Any]
    from_cache: bool
    attempts: int = 1
    http_status: int | None = None
    elapsed_s: float = 0.0


@dataclass
class ClientStats:
    calls: int = 0
    cached: int = 0
    retries: int = 0
    http_429: int = 0
    #: The subset of `http_429` that was the provider's shared free pool being busy
    #: rather than this account's quota. Counted separately because it is the number
    #: that decides whether a free endpoint is viable for a multi-thousand-call run.
    upstream_429: int = 0
    http_5xx: int = 0
    timeouts: int = 0
    #: HTTP 200 responses carrying an upstream `error` object — retried, never cached.
    upstream_errors: int = 0
    providers: set[str] = field(default_factory=set)


class OpenRouterClient:
    """Cached, rate-paced, provider-pinned client for the verdict task."""

    def __init__(
        self,
        *,
        cache_dir: Path | str = "cache",
        spec: ModelSpec | None = None,
        model: str | None = None,
        provider: str | None = None,
        seed: int = SEED,
        api_key: str | None = None,
        timeout: float | None = None,
        min_interval_s: float = _MIN_INTERVAL_SECONDS,
        max_attempts: int = _MAX_ATTEMPTS,
        daily_budget: int | None = None,
        env_file: Path | str = ".env",
    ) -> None:
        """
        Args:
            spec: the :class:`~src.models.ModelSpec` to run against. Omitting it keeps
                the pre-registry behaviour — the Nemotron free endpoint — so existing
                callers, tests and cached responses are unaffected.
            model, provider: legacy overrides, still honoured. When given alongside
                ``spec`` they win, which is what lets a test point a real spec at a
                throwaway model id.
        """
        # A bare --cache-dir NAME lives under caches/, or where it already is (src/paths.py).
        self.cache_dir = resolve_cache_dir(cache_dir)
        self.cache_dir.mkdir(parents=True, exist_ok=True)
        self.spec = spec if spec is not None else get_model("nemotron")
        # Route guard, on the base class only: an Anthropic-route spec pushed through
        # this transport would send temperature/top_p/seed to an API that rejects the
        # first two and lacks the third, and would miss the thinking payloads entirely.
        # `AnthropicClient` subclasses this and re-checks the opposite direction.
        if type(self) is OpenRouterClient and self.spec.provider_api != "openrouter":
            raise ClientError(
                f"{self.spec.key} is served by provider_api="
                f"{self.spec.provider_api!r}, not OpenRouter. Construct the matching "
                f"client (src/client_anthropic.AnthropicClient) — run.py's route "
                f"dispatch does this from the spec."
            )
        # The registry's Nemotron entry carries exactly the old constants, so an
        # unparameterised client hashes to exactly the old cache keys.
        self.model = model if model is not None else self.spec.model_id
        self.provider = provider if provider is not None else self.spec.provider_tag
        self.seed = seed
        self.timeout = timeout
        self.min_interval_s = min_interval_s
        self.max_attempts = max_attempts
        self.daily_budget = daily_budget
        self._env_file = env_file
        self._api_key = api_key
        self._last_call_at = 0.0
        self._consecutive_429 = 0
        self.stats = ClientStats()
        #: Set by `src.run` from ``ModelSpec.item_time_limit_s``, and only there,
        #: so graph and brief generation keep their long timeouts. When set, it caps
        #: every request's timeout and a timed-out statement is skipped, not retried.
        self.item_time_limit_s: float | None = None
        #: Plain item id -> the id a picture-carrying request was cached under
        #: (``<id>#media:<12 hex>``), so ``evict`` addresses exactly what ``call`` wrote.
        self._media_ids: dict[str, str] = {}

    # -- key ----------------------------------------------------------------------
    @property
    def api_key(self) -> str:
        """Loaded lazily so constructing a client never requires a key."""
        if self._api_key is None:
            self._api_key = load_api_key(env_file=self._env_file)
        return self._api_key

    # -- cache --------------------------------------------------------------------
    #: Does this transport's cache key carry the tool schema's shape? Declared rather
    #: than inferred, because the answer differs per route and the difference is easy to
    #: get silently wrong: the Claude Code CLI route puts the fingerprint in the key,
    #: this one deliberately does not and validates it on read instead.
    #: Anything that recomputes a key from a persisted entry — notably
    #: ``test_real_cached_responses_are_still_addressable`` — must consult this, because
    #: an entry records the fingerprint on both routes while only one hashes it.
    #: Pinned against what :meth:`_tool_key_parts` actually returns, so the flag and the
    #: behaviour cannot drift apart.
    KEYS_ON_TOOL_SCHEMA: ClassVar[bool] = False

    def _tool_key_parts(
        self, tool: dict[str, Any] | None, tool_choice: str
    ) -> dict[str, Any]:
        """The :meth:`cache_key` components a *sent tool* contributes, on this route.

        **One method per transport, called by both ``call`` and ``evict``, so the two
        cannot disagree about a key.** They once did: on the Claude Code CLI route
        ``call`` keyed on ``tool_choice="structured_output_schema"`` plus a
        ``tool_schema_sha``, while ``evict`` — which has neither parameter — computed
        ``tool_choice="forced"`` and no sha. Measured on all three tool shapes:

            default tool   call=737958751bc0  evict=6751057511d7   MISMATCH
            LABEL_TOOL     call=1e72c1c15aa2  evict=17357a26d886   MISMATCH
            joint_labels   call=8b7624f9cd6b  evict=f4e96e768fc5   MISMATCH

        So every eviction on that route deleted nothing, which made the truncation
        retry and RefChecker's empty-extraction retry silent no-ops: a bad cached
        response would never be re-fetched. It never fired on a completed run (every
        ``claude_cli`` manifest recorded ``n_truncation_retries = 0``).

        **This base implementation deliberately does not contribute
        ``tool_schema_sha``, and adding it here would be a regression, not a fix.**
        Mirroring ``call`` exactly is what this method is *for* — "improving" one side of
        it recreates the very divergence it exists to prevent — and on this route the
        shape is deliberately outside the key: putting it in re-addresses every entry
        written under a custom tool (~2,000 committed RefChecker check responses, plus
        condition ``AR``'s), orphaning them and re-spending days of quota to regenerate
        answers already on disk.

        **The gap this leaves is nevertheless closed** — by
        :meth:`_tool_schema_differs`, which persists the fingerprint and compares it when
        the entry is *read*, so a reshaped schema invalidates itself while every existing
        key keeps its address. Addressing an entry and validating one are different jobs;
        this method does the first and only the first.
        """
        return {
            "tool_name": (
                _DEFAULT_TOOL_NAME if tool is None else tool["function"]["name"]
            ),
            "tool_choice": tool_choice,
        }

    def cache_key(
        self, *, item_id: str, prompt_condition: str, sub_condition: str,
        prompt_sha256: str, system_prefix: str = "", tool_choice: str = "forced",
        send_tools: bool = True, tool_name: str = _DEFAULT_TOOL_NAME,
        tool_schema_sha: str = "",
    ) -> str:
        """The cache key. Any change to model, provider, condition or prompt busts it.

        ``system_prefix`` is appended **only when it is non-empty**, and that
        conditional is load-bearing rather than a micro-optimisation. Appending it
        unconditionally would add a trailing ``\\x00`` to the material and change the
        digest for every arm that has no prefix — silently orphaning ~4,000 cached
        Nemotron responses and re-spending days of quota to regenerate answers we
        already hold. With the guard, a run that sends no prefix hashes **byte-for-byte
        as it did before this parameter existed**, which
        ``test_cache_key_itself_is_unchanged`` pins.

        The prefix has to be *in* the key when it is present, though: ``<|think|>`` is
        the whole difference between a thinking and a non-thinking response, and the
        key's six base components would not otherwise see it.
        """
        parts = [
            self.model, self.provider, prompt_condition, sub_condition, item_id,
            prompt_sha256,
        ]
        if system_prefix:
            parts.append(system_prefix)
        # Same conditional discipline as `system_prefix`, for the same reason: the
        # default must hash byte-for-byte as it did before this parameter existed.
        # It has to be in the key when it differs, though — `forced` and `auto` are not
        # the same request, and on Gemma they are not even the same *condition* (0 vs
        # 163 reasoning tokens: forcing the tool switched its thinking off). Without this,
        # flipping an existing arm to `auto` would silently re-serve its cached forced
        # responses.
        if tool_choice != "forced":
            parts.append(f"tool_choice={tool_choice}")
        if not send_tools:
            parts.append("send_tools=false")
        # Same conditional discipline again. The RefChecker check call forces a
        # tool whose enum is `Entailment | Neutral | Contradiction`, which is a different
        # request even when every other component matches — and without this, flipping a
        # tool's enum would silently re-serve responses generated under the old one.
        # `#check:<n>` in `item_id` already separates those calls, so this is belt and
        # braces; the default appends nothing and hashes byte-for-byte as before.
        if tool_name != _DEFAULT_TOOL_NAME:
            parts.append(f"tool={tool_name}")
        # The tool's name alone leaves the tool's shape outside the key — and the shape
        # decides what the model was actually asked for. Reshaping a schema under an
        # unchanged name would silently re-serve responses generated by the old shape, and
        # the change would look like it did nothing (the same trap as for `temperature`).
        #
        # This happened once: the rationale condition's audit schema moved its nine
        # properties inside one wrapper object to stop the CLI's agent-loop retry (29/40
        # items, 3.1x the input tokens). Same tool name, same prompt, same arm — so without
        # this component the 41 existing AR entries would have been served straight back,
        # and a 45% saving that never happened would have been reported from them.
        #
        # Same conditional discipline as `system_prefix`, `tool_choice` and `temperature`,
        # and it matters just as much: the parts are NUL-joined, so appending
        # unconditionally would move every key in the repo — ~4,000 cached responses,
        # days of quota — for arms that never send a custom tool at all. Callers pass
        # this only alongside a non-default tool, so the default route appends nothing and
        # hashes byte-for-byte as it always has. Pinned by
        # `test_cache_key_itself_is_unchanged`.
        if tool_schema_sha:
            parts.append(f"tool_schema={tool_schema_sha}")
        # **Decoding belongs in the key once it can differ between models**, and it can:
        # a model may run NVIDIA's recommended temperature=1.0 / top_p=0.95 while another
        # keeps greedy 0/1.
        #
        # Without this, a stale cached answer would be re-served in the worst possible
        # place. `temperature` is not among the key's six base components and
        # `_decode_params_differ` does not check it, so flipping a model to 1.0 would
        # silently re-serve responses
        # generated by **greedy decoding** — and the change would look like it did
        # nothing, which is precisely the conclusion it would be used to draw.
        #
        # Same conditional discipline as `system_prefix` and `tool_choice`: appended only
        # when non-default, so every model still running 0.0/1.0 hashes byte-for-byte as
        # it always has and the 1,239 Ultra responses keep their addresses. Pinned by
        # `test_cache_key_itself_is_unchanged` and
        # `test_the_default_hashes_byte_for_byte_as_before`.
        #
        # `None` is treated as absent, never stringified. On the Anthropic route
        # (which inherits this method) None means "no sampling parameter was sent at
        # all" — there is nothing to key on, and appending the string "temperature=None"
        # would be a phantom component that moves every Sonnet key if the sentinel ever
        # changed spelling. Existing Nemotron keys are unaffected either way: their
        # specs carry 0.0/1.0, and the guard for those values is unchanged.
        if self.spec.temperature is not None and self.spec.temperature != 0.0:
            parts.append(f"temperature={self.spec.temperature}")
        if self.spec.top_p is not None and self.spec.top_p != 1.0:
            parts.append(f"top_p={self.spec.top_p}")
        return hashlib.sha256("\x00".join(parts).encode("utf-8")).hexdigest()

    def timeout_for(self, max_tokens: int) -> float:
        """Per-request timeout, sized to how much text the request may generate.

        A single flat timeout cannot serve every sub-condition. `direct` completes in
        ~1.5s and there are 2,861 of them in the census, so a ceiling generous enough
        for a 65,536-token scratchpad would leave a hung direct call stalling for an
        hour and a half. Deriving it from ``max_tokens`` keeps `direct` tight while
        giving the reasoning arms room, and stays correct if a budget changes again.

        ``_MIN_TIMEOUT_S`` then puts a floor under the result, because the formula
        scales with *output* size and a `direct` call is bound by its *input* — see the
        constant. Only `direct` and `low_effort` are below the floor; the reasoning arms
        derive well above it and are untouched.

        The rate comes from :attr:`~src.models.ModelSpec.tokens_per_s` when a model
        declares one, and from ``_ASSUMED_TOKENS_PER_S`` otherwise. That indirection
        exists because the rate is a **property of the model**, not of the project:
        Ultra activates 55B parameters per token and Super activates 12B, so one figure
        cannot size both. Every registry entry leaves it unset today, so every derived
        timeout is byte-identical to what it was — a rate only moves once somebody
        measures one, and then it moves for that model alone.

        An explicit ``timeout=`` passed to the constructor overrides all of it — except
        ``item_time_limit_s``, which caps whatever this returns.
        """
        if self.timeout is not None:
            chosen = self.timeout
        else:
            rate = self.spec.tokens_per_s or _ASSUMED_TOKENS_PER_S
            derived = _TIMEOUT_OVERHEAD_S + max_tokens / rate
            chosen = max(derived, _MIN_TIMEOUT_S)
        if self.item_time_limit_s is not None:
            return min(chosen, self.item_time_limit_s)
        return chosen

    def _skip_timed_out_item(self, item_id: str, request_timeout: float) -> None:
        """With a per-statement time limit, a timeout ends this call — the client
        never retries it. Whether the statement is asked again later is `src.run`'s
        decision (the model's ``retry_time_limited``), not the client's."""
        if self.item_time_limit_s is not None:
            raise ItemTimeLimitExceeded(
                f"{item_id}: skipped — no answer within {request_timeout:.0f} s "
                f"({self.spec.key}'s per-statement limit is {self.item_time_limit_s:.0f} s"
                f")."
            )

    def _cache_path(self, key: str) -> Path:
        return self.cache_dir / key[:2] / f"{key}.json"

    def _read_cache(self, key: str) -> dict[str, Any] | None:
        path = self._cache_path(key)
        if not path.exists():
            return None
        try:
            return json.loads(path.read_text(encoding="utf-8"))
        except (json.JSONDecodeError, OSError) as exc:
            logger.warning("cache entry %s unreadable (%s); will re-call", key[:12], exc)
            return None

    def evict(
        self, *, item_id: str, prompt_condition: str, sub_condition: str,
        prompt_sha256: str, system_prefix: str = "", tool_choice: str = "forced",
        send_tools: bool = True, tool_name: str = _DEFAULT_TOOL_NAME,
        tool: dict[str, Any] | None = None,
    ) -> bool:
        """Delete one cached response so the next call re-fetches it.

        The cache's whole purpose is that a key is never re-called, which is also what
        makes a *bad* cached response permanent: an upstream error cached as a success
        would freeze into a parse failure that never retries. A
        truncated response has the same shape — a real 200 whose content is unusable —
        so the retry path has to be able to evict. Returns whether anything was removed.
        """
        # A picture-carrying call was cached under its composed id.
        item_id = self._media_ids.get(item_id, item_id)
        # `tool=` is the accurate way to say what was sent: it goes through the
        # same `_tool_key_parts` the matching `call` used, so a route that keys on the
        # tool's shape or renames its mechanism is handled without the caller knowing.
        # `tool_name=` is kept for the callers that predate this and reproduces the
        # historical key byte-for-byte — `_tool_key_parts` on this class contributes
        # exactly `tool_name` and `tool_choice`, which is what was passed before.
        if tool is not None:
            parts = self._tool_key_parts(tool, tool_choice)
        else:
            parts = {"tool_name": tool_name, "tool_choice": tool_choice}
        path = self._cache_path(self.cache_key(
            item_id=item_id, prompt_condition=prompt_condition,
            sub_condition=sub_condition, prompt_sha256=prompt_sha256,
            system_prefix=system_prefix,
            send_tools=send_tools, **parts,
        ))
        try:
            path.unlink()
            return True
        except FileNotFoundError:
            return False
        except OSError as exc:
            logger.warning("could not evict cache entry %s: %s", path, exc)
            return False

    def _media_item_id(self, item_id: str, media_plan: media.MediaPlan) -> str:
        """The id a picture-carrying request is cached under, remembered for ``evict``."""
        composed = media_plan.cache_item_id(item_id)
        self._media_ids[item_id] = composed
        return composed

    def _write_cache(self, key: str, payload: dict[str, Any]) -> None:
        from src.artifacts import write_text_retry

        write_text_retry(
            self._cache_path(key), json.dumps(payload, ensure_ascii=False, indent=1)
        )

    @staticmethod
    def _decode_params_differ(
        cached: dict[str, Any], max_tokens: int, reasoning: dict[str, Any]
    ) -> str:
        """Describe how a cached entry's decoding differs from this request, or ``""``.

        Entries written before this field existed carry no ``max_tokens``; those are
        treated as matching, since re-calling every legacy entry would burn quota to
        reproduce answers we already hold.
        """
        differences: list[str] = []
        if "max_tokens" in cached and cached["max_tokens"] != max_tokens:
            differences.append(f"max_tokens {cached['max_tokens']} != {max_tokens}")
        if "reasoning" in cached and cached["reasoning"] != reasoning:
            differences.append(f"reasoning {cached['reasoning']!r} != {reasoning!r}")
        return "; ".join(differences)

    @staticmethod
    def _tool_schema_differs(cached: dict[str, Any], schema_sha: str) -> str:
        """Describe how a cached entry's tool shape differs from this request, or ``""``.

        **This is how the OpenRouter route catches a reshaped tool without moving a
        single cache key.** The shape genuinely belongs in the cache key — it is what
        the model was asked for — but putting it there now would re-address every entry
        written under a custom tool: ~2,000 committed RefChecker check responses plus
        condition ``AR``'s, orphaning them and re-spending days of quota to
        regenerate answers already on disk. So the fingerprint is *persisted* and
        *compared on read* instead, and the request that no longer matches is re-called.

        **The key is deliberately left alone, and must stay that way.** A reader who
        "finishes the job" by adding the shape to :meth:`_tool_key_parts` orphans that
        whole set silently — the change would look free and cost a week of calls. The
        key's job is to address an entry; this method's job is to reject one that no
        longer describes the same request. Same division of labour as
        :meth:`_decode_params_differ`, which keeps ``max_tokens`` and ``reasoning`` out of
        the key for the same reason and checks them here.

        **Entries written before this field existed carry no fingerprint and are
        treated as matching** — identical to the rule
        :meth:`_decode_params_differ` states for ``max_tokens``, and for the identical
        reason: re-calling every legacy entry would burn quota to reproduce answers we
        already hold. That leaves a bounded residual — a reshape is still invisible to
        those older entries — and the set **cannot grow**, because every entry written
        now carries the fingerprint. The one time the gap actually bit, those entries
        were evicted by hand.
        """
        if "tool_schema_sha" not in cached:
            return ""
        was = cached["tool_schema_sha"] or ""
        if was == (schema_sha or ""):
            return ""
        return f"tool schema {was or '(none)'} != {schema_sha or '(none)'}"

    # -- request ------------------------------------------------------------------
    def build_request(
        self,
        *,
        messages: list[dict[str, str]],
        max_tokens: int,
        reasoning: dict[str, Any] | None,
        extra_body: dict[str, Any] | None = None,
        tool_choice: str = "forced",
        send_tools: bool = True,
        tool: dict[str, Any] | None = None,
    ) -> dict[str, Any]:
        """Assemble the request body. Refuses to include an unsupported parameter.

        ``reasoning=None`` **omits the field entirely** rather than sending a null. That
        is a distinct experimental condition, not a default: the thinking probe's baseline arm asks
        what an endpoint does when told nothing, and OpenRouter's metadata for Gemma 4
        answers it in advance with ``default_enabled: false``. Sending
        ``{"reasoning": null}`` would test neither.

        ``extra_body`` carries fields outside ``supported_parameters`` governance —
        ``chat_template_kwargs`` is the only current use. OpenRouter neither documents
        nor rejects it, so it may be forwarded or silently dropped; the probe measures
        which, and :func:`~src.models.assert_params_supported` logs a warning so it can
        never be mistaken for a governed parameter.
        """
        body: dict[str, Any] = {
            "model": self.model,
            "messages": messages,
            "temperature": self.spec.temperature,
            "top_p": self.spec.top_p,
            "seed": self.seed,
            "max_tokens": max_tokens,
            "usage": {"include": True},
            "provider": {
                "order": [self.provider],
                "allow_fallbacks": False,
                "require_parameters": True,
            },
        }
        if send_tools:
            # `tool=None` is the default `submit_verdict` and reproduces the historical body
            # byte-for-byte, including the pre-built TOOL_CHOICE literal.
            active = VERDICT_TOOL if tool is None else tool
            body["tools"] = [active]
            # "forced" is the default. "auto" offers the tool and lets the model
            # decide — the only configuration on which Gemma both thought and called the
            # tool, since forcing drops it to 0 reasoning tokens.
            if tool_choice != "forced":
                body["tool_choice"] = "auto"
            elif tool is None:
                body["tool_choice"] = TOOL_CHOICE
            else:
                body["tool_choice"] = {
                    "type": "function",
                    "function": {"name": active["function"]["name"]},
                }
        # else: no `tools` and no `tool_choice` at all — the thinking probe's tools-off control. Its response
        # carries no verdict by construction, so it is diagnostic only.
        if reasoning is not None:
            body["reasoning"] = reasoning
        if extra_body:
            body.update(extra_body)

        # Two gates, deliberately kept separate. The first is the original hard-coded
        # ban list, retained unchanged so it stays monkeypatchable and so the legacy
        # path behaves identically. The second is the registry's live-verified
        # capability check, which is what makes a *second* model safe to add.
        banned = _BANNED_PARAMS & set(body)
        if banned:
            raise ClientError(
                f"refusing to send unsupported parameter(s) {sorted(banned)}: the free "
                f"endpoint does not support them, and with require_parameters=false "
                f"they are silently dropped"
            )
        try:
            assert_params_supported(self.spec, body)
        except UnsupportedParameterError as exc:
            raise ClientError(str(exc)) from exc
        return body

    # -- pacing -------------------------------------------------------------------
    def _pace(self) -> None:
        wait = self.min_interval_s - (time.monotonic() - self._last_call_at)
        if wait > 0:
            time.sleep(wait)

    def _check_budget(self) -> None:
        if self.daily_budget is not None and self.stats.calls >= self.daily_budget:
            raise DailyQuotaExhausted(
                f"local pacing budget of {self.daily_budget} calls is spent. "
                f"Re-invoke after the daily reset; the cache makes it resumable."
            )

    # -- the call -----------------------------------------------------------------
    def call(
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
        tool: dict[str, Any] | None = None,
        cache_prefix: str | None = None,
    ) -> CallResult:
        """Return the raw response body for one item, from cache when possible.

        Args:
            omit_reasoning: send **no** ``reasoning`` field at all. Distinct from
                ``reasoning=None``, which keeps the historical default of
                ``{"enabled": false}`` so that every existing caller is unaffected.
                Only the thinking probe's baseline arm sets this.
            system_prefix: prepended to the system message and mixed into the cache key.
                Carries the ``<|think|>`` control token; empty everywhere else.
            cache_prefix: accepted so every client shares one call signature and not
                sent: the hosts reached here cache a repeated prompt start on their own (MiMo
                on DeepInfra lists a cached-input price), so on this route the document cache
                comes from ``src.run`` sending a document's statements one after another.
        """
        import requests

        # A message that links a picture (a CAP paper's tables and figures) is sent with
        # each picture in place, and what is sent joins the key through the item id. `None` for
        # every text-only request, which is built and keyed byte for byte as before.
        # On a host that takes only a few pictures per request (MiMo on DeepInfra: 4), a
        # document with more is sent on that many picture sheets; every other request is unchanged.
        media_plan = media.plan(messages,
                                max_images=getattr(self.spec, "max_images_per_request", None),
                                max_pixels=getattr(self.spec, "max_image_pixels", None))
        if media_plan is not None:
            media.require_support(self.spec)
            item_id = self._media_item_id(item_id, media_plan)

        # Through the shared accessor, so `evict` computes the same key.
        tool_key_parts = self._tool_key_parts(tool, tool_choice)
        tool_name = tool_key_parts["tool_name"]
        # Not a key component on this route, and that is deliberate — see
        # `_tool_schema_differs`. It is persisted below and compared on read, so a
        # reshaped schema invalidates itself without re-addressing ~2,000 committed
        # entries. Computed here so the write and the staleness check use one value.
        schema_sha = tool_schema_sha(tool)
        key = self.cache_key(
            item_id=item_id, prompt_condition=prompt_condition,
            sub_condition=sub_condition, prompt_sha256=prompt_sha256,
            system_prefix=system_prefix,
            send_tools=send_tools, **tool_key_parts,
        )
        if omit_reasoning:
            resolved_reasoning = None
        else:
            resolved_reasoning = reasoning if reasoning is not None else {"enabled": False}

        if system_prefix:
            messages = [dict(m) for m in messages]
            for message in messages:
                if message.get("role") == "system":
                    message["content"] = system_prefix + message["content"]
                    break
            else:
                raise ClientError(
                    f"system_prefix {system_prefix!r} was requested but the messages "
                    f"carry no system role to prepend it to"
                )

        cached = self._read_cache(key)
        if cached is not None:
            # The cache key is (model, provider, prompt_condition, sub_condition, item_id,
            # prompt_hash) and deliberately excludes the decoding parameters, so raising
            # `max_tokens` would otherwise serve back an answer generated under the old
            # ceiling with no indication anything had changed. The cache entry records
            # what it used, so check it rather than trusting the key alone.
            # Two independent checks, one verdict: both ask "does this cached entry
            # still describe the request I am about to make?" about a component that is
            # deliberately outside the cache key.
            stale = "; ".join(filter(None, (
                self._decode_params_differ(cached, max_tokens, resolved_reasoning),
                self._tool_schema_differs(cached, schema_sha),
            )))
            if stale:
                logger.warning(
                    "cache entry %s for %s was generated under different decoding (%s); "
                    "re-calling rather than serving it", key[:12], item_id, stale,
                )
            else:
                self.stats.cached += 1
                body = cached.get("response", {})
                if isinstance(body.get("provider"), str):
                    self.stats.providers.add(body["provider"])
                return CallResult(item_id, key, body, from_cache=True)

        self._check_budget()
        request_body = self.build_request(
            messages=(messages if media_plan is None else media_plan.openai_messages(messages)),
            max_tokens=max_tokens, reasoning=resolved_reasoning,
            extra_body=extra_body, tool_choice=tool_choice, send_tools=send_tools,
            tool=tool,
        )
        # No request to a paid Nemotron endpoint ever leaves, checked on the
        # model this request names: scripts build their own specs and clients and never
        # pass `assert_free`. After the cache read on purpose — re-reading a saved answer
        # calls nothing. Not a ClientError, so no per-item catch can swallow it.
        refuse_paid_nemotron(self.spec, model_id=str(request_body.get("model", self.model)))
        # Constructed here and never stored: the cache must not contain the key.
        headers = {
            "Authorization": f"Bearer {self.api_key}",
            "Content-Type": "application/json",
        }

        request_timeout = self.timeout_for(max_tokens)
        last_error: str = ""
        # `attempt` counts tries that tell us something about *our* request. Upstream-pool
        # congestion tells us only that someone else is using the endpoint, so it is
        # counted separately and never consumes this budget. See _CONGESTION_MAX_ATTEMPTS.
        attempt = 0
        congestion_attempts = 0
        # For a model with `congestion_patience_s`: when the current unbroken run of
        # congestion refusals began. Any other outcome ends that run, so a timeout or a
        # 5xx between two refusals restarts the clock instead of counting as waiting.
        patience_s = self.spec.congestion_patience_s
        congestion_since: float | None = None
        congested = False
        while attempt < self.max_attempts:
            attempt += 1
            if not congested:
                congestion_since = None
            congested = False
            self._pace()
            started = time.monotonic()
            self._last_call_at = started
            try:
                # With a per-statement limit, read the body against a wall clock.
                # `timeout` alone fires only after that long in silence, and OpenRouter
                # keeps a slow request alive by sending bytes: one MiMo answer ran 611 s
                # under a 600 s timeout, and one statement hung twice for 24+ minutes.
                # `stream` is passed only under a limit, so every other request is sent
                # exactly as before (Nemotron's included).
                response = requests.post(
                    CHAT_ENDPOINT, headers=headers, json=request_body,
                    timeout=request_timeout,
                    **({"stream": True} if self.item_time_limit_s is not None else {}),
                )
                if self.item_time_limit_s is not None:
                    _read_body_by(response, started + self.item_time_limit_s)
            except requests.Timeout as exc:
                # Distinct from a network blip: the request *reached* the API and was
                # billed against the daily cap, and if generation genuinely needs longer
                # than the budget it will need it again. Bound the damage.
                self.stats.timeouts += 1
                last_error = f"timed out after {request_timeout:.0f}s: {exc}"
                self._skip_timed_out_item(item_id, request_timeout)
                if attempt >= _MAX_TIMEOUT_ATTEMPTS:
                    raise ClientError(
                        f"{item_id} timed out {attempt}x at {request_timeout:.0f}s "
                        f"(max_tokens={max_tokens}). Not retrying further — every "
                        f"attempt spends daily quota. Record it as a parse_failure."
                    ) from exc
                self.stats.retries += 1
                self._sleep_backoff(attempt, reason="timeout")
                continue
            except requests.RequestException as exc:
                last_error = f"{type(exc).__name__}: {exc}"
                self.stats.retries += 1
                self._sleep_backoff(attempt, reason="network")
                continue
            elapsed = time.monotonic() - started
            status = response.status_code

            if status == 401:
                raise FatalAPIError(
                    f"401 Unauthorized. The key ({redact(self._api_key)}) is invalid or "
                    f"revoked. Not retried. Check {ENV_VAR}."
                )
            if status == 402:
                raise FatalAPIError(
                    "402 Payment Required — negative credit balance. This fires even on "
                    ":free models. Not retried."
                )
            if status == 429:
                self.stats.http_429 += 1
                self.stats.retries += 1
                payload = response.text
                if _is_upstream_congestion(payload):
                    # The provider's shared free pool is busy — this account's daily
                    # allowance is untouched (measured: 68 of these left usage at 0).
                    # Sleeping to tomorrow's reset would be exactly wrong, and so would
                    # spending one of the attempts reserved for real errors. Refund the
                    # attempt, charge a separate budget, and keep buying tickets.
                    self.stats.upstream_429 += 1
                    attempt -= 1
                    congestion_attempts += 1
                    congested = True
                    if congestion_since is None:
                        congestion_since = started
                    waited_s = time.monotonic() - congestion_since
                    last_error = f"429 upstream congestion: {payload[:300]}"
                    if patience_s is not None:
                        if waited_s >= patience_s:
                            raise ClientError(
                                f"{item_id}: the provider turned this request away for "
                                f"{waited_s / 60:.1f} minutes without a break "
                                f"({congestion_attempts} refusals; {self.spec.key} gives "
                                f"up after {patience_s / 60:.0f}). This is NOT our daily "
                                f"quota — that is untouched. Record it as a parse_failure "
                                f"and retry the run later. Last body: {payload[:200]}"
                            )
                    elif congestion_attempts >= _CONGESTION_MAX_ATTEMPTS:
                        raise ClientError(
                            f"{item_id}: the provider's shared free pool refused "
                            f"{congestion_attempts} consecutive attempts over "
                            f"~{congestion_attempts * _CONGESTION_INTERVAL_S / 60:.0f} "
                            f"minutes. This is NOT our daily quota — that is untouched. "
                            f"The endpoint is saturated by other users. Record it as a "
                            f"parse_failure and retry the run later, or route around the "
                            f"shared pool (BYOK / another provider). Last body: "
                            f"{payload[:200]}"
                        )
                    self._sleep_congestion(congestion_attempts, waited_s)
                    continue
                self._consecutive_429 += 1
                if self._consecutive_429 >= _CONSECUTIVE_429_IS_DAILY_CAP:
                    raise DailyQuotaExhausted(
                        f"{self._consecutive_429} consecutive account-level 429s — "
                        f"treating this as the daily cap rather than burning retries"
                        f". Sleep to the reset and re-invoke; the cache makes it "
                        f"resumable. Last body: {payload[:200]}"
                    )
                last_error = f"429 rate limited: {payload[:300]}"
                self._sleep_backoff(attempt, reason="429")
                continue
            if 500 <= status < 600:
                self.stats.http_5xx += 1
                self.stats.retries += 1
                last_error = f"{status} provider-side: {response.text[:300]}"
                self._sleep_backoff(attempt, reason=str(status))
                continue
            if not response.ok:
                payload = response.text
                if _is_upstream_passthrough(payload):
                    # OpenRouter relaying a provider-side failure under a non-5xx
                    # status (observed as 404 with an empty `raw`). Transient, so treat
                    # it exactly like the 5xx above — back off, retry, never cache.
                    self.stats.upstream_errors += 1
                    self.stats.retries += 1
                    last_error = f"{status} upstream passthrough: {payload[:300]}"
                    logger.warning(
                        "upstream passthrough %s on %s (attempt %d/%d): %s",
                        status, item_id, attempt, self.max_attempts, payload[:200],
                    )
                    self._sleep_backoff(attempt, reason=f"{status}-upstream")
                    continue
                # Log the status and body, never the headers.
                raise ClientError(f"{status} from OpenRouter: {payload[:600]}")

            self._consecutive_429 = 0
            try:
                body = response.json()
            except json.JSONDecodeError as exc:
                last_error = f"response was not JSON: {exc}"
                self.stats.retries += 1
                self._sleep_backoff(attempt, reason="bad-json")
                continue

            # OpenRouter returns **HTTP 200 with an `error` object in the body** when
            # the upstream provider fails — e.g. `{"code": 502, "message": "Upstream
            # error from Nvidia: ResourceExhausted: Worker local total request limit
            # reached (44/32)"}`. Status-code inspection alone reads that as success,
            # so it would be cached permanently and re-served on every resume: a
            # transient capacity blip frozen into a parse_failure that never retries,
            # and counted against the detector as if the model had misbehaved.
            # Treat it like the 5xx it actually is: back off, retry, do not cache.
            upstream = body.get("error") if isinstance(body, dict) else None
            if upstream:
                self.stats.upstream_errors += 1
                self.stats.retries += 1
                last_error = f"HTTP 200 with upstream error: {str(upstream)[:300]}"
                logger.warning("upstream error on %s (attempt %d/%d): %s",
                               item_id, attempt, self.max_attempts, str(upstream)[:200])
                self._sleep_backoff(attempt, reason="upstream-error")
                continue

            self.stats.calls += 1
            if isinstance(body.get("provider"), str):
                self.stats.providers.add(body["provider"])

            self._write_cache(key, {
                "cache_key": key,
                "item_id": item_id,
                "model": self.model,
                "provider_requested": self.provider,
                "prompt_condition": prompt_condition,
                "sub_condition": sub_condition,
                "prompt_sha256": prompt_sha256,
                "seed": self.seed,
                # Persisted for audit, separately from the cache key. At temperature 0
                # the seed barely mattered — greedy decoding is deterministic with or
                # without it. At a temperature of 1.0 the seed is the only thing standing
                # between a run and irreproducibility, so what was sent has to be
                # recoverable from the artefact rather than inferred from today's registry.
                "temperature": self.spec.temperature,
                "top_p": self.spec.top_p,
                "max_tokens": max_tokens,
                # `.get`, not `[...]`: the thinking probe's baseline arm omits the field entirely, and
                # that omission is the condition under test. Recording it as absent is
                # what lets `_decode_params_differ` tell "sent nothing" apart from
                # "sent {enabled: false}" on a later resume.
                "reasoning": request_body.get("reasoning"),
                "system_prefix": system_prefix,
                "tool_choice": tool_choice if send_tools else None,
                "send_tools": send_tools,
                # Every component of the cache key must be persisted, or the key cannot
                # be recomputed from disk and `test_real_cached_responses_are_still_
                # addressable` — the strongest guarantee in this repo — silently stops
                # covering the entries that carry it. `tool_name` is a key component
                # (a RefChecker check call forces `submit_label`, not `submit_verdict`),
                # so it is persisted here.
                "tool_name": tool_name if send_tools else None,
                # The tool's shape, so a later reshape under an unchanged name
                # is visible to `_tool_schema_differs` instead of being silently
                # re-served. Unlike `tool_name` this is not a key component on this
                # route, so it is recorded for the read-time check rather than to keep
                # the key recomputable — `test_real_cached_responses_are_still_
                # addressable` must therefore not feed it back into `cache_key` for a
                # non-CLI entry, which is exactly the trap that test names.
                "tool_schema_sha": schema_sha if send_tools else None,
                "extra_body": extra_body or {},
                "http_status": status,
                "attempts": attempt,
                # Persisted so generation throughput is answerable from the cache later
                # rather than needing a fresh probe. Sizes `timeout_for`.
                "elapsed_s": round(elapsed, 3),
                "timeout_s": round(request_timeout, 1),
                # What the pictures were, when there were any (never their bytes).
                **({"media": {"images": media_plan.n_images, "image_bytes": media_plan.image_bytes,
                              "digest": media_plan.digest,
                              # only when the pictures went on sheets
                              **({"pictures": media_plan.n_pictures, "sheets": media_plan.n_sheets,
                                  "layout": media.SHEET_LAYOUT} if media_plan.n_sheets else {})}}
                   if media_plan is not None else {}),
                # The response body only. Request headers are never persisted.
                "response": body,
            })
            return CallResult(item_id, key, body, from_cache=False, attempts=attempt,
                              http_status=status, elapsed_s=elapsed)

        raise ClientError(
            f"giving up on {item_id} after {self.max_attempts} attempts. "
            f"Last error: {last_error}"
        )

    def _sleep_backoff(self, attempt: int, *, reason: str) -> None:
        delay = (_BACKOFF_BASE ** (attempt - 1)) + random.uniform(0, 1.0)
        logger.warning("retry %d/%d after %s — sleeping %.1fs",
                       attempt, self.max_attempts, reason, delay)
        time.sleep(delay)

    def _sleep_congestion(self, congestion_attempt: int, waited_s: float = 0.0) -> None:
        """Short *steady* wait for a busy shared provider pool.

        Deliberately not exponential. See :data:`_CONGESTION_MAX_ATTEMPTS` for the
        measurement: a saturated free pool behaves like a lottery with a roughly fixed
        per-try win rate, not like a queue that drains. Backing off longer buys fewer
        tickets in the same wall-clock and wins less often. Jitter only, so many items in
        a run do not fall into lockstep.
        """
        delay = _CONGESTION_INTERVAL_S + random.uniform(0, 0.5)
        # Every 10th, so a long wait says something rather than going silent.
        if congestion_attempt == 1 or congestion_attempt % 10 == 0:
            patience_s = self.spec.congestion_patience_s
            if patience_s is None:
                logger.warning(
                    "provider's shared free pool is congested — attempt %d/%d (this "
                    "account's daily quota is NOT the limit here; it is untouched)",
                    congestion_attempt, _CONGESTION_MAX_ATTEMPTS,
                )
            else:
                logger.warning(
                    "provider is rate-limiting upstream — attempt %d, %.1f of %.0f min "
                    "before this request gives up (this account's daily quota is NOT "
                    "the limit here; it is untouched)",
                    congestion_attempt, waited_s / 60, patience_s / 60,
                )
        time.sleep(delay)

    def assert_provider_constant(self) -> None:
        """Case-insensitive: we pin a routing slug, responses report a display name.

        ``nvidia`` → ``Nvidia``; ``google-ai-studio`` → ``Google AI Studio``;
        ``coreweave/bf16`` → ``CoreWeave``. Comparing those literally would warn on
        every run, which is the surest way to make a *real* provider change invisible —
        so only the count of distinct observed providers is asserted here.
        """
        if len({p.lower() for p in self.stats.providers}) > 1:
            raise ClientError(
                f"provider was not constant across the run: "
                f"{sorted(self.stats.providers)}. Quantization may have changed — this "
                f"confounds the comparison."
            )
