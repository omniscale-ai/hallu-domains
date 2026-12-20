"""Anthropic first-party client — the second transport, for the Claude detectors.

Why first-party and not OpenRouter — three reasons, and each one constrains the design
here:

1. **On Amazon Bedrock a forced ``tool_choice`` requires thinking to be disabled** —
   which would silently collapse every thinking arm into ``direct`` (forcing the tool
   switches thinking off), guaranteed rather than possible — and OpenRouter can route
   Anthropic models via Bedrock. The first-party API supports forced tool calls alongside
   adaptive thinking, so the forced verdict call survives on every arm.
2. **OpenRouter's gateway has already silently remapped a thinking parameter on this
   project** (an undeclared effort level), and thinking is the independent variable of
   the study.
3. **``count_tokens`` and the Batch API are first-party only** — the first is what the
   cost preflight is built on, the second is a recorded-but-unused option (50% price).

What is reused from :class:`~src.client.OpenRouterClient` rather than forked: the disk
cache layout and key derivation (so a run is resumable item by item exactly as before),
the derived per-request timeout (``max(60 + max_tokens/12, 180)``), pacing,
stats, and eviction. What is different and why:

* **No sampling parameters, ever.** ``temperature``, ``top_p`` and ``top_k`` return a
  400 at any non-default value on ``claude-sonnet-5``, and there is **no ``seed``
  parameter at all**. The registry entry carries ``temperature=None`` / ``top_p=None``
  meaning *send nothing*, and this client refuses a spec that says otherwise. The
  consequence — sampled decoding, intervals that exclude generation variance — is an
  accepted limitation, not something to engineer around.
* **The SDK's own retries are disabled** (``max_retries=0``). The SDK retries
  timeouts too, so wall-clock could reach ``timeout × 3`` per attempt — layered under
  this repo's own retry loop that is a multiplication nobody asked for. Retry policy
  lives here, where the taxonomy already exists.
* **``DailyQuotaExhausted`` can never fire for a rate limit on this route.** Anthropic
  rate-limits per minute (requests, input tokens, output tokens), not per day. A 429 here
  means "wait a moment", never "today is done" — it gets its own attempt budget, closes the
  shared :class:`~src.api_limits.RateGate` for the wait the API names, and never advances
  any daily counter. (The account's spend limit is the one 429 that does stop the run:
  :class:`AnthropicSpendLimitReached`.)
* **Thinking arms stream.** The SDK raises ``ValueError`` on non-streaming requests
  whose ``max_tokens`` it estimates would exceed ~10 minutes, so every thinking arm
  uses ``messages.stream(...)`` + ``get_final_message()``. ``direct`` at 512 tokens
  stays non-streaming.

**The direct API route for Sonnet 5.5 and Opus 5.5.** ``claude-sonnet-5-5-api``
and ``claude-opus-5-5-api`` run every configuration of the final grid through this client with an
API key and up to 50 workers. What changes for them is keyed on ``ModelSpec.answer_channel``:

* **No tool is sent.** Both models return a 400 on a forced ``tool_choice``, so the schema the
  forced tool would carry goes in ``output_config.format`` (structured output) beside the arm's
  effort, and the JSON reply is turned back into a ``tool_use`` block named after the tool
  (``"synthetic": "structured_output"``), so `src.parse` and RefChecker read it unchanged. The
  schema is sanitised for the API's limits first (:func:`structured_output_schema`); what was
  removed is recorded on the cache entry (``schema_stripped``). The model still chooses the
  verdict freely: only the reply's shape is fixed.
* **Prompt caching**: a 5-minute mark on the system block and, with ``cache_prefix``, on
  the document's last block. Marks change the cost, never the answer: they are not in the cache key,
  and the cache entry records what was sent (``prompt_cache``).
* **Pictures** go in place as base64 ``image`` blocks, for a model registered as reading
  them; the item id is composed with ``#media:`` exactly as on the other routes.
* **Shared guards** (`src.api_limits`): one RateGate per provider, one SpendGuard per run
  (``--max-usd``; a spent cap is a clean stop), and a UsageLedger per client (``api_usage``).
* **A wall clock on streamed answers**: past ``item_time_limit_s`` the stream is closed and
  the statement skipped as ``time_limit`` — even while the server keeps the stream alive with
  pings, which the SDK swallows and which a read timeout therefore never sees.
* **No refusal fallback is ever requested** (``fallbacks`` is never sent). An answer that another
  model wrote anyway is recorded as a refusal (another model answering in the requested model's
  place), closed defensively on this route.

``claude-sonnet-5`` (``answer_channel="forced_tool"``) keeps its request byte for byte: the forced
tool, the plain-string system prompt, no cache marks, and the same cache keys.

**The API key never appears in a log line, a cached file, or an error message.** Same
rule as the OpenRouter client; ``redact`` shows eight characters at most. An
**empty-string** ``ANTHROPIC_API_KEY`` is refused explicitly: the SDK treats an empty
env var as *set* and would authenticate with an empty key.
"""

from __future__ import annotations

import copy
import hashlib
import json
import logging
import math
import os
import re
import threading
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Final

from src import api_limits, media
from src.client import (
    CallResult,
    ClientError,
    DailyQuotaExhausted,
    FatalAPIError,
    ItemTimeLimitExceeded,
    OpenRouterClient,
    VERDICT_TOOL,
    _DEFAULT_TOOL_NAME,
    _MAX_TIMEOUT_ATTEMPTS,
    tool_schema_sha,
)
from src.models import ModelSpec
from src.quota import QuotaError, redact

logger = logging.getLogger(__name__)

__all__ = [
    "ANTHROPIC_ENV_VAR",
    "ANTHROPIC_TOOL_CHOICE",
    "ANTHROPIC_VERDICT_TOOL",
    "API_CACHE_CONTROL",
    "AnthropicClient",
    "AnthropicSpendLimitReached",
    "STRUCTURED_OUTPUT_TOOL_CHOICE",
    "SYNTHETIC_TOOL_USE_ID",
    "load_anthropic_api_key",
    "structured_output_schema",
]

ANTHROPIC_ENV_VAR: Final[str] = "ANTHROPIC_API_KEY"

#: The verdict tool, in Anthropic's shape: ``input_schema`` (not ``parameters``), flat (not
#: nested under ``function``). The schema object itself is *shared* with the OpenRouter
#: tool so the two can never drift apart — same enum, same ``required``, same
#: ``additionalProperties: false``.
#:
#: ``strict: true`` (a top-level field on the tool definition) would make the API
#: guarantee the arguments validate. The schema already satisfies its preconditions,
#: but adopting it is a spec-adjacent change to how structure is enforced — proposed,
#: deliberately not adopted here.
ANTHROPIC_VERDICT_TOOL: Final[dict[str, Any]] = {
    "name": VERDICT_TOOL["function"]["name"],
    "description": VERDICT_TOOL["function"]["description"],
    "input_schema": VERDICT_TOOL["function"]["parameters"],
}

#: Forcing is ``{"type": "tool", "name": ...}`` — not OpenAI's nested
#: ``{"type": "function", "function": {...}}`` form.
ANTHROPIC_TOOL_CHOICE: Final[dict[str, Any]] = {
    "type": "tool",
    "name": VERDICT_TOOL["function"]["name"],
}

#: The structured-output channel's ``tool_choice`` as it is keyed — never sent: this channel
#: sends no ``tools`` and no ``tool_choice`` at all. It goes into the cache key through
#: :meth:`AnthropicClient._tool_key_parts`, so every entry written on this channel says so in its
#: own address and can never be confused with a forced-tool entry.
STRUCTURED_OUTPUT_TOOL_CHOICE: Final[str] = "json_schema"

#: The ``id`` — and the ``synthetic`` marker — of the ``tool_use`` block built from a
#: structured-output reply. A real ``tool_use`` id starts ``toolu_``, so the two never collide.
SYNTHETIC_TOOL_USE_ID: Final[str] = "structured_output"

#: The prompt-cache mark on this route: 5 minutes, the API default, so no ``ttl`` key. Not
#: the Claude CLI route's one-hour mark (``media.DOCUMENT_CACHE_CONTROL``): that exists because the Claude CLI
#: marks its own parts with one hour; here nothing else is marked, and statements about one
#: document go to one worker back to back, well inside 5 minutes (a read refreshes the timer), at
#: 1.25x the input price for a write instead of 2x.
API_CACHE_CONTROL: Final[dict[str, str]] = {"type": "ephemeral"}

#: Schema keywords the structured-output grammar does not support (the Claude API docs, "JSON Schema
#: limitations", read 2026-10-15): removed from a deep copy before the schema is sent, and listed on
#: the cache entry. ``minItems`` 0 and 1 are supported and kept (see :data:`_SUPPORTED_MIN_ITEMS`).
_UNSUPPORTED_SCHEMA_KEYWORDS: Final[frozenset[str]] = frozenset({
    "minItems", "maxItems", "minLength", "maxLength", "minimum", "maximum",
    "exclusiveMinimum", "exclusiveMaximum", "multipleOf", "pattern",
})
#: ``minItems`` values the API accepts (docs: "Array minItems (only values 0 and 1 supported)"; the
#: SDK's own ``transform_schema`` keeps exactly these). Every other value is removed.
_SUPPORTED_MIN_ITEMS: Final[tuple[int, ...]] = (0, 1)
#: Where a JSON Schema nests sub-schemas: name -> schema maps, schema lists, single schemas. Only
#: these are walked, so a property that happens to be called ``pattern`` or ``minimum`` is a name,
#: never a keyword, and is never removed.
_SUBSCHEMA_MAPS: Final[frozenset[str]] = frozenset(
    {"properties", "patternProperties", "$defs", "definitions"})
_SUBSCHEMA_LISTS: Final[frozenset[str]] = frozenset({"anyOf", "allOf", "oneOf", "prefixItems"})
_SUBSCHEMA_SINGLES: Final[frozenset[str]] = frozenset(
    {"items", "not", "contains", "additionalItems", "if", "then", "else"})

#: 429s get their own budget, exactly as upstream-pool congestion does on OpenRouter
#: and for the same reason: they are not evidence about *our request*, so they
#: must not consume the attempts reserved for real errors.
_RATE_LIMIT_MAX_ATTEMPTS: Final[int] = 20
_RATE_LIMIT_DEFAULT_WAIT_S: Final[float] = 15.0
#: A ceiling on one gate closure. The limits are per minute (a token bucket that refills
#: continuously), so a longer wait is a misread header, not the API's instruction.
_RATE_LIMIT_MAX_WAIT_S: Final[float] = 120.0
#: The ``anthropic-ratelimit-<kind>-reset`` headers (RFC 3339) read when a 429 has no retry-after.
_RATELIMIT_KINDS: Final[tuple[str, ...]] = ("requests", "tokens", "input-tokens", "output-tokens")
#: Error types an SSE ``error`` event can carry mid-stream (HTTP status 200 by then) that are the
#: provider's capacity, not our request — retried like a 5xx.
_RETRYABLE_ERROR_TYPES: Final[frozenset[str]] = frozenset({"overloaded_error", "api_error"})
#: The account's spend limits (docs, "Rate limits", read 2026-10-15): the tier's monthly cap is a
#: 429 with ``error_code: enforced_spend_limit_reached`` and no retry-after; a limit set in the
#: Console is a 400 beginning "You have reached your specified (workspace) API usage limits"; prepaid
#: credit used up is a 400 "Your credit balance is too low to access the Anthropic API" (a clean stop
#: too: retrying cannot succeed until credit is added).
_SPEND_LIMIT_CODE: Final[str] = "enforced_spend_limit_reached"
_SPEND_LIMIT_MESSAGE: Final[re.Pattern[str]] = re.compile(
    r"reached your (?:specified )?(?:workspace )?api usage limits|credit balance is too low", re.IGNORECASE)
#: A served model name that is the requested id plus a dated snapshot suffix (``-YYYYMMDD``).
_SNAPSHOT_SUFFIX: Final[re.Pattern[str]] = re.compile(r"-\d{8}")

#: The committed placeholder from .env.example. Refused explicitly so a copied-but-not-
#: edited .env fails with a message naming the fix rather than a confusing 401.
_PLACEHOLDER_KEY: Final[str] = "sk-ant-REPLACE_ME"


class AnthropicSpendLimitReached(DailyQuotaExhausted):
    """The account's spend limit on the Anthropic API is reached — the organisation's monthly tier
    cap or a limit set in the Console — not this run's ``--max-usd`` (that one is
    :class:`~src.api_limits.SpendCapReached`).

    A ``DailyQuotaExhausted`` subclass, so `src.run` stops cleanly: retrying cannot succeed until
    the limit is raised, every finished statement is kept, nothing is recorded as a failure, and
    re-invoking resumes from the cache. Without it each statement would spend its 429 budget and
    then become a per-item failure until the five-failures-in-a-row breaker stopped the run.
    """


def load_anthropic_api_key(*, env_file: Path | str = ".env") -> str:
    """Read the Anthropic key: environment first, ``.env`` second, fail fast otherwise.

    **Empty is checked, not just unset.** The SDK's credential resolution gives
    ``ANTHROPIC_API_KEY`` its precedence slot even when the value is ``""`` — it would
    authenticate with an empty key and surface as a confusing 401 mid-run. An empty
    env var is treated as *not set* here (with a warning, because it would still break
    any tool that uses the SDK's own resolution), and a missing key raises at startup
    naming the variable and pointing at ``.env.example``.

    Raises:
        QuotaError: reused from :mod:`src.quota` so ``run.py``'s existing preflight
            handling covers both routes with one except clause.
    """
    key = os.environ.get(ANTHROPIC_ENV_VAR)
    if key is not None and not key.strip():
        logger.warning(
            "%s is set but EMPTY. For this pipeline it is treated as missing, but the "
            "SDK's own resolution would authenticate with an empty key — unset it.",
            ANTHROPIC_ENV_VAR,
        )
        key = None
    if not key:
        try:
            from dotenv import dotenv_values
        except ImportError as exc:  # pragma: no cover - dependency is pinned
            raise QuotaError("python-dotenv is not installed") from exc
        key = (dotenv_values(env_file) or {}).get(ANTHROPIC_ENV_VAR)

    if not key or not key.strip() or key.strip() == _PLACEHOLDER_KEY:
        raise QuotaError(
            f"{ANTHROPIC_ENV_VAR} is not set (or is empty / still the placeholder). "
            f"Copy .env.example to .env and paste a real key (format sk-ant-...), or "
            f"set the environment variable for this shell. The key must never be "
            f"committed — .env is gitignored."
        )
    key = key.strip()
    if not key.startswith("sk-ant-"):
        logger.warning(
            "%s does not start with 'sk-ant-' (%s) — check it is an Anthropic key",
            ANTHROPIC_ENV_VAR, redact(key),
        )
    return key


# ── structured output: the schema ───────────────────────────────────────────────────────
def _is_object_schema(schema: dict[str, Any]) -> bool:
    kind = schema.get("type")
    return (kind == "object" or (isinstance(kind, list) and "object" in kind)
            or "properties" in schema)


def _sanitize(schema: Any, path: str, stripped: list[str]) -> Any:
    """One schema node with the unsupported keywords removed, recursively. See
    :func:`structured_output_schema`."""
    if not isinstance(schema, dict):
        return schema
    out: dict[str, Any] = {}
    for key, value in schema.items():
        if key in _UNSUPPORTED_SCHEMA_KEYWORDS:
            if (key == "minItems" and isinstance(value, int) and not isinstance(value, bool)
                    and value in _SUPPORTED_MIN_ITEMS):
                out[key] = value
            else:
                stripped.append(f"{path}.{key}")
            continue
        if key in _SUBSCHEMA_MAPS and isinstance(value, dict):
            out[key] = {name: _sanitize(sub, f"{path}.{key}.{name}", stripped)
                        for name, sub in value.items()}
        elif key in _SUBSCHEMA_LISTS and isinstance(value, list):
            out[key] = [_sanitize(sub, f"{path}.{key}[{i}]", stripped)
                        for i, sub in enumerate(value)]
        elif key in _SUBSCHEMA_SINGLES:
            out[key] = ([_sanitize(sub, f"{path}.{key}[{i}]", stripped)
                         for i, sub in enumerate(value)] if isinstance(value, list)
                        else _sanitize(value, f"{path}.{key}", stripped))
        else:
            out[key] = value
    if _is_object_schema(out):
        if "additionalProperties" not in out:
            out["additionalProperties"] = False
        elif out["additionalProperties"] is not False:
            raise ClientError(
                f"structured output needs `additionalProperties: false` on every object, and "
                f"{path} has {out['additionalProperties']!r}. The API rejects anything else, so "
                f"the schema cannot be sent as `output_config.format` — make the object closed "
                f"(and list what it may carry) rather than loosening this check.")
    return out


def structured_output_schema(tool: dict[str, Any] | None) -> tuple[dict[str, Any], tuple[str, ...]]:
    """The schema a tool's answer is held to on the structured-output channel, and what was removed.

    ``tool=None`` is the default ``submit_verdict``. The tool's ``parameters`` are deep-copied, never
    mutated — ``VERDICT_TOOL``'s schema is one object shared by every route — and the copy is cut to
    what the grammar supports: :data:`_UNSUPPORTED_SCHEMA_KEYWORDS` are removed (``minItems`` 0 / 1
    stay), and every object gets ``additionalProperties: false`` when it has none. An object that
    allows extra properties is refused (:class:`~src.client.ClientError`), never silently closed:
    that would change what the answer may contain.

    What is removed stops being guaranteed by the API. ``joint_label_tool(n)``'s length
    (``minItems == maxItems == n``) is the case that matters, and RefChecker re-checks it in
    ``_joint_labels`` (a short list fails the whole batch), exactly as on the routes that
    never enforced it. The returned paths go on the cache entry as ``schema_stripped``.
    """
    params = (VERDICT_TOOL if tool is None else tool)["function"]["parameters"]
    stripped: list[str] = []
    clean = _sanitize(copy.deepcopy(params), "$", stripped)
    return clean, tuple(stripped)


def _schema_sha(schema: dict[str, Any] | None) -> str:
    """The sent schema's fingerprint — the same digest `src.client.tool_schema_sha` takes of a
    tool's ``parameters``, applied to what actually left (the sanitised copy)."""
    if schema is None:
        return ""
    return hashlib.sha256(
        json.dumps(schema, sort_keys=True, separators=(",", ":")).encode("utf-8")
    ).hexdigest()[:12]


def _json_object_from_text(content: list[Any]) -> dict[str, Any] | None:
    """The reply's text blocks as one JSON object, or ``None`` (no text, not JSON, not an object).

    Thinking blocks are never read: the JSON is the text the grammar constrained. A reply cut at
    ``max_tokens`` is unfinished JSON and does not parse, which is what leaves it a truncation."""
    texts = [block.get("text") for block in content
             if isinstance(block, dict) and block.get("type") == "text"
             and isinstance(block.get("text"), str)]
    joined = "".join(texts).strip()
    if not joined:
        return None
    try:
        payload = json.loads(joined)
    except json.JSONDecodeError:
        return None
    return payload if isinstance(payload, dict) else None


# ── the served model and the account's limits ─────────────────────────────────────────
def _same_model(served: str, requested: str) -> bool:
    """Is ``served`` the requested model? Exact, or the requested id plus a dated snapshot suffix.

    Strict rather than a bare prefix test, for the reason the CLI route found:
    ``claude-sonnet-5-5`` starts with ``claude-sonnet-5``, so a prefix test cannot tell one model
    answering for the other apart."""
    if served == requested:
        return True
    return (served.startswith(requested)
            and _SNAPSHOT_SUFFIX.fullmatch(served[len(requested):]) is not None)


def _parse_rfc3339(value: str) -> datetime | None:
    text = value.strip()
    if text.endswith(("Z", "z")):
        text = text[:-1] + "+00:00"
    try:
        parsed = datetime.fromisoformat(text)
    except ValueError:
        return None
    return parsed if parsed.tzinfo is not None else parsed.replace(tzinfo=timezone.utc)


def _rate_limit_wait(headers: Any, *, now: datetime | None = None) -> float | None:
    """Seconds a 429 says to wait, or ``None`` when its headers do not say.

    ``retry-after`` (seconds) first — the API's own instruction. Otherwise the
    ``anthropic-ratelimit-*-reset`` timestamps (RFC 3339): the latest reset among the limits whose
    ``-remaining`` reads 0, else the soonest future reset. Clamped to
    [1 s, :data:`_RATE_LIMIT_MAX_WAIT_S`]."""
    if headers is None:
        return None

    def _clamp(seconds: float) -> float:
        return min(max(seconds, 1.0), _RATE_LIMIT_MAX_WAIT_S)

    retry_after = headers.get("retry-after")
    if retry_after:
        try:
            seconds = float(retry_after)
        except (TypeError, ValueError):
            seconds = math.nan
        if math.isfinite(seconds):
            return _clamp(seconds)
    now = now or datetime.now(timezone.utc)
    spent: list[float] = []
    future: list[float] = []
    for kind in _RATELIMIT_KINDS:
        reset = headers.get(f"anthropic-ratelimit-{kind}-reset")
        when = _parse_rfc3339(reset) if isinstance(reset, str) else None
        if when is None:
            continue
        seconds = (when - now).total_seconds()
        if seconds <= 0:
            continue
        future.append(seconds)
        remaining = headers.get(f"anthropic-ratelimit-{kind}-remaining")
        if isinstance(remaining, str) and remaining.strip() == "0":
            spent.append(seconds)
    if spent:
        return _clamp(max(spent))
    if future:
        return _clamp(min(future))
    return None


def _error_text(exc: Any) -> str:
    """The API's own error message, else the exception's text. Never request headers."""
    body = getattr(exc, "body", None)
    error = body.get("error") if isinstance(body, dict) else None
    message = error.get("message") if isinstance(error, dict) else None
    return message if isinstance(message, str) and message else str(getattr(exc, "message", exc))


def _account_limit_reason(exc: Any) -> str | None:
    """The account-spend-limit message when ``exc`` is one (see :data:`_SPEND_LIMIT_CODE`), else
    ``None``."""
    body = getattr(exc, "body", None)
    error = body.get("error") if isinstance(body, dict) else None
    details = error.get("details") if isinstance(error, dict) else None
    code = details.get("error_code") if isinstance(details, dict) else None
    text = _error_text(exc)
    if code == _SPEND_LIMIT_CODE or _SPEND_LIMIT_MESSAGE.search(text):
        return text
    return None


class AnthropicClient(OpenRouterClient):
    """Cached, provider-pinned client for the verdict task, over the Anthropic API.

    Interface-compatible with :class:`~src.client.OpenRouterClient` — ``run.py`` and
    the probes construct whichever the spec's ``provider_api`` names and call it the
    same way. The cache key derivation is inherited unchanged, so Anthropic responses
    live in the same disk cache under their own (model, provider) prefix and no
    existing key can collide with them.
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
        spend_guard: api_limits.SpendGuard | None = None,
        rate_gate: api_limits.RateGate | None = None,
    ) -> None:
        """
        Args:
            spend_guard: the run's dollar cap, shared by every worker client of one run
                (`src.run` builds one from ``--max-usd`` / ``--spent-usd``). ``None`` means no
                cap — the offline tests and token counting only.
            rate_gate: the provider's pause shared by every worker. ``None`` takes this process's
                gate for the route (`src.api_limits.rate_gate`), which is what a run wants; a test
                that simulates a 429 passes its own, so the pause cannot leak into other tests.
        """
        if spec.provider_api != "anthropic":
            raise ClientError(
                f"AnthropicClient was given {spec.key!r}, whose provider_api is "
                f"{spec.provider_api!r}. Route dispatch belongs to the caller; this "
                f"client only speaks the Anthropic API."
            )
        if spec.temperature is not None or spec.top_p is not None:
            raise ClientError(
                f"{spec.key}: temperature/top_p must be None on the Anthropic route — "
                f"claude-sonnet-5 returns a 400 for any non-default value, and None "
                f"means 'send no sampling parameter at all'. Got "
                f"temperature={spec.temperature!r}, top_p={spec.top_p!r}."
            )
        # ``daily_budget=None`` is forced: DailyQuotaExhausted is an OpenRouter concept
        # (the 1,000/day cap) and must never fire on this route — a 429 here is a
        # per-minute limit that clears in seconds.
        if daily_budget is not None:
            logger.info(
                "ignoring daily_budget=%s — the Anthropic API has no daily request "
                "cap; limits are per-minute (requests, input tokens, output tokens)",
                daily_budget,
            )
        super().__init__(
            cache_dir=cache_dir, spec=spec, api_key=api_key, timeout=timeout,
            min_interval_s=min_interval_s, max_attempts=max_attempts,
            daily_budget=None, env_file=env_file,
        )
        #: When True the disk cache is neither read nor written. Exists for
        #: ``src/probe_stability.py``, which measures generation variance — a cache
        #: would defeat it, and it must not pollute the main prediction cache.
        self.disable_cache = disable_cache
        self._sdk: Any = None
        #: How this model's answer shape is guaranteed (``ModelSpec.answer_channel``): True on
        #: Sonnet 5.5 / Opus 5.5 (schema in ``output_config.format``, no tool sent), False on
        #: ``claude-sonnet-5`` (the forced verdict tool, byte for byte as before).
        self.structured_output: bool = spec.answer_channel == "structured_output"
        self.rate_gate: api_limits.RateGate = (
            rate_gate if rate_gate is not None else api_limits.rate_gate(spec.provider_api))
        self.spend_guard: api_limits.SpendGuard = (
            spend_guard if spend_guard is not None else api_limits.SpendGuard(None))
        #: Tokens and dollars, fresh vs cached replay — the manifest's ``api_usage``.
        self.usage: api_limits.UsageLedger = api_limits.UsageLedger()

    # -- accounting ---------------------------------------------------------------
    # Not `usage_report` / `merge_usage_from`: `src.run` files those under the CLI route's
    # `cli_usage`, whose buckets mean subscription usage, not dollars.
    def api_usage_report(self) -> dict[str, Any]:
        """The manifest's ``api_usage``: fresh vs total tokens and dollars, the cap, the gate."""
        return self.usage.report(self.spec, self.spend_guard, self.rate_gate)

    def merge_api_usage_from(self, others: list[Any]) -> None:
        """Fold worker clients' ledgers into this one (``--workers``: the run's own client makes no
        calls, so without this its ``api_usage`` would read zero)."""
        self.usage.merge([o.usage for o in others
                          if o is not self and isinstance(getattr(o, "usage", None),
                                                          api_limits.UsageLedger)])

    # -- key ----------------------------------------------------------------------
    @property
    def api_key(self) -> str:
        if self._api_key is None:
            self._api_key = load_anthropic_api_key(env_file=self._env_file)
        return self._api_key

    def _tool_key_parts(
        self, tool: dict[str, Any] | None, tool_choice: str
    ) -> dict[str, Any]:
        """This route's tool-related :meth:`cache_key` inputs, when a schema is sent.

        Forced tool (``claude-sonnet-5``): the base class's, so every key is byte-identical to
        before. Structured output: the tool's name (``submit_verdict`` when ``tool`` is None, which
        appends nothing) and :data:`STRUCTURED_OUTPUT_TOOL_CHOICE` in place of ``tool_choice``, so a
        key says which channel wrote it. The schema's shape stays out of the key on both channels
        (``KEYS_ON_TOOL_SCHEMA`` is False, inherited): it is persisted and checked on read
        (``_tool_schema_differs``), as on OpenRouter.
        """
        if not self.structured_output:
            return super()._tool_key_parts(tool, tool_choice)
        return {
            "tool_name": _DEFAULT_TOOL_NAME if tool is None else tool["function"]["name"],
            "tool_choice": STRUCTURED_OUTPUT_TOOL_CHOICE,
        }

    def _key_parts(
        self, tool: dict[str, Any] | None, tool_choice: str, send_tools: bool
    ) -> dict[str, Any]:
        """The parts :meth:`call` keys on and :meth:`evict` re-derives — one method, so the two
        cannot disagree. A prose call (``send_tools=False``: RefChecker's extraction, brief
        generation) sends no schema, so it keys exactly as the base class does."""
        if self.structured_output and not send_tools:
            return super()._tool_key_parts(tool, tool_choice)
        return self._tool_key_parts(tool, tool_choice)

    def evict(
        self, *, item_id: str, prompt_condition: str, sub_condition: str,
        prompt_sha256: str, system_prefix: str = "", tool_choice: str = "forced",
        send_tools: bool = True, tool_name: str = _DEFAULT_TOOL_NAME,
        tool: dict[str, Any] | None = None,
    ) -> bool:
        """Delete one cached response, addressed exactly as :meth:`call` addressed it.

        Overridden because the inherited version keys a tool-less call on ``tool_choice`` as
        given ("forced"), while :meth:`call` keys the structured-output channel on
        :data:`STRUCTURED_OUTPUT_TOOL_CHOICE` — every truncation retry would have deleted
        nothing and re-read the truncation, a bad cached response never re-fetched (the CLI
        route avoids it the same way). The forced-tool path is the base class's, unchanged.
        """
        if not self.structured_output:
            return super().evict(
                item_id=item_id, prompt_condition=prompt_condition,
                sub_condition=sub_condition, prompt_sha256=prompt_sha256,
                system_prefix=system_prefix, tool_choice=tool_choice, send_tools=send_tools,
                tool_name=tool_name, tool=tool,
            )
        parts = self._key_parts(tool, tool_choice, send_tools)
        if tool is None and tool_name != _DEFAULT_TOOL_NAME:
            parts["tool_name"] = tool_name        # a caller naming the tool instead of passing it
        # The base implementation maps a picture-carrying item to its composed id and,
        # given no `tool`, keys on exactly the `tool_name` / `tool_choice` handed to it.
        return super().evict(
            item_id=item_id, prompt_condition=prompt_condition, sub_condition=sub_condition,
            prompt_sha256=prompt_sha256, system_prefix=system_prefix,
            tool_choice=parts["tool_choice"], send_tools=send_tools,
            tool_name=parts["tool_name"],
        )

    # -- SDK ----------------------------------------------------------------------
    def _sdk_client(self) -> Any:
        """The ``anthropic.Anthropic`` client, constructed lazily and once.

        ``max_retries=0`` is load-bearing: the SDK's default of 2 retries — which
        covers timeouts too — would stack under this client's own retry loop and
        multiply the wall-clock of every failure. One retry policy, and it lives here.
        """
        if self._sdk is None:
            import anthropic

            self._sdk = anthropic.Anthropic(api_key=self.api_key, max_retries=0)
        return self._sdk

    # -- request ------------------------------------------------------------------
    @staticmethod
    def _anthropic_tool(tool: dict[str, Any] | None) -> dict[str, Any]:
        """A tool in Anthropic's shape. ``None`` is :data:`ANTHROPIC_VERDICT_TOOL` itself, so the
        default request is byte for byte what it always was."""
        if tool is None:
            return ANTHROPIC_VERDICT_TOOL
        function = tool["function"]
        out: dict[str, Any] = {"name": function["name"]}
        if function.get("description"):
            out["description"] = function["description"]
        out["input_schema"] = function["parameters"]
        return out

    @staticmethod
    def _forced_tool_choice(tool: dict[str, Any] | None) -> dict[str, Any]:
        if tool is None:
            return ANTHROPIC_TOOL_CHOICE
        return {"type": "tool", "name": tool["function"]["name"]}

    def _refuse_misconfigured(self, *, output_config: dict[str, Any] | None, tool_choice: str,
                              send_tools: bool) -> None:
        """Refuse a request this route cannot send as asked — before the cache is read, so a
        misconfigured arm is never served an answer written for a different request."""
        if output_config and "format" in output_config:
            raise ClientError(
                "output_config already carries a `format`; on this route the format is built "
                "from the tool by the client, so an arm must not set one.")
        if self.structured_output and send_tools and tool_choice != "forced":
            raise ClientError(
                f"tool_choice={tool_choice!r} has no meaning on the structured-output channel: "
                f"no tool is offered, and the reply's SHAPE is fixed by the schema. An arm asking "
                f"for anything else is misconfigured.")

    def build_kwargs(
        self,
        *,
        system_text: str,
        user_messages: list[dict[str, Any]],
        max_tokens: int,
        thinking: dict[str, Any] | None,
        output_config: dict[str, Any] | None,
        tool_choice: str = "forced",
        send_tools: bool = True,
        tool: dict[str, Any] | None = None,
    ) -> dict[str, Any]:
        """Assemble the ``messages.create`` / ``.stream`` kwargs.

        By construction this can never contain ``temperature``, ``top_p``, ``top_k``
        or ``seed`` — the first three 400 at non-default values on this model and the
        fourth does not exist on this API — nor ``fallbacks``: a refusal is recorded, never
        re-run on another model.

        ``thinking=None`` **omits the field entirely**, and on ``claude-sonnet-5`` an
        omitted ``thinking`` runs adaptive thinking — it is *not* off. Every arm that
        intends thinking off must pass ``{"type": "disabled"}`` explicitly; only the
        thinking probe's baseline arm deliberately omits it, to measure the default.
        ``output_config=None`` likewise omits the field, which means the server default
        effort (``high``) applies — the manifest records the exact payloads sent so
        "unset" is never mistaken for "off".

        On the structured-output channel (Sonnet 5.5 / Opus 5.5) no ``tools`` and no
        ``tool_choice`` are sent: the tool's schema (the verdict tool's when ``tool`` is None), sanitised by
        :func:`structured_output_schema`, rides in ``output_config.format`` beside the arm's
        effort, and the system block carries a 5-minute cache mark. ``send_tools=False`` (prose)
        sends no format at all.
        """
        self._refuse_misconfigured(output_config=output_config, tool_choice=tool_choice,
                                   send_tools=send_tools)
        if self.structured_output:
            kwargs: dict[str, Any] = {"model": self.model, "max_tokens": max_tokens}
            if system_text:
                kwargs["system"] = [{"type": "text", "text": system_text,
                                     "cache_control": dict(API_CACHE_CONTROL)}]
            kwargs["messages"] = user_messages
            if thinking is not None:
                kwargs["thinking"] = thinking
            config = dict(output_config or {})
            if send_tools:
                schema, _stripped = structured_output_schema(tool)
                config["format"] = {"type": "json_schema", "schema": schema}
            if config:
                kwargs["output_config"] = config
            return kwargs

        kwargs = {
            "model": self.model,
            "max_tokens": max_tokens,
            "system": system_text,
            "messages": user_messages,
        }
        if send_tools:
            kwargs["tools"] = [self._anthropic_tool(tool)]
            kwargs["tool_choice"] = (
                self._forced_tool_choice(tool) if tool_choice == "forced" else {"type": "auto"}
            )
        if thinking is not None:
            kwargs["thinking"] = thinking
        if output_config is not None:
            kwargs["output_config"] = output_config
        return kwargs

    @staticmethod
    def _split_messages(
        messages: list[dict[str, str]], system_prefix: str
    ) -> tuple[str, list[dict[str, str]]]:
        """OpenAI-style messages -> (system text, user messages), prefix applied.

        The Anthropic API takes ``system`` as its own parameter rather than a message
        role; the prompt files and ``PromptSet.render`` stay byte-identical across
        routes, so ``prompt_sha256`` remains comparable across every run.
        """
        system_text = ""
        user_messages: list[dict[str, str]] = []
        for message in messages:
            if message.get("role") == "system" and not system_text:
                system_text = message["content"]
            else:
                user_messages.append(dict(message))
        if not user_messages:
            raise ClientError("messages carry no user turn to send")
        if system_prefix:
            if not system_text:
                raise ClientError(
                    f"system_prefix {system_prefix!r} was requested but the messages "
                    f"carry no system role to prepend it to"
                )
            system_text = system_prefix + system_text
        return system_text, user_messages

    def _api_user_messages(
        self, user_messages: list[dict[str, Any]], media_plan: media.MediaPlan | None,
        cache_prefix: str | None,
    ) -> tuple[list[dict[str, Any]], bool]:
        """The user turns as sent, and whether the document's end carries a cache mark.

        A text-only turn without a cache mark stays a plain string (the historical request). A
        turn with pictures becomes text and base64 ``image`` blocks in reading order
        (``media.claude_content``). Structured-output channel only: with
        ``cache_prefix`` (the turn's start through its document) the turn is built from two halves
        split there (``media.document_cut``) and the document's last block carries
        :data:`API_CACHE_CONTROL`, so the next statement about the same document reads it back from
        the prompt cache. The blocks join to exactly the text one turn would send.
        """
        out: list[dict[str, Any]] = []
        marked = False
        for message in user_messages:
            text = message.get("content")
            if message.get("role") != "user" or not isinstance(text, str):
                out.append(message)
                continue
            cut = (media.document_cut(text, cache_prefix)
                   if self.structured_output and cache_prefix and not marked else 0)
            if cut:
                head = media.claude_content(text[:cut])
                tail = media.claude_content(text[cut:])
                if head:
                    head[-1] = {**head[-1], "cache_control": dict(API_CACHE_CONTROL)}
                    marked = True
                out.append({**message, "content": head + tail})
            elif media_plan is not None:
                out.append({**message, "content": media.claude_content(text)})
            else:
                out.append(message)
        return out, marked

    @staticmethod
    def _anthropic_params_differ(
        cached: dict[str, Any],
        max_tokens: int,
        thinking: dict[str, Any] | None,
        output_config: dict[str, Any] | None,
    ) -> str:
        """How a cached entry's request config differs from this one, or ``""``.

        The cache key deliberately excludes these (it has six base components), so a raised
        budget or a changed thinking payload would otherwise silently re-serve a
        response generated under the old configuration. ``output_config`` is the arm's (the
        effort), without the format the client adds.
        """
        differences: list[str] = []
        if "max_tokens" in cached and cached["max_tokens"] != max_tokens:
            differences.append(f"max_tokens {cached['max_tokens']} != {max_tokens}")
        if "thinking" in cached and cached["thinking"] != thinking:
            differences.append(f"thinking {cached['thinking']!r} != {thinking!r}")
        if "output_config" in cached and cached["output_config"] != output_config:
            differences.append(
                f"output_config {cached['output_config']!r} != {output_config!r}"
            )
        return "; ".join(differences)

    # -- the response ---------------------------------------------------------------
    def _served_by_other_model(self, body: dict[str, Any]) -> str | None:
        """The model that wrote this reply when it is not the requested one, else ``None``.

        Defensive: no fallback is ever requested, so this should never fire. It is checked on
        this route anyway — whatever another model wrote is not this model's answer. Three signals:
        the top-level ``model``, a ``fallback_message`` entry in ``usage.iterations`` (the API's
        served-by record), and a ``fallback`` content block (a switch point)."""
        served = body.get("model")
        if isinstance(served, str) and served and not _same_model(served, self.model):
            return served
        usage = body.get("usage")
        iterations = usage.get("iterations") if isinstance(usage, dict) else None
        for entry in iterations if isinstance(iterations, list) else []:
            if isinstance(entry, dict) and entry.get("type") == "fallback_message":
                model = entry.get("model")
                return model if isinstance(model, str) and model else "a fallback model"
        content = body.get("content")
        for block in content if isinstance(content, list) else []:
            if isinstance(block, dict) and block.get("type") == "fallback":
                target = block.get("to")
                model = target.get("model") if isinstance(target, dict) else None
                return model if isinstance(model, str) and model else "a fallback model"
        return None

    def _normalize(self, raw: dict[str, Any], *, tool_name: str | None) -> dict[str, Any]:
        """The body `src.parse` reads, from the body the API returned.

        * Another model's answer → ``stop_reason: "refusal"`` plus ``served_by_other_model``:
          missing data, never a label.
        * Structured-output channel with a tool in play (``tool_name`` set): when the reply is not
          a refusal and its text parses as one JSON object, a ``tool_use`` block named after the
          tool is appended (the text block is kept), marked ``"synthetic": "structured_output"``.
          Otherwise nothing is added, and `src.parse` records the truncation (``max_tokens``), the
          schema failure or the refusal exactly as it does for a forced tool call.
        * Anything else is returned as received — the forced-tool path is unchanged.
        """
        body = dict(raw)
        other = self._served_by_other_model(body)
        if other is not None:
            body["stop_reason"] = "refusal"
            body["served_by_other_model"] = other
            return body
        if not (self.structured_output and tool_name is not None):
            return body
        content = body.get("content")
        if body.get("stop_reason") == "refusal" or not isinstance(content, list):
            return body
        payload = _json_object_from_text(content)
        if payload is not None:
            body["content"] = [*content, {
                "type": "tool_use", "id": SYNTHETIC_TOOL_USE_ID, "name": tool_name,
                "input": payload, "synthetic": SYNTHETIC_TOOL_USE_ID,
            }]
        return body

    # -- streaming under a wall clock ------------------------------------------------
    def _stream_message(self, sdk: Any, request_kwargs: dict[str, Any], *, item_id: str,
                        started: float) -> Any:
        """One streamed request, read to its final message — within ``item_time_limit_s``.

        The per-statement time limit on this route. A read timeout fires only after that long in silence, and the API
        keeps a stream alive with ``ping`` events that the SDK swallows, so neither the timeout nor
        a check between events can bound a stream that pings and says nothing else. A watchdog
        timer therefore closes the stream at the deadline; the reader stops however the close
        surfaces, and the statement is skipped as ``time_limit`` (never retried — `src.run`
        decides whether it is asked again). Without a limit the stream is read as before.

        A message the stream finished before the watchdog fired is returned even if the close
        raced it; an unfinished one (no ``stop_reason``) never is.
        """
        limit = self.item_time_limit_s
        with sdk.messages.stream(**request_kwargs) as event_stream:
            if limit is None:
                return event_stream.get_final_message()
            deadline = started + limit
            fired = threading.Event()

            def _cut() -> None:
                fired.set()
                try:
                    event_stream.close()
                except Exception:  # noqa: BLE001 — best effort; the reader stops either way
                    pass

            watchdog = threading.Timer(max(0.0, deadline - time.monotonic()), _cut)
            watchdog.daemon = True
            watchdog.start()
            exhausted = False
            try:
                for _event in event_stream:
                    if time.monotonic() >= deadline:
                        break
                else:
                    exhausted = True
            except Exception:
                # A failure the deadline did not cause is the request's own (an overloaded
                # error mid-stream, a dropped connection): handled by the caller's retry policy.
                if not fired.is_set() and time.monotonic() < deadline:
                    raise
            finally:
                watchdog.cancel()
                # A close already under way finishes before this thread closes the stream on
                # leaving the `with` block, so the two never close it at once.
                watchdog.join(timeout=5.0)
            if exhausted:
                if not fired.is_set():
                    # Read to its end in time: exactly what the path without a limit returns.
                    return event_stream.get_final_message()
                try:
                    message = event_stream.get_final_message()
                except Exception:  # noqa: BLE001 — closed before a message existed
                    message = None
                if message is not None and getattr(message, "stop_reason", None) is not None:
                    return message          # it finished just as the watchdog fired
            self._account_cut_stream(event_stream)
        self.stats.timeouts += 1
        raise ItemTimeLimitExceeded(
            f"{item_id}: skipped — the answer was still streaming at {limit:.0f} s "
            f"({self.spec.key}'s per-statement limit). Recorded as missing data, never a "
            f"label.")

    def _account_cut_stream(self, event_stream: Any) -> None:
        """Bill a stream closed at the deadline at what its last snapshot reports (input, and the
        output so far): those tokens are billed, so the cap must see them."""
        try:
            snapshot = event_stream.current_message_snapshot
            dump = snapshot.model_dump(mode="json")
        except Exception:  # noqa: BLE001 — nothing received yet: nothing to count
            return
        usage = dump.get("usage") if isinstance(dump, dict) else None
        if not isinstance(usage, dict):
            return
        cost = api_limits.anthropic_call_cost(self.spec, usage)
        self.spend_guard.add(cost.usd)
        self.usage.record(cost, fresh=True)

    # -- the call -----------------------------------------------------------------
    def call(  # noqa: PLR0912, PLR0915 — the branch-per-exception shape mirrors src.client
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
        thinking: dict[str, Any] | None = None,
        output_config: dict[str, Any] | None = None,
        stream: bool = False,
    ) -> CallResult:
        """One item's call, from cache when possible. The body returned is the normalized one.

        Order: key → cache read (served unless stale) → spend cap → rate gate → request (with
        retries) → normalize → cost → spend cap and ledger → cache write.

        ``tool`` is the forced tool (``claude-sonnet-5``) or the schema the reply is held to
        (structured output); ``None`` is the default ``submit_verdict``. ``cache_prefix`` marks
        the document for the prompt cache on the structured-output channel and is ignored on the
        forced-tool path, whose request stays as it was.

        ``reasoning`` / ``extra_body`` are OpenRouter concepts, accepted only so the
        two clients share a call signature; a non-empty value here is a routing bug
        and is refused rather than silently dropped.
        """
        if reasoning is not None:
            raise ClientError(
                f"{item_id}: `reasoning` is an OpenRouter body field; the Anthropic "
                f"route takes `thinking` / `output_config`. A registry arm carrying "
                f"both is misconfigured."
            )
        if extra_body:
            raise ClientError(
                f"{item_id}: extra_body {sorted(extra_body)} has no meaning on the "
                f"Anthropic route; refusing to drop it silently."
            )
        self._refuse_misconfigured(output_config=output_config, tool_choice=tool_choice,
                                   send_tools=send_tools)

        # A message that links a picture (a CAP paper's tables and figures) is sent with
        # each picture in place, and what is sent joins the key through the item id. A model not
        # registered as reading pictures is refused before anything leaves (`claude-sonnet-5`).
        media_plan = media.plan(messages)
        if media_plan is not None:
            media.require_support(self.spec)
            item_id = self._media_item_id(item_id, media_plan)

        # Through the shared accessor, so `evict` computes the same key.
        key_parts = self._key_parts(tool, tool_choice, send_tools)
        key = self.cache_key(
            item_id=item_id, prompt_condition=prompt_condition,
            sub_condition=sub_condition, prompt_sha256=prompt_sha256,
            system_prefix=system_prefix, send_tools=send_tools, **key_parts,
        )
        # The sent schema's shape — persisted and compared on read, never keyed.
        stripped: tuple[str, ...] = ()
        if not send_tools:
            schema_sha = ""
        elif self.structured_output:
            sent_schema, stripped = structured_output_schema(tool)
            schema_sha = _schema_sha(sent_schema)
        else:
            schema_sha = tool_schema_sha(tool)
        system_text, user_messages = self._split_messages(messages, system_prefix)

        if not self.disable_cache:
            cached = self._read_cache(key)
            if cached is not None:
                stale = "; ".join(filter(None, (
                    self._anthropic_params_differ(cached, max_tokens, thinking, output_config),
                    self._tool_schema_differs(cached, schema_sha),
                )))
                if stale:
                    logger.warning(
                        "cache entry %s for %s was generated under different request "
                        "config (%s); re-calling rather than serving it",
                        key[:12], item_id, stale,
                    )
                else:
                    self.stats.cached += 1
                    body = cached.get("response", {})
                    self.stats.providers.add(self.spec.provider_display)
                    # Priced at what it cost when it was made — `total` only, never `fresh`.
                    self.usage.record(api_limits.CallCost.from_dict(cached.get("usage_cost")),
                                      fresh=False)
                    return CallResult(item_id, key, body, from_cache=True)

        import anthropic
        import httpx

        api_messages, document_marked = self._api_user_messages(
            user_messages, media_plan, cache_prefix)
        request_kwargs = self.build_kwargs(
            system_text=system_text, user_messages=api_messages,
            max_tokens=max_tokens, thinking=thinking, output_config=output_config,
            tool_choice=tool_choice, send_tools=send_tools, tool=tool,
        )
        prompt_cache = ({"ttl": "5m", "system": bool(system_text), "document": document_marked}
                        if self.structured_output else None)
        request_timeout = self.timeout_for(max_tokens)
        sdk = self._sdk_client().with_options(timeout=request_timeout)

        last_error: str = ""
        attempt = 0
        rate_limit_attempts = 0
        while attempt < self.max_attempts:
            attempt += 1
            # The cap before every request that would bill; again after a wait at the gate,
            # since other workers may have spent it meanwhile. SpendCapReached is a clean stop.
            self.spend_guard.check(item_id)
            if self.rate_gate.wait() > 0.0:
                self.spend_guard.check(item_id)
            self._pace()
            started = time.monotonic()
            self._last_call_at = started
            try:
                if stream:
                    message = self._stream_message(sdk, request_kwargs, item_id=item_id,
                                                   started=started)
                else:
                    message = sdk.messages.create(**request_kwargs)
            except anthropic.AuthenticationError as exc:
                raise FatalAPIError(
                    f"401 from the Anthropic API. The key ({redact(self._api_key)}) is "
                    f"invalid or revoked. Not retried. Check {ANTHROPIC_ENV_VAR}."
                ) from exc
            except anthropic.PermissionDeniedError as exc:
                raise FatalAPIError(
                    f"403 from the Anthropic API — the key lacks permission for "
                    f"{self.model}. Not retried."
                ) from exc
            except anthropic.NotFoundError as exc:
                raise FatalAPIError(
                    f"404 from the Anthropic API for model {self.model!r}. The id is "
                    f"wrong or not available to this organisation (it must be exactly "
                    f"{self.model!r} — a date suffix 404s). Not retried."
                ) from exc
            except anthropic.BadRequestError as exc:
                limit_reason = _account_limit_reason(exc)
                if limit_reason:
                    raise AnthropicSpendLimitReached(
                        f"{item_id}: the account's spend limit set in the Console is reached, or its "
                        f"credit is used up ({limit_reason[:300]}). A clean stop: raise the limit or "
                        f"add credit and re-invoke; finished statements are kept and replay from the cache."
                    ) from exc
                # A malformed request will be malformed on every retry.
                raise ClientError(
                    f"{item_id}: 400 from the Anthropic API: {_error_text(exc)[:400]}"
                ) from exc
            except anthropic.APIStatusError as exc:
                status = getattr(exc, "status_code", None)
                error_type = getattr(exc, "type", None)
                if status == 402:
                    raise FatalAPIError(
                        f"402 from the Anthropic API — a billing problem on the account "
                        f"({_error_text(exc)[:200]}). Not retried."
                    ) from exc
                if status == 429 or error_type == "rate_limit_error":
                    limit_reason = _account_limit_reason(exc)
                    if limit_reason:
                        raise AnthropicSpendLimitReached(
                            f"{item_id}: the organisation's monthly API spend cap is reached "
                            f"({limit_reason[:300]}). A clean stop: retrying fails until access "
                            f"resumes or the tier is raised; finished statements are kept."
                        ) from exc
                    # Per-minute, never per-day. This must not end the run and must not
                    # spend the attempts reserved for real errors, like upstream congestion on
                    # OpenRouter. The wait happens at the shared gate, so every worker pauses, not just this one.
                    self.stats.http_429 += 1
                    self.stats.retries += 1
                    attempt -= 1
                    rate_limit_attempts += 1
                    response = getattr(exc, "response", None)
                    wait = (_rate_limit_wait(getattr(response, "headers", None))
                            if status == 429 else None)
                    wait = _RATE_LIMIT_DEFAULT_WAIT_S if wait is None else wait
                    last_error = f"429 rate limited (wait {wait:.0f}s)"
                    if rate_limit_attempts >= _RATE_LIMIT_MAX_ATTEMPTS:
                        raise ClientError(
                            f"{item_id}: rate-limited {rate_limit_attempts} consecutive "
                            f"times. Anthropic limits are per-MINUTE (requests, input "
                            f"tokens, output tokens) — this is NOT a daily cap, and "
                            f"resuming later re-reads the cache. With TRIVIA+ prompts in "
                            f"the tens of thousands of tokens, the input-tokens-per-minute "
                            f"limit is the likely binder; check the account tier."
                        ) from exc
                    self.rate_gate.close_for(wait, reason=f"429 on {item_id}")
                    logger.warning(
                        "429 from Anthropic (attempt %d/%d) — per-minute limit, every worker "
                        "waits %.0fs at the gate; this is not a daily cap",
                        rate_limit_attempts, _RATE_LIMIT_MAX_ATTEMPTS, wait,
                    )
                    continue
                if (status is not None and status >= 500) or error_type in _RETRYABLE_ERROR_TYPES:
                    # 500 api_error / 529 overloaded — provider-side, retryable; also the same
                    # errors arriving mid-stream as an SSE `error` event (status 200 by then).
                    self.stats.http_5xx += 1
                    self.stats.retries += 1
                    last_error = (f"{status} {error_type or ''} from the Anthropic API: "
                                  f"{str(exc)[:300]}")
                    self._sleep_backoff(attempt, reason=str(error_type or status))
                    continue
                raise ClientError(
                    f"{item_id}: {status} from the Anthropic API: {_error_text(exc)[:400]}"
                ) from exc
            except (anthropic.APITimeoutError, httpx.TimeoutException) as exc:
                # Same policy as the OpenRouter route: if generation genuinely
                # needs longer than the budget it will need it again — bound the damage.
                self.stats.timeouts += 1
                last_error = f"timed out after {request_timeout:.0f}s: {exc}"
                self._skip_timed_out_item(item_id, request_timeout)   # per-statement time limit
                if attempt >= _MAX_TIMEOUT_ATTEMPTS:
                    raise ClientError(
                        f"{item_id} timed out {attempt}x at {request_timeout:.0f}s "
                        f"(max_tokens={max_tokens}). Not retrying further. Record it "
                        f"as a parse_failure."
                    ) from exc
                self.stats.retries += 1
                self._sleep_backoff(attempt, reason="timeout")
                continue
            except (anthropic.APIConnectionError, httpx.TransportError,
                    httpx.StreamError) as exc:
                # A dropped connection, before the response or mid-stream (the SDK does not wrap
                # a read that fails while a stream is being consumed).
                last_error = f"{type(exc).__name__}: {exc}"
                self.stats.retries += 1
                self._sleep_backoff(attempt, reason="network")
                continue
            except anthropic.APIError as exc:
                raise ClientError(
                    f"{item_id}: {type(exc).__name__} from the Anthropic API: "
                    f"{_error_text(exc)[:400]}"
                ) from exc

            elapsed = time.monotonic() - started
            raw = message.model_dump(mode="json")
            body = self._normalize(
                raw, tool_name=self.spec.response_tool_name(tool) if send_tools else None)
            other_model = body.get("served_by_other_model")
            if other_model:
                logger.warning(
                    "%s: the reply was written by %s, not %s — recorded as a REFUSAL, never a "
                    "label", item_id, other_model, self.model)
            cost = api_limits.anthropic_call_cost(self.spec, raw.get("usage"))
            self.spend_guard.add(cost.usd)
            self.usage.record(cost, fresh=True)
            self.stats.calls += 1
            self.stats.providers.add(self.spec.provider_display)

            if not self.disable_cache:
                self._write_cache(key, {
                    "cache_key": key,
                    "item_id": item_id,
                    "model": self.model,
                    "provider_requested": self.provider,
                    "prompt_condition": prompt_condition,
                    "sub_condition": sub_condition,
                    "prompt_sha256": prompt_sha256,
                    # The Anthropic API has no seed parameter and rejects non-default
                    # sampling params — recorded as null so the artefact itself says
                    # "not sent", not merely "not recorded".
                    "seed": None,
                    "temperature": None,
                    "top_p": None,
                    "max_tokens": max_tokens,
                    "thinking": thinking,
                    # The arm's payload (the effort). The format the structured-output channel
                    # adds is the schema, recorded by its fingerprint below.
                    "output_config": output_config,
                    "system_prefix": system_prefix,
                    # As keyed, so the key can be recomputed from the entry (the
                    # forced-tool path keeps its historical `None` for a tool-less call).
                    "tool_choice": (key_parts["tool_choice"] if self.structured_output
                                    else (tool_choice if send_tools else None)),
                    "send_tools": send_tools,
                    "tool_name": (key_parts["tool_name"]
                                  if self.structured_output or send_tools else None),
                    # The shape of the schema actually sent, compared on read.
                    "tool_schema_sha": schema_sha if send_tools else None,
                    "answer_channel": self.spec.answer_channel,
                    **({"schema_stripped": list(stripped)}
                       if self.structured_output and send_tools else {}),
                    "stream": stream,
                    "http_status": 200,
                    "attempts": attempt,
                    "elapsed_s": round(elapsed, 3),
                    "timeout_s": round(request_timeout, 1),
                    # What the pictures were, when there were any (never their bytes).
                    **({"media": {"images": media_plan.n_images,
                                  "image_bytes": media_plan.image_bytes,
                                  "digest": media_plan.digest}}
                       if media_plan is not None else {}),
                    # What cache marks were sent: cost, never the answer — not in the key.
                    "prompt_cache": prompt_cache,
                    "usage_cost": cost.to_dict(),
                    "cost_usd": cost.usd,
                    # The response body only — normalized (what `src.parse` reads). Request
                    # headers are never persisted.
                    "response": body,
                })
            return CallResult(item_id, key, body, from_cache=False, attempts=attempt,
                              http_status=200, elapsed_s=elapsed)

        raise ClientError(
            f"giving up on {item_id} after {self.max_attempts} attempts. "
            f"Last error: {last_error}"
        )

    # -- token counting -----------------------------------------------------------
    def count_input_tokens(
        self, *, messages: list[dict[str, str]], send_tools: bool = True,
        tool: dict[str, Any] | None = None,
    ) -> int:
        """Exact input token count for one item, from the model's own tokenizer.

        ``claude-sonnet-5`` uses a new tokenizer (~30% more tokens for the same text
        than Sonnet 4.6), so no count measured on any other model — and no
        chars-per-token ratio — may stand in for this. Never ``tiktoken``: that is
        OpenAI's tokenizer and is wrong for Claude. Token counting is unbilled.

        The request is shaped like the real one: the forced tool on the forced-tool path, the
        schema as ``output_config.format`` on the structured-output channel (``tool_choice``
        ``tool`` / ``any`` is a 400 on Sonnet 5.5 and Opus 5.5 here too), pictures in place.
        """
        system_text, user_messages = self._split_messages(messages, "")
        media_plan = media.plan(messages)
        if media_plan is not None:
            media.require_support(self.spec)
        api_messages, _ = self._api_user_messages(user_messages, media_plan, None)
        kwargs: dict[str, Any] = {"model": self.model, "messages": api_messages}
        if self.structured_output:
            if system_text:
                kwargs["system"] = system_text
            if send_tools:
                schema, _stripped = structured_output_schema(tool)
                kwargs["output_config"] = {"format": {"type": "json_schema", "schema": schema}}
        else:
            kwargs["system"] = system_text
            if send_tools:
                kwargs["tools"] = [self._anthropic_tool(tool)]
        return int(self._sdk_client().messages.count_tokens(**kwargs).input_tokens)
