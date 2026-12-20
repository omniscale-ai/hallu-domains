"""OpenAI Responses API client — GPT-6 Luna by API key, the third HTTP transport.

``POST https://api.openai.com/v1/responses`` through ``requests`` (no new dependency), never
OpenRouter. Subclasses :class:`~src.client.OpenRouterClient`, as ``AnthropicClient`` does, so the
disk cache layout, :meth:`cache_key`, ``timeout_for``, the per-statement time limit, ``_media_item_id``,
stats and :meth:`evict` are inherited, not forked.

Why the Responses API and not Chat Completions: on Chat Completions this model calls a function only
with reasoning ``none``; Responses takes a reasoning effort beside either answer channel below.

**The answer channel is structured output, not a forced tool call.** GPT-6
Luna's registry entry carries ``answer_channel="structured_output"``, the Anthropic route's design for
Sonnet 5.5 / Opus 5.5: no tool is sent; the schema the forced tool would carry goes in ``text.format``
(``type: json_schema``, ``strict: true``), and the JSON reply is turned back into a function call named
after the tool (``"synthetic": "structured_output"``, :func:`structured_reply_as_tool_call`), so
`src.parse`, RefChecker and the summary graph read it unchanged. Why, measured live on this model: under
the forced call it sometimes skipped reasoning altogether — every call at effort ``low``, 2 of 20 at
``medium``, 1 of 20 at ``high`` — while structured output did so on 0 of those 40 (1 of 74 across every check, so
rarer, not gone: no request field is documented to force reasoning). At ``low`` every answer format skips it; no run
uses low. Strict mode needs every property required, so an
optional one is sent required-and-nullable (:func:`strict_output_schema`) and a ``null`` there is removed
from the reply again: downstream sees the field omitted, exactly as before. The model still chooses its
answer freely; only the reply's shape is fixed. The forced channel (``answer_channel="forced_tool"``)
stays implemented, byte for byte, for a spec that names it.

What the request carries, and why:

* ``instructions`` = the system message (``system_prefix`` applied), ``input`` = the user turn as
  ``input_text`` / ``input_image`` parts. The prompt files are the same files every route reads.
* Structured-output channel: ``text: {"format": {"type": "json_schema", "name", "description",
  "schema", "strict": true}}`` and no ``tools`` / ``tool_choice`` / ``parallel_tool_calls``. A schema
  keyword strict mode does not take is refused before any call, never stripped.
* Forced channel: ``tools`` = the forced tool in the Responses shape (flat, ``strict: false``),
  ``tool_choice`` the forced function, ``parallel_tool_calls: false``. ``strict`` is sent
  explicitly false there: omitted, Responses "attempts to use strict validation when the schema is
  compatible, and falls back to non-strict validation otherwise", so the mechanism would differ per tool.
* A prose call (``send_tools=False``: RefChecker's extraction, brief generation) sends neither, on both
  channels, and keys exactly as before.
* ``reasoning: {"effort": ...}`` — the arm's effort, ``none`` .. ``max``. No summary is requested.
* ``max_output_tokens`` = the arm's budget (it caps reasoning plus the answer); ``store: false``.
* Never ``temperature`` / ``top_p`` / ``seed`` (no seed exists on Responses; the spec carries
  None/None, so intervals exclude generation variance), never ``messages`` or ``response_format``; ``text`` only on the
  structured-output channel and ``tools`` only on the forced one.
* Prompt caching (cost only — "prompt caching does not change how the model generates output
  tokens"): ``prompt_cache_key`` = ``sha256(model \\0 condition \\0 prompt_sha256 \\0 cache_prefix)``
  [:32], ``prompt_cache_options: {"mode": "explicit"}`` and, when ``cache_prefix`` is given,
  one explicit ``prompt_cache_breakpoint`` on the user turn's document part. This departs from
  "automatic prefix caching", as the docs require: on GPT-5.6 and later a cache lookup
  walks only "cache lookup boundaries" (breakpoints and message endings), never arbitrary prefixes,
  and the implicit breakpoint sits at the end of the user message — unique per statement here — while
  "each request that reaches this breakpoint triggers a cache write at the 1.25x uncached rate". So
  implicit caching would bill every request's whole prompt at 1.25x and never read a byte back.
  ``mode: explicit`` turns the implicit write off; the document breakpoint is the docs' own advice
  ("Place an explicit breakpoint after the stable content in both requests"). The mark needs the
  turn's text split into two ``input_text`` parts at the document's end, joined they are the same
  text (checked, else no split). Not yet verified live: that two adjacent
  parts read exactly as one, and what a mark on a prefix under the 1,024-token minimum does (the
  docs say neither) — the first live probe should show ``cached_tokens > 0`` on a document's second
  statement and no 400 on a short abstract.

What comes back is normalized to the chat-completions shape ``src.parse`` already reads (see
:func:`normalize_response`); the provider's own body is kept beside it in the cache entry
(``raw_response``). A refusal (a ``refusal`` content part, a content-filter stop, a usage-policy
block) is a refusal: missing data, cached, never retried, never a label.

**The API key never appears in a log line, a cached file, or an error message** — headers are built
at the call site and never stored, failures quote status and error body only, ``redact`` shows at
most eight characters.

Docs checked (GPT-6 family current):

* https://developers.openai.com/api/docs/api-reference/responses/create (input_text with
  ``prompt_cache_breakpoint``; input_image ``detail`` high|low|auto|original; strict when omitted)
* https://developers.openai.com/api/reference/python/resources/responses/methods/create
  (``max_output_tokens`` minimum 16; ``store`` default true; no ``seed``; status values; usage
  ``input_tokens_details.cached_tokens`` / ``cache_write_tokens``,
  ``output_tokens_details.reasoning_tokens``; ToolChoiceFunction ``{type, name}``; refusal part)
* https://developers.openai.com/api/docs/api-reference/responses/object (``incomplete_details.reason``
  max_output_tokens | max_messages | content_filter | steered; ``error.code`` server_error,
  rate_limit_exceeded, invalid_prompt, ...)
* https://developers.openai.com/api/docs/guides/function-calling (flat function tools;
  ``parallel_tool_calls: false`` "ensures exactly zero or one tool is called")
* https://developers.openai.com/api/docs/guides/reasoning (effort none..max, model-dependent;
  summaries only on opt-in; status incomplete / reason max_output_tokens)
* https://developers.openai.com/api/docs/guides/prompt-caching (lookup boundaries, implicit vs
  explicit mode, 1,024-token minimum, 1.25x writes on GPT-5.6+, ~15 req/min per key)
* https://developers.openai.com/api/docs/guides/images-vision (``input_image`` with a base64 data URL)
* https://developers.openai.com/api/docs/guides/rate-limits (``Retry-After``; ``x-ratelimit-reset-*``
  as "1s" / "6m0s"; failed requests count against the per-minute limit)
* https://developers.openai.com/api/docs/guides/error-codes (429 ``slow_down`` vs the billing 429s
  ``credit_balance_exhausted``, ``organization_spend_limit_exceeded``,
  ``project_spend_limit_exceeded``, ``organization_usage_limit_exceeded``, all of type
  ``rate_limit_error``: "Retrying billing, spend, or quota errors won't restore API access";
  503 ``server_is_overloaded``)
* https://developers.openai.com/api/docs/models/gpt-6-luna (efforts none|low|medium|high|xhigh|max,
  default medium; $0.10 / $0.01 cached / $0.125 cache write / $0.50 out; 128,000 max output)
* https://developers.openai.com/api/reference/overview (``OpenAI-Organization`` /
  ``OpenAI-Project`` headers; ``x-request-id``)
"""

from __future__ import annotations

import copy
import email.utils
import hashlib
import json
import logging
import os
import re
import time
from pathlib import Path
from typing import Any, Final

from src import api_limits, media
from src.api_limits import CallCost, RateGate, SpendGuard, UsageLedger, openai_call_cost
from src.client import (
    CallResult,
    ClientError,
    FatalAPIError,
    OpenRouterClient,
    VERDICT_TOOL,
    _DEFAULT_TOOL_NAME,
    _MAX_TIMEOUT_ATTEMPTS,
    _read_body_by,
    tool_schema_sha,
)
from src.models import ModelSpec
from src.quota import QuotaError, redact

logger = logging.getLogger(__name__)

__all__ = [
    "DOCUMENT_CACHE_BREAKPOINT",
    "OPENAI_ENV_VAR",
    "OPENAI_ORG_ENV_VAR",
    "OPENAI_PROJECT_ENV_VAR",
    "OpenAIClient",
    "PROMPT_CACHE_OPTIONS",
    "RESPONSES_ENDPOINT",
    "STRUCTURED_OUTPUT_TOOL_CHOICE",
    "SYNTHETIC_CALL_ID",
    "load_openai_api_key",
    "normalize_response",
    "prompt_cache_key",
    "responses_tool",
    "strict_output_schema",
    "structured_reply_as_tool_call",
]

RESPONSES_ENDPOINT: Final[str] = "https://api.openai.com/v1/responses"
OPENAI_ENV_VAR: Final[str] = "OPENAI_API_KEY"
#: Optional: sent as ``OpenAI-Organization`` / ``OpenAI-Project`` only when set (a key that belongs
#: to several organizations or projects needs them; a project key does not).
OPENAI_ORG_ENV_VAR: Final[str] = "OPENAI_ORG_ID"
OPENAI_PROJECT_ENV_VAR: Final[str] = "OPENAI_PROJECT_ID"

#: The committed placeholder from .env.example — refused, so a copied-but-not-edited .env fails with
#: a message naming the fix rather than a confusing 401.
_PLACEHOLDER_KEY: Final[str] = "sk-REPLACE_ME"

#: Cache marks (cost only). ``mode: explicit`` switches the implicit end-of-message write off: on
#: this model family it would bill every request's whole, never-repeated prompt at 1.25x. See the
#: module docstring.
PROMPT_CACHE_OPTIONS: Final[dict[str, str]] = {"mode": "explicit"}
#: The mark on the last text part of the user turn's document (the CLI route's document cache mark, here).
DOCUMENT_CACHE_BREAKPOINT: Final[dict[str, str]] = {"mode": "explicit"}

#: The structured-output channel's ``tool_choice`` as it is keyed — never sent: this channel sends
#: no ``tools`` and no ``tool_choice`` at all. It goes into the cache key through
#: :meth:`OpenAIClient._tool_key_parts`, so every entry written on this channel says so in its own address
#: and can never be served for a forced-call request (or the reverse). The Anthropic route keys on the same
#: value (``client_anthropic.STRUCTURED_OUTPUT_TOOL_CHOICE``).
STRUCTURED_OUTPUT_TOOL_CHOICE: Final[str] = "json_schema"

#: The ``id`` — and the ``synthetic`` marker — of the function call built from a structured-output reply. A
#: real Responses call id starts ``call_``, so the two never collide.
SYNTHETIC_CALL_ID: Final[str] = "structured_output"

#: Keywords OpenAI's strict structured output accepts (its Structured Outputs guide). A
#: schema carrying any other keyword is refused before a call (:func:`strict_output_schema`): never stripped,
#: because removing a constraint changes what the answer may contain, and never sent to fail as a 400.
_STRICT_KEYWORDS: Final[frozenset[str]] = frozenset({
    "type", "properties", "required", "additionalProperties", "items", "enum", "description", "title",
    "pattern", "format", "minLength", "maxLength", "minimum", "maximum", "minItems", "maxItems",
    "anyOf", "$ref", "$defs",
})


def explicit_cache_marks() -> bool:
    """Whether to send the explicit cache marks above. On unless ``OPENAI_PROMPT_CACHE=off`` (environment
    first, then ``.env``). The marks are not yet verified live; if OpenAI rejects them (an error naming
    ``prompt_cache``), switching them off sends the request without them — the prompt and the answer are
    unchanged, only caching falls back to OpenAI's own behaviour. ``prompt_cache_key`` is sent either way."""
    value = os.environ.get("OPENAI_PROMPT_CACHE")
    if value is None:
        try:
            from dotenv import dotenv_values
            value = (dotenv_values(".env") or {}).get("OPENAI_PROMPT_CACHE")
        except ImportError:  # pragma: no cover - dependency is pinned
            value = None
    return (value or "").strip().lower() not in {"off", "0", "false", "no"}

#: Reasoning efforts the Responses API documents (model-dependent; this model: none..max but no
#: ``minimal``). A typo is refused here rather than spent as a 400.
_EFFORTS: Final[frozenset[str]] = frozenset(
    {"none", "minimal", "low", "medium", "high", "xhigh", "max"})
#: The documented floor of ``max_output_tokens``.
_MIN_OUTPUT_TOKENS: Final[int] = 16
#: Pictures go at ``detail: "high"`` — every CAP picture (at most 1,934 px on its long side) fits the
#: high-detail patch budget unshrunk, so a table is read at the resolution it was converted at.
_IMAGE_DETAIL: Final[str] = "high"

#: Fields this client must never send, checked on every built body. ``seed`` does not exist on
#: Responses, and sampling is the model's own.
_NEVER_SENT: Final[frozenset[str]] = frozenset({
    "temperature", "top_p", "seed", "messages", "response_format", "structured_outputs",
    "fallbacks", "top_logprobs", "previous_response_id", "conversation", "background",
})
#: And per channel: the reply's shape comes from one mechanism. The forced channel never sends ``text``
#: (no format); the structured-output channel never sends a tool.
_NEVER_SENT_FORCED: Final[frozenset[str]] = frozenset({"text"})
_NEVER_SENT_STRUCTURED: Final[frozenset[str]] = frozenset({"tools", "tool_choice", "parallel_tool_calls"})

#: 429s and rate-limited 5xx get their own budget and wait at the shared gate (as upstream congestion on
#: OpenRouter does: they say nothing about our request, so they must not spend the attempts kept for real errors).
_RATE_LIMIT_MAX_ATTEMPTS: Final[int] = 30
_RATE_LIMIT_DEFAULT_WAIT_S: Final[float] = 15.0
_RATE_LIMIT_MIN_WAIT_S: Final[float] = 1.0
#: A wait the provider names is honoured up to this; beyond it the gate re-opens and the request
#: tries again (a mis-parsed header must not park fifty workers for an hour).
_RATE_LIMIT_MAX_WAIT_S: Final[float] = 300.0

#: 429s that retrying cannot fix — "Retrying billing, spend, or quota errors won't restore API
#: access." All carry ``type: rate_limit_error``, so the code decides, never the type.
#: ``insufficient_quota`` is the older spelling of the same condition and is kept.
_BILLING_429_CODES: Final[frozenset[str]] = frozenset({
    "insufficient_quota", "credit_balance_exhausted", "organization_spend_limit_exceeded",
    "project_spend_limit_exceeded", "organization_usage_limit_exceeded", "billing_hard_limit_reached",
    "billing_not_active", "access_terminated",
})
#: A 429 with an unknown code whose message reads like these is billing, not pacing.
_BILLING_429_MARKERS: Final[tuple[str, ...]] = (
    "exceeded your current quota", "credit balance", "prepaid credit", "spend limit",
    "usage limit", "billing",
)
#: 429 codes that are pacing: wait at the gate and retry.
_RATE_LIMIT_429_CODES: Final[frozenset[str]] = frozenset({"rate_limit_exceeded", "slow_down"})

#: A usage-policy block is a refusal (the CLI route's usage-policy error was once retried 5
#: times before it was recorded as one). Arrives as HTTP 400 ``invalid_prompt`` or as a ``failed``
#: response with that code — cached, never retried, never a label.
_POLICY_BLOCK_CODES: Final[frozenset[str]] = frozenset(
    {"invalid_prompt", "image_content_policy_violation"})
_POLICY_BLOCK_MARKERS: Final[tuple[str, ...]] = (
    "flagged as potentially violating", "usage policy", "limited access to this content",
)
#: ``failed`` responses that describe our input: retrying sends the same input again, so they are
#: per-item errors at once, never retried.
_INPUT_ERROR_CODES: Final[frozenset[str]] = frozenset({
    "invalid_image", "invalid_image_format", "invalid_base64_image", "invalid_image_url",
    "image_too_large", "image_too_small", "image_parse_error", "invalid_image_mode",
    "image_file_too_large", "unsupported_image_media_type", "empty_image_file",
    "failed_to_download_image", "image_file_not_found",
})


# ── the key ──────────────────────────────────────────────────────────────────────────────
def _env_or_dotenv(name: str, env_file: Path | str) -> str | None:
    """``name`` from the environment, else from ``env_file``; ``None`` when unset or blank."""
    value = os.environ.get(name)
    if value is not None and not value.strip():
        logger.warning("%s is set but EMPTY — treated as missing", name)
        value = None
    if not value:
        try:
            from dotenv import dotenv_values
        except ImportError as exc:  # pragma: no cover - dependency is pinned
            raise QuotaError("python-dotenv is not installed") from exc
        value = (dotenv_values(env_file) or {}).get(name)
    if value is None or not value.strip():
        return None
    return value.strip()


def load_openai_api_key(env_file: Path | str = ".env") -> str:
    """Read ``OPENAI_API_KEY``: environment first, ``.env`` second, fail fast otherwise.

    Empty and the committed placeholder count as missing, so a key that was never filled in stops
    the run at startup with the fix named, not as a 401 on item 1. A key not shaped ``sk-...`` is
    warned about (redacted) and used: OpenAI's key formats have changed before.

    Raises:
        QuotaError: reused from :mod:`src.quota` so ``src.run``'s preflight catches every route's
            missing key with one except clause.
    """
    key = _env_or_dotenv(OPENAI_ENV_VAR, env_file)
    if not key or key == _PLACEHOLDER_KEY or "REPLACE_ME" in key:
        raise QuotaError(
            f"{OPENAI_ENV_VAR} is not set (or is empty / still the placeholder). Copy .env.example "
            f"to .env and paste a real key (format sk-...), or set the environment variable for "
            f"this shell. The key must never be committed — .env is gitignored.")
    if not key.startswith("sk-"):
        logger.warning("%s does not start with 'sk-' (%s) — check it is an OpenAI key",
                       OPENAI_ENV_VAR, redact(key))
    return key


# ── request pieces (pure, unit-tested) ───────────────────────────────────────────────────
def responses_tool(tool: dict[str, Any]) -> dict[str, Any]:
    """An OpenAI-chat-style tool (``{"type": "function", "function": {...}}``, the shape every tool
    in this repo is written in) in the Responses shape: flat, ``strict: false``.

    The ``parameters`` object is passed by reference, so the schema sent is byte-for-byte the one
    ``tool_schema_sha`` fingerprints and the one the other routes send.
    """
    function = tool["function"]
    out: dict[str, Any] = {"type": "function", "name": function["name"]}
    if function.get("description"):
        out["description"] = function["description"]
    out["parameters"] = function["parameters"]
    out["strict"] = False
    return out


# ── the structured-output channel's schema (pure, unit-tested) ────────────────────────────
def _is_object_schema(schema: dict[str, Any]) -> bool:
    kind = schema.get("type")
    return (kind == "object" or (isinstance(kind, list) and "object" in kind)
            or "properties" in schema)


def _allows_null(schema: Any) -> bool:
    """Does this (original) schema itself accept ``null``? Then a ``null`` in a reply is a real value."""
    if not isinstance(schema, dict):
        return False
    kind = schema.get("type")
    if kind == "null" or (isinstance(kind, list) and "null" in kind):
        return True
    if None in (schema.get("enum") or []):
        return True
    return any(_allows_null(branch) for branch in schema.get("anyOf") or [])


def _nullable(schema: dict[str, Any]) -> dict[str, Any]:
    """``schema`` also accepting ``null`` — strict mode's documented way to leave a field out."""
    if _allows_null(schema):
        return schema
    out = dict(schema)
    kind = out.get("type")
    if isinstance(kind, str):
        out["type"] = [kind, "null"]
    elif isinstance(kind, list):
        out["type"] = [*kind, "null"]
    else:                       # no `type` (a `$ref`, an `anyOf`): offer null beside it
        return {"anyOf": [out, {"type": "null"}]}
    if "enum" in out:
        out["enum"] = [*out["enum"], None]
    return out


def _strict_node(node: Any, path: str, nullable: list[str]) -> dict[str, Any]:
    """One schema node as strict mode takes it, recursively. See :func:`strict_output_schema`."""
    if not isinstance(node, dict):
        raise ClientError(f"{path}: a schema node must be an object, got {type(node).__name__}")
    unknown = sorted(set(node) - _STRICT_KEYWORDS)
    if unknown:
        raise ClientError(
            f"{path}: {unknown} cannot be sent in OpenAI's strict structured output (supported: "
            f"{sorted(_STRICT_KEYWORDS)}). Refused before any call rather than stripped: removing a "
            f"constraint changes what the answer may contain.")
    out: dict[str, Any] = {}
    for key, value in node.items():
        if key == "properties" and isinstance(value, dict):
            out[key] = {name: _strict_node(sub, f"{path}.{name}", nullable)
                        for name, sub in value.items()}
        elif key == "$defs" and isinstance(value, dict):
            out[key] = {name: _strict_node(sub, f"{path}.$defs.{name}", nullable)
                        for name, sub in value.items()}
        elif key == "items" and isinstance(value, dict):
            out[key] = _strict_node(value, f"{path}[]", nullable)
        elif key == "anyOf" and isinstance(value, list):
            out[key] = [_strict_node(sub, f"{path}.anyOf[{i}]", nullable)
                        for i, sub in enumerate(value)]
        else:
            out[key] = copy.deepcopy(value)
    if _is_object_schema(out):
        if "additionalProperties" not in out:
            out["additionalProperties"] = False
        elif out["additionalProperties"] is not False:
            raise ClientError(
                f"{path}: strict structured output needs `additionalProperties: false` on every object, "
                f"and this one has {out['additionalProperties']!r}. Make the object closed (and list what "
                f"it may carry) rather than loosening this check.")
        properties = out.get("properties")
        if isinstance(properties, dict) and properties:
            required = list(out.get("required") or [])
            for name in properties:
                if name not in required:
                    properties[name] = _nullable(properties[name])
                    required.append(name)
                    nullable.append(f"{path}.{name}")
            out["required"] = required
    return out


def strict_output_schema(tool: dict[str, Any] | None) -> tuple[dict[str, Any], tuple[str, ...]]:
    """The schema a tool's answer is held to on the structured-output channel, and the fields made nullable.

    ``tool=None`` is the default ``submit_verdict``. The tool's ``parameters`` are deep-copied, never mutated
    (``VERDICT_TOOL``'s schema is one object shared by every route). Strict mode needs every object closed
    (``additionalProperties: false``; one that allows more is refused, never silently closed) and every
    property required, so a property the tool leaves optional is sent required with ``null`` added to its
    type — OpenAI's documented way to express an optional field — and its path is returned.
    :func:`structured_reply_as_tool_call` removes such a ``null`` from the reply again, so the answer
    downstream reads is shaped as the tool always shaped it. On the final grid's schemas that is one field
    in the critic's (``result.prior_verdict_correct``) and one in the summary graph's (each summary's
    ``aliases``). A keyword strict mode does not take is refused (:data:`_STRICT_KEYWORDS`).
    """
    params = (VERDICT_TOOL if tool is None else tool)["function"]["parameters"]
    nullable: list[str] = []
    return _strict_node(params, "$", nullable), tuple(nullable)


def _schema_digest(schema: dict[str, Any]) -> str:
    """The sent schema's 12-hex fingerprint: the digest `src.client.tool_schema_sha` takes of a tool's
    ``parameters``, applied to what actually leaves (the strict copy)."""
    return hashlib.sha256(
        json.dumps(schema, sort_keys=True, separators=(",", ":")).encode("utf-8")).hexdigest()[:12]


def prompt_cache_key(model: str, prompt_condition: str, prompt_sha256: str,
                     cache_prefix: str | None) -> str:
    """The routing / accounting key: one per (model, condition, prompt, document).

    Per document when the caller hands the document over (``cache_prefix``), so a document's statements —
    sent one after another by one worker — share a key and stay well under the ~15 requests per minute per
    key the docs advise. Never a response-cache component: it changes cost, never the answer.
    """
    material = "\x00".join((model, prompt_condition, prompt_sha256, cache_prefix or ""))
    return hashlib.sha256(material.encode("utf-8")).hexdigest()[:32]


def _flatten(parts: list[str | media.Picture]) -> tuple[Any, ...]:
    """Parts as what the model reads: adjacent text joined, a picture as its sha256."""
    out: list[Any] = []
    for part in parts:
        if isinstance(part, str):
            if out and isinstance(out[-1], str):
                out[-1] += part
            else:
                out.append(part)
        else:
            out.append(("picture", part.sha256))
    return tuple(out)


def _input_part(part: str | media.Picture, *, breakpoint: bool = False) -> dict[str, Any]:
    if isinstance(part, str):
        block: dict[str, Any] = {"type": "input_text", "text": part}
        if breakpoint and explicit_cache_marks():
            block["prompt_cache_breakpoint"] = dict(DOCUMENT_CACHE_BREAKPOINT)
        return block
    return {"type": "input_image", "image_url": f"data:{part.media_type};base64,{part.b64}",
            "detail": _IMAGE_DETAIL}


def _user_parts(text: str, planned: tuple[str | media.Picture, ...] | None,
                cache_prefix: str | None) -> list[dict[str, Any]]:
    """One user turn's ``content`` parts: text and pictures in place, and — when the turn opens with
    ``cache_prefix`` — the document split off with a breakpoint on its last text part.

    The split never changes what is sent: it is used only when the split parts read exactly as the
    unsplit ones (same text, same pictures, same order — :func:`_flatten`); otherwise the turn goes
    unsplit and unmarked. The cut is ``media.document_cut``'s, which moves back past a whitespace-only
    tail after a picture for exactly that reason.
    """
    whole: list[str | media.Picture] = list(planned) if planned is not None else [text]
    cut = media.document_cut(text, cache_prefix)
    if cut:
        if planned is None:
            head, tail = [text[:cut]], [text[cut:]]
        else:
            head, tail = media.split_text(text[:cut]), media.split_text(text[cut:])
        texts = [i for i, p in enumerate(head) if isinstance(p, str)]
        tail_text = "".join(p for p in tail if isinstance(p, str))
        if (texts and tail and tail_text.strip()
                and _flatten(head + tail) == _flatten(whole)):
            mark = texts[-1]
            return ([_input_part(p, breakpoint=(i == mark)) for i, p in enumerate(head)]
                    + [_input_part(p) for p in tail])
    return [_input_part(p) for p in whole]


# ── the response, normalized ─────────────────────────────────────────────────────────────
def normalize_response(raw: dict[str, Any], *, requested_model: str,
                       provider_display: str = "OpenAI") -> dict[str, Any]:
    """A Responses body in the chat-completions shape ``src.parse`` reads.

    ``finish_reason``, in this order:

    * ``content_filter`` — a ``refusal`` content part, a content-filter stop, or (defensive) a
      body served by a model other than the one requested: ``src.parse`` records a refusal;
    * ``length`` — ``status: incomplete`` with reason ``max_output_tokens``, whether or not a
      function call came back: a call cut mid-arguments is truncation, and chat completions reports
      ``length`` there too (``src.parse`` keeps a complete call's verdict, with a warning);
    * the reason itself for any other ``incomplete`` (``max_messages``, ``steered``);
    * ``tool_calls`` when a function call is present; else ``stop``.

    The reasoning itself is never returned by this API; ``reasoning`` carries a summary only if one
    was requested (this client requests none), so it is ``None``. Its token count is in
    ``usage.completion_tokens_details.reasoning_tokens``.
    """
    texts: list[str] = []
    refusals: list[str] = []
    calls: list[dict[str, Any]] = []
    summaries: list[str] = []
    for item in raw.get("output") or []:
        if not isinstance(item, dict):
            continue
        kind = item.get("type")
        if kind == "message":
            for part in item.get("content") or []:
                if not isinstance(part, dict):
                    continue
                if part.get("type") == "output_text" and isinstance(part.get("text"), str):
                    texts.append(part["text"])
                elif part.get("type") == "refusal":
                    refusals.append(part.get("refusal") if isinstance(part.get("refusal"), str)
                                    else "")
        elif kind == "function_call":
            calls.append({"id": item.get("call_id") or item.get("id"), "type": "function",
                          "function": {"name": item.get("name"),
                                       "arguments": item.get("arguments")}})
        elif kind == "reasoning":
            for part in item.get("summary") or []:
                if isinstance(part, dict) and isinstance(part.get("text"), str):
                    summaries.append(part["text"])

    status = raw.get("status")
    details = raw.get("incomplete_details") if isinstance(raw.get("incomplete_details"),
                                                          dict) else {}
    reason = details.get("reason")
    served = raw.get("model")
    other_model = (isinstance(served, str) and bool(served)
                   and not served.startswith(requested_model))
    refusal: str | None = None
    if refusals:
        refusal = "".join(refusals) or "refused (no text given)"
    if other_model:
        refusal = (f"served by {served!r}, not the requested {requested_model!r} — another model's "
                   f"answer is never recorded as this one's")
    if refusal is not None or (status == "incomplete" and reason == "content_filter"):
        finish = "content_filter"
    elif status == "incomplete" and reason == "max_output_tokens":
        finish = "length"
    elif status == "incomplete" and isinstance(reason, str) and reason:
        finish = reason
    elif calls:
        finish = "tool_calls"
    else:
        finish = "stop"

    message: dict[str, Any] = {"role": "assistant", "content": "".join(texts) if texts else None}
    if calls:
        message["tool_calls"] = calls
    message["refusal"] = refusal
    message["reasoning"] = "\n\n".join(summaries) if summaries else None
    body: dict[str, Any] = {
        "id": raw.get("id"), "model": served, "provider": provider_display, "status": status,
        "incomplete_details": raw.get("incomplete_details"),
        "choices": [{"index": 0, "finish_reason": finish, "message": message}],
    }
    usage = raw.get("usage")
    if isinstance(usage, dict):
        in_details = usage.get("input_tokens_details") if isinstance(
            usage.get("input_tokens_details"), dict) else {}
        out_details = usage.get("output_tokens_details") if isinstance(
            usage.get("output_tokens_details"), dict) else {}
        body["usage"] = {
            "prompt_tokens": usage.get("input_tokens"),
            "completion_tokens": usage.get("output_tokens"),
            "total_tokens": usage.get("total_tokens"),
            "completion_tokens_details": {"reasoning_tokens": out_details.get("reasoning_tokens")},
            "prompt_tokens_details": {"cached_tokens": in_details.get("cached_tokens"),
                                      "cache_write_tokens": in_details.get("cache_write_tokens")},
        }
    if other_model:
        body["served_by_other_model"] = served
    return body


def _drop_null_optionals(value: Any, schema: Any) -> Any:
    """``value`` with every ``null`` that only stands for "left out" removed: a property the original
    schema did not require and whose own schema does not accept ``null`` (strict mode made it nullable,
    :func:`strict_output_schema`). Walks ``properties`` and ``items``; anything else is returned as is."""
    if isinstance(value, dict) and isinstance(schema, dict):
        properties = schema.get("properties")
        if not isinstance(properties, dict):
            return value
        required = set(schema.get("required") or [])
        out: dict[str, Any] = {}
        for name, item in value.items():
            sub = properties.get(name)
            if item is None and sub is not None and name not in required and not _allows_null(sub):
                continue
            out[name] = _drop_null_optionals(item, sub) if isinstance(sub, dict) else item
        return out
    if isinstance(value, list) and isinstance(schema, dict) and isinstance(schema.get("items"), dict):
        return [_drop_null_optionals(item, schema["items"]) for item in value]
    return value


def structured_reply_as_tool_call(body: dict[str, Any], tool: dict[str, Any] | None) -> dict[str, Any]:
    """A normalized body from the structured-output channel, with its JSON reply also given as a call.

    When the reply is not a refusal and its text parses as one JSON object, a function call named after
    the tool is added to ``message.tool_calls`` (``"synthetic": "structured_output"``), its arguments the
    object with strict mode's stand-in ``null`` s removed (:func:`_drop_null_optionals`), and a ``stop``
    finish becomes ``tool_calls``. The text is kept. Otherwise the body is returned unchanged, so
    `src.parse` records the truncation (an unfinished JSON at ``max_output_tokens`` does not parse), the
    schema failure or the refusal exactly as it does for a forced call. A truncated reply whose JSON did
    finish keeps its ``length`` finish, as a forced call cut after its arguments does.
    """
    choices = body.get("choices") or []
    if not choices or not isinstance(choices[0], dict):
        return body
    message = choices[0].get("message") or {}
    if message.get("refusal") or choices[0].get("finish_reason") == "content_filter":
        return body
    if message.get("tool_calls"):          # no tool is sent on this channel; a real call stays as received
        return body
    text = message.get("content")
    if not isinstance(text, str) or not text.strip():
        return body
    try:
        payload = json.loads(text)
    except json.JSONDecodeError:
        return body
    if not isinstance(payload, dict):
        return body
    function = (VERDICT_TOOL if tool is None else tool)["function"]
    payload = _drop_null_optionals(payload, function["parameters"])
    out = dict(body)
    choice = dict(choices[0])
    out_message = dict(message)
    out_message["tool_calls"] = [{
        "id": SYNTHETIC_CALL_ID, "type": "function",
        "function": {"name": function["name"], "arguments": json.dumps(payload, ensure_ascii=False)},
        "synthetic": SYNTHETIC_CALL_ID,
    }]
    choice["message"] = out_message
    if choice.get("finish_reason") == "stop":
        choice["finish_reason"] = "tool_calls"
    out["choices"] = [choice, *choices[1:]]
    return out


# ── error bodies and rate-limit headers ──────────────────────────────────────────────────
def _error_of(response: Any) -> tuple[str, str, str]:
    """``(code, type, message)`` of an error response, as far as it can be read."""
    try:
        payload = response.json()
    except ValueError:
        return "", "", str(getattr(response, "text", ""))[:600]
    error = payload.get("error") if isinstance(payload, dict) else None
    if isinstance(error, dict):
        return (str(error.get("code") or ""), str(error.get("type") or ""),
                str(error.get("message") or ""))
    return "", "", str(getattr(response, "text", ""))[:600]


def _header(response: Any, name: str) -> str | None:
    headers = getattr(response, "headers", None) or {}
    try:
        value = headers.get(name)
    except AttributeError:
        return None
    if value is None and isinstance(headers, dict):
        lowered = name.lower()
        value = next((v for k, v in headers.items() if str(k).lower() == lowered), None)
    return None if value is None else str(value)


_DURATION_PART: Final[re.Pattern[str]] = re.compile(r"(\d+(?:\.\d+)?)(ms|h|m|s)")
_DURATION_UNIT_S: Final[dict[str, float]] = {"ms": 0.001, "s": 1.0, "m": 60.0, "h": 3600.0}


def _parse_duration_s(value: str | None) -> float | None:
    """``"1s"``, ``"6m0s"``, ``"20ms"``, ``"1h2m3.5s"`` or a bare number of seconds -> seconds."""
    if value is None:
        return None
    text = value.strip().lower()
    if not text:
        return None
    try:
        return max(0.0, float(text))
    except ValueError:
        pass
    total, pos = 0.0, 0
    for match in _DURATION_PART.finditer(text):
        if match.start() != pos:
            return None
        total += float(match.group(1)) * _DURATION_UNIT_S[match.group(2)]
        pos = match.end()
    return total if pos == len(text) and pos > 0 else None


def _retry_after_s(response: Any) -> float | None:
    """The wait a response names: ``retry-after-ms``, then ``retry-after`` (seconds or a date)."""
    ms = _header(response, "retry-after-ms")
    if ms is not None:
        try:
            return max(0.0, float(ms) / 1000.0)
        except ValueError:
            pass
    after = _header(response, "retry-after")
    if after is None:
        return None
    try:
        return max(0.0, float(after))
    except ValueError:
        try:
            when = email.utils.parsedate_to_datetime(after)
        except (TypeError, ValueError):
            return None
        return max(0.0, when.timestamp() - time.time())


def _rate_limit_wait_s(response: Any) -> float:
    """How long the gate stays closed after a 429: the provider's own number when it gives one."""
    wait = _retry_after_s(response)
    if wait is None:
        exhausted, available = [], []
        for kind in ("requests", "tokens"):
            reset = _parse_duration_s(_header(response, f"x-ratelimit-reset-{kind}"))
            if reset is None:
                continue
            available.append(reset)
            if (_header(response, f"x-ratelimit-remaining-{kind}") or "").strip() == "0":
                exhausted.append(reset)
        candidates = exhausted or available
        wait = max(candidates) if candidates else _RATE_LIMIT_DEFAULT_WAIT_S
    return min(max(wait, _RATE_LIMIT_MIN_WAIT_S), _RATE_LIMIT_MAX_WAIT_S)


def _is_billing_429(code: str, message: str) -> bool:
    if code in _RATE_LIMIT_429_CODES:
        return False
    if code in _BILLING_429_CODES:
        return True
    lowered = message.lower()
    return any(marker in lowered for marker in _BILLING_429_MARKERS)


def _is_policy_block(code: str, message: str) -> bool:
    if code in _POLICY_BLOCK_CODES:
        return True
    lowered = message.lower()
    return any(marker in lowered for marker in _POLICY_BLOCK_MARKERS)


# ── the client ───────────────────────────────────────────────────────────────────────────
class OpenAIClient(OpenRouterClient):
    """Cached, cost-capped client for the verdict task over OpenAI's Responses API.

    Interface-compatible with the other clients: `src.run` builds whichever the spec's
    ``provider_api`` names and calls it the same way. Each worker of a ``--workers N`` run holds its
    own client; they share the process's ``RateGate`` for ``openai`` and the run's ``SpendGuard``.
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
        spend_guard: SpendGuard | None = None,
        rate_gate: RateGate | None = None,
    ) -> None:
        if spec.provider_api != "openai":
            raise ClientError(
                f"OpenAIClient was given {spec.key!r}, whose provider_api is {spec.provider_api!r}. "
                f"Route dispatch belongs to the caller; this client only speaks OpenAI's Responses API.")
        if spec.temperature is not None or spec.top_p is not None:
            raise ClientError(
                f"{spec.key}: temperature/top_p must be None on the OpenAI route — None means 'send "
                f"no sampling parameter at all'. Got temperature={spec.temperature!r}, "
                f"top_p={spec.top_p!r}.")
        if spec.answer_channel not in ("forced_tool", "structured_output"):
            raise ClientError(f"{spec.key}: answer_channel {spec.answer_channel!r} — the OpenAI route "
                              f"implements the forced function call and structured output only")
        if daily_budget is not None:
            # No daily request cap here: limits are per minute (requests and tokens), and the
            # dollar cap (`spend_guard`) is what stops a paid run.
            logger.info("ignoring daily_budget=%s — the OpenAI API has no daily request cap; limits "
                        "are per minute and the run's dollar cap is the guard", daily_budget)
        super().__init__(cache_dir=cache_dir, spec=spec, api_key=api_key, timeout=timeout,
                         min_interval_s=min_interval_s, max_attempts=max_attempts,
                         daily_budget=None, env_file=env_file)
        #: When True the disk cache is neither read nor written (``src.probe_stability``, which
        #: measures generation variance and must not touch the prediction cache).
        self.disable_cache = disable_cache
        self.spend_guard = spend_guard if spend_guard is not None else SpendGuard(None)
        self.rate_gate = (rate_gate if rate_gate is not None
                          else api_limits.rate_gate(spec.provider_api))
        self.usage = UsageLedger()
        self._account_headers: dict[str, str] | None = None
        #: How this model's answer shape is guaranteed (``ModelSpec.answer_channel``) — True:
        #: the schema in ``text.format``, no tool sent (GPT-6 Luna); False: the forced function call.
        self.structured_output: bool = spec.answer_channel == "structured_output"

    # -- cache key (the structured-output channel keys on its own `tool_choice`) --------------------
    def _tool_key_parts(
        self, tool: dict[str, Any] | None, tool_choice: str
    ) -> dict[str, Any]:
        """This route's tool-related :meth:`cache_key` inputs, when a schema is sent.

        Forced channel: the base class's, so every key is byte-identical to before. Structured output: the
        tool's name and :data:`STRUCTURED_OUTPUT_TOOL_CHOICE` in place of ``tool_choice``, so a key says
        which channel wrote it — the Anthropic route's rule. The schema's shape stays out of the key on both
        (``KEYS_ON_TOOL_SCHEMA`` is False, inherited): persisted and checked on read.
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
        """The parts :meth:`call` keys on and :meth:`evict` re-derives — one method, so the two cannot
        disagree. A prose call (``send_tools=False``) sends no schema, so it keys exactly as the base
        class does, on either channel."""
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

        Overridden for the structured-output channel, as on the Anthropic route: the inherited version
        keys on ``tool_choice`` as given ("forced"), while :meth:`call` keys this channel on
        :data:`STRUCTURED_OUTPUT_TOOL_CHOICE`, so every truncation retry would delete nothing and re-read
        the truncation (a bad cached response never re-fetched). The forced channel is the base class's, unchanged.
        """
        if not self.structured_output:
            return super().evict(
                item_id=item_id, prompt_condition=prompt_condition, sub_condition=sub_condition,
                prompt_sha256=prompt_sha256, system_prefix=system_prefix, tool_choice=tool_choice,
                send_tools=send_tools, tool_name=tool_name, tool=tool)
        parts = self._key_parts(tool, tool_choice, send_tools)
        if tool is None and tool_name != _DEFAULT_TOOL_NAME:
            parts["tool_name"] = tool_name        # a caller naming the tool instead of passing it
        return super().evict(
            item_id=item_id, prompt_condition=prompt_condition, sub_condition=sub_condition,
            prompt_sha256=prompt_sha256, system_prefix=system_prefix,
            tool_choice=parts["tool_choice"], send_tools=send_tools, tool_name=parts["tool_name"])

    def _refuse_misconfigured(self, *, tool_choice: str, send_tools: bool) -> None:
        """Refuse a request this channel cannot send as asked — before the cache is read, so a
        misconfigured arm is never served an answer written for a different request."""
        if self.structured_output and send_tools and tool_choice != "forced":
            raise ClientError(
                f"tool_choice={tool_choice!r} has no meaning on the structured-output channel: no tool is "
                f"offered, and the reply's SHAPE is fixed by the schema. An arm asking for anything else "
                f"is misconfigured.")

    # -- key and headers ----------------------------------------------------------------------
    @property
    def api_key(self) -> str:
        if self._api_key is None:
            self._api_key = load_openai_api_key(env_file=self._env_file)
        return self._api_key

    def _headers(self) -> dict[str, str]:
        """Built per request and never stored: the cache must not contain the key."""
        if self._account_headers is None:
            extra: dict[str, str] = {}
            org = _env_or_dotenv(OPENAI_ORG_ENV_VAR, self._env_file)
            project = _env_or_dotenv(OPENAI_PROJECT_ENV_VAR, self._env_file)
            if org:
                extra["OpenAI-Organization"] = org
            if project:
                extra["OpenAI-Project"] = project
            self._account_headers = extra
        return {"Authorization": f"Bearer {self.api_key}", "Content-Type": "application/json",
                **self._account_headers}

    # -- accounting (not `usage_report` / `merge_usage_from`: those are the CLI's `cli_usage`) --
    def api_usage_report(self) -> dict[str, Any]:
        """The manifest's ``api_usage``: fresh vs total tokens and dollars, cap and gate state."""
        return self.usage.report(self.spec, self.spend_guard, self.rate_gate)

    def merge_api_usage_from(self, others: list[Any]) -> None:
        """Fold the worker clients' ledgers into this one (``src.run._merge_worker_stats``)."""
        self.usage.merge([o.usage for o in others
                          if o is not self and isinstance(getattr(o, "usage", None), UsageLedger)])

    # -- request ----------------------------------------------------------------------------
    def build_request(  # type: ignore[override] — the Responses body, not OpenRouter's
        self,
        *,
        messages: list[dict[str, Any]],
        max_tokens: int,
        reasoning: dict[str, Any] | None,
        tool: dict[str, Any] | None = None,
        tool_choice: str = "forced",
        send_tools: bool = True,
        cache_prefix: str | None = None,
        prompt_condition: str = "",
        prompt_sha256: str = "",
        media_plan: media.MediaPlan | None = None,
    ) -> dict[str, Any]:
        """The ``POST /v1/responses`` body for one request (``system_prefix`` already applied).

        ``reasoning=None`` omits the field (the model's default effort applies — a probe's baseline,
        never a registry arm). ``media_plan`` is the plan ``call`` keyed the request on; without one,
        a message carrying a picture link is planned here, so a link is never sent as bare text.
        """
        if max_tokens < _MIN_OUTPUT_TOKENS:
            raise ClientError(f"max_output_tokens must be at least {_MIN_OUTPUT_TOKENS}, "
                              f"got {max_tokens}")
        if reasoning is not None:
            if not isinstance(reasoning, dict) or set(reasoning) != {"effort"}:
                raise ClientError(
                    f"reasoning {reasoning!r}: the OpenAI route sends exactly {{'effort': ...}} — any "
                    f"other key is an OpenRouter field (e.g. 'enabled', 'exclude') or a routing bug")
            if reasoning["effort"] not in _EFFORTS:
                raise ClientError(f"reasoning effort {reasoning['effort']!r} is not one of "
                                  f"{sorted(_EFFORTS)}")
        plan = media_plan
        if plan is None:
            plan = media.plan(messages, max_images=self.spec.max_images_per_request,
                              max_pixels=self.spec.max_image_pixels)
            if plan is not None:
                media.require_support(self.spec)
        if plan is not None and len(plan.parts) != len(messages):
            raise media.MediaError("the messages changed shape between planning and sending")

        instructions: str | None = None
        turns: list[dict[str, Any]] = []
        prefix_used = False
        for index, message in enumerate(messages):
            role, content = message.get("role"), message.get("content")
            if not isinstance(content, str):
                raise ClientError(f"message {index} ({role}) content is "
                                  f"{type(content).__name__}, not text")
            if role == "system":
                if instructions is not None or turns:
                    raise ClientError("the OpenAI route takes ONE system message, before the user "
                                      "turn — it becomes `instructions`")
                instructions = content
                continue
            if role != "user":
                raise ClientError(f"message {index} has role {role!r}; this pipeline sends a system "
                                  f"message and user turns only")
            planned = plan.parts[index] if plan is not None else None
            use_prefix = cache_prefix if not prefix_used else None
            parts = _user_parts(content, planned, use_prefix)
            prefix_used = prefix_used or any("prompt_cache_breakpoint" in p for p in parts)
            turns.append({"role": "user", "content": parts})
        if not turns:
            raise ClientError("messages carry no user turn to send")

        body: dict[str, Any] = {"model": self.model}
        if instructions is not None:
            body["instructions"] = instructions
        body["input"] = turns
        self._refuse_misconfigured(tool_choice=tool_choice, send_tools=send_tools)
        if send_tools and self.structured_output:
            # The schema in `text.format`, strict; no tool. `tool=None` is the default verdict schema.
            active = VERDICT_TOOL if tool is None else tool
            function = active["function"]
            schema, _nullable_paths = strict_output_schema(active)
            fmt: dict[str, Any] = {"type": "json_schema", "name": function["name"]}
            if function.get("description"):
                fmt["description"] = function["description"]
            fmt["schema"] = schema
            fmt["strict"] = True
            body["text"] = {"format": fmt}
        elif send_tools:
            # `tool=None` is the default `submit_verdict`, the same schema object every route sends.
            active = VERDICT_TOOL if tool is None else tool
            body["tools"] = [responses_tool(active)]
            body["tool_choice"] = ({"type": "function", "name": active["function"]["name"]}
                                   if tool_choice == "forced" else "auto")
            body["parallel_tool_calls"] = False
        if reasoning is not None:
            body["reasoning"] = {"effort": reasoning["effort"]}
        body["max_output_tokens"] = max_tokens
        body["store"] = False
        body["prompt_cache_key"] = prompt_cache_key(self.model, prompt_condition, prompt_sha256,
                                                    cache_prefix)
        if explicit_cache_marks():
            body["prompt_cache_options"] = dict(PROMPT_CACHE_OPTIONS)
        banned = _NEVER_SENT | (_NEVER_SENT_STRUCTURED if self.structured_output else _NEVER_SENT_FORCED)
        sent = banned & set(body)
        if sent:  # unreachable by construction; kept as the assertion the module docstring states
            raise ClientError(f"refusing to send {sorted(sent)} on the OpenAI route "
                              f"({self.spec.answer_channel} channel)")
        return body

    @staticmethod
    def _with_system_prefix(messages: list[dict[str, Any]], system_prefix: str
                            ) -> list[dict[str, Any]]:
        if not system_prefix:
            return messages
        out = [dict(m) for m in messages]
        for message in out:
            if message.get("role") == "system":
                message["content"] = system_prefix + message["content"]
                return out
        raise ClientError(f"system_prefix {system_prefix!r} was requested but the messages carry "
                          f"no system role to prepend it to")

    @staticmethod
    def _prompt_cache_record(body: dict[str, Any]) -> dict[str, Any]:
        """What was sent for the provider's prompt cache — recorded in the entry, never keyed.

        ``breakpoint_text_chars`` is how much of the user turn's text lies at or before the mark (the
        pictures before it are counted in the entry's ``media``, never here).
        """
        marked: int | None = None
        for turn in body.get("input") or []:
            chars = 0
            for part in turn.get("content") or []:
                if part.get("type") == "input_text":
                    chars += len(part.get("text", ""))
                if "prompt_cache_breakpoint" in part:
                    marked = chars
        return {"key": body.get("prompt_cache_key"), "options": body.get("prompt_cache_options"),
                "breakpoint": "document" if marked is not None else None,
                "breakpoint_text_chars": marked}

    # -- the call -----------------------------------------------------------------------------
    def call(  # noqa: PLR0912, PLR0915 — one branch per outcome, as in src.client
        self,
        *,
        item_id: str,
        messages: list[dict[str, Any]],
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
        """One request, from the cache when possible; the body returned is normalized.

        Order: key -> cache read (served unless stale) -> spend cap -> rate gate -> request (with
        retries) -> normalize -> cost -> spend -> ledger -> cache write. ``thinking`` /
        ``output_config`` / ``stream`` are the Anthropic route's and ``extra_body`` OpenRouter's;
        accepted so the clients share one signature, refused when set rather than dropped.
        """
        import requests

        if extra_body:
            raise ClientError(f"{item_id}: extra_body {sorted(extra_body)} has no meaning on the "
                              f"OpenAI route; refusing to drop it silently")
        if thinking is not None or output_config is not None or stream:
            raise ClientError(f"{item_id}: thinking / output_config / stream are Anthropic payloads; "
                              f"the OpenAI route takes `reasoning: {{'effort': ...}}`. A registry "
                              f"arm carrying them is misconfigured.")
        self._refuse_misconfigured(tool_choice=tool_choice, send_tools=send_tools)
        sent_reasoning = None if omit_reasoning else reasoning

        # A picture-carrying request is keyed on what is sent (`<id>#media:<12 hex>`).
        media_plan = media.plan(messages, max_images=self.spec.max_images_per_request,
                                max_pixels=self.spec.max_image_pixels)
        if media_plan is not None:
            media.require_support(self.spec)
            item_id = self._media_item_id(item_id, media_plan)

        # Through the shared accessor, so `evict` computes the same key.
        tool_key_parts = self._key_parts(tool, tool_choice, send_tools)
        tool_name = tool_key_parts["tool_name"]
        # The tool's shape, persisted and compared on read on both channels — the fingerprint the
        # summary graph's report asserts. On the structured channel the strict copy actually sent is
        # fingerprinted too (`sent_schema_sha`), so a change to the conversion re-calls as well.
        schema_sha = tool_schema_sha(tool)
        structured = self.structured_output and send_tools
        sent_schema_sha, nullable_paths = "", ()
        if structured:
            sent_schema, nullable_paths = strict_output_schema(tool)
            sent_schema_sha = _schema_digest(sent_schema)
        key = self.cache_key(item_id=item_id, prompt_condition=prompt_condition,
                             sub_condition=sub_condition, prompt_sha256=prompt_sha256,
                             system_prefix=system_prefix, send_tools=send_tools, **tool_key_parts)
        messages = self._with_system_prefix(messages, system_prefix)

        if not self.disable_cache:
            cached = self._read_cache(key)
            if cached is not None:
                stale = "; ".join(filter(None, (
                    self._decode_params_differ(cached, max_tokens, sent_reasoning),
                    self._tool_schema_differs(cached, schema_sha),
                    self._sent_schema_differs(cached, sent_schema_sha),
                )))
                if stale:
                    logger.warning("cache entry %s for %s was generated under a different request "
                                   "(%s); re-calling rather than serving it", key[:12], item_id, stale)
                else:
                    self.stats.cached += 1
                    self.stats.providers.add(self.spec.provider_display)
                    self.usage.record(CallCost.from_dict(cached.get("usage_cost")), fresh=False)
                    return CallResult(item_id, key, cached.get("response", {}), from_cache=True)

        request_body = self.build_request(
            messages=messages, max_tokens=max_tokens, reasoning=sent_reasoning, tool=tool,
            tool_choice=tool_choice, send_tools=send_tools, cache_prefix=cache_prefix,
            prompt_condition=prompt_condition, prompt_sha256=prompt_sha256, media_plan=media_plan)
        entry_base: dict[str, Any] = {
            "cache_key": key, "item_id": item_id, "model": self.model,
            "provider_requested": self.provider, "prompt_condition": prompt_condition,
            "sub_condition": sub_condition, "prompt_sha256": prompt_sha256,
            # No seed exists on this API and no sampling parameter is sent: recorded as
            # null so the artefact says "not sent", not merely "not recorded".
            "seed": None, "temperature": None, "top_p": None,
            "max_tokens": max_tokens, "reasoning": request_body.get("reasoning"),
            "system_prefix": system_prefix,
            # As keyed, so the key can be recomputed from the entry.
            "tool_choice": (tool_key_parts["tool_choice"] if structured
                            else (tool_choice if send_tools else None)),
            "send_tools": send_tools,
            "tool_name": tool_name if send_tools else None,
            "tool_schema_sha": schema_sha if send_tools else None,
            "answer_channel": self.spec.answer_channel,
            # The strict schema actually sent, and the optional fields it made nullable.
            **({"sent_schema_sha": sent_schema_sha, "schema_nullable": list(nullable_paths)}
               if structured else {}),
            # What the pictures were (never their bytes).
            **({"media": {"images": media_plan.n_images, "image_bytes": media_plan.image_bytes,
                          "digest": media_plan.digest}} if media_plan is not None else {}),
            "prompt_cache": self._prompt_cache_record(request_body),
        }
        headers = self._headers()
        request_timeout = self.timeout_for(max_tokens)
        limited = self.item_time_limit_s is not None

        last_error = ""
        attempt = 0
        rate_limit_attempts = 0
        while attempt < self.max_attempts:
            attempt += 1
            # The cap is checked before every request that could bill, retries included.
            self.spend_guard.check(item_id)
            self.rate_gate.wait()
            self._pace()
            started = time.monotonic()
            self._last_call_at = started
            try:
                # With a per-statement limit, the body is read against a wall clock; a
                # silent server is cut by the read timeout, which `timeout_for` caps at the limit.
                response = requests.post(RESPONSES_ENDPOINT, headers=headers, json=request_body,
                                         timeout=request_timeout,
                                         **({"stream": True} if limited else {}))
                if limited:
                    _read_body_by(response, started + self.item_time_limit_s)
            except requests.Timeout as exc:
                # A request cut here may still be billed by the provider; the cap cannot see it.
                self.stats.timeouts += 1
                last_error = f"timed out after {request_timeout:.0f}s: {exc}"
                self._skip_timed_out_item(item_id, request_timeout)   # per-statement time limit
                if attempt >= _MAX_TIMEOUT_ATTEMPTS:
                    raise ClientError(f"{item_id} timed out {attempt}x at {request_timeout:.0f}s "
                                      f"(max_tokens={max_tokens}). Not retrying further. Record it "
                                      f"as a parse_failure.") from exc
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
            request_id = _header(response, "x-request-id")

            if status == 401:
                raise FatalAPIError(f"401 from the OpenAI API. The key ({redact(self._api_key)}) is "
                                    f"invalid or revoked. Not retried. Check {OPENAI_ENV_VAR}.")
            if status in (402, 403, 404):
                code, _type, message = _error_of(response)
                raise FatalAPIError(
                    f"{status} from the OpenAI API for model {self.model!r} ({code or 'no code'}): "
                    f"{message[:300]} — "
                    + {402: "payment required", 403: "no permission, or an unsupported region",
                       404: "the model id is wrong or this key's project cannot use it"}[status]
                    + ". Not retried.")
            if status == 429:
                code, _type, message = _error_of(response)
                if _is_billing_429(code, message):
                    raise FatalAPIError(
                        f"429 {code or 'billing'} from the OpenAI API: {message[:300]} — a billing, "
                        f"spend or quota limit, which retrying cannot lift. Not retried; the run "
                        f"stops and resumes from the cache once the account is fixed.")
                self.stats.http_429 += 1
                self.stats.retries += 1
                attempt -= 1
                rate_limit_attempts += 1
                wait = _rate_limit_wait_s(response)
                last_error = f"429 {code or 'rate limited'} (wait {wait:.1f}s): {message[:200]}"
                if rate_limit_attempts >= _RATE_LIMIT_MAX_ATTEMPTS:
                    raise ClientError(
                        f"{item_id}: rate-limited {rate_limit_attempts} times in a row. OpenAI's limits "
                        f"are per minute (requests and tokens) — NOT a daily cap; resuming re-reads the "
                        f"cache. Fewer --workers or a higher usage tier. Last: {last_error}")
                # Every worker waits at the shared gate, not only this one.
                self.rate_gate.close_for(wait, reason=f"429 {code or 'rate limit'}")
                continue
            if status >= 500 or status in (408, 409):
                if status >= 500:
                    self.stats.http_5xx += 1
                self.stats.retries += 1
                last_error = f"{status} from the OpenAI API: {str(getattr(response, 'text', ''))[:300]}"
                named = _retry_after_s(response)
                if named is not None:   # e.g. 503 server_is_overloaded "Follow Retry-After"
                    self.rate_gate.close_for(min(max(named, _RATE_LIMIT_MIN_WAIT_S),
                                                 _RATE_LIMIT_MAX_WAIT_S), reason=f"{status}")
                else:
                    self._sleep_backoff(attempt, reason=str(status))
                continue
            if not (200 <= status < 300):
                code, _type, message = _error_of(response)
                if status == 400 and _is_policy_block(code, message):
                    return self._record_refusal(
                        key, entry_base, status=status, attempt=attempt, elapsed=elapsed,
                        timeout_s=request_timeout, request_id=request_id,
                        why=f"{code or 'usage policy'}: {message[:300]}",
                        raw=_safe_json(response))
                # A malformed request is malformed on every retry. Status and body only.
                raise ClientError(f"{item_id}: {status} from the OpenAI API "
                                  f"({code or 'no code'}): {message[:400]}")

            try:
                raw = response.json()
            except ValueError as exc:
                last_error = f"response was not JSON: {exc}"
                self.stats.retries += 1
                self._sleep_backoff(attempt, reason="bad-json")
                continue
            if not isinstance(raw, dict):
                last_error = f"response JSON is {type(raw).__name__}, not an object"
                self.stats.retries += 1
                self._sleep_backoff(attempt, reason="bad-json")
                continue

            raw_status = raw.get("status")
            error = raw.get("error") if isinstance(raw.get("error"), dict) else None
            if raw_status not in ("completed", "incomplete") or error:
                code = str((error or {}).get("code") or "")
                message = str((error or {}).get("message") or "")
                if error and _is_policy_block(code, message):
                    return self._record_refusal(
                        key, entry_base, status=status, attempt=attempt, elapsed=elapsed,
                        timeout_s=request_timeout, request_id=request_id,
                        why=f"{code or 'usage policy'}: {message[:300]}", raw=raw)
                self._bill(raw.get("usage"))      # a failed response that consumed tokens bills
                if code in _INPUT_ERROR_CODES:
                    raise ClientError(f"{item_id}: the request failed on its input ({code}): "
                                      f"{message[:300]}. Not retried — the same input fails again.")
                # Provider-side (server_error, a rate limit inside a 200, an unexpected status):
                # treated as the 5xx it is — back off, retry, never cache.
                self.stats.upstream_errors += 1
                self.stats.retries += 1
                last_error = f"response status {raw_status!r} ({code or 'no code'}): {message[:300]}"
                logger.warning("failed response on %s (attempt %d/%d): %s", item_id, attempt,
                               self.max_attempts, last_error)
                self._sleep_backoff(attempt, reason="failed-response")
                continue

            body = normalize_response(raw, requested_model=self.model,
                                      provider_display=self.spec.provider_display)
            if structured:
                # The JSON reply, also as a function call named after the tool.
                body = structured_reply_as_tool_call(body, tool)
            if body.get("served_by_other_model"):
                logger.warning("%s: served by %r, not %r — recorded as a REFUSAL", item_id,
                               body["served_by_other_model"], self.model)
            cost = self._bill(raw.get("usage"), record_zero=True)
            self.stats.calls += 1
            self.stats.providers.add(self.spec.provider_display)
            self._store(key, {
                **entry_base, "http_status": status, "attempts": attempt,
                "elapsed_s": round(elapsed, 3), "timeout_s": round(request_timeout, 1),
                "request_id": request_id, "usage_cost": cost.to_dict(), "cost_usd": cost.usd,
                "response": body, "raw_response": raw,
            })
            return CallResult(item_id, key, body, from_cache=False, attempts=attempt,
                              http_status=status, elapsed_s=elapsed)

        raise ClientError(f"giving up on {item_id} after {self.max_attempts} attempts. "
                          f"Last error: {last_error}")

    # -- helpers ------------------------------------------------------------------------------
    @staticmethod
    def _sent_schema_differs(cached: dict[str, Any], sent_schema_sha: str) -> str:
        """How a cached entry's sent strict schema differs from this request's, or ``""``.

        Only an entry that recorded one is compared (the structured channel writes it; its key differs from
        every forced-call key, so no entry without it can be read here). A change to
        :func:`strict_output_schema` therefore re-calls rather than re-serving answers to another schema."""
        if "sent_schema_sha" not in cached:
            return ""
        was = cached.get("sent_schema_sha") or ""
        if was != sent_schema_sha:
            return f"sent_schema_sha {was or 'none'} != {sent_schema_sha or 'none'}"
        return ""

    def _bill(self, usage: Any, *, record_zero: bool = False) -> CallCost:
        """Price one response's ``usage``, add it to the run's cap and to this client's ledger.

        ``record_zero`` records a call that billed nothing (so the ledger's call count still says
        an answer was received); a failed response with no usage is not a billed call at all.
        """
        cost = openai_call_cost(self.spec, usage if isinstance(usage, dict) else None)
        if cost.usd > 0 or record_zero or (isinstance(usage, dict) and usage):
            self.spend_guard.add(cost.usd)
            self.usage.record(cost, fresh=True)
        return cost

    def _store(self, key: str, entry: dict[str, Any]) -> None:
        if not self.disable_cache:
            self._write_cache(key, entry)

    def _record_refusal(self, key: str, entry_base: dict[str, Any], *, status: int, attempt: int,
                        elapsed: float, timeout_s: float, request_id: str | None, why: str,
                        raw: Any) -> CallResult:
        """A usage-policy block, recorded as a refusal: cached (a resume never asks again), never
        retried, never a label — the body ``src.parse`` turns into ``failure_kind: refusal``."""
        logger.warning("%s: refused by the provider's usage policy — recorded as a REFUSAL, not "
                       "retried (%s)", entry_base["item_id"], why[:200])
        body = {
            "id": raw.get("id") if isinstance(raw, dict) else None, "model": self.model,
            "provider": self.spec.provider_display,
            "status": raw.get("status") if isinstance(raw, dict) else None,
            "incomplete_details": None,
            "choices": [{"index": 0, "finish_reason": "content_filter",
                         "message": {"role": "assistant", "content": None, "refusal": why,
                                     "reasoning": None}}],
            "refusal_detail": why,
        }
        # Billed at whatever usage the block reports (a 400 reports none), and counted as a call.
        cost = self._bill(raw.get("usage") if isinstance(raw, dict) else None, record_zero=True)
        self.stats.calls += 1
        self.stats.providers.add(self.spec.provider_display)
        self._store(key, {
            **entry_base, "http_status": status, "attempts": attempt, "elapsed_s": round(elapsed, 3),
            "timeout_s": round(timeout_s, 1), "request_id": request_id,
            "usage_cost": cost.to_dict(), "cost_usd": cost.usd, "response": body,
            "raw_response": raw if isinstance(raw, dict) else None,
        })
        return CallResult(entry_base["item_id"], key, body, from_cache=False, attempts=attempt,
                          http_status=status, elapsed_s=elapsed)


def _safe_json(response: Any) -> Any:
    try:
        return response.json()
    except ValueError:
        return None
