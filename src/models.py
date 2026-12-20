"""The detector-model registry — one entry per (model, endpoint) we may run against.

The design goal is that *"swapping the model means changing one field in the run
manifest"*. Without a registry the model id, the provider slug and the sub-conditions would
be three module-level constants scattered across ``client.py``, ``manifest.py`` and
``run.py``, and the sub-condition table would encode one model's reasoning interface as
though it were universal.

This module is that one field. Everything model-specific lives here, and everything
downstream takes a :class:`ModelSpec`.

Three things make a model swap more than a string substitution, and all three are why
this is a registry rather than a constant:

1. **Reasoning interfaces are not portable, and no model exposes the whole ladder.**
   `none < minimal < low < medium < high < xhigh < max` is the **gateway's** vocabulary,
   not any model's. Each endpoint declares the subset it actually serves, in descending
   order, and the subsets do not overlap the way you would guess:

   ===================  ==============================  ==============================
   model                declared ``supported_efforts``   its **maximum** thinking
   ===================  ==============================  ==============================
   Nemotron 3 Ultra     ``["high", "medium"]``           ``high``
   Nemotron 3 Super     ``["medium", "low"]``            ``medium``
   Gemma 4 31B          *(key absent — a boolean)*       ``enabled: true``
   ===================  ==============================  ==============================

   So ``medium`` is a mid-range setting on one model and **the ceiling** on another, and
   ``{"effort": "max"}`` names a rung that exists on none of them. OpenRouter does not
   reject an undeclared effort — it maps it *"to the nearest supported level"*, silently.
   Ultra's completed ``reasoning_max`` arm is the cautionary case: it sent ``max`` to a
   model declaring only ``["high", "medium"]`` and got **fewer** reasoning tokens than
   ``high`` (479 vs 591, 0.81x), with nothing anywhere reporting a problem.

   Sub-conditions therefore belong to a model, not to the project, and a "maximum" arm
   has to be built from what the endpoint *declares* rather than from the ladder's
   biggest word.

2. **`max_tokens` is a shared budget covering the scratchpad and the tool call**, and
   the ceiling differs per endpoint — 65,536 for Nemotron, 32,768 on Gemma's free
   endpoint, 262,144 on CoreWeave. A sub-condition table that hard-codes 65,536 is not
   merely wrong on Gemma, it is *rejected* by the endpoint.

3. **The set of parameters an endpoint accepts is a live fact with a shelf life
   measured in hours.** :data:`ModelSpec.supported_parameters` is a snapshot with the
   date it was taken, and :func:`assert_params_supported` turns it into a pre-flight
   assertion. `require_parameters: true` makes the endpoint enforce this too, but it
   fails *after* the call is billed; this fails before.

**Every value here was read off the live API on the date in `verified_utc`, not quoted
from a document.** Re-derive with ``python -m src.models --refresh`` before a run.
"""

from __future__ import annotations

import argparse
import json
import logging
from dataclasses import dataclass, field, replace
from typing import Any, Final

logger = logging.getLogger(__name__)

__all__ = [
    "MODELS",
    "ModelSpec",
    "PaidEndpointRefused",
    "SubCondition",
    "ThinkingControl",
    "UnsupportedParameterError",
    "assert_free",
    "assert_params_supported",
    "available_models",
    "free_models",
    "get_model",
    "resolve",
]


class PaidEndpointRefused(RuntimeError):
    """A billed endpoint was selected without an explicit opt-in.

    **Standing rule: a run must cost nothing unless a paid run is explicitly chosen.** That
    is a project constraint, not a preference, so it is enforced in code rather than left to
    whoever types the command. Every entry point that can spend money calls
    :func:`assert_free` first.
    """


def assert_free(spec: ModelSpec, *, allow_paid: bool = False) -> None:
    """Refuse a billed endpoint unless explicitly overridden.

    The guard is deliberately awkward to bypass. A ``:free`` endpoint that is congested
    fails loudly and costs nothing; a paid endpoint that is available succeeds quietly
    and costs money, and "it just worked" is precisely how an unintended charge happens.
    """
    # First, and outside the opt-in: --allow-paid never lets a paid Nemotron through.
    refuse_paid_nemotron(spec)
    if spec.is_paid and not allow_paid:
        raise PaidEndpointRefused(
            f"REFUSING to run {spec.key} ({spec.model_id} @ {spec.provider_tag}): it is "
            f"a BILLED endpoint at ${spec.price_in_per_m}/M in and "
            f"${spec.price_out_per_m}/M out.\n"
            f"The standing instruction on this project is that runs must be free.\n"
            f"Free alternatives: "
            f"{[k for k, s in MODELS.items() if s.is_free] or 'none registered'}.\n"
            f"If a paid run is genuinely wanted, it needs an explicit decision "
            f"and the --allow-paid flag; it is not something to enable in passing."
        )


def refuse_paid_nemotron(spec: ModelSpec, *, model_id: str | None = None) -> None:
    """Nemotron runs only on its free endpoint — never a paid API, not even with
    ``--allow-paid``.

    Free means a ``:free`` model id AND a zero price: the id is what the request names,
    and the price fields are typed by hand, so neither alone is trusted. Called from
    :func:`assert_free`, before a run reads its items, and from ``OpenRouterClient.call``
    just before a request is sent — so a script that builds its own spec and client is
    refused too, as the summary graph's paid BaseTen judge (``nemotron-baseten``) did.
    ``model_id`` is the id that request names, when it differs from ``spec.model_id``.
    """
    sent = model_id if model_id is not None else spec.model_id
    if "nemotron" in sent.lower() and not (sent.endswith(":free") and spec.is_free):
        raise PaidEndpointRefused(
            f"REFUSING {spec.key} ({sent} @ {spec.provider_tag}): a PAID Nemotron "
            f"endpoint. Nemotron runs only on its free endpoint (`--model nemotron`), never "
            f"a paid API, and --allow-paid does not change that. "
            f"If the free endpoint is busy or its daily cap is spent, wait."
        )


class UnsupportedParameterError(RuntimeError):
    """A request body carries a parameter the pinned endpoint does not accept.

    Raised *before* the call rather than after, because an unsupported parameter is
    either a hard failure (with ``require_parameters: true``) or — far worse — silently
    dropped without it, leaving you believing a setting applied when it did not.
    """


#: Never sent, on any model, even where the endpoint accepts them.
#:
#: This is a **policy** ban, not a capability one, and the distinction matters now that
#: a second model is in play. The free Nemotron endpoint could not serve
#: ``response_format`` at all; Gemma's CoreWeave endpoint serves both it and
#: ``structured_outputs`` perfectly well. We still refuse both, because the protocol obtains
#: structure from the **forced tool call** and every arm must obtain it the same way —
#: otherwise a cross-model difference in parse-failure rate would measure the output
#: constraint rather than the detector.
_POLICY_BANNED: Final[frozenset[str]] = frozenset({
    "response_format", "structured_outputs",
})

#: Body keys that are not decoding parameters and are therefore outside the
#: ``supported_parameters`` contract.
_NON_PARAMETER_KEYS: Final[frozenset[str]] = frozenset({
    "model", "messages", "provider", "usage", "stream", "chat_template_kwargs",
})

#: Tokens to hold back from ``max_tokens`` for the prompt itself.
#:
#: **A class of constraint that first appeared with Nemotron 3 Super.**
#: ``max_tokens`` and the prompt share the **context window**, so a `max_tokens` that is
#: legal on its own can still be rejected once a long prompt is in front of it. Every
#: earlier model hid this: Nemotron 3 Ultra pairs a 65,536 output ceiling with a
#: **1,000,000** context, and Gemma's arms sit at 16,384 against 262,144 — three or four
#: multiples of slack in both cases. Super's free endpoint declares
#: ``context_length == max_completion_tokens == 262,144``, so taking the output ceiling at
#: face value leaves **zero** room for the prompt and every TRIVIA+ item would fail.
#:
#: **Measured, not estimated.** The longest prompt in either benchmark is
#: ``triviaplus:valid:resp2365:sent00`` — a 93,392-char article — which renders to 95,249
#: prompt characters. Sent to Super on 2026-08-06 at ``max_tokens=512``, the endpoint
#: reported ``usage.prompt_tokens = 28,628`` (3.33 chars/token). That matters because
#: Super's ``architecture.tokenizer`` is reported as ``"Other"``, so the project's
#: char-based ~28.6K figure had never been calibrated against *its* tokenizer — it turned
#: out to be right, but the maximum arm's margin is too thin to have taken on trust.
#:
#: 32,768 leaves **4,140 tokens (13%) of headroom** over the measured worst case, and
#: ``thinking_budget_max`` then lands at 28,628 + 229,376 = **258,004 against a 262,144
#: context — it fits.** A context-overflow rejection costs the whole item and would strike
#: the long TRIVIA+ rows only, so it would read as a benchmark defect rather than a
#: configuration error.
_PROMPT_RESERVE_TOKENS: Final[int] = 32_768

#: The measurement above, kept as a constant so a test can assert the reserve still
#: covers it rather than re-deriving a number from prose.
LONGEST_MEASURED_PROMPT_TOKENS: Final[int] = 28_628

#: The ways a route can guarantee the answer's shape — see :attr:`ModelSpec.answer_channel`.
ANSWER_CHANNELS: Final[frozenset[str]] = frozenset({"forced_tool", "structured_output"})
#: The routes whose client implements ``answer_channel="structured_output"``: the Anthropic API
#: (``output_config.format``, Sonnet 5.5 / Opus 5.5) and OpenAI's Responses API
#: (``text.format``, GPT-6 Luna).
STRUCTURED_OUTPUT_ROUTES: Final[frozenset[str]] = frozenset({"anthropic", "openai"})


class ThinkingControl:
    """How a model is told to think, or not to.

    The values name *mechanisms*, not effort levels. Which one is live for a given
    endpoint is an empirical question — ``python -m src.probe_thinking`` answers it, and
    it must be answered before any sweep.
    """

    #: ``{"reasoning": {"enabled": ...}}`` — OpenRouter's portable on/off switch.
    REASONING_ENABLED: Final[str] = "reasoning_enabled"
    #: ``{"reasoning": {"effort": ...}}`` — only for models declaring `supported_efforts`.
    REASONING_EFFORT: Final[str] = "reasoning_effort"
    #: ``<|think|>`` as the first characters of the system message. Ordinary text, so it
    #: needs no gateway support — but it only works if the serving stack parses special
    #: tokens out of user-supplied content, which many deliberately do not.
    THINK_TOKEN: Final[str] = "think_token"
    #: ``{"chat_template_kwargs": {"enable_thinking": ...}}`` — the vLLM/SGLang path.
    #: Not a documented OpenRouter body field; may be forwarded or may be dropped.
    CHAT_TEMPLATE_KWARGS: Final[str] = "chat_template_kwargs"
    #: Anthropic's first-party interface: ``thinking: {"type": "adaptive"|"disabled"}``
    #: plus ``output_config: {"effort": ...}``. A different API, not a different spelling
    #: of OpenRouter's ``reasoning`` — carried on :attr:`SubCondition.thinking` and
    #: :attr:`SubCondition.output_config`, never on :attr:`SubCondition.reasoning`.
    ANTHROPIC_THINKING: Final[str] = "anthropic_thinking"
    #: OpenAI's Responses API: ``reasoning: {"effort": "none"|"low"|...|"max"}``. Carried on
    #: :attr:`SubCondition.reasoning` (the same ``{"effort": ...}`` shape OpenRouter uses),
    #: which `src/client_openai.py` sends as the Responses API's own ``reasoning`` field.
    OPENAI_REASONING: Final[str] = "openai_reasoning"
    #: No control sent at all — whatever the endpoint defaults to.
    DEFAULT: Final[str] = "default"


@dataclass(frozen=True)
class SubCondition:
    """One arm of the sweep: a thinking setting plus the budget it needs."""

    name: str
    #: Which :class:`ThinkingControl` mechanism this arm uses.
    control: str
    #: Whether this arm *intends* thinking to happen. Drives pilot gate 1 (which is only
    #: meaningful on an arm that asked for thinking to be **off**) and the content-regex
    #: policy below.
    thinking_enabled: bool
    #: The ``reasoning`` body field, or ``None`` to omit it entirely.
    reasoning: dict[str, Any] | None
    #: Shared budget for scratchpad **and** tool call.
    max_tokens: int
    #: Prepended verbatim to the system message. Empty for every arm but
    #: :data:`ThinkingControl.THINK_TOKEN`.
    system_prefix: str = ""
    #: Extra top-level body fields, e.g. ``chat_template_kwargs``.
    extra_body: dict[str, Any] = field(default_factory=dict)
    #: The regex fallback over ``message.content``.
    #:
    #: **Off whenever thinking is on, and this is a correctness fix, not a tidy-up.**
    #: The fallback exists for a model that answers in prose instead of calling the
    #: tool. A *thinking* model's ``content`` can carry a reasoning trace — Gemma 4 emits
    #: its thought block before the tool call in the same turn, and two independent bug
    #: reports describe channel markers being stripped so the trace lands in ``content``.
    #: A trace deliberating over an item says "not_mentioned" out loud while reasoning
    #: toward *supported*. Reading a verdict out of that text does not produce a parse
    #: failure — it produces a **confident wrong label**, concentrated in exactly the
    #: class this study is about. `_verdict_from_text` already refuses text naming two
    #: distinct verdicts, which catches the common case, but a trace that mentions only
    #: one would sail through. Missing data is recoverable; a silently corrupted NEI
    #: class is not.
    allow_content_regex: bool | None = None
    #: ``"forced"`` — the protocol's ``tool_choice: {"type": "function", ...}``, the default and
    #: what every Nemotron arm and all 1,239 cached responses used.
    #: ``"auto"`` — the tool is *offered*, and the model decides whether to call it.
    #:
    #: **Not a style choice. On Gemma, forcing the call switches thinking off entirely.**
    #: Measured with an identical prompt, varying only this field:
    #: no tools 238 reasoning tokens · offered 163 · ``"required"`` 0 · **forced 0**.
    #: Both thinking mechanisms behave the same way, so it is the *constraint on what may
    #: be emitted* that suppresses deliberation, not the thinking knob. Under ``forced`` a
    #: Gemma thinking arm is not merely unmeasured, it is impossible — ``direct`` and
    #: ``thinking_on`` would be the same condition under two names.
    #:
    #: The cost of ``"auto"`` is that the tool call is no longer guaranteed. A prose
    #: answer cannot be salvaged here: :attr:`allow_content_regex` is off on thinking arms
    #: because a trace reasoning toward *supported* says "not_mentioned" out loud on the
    #: way. So a non-call is a parse failure, and the emission rate must be **measured**
    #: before this is used for anything reportable.
    #:
    #: Nemotron is unaffected — its ``reasoning_high`` arm produced 591 reasoning tokens
    #: *with* the forced call. The interaction is not portable across models.
    tool_choice: str = "forced"
    #: Send no ``tools`` and no ``tool_choice`` at all.
    #:
    #: **Diagnostic only — never a reportable arm.** With no tool there is no verdict
    #: to parse, so an arm with this set measures reasoning tokens and nothing else. It
    #: exists because the thinking probe could not otherwise detect that a forced tool
    #: call suppresses thinking: every arm forced
    #: the tool, so the probe varied the thinking knob while holding constant the thing
    #: that actually decided the outcome, and reported a confident *"this endpoint does
    #: not serve thinking"* about a model that thinks fine without a forced tool.
    #: :meth:`without_tools` derives one of these automatically, so the control needs no
    #: registry entry and works on any model.
    send_tools: bool = True
    #: The Anthropic ``thinking`` payload, sent verbatim, or ``None`` to omit the field.
    #:
    #: **On `claude-sonnet-5`, omitting the field runs adaptive thinking — it is not
    #: "off".** An arm that intends thinking off must carry ``{"type": "disabled"}``
    #: explicitly; only the thinking probe's baseline arm omits it, to measure the default.
    #: ``{"type": "enabled", "budget_tokens": N}`` returns a 400 on this model — there
    #: is no token-budget thinking here. ``display: "summarized"`` is what makes the
    #: returned thinking readable at all (the default, ``"omitted"``, ships thinking
    #: blocks with empty text; thinking happens and bills identically either way).
    #: Meaningless on the OpenRouter route, which uses :attr:`reasoning` instead.
    thinking: dict[str, Any] | None = None
    #: The Anthropic ``output_config`` payload — ``{"effort": "low".."max"}`` — or
    #: ``None`` to omit it. Omitted means the server default (``high``) applies, so
    #: "unset" is never "minimal"; the manifest records the exact payload sent.
    output_config: dict[str, Any] | None = None
    #: Use ``messages.stream(...)`` + ``get_final_message()`` for this arm. Required on
    #: every Anthropic thinking arm: the SDK raises ``ValueError`` on non-streaming
    #: requests whose ``max_tokens`` it estimates would exceed ~10 minutes.
    streaming: bool = False
    notes: str = ""

    def __post_init__(self) -> None:
        if self.allow_content_regex is None:
            object.__setattr__(self, "allow_content_regex", not self.thinking_enabled)
        if self.tool_choice not in ("forced", "auto"):
            raise ValueError(
                f"{self.name}: tool_choice must be 'forced' or 'auto', "
                f"got {self.tool_choice!r}. ('required' also suppresses Gemma's "
                f"thinking, so it is deliberately not offered.)"
            )
        if not self.send_tools and self.allow_content_regex:
            # No tool means the answer can only arrive as prose, and a thinking model's
            # prose is a reasoning trace. Reading a verdict out of it would turn the trace
            # into a confident wrong label. A tools-off arm is a measurement, never a label
            # source.
            raise ValueError(
                f"{self.name}: send_tools=False requires allow_content_regex=False — "
                f"a tools-off arm produces no tool call, and parsing its prose would "
                f"turn a reasoning trace into a confident wrong label."
            )

    def without_tools(self) -> SubCondition:
        """This arm with the tool removed — the forced-tool control.

        Isolates *forcing the tool* from *the thinking request*. If this control shows
        reasoning tokens and the arm it came from shows none, the endpoint serves
        thinking and the forced tool call is suppressing it — which is a completely
        different finding from "this model cannot think", and the one the probe used to
        get wrong.
        """
        return replace(
            self,
            name=f"{self.name}__no_tools",
            send_tools=False,
            allow_content_regex=False,
            notes=f"Forced-tool control for `{self.name}`: identical request with no tool "
                  f"offered. Diagnostic only — measures reasoning tokens, yields no "
                  f"verdict.",
        )

    def call_kwargs(self) -> dict[str, Any]:
        """The route-specific request config this arm carries, as ``client.call`` kwargs.

        **Lives here, not in a caller, because it has two callers and both need it.**
        ``run.py`` threads this into its direct-path call; RefChecker's ``score_item``
        builds its own kwargs. If one of them left it out, then on the Claude Code CLI
        route, where ``--effort`` is derived from ``output_config``, every such call would
        omit the flag and run at the CLI's own default effort. Three arms named
        ``effort_high`` / ``effort_xhigh`` / ``effort_max`` would produce three
        distinct cache keys, three sets of tables and **one** effort level, with nothing
        raising a warning: ``sub_condition`` is in the cache key, so the runs look separate,
        and the cached-entry staleness check compares ``None != None``.

        Empty for every OpenRouter arm, so the historical call sites are byte-identical.
        The Anthropic payloads (``thinking``, ``output_config``, ``stream``) travel only
        when the arm defines them, in which case the dispatched client accepts them.
        """
        kwargs: dict[str, Any] = {}
        if self.thinking is not None or self.output_config is not None or self.streaming:
            kwargs["thinking"] = self.thinking
            kwargs["output_config"] = self.output_config
            kwargs["stream"] = self.streaming
        return kwargs

    def describe(self) -> str:
        bits = [f"control={self.control}", f"max_tokens={self.max_tokens}"]
        if self.reasoning is not None:
            bits.append(f"reasoning={json.dumps(self.reasoning, sort_keys=True)}")
        if self.thinking is not None:
            bits.append(f"thinking={json.dumps(self.thinking, sort_keys=True)}")
        if self.output_config is not None:
            bits.append(f"output_config={json.dumps(self.output_config, sort_keys=True)}")
        if self.streaming:
            bits.append("streaming")
        if self.tool_choice != "forced":
            bits.append(f"tool_choice={self.tool_choice}")
        if self.system_prefix:
            bits.append(f"system_prefix={self.system_prefix!r}")
        if self.extra_body:
            bits.append(f"extra_body={json.dumps(self.extra_body, sort_keys=True)}")
        return "  ".join(bits)


@dataclass(frozen=True)
class ModelSpec:
    """One detector, pinned to one endpoint."""

    #: Short name used on the CLI (``--model gemma-free``).
    key: str
    model_id: str
    #: The routing slug for ``provider.order`` — OpenRouter's ``tag`` field, **not** the
    #: display name. CoreWeave's tag is ``coreweave/bf16``, which pins the *quantization*
    #: as well as the provider; ``"CoreWeave"`` alone would not. On the Anthropic route
    #: there is no provider marketplace to pin — the tag is ``anthropic`` and identifies
    #: the API itself.
    provider_tag: str
    #: What responses report in ``body["provider"]``. Compared case-insensitively by the
    #: manifest's provider-constancy assertion.
    provider_display: str
    quantization: str
    context_length: int
    #: The endpoint's own ceiling. A sub-condition may not exceed it.
    max_completion_tokens: int
    supported_parameters: frozenset[str]
    sub_conditions: dict[str, SubCondition]
    default_sub: str
    #: ISO date on which ``supported_parameters`` and the endpoint facts were read live.
    verified_utc: str
    #: Arms the thinking probe should sweep, in run order. Empty means "derive them" — every
    #: ``probe_*`` arm, plus the model's ``default_sub`` when it asks for thinking.
    #:
    #: Derivation is the default **because the failure mode here is omission**. A single
    #: hard-coded Gemma-shaped list would make the probe skip every arm on any other model
    #: and sweep nothing — reporting a confident answer about a variable it had not
    #: varied. A model gets a usable probe whether or not anyone remembers this field.
    probe_arms: tuple[str, ...] = ()
    #: Observed generation rate, sizing :meth:`~src.client.OpenRouterClient.timeout_for`.
    #: ``None`` uses ``client._ASSUMED_TOKENS_PER_S`` (12.0 tok/s, measured on Ultra and
    #: deliberately half the slowest observed).
    #:
    #: It belongs to the **model**, not the project: Ultra activates 55B parameters per
    #: token and Super activates 12B, so one constant cannot size both. Left ``None`` on
    #: every entry today, so nothing changes until somebody *measures* a rate — which is
    #: the point. Setting a shared constant instead would silently re-time Ultra's arms.
    tokens_per_s: float | None = None
    #: Which transport serves this model: ``"openrouter"`` (the default, and every
    #: pre-existing entry) or ``"anthropic"`` (the first-party API via the `anthropic`
    #: SDK — `src/client_anthropic.py`). Everything route-specific keys off this field;
    #: ``--model`` stays the whole selection mechanism.
    provider_api: str = "openrouter"
    #: ``None`` means **send no sampling parameter at all** — it is not a spelling of
    #: the default. `claude-sonnet-5` returns a 400 for `temperature`, `top_p` or
    #: `top_k` at any non-default value and has no `seed` parameter, so greedy decoding
    #: is not available there. The cache key treats ``None`` as absent, never as
    #: a string, so every existing key is unmoved.
    top_p: float | None = 1.0
    temperature: float | None = 0.0
    #: **The only way an OpenRouter entry may carry non-greedy decoding.**
    #:
    #: The protocol fixes ``temperature=0`` / ``top_p=1``, and three separate guards enforce
    #: it: this one, ``test_every_model_decodes_greedily``, and
    #: :meth:`RunManifest.assert_ready_to_run`. They exist because of what sampling was
    #: measured to cost — the endpoint ignores ``seed``, 20% of verdicts flipped between
    #: identical calls, and the cluster bootstrap resamples *items* so it cannot model
    #: generation variance at all.
    #:
    #: Setting this to ``True`` does not make any of that untrue. It records that a human
    #: decided to measure it anyway on one named entry, and it makes the decision travel
    #: with the run: the flag is copied into the manifest, so a table can always be traced
    #: back to whether its run was sampled. An entry that sets non-greedy values without
    #: this flag fails at import, so a test is not the only thing standing between a
    #: silent edit and a sampled run.
    sampling_by_design: bool = False
    #: $/M tokens, for the cost model. Zero on a ``:free`` endpoint.
    price_in_per_m: float = 0.0
    price_out_per_m: float = 0.0
    #: Free-text: what OpenRouter's ``/models`` entry declares under ``reasoning``.
    reasoning_metadata: str = ""
    #: The tool name a verdict arrives under. The forced ``submit_verdict`` on every
    #: HTTP route, and — on the Claude Code CLI route only — ``StructuredOutput``,
    #: which is what the CLI names its ``--json-schema`` tool. The *guarantee* is the
    #: same (output constrained to the three-value enum); the mechanism is not, and
    #: the parser is told the real name rather than handed a renamed block.
    verdict_tool_name: str = "submit_verdict"
    #: This model's own ``--workers`` cap, overriding its route's
    #: (``run.MAX_WORKERS_BY_ROUTE``). ``None`` (every entry but one) keeps the route's.
    #: A route that refuses ``--workers`` still refuses it; this only moves the ceiling.
    max_workers: int | None = None
    #: How long one request may be turned away by upstream congestion without a break
    #: before it gives up, in seconds. ``None`` keeps the client's 60-attempt cap
    #: (``client._CONGESTION_MAX_ATTEMPTS``), whose length in minutes depends on the
    #: pacing and therefore on ``--workers``; a time limit does not.
    congestion_patience_s: float | None = None
    #: The per-statement time limit on a detector run (`src.run` only — graph and
    #: brief generation keep their own timeouts), in seconds. A
    #: request that runs past it is skipped: recorded as missing data with
    #: ``failure_kind: "time_limit"`` and never a label — at once, or after one more try
    #: at the end where ``retry_time_limited`` is on. ``None`` keeps the derived timeout
    #: and its one retry. The point is to stop spending tokens on a runaway answer.
    item_time_limit_s: float | None = None
    #: What happens to a statement that hits ``item_time_limit_s``. ``False`` (the
    #: Claude models and MiMo): skipped for good, never asked again. ``True`` (the
    #: Nemotron Ultra entries): set aside — the run moves on to the
    #: other statements, asks it once more after all of them, and only a second miss is
    #: final. Off by default, so every other entry behaves exactly as before.
    retry_time_limited: bool = False
    #: Does this model read pictures sent inside a request? Set only where a live probe
    #: showed it reading a table that existed only as a picture (Sonnet 5.5, Opus 5.5,
    #: MiMo-V2.6-Pro). A request
    #: carrying a CAP paper's tables and figures to any other model is refused
    #: (``src.media.require_support``), never sent as the text alone.
    accepts_images: bool = False
    #: The most pictures one request may carry on this model's host. ``None`` (every
    #: entry but MiMo) = no limit: every picture is sent in its place. DeepInfra refuses a fifth
    #: ("Too many images in request: 10 > 4"), so a CAP paper with more pictures goes
    #: to MiMo on picture sheets (``src.media``): its pictures in reading order, pasted unchanged
    #: onto at most this many images, each labelled "Picture N", with a marker in the text where
    #: each picture stood. A document with at most this many pictures is sent exactly as before.
    max_images_per_request: int | None = None
    #: The largest sheet, in pixels, this host reads at full size; a bigger sheet is
    #: refused, never sent to be shrunk. Measured on MiMo: 4.2 and 4.9 million pixels
    #: were read whole, 9.0 million was shrunk to about 8.3, so 8,000,000. ``None`` = unchecked.
    max_image_pixels: int | None = None
    #: How the answer's shape is guaranteed (the direct API routes).
    #: ``"forced_tool"`` (the default): the forced tool call — the request
    #: says "answer only through this tool". ``"structured_output"``: the API guarantees the
    #: reply matches the tool's JSON schema (Anthropic ``output_config.format``) and no tool is
    #: sent. Needed because Sonnet 5.5 and Opus 5.5 return a 400 on a forced ``tool_choice`` on
    #: the Anthropic API; structured output was chosen over an offered (unforced) tool
    #: because it keeps the prompts byte-identical and loses no answers. The model
    #: still chooses the verdict freely: only the reply's shape is fixed. The Anthropic route
    #: implements it (`src/client_anthropic.py`) and so does the OpenAI route
    #: (`src/client_openai.py`, ``text.format`` with strict mode, GPT-6 Luna: the forced call
    #: switched its reasoning off on some calls). Both turn the JSON reply back into a tool call
    #: named after the tool, so `src.parse` reads it unchanged.
    answer_channel: str = "forced_tool"
    #: $/M for prompt tokens read from the provider's prompt cache. ``None`` = no separate
    #: price recorded (a cost estimate then charges them at :attr:`price_in_per_m`).
    price_cache_read_per_m: float | None = None
    #: $/M for prompt tokens written to the cache: Anthropic's 5-minute write (1.25x input),
    #: OpenAI's cache write (GPT-5.6 and later bill writes at 1.25x input). ``None`` = none.
    price_cache_write_per_m: float | None = None
    #: $/M for Anthropic's 1-hour cache write (2x input). ``None`` elsewhere.
    price_cache_write_1h_per_m: float | None = None
    #: OpenAI's long-context tier: a request whose input exceeds this many tokens bills its
    #: input (and cache) at ``long_context_input_multiplier`` and its output at
    #: ``long_context_output_multiplier``. ``None`` = no such tier. The final benchmark's
    #: longest prompt is far below 272K tokens; recorded so a cost estimate cannot silently
    #: under-price one that is not.
    long_context_threshold_tokens: int | None = None
    long_context_input_multiplier: float = 1.0
    long_context_output_multiplier: float = 1.0
    notes: str = ""

    def __post_init__(self) -> None:
        if self.max_images_per_request is not None and (
                self.max_images_per_request < 1 or not self.accepts_images):
            raise ValueError(f"{self.key}: max_images_per_request must be at least 1, on a model "
                             f"that accepts images; got {self.max_images_per_request}")
        if self.max_image_pixels is not None and self.max_image_pixels < 1:
            raise ValueError(f"{self.key}: max_image_pixels must be positive, "
                             f"got {self.max_image_pixels}")
        if self.answer_channel not in ANSWER_CHANNELS:
            raise ValueError(f"{self.key}: answer_channel must be one of "
                             f"{sorted(ANSWER_CHANNELS)}, got {self.answer_channel!r}")
        if (self.answer_channel == "structured_output"
                and self.provider_api not in STRUCTURED_OUTPUT_ROUTES):
            # Only the Anthropic and OpenAI clients turn a schema-constrained JSON reply back
            # into a tool call. On any other route the tool would be forced as before, while the
            # entry claimed otherwise — refused at import rather than discovered in a run.
            raise ValueError(f"{self.key}: answer_channel 'structured_output' is implemented on "
                             f"the {' and '.join(sorted(STRUCTURED_OUTPUT_ROUTES))} routes only; "
                             f"provider_api is {self.provider_api!r}")
        if self.long_context_threshold_tokens is not None and (
                self.long_context_threshold_tokens < 1
                or self.long_context_input_multiplier < 1.0
                or self.long_context_output_multiplier < 1.0):
            raise ValueError(f"{self.key}: a long-context tier needs a positive threshold and "
                             f"multipliers of at least 1.0")
        if self.max_workers is not None and self.max_workers < 1:
            raise ValueError(f"{self.key}: max_workers must be at least 1, "
                             f"got {self.max_workers}")
        if self.congestion_patience_s is not None and self.congestion_patience_s <= 0:
            raise ValueError(f"{self.key}: congestion_patience_s must be positive, "
                             f"got {self.congestion_patience_s}")
        if self.item_time_limit_s is not None and self.item_time_limit_s <= 0:
            raise ValueError(f"{self.key}: item_time_limit_s must be positive, "
                             f"got {self.item_time_limit_s}")
        if self.retry_time_limited and self.item_time_limit_s is None:
            raise ValueError(f"{self.key}: retry_time_limited needs an item_time_limit_s "
                             f"— without a limit no statement is ever set aside")
        # Non-greedy decoding must be declared, at the entry, or the import fails.
        # `None` is a third state meaning "send no sampling parameter at all" (the
        # Anthropic and CLI routes) and is not sampling-by-choice, so it is exempt here
        # and checked by `assert_ready_to_run` instead.
        if self.provider_api == "openrouter" and not self.sampling_by_design:
            if self.temperature not in (None, 0.0) or self.top_p not in (None, 1.0):
                raise ValueError(
                    f"{self.key}: temperature={self.temperature}, top_p={self.top_p} is "
                    f"not greedy, and `sampling_by_design` is not set. The pipeline fixes "
                    f"temperature=0/top_p=1; a measurement showed what sampling costs "
                    f"(seed ignored, 20% of verdicts flipped, bootstrap blind to "
                    f"generation variance). If this is a deliberate experiment, set "
                    f"sampling_by_design=True so the manifest records it."
                )
        for name, sub in self.sub_conditions.items():
            if name != sub.name:
                raise ValueError(f"{self.key}: sub-condition {name!r} is named {sub.name!r}")
            if sub.max_tokens > self.max_completion_tokens:
                raise ValueError(
                    f"{self.key}/{name}: max_tokens={sub.max_tokens} exceeds the "
                    f"endpoint ceiling of {self.max_completion_tokens}. This is a hard "
                    f"rejection at the API, not a soft cap."
                )
            # The second ceiling, and the one that is invisible until a model's output
            # ceiling approaches its context window. See _PROMPT_RESERVE_TOKENS.
            if sub.max_tokens + _PROMPT_RESERVE_TOKENS > self.context_length:
                raise ValueError(
                    f"{self.key}/{name}: max_tokens={sub.max_tokens} leaves only "
                    f"{self.context_length - sub.max_tokens} of the {self.context_length}"
                    f"-token context for the prompt, and the longest prompt in either "
                    f"benchmark is ~28.6K tokens ({_PROMPT_RESERVE_TOKENS} reserved). "
                    f"The prompt and the completion share the context window, so this "
                    f"passes the max_completion_tokens check and is still rejected at "
                    f"call time — on the long TRIVIA+ items only, which is the worst "
                    f"possible way to find out."
                )
        if self.default_sub not in self.sub_conditions:
            raise ValueError(
                f"{self.key}: default_sub {self.default_sub!r} is not a sub-condition"
            )
        for name in self.probe_arms:
            if name not in self.sub_conditions:
                raise ValueError(
                    f"{self.key}: probe_arms names {name!r}, which is not a "
                    f"sub-condition. Available: {sorted(self.sub_conditions)}"
                )

    @property
    def is_free(self) -> bool:
        """Whether this endpoint bills nothing, by **price**, not by name.

        Checked on the live pricing fields rather than on the ``:free`` suffix. A
        provider could route a ``:free`` id to a billed endpoint, and the suffix is a
        naming convention rather than a guarantee. :func:`assert_free` is what actually
        stands between the pipeline and a charge.
        """
        return self.price_in_per_m == 0.0 and self.price_out_per_m == 0.0

    @property
    def is_paid(self) -> bool:
        return not self.is_free

    def sub(self, name: str) -> SubCondition:
        if name not in self.sub_conditions:
            raise KeyError(
                f"model {self.key!r} has no sub-condition {name!r}. Available: "
                f"{sorted(self.sub_conditions)}. Sub-conditions are per-model because "
                f"reasoning interfaces are not portable between models — see this "
                f"module's docstring."
            )
        return self.sub_conditions[name]

    def banned_params(self) -> frozenset[str]:
        """Policy bans plus everything this endpoint does not declare."""
        return _POLICY_BANNED | (_KNOWN_PARAMETERS - self.supported_parameters)

    def arms_for_probe(self) -> tuple[str, ...]:
        """Which arms the thinking probe should sweep on this model.

        :attr:`probe_arms` when it is set, otherwise every ``probe_*`` arm in registry
        order, with :attr:`default_sub` in front when that arm asks for thinking — a
        probe wants the arm we actually intend to *report* included, not only the
        diagnostic ones.

        **Falls back to the thinking arms themselves rather than to nothing.** A model
        with no ``probe_*`` arms at all is exactly the case a hard-coded list gets
        wrong, and returning ``()`` would reproduce it: the probe would resolve no arms,
        add no forced-tool control, sweep nothing, and print a conclusion. Cheapest budget first,
        so an unattended ``--arms auto`` starts with the fast arms and a model whose top
        arm derives a multi-hour timeout does not open with it.

        Guaranteed non-empty for any model that has a thinking arm at all — which
        ``test_every_registered_model_has_a_usable_probe_sweep`` pins.
        """
        if self.probe_arms:
            return self.probe_arms
        derived = [n for n in self.sub_conditions if n.startswith("probe_")]
        if not derived:
            derived = [
                name for name, _ in sorted(
                    ((n, s) for n, s in self.sub_conditions.items() if s.thinking_enabled),
                    key=lambda pair: pair[1].max_tokens,
                )
            ]
        default = self.sub_conditions[self.default_sub]
        if default.thinking_enabled and default.name not in derived:
            derived.insert(0, default.name)
        return tuple(derived)

    def max_thinking_budget(self) -> int:
        """The largest scratchpad this endpoint can be asked for, in tokens.

        Both ceilings applied together: the endpoint's own output limit, and what the
        context window leaves once the longest prompt is subtracted.
        """
        return min(
            self.max_completion_tokens, self.context_length - _PROMPT_RESERVE_TOKENS
        )

    def response_tool_name(self, tool: dict[str, Any] | None) -> str:
        """The tool name the response carries the verdict under, given the tool we sent.

        **Not the same question as "what did we send", and conflating the two is a
        real defect.** :attr:`verdict_tool_name` answers *"what does this transport
        call the tool"* — a constant only on a transport that **renames**. The Claude
        Code CLI does: structure comes from ``--json-schema``, which it always delivers
        as a tool named ``StructuredOutput`` whatever the schema calls itself. An
        HTTP route does not rename: a forced ``tool_choice`` comes back under the name we
        asked for.

        Every parse site must ask this, not only ``run.py``'s: RefChecker has its own
        parse sites, and when one of them matched ``submit_label`` against a block the
        CLI had named ``StructuredOutput``, every check call was a parse failure on a
        perfectly good, in-enum label. A live one-item probe showed it::

            returned: {"verdict": "Contradiction"}   <- the right answer
            parse_response(REFCHECKER_LABEL) -> parse_failure
              no tool_use block named 'submit_label'; got ['StructuredOutput']

        The logic now lives on the spec, where transport facts belong, so ``run.py`` and
        ``src/refchecker.py`` cannot answer it differently. ``tool is None`` on every arm
        without a custom tool, and the CLI branch returns ``StructuredOutput`` as always,
        so this is a no-op everywhere a custom tool is not used.
        """
        if tool is None or self.provider_api == "claude_cli":
            return self.verdict_tool_name
        return str(tool["function"]["name"])

    def cost_estimate(self, *, n_calls: int, tokens_in: int, tokens_out: int) -> float:
        """Dollar cost for a run of ``n_calls`` at the given per-call token means."""
        return n_calls * (
            tokens_in * self.price_in_per_m / 1e6 + tokens_out * self.price_out_per_m / 1e6
        )


#: Every OpenRouter body key that is governed by ``supported_parameters``. Anything in
#: a request body that appears here but not in the endpoint's declared set is refused.
_KNOWN_PARAMETERS: Final[frozenset[str]] = frozenset({
    "temperature", "top_p", "top_k", "top_a", "min_p", "seed", "max_tokens",
    "stop", "frequency_penalty", "presence_penalty", "repetition_penalty",
    "logit_bias", "logprobs", "top_logprobs", "response_format", "structured_outputs",
    "tools", "tool_choice", "reasoning", "include_reasoning",
})


def assert_params_supported(spec: ModelSpec, body: dict[str, Any]) -> None:
    """Refuse to send a body the pinned endpoint cannot honour.

    Two failure classes, deliberately reported separately: a **policy** ban (the
    endpoint would accept it; we do not send it) and a **capability** gap (the endpoint
    does not declare it). The second is the one that rots — hence ``verified_utc``.
    """
    sent = set(body) - _NON_PARAMETER_KEYS
    policy = sorted(sent & _POLICY_BANNED)
    if policy:
        raise UnsupportedParameterError(
            f"refusing to send {policy}: structure comes from the forced tool call on "
            f"every arm, so that a cross-model difference in parse-failure rate "
            f"measures the detector and not the output constraint. "
            f"{spec.key} would accept it, which is exactly why this is asserted."
        )
    unknown = sorted((sent & _KNOWN_PARAMETERS) - spec.supported_parameters)
    if unknown:
        raise UnsupportedParameterError(
            f"{spec.key} ({spec.model_id} @ {spec.provider_tag}) does not declare "
            f"{unknown}. Declared set was read live on {spec.verified_utc}: "
            f"{sorted(spec.supported_parameters)}. With require_parameters=true the "
            f"call fails; without it the parameter is silently dropped. Re-check with "
            f"`python -m src.models --refresh` — endpoint capabilities change daily."
        )
    stray = sorted(sent - _KNOWN_PARAMETERS)
    if stray:
        logger.warning(
            "body carries key(s) %s that are outside supported_parameters governance; "
            "they will be forwarded or silently dropped with no way to tell which",
            stray,
        )


# --------------------------------------------------------------------------------------
# Nemotron 3 Ultra — the completed arms. Values unchanged, so every cached response and
# every committed table stays valid.
# --------------------------------------------------------------------------------------

_NEMOTRON_SUBS: Final[dict[str, SubCondition]] = {
    "direct": SubCondition(
        name="direct", control=ThinkingControl.REASONING_ENABLED,
        thinking_enabled=False, reasoning={"enabled": False}, max_tokens=512,
        notes="The reasoning-off check answered YES at n=600: 0/600 responses carried reasoning.",
    ),
    "low_effort": SubCondition(
        name="low_effort", control=ThinkingControl.REASONING_EFFORT,
        thinking_enabled=True, reasoning={"effort": "low"}, max_tokens=1024,
        notes="Fallback for the reasoning-off check. Never needed — reasoning disabled cleanly.",
    ),
    "reasoning_high": SubCondition(
        name="reasoning_high", control=ThinkingControl.REASONING_EFFORT,
        thinking_enabled=True, reasoning={"effort": "high"}, max_tokens=16384,
        notes="n=40 only; `high` is the 5th of 7 rungs, not the top.",
    ),
    "reasoning_max": SubCondition(
        name="reasoning_max", control=ThinkingControl.REASONING_EFFORT,
        thinking_enabled=True, reasoning={"effort": "max", "exclude": False},
        max_tokens=65536,
        notes="65,536 is the model ceiling; effort `max` takes ~95% of it.",
    ),
    # The arm for new Nemotron work. Ultra declares
    # `supported_efforts: ["high", "medium"]` with `default_effort: "high"` (read live
    # 2026-09-29), so `reasoning_max`'s `max` is not a level this model has: OpenRouter
    # silently maps it to the nearest one, `high`. This arm sends `high` by name, with
    # `reasoning_max`'s 65,536 room and `exclude: False`, so the effort word is the only
    # difference in the request. `sub_condition` is in the cache key, so it starts from zero
    # cached answers — and it must never be mixed into a `reasoning_max` replicate series.
    "thinking_high": SubCondition(
        name="thinking_high", control=ThinkingControl.REASONING_EFFORT,
        thinking_enabled=True, reasoning={"effort": "high", "exclude": False},
        max_tokens=65536,
        notes="The model's top declared level (also its default) with the "
              "endpoint's full 65,536-token room. Replaces reasoning_max for new runs.",
    ),
}

# --------------------------------------------------------------------------------------
# Gemma 4 31B.
#
# **Thinking is a boolean here, not a dial**, and OpenRouter's own metadata says
# so. The `/models` entry carries `reasoning: {"mandatory": false, "default_enabled":
# false}` with **no `supported_efforts` and no `supports_max_tokens`**. Per OpenRouter's
# spec those keys are omitted precisely when the model exposes no effort selection and no
# token-budget reasoning. So:
#
#   * ``{"effort": ...}`` has no declared contract — do not build an arm on it;
#   * ``{"max_tokens": ...}`` (→ Google's `thinkingBudget`) is not declared either;
#   * ``{"enabled": true/false}`` is the supported control, and **`default_enabled:
#     false` settles what the endpoint does when you send nothing**: thinking is off.
#
# That last point settles a question the model's own documentation leaves open: only the
# OSS-path default is documented there, so the Google-AI-Studio default could read as
# unknown. It is not unknown; OpenRouter declares it.
#
# "Maximum thinking" for this model therefore means **thinking ON**. There is nothing
# above it to ask for. The arm is named `thinking_on` rather than `thinking_max` so that
# no table implies an effort level that does not exist.
# --------------------------------------------------------------------------------------

#: HF model card and the tech report appendix both give this as the thinking toggle:
#: *"Thinking is enabled by including the `<|think|>` token at the start of the system
#: prompt."* Whether it survives the gateway is a separate question — many serving stacks
#: refuse to parse special tokens out of user-supplied text, by design. The thinking
#: probe's fourth arm.
THINK_TOKEN: Final[str] = "<|think|>"


#: Gemma's thinking-probe sweep, in run order. Kept per model rather than as one
#: module-level list in ``probe_thinking``: a list hard-coded as though it were
#: universal makes the probe sweep nothing at all on any other model.
_GEMMA_PROBE_ARMS: Final[tuple[str, ...]] = (
    "probe_default",
    "thinking_on",
    "probe_think_token",
    "probe_effort_high",
    "probe_reasoning_budget",
    "probe_chat_template",
)


def _gemma_subs(*, ceiling: int) -> dict[str, SubCondition]:
    """Gemma's arms, sized to whichever endpoint is serving.

    ``thinking_budget`` is the protocol's recommendation of 16,384 and fits under both
    endpoints' ceilings. Raise it from the probe's measured p95, never from a document.
    """
    thinking_budget = min(16384, ceiling)
    return {
        "direct": SubCondition(
            name="direct", control=ThinkingControl.REASONING_ENABLED,
            thinking_enabled=False, reasoning={"enabled": False}, max_tokens=512,
            notes="Thinking off. Pairs against `thinking_on`; matches the Nemotron "
                  "`direct` arm's budget exactly so the two are comparable.",
        ),
        # OpenRouter documents `{"enabled": true}` as *"enables reasoning at the
        # 'medium' effort level"* — and `medium` is an effort level this model does not
        # expose (no `supported_efforts` key). So this arm asks for an effort that does
        # not exist here. The gateway may drop the effort and just switch thinking on
        # (what we want), clamp it, or error; the docs are silent on unsupported effort
        # values. That is why `thinking_on` is a *request*, not a known state, until
        # `python -m src.probe_thinking` measures billed reasoning tokens.
        "thinking_on": SubCondition(
            name="thinking_on", control=ThinkingControl.REASONING_ENABLED,
            thinking_enabled=True, reasoning={"enabled": True, "exclude": False},
            max_tokens=thinking_budget,
            notes="Maximum thinking for this model — the control is boolean, so this "
                  "IS the top. `exclude: false` keeps the trace for token accounting. "
                  "NB: `enabled:true` is documented as implying `medium` effort, which "
                  "this model does not declare — unverified until the probe runs.",
        ),
        # Measurement arm — not reportable until its tool-call emission rate is known.
        # The plan is measure-then-decide: run ~30 items, adopt `auto` for
        # thinking arms only if the tool call is emitted on >=95% of them, otherwise drop
        # the Gemma thinking arm entirely. At n=1 it emitted the call and
        # thought (163 reasoning tokens); one item is not a rate.
        "thinking_auto": SubCondition(
            name="thinking_auto", control=ThinkingControl.REASONING_EFFORT,
            thinking_enabled=True, reasoning={"effort": "high"},
            max_tokens=thinking_budget, tool_choice="auto",
            notes="Tool-call rate gate. Same thinking request as `thinking_on` but the tool is "
                  "OFFERED, not forced — the only configuration measured to give both "
                  "thinking AND a tool call on this endpoint. A response with no tool "
                  "call is a parse failure by design, never a prose-parsed label.",
        ),
        # --- probe-only arms. The thinking probe exists to find out which of these is live. ---
        "probe_default": SubCondition(
            name="probe_default", control=ThinkingControl.DEFAULT,
            thinking_enabled=False, reasoning=None, max_tokens=thinking_budget,
            notes="Probe arm 1 — baseline. No control sent; what does the endpoint do?",
        ),
        "probe_think_token": SubCondition(
            name="probe_think_token", control=ThinkingControl.THINK_TOKEN,
            thinking_enabled=True, reasoning=None, max_tokens=thinking_budget,
            system_prefix=THINK_TOKEN + "\n",
            notes="Probe arm 4 — the raw control token, needs no gateway support. This "
                  "is Google's own documented mechanism verbatim: the Gemma 4 model "
                  "card and the technical report both say thinking is enabled by "
                  "putting `<|think|>` at the start of the system turn.",
        ),
        # `"high"` is not a guess. Google's Gemini-API page for Gemma defines exactly two
        # thinking levels for this model — `"high"` (on) and `"minimal"` (off) — and says
        # "Gemma 4 strictly supports toggling this feature on or off". So `high` is both a
        # value Gemma defines and the one meaning on. If OpenRouter maps `reasoning.effort`
        # onto Google's `thinkingLevel` at all, this arm is the one that should work.
        # Whether it does that mapping is documented by neither party.
        "probe_effort_high": SubCondition(
            name="probe_effort_high", control=ThinkingControl.REASONING_EFFORT,
            thinking_enabled=True, reasoning={"effort": "high"},
            max_tokens=thinking_budget,
            notes="Probe arm 3 — does effort map through, given no `supported_efforts`? "
                  "`high` is Google's own ON value for Gemma's two-value `thinkingLevel`.",
        ),
        "probe_reasoning_budget": SubCondition(
            name="probe_reasoning_budget", control=ThinkingControl.REASONING_EFFORT,
            thinking_enabled=True, reasoning={"max_tokens": 8192},
            max_tokens=thinking_budget,
            notes="Probe arm 6 — is a thinking budget rejected, or silently ignored? "
                  "Settles a [to verify] that rested on an off-topic issue comment.",
        ),
        "probe_chat_template": SubCondition(
            name="probe_chat_template", control=ThinkingControl.CHAT_TEMPLATE_KWARGS,
            thinking_enabled=True, reasoning=None, max_tokens=thinking_budget,
            extra_body={"chat_template_kwargs": {"enable_thinking": True}},
            notes="Probe arm 5 — the OSS path. Undocumented as an OpenRouter body field, "
                  "but `enable_thinking=True` on `apply_chat_template` is precisely what "
                  "Google's 'Thinking mode in Gemma' page documents.",
        ),
    }


# --------------------------------------------------------------------------------------
# Nemotron 3 Super 120B A12B — the third detector, and the one where "maximum thinking"
# had to be *derived* rather than assumed.
#
# **`supported_efforts` is `["medium", "low"]`. There is no `high` on this model, and
# no `max`.** Read live from `GET /api/v1/models` on 2026-08-06:
#
#     "reasoning": {"default_effort": "medium", "default_enabled": true,
#                   "mandatory": false, "supported_efforts": ["medium", "low"],
#                   "supports_max_tokens": true}
#
# OpenRouter documents `supported_efforts` as *"Filter effort selectors to these values,
# returned in descending effort order"* — so `medium` is not a middle setting here, it is
# **the top of this model's ladder**. That matches NVIDIA's own interface exactly, which
# exposes thinking as `enable_thinking` (bool) plus `low_effort` (bool): two levels, full
# and reduced. OpenRouter's `medium` is NVIDIA's full thinking mode; `low` is
# `low_effort=True`.
#
# **So `{"effort": "high"}` or `{"effort": "max"}` here would repeat the mistake made
# once with Ultra.** OpenRouter maps an unsupported effort *"to the nearest
# supported level"* rather than rejecting it, so the request succeeds and looks fine —
# and Ultra's completed `reasoning_max` arm, which sent `max` to a model declaring only
# `["high", "medium"]`, came back with **fewer** reasoning tokens than `high` (479 vs 591,
# 0.81x). A silent mapping is worse than a rejection, because nothing fails.
#
# **`supports_max_tokens: true` is the way out, and it is what makes a true maximum
# arm possible.** OpenRouter documents that flag as *"When present and `true`, show a
# token budget control and send `reasoning.max_tokens`"*, and on the NVIDIA side it lands
# on `reasoning_budget` — *"controls maximum reasoning tokens ... must be less than
# max_tokens"*. That is an **explicit token budget**, not a named rung to be remapped
# behind our backs. `thinking_budget_max` uses it, which is why that arm can be called
# maximum honestly and `reasoning_max` on Ultra could not.
#
# The two are mutually exclusive: OpenRouter's spec says *"One of the following (not
# both): `effort` or `max_tokens`"*. So the arms below use one mechanism each, and never
# mix them.
# --------------------------------------------------------------------------------------

#: Room kept for the verdict itself under the maximum-budget arm.
#:
#: ``max_tokens`` is a single shared budget: scratchpad first, tool call second. NVIDIA
#: states the constraint directly — ``reasoning_budget`` *"must be less than max_tokens"* —
#: so the residue is what the verdict has to fit in. 4,096 against a tool call that has
#: never exceeded **12 tokens over 600 direct calls** is ~340x headroom, and it mirrors
#: the ~3,277-token residue Ultra's `reasoning_max` arm ran with.
_VERDICT_RESERVE_TOKENS: Final[int] = 4_096

#: `medium` takes ~50% of ``max_tokens`` on OpenRouter's effort-to-budget conversion, so
#: 32,768 buys a ~16,384-token scratchpad — **exactly the ceiling Ultra's `reasoning_high`
#: arm ran under**. That equality is deliberate and is the point of choosing this number:
#: it makes the two models' top *named-effort* arms a like-for-like comparison instead of
#: a comparison between two different scratchpad sizes.
_SUPER_EFFORT_MAX_TOKENS: Final[int] = 32_768

#: Probe arms run at a small budget on purpose. The thinking probe asks *which knob is live*, which is
#: answered by whether ``reasoning_tokens`` clears zero — a question that needs no room to
#: run. Sizing probes at the maximum instead would derive a >5-hour timeout per call and
#: make the cheapest diagnostic in the pipeline its most expensive.
_SUPER_PROBE_MAX_TOKENS: Final[int] = 8_192


def _super_subs(*, ceiling: int, context_length: int) -> dict[str, SubCondition]:
    """Nemotron 3 Super's arms, with every budget derived from the endpoint's own limits.

    Nothing here is a typed-in number: the maximum arm is computed from
    ``max_completion_tokens`` and ``context_length`` so that a change to either is
    followed automatically rather than silently ignored.
    """
    # Both ceilings at once — the output limit, and what the context window leaves after
    # the longest prompt. On this endpoint the second binds and the first does not.
    max_out = min(ceiling, context_length - _PROMPT_RESERVE_TOKENS)
    reasoning_budget = max_out - _VERDICT_RESERVE_TOKENS
    return {
        "direct": SubCondition(
            name="direct", control=ThinkingControl.REASONING_ENABLED,
            thinking_enabled=False, reasoning={"enabled": False}, max_tokens=512,
            notes="Thinking OFF. Same 512-token budget as Ultra's `direct`, so the two "
                  "models' non-thinking arms are directly comparable. ⚠️ This model "
                  "declares `default_enabled: true` — it thinks unless told not to — so "
                  "the explicit `{'enabled': false}` is load-bearing, not decoration. "
                  "The reasoning-off check must be re-answered on this model; Ultra's 0/600 says "
                  "nothing about it.",
        ),
        "low_effort": SubCondition(
            name="low_effort", control=ThinkingControl.REASONING_EFFORT,
            thinking_enabled=True, reasoning={"effort": "low"}, max_tokens=1024,
            notes="The bottom of the declared ladder, and the only other rung. Maps to "
                  "NVIDIA's `low_effort=True`, which its docs call 'significantly fewer "
                  "reasoning tokens than full thinking mode'. Budget matches Ultra's "
                  "`low_effort` arm exactly.",
        ),
        "effort_medium": SubCondition(
            name="effort_medium", control=ThinkingControl.REASONING_EFFORT,
            thinking_enabled=True, reasoning={"effort": "medium", "exclude": False},
            max_tokens=_SUPER_EFFORT_MAX_TOKENS,
            notes="⭐ MAXIMUM *named effort*. `medium` is the TOP of this model's "
                  "declared ladder (`supported_efforts: ['medium', 'low']`, descending), "
                  "and equals NVIDIA's full thinking mode. Named `effort_medium` and not "
                  "`reasoning_high` on purpose: the table must say the level that was "
                  "sent, so nobody reads it as a rung this model does not have. At ~50% "
                  "of 32,768 the scratchpad is ~16,384 — the same ceiling Ultra's "
                  "`reasoning_high` ran under, which is what makes the two comparable.",
        ),
        "thinking_budget_max": SubCondition(
            name="thinking_budget_max", control=ThinkingControl.REASONING_EFFORT,
            thinking_enabled=True,
            # An explicit budget, never an effort keyword. This is the whole reason the
            # arm can be called maximum without the caveat Ultra's `reasoning_max` carries:
            # `supports_max_tokens: true` is declared, so the number is honoured as sent
            # rather than remapped to "the nearest supported level".
            reasoning={"max_tokens": reasoning_budget, "exclude": False},
            max_tokens=max_out,
            notes=f"⭐⭐ THE MAXIMUM ARM. Scratchpad of {reasoning_budget:,} tokens via the "
                  f"declared `reasoning.max_tokens` budget control, with {max_out:,} "
                  f"total — the largest this endpoint can serve once "
                  f"{_PROMPT_RESERVE_TOKENS:,} is held back for the prompt. "
                  f"⚠️ WALL-CLOCK, NOT QUOTA, IS THE COST: the derived timeout is "
                  f"~{(60 + max_out / 12.0) / 3600:.1f} h per attempt, so one hung call "
                  f"stalls a long time and a bigger budget tends to make the model "
                  f"generate more. Ultra never exceeded 6,294 reasoning tokens on any "
                  f"item, so this is headroom rather than a fix — it exists so the "
                  f"scratchpad is provably never the binding constraint.",
        ),
        # --- probe-only arms: which knob is live, and does forcing the tool kill it? ---
        "probe_default": SubCondition(
            name="probe_default", control=ThinkingControl.DEFAULT,
            thinking_enabled=False, reasoning=None,
            max_tokens=_SUPER_PROBE_MAX_TOKENS,
            # Off despite thinking_enabled=False, which is the opposite of the usual
            # rule and is model-specific. `thinking_enabled` records what the arm *asks*
            # for, and this arm asks for nothing — but the endpoint declares
            # `default_enabled: true`, so its `content` may well carry a trace anyway.
            # Reading a verdict out of that would turn a trace into a confident wrong label.
            allow_content_regex=False,
            notes="Probe baseline — no control sent at all. Settles what "
                  "`default_enabled: true` means in practice. If this thinks, then any "
                  "arm that forgets to disable reasoning is silently a thinking arm.",
        ),
        "probe_effort_medium": SubCondition(
            name="probe_effort_medium", control=ThinkingControl.REASONING_EFFORT,
            thinking_enabled=True, reasoning={"effort": "medium"},
            max_tokens=_SUPER_PROBE_MAX_TOKENS,
            notes="Does the top declared effort actually raise reasoning tokens? The "
                  "tools-off control is derived from this arm.",
        ),
        "probe_reasoning_budget": SubCondition(
            name="probe_reasoning_budget", control=ThinkingControl.REASONING_EFFORT,
            thinking_enabled=True,
            reasoning={"max_tokens": _SUPER_PROBE_MAX_TOKENS // 2},
            max_tokens=_SUPER_PROBE_MAX_TOKENS,
            notes="⭐ The mechanism `thinking_budget_max` is built on. `supports_max_tokens"
                  ": true` is declared, but declared is not measured — this is the arm "
                  "that turns it into a fact. Budget is half of max_tokens, honouring "
                  "NVIDIA's 'must be less than max_tokens'.",
        ),
        "probe_effort_undeclared_max": SubCondition(
            name="probe_effort_undeclared_max", control=ThinkingControl.REASONING_EFFORT,
            thinking_enabled=True, reasoning={"effort": "max"},
            max_tokens=_SUPER_PROBE_MAX_TOKENS,
            notes="⚠️ Deliberately asks for a rung this model does NOT declare. Rejected, "
                  "silently remapped, or honoured? OpenRouter's docs say remapped to the "
                  "nearest supported level, which would make it a synonym for `medium` — "
                  "and that is the open question about Ultra's "
                  "`reasoning_max`. One arm answers it on a fresh model. Never "
                  "reportable: whatever it measures, the level was not honoured as named.",
        ),
        "probe_chat_template": SubCondition(
            name="probe_chat_template", control=ThinkingControl.CHAT_TEMPLATE_KWARGS,
            thinking_enabled=True, reasoning=None,
            max_tokens=_SUPER_PROBE_MAX_TOKENS,
            extra_body={"chat_template_kwargs": {"enable_thinking": True}},
            notes="NVIDIA's own native path — `enable_thinking` is a chat-template "
                  "kwarg, not an OpenRouter body field. Undocumented at the gateway, so "
                  "it may be forwarded or dropped; the probe measures which.",
        ),
    }


#: The thinking-probe sweep for Super, in run order. Baseline first so every later arm is read
#: against a measured default rather than an assumed one.
_SUPER_PROBE_ARMS: Final[tuple[str, ...]] = (
    "probe_default",
    "probe_effort_medium",
    "probe_reasoning_budget",
    "probe_effort_undeclared_max",
    "probe_chat_template",
)

# --------------------------------------------------------------------------------------
# Claude Sonnet 5 — the fourth detector, and the first served by a different API.
#
# **First-party Anthropic, not OpenRouter, for three reasons that constrain the
# design:** (1) on Amazon Bedrock a forced `tool_choice` requires thinking to be
# disabled — the forced-tool-suppresses-thinking failure, guaranteed — and OpenRouter can
# route Anthropic models via Bedrock; (2) the gateway has already silently remapped a
# thinking parameter on this project, and thinking is the independent
# variable; (3) `count_tokens` and the Batch API are first-party only.
#
# The interface facts below were checked against Anthropic's documentation on
# **2026-08-10 — from documentation, not from a live call**: no API key existed then, so
# unlike every OpenRouter entry this one is not live-verified. Re-derive them with
# `client.models.retrieve` once a key is available.
#
# **Thinking on this model is adaptive-or-off, and omitted means on.** A request
# without a `thinking` field runs adaptive thinking — so `direct` must send
# `{"type": "disabled"}` explicitly, and pilot gate 1 is a code requirement here, not a
# question. `{"type": "enabled", "budget_tokens": N}` returns a 400 (no token-budget
# thinking). Depth is `output_config: {"effort": ...}` over the full five-rung ladder
# `low < medium < high < xhigh < max` — the first registered model to expose all five —
# with `high` the default when unset.
#
# **No greedy decoding exists on this model.** `temperature`/`top_p`/`top_k` 400 at
# any non-default value and there is no `seed` parameter. The decision: one call per
# item, and state the limitation — every Sonnet interval excludes
# generation variance and is anti-conservative. `src/probe_stability.py` measures the
# flip rate that gets quoted next to that caveat.
#
# **What comes back in thinking blocks is a summary, never the raw chain** — so
# `reasoning_chars` on a Sonnet arm measures a summary and is not comparable to
# Nemotron's verbatim chains. `usage` has no reasoning-token field either:
# thinking is folded into `output_tokens`, which is why the thinking probe uses a different
# measure on this route (thinking-block presence + output_tokens against `direct`).
#
# **New tokenizer**: ~30% more tokens for the same text than Sonnet 4.6. No token
# count measured on any other model carries over; `python -m src.preflight_cost` gets
# the real numbers from `count_tokens` (unbilled) before the first billed call.
# --------------------------------------------------------------------------------------

#: Adaptive thinking with readable summaries. `display` affects visibility only —
#: thinking happens and is billed identically either way — but without it the thinking
#: blocks arrive with empty text and the trace file would be silently empty.
_SONNET_THINKING_ON: Final[dict[str, Any]] = {"type": "adaptive", "display": "summarized"}

#: Thinking probes answer "which knob is live" — a presence question that needs little room.
_SONNET_PROBE_MAX_TOKENS: Final[int] = 8_192


def _claude_sonnet_subs() -> dict[str, SubCondition]:
    """Claude Sonnet 5's arms. An arm is named after what is actually sent.

    ``direct`` keeps the 512-token budget every other model's ``direct`` uses, so the
    non-thinking arms stay directly comparable across all four detectors. The effort
    arms follow the ``effort_medium`` naming convention `nemotron-super` established:
    the table must say the level that was sent. ``max_tokens`` caps thinking **plus**
    response text together on this API, so each rung gets a budget sized to its likely
    scratchpad; none of it was measured when the arms were set (no key), so the ladder of budgets
    is headroom to be checked by the probe, not a measurement.
    """
    def effort_arm(level: str, max_tokens: int, note: str) -> SubCondition:
        return SubCondition(
            name=f"effort_{level}", control=ThinkingControl.ANTHROPIC_THINKING,
            thinking_enabled=True, reasoning=None,
            thinking=dict(_SONNET_THINKING_ON),
            output_config={"effort": level},
            max_tokens=max_tokens, streaming=True, notes=note,
        )

    return {
        "direct": SubCondition(
            name="direct", control=ThinkingControl.ANTHROPIC_THINKING,
            thinking_enabled=False, reasoning=None,
            thinking={"type": "disabled"}, output_config=None,
            max_tokens=512, streaming=False,
            notes="Thinking OFF — and the explicit {'type': 'disabled'} is load-bearing: "
                  "omitting the field runs ADAPTIVE thinking on this model. The reasoning-off check "
                  "must be answered fresh here (a 1-item smoke test on this "
                  "arm). output_config omitted means the server default effort "
                  "('high') applies to a non-thinking request; the manifest records the "
                  "exact payloads so 'unset' is never mistaken for 'off'. Same 512 "
                  "budget as every other model's direct arm.",
        ),
        "effort_low": effort_arm(
            "low", 4_096,
            "Bottom of the five-rung ladder. Adaptive thinking + summarized display; "
            "budget sized for a small scratchpad plus the ~12-token tool call.",
        ),
        "effort_medium": effort_arm(
            "medium", 16_384,
            "Same name convention as nemotron-super's effort_medium; NOT the same "
            "level of anything — the ladders are per-model. 16,384 matches the "
            "scratchpad ceiling Ultra's reasoning_high ran under.",
        ),
        "effort_high": effort_arm(
            "high", 32_768,
            "The server default level, sent explicitly so the manifest never carries "
            "an implicit effort.",
        ),
        "effort_xhigh": effort_arm(
            "xhigh", 65_536,
            "Second-from-top. 65,536 equals Ultra's endpoint ceiling, deliberately.",
        ),
        "effort_max": effort_arm(
            "max", 128_000,
            "⭐ THE MAXIMUM ARM — top named effort at the endpoint's full 128,000-token "
            "output ceiling, so the scratchpad is provably never the binding "
            "constraint. Cost is wall-clock (derived timeout ~3 h per attempt) and "
            "money: output bills at $15/M ($10/M intro through 2026-08-31).",
        ),
        # --- probe-only: what does this endpoint do when told nothing? ---
        "probe_default": SubCondition(
            name="probe_default", control=ThinkingControl.DEFAULT,
            thinking_enabled=True, reasoning=None,
            thinking=None, output_config=None,
            max_tokens=_SONNET_PROBE_MAX_TOKENS, streaming=True,
            notes="Probe baseline — the `thinking` field is OMITTED entirely. The docs "
                  "say that runs adaptive thinking (default effort high); this arm is "
                  "what turns that sentence into a measurement. thinking_enabled=True "
                  "because that is what the docs say omission does — which also keeps "
                  "the content-regex fallback off.",
        ),
    }


#: The thinking-probe sweep for Sonnet, in run order: the off-arm first (gate 1), then the
#: default (is adaptive really on when the field is omitted?), then the cheapest
#: effort rung under a forced tool call. The probe derives the tools-off control
#: from `probe_default` automatically.
_SONNET_PROBE_ARMS: Final[tuple[str, ...]] = ("direct", "probe_default", "effort_low")


def _claude_cli_subs() -> dict[str, SubCondition]:
    """Arms for the Claude Code CLI route. Only what the CLI can actually send.

    **There is deliberately no ``direct`` arm here.** The CLI exposes no way to turn
    thinking off — no ``thinking`` parameter, and ``--effort`` has no "none" rung — and
    on ``claude-sonnet-5`` adaptive thinking is the model default. Registering a
    ``direct`` arm would mean an arm named for thinking-off that silently thinks, which
    is the exact failure pilot gate 1 exists to catch. The non-thinking comparison
    lives on the API-key route (`claude-sonnet-5`), where ``{"type": "disabled"}`` can
    be sent, or on the Nemotron arms.

    ``max_tokens`` is **descriptive on this route**. The CLI has no such flag, so
    these values say what the arm means and are recorded in the manifest as
    declared-not-sent. They still have to satisfy `ModelSpec.__post_init__`'s ceiling
    checks, which is why they mirror the API-route arms rather than being invented.
    """
    def effort_arm(level: str, max_tokens: int, note: str) -> SubCondition:
        return SubCondition(
            name=f"effort_{level}",
            control=ThinkingControl.ANTHROPIC_THINKING,
            thinking_enabled=True,
            reasoning=None,
            # No `thinking` payload: the CLI cannot carry one, and
            # `ClaudeCLIClient.call` refuses an arm that supplies one rather than
            # dropping it silently. Adaptive thinking is the model default here.
            thinking=None,
            output_config={"effort": level},
            max_tokens=max_tokens,
            # Streaming is how the CLI is *read* (`--output-format stream-json`, the
            # only shape that returns content blocks), not a body field. Recorded True
            # so the manifest is honest about how the response was obtained.
            streaming=True,
            notes=note,
        )

    return {
        "effort_low": effort_arm(
            "low", 4_096,
            "Bottom rung. Cheapest in subscription usage; the arm to smoke-test with.",
        ),
        "effort_medium": effort_arm("medium", 16_384, "Middle rung."),
        "effort_high": effort_arm(
            "high", 32_768,
            "The arm used for this model's runs: adaptive thinking on, effort high. "
            "`high` is also this model's server default, sent explicitly so the "
            "manifest never carries an implicit effort.",
        ),
        "effort_xhigh": effort_arm("xhigh", 65_536, "Second-from-top."),
        "effort_max": effort_arm(
            "max", 128_000,
            "Top named effort. Costs wall-clock and subscription usage, not money.",
        ),
    }


# --------------------------------------------------------------------------------------
# The direct API routes: Sonnet 5.5 and Opus 5.5 on the Anthropic API
# with an API key, and GPT-6 Luna on OpenAI's Responses API — neither through OpenRouter,
# neither through the Claude Code CLI. Every configuration of the final grid can run on them,
# with up to 50 workers. Facts below are from the providers' documentation read on
# 2026-10-15 (the Claude API reference cached 2026-09-25; OpenAI's model pages and
# changelog), not from a live call. `python -m src.api_check`
# re-derives them live once a key is present.
#
# Sonnet 5.5 and Opus 5.5 return a 400 on a forced `tool_choice` (`tool` / `any`) on the
# Anthropic API, so the protocol's forced call is impossible there: these two entries use
# `answer_channel="structured_output"` — the schema the forced tool
# carried is sent as `output_config.format` instead, the prompts stay byte-identical, and the
# client hands `src.parse` a tool_use block built from the JSON reply.
# Neither model accepts `thinking: {"type": "disabled"}` (a 400; Sonnet 5.5's only off-mode is
# `between_tools`, at effort high or below), and Opus 5.5's API default effort is `medium`, one
# below Sonnet's `high` — so every arm sends its effort explicitly. No `direct` arm is
# registered: the final grid has none, and a thinking-off arm here would be a different
# mechanism from every other model's `direct`.
# No refusal fallback is ever requested: a fallback model answering for the requested one
# would credit one model with another's work. A refusal is recorded as a refusal (missing
# data, never a label).
# --------------------------------------------------------------------------------------

#: Adaptive thinking with readable summaries, as the `claude-sonnet-5` API entry sends.
#: `display` changes what comes back (a summary instead of an empty block), never what the
#: model does; thinking happens and is billed the same either way.
_CLAUDE_API_THINKING_ON: Final[dict[str, Any]] = {"type": "adaptive", "display": "summarized"}


def _claude_api_55_subs() -> dict[str, SubCondition]:
    """Sonnet 5.5's and Opus 5.5's arms on the Anthropic API. One factory for both, so
    ``effort_high`` sends byte-for-byte the same payload on either model.

    ``max_tokens`` is real on this route (it caps thinking plus the answer), sized like the
    `claude-sonnet-5` API entry's ladder. Every arm streams: the SDK refuses a non-streaming
    request whose ``max_tokens`` it estimates would run past ~10 minutes.
    """
    def effort_arm(level: str, max_tokens: int, note: str) -> SubCondition:
        return SubCondition(
            name=f"effort_{level}", control=ThinkingControl.ANTHROPIC_THINKING,
            thinking_enabled=True, reasoning=None,
            thinking=dict(_CLAUDE_API_THINKING_ON),
            output_config={"effort": level},
            max_tokens=max_tokens, streaming=True, notes=note,
        )

    return {
        "effort_low": effort_arm("low", 4_096, "Bottom rung. The arm to probe with."),
        "effort_medium": effort_arm(
            "medium", 16_384,
            "The summary graph's generator arm on the final grid. Opus 5.5's API default — "
            "sent explicitly all the same."),
        "effort_high": effort_arm(
            "high", 32_768,
            "⭐ The final grid's plain detector, wrapper, claim notes and summary-graph judge."),
        "effort_xhigh": effort_arm(
            "xhigh", 65_536,
            "The final grid's rationale, critic, evidence briefs and briefs judge."),
        "effort_max": effort_arm("max", 128_000, "Top named effort, at the full output ceiling."),
    }


def _openai_reasoning_subs() -> dict[str, SubCondition]:
    """GPT-6 Luna's arms on OpenAI's Responses API: ``reasoning.effort`` from ``none`` to ``max``.

    The effort names match the Claude arms', so a configuration keeps its arm name across
    models (plain = ``effort_high`` everywhere); the depth behind a name is each model's own.
    ``max_tokens`` is sent as ``max_output_tokens``, which caps reasoning plus the answer.
    """
    def effort_arm(level: str, max_tokens: int, note: str) -> SubCondition:
        return SubCondition(
            name=f"effort_{level}", control=ThinkingControl.OPENAI_REASONING,
            thinking_enabled=True, reasoning={"effort": level},
            max_tokens=max_tokens, notes=note,
        )

    return {
        "direct": SubCondition(
            name="direct", control=ThinkingControl.OPENAI_REASONING,
            thinking_enabled=False, reasoning={"effort": "none"}, max_tokens=512,
            notes="Reasoning OFF (`effort: none`), the 512-token budget every model's "
                  "`direct` uses. Not on the final grid; kept for the reasoning-off check and the "
                  "forced-tool check, which `src.probe_thinking` runs."),
        "effort_low": effort_arm("low", 4_096, "Bottom thinking rung. The arm to probe with."),
        "effort_medium": effort_arm(
            "medium", 16_384, "The model's API default, sent explicitly. The summary graph's "
                              "generator arm on the final grid."),
        "effort_high": effort_arm(
            "high", 32_768,
            "⭐ The final grid's plain detector, wrapper, claim notes and summary-graph judge."),
        "effort_xhigh": effort_arm(
            "xhigh", 65_536,
            "The final grid's rationale, critic, evidence briefs and briefs judge."),
        "effort_max": effort_arm("max", 128_000, "Top named effort, at the full output ceiling."),
    }


# --------------------------------------------------------------------------------------
# Xiaomi MiMo-V2.6-Pro. The first paid OpenRouter detector to be run; raw LLM
# (condition A) only.
#
# **Thinking is a boolean here, and three independent sources agree:**
#
#   * OpenRouter's `/models` entry declares `reasoning: {"mandatory": false}` and nothing
#     else — no `supported_efforts`, no `supports_max_tokens`, and (unlike Gemma's) no
#     `default_enabled`. Read live 2026-09-28.
#   * Xiaomi's own API takes `thinking: {"type": "enabled" | "disabled"}`, default
#     `enabled` for mimo-v2.6-pro, and documents no effort level and no budget
#     (mimo.mi.com "Deep Thinking", updated 2026-09-22, and its Chat Completion API
#     reference).
#   * The open weights' chat template (XiaomiMiMo/MiMo-V2.6-Pro-RL) reads one kwarg,
#     `enable_thinking`: false pre-fills an empty `<think></think>`, anything else
#     thinks. No effort, no budget.
#
# So "maximum thinking" on this model means thinking ON, as on Gemma (see `_gemma_subs`),
# and no arm name may imply a level. The two `probe_*` arms that ask for an undeclared
# effort and an undeclared budget exist because OpenRouter maps an unsupported effort
# "to the nearest supported level" instead of rejecting it; they measure what actually
# happens and are never reportable on their own.
#
# **Pinned to DeepInfra (`deepinfra/fp8`) because it is the only host that accepts
# the protocol's request unchanged**: it declares `seed` and
# `supports_tool_choice.function: true`. Xiaomi's own endpoint declares neither (its API
# reference says a `tool_choice` other than `auto` is removed server-side), and GMICloud
# offers `auto` only. Pinning either would change the tool contract — a spec decision.
#
# **Xiaomi's own API is not greedy in thinking mode, and DeepInfra appears to be.**
# Xiaomi's API reference: in thinking mode mimo-v2.6-pro "do[es] not support customizing
# the `temperature` and `top_p` parameters ... the actual effective values will be
# forcibly set ... to 1.0 and 0.95". DeepInfra serves the open weights on its own stack,
# and there `probe_default` and `probe_enabled` — separate calls — returned byte-identical
# reasoning on 2 of 2 items (2026-09-28), which sampling at 1.0 / 0.95 would not do. n=2
# and not a flip rate; `src.probe_stability` would measure one.
#
# **The thinking probe, 2026-09-28** (results/probes/probe_thinking_mimo-v2-6-pro_*.json,
# 2 ClimateCheck items, $0.0038): the default is thinking on (74-106 reasoning tokens);
# `{"enabled": false}` gives 0; forcing the tool does not suppress thinking (the tools-off
# control thinks, and so do the forced arms); an undeclared `effort: low` did not reduce
# reasoning (77-123) and an undeclared 256-token budget was never reached, so neither is
# a level. Hence the two reportable arms: `direct` and `thinking_on`.
# --------------------------------------------------------------------------------------

#: Probe arms answer "which knob is live" — a presence question. Same size as Super's.
_MIMO_PROBE_MAX_TOKENS: Final[int] = 8_192

#: The undeclared-budget probe's scratchpad, set below what an unconstrained thinking
#: call was expected to produce, so the arm could discriminate. It could not: on the
#: two probe items the model reasoned only 74-106 tokens, so 256 was never reached and
#: the probe cannot say whether a budget is honoured. Kept as run, so the committed probe
#: report and the registry describe the same request.
_MIMO_PROBE_BUDGET_TOKENS: Final[int] = 256

#: ``thinking_on``'s shared budget for reasoning plus the tool call: **65,536, the same
#: ceiling as Nemotron Ultra's `reasoning_max`**, so the two models'
#: thinking arms run under an identical cap. On Ultra it is the endpoint's maximum; MiMo's
#: documented maximum is 131,072, which was set first and then matched down to Ultra's.
#: Xiaomi's docs warn that thinking and answer share this limit, so a long think truncates
#: the answer. Billing is per token produced, so the ceiling costs nothing unless reached;
#: the cost is wall-clock — a hung call derives a ~92-min timeout per attempt, as on Ultra.
#: (The probe's largest reasoning was 123 tokens; this is headroom, not an expectation.)
_MIMO_THINKING_MAX_TOKENS: Final[int] = 65_536


def _mimo_subs() -> dict[str, SubCondition]:
    """MiMo-V2.6-Pro's arms. A reportable thinking arm is added only once the probe has
    shown that the mechanism it uses is honoured on the pinned endpoint."""
    return {
        "direct": SubCondition(
            name="direct", control=ThinkingControl.REASONING_ENABLED,
            thinking_enabled=False, reasoning={"enabled": False}, max_tokens=512,
            notes="Thinking OFF, with the 512-token budget every other model's `direct` "
                  "uses. ⚠️ Xiaomi documents thinking as ON by default for this model, "
                  "so the explicit `{'enabled': false}` is load-bearing. The reasoning-off check "
                  "must be answered on this model; no other model's result carries over. "
                  "Probe 2026-09-28: 0 reasoning tokens on 2/2 items, tool call 2/2.",
        ),
        "thinking_on": SubCondition(
            name="thinking_on", control=ThinkingControl.REASONING_ENABLED,
            thinking_enabled=True, reasoning={"enabled": True, "exclude": False},
            max_tokens=_MIMO_THINKING_MAX_TOKENS,
            notes="⭐ Maximum thinking for this model — the control is boolean, so this IS "
                  "the top, and it is named `thinking_on` so no table implies a level. "
                  "`exclude: false` keeps the trace for token accounting. Probe "
                  "2026-09-28: `enabled: true` returned byte-identical reasoning to "
                  "sending nothing (74-106 tokens), and the forced tool call did not "
                  "suppress it.",
        ),
        # --- probe-only arms: which knob is live, and does forcing the tool kill it? ---
        "probe_default": SubCondition(
            name="probe_default", control=ThinkingControl.DEFAULT,
            thinking_enabled=False, reasoning=None, max_tokens=_MIMO_PROBE_MAX_TOKENS,
            # Off despite thinking_enabled=False: this arm asks for nothing, but Xiaomi
            # documents thinking on by default, so `content` may carry a trace.
            allow_content_regex=False,
            notes="Probe baseline — no `reasoning` field. OpenRouter declares no "
                  "`default_enabled`; Xiaomi says ON by default. This measures which.",
        ),
        "probe_enabled": SubCondition(
            name="probe_enabled", control=ThinkingControl.REASONING_ENABLED,
            thinking_enabled=True, reasoning={"enabled": True},
            max_tokens=_MIMO_PROBE_MAX_TOKENS,
            notes="OpenRouter's portable ON switch, the one mechanism all three sources "
                  "agree exists. The tools-off control is derived from this arm.",
        ),
        "probe_effort_undeclared_low": SubCondition(
            name="probe_effort_undeclared_low", control=ThinkingControl.REASONING_EFFORT,
            thinking_enabled=True, reasoning={"effort": "low"},
            max_tokens=_MIMO_PROBE_MAX_TOKENS,
            notes="⚠️ An effort level neither OpenRouter nor Xiaomi declares for this "
                  "model. Does it cut reasoning against `probe_enabled`, or is it "
                  "remapped or ignored? `low` rather than `high` because less thinking "
                  "is the larger, more visible effect on short items. Never reportable "
                  "unless it measurably changes reasoning tokens.",
        ),
        "probe_reasoning_budget": SubCondition(
            name="probe_reasoning_budget", control=ThinkingControl.REASONING_EFFORT,
            thinking_enabled=True, reasoning={"max_tokens": _MIMO_PROBE_BUDGET_TOKENS},
            max_tokens=_MIMO_PROBE_MAX_TOKENS,
            notes=f"⚠️ A thinking budget this model does not declare "
                  f"(`supports_max_tokens` absent). {_MIMO_PROBE_BUDGET_TOKENS} tokens is "
                  f"far below an unconstrained thinking call, so reasoning near it means "
                  f"honoured and reasoning like `probe_enabled`'s means ignored.",
        ),
    }


#: The thinking-probe sweep for MiMo, in run order: the baseline first, then the off switch, so
#: every thinking arm is read against a measured default and a measured "off". The
#: probe prepends the tools-off control itself.
_MIMO_PROBE_ARMS: Final[tuple[str, ...]] = (
    "probe_default",
    "direct",
    "probe_enabled",
    "probe_effort_undeclared_low",
    "probe_reasoning_budget",
)

#: Endpoint facts below were read from
#: ``GET /api/v1/models/google/gemma-4-31b-it{,:free}/endpoints`` on 2026-08-05.
_VERIFIED: Final[str] = "2026-08-05"

#: ``GET /api/v1/models/nvidia/nemotron-3-super-120b-a12b:free/endpoints``, 2026-08-06.
_VERIFIED_SUPER: Final[str] = "2026-08-06"

#: ``GET /api/v1/models/xiaomi/mimo-v2.6-pro/endpoints``, the ``deepinfra/fp8`` row,
#: 2026-09-28.
_VERIFIED_MIMO: Final[str] = "2026-09-28"

MODELS: Final[dict[str, ModelSpec]] = {
    "nemotron": ModelSpec(
        key="nemotron",
        model_id="nvidia/nemotron-3-ultra-550b-a55b:free",
        provider_tag="nvidia",
        provider_display="Nvidia",
        quantization="unknown",
        context_length=1_000_000,
        max_completion_tokens=65_536,
        supported_parameters=frozenset({
            "reasoning", "include_reasoning", "reasoning_effort", "temperature",
            "max_tokens", "seed", "top_p", "tools", "tool_choice",
        }),
        sub_conditions=_NEMOTRON_SUBS,
        default_sub="direct",
        verified_utc="2026-07-31",
        reasoning_metadata="seven-rung effort ladder (none..max)",
        # A statement with no answer after 12 minutes is set aside and asked once more
        # after all the others; a second miss is final. The slowest of 1,186
        # `thinking_high` answers on record took 328 s. Without this limit, three calls
        # sat silent for 40+ minutes against the derived ~92-minute timeout.
        item_time_limit_s=720.0,
        retry_time_limited=True,
        notes="Phase 1's completed detector. Entangled with the construction of "
              "neither benchmark.",
    ),
    # **The same endpoint as `nemotron`, run at NVIDIA's recommended decoding**, to
    # answer one question: does a higher temperature actually produce better verdicts,
    # or only noisier ones?
    #
    # `temperature=1.0` / `top_p=0.95` are not a guess. They are Ultra's own
    # `default_parameters`, read live from OpenRouter's /models on 2026-08-15 —
    # `{"temperature": 1, "top_p": 0.95, ...}` — and they match the recommendation
    # NVIDIA's model card and NIM reference give "across all tasks and serving backends".
    #
    # **This is a separate entry, not an edit to `nemotron`.** Editing the existing
    # entry would change what every future `--model nemotron` command means and would
    # make the greedy arm unreachable for comparison. A separate key keeps both live at
    # once, and `cache_key` appends `temperature=`/`top_p=` whenever they are non-default,
    # so this entry gets its own cache namespace automatically — the 1,239+ greedy Ultra
    # responses keep their addresses and can never be re-served to a sampled request.
    # That guard is the whole reason the comparison can mean anything (see client.py's
    # note: re-serving greedy responses here "would look like it did nothing, which is
    # precisely the conclusion it would be used to draw").
    #
    # **Read every table from this entry with care.** This decoding was measured on
    # *Super* and rejected: the endpoint ignores `seed`, 20% of
    # verdicts flipped between identical calls, and the cluster bootstrap resamples
    # items, so it cannot see generation variance at all — every interval from this entry
    # is anti-conservative by an unknown amount. That was a reason to reject sampling as
    # the project's *default*; it is not a reason to leave the question unmeasured on
    # Ultra, which is what this entry is for.
    "nemotron-sampled": ModelSpec(
        key="nemotron-sampled",
        model_id="nvidia/nemotron-3-ultra-550b-a55b:free",
        provider_tag="nvidia",
        provider_display="Nvidia",
        quantization="unknown",
        context_length=1_000_000,
        max_completion_tokens=65_536,
        supported_parameters=frozenset({
            "reasoning", "include_reasoning", "reasoning_effort", "temperature",
            "max_tokens", "seed", "top_p", "tools", "tool_choice",
        }),
        sub_conditions=_NEMOTRON_SUBS,
        # The arm the comparison needs: `reasoning_max` is what both greedy Ultra runs
        # used, so decoding is the only thing that differs.
        default_sub="reasoning_max",
        verified_utc="2026-08-15",
        reasoning_metadata="same endpoint as `nemotron`; decoding differs only",
        # The independent variable. Everything else on this entry is byte-identical to
        # `nemotron` on purpose — same model_id, same provider pin, same ceilings, same
        # arms — so a difference in results cannot be attributed to anything else.
        temperature=1.0,
        top_p=0.95,
        # The explicit declaration. Without it this entry fails at import, by design.
        sampling_by_design=True,
        # The same limit and retry as `nemotron`, so decoding stays the
        # only difference between the two entries.
        item_time_limit_s=720.0,
        retry_time_limited=True,
        notes="NVIDIA's recommended decoding on Ultra, as a deliberate EXPERIMENT "
              "and not as a new default. `seed` is still sent and still ignored by "
              "this endpoint, so a run from this entry is NOT reproducible: re-running "
              "it gives different verdicts. Every interval it produces is "
              "anti-conservative because the cluster bootstrap models item sampling "
              "only, never generation variance. Compare against the two greedy "
              "`reasoning_max` runs over the same 600 pilot items "
              "(20260804T204759Z, 20260815T131025Z), whose run-to-run verdict agreement "
              "at temperature 0 is 91.9% / Cohen's kappa 0.876 — that is the baseline "
              "instability any temperature effect has to be larger than.",
    ),
    "nemotron-super": ModelSpec(
        key="nemotron-super",
        model_id="nvidia/nemotron-3-super-120b-a12b:free",
        # Same dedicated NVIDIA route Ultra uses — **not** a shared free pool. That is
        # the first selection criterion for a new detector, and the one
        # Gemma failed: live uptime 99.6% over 30m and 98.4% over 1d, status 0.
        # (`latency_last_30m: null` looks alarming next to Gemma's congested free pool, but
        # Ultra's healthy endpoint reports null there too — it is not a distress signal on
        # this route.)
        provider_tag="nvidia",
        provider_display="Nvidia",
        # The endpoint says `unknown`, and this field must keep saying what the
        # endpoint says or `--refresh` reports permanent drift. But the Hugging Face id
        # it points at is `NVIDIA-Nemotron-3-Super-120B-A12B-**FP8**`, while Ultra's is
        # `...-**BF16**`. If that holds, the two detectors differ in quantization as well
        # as in size, and a cross-model difference is not purely a model-capacity effect.
        # Unresolved on purpose: recorded as a caveat rather than smoothed over.
        quantization="unknown",
        context_length=262_144,
        max_completion_tokens=262_144,
        supported_parameters=frozenset({
            "reasoning", "include_reasoning", "reasoning_effort", "temperature",
            "max_tokens", "seed", "top_p", "tools", "tool_choice",
            # Declared by this endpoint, and still never sent — _POLICY_BANNED. Structure
            # comes from the forced tool call on every arm of every model, so that a
            # cross-model difference in parse-failure rate measures the detector rather
            # than the output constraint.
            "structured_outputs", "response_format",
        }),
        sub_conditions=_super_subs(ceiling=262_144, context_length=262_144),
        probe_arms=_SUPER_PROBE_ARMS,
        # **The protocol's greedy decoding, kept — and this was tested, not assumed.**
        #
        # NVIDIA recommends the opposite. Its model card and NIM reference both say *"Use
        # temperature=1.0 and top_p=0.95 across all tasks and serving backends — reasoning,
        # tool calling, and general chat alike"*, and OpenRouter's `default_parameters`
        # agree. That was implemented, measured, and **reverted once the measurement came
        # back**:
        #
        #   * **This endpoint ignores `seed`.** Same seed, same request, twice → different
        #     traces (265 vs 235 reasoning tokens). At temperature 0 that is harmless,
        #     because greedy decoding is deterministic with or without one. At 1.0 the seed
        #     was the only remaining guarantee, and it is not honoured.
        #   * **20% of verdicts flipped.** 10 items × 2 identical calls → 8/10 agreement.
        #   * **The cluster bootstrap cannot see that variance.** It resamples *items*,
        #     so generation noise is a second independent source it never models —
        #     every Super interval would have been too narrow by an unknown amount, with
        #     nothing failing to signal it.
        #
        # Nothing degenerate was observed under greedy decoding across 41 calls (0
        # truncations, 0 parse failures, 0 repetition), which is the failure mode NVIDIA's
        # recommendation exists to avoid — so the recommendation's benefit is unobserved
        # here while its cost was measured. Ultra runs greedily too, so the cross-model
        # comparison is not confounded by decoding.
        #
        # Do not "restore NVIDIA's recommendation" as a tidy-up. It is a spec change,
        # it was tried, and it was rejected on evidence.
        temperature=0.0,
        top_p=1.0,
        # Declares intent: the maximum arm is the one this model was added to run.
        # `src/run.py` still defaults `--sub` to `direct`, so this changes no command.
        default_sub="thinking_budget_max",
        verified_utc=_VERIFIED_SUPER,
        reasoning_metadata='{"default_effort": "medium", "default_enabled": true, '
                           '"mandatory": false, "supported_efforts": ["medium", "low"], '
                           '"supports_max_tokens": true} — TWO rungs, `medium` on top',
        notes="120B total / 12B active hybrid Mamba-Transformer MoE, against Ultra's "
              "550B/55B. ⚠️ NVIDIA recommends temperature=1.0 and top_p=0.95 'across all "
              "tasks', which this project does NOT follow: the pipeline fixes temperature=0 / "
              "top_p=1 for determinism and Ultra ran that way, so matching NVIDIA here "
              "would confound the model swap with a decoding change. Changing it is a "
              "spec decision, not an implementation one. "
              "NB a BILLED `nvidia/nemotron-3-super-120b-a12b` endpoint also exists; it "
              "is NOT registered because it would be refused anyway, and its output "
              "ceiling is *lower* (16,384 vs 262,144) — the free route is strictly better "
              "for this work, which is not the usual direction.",
    ),
    "claude-sonnet-5": ModelSpec(
        key="claude-sonnet-5",
        # A detector call past 10 min is skipped as missing data. The slowest
        # normal Claude detector answer on record is 233 s.
        item_time_limit_s=600.0,
        # Exactly this id — no date suffix. Appending one 404s on the Anthropic API.
        model_id="claude-sonnet-5",
        provider_tag="anthropic",
        provider_display="Anthropic",
        provider_api="anthropic",
        # Anthropic does not publish serving quantization; same standing caveat as the
        # free NVIDIA endpoints (unknown quantization is a threat to validity).
        quantization="unknown",
        context_length=1_000_000,
        max_completion_tokens=128_000,
        # Descriptive on this route, not governance: `assert_params_supported` is
        # OpenRouter machinery and never runs here. What the Anthropic request may
        # carry is enforced by `AnthropicClient.build_kwargs`, which by construction
        # cannot emit temperature/top_p/top_k/seed (all 400 or absent on this model).
        supported_parameters=frozenset({"max_tokens", "tools", "tool_choice"}),
        sub_conditions=_claude_sonnet_subs(),
        probe_arms=_SONNET_PROBE_ARMS,
        default_sub="direct",
        # From Anthropic's documentation dated 2026-08-10 — not read off a live
        # endpoint, because no API key existed then. Every OpenRouter entry's
        # verified_utc means "read live"; this one does not. Re-derive it with
        # `client.models.retrieve('claude-sonnet-5')` once a key is available.
        verified_utc="2026-08-10",
        # None = send no sampling parameters. This model rejects temperature/top_p/
        # top_k at any non-default value and has no seed parameter — greedy decoding
        # does not exist here. One call per item, and every interval carries the
        # caveat. See `python -m src.probe_stability`.
        temperature=None,
        top_p=None,
        # Standard price. Introductory $2.00/$10.00 through 2026-08-31 — the cost
        # preflight prints both. `is_free` is False, so `assert_free` refuses this
        # model without --allow-paid: the run-must-cost-nothing rule stands,
        # and spending money on it is an explicit per-run decision.
        price_in_per_m=3.00,
        price_out_per_m=15.00,
        reasoning_metadata='thinking: {"type": "adaptive"} is the only on-mode '
                           '(budget_tokens 400s); omitted field = ADAPTIVE, not off; '
                           'supported_efforts low|medium|high|xhigh|max via '
                           'output_config, default high when unset — snapshot from '
                           'Anthropic docs 2026-08-10, not live-verified',
        notes="First-party Anthropic API (provider_api='anthropic'), never OpenRouter: "
              "Bedrock-routed Anthropic models disable thinking under forced "
              "tool_choice (guaranteed), the gateway has silently remapped a "
              "thinking parameter before, and count_tokens/Batch are "
              "first-party only. NEW TOKENIZER: ~30% more tokens than Sonnet 4.6 for "
              "the same text — no cross-model token count carries over; use "
              "`python -m src.preflight_cost`. Thinking blocks return a SUMMARY, "
              "never the raw chain, so reasoning_chars is not comparable to "
              "Nemotron's verbatim traces. usage has no reasoning-token field "
              "(folded into output_tokens). Batch API (50% price, <24h) exists and is "
              "deliberately unused (a future option). "
              "⚠️ OPEN LICENCE QUESTION: sending TRIVIA+ (CC BY-NC-ND) text "
              "to a new provider with ~30-day standard retention — probes and the "
              "cost preflight default to ClimateCheck-only until decided.",
    ),
    # The subscription route. Same model as `claude-sonnet-5` above, reached
    # through the locally-installed Claude Code CLI instead of the Anthropic API, so it
    # authenticates with a Claude subscription (any plan) and costs no money. A separate
    # registry key, deliberately: the two routes send materially different prompts and must never
    # share a cache key, a table, or a sentence in the writeup.
    "claude-sonnet-5-cc": ModelSpec(
        key="claude-sonnet-5-cc",
        # A detector call past 10 min is skipped as missing data. The slowest
        # normal Claude detector answer on record is 233 s.
        item_time_limit_s=600.0,
        # Passed to `claude --model`. The full id, never the `sonnet` alias:
        # measured 2026-08-14, the alias resolved to claude-sonnet-4-6.
        model_id="claude-sonnet-5",
        provider_tag="claude-code-cli",
        provider_display="Claude Code (subscription)",
        provider_api="claude_cli",
        quantization="unknown",
        context_length=1_000_000,
        max_completion_tokens=128_000,
        # Descriptive only — `assert_params_supported` is OpenRouter machinery and never
        # runs here, and the CLI takes flags rather than a body. What may be sent is
        # enforced by `ClaudeCLIClient.build_argv`, which cannot emit a sampling
        # parameter because no flag for one exists.
        supported_parameters=frozenset({"model", "effort", "system-prompt", "json-schema"}),
        sub_conditions=_claude_cli_subs(),
        probe_arms=("effort_low",),
        default_sub="effort_high",
        # Live-verified on this machine 2026-08-14 against CLI 2.1.195: model pinning,
        # --effort, thinking-block presence, schema-constrained in-enum verdicts, the
        # ~330-token harness floor, and the 59,496-char stdin path.
        verified_utc="2026-08-14",
        # None = no sampling parameter is sent, because none can be. The CLI exposes
        # no temperature/top_p/top_k/seed flag at all, so the protocol's determinism is
        # unavailable here for a second, independent reason on top of the model's own.
        temperature=None,
        top_p=None,
        # Zero because the marginal price of a call is zero: a Claude Max
        # subscription is a flat monthly fee and these calls add nothing to it. That
        # makes `is_free` True and `assert_free` let the run through without
        # --allow-paid, which is the correct reading of "the run must cost
        # nothing" — the rule is about spend, and there is none.
        # It is not free of *usage*: calls consume the subscription's rolling limits,
        # and the CLI reports a list-price equivalent in `total_cost_usd` which the
        # client accumulates for the manifest. That figure is what the same work would
        # have cost on the API; it is not billed.
        price_in_per_m=0.0,
        price_out_per_m=0.0,
        # Not the protocol's forced `submit_verdict`. The CLI delivers `--json-schema` output
        # through a tool it names `StructuredOutput`; the parser is told that name
        # rather than being handed a renamed block.
        verdict_tool_name="StructuredOutput",
        reasoning_metadata="adaptive thinking is the model default and cannot be "
                           "disabled through the CLI; depth is set by --effort "
                           "(low|medium|high|xhigh|max). Thinking BLOCKS are returned "
                           "but their text is empty — Sonnet 5 defaults to "
                           'display: "omitted" and the CLI exposes no knob, so '
                           "reasoning_chars is 0 on every item",
        notes="AGENT HARNESS, NOT A BARE MODEL CALL — mind this before reading any "
              "table from this route. Four guarantees of the standard request do not survive: (1) ~330 "
              "tokens of Claude Code context ride along on every prompt and cannot "
              "be removed while keeping subscription auth (--bare would strip them but "
              "switches auth to ANTHROPIC_API_KEY), so prompt_sha256 hashes OUR prompt, "
              "not the whole prompt — this is the WEAKEST of the four reasons, since "
              "our own prompt is ~50-55% of what the model sees; (2) no forced "
              "tool_choice — structure comes from "
              "--json-schema, an equivalent guarantee by a different mechanism; (3) no "
              "max_tokens flag, so SubCondition.max_tokens is descriptive; (4) thinking "
              "text is never returned. A small claude-haiku-4-5 side-call also runs per "
              "invocation and its tokens scale with the payload, so a second model sees "
              "the item text — which bears on, and does NOT resolve, the open TRIVIA+ "
              "(CC BY-NC-ND) licence question. Results are NOT directly comparable to "
              "the Nemotron arms, which ran a clean request.",
    ),
    "claude-opus-5-cc": ModelSpec(
        key="claude-opus-5-cc",
        # A detector call past 10 min is skipped as missing data. The slowest
        # normal Claude detector answer on record is 233 s.
        item_time_limit_s=600.0,
        # Passed to `claude --model`. The full id, never the `opus` alias — the same
        # trap as for `sonnet` (which resolved to claude-sonnet-4-6). Verified
        # live 2026-08-15: `--model claude-opus-5` reports `claude-opus-5` in the CLI's
        # own `modelUsage` breakdown, so the id pins as written.
        model_id="claude-opus-5",
        provider_tag="claude-code-cli",
        provider_display="Claude Code (subscription)",
        provider_api="claude_cli",
        quantization="unknown",
        context_length=1_000_000,
        max_completion_tokens=128_000,
        # Descriptive only — see the claude-sonnet-5-cc entry. The CLI takes flags, not
        # a body, and `ClaudeCLIClient.build_argv` is what actually bounds this.
        supported_parameters=frozenset({"model", "effort", "system-prompt", "json-schema"}),
        # Identical arm set to claude-sonnet-5-cc, from the same factory rather than a
        # copy. That is deliberate: the whole point of this entry is a model swap with
        # the arm held constant, so `effort_high` here must mean byte-for-byte what
        # `effort_high` means there. A forked copy could drift and would silently turn a
        # model comparison into a model-and-arm comparison.
        sub_conditions=_claude_cli_subs(),
        probe_arms=("effort_low",),
        default_sub="effort_high",
        # What this date covers, exactly: the CLI serves `claude-opus-5` under that id
        # (live, 2026-08-15). The per-arm behaviour — thinking blocks present, --effort
        # accepted at each rung, in-enum schema-constrained verdicts — inherits from the
        # claude-sonnet-5-cc verification of 2026-08-14 plus the --limit 1 harness probe
        # run before this entry's first real run. It is not an independent full probe of
        # every rung on this model; say so in any table that leans on a rung other than
        # effort_high.
        verified_utc="2026-08-15",
        # None for the same two reasons as the Sonnet CC route: the CLI exposes no
        # sampling flag at all, and Opus 5 rejects temperature/top_p/top_k on the API
        # anyway. Decoding here is sampled and unseeded — the sampled-decoding caveat
        # applies in full.
        temperature=None,
        top_p=None,
        # Zero for the reason the Sonnet CC entry documents: the marginal price
        # of a call on a flat monthly subscription is zero, so `assert_free` lets it
        # through without --allow-paid. Usage is not free — and Opus draws on the
        # rolling window materially faster than Sonnet (list-rate $5/$25 per MTok against
        # Sonnet 5's $2/$10), so running out of the usage window is likelier here, not less.
        price_in_per_m=0.0,
        price_out_per_m=0.0,
        verdict_tool_name="StructuredOutput",
        reasoning_metadata="adaptive thinking is the model default on Opus 5 (omitting "
                           "the thinking parameter runs ADAPTIVE, not off) and cannot be "
                           "disabled through the CLI, which exposes no thinking flag; "
                           "depth is set by --effort (low|medium|high|xhigh|max), "
                           "defaulting to high on Claude Code when unset. Raw chain of "
                           "thought is never returned on Opus 5 and display defaults to "
                           '"omitted", so thinking BLOCKS arrive but reasoning_chars is 0 '
                           "on every item — the same measurement limit as the Sonnet CC "
                           "route. On the API, thinking:disabled is "
                           "rejected above effort high; unreachable here because nothing "
                           "can disable thinking on this route at all.",
        notes="AGENT HARNESS, NOT A BARE MODEL CALL — every caveat on the "
              "claude-sonnet-5-cc entry applies here unchanged, because it is the same "
              "route with a different --model: harness prompt residue, --json-schema "
              "instead of a forced tool_choice, no max_tokens flag, and no thinking "
              "text. Results are NOT directly comparable to the Nemotron arms. "
              "⭐ They ARE comparable to claude-sonnet-5-cc on the same arm — same "
              "route, same harness, same arm factory, same prompt — which is the one "
              "comparison this entry exists to make. "
              "⚠️ FIRST USE (2026-08-15) was a deliberately BIASED item set"
              ": the 234 items claude-sonnet-5-cc/effort_high got wrong. "
              "Sonnet scores 0/234 there BY CONSTRUCTION, so a raw score from that run "
              "is an error-RECOVERY rate and must never be reported as 'Opus beats "
              "Sonnet'; the balanced 100/100/100 pilot design is also destroyed on that "
              "subset, so --balanced tables, T11's baseline and the cluster "
              "bootstrap do not apply to it.",
    ),
    # Sonnet 5.5 on the same subscription route. It is
    # `claude-sonnet-5-cc` with a different --model, exactly as `claude-opus-5-cc` is,
    # and its arms come from the same factory, so `effort_high` sends the same flag here
    # as there.
    "claude-sonnet-5-5-cc": ModelSpec(
        key="claude-sonnet-5-5-cc",
        # Reads pictures sent in a request (live probe).
        accepts_images=True,
        # A detector call past 10 min is skipped as missing data. The slowest
        # normal Claude detector answer on record is 233 s.
        item_time_limit_s=600.0,
        # Passed to `claude --model`. The full id, never an alias (the `sonnet` alias
        # resolved to claude-sonnet-4-6).
        # Note: the served-model check is a prefix test. This id is the longer one, so a CLI
        # that fell back to `claude-sonnet-5` fails it. The reverse is not caught: a
        # `claude-sonnet-5-cc` run served by Sonnet 5.5 would pass, because
        # `claude-sonnet-5-5` starts with `claude-sonnet-5`.
        model_id="claude-sonnet-5-5",
        provider_tag="claude-code-cli",
        provider_display="Claude Code (subscription)",
        provider_api="claude_cli",
        quantization="unknown",
        # 1M context / 128K output, the same as Sonnet 5 — from the Claude API reference
        # (cached 2026-09-25), not re-derived from the Models API.
        context_length=1_000_000,
        max_completion_tokens=128_000,
        # Descriptive only — see the claude-sonnet-5-cc entry.
        supported_parameters=frozenset({"model", "effort", "system-prompt", "json-schema"}),
        sub_conditions=_claude_cli_subs(),
        probe_arms=("effort_low",),
        default_sub="effort_high",
        # What this date covers: the CLI serves `claude-sonnet-5-5` under that id and
        # `effort_high` returns an in-enum verdict end to end, on a one-item probe
        # (2026-09-28). Since then `effort_xhigh` has one too, under condition AR
        # (20260930T141735Z, 2026-09-30: complete audit record, one submission, no
        # agent-loop resubmission). The other three rungs are not independently probed on
        # this model. "Sonnet" means this entry for new runs.
        verified_utc="2026-09-28",
        # None: the CLI exposes no sampling flag, and Sonnet 5.5 rejects non-default
        # sampling on the API anyway. Sampled and unseeded — the sampled-decoding caveat applies.
        temperature=None,
        top_p=None,
        # Zero for the reason the Sonnet CC entry documents: no marginal spend on
        # a flat subscription. Usage is not free; list price is $2/$10 per MTok, the same
        # as Sonnet 5.
        price_in_per_m=0.0,
        price_out_per_m=0.0,
        verdict_tool_name="StructuredOutput",
        reasoning_metadata="adaptive thinking is the default on Sonnet 5.5 and cannot be "
                           "disabled through the CLI (on the API thinking:disabled is a "
                           "400 and between_tools is the only off-mode; the CLI exposes "
                           "neither); depth is set by --effort (low|medium|high|xhigh|"
                           "max), default high. ⚠️ The effort levels are RECALIBRATED "
                           "from Sonnet 5, so effort_high here is the same flag, not the "
                           "same depth. display defaults to \"omitted\", so thinking "
                           "BLOCKS arrive with empty text and reasoning_chars is 0 "
                           "on every item. Source: Claude API reference cached 2026-09-25",
        notes="AGENT HARNESS, NOT A BARE MODEL CALL — every caveat on the "
              "claude-sonnet-5-cc entry applies unchanged: same route, different "
              "--model. Results are NOT comparable to the Nemotron arms. They are "
              "comparable to claude-sonnet-5-cc on the same arm name — same route, "
              "harness, arm factory and prompt — with one difference the arm name "
              "hides: Sonnet 5.5's effort levels are recalibrated, so a Sonnet 5 vs 5.5 "
              "contrast at effort_high varies the model AND the effort calibration "
              "together. FIRST USE (2026-09-28): the mirrored pilot, condition A, "
              "effort_high.",
    ),
    # Opus 5.5 on the same subscription route, as a raw judge. "Opus" means this entry
    # for new runs. It is
    # `claude-opus-5-cc` with a different --model, and its arms come from the same factory,
    # so `effort_high` sends the same flag here as on every other Claude entry.
    "claude-opus-5-5-cc": ModelSpec(
        key="claude-opus-5-5-cc",
        # Reads pictures sent in a request (live probe).
        accepts_images=True,
        # A detector call past 10 min is skipped as missing data.
        item_time_limit_s=600.0,
        # Passed to `claude --model`. The full id, never an alias (the `sonnet` alias
        # resolved to claude-sonnet-4-6).
        # Note: the served-model check is a prefix test: a CLI that fell back to
        # `claude-opus-5` fails it, but a `claude-opus-5-cc` run served by Opus 5.5 would
        # pass, because `claude-opus-5-5` starts with `claude-opus-5`.
        model_id="claude-opus-5-5",
        provider_tag="claude-code-cli",
        provider_display="Claude Code (subscription)",
        provider_api="claude_cli",
        quantization="unknown",
        # Assumed equal to Opus 5 and Sonnet 5.5 (1M context, 128K output), not looked
        # up for Opus 5.5. Descriptive only on this route: the CLI has no max_tokens flag.
        context_length=1_000_000,
        max_completion_tokens=128_000,
        # Descriptive only — see the claude-sonnet-5-cc entry.
        supported_parameters=frozenset({"model", "effort", "system-prompt", "json-schema"}),
        sub_conditions=_claude_cli_subs(),
        probe_arms=("effort_low",),
        default_sub="effort_high",
        # Needs Claude Code CLI >= 2.1.280. The first one-item probe (20261001T162012Z)
        # was refused by CLI 2.1.195 before any model call: "Claude Code 2.1.195 does not
        # support this model; version 2.1.280 or newer is required". After `claude update`
        # to 2.1.286 the re-probe (20261001T162543Z) served `claude-opus-5-5` an in-enum
        # verdict at `effort_high`: 1 call, 0 retries, side_model_tokens 0. That is what
        # this date covers; the other four rungs are not independently probed.
        verified_utc="2026-10-01",
        # None: the CLI exposes no sampling flag. Sampled and unseeded — the sampled-decoding
        # caveat applies.
        temperature=None,
        top_p=None,
        # Zero for the reason the Sonnet CC entry documents: no marginal spend on a
        # flat subscription. Usage is not free, and an Opus model draws on the rolling
        # window faster than a Sonnet one, so running out of the window is likelier, not less.
        price_in_per_m=0.0,
        price_out_per_m=0.0,
        verdict_tool_name="StructuredOutput",
        reasoning_metadata="adaptive thinking cannot be disabled through the CLI, which "
                           "exposes no thinking flag; depth is set by --effort "
                           "(low|medium|high|xhigh|max), default high. ⚠️ Whether Opus "
                           "5.5's effort levels are recalibrated from Opus 5 (as Sonnet "
                           "5.5's are from Sonnet 5) is NOT checked: same flag, not "
                           "necessarily the same depth. Thinking BLOCKS arrive with empty "
                           "text, so reasoning_chars is 0.",
        notes="AGENT HARNESS, NOT A BARE MODEL CALL — every caveat on the "
              "claude-sonnet-5-cc entry applies unchanged: same route, different "
              "--model. Results are NOT comparable to the Nemotron arms. They are "
              "comparable to the other claude-*-cc entries on the same arm name — same "
              "route, harness, arm factory and prompt. FIRST USE (2026-10-01): the "
              "mirrored pilot, condition A, effort_high.",
    ),
    "gemma-free": ModelSpec(
        key="gemma-free",
        model_id="google/gemma-4-31b-it:free",
        provider_tag="google-ai-studio",
        provider_display="Google AI Studio",
        quantization="unknown",
        context_length=262_144,
        max_completion_tokens=32_768,
        supported_parameters=frozenset({
            "include_reasoning", "max_tokens", "reasoning", "response_format",
            "seed", "temperature", "tool_choice", "tools", "top_p",
        }),
        sub_conditions=_gemma_subs(ceiling=32_768),
        probe_arms=_GEMMA_PROBE_ARMS,
        default_sub="thinking_on",
        verified_utc=_VERIFIED,
        reasoning_metadata='{"mandatory": false, "default_enabled": false} — no '
                           "supported_efforts, no supports_max_tokens",
        notes="Single endpoint, no failover. Quantization `unknown`, so the standing "
              "caveat stays alive. `data_collection: deny` leaves zero providers "
              "(retainsPrompts=true, 55 days).",
    ),
    "gemma-coreweave": ModelSpec(
        key="gemma-coreweave",
        model_id="google/gemma-4-31b-it",
        # The tag pins the quantization as well as the provider. `["CoreWeave"]` alone
        # would not, and CoreWeave is not the only bf16 route.
        provider_tag="coreweave/bf16",
        provider_display="CoreWeave",
        quantization="bf16",
        context_length=262_144,
        max_completion_tokens=262_144,
        supported_parameters=frozenset({
            "frequency_penalty", "include_reasoning", "logprobs", "max_tokens",
            "presence_penalty", "reasoning", "repetition_penalty", "response_format",
            "seed", "stop", "structured_outputs", "temperature", "tool_choice",
            "tools", "top_k", "top_logprobs", "top_p",
        }),
        sub_conditions=_gemma_subs(ceiling=262_144),
        probe_arms=_GEMMA_PROBE_ARMS,
        default_sub="thinking_on",
        verified_utc=_VERIFIED,
        price_in_per_m=0.10,
        price_out_per_m=0.34,
        reasoning_metadata='{"mandatory": false, "default_enabled": false} — no '
                           "supported_efforts, no supports_max_tokens",
        notes="bf16, so quantization is pinned rather than `unknown` — the one thing "
              "the free endpoint cannot offer. No daily request cap. Also exposes "
              "logprobs/top_logprobs, which would turn `it said NEI` into a "
              "calibration curve; not used yet, and using them is a spec change.",
    ),
    # Xiaomi MiMo-V2.6-Pro — see the block above `_mimo_subs` for why
    # thinking is a boolean here and why DeepInfra is the host.
    "mimo-v2-6-pro": ModelSpec(
        key="mimo-v2-6-pro",
        # Reads pictures sent as image_url parts on DeepInfra (live probe).
        accepts_images=True,
        # DeepInfra takes at most 4 pictures per request; more go on 4 sheets (sheets are
        # used for MiMo only). A sheet over 8.0 million pixels is refused.
        max_images_per_request=4,
        max_image_pixels=8_000_000,
        model_id="xiaomi/mimo-v2.6-pro",
        # The tag pins the quantization as well as the host, like `coreweave/bf16`.
        # No quantization-suffixed tag had been sent before this entry
        # (`gemma-coreweave` is refused as billed), so its first call is also the test
        # that `provider.order` accepts `deepinfra/fp8`.
        provider_tag="deepinfra/fp8",
        provider_display="DeepInfra",
        quantization="fp8",
        context_length=1_048_576,
        max_completion_tokens=943_718,
        supported_parameters=frozenset({
            "frequency_penalty", "include_reasoning", "logit_bias", "max_tokens",
            "min_p", "presence_penalty", "reasoning", "repetition_penalty", "seed",
            "stop", "temperature", "tool_choice", "tools", "top_k", "top_p",
            # Declared by this endpoint, and still never sent — _POLICY_BANNED.
            "response_format", "structured_outputs",
        }),
        sub_conditions=_mimo_subs(),
        probe_arms=_MIMO_PROBE_ARMS,
        default_sub="direct",
        verified_utc=_VERIFIED_MIMO,
        # The protocol's greedy decoding, kept. Xiaomi recommends 1.0 / 0.95 (model card,
        # generation_config.json, OpenRouter's `default_parameters`) and its own API
        # forces them in thinking mode; not adopted here, for the reasons given on
        # `nemotron-super` (seed ignored, verdicts flip, intervals too narrow).
        temperature=0.0,
        top_p=1.0,
        # Billed — DeepInfra's live price, 2026-09-28. `assert_free` refuses this entry
        # without --allow-paid, and every paid use needs an explicit spending cap.
        price_in_per_m=0.43,
        price_out_per_m=0.87,
        # Up to 50 workers, above the OpenRouter route's
        # 4. That cap guards NVIDIA's ~32 free slots shared with every user; this
        # is a paid DeepInfra endpoint, outside that pool and outside the free 20 req/min
        # limit. More workers finish sooner; they do not add calls or cost. 20 suits a
        # 600-statement plain run, whose slowest answers set its end; 50 is for long-answer
        # arms (AR) and full-arm runs. Untested at 50 against DeepInfra's limit.
        max_workers=50,
        # A congested request gives up after 10 minutes without a break, not after 60
        # attempts. The 60 attempts lasted ~10 min at run 1's 9.6 s spacing but
        # only ~4.5 min at 20 workers — shorter than run 1's slow spells of up to 6 min.
        congestion_patience_s=600.0,
        # A detector call past 10 min is skipped as missing data: MiMo's slowest
        # normal answers took 4-6 min, and statement #294 took 12 in run 3.
        item_time_limit_s=600.0,
        reasoning_metadata='{"mandatory": false} — no supported_efforts, no '
                           "supports_max_tokens, no default_enabled. Xiaomi documents "
                           "thinking.type enabled|disabled, default enabled, and no "
                           "effort level or budget",
        notes="Xiaomi's flagship, 'over 1T parameters' (OpenRouter description), open "
              "weights (XiaomiMiMo/MiMo-V2.6-Pro-RL), released 2026-09-21. Served here by "
              "DeepInfra at fp8 — a third-party host, not Xiaomi's own endpoint, which "
              "cannot take the forced tool call or a seed. ⚠️ Xiaomi recommends "
              "temperature 1.0 / top_p 0.95 and forces them in thinking mode on its own "
              "API; this entry stays greedy, and on DeepInfra two separate thinking calls "
              "returned byte-identical reasoning on 2/2 items (n=2, not a flip rate). "
              "Arms: `direct` (off) and `thinking_on` — there is no effort level or "
              "budget to sweep. ⛔ PAID: never run without --allow-paid "
              "and an explicit cap (2026-09-28 setup checks: $1). TRIVIA+ is "
              "NOT cleared for this provider.",
    ),
    # Sonnet 5.5 on the Anthropic API with an API key — see the block above
    # `_claude_api_55_subs`. A separate key from `claude-sonnet-5-5-cc`: the CLI route sends the
    # harness residue and --json-schema, this one a bare Messages request, so the two must never
    # share a cache key, a table or a sentence in a write-up.
    "claude-sonnet-5-5-api": ModelSpec(
        key="claude-sonnet-5-5-api",
        model_id="claude-sonnet-5-5",
        provider_tag="anthropic",
        provider_display="Anthropic",
        provider_api="anthropic",
        answer_channel="structured_output",
        # Reads pictures (the picture probe was on the CLI route; same model). Every CAP paper's
        # pictures fit the API's limits as sent: at most 27 per paper, none over 1,934 px on its
        # long side, about 5 MB per request (measured 2026-10-15).
        accepts_images=True,
        quantization="unknown",
        context_length=1_000_000,
        max_completion_tokens=128_000,
        # Descriptive only: `assert_params_supported` is OpenRouter machinery. What the request
        # may carry is decided by `AnthropicClient`, which cannot emit a sampling parameter.
        supported_parameters=frozenset({"max_tokens", "thinking", "output_config"}),
        sub_conditions=_claude_api_55_subs(),
        probe_arms=("effort_low",),
        default_sub="effort_high",
        # From documentation (the Claude API reference, cached 2026-09-25, read 2026-10-15),
        # not from a live call.
        verified_utc="2026-10-15",
        # None = send no sampling parameter: Sonnet 5.5 returns a 400 for a non-default
        # temperature/top_p/top_k and has no seed. Sampled and unseeded — the sampled-decoding
        # caveat applies.
        temperature=None,
        top_p=None,
        # Billed. List prices: $2 / $10 per M; cache reads $0.10 (0.05x input); 5-minute cache writes
        # $2.50, 1-hour $4.00. `assert_free` refuses this entry without --allow-paid.
        # Note: the Claude API reference cached on 2026-09-25 gives cache reads as $0.20, but
        # Anthropic's pricing page and OpenRouter both list $0.10 (read 2026-10-17).
        price_in_per_m=2.00,
        price_out_per_m=10.00,
        price_cache_read_per_m=0.10,
        price_cache_write_per_m=2.50,
        price_cache_write_1h_per_m=4.00,
        # 50 workers. Per-minute rate limits are the account's; a 429 pauses
        # every worker until the time the API names (src/api_limits.RateGate).
        max_workers=50,
        # 8 minutes, below the CLI routes' 10: a call still unanswered then is cut
        # and recorded as missing data, so a stuck call stops costing money. Measured over
        # 96,040 cached calls: Sonnet 5.5's slowest took 45 s, Opus 5.5's 22 s.
        item_time_limit_s=480.0,
        reasoning_metadata="adaptive thinking is always on: {type: disabled} is a 400 (the only "
                           "off-mode is between_tools, effort high or below — not registered); "
                           "depth via output_config.effort low|medium|high|xhigh|max, default "
                           "high, RECALIBRATED from Sonnet 5. display: summarized returns a "
                           "summary of the thinking, never the raw chain. Forced "
                           "tool_choice is a 400 — hence answer_channel structured_output",
        notes="Direct Anthropic API, API key, never OpenRouter and never the CLI. NOT comparable "
              "byte-for-byte with the claude-sonnet-5-5-cc runs: those carried ~330 tokens of "
              "Claude Code harness residue and got their structure from --json-schema; this "
              "route sends the bare prompt and gets its structure from output_config.format. "
              "Same model, same prompt files, same effort names. No refusal fallback is "
              "requested: an answer written by another model would be a defect.",
    ),
    # Opus 5.5 on the Anthropic API — the final grid's plain-Opus configuration, by API key.
    "claude-opus-5-5-api": ModelSpec(
        key="claude-opus-5-5-api",
        model_id="claude-opus-5-5",
        provider_tag="anthropic",
        provider_display="Anthropic",
        provider_api="anthropic",
        answer_channel="structured_output",
        accepts_images=True,
        quantization="unknown",
        context_length=1_000_000,
        max_completion_tokens=128_000,
        supported_parameters=frozenset({"max_tokens", "thinking", "output_config"}),
        # The same factory as Sonnet 5.5's, so `effort_high` sends the same payload on both.
        sub_conditions=_claude_api_55_subs(),
        probe_arms=("effort_low",),
        default_sub="effort_high",
        verified_utc="2026-10-15",
        temperature=None,
        top_p=None,
        # Billed. List prices: $4 / $20 per M; cache reads $0.20 (0.05x input); 5-minute
        # cache writes $5.00, 1-hour $8.00.
        price_in_per_m=4.00,
        price_out_per_m=20.00,
        price_cache_read_per_m=0.20,
        price_cache_write_per_m=5.00,
        price_cache_write_1h_per_m=8.00,
        max_workers=50,
        item_time_limit_s=480.0,   # 8 minutes, as on claude-sonnet-5-5-api
        reasoning_metadata="thinking cannot be disabled ({type: disabled} and budget_tokens are "
                           "400s at every effort); depth via output_config.effort "
                           "low|medium|high|xhigh|max, API DEFAULT medium (one below Opus 5's "
                           "high) — every arm sends its effort explicitly. Forced tool_choice "
                           "is a 400 — hence answer_channel structured_output",
        notes="Direct Anthropic API, API key. Same caveats as claude-sonnet-5-5-api against the "
              "CLI runs (harness residue, --json-schema vs output_config.format).",
    ),
    # GPT-6 Luna on OpenAI's Responses API. The
    # Responses API, not Chat Completions: on Chat Completions this model calls a function only
    # with reasoning `none`.
    "gpt-6-luna": ModelSpec(
        key="gpt-6-luna",
        model_id="gpt-6-luna",
        provider_tag="openai",
        provider_display="OpenAI",
        provider_api="openai",
        # Structured output, not the protocol's forced tool call. Measured live:
        # under the forced call this model skipped reasoning altogether on some calls (every call at
        # effort low, 2 of 20 at medium, 1 of 20 at high); with the schema in `text.format` (strict)
        # on 0 of 40 at medium and high in that comparison, 1 of 74 across every check. No tool is
        # sent; the client turns the JSON reply back
        # into a function call named after the tool, so every reader is unchanged.
        answer_channel="structured_output",
        # Text and image input (OpenAI's model page). Pictures go as `input_image` parts.
        accepts_images=True,
        quantization="unknown",
        # 1,050,000 context, of which at most 922,000 input; 128,000 output.
        context_length=1_050_000,
        max_completion_tokens=128_000,
        # Descriptive: what `OpenAIClient` sends. Never temperature/top_p/seed. `text` carries the
        # structured-output format; `tools` / `tool_choice` only on the forced channel.
        supported_parameters=frozenset({
            "instructions", "input", "tools", "tool_choice", "parallel_tool_calls", "text",
            "reasoning", "max_output_tokens", "store", "prompt_cache_key",
            "prompt_cache_options",
        }),
        sub_conditions=_openai_reasoning_subs(),
        # The thinking arm probed is medium, the lowest effort any configuration of the
        # final grid uses. At `low` this model skips reasoning under any answer format (forced call,
        # structured output or an offered tool: 0 of 6 calls reasoned, against ~150 tokens without
        # a format), so a probe there fails whatever the channel and says nothing about the runs.
        probe_arms=("direct", "effort_medium"),
        default_sub="effort_high",
        # Live 2026-10-29/30 (the key check, the reasoning probe, the answer-format measurements); the limits
        # and prices are still OpenAI's model page and changelog, read 2026-10-15.
        verified_utc="2026-10-30",
        # None = send no sampling parameter. OpenAI documents none for this model, and its
        # reasoning siblings refuse a custom temperature/top_p; there is no seed on Responses.
        # Sampled and unseeded — the sampled-decoding caveat applies.
        temperature=None,
        top_p=None,
        # Billed. List prices: $0.10 / $0.50 per M; cached input $0.01; cache writes $0.125
        # (1.25x input); a request over 272K input tokens bills 2x input and 1.5x output.
        price_in_per_m=0.10,
        price_out_per_m=0.50,
        price_cache_read_per_m=0.01,
        price_cache_write_per_m=0.125,
        long_context_threshold_tokens=272_000,
        long_context_input_multiplier=2.0,
        long_context_output_multiplier=1.5,
        max_workers=50,
        item_time_limit_s=480.0,   # 8 minutes, as on claude-sonnet-5-5-api
        reasoning_metadata="Responses API reasoning.effort none|low|medium|high|xhigh|max, "
                           "default medium. usage.output_tokens_details.reasoning_tokens counts "
                           "reasoning; the reasoning itself is never returned (summaries only "
                           "on request, not requested here)",
        notes="OpenAI Responses API with an API key (OPENAI_API_KEY), never OpenRouter. "
              "store=false. Knowledge cutoff 2026-05-18 per OpenAI. Measured: "
              "the forced tool call sometimes switched reasoning off (always at effort low), so "
              "the answer comes through structured output (text.format, strict). "
              "TRIVIA+ cleared for OpenAI on 2026-10-15, to run the final "
              "matched benchmark through this key (transmission, not redistribution).",
    ),
}


def available_models() -> list[str]:
    return sorted(MODELS)


def free_models() -> list[str]:
    """Models that bill nothing — the only ones runnable without an explicit opt-in."""
    return sorted(k for k, spec in MODELS.items() if spec.is_free)


def get_model(key: str) -> ModelSpec:
    if key not in MODELS:
        raise KeyError(
            f"unknown model {key!r}. Available: {available_models()}. "
            f"Add one here rather than passing a bare model id — the registry is what "
            f"carries the endpoint's capability set and its sub-conditions."
        )
    return MODELS[key]


def resolve(model_key: str, sub_condition: str) -> tuple[ModelSpec, SubCondition]:
    spec = get_model(model_key)
    return spec, spec.sub(sub_condition)


# --------------------------------------------------------------------------------------
# CLI — re-derive the registry from the live API rather than trusting what is written
# above. Standing rule: never quote a live API fact from a document, including this one.
# --------------------------------------------------------------------------------------

_ENDPOINTS_URL: Final[str] = "https://openrouter.ai/api/v1/models/{model_id}/endpoints"
_MODELS_URL: Final[str] = "https://openrouter.ai/api/v1/models"


def refresh(spec: ModelSpec, *, timeout: float = 30.0) -> list[str]:
    """Compare the registry against the live endpoint. Returns a list of drifts."""
    import requests

    if spec.provider_api != "openrouter":
        # The drift check above is OpenRouter machinery. The Anthropic analogue is
        # `client.models.retrieve(spec.model_id)` (max_input_tokens, max_tokens, a
        # `capabilities` dict with bracket access) — it needs an API key, so this is
        # reported rather than silently skipped.
        return [
            f"{spec.key}: NOT CHECKED — provider_api={spec.provider_api!r} has no "
            f"OpenRouter endpoint to compare against. Once {spec.key}'s API key "
            f"exists, re-derive with client.models.retrieve({spec.model_id!r}) "
            f"first; registry snapshot is from documentation "
            f"dated {spec.verified_utc}."
        ]

    drifts: list[str] = []
    response = requests.get(
        _ENDPOINTS_URL.format(model_id=spec.model_id), timeout=timeout
    )
    response.raise_for_status()
    endpoints = response.json().get("data", {}).get("endpoints", [])
    match = [e for e in endpoints if e.get("tag") == spec.provider_tag]
    if not match:
        tags = sorted(e.get("tag", "?") for e in endpoints)
        return [
            f"{spec.key}: provider tag {spec.provider_tag!r} is GONE from "
            f"{spec.model_id}. Live tags: {tags}"
        ]
    live = match[0]

    live_params = frozenset(live.get("supported_parameters", []))
    if live_params != spec.supported_parameters:
        added = sorted(live_params - spec.supported_parameters)
        removed = sorted(spec.supported_parameters - live_params)
        drifts.append(
            f"{spec.key}: supported_parameters drifted "
            f"(added={added or 'none'}, REMOVED={removed or 'none'})"
        )
    for attr, live_key in (
        ("quantization", "quantization"),
        ("context_length", "context_length"),
        ("max_completion_tokens", "max_completion_tokens"),
    ):
        want, got = getattr(spec, attr), live.get(live_key)
        if want != got:
            drifts.append(f"{spec.key}: {attr} registry={want!r} live={got!r}")
    if live.get("status") != 0:
        drifts.append(
            f"{spec.key}: endpoint status is {live.get('status')} (0 is healthy); "
            f"uptime_last_1d={live.get('uptime_last_1d')}"
        )
    if live.get("provider_name") != spec.provider_display:
        drifts.append(
            f"{spec.key}: provider_display registry={spec.provider_display!r} "
            f"live={live.get('provider_name')!r} — the provider-constancy assertion compares "
            f"against this"
        )
    return drifts


def _main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--model", default=None, choices=available_models())
    parser.add_argument("--refresh", action="store_true",
                        help="re-derive endpoint facts from the live API and report drift")
    args = parser.parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(name)s: %(message)s")

    specs = [get_model(args.model)] if args.model else [MODELS[k] for k in available_models()]

    for spec in specs:
        print("=" * 78)
        print(f"{spec.key}  —  {spec.model_id}")
        print("=" * 78)
        print(f"  provider tag     : {spec.provider_tag}  (reports as "
              f"{spec.provider_display!r})")
        print(f"  quantization     : {spec.quantization}")
        print(f"  context / maxout : {spec.context_length:,} / "
              f"{spec.max_completion_tokens:,}")
        print(f"  price $/M        : {spec.price_in_per_m} in, {spec.price_out_per_m} out")
        print(f"  reasoning meta   : {spec.reasoning_metadata}")
        print(f"  verified live    : {spec.verified_utc}")
        print(f"  sub-conditions   :")
        for name in sorted(spec.sub_conditions):
            sub = spec.sub_conditions[name]
            flag = "THINKING" if sub.thinking_enabled else "direct  "
            print(f"     {name:<24s} {flag}  {sub.describe()}")
            if not sub.allow_content_regex:
                print(f"     {'':<24s}           content-regex fallback DISABLED "
                      f"(thought text must never become a verdict)")
        print()

    if args.refresh:
        print("=" * 78)
        print("LIVE DRIFT CHECK")
        print("=" * 78)
        any_drift = False
        for spec in specs:
            try:
                drifts = refresh(spec)
            except Exception as exc:  # noqa: BLE001 — a network failure is a real answer
                print(f"  {spec.key}: could not check ({type(exc).__name__}: {exc})")
                any_drift = True
                continue
            if drifts:
                any_drift = True
                for drift in drifts:
                    print(f"  ⚠️  {drift}")
            else:
                print(f"  ✅ {spec.key}: registry matches the live endpoint")
        if any_drift:
            print("\nDrift is a finding, not a nuisance. Update the registry, bump "
                  "`verified_utc`, and record it.")
            return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(_main())
