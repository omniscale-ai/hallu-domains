"""The thinking probe — which thinking knob is actually live on this endpoint?

    python -m src.probe_thinking --model gemma-free --n 2      # cheap, settles the knob
    python -m src.probe_thinking --model gemma-free --n 20     # adds token statistics

**Run this before any sweep.** For a model whose thinking control is undocumented at
the gateway, every downstream number depends on whether thinking was on — and the only
honest way to know is to measure token counts, never to trust a default or a document.

Gemma 4's situation, as of 2026-08-05:

* OpenRouter's ``/models`` entry declares ``reasoning: {"mandatory": false,
  "default_enabled": false}`` with **no** ``supported_efforts`` and **no**
  ``supports_max_tokens``. Per OpenRouter's own spec those keys are omitted exactly when
  a model exposes no effort selection and no token-budget reasoning. So the control is a
  **boolean**, and the endpoint default is **off**.
* Three mechanisms could plausibly carry that boolean: OpenRouter's ``reasoning.enabled``,
  the ``<|think|>`` control token at the start of the system message (HF model card), and
  ``chat_template_kwargs.enable_thinking`` (the vLLM/SGLang path).

Which one reaches the model is an empirical question. Each arm below sends the *same*
items under a different mechanism; whichever raises ``reasoning_tokens`` above the
baseline is the live channel.

Two arms exist purely to settle claims that rested on weak single-source reports:
``probe_effort_high`` (do non-boolean effort levels 400?) and ``probe_reasoning_budget``
(is a thinking budget rejected, or silently ignored?). **The HTTP status code is the
result** in both cases, so a failure is recorded rather than raised.

**ClimateCheck items only, by default.** ClimateCheck is MIT. TRIVIA+ is CC BY-NC-ND
and the free endpoint's provider record says ``retainsPrompts: true`` for 55 days, so
sending TRIVIA+ rows through it is an open compliance question that a probe has no need
to prejudge. ``--benchmark`` can override once that question is answered.
"""

from __future__ import annotations

import argparse
import json
import logging
import sys
from collections import defaultdict
from dataclasses import asdict, dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Final

from src.artifacts import configure_console, keep_mac_awake, read_items, write_text_retry
from src.client import ClientError, DailyQuotaExhausted, FatalAPIError, OpenRouterClient
from src.hydrate import hydrate
from src.models import (
    MODELS, ModelSpec, PaidEndpointRefused, SubCondition, assert_free, available_models,
    get_model,
)
from src.parse import (
    count_thinking_blocks, extract_usage, finish_reason_of, has_tool_call, parse_response,
    reasoning_text, was_truncated,
)
from src.prompting import load_prompt_set

logger = logging.getLogger(__name__)

__all__ = ["ArmResult", "ProbeReport", "probe"]

RESULTS_DIR: Final[Path] = Path("results")

#: Where probe reports are written, under ``--results-dir``.
#:
#: **These are committed, and safely so.** A probe report carries only *aggregate*
#: statistics — `reasoning_tokens: {min, mean, p95, max}`, verdict counts, finish reasons,
#: a one-line conclusion. **No chain text, and no source text**, so no licence question
#: applies to them. They are not to be confused with
#: ``results/reasoning/reasoning_*.jsonl``, which are the actual traces and are gitignored.
PROBES_SUBDIR: Final[str] = "probes"

#: **The probe arms belong to the model, not to this module.** A hard-coded
#: Gemma-shaped list would make the probe resolve *nothing* on any other model
#: — `_resolve_arms` would warn once per missing arm and sweep an empty sweep, and with no
#: thinking arm resolved it would not even add the tools-off control. A diagnostic that
#: quietly measures nothing is the same failure class as a probe that reports a confident
#: null about a variable it never varied.
#:
#: :meth:`~src.models.ModelSpec.arms_for_probe` supplies them per model, deriving
#: every ``probe_*`` arm when a registry entry does not name them explicitly. Kept as a
#: module constant only so anything importing ``DEFAULT_ARMS`` still works.
ARMS_AUTO: Final[str] = "auto"
DEFAULT_ARMS: Final[tuple[str, ...]] = MODELS["gemma-free"].arms_for_probe()

#: **The control arm, and the reason this probe can be trusted at all.**
#:
#: Every arm above sends a *forced* tool call, because that is the protocol's contract.
#: That turned out to hold constant the variable that actually decided the
#: outcome: forcing the tool switches Gemma's thinking off entirely (238 reasoning tokens
#: → 0). So a probe without this control measured six settings of the wrong knob and
#: concluded *"this endpoint does not serve thinking"* — confidently, and wrongly.
#:
#: A probe that can observe only one value of the deciding variable will report a
#: confident null. So one arm is derived automatically from the first
#: thinking-enabled arm, identical in every respect except that **no tool is sent**.
#: Derived rather than registry-defined so it exists for *any* model without anyone
#: remembering to add it — the failure mode here is omission, and a default that must be
#: opted into is exactly the kind of thing that gets forgotten on the next model.
CONTROL_SUFFIX: Final[str] = "__no_tools"


def _resolve_arms(
    spec: ModelSpec, arms: tuple[str, ...]
) -> list[tuple[str, SubCondition]]:
    """Registry arms, plus the derived tools-off control, in run order.

    The control is derived from the **first thinking-enabled arm** and runs **first**, so
    that every later arm is read against a measured answer to *"can this endpoint think at
    all, absent a forced tool?"* rather than against an assumption. Without it, an
    endpoint that thinks fine but is silenced by forced `tool_choice` is indistinguishable
    from one that cannot think — and a probe without it reported the wrong one of those
    about Gemma. See :data:`CONTROL_SUFFIX`.

    If no requested arm asks for thinking, there is nothing to control for and none is
    added: an all-thinking-off probe cannot make that mistake.
    """
    resolved: list[tuple[str, SubCondition]] = []
    for name in arms:
        try:
            resolved.append((name, spec.sub(name)))
        except KeyError as exc:
            logger.warning("skipping %s: %s", name, exc)

    thinking = next((s for _, s in resolved if s.thinking_enabled and s.send_tools), None)
    if thinking is None:
        return resolved
    control = thinking.without_tools()
    if any(name == control.name for name, _ in resolved):
        return resolved
    logger.info(
        "adding derived tools-off control arm %s (from %s) — isolates 'forcing the tool' "
        "from 'the thinking request'", control.name, thinking.name,
    )
    return [(control.name, control), *resolved]


@dataclass
class ArmResult:
    """One configuration's outcome, aggregated over the probe items."""

    arm: str
    control: str
    request: str
    n_attempted: int = 0
    n_succeeded: int = 0
    #: Arm-level failure: a non-retryable HTTP status, or an exhausted retry budget.
    #: **This is a result, not a crash** — arms 3 and 6 exist to find out whether the
    #: endpoint rejects them, and the status code is the answer.
    errors: list[str] = field(default_factory=list)
    reasoning_tokens: list[int] = field(default_factory=list)
    #: Anthropic-route thinking-presence counts, one per response. The first-party API
    #: reports no reasoning-token field (thinking is folded into ``output_tokens``),
    #: so on that route ``reasoning_tokens`` stays empty — deliberately, because a
    #: probe that filled it with zeros would conclude "thinking off" from a field the
    #: API does not serve, a confident null from absent data. Presence there is
    #: thinking *blocks*; magnitude is ``completion_tokens`` against the `direct` arm.
    thinking_blocks: list[int] = field(default_factory=list)
    completion_tokens: list[int] = field(default_factory=list)
    prompt_tokens: list[int] = field(default_factory=list)
    reasoning_chars: list[int] = field(default_factory=list)
    elapsed_s: list[float] = field(default_factory=list)
    n_with_reasoning_field: int = 0
    n_tool_call: int = 0
    n_truncated: int = 0
    finish_reasons: dict[str, int] = field(default_factory=dict)
    verdicts: dict[str, int] = field(default_factory=dict)
    providers: list[str] = field(default_factory=list)

    @property
    def thinking_detected(self) -> bool:
        """The trustworthy signal, per route.

        OpenRouter: **billed reasoning tokens**. Not the presence of a ``reasoning``
        field (a provider may echo an empty one), and emphatically not the model's own
        say-so. Gemma's off chat template still appends an empty thought block "to
        suppress ghost thought channels" — a formatting artefact that looks like
        thinking and bills nothing.

        Anthropic: **thinking-block presence**. There is no reasoning-token field on
        that API, and with ``display: "omitted"`` the blocks carry empty text — but a
        block exists exactly when thinking happened, whatever the display setting, and
        it is server-emitted rather than model-claimed.
        """
        if self.reasoning_tokens and max(self.reasoning_tokens) > 0:
            return True
        return bool(self.thinking_blocks) and max(self.thinking_blocks) > 0

    def summary(self) -> dict[str, Any]:
        def stats(values: list[float]) -> dict[str, float] | None:
            if not values:
                return None
            ordered = sorted(values)
            p95 = ordered[min(len(ordered) - 1, int(round(0.95 * (len(ordered) - 1))))]
            return {
                "min": min(values), "mean": round(sum(values) / len(values), 1),
                "p95": p95, "max": max(values),
            }

        return {
            "arm": self.arm,
            "control": self.control,
            "request": self.request,
            "n_attempted": self.n_attempted,
            "n_succeeded": self.n_succeeded,
            "thinking_detected": self.thinking_detected,
            "reasoning_tokens": stats([float(v) for v in self.reasoning_tokens]),
            "thinking_blocks": stats([float(v) for v in self.thinking_blocks]),
            "completion_tokens": stats([float(v) for v in self.completion_tokens]),
            "prompt_tokens": stats([float(v) for v in self.prompt_tokens]),
            "elapsed_s": stats(self.elapsed_s),
            "n_with_reasoning_field": self.n_with_reasoning_field,
            "n_tool_call": self.n_tool_call,
            "n_truncated": self.n_truncated,
            "finish_reasons": self.finish_reasons,
            "verdicts": self.verdicts,
            "providers": sorted(set(self.providers)),
            "errors": self.errors[:5],
        }


@dataclass
class ProbeReport:
    model_key: str
    model_id: str
    provider_tag: str
    quantization: str
    started_utc: str
    n_items: int
    item_ids: list[str]
    prompt_sha256: str
    arms: list[dict[str, Any]] = field(default_factory=list)
    finished_utc: str | None = None
    conclusion: str = ""
    #: The direct API routes' billed usage (tokens and dollars, ``src.api_limits``), or
    #: ``None`` on every other route — and then left out of the written report, so a report
    #: from any other route is byte-identical to what it always was.
    api_usage: dict[str, Any] | None = None

    def write(self, results_dir: Path = RESULTS_DIR) -> Path:
        stamp = self.started_utc.replace(":", "").replace("-", "")[:15]
        # Reports go in their own subdirectory rather than loose in `results/`. The
        # filename is unchanged, so a report is still addressed by model and timestamp —
        # only where it sits moved. `write_text_retry` creates parents, but the directory
        # is named here so the path is one obvious constant rather than a side effect.
        target = (results_dir / PROBES_SUBDIR
                  / f"probe_thinking_{self.model_key}_{stamp}.json")
        data = asdict(self)
        if data.get("api_usage") is None:
            data.pop("api_usage", None)
        write_text_retry(target, json.dumps(data, indent=2, sort_keys=True) + "\n")
        return target


def _probe_items(
    items_path: Path, *, benchmark: str | None, n: int
) -> list[dict[str, Any]]:
    """``n`` items, spread over the gold classes so a probe is not all one label."""
    items = read_items(items_path)
    if benchmark:
        items = [i for i in items if i["benchmark"] == benchmark]
    if not items:
        raise SystemExit(f"no items in {items_path} for benchmark={benchmark!r}")

    by_class: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for item in sorted(items, key=lambda i: i["item_id"]):
        by_class[item["gold_3class"]].append(item)

    picked: list[dict[str, Any]] = []
    depth = 0
    keys = sorted(by_class)
    while len(picked) < n and any(depth < len(by_class[k]) for k in keys):
        for key in keys:
            if len(picked) >= n:
                break
            if depth < len(by_class[key]):
                picked.append(by_class[key][depth])
        depth += 1
    return picked


def probe(
    *,
    spec: ModelSpec,
    arms: tuple[str, ...],
    items: list[dict[str, Any]],
    condition: str,
    cache_dir: Path,
    fresh: bool,
    spend_guard: Any = None,
) -> ProbeReport:
    """The client comes from ``src.run._client_for``, the same dispatch every run uses, so the
    probe works on every route — the Anthropic and OpenAI APIs included — and a
    paid direct-API probe is held to ``spend_guard``, the cap ``_main`` builds from --max-usd."""
    from src.run import _client_for

    prompt_set = load_prompt_set(condition)
    hydrated = hydrate(items)
    client: OpenRouterClient = _client_for(spec, cache_dir=cache_dir, daily_budget=None,
                                           spend_guard=spend_guard)
    # Only the Anthropic API reports no reasoning-token count (thinking is folded into
    # output_tokens; presence is thinking blocks). OpenAI reports one, as OpenRouter does.
    anthropic_route = spec.provider_api == "anthropic"

    report = ProbeReport(
        model_key=spec.key,
        model_id=spec.model_id,
        provider_tag=spec.provider_tag,
        quantization=spec.quantization,
        started_utc=datetime.now(timezone.utc).isoformat(),
        n_items=len(hydrated),
        item_ids=[i["item_id"] for i in hydrated],
        prompt_sha256=prompt_set.prompt_sha256,
    )

    resolved = _resolve_arms(spec, arms)
    for arm_name, sub in resolved:

        result = ArmResult(arm=arm_name, control=sub.control, request=sub.describe())
        print(f"\n--- {arm_name} :: {sub.describe()}")

        for item in hydrated:
            messages = prompt_set.render(
                evidence=item["evidence"], candidate=item["candidate"],
                query=item["query"],
            )
            call_kwargs = dict(
                item_id=item["item_id"], messages=messages, prompt_condition=condition,
                sub_condition=arm_name, prompt_sha256=prompt_set.prompt_sha256,
                max_tokens=sub.max_tokens, reasoning=sub.reasoning,
                omit_reasoning=sub.reasoning is None,
                system_prefix=sub.system_prefix, extra_body=sub.extra_body or None,
                tool_choice=sub.tool_choice, send_tools=sub.send_tools,
            )
            # Anthropic-route arms carry their config on `thinking`/`output_config`;
            # absent on every OpenRouter arm, so those call sites are unchanged.
            if sub.thinking is not None or sub.output_config is not None or sub.streaming:
                call_kwargs.update(
                    thinking=sub.thinking, output_config=sub.output_config,
                    stream=sub.streaming,
                )
            if fresh:
                client.evict(
                    item_id=item["item_id"], prompt_condition=condition,
                    sub_condition=arm_name, prompt_sha256=prompt_set.prompt_sha256,
                    system_prefix=sub.system_prefix, tool_choice=sub.tool_choice,
                    send_tools=sub.send_tools,
                )
            result.n_attempted += 1
            try:
                call = client.call(**call_kwargs)
            except (DailyQuotaExhausted, FatalAPIError):
                # Whole-account conditions. Nothing else in the probe can succeed.
                raise
            except ClientError as exc:
                # Not a crash. Arms 3 and 6 exist precisely to discover whether the
                # endpoint rejects them, and the status code in this message is the
                # finding — two claims that rested on weak single-source reports rest on it.
                result.errors.append(str(exc)[:400])
                print("E", end="", flush=True)
                continue

            usage = extract_usage(call.body)
            chain = reasoning_text(call.body)
            parsed = parse_response(
                call.body, allow_content_regex=bool(sub.allow_content_regex)
            )

            result.n_succeeded += 1
            if anthropic_route:
                # Do not append a zero here. The Anthropic API has no reasoning-token
                # field — thinking is folded into output_tokens — and a zero would let
                # `thinking_detected` report a confident "off" from a field the API
                # does not serve. Presence on this route is thinking blocks (below);
                # magnitude is completion_tokens read against the `direct` arm.
                if usage.get("reasoning_tokens") is not None:
                    result.reasoning_tokens.append(int(usage["reasoning_tokens"]))
            else:
                result.reasoning_tokens.append(int(usage.get("reasoning_tokens") or 0))
            result.thinking_blocks.append(count_thinking_blocks(call.body))
            result.completion_tokens.append(int(usage.get("completion_tokens") or 0))
            result.prompt_tokens.append(int(usage.get("prompt_tokens") or 0))
            result.reasoning_chars.append(len(chain))
            result.elapsed_s.append(round(call.elapsed_s, 2))
            if chain:
                result.n_with_reasoning_field += 1
            # Shape-neutral reads: identical to the inline `choices[0]` reads on an
            # OpenAI-shaped body, and they also see an Anthropic body's tool_use block (the
            # structured-output answer included) and its stop_reason, which those reads missed.
            if has_tool_call(call.body):
                result.n_tool_call += 1
            if was_truncated(call.body):
                result.n_truncated += 1
            reason = str(finish_reason_of(call.body))
            result.finish_reasons[reason] = result.finish_reasons.get(reason, 0) + 1
            verdict = parsed.verdict or parsed.status
            result.verdicts[verdict] = result.verdicts.get(verdict, 0) + 1
            if isinstance(call.body.get("provider"), str):
                result.providers.append(call.body["provider"])
            print("c" if call.from_cache else ".", end="", flush=True)

        print()
        summary = result.summary()
        report.arms.append(summary)
        _print_arm(summary)

    report.finished_utc = datetime.now(timezone.utc).isoformat()
    report.conclusion = _conclude(report)
    if hasattr(client, "api_usage_report"):
        # Tokens and dollars only — aggregate, like everything else in the report.
        report.api_usage = client.api_usage_report()
    return report


def _print_arm(summary: dict[str, Any]) -> None:
    rt = summary["reasoning_tokens"]
    ct = summary["completion_tokens"]
    print(f"    succeeded {summary['n_succeeded']}/{summary['n_attempted']}"
          f"   tool_call {summary['n_tool_call']}"
          f"   truncated {summary['n_truncated']}"
          f"   finish={summary['finish_reasons']}")
    if rt:
        shape = (f"min={rt['min']:.0f} mean={rt['mean']:.0f} "
                 f"p95={rt['p95']:.0f} max={rt['max']:.0f}")
    elif summary.get("thinking_blocks"):
        tb = summary["thinking_blocks"]
        shape = (f"NOT REPORTED BY THIS API — presence measured by thinking blocks "
                 f"(min={tb['min']:.0f} max={tb['max']:.0f} per response); magnitude "
                 f"is completion_tokens vs the direct arm")
    else:
        shape = "n/a"
    print(f"    reasoning tokens : {shape}"
          f"   -> THINKING {'ON' if summary['thinking_detected'] else 'off'}")
    if ct:
        print(f"    completion tokens: min={ct['min']:.0f} mean={ct['mean']:.0f} "
              f"p95={ct['p95']:.0f} max={ct['max']:.0f}")
    print(f"    verdicts         : {summary['verdicts']}")
    if summary["errors"]:
        print(f"    ERROR (this is a result, not a crash):")
        print(f"      {summary['errors'][0][:300]}")


def _conclude(report: ProbeReport) -> str:
    live = [a["arm"] for a in report.arms if a["thinking_detected"]]
    baseline = next((a for a in report.arms if a["arm"] == "probe_default"), None)
    lines: list[str] = []

    # An arm with zero successful calls measured nothing. Reporting "thinking off"
    # for it would be the exact failure this project exists to avoid: a confident
    # statement resting on absent data. Absence of evidence is reported as absence.
    total_ok = sum(a["n_succeeded"] for a in report.arms)
    if total_ok == 0:
        return (
            "NO DATA — every arm failed before producing a response, so nothing about "
            "thinking was measured. This is not evidence that thinking is off. "
            f"Errors: {report.arms[0]['errors'][0][:200] if report.arms and report.arms[0]['errors'] else 'unknown'}"
        )

    if baseline is not None:
        if baseline["n_succeeded"] == 0:
            lines.append("baseline (no control sent): NOT MEASURED — every call failed")
        else:
            lines.append(
                f"baseline (no control sent): thinking "
                f"{'ON' if baseline['thinking_detected'] else 'OFF'} — "
                f"this is what the endpoint does by default"
            )
    unmeasured = [a["arm"] for a in report.arms if a["n_succeeded"] == 0]
    if unmeasured:
        lines.append(f"NOT MEASURED (no successful call): {unmeasured}")

    # The forced-tool discriminator. `live` counts arms that raised reasoning_tokens; the
    # control is the only one that sends no tool. Reading them together is what
    # separates "this model cannot think" from "our forced tool call silenced it" —
    # two findings that look identical on the forced arms alone, and the probe used to
    # report the first when the truth was the second.
    control = next(
        (a for a in report.arms if a["arm"].endswith(CONTROL_SUFFIX)), None
    )
    tooled_live = [a for a in live if not a.endswith(CONTROL_SUFFIX)]
    control_thinks = bool(control and control["thinking_detected"])

    if control is not None and control["n_succeeded"] == 0:
        lines.append(
            f"!! CONTROL NOT MEASURED — {control['arm']} produced no response, so the "
            f"check (does forcing the tool suppress thinking?) is UNANSWERED. "
            f"Any 'thinking off' conclusion below is provisional."
        )

    if tooled_live:
        lines.append(f"mechanisms that raised reasoning_tokens: {tooled_live}")
        lines.append(f"USE: {tooled_live[0]}")
    elif control_thinks:
        # This is the Gemma case, and the whole reason the control exists.
        # Measured in the unit the route reports: billed reasoning tokens (OpenRouter,
        # OpenAI), or thinking blocks on the Anthropic API, which reports no token count —
        # the token stats are None there, and indexing them crashed the conclusion.
        tokens = control.get("reasoning_tokens")
        blocks = control.get("thinking_blocks")
        measured = (f"reasoning tokens (mean {tokens['mean']}, max {tokens['max']})"
                    if tokens else
                    f"thinking blocks (max {blocks['max']:.0f} per response)" if blocks else
                    "thinking")
        lines.append(
            f"!! TOOL SUPPRESSION DETECTED — this endpoint DOES serve thinking, but the forced tool "
            f"call suppresses it. The control arm ({control['arm']}, no tool sent) "
            f"measured {measured}, while every arm that sends a tool measured zero."
        )
        lines.append(
            "DO NOT conclude that this model cannot think, and DO NOT run a thinking "
            "arm under the forced tool_choice — `direct` and the thinking arm would "
            "be the same condition under two names, and the table would report a null "
            "that is an artefact of the request format."
        )
        lines.append(
            "NEXT: measure `tool_choice: \"auto\"` (SubCondition.tool_choice='auto'), "
            "which on Gemma preserved thinking AND still emitted the tool call. Adopt "
            "only if the tool-call emission rate clears the agreed gate (>=95%); "
            "otherwise drop the thinking arm and report the incompatibility."
        )
    else:
        measured = [a["arm"] for a in report.arms if a["n_succeeded"] > 0]
        checked = (
            "including a tools-off control, so this is not an artefact of forcing the tool"
            if control_thinks is False and control and control["n_succeeded"] > 0
            else "⚠️ WITHOUT a measured tools-off control — suppression by the forced tool has NOT been ruled out"
        )
        lines.append(
            f"NO mechanism raised reasoning_tokens above zero, across the arms that "
            f"actually returned responses ({measured}) — {checked}. Either this "
            f"endpoint does not serve thinking, or none of the tested channels reach "
            f"it. Do not report a thinking run until one does."
        )
    rejected = [
        f"{a['arm']} ({a['errors'][0][:80]})" for a in report.arms
        if a["errors"] and a["n_succeeded"] == 0
    ]
    if rejected:
        lines.append(f"rejected outright: {rejected}")
    return " | ".join(lines)


def _main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    # Defaults to the model currently being onboarded. `gemma-free` was the old default
    # and is abandoned, so leaving it there pointed the no-argument
    # invocation at an endpoint that cannot run.
    parser.add_argument("--model", default="nemotron-super", choices=available_models())
    parser.add_argument("--items", default="items/items_pilot.jsonl")
    parser.add_argument(
        "--benchmark", default="climatecheck",
        help="ClimateCheck (MIT) by default — now a COST/LATENCY choice, not a licence "
             "one: TRIVIA+ prompts run to ~94,000 chars and a probe does not need them. "
             "TRIVIA+ is authorized for both providers. Pass '' "
             "to allow both.",
    )
    parser.add_argument("--n", type=int, default=2,
                        help="items per arm. 2 settles which knob is live; 20 gives "
                             "the token statistics that size max_tokens.")
    parser.add_argument(
        "--arms", default=ARMS_AUTO,
        help="comma-separated arm names, or 'auto' (default) to take them from the "
             "selected model's registry entry. 'auto' is the safe choice: a fixed list "
             "silently sweeps nothing on a model that does not happen to use those names.",
    )
    parser.add_argument("--condition", default="A")
    parser.add_argument("--cache-dir", default="cache")
    parser.add_argument("--results-dir", default=str(RESULTS_DIR))
    parser.add_argument("--fresh", action="store_true",
                        help="evict cached probe responses first")
    parser.add_argument("--allow-paid", action="store_true",
                        help="permit a BILLED endpoint. Off by default — see "
                             "`models.assert_free`.")
    parser.add_argument("--max-usd", type=float, default=None, metavar="USD",
                        help="the probe's spend cap in US dollars, at list prices. REQUIRED on "
                             "the paid direct API routes (Anthropic / OpenAI API key), "
                             "refused elsewhere — the same rule as src.run.")
    parser.add_argument("--spent-usd", type=float, default=0.0, metavar="USD",
                        help="already spent against --max-usd by earlier legs. Default 0.")
    args = parser.parse_args(argv)

    configure_console()
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(name)s: %(message)s")
    for noisy in ("httpx", "huggingface_hub", "urllib3", "filelock", "requests"):
        logging.getLogger(noisy).setLevel(logging.WARNING)

    spec = get_model(args.model)
    try:
        assert_free(spec, allow_paid=args.allow_paid)
    except PaidEndpointRefused as exc:
        print(f"ABORT:\n{exc}")
        return 1
    # A paid direct-API probe carries a cap and a usable key before anything is read
    # — `src.run`'s own rule, from the same functions.
    from src.api_limits import SpendGuard
    from src.quota import QuotaError
    from src.run import DIRECT_API_ROUTES, check_api_key, spend_cap_refusal

    cap_refusal = spend_cap_refusal(spec, args.max_usd, args.spent_usd,
                                    tool="src.probe_thinking")
    if cap_refusal:
        print(f"ABORT: {cap_refusal}")
        return 1
    spend_guard = (SpendGuard(args.max_usd, already_spent_usd=args.spent_usd or 0.0,
                              label=f"{spec.key} thinking probe")
                   if spec.provider_api in DIRECT_API_ROUTES and args.max_usd is not None
                   else None)
    try:
        check_api_key(spec)
    except QuotaError as exc:
        print(f"ABORT — key check failed:\n{exc}")
        return 1
    if args.arms.strip() == ARMS_AUTO:
        arms = spec.arms_for_probe()
    else:
        arms = tuple(a.strip() for a in args.arms.split(",") if a.strip())
    if not arms:
        print(f"ABORT: {spec.key} has no probe arms and none were given. A probe that "
              f"sweeps nothing reports a confident null.")
        return 1
    keep_mac_awake()      # an idle Mac must not fall asleep mid-probe, as the run scripts ensure for the runs
    items = _probe_items(Path(args.items), benchmark=args.benchmark or None, n=args.n)

    print("=" * 78)
    print(f"THINKING PROBE — {spec.key} ({spec.model_id})")
    print("=" * 78)
    print(f"  provider     : {spec.provider_tag}  quant={spec.quantization}")
    print(f"  declared     : {spec.reasoning_metadata}")
    print(f"  arms         : {len(arms)} x {len(items)} items = "
          f"{len(arms) * len(items)} calls maximum")
    print(f"  items        : {[i['item_id'] for i in items]}")
    if spec.price_in_per_m:
        print(f"  ⚠️  PAID endpoint — ${spec.price_in_per_m}/M in, "
              f"${spec.price_out_per_m}/M out")

    try:
        report = probe(spec=spec, arms=arms, items=items, condition=args.condition,
                       cache_dir=Path(args.cache_dir), fresh=args.fresh,
                       spend_guard=spend_guard)
    except (DailyQuotaExhausted, FatalAPIError) as exc:
        # A spend-cap stop lands here too (SpendCapReached subclasses DailyQuotaExhausted).
        print(f"\nSTOPPED: {exc}")
        return 1

    print("\n" + "=" * 78)
    print("CONCLUSION")
    print("=" * 78)
    for line in report.conclusion.split(" | "):
        print(f"  {line}")
    from src.run import api_usage_lines

    for line in api_usage_lines(report.api_usage):
        print(line)
    path = report.write(Path(args.results_dir))
    print(f"\nwritten: {path}")
    print("Record the outcome: it is a methods-section fact.")
    return 0


if __name__ == "__main__":
    sys.exit(_main())
