"""Estimated spend for a paid run, from ``count_tokens`` — before the first billed call.

    python -m src.preflight_cost --model claude-sonnet-5 --sub direct
    python -m src.preflight_cost --model claude-sonnet-5 --sub effort_medium --limit 40
    python -m src.preflight_cost --model claude-sonnet-5-5-api --sub effort_high --condition AN --allow-paid
    python -m src.preflight_cost --model gpt-6-luna --sub effort_high --condition AN --allow-paid

On the Anthropic route, ``messages.count_tokens`` returns the **exact, model-specific** input
token count — unbilled. That matters twice over on `claude-sonnet-5`: it has a **new
tokenizer** (~30% more tokens for the same text than Sonnet 4.6), so no count measured
on any other model carries over, and a chars-per-token ratio is a guess about exactly
the quantity this endpoint answers for free. **Never `tiktoken`** — that is OpenAI's
tokenizer and is wrong for Claude.

The direct API routes:

* **Anthropic, structured output** (Sonnet 5.5 / Opus 5.5 by API key): the request is counted
  as it is sent — the tool's schema as ``output_config.format`` (no ``tools``), and a CAP
  document's pictures as image blocks — so the count includes both.
* **OpenAI** (GPT-6 Luna) has **no free token-counting endpoint**. The input is
  estimated from characters (``_CHARS_PER_TOKEN_ESTIMATE``) and labelled an estimate on every
  line that shows it; pictures are not estimated at all and are reported as left out. Quote
  it as an estimate or not at all.

What the output looks like (structure; the numbers come from the live endpoint):

    ==========================================================================
    COST PREFLIGHT — claude-sonnet-5 / effort_medium
    ==========================================================================
      items counted (climatecheck)   : 300
      input tokens, measured         : 812,431   (min 1,904 · mean 2,708 · max 4,102)
      assumed output tokens per item : 2,000     (--assumed-output-tokens; ASSUMPTION)
      ---------------------------------------------------------------------
      input  @ $3.00/M               : $2.44
      output @ $15.00/M  (assumed)   : $9.00
      TOTAL  (standard price)        : $11.44
      TOTAL  (intro $2.00/$8.. thru 2026-08-31): $...
      ---------------------------------------------------------------------
      ⚠️ 300 triviaplus item(s) EXCLUDED — not counted, not estimated
      (--climatecheck-only).

Rules baked in rather than left to the operator:

* **TRIVIA+ items are included by default.** They used to be
  excluded because counting them sends their text to the provider, which is precisely
  the act the then-open CC BY-NC-ND licence question was about — so the preflight would
  have decided that question as a side effect of estimating it. Sending them for
  inference has since been authorized. ``--climatecheck-only`` still skips them, now purely
  as a cheap partial estimate. Excluded items are reported loudly, never silently dropped.
  Redistribution is untouched by that decision: TRIVIA+ source rows, reasoning chains
  and extracted claims stay uncommittable.
* **Output tokens are an assumption and say so.** Input is measured; output cannot be
  measured without generating it. The default (`direct`: 32; thinking arms: 2,000) is
  printed as an assumption with its flag, and no figure from this tool goes into a
  document without that label.
* **No prompt caching is assumed.** Every input token is priced at the plain input price, so
  the figure is an upper bound on the input side: on the direct API routes a document read
  back from the prompt cache bills at the much lower cache-read price.
* ``assert_free`` applies here too: this tool costs nothing to run but exists to
  authorise spending, so it demands the same ``--allow-paid`` the run does.
"""

from __future__ import annotations

import argparse
import json
import logging
import sys
from datetime import date
from pathlib import Path
from typing import Any, Callable, Final

from src import media
from src.artifacts import configure_console, read_items
from src.client import VERDICT_TOOL, ClientError, FatalAPIError
from src.hydrate import hydrate
from src.models import ModelSpec, PaidEndpointRefused, assert_free, available_models, get_model
from src.prompting import load_prompt_set
from src.quota import QuotaError
from src.rationale import RATIONALE_CONDITIONS, rationale_tool_for
from src.run import stratified_subsample
from src.unsure import UNSURE_CONDITION, UNSURE_TOOL

logger = logging.getLogger(__name__)

__all__ = ["COUNTABLE_CONDITIONS", "estimate", "tool_for_condition"]

#: ``(messages, tool) -> input tokens`` for one statement; ``tool`` is ``None`` for the standard verdict tool.
Counter = Callable[[list[dict[str, Any]], "dict[str, Any] | None"], int]

#: Introductory Sonnet 5 pricing, and the day it ends. Printed alongside the standard
#: figure while valid; ignored after. The registry's price fields stay the standard
#: price — a discount with an expiry date must not be the number the guard rails use.
_INTRO_PRICES: Final[dict[str, tuple[float, float, str]]] = {
    "claude-sonnet-5": (2.00, 10.00, "2026-08-31"),
}

#: Default assumed output tokens per item, per arm shape. `direct` verdicts have never
#: exceeded 12 tokens on any model, but this tokenizer is new — 32 is slack, and it is
#: an assumption either way. Thinking arms are unmeasured on this model; 2,000 is a
#: placeholder to be replaced by the probe's measured mean, and the output says so.
_ASSUMED_OUTPUT_DIRECT: Final[int] = 32
_ASSUMED_OUTPUT_THINKING: Final[int] = 2_000

#: The conditions whose prompt renders from the statement alone, one call per statement —
#: what this preflight can count. The critic (AC/ACN) and briefs (BR/BRN) prompts need another
#: run's output to render; the wrapper (RC) and the graph conditions make other calls. Their
#: cost is not one count per statement, and a count that silently left the extra blocks out
#: would under-price the run.
COUNTABLE_CONDITIONS: Final[frozenset[str]] = frozenset({"A", "B", "AL", "AN", "AR", "ARN", "UN"})

#: OpenAI has no free token-counting endpoint, so the OpenAI route's input is estimated at
#: this many characters per token — about right for English prose on OpenAI's tokenizers, and
#: an estimate wherever it is printed. Never quoted as a measurement.
_CHARS_PER_TOKEN_ESTIMATE: Final[float] = 4.0


def _token_stats(counts: list[int]) -> str:
    return (f"min {min(counts):,} · mean {sum(counts) / len(counts):,.0f} · "
            f"max {max(counts):,}")


def tool_for_condition(condition: str, spec: ModelSpec) -> dict[str, Any] | None:
    """The tool a run of ``condition`` sends on ``spec``'s route, as ``src.run`` chooses it;
    ``None`` is the standard ``submit_verdict``."""
    if condition in RATIONALE_CONDITIONS:
        return rationale_tool_for(spec)
    if condition == UNSURE_CONDITION:
        return UNSURE_TOOL
    return None


def _anthropic_counter(spec: ModelSpec) -> Counter:
    """``count_tokens`` through the route's own client — ``AnthropicClient.count_input_tokens``,
    which shapes the count request exactly as it shapes the real one: the forced tool on
    ``claude-sonnet-5`` (byte-identical to what this preflight always counted), the schema as
    ``output_config.format`` on Sonnet 5.5 / Opus 5.5 (sanitised as sent), a CAP document's
    pictures in place. Unbilled; the cache is off. The key loads on the first count (QuotaError
    on a missing, empty or placeholder key)."""
    import anthropic

    from src.client_anthropic import AnthropicClient

    client = AnthropicClient(cache_dir="cache", spec=spec, disable_cache=True)

    def count(messages: list[dict[str, Any]], tool: dict[str, Any] | None) -> int:
        try:
            # `tool` only when it is not the standard one, so the default call is the one it always was.
            return client.count_input_tokens(
                messages=messages, **({"tool": tool} if tool is not None else {}))
        except anthropic.AuthenticationError as exc:
            raise FatalAPIError("401 from the Anthropic API — check ANTHROPIC_API_KEY") from exc
        except anthropic.APIError as exc:
            raise ClientError(f"count_tokens failed: {str(exc)[:300]}") from exc

    return count


def _estimate_openai_tokens(spec: ModelSpec, messages: list[dict[str, Any]],
                            tool: dict[str, Any] | None) -> tuple[int, int]:
    """(Estimated input tokens, pictures left out) for one statement on the OpenAI route.

    Characters / ``_CHARS_PER_TOKEN_ESTIMATE`` over the instructions, the user turn and the
    tool's JSON — an estimate, never a count. Picture links are removed from the text first and
    returned as a count, because a picture costs tokens by its size, which is not estimated."""
    from src.loaders.cap_markdown import IMAGE_LINK

    chars = 0
    pictures = 0
    for message in messages:
        text = str(message.get("content") or "")
        pictures += len(IMAGE_LINK.findall(text))
        chars += len(IMAGE_LINK.sub("", text))
    chars += len(json.dumps((tool or VERDICT_TOOL)["function"], ensure_ascii=False))
    return max(1, round(chars / _CHARS_PER_TOKEN_ESTIMATE)), pictures


def estimate(
    *,
    spec: ModelSpec,
    sub_condition: str,
    items: list[dict[str, Any]],
    condition: str,
    assumed_output_tokens: int,
    counter: Counter | None = None,
) -> dict[str, Any]:
    """Count (Anthropic) or estimate (OpenAI) input tokens for every item and price the run.

    One ``count_tokens`` call per item on the Anthropic route — unbilled, but each call sends
    that item's text to the provider, which is why the caller filters TRIVIA+ first when asked.
    ``counter`` takes ``(messages, tool)`` and returns the count; ``None`` is the route's own
    client (tests pass their own). The OpenAI route makes no call at all.
    """
    if spec.provider_api not in ("anthropic", "openai"):
        raise SystemExit(
            f"{spec.key} is on provider_api={spec.provider_api!r}, which has no "
            f"count_tokens endpoint — and every OpenRouter model registered today is "
            f"free, so there is no spend to estimate."
        )
    if condition not in COUNTABLE_CONDITIONS:
        raise SystemExit(
            f"condition {condition!r} is not counted here: this preflight counts ONE call per "
            f"statement from the condition's own prompt ({', '.join(sorted(COUNTABLE_CONDITIONS))}). "
            f"The critic and briefs prompts need another run's output to render, and the wrapper "
            f"and graph conditions make other calls, so a count here would under-price them.")
    sub = spec.sub(sub_condition)
    prompt_set = load_prompt_set(condition)
    tool = tool_for_condition(condition, spec)
    hydrated = hydrate(items)
    openai_route = spec.provider_api == "openai"
    if not openai_route and counter is None:
        counter = _anthropic_counter(spec)

    counts: list[int] = []
    pictures_left_out = statements_with_pictures = 0
    for index, item in enumerate(hydrated, start=1):
        messages = prompt_set.render(
            evidence=item["evidence"], candidate=item["candidate"],
            query=item["query"],
        )
        if openai_route:
            tokens, pictures = _estimate_openai_tokens(spec, messages, tool)
            pictures_left_out += pictures
            statements_with_pictures += bool(pictures)
            counts.append(tokens)
        else:
            counts.append(counter(messages, tool))
        print(".", end="", flush=True)
        if index % 60 == 0:
            print(f"  {index}/{len(hydrated)}")
    print()

    total_in = sum(counts)
    total_out = assumed_output_tokens * len(counts)
    summary: dict[str, Any] = {
        "model": spec.key,
        "sub_condition": sub.name,
        "condition": condition,
        "n_items": len(counts),
        # "measured" on the Anthropic route; an estimate on OpenAI, and the key says which.
        "input_tokens_measured" if not openai_route else "input_tokens_estimated": total_in,
        "input_is_estimate": openai_route,
        "assumed_output_tokens_per_item": assumed_output_tokens,
        "output_tokens_assumed": total_out,
        "cost_standard_usd": round(
            total_in * spec.price_in_per_m / 1e6
            + total_out * spec.price_out_per_m / 1e6, 2
        ),
    }
    if openai_route:
        summary["chars_per_token_estimate"] = _CHARS_PER_TOKEN_ESTIMATE
        summary["pictures_not_estimated"] = pictures_left_out
        summary["statements_with_pictures"] = statements_with_pictures
    intro = _INTRO_PRICES.get(spec.key)
    if intro and date.today().isoformat() <= intro[2]:
        summary["cost_intro_usd"] = round(
            total_in * intro[0] / 1e6 + total_out * intro[1] / 1e6, 2
        )
        summary["intro_prices_until"] = intro[2]
    summary["_counts"] = counts
    return summary


def _main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--model", default="claude-sonnet-5",
                        choices=available_models())
    parser.add_argument("--sub", dest="sub_condition", default="direct")
    parser.add_argument("--items", default="items/items_pilot.jsonl")
    parser.add_argument("--condition", default="A",
                        help=f"one of {', '.join(sorted(COUNTABLE_CONDITIONS))}: the prompt (and "
                             f"tool) whose input is counted. On the final benchmark the plain "
                             f"detector is AN.")
    parser.add_argument("--limit", type=int, default=None,
                        help="stratified subsample, same draw as run.py --limit")
    # TRIVIA+ may be sent to Anthropic, so this is no longer a
    # licence gate. Kept as an explicit no-op so any script or note that still passes
    # --include-triviaplus keeps working and means what it says.
    parser.add_argument(
        "--include-triviaplus", action="store_true",
        help="no-op — TRIVIA+ is counted by default. Kept for compatibility.",
    )
    parser.add_argument(
        "--climatecheck-only", action="store_true",
        help="skip TRIVIA+ items for a cheaper partial estimate. Excluded items are "
             "reported, never silently dropped. (This was once the default, as "
             "a licence guard; it is now purely a cost/latency convenience.)",
    )
    parser.add_argument("--assumed-output-tokens", type=int, default=None,
                        help="per-item output assumption. Defaults: 32 on a "
                             "non-thinking arm, 2000 on a thinking arm. Replace with "
                             "the probe's measured mean once one exists.")
    parser.add_argument("--allow-paid", action="store_true",
                        help="same gate as the run: this tool authorises "
                             "spend, so it demands the same explicit opt-in")
    args = parser.parse_args(argv)

    configure_console()
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(name)s: %(message)s")
    for noisy in ("httpx", "urllib3", "anthropic"):
        logging.getLogger(noisy).setLevel(logging.WARNING)

    spec = get_model(args.model)
    try:
        assert_free(spec, allow_paid=args.allow_paid)
        sub = spec.sub(args.sub_condition)
    except PaidEndpointRefused as exc:
        print(f"ABORT:\n{exc}")
        return 1
    except KeyError as exc:
        print(f"ABORT: {exc}")
        return 1

    items = read_items(Path(args.items))
    if args.limit:
        items = stratified_subsample(items, args.limit)
    # Included by default. --climatecheck-only is now a cost convenience, not
    # a licence guard.
    excluded = [i for i in items if i["benchmark"] == "triviaplus"]
    if excluded and args.climatecheck_only:
        items = [i for i in items if i["benchmark"] != "triviaplus"]
    else:
        excluded = []

    assumed = args.assumed_output_tokens
    if assumed is None:
        assumed = (_ASSUMED_OUTPUT_THINKING if sub.thinking_enabled
                   else _ASSUMED_OUTPUT_DIRECT)

    openai_route = spec.provider_api == "openai"
    print("=" * 74)
    print(f"COST PREFLIGHT — {spec.key} / {sub.name} / condition {args.condition}")
    print("=" * 74)
    if openai_route:
        print(f"⚠️  ESTIMATING {len(items)} item(s) from characters: OpenAI has NO free "
              f"token-counting endpoint, so every input figure below is an ESTIMATE "
              f"(~{_CHARS_PER_TOKEN_ESTIMATE:g} characters per token), not a measurement. "
              f"Nothing is sent to OpenAI.")
    else:
        print(f"counting {len(items)} item(s) via count_tokens (unbilled, exact, "
              f"model-specific — this model's tokenizer is NEW; no other model's counts "
              f"carry over)...")
    try:
        summary = estimate(
            spec=spec, sub_condition=args.sub_condition, items=items,
            condition=args.condition, assumed_output_tokens=assumed,
        )
    except QuotaError as exc:
        print(f"\nABORT — key check failed:\n{exc}")
        return 1
    except (FatalAPIError, ClientError, media.MediaError) as exc:
        print(f"\nABORT: {exc}")
        return 1

    counts = summary.pop("_counts")
    total_in = summary.get("input_tokens_measured", summary.get("input_tokens_estimated", 0))
    label = "ESTIMATED (chars/4)" if openai_route else "MEASURED"
    print(f"  items counted                  : {summary['n_items']}")
    print(f"  input tokens, {label:<17}: {total_in:,}"
          f"   ({_token_stats(counts)})")
    if openai_route and summary.get("pictures_not_estimated"):
        print(f"  ⚠️  {summary['pictures_not_estimated']:,} picture(s) in "
              f"{summary['statements_with_pictures']:,} statement(s) are NOT in the estimate — "
              f"a picture costs tokens by its size, which is not estimated here")
    print(f"  assumed output tokens per item : {assumed:,}   "
          f"(--assumed-output-tokens; an ASSUMPTION, not a measurement)")
    print(f"  " + "-" * 68)
    print(f"  input  @ ${spec.price_in_per_m:.2f}/M            : "
          f"${total_in * spec.price_in_per_m / 1e6:,.2f}"
          + ("   (ESTIMATE)" if openai_route else ""))
    print(f"  output @ ${spec.price_out_per_m:.2f}/M (assumed) : "
          f"${summary['output_tokens_assumed'] * spec.price_out_per_m / 1e6:,.2f}")
    print(f"  TOTAL, standard price          : ${summary['cost_standard_usd']:,.2f}"
          + ("   (ESTIMATE: input from characters, output assumed)" if openai_route else ""))
    if "cost_intro_usd" in summary:
        print(f"  TOTAL, introductory price      : ${summary['cost_intro_usd']:,.2f}"
              f"   (through {summary['intro_prices_until']})")
    print("  No prompt caching assumed: every input token is priced at the plain input price, "
          "so this is an upper bound on the input side.")
    if excluded:
        print(f"  " + "-" * 68)
        print(f"  ⚠️  {len(excluded)} triviaplus item(s) EXCLUDED — not counted, not "
              f"estimated (--climatecheck-only). This is a PARTIAL estimate: TRIVIA+ "
              f"prompts are the long ones (up to ~94,000 chars), so the full figure is "
              f"substantially higher. Drop the flag for the real total.")
    print("\nQuote these figures with the output assumption attached; replace the "
          "assumption with the probe's measured mean as soon as one exists.")
    return 0


if __name__ == "__main__":
    sys.exit(_main())
