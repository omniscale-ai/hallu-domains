"""How stable is a verdict under sampled decoding? — the number quoted beside a sampled run's intervals.

    python -m src.probe_stability --model claude-sonnet-5 --n 30 --repeats 3 --allow-paid
    python -m src.probe_stability --model gpt-6-luna --sub effort_high --allow-paid --max-usd 2

Both direct API routes (Anthropic and OpenAI API keys) are supported: their models
cannot run greedy either, and a paid probe there needs ``--max-usd`` like every paid
direct-API process.

`claude-sonnet-5` cannot run greedy: `temperature`/`top_p` 400 at non-default values
and there is no `seed` parameter, so every verdict is a **sample**. The decision is one
call per item with the limitation stated — and the statement
needs a number: the same experiment on Nemotron Super at temperature 1.0 measured
**8/10 agreement**, which is what made sampling unacceptable there. This probe
measures the analogous flip rate on the model where sampling is unavoidable, so the
caveat under every Sonnet table can say *how* anti-conservative the intervals are
instead of merely that they are.

Design constraints, all deliberate:

* **Never touches the main prediction cache.** The client runs with
  ``disable_cache=True`` — nothing is read (a cache hit would measure the disk, not
  the model) and nothing is written (a stability call must never be re-served to a
  real run as *the* verdict for an item). This also keeps it out of ``run.py``: the
  probe is a measurement instrument, not an arm.
* **Aggregate-only report.** The JSON written to ``results/probes/`` carries item ids,
  gold labels, verdict *counts* and rates — no source text and no chains, so no
  licence question applies and the report is committable.
* **ClimateCheck items only, by default.** Same default as ``probe_thinking``: TRIVIA+ is
  CC BY-NC-ND, and its long prompts make it the costlier choice. ``--benchmark ''``
  allows both.
* The same design as the earlier Nemotron Super stability check, at a real n:
  ~30 items x 3 repeats = ~90 billed calls — a few cents on the ``direct`` arm.
"""

from __future__ import annotations

import argparse
import json
import logging
import sys
from collections import Counter
from dataclasses import asdict, dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Final

from src.artifacts import configure_console, write_text_retry
from src.client import ClientError, DailyQuotaExhausted, FatalAPIError
from src.hydrate import hydrate
from src.models import PaidEndpointRefused, assert_free, available_models, get_model
from src.parse import parse_response
from src.probe_thinking import _probe_items
from src.prompting import load_prompt_set
from src.run import _call_kwargs_for

logger = logging.getLogger(__name__)

__all__ = ["ItemStability", "StabilityReport", "probe_stability"]

RESULTS_DIR: Final[Path] = Path("results")
PROBES_SUBDIR: Final[str] = "probes"


@dataclass
class ItemStability:
    """One item's verdicts across repeats — counts only, never text."""

    item_id: str
    benchmark: str
    gold_3class: str
    n_repeats: int
    #: verdict (or parse status, on a failure) -> count. Counts, not per-call dumps.
    verdict_counts: dict[str, int]

    @property
    def n_distinct(self) -> int:
        return len(self.verdict_counts)

    @property
    def majority_share(self) -> float:
        if not self.n_repeats:
            return float("nan")
        return max(self.verdict_counts.values()) / self.n_repeats


@dataclass
class StabilityReport:
    model_key: str
    model_id: str
    sub_condition: str
    prompt_condition: str
    prompt_sha256: str
    started_utc: str
    n_items: int
    n_repeats: int
    items: list[dict[str, Any]] = field(default_factory=list)
    #: Share of items whose repeats did NOT all agree — the headline number.
    flip_rate: float | None = None
    #: Mean share of repeat-pairs that agree, over items (1.0 = fully stable).
    pairwise_agreement: float | None = None
    mean_majority_share: float | None = None
    n_calls: int = 0
    n_parse_failures: int = 0
    finished_utc: str | None = None
    conclusion: str = ""
    #: Billed usage on the direct API routes (tokens and dollars only), or ``None`` — then
    #: left out of the written report, so a report without it is byte-identical to before.
    api_usage: dict[str, Any] | None = None

    def write(self, results_dir: Path = RESULTS_DIR) -> Path:
        stamp = self.started_utc.replace(":", "").replace("-", "")[:15]
        target = (results_dir / PROBES_SUBDIR
                  / f"probe_stability_{self.model_key}_{stamp}.json")
        data = asdict(self)
        if data.get("api_usage") is None:
            data.pop("api_usage", None)
        write_text_retry(target, json.dumps(data, indent=2, sort_keys=True) + "\n")
        return target


def _stability_client(spec: Any, cache_dir: Path, spend_guard: Any = None) -> Any:
    """The route's client with its disk cache off, for either direct API route.

    ``src.run._client_for``'s dispatch, plus the one thing it does not pass: ``disable_cache``.
    Nothing is read (a cache hit would measure the disk, not the model) and nothing is written (a
    stability sample must never be re-served to a real run as the verdict for an item).
    ``spend_guard`` is handed on only when given, as ``_client_for`` does."""
    guard_kwargs = {"spend_guard": spend_guard} if spend_guard is not None else {}
    if spec.provider_api == "openai":
        from src.client_openai import OpenAIClient

        return OpenAIClient(cache_dir=cache_dir, spec=spec, disable_cache=True, **guard_kwargs)
    from src.client_anthropic import AnthropicClient

    return AnthropicClient(cache_dir=cache_dir, spec=spec, disable_cache=True, **guard_kwargs)


def _pairwise_agreement(counts: dict[str, int], n: int) -> float:
    """Share of unordered repeat-pairs with the same verdict, for one item."""
    if n < 2:
        return float("nan")
    same = sum(c * (c - 1) for c in counts.values())
    return same / (n * (n - 1))


def probe_stability(
    *,
    model_key: str,
    sub_condition: str,
    items: list[dict[str, Any]],
    repeats: int,
    condition: str,
    cache_dir: Path,
    spend_guard: Any = None,
) -> StabilityReport:
    spec = get_model(model_key)
    sub = spec.sub(sub_condition)
    # Both direct API routes: their models cannot run greedy either (no seed;
    # sampling parameters refused), so the flip rate is needed for every one of them.
    if spec.provider_api not in ("anthropic", "openai"):
        if spec.temperature is None:
            raise SystemExit(
                f"{model_key} is sampled (no sampling parameter is sent), but this probe runs "
                f"on the direct API routes only (anthropic, openai), whose clients can bypass "
                f"the prediction cache; {model_key} is on provider_api="
                f"{spec.provider_api!r}.")
        raise SystemExit(
            f"{model_key} runs greedy decoding (temperature="
            f"{spec.temperature}), where an identical request returns an identical "
            f"verdict by construction — there is nothing for this probe to measure. "
            f"It exists for models that cannot run greedy. For a sampled "
            f"OpenRouter experiment, use a separate verdict-stability "
            f"instrument."
        )

    prompt_set = load_prompt_set(condition)
    hydrated = hydrate(items)
    # disable_cache: reads would measure the disk, and writes would let a stability
    # sample masquerade as an item's real cached verdict later.
    client = _stability_client(spec, cache_dir, spend_guard)

    report = StabilityReport(
        model_key=spec.key,
        model_id=spec.model_id,
        sub_condition=sub.name,
        prompt_condition=condition,
        prompt_sha256=prompt_set.prompt_sha256,
        started_utc=datetime.now(timezone.utc).isoformat(),
        n_items=len(hydrated),
        n_repeats=repeats,
    )

    per_item: list[ItemStability] = []
    for item in hydrated:
        messages = prompt_set.render(
            evidence=item["evidence"], candidate=item["candidate"],
            query=item["query"],
        )
        verdicts: Counter[str] = Counter()
        for _ in range(repeats):
            try:
                result = client.call(
                    item_id=item["item_id"], messages=messages,
                    prompt_condition=condition, sub_condition=sub.name,
                    prompt_sha256=prompt_set.prompt_sha256,
                    max_tokens=sub.max_tokens,
                    # The OpenAI arms carry their effort here (`{"effort": ...}`), not in
                    # `_call_kwargs_for`, which is empty for them — omitting it would sample
                    # the model's default effort under the arm's name. None on every
                    # Anthropic arm, which carries `thinking` / `output_config` instead.
                    reasoning=sub.reasoning, omit_reasoning=sub.reasoning is None,
                    system_prefix=sub.system_prefix,
                    tool_choice=sub.tool_choice,
                    **_call_kwargs_for(sub),
                )
            except (FatalAPIError, DailyQuotaExhausted):
                # Whole-probe stops — a bad key, or the --max-usd cap reached
                # (SpendCapReached subclasses DailyQuotaExhausted). Never a per-call
                # `client_error`: every later call would hit the same wall.
                raise
            except ClientError as exc:
                logger.error("call failed for %s: %s", item["item_id"], str(exc)[:200])
                verdicts["client_error"] += 1
                continue
            report.n_calls += 1
            parsed = parse_response(
                result.body, allow_content_regex=bool(sub.allow_content_regex)
            )
            if parsed.ok:
                verdicts[parsed.verdict] += 1
            else:
                verdicts[parsed.status] += 1
                report.n_parse_failures += 1
        stability = ItemStability(
            item_id=item["item_id"], benchmark=item["benchmark"],
            gold_3class=item["gold_3class"], n_repeats=repeats,
            verdict_counts=dict(verdicts),
        )
        per_item.append(stability)
        mark = "." if stability.n_distinct == 1 else "F"
        print(mark, end="", flush=True)
    print()

    flips = [s for s in per_item if s.n_distinct > 1]
    report.items = [
        {**asdict(s), "n_distinct": s.n_distinct,
         "majority_share": round(s.majority_share, 3)}
        for s in per_item
    ]
    if per_item:
        report.flip_rate = round(len(flips) / len(per_item), 4)
        pair = [
            _pairwise_agreement(s.verdict_counts, s.n_repeats) for s in per_item
        ]
        finite = [p for p in pair if p == p]  # drop NaN
        report.pairwise_agreement = round(sum(finite) / len(finite), 4) if finite else None
        report.mean_majority_share = round(
            sum(s.majority_share for s in per_item) / len(per_item), 4
        )
    report.finished_utc = datetime.now(timezone.utc).isoformat()
    report.conclusion = (
        f"{len(flips)}/{len(per_item)} items changed verdict across {repeats} "
        f"identical calls (flip rate "
        f"{report.flip_rate if report.flip_rate is not None else 'n/a'}). "
        f"Decoding on this model is sampled with no seed, so every verdict is one "
        f"draw; the cluster bootstrap resamples items and cannot see this variance — "
        f"quote this flip rate beside every interval from a {spec.key} run."
    )
    if hasattr(client, "api_usage_report"):
        report.api_usage = client.api_usage_report()
    return report


def _main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--model", default="claude-sonnet-5",
                        choices=available_models())
    parser.add_argument("--sub", dest="sub_condition", default="direct",
                        help="arm to measure. `direct` is the cheap default; a "
                             "thinking arm's stability is its own question.")
    parser.add_argument("--items", default="items/items_pilot.jsonl")
    parser.add_argument(
        "--benchmark", default="climatecheck",
        help="ClimateCheck (MIT) by default — now a COST/LATENCY choice, not a licence "
             "one: TRIVIA+ prompts run to ~94,000 chars. TRIVIA+ is authorized for "
             "both providers. Pass '' to allow both.",
    )
    parser.add_argument("--n", type=int, default=30, help="items to measure")
    parser.add_argument("--repeats", type=int, default=3,
                        help="identical calls per item")
    parser.add_argument("--condition", default="A")
    parser.add_argument("--cache-dir", default="cache",
                        help="present only for interface symmetry — this probe never "
                             "reads or writes the prediction cache")
    parser.add_argument("--results-dir", default=str(RESULTS_DIR))
    parser.add_argument("--allow-paid", action="store_true",
                        help="permit a BILLED endpoint (required for "
                             "claude-sonnet-5)")
    parser.add_argument("--max-usd", type=float, default=None, metavar="USD",
                        help="the probe's spend cap in US dollars, at list prices. REQUIRED on "
                             "the paid direct API routes, as for src.run.")
    parser.add_argument("--spent-usd", type=float, default=0.0, metavar="USD",
                        help="already spent against --max-usd by earlier legs. Default 0.")
    args = parser.parse_args(argv)

    configure_console()
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(name)s: %(message)s")
    for noisy in ("httpx", "huggingface_hub", "urllib3", "filelock", "requests",
                  "anthropic", "openai"):
        logging.getLogger(noisy).setLevel(logging.WARNING)

    spec = get_model(args.model)
    try:
        assert_free(spec, allow_paid=args.allow_paid)
        spec.sub(args.sub_condition)        # an arm this model lacks: a sentence, not a traceback
    except PaidEndpointRefused as exc:
        print(f"ABORT:\n{exc}")
        return 1
    except KeyError as exc:
        print(f"ABORT: {exc}")
        return 1
    # A paid direct-API probe carries a cap and a usable key before anything is read
    # — `src.run`'s own rule, from the same functions.
    from src.api_limits import SpendGuard
    from src.quota import QuotaError
    from src.run import DIRECT_API_ROUTES, check_api_key, spend_cap_refusal

    cap_refusal = spend_cap_refusal(spec, args.max_usd, args.spent_usd,
                                    tool="src.probe_stability")
    if cap_refusal:
        print(f"ABORT: {cap_refusal}")
        return 1
    spend_guard = (SpendGuard(args.max_usd, already_spent_usd=args.spent_usd or 0.0,
                              label=f"{spec.key} stability probe")
                   if spec.provider_api in DIRECT_API_ROUTES and args.max_usd is not None
                   else None)
    try:
        check_api_key(spec)
    except QuotaError as exc:
        print(f"ABORT — key check failed:\n{exc}")
        return 1

    items = _probe_items(Path(args.items), benchmark=args.benchmark or None, n=args.n)
    n_calls = len(items) * args.repeats
    print("=" * 78)
    print(f"VERDICT STABILITY PROBE — {spec.key} ({spec.model_id})")
    print("=" * 78)
    print(f"  arm        : {args.sub_condition}")
    print(f"  items      : {len(items)} x {args.repeats} repeats = {n_calls} calls")
    print(f"  cache      : DISABLED — every call is a fresh generation, and none is "
          f"written where a run could re-read it")
    if spec.is_paid:
        print(f"  ⚠️  PAID    : ${spec.price_in_per_m}/M in, "
              f"${spec.price_out_per_m}/M out")

    try:
        report = probe_stability(
            model_key=args.model, sub_condition=args.sub_condition, items=items,
            repeats=args.repeats, condition=args.condition,
            cache_dir=Path(args.cache_dir), spend_guard=spend_guard,
        )
    except (FatalAPIError, DailyQuotaExhausted) as exc:
        # A spend-cap stop lands here too (SpendCapReached subclasses DailyQuotaExhausted).
        print(f"\nSTOPPED: {exc}")
        return 1

    print("\n" + "=" * 78)
    print("CONCLUSION")
    print("=" * 78)
    print(f"  flip rate           : {report.flip_rate}")
    print(f"  pairwise agreement  : {report.pairwise_agreement}")
    print(f"  mean majority share : {report.mean_majority_share}")
    print(f"  parse failures      : {report.n_parse_failures}/{report.n_calls} calls")
    print(f"\n  {report.conclusion}")
    from src.run import api_usage_lines

    for line in api_usage_lines(report.api_usage):
        print(line)
    path = report.write(Path(args.results_dir))
    print(f"\nwritten: {path}   (aggregate stats only — no source text, committable)")
    print("Record the flip rate — it is the number quoted "
          "beside every Sonnet interval.")
    return 0


if __name__ == "__main__":
    sys.exit(_main())
