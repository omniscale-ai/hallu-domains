"""Shared guards for the paid direct API routes: the Anthropic API and OpenAI's Responses API.

Each worker of a ``--workers N`` run holds its own client (``src.run._worker_clients``), so what
the workers must agree on lives here, shared and thread-safe:

* :class:`RateGate` — one per provider, process-wide. A 429 seen by one worker closes the gate
  for the wait the provider names (``retry-after``); every worker waits at the gate before its
  next request, instead of fifty workers retrying into the same per-minute wall.
* :class:`SpendGuard` — the run's dollar cap (``--max-usd``). Checked before every request that
  would bill. Once the cap is reached the next request raises :class:`SpendCapReached`, a
  ``DailyQuotaExhausted`` subclass, so ``src.run`` stops cleanly: every finished statement is
  kept, nothing is recorded as a failure, and re-invoking resumes from the cache.
  Note: requests already in flight finish and bill, so a run can end up to (workers x one call's
  cost) over its cap. The cap is a stop line, not an exact budget.
* :class:`UsageLedger` — token and dollar totals for the manifest's ``api_usage``: ``fresh``
  (billed by this process) and ``total_including_cached`` (what the arm costs end to end, a
  cached replay priced at what it cost when it was made).

Costs are the model's list prices (``src.models.ModelSpec.price_*``) applied to each response's
own ``usage``, in the shape the provider returns it:

* Anthropic: ``input_tokens`` (uncached only), ``cache_creation_input_tokens`` (written; split
  into ``cache_creation.ephemeral_5m_input_tokens`` / ``ephemeral_1h_input_tokens`` when given),
  ``cache_read_input_tokens``, ``output_tokens`` (thinking included).
* OpenAI: ``input_tokens`` (all input, cached included), ``input_tokens_details.cached_tokens``
  and ``.cache_write_tokens``, ``output_tokens`` (reasoning included),
  ``output_tokens_details.reasoning_tokens``.

Nothing here makes a request; it is pure bookkeeping, unit-tested offline.
"""

from __future__ import annotations

import argparse
import json
import logging
import random
import sys
import threading
import time
from dataclasses import asdict, dataclass, field, fields
from pathlib import Path
from typing import Any, Final, Iterable

from src.client import DailyQuotaExhausted
from src.models import ModelSpec

logger = logging.getLogger(__name__)

__all__ = [
    "CallCost",
    "RateGate",
    "SpendCapReached",
    "SpendGuard",
    "UsageLedger",
    "MANIFEST_LINE",
    "anthropic_call_cost",
    "cache_spend",
    "manifests_named_in",
    "openai_call_cost",
    "rate_gate",
    "run_spent",
    "spent_in_manifests",
]

#: Jitter added after a gate wait, so fifty workers released together do not all send in the
#: same instant and trip the limit again.
_GATE_JITTER_S: Final[float] = 1.0


class SpendCapReached(DailyQuotaExhausted):
    """The run's dollar cap is spent.

    A ``DailyQuotaExhausted`` subclass on purpose: every stop-the-run catch site in ``src.run``
    already handles that class as a clean stop (completed statements kept, no parse failure
    written, the manifest finished), which is exactly what a spent cap needs.
    """


# ── cost of one call ────────────────────────────────────────────────────────────────────
@dataclass(frozen=True)
class CallCost:
    """One response's billed token buckets and their dollar cost.

    ``input_tokens`` is the input billed at the plain input price — uncached and not written to
    the cache — on both routes (OpenAI's ``input_tokens`` is converted). ``reasoning_tokens`` is
    ``None`` where the provider reports none (Anthropic folds thinking into ``output_tokens``).
    """

    input_tokens: int = 0
    cache_read_tokens: int = 0
    cache_write_tokens: int = 0
    cache_write_1h_tokens: int = 0
    output_tokens: int = 0
    reasoning_tokens: int | None = None
    long_context: bool = False
    usd: float = 0.0

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    @classmethod
    def from_dict(cls, data: dict[str, Any] | None) -> CallCost | None:
        """Rebuild from a cache entry's ``usage_cost``; ``None`` for an entry without one."""
        if not isinstance(data, dict):
            return None
        names = {f.name for f in fields(cls)}
        return cls(**{k: v for k, v in data.items() if k in names})


def _int(value: Any) -> int:
    return value if isinstance(value, int) and not isinstance(value, bool) and value > 0 else 0


def _price(value: float | None, fallback: float) -> float:
    return fallback if value is None else value


def anthropic_call_cost(spec: ModelSpec, usage: dict[str, Any] | None) -> CallCost:
    """Dollar cost of one Anthropic Messages response, from its ``usage`` block.

    The 5-minute and 1-hour cache writes bill differently (1.25x vs 2x input); when the response
    does not split them, every write is charged as a 5-minute write — the only kind this
    pipeline requests.
    """
    usage = usage if isinstance(usage, dict) else {}
    uncached = _int(usage.get("input_tokens"))
    read = _int(usage.get("cache_read_input_tokens"))
    written = _int(usage.get("cache_creation_input_tokens"))
    split = usage.get("cache_creation") if isinstance(usage.get("cache_creation"), dict) else {}
    write_1h = _int(split.get("ephemeral_1h_input_tokens"))
    write_5m = _int(split.get("ephemeral_5m_input_tokens")) if split else written
    if split and write_5m + write_1h != written and written:
        # The split does not add up to the total — trust the total, charge the rest as 5-minute.
        write_5m = max(0, written - write_1h)
    out = _int(usage.get("output_tokens"))
    p_in = spec.price_in_per_m
    usd = (uncached * p_in
           + read * _price(spec.price_cache_read_per_m, p_in)
           + write_5m * _price(spec.price_cache_write_per_m, p_in)
           + write_1h * _price(spec.price_cache_write_1h_per_m,
                               _price(spec.price_cache_write_per_m, p_in))
           + out * spec.price_out_per_m) / 1e6
    return CallCost(input_tokens=uncached, cache_read_tokens=read, cache_write_tokens=write_5m,
                    cache_write_1h_tokens=write_1h, output_tokens=out, reasoning_tokens=None,
                    long_context=False, usd=round(usd, 8))


def openai_call_cost(spec: ModelSpec, usage: dict[str, Any] | None) -> CallCost:
    """Dollar cost of one OpenAI Responses response, from its ``usage`` block.

    ``input_tokens`` there includes the cached and the cache-written tokens, so the plain part is
    what remains. A request over the model's long-context threshold bills its input side and its
    output at the model's multipliers.
    """
    usage = usage if isinstance(usage, dict) else {}
    details = usage.get("input_tokens_details") if isinstance(usage.get("input_tokens_details"),
                                                               dict) else {}
    out_details = usage.get("output_tokens_details") if isinstance(
        usage.get("output_tokens_details"), dict) else {}
    total_in = _int(usage.get("input_tokens"))
    read = _int(details.get("cached_tokens"))
    written = _int(details.get("cache_write_tokens"))
    plain = max(0, total_in - read - written)
    out = _int(usage.get("output_tokens"))
    reasoning = out_details.get("reasoning_tokens")
    reasoning = reasoning if isinstance(reasoning, int) and not isinstance(reasoning, bool) else None
    long_context = (spec.long_context_threshold_tokens is not None
                    and total_in > spec.long_context_threshold_tokens)
    in_mult = spec.long_context_input_multiplier if long_context else 1.0
    out_mult = spec.long_context_output_multiplier if long_context else 1.0
    p_in = spec.price_in_per_m
    usd = ((plain * p_in
            + read * _price(spec.price_cache_read_per_m, p_in)
            + written * _price(spec.price_cache_write_per_m, p_in)) * in_mult
           + out * spec.price_out_per_m * out_mult) / 1e6
    return CallCost(input_tokens=plain, cache_read_tokens=read, cache_write_tokens=written,
                    cache_write_1h_tokens=0, output_tokens=out, reasoning_tokens=reasoning,
                    long_context=long_context, usd=round(usd, 8))


# ── the shared rate gate ────────────────────────────────────────────────────────────────
class RateGate:
    """A per-provider pause shared by every worker of this process.

    ``close_for(seconds)`` is called by the worker that received a 429 (with the provider's own
    ``retry-after`` when it gives one). ``wait()`` is called by every worker before every
    request: it returns at once while the gate is open and sleeps until it opens otherwise.
    """

    def __init__(self, name: str) -> None:
        self.name = name
        self._lock = threading.Lock()
        self._open_at = 0.0
        #: How many times the gate was closed, and the total seconds workers spent waiting at it.
        self.closures = 0
        self.waited_s = 0.0

    def close_for(self, seconds: float, *, reason: str = "") -> None:
        seconds = max(0.0, float(seconds))
        with self._lock:
            target = time.monotonic() + seconds
            if target > self._open_at:
                self._open_at = target
                self.closures += 1
                logger.warning("%s rate gate closed for %.1fs%s — every worker waits", self.name,
                               seconds, f" ({reason})" if reason else "")

    def remaining_s(self) -> float:
        with self._lock:
            return max(0.0, self._open_at - time.monotonic())

    def wait(self) -> float:
        """Block until the gate is open. Returns the seconds slept (0.0 when it was open)."""
        delay = self.remaining_s()
        if delay <= 0.0:
            return 0.0
        delay += random.uniform(0.0, _GATE_JITTER_S)
        time.sleep(delay)
        with self._lock:
            self.waited_s += delay
        return delay


_GATES: dict[str, RateGate] = {}
_GATES_LOCK = threading.Lock()


def rate_gate(provider: str) -> RateGate:
    """The process-wide gate for ``provider`` ("anthropic", "openai"), created on first use."""
    with _GATES_LOCK:
        gate = _GATES.get(provider)
        if gate is None:
            gate = _GATES[provider] = RateGate(provider)
        return gate


# ── the dollar cap ──────────────────────────────────────────────────────────────────────
class SpendGuard:
    """The run's dollar cap, shared by every worker client of one run.

    ``already_spent_usd`` carries a cap across processes: a driver that runs the scientific half
    and then the general half passes what the first half spent, so the cap covers both.
    ``cap_usd=None`` means no cap (only the offline tests and a probe with its own guard use it).
    """

    def __init__(self, cap_usd: float | None, *, already_spent_usd: float = 0.0,
                 label: str = "") -> None:
        if cap_usd is not None and cap_usd <= 0:
            raise ValueError(f"a spend cap must be positive, got {cap_usd}")
        if already_spent_usd < 0:
            raise ValueError(f"already_spent_usd must not be negative, got {already_spent_usd}")
        self.cap_usd = cap_usd
        self.already_spent_usd = float(already_spent_usd)
        self.label = label
        self._lock = threading.Lock()
        self._spent_here = 0.0

    @property
    def spent_here_usd(self) -> float:
        with self._lock:
            return self._spent_here

    @property
    def spent_usd(self) -> float:
        """Everything counted against the cap: earlier processes plus this one."""
        return self.already_spent_usd + self.spent_here_usd

    @property
    def remaining_usd(self) -> float | None:
        return None if self.cap_usd is None else max(0.0, self.cap_usd - self.spent_usd)

    def check(self, item_id: str = "") -> None:
        """Raise :class:`SpendCapReached` when the cap is already spent. Call before a request."""
        if self.cap_usd is None:
            return
        spent = self.spent_usd
        if spent >= self.cap_usd:
            raise SpendCapReached(
                f"{item_id + ': ' if item_id else ''}the run's spend cap is reached — "
                f"${spent:.4f} spent of ${self.cap_usd:.2f}"
                f"{' (' + self.label + ')' if self.label else ''}. A clean stop: every finished "
                f"statement is kept and re-invoking with a higher cap resumes from the cache.")

    def add(self, usd: float) -> None:
        if usd <= 0:
            return
        with self._lock:
            self._spent_here += usd

    def describe(self) -> dict[str, Any]:
        return {"cap_usd": self.cap_usd, "already_spent_usd": round(self.already_spent_usd, 6),
                "spent_this_process_usd": round(self.spent_here_usd, 6),
                "spent_total_usd": round(self.spent_usd, 6)}


# ── the usage ledger ────────────────────────────────────────────────────────────────────
@dataclass
class _Bucket:
    calls: int = 0
    input_tokens: int = 0
    cache_read_tokens: int = 0
    cache_write_tokens: int = 0
    cache_write_1h_tokens: int = 0
    output_tokens: int = 0
    #: ``None`` until a call reports reasoning tokens (never, on the Anthropic route).
    reasoning_tokens: int | None = None
    long_context_calls: int = 0
    cost_usd: float = 0.0

    def add(self, cost: CallCost) -> None:
        self.calls += 1
        self.input_tokens += cost.input_tokens
        self.cache_read_tokens += cost.cache_read_tokens
        self.cache_write_tokens += cost.cache_write_tokens
        self.cache_write_1h_tokens += cost.cache_write_1h_tokens
        self.output_tokens += cost.output_tokens
        if cost.reasoning_tokens is not None:
            self.reasoning_tokens = (self.reasoning_tokens or 0) + cost.reasoning_tokens
        self.long_context_calls += int(cost.long_context)
        self.cost_usd += cost.usd

    def merge(self, other: _Bucket) -> None:
        for f in fields(self):
            mine, theirs = getattr(self, f.name), getattr(other, f.name)
            if f.name == "reasoning_tokens":
                if theirs is not None:
                    setattr(self, f.name, (mine or 0) + theirs)
            else:
                setattr(self, f.name, mine + theirs)

    def as_dict(self) -> dict[str, Any]:
        out = asdict(self)
        out["cost_usd"] = round(self.cost_usd, 6)
        # The prompt as the model saw it, cache included — comparable to `tokens_in` elsewhere.
        out["prompt_tokens_all"] = (self.input_tokens + self.cache_read_tokens
                                    + self.cache_write_tokens + self.cache_write_1h_tokens)
        return out


class UsageLedger:
    """Token and dollar totals of one client; merged across worker clients for the manifest.

    ``fresh`` counts calls this process made (and paid for); ``total_including_cached`` counts
    every answer the run used, a cached replay priced at its cost when made (from the cache
    entry's ``usage_cost``). Never quote one for the other; the same rule holds for the CLI
    route's ``cli_usage``.
    """

    def __init__(self) -> None:
        self._lock = threading.Lock()
        self.fresh = _Bucket()
        self.total = _Bucket()
        #: Cached replays whose entry carried no ``usage_cost`` (counted, never priced).
        self.unpriced_cached = 0

    def record(self, cost: CallCost | None, *, fresh: bool) -> None:
        with self._lock:
            if cost is None:
                if not fresh:
                    self.unpriced_cached += 1
                return
            self.total.add(cost)
            if fresh:
                self.fresh.add(cost)

    def merge(self, others: Iterable[UsageLedger]) -> None:
        with self._lock:
            for other in others:
                if other is self:
                    continue
                self.fresh.merge(other.fresh)
                self.total.merge(other.total)
                self.unpriced_cached += other.unpriced_cached

    def report(self, spec: ModelSpec, guard: SpendGuard | None = None,
               gate: RateGate | None = None) -> dict[str, Any]:
        """The manifest's ``api_usage``."""
        with self._lock:
            out: dict[str, Any] = {
                "route": spec.provider_api,
                "model": spec.model_id,
                "answer_channel": spec.answer_channel,
                "prices_usd_per_m": {
                    "input": spec.price_in_per_m, "output": spec.price_out_per_m,
                    "cache_read": spec.price_cache_read_per_m,
                    "cache_write": spec.price_cache_write_per_m,
                    "cache_write_1h": spec.price_cache_write_1h_per_m,
                },
                "fresh": self.fresh.as_dict(),
                "total_including_cached": self.total.as_dict(),
                "unpriced_cached_replays": self.unpriced_cached,
            }
        if guard is not None:
            out["spend_cap"] = guard.describe()
        if gate is not None:
            out["rate_gate"] = {"closures": gate.closures, "waited_s": round(gate.waited_s, 1)}
        return out


# ── reading spend back from manifests (for drivers) ─────────────────────────────────────
def spent_in_manifests(paths: Iterable[Path | str]) -> float:
    """The fresh dollars the given run manifests record in ``api_usage`` (0 where absent).

    A driver passes this as the next process's ``already_spent_usd`` (``src.run --spent-usd``),
    so one cap covers both halves of a run and every resumed leg.
    """
    total = 0.0
    for path in paths:
        try:
            manifest = json.loads(Path(path).read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError) as exc:
            raise ValueError(f"cannot read manifest {path}: {exc}") from exc
        usage = manifest.get("api_usage") or {}
        total += float(((usage.get("fresh") or {}).get("cost_usd")) or 0.0)
    return round(total, 6)


#: what ``src.run`` (and ``src.generate_briefs``) prints once its manifest is on disk, before the first call: a driver's
#: leg log names that leg's manifest on this line
MANIFEST_LINE: Final[str] = "manifest written BEFORE the first call: "


def manifests_named_in(logs: Iterable[Path | str]) -> list[Path]:
    """The run manifests the given leg logs name (``MANIFEST_LINE``), each once, in the order first named. A path is
    read with either separator (a log written on Windows names ``manifest\\<run_id>.json``); a log that is not there,
    and a named manifest that is not on disk (a leg killed before it wrote one), are skipped."""
    seen: set[str] = set()
    found: list[Path] = []
    for log in logs:
        try:
            lines = Path(log).read_text(encoding="utf-8", errors="replace").splitlines()
        except OSError:
            continue
        for line in lines:
            line = line.rstrip("\r")
            if not line.startswith(MANIFEST_LINE):
                continue
            path = Path(line[len(MANIFEST_LINE):].strip().replace("\\", "/"))
            if path.as_posix() not in seen and path.is_file():
                seen.add(path.as_posix())
                found.append(path)
    return found


def cache_spend(cache_dir: str | Path) -> float:
    """The dollars a run's own cache holds: every entry's ``cost_usd`` (or ``usage_cost.usd``), at list prices. The cache
    is the run's own (a fresh cache per run), so each entry in it was a paid call of this run; a name starting with ``.`` is no
    entry (macOS writes ``._<name>`` beside a file on exFAT disks and network shares)."""
    from src.paths import resolve_cache_dir

    root = resolve_cache_dir(cache_dir)
    total = 0.0
    if root.is_dir():
        for f in root.rglob("*.json"):
            if f.name.startswith("."):
                continue
            try:
                entry = json.loads(f.read_text(encoding="utf-8"))
                cost = entry.get("cost_usd")
                if cost is None:
                    cost = (entry.get("usage_cost") or {}).get("usd")
                total += float(cost or 0.0)
            except (OSError, ValueError, TypeError, AttributeError):
                pass
    return round(total, 6)


def run_spent(logs: Iterable[Path | str], cache_dir: str | Path) -> float:
    """What a run's earlier legs billed, for its next leg's ``--spent-usd``: the larger of (a) the fresh dollars the
    manifests its leg logs name record, which count a billed call that never reached the cache (a failure, an 8-minute
    cut), and (b) the dollars its own cache holds, which count a leg killed before it wrote its manifest's
    ``api_usage``. The final driver's own rule (scripts/run_final_benchmark.sh, ``spent_so_far``), for the drivers that
    run ``src.run`` directly (both claim-fix continuations)."""
    return max(spent_in_manifests(manifests_named_in(logs)), cache_spend(cache_dir))


def _main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Print the fresh API spend recorded in run manifests (for drivers).")
    what = parser.add_mutually_exclusive_group(required=True)
    what.add_argument("--spent", nargs="+", metavar="MANIFEST",
                      help="manifest/<run_id>.json files whose api_usage.fresh.cost_usd to sum")
    what.add_argument("--run-spent", action="store_true",
                      help="a run's spend so far: the larger of what the manifests named in --logs record and what "
                           "--cache-dir holds (run_spent)")
    parser.add_argument("--cache-dir", help="with --run-spent: the run's own cache")
    parser.add_argument("--logs", nargs="*", default=[], metavar="LOG",
                        help="with --run-spent: the run's leg logs (missing ones are skipped)")
    args = parser.parse_args(argv)
    if args.run_spent:
        if not args.cache_dir:
            parser.error("--run-spent needs --cache-dir")
        try:
            print(f"{run_spent(args.logs, args.cache_dir):.6f}")
        except ValueError as exc:      # an unreadable manifest: say which, never a silent 0
            print(f"cannot read this run's spend so far: {exc}", file=sys.stderr)
            return 2
        return 0
    print(f"{spent_in_manifests(args.spent):.6f}")
    return 0


if __name__ == "__main__":
    raise SystemExit(_main())
