"""OpenRouter quota check — `GET /api/v1/key`.

Run this **before** starting a job, not after one fails.

The operational gate is the tier boundary, not the price. A `:free` call costs $0
either way, but an account below 10 purchased credits is capped at **50 requests/day**
and one at or above is capped at **1,000**. At 50/day the full run takes 78 days; at
1,000/day it takes 4. :func:`check_quota` therefore aborts loudly on the 50/day tier.

The API key is read from the environment first and `.env` second, and it is never
logged, never echoed, and never written to a cache file. If it must appear in a
diagnostic, only its first 8 characters do.
"""

from __future__ import annotations

import argparse
import logging
import os
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Final

logger = logging.getLogger(__name__)

__all__ = [
    "ENV_VAR",
    "FREE_TIER_DAILY_LIMIT",
    "PAID_TIER_DAILY_LIMIT",
    "QuotaError",
    "QuotaStatus",
    "check_quota",
    "load_api_key",
    "redact",
]

ENV_VAR: Final[str] = "OPENROUTER_API_KEY"
KEY_ENDPOINT: Final[str] = "https://openrouter.ai/api/v1/key"

FREE_TIER_DAILY_LIMIT: Final[int] = 50
PAID_TIER_DAILY_LIMIT: Final[int] = 1_000
#: The protocol targets ~950/day against the 1,000 cap, leaving headroom for retries.
DAILY_TARGET: Final[int] = 950
REQUESTS_PER_MINUTE: Final[int] = 20


class QuotaError(RuntimeError):
    """The key is missing, invalid, or the account is on a tier that cannot run this."""


def redact(key: str | None) -> str:
    """Show at most the first 8 characters. Never the whole key."""
    if not key:
        return "<missing>"
    return f"{key[:8]}..." if len(key) > 8 else "<short-key>"


def load_api_key(*, env_file: Path | str = ".env") -> str:
    """Read the key, environment first and ``.env`` second.

    Precedence matters: a real environment variable must win over ``.env`` so CI and
    one-off shell overrides keep working.

    Raises:
        QuotaError: with a message naming the variable and pointing at ``.env.example``
            — a missing key must fail at startup, not surface as a confusing 401
            mid-run.
    """
    key = os.environ.get(ENV_VAR)
    if not key:
        try:
            from dotenv import dotenv_values
        except ImportError as exc:  # pragma: no cover - dependency is pinned
            raise QuotaError("python-dotenv is not installed") from exc
        key = (dotenv_values(env_file) or {}).get(ENV_VAR)

    if not key or not key.strip():
        raise QuotaError(
            f"{ENV_VAR} is not set. Copy .env.example to .env and paste your key "
            f"(format sk-or-...), or set the environment variable for this shell. "
            f"The key must never be committed — .env is gitignored."
        )
    key = key.strip()
    if not key.startswith("sk-or-"):
        logger.warning("%s does not start with 'sk-or-' (%s) — check it is an "
                       "OpenRouter key", ENV_VAR, redact(key))
    return key


@dataclass(frozen=True)
class QuotaStatus:
    """Parsed ``GET /api/v1/key`` response."""

    label: str | None
    usage: float | None
    limit: float | None
    limit_remaining: float | None
    is_free_tier: bool
    rate_limit_requests: int | None
    rate_limit_interval: str | None
    raw: dict[str, Any]

    @property
    def daily_request_limit(self) -> int:
        return FREE_TIER_DAILY_LIMIT if self.is_free_tier else PAID_TIER_DAILY_LIMIT

    @property
    def can_run_full_study(self) -> bool:
        return not self.is_free_tier

    def days_for(self, n_calls: int) -> float:
        return n_calls / min(self.daily_request_limit, DAILY_TARGET)

    def describe(self) -> str:
        lines = [
            f"  tier              : {'FREE (<10 credits)' if self.is_free_tier else 'paid (>=10 credits)'}",
            f"  daily request cap : {self.daily_request_limit:,}",
            f"  rate limit        : {REQUESTS_PER_MINUTE} req/min",
            f"  usage             : {self.usage}",
            f"  credit limit      : {self.limit}",
            f"  limit remaining   : {self.limit_remaining}",
        ]
        if self.rate_limit_requests is not None:
            lines.append(f"  reported rate     : {self.rate_limit_requests} per "
                         f"{self.rate_limit_interval}")
        return "\n".join(lines)


def _parse(payload: dict[str, Any]) -> QuotaStatus:
    data = payload.get("data", payload)
    rate = data.get("rate_limit") or {}
    return QuotaStatus(
        label=data.get("label"),
        usage=data.get("usage"),
        limit=data.get("limit"),
        limit_remaining=data.get("limit_remaining"),
        is_free_tier=bool(data.get("is_free_tier", False)),
        rate_limit_requests=rate.get("requests"),
        rate_limit_interval=rate.get("interval"),
        raw=payload,
    )


def fetch_quota(*, timeout: float = 30.0, env_file: Path | str = ".env") -> QuotaStatus:
    """Call ``GET /api/v1/key``.

    Only the status code and response body are logged on failure — never the request
    headers, which carry the key.
    """
    import requests

    key = load_api_key(env_file=env_file)
    response = requests.get(
        KEY_ENDPOINT, headers={"Authorization": f"Bearer {key}"}, timeout=timeout
    )
    if response.status_code == 401:
        raise QuotaError(
            f"401 from {KEY_ENDPOINT}: the key ({redact(key)}) is invalid or revoked. "
            f"Do not retry — fix the key."
        )
    if response.status_code == 402:
        raise QuotaError(
            f"402 from {KEY_ENDPOINT}: negative credit balance. This fires even on "
            f":free models. Do not retry."
        )
    if not response.ok:
        raise QuotaError(
            f"{response.status_code} from {KEY_ENDPOINT}: {response.text[:500]}"
        )
    return _parse(response.json())


def check_quota(
    *,
    planned_calls: int | None = None,
    abort_on_free_tier: bool = True,
    env_file: Path | str = ".env",
) -> QuotaStatus:
    """Fetch quota and abort if the account cannot support the run.

    Raises:
        QuotaError: if the account is on the 50/day tier and ``abort_on_free_tier``.
    """
    status = fetch_quota(env_file=env_file)
    logger.info("quota tier=%s daily_cap=%d",
                "free" if status.is_free_tier else "paid", status.daily_request_limit)

    if status.is_free_tier and abort_on_free_tier:
        detail = ""
        if planned_calls:
            detail = (f" At {FREE_TIER_DAILY_LIMIT}/day, {planned_calls:,} calls would "
                      f"take {status.days_for(planned_calls):.0f} days.")
        raise QuotaError(
            "This account is on the 50 requests/day tier (under 10 purchased credits)."
            + detail
            + " Purchasing $10 of OpenRouter credits lifts the cap to 1,000/day; the "
            "credits are not spent by :free calls, they are a tier qualifier. "
            "STOP and tell the user before starting a run."
        )
    return status


def _main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--planned-calls", type=int, default=None,
                        help="estimate days remaining for this many calls")
    parser.add_argument("--allow-free-tier", action="store_true",
                        help="report instead of aborting on the 50/day tier")
    args = parser.parse_args(argv)

    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(name)s: %(message)s")
    try:
        status = check_quota(
            planned_calls=args.planned_calls,
            abort_on_free_tier=not args.allow_free_tier,
        )
    except QuotaError as exc:
        print(f"QUOTA CHECK FAILED\n\n{exc}")
        return 1

    print("OpenRouter quota")
    print(status.describe())
    if args.planned_calls:
        print(f"\n  planned calls     : {args.planned_calls:,}")
        print(f"  estimated days    : {status.days_for(args.planned_calls):.1f} "
              f"(at {min(status.daily_request_limit, DAILY_TARGET)}/day)")
    return 0


if __name__ == "__main__":
    raise SystemExit(_main())
